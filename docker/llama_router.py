"""One-GPU llama.cpp router: listen immediately, load models in the background.

Port 8080 is the control plane; a supervised llama-server runs on 8081. /health
reports model readiness (503 while loading); /router includes the selected model,
loading time, last error and active requests. Requests wait a bounded time for a
model, while its background load can continue for the configured load timeout.

A model is a Hugging Face GGUF repo ("unsloth/…-GGUF:QUANT", llama-server -hf) or a
Docker Hub model ("docker:ai/qwen3.6:35B-A3B-UD-Q4_K_M"), or a GGUF already on disk (an absolute
path inside the container, opened with -m; the first part of a split model). Docker models are pulled
here, every GGUF part of a split model, checked against their sha256 digests and
resumed after an interruption; llama-server then opens the first part with -m.
llama-server prints no progress for a -hf download when its output isn't a terminal, so the
switcher logs it from how much the cache grows ("downloading: 6.2/19.0 GB at 68 MB/s").

Without ANGKOR_MODEL (the coding-only stack, docker-compose.coder.yml) the first coding
model is the default. <SLOT>_ALIASES names a slot for coding tools ("kimi-k3,kimi"),
GET /v1/models lists every slot, and ROUTER_API_KEY, when set, is required as a Bearer token.
"""
import base64
import collections
import hashlib
import hmac
import http.client
import http.server
import json
import os
import re
import shlex
import shutil
import subprocess
import threading
import time
import urllib.error
import urllib.parse
import urllib.request

INNER = int(os.environ.get("LLAMA_INNER_PORT", "8081"))
PORT = int(os.environ.get("LLAMA_ROUTER_PORT", "8080"))
SERVER = os.environ.get("LLAMA_SERVER", "/app/llama-server")
DOCKER_REGISTRY = os.environ.get("DOCKER_REGISTRY", "https://registry-1.docker.io").rstrip("/")
DOCKER_AUTH_URL = os.environ.get("DOCKER_AUTH_URL", "https://auth.docker.io/token")
DOCKER_CACHE = os.environ.get("DOCKER_MODEL_CACHE", "/root/.cache/llama.cpp/docker")
CODERS = ("coder", "coder2", "coder3", "coder4")
API_KEY = os.environ.get("ROUTER_API_KEY", "").strip()
MODELS = {}
ALIASES = {}  # "kimi-k3" → "coder4": the names coding tools can ask for
for slot in ("angkor", "bayon", *CODERS):
    model = os.environ.get(f"{slot.upper()}_MODEL", "").strip()
    if model.lower() not in ("", "off"):
        MODELS[slot] = (model, os.environ.get(f"{slot.upper()}_ARGS", ""))
        for alias in os.environ.get(f"{slot.upper()}_ALIASES", "").split(","):
            if alias.strip():
                ALIASES[alias.strip().lower()] = slot
# Angkor-2.0 on the Virgo stack; the first coding model on the coding-only stack.
DEFAULT = next(iter(MODELS), "")
IDLE = max(1, int(os.environ.get("BAYON_IDLE", "600") or 600))
LOAD_TIMEOUT = max(1, float(os.environ.get("MODEL_LOAD_TIMEOUT", "1800")))
WAIT_TIMEOUT = max(1, float(os.environ.get("MODEL_WAIT_TIMEOUT", "90")))
FAILURE_COOLDOWN = 30
PROGRESS_INTERVAL = max(0.1, float(os.environ.get("ROUTER_PROGRESS_INTERVAL", "30")))
HF_ENDPOINT = os.environ.get("HF_ENDPOINT", "https://huggingface.co").rstrip("/")

state = {"name": None, "proc": None, "active": 0, "last": time.monotonic(),
         "status": "starting", "started": None, "error": "", "failed_at": 0,
         "logs": collections.deque(maxlen=30)}
cond = threading.Condition()
waiting = collections.Counter()
output_lock = threading.Lock()


class ModelUnavailable(RuntimeError):
    def __init__(self, message, code="model_load_failed"):
        super().__init__(message)
        self.code = code


def clean(value):
    text = str(value)
    for key in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "VIRGO_API_KEY", "DOCKER_HUB_TOKEN", "ROUTER_API_KEY"):
        secret = os.environ.get(key)
        if secret:
            text = text.replace(secret, "[redacted]")
    return text


def emit(line):
    with output_lock:
        print(line, flush=True)


def log(*parts):
    emit("[router] " + " ".join(clean(p) for p in parts))


def healthy():
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{INNER}/health", timeout=3) as res:
            return res.status == 200
    except Exception:
        return False


def terminate(proc):
    if proc and proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(10)


def capture_logs(proc, lines):
    # Keep only startup logs for failure diagnostics; never retain inference prompts.
    try:
        for line in proc.stdout:
            line = clean(line.rstrip())
            emit(line)
            with cond:
                if state["proc"] is proc and state["status"] == "loading":
                    lines.append(line[-1000:])
    finally:
        proc.stdout.close()


def hf_cache_dirs():
    """Where llama-server -hf writes its downloads: the Hugging Face cache (newer llama.cpp) or LLAMA_CACHE."""
    home = os.path.expanduser("~")
    hf_home = os.environ.get("HF_HOME") or os.path.join(home, ".cache", "huggingface")
    dirs = [os.environ.get("HF_HUB_CACHE") or os.path.join(hf_home, "hub"),
            os.environ.get("LLAMA_CACHE") or os.path.join(home, ".cache", "llama.cpp")]
    return list(dict.fromkeys(d for d in dirs if d))


def bytes_written_since(dirs, since):
    """Bytes in files under dirs changed since `since` (wall-clock): what a running download has written.
    Docker Hub models are skipped (the switcher reports their progress itself), and symlinks are not followed."""
    docker = os.path.realpath(DOCKER_CACHE)
    total = 0
    for top in dirs:
        for root, subdirs, files in os.walk(top):
            subdirs[:] = [d for d in subdirs if os.path.realpath(os.path.join(root, d)) != docker]
            for name in files:
                try:
                    info = os.lstat(os.path.join(root, name))
                except OSError:
                    continue
                if not os.path.islink(os.path.join(root, name)) and info.st_mtime >= since:
                    total += info.st_size
    return total


SPLIT = re.compile(r"-\d{5}-of-\d{5}$")


def hf_download_size(model):
    """Size in bytes of the GGUF that "-hf repo[:QUANT]" fetches, from the Hugging Face API; None when it
    can't be told for sure (offline, private repo without a token, or the tag matches more than one file)."""
    repo, _, tag = model.partition(":")
    tag = (tag or "Q4_K_M").upper()
    headers = {"User-Agent": "virgo-llama-router"}
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token}"
    url = f"{HF_ENDPOINT}/api/models/{urllib.parse.quote(repo)}/tree/main?recursive=1"
    try:
        with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=15) as res:
            tree = json.loads(res.read())
    except Exception:
        return None
    groups = collections.defaultdict(int)  # one GGUF (every part of a split one) → its size
    for item in tree if isinstance(tree, list) else []:
        path = item.get("path", "")
        if item.get("type") != "file" or not path.lower().endswith(".gguf") or "mmproj" in path.lower():
            continue
        if tag in path.upper():
            size = (item.get("lfs") or {}).get("size") or item.get("size") or 0
            groups[SPLIT.sub("", path[:-5])] += size
    return next(iter(groups.values())) if len(groups) == 1 else None


class DownloadWatch:
    """Progress of a -hf download, told from how much the cache grows (llama-server prints no progress when
    its output isn't a terminal, so the log would otherwise sit on one startup line for many minutes)."""

    def __init__(self, model):
        self.dirs = hf_cache_dirs()
        self.since = time.time() - 1
        self.seen = 0
        self.at = time.monotonic()
        self.total = None
        threading.Thread(target=self._size, args=(model,), daemon=True).start()

    def _size(self, model):
        self.total = hf_download_size(model)

    def check(self):
        """A progress line while the download is growing; None once nothing more is being written."""
        try:
            done = bytes_written_since(self.dirs, self.since)
        except OSError:
            return None
        now = time.monotonic()
        grew, rate = done - self.seen, (done - self.seen) / max(now - self.at, 1e-6)
        self.seen, self.at = done, now
        if grew <= 0:
            return None
        total = self.total
        amount = f"{done / 1e9:.1f}/{total / 1e9:.1f} GB" if total and total >= done else f"{done / 1e9:.1f} GB"
        line = f"downloading: {amount} at {rate / 1e6:.0f} MB/s"
        if total and total > done and rate > 0:
            line += f", about {(total - done) / rate / 60:.0f} min left"
        return line


def docker_ref(model):
    """"docker:ai/qwen3.6:35B-A3B-UD-Q4_K_M" → ("ai/qwen3.6", "35B-A3B-UD-Q4_K_M"); None for Hugging Face names."""
    if not model.lower().startswith("docker:"):
        return None
    repo, _, tag = model[len("docker:"):].strip().partition(":")
    if not repo:
        raise ValueError(f"no Docker repository in {model!r}")
    return (repo if "/" in repo else "ai/" + repo), (tag or "latest")


class _SameHostAuth(urllib.request.HTTPRedirectHandler):
    """Docker Hub redirects blobs to a signed CDN address: don't send the registry token there."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        new = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new is not None and urllib.parse.urlsplit(newurl).netloc != urllib.parse.urlsplit(req.full_url).netloc:
            new.remove_header("Authorization")
        return new


_docker_http = urllib.request.build_opener(_SameHostAuth)


def docker_open(url, token, headers=None, timeout=60):
    headers = dict(headers or {})
    if token:
        headers["Authorization"] = "Bearer " + token
    return _docker_http.open(urllib.request.Request(url, headers=headers), timeout=timeout)


def docker_files(repo, tag, token):
    """The GGUF files of a Docker model, in order: [(file name, digest, size)]. Single-file models
    (Docker's own GGUF layer) and split ones (one CNCF weight layer per -0000N-of-0000M.gguf) both work;
    vision projectors (mmproj), licenses and docs are skipped."""
    accept = ("application/vnd.oci.image.manifest.v1+json,application/vnd.docker.distribution.manifest.v2+json,"
              "application/vnd.oci.image.index.v1+json")
    with docker_open(f"{DOCKER_REGISTRY}/v2/{repo}/manifests/{tag}", token, {"Accept": accept}) as res:
        manifest = json.load(res)
    if manifest.get("manifests") and not manifest.get("layers"):  # an index: take its (only) model manifest
        digest = manifest["manifests"][0]["digest"]
        with docker_open(f"{DOCKER_REGISTRY}/v2/{repo}/manifests/{digest}", token, {"Accept": accept}) as res:
            manifest = json.load(res)
    files = []
    for layer in manifest.get("layers", []):
        kind = layer.get("mediaType", "").lower()
        path = (layer.get("annotations") or {}).get("org.cncf.model.filepath", "")
        if "mmproj" in kind or "mmproj" in path.lower():
            continue
        if "gguf" in kind or path.lower().endswith(".gguf"):
            files.append((os.path.basename(path), layer["digest"], int(layer["size"])))
    if not files:
        raise RuntimeError(f"docker:{repo}:{tag} has no GGUF files (safetensors-only models need vLLM, not llama.cpp)")
    if any(not name or name in (".", "..") for name, _, _ in files):
        return [("model.gguf" if len(files) == 1 else f"model-{i:05d}-of-{len(files):05d}.gguf", digest, size)
                for i, (_, digest, size) in enumerate(files, 1)]
    return sorted(files)  # "…-00001-of-0000N.gguf" first: llama-server opens it and finds the rest


def docker_pull(repo, tag, deadline, note):
    """Download a Docker Hub model into DOCKER_CACHE (resuming .part files) and return its first GGUF."""
    query = urllib.parse.urlencode({"service": "registry.docker.io", "scope": f"repository:{repo}:pull"})
    token = ""
    try:
        if DOCKER_AUTH_URL:
            # Signed in (a Docker Hub access token), the pull rate limit is higher than anonymous.
            login = (os.environ.get("DOCKER_HUB_USERNAME", ""), os.environ.get("DOCKER_HUB_TOKEN", ""))
            headers = {"Authorization": "Basic " + base64.b64encode(":".join(login).encode()).decode()} if all(login) else {}
            with _docker_http.open(urllib.request.Request(f"{DOCKER_AUTH_URL}?{query}", headers=headers), timeout=60) as res:
                token = json.load(res).get("token", "")
        files = docker_files(repo, tag, token)
    except urllib.error.HTTPError as err:
        hint = {429: "Docker Hub's pull rate limit was reached; set DOCKER_HUB_USERNAME and DOCKER_HUB_TOKEN or wait an hour",
                401: "Docker Hub refused the login or the repository is private",
                404: "no such Docker Hub model or tag"}.get(err.code, "Docker Hub error")
        raise RuntimeError(f"docker:{repo}:{tag}: HTTP {err.code}: {hint}") from None
    folder = os.path.join(DOCKER_CACHE, f"{repo.replace('/', '_')}_{tag}")
    os.makedirs(folder, exist_ok=True)

    def size_of(path):
        return os.path.getsize(path) if os.path.exists(path) else 0

    # A finished file was checked when it was downloaded; only missing ones are fetched.
    missing = [(n, d, s) for n, d, s in files if size_of(os.path.join(folder, n)) != s]
    need = sum(s - min(s, size_of(os.path.join(folder, n + ".part"))) for n, _, s in missing)
    free = shutil.disk_usage(folder).free
    if need > free:
        raise RuntimeError(f"docker:{repo}:{tag} needs {need / 1e9:.0f} GB more disk in {DOCKER_CACHE}, only {free / 1e9:.0f} GB free")
    if missing:
        note(f"docker:{repo}:{tag}: downloading {len(missing)} of {len(files)} file(s), {sum(s for _, _, s in missing) / 1e9:.1f} GB")
    for number, (name, digest, size) in enumerate(missing, 1):
        final, part = os.path.join(folder, name), os.path.join(folder, name + ".part")
        algo, _, want = digest.partition(":")
        if algo != "sha256" or len(want) != 64:
            raise RuntimeError(f"unexpected digest {digest!r} for {name}")
        sha = hashlib.sha256()
        have = size_of(part)
        if have > size:
            os.remove(part)
            have = 0
        if have:  # resuming: hash what's already there
            with open(part, "rb") as old:
                for chunk in iter(lambda: old.read(1 << 24), b""):
                    sha.update(chunk)
        if have < size:
            headers = {"Range": f"bytes={have}-"} if have else {}
            next_notice = time.monotonic() + 30
            with docker_open(f"{DOCKER_REGISTRY}/v2/{repo}/blobs/{digest}", token, headers, timeout=120) as res:
                if have and res.status != 206:  # the server ignored the range: start this file over
                    sha, have = hashlib.sha256(), 0
                with open(part, "ab" if have else "wb") as out:
                    for chunk in iter(lambda: res.read(1 << 23), b""):
                        out.write(chunk)
                        sha.update(chunk)
                        have += len(chunk)
                        if time.monotonic() >= deadline:
                            raise TimeoutError(f"download of {name} stopped at {have / 1e9:.1f}/{size / 1e9:.1f} GB by the load "
                                               "timeout; raise VIRGO_LLAMA_LOAD_TIMEOUT (the next request resumes it)")
                        if time.monotonic() >= next_notice:
                            note(f"downloading {name} ({number}/{len(missing)}): {have / 1e9:.1f}/{size / 1e9:.1f} GB")
                            next_notice = time.monotonic() + 30
        if have != size or sha.hexdigest() != want:
            os.remove(part)
            raise RuntimeError(f"{name} failed its checksum ({have} of {size} bytes); it will download again")
        os.replace(part, final)
        note(f"downloaded {name}")
    return os.path.join(folder, files[0][0])


def load_model(name, old):
    proc = None
    reader = None
    try:
        terminate(old)
        model, extra = MODELS[name]
        ref = docker_ref(model)
        if ref:
            with cond:
                lines = state["logs"]

            def note(line):
                log(line)
                with cond:
                    lines.append(clean(line))

            source = ["-m", docker_pull(*ref, state["started"] + LOAD_TIMEOUT, note)]
            watch = None
        elif os.path.isabs(model):  # a GGUF already on disk, e.g. /root/.cache/llama.cpp/local/model.gguf
            if not os.path.isfile(model):
                raise RuntimeError(f"{model} isn't in the llama container. Put the GGUF in the host's VIRGO_LLAMA_CACHE "
                                   "folder (/opt/virgo/llama-cache by default, mounted at /root/.cache/llama.cpp), e.g. "
                                   "local/model.gguf, and set the model to /root/.cache/llama.cpp/local/model.gguf")
            source = ["-m", model]
            watch = None
        else:
            source = ["-hf", model]
            watch = DownloadWatch(model)
        args = [SERVER, *source, *shlex.split(extra), "--host", "127.0.0.1", "--port", str(INNER)]
        proc = subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                text=True, errors="replace", bufsize=1)
        with cond:
            state["proc"] = proc
            lines = state["logs"]
        reader = threading.Thread(target=capture_logs, args=(proc, lines), daemon=True)
        reader.start()
        next_notice = time.monotonic() + PROGRESS_INTERVAL
        while True:
            if proc.poll() is not None:
                raise RuntimeError(f"llama-server exited with code {proc.returncode}; inspect the startup log for download, CUDA or memory errors")
            elapsed = time.monotonic() - state["started"]
            if elapsed >= LOAD_TIMEOUT:
                raise TimeoutError(f"model load exceeded {LOAD_TIMEOUT:g}s; check download connectivity, available RAM/VRAM and the GGUF selection")
            if healthy():
                with cond:
                    state.update(status="ready", last=time.monotonic())
                    cond.notify_all()
                log(f"{name} ready in {elapsed:.0f}s")
                return
            if time.monotonic() >= next_notice:
                progress = watch.check() if watch else None
                if progress:
                    log(f"still loading {name} ({elapsed:.0f}s); {progress}")
                    with cond:
                        if state["proc"] is proc:
                            lines.append(progress)
                else:
                    log(f"still loading {name} ({elapsed:.0f}s); last output:", lines[-1] if lines else "no llama-server output yet")
                next_notice = time.monotonic() + PROGRESS_INTERVAL
            time.sleep(0.25)
    except Exception as err:
        try:
            terminate(proc)
        except Exception as stop_error:
            log("could not stop failed loader:", stop_error)
        if reader:
            reader.join(timeout=1)
        with cond:
            state.update(status="failed", error=clean(f"{name}: {err}"), failed_at=time.monotonic())
            cond.notify_all()
        log("load failed:", state["error"])


def begin_load(name):
    """Called with cond held, only when no inference or other load is active."""
    old = state["proc"]
    state.update(name=name, proc=None, status="loading", started=time.monotonic(),
                 error="", logs=collections.deque(maxlen=30))
    log(f"loading {name}: {MODELS[name][0]}")
    threading.Thread(target=load_model, args=(name, old), daemon=True).start()


def acquire(name):
    deadline = time.monotonic() + WAIT_TIMEOUT
    with cond:
        waiting[name] += 1
        try:
            while True:
                proc = state["proc"]
                if state["status"] == "ready" and proc and proc.poll() is not None:
                    state.update(status="failed", error=f"{state['name']}: llama-server exited with code {proc.returncode}", failed_at=time.monotonic())
                    cond.notify_all()
                if state["name"] == name:
                    if state["status"] == "ready":
                        state["active"] += 1
                        state["last"] = time.monotonic()
                        return
                    if state["status"] == "failed" and time.monotonic() - state["failed_at"] < FAILURE_COOLDOWN:
                        raise ModelUnavailable(state["error"])
                # Give waiters for the just-loaded model a turn before another model
                # replaces it. The loader itself never holds this condition lock.
                current_waiters = waiting.get(state["name"], 0) if state["name"] != name else 0
                if state["active"] == 0 and state["status"] != "loading" and not (state["status"] == "ready" and current_waiters):
                    begin_load(name)
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    if state["name"] == name and state["status"] == "loading":
                        raise ModelUnavailable(f"{name} is still loading. Background loading continues; check /router and retry when ready.", "model_loading")
                    raise ModelUnavailable(f"{name} is queued behind {state['name'] or 'another model'}. The GPU is busy; retry after the current load or request finishes.", "model_busy")
                cond.wait(min(remaining, 1))
        finally:
            waiting[name] -= 1
            if not waiting[name]:
                del waiting[name]
            cond.notify_all()


def release():
    with cond:
        state["active"] -= 1
        state["last"] = time.monotonic()
        cond.notify_all()


def back_to_default():
    while True:
        time.sleep(30)
        with cond:
            if state["status"] == "ready" and state["name"] != DEFAULT and not state["active"] and not waiting and time.monotonic() - state["last"] > IDLE:
                begin_load(DEFAULT)


def which(body):
    try:
        asked = str(json.loads(body or b"{}").get("model") or "").lower()
    except (ValueError, AttributeError):
        asked = ""
    if asked in ALIASES:
        return ALIASES[asked]
    for slot in reversed(CODERS):  # "virgo-coder4" before "virgo-coder" (it contains "coder" too)
        if slot in asked:
            return slot if slot in MODELS else DEFAULT
    return "bayon" if "bayon" in asked and "bayon" in MODELS else DEFAULT


def model_list():
    """OpenAI's GET /v1/models: every configured slot (not just the loaded one), by its first alias."""
    names = {}
    for alias, slot in ALIASES.items():
        names.setdefault(slot, alias)
    return {"object": "list", "data": [
        {"id": names.get(slot) or (f"virgo-{slot}" if slot in CODERS else slot), "object": "model",
         "owned_by": "virgo", "slot": slot, "source": MODELS[slot][0]} for slot in MODELS]}


def snapshot():
    with cond:
        proc = state["proc"]
        status = state["status"]
        error = state["error"]
        name = state["name"]
        if status == "ready" and proc and proc.poll() is not None:
            status, error = "failed", f"llama-server exited with code {proc.returncode}"
        result = {"selected": name, "loaded": None, "status": status, "ready": False,
                  "models": list(MODELS), "active": state["active"], "waiting": sum(waiting.values()),
                  "loading_seconds": round(time.monotonic() - state["started"], 1) if status == "loading" else 0,
                  "load_timeout_seconds": LOAD_TIMEOUT, "pid": proc.pid if proc else None,
                  "exit_code": proc.poll() if proc else None, "error": error,
                  "last_output": list(state["logs"])[-10:] if status in ("loading", "failed") else []}
    if status == "ready" and proc and healthy():
        # A model switch may have started during the health request.
        with cond:
            if state["proc"] is proc and state["status"] == "ready":
                result.update(loaded=name, ready=True)
    if status == "ready" and not result["ready"]:
        result["status"] = "unavailable"
    return result


class Handler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.0"

    def log_message(self, *args):
        pass

    def send_json(self, status, value, retry=False):
        body = json.dumps(value).encode()
        self.send_response(status)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(body)))
        if retry:
            self.send_header("retry-after", "30")
        self.end_headers()
        self.wfile.write(body)

    def _forward(self, method, body=None):
        conn = http.client.HTTPConnection("127.0.0.1", INNER, timeout=3600)
        self.forward_started = False
        try:
            headers = {k: v for k, v in self.headers.items() if k.lower() not in ("host", "content-length", "connection")}
            if body is not None:
                headers["Content-Length"] = str(len(body))
            conn.request(method, self.path, body=body, headers=headers)
            res = conn.getresponse()
            self.forward_started = True
            self.send_response(res.status)
            for k, v in res.getheaders():
                if k.lower() not in ("transfer-encoding", "connection", "content-length", "keep-alive"):
                    self.send_header(k, v)
            self.end_headers()
            while True:
                chunk = res.read1(65536)
                if not chunk:
                    break
                self.wfile.write(chunk)
                self.wfile.flush()
        finally:
            conn.close()

    def allowed(self):
        """With ROUTER_API_KEY set, every request but /live and /health needs "Authorization: Bearer <key>"."""
        if not API_KEY or self.path.startswith(("/live", "/health")):
            return True
        sent = self.headers.get("authorization", "")
        if hmac.compare_digest(sent.encode(), f"Bearer {API_KEY}".encode()):
            return True
        self.send_json(401, {"error": {"code": "unauthorized", "message": "missing or wrong API key"}})
        return False

    def do_GET(self):
        if not self.allowed():
            return
        if self.path.startswith("/live"):
            self.send_json(200, {"status": "ok"})
            return
        if self.path.startswith(("/health", "/router")):
            info = snapshot()
            self.send_json(200 if self.path.startswith("/router") or info["ready"] else 503, info)
            return
        if self.path.split("?")[0].rstrip("/") == "/v1/models":
            self.send_json(200, model_list())
            return
        try:
            self._forward("GET")
        except Exception as err:
            if getattr(self, "forward_started", False):
                log("upstream stream failed:", err)
                self.close_connection = True
            else:
                self.send_json(502, {"error": {"message": clean(err)}})

    def do_POST(self):
        body = self.rfile.read(int(self.headers.get("content-length") or 0))
        if not self.allowed():
            return
        name = which(body)
        log(f"received {self.command} {self.path}; selected={name}")
        try:
            acquire(name)
        except ModelUnavailable as err:
            self.send_json(503, {"error": {"code": err.code, "message": str(err)}}, retry=True)
            return
        try:
            log(f"forwarding to ready model {name}")
            self._forward("POST", body)
        except (BrokenPipeError, ConnectionResetError):
            pass
        except Exception as err:
            if getattr(self, "forward_started", False):
                log("upstream stream failed:", err)
                self.close_connection = True
                return
            try:
                self.send_json(502, {"error": {"message": clean(err)}})
            except (BrokenPipeError, ConnectionResetError):
                pass
        finally:
            release()


def main():
    if not DEFAULT:
        raise SystemExit("no model is set: ANGKOR_MODEL, or a coding model (CODER_MODEL …)")
    server = http.server.ThreadingHTTPServer(("0.0.0.0", PORT), Handler)
    server.daemon_threads = True
    log(f"listening on :{PORT}; models:", ", ".join(MODELS))
    with cond:
        begin_load(DEFAULT)
    threading.Thread(target=back_to_default, daemon=True).start()
    try:
        server.serve_forever()
    finally:
        with cond:
            proc = state["proc"]
        terminate(proc)
        server.server_close()


if __name__ == "__main__":
    main()
