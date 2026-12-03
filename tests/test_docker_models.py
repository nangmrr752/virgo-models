"""Docker Hub models ("docker:ai/…") pulled by the llama router, against a local fake registry; no network."""
import hashlib
import http.server
import importlib.util
import json
import os
import pathlib
import tempfile
import threading
import time
import unittest
import unittest.mock
import urllib.error

from test_llama_router import ROOT, Router

TOKEN = "registry-token"


def blob(data):
    return "sha256:" + hashlib.sha256(data).hexdigest(), data


class Registry:
    """Docker Hub's three endpoints: /token, /v2/<repo>/manifests/<tag>, /v2/<repo>/blobs/<digest>.
    Blobs redirect to a "CDN" on another host name (localhost vs 127.0.0.1), like Docker Hub does."""

    def __init__(self):
        self.blobs, self.manifests, self.seen = {}, {}, []
        registry = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def send(self, code, body=b"", headers=None):
                self.send_response(code)
                for key, value in (headers or {}).items():
                    self.send_header(key, value)
                self.send_header("content-length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                host = self.headers["host"].split(":")[0]
                registry.seen.append((host, self.path, self.headers.get("authorization"), self.headers.get("range")))
                if self.path.startswith("/token"):
                    return self.send(200, json.dumps({"token": TOKEN}).encode())
                if self.path.startswith("/cdn/"):
                    data = registry.blobs[self.path[5:]]
                    if self.headers.get("range"):
                        start = int(self.headers["range"].split("=")[1].rstrip("-"))
                        return self.send(206, data[start:], {"content-range": f"bytes {start}-{len(data) - 1}/{len(data)}"})
                    return self.send(200, data)
                if self.headers.get("authorization") != "Bearer " + TOKEN:
                    return self.send(401)
                if "/manifests/" in self.path:
                    manifest = registry.manifests.get(self.path.rsplit("/", 1)[1])
                    return self.send(200, json.dumps(manifest).encode()) if manifest else self.send(404)
                if "/blobs/" in self.path:
                    digest = self.path.rsplit("/", 1)[1]
                    return self.send(307, headers={"location": f"http://localhost:{registry.port}/cdn/{digest}"})
                self.send(404)

        self.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = self.server.server_address[1]
        self.url = f"http://127.0.0.1:{self.port}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def add(self, tag, layers):
        """layers: [(mediaType, bytes, filepath or None)]."""
        entries = []
        for kind, data, path in layers:
            digest, _ = blob(data)
            self.blobs[digest] = data
            entry = {"mediaType": kind, "digest": digest, "size": len(data)}
            if path:
                entry["annotations"] = {"org.cncf.model.filepath": path}
            entries.append(entry)
        self.manifests[tag] = {"schemaVersion": 2, "layers": entries}

    def close(self):
        self.server.shutdown()
        self.server.server_close()


WEIGHT = "application/vnd.cncf.model.weight.v1.raw"


def load_router_module(registry, cache):
    spec = importlib.util.spec_from_file_location("llama_router_under_test", ROOT / "docker/llama_router.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.DOCKER_REGISTRY, module.DOCKER_AUTH_URL, module.DOCKER_CACHE = registry.url, registry.url + "/token", cache
    return module


class DockerModelTests(unittest.TestCase):
    def setUp(self):
        self.registry = Registry()
        self.addCleanup(self.registry.close)
        self.cache = tempfile.mkdtemp()
        self.addCleanup(lambda: __import__("shutil").rmtree(self.cache, ignore_errors=True))
        self.router_module = load_router_module(self.registry, self.cache)

    def pull(self, tag):
        notes = []
        path = self.router_module.docker_pull("ai/fake", tag, time.monotonic() + 30, notes.append)
        return pathlib.Path(path), notes

    def test_reference_parsing(self):
        ref = self.router_module.docker_ref
        self.assertEqual(ref("docker:ai/qwen3.6:35B-A3B-UD-Q4_K_M"), ("ai/qwen3.6", "35B-A3B-UD-Q4_K_M"))
        self.assertEqual(ref("docker:glm-5.3"), ("ai/glm-5.3", "latest"))
        self.assertIsNone(ref("unsloth/Qwen3.6-35B-A3B-GGUF:UD-Q4_K_M"))

    def test_split_model_keeps_part_names_skips_extras_and_keeps_token_off_the_cdn(self):
        self.registry.add("split", [
            (WEIGHT, b"part three", "M-00003-of-00003.gguf"),
            (WEIGHT, b"ready part one", "M-00001-of-00003.gguf"),
            (WEIGHT, b"part two" * 1000, "M-00002-of-00003.gguf"),
            (WEIGHT, b"projector", "mmproj-M.gguf"),
            ("application/vnd.cncf.model.doc.v1.raw", b"readme", "README.md"),
        ])
        first, notes = self.pull("split")
        self.assertEqual(first.name, "M-00001-of-00003.gguf")
        self.assertEqual(sorted(p.name for p in first.parent.iterdir()),
                         ["M-00001-of-00003.gguf", "M-00002-of-00003.gguf", "M-00003-of-00003.gguf"])
        self.assertEqual((first.parent / "M-00002-of-00003.gguf").read_bytes(), b"part two" * 1000)
        cdn = [s for s in self.registry.seen if s[1].startswith("/cdn/")]
        self.assertEqual(len(cdn), 3)
        self.assertTrue(all(host == "localhost" and auth is None for host, _, auth, _ in cdn))
        self.assertTrue(any("downloading 3 of 3 file(s)" in n for n in notes))
        # A second pull finds everything in the cache: no blob downloads.
        before = len(cdn)
        self.pull("split")
        self.assertEqual(len([s for s in self.registry.seen if s[1].startswith("/cdn/")]), before)

    def test_single_docker_gguf_layer_without_file_name(self):
        self.registry.add("single", [("application/vnd.docker.ai.gguf.v3", b"ready", None),
                                     ("application/vnd.docker.ai.mmproj", b"projector", None),
                                     ("application/vnd.docker.ai.license", b"license", None)])
        first, _ = self.pull("single")
        self.assertEqual(first.name, "model.gguf")
        self.assertEqual(first.read_bytes(), b"ready")
        self.assertEqual(len(list(first.parent.iterdir())), 1)

    def test_interrupted_download_resumes_with_a_range_request(self):
        data = os.urandom(50000)
        self.registry.add("resume", [(WEIGHT, data, "R.gguf")])
        folder = pathlib.Path(self.cache, "ai_fake_resume")
        folder.mkdir()
        (folder / "R.gguf.part").write_bytes(data[:20000])
        first, _ = self.pull("resume")
        self.assertEqual(first.read_bytes(), data)
        self.assertFalse((folder / "R.gguf.part").exists())
        self.assertIn("bytes=20000-", [s[3] for s in self.registry.seen if s[1].startswith("/cdn/")])

    def test_checksum_mismatch_is_rejected_and_the_partial_file_removed(self):
        self.registry.add("bad", [(WEIGHT, b"original", "B.gguf")])
        digest = self.registry.manifests["bad"]["layers"][0]["digest"]
        self.registry.blobs[digest] = b"tampered"
        with self.assertRaisesRegex(RuntimeError, "checksum"):
            self.pull("bad")
        self.assertEqual(list(pathlib.Path(self.cache, "ai_fake_bad").iterdir()), [])

    def test_safetensors_only_model_explains_that_llama_cpp_cannot_use_it(self):
        self.registry.add("st", [(WEIGHT, b"{}", "model-00001-of-00002.safetensors")])
        with self.assertRaisesRegex(RuntimeError, "no GGUF files"):
            self.pull("st")

    def test_not_enough_disk_fails_before_downloading(self):
        self.registry.add("big", [(WEIGHT, b"x" * 100, "Big.gguf")])
        usage = type("Usage", (), {"free": 10})
        with unittest.mock.patch.object(self.router_module.shutil, "disk_usage", return_value=usage):
            with self.assertRaisesRegex(RuntimeError, "more disk"):
                self.pull("big")
        self.assertFalse(any(s[1].startswith("/cdn/") for s in self.registry.seen))

    def test_registry_errors_are_explained(self):
        with self.assertRaisesRegex(RuntimeError, "HTTP 404: no such Docker Hub model"):
            self.pull("missing")
        limited = urllib.error.HTTPError("url", 429, "Too Many Requests", {}, None)
        with unittest.mock.patch.object(self.router_module, "docker_files", side_effect=limited):
            with self.assertRaisesRegex(RuntimeError, "rate limit.*DOCKER_HUB_TOKEN"):
                self.pull("any")

    def test_router_serves_a_docker_model_in_the_fourth_coder_slot(self):
        self.registry.add("k3", [(WEIGHT, b"ready kimi", "K-00001-of-00002.gguf"),
                                 (WEIGHT, b"second part", "K-00002-of-00002.gguf")])
        router = Router(wait=4, timeout=6, extra={
            "CODER4_MODEL": "docker:ai/fake:k3", "DOCKER_REGISTRY": self.registry.url,
            "DOCKER_AUTH_URL": self.registry.url + "/token", "DOCKER_MODEL_CACHE": self.cache})
        self.addCleanup(router.close)
        router.ready()
        code, body = router.request("/v1/chat/completions", {"model": "virgo-coder4"})
        self.assertEqual(code, 200, router.logs)
        self.assertEqual(body["choices"][0]["message"]["content"], "virgo-coder4")
        self.assertEqual(router.get("/health")[1]["loaded"], "coder4")
        self.assertTrue(any("downloaded K-00002-of-00002.gguf" in line for line in router.logs))
        self.assertFalse(any(TOKEN in line for line in router.logs))


if __name__ == "__main__":
    unittest.main()
