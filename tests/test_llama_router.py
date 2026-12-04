"""Real HTTP/subprocess checks with a tiny CPU fixture; no CUDA, weights or downloads."""
import concurrent.futures
import contextlib
import http.server
import json
import os
import pathlib
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parents[1]


def free_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


class Router:
    def __init__(self, angkor="ready", coder="ready", coder2="crash", coder3="hang", wait=1, timeout=3, extra=None):
        self.port = free_port()
        inner = free_port()
        while inner == self.port:
            inner = free_port()
        self.url = f"http://127.0.0.1:{self.port}"
        self.logs = []
        self.env = {**os.environ, "ANGKOR_MODEL": angkor, "CODER_MODEL": coder, "CODER2_MODEL": coder2,
                    "CODER3_MODEL": coder3, "LLAMA_SERVER": str(ROOT / "tests/fake_llama_server.py"),
                    "LLAMA_ROUTER_PORT": str(self.port), "LLAMA_INNER_PORT": str(inner),
                    "MODEL_WAIT_TIMEOUT": str(wait), "MODEL_LOAD_TIMEOUT": str(timeout), "HF_TOKEN": "fixture-secret",
                    **(extra or {})}
        self.proc = subprocess.Popen([sys.executable, "-u", str(ROOT / "docker/llama_router.py")],
                                     env=self.env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                     text=True, start_new_session=True)
        self.reader = threading.Thread(target=self.collect, daemon=True)
        self.reader.start()
        try:
            self.until(lambda: self.get("/live")[0] == 200)
        except Exception:
            self.close()
            raise

    def collect(self):
        for line in self.proc.stdout:
            self.logs.append(line.rstrip())

    def get(self, path):
        return self.request(path)

    def request(self, path, body=None):
        req = urllib.request.Request(self.url + path, data=json.dumps(body).encode() if body else None,
                                     headers={"content-type": "application/json"})
        try:
            response = urllib.request.urlopen(req, timeout=8)
        except urllib.error.HTTPError as err:
            response = err
        with response:
            text = response.read().decode()
            return response.code, json.loads(text) if text.startswith("{") else text

    def until(self, check, timeout=7):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            try:
                if check():
                    return
            except (OSError, urllib.error.URLError):
                pass
            time.sleep(0.03)
        raise AssertionError("Condition did not become true:\n" + "\n".join(self.logs))

    def ready(self):
        self.until(lambda: self.get("/health")[0] == 200)

    def close(self):
        # Only the process group created for this fixture, including its mock child.
        with contextlib.suppress(ProcessLookupError):
            os.killpg(self.proc.pid, signal.SIGTERM)
        self.proc.wait(timeout=5)
        self.reader.join(timeout=2)
        self.proc.stdout.close()


class RouterTests(unittest.TestCase):
    def router(self, **options):
        router = Router(**options)
        self.addCleanup(router.close)
        return router

    def test_listener_available_during_initial_load_without_false_loaded_state(self):
        router = self.router(angkor="slow:1.5", timeout=5)
        code, state = router.get("/health")
        self.assertEqual(code, 503)
        self.assertEqual(state["status"], "loading")
        self.assertEqual(state["selected"], "angkor")
        self.assertIsNone(state["loaded"])
        self.assertFalse(state["ready"])
        router.ready()
        self.assertEqual(router.get("/router")[1]["loaded"], "angkor")

    def test_stalled_load_returns_bounded_503_keeps_control_plane_live_and_stops_child(self):
        router = self.router(timeout=3)
        router.ready()
        start = time.monotonic()
        code, error = router.request("/v1/chat/completions", {"model": "virgo-coder3"})
        self.assertEqual(code, 503)
        self.assertEqual(error["error"]["code"], "model_loading")
        self.assertLess(time.monotonic() - start, 2)
        self.assertEqual(router.get("/live")[0], 200)
        state = router.get("/router")[1]
        self.assertEqual(state["selected"], "coder3")
        self.assertIsNone(state["loaded"])
        self.assertEqual(state["status"], "loading")
        router.until(lambda: router.get("/router")[1]["status"] == "failed")
        code, failed = router.get("/health")
        self.assertEqual(code, 503)
        self.assertIn("exceeded", failed["error"])
        self.assertIsNotNone(failed["exit_code"])
        self.assertEqual(failed["active"], 0)

    def test_failed_model_returns_exit_code_and_startup_output_without_looping_restarts(self):
        router = self.router()
        router.ready()
        code, error = router.request("/v1/chat/completions", {"model": "virgo-coder2"})
        self.assertEqual(code, 503)
        self.assertEqual(error["error"]["code"], "model_load_failed")
        self.assertIn("code 7", error["error"]["message"])
        state = router.get("/router")[1]
        self.assertIn("fake cannot allocate model memory", state["last_output"])
        router.request("/v1/chat/completions", {"model": "virgo-coder2"})
        self.assertEqual(sum("[router] loading coder2:" in line for line in router.logs), 1)
        self.assertEqual(router.get("/live")[0], 200)

    def test_successful_switch_preserves_payload_and_sse_and_emits_ingress_logs(self):
        router = self.router(coder3="ready", wait=3)
        router.ready()
        code, body = router.request("/v1/chat/completions", {"model": "virgo-coder3", "stream": True})
        self.assertEqual(code, 200)
        self.assertIn('"content": "virgo-coder3"', body)
        self.assertIn("[DONE]", body)
        router.until(lambda: router.get("/router")[1]["active"] == 0)
        self.assertEqual(router.get("/health")[1]["loaded"], "coder3")
        self.assertTrue(any("received POST /v1/chat/completions; selected=coder3" in line for line in router.logs))
        self.assertTrue(any("forwarding to ready model coder3" in line for line in router.logs))

    def test_same_model_concurrent_requests_share_one_load(self):
        router = self.router(coder="slow:0.7", wait=4, timeout=5)
        router.ready()
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            results = list(pool.map(lambda _: router.request("/v1/chat/completions", {"model": "virgo-coder"}), range(4)))
        self.assertTrue(all(code == 200 for code, _ in results))
        router.until(lambda: any("[router] loading coder:" in line for line in router.logs))
        self.assertEqual(sum("[router] loading coder:" in line for line in router.logs), 1)
        router.until(lambda: router.get("/router")[1]["active"] == 0)

    def test_different_model_waits_until_current_model_waiters_have_been_served(self):
        router = self.router(coder="slow:0.8", coder3="ready", wait=5, timeout=6)
        router.ready()
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            first = pool.submit(router.request, "/v1/chat/completions", {"model": "virgo-coder"})
            router.until(lambda: router.get("/router")[1]["selected"] == "coder")
            second = pool.submit(router.request, "/v1/chat/completions", {"model": "virgo-coder3"})
            self.assertEqual(first.result()[0], 200)
            self.assertEqual(second.result()[0], 200)
        self.assertEqual(router.get("/router")[1]["loaded"], "coder3")

    def test_queued_timeout_does_not_claim_the_requested_model_is_loading(self):
        router = self.router(coder="slow:2.0", coder3="ready", timeout=5)
        router.ready()
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            first = pool.submit(router.request, "/v1/chat/completions", {"model": "virgo-coder"})
            router.until(lambda: router.get("/router")[1]["selected"] == "coder")
            code, body = router.request("/v1/chat/completions", {"model": "virgo-coder3"})
            self.assertEqual(code, 503)
            self.assertEqual(body["error"]["code"], "model_busy")
            self.assertEqual(first.result()[0], 503)
        router.ready()
        self.assertEqual(router.get("/router")[1]["loaded"], "coder")
        self.assertFalse(any("[router] loading coder3:" in line for line in router.logs))

    def test_hf_download_progress_is_logged_with_its_total_size(self):
        tree = json.dumps([{"type": "file", "path": "model-3.gguf", "size": 30_000_000},
                           {"type": "file", "path": "mmproj-3.gguf", "size": 999},
                           {"type": "file", "path": "README.md", "size": 5}]).encode()

        class Api(http.server.BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_GET(self):
                self.send_response(200 if self.path.startswith("/api/models/download/tree/main") else 404)
                self.send_header("content-length", str(len(tree)))
                self.end_headers()
                self.wfile.write(tree)

        api = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Api)
        threading.Thread(target=api.serve_forever, daemon=True).start()
        self.addCleanup(api.shutdown)
        home = tempfile.mkdtemp()
        router = self.router(angkor="download:3", timeout=10, extra={
            "HOME": home, "ROUTER_PROGRESS_INTERVAL": "0.4", "HF_ENDPOINT": f"http://127.0.0.1:{api.server_port}"})
        router.until(lambda: any("still loading angkor" in line and "/0.0 GB" in line for line in router.logs), timeout=8)
        self.assertTrue(any("downloading" in line for line in router.get("/router")[1]["last_output"]))
        router.ready()

    def test_local_gguf_path_is_opened_with_m_and_a_missing_one_says_where_to_put_it(self):
        folder = tempfile.mkdtemp()
        gguf = os.path.join(folder, "model.gguf")
        with open(gguf, "w", encoding="utf-8") as out:
            out.write("ready")  # the fixture reads its behaviour from the "GGUF"
        router = self.router(coder=gguf, coder2=os.path.join(folder, "missing.gguf"), wait=3)
        router.ready()
        code, body = router.request("/v1/chat/completions", {"model": "virgo-coder"})
        self.assertEqual(code, 200)
        self.assertEqual(router.get("/router")[1]["loaded"], "coder")
        code, error = router.request("/v1/chat/completions", {"model": "virgo-coder2"})
        self.assertEqual(code, 503)
        self.assertEqual(error["error"]["code"], "model_load_failed")
        self.assertIn("isn't in the llama container", error["error"]["message"])
        self.assertIn("/root/.cache/llama.cpp/local/", error["error"]["message"])

    def test_initial_model_failure_does_not_kill_router_and_another_model_can_recover(self):
        router = self.router(angkor="crash", wait=3)
        router.until(lambda: router.get("/router")[1]["status"] == "failed")
        self.assertEqual(router.get("/live")[0], 200)
        self.assertEqual(router.get("/health")[0], 503)
        code, body = router.request("/v1/chat/completions", {"model": "virgo-coder"})
        self.assertEqual(code, 200)
        self.assertEqual(body["choices"][0]["message"]["content"], "virgo-coder")

    def test_diagnostic_command_reports_readiness_and_can_send_opt_in_inference(self):
        router = self.router(wait=3)
        router.ready()
        result = subprocess.run([sys.executable, str(ROOT / "serve/check_gpu.py"), "--router-url", router.url,
                                 "--api-url", router.url, "--inference"], capture_output=True, text=True,
                                env={**os.environ, "VIRGO_API_KEY": "fixture-secret"}, timeout=8)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("inference: HTTP 200", result.stdout)
        self.assertNotIn("fixture-secret", result.stdout)


if __name__ == "__main__":
    unittest.main()
