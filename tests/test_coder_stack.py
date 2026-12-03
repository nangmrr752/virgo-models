"""The coding-only stack (docker-compose.coder.yml): no Angkor, friendly model names, /v1/models, API key."""
import json
import unittest
import urllib.error
import urllib.request

from test_llama_router import Router

KEY = "coder-fixture-key"
SLOTS = {"CODER_ALIASES": "qwen3.6,qwen", "CODER2_ALIASES": "glm-5.3,glm",
         "CODER3_ALIASES": "deepseek-v4-pro,deepseek", "CODER4_ALIASES": "kimi-k3,kimi"}


class CoderStackTests(unittest.TestCase):
    def router(self, **extra):
        # No ANGKOR_MODEL: only the four coding slots, as docker-compose.coder.yml runs it.
        router = Router(angkor="", coder="ready", coder2="ready", coder3="ready", wait=4, timeout=6,
                        extra={"CODER4_MODEL": "ready", **SLOTS, **extra})
        self.addCleanup(router.close)
        return router

    def call(self, router, path, body=None, key=None):
        headers = {"content-type": "application/json"}
        if key:
            headers["authorization"] = "Bearer " + key
        req = urllib.request.Request(router.url + path, data=json.dumps(body).encode() if body else None, headers=headers)
        try:
            response = urllib.request.urlopen(req, timeout=8)
        except urllib.error.HTTPError as err:
            response = err
        with response:
            return response.code, json.loads(response.read() or b"{}")

    def test_first_coding_model_is_the_default_without_angkor(self):
        router = self.router()
        router.ready()
        self.assertEqual(router.get("/health")[1]["loaded"], "coder")
        self.assertNotIn("angkor", router.get("/router")[1]["models"])
        code, body = router.request("/v1/chat/completions", {"model": "something-else"})
        self.assertEqual(code, 200)
        self.assertEqual(router.get("/health")[1]["loaded"], "coder")

    def test_coding_tools_pick_models_by_name(self):
        router = self.router()
        router.ready()
        for name, slot in (("kimi-k3", "coder4"), ("GLM-5.3", "coder2"), ("deepseek", "coder3"), ("qwen3.6", "coder")):
            code, body = router.request("/v1/chat/completions", {"model": name})
            self.assertEqual(code, 200, router.logs)
            router.until(lambda: router.get("/router")[1]["active"] == 0)
            self.assertEqual(router.get("/health")[1]["loaded"], slot, name)

    def test_model_list_names_every_slot_not_only_the_loaded_one(self):
        router = self.router()
        code, body = router.get("/v1/models")
        self.assertEqual(code, 200)
        self.assertEqual([m["id"] for m in body["data"]], ["qwen3.6", "glm-5.3", "deepseek-v4-pro", "kimi-k3"])

    def test_api_key_is_required_except_for_liveness_and_health(self):
        router = self.router(ROUTER_API_KEY=KEY)
        router.ready()
        self.assertEqual(self.call(router, "/v1/models")[0], 401)
        self.assertEqual(self.call(router, "/v1/models", key="wrong")[0], 401)
        self.assertEqual(self.call(router, "/v1/chat/completions", {"model": "kimi-k3"})[0], 401)
        self.assertEqual(self.call(router, "/router")[0], 401)
        self.assertEqual(self.call(router, "/live")[0], 200)
        self.assertEqual(self.call(router, "/health")[0], 200)
        code, body = self.call(router, "/v1/chat/completions", {"model": "kimi-k3"}, key=KEY)
        self.assertEqual(code, 200)
        self.assertFalse(any(KEY in line for line in router.logs))
        # Nothing was loaded for the refused request.
        self.assertEqual(sum("[router] loading coder4:" in line for line in router.logs), 1)


if __name__ == "__main__":
    unittest.main()
