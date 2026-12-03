"""Exercise the real Coder proxy function without importing GPU-only API dependencies."""
import ast
import contextlib
import io
import os
import pathlib
import unittest
import urllib.error
from unittest.mock import patch

ROOT = pathlib.Path(__file__).resolve().parents[1]


class Response:
    def __init__(self, body, status_code=200, media_type=None, headers=None):
        self.body, self.status_code, self.headers = body, status_code, headers or {}


def proxy_function():
    tree = ast.parse((ROOT / "serve/app.py").read_text())
    function = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "chat_completions")
    function.decorator_list = []
    scope = {"os": os, "json": __import__("json"), "Body": lambda *args, **kwargs: None,
             "llama_coder": lambda: True, "llama_coder2": lambda: True, "llama_coder3": lambda: True, "llama_coder4": lambda: True,
             "Response": Response}
    exec(compile(ast.Module(body=[function], type_ignores=[]), "serve/app.py", "exec"), scope)
    return scope["chat_completions"]


class CoderProxyTests(unittest.TestCase):
    def test_router_loading_error_and_retry_header_reach_the_coder_client(self):
        proxy = proxy_function()
        error = urllib.error.HTTPError("http://llama:8080/v1/chat/completions", 503, "Loading", {"retry-after": "30"}, io.BytesIO(b'{"error":{"code":"model_loading","message":"Background loading continues"}}'))
        output = io.StringIO()
        with patch.dict(os.environ, {"VIRGO_LLAMA_URL": "http://llama:8080"}), patch("urllib.request.urlopen", side_effect=error) as send, contextlib.redirect_stdout(output):
            result = proxy({"model": "virgo-coder3", "messages": [{"role": "user", "content": "private prompt"}]})
        self.assertEqual(result.status_code, 503)
        self.assertEqual(result.headers["retry-after"], "30")
        self.assertIn(b'model_loading', result.body)
        self.assertIn('selected=coder3', output.getvalue())
        self.assertNotIn('private prompt', output.getvalue())
        self.assertIn(b'"model": "coder3"', send.call_args.args[0].data)


if __name__ == "__main__":
    unittest.main()
