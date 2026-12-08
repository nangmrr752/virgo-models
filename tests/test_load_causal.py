"""chat/virgo_chat.load_causal: which model class it tries, with stand-in torch/transformers modules (no weights).

The Gemma 4 case reproduces a real failure: a transformers that didn't know Gemma 4 fell through to the
Gemma 3 class, which crashed on Gemma 4's config instead of saying "update transformers"."""
import json
import pathlib
import sys
import tempfile
import types
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]


class Refuses(ValueError):
    pass


def fake_modules(known, tried):
    def cls(label, ok=False):
        class Model:
            @staticmethod
            def from_pretrained(name, **kw):
                tried.append(label)
                if ok:
                    return label
                raise Refuses(f"Unrecognized configuration class; The checkpoint's model type isn't supported ({label})")
        return Model

    tf = types.ModuleType("transformers")
    tf.__version__ = "0.test"
    tf.CONFIG_MAPPING = {k: None for k in known}
    tf.AutoModelForCausalLM = cls("causal")
    tf.AutoModelForImageTextToText = cls("image-text")
    tf.Gemma3ForConditionalGeneration = cls("gemma3", ok=True)
    tf.AutoTokenizer = tf.TextIteratorStreamer = object
    torch = types.ModuleType("torch")
    torch.inference_mode = lambda: (lambda f: f)
    return {"transformers": tf, "torch": torch}


class LoadCausalTest(unittest.TestCase):
    def load(self, model_type, known):
        tried = []
        saved = {k: sys.modules.get(k) for k in ("transformers", "torch", "virgo_chat")}
        sys.modules.update(fake_modules(known, tried))
        sys.modules.pop("virgo_chat", None)
        sys.path.insert(0, str(ROOT / "chat"))
        try:
            import virgo_chat
            with tempfile.TemporaryDirectory() as d:
                pathlib.Path(d, "config.json").write_text(json.dumps({"model_type": model_type}))
                try:
                    result = virgo_chat.load_causal(d)
                except SystemExit as stop:
                    result = f"exit: {stop}"
                except Refuses as err:
                    result = f"error: {err}"
        finally:
            sys.path.remove(str(ROOT / "chat"))
            for k, v in saved.items():
                if v is None:
                    sys.modules.pop(k, None)
                else:
                    sys.modules[k] = v
        return result, tried

    def test_unknown_gemma4_says_update_and_never_tries_gemma3(self):
        result, tried = self.load("gemma4", known=["gemma3", "gemma3_text"])
        self.assertTrue(result.startswith("exit: ❌ This transformers (0.test) doesn't know"), result)
        self.assertIn("'gemma4'", result)
        self.assertIn("pip install -U transformers", result)
        self.assertEqual(tried, [])  # stopped before loading anything

    def test_known_gemma4_never_falls_back_to_gemma3(self):
        result, tried = self.load("gemma4", known=["gemma3", "gemma4"])
        self.assertEqual(tried, ["causal", "image-text"])
        self.assertNotIn("gemma3", tried)
        self.assertTrue(result.startswith(("exit:", "error:")), result)

    def test_gemma3_still_falls_back_to_its_class(self):
        result, tried = self.load("gemma3", known=["gemma3"])
        self.assertEqual((result, tried), ("gemma3", ["causal", "image-text", "gemma3"]))


if __name__ == "__main__":
    unittest.main()
