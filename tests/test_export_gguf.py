"""scripts/export_gguf.py: the parts that run without a GPU, a model or the network."""
import pathlib
import subprocess
import sys
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import export_gguf  # noqa: E402


class ExportTest(unittest.TestCase):
    def test_requirements_never_touch_torch_or_transformers(self):
        with tempfile.TemporaryDirectory() as d:
            req = pathlib.Path(d, "requirements")
            req.mkdir()
            (req / "requirements-convert_legacy_llama.txt").write_text(
                "numpy~=1.26.4\nsentencepiece>=0.1.98,<0.3.0\ntransformers>=4.45.1,<5.0.0\ngguf>=0.1.0\nprotobuf>=4.21.0,<5.0.0\n")
            (req / "requirements-convert_hf_to_gguf.txt").write_text(
                "mistral-common>=1.8.3\n-r ./requirements-convert_legacy_llama.txt\n"
                "--extra-index-url https://download.pytorch.org/whl/cpu\ntorch~=2.6.0; platform_machine != \"s390x\"\n")
            self.assertEqual(export_gguf.convert_requirements(d),
                             ["mistral-common>=1.8.3", "sentencepiece>=0.1.98,<0.3.0", "protobuf>=4.21.0,<5.0.0"])

    def test_dry_run_prints_every_step(self):
        with tempfile.TemporaryDirectory() as d:
            out = subprocess.run(
                [sys.executable, str(ROOT / "scripts/export_gguf.py"), "--base", "google/gemma-4-26b-a4b-it",
                 "--adapter", f"{d}/Angkor-2.0-26B", "--name", "Angkor-2.0-26B", "--llama-cpp", f"{d}/llama.cpp", "--dry-run"],
                capture_output=True, text=True, check=True).stdout
        for step in ("git clone", "--target llama-quantize", "== Merge", "convert_hf_to_gguf.py", "--outtype bf16",
                     "llama-quantize", "Angkor-2.0-26B-Q4_K_M.gguf Q4_K_M", "== Upload",
                     "VIRGO_LLAMA_MODEL=<your org>/Angkor-2.0-26B:Q4_K_M"):
            self.assertIn(step, out)
        self.assertIn("~52 GB of RAM", out)
        self.assertFalse(pathlib.Path(d, "llama.cpp").exists())  # a dry run changes nothing


if __name__ == "__main__":
    unittest.main()
