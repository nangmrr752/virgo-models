"""Turns a trained LoRA adapter into a 4-bit GGUF that Virgo's llama.cpp service runs, and uploads it.

    python scripts/export_gguf.py --base google/gemma-4-26b-a4b-it --adapter <out>/Angkor-2.0-26B --name Angkor-2.0-26B
    python scripts/export_gguf.py ... --dry-run      # only prints the steps and the space they need

Steps:
1. Merge: the adapter is folded into the full base model on the CPU (bfloat16), so it doesn't depend on the
   GPU's size. Needs RAM of about twice the model's size in billions (26B → ~55 GB; swap helps).
2. Convert: llama.cpp's convert_hf_to_gguf.py writes a bfloat16 GGUF.
3. Quantize: llama.cpp's llama-quantize shrinks it to 4 bits (Q4_K_M by default, ~16 GB for 26B).
4. Upload: the GGUF goes to <VIRGO_HF_ORG or you>/<name> (private) with a model card.
Then in .env:  VIRGO_LLAMA_MODEL=<repo>:Q4_K_M  (docker/llama_router.py loads it with -hf).

llama.cpp is cloned (or updated) into --llama-cpp and only llama-quantize is built, on the CPU (needs cmake and
a C++ compiler: sudo apt install build-essential). The merged model and the bfloat16 GGUF are deleted at the end
unless --keep, since together they take about 4x the model's size in GB of disk.
"""
import argparse
import os
import re
import shutil
import subprocess
import sys

CARD = """---
license: apache-2.0
base_model: {base}
tags: [gguf, khmer, virgo, ksn, lora-merged]
language: [km, en]
---

# {name}

{base} fine-tuned on Virgo's chat data (English and Khmer) by KSN, merged and quantized to 4-bit GGUF
({quant}) for llama.cpp. Made with `scripts/train_angkor2.sh` in the virgo-models repository.

Use it in Virgo's `.env`: `VIRGO_LLAMA_MODEL={repo}:{quant}`
"""

# Packages the converter needs that Virgo's training environment already has (or must not be changed): never
# reinstalled from llama.cpp's requirement files, whose pins could replace the CUDA build of torch.
KEEP = {"torch", "transformers", "numpy", "gguf"}


def run(cmd, dry, **kw):
    print("+", " ".join(str(c) for c in cmd), flush=True)
    if not dry:
        subprocess.run([str(c) for c in cmd], check=True, **kw)


def convert_requirements(llama_dir):
    """The converter's requirements from llama.cpp's files, minus KEEP and pip options (index URLs)."""
    out, seen = [], set()

    def read(path):
        if path in seen or not os.path.exists(path):
            return
        seen.add(path)
        for line in open(path, encoding="utf-8"):
            line = line.split("#", 1)[0].strip()
            if not line:
                continue
            if line.startswith("-r "):
                read(os.path.normpath(os.path.join(os.path.dirname(path), line[3:].strip())))
                continue
            if line.startswith("-"):
                continue
            name = re.split(r"[<>=~!\[; ]", line, 1)[0].strip().lower().replace("_", "-")
            if name and name not in KEEP and line not in out:
                out.append(line)

    read(os.path.join(llama_dir, "requirements", "requirements-convert_hf_to_gguf.txt"))
    return out


def ensure_llama_cpp(llama_dir, dry):
    """llama.cpp's converter and llama-quantize, ready to use; returns the llama-quantize path."""
    if os.path.isdir(os.path.join(llama_dir, ".git")):
        run(["git", "-C", llama_dir, "pull", "-q", "--ff-only"], dry)
    else:
        run(["git", "clone", "-q", "--depth", "1", "https://github.com/ggml-org/llama.cpp", llama_dir], dry)
    reqs = [] if dry else convert_requirements(llama_dir)
    if reqs:
        run([sys.executable, "-m", "pip", "install", "-q", *reqs], dry)
    if not dry and not shutil.which("cmake"):
        run([sys.executable, "-m", "pip", "install", "-q", "cmake"], dry)
    if not dry and not (shutil.which("c++") or shutil.which("g++")):
        sys.exit("❌ No C++ compiler to build llama-quantize. Install one: sudo apt install build-essential")
    build = os.path.join(llama_dir, "build")
    run(["cmake", "-S", llama_dir, "-B", build, "-DGGML_CUDA=OFF", "-DLLAMA_CURL=OFF", "-DCMAKE_BUILD_TYPE=Release"], dry,
        stdout=subprocess.DEVNULL)
    run(["cmake", "--build", build, "--target", "llama-quantize", "-j", str(os.cpu_count() or 4)], dry,
        stdout=subprocess.DEVNULL)
    return os.path.join(build, "bin", "llama-quantize")


def merge(base, adapter, out, dry):
    """The adapter folded into a bfloat16 copy of the base, on the CPU, saved as a normal model folder."""
    print(f"== Merge {adapter} into {base} (CPU) → {out}", flush=True)
    if dry:
        return
    import torch
    from peft import PeftModel
    from transformers import AutoTokenizer

    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "chat"))
    from virgo_chat import load_causal

    model = load_causal(base, dtype=torch.bfloat16, device_map={"": "cpu"}, low_cpu_mem_usage=True)
    model = PeftModel.from_pretrained(model, adapter).merge_and_unload()
    model.save_pretrained(out, safe_serialization=True, max_shard_size="5GB")
    AutoTokenizer.from_pretrained(adapter).save_pretrained(out)
    # The chat template and processor files (Gemma's image+text models need them to convert).
    from huggingface_hub import snapshot_download

    snapshot_download(base, local_dir=out, allow_patterns=["*.jinja", "chat_template*", "processor_config.json",
                                                           "preprocessor_config.json", "generation_config.json"])


def upload(repo, gguf, card, dry):
    print(f"== Upload {os.path.basename(gguf)} → https://huggingface.co/{repo} (private)", flush=True)
    if dry:
        return
    from huggingface_hub import HfApi

    api = HfApi()
    api.create_repo(repo, private=True, exist_ok=True)
    api.upload_file(path_or_fileobj=card.encode(), path_in_repo="README.md", repo_id=repo, commit_message="Model card")
    api.upload_file(path_or_fileobj=gguf, path_in_repo=os.path.basename(gguf), repo_id=repo,
                    commit_message=os.path.basename(gguf))


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--base", required=True, help="the base model the adapter was trained on")
    p.add_argument("--adapter", required=True, help="the adapter folder (chat/train.py's --out)")
    p.add_argument("--name", required=True, help="Virgo's name for the model, e.g. Angkor-2.0-26B (scripts/names.py)")
    p.add_argument("--work", help="folder for the big temporary files (default: next to the adapter)")
    p.add_argument("--llama-cpp", default=os.path.join(os.environ.get("VIRGO_HOME", "."), "llama.cpp"))
    p.add_argument("--quant", default="Q4_K_M", help="llama.cpp quantization (Q4_K_M ~ the 4-bit size Virgo runs now)")
    p.add_argument("--repo", help="Hugging Face repo to upload to (default: scripts/names.py resolve <name>)")
    p.add_argument("--no-upload", action="store_true")
    p.add_argument("--keep", action="store_true", help="keep the merged model and the bfloat16 GGUF")
    p.add_argument("--dry-run", action="store_true", help="only print the steps")
    a = p.parse_args()

    work = a.work or os.path.dirname(os.path.abspath(a.adapter))
    merged = os.path.join(work, f"{a.name}-merged")
    f16 = os.path.join(work, f"{a.name}-BF16.gguf")
    final = os.path.join(work, f"{a.name}-{a.quant}.gguf")
    size = max([int(n) for n in re.findall(r"(\d+)b", a.base.split("/")[-1].lower())] or [0])
    if size:
        print(f"Space for a {size}B model: ~{size * 2} GB of RAM to merge, ~{size * 2 * 2 + size // 2 + 2} GB of disk "
              f"in {work} while it runs, ~{size // 2 + 2} GB after.")
    if a.dry_run:
        print("(dry run: nothing is done)")
    else:
        os.makedirs(work, exist_ok=True)

    quantize = ensure_llama_cpp(a.llama_cpp, a.dry_run)
    merge(a.base, a.adapter, merged, a.dry_run)
    print("== Convert to GGUF (bfloat16)", flush=True)
    run([sys.executable, os.path.join(a.llama_cpp, "convert_hf_to_gguf.py"), merged, "--outtype", "bf16", "--outfile", f16],
        a.dry_run)
    print(f"== Quantize to {a.quant}", flush=True)
    run([quantize, f16, final, a.quant], a.dry_run)
    if not a.keep:
        print("== Remove the temporary merged model and bfloat16 GGUF", flush=True)
        if not a.dry_run:
            shutil.rmtree(merged, ignore_errors=True)
            if os.path.exists(f16):
                os.remove(f16)
    if a.no_upload:
        print(f"✅ {final}  (not uploaded)")
        return
    if a.repo:
        repo = a.repo
    elif a.dry_run:
        repo = f"<your org>/{a.name}"
    else:
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        from names import resolve

        repo = resolve(a.name)
    upload(repo, final, CARD.format(base=a.base, name=a.name, quant=a.quant, repo=repo), a.dry_run)
    print(f"✅ {a.name}: https://huggingface.co/{repo}\n   .env:  VIRGO_LLAMA_MODEL={repo}:{a.quant}")


if __name__ == "__main__":
    main()
