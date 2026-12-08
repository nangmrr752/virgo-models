"""Virgo 1.0 chat model: loads the base model and (if present) the Virgo LoRA adapter."""
import json
import os
import re

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, TextIteratorStreamer

SYSTEM_TEMPLATE = (
    "You are Virgo, an AI assistant made by KSN (model: {name}). You are friendly, clear and honest. "
    "Reply in the user's language: Khmer (in Khmer script) when they write Khmer, English when they write English, "
    "and the same for any other language (Thai, Chinese, French...). "
    "Keep answers short unless asked for more. Say so when you are not sure."
)
SYSTEM = SYSTEM_TEMPLATE.format(name="Angkor-1.0")


def system_for(name):
    """Virgo's instructions naming the model that answers (Angkor-1.0, Bayon-1.0)."""
    return SYSTEM_TEMPLATE.format(name=name or "Angkor-1.0")


DEFAULT_BASE = "google/gemma-3-4b-it"
BIG = re.compile(r"(\d+)b", re.I)
# A message in plain English: Latin letters, digits, punctuation and emoji, no other script.
ENGLISH = re.compile(r"[\x00-\x7f\u2000-\u206f\u2190-\u2bff\U0001f000-\U0001faff\u00a0-\u00bf]*")


def adapter_base(adapter):
    """The base model a Virgo adapter was trained on (from its adapter_config.json)."""
    try:
        with open(os.path.join(adapter, "adapter_config.json"), encoding="utf-8") as f:
            return json.load(f).get("base_model_name_or_path")
    except (OSError, TypeError, ValueError):
        return None


def full_model(folder):
    """True for a folder holding a whole model (e.g. trained on a TPU, chat/train_tpu_kaggle.ipynb)
    rather than a LoRA adapter."""
    return bool(folder) and os.path.isdir(folder) and not os.path.exists(os.path.join(folder, "adapter_config.json")) \
        and os.path.exists(os.path.join(folder, "config.json"))


def turns(history):
    """The conversation as alternating user/assistant turns, ready for a chat template. Gemma needs the
    turns to alternate: back-to-back turns from the same side (an interrupted or failed answer in realtime
    voice) are joined, empty ones dropped, and the conversation starts with the user."""
    msgs = []
    for m in history:
        content = str(m.get("content") or "").strip()
        if m.get("role") not in ("user", "assistant") or not content:
            continue
        if msgs and msgs[-1]["role"] == m["role"]:
            msgs[-1] = {"role": m["role"], "content": f"{msgs[-1]['content']}\n\n{content}"}
        else:
            msgs.append({"role": m["role"], "content": content})
    while msgs and msgs[0]["role"] != "user":
        msgs.pop(0)
    # Virgo learned mostly from Khmer, and on Cambodian topics ("a trip to Siem Reap") it can drift into
    # Khmer when asked in English: a reminder right next to an English question keeps the answer English.
    if msgs and msgs[-1]["role"] == "user" and ENGLISH.fullmatch(msgs[-1]["content"]) and re.search(r"[A-Za-z]{3}", msgs[-1]["content"]):
        msgs[-1] = {**msgs[-1], "content": f"{msgs[-1]['content']}\n\n(Reply in English, unless I asked for another language.)"}
    return msgs


def model_type(name):
    """The model_type in a model's config.json (a local folder or a Hugging Face repo), or "" if unreadable."""
    try:
        path = os.path.join(name, "config.json")
        if not os.path.isfile(path):
            from huggingface_hub import hf_hub_download

            path = hf_hub_download(name, "config.json")
        with open(path, encoding="utf-8") as f:
            return str(json.load(f).get("model_type", ""))
    except Exception:
        return ""


def load_causal(name, **kwargs):
    """A chat model by name. Gemma 3 (4B and up) and Gemma 4 are image+text models: they load with the
    image-text class when the text-only one refuses them."""
    import transformers
    from transformers import AutoModelForCausalLM

    kind = model_type(name)
    known = getattr(getattr(transformers, "CONFIG_MAPPING", None), "keys", lambda: None)()
    if kind and known is not None and kind not in known:
        raise SystemExit(f"❌ This transformers ({transformers.__version__}) doesn't know {name} (model type {kind!r}) "
                         "yet. Newer models like Gemma 4 need a newer one: python -m pip install -U transformers peft accelerate")
    try:
        return AutoModelForCausalLM.from_pretrained(name, **kwargs)
    except ValueError as err:
        first = err
    try:
        from transformers import AutoModelForImageTextToText

        return AutoModelForImageTextToText.from_pretrained(name, **kwargs)
    except (ImportError, ValueError):
        pass
    if kind in ("gemma3", ""):  # older transformers without the image-text auto class; never for other models
        try:
            from transformers import Gemma3ForConditionalGeneration

            return Gemma3ForConditionalGeneration.from_pretrained(name, **kwargs)
        except (ImportError, ValueError):
            pass
    if "does not recognize this architecture" in str(first) or "model type" in str(first):
        raise SystemExit(f"❌ This transformers ({transformers.__version__}) doesn't know {name} yet "
                         "(newer models like Gemma 4 need a newer one): python -m pip install -U transformers peft accelerate") from first
    raise first


def wants_4bit(base):
    """12B and bigger load in 4 bits on a GPU, so Angkor-1.0-12B fits a free 16 GB T4."""
    flag = os.environ.get("VIRGO_4BIT")
    if flag is not None:
        return flag == "1"
    if os.path.isdir(base):  # a local whole model: judge by the size of its weights (12B in bf16 ≈ 24 GB)
        size = sum(os.path.getsize(os.path.join(base, f)) for f in os.listdir(base) if f.endswith(".safetensors"))
        return torch.cuda.is_available() and size > 16e9
    sizes = [int(n) for n in BIG.findall(base.split("/")[-1])]
    return torch.cuda.is_available() and bool(sizes) and max(sizes) >= 12


class VirgoChat:
    def __init__(self, base=None, adapter=None, gpu=0, name=None):
        """gpu: which GPU to use when there are several (the server can run two Virgo models).
        name: the model's name Virgo gives when asked (Bayon-1.0), default Angkor-1.0."""
        self.system = system_for(name)
        if full_model(adapter):  # a whole model, not an adapter: load it as the base
            base, adapter = adapter, None
        base = base or adapter_base(adapter) or DEFAULT_BASE
        self.device = f"cuda:{gpu}" if torch.cuda.is_available() else "cpu"
        self.tok = AutoTokenizer.from_pretrained(adapter or base)
        # Gemma must not run in float16 (its numbers overflow and generation crashes), so bfloat16 on
        # every GPU that torch can run it on, a T4 included (emulated there).
        dtype = (torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float32) if self.device.startswith("cuda") else torch.float32
        kwargs = {"dtype": dtype}
        # VIRGO_CHAT_4BIT=1: 4 bits for smaller models too (leaves GPU room for Virgo's voice on one T4).
        four_bit = wants_4bit(base) or os.environ.get("VIRGO_CHAT_4BIT") == "1"
        if four_bit:
            from transformers import BitsAndBytesConfig

            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=dtype)
            kwargs["device_map"] = {"": gpu}
        model = load_causal(base, **kwargs)
        if adapter:
            from peft import PeftModel

            model = PeftModel.from_pretrained(model, adapter)
        self.model = (model if four_bit else model.to(self.device)).eval()
        self.gemma = "gemma" in base.lower() or "gemma" in str(getattr(model.config, "model_type", "")).lower()
        self.base = base
        print(f"Virgo chat: {base}{' (4-bit)' if four_bit else ''}{' + ' + adapter if adapter else ''}")

    def _prompt(self, history, system=None):
        system = system or self.system
        msgs = turns(history)
        if self.gemma and msgs:  # Gemma has no system role
            msgs = [{**msgs[0], "content": f"{system}\n\n{msgs[0]['content']}"}] + msgs[1:]
        else:
            msgs = [{"role": "system", "content": system}] + msgs
        # Newer transformers return a dict (input_ids + attention_mask); older ones a tensor.
        out = self.tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt", return_dict=True)
        return {k: v.to(self.device) for k, v in out.items()}

    @torch.inference_mode()
    def reply(self, history, max_new_tokens=512, temperature=0.7):
        inputs = self._prompt(history)
        sampling = {"do_sample": True, "temperature": temperature, "top_p": 0.9} if temperature > 0 else {"do_sample": False}
        out = self.model.generate(**inputs, max_new_tokens=max_new_tokens, **sampling)
        return self.tok.decode(out[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()

    def stream(self, history, max_new_tokens=512, temperature=0.7, system=None):
        """Yields the reply piece by piece (used by the realtime voice so it can speak early)."""
        from threading import Thread

        inputs = self._prompt(history, system)
        streamer = TextIteratorStreamer(self.tok, skip_prompt=True, skip_special_tokens=True)
        sampling = {"do_sample": True, "temperature": temperature, "top_p": 0.9} if temperature > 0 else {"do_sample": False}
        Thread(target=self.model.generate, kwargs=dict(**inputs, max_new_tokens=max_new_tokens, streamer=streamer, **sampling)).start()
        yield from streamer
