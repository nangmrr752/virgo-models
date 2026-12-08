# Train (and run) Virgo on your own GPU — Ubuntu

Works on a machine with an NVIDIA GPU, its driver (`nvidia-smi` works) and conda. An **RTX 4090 (24 GB)**
trains the **12B** in about 1–2 hours. The code is in **/opt/virgo-models**; trained models, logs and downloads go
in **/opt/virgo-data** (set `VIRGO_HOME` to change it).

## 1. Set up (once)
```bash
cd /opt && git clone https://github.com/nangmrr752/virgo-models    # not root? sudo chown "$USER" /opt/virgo-models after
bash /opt/virgo-models/scripts/local_setup.sh
```
It creates the conda environment `virgo`, installs PyTorch (CUDA 12.1) and the training packages, checks
the GPU, and asks for your Hugging Face token (write access) once. Accept the Gemma licenses on Hugging
Face first: [gemma-3-12b-it](https://huggingface.co/google/gemma-3-12b-it), [gemma-3-4b-it](https://huggingface.co/google/gemma-3-4b-it).

## 2. Train
```bash
tmux                                                          # keeps training going if you disconnect
bash /opt/virgo/virgo-models/scripts/train_local.sh bayon 27b  # → Virgo-1.0-Bayon (Gemma 3 27B, smarter than Angkor; ~3-5 h on a 4090)
bash /opt/virgo/virgo-models/scripts/train_local.sh angkor 12b    # → Virgo-1.0-Angkor-12B
bash /opt/virgo/virgo-models/scripts/train_local.sh hearing      # → Virgo-1.0-Angkor-Hearing: better Khmer hearing (all of Whisper, ~2-4 h; uploads only if its score improves)
bash /opt/virgo/virgo-models/scripts/train_local.sh voice bakong # → Virgo-Bakong-2.0-Voice: the live voice's own voice (used everywhere once it exists)
bash /opt/virgo/virgo-models/scripts/train_local.sh voice bayon  # → Virgo-1.0-Bayon-Voice: Bayon's own voice (used when VIRGO_MAIN=bayon)
bash /opt/virgo/virgo-models/scripts/train_local.sh voice        # → Virgo-1.0-Angkor-Voice: a steadier live voice (VoxCPM2 LoRA, ~1-2 h; not while another training runs)
```
Each run: pulls the latest code and data (plus the Gemma 27B examples if you made them), trains, scores
Virgo, and uploads the model privately to Hugging Face. Out of memory? add `--max-len 768`.
Leave tmux with **Ctrl+B, D**; come back with `tmux attach`. Watch the GPU: `watch -n 2 nvidia-smi`.

| Where | What |
|---|---|
| `/opt/virgo-data/out/<model>` | the trained model |
| `/opt/virgo-data/logs/` | full logs of every run (send the score part to Claude) |
| `/opt/virgo-data/hf-cache/` | downloaded base models (Gemma) |
| `/opt/virgo-models/env.sh` | `source /opt/virgo-models/env.sh` to work by hand in the right environment |

## Angkor-2.1: Angkor-2.0 trained on Virgo's data
Angkor-2.0 (what the llama service runs) is Gemma 4 26B A4B used as it comes: it never learned from `chat/data`.
This trains it, merges the result and makes the 4-bit GGUF that llama.cpp runs, then uploads it as **Angkor-2.1** (private):
```bash
bash /opt/virgo-models/scripts/train_local.sh angkor-2.1 --dry-run   # checks GPU, RAM and disk, prints the steps
bash /opt/virgo-models/scripts/train_local.sh angkor-2.1             # the real run (several hours)
```
Needs a 24 GB+ GPU, about 64 GB of RAM or swap for the merge, and about 130 GB of free disk. It ends with the line
to put in `.env` (`VIRGO_LLAMA_MODEL=<org>/Angkor-2.1:Q4_K_M`), plus `VIRGO_LLAMA_NAME=Angkor-2.1` so the website shows the new name; restart the llama service, then
`bash scripts/train_local.sh score`. The untrained Angkor-2.0 stays as it was, so switching back is one `.env` line.
`--export-only` redoes the merge, GGUF and upload from the last training. Nobody has run this end to end yet:
send the log from `/opt/virgo-data/logs/` if a step fails.

## 3. Run Virgo's server here (optional)
A 24 GB GPU runs the whole server (chat 12B, hearing, voice) at your own address:
```bash
source /opt/virgo-models/env.sh
read -rsp 'Hugging Face token: ' HF_TOKEN; printf '\n'
read -rsp 'Cloudflare Tunnel token: ' CF_TUNNEL_TOKEN; printf '\n'
read -rsp 'Virgo API key: ' VIRGO_API_KEY; printf '\n'
export HF_TOKEN CF_TUNNEL_TOKEN VIRGO_API_KEY
bash scripts/start_server.sh
```
Stop any Kaggle/Colab/RunPod server first (they share the tunnel). Virgo is online while this machine is.

## Serving the 27B Bayon

Bayon 27B needs about 17 GB in 4 bits. The server adds it next to Angkor only when it fits
(`serve/fit.py`): a second GPU, or one GPU of 40 GB or more. Otherwise it serves Angkor alone.
