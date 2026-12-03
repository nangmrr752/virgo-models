# Virgo with Docker Compose (your own GPU server)

Two containers: **virgo** (the Virgo server on your GPU: chat, hearing, voice, live voice) and
**tunnel** (Cloudflare Tunnel, so the website reaches it at your address, e.g. virgo.example.com).
Both restart by themselves, also after a reboot.

## Once: Docker with GPU access

```bash
curl -fsSL https://get.docker.com | sh
# NVIDIA Container Toolkit (lets containers use the GPU)
curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey | gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
curl -fsSL https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list \
  | sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#' \
  > /etc/apt/sources.list.d/nvidia-container-toolkit.list
apt-get update && apt-get install -y nvidia-container-toolkit
nvidia-ctk runtime configure --runtime=docker && systemctl restart docker
docker run --rm --gpus all ubuntu nvidia-smi   # should show your GPU
```

## Start

```bash
cd /opt/virgo/virgo-models && git pull
cp .env.example .env && nano .env      # HF_TOKEN, CF_TUNNEL_TOKEN, VIRGO_API_KEY
docker compose up -d --build
docker compose logs -f virgo           # wait for "✅ Virgo server is live"
curl -m 10 -s 127.0.0.1:8088/v1/models # answers once it's live
```

In Cloudflare (Zero Trust → Networks → Tunnels → your tunnel → Public Hostname), point your address
(e.g. virgo.example.com) to `http://127.0.0.1:8088`. Use `127.0.0.1`, not `localhost` (that can mean IPv6).
Another port: set `VIRGO_PORT` in `.env` and change the route to match.

The first start downloads the models and sets up the voice (a while); later starts are quick, since
everything is kept in `/opt/virgo/docker`.

- Update: `git pull && docker compose up -d --build`
- Stop: `docker compose down`
- Stop any other Virgo server (RunPod, Kaggle, `start_server.sh`) that uses the same tunnel token.
- Don't train while it runs: the server uses the GPU.
- On one 24 GB GPU it serves Angkor, hearing and voice. For Bayon (smarter) instead, add `VIRGO_MAIN=bayon` to `.env`
  and run `docker compose up -d`: the website then offers Bayon in chat and live voice. Both together need a
  second GPU or 40 GB+.

## Coding models from Docker Hub

To run only the coding models, without Virgo's chat, voice and hearing models and nothing from Hugging Face,
use the separate coding stack in [CODER.md](CODER.md).

Virgo Coder's models come from Docker Hub's `ai/` models, not Hugging Face. In `.env`, a model written
`docker:ai/<model>:<tag>` is pulled by the llama service itself: every part of a split model, each checked
against its sha256 digest, and an interrupted download resumes on the next request. They are kept in
`${VIRGO_LLAMA_CACHE:-/opt/virgo/llama-cache}/docker`. Names without `docker:` are still Hugging Face repos
(Angkor-2.0 and Bayon-2.0 stay on Hugging Face).

| Coder slot | Model | Docker Hub | Size | Fits the 24 GB GPU server? |
|---|---|---|---|---|
| `virgo-coder` (on by default) | Qwen 3.6 35B-A3B | `ai/qwen3.6:35B-A3B-UD-Q4_K_M` | 23 GB | Yes |
| `virgo-coder2` | GLM-5.3 | `ai/glm-5.3:iq1_S` | 217 GB | No |
| `virgo-coder3` | DeepSeek V4 Pro | `ai/deepseek-v4-pro:0813-q4_K_XL` | 850 GB | No |
| `virgo-coder4` | Kimi K3 | `ai/kimi-k3:iq1_S` | 595 GB | No |

Slots 2-4 are off until you set them (see `.env.example`). llama.cpp needs roughly a model's size in RAM + GPU
memory, and that much free disk; the switcher refuses to start a download that the disk can't hold. Turn them on
only on a server that big. Their first download can take hours: raise `VIRGO_LLAMA_LOAD_TIMEOUT` to cover it
(a timed-out download resumes where it stopped on the next request).

Docker Hub limits anonymous pulls per IP address. If the log says the rate limit was reached, add a free
account's read-only access token to `.env` as `DOCKER_HUB_USERNAME` and `DOCKER_HUB_TOKEN`.

To download a model ahead of time instead of on the first Coder request:

```bash
docker compose exec -T virgo python /virgo/serve/check_gpu.py --inference --model virgo-coder
```

## GPU model readiness and stalled Coder requests

The router now listens on port 8080 while the initial model loads. Its endpoints have separate meanings:

- `/live` checks that the router is answering; it does not require a loaded model.
- `/health` returns 200 only for a ready model, otherwise 503 with JSON status.
- `/router` returns 200 with diagnostic JSON. `selected` is the requested slot; `loaded` is null until readiness succeeds. `status`, `loading_seconds`, `exit_code`, `error`, and `last_output` explain loading or failure. `active: 0` alone does not establish readiness.

Model loading happens in a background thread. Requests wait at most `VIRGO_LLAMA_WAIT_TIMEOUT` seconds (default 90) before returning a retryable JSON 503. A load already in progress continues after its request returns; a request queued behind another model must be retried. `VIRGO_LLAMA_LOAD_TIMEOUT` (default 1800 seconds) includes first-time downloads and stops a loader that never becomes ready. Startup progress is logged every 30 seconds. A failed model has a 30-second retry cooldown, so repeated requests do not continuously restart it. Other configured models can still be requested after a failure.

Update an existing GPU deployment from the model-server repository. Keep your existing `.env` and model-cache volumes:

```bash
cd /opt/virgo/virgo-models
git pull --ff-only
docker compose up -d --build --force-recreate virgo llama
```

Run the diagnostic command without heredocs or manually copying API keys:

```bash
docker compose exec -T virgo python /virgo/serve/check_gpu.py
```

For a real inference test through Virgo's authenticated API, explicitly select the coding model. This can switch the loaded model and download its weights on first use:

```bash
docker compose exec -T virgo python /virgo/serve/check_gpu.py --inference --model virgo-coder
# Or use --model virgo-coder2 / virgo-coder3 / virgo-coder4.
docker compose logs --tail=100 -f virgo llama
```

The diagnostic reads `VIRGO_API_KEY` inside the container. A 503 while loading is not successful inference: wait for `status: ready` and `loaded: coder`, then retry the task or inference check. A failed status includes the loader exit code and recent startup output. A 503 after the loading deadline cannot establish whether the machine has enough RAM/VRAM or whether a download is stalled; inspect those diagnostics and the host's `free -h` / `nvidia-smi` output. Increasing the timeout only allows more time; it does not fix insufficient memory or broken download access.

Logs now distinguish `[coder] received /v1/chat/completions`, `[router] received POST ...`, and `[router] forwarding to ready model ...`. These establish how far a request travelled without logging its prompt or authorization header. API 503 responses preserve the router's `Retry-After` header. `/v1/models` remains a catalog and does not establish inference readiness.

CPU-only regression tests use local HTTP servers and a tiny subprocess fixture. No CUDA, GPU model download, or paid provider is needed:

```bash
python3 -m unittest discover -s tests -v
```
