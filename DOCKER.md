# Virgo with Docker Compose (your own GPU server)

The containers: **virgo** (the Virgo server on your GPU: hearing, voice, live voice and the API), **llama**
(llama.cpp, the chat models) and **tunnel** (Cloudflare Tunnel, so the website reaches it at your address, e.g.
virgo.example.com). They restart by themselves, also after a reboot.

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

## Start (chat through llama.cpp)

Three containers: **virgo** (hearing, voice, live voice and the API), **llama** (llama.cpp: Angkor-2.0, and
Bayon-2.0 / the coding model on demand) and **tunnel** (Cloudflare Tunnel). `.env.example` is already set up
for this; only the three keys need filling in.

1. **Check the server** (once):
   ```bash
   nvidia-smi                      # the driver version picks VIRGO_LLAMA_CUDA: 535 → 12.2.2, 550+ → 12.4.1
   df -h /opt/virgo                # ~35 GB for Angkor-2.0 + Bayon-2.0, ~23 GB more for the coder, plus the voice and ears (~15 GB)
   free -h                         # ~64 GB RAM: what doesn't fit on the GPU stays in RAM
   ```
2. **Get the code** on `main` (a server left on an old `claude/...` branch can't `git pull`):
   ```bash
   cd /opt/virgo/virgo-models
   git checkout main && git pull --ff-only origin main
   ```
3. **Settings**: copy the example and fill in `HF_TOKEN`, `CF_TUNNEL_TOKEN` and `VIRGO_API_KEY`. With an older
   `.env`, compare it with `.env.example` (`diff .env .env.example`); it needs at least `COMPOSE_PROFILES=llama`,
   `VIRGO_LLAMA_URL=http://llama:8080`, `VIRGO_BAYON_MODEL` (for Bayon-2.0) and `VIRGO_LLAMA_LOAD_TIMEOUT=3600`.
   ```bash
   cp .env.example .env && nano .env
   docker compose config --services   # should list virgo, tunnel and llama
   ```
4. **Start**:
   ```bash
   docker compose up -d --build
   docker compose logs -f virgo llama
   ```
   virgo starts first ("✅ Chat through llama.cpp at http://llama:8080", then "✅ Virgo server is live"); llama
   waits for it, so the voice and ears get their GPU memory first. llama then downloads Angkor-2.0 (~16 GB) the
   first time: the log shows `[router] still loading angkor (…); downloading: 6.2/16.0 GB at 68 MB/s` and
   finally `[router] angkor ready in …s`.
5. **Check it**:
   ```bash
   docker compose exec -T virgo python /virgo/serve/check_gpu.py                                   # router: ready, loaded angkor
   docker compose exec -T virgo python /virgo/serve/check_gpu.py --inference --model virgo-1.0-angkor
   ```
6. **Download Bayon-2.0 ahead of time** (optional; else the first person who picks Bayon waits for ~19 GB):
   ```bash
   docker compose exec -T virgo python /virgo/serve/check_gpu.py --inference --model virgo-1.0-bayon
   docker compose logs -f llama      # repeat the command above once it says "bayon ready"
   ```
   A 503 `model_loading` here is expected while it downloads; the download goes on in the background.
   Angkor-2.0 comes back after `VIRGO_BAYON_IDLE` seconds (600) without Bayon questions.

In Cloudflare (Zero Trust → Networks → Tunnels → your tunnel → Public Hostname), point your address
(e.g. virgo.example.com) to `http://127.0.0.1:8088`. Use `127.0.0.1`, not `localhost` (that can mean IPv6).
Another port: set `VIRGO_PORT` in `.env` and change the route to match.

Later starts are quick: the models are kept in `/opt/virgo/hf-cache` (Hugging Face), `/opt/virgo/llama-cache`
(Docker Hub) and `/opt/virgo/docker` (voice, ears, caches).

- Update (keeps `.env` and the models): `git pull --ff-only origin main && docker compose up -d --build`
- Stop: `docker compose down`
- Stop any other Virgo server (RunPod, Kaggle, `start_server.sh`) that uses the same tunnel token.
- Don't train while it runs: the server uses the GPU.
- Without llama.cpp (Angkor-1.0 / Bayon-1.0 loaded by the virgo container): comment out `COMPOSE_PROFILES` and
  `VIRGO_LLAMA_URL` in `.env`. Then `VIRGO_MAIN=bayon` runs Bayon-1.0 instead of Angkor-1.0; both together need
  a second GPU or 40 GB+.

### When something goes wrong

| What you see | What it means / what to do |
|---|---|
| Chat answers late, llama log says `still loading bayon …; downloading: …` | First download of that model; wait. The chat asks again by itself. |
| `still loading …; last output: …` for many minutes, no `downloading` | Downloaded, now loading into GPU/RAM, or stuck: check `nvidia-smi`, `free -h` and `docker compose logs llama`. |
| `load failed: … exceeded 3600s` | Slow download: raise `VIRGO_LLAMA_LOAD_TIMEOUT`; the next request resumes the download. |
| `llama-server exited with code …` | Usually out of memory: lower `VIRGO_*_CTX`, add `--n-cpu-moe 8` to `VIRGO_LLAMA_ARGS` / `VIRGO_BAYON_ARGS`, or `USE_VIRGO_VOICE=0`. |
| `CUDA driver version is insufficient` in the llama log | `VIRGO_LLAMA_CUDA` too new for the driver: 12.2.2 for driver 535, then `docker compose build llama`. |
| `load failed: … isn't in the llama container` | A local GGUF path the container can't see: move the file under `/opt/virgo/llama-cache` (see "Coding models"). |
| `docker compose config --services` has no `llama` | `COMPOSE_PROFILES=llama` is missing from `.env`. |
| Website: "Tool calling needs the llama.cpp models" | `VIRGO_LLAMA_URL` is missing from `.env`; `docker compose up -d virgo`. |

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

A GGUF you already have works too (any slot, also Angkor or Bayon). Put it in the host's model folder and give
its path inside the llama container, where `/opt/virgo/llama-cache` is `/root/.cache/llama.cpp`:

```bash
mkdir -p /opt/virgo/llama-cache/local && mv my-model-Q4_K_M.gguf /opt/virgo/llama-cache/local/
# .env: VIRGO_CODER2_MODEL=/root/.cache/llama.cpp/local/my-model-Q4_K_M.gguf
docker compose up -d llama virgo
```

A path outside that folder (e.g. `/opt/virgo/...` on the host) isn't visible in the container: the load fails and
the error says where to put the file. For a split model, give the first part (`…-00001-of-0000N.gguf`).

To download a model ahead of time instead of on the first Coder request:

```bash
docker compose exec -T virgo python /virgo/serve/check_gpu.py --inference --model virgo-coder
```

## GPU model readiness and stalled Coder requests

The router now listens on port 8080 while the initial model loads. Its endpoints have separate meanings:

- `/live` checks that the router is answering; it does not require a loaded model.
- `/health` returns 200 only for a ready model, otherwise 503 with JSON status.
- `/router` returns 200 with diagnostic JSON. `selected` is the requested slot; `loaded` is null until readiness succeeds. `status`, `loading_seconds`, `exit_code`, `error`, and `last_output` explain loading or failure. `active: 0` alone does not establish readiness.

Model loading happens in a background thread. Requests wait at most `VIRGO_LLAMA_WAIT_TIMEOUT` seconds (default 90) before returning a retryable JSON 503. A load already in progress continues after its request returns; a request queued behind another model must be retried. `VIRGO_LLAMA_LOAD_TIMEOUT` (3600 seconds in docker-compose.yml) includes first-time downloads and stops a loader that never becomes ready. Startup progress is logged every 30 seconds, including how far a Hugging Face download has got. A failed model has a 30-second retry cooldown, so repeated requests do not continuously restart it. Other configured models can still be requested after a failure.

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
