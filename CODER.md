# Coding models only (Docker Hub)

`docker-compose.coder.yml` runs only the coding models, all pulled from Docker Hub's `ai/` models.
It downloads nothing from Hugging Face and none of Virgo's chat, voice or hearing models. It's separate
from the Virgo website stack (`docker-compose.yml`, see DOCKER.md), which stays as it is.

| Model name for tools | Model | Docker Hub | Size | Fits a 24 GB GPU? |
|---|---|---|---|---|
| `qwen3.6` (on by default) | Qwen 3.6 35B-A3B | `ai/qwen3.6:35B-A3B-UD-Q4_K_M` | 23 GB | Yes |
| `glm-5.3` | GLM-5.3 | `ai/glm-5.3:iq1_S` | 217 GB | No |
| `deepseek-v4-pro` | DeepSeek V4 Pro | `ai/deepseek-v4-pro:0813-q4_K_XL` | 850 GB | No |
| `kimi-k3` | Kimi K3 | `ai/kimi-k3:iq1_S` | 595 GB | No |

Only one model is on the GPU at a time. A request for another model loads it (and downloads it the first
time); Qwen 3.6 comes back after `CODER_IDLE` seconds (default 600) without requests for the other one.
GLM, DeepSeek and Kimi are off until you set them in `.env.coder`: each needs about its size in RAM + GPU
memory, and that much free disk (the download refuses to start without the room).

## Start

Docker with GPU access must be installed first (see DOCKER.md, "Once: Docker with GPU access").

```bash
cd /opt/virgo/virgo-models && git pull
cp .env.coder.example .env.coder && nano .env.coder   # set CODER_API_KEY; turn on bigger models if they fit
docker compose -f docker-compose.coder.yml --env-file .env.coder up -d --build
docker compose -f docker-compose.coder.yml --env-file .env.coder logs -f   # wait for "coder ready"
```

Don't run it on the same GPU as Virgo's llama service (`COMPOSE_PROFILES=llama`): both would load a model into
the same GPU memory. Use another GPU or machine, or stop that service first. The two share the download folder
(`/opt/virgo/llama-cache/docker`), so a model either one pulled isn't downloaded again.

## Use it

An OpenAI-compatible API at `http://127.0.0.1:8090/v1` (only on that machine; from your computer use an SSH
tunnel: `ssh -L 8090:127.0.0.1:8090 <server>`). Pick the model by its name from the table:

```bash
curl -s http://127.0.0.1:8090/v1/models -H "Authorization: Bearer $CODER_API_KEY"
```

```bash
curl -s http://127.0.0.1:8090/v1/chat/completions -H "Authorization: Bearer $CODER_API_KEY" -H "content-type: application/json" -d '{"model": "qwen3.6", "messages": [{"role": "user", "content": "Write a Python function that reverses a string."}]}'
```

In coding tools (Continue, Cline, Aider, Open WebUI …) add an "OpenAI-compatible" provider with base URL
`http://127.0.0.1:8090/v1`, the API key from `.env.coder`, and a model name from the table.

A request for a model that isn't loaded yet answers `503` with `Retry-After` while it loads. Watch it with:

```bash
curl -s http://127.0.0.1:8090/router -H "Authorization: Bearer $CODER_API_KEY"
```

## Downloads

Models are pulled by the switcher itself (`docker/llama_router.py`): every part of a split model, each
checked against its sha256 checksum. A download that's cut off, or stopped by `CODER_LOAD_TIMEOUT` (default 2
hours), continues where it stopped on the next request. Docker Hub limits anonymous pulls per IP address: if the
log says the rate limit was reached, add a free account's read-only access token as `DOCKER_HUB_USERNAME` and
`DOCKER_HUB_TOKEN`.

Check each model's license on its Docker Hub page before commercial use.

- Update: `git pull && docker compose -f docker-compose.coder.yml --env-file .env.coder up -d --build`
- Stop: `docker compose -f docker-compose.coder.yml --env-file .env.coder down`
