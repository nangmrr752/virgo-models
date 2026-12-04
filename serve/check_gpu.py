"""Run inside the virgo container: python /virgo/serve/check_gpu.py [--inference]."""
import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request


def main():
    parser = argparse.ArgumentParser(description="Check the GPU router without copying API keys into shell commands.")
    parser.add_argument("--inference", action="store_true", help="also send a real request (may switch/download a model)")
    parser.add_argument("--model", default="virgo-coder",
                        choices=("virgo-coder", "virgo-coder2", "virgo-coder3", "virgo-coder4", "virgo-1.0-angkor", "virgo-1.0-bayon"),
                        help="virgo-1.0-angkor: Angkor-2.0; virgo-1.0-bayon: Bayon-2.0 (downloads it on first use)")
    parser.add_argument("--api-url", default="http://127.0.0.1:8000")
    parser.add_argument("--router-url", default=os.environ.get("VIRGO_LLAMA_URL", "http://llama:8080"))
    args = parser.parse_args()

    def request(label, url, body=None, headers=None, timeout=15):
        started = time.monotonic()
        req = urllib.request.Request(url, data=json.dumps(body).encode() if body else None, headers=headers or {})
        try:
            response = urllib.request.urlopen(req, timeout=timeout)
        except urllib.error.HTTPError as err:
            response = err
        except Exception as err:
            print(f"{label}: {type(err).__name__}: {err}", flush=True)
            return False
        with response:
            text = response.read(16000).decode("utf-8", "replace")
            for variable in ("VIRGO_API_KEY", "HF_TOKEN"):
                secret = os.environ.get(variable)
                if secret:
                    text = text.replace(secret, "[redacted]")
            print(f"{label}: HTTP {response.code} ({time.monotonic() - started:.1f}s)\n{text}", flush=True)
            if label == "inference" and response.code == 200:
                try:
                    message = json.loads(text).get("choices", [{}])[0].get("message", {})
                    if not (message.get("content") or message.get("tool_calls")):
                        raise ValueError("no assistant content or tool calls")
                except (ValueError, IndexError, AttributeError, TypeError):
                    print("Inference returned HTTP 200 without a usable assistant reply. Check output limits and the model template.", flush=True)
                    return False
            return response.code == 200

    request("router", args.router_url.rstrip("/") + "/router")
    ready = request("health", args.router_url.rstrip("/") + "/health")
    if args.inference:
        print(f"Sending real inference request to {args.model}; cold loading can return a retryable 503.", flush=True)
        headers = {"content-type": "application/json"}
        if os.environ.get("VIRGO_API_KEY"):
            headers["authorization"] = "Bearer " + os.environ["VIRGO_API_KEY"]
        ready = request("inference", args.api_url.rstrip("/") + "/v1/chat/completions",
                        {"model": args.model, "messages": [{"role": "user", "content": "Reply with OK."}],
                         "max_tokens": 256, "stream": False}, headers, timeout=150)
    return 0 if ready else 1


if __name__ == "__main__":
    sys.exit(main())
