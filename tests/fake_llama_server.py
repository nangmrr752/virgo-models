#!/usr/bin/env python3
"""CPU-only subprocess fixture for router regression tests; no weights or network downloads."""
import argparse
import http.server
import json
import sys
import time

parser = argparse.ArgumentParser()
parser.add_argument("-hf", dest="model")
parser.add_argument("-m", dest="path")
parser.add_argument("--port", type=int)
parser.add_argument("--host")
args, _ = parser.parse_known_args()
if args.path:  # a pulled Docker model: the fixture's "GGUF" holds the behaviour (ready, crash, hang…)
    args.model = open(args.path, encoding="utf-8").read().split()[0]
print(f"fake initializing {args.model}", flush=True)
if args.model == "crash":
    print("fake cannot allocate model memory", flush=True)
    sys.exit(7)
if args.model == "hang":
    while True:
        time.sleep(10)
if args.model.startswith("download"):  # "download:SECONDS": writes ~1 MB per 0.1 s into the HF cache, silently
    import os
    folder = os.path.join(os.environ["HOME"], ".cache", "huggingface", "hub", "models--fake", "blobs")
    os.makedirs(folder, exist_ok=True)
    with open(os.path.join(folder, "fake.incomplete"), "wb") as out:
        for _ in range(int(float(args.model.split(":")[1]) * 10)):
            out.write(b"\0" * 1_000_000)
            out.flush()
            time.sleep(0.1)
if args.model.startswith("slow"):
    time.sleep(float(args.model.split(":")[1]))


class Handler(http.server.BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_GET(self):
        body = b'{"status":"ok"}'
        self.send_response(200)
        self.send_header("content-length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["content-length"])))
        time.sleep(0.15)
        data = {"choices": [{"message": {"role": "assistant", "content": body.get("model", "angkor")}}]}
        payload = json.dumps(data).encode()
        if body.get("stream"):
            payload = b"data: " + payload + b"\n\ndata: [DONE]\n\n"
        self.send_response(200)
        self.send_header("content-type", "text/event-stream" if body.get("stream") else "application/json")
        self.send_header("content-length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)


http.server.ThreadingHTTPServer((args.host, args.port), Handler).serve_forever()
