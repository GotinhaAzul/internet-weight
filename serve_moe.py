"""Loopback HTTP server for persistent, demand-paged Gemma 4 BF16 inference."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import resource
import sys
from threading import Lock
from time import perf_counter
from urllib.parse import urlsplit

from engine import build_model, load_startup
from moe_weights import BASE
from weight_sources import RamRanges

MIB = 1024**2
MAX_BODY = 64*1024


def log(kind, **fields):
    print(json.dumps({"event": kind, **fields}), file=sys.stderr, flush=True)


class Host:
    def __init__(self, args):
        started = perf_counter()
        import torch
        torch.set_num_threads(args.threads)
        self.torch = torch
        self.lock = Lock()
        self.failed = False
        self.count = 0
        self.input_limit = args.max_input_tokens
        self.output_limit = args.max_output_tokens
        self.weights, self.config, self.tokenizer, self.startup = load_startup(
            args.base_url, args.workers, overlap=True, moe=True, trace=args.trace_jsonl,
            moe_http2=not args.http1, moe_fast_header=args.base_url.rstrip("/") == BASE)
        self.caches = {"common": RamRanges(args.common_mib*MIB), "experts": RamRanges(args.experts_mib*MIB),
                       "projection": RamRanges(args.projection_mib*MIB)}
        self.weights.ram_cache = self.caches["experts"]
        self.weights.common_ram_cache = self.caches["common"]
        self.weights.projection_ram_cache = self.caches["projection"]
        self.pool = ThreadPoolExecutor(max_workers=args.workers)
        try:
            with torch.inference_mode():
                self.model = build_model(
                    self.config.text_config, self.weights, self.pool, args.workers,
                    prefetch=True, prefetch_depth=3, page_bytes=192*MIB, prefetch_bytes=320*MIB,
                    head_rows=args.head_rows, head_inflight=args.head_inflight, moe_rolling=True)
        except BaseException:
            self.close()
            raise
        self.startup["process_initialization_s"] = perf_counter()-started
        self.startup["bootstrap_http_bytes"] = self.weights.bytes_read

    def close(self):
        self.pool.shutdown(wait=True)
        self.weights.close()

    def counters(self):
        return (self.weights.bytes_read, self.weights.requests, {
            k: (c.hit_bytes, c.hits) for k,c in self.caches.items()
        })

    def generate(self, body, send):
        started = perf_counter()
        prompt = body.get("prompt")
        limit = body.get("max_new_tokens", min(self.output_limit, 16))
        raw = body.get("raw_prompt", False)
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("prompt must be a nonempty string")
        if type(limit) is not int or not 1 <= limit <= self.output_limit:
            raise ValueError(f"max_new_tokens must be 1..{self.output_limit}")
        if type(raw) is not bool:
            raise ValueError("raw_prompt must be a boolean")
        if raw:
            ids = self.tokenizer(prompt, return_tensors="pt", add_special_tokens=False)["input_ids"]
        else:
            ids = self.tokenizer.apply_chat_template([{"role":"user", "content":prompt}],
                add_generation_prompt=True, tokenize=True, return_tensors="pt", return_dict=False)
        n_input = ids.shape[1]
        if not 1 <= n_input <= self.input_limit:
            raise ValueError(f"input token count must be 1..{self.input_limit}; got {n_input}")
        self.count += 1
        request_id = self.count
        self.weights.record("request_start", request_id=request_id, input_tokens=n_input, raw=raw)
        prefix = self.counters()
        previous = prefix
        emitted = []
        token_ids = []
        first_forward = None
        fwd_begin = None
        disconnect = False

        def before(*_):
            nonlocal fwd_begin
            fwd_begin = perf_counter()

        def after(*_):
            nonlocal first_forward
            if first_forward is None:
                first_forward = perf_counter()-fwd_begin

        class Timing:
            seen_prompt = False

            def put(inner, tokens):
                nonlocal previous, disconnect
                if not inner.seen_prompt:
                    inner.seen_prompt = True
                    return
                now = perf_counter()-started
                token_id = int(tokens.flatten()[0])
                token_ids.append(token_id)
                current = self.counters()
                event = {"event":"token","request_id":request_id,"token_id":token_id,
                         "index":len(token_ids),"elapsed_s":now,
                         "interval_s":now-emitted[-1]["elapsed_s"] if emitted else None,
                         "http_bytes":current[0]-previous[0],"range_requests":current[1]-previous[1],
                         "cache_hit_bytes":{k:current[2][k][0]-previous[2][k][0] for k in self.caches}}
                emitted.append(event)
                previous = current
                self.weights.record("server_token", **{k:v for k,v in event.items() if k not in ("event","elapsed_s")},
                                    request_elapsed_s=now)
                if not disconnect:
                    try:
                        send(event)
                    except OSError:
                        disconnect = True

            def end(inner):
                pass

        pre = self.model.register_forward_pre_hook(before)
        post = self.model.register_forward_hook(after)
        try:
            with self.torch.inference_mode():
                out = self.model.generate(input_ids=ids, attention_mask=self.torch.ones_like(ids),
                    max_new_tokens=limit, do_sample=False, streamer=Timing(), use_cache=True,
                    eos_token_id=self.config.eos_token_id, pad_token_id=self.tokenizer.pad_token_id)
        except Exception:
            # An interrupted forward can leave queued pages or hooks' transient
            # state behind. Do not reuse the model after a failed generation.
            self.failed = True
            self.weights.record("request_failed", request_id=request_id)
            raise
        finally:
            pre.remove()
            post.remove()
        generated = out[0, n_input:].tolist()
        if not emitted or first_forward is None or generated != token_ids:
            self.failed = True
            raise RuntimeError("inference did not emit consistent token timings")
        current = self.counters()
        ttft = emitted[0]["elapsed_s"]
        decode_s = emitted[-1]["elapsed_s"]-ttft
        result = {"event":"done","request_id":request_id,
                  "text":self.tokenizer.decode(generated,skip_special_tokens=True),
                  "token_ids":generated,"input_tokens":n_input,"output_tokens":len(generated),
                  "ttft_s":ttft,"prefill_s":first_forward,"prefill_tokens_s":n_input/first_forward,
                  "decode_s":decode_s,"decode_tokens_s":(len(generated)-1)/decode_s if decode_s>0 else None,
                  "total_s":perf_counter()-started,"http_bytes":current[0]-prefix[0],
                  "range_requests":current[1]-prefix[1],
                  "cache_hit_bytes":{k:current[2][k][0]-prefix[2][k][0] for k in self.caches},
                  "cache_hit_count":{k:current[2][k][1]-prefix[2][k][1] for k in self.caches},
                  "cache_resident_bytes":{k:c.resident for k,c in self.caches.items()},
                  "process_peak_rss_bytes":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
                    * (1 if sys.platform=="darwin" else 1024),
                  "tokens":emitted}
        self.weights.record("request_complete", **{k:v for k,v in result.items() if k not in ("event","text","tokens")})
        return result


def handler(host):
    class Handler(BaseHTTPRequestHandler):
        def setup(self):
            super().setup()
            self.connection.settimeout(10)

        def log_message(self, *_):
            pass

        def reply(self, status, body):
            wire = json.dumps(body).encode()
            self.send_response(status)
            self.send_header("Content-Type","application/json")
            self.send_header("Content-Length",str(len(wire)))
            self.end_headers()
            self.wfile.write(wire)

        def do_GET(self):
            if self.path != "/health":
                return self.reply(404,{"error":"not found"})
            return self.reply(503 if host.failed else 200,
                              {"ready":not host.failed,"busy":host.lock.locked(),"startup":host.startup,
                               "pid":os.getpid()})

        def do_POST(self):
            if self.path != "/generate":
                return self.reply(404,{"error":"not found"})
            try:
                n = int(self.headers.get("Content-Length",""))
                if self.headers.get("Transfer-Encoding") or not 0 < n <= MAX_BODY:
                    raise ValueError("invalid body size or encoding")
                body = json.loads(self.rfile.read(n))
                if not isinstance(body, dict) or type(body.get("stream",False)) is not bool:
                    raise ValueError("expected a JSON object with optional boolean stream")
            except (OSError, ValueError) as e:
                return self.reply(400,{"error":str(e)})
            if not host.lock.acquire(blocking=False):
                return self.reply(503,{"error":"busy; single inference at a time"})
            streaming = body.get("stream",False)
            opened = False

            def send(row):
                nonlocal opened
                if not streaming:
                    return
                if not opened:
                    opened = True
                    self.send_response(200)
                    self.send_header("Content-Type","application/x-ndjson")
                    self.send_header("Connection","close")
                    self.end_headers()
                self.wfile.write(json.dumps(row).encode()+b"\n")
                self.wfile.flush()

            try:
                if host.failed:
                    return self.reply(503,{"error":"model needs restart after failed inference"})
                answer = host.generate(body,send)
                return send(answer) if streaming else self.reply(200,answer)
            except ValueError as e:
                if host.failed:
                    log("generation_error", error=type(e).__name__)
                    error={"event":"error","error":"inference failed; restart the server"}
                    return send(error) if opened else self.reply(502,error)
                return self.reply(400,{"error":str(e)})
            except (BrokenPipeError,ConnectionResetError):
                return
            except Exception as e:
                log("generation_error", error=type(e).__name__)
                error={"event":"error","error":"inference failed; check the local trace"}
                try:
                    return send(error) if opened else self.reply(502,error)
                except OSError:
                    return
            finally:
                host.lock.release()
    return Handler


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--port",type=int,default=8080)
    p.add_argument("--base-url",default=BASE,help="immutable HTTP checkpoint directory")
    p.add_argument("--trace-jsonl",type=Path)
    p.add_argument("--threads",type=int,default=4,choices=range(1,17))
    p.add_argument("--workers",type=int,default=8,choices=range(1,17))
    p.add_argument("--head-rows",type=int,default=8192,choices=(4096,8192,16384))
    p.add_argument("--head-inflight",type=int,default=4,choices=range(1,17))
    p.add_argument("--common-mib",type=int,default=640)
    p.add_argument("--experts-mib",type=int,default=512)
    p.add_argument("--projection-mib",type=int,default=1408)
    p.add_argument("--max-input-tokens",type=int,default=128)
    p.add_argument("--max-output-tokens",type=int,default=32)
    p.add_argument("--http1",action="store_true",help="disable HTTP/2 for the weight origin")
    a=p.parse_args()
    if min(a.common_mib,a.experts_mib,a.projection_mib)<0 or min(a.max_input_tokens,a.max_output_tokens)<1:
        p.error("invalid cache or token budget")
    parsed=urlsplit(a.base_url)
    if parsed.scheme not in ("http","https") or not parsed.hostname or parsed.username or parsed.password:
        p.error("base URL must be an HTTP(S) checkpoint directory without credentials")
    app=Host(a)
    try:
        with ThreadingHTTPServer(("127.0.0.1",a.port),handler(app)) as server:
            # Wait for in-flight inference before closing its executor/transport.
            server.daemon_threads=False
            log("ready", port=server.server_port, startup=app.startup, pid=os.getpid())
            server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        app.close()


if __name__=="__main__":
    main()
