#!/usr/bin/env python3
"""orinfer API server: OpenAI / Anthropic compatible HTTP front end for the resident orinfer engine.

    python serve/server.py --config serve/orinfer.json [--port 8080] [--host 0.0.0.0]

Standard library only (plus jinja2 for the model's chat template). One resident engine process holds the
model; requests are served one at a time from a FIFO queue. See serve/README.md.

Images: OpenAI image_url parts with data: URLs (base64) and Anthropic image blocks with base64 sources. Remote
http(s) image URLs get a 400 unless "allow_remote_images" is true in the config.

Endpoints
  POST /v1/chat/completions       OpenAI chat (stream / non-stream; reasoning in reasoning_content; tools)
  POST /v1/completions            OpenAI text completion (raw prompt, no chat template)
  POST /v1/messages               Anthropic Messages (stream / non-stream; thinking blocks; tool_use)
  POST /v1/messages/count_tokens  Anthropic token count
  GET  /v1/models                 the one model
  GET  /health                    {"status": ..., "loaded": true|false}   (no API key needed)
  GET  /status.json, /metrics     queue, current request, recent speeds, uptime, memory (JSON / Prometheus)
  GET  /props, /slots             llama.cpp-style info
  POST /tokenize, /detokenize     llama.cpp-style helpers
  GET  /, /status                 web chat, status page
"""
import argparse
import collections
import json
import os
import queue
import select
import socket
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import chat  # noqa: E402
from chat import BadRequest  # noqa: E402
from engine import EngineError, EngineProcess  # noqa: E402

VERSION = "orinfer-serve 1.2"
VOCAB = 200058
TOP_K_MAX = 1024  # the GPU sampler's candidate list (engine/spec_sample.cuh, smp::KC)

# sampler extensions of other servers (llama.cpp, vLLM) that this engine does not implement: refused with a 400 when
# set to anything but their neutral value, so that a request never silently samples differently from what it asked
UNSUPPORTED_SAMPLING = {"repeat_penalty": 1.0, "repetition_penalty": 1.0, "typical_p": 1.0, "tfs_z": 1.0, "mirostat": 0,
                        "dry_multiplier": 0.0, "xtc_probability": 0.0,
                        "n_probs": 0, "top_n_sigma": -1.0, "dynatemp_range": 0.0, "grammar": "", "json_schema": None,
                        "guided_json": None, "guided_regex": None, "guided_choice": None, "min_tokens": 0, "best_of": 1,
                        "use_beam_search": False, "length_penalty": 1.0}
MAX_BODY = 64 << 20  # replaced by the config's max_body_mb at startup

DEFAULT_CONFIG = {
    "engine": "/data/orinfer-main/build/orinfer",
    # weights: a key of "models" (the file the engine loads); "model" (a path) is used when weights is null
    "weights": "ud",
    "models": {"ud": "/data/models/Inkling-2-Mini-UD-IQ4_XS.gguf", "ad": "/data/models/Inkling-2-Mini-AD-Q4_K.gguf"},
    "model": None,
    "engine_args": ["--ctx", "32768", "--ckpts", "4", "--snap-every", "256"],
    # speculative decoding with the DSpark drafter: "auto" (the gate drafts when it pays) or "off" (plain decode steps);
    # the default for requests, which may override it with the extension field "speculation": "auto" | "off"
    "speculation": "auto",
    "drafter": "/data/models/dspark-Inkling-2-Mini-Q8_0.gguf",
    # vision (engine side): mmproj null = mmproj-Inkling-2-Mini-Q8_0.gguf next to the model, "none" = images off
    "mmproj": None,
    "vision_encoder": "native",      # native (default, CUDA tower in the engine) | mtmd (llama.cpp's libmtmd)
    "image_max_tokens": 0,           # per-image token cap, 0 = the model's 4096 (larger images are downscaled)
    "image_cache_mb": 512,           # image-embedding cache in the engine (host memory, LRU)
    "image_max_mpix": 50,            # images above this many megapixels are refused
    # vision (server side)
    "max_image_mb": 20,              # per image, after base64 decoding
    "allow_remote_images": False,    # fetch http(s) image URLs (off: 400 with a clear message)
    "low_detail_tokens": 256,        # OpenAI "detail": "low" caps the image at this many tokens
    "max_body_mb": 64,
    "engine_cmd": None,          # full argv override (used for the mock engine)
    "cwd": None,
    "chat_template": "/data/models/inkling2-mini-orig/chat_template.jinja",
    "model_name": "inkling-2-mini",
    "host": "127.0.0.1",
    "port": 8080,
    "api_key": None,
    "log": None,
    "engine_log": None,
    "max_queue": 16,
    "ready_timeout_s": 300,
    "restart_on_crash": True,
    "defaults": {"max_tokens": 4096, "temperature": 1.0, "top_p": 0.95, "top_k": 40, "reasoning_effort": None},
}


class HTTPError(Exception):
    def __init__(self, status, message, code="invalid_request_error", etype=None, param=None):
        super().__init__(message)
        self.status = status
        self.code = code
        self.etype = etype or ("invalid_request_error" if status < 500 else "server_error")
        self.param = param


def now_ms():
    return time.time() * 1000.0


# ============================================================================= scheduling and metrics

class Job:
    def __init__(self, endpoint, stream):
        self.id = uuid.uuid4().hex[:12]
        self.endpoint = endpoint
        self.stream = stream
        self.created = time.time()
        self.started = None
        self.first_token = None
        self.finished = None
        self.prompt_tokens = 0
        self.reused = 0
        self.source = ""
        self.gen_tokens = 0
        self.reason = ""
        self.prefill_tps = 0.0
        self.decode_tps = 0.0
        self.status = "queued"
        self.client = ""
        self.image_tokens = 0
        self.images_encoded = 0
        self.encode_s = 0.0
        self.prep_ms = 0.0  # request parse + template + tokenize, before the queue (the client sees it in its TTFT)
        self.spec = None    # the engine's speculation report for this request (done event "spec")

    def summary(self):
        ttft = (self.first_token - self.started) * 1000 if self.first_token and self.started else None
        return {"id": self.id, "endpoint": self.endpoint, "stream": self.stream, "status": self.status, "client": self.client,
                "created": round(self.created, 3), "queued_ms": round(((self.started or time.time()) - self.created) * 1000, 1),
                "ttft_ms": round(ttft, 1) if ttft is not None else None,
                "duration_ms": round(((self.finished or time.time()) - (self.started or time.time())) * 1000, 1),
                "prompt_tokens": self.prompt_tokens, "reused_tokens": self.reused, "reuse_source": self.source,
                "image_tokens": self.image_tokens, "images_encoded": self.images_encoded, "encode_ms": round(self.encode_s * 1000, 1),
                "prep_ms": round(self.prep_ms, 1),
                "gen_tokens": self.gen_tokens, "finish": self.reason, "prefill_tps": round(self.prefill_tps, 1),
                "decode_tps": round(self.decode_tps, 2), "speculation": spec_summary(self.spec)}


class Scheduler:
    """FIFO: one generation at a time; waiting requests leave the queue if their client goes away."""

    def __init__(self, max_queue):
        self.max_queue = max_queue
        self.cv = threading.Condition()
        self.waiting = collections.deque()
        self.active = None

    def enter(self, job, gone, keepalive=None):
        with self.cv:
            if len(self.waiting) >= self.max_queue:
                raise HTTPError(429, "the server is busy: %d requests are already queued" % len(self.waiting), "rate_limit_exceeded",
                                "rate_limit_error")
            self.waiting.append(job)
            last = time.time()
            while not (self.active is None and self.waiting[0] is job):
                self.cv.wait(0.5)
                alive = not gone()
                if alive and keepalive and time.time() - last > 5:
                    last = time.time()
                    alive = keepalive() is not False
                if not alive:
                    self.waiting.remove(job)
                    self.cv.notify_all()
                    return False
            self.waiting.popleft()
            self.active = job
            return True

    def leave(self, job):
        with self.cv:
            if self.active is job:
                self.active = None
            self.cv.notify_all()

    def snapshot(self):
        with self.cv:
            return self.active, list(self.waiting)


# ============================================================================= application

class App:
    def __init__(self, cfg):
        self.cfg = cfg
        self.started = time.time()
        self.tmpl = chat.ChatTemplate(cfg["chat_template"])
        self.sched = Scheduler(cfg["max_queue"])
        self.recent = collections.deque(maxlen=50)
        self.counters = collections.Counter()
        self.restarts = 0
        self.last = None
        self._logf = open(cfg["log"], "a", buffering=1) if cfg.get("log") else None
        self.images = chat.ImageLoader(allow_remote=bool(cfg.get("allow_remote_images")), max_bytes=int(float(cfg.get("max_image_mb", 20)) * 1e6),
                                       low_detail_tokens=int(cfg.get("low_detail_tokens") or 0))
        argv = cfg.get("engine_cmd")
        if not argv:
            argv = [cfg["engine"], cfg["model"], "serve"] + list(cfg.get("engine_args") or [])
            argv += ["--spec", cfg.get("speculation") or "auto"]
            if cfg.get("drafter"):
                argv += ["--drafter", cfg["drafter"]]
            if cfg.get("mmproj"):
                argv += ["--mmproj", cfg["mmproj"]]
            for k, flag in (("vision_encoder", "--vision-encoder"), ("image_max_tokens", "--image-max-tokens"),
                            ("image_cache_mb", "--image-cache-mb"), ("image_max_mpix", "--image-max-mpix")):
                if cfg.get(k) not in (None, ""):
                    argv += [flag, str(cfg[k])]
        self.engine = EngineProcess(argv, cwd=cfg.get("cwd"), log_path=cfg.get("engine_log"), log=self.log)
        self._stop = False

    def log(self, msg):
        line = "%s %s" % (time.strftime("%Y-%m-%d %H:%M:%S"), msg)
        print(line, file=sys.stderr, flush=True)
        if self._logf:
            self._logf.write(line + "\n")

    # ------------------------------------------------------------------ engine lifecycle
    def start(self):
        self.engine.start()
        threading.Thread(target=self._supervise, daemon=True, name="supervisor").start()

    def _supervise(self):
        backoff = 5
        while not self._stop:
            time.sleep(1)
            if self.engine.state == "loading" and time.time() - self.engine.started_at > self.cfg["ready_timeout_s"]:
                self.log("engine: not ready after %d s, restarting" % self.cfg["ready_timeout_s"])
                self.engine.stop(5)
                self.engine.state = "dead"
            if self.engine.state == "dead" and self.cfg.get("restart_on_crash", True) and not self._stop:
                self.log("engine: restarting in %d s" % backoff)
                time.sleep(backoff)
                if self._stop:
                    break
                self.restarts += 1
                self.engine.start()
                ok = self.engine.wait_ready(self.cfg["ready_timeout_s"])
                backoff = 5 if ok else min(backoff * 2, 120)

    def shutdown(self):
        self._stop = True
        self.engine.stop()

    @property
    def ctx(self):
        return int(self.engine.ready_info.get("ctx") or 0)

    @property
    def vision(self):
        return bool(self.engine.ready_info.get("vision"))

    def require_ready(self):
        if self.engine.state != "ready":
            msg = "the model is still loading" if self.engine.state == "loading" else "the engine is not running (%s)" % self.engine.state
            raise HTTPError(503, msg, "model_not_ready", "server_error")

    def tokenize(self, segments):
        try:
            return self.engine.tokenize(segments)
        except EngineError as e:
            raise HTTPError(400 if e.code == "bad_request" else 503, str(e), e.code)

    # ------------------------------------------------------------------ status
    def status(self):
        active, waiting = self.sched.snapshot()
        eng = self.engine
        es = None
        if eng.state == "ready":
            try:
                es = eng.status(timeout=2)
            except EngineError:
                es = None
        mem = meminfo()
        mem["engine_rss_mib"] = proc_rss_mib(eng.pid) if eng.alive() else 0
        if es:
            mem["gpu_free_mib"] = round(es.get("gpu_free_mib", 0))
            mem["gpu_total_mib"] = round(es.get("gpu_total_mib", 0))
        return {
            "model": self.cfg["model_name"], "version": VERSION, "weights": self.cfg.get("weights"), "model_path": self.cfg.get("model"),
            "vision": {"enabled": self.vision, "image_cache": es.get("image_cache") if es else None,
                       "image_max_tokens": self.engine.ready_info.get("image_max_tokens"),
                       "allow_remote_images": bool(self.cfg.get("allow_remote_images"))},
            "uptime_s": round(time.time() - self.started, 1),
            "engine": {"state": eng.state, "loaded": eng.state == "ready", "pid": eng.pid if eng.alive() else None,
                       "ctx": self.ctx, "load_s": eng.ready_info.get("load_s"), "restarts": self.restarts,
                       "uptime_s": round(time.time() - eng.loaded_at, 1) if eng.loaded_at and eng.state == "ready" else 0,
                       "position": es.get("pos") if es else None, "generated_now": es.get("gen_tokens") if es else None},
            "queue_length": len(waiting),
            "current": active.summary() if active else None,
            "queued": [j.summary() for j in waiting],
            "last": self.last,
            "recent": [j for j in reversed(self.recent)],
            "requests": dict(self.counters),
            "memory": mem,
            "speculation": dict(es.get("speculation") or {}, config_default=self.cfg.get("speculation")) if es else
                           {"config_default": self.cfg.get("speculation")},
        }

    def record(self, job):
        job.finished = time.time()
        s = job.summary()
        self.recent.append(s)
        if job.status == "ok":
            self.last = s
        self.counters["total"] += 1
        self.counters[job.status] += 1
        sp = job.spec or {}
        spec = "spec=%s%s rounds=%d tok/round=%.2f acc=%.0f%% plain=%d" % (
            sp.get("mode", "-"), "(%s)" % sp["fallback"] if sp.get("fallback") else "", sp.get("rounds", 0), sp.get("tokens_per_round", 0),
            100 * sp.get("accept_rate", 0), sp.get("plain_steps", 0)) if sp else "spec=-"
        self.log("%s %s %s prompt=%d reused=%d(%s) images=%d tok/%d enc (%.0f ms) prep=%.0f ms gen=%d pp=%.0f t/s tg=%.1f t/s ttft=%s ms finish=%s %s" % (
            job.id, job.endpoint, job.status, job.prompt_tokens, job.reused, job.source, job.image_tokens, job.images_encoded,
            job.encode_s * 1000, job.prep_ms, job.gen_tokens, job.prefill_tps, job.decode_tps, s["ttft_ms"], job.reason, spec))

    # ------------------------------------------------------------------ generation core
    def sampling(self, body, max_key_names=("max_tokens",)):
        d = self.cfg["defaults"]
        out = {}
        mt = None
        for k in max_key_names:
            if body.get(k) is not None:
                mt = body[k]
        if mt is None:
            mt = d.get("max_tokens", 4096)
        out["max_tokens"] = req_int(mt, "max_tokens", 1, 10 ** 7)
        out["temperature"] = req_num(body.get("temperature", d.get("temperature", 1.0)), "temperature", 0, 5)
        out["top_p"] = req_num(body.get("top_p", d.get("top_p", 1.0)), "top_p", 0, 1)
        if out["top_p"] == 0:
            out["top_p"] = 1e-9
        out["top_k"] = req_int(body.get("top_k", d.get("top_k", 0)), "top_k", 0, 1 << 20)
        if out["top_k"] >= VOCAB:
            out["top_k"] = 0  # the whole vocabulary: no truncation
        elif out["top_k"] > TOP_K_MAX:
            raise BadRequest("'top_k' above %d is not supported (the GPU sampler keeps at most %d candidates); use 0 for no top-k "
                             "truncation" % (TOP_K_MAX, TOP_K_MAX), param="top_k")
        out["min_p"] = req_num(body.get("min_p", d.get("min_p", 0.0)), "min_p", 0, 1)
        out["presence_penalty"] = req_num(body.get("presence_penalty", 0.0), "presence_penalty", -2, 2)
        out["frequency_penalty"] = req_num(body.get("frequency_penalty", 0.0), "frequency_penalty", -2, 2)
        if body.get("seed") is not None:
            out["seed"] = req_int(body["seed"], "seed", -(1 << 63), (1 << 64) - 1) & ((1 << 53) - 1)
        if body.get("n", 1) not in (1, None):
            raise BadRequest("only n=1 is supported", param="n")
        lb = body.get("logit_bias")
        if lb is not None:
            if not isinstance(lb, dict):
                raise BadRequest("'logit_bias' must be an object mapping token ids to biases", param="logit_bias")
            if len(lb) > 1024:
                raise BadRequest("'logit_bias' takes at most 1024 tokens", param="logit_bias")
            bias = {}
            for k, v in lb.items():
                try:
                    t = int(k)
                except (TypeError, ValueError):
                    raise BadRequest("'logit_bias' keys must be token ids", param="logit_bias")
                if not 0 <= t < VOCAB:
                    raise BadRequest("'logit_bias' token id %d out of range" % t, param="logit_bias")
                bias[t] = req_num(v, "logit_bias", -100, 100)
            if bias:
                out["logit_bias"] = [[t, b] for t, b in sorted(bias.items())]
        spec = body.get("speculation")
        if spec is not None:
            if spec not in ("auto", "off"):
                raise BadRequest("'speculation' must be \"auto\" or \"off\"", param="speculation")
            out["speculation"] = spec
        if body.get("cache_prompt") is not None:  # llama.cpp's name; false = a cold prefill (no prefix reuse)
            if not isinstance(body["cache_prompt"], bool):
                raise BadRequest("'cache_prompt' must be a boolean", param="cache_prompt")
            out["cache"] = body["cache_prompt"]
        if body.get("ignore_eos") is not None:
            if not isinstance(body["ignore_eos"], bool):
                raise BadRequest("'ignore_eos' must be a boolean", param="ignore_eos")
            out["ignore_eos"] = body["ignore_eos"]
        if body.get("top_logprobs") not in (None, 0):
            raise BadRequest("logprobs are not supported", param="top_logprobs")
        for k, neutral in UNSUPPORTED_SAMPLING.items():
            v = body.get(k)
            if v is not None and v != neutral and not (neutral is None and v in ({}, [], "")):
                raise BadRequest("'%s' is not supported by this server" % k, param=k)
        return out

    def check_context(self, n, sampling, image_tokens=0):
        ctx = self.ctx
        if n >= ctx:
            img = (" (%d of them for images; an image takes one token per 40 x 40 pixels, up to %s)" % (
                image_tokens, self.engine.ready_info.get("image_max_tokens") or 4096)) if image_tokens else ""
            raise HTTPError(400, "This model's maximum context length is %d tokens. However, your request has %d prompt tokens%s. "
                                 "Shorten the conversation; the server does not truncate prompts." % (ctx, n, img), "context_length_exceeded")
        sampling["max_tokens"] = min(sampling["max_tokens"], ctx - 1 - n)

    def generate(self, handler, job, ids, sampling, on_token, segments=None):
        """Runs one generation (the caller holds the scheduler). on_token(ev) returns False to cancel.
        segments: the prompt as engine segments when it holds images (ids alone cannot carry them).
        Returns the engine's 'done' event (reason 'cancel' when the client went away)."""
        job.started = time.time()
        job.status = "running"
        params = dict(sampling, input=segments if segments else [{"ids": ids}])
        try:
            q = self.engine.generate(job.id, params)
        except EngineError as e:
            raise HTTPError(503, str(e), e.code)
        cancelled = stopped_by_us = False
        resp_tokens = 0  # tokens that made it into the response: up to and including the one that completed a stop sequence
        next_check = time.time() + 0.25
        try:
            while True:
                try:
                    ev = q.get(timeout=0.25)
                except queue.Empty:
                    ev = None
                if not cancelled and time.time() >= next_check:  # client gone? (a non-streaming client only shows it here)
                    next_check = time.time() + 0.25
                    if handler.client_gone():
                        self.engine.cancel(job.id)
                        cancelled = True
                        job.status = "cancelled"
                if ev is None:
                    continue
                kind = ev.get("ev")
                if kind == "tok":
                    if job.first_token is None:
                        job.first_token = time.time()
                    if not cancelled:
                        resp_tokens += 1
                        job.gen_tokens = resp_tokens
                        if on_token(ev) is False:
                            self.engine.cancel(job.id)
                            cancelled = True
                            stopped_by_us = not handler.gone  # a stop sequence matched (not a dead client)
                elif kind == "prefill":
                    job.prompt_tokens = ev.get("prompt_tokens", 0)
                    job.reused = ev.get("reused", 0)
                    job.source = ev.get("source", "")
                    vi = ev.get("vision") or {}
                    job.image_tokens = vi.get("image_tokens", 0)
                    job.images_encoded = vi.get("images_encoded", 0)
                    job.encode_s = vi.get("encode_s", 0.0)
                elif kind == "done":
                    if stopped_by_us:
                        # ended by a stop sequence: a normal stop, whatever the engine did meanwhile (with speculation a
                        # round can carry tokens past the stop, or reach max_tokens / end of turn before the cancel
                        # arrives); usage counts only the tokens up to the one that completed the stop sequence
                        ev = dict(ev, reason="stop", gen_tokens=resp_tokens, engine_gen_tokens=ev.get("gen_tokens", 0))
                    job.reason = ev.get("reason", "")
                    job.gen_tokens = ev.get("gen_tokens", resp_tokens)
                    job.spec = ev.get("spec")
                    job.prefill_tps = ev.get("prefill_tps", 0.0)
                    job.decode_tps = ev.get("decode_tps", 0.0)
                    if handler.gone:
                        job.status = "cancelled"
                    return ev
                elif kind == "error":
                    code = ev.get("code", "engine_error")
                    if code == "context_overflow":
                        raise HTTPError(400, ev.get("msg", "context overflow"), "context_length_exceeded")
                    raise HTTPError(400 if code == "bad_request" else 500, ev.get("msg", "engine error"), code)
                elif kind == "dead":
                    raise HTTPError(500, "the engine process exited during the request (it is being restarted)", "engine_crashed",
                                    "server_error")
        finally:
            self.engine.release(job.id)


# ============================================================================= helpers

def req_num(v, name, lo, hi):
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        raise BadRequest("'%s' must be a number" % name, param=name)
    if not lo <= v <= hi:
        raise BadRequest("'%s' must be between %s and %s" % (name, lo, hi), param=name)
    return float(v)


def req_int(v, name, lo, hi):
    if isinstance(v, bool) or not isinstance(v, (int, float)) or int(v) != v:
        raise BadRequest("'%s' must be an integer" % name, param=name)
    if not lo <= v <= hi:
        raise BadRequest("'%s' must be between %s and %s" % (name, lo, hi), param=name)
    return int(v)


def stop_list(v, name="stop"):
    if v is None:
        return []
    if isinstance(v, str):
        return [v]
    if isinstance(v, list) and all(isinstance(s, str) for s in v):
        if len(v) > 16:
            raise BadRequest("at most 16 stop sequences", param=name)
        return v
    raise BadRequest("'%s' must be a string or an array of strings" % name, param=name)


def meminfo():
    out = {}
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                k, v = line.split(":", 1)
                if k in ("MemTotal", "MemAvailable", "SwapFree"):
                    out[k] = int(v.split()[0]) // 1024
    except OSError:
        pass
    return {"mem_total_mib": out.get("MemTotal"), "mem_available_mib": out.get("MemAvailable")}


def proc_rss_mib(pid):
    try:
        with open("/proc/%d/status" % pid) as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) // 1024
    except (OSError, TypeError):
        pass
    return 0


def spec_summary(sp):
    if not sp:
        return None
    return {"mode": sp.get("mode"), "fallback": sp.get("fallback") or None, "rounds": sp.get("rounds", 0),
            "tokens_per_round": round(sp.get("tokens_per_round", 0.0), 2), "accept_rate": round(sp.get("accept_rate", 0.0), 3),
            "plain_steps": sp.get("plain_steps", 0)}


def timings(done, job):
    pf_n = done.get("prefilled", 0)
    pf_s = done.get("prefill_s", 0.0)
    dec_s = done.get("decode_s", 0.0)
    t = {"prompt_n": pf_n, "prompt_ms": round(pf_s * 1000, 2), "prompt_per_second": round(done.get("prefill_tps", 0.0), 2),
         "predicted_n": done.get("gen_tokens", 0), "predicted_ms": round(dec_s * 1000, 2),
         "predicted_per_second": round(done.get("decode_tps", 0.0), 2), "cache_n": done.get("reused", 0),
         "cache_source": done.get("source", ""),
         "ttft_ms": round((job.first_token - job.started) * 1000, 1) if job.first_token else None}
    sp = done.get("spec")
    if sp:
        t["speculation"] = {k: (round(v, 3) if isinstance(v, float) else v) for k, v in sp.items()}
    vi = done.get("vision") or {}
    if vi.get("images"):
        # prompt_ms includes encode_ms; prompt_per_second excludes it
        t.update({"images": vi.get("images", 0), "image_tokens": vi.get("image_tokens", 0), "images_encoded": vi.get("images_encoded", 0),
                  "images_cached": vi.get("images_cached", 0), "images_in_reused_prefix": vi.get("images_in_reused_prefix", 0),
                  "encode_ms": round(vi.get("encode_s", 0.0) * 1000, 1)})
    return t


# ============================================================================= HTTP handler

class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "orinfer"
    app = None  # set by make_server

    def log_message(self, fmt, *args):
        pass

    # ------------------------------------------------------------------ plumbing
    @property
    def gone(self):
        return getattr(self, "_gone", False)

    def client_gone(self):
        if self.gone:
            return True
        try:
            r, _, _ = select.select([self.connection], [], [], 0)
            if r and self.connection.recv(1, socket.MSG_PEEK | socket.MSG_DONTWAIT) == b"":
                self._gone = True
        except BlockingIOError:
            pass
        except (OSError, ValueError):
            self._gone = True
        return self.gone

    def write_raw(self, data):
        if self.gone:
            return False
        try:
            self.wfile.write(data)
            self.wfile.flush()
            return True
        except (OSError, ValueError):
            self._gone = True
            return False

    def send_json(self, status, obj, headers=None):
        data = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.cors()
        for k, v in (headers or {}).items():
            self.send_header(k, v)
        self.end_headers()
        if self.command != "HEAD":
            self.write_raw(data)

    def send_bytes(self, status, data, ctype, cache=False):
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-cache" if not cache else "max-age=3600")
        self.cors()
        self.end_headers()
        if self.command != "HEAD":
            self.write_raw(data)

    def cors(self):
        self.send_header("Access-Control-Allow-Origin", "*")

    def start_sse(self):
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.send_header("X-Accel-Buffering", "no")
        self.cors()
        self.end_headers()
        self.close_connection = True
        self.wfile.flush()

    def sse(self, obj, event=None):
        data = ("event: %s\n" % event if event else "") + "data: " + (obj if isinstance(obj, str) else json.dumps(obj, ensure_ascii=False)) + "\n\n"
        return self.write_raw(data.encode("utf-8"))

    def read_body(self):
        te = (self.headers.get("Transfer-Encoding") or "").lower()
        if "chunked" in te:
            chunks, total = [], 0
            while True:
                line = self.rfile.readline(65537)
                try:
                    size = int(line.split(b";")[0].strip() or b"0", 16)
                except ValueError:
                    raise HTTPError(400, "malformed chunked body")
                if size == 0:
                    while self.rfile.readline(65537) not in (b"\r\n", b"\n", b""):
                        pass
                    break
                total += size
                if total > MAX_BODY:
                    raise HTTPError(413, "request body too large")
                chunks.append(self.rfile.read(size))
                self.rfile.readline(3)
            raw = b"".join(chunks)
        else:
            try:
                n = int(self.headers.get("Content-Length") or 0)
            except ValueError:
                raise HTTPError(400, "bad Content-Length")
            if n > MAX_BODY:
                raise HTTPError(413, "request body too large (%d bytes; the limit is %d MB)" % (n, MAX_BODY >> 20))
            raw = self.rfile.read(n) if n > 0 else b""
        if not raw.strip():
            raise HTTPError(400, "the request body is empty; expected a JSON object")
        try:
            body = json.loads(raw.decode("utf-8"))
        except (ValueError, UnicodeDecodeError) as e:
            raise HTTPError(400, "the request body is not valid JSON: %s" % e)
        if not isinstance(body, dict):
            raise HTTPError(400, "the request body must be a JSON object")
        return body

    def check_auth(self):
        key = self.app.cfg.get("api_key")
        if not key:
            return
        auth = self.headers.get("Authorization") or ""
        given = auth[7:].strip() if auth.lower().startswith("bearer ") else (self.headers.get("x-api-key") or "").strip()
        if given != key:
            raise HTTPError(401, "invalid or missing API key (send 'Authorization: Bearer KEY' or 'x-api-key: KEY')",
                            "invalid_api_key", "authentication_error")

    def error(self, e, anthropic=False):
        if isinstance(e, BadRequest):
            e = HTTPError(400, str(e), e.code, param=e.param)
        if anthropic:
            etype = {400: "invalid_request_error", 401: "authentication_error", 404: "not_found_error", 413: "request_too_large",
                     429: "rate_limit_error", 503: "overloaded_error"}.get(e.status, "api_error")
            obj = {"type": "error", "error": {"type": etype, "message": str(e)}}
        else:
            obj = {"error": {"message": str(e), "type": e.etype, "code": e.code, "param": e.param}}
        self.send_json(e.status, obj)

    # ------------------------------------------------------------------ routing
    def do_OPTIONS(self):
        self.send_response(204)
        self.cors()
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Authorization, Content-Type, x-api-key, anthropic-version")
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_HEAD(self):
        self.do_GET()

    def do_GET(self):
        path = self.path.split("?", 1)[0]
        try:
            if path in ("/", "/index.html", "/chat"):
                return self.static("index.html")
            if path in ("/status", "/status.html"):
                return self.static("status.html")
            if path == "/favicon.ico" or path == "/favicon.svg":
                return self.static("favicon.svg", "image/svg+xml")
            if path == "/health":
                st = self.app.engine.state
                status = {"ready": "ok", "loading": "loading model"}.get(st, "error")
                return self.send_json(200 if st == "ready" else 503, {"status": status, "loaded": st == "ready", "engine": st})
            self.check_auth()
            if path in ("/v1/models", "/models"):
                a = self.app
                return self.send_json(200, {"object": "list", "data": [{
                    "id": a.cfg["model_name"], "object": "model", "created": int(a.started), "owned_by": "orinfer",
                    "meta": {"context_length": a.ctx, "loaded": a.engine.state == "ready", "vision": a.vision}}]})
            if path in ("/status.json", "/v1/status"):
                return self.send_json(200, self.app.status())
            if path == "/metrics":
                return self.send_bytes(200, prometheus(self.app.status()).encode(), "text/plain; version=0.0.4")
            if path == "/props":
                a = self.app
                return self.send_json(200, {"model_alias": a.cfg["model_name"], "model_path": a.cfg.get("model"), "n_ctx": a.ctx,
                                            "modalities": {"vision": a.vision, "audio": False},
                                            "total_slots": 1, "default_generation_settings": a.cfg["defaults"],
                                            "chat_template": open(a.cfg["chat_template"], encoding="utf-8").read(), "build_info": VERSION})
            if path == "/slots":
                cur = self.app.status()["current"]
                return self.send_json(200, [{"id": 0, "is_processing": cur is not None, "task": cur, "n_ctx": self.app.ctx}])
            raise HTTPError(404, "no such endpoint: GET %s" % path, "not_found")
        except (HTTPError, BadRequest) as e:
            self.error(e)

    def do_POST(self):
        self._t_req = time.time()
        path = self.path.split("?", 1)[0]
        anthropic = path.startswith("/v1/messages")
        try:
            self.check_auth()
            routes = {"/v1/chat/completions": self.chat_completions, "/chat/completions": self.chat_completions,
                      "/v1/completions": self.completions, "/completions": self.completions,
                      "/v1/messages": self.messages, "/v1/messages/count_tokens": self.count_tokens,
                      "/tokenize": self.tokenize, "/detokenize": self.detokenize}
            fn = routes.get(path)
            if not fn:
                raise HTTPError(404, "no such endpoint: POST %s" % path, "not_found")
            body = self.read_body()
            fn(body)
        except (HTTPError, BadRequest) as e:
            if getattr(self, "_sse_started", False):
                self.sse_error(e, anthropic)
            else:
                self.error(e, anthropic)
        except Exception as e:  # never leave a client hanging
            self.app.log("internal error on %s: %r" % (path, e))
            import traceback
            traceback.print_exc()
            err = HTTPError(500, "internal server error: %s" % e, "internal_error")
            if getattr(self, "_sse_started", False):
                self.sse_error(err, anthropic)
            else:
                self.error(err, anthropic)

    def sse_error(self, e, anthropic):
        if isinstance(e, BadRequest):
            e = HTTPError(400, str(e), e.code)
        if anthropic:
            self.sse({"type": "error", "error": {"type": "api_error" if e.status >= 500 else "invalid_request_error", "message": str(e)}},
                     event="error")
        else:
            self.sse({"error": {"message": str(e), "type": e.etype, "code": e.code}})
            self.sse("[DONE]")

    def static(self, name, ctype=None):
        p = os.path.join(HERE, "web", name)
        try:
            with open(p, "rb") as f:
                data = f.read()
        except OSError:
            raise HTTPError(404, "not found")
        self.send_bytes(200, data, ctype or "text/html; charset=utf-8")

    # ------------------------------------------------------------------ shared request path
    def run_job(self, job, ids, sampling, on_token, keepalive=None, segments=None):
        """Queue, then generate. Returns the done event, or None when the client left while queued."""
        app = self.app
        job.client = self.client_address[0]
        try:
            if not app.sched.enter(job, self.client_gone, keepalive):
                job.status = "cancelled"
                job.reason = "client left while queued"
                return None
            try:
                done = app.generate(self, job, ids, sampling, on_token, segments)
                if job.status == "running":
                    job.status = "ok"
                return done
            finally:
                app.sched.leave(job)
        except HTTPError:
            job.status = "error"
            raise
        finally:
            app.record(job)

    def prepare_chat(self, messages, tools, effort):
        """Renders and tokenizes. Returns (segments or None, ids, image tokens): segments only when there are images
        (the engine then gets the segments, since the ids hold image keys, not tokens)."""
        app = self.app
        app.require_ready()
        images = chat.collect_images(messages)
        if images and not app.vision:
            raise BadRequest("image input is not available: the engine runs without the vision projector (mmproj)", code="unsupported_content")
        prompt = app.tmpl.render(messages, tools=tools, reasoning_effort=effort)
        if not images:
            return None, app.tokenize([{"text": prompt}]), 0
        segs = chat.prompt_segments(prompt, images)
        ids = app.tokenize(segs)
        return segs, ids, sum(1 for t in ids if t < 0)

    # ------------------------------------------------------------------ /v1/chat/completions
    def chat_completions(self, body):
        app = self.app
        messages = chat.normalize_openai(body.get("messages"), app.images)
        tools = chat.normalize_tools(body.get("tools"))
        tc = body.get("tool_choice")
        if tc == "none":
            tools = None
        elif tc not in (None, "auto", "required") and not isinstance(tc, dict):
            raise BadRequest("tool_choice must be 'none', 'auto', 'required' or an object", param="tool_choice")
        rf = body.get("response_format")
        if rf and not (isinstance(rf, dict) and rf.get("type") == "text"):
            raise BadRequest("response_format other than 'text' is not supported (no grammar-constrained decoding)", param="response_format")
        if body.get("logprobs"):
            raise BadRequest("logprobs are not supported", param="logprobs")
        kw = body.get("chat_template_kwargs") or {}
        effort = chat.parse_effort(body.get("reasoning_effort", kw.get("reasoning_effort", app.cfg["defaults"].get("reasoning_effort"))))
        sampling = app.sampling(body, ("max_tokens", "max_completion_tokens"))
        stops = stop_list(body.get("stop"))
        stream = bool(body.get("stream"))
        include_usage = stream and bool((body.get("stream_options") or {}).get("include_usage"))
        segs, ids, nimg = self.prepare_chat(messages, tools, effort)
        app.check_context(len(ids), sampling, nimg)
        job = Job("chat", stream)
        job.prep_ms = (time.time() - self._t_req) * 1000
        parser = chat.OutputParser(stops, tools_enabled=bool(tools))
        cid = "chatcmpl-" + job.id
        created = int(time.time())
        model = app.cfg["model_name"]
        tool_index = [0]

        def chunk(delta, finish=None):
            return {"id": cid, "object": "chat.completion.chunk", "created": created, "model": model,
                    "choices": [{"index": 0, "delta": delta, "logprobs": None, "finish_reason": finish}]}

        def emit_events(evs):
            ok = True
            for e in evs:
                if e[0] == "reasoning":
                    ok = self.sse(chunk({"reasoning_content": e[1]})) and ok
                elif e[0] == "content":
                    ok = self.sse(chunk({"content": e[1]})) and ok
                elif e[0] == "tool_call":
                    c = e[1]
                    ok = self.sse(chunk({"tool_calls": [{"index": tool_index[0], "id": c["id"], "type": "function",
                                                         "function": {"name": c["name"], "arguments": c["arguments"]}}]})) and ok
                    tool_index[0] += 1
                elif e[0] == "stop":
                    return False
            return ok

        if stream:
            self.start_sse()
            self._sse_started = True

            def on_token(ev):
                return emit_events(parser.feed_event(ev))

            def keepalive():
                return self.write_raw(b": queued\n\n")

            if not self.sse(chunk({"role": "assistant", "content": ""})):
                return
            done = self.run_job(job, ids, sampling, on_token, keepalive, segs)
            if done is None or self.gone:
                return
            emit_events(parser.finish())
            finish = self.finish_reason(done, parser)
            last = chunk({}, finish)
            last["timings"] = timings(done, job)
            self.sse(last)
            if include_usage:
                u = chunk({})
                u["choices"] = []
                u["usage"] = self.usage(done, parser)
                self.sse(u)
            self.sse("[DONE]")
            return

        def on_token(ev):
            for e in parser.feed_event(ev):
                if e[0] == "stop":
                    return False
            return True

        done = self.run_job(job, ids, sampling, on_token, segments=segs)
        if done is None or self.gone:
            return
        parser.finish()
        msg = {"role": "assistant", "content": parser.content if (parser.content or not parser.tool_calls) else None}
        if parser.reasoning:
            msg["reasoning_content"] = parser.reasoning
        if parser.tool_calls:
            msg["tool_calls"] = [{"id": c["id"], "type": "function", "function": {"name": c["name"], "arguments": c["arguments"]}}
                                 for c in parser.tool_calls]
        self.send_json(200, {"id": cid, "object": "chat.completion", "created": created, "model": model,
                             "choices": [{"index": 0, "message": msg, "logprobs": None, "finish_reason": self.finish_reason(done, parser)}],
                             "usage": self.usage(done, parser), "timings": timings(done, job), "system_fingerprint": VERSION})

    @staticmethod
    def finish_reason(done, parser):
        if parser is not None and parser.tool_calls:
            return "tool_calls"
        return {"stop": "stop", "length": "length", "context": "length", "cancel": "stop"}.get(done.get("reason"), "stop")

    @staticmethod
    def usage(done, parser):
        p, g = done.get("prompt_tokens", 0), done.get("gen_tokens", 0)
        u = {"prompt_tokens": p, "completion_tokens": g, "total_tokens": p + g,
             "prompt_tokens_details": {"cached_tokens": done.get("reused", 0)}}
        vi = done.get("vision") or {}
        if vi.get("images"):
            u["prompt_tokens_details"]["image_tokens"] = vi.get("image_tokens", 0)  # included in prompt_tokens
        if parser is not None:
            u["completion_tokens_details"] = {"reasoning_tokens": parser.reasoning_tokens}
        return u

    # ------------------------------------------------------------------ /v1/completions
    def completions(self, body):
        app = self.app
        app.require_ready()
        prompt = body.get("prompt")
        if isinstance(prompt, list) and len(prompt) == 1 and isinstance(prompt[0], (str, list)):
            prompt = prompt[0]
        if isinstance(prompt, str):
            if not prompt:
                raise BadRequest("'prompt' is empty", param="prompt")
            ids = app.tokenize([{"text": prompt}])
        elif isinstance(prompt, list) and prompt and all(isinstance(t, int) and not isinstance(t, bool) for t in prompt):
            ids = prompt
            if any(t < 0 or t >= 200058 for t in ids):
                raise BadRequest("token id out of range", param="prompt")
        else:
            raise BadRequest("'prompt' must be a string, an array of token ids, or a one-element array of either", param="prompt")
        if body.get("echo"):
            raise BadRequest("echo is not supported", param="echo")
        if body.get("logprobs"):
            raise BadRequest("logprobs are not supported", param="logprobs")
        if body.get("suffix"):
            raise BadRequest("suffix is not supported", param="suffix")
        sampling = app.sampling(body)
        if body.get("max_tokens") is None:
            sampling["max_tokens"] = min(sampling["max_tokens"], 256)
        stopper = chat.StopMatcher(stop_list(body.get("stop")))
        stream = bool(body.get("stream"))
        include_usage = stream and bool((body.get("stream_options") or {}).get("include_usage"))
        app.check_context(len(ids), sampling)
        job = Job("completions", stream)
        cid = "cmpl-" + job.id
        created = int(time.time())
        model = app.cfg["model_name"]
        text = []

        def chunk(t, finish=None):
            return {"id": cid, "object": "text_completion", "created": created, "model": model,
                    "choices": [{"index": 0, "text": t, "logprobs": None, "finish_reason": finish}]}

        def on_token(ev):
            if ev.get("final"):
                return True
            out = stopper.feed(ev["s"])
            if out:
                text.append(out)
                if stream and not self.sse(chunk(out)):
                    return False
            return not stopper.hit

        if stream:
            self.start_sse()
            self._sse_started = True
            done = self.run_job(job, ids, sampling, on_token, lambda: self.write_raw(b": queued\n\n"))
            if done is None or self.gone:
                return
            tail = stopper.flush()
            if tail:
                self.sse(chunk(tail))
            last = chunk("", self.finish_reason(done, None))
            last["timings"] = timings(done, job)
            self.sse(last)
            if include_usage:
                u = chunk("")
                u["choices"] = []
                u["usage"] = self.usage(done, None)
                self.sse(u)
            self.sse("[DONE]")
            return
        done = self.run_job(job, ids, sampling, on_token)
        if done is None or self.gone:
            return
        text.append(stopper.flush())
        self.send_json(200, {"id": cid, "object": "text_completion", "created": created, "model": model,
                             "choices": [{"index": 0, "text": "".join(text), "logprobs": None, "finish_reason": self.finish_reason(done, None)}],
                             "usage": self.usage(done, None), "timings": timings(done, job)})

    # ------------------------------------------------------------------ /v1/messages (Anthropic)
    def anthropic_effort(self, body):
        if body.get("reasoning_effort") is not None:
            return chat.parse_effort(body["reasoning_effort"])
        th = body.get("thinking")
        if isinstance(th, dict) and th.get("type") == "disabled":
            return "none"
        return chat.parse_effort(self.app.cfg["defaults"].get("reasoning_effort"))

    def count_tokens(self, body):
        msgs, tools = chat.normalize_anthropic(body, self.app.images)
        _, ids, _ = self.prepare_chat(msgs, tools, self.anthropic_effort(body))
        self.send_json(200, {"input_tokens": len(ids)})

    def messages(self, body):
        app = self.app
        msgs, tools = chat.normalize_anthropic(body, app.images)
        tc = body.get("tool_choice")
        if isinstance(tc, dict) and tc.get("type") == "none":
            tools = None
        effort = self.anthropic_effort(body)
        show_thinking = not (isinstance(body.get("thinking"), dict) and body["thinking"].get("type") == "disabled")
        sampling = app.sampling(body)
        stops = stop_list(body.get("stop_sequences"), "stop_sequences")
        stream = bool(body.get("stream"))
        segs, ids, nimg = self.prepare_chat(msgs, tools, effort)
        app.check_context(len(ids), sampling, nimg)
        job = Job("messages", stream)
        job.prep_ms = (time.time() - self._t_req) * 1000
        parser = chat.OutputParser(stops, tools_enabled=bool(tools))
        mid = "msg_" + job.id
        model = app.cfg["model_name"]
        sig = "orinfer-local"

        def stop_info(done):
            if parser.stop.hit:
                return "stop_sequence", parser.stop.matched
            if parser.tool_calls:
                return "tool_use", None
            if done.get("reason") in ("length", "context"):
                return "max_tokens", None
            return "end_turn", None

        def usage(done):
            return {"input_tokens": done.get("prompt_tokens", len(ids)) - done.get("reused", 0),
                    "cache_read_input_tokens": done.get("reused", 0), "cache_creation_input_tokens": 0,
                    "output_tokens": done.get("gen_tokens", 0)}

        if not stream:
            def on_token(ev):
                return not any(e[0] == "stop" for e in parser.feed_event(ev))

            done = self.run_job(job, ids, sampling, on_token, segments=segs)
            if done is None or self.gone:
                return
            parser.finish()
            content = []
            if parser.reasoning and show_thinking:
                content.append({"type": "thinking", "thinking": parser.reasoning, "signature": sig})
            if parser.content:
                content.append({"type": "text", "text": parser.content})
            for c in parser.tool_calls:
                content.append({"type": "tool_use", "id": "toolu_" + c["id"][5:], "name": c["name"], "input": json.loads(c["arguments"])})
            reason, seq = stop_info(done)
            self.send_json(200, {"id": mid, "type": "message", "role": "assistant", "model": model, "content": content,
                                 "stop_reason": reason, "stop_sequence": seq, "usage": usage(done), "timings": timings(done, job)})
            return

        # streaming
        self.start_sse()
        self._sse_started = True
        state = {"block": None, "index": -1}

        def open_block(kind, start):
            if state["block"] == kind and kind != "tool_use":
                return True
            ok = close_block()
            state["index"] += 1
            state["block"] = kind
            return self.sse({"type": "content_block_start", "index": state["index"], "content_block": start}, "content_block_start") and ok

        def close_block():
            if state["block"] is None:
                return True
            ok = True
            if state["block"] == "thinking":
                ok = self.sse({"type": "content_block_delta", "index": state["index"], "delta": {"type": "signature_delta", "signature": sig}},
                              "content_block_delta")
            ok = self.sse({"type": "content_block_stop", "index": state["index"]}, "content_block_stop") and ok
            state["block"] = None
            return ok

        def emit_events(evs):
            ok = True
            for e in evs:
                if e[0] == "reasoning" and show_thinking:
                    ok = open_block("thinking", {"type": "thinking", "thinking": "", "signature": ""}) and ok
                    ok = self.sse({"type": "content_block_delta", "index": state["index"], "delta": {"type": "thinking_delta", "thinking": e[1]}},
                                  "content_block_delta") and ok
                elif e[0] == "content":
                    ok = open_block("text", {"type": "text", "text": ""}) and ok
                    ok = self.sse({"type": "content_block_delta", "index": state["index"], "delta": {"type": "text_delta", "text": e[1]}},
                                  "content_block_delta") and ok
                elif e[0] == "tool_call":
                    c = e[1]
                    ok = open_block("tool_use", {"type": "tool_use", "id": "toolu_" + c["id"][5:], "name": c["name"], "input": {}}) and ok
                    ok = self.sse({"type": "content_block_delta", "index": state["index"],
                                   "delta": {"type": "input_json_delta", "partial_json": c["arguments"]}}, "content_block_delta") and ok
                    ok = close_block() and ok
                elif e[0] == "stop":
                    return False
            return ok

        self.sse({"type": "message_start", "message": {"id": mid, "type": "message", "role": "assistant", "model": model, "content": [],
                                                       "stop_reason": None, "stop_sequence": None,
                                                       "usage": {"input_tokens": len(ids), "output_tokens": 0}}}, "message_start")
        done = self.run_job(job, ids, sampling, lambda ev: emit_events(parser.feed_event(ev)),
                            lambda: self.sse({"type": "ping"}, "ping"), segs)
        if done is None or self.gone:
            return
        emit_events(parser.finish())
        close_block()
        reason, seq = stop_info(done)
        self.sse({"type": "message_delta", "delta": {"stop_reason": reason, "stop_sequence": seq}, "usage": usage(done),
                  "timings": timings(done, job)}, "message_delta")
        self.sse({"type": "message_stop"}, "message_stop")

    # ------------------------------------------------------------------ helpers endpoints
    def tokenize(self, body):
        self.app.require_ready()
        content = body.get("content", body.get("text"))
        if not isinstance(content, str):
            raise BadRequest("'content' must be a string", param="content")
        ids = self.app.tokenize([{"text": content}])
        self.send_json(200, {"tokens": ids})

    def detokenize(self, body):
        self.app.require_ready()
        toks = body.get("tokens")
        if not isinstance(toks, list) or not all(isinstance(t, int) and not isinstance(t, bool) for t in toks):
            raise BadRequest("'tokens' must be an array of integers", param="tokens")
        try:
            text = self.app.engine.detokenize(toks)
        except EngineError as e:
            raise HTTPError(503, str(e), e.code)
        self.send_json(200, {"content": text})


def prometheus(st):
    lines = []

    def g(name, value, help_):
        if value is None:
            return
        lines.append("# HELP orinfer_%s %s" % (name, help_))
        lines.append("# TYPE orinfer_%s gauge" % name)
        lines.append("orinfer_%s %s" % (name, value))

    g("engine_loaded", int(st["engine"]["loaded"]), "1 when the model is loaded")
    g("uptime_seconds", st["uptime_s"], "server uptime")
    g("engine_restarts", st["engine"]["restarts"], "engine restarts since start")
    g("queue_length", st["queue_length"], "requests waiting")
    g("busy", int(st["current"] is not None), "1 while a generation runs")
    g("requests_total", st["requests"].get("total", 0), "finished requests")
    last = st.get("last") or {}
    g("last_prefill_tokens_per_second", last.get("prefill_tps"), "prefill speed of the last request")
    g("last_decode_tokens_per_second", last.get("decode_tps"), "decode speed of the last request")
    g("last_ttft_ms", last.get("ttft_ms"), "time to first token of the last request")
    ls = last.get("speculation") or {}
    g("last_spec_tokens_per_round", ls.get("tokens_per_round"), "tokens committed per verify round, last request")
    g("last_spec_accept_rate", ls.get("accept_rate"), "accepted fraction of drafted tokens, last request")
    sp = st.get("speculation") or {}
    g("spec_accept_rate", sp.get("accept_rate"), "accepted fraction of drafted tokens since the engine started")
    g("spec_tokens_per_round", sp.get("tokens_per_round"), "tokens per verify round since the engine started")
    mem = st["memory"]
    g("mem_available_mib", mem.get("mem_available_mib"), "MemAvailable")
    g("engine_rss_mib", mem.get("engine_rss_mib"), "engine process RSS")
    return "\n".join(lines) + "\n"


# ============================================================================= main

def load_config(path, overrides):
    cfg = json.loads(json.dumps(DEFAULT_CONFIG))
    if path:
        with open(path) as f:
            user = json.load(f)
        for k, v in user.items():
            if k == "defaults" and isinstance(v, dict):
                cfg["defaults"].update(v)
            elif not k.startswith("_"):
                cfg[k] = v
    for k, v in overrides.items():
        if v is not None:
            cfg[k] = v
    if cfg.get("speculation") not in ("auto", "off"):
        raise SystemExit("config: speculation must be \"auto\" or \"off\"")
    w = cfg.get("weights")
    if w:
        models = cfg.get("models") or {}
        if w not in models:
            raise SystemExit("config: weights %r is not one of %s" % (w, ", ".join(sorted(models))))
        cfg["model"] = models[w]
    if not cfg.get("model") and not cfg.get("engine_cmd"):
        raise SystemExit("config: set \"weights\" (a key of \"models\") or \"model\" (a GGUF path)")
    global MAX_BODY
    MAX_BODY = int(float(cfg.get("max_body_mb") or 64) * (1 << 20))
    for k in ("log", "engine_log"):
        if cfg.get(k):
            os.makedirs(os.path.dirname(os.path.abspath(cfg[k])), exist_ok=True)
    return cfg


def make_server(app, host, port):
    Handler.app = app

    class Server(ThreadingHTTPServer):
        daemon_threads = True
        allow_reuse_address = True
        request_queue_size = 64

    return Server((host, port), Handler)


def main():
    ap = argparse.ArgumentParser(description="orinfer API server")
    ap.add_argument("--config", default=os.path.join(HERE, "orinfer.json"))
    ap.add_argument("--host")
    ap.add_argument("--port", type=int)
    ap.add_argument("--api-key")
    ap.add_argument("--weights", help="key of the config's 'models' map (ud | ad)")
    ap.add_argument("--speculation", choices=["auto", "off"], help="default speculation mode (overrides the config)")
    a = ap.parse_args()
    cfg = load_config(a.config, {"host": a.host, "port": a.port, "api_key": a.api_key, "weights": a.weights,
                                 "speculation": a.speculation})
    app = App(cfg)
    srv = make_server(app, cfg["host"], cfg["port"])
    app.log("%s: listening on http://%s:%d (model %s, weights %s = %s, speculation %s, API key %s, remote image URLs %s)" % (
        VERSION, cfg["host"], cfg["port"], cfg["model_name"], cfg.get("weights"), cfg.get("model"), cfg.get("speculation"),
        "required" if cfg.get("api_key") else "off", "fetched" if cfg.get("allow_remote_images") else "refused"))
    app.start()
    import signal

    def on_term(*_):
        threading.Thread(target=srv.shutdown, daemon=True).start()

    signal.signal(signal.SIGTERM, on_term)
    try:
        srv.serve_forever(poll_interval=0.5)
    except KeyboardInterrupt:
        pass
    finally:
        app.log("shutting down")
        app.shutdown()
        srv.server_close()


if __name__ == "__main__":
    main()
