"""Client for the resident engine process (`orinfer <model> serve`, or serve/mock_engine.py).

The engine speaks JSON lines (serve/PROTOCOL.md): requests on its stdin, events on its stdout, logs on its
stderr. Requests that carry an "rid" (tokenize, detokenize, status) are answered at once, even while a
generation runs; "generate" events carry the generation's "id".
"""
import json
import os
import queue
import subprocess
import threading
import time
import uuid


class EngineError(Exception):
    def __init__(self, message, code="engine_error"):
        super().__init__(message)
        self.code = code


class EngineProcess:
    def __init__(self, argv, cwd=None, log_path=None, env=None, log=print):
        self.argv = list(argv)
        self.cwd = cwd
        self.log_path = log_path
        self.env = env
        self.log = log
        self.proc = None
        self.state = "stopped"  # stopped | loading | ready | dead
        self.ready_info = {}
        self.started_at = None
        self.loaded_at = None
        self.exit_code = None
        self._wlock = threading.Lock()
        self._rpc = {}
        self._gens = {}
        self._mu = threading.Lock()
        self._ready_ev = threading.Event()

    # ------------------------------------------------------------------ lifecycle
    def start(self):
        logf = open(self.log_path, "ab", buffering=0) if self.log_path else subprocess.DEVNULL
        env = dict(os.environ)
        if self.env:
            env.update(self.env)
        self.state = "loading"
        self.ready_info = {}
        self.exit_code = None
        self._ready_ev.clear()
        self.started_at = time.time()
        self.proc = subprocess.Popen(self.argv, cwd=self.cwd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=logf,
                                     env=env, bufsize=0, start_new_session=True)
        if logf is not subprocess.DEVNULL:
            logf.close()
        threading.Thread(target=self._reader, args=(self.proc,), daemon=True, name="engine-reader").start()
        self.log("engine: started pid %d: %s" % (self.proc.pid, " ".join(self.argv)))

    def wait_ready(self, timeout):
        self._ready_ev.wait(timeout)
        return self.state == "ready"

    def stop(self, timeout=15):
        p = self.proc
        if not p or p.poll() is not None:
            self.state = "stopped"
            return
        try:
            self.send({"op": "quit"})
            p.stdin.close()
        except (OSError, ValueError, EngineError):
            pass
        try:
            p.wait(timeout)
        except subprocess.TimeoutExpired:
            p.terminate()
            try:
                p.wait(5)
            except subprocess.TimeoutExpired:
                p.kill()
                p.wait()
        self.state = "stopped"

    def alive(self):
        return self.proc is not None and self.proc.poll() is None

    @property
    def pid(self):
        return self.proc.pid if self.proc else None

    # ------------------------------------------------------------------ I/O
    def _reader(self, proc):
        for raw in proc.stdout:
            line = raw.decode("utf-8", "replace").strip()
            if not line:
                continue
            try:
                ev = json.loads(line)
            except ValueError:
                self.log("engine: non-JSON line on stdout: %r" % line[:200])
                continue
            self._dispatch(ev)
        code = proc.wait()
        if proc is not self.proc:
            return
        self.exit_code = code
        if self.state != "stopped":
            self.state = "dead"
            self.log("engine: exited with code %s" % code)
        self._ready_ev.set()
        dead = {"ev": "dead", "code": code}
        with self._mu:
            qs = list(self._rpc.values()) + list(self._gens.values())
        for q in qs:
            q.put(dead)

    def _dispatch(self, ev):
        kind = ev.get("ev")
        if kind == "ready":
            self.ready_info = ev
            self.state = "ready"
            self.loaded_at = time.time()
            self.log("engine: ready in %.1f s (ctx %s)" % (ev.get("load_s", 0), ev.get("ctx")))
            self._ready_ev.set()
            return
        with self._mu:
            rid, gid = ev.get("rid"), ev.get("id")
            q = self._rpc.get(rid) if rid else None
            if q is None and gid:
                q = self._gens.get(gid)
        if q is not None:
            q.put(ev)
        elif kind == "error":
            self.log("engine: error %s: %s" % (ev.get("code"), ev.get("msg")))
            if self.state == "loading":
                self._ready_ev.set()
        elif kind not in ("bye", "reset"):
            self.log("engine: unrouted event %s" % json.dumps(ev)[:200])

    def send(self, obj):
        data = (json.dumps(obj, ensure_ascii=False) + "\n").encode("utf-8")
        with self._wlock:
            if not self.alive():
                raise EngineError("the engine is not running", "engine_down")
            try:
                self.proc.stdin.write(data)
                self.proc.stdin.flush()
            except (OSError, ValueError):
                raise EngineError("the engine is not running", "engine_down")

    def rpc(self, obj, timeout=60):
        rid = uuid.uuid4().hex
        q = queue.Queue()
        with self._mu:
            self._rpc[rid] = q
        try:
            self.send(dict(obj, rid=rid))
            try:
                ev = q.get(timeout=timeout)
            except queue.Empty:
                raise EngineError("the engine did not answer %s in %d s" % (obj.get("op"), timeout), "engine_timeout")
        finally:
            with self._mu:
                self._rpc.pop(rid, None)
        if ev.get("ev") == "dead":
            raise EngineError("the engine exited", "engine_down")
        if ev.get("ev") == "error":
            raise EngineError(ev.get("msg", "engine error"), ev.get("code", "engine_error"))
        return ev

    # ------------------------------------------------------------------ operations
    def tokenize(self, segments):
        return self.rpc({"op": "tokenize", "input": segments})["ids"]

    def detokenize(self, ids):
        return self.rpc({"op": "detokenize", "ids": ids})["text"]

    def status(self, timeout=5):
        return self.rpc({"op": "status"}, timeout=timeout)

    def generate(self, gid, params):
        """Starts a generation; returns the queue its events arrive on. Call release(gid) when done."""
        q = queue.Queue()
        with self._mu:
            self._gens[gid] = q
        try:
            self.send(dict(params, op="generate", id=gid))
        except EngineError:
            self.release(gid)
            raise
        return q

    def cancel(self, gid):
        try:
            self.send({"op": "cancel", "id": gid})
        except EngineError:
            pass

    def release(self, gid):
        with self._mu:
            self._gens.pop(gid, None)
