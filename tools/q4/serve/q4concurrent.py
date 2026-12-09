"""Several generations in flight through one engine process (`ORINFER_SLOTS` > 1).

The scheduler of the orinfer HTTP server (branch gigachat4-serve) admits one generation at a time. The q4 engine
started with `--agents N` decodes N sessions at once (round-robin rounds, batched steps: see STATUS-concurrent.md),
so the HTTP layer must let up to N generate requests reach it at the same time.

`install(server)` replaces `server.Scheduler` with an N-slot version that keeps everything else: the queue and its
max_queue limit, the client-gone checks while waiting, `leave`, and the `snapshot()` shape the status endpoint uses
(one "current" job + the waiting list, though here the current job is simply the oldest running one).

Off by default: ORINFER_SLOTS unset or 1 keeps the original class, so the HTTP surface and its behaviour are
unchanged unless the operator asks for concurrency.
"""
import collections
import os
import time


def install(server):
    n = int(os.environ.get("ORINFER_SLOTS", "1") or 1)
    if n <= 1:
        return n
    base = server.Scheduler

    class ConcurrentScheduler(base):
        def __init__(self, max_queue):
            super().__init__(max_queue)
            self.slots = n
            self.running = collections.deque()

        def enter(self, job, gone, keepalive=None):
            with self.cv:
                if len(self.waiting) >= self.max_queue:
                    raise server.HTTPError(429, "the server is busy: %d requests are already queued" % len(self.waiting),
                                           "rate_limit_exceeded", "rate_limit_error")
                self.waiting.append(job)
                last = time.time()
                while not (len(self.running) < self.slots and self.waiting[0] is job):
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
                self.running.append(job)
                return True

        def leave(self, job):
            with self.cv:
                try:
                    self.running.remove(job)
                except ValueError:
                    pass
                self.cv.notify_all()

        def snapshot(self):
            with self.cv:
                return (self.running[0] if self.running else None), list(self.waiting)

    server.Scheduler = ConcurrentScheduler
    print("serve: %d concurrent engine slots (engine --agents must match)" % n)
    return n
