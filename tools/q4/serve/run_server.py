#!/usr/bin/env python3
"""Start the orinfer HTTP server of branch gigachat4-serve (unchanged) with the "qwen4" model profile registered.

usage: run_server.py --config CONFIG.json [server.py options]
       ORINFER_SERVE=/path/to/serve (default /data/orinfer-gserve/serve)
       ORINFER_SLOTS=N (default 1): admit N generations at once (the engine must run with --agents N); see
       q4concurrent.py. 1 = the stock single-generation scheduler.

server.py chooses a profile by name through profiles.get(), which only knows inkling2 and gigachat4; importing this
directory's qwen4.py first adds "qwen4" to profiles.PROFILES, then server.py runs as __main__ in this process.
"""
import importlib.util
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
# a bundle carries server.py next to this file; otherwise the gigachat4-serve worktree
SERVE = os.environ.get("ORINFER_SERVE", HERE if os.path.exists(os.path.join(HERE, "server.py")) else "/data/orinfer-gserve/serve")
sys.path.insert(0, SERVE)
sys.path.insert(0, HERE)
import profiles  # noqa: E402,F401
import qwen4  # noqa: E402,F401  -- registers the profile
import q4concurrent  # noqa: E402

# server.py is imported as a module (not run as __main__) so the q4 concurrency hook can replace its Scheduler
# before the app is built; it is then started through its own main().
path = os.path.join(SERVE, "server.py")
sys.argv[0] = path
spec = importlib.util.spec_from_file_location("orinfer_server", path)
server = importlib.util.module_from_spec(spec)
sys.modules["orinfer_server"] = server
spec.loader.exec_module(server)
q4concurrent.install(server)
server.main()
