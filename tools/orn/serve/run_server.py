#!/usr/bin/env python3
"""Start the orinfer HTTP server of branch gigachat4-serve (unchanged) with the "ornith" model profile registered.

usage: run_server.py --config CONFIG.json [server.py options]
       ORINFER_SERVE=/path/to/serve (default /data/orinfer-gserve/serve)

server.py chooses a profile by name through profiles.get(), which only knows inkling2 and gigachat4; importing this
directory's ornith.py first adds "ornith" to profiles.PROFILES, then server.py runs as __main__ in this process.
"""
import os
import runpy
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
# a bundle carries server.py next to this file; otherwise the gigachat4-serve worktree
SERVE = os.environ.get("ORINFER_SERVE", HERE if os.path.exists(os.path.join(HERE, "server.py")) else "/data/orinfer-gserve/serve")
sys.path.insert(0, SERVE)
sys.path.insert(0, HERE)
import profiles  # noqa: E402,F401
import ornith  # noqa: E402,F401  -- registers the profile

sys.argv[0] = os.path.join(SERVE, "server.py")
runpy.run_path(sys.argv[0], run_name="__main__")
