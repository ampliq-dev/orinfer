#!/bin/bash
# start a GigaChat4 bundle server, run bench_client, stop the server (under gpu-run, the bundle's declared size)
B=$1; PORT=$2
python3 $B/serve/server.py --config $B/g4serve.json > $B/bench_server_stdout.log 2>&1 &
SP=$!
python3 $B/bench_client.py $PORT $B/bench.json $B/prompts/*.txt > $B/bench.log 2>&1
kill $SP; sleep 5; kill -9 $SP 2>/dev/null; pkill -f "$B/g4_full"; sleep 3
