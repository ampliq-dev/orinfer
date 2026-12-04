# llama-server greedy continuation of a token prompt (n tokens), plain; prints ids. One gpu-run model job.
import json, subprocess, sys, time, urllib.request, os, signal, ast
toks = ast.literal_eval(open(sys.argv[1]).read()); n = int(sys.argv[2])
extra = sys.argv[3:]
cmd = ["/data/ref-qwen4-llama/build/bin/llama-server", "-m", "/data/models/qwen4-35b-a3b/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf",
       "--host", "127.0.0.1", "--port", "8191", "-ngl", "99", "-fa", "on", "-c", "16384", "-np", "1", "--cache-ram", "0",
       "-ot", "per_layer_token_embd=CPU", "--load-mode", "mmap", "--lazy-mode", "on"] + extra
root = os.environ.get("DATA_ROOT", "/data")
cmd = [c.replace("/data", root) for c in cmd]
p = subprocess.Popen(cmd, stdout=open(os.devnull, "w"), stderr=subprocess.STDOUT, start_new_session=True)
try:
    for _ in range(200):
        try:
            if urllib.request.urlopen("http://127.0.0.1:8191/health", timeout=5).status == 200: break
        except Exception: pass
        time.sleep(2)
    body = {"prompt": toks, "n_predict": n, "temperature": 0, "cache_prompt": False, "ignore_eos": True, "return_tokens": True}
    j = json.loads(urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:8191/completion", json.dumps(body).encode(), {"Content-Type": "application/json"}), timeout=600).read())
    print(" ".join(map(str, j["tokens"])))
finally:
    os.killpg(p.pid, signal.SIGTERM); p.wait(60)
