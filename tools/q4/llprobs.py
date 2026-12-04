# llama-server top-k logprobs per prompt prefix (rows 0..T-1) -> json; run inside one gpu-run model job
import json, subprocess, sys, time, urllib.request, os, signal, ast
toks = ast.literal_eval(open(sys.argv[1]).read()); out = sys.argv[2]
cmd = ["/data/ref-qwen4-llama/build/bin/llama-server", "-m", "/data/models/qwen4-35b-a3b/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf",
       "--host", "127.0.0.1", "--port", "8191", "-ngl", "99", "-fa", "on", "-c", "4096", "-np", "1", "--cache-ram", "0",
       "-ot", "per_layer_token_embd=CPU", "--load-mode", "mmap", "--lazy-mode", "on"]
p = subprocess.Popen(cmd, stdout=open(out + ".log", "w"), stderr=subprocess.STDOUT, start_new_session=True)
try:
    for _ in range(200):
        try:
            if urllib.request.urlopen("http://127.0.0.1:8191/health", timeout=5).status == 200: break
        except Exception: pass
        time.sleep(2)
    res = []
    for k in range(1, len(toks) + 1):
        body = {"prompt": toks[:k], "n_predict": 1, "n_probs": 64, "temperature": 0, "cache_prompt": False, "post_sampling_probs": False}
        r = urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:8191/completion", json.dumps(body).encode(), {"Content-Type": "application/json"}), timeout=120)
        j = json.loads(r.read()); cp = j["completion_probabilities"][0]
        res.append([[t["id"], t["logprob"]] for t in cp["top_logprobs"]])
    json.dump(res, open(out, "w"))
finally:
    os.killpg(p.pid, signal.SIGTERM); p.wait(60)
