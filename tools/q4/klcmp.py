# ref logits (npy) vs engine logits (f32 rows) and llama top-k logprobs (json): top-1 agreement, |dlogprob| of ref top-1,
# KL(ref || x) restricted to the top-64 of x (missing mass ignored)
import sys, json, numpy as np
R = np.load(sys.argv[1]).astype(np.float64); T = R.shape[0]
def lsm(x): m = x.max(-1, keepdims=True); return x - m - np.log(np.exp(x - m).sum(-1, keepdims=True))
lr = lsm(R); top = R.argmax(1)
A = np.fromfile(sys.argv[2], np.float32).reshape(-1, R.shape[1]).astype(np.float64)[:T]; la = lsm(A)
tabs = [("engine", lambda t: {int(i): la[t, i] for i in np.argsort(-la[t])[:64]})]
if len(sys.argv) > 3:
    L = json.load(open(sys.argv[3]))
    tabs.append(("llama", lambda t: {int(i): v for i, v in L[t]}))
for name, get in tabs:
    agree, dl, kl = 0, [], []
    for t in range(T):
        d = get(t); best = max(d, key=d.get); agree += best == top[t]
        dl.append(abs(d.get(int(top[t]), -30) - lr[t, top[t]]))
        kl.append(sum(np.exp(lr[t, i]) * (lr[t, i] - v) for i, v in d.items()))
    print("%-7s top1 %d/%d  |dlogp(ref top1)| med %.4f max %.4f  KL(top64) med %.4f max %.4f" % (name, agree, T, np.median(dl), max(dl), np.median(kl), max(kl)))
