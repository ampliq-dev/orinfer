// q4_prefix.h — in-process prefix cache for the Qwen4 engine (included inside namespace qw by q4.cu after Engine).
//
// A saved state at a token-prefix boundary P is everything a cold prefill of the first P tokens leaves behind outside
// the per-request scratch:
//   * attention K/V + indexer raw keys [0, P) and pooled keys [0, P / KPOOL) of every attention layer, including the
//     MTP layer when the prompt was prefilled with MTP rows (use_spec / mtp_prompt);
//   * the M-RoPE position table rpt [0, P) and rdelta (images advance rope positions);
//   * GDN S + conv ring of every GDN layer, the PLE ring, and the final trunk residual X + its squared partials
//     (the head recomputes the prompt-end logits from these without another prefill);
//   * the prompt tokens (keys for matching; engine seq tokens for PLE/verify) and whether MTP state is included.
//
// Storage is split so interval checkpoints of one prompt do not duplicate the attention cache:
//   PrefixStore  one prompt's attention K/V/indexer/rpt rows [0, Lmax) + token vectors (shared by its checkpoints);
//   PrefixEntry  one prefix length P <= Lmax: the recurrent GDN state (64 MiB), PLE ring, X/parts, metadata and a
//                shared_ptr to the store.  An 8k checkpoint costs ~291 MiB (0.23 GiB attention store + 64 MiB GDN).
//
// Prefix identity uses a block hash chain every PFX_BLOCK = 256 tokens; an entry also stores the full prefix hash
// (length-tagged tail) and the exact tokens are compared before a restore, so a hash collision cannot corrupt a run.
// The cache is a global LRU bounded by --prefix-memory-gib bytes (entries of all prompts/sessions share the budget).
// Saving plans a bounded set of checkpoints up to Lmax (the prompt end if it fits, else the longest block boundary that
// fits): dot every 256 tokens early + powers of two + farthest-point fill, split at those positions during prefill.
// Restore picks the longest cached entry whose tokens are a prefix of the request (requires MTP state for a spec
// request) and copies only that state; the suffix is prefilled as usual. Chunk boundaries do not change arithmetic
// (the chunk path is split-independent), so restored and cold prefill logits are bit-identical.
#pragma once
// (<vector>, <memory>, <algorithm>, <cstring>, <climits>, <string>, <cstdio> come from q4.cu)

constexpr int PFX_BLOCK = 256;
constexpr uint64_t PFX_HASH_SEED = 0x9E3779B97F4A7C15ULL;

inline long long pfx_abs(long long x) { return x < 0 ? -x : x; }
inline uint64_t pfx_mix64(uint64_t x) {
    x ^= x >> 30; x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27; x *= 0x94d049bb133111ebULL;
    x ^= x >> 31;
    return x;
}
inline uint64_t pfx_hash_block(uint64_t h, const int* t, int n) {
    h ^= (uint64_t) (uint32_t) n + 0x9E3779B97F4A7C15ULL;
    for (int i = 0; i < n; ++i) {
        h ^= (uint64_t) (uint32_t) t[i];
        h *= 1099511628211ULL;
    }
    return pfx_mix64(h);
}
// hash of a prefix: chain of 256-token blocks, then the fixed-length tail and the total length
inline uint64_t pfx_hash_tail(uint64_t h, const int* t, int n, int total) {
    if (n) h = pfx_hash_block(h, t, n);
    return pfx_mix64(h ^ (uint64_t) (uint32_t) total);
}
inline uint64_t pfx_hash_prefix(const std::vector<int>& keys, int len) {
    uint64_t h = PFX_HASH_SEED;
    const int full = len / PFX_BLOCK;
    for (int b = 0; b < full; ++b) h = pfx_hash_block(h, keys.data() + (size_t) b * PFX_BLOCK, PFX_BLOCK);
    const int rem = len - full * PFX_BLOCK;
    return pfx_hash_tail(h, keys.data() + (size_t) full * PFX_BLOCK, rem, len);
}
// same from precomputed block hashes bh[0..full] (bh[b] = hash after b complete blocks)
inline uint64_t pfx_hash_prefix_bh(const std::vector<int>& keys, int len, const std::vector<uint64_t>& bh) {
    const int full = len / PFX_BLOCK;
    const int rem = len - full * PFX_BLOCK;
    return pfx_hash_tail(bh[full], keys.data() + (size_t) full * PFX_BLOCK, rem, len);
}

struct PrefixAttn {
    half* k = nullptr;
    half* v = nullptr;
    float* ikr = nullptr;
    float* ikp = nullptr;
};
struct PrefixStore {
    int max_len = 0;
    bool has_mtp = false;
    std::vector<int> layers;          // attention layer ids stored (trunk + MTP when has_mtp)
    std::vector<PrefixAttn> a;        // same order as layers
    int4* rpt = nullptr;              // [max_len]
    std::vector<int> keys, seq;       // prefix tokens [0, max_len) (keys = image keys / tokens, seq = engine tokens)
    size_t bytes = 0;
    ~PrefixStore() {
        for (auto& x : a) {
            if (x.k) cudaFree(x.k);
            if (x.v) cudaFree(x.v);
            if (x.ikr) cudaFree(x.ikr);
            if (x.ikp) cudaFree(x.ikp);
        }
        if (rpt) cudaFree(rpt);
    }
};
struct PrefixEntry {
    std::shared_ptr<PrefixStore> store;
    int len = 0;
    uint64_t hash = 0;
    uint64_t stamp = 0;
    int rdelta = 0;
    bool has_mtp = false;
    uint8_t* buf = nullptr;           // gdn states | pring | X | parts
    uint8_t* gdn = nullptr;
    float* pring = nullptr;
    float* X = nullptr;
    float* parts = nullptr;
    size_t bytes = 0;
    ~PrefixEntry() { if (buf) cudaFree(buf); }
};
struct PrefixCache;
struct PrefixPlan {
    PrefixCache* pc = nullptr;        // forward declaration is below; plan only used with PrefixCache methods
    std::shared_ptr<PrefixStore> store;
    std::vector<int> ckpts;
    int max_len = 0;
    int next = 0;
    bool with_mtp = false;
    bool active() const { return store && !ckpts.empty(); }
};

struct PrefixCache {
    Engine& e;
    size_t cap = 0;                   // total bytes (device + token vectors) allowed
    uint64_t clock = 0;
    long hits = 0, misses = 0, saves = 0, evictions = 0, restores = 0;
    std::vector<std::unique_ptr<PrefixEntry>> entries;
    size_t gdn_bytes = 0, pring_bytes = 0, x_bytes = 0, parts_bytes = 0, entry_bytes = 0;
    int n_attn_trunk = 0;
    bool mtp_avail = false;

    explicit PrefixCache(Engine& eng, size_t cap_bytes) : e(eng), cap(cap_bytes) {
        for (int il = 0; il < NL; ++il) {
            if (e.m.L[il].attn && e.ast[il].k) ++n_attn_trunk;
            if (e.gst[il].S) gdn_bytes += GDN_S_BYTES + GDN_CONV_BYTES;
        }
        mtp_avail = e.mtp_on && e.ast[MTP_LAYER].k != nullptr;
        pring_bytes = (size_t) PLE_RING * HCD * 4;
        x_bytes = (size_t) HCD * 4;
        parts_bytes = (size_t) HC * PSTRIDE * 4;
        entry_bytes = gdn_bytes + pring_bytes + x_bytes + parts_bytes;
    }
    static size_t store_bytes_for(int max_len, size_t nlayers) {
        if (max_len <= 0 || nlayers == 0) return 0;
        const size_t nb = (size_t) (max_len / KPOOL);
        const size_t per = (size_t) max_len * ((size_t) ATT_KV * ATT_D * sizeof(half) * 2 + (size_t) IDX_D * sizeof(float)) +
                           nb * (size_t) IDX_D * sizeof(float);
        return nlayers * per + (size_t) max_len * sizeof(int4) + (size_t) max_len * 4 * 2;
    }
    std::vector<int> layers_for(bool with_mtp) const {
        std::vector<int> ls;
        for (int il = 0; il < NL; ++il) if (e.m.L[il].attn && e.ast[il].k) ls.push_back(il);
        if (with_mtp && mtp_avail) ls.push_back(MTP_LAYER);
        return ls;
    }
    size_t total_bytes() const {
        size_t s = 0;
        std::vector<const PrefixStore*> seen;
        for (auto& up : entries) {
            s += up->bytes;
            const PrefixStore* p = up->store.get();
            bool f = false;
            for (const PrefixStore* q : seen) if (q == p) { f = true; break; }
            if (!f) { seen.push_back(p); s += p->bytes; }
        }
        return s;
    }
    void drop(size_t idx) {
        entries.erase(entries.begin() + (long) idx);
        ++evictions;
    }
    void enforce_cap() {
        while (total_bytes() > cap && !entries.empty()) {
            size_t best = 0;
            for (size_t i = 1; i < entries.size(); ++i) if (entries[i]->stamp < entries[best]->stamp) best = i;
            drop(best);
        }
    }
    void evict_for(size_t extra) {
        while (!entries.empty() && total_bytes() + extra > cap) {
            size_t best = 0;
            for (size_t i = 1; i < entries.size(); ++i) if (entries[i]->stamp < entries[best]->stamp) best = i;
            drop(best);
        }
    }
    std::shared_ptr<PrefixStore> alloc_store(int max_len, bool with_mtp, const std::vector<int>& keys, const std::vector<int>& seq) {
        auto st = std::make_shared<PrefixStore>();
        st->max_len = max_len;
        st->has_mtp = with_mtp;
        st->layers = layers_for(with_mtp);
        const int nb = max_len / KPOOL;
        for (int il : st->layers) {
            PrefixAttn pa;
            CK(cudaMalloc(&pa.k, (size_t) max_len * ATT_KV * ATT_D * sizeof(half)));
            CK(cudaMalloc(&pa.v, (size_t) max_len * ATT_KV * ATT_D * sizeof(half)));
            CK(cudaMalloc(&pa.ikr, (size_t) max_len * IDX_D * sizeof(float)));
            if (nb > 0) CK(cudaMalloc(&pa.ikp, (size_t) nb * IDX_D * sizeof(float)));
            st->a.push_back(pa);
        }
        CK(cudaMalloc(&st->rpt, (size_t) max_len * sizeof(int4)));
        st->keys.assign(keys.begin(), keys.begin() + max_len);
        st->seq.assign(seq.begin(), seq.begin() + max_len);
        st->bytes = store_bytes_for(max_len, st->layers.size());
        return st;
    }
    // copy engine attention rows [a, b) (and pooled blocks [a/KPOOL, b/KPOOL) and rpt rows) into the store
    void copy_rows(PrefixStore& st, int a, int b) {
        if (b <= a) return;
        const size_t rkv = (size_t) ATT_KV * ATT_D;
        for (size_t j = 0; j < st.layers.size(); ++j) {
            const int il = st.layers[j];
            const AttState& as = e.ast[il];
            PrefixAttn& sa = st.a[j];
            CK(cudaMemcpyAsync(sa.k + (size_t) a * rkv, as.k + (size_t) a * rkv, (size_t) (b - a) * rkv * sizeof(half), cudaMemcpyDeviceToDevice, e.st));
            CK(cudaMemcpyAsync(sa.v + (size_t) a * rkv, as.v + (size_t) a * rkv, (size_t) (b - a) * rkv * sizeof(half), cudaMemcpyDeviceToDevice, e.st));
            CK(cudaMemcpyAsync(sa.ikr + (size_t) a * IDX_D, as.ikr + (size_t) a * IDX_D, (size_t) (b - a) * IDX_D * sizeof(float),
                               cudaMemcpyDeviceToDevice, e.st));
            const int lo = a / KPOOL, hi = b / KPOOL;
            if (hi > lo && sa.ikp)
                CK(cudaMemcpyAsync(sa.ikp + (size_t) lo * IDX_D, as.ikp + (size_t) lo * IDX_D, (size_t) (hi - lo) * IDX_D * sizeof(float),
                                   cudaMemcpyDeviceToDevice, e.st));
        }
        CK(cudaMemcpyAsync(st.rpt + a, e.rpt + a, (size_t) (b - a) * sizeof(int4), cudaMemcpyDeviceToDevice, e.st));
    }
    void save_checkpoint(std::shared_ptr<PrefixStore> st, int len) {
        if (len <= 0 || len > st->max_len) return;
        const uint64_t hash = pfx_hash_prefix(st->keys, len);
        for (auto& up : entries)
            if (up->len == len && up->hash == hash && up->has_mtp == st->has_mtp) {
                if (std::equal(st->keys.begin(), st->keys.begin() + len, up->store->keys.begin())) { up->stamp = ++clock; return; }
            }
        auto en = std::make_unique<PrefixEntry>();
        en->store = st;
        en->len = len;
        en->hash = hash;
        en->has_mtp = st->has_mtp;
        en->rdelta = e.rdelta;
        en->bytes = entry_bytes;
        CK(cudaMalloc(&en->buf, entry_bytes));
        uint8_t* p = en->buf;
        en->gdn = p; p += gdn_bytes;
        en->pring = reinterpret_cast<float*>(p); p += pring_bytes;
        en->X = reinterpret_cast<float*>(p); p += x_bytes;
        en->parts = reinterpret_cast<float*>(p);
        size_t off = 0;
        for (int il = 0; il < NL; ++il) {
            if (!e.gst[il].S) continue;
            CK(cudaMemcpyAsync(en->gdn + off, e.gst[il].S, GDN_S_BYTES, cudaMemcpyDeviceToDevice, e.st)); off += GDN_S_BYTES;
            CK(cudaMemcpyAsync(en->gdn + off, e.gst[il].conv, GDN_CONV_BYTES, cudaMemcpyDeviceToDevice, e.st)); off += GDN_CONV_BYTES;
        }
        CK(cudaMemcpyAsync(en->pring, e.s.pring, pring_bytes, cudaMemcpyDeviceToDevice, e.st));
        CK(cudaMemcpyAsync(en->X, e.s.X, x_bytes, cudaMemcpyDeviceToDevice, e.st));
        CK(cudaMemcpyAsync(en->parts, e.s.parts, parts_bytes, cudaMemcpyDeviceToDevice, e.st));
        CK(cudaStreamSynchronize(e.st));
        en->stamp = ++clock;
        entries.push_back(std::move(en));
        ++saves;
        enforce_cap();
    }
    // longest cached entry whose tokens are a prefix of keys (and has MTP state if need_mtp)
    PrefixEntry* find(const std::vector<int>& keys, bool need_mtp) {
        const int n = (int) keys.size();
        const int full = n / PFX_BLOCK;
        std::vector<uint64_t> bh(full + 1);
        bh[0] = PFX_HASH_SEED;
        for (int b = 0; b < full; ++b) bh[b + 1] = pfx_hash_block(bh[b], keys.data() + (size_t) b * PFX_BLOCK, PFX_BLOCK);
        PrefixEntry* best = nullptr;
        for (auto& up : entries) {
            PrefixEntry* en = up.get();
            const int L = en->len;
            if (L <= 0 || L > n || L > e.max_ctx) continue;
            if (best && L <= best->len) continue;
            if (need_mtp && !en->has_mtp) continue;
            if (!en->store || (int) en->store->keys.size() < L) continue;
            if (pfx_hash_prefix_bh(keys, L, bh) != en->hash) continue;
            if (!std::equal(keys.begin(), keys.begin() + L, en->store->keys.begin())) continue;
            best = en;
        }
        return best;
    }
    // copy an entry's state into the engine and set seq / rope positions / hprev
    void restore(PrefixEntry* en) {
        const int L = en->len;
        PrefixStore& st = *en->store;
        const size_t rkv = (size_t) ATT_KV * ATT_D;
        for (size_t j = 0; j < st.layers.size(); ++j) {
            const int il = st.layers[j];
            if (il == MTP_LAYER && !(e.mtp_on && en->has_mtp)) continue;
            const PrefixAttn& sa = st.a[j];
            AttState& as = e.ast[il];
            CK(cudaMemcpyAsync(as.k, sa.k, (size_t) L * rkv * sizeof(half), cudaMemcpyDeviceToDevice, e.st));
            CK(cudaMemcpyAsync(as.v, sa.v, (size_t) L * rkv * sizeof(half), cudaMemcpyDeviceToDevice, e.st));
            CK(cudaMemcpyAsync(as.ikr, sa.ikr, (size_t) L * IDX_D * sizeof(float), cudaMemcpyDeviceToDevice, e.st));
            const int nblk = L / KPOOL;
            if (nblk > 0 && sa.ikp)
                CK(cudaMemcpyAsync(as.ikp, sa.ikp, (size_t) nblk * IDX_D * sizeof(float), cudaMemcpyDeviceToDevice, e.st));
        }
        CK(cudaMemcpyAsync(e.rpt, st.rpt, (size_t) L * sizeof(int4), cudaMemcpyDeviceToDevice, e.st));
        size_t off = 0;
        for (int il = 0; il < NL; ++il) {
            if (!e.gst[il].S) continue;
            CK(cudaMemcpyAsync(e.gst[il].S, en->gdn + off, GDN_S_BYTES, cudaMemcpyDeviceToDevice, e.st)); off += GDN_S_BYTES;
            CK(cudaMemcpyAsync(e.gst[il].conv, en->gdn + off, GDN_CONV_BYTES, cudaMemcpyDeviceToDevice, e.st)); off += GDN_CONV_BYTES;
        }
        CK(cudaMemcpyAsync(e.s.pring, en->pring, pring_bytes, cudaMemcpyDeviceToDevice, e.st));
        CK(cudaMemcpyAsync(e.s.X, en->X, x_bytes, cudaMemcpyDeviceToDevice, e.st));
        CK(cudaMemcpyAsync(e.s.parts, en->parts, parts_bytes, cudaMemcpyDeviceToDevice, e.st));
        e.seq.assign(st.seq.begin(), st.seq.begin() + L);
        e.rdelta = en->rdelta;
        int pos = L, rpos = L + en->rdelta;
        CK(cudaMemcpyAsync(e.s.pos, &pos, 4, cudaMemcpyHostToDevice, e.st));
        CK(cudaMemcpyAsync(e.s.rpos, &rpos, 4, cudaMemcpyHostToDevice, e.st));
        if (e.mtp_on && en->has_mtp) CK(cudaMemcpyAsync(e.hprev, en->X, x_bytes, cudaMemcpyDeviceToDevice, e.st));
        CK(cudaStreamSynchronize(e.st));
        en->stamp = ++clock;
        ++hits;
        ++restores;
    }
    // longest prefix of keys shared with any cached prompt's token store, floored to PFX_BLOCK (a checkpoint hint for
    // the first shared-prefix miss: it turns the next shared-prefix request into an exact hit)
    int lcp_hint(const std::vector<int>& keys, int start) const {
        const int n = (int) keys.size();
        int best = start;
        std::vector<const PrefixStore*> seen;
        for (auto& up : entries) {
            const PrefixStore* p = up->store.get();
            bool f = false;
            for (const PrefixStore* q : seen) if (q == p) { f = true; break; }
            if (f) continue;
            seen.push_back(p);
            const int m = std::min(n, (int) p->keys.size());
            int i = 0;
            while (i < m && p->keys[i] == keys[i]) ++i;
            if (i > best) best = i;
        }
        const int b = (best / PFX_BLOCK) * PFX_BLOCK;
        return b < n ? b : best;
    }
    // choose a bounded checkpoint set for a new prefill of keys[0..n) starting at `start` (engine state already holds
    // the prefix [0, start)); allocates the shared store and fills its prefix rows; returns an inactive plan if cap=0
    // or nothing fits. with_mtp selects whether the store includes the MTP layer.
    PrefixPlan begin(const std::vector<int>& keys, const std::vector<int>& seq, int start, int n, bool with_mtp, int hint = 0) {
        PrefixPlan pl;
        pl.pc = this;
        pl.with_mtp = with_mtp && mtp_avail;
        if (cap == 0 || start >= n || (int) keys.size() < n || (int) seq.size() < n) return pl;
        if (with_mtp && !mtp_avail) return pl;
        const int nlayers = (int) layers_for(pl.with_mtp).size();
        if (nlayers <= 0) return pl;
        const size_t margin = cap > (4u << 20) ? (1u << 20) : 0;
        const size_t limit = cap > margin ? cap - margin : cap;
        const size_t cp = entry_bytes;
        if (cp > limit) return pl;
        auto fits = [&](int L) { return store_bytes_for(L, (size_t) nlayers) + cp <= limit; };
        int Lmax = 0;
        if (fits(n)) Lmax = n;
        else {
            int maxL = (n / PFX_BLOCK) * PFX_BLOCK;
            if (maxL == n) maxL -= PFX_BLOCK;
            for (int L = maxL; L >= PFX_BLOCK; L -= PFX_BLOCK) if (fits(L)) { Lmax = L; break; }
        }
        if (Lmax <= start) return pl;
        const size_t st_bytes = store_bytes_for(Lmax, (size_t) nlayers);
        const size_t avail = limit - st_bytes;
        const int M = (int) (avail / cp);
        if (M <= 0) return pl;
        // Checkpoints at natural prefill-chunk boundaries (multiples of PF_TMAX) and at the powers of two below
        // PF_TMAX cost no extra chunk splitting; the prompt end and an LCP hint are included. Other 256-block
        // boundaries are reached by the hint after the first shared-prefix miss.
        std::vector<int> cand;
        for (int p = std::max(PF_TMAX, (start / PF_TMAX + 1) * PF_TMAX); p <= Lmax; p += PF_TMAX) cand.push_back(p);
        for (int p : {256, 512, 1024}) if (p > start && p <= Lmax) cand.push_back(p);
        if (Lmax > start) cand.push_back(Lmax);
        const int hb = (hint / PFX_BLOCK) * PFX_BLOCK;
        if (hb > start && hb <= Lmax) cand.push_back(hb);
        std::sort(cand.begin(), cand.end());
        cand.erase(std::unique(cand.begin(), cand.end()), cand.end());
        if (cand.empty()) return pl;
        std::vector<int> sel;
        if ((int) cand.size() <= M) {
            sel = cand;
        } else {
            // keep the end, the hint and the early powers first; then fill the remaining budget by farthest point
            sel.push_back(Lmax);
            if (hb > start && hb <= Lmax) sel.push_back(hb);
            for (long long p = PFX_BLOCK; p <= Lmax; p *= 2) if (p > start) sel.push_back((int) p);
            std::sort(sel.begin(), sel.end());
            sel.erase(std::unique(sel.begin(), sel.end()), sel.end());
            if ((int) sel.size() > M) {
                sel.clear();
                sel.push_back(Lmax);
                if (hb > start && hb <= Lmax && hb != Lmax) sel.push_back(hb);
                if ((int) sel.size() > M) sel.resize(M);
            }
            while ((int) sel.size() < M) {
                int pick = -1;
                long long bestd = -1;
                for (int p : cand) {
                    if (std::find(sel.begin(), sel.end(), p) != sel.end()) continue;
                    long long d = LLONG_MAX;
                    for (int s : sel) d = std::min(d, pfx_abs((long long) p - s));
                    if (d > bestd || (d == bestd && p < pick)) { bestd = d; pick = p; }
                }
                if (pick < 0) break;
                sel.push_back(pick);
            }
            std::sort(sel.begin(), sel.end());
            sel.erase(std::unique(sel.begin(), sel.end()), sel.end());
            while ((int) sel.size() > M) sel.erase(sel.begin() + 1);
            if (std::find(sel.begin(), sel.end(), Lmax) == sel.end()) {
                if ((int) sel.size() >= M) sel.resize(M - 1);
                sel.push_back(Lmax);
                std::sort(sel.begin(), sel.end());
            }
        }
        if (sel.empty()) return pl;
        while ((int) sel.size() > M) sel.erase(sel.begin() + 1);
        const size_t planned = st_bytes + sel.size() * cp;
        if (planned > cap) return pl;
        evict_for(planned);
        pl.max_len = Lmax;
        pl.ckpts = sel;
        pl.store = alloc_store(Lmax, pl.with_mtp, keys, seq);
        if (start > 0) copy_rows(*pl.store, 0, start);
        return pl;
    }
    int next_ckpt(const PrefixPlan& pl, int pos) const {
        for (int c : pl.ckpts) if (c > pos) return c;
        return INT_MAX;
    }
    bool at_ckpt(const PrefixPlan& pl, int pos) const {
        for (int c : pl.ckpts) if (c == pos) return true;
        return false;
    }
    // after engine prefilled rows [pos, end): copy them to the shared store; save a checkpoint if end is planned
    void after_chunk(PrefixPlan& pl, int pos, int end) {
        if (!pl.active()) return;
        if (pos < pl.store->max_len) copy_rows(*pl.store, pos, std::min(end, pl.store->max_len));
        while (pl.next < (int) pl.ckpts.size() && pl.ckpts[pl.next] == end) {
            save_checkpoint(pl.store, end);
            ++pl.next;
        }
    }
    void abort(PrefixPlan& pl) {
        pl.store.reset();
        pl.ckpts.clear();
    }
    std::string json() const {
        size_t bytes = total_bytes();
        char b[512];
        snprintf(b, sizeof b,
                 "{\"entries\":%zu,\"mib\":%.1f,\"cap_mib\":%.1f,\"hits\":%ld,\"misses\":%ld,\"saves\":%ld,\"evictions\":%ld,"
                 "\"block\":%d,\"entry_mib\":%.1f}",
                 entries.size(), bytes / 1048576.0, cap / 1048576.0, hits, misses, saves, evictions, PFX_BLOCK,
                 entry_bytes / 1048576.0);
        return b;
    }
};
