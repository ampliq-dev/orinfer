// muse_egpu.cu — experimental two-process range worker for Muse Glimmer 1.5 30B.
// Prefix: Orin iGPU, layers [0,split). Suffix: RTX 3080 via dgpu-run,
// layers [split,52) + output head. Only x (float32 [R,E]) crosses via AF_UNIX.
#include "muse_engine.h"

#include <cerrno>
#include <chrono>
#include <cstring>
#include <string>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <unistd.h>
#include <vector>

namespace muse {
namespace {

constexpr uint32_t WIRE_MAGIC = 0x4d475045u;  // "MGPE"
enum WireOp : uint32_t {
    OP_STEP = 1,
    OP_PREFILL = 2,
    OP_RESET = 3,
    OP_STEP_LOGITS = 4,
    OP_PREFILL_LOGITS = 5,
    OP_QUIT = 99,
};
struct Header { uint32_t magic, op; int32_t a, b; uint32_t nfloats; };

static bool read_full(int fd, void* dst, size_t n) {
    uint8_t* p = (uint8_t*) dst;
    while (n) {
        ssize_t r = ::read(fd, p, n);
        if (r < 0 && errno == EINTR) continue;
        if (r <= 0) return false;
        p += r; n -= (size_t) r;
    }
    return true;
}
static bool write_full(int fd, const void* src, size_t n) {
    const uint8_t* p = (const uint8_t*) src;
    while (n) {
        ssize_t r = ::write(fd, p, n);
        if (r < 0 && errno == EINTR) continue;
        if (r <= 0) return false;
        p += r; n -= (size_t) r;
    }
    return true;
}
static int listen_unix(const char* path) {
    int fd = ::socket(AF_UNIX, SOCK_STREAM, 0);
    if (fd < 0) { perror("socket"); return -1; }
    struct sockaddr_un addr {};
    addr.sun_family = AF_UNIX;
    if (strlen(path) >= sizeof(addr.sun_path)) { fprintf(stderr, "socket path too long\n"); ::close(fd); return -1; }
    strcpy(addr.sun_path, path);
    ::unlink(path);
    if (::bind(fd, (struct sockaddr*) &addr, sizeof(addr)) != 0) { perror("bind"); ::close(fd); return -1; }
    ::chmod(path, 0777);
    if (::listen(fd, 1) != 0) { perror("listen"); ::close(fd); return -1; }
    return fd;
}

static void clear_state(Engine& e) {
    const size_t kv = (size_t) NL * NKV * e.tmax * HD * sizeof(half);
    const size_t kl = (size_t) NLOC * NKV * WIN * HD * sizeof(half);
    const size_t kg = (size_t) NGLB * NKV * e.ctx_cap * HD * sizeof(half);
    CK(cudaMemsetAsync(e.Kstage, 0, kv, e.st));
    CK(cudaMemsetAsync(e.Vstage, 0, kv, e.st));
    CK(cudaMemsetAsync(e.Kl, 0, kl, e.st));
    CK(cudaMemsetAsync(e.Vl, 0, kl, e.st));
    CK(cudaMemsetAsync(e.Kg, 0, kg, e.st));
    CK(cudaMemsetAsync(e.Vg, 0, kg, e.st));
    CK(cudaStreamSynchronize(e.st));
}

// One target token or R verify rows on the prefix. The graph ends with x in place;
// commit moves its newly staged K/V into the prefix worker's own cache.
static void prefix_step(Engine& e, int tok, int pos, int R, std::vector<float>& out) {
    if (R < 1 || R > RMAX) { fprintf(stderr, "prefix: bad R=%d\n", R); exit(2); }
    e.launch_target(R, pos, &tok);
    if (R == 1) e.commit_kv(pos, 1);
    CK(cudaStreamSynchronize(e.st));
    out.resize((size_t) R * E);
    CK(cudaMemcpy(out.data(), e.x, out.size() * sizeof(float), cudaMemcpyDeviceToHost));
}

// Suffix consumes x rows computed by the prefix and runs to output logits/argmax.
// The token is only used to keep the same launch_target API; external_x skips embedding.
static void suffix_step(Engine& e, const std::vector<float>& in, int tok, int pos, int R,
                        std::vector<float>* logits_out, int* argmax_out) {
    if ((int) in.size() != R * E) { fprintf(stderr, "suffix: bad input rows\n"); exit(2); }
    CK(cudaMemcpyAsync(e.x, in.data(), in.size() * sizeof(float), cudaMemcpyHostToDevice, e.st));
    e.launch_target(R, pos, &tok);
    if (R == 1) e.commit_kv(pos, 1);
    CK(cudaStreamSynchronize(e.st));
    if (argmax_out) CK(cudaMemcpy(argmax_out, e.d_argmax, sizeof(int), cudaMemcpyDeviceToHost));
    if (logits_out) {
        logits_out->resize((size_t) R * VOCAB);
        CK(cudaMemcpy(logits_out->data(), e.logits, logits_out->size() * sizeof(float), cudaMemcpyDeviceToHost));
    }
}

static int serve(Engine& e, const char* role, const char* path) {
    const bool prefix = !strcmp(role, "prefix");
    int lfd = listen_unix(path);
    if (lfd < 0) return 1;
    cudaDeviceProp dp {};
    CK(cudaGetDeviceProperties(&dp, 0));
    size_t mem_free = 0, mem_total = 0;
    CK(cudaMemGetInfo(&mem_free, &mem_total));
    printf("MUSE EGPU %s ready device=%s cc=%d.%d pci=%04x:%02x:%02x layers=[%d,%d) arena=%.3fGiB free=%.3f/%.3fGiB socket=%s\n",
           role, dp.name, dp.major, dp.minor, dp.pciDomainID, dp.pciBusID, dp.pciDeviceID,
           e.first_layer, e.last_layer, e.wbytes / 1073741824.0,
           mem_free / 1073741824.0, mem_total / 1073741824.0, path);
    fflush(stdout);
    int fd = ::accept(lfd, nullptr, nullptr);
    if (fd < 0) { perror("accept"); ::close(lfd); return 1; }
    std::vector<int> toks;
    std::vector<float> buf, logits;
    Header h {};
    int rc = 0;
    while (read_full(fd, &h, sizeof(h))) {
        if (h.magic != WIRE_MAGIC || h.op == OP_QUIT) break;
        if (h.op == OP_RESET) {
            clear_state(e);
            int32_t ok = 0;
            if (!write_full(fd, &ok, sizeof(ok))) break;
        } else if (h.op == OP_STEP || h.op == OP_STEP_LOGITS) {
            const int R = 1;
            if (prefix) {
                if (h.nfloats != (uint32_t) (R * E)) { rc = 2; break; }
                prefix_step(e, h.a, h.b, R, buf);
                if (!write_full(fd, buf.data(), buf.size() * sizeof(float))) break;
            } else {
                if (h.nfloats != (uint32_t) (R * E)) { rc = 3; break; }
                buf.resize((size_t) R * E);
                if (!read_full(fd, buf.data(), buf.size() * sizeof(float))) break;
                int32_t arg = -1;
                suffix_step(e, buf, h.a, h.b, R, nullptr, &arg);
                if (!write_full(fd, &arg, sizeof(arg))) break;
                if (h.op == OP_STEP_LOGITS) {
                    logits.resize((size_t) R * VOCAB);
                    CK(cudaMemcpy(logits.data(), e.logits, logits.size() * sizeof(float), cudaMemcpyDeviceToHost));
                    if (!write_full(fd, logits.data(), logits.size() * sizeof(float))) break;
                }
            }
        } else if (h.op == OP_PREFILL || h.op == OP_PREFILL_LOGITS) {
            const int T = h.a;
            const size_t nf = (size_t) T * E;
            if (T <= 0 || T > e.tmax || h.nfloats != (uint32_t) nf) { rc = 4; break; }
            if (prefix) {
                toks.resize((size_t) T);
                if (!read_full(fd, toks.data(), toks.size() * sizeof(int))) break;
                CK(cudaMemcpy(e.d_pos, &h.b, sizeof(int), cudaMemcpyHostToDevice));
                CK(cudaMemcpy(e.d_tok, toks.data(), toks.size() * sizeof(int), cudaMemcpyHostToDevice));
                const int bn = T > 64 ? 128 : (T > 16 ? 64 : 16);
                e.enqueue_forward(T, bn, true, false, false);
                e.commit_kv(h.b, T);
                CK(cudaStreamSynchronize(e.st));
                buf.resize(nf);
                CK(cudaMemcpy(buf.data(), e.x, buf.size() * sizeof(float), cudaMemcpyDeviceToHost));
                if (!write_full(fd, buf.data(), buf.size() * sizeof(float))) break;
            } else {
                buf.resize(nf);
                if (!read_full(fd, buf.data(), buf.size() * sizeof(float))) break;
                CK(cudaMemcpyAsync(e.x, buf.data(), buf.size() * sizeof(float), cudaMemcpyHostToDevice, e.st));
                CK(cudaMemcpy(e.d_pos, &h.b, sizeof(int), cudaMemcpyHostToDevice));
                const int bn = T > 64 ? 128 : (T > 16 ? 64 : 16);
                e.enqueue_forward(T, bn, true, true, false);
                e.commit_kv(h.b, T);
                CK(cudaStreamSynchronize(e.st));
                launch_argmax_rows(e.logits, VOCAB, 1, e.d_argmax, e.st);
                CK(cudaStreamSynchronize(e.st));
                int32_t arg = -1;
                CK(cudaMemcpy(&arg, e.d_argmax, sizeof(int), cudaMemcpyDeviceToHost));
                if (!write_full(fd, &arg, sizeof(arg))) break;
                if (h.op == OP_PREFILL_LOGITS) {
                    logits.resize(VOCAB);
                    CK(cudaMemcpy(logits.data(), e.logits, logits.size() * sizeof(float), cudaMemcpyDeviceToHost));
                    if (!write_full(fd, logits.data(), logits.size() * sizeof(float))) break;
                }
            }
        } else { rc = 5; break; }
    }
    ::close(fd); ::close(lfd); ::unlink(path);
    return rc;
}

}  // namespace

int run_egpu_worker(Engine& e, const char* role, const char* socket_path) {
    if (!role || (strcmp(role, "prefix") && strcmp(role, "suffix"))) {
        fprintf(stderr, "run_egpu_worker: role must be prefix or suffix\n"); return 2;
    }
    if (!socket_path || !*socket_path) { fprintf(stderr, "run_egpu_worker: missing socket\n"); return 2; }
    e.capture_decode(1);
    CK(cudaStreamSynchronize(e.st));
    return serve(e, role, socket_path);
}

}  // namespace muse
