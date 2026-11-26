// model_api.h — the seam between the shared front ends (CLI, resident server `orinfer MODEL serve`) and a model module.
//
// A module implements core::IModel for one architecture and registers a factory in engine/main.cu. The interface is
// coarse on purpose: one virtual call per prompt chunk, per generation, per checkpoint; inside a token nothing is
// virtual (each module keeps its own CUDA graphs, fixed shapes, speculative loop). Everything is single-sequence and
// single-threaded: the server calls the model from one thread; only cancel() may be called from another thread.
//
// Status: interface fixed (2026-11-27, branch core); the Inkling module implements it through its existing Engine /
// Spec / serve.cuh code in a later step, after which serve.cuh's request handling, checkpoint store and image cache
// move to the core over this interface. Field and call semantics are those of today's Inkling server (serve/README.md
// "Engine protocol"), so the Python server needs no change.
#pragma once
#include "tokenizer.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace core {

// ------------------------------------------------------------------------------------------------ description
struct ModelInfo {
    std::string arch;            // general.architecture ("inkling2_loop", "gigachat4")
    std::string name;            // for logs / the server's status
    int n_vocab = 0;             // tokens the sampler draws from
    int logit_stride = 0;        // floats per logits row on the device (>= n_vocab, e.g. Inkling's VOCAB_ROWS)
    int max_ctx = 0;             // positions allocated (the --ctx the model was opened with)
    int emb_dim = 0;             // input-embedding width for non-token rows (images); 0 = the model takes tokens only
    int prefill_chunk = 0;       // the largest chunk prefill() takes in one call (the caller splits longer prompts)
    int align = 0;               // > 0: generation must stop at multiples of this many positions so the caller can
                                 // take a decode checkpoint there (speculative rounds do not cross it); 0 = any position
    bool positional_rewind = false;   // true: positions [P, pos) can be dropped without a checkpoint (pure KV-cache
                                      // models); false: a state at P < pos() exists only in a checkpoint (Inkling:
                                      // conv / SWA rings; GigaChat4: recurrent GDN state)
};

struct OpenOptions {
    const char* gguf = nullptr;
    int ctx = 4096;
    int checkpoints = 4;         // prompt checkpoints the server will keep (sizes the module's scratch, if it cares)
    std::string drafter;         // "" = the module's default drafter, "none" = no speculative decoding
    std::vector<std::string> extra;   // module-specific CLI arguments (passed through verbatim)
};

// ------------------------------------------------------------------------------------------------ generation
// Sampling and speculation settings of one request (the fields of today's SpecCfg that a client can set).
struct GenParams {
    bool speculate = true;       // false = plain decode steps (output identical at temperature 0 by construction)
    float temp = 0.f; int top_k = 0; float top_p = 1.f; float min_p = 0.f;
    float presence = 0.f, frequency = 0.f;           // penalties over the emitted tokens
    std::vector<std::pair<int, float>> logit_bias;
    uint64_t seed = 1;                               // same seed + same state = same tokens (and same gate decisions)
    int plain_first = 1;                             // the first n decoded tokens are plain steps (see SpecCfg)
};

// what the module reports about a finished generation (the server's "timings.speculation" and status)
struct GenStats {
    int emitted = 0, rounds = 0, plain_steps = 0, wasted_drafts = 0, capped_steps = 0;
    long drafted = 0, accepted = 0, round_tokens = 0;
    long lookup_rounds = 0, lookup_drafted = 0, lookup_accepted = 0, lookup_round_tokens = 0;
    double ms_draft = 0, ms_verify = 0, ms_plain = 0, ms_total = 0;
    std::string extra_json;      // module-specific fields, a JSON object body without braces ("" = none)
};

// emit(token) after each generated token, in order. Its return value decides what happens next:
enum EmitResult {
    EMIT_STOP_UNFED = -1,        // stop; this token is not fed (end-of-generation token, cancel): state ends before it
    EMIT_STOP = 0,               // stop after this token; it is fed (the state includes it)
    EMIT_CONT = 1,               // continue
};
using EmitFn = std::function<int(int tok)>;
// fed(pos, toks, n): positions [pos, pos + n) now hold toks (prefill and generation both report every position they
// commit, in order). The caller keeps its token list (`kv`) and takes decode checkpoints from here.
using FedFn = std::function<void(int pos, const int* toks, int n)>;

// ------------------------------------------------------------------------------------------------ checkpoints
// A checkpoint is the non-positional state needed to resume at a position P whose positional caches (KV rows etc.)
// are still those of the same token prefix. The caller owns the token bookkeeping (it checks that kv[0, P) equals
// the checkpoint's tokens); the module owns the bytes and says whether its positional parts are still usable.
enum class StateKind {
    PROMPT,                      // taken at the end of a prefill; includes the logits at P (resume without a forward)
    DECODE,                      // taken during generation at an `align` multiple; may be smaller (Inkling: conv only)
};
struct StateBlob {               // allocated by the module (device memory as it likes), opaque to the caller
    virtual ~StateBlob() = default;
    int pos = -1;
    StateKind kind = StateKind::PROMPT;
    virtual size_t bytes() const = 0;
};

// ------------------------------------------------------------------------------------------------ the model
class IModel {
public:
    virtual ~IModel() = default;

    virtual const ModelInfo& info() const = 0;
    virtual const Tokenizer& tokenizer() const = 0;
    // model-specific end of generation, beyond the tokenizer's is_eog (e.g. a turn-end marker the vocabulary does not
    // flag); the caller stops with EMIT_STOP_UNFED on it
    virtual bool is_stop(int tok) const { return tokenizer().is_eog(tok); }

    // ---- the sequence
    virtual void reset() = 0;                        // empty sequence at position 0 (every cache and drafter state)
    virtual int pos() const = 0;                     // positions held
    // Append n positions at pos(): toks[i] >= 0 a token id, toks[i] < 0 row (-1 - toks[i]) of emb (info().emb_dim
    // floats per row, image rows; emb may be nullptr if there are none). n <= info().prefill_chunk. want_logits: the
    // logits of the last position are needed (end of a prompt); fed() reports the positions.
    virtual void prefill(const int* toks, int n, const float* emb, bool want_logits, const FedFn& fed) = 0;
    // The logits at pos() after a prefill / restore with logits / generation (device, info().logit_stride floats).
    virtual const float* logits() const = 0;
    // The first token from the current logits under params (GPU sampler; argmax at temperature 0). capped: set when
    // top-k / top-p truncation was capped by the sampler's candidate limit.
    virtual int first_token(const GenParams& params, bool* capped = nullptr) = 0;
    // Generate from pending token `tok` (not yet fed; it is emitted first) for at most n_max tokens: plain steps or
    // speculative rounds as params and the module's gate decide. history: the caller's token list (positions
    // [0, pos())), read by lookup drafting; may be nullptr. Returns with every emitted token fed except a final
    // EMIT_STOP_UNFED one, i.e. pos() = the positions the caller recorded through fed().
    virtual void generate(int tok, int n_max, const GenParams& params, const EmitFn& emit, const FedFn& fed,
                          const std::vector<int>* history, GenStats& stats) = 0;
    // From another thread: make a running generate() return at its next token (that token's emit sees the cancel
    // through the caller's own flag; this only shortens long speculative rounds and prefill chunks).
    virtual void cancel() {}

    // ---- checkpoints and prefix reuse
    virtual std::unique_ptr<StateBlob> new_state(StateKind kind) = 0;
    virtual void save_state(StateBlob& s) = 0;                     // at pos(); sets s.pos
    // whether s can be restored now, given that the caller verified kv[0, s.pos) is unchanged since it was saved
    // (Inkling: PROMPT always; DECODE only while its sliding window is still in the ring)
    virtual bool state_usable(const StateBlob& s) const = 0;
    // restore s: pos() = s.pos afterwards; returns whether logits() is valid (PROMPT kind)
    virtual bool restore_state(const StateBlob& s) = 0;
    // info().positional_rewind only: drop positions [P, pos())
    virtual void truncate(int P) { (void) P; }

    // ---- optional: images (info().emb_dim > 0)
    struct Image { int rows = 0, grid_x = 0, grid_y = 0, src_w = 0, src_h = 0; double encode_ms = 0; std::vector<float> emb; };
    virtual bool image_rows_for_size(int w, int h, int max_tokens, int* rows) const { (void) w; (void) h; (void) max_tokens; (void) rows; return false; }
    virtual bool encode_image(const uint8_t* data, size_t n, int max_tokens, Image& out, std::string* err) {
        (void) data; (void) n; (void) max_tokens; (void) out; if (err) *err = "this model takes no images"; return false;
    }

    // ---- diagnostics for the server's status / ready line (JSON object body without braces, "" = none)
    virtual std::string status_json() const { return ""; }
};

// A module's factory, registered in engine/main.cu next to its architecture string; nullptr + message on failure.
using ModelFactory = std::unique_ptr<IModel> (*)(const OpenOptions&);

}  // namespace core
