// Runs a GGUF model with llama.cpp's CPU backend and writes its logits for
// every position, in the same `.ref.bin` layout `reference_logits.py` uses.
//
// Built (with CMakeLists.txt next to it) and run by `reference_logits.py`.
// Usage:
//
//     llama_logits MODEL.gguf TOKENS.ref.bin OUT.bin
//
// The token ids come from TOKENS.ref.bin (the `transformers` reference for the
// same prompt), so llama.cpp's own tokenizer is never used. That also lets it
// load the tiny fixture model, which has no vocabulary: the loader is told the
// file has tokenizer "none" and as many dummy tokens as the reference's vocab.
//
// Settings that would add differences the engine doesn't have are switched
// off: the K/V cache is F32 (llama.cpp's default is F16) and attention is the
// plain softmax path, not flash attention. All tokens go through one batch, as
// in the engine's `Model::forward`.

#include "gguf.h"
#include "llama.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

struct Reference {
    uint32_t vocab = 0;
    std::vector<llama_token> tokens;
};

Reference read_tokens(const char * path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        throw std::runtime_error(std::string("cannot open ") + path);
    }
    uint32_t n = 0;
    Reference r;
    f.read(reinterpret_cast<char *>(&n), 4);
    f.read(reinterpret_cast<char *>(&r.vocab), 4);
    std::vector<uint32_t> ids(n);
    f.read(reinterpret_cast<char *>(ids.data()), 4 * n);
    if (!f || n == 0) {
        throw std::runtime_error(std::string("bad reference file ") + path);
    }
    r.tokens.assign(ids.begin(), ids.end());
    return r;
}

// The file's `general.architecture`, which prefixes its model keys.
std::string architecture(const char * path) {
    gguf_init_params params{};
    params.no_alloc = true;
    gguf_context * g = gguf_init_from_file(path, params);
    if (g == nullptr) {
        throw std::runtime_error(std::string("cannot read ") + path);
    }
    const int64_t key = gguf_find_key(g, "general.architecture");
    std::string arch = key < 0 ? "" : gguf_get_val_str(g, key);
    gguf_free(g);
    if (arch.empty()) {
        throw std::runtime_error(std::string("no general.architecture in ") + path);
    }
    return arch;
}

llama_model_kv_override override_str(const char * key, const char * value) {
    llama_model_kv_override o{};
    o.tag = LLAMA_KV_OVERRIDE_TYPE_STR;
    std::snprintf(o.key, sizeof(o.key), "%s", key);
    std::snprintf(o.val_str, sizeof(o.val_str), "%s", value);
    return o;
}

llama_model_kv_override override_int(const char * key, int64_t value) {
    llama_model_kv_override o{};
    o.tag = LLAMA_KV_OVERRIDE_TYPE_INT;
    std::snprintf(o.key, sizeof(o.key), "%s", key);
    o.val_i64 = value;
    return o;
}

int run(const char * model_path, const char * tokens_path, const char * out_path) {
    const Reference r = read_tokens(tokens_path);
    const auto n = static_cast<int32_t>(r.tokens.size());

    llama_backend_init();

    // An empty key ends the list.
    const std::string vocab_key = architecture(model_path) + ".vocab_size";
    const llama_model_kv_override overrides[] = {
        override_str("tokenizer.ggml.model", "none"),
        override_int(vocab_key.c_str(), r.vocab),
        llama_model_kv_override{},
    };
    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = 0;
    mparams.kv_overrides = overrides;
    llama_model * model = llama_model_load_from_file(model_path, mparams);
    if (model == nullptr) {
        throw std::runtime_error(std::string("cannot load ") + model_path);
    }

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx = n;
    cparams.n_batch = n;
    cparams.n_ubatch = n;
    cparams.n_seq_max = 1;
    // Each logit is one whole dot product computed by one thread, so the
    // thread count changes speed but not results.
    const auto threads = static_cast<int32_t>(std::max(1u, std::thread::hardware_concurrency()));
    cparams.n_threads = threads;
    cparams.n_threads_batch = threads;
    cparams.type_k = GGML_TYPE_F32;
    cparams.type_v = GGML_TYPE_F32;
    cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    llama_context * ctx = llama_init_from_model(model, cparams);
    if (ctx == nullptr) {
        throw std::runtime_error("cannot create context");
    }

    llama_batch batch = llama_batch_init(n, 0, 1);
    for (int32_t i = 0; i < n; ++i) {
        batch.token[i] = r.tokens[i];
        batch.pos[i] = i;
        batch.n_seq_id[i] = 1;
        batch.seq_id[i][0] = 0;
        batch.logits[i] = 1;
    }
    batch.n_tokens = n;
    if (llama_decode(ctx, batch) != 0) {
        throw std::runtime_error("llama_decode failed");
    }

    std::ofstream out(out_path, std::ios::binary);
    const uint32_t header[2] = {static_cast<uint32_t>(n), r.vocab};
    out.write(reinterpret_cast<const char *>(header), sizeof(header));
    out.write(reinterpret_cast<const char *>(r.tokens.data()), 4 * n);
    for (int32_t i = 0; i < n; ++i) {
        out.write(reinterpret_cast<const char *>(llama_get_logits_ith(ctx, i)), 4 * r.vocab);
    }
    if (!out) {
        throw std::runtime_error(std::string("cannot write ") + out_path);
    }

    llama_batch_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}

}  // namespace

int main(int argc, char ** argv) {
    if (argc != 4) {
        std::fprintf(stderr, "usage: %s MODEL.gguf TOKENS.ref.bin OUT.bin\n", argv[0]);
        return 2;
    }
    // Keep the output quiet; errors still reach stderr through exceptions.
    llama_log_set([](ggml_log_level level, const char * text, void *) {
        if (level == GGML_LOG_LEVEL_ERROR) {
            std::fputs(text, stderr);
        }
    }, nullptr);
    try {
        return run(argv[1], argv[2], argv[3]);
    } catch (const std::exception & e) {
        std::fprintf(stderr, "llama_logits: %s\n", e.what());
        return 1;
    }
}
