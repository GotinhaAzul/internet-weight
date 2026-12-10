// Runs the same llama_decode API used by llama-completion; stdout is all logits,
// so the test can distinguish row errors even when the top token doesn't move.
#include "llama.h"
#include "llama-ple-web.h"

#include <cstdio>
#include <cstdlib>
#include <exception>
#include <memory>
#include <vector>

int main(int argc, char ** argv) {
    if (argc < 3) { return 64; }
#ifdef PLE_WEB_PROBE
    if (std::string(argv[1]) == "--probe") {
        try {
            llama_ple_web table(argv[2]);
            std::fprintf(stderr, "%llu rows x %zu BF16 values\n",
                    static_cast<unsigned long long>(table.rows()), table.width());
            std::vector<int32_t> ids;
            for (int i = 3; i < argc; ++i) { ids.push_back(std::stoi(argv[i])); }
            // Two passes exercise the warm RAM cache and preserve request ordering.
            auto raw = table.gather(ids.data(), ids.size());
            if (raw != table.gather(ids.data(), ids.size())) { return 4; }
            for (uint16_t x : raw) {
                std::fputc(x & 255, stdout);
                std::fputc(x >> 8, stdout);
            }
            return std::ferror(stdout) ? 5 : 0;
        } catch (const std::exception & e) {
            std::fprintf(stderr, "%s\n", e.what());
            return 3;
        }
    }
#endif
    llama_backend_init();
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    const char * paths[] = {argv[1], argv[2]};
    std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
        llama_model_load_from_splits(paths, 2, mp), llama_model_free);
    if (!model) { return 2; }
    auto cp = llama_context_default_params();
    cp.n_ctx = 128;
    cp.n_batch = 32;
    cp.n_ubatch = 8;
    cp.n_threads = cp.n_threads_batch = 2;
    std::unique_ptr<llama_context, decltype(&llama_free)> ctx(llama_init_from_model(model.get(), cp), llama_free);
    if (!ctx) { return 3; }
    const int vocab = llama_vocab_n_tokens(llama_model_get_vocab(model.get()));
    const llama_token prompt[] = {17, 18, 17, 18, 17, 18, 19, 20, 21, 22, 23};
    auto batch = std::unique_ptr<llama_batch_ext, decltype(&llama_batch_ext_free)>(
        llama_batch_ext_init(ctx.get()), llama_batch_ext_free);
    llama_pos pos = 0;
    auto decode = [&](const llama_token * tokens, int n) {
        llama_batch_ext_clear(batch.get());
        for (int i = 0; i < n; ++i) {
            const int idx = llama_batch_ext_add_token(batch.get(), 0, tokens[i]);
            llama_batch_ext_set_pos(batch.get(), idx, &pos);
            ++pos;
        }
        llama_batch_ext_set_output_logits(batch.get(), n - 1, true);
        const int rc = llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get());
        if (rc != 0) {
            std::fprintf(stderr, "llama_decode returned %d\n", rc);
            return false;
        }
        const float * logits = llama_get_logits_ith(ctx.get(), -1);
        return logits && std::fwrite(logits, sizeof(float), vocab, stdout) == size_t(vocab);
    };
    if (!decode(prompt, sizeof(prompt) / sizeof(prompt[0]))) { return 4; }
    for (const auto token : {31, 31, 31, 17}) {
        if (!decode(&token, 1)) { return 4; }
    }
    return 0;
}
