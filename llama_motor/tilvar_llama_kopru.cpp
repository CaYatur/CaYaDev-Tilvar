#include "llama.h"

struct TlDurum { llama_model * model; llama_context * ctx; int n; int n_vocab; };

extern "C" {

__declspec(dllexport) void * tl_yukle(const char * yol, int threads, int n_ctx) {
    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    llama_model * model = llama_model_load_from_file(yol, mp);
    if (!model) return nullptr;
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = n_ctx;
    cp.n_batch = n_ctx;
    cp.n_threads = threads;
    cp.n_threads_batch = threads;
    llama_context * ctx = llama_init_from_model(model, cp);
    if (!ctx) { llama_model_free(model); return nullptr; }
    TlDurum * d = new TlDurum();
    d->model = model; d->ctx = ctx; d->n = 0;
    d->n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    return d;
}

__declspec(dllexport) int tl_n_vocab(void * p) { return ((TlDurum *)p)->n_vocab; }

__declspec(dllexport) void tl_sifirla(void * p) {
    TlDurum * d = (TlDurum *)p;
    llama_memory_clear(llama_get_memory(d->ctx), true);
    d->n = 0;
}

__declspec(dllexport) int tl_ileri(void * p, const int * ids, int n, float * cikti) {
    TlDurum * d = (TlDurum *)p;
    if (n <= 0) return -2;
    llama_batch b = llama_batch_init(n, 0, 1);
    for (int i = 0; i < n; i++) {
        b.token[i] = ids[i];
        b.pos[i] = d->n + i;
        b.n_seq_id[i] = 1;
        b.seq_id[i][0] = 0;
        b.logits[i] = (i == n - 1) ? 1 : 0;
    }
    b.n_tokens = n;
    int rc = llama_decode(d->ctx, b);
    llama_batch_free(b);
    if (rc != 0) return rc;
    d->n += n;
    const float * lo = llama_get_logits_ith(d->ctx, -1);
    if (!lo) return -3;
    for (int i = 0; i < d->n_vocab; i++) cikti[i] = lo[i];
    return 0;
}

__declspec(dllexport) int tl_konum(void * p) { return ((TlDurum *)p)->n; }

__declspec(dllexport) void tl_kapat(void * p) {
    TlDurum * d = (TlDurum *)p;
    if (!d) return;
    llama_free(d->ctx);
    llama_model_free(d->model);
    delete d;
}

}
