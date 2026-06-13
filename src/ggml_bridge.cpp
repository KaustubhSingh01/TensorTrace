#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "shm_protocol.hpp"

extern "C" {
    void llm_hook_layer_begin(const char*);
    void llm_hook_layer_end(const char*, int64_t*, int, int, int, int,
                            const float*, size_t, const float*, int, int);
}

#ifdef LLAMA_CPP_AVAILABLE
#include "llama.h"
#include "ggml.h"

static bool is_attn_weight(const ggml_tensor* t) {
    if (!t || !t->name) return false;
    std::string n(t->name);
    bool name_ok = (n.find("attn") != std::string::npos ||
                    n.find("kqv")  != std::string::npos);
    bool shape_ok = (t->ne[0] == t->ne[1] && t->ne[0] <= (int64_t)MAX_ATTN_DIM);
    return name_ok && shape_ok;
}

static bool eval_cb(struct ggml_tensor* t, bool ask, void*) {
    if (!t || !t->name || t->name[0] == '\0') return true;

    if (ask) { llm_hook_layer_begin(t->name); return true; }

    int64_t shape[MAX_SHAPE_DIMS] = {};
    for (int i = 0; i < (int)GGML_MAX_DIMS; i++) shape[i] = t->ne[i];
    int ndim = (int)GGML_MAX_DIMS;

    int dtype_code = 0;
    switch (t->type) {
        case GGML_TYPE_F32:  dtype_code = 0;  break;
        case GGML_TYPE_F16:  dtype_code = 1;  break;
        case GGML_TYPE_Q4_0: dtype_code = 16; break;
        case GGML_TYPE_Q4_1: dtype_code = 17; break;
        case GGML_TYPE_Q8_0: dtype_code = 18; break;
        default:             dtype_code = 99; break;
    }

    int is_cuda = 0;
#if defined(GGML_USE_CUDA) || defined(GGML_USE_CUBLAS)
    is_cuda = (ggml_backend_buffer_is_cuda(t->buffer)) ? 1 : 0;
#endif

    const float* raw = nullptr;
    size_t       raw_n = 0;
    std::vector<float> tmp;

    if (t->type == GGML_TYPE_F32 && t->data) {
        raw   = (const float*)t->data;
        raw_n = (size_t)ggml_nelements(t);
        if (raw_n > 65536) raw_n = 65536;
    } else if (t->type == GGML_TYPE_F16 && t->data) {
        size_t total = (size_t)ggml_nelements(t);
        if (total > 65536) total = 65536;
        tmp.resize(total);
        const ggml_fp16_t* src = (const ggml_fp16_t*)t->data;
        for (size_t i = 0; i < total; i++) tmp[i] = ggml_fp16_to_fp32(src[i]);
        raw   = tmp.data();
        raw_n = total;
    }

    const float* attn_ptr = nullptr;
    int ar = 0, ac = 0;
    std::vector<float> attn_tmp;
    if (is_attn_weight(t) && t->data && t->type == GGML_TYPE_F32) {
        ar = (int)t->ne[1];
        ac = (int)t->ne[0];
        size_t n = (size_t)ar * ac;
        attn_tmp.assign((const float*)t->data, (const float*)t->data + n);
        attn_ptr = attn_tmp.data();
    }

    llm_hook_layer_end(t->name, shape, ndim, dtype_code, is_cuda, 0,
                       raw, raw_n, attn_ptr, ar, ac);
    return true;
}

void install_ggml_hook(struct llama_context* ctx) {
    llama_set_eval_callback(ctx, eval_cb, nullptr);
    fprintf(stderr, "[TensorTrace] ggml hook installed\n");
}

#else

void install_ggml_hook(void*) {
    fprintf(stderr, "[TensorTrace] built without llama.cpp — hook not installed\n");
}

#endif
