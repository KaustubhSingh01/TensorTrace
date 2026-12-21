#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <ctime>
#include <unistd.h>
#include <vector>
#include <string>
#include <algorithm>

extern "C" {
    void llm_hook_layer_begin(const char*);
    void llm_hook_layer_end(const char*, int64_t*, int, int, int, int,
                            const float*, size_t, const float*, int, int);
}

static float g_attn[32*32];

static void make_causal_attn(int seq, float noise) {
    for (int r=0; r<seq; r++) {
        float s = 0.f;
        for (int c=0; c<seq; c++) {
            float v = 0.f;
            if (c <= r) {
                v  = (c==r) ? 1.8f : 0.25f * expf(-0.5f*(float)(r-c));
                v += ((float)(rand()%200-100)/100.f) * noise;
                if (v < 0) v = 0;
            }
            g_attn[r*seq+c] = v;
            s += v;
        }
        for (int c=0; c<seq; c++) g_attn[r*seq+c] /= (s>0?s:1.f);
    }
}

static void emit_layer(const char* name,
                       int64_t* shape, int ndim,
                       float mean, float mx, float mn,
                       int is_cuda, int usec,
                       bool has_attn, int aseq, float anoise) {
    llm_hook_layer_begin(name);
    size_t n = 1;
    for (int i=0; i<ndim; i++) n *= (size_t)shape[i];
    if (n > 16384) n = 16384;
    std::vector<float> data(n);
    float rng = mx - mn;
    // Warp the ramp t^p so the sample mean lands on the requested `mean`:
    // mean(mn + rng * t^p) over t in [0,1] = mn + rng / (p + 1).
    float p = 1.f;
    if (rng > 0.f && mean > mn && mean < mx) p = rng / (mean - mn) - 1.f;
    p = std::min(10.f, std::max(0.1f, p));
    for (size_t i=0; i<n; i++) {
        float t = (float)i/(float)(n>1?n-1:1);
        data[i] = mn + powf(t, p)*rng + ((float)(rand()%200-100)/100.f)*0.03f*rng;
    }
    usleep((useconds_t)usec);
    const float* ap = nullptr; int ar=0, ac=0;
    if (has_attn) { make_causal_attn(aseq, anoise); ap=g_attn; ar=aseq; ac=aseq; }
    llm_hook_layer_end(name, shape, ndim, 1, is_cuda, 0,
                       data.data(), n, ap, ar, ac);
}

int main() {
    srand((unsigned)time(nullptr));
    int token=0, seq=4;
    printf("[TensorTrace-demo] emitting transformer packets — open tensortrace in another terminal\n");
    while (1) {
        float jit = 0.02f*(float)(rand()%10);
        {
            int64_t s[4]={1,seq,4096,1};
            emit_layer("embed_tokens", s, 4, jit, 0.5f,-0.5f, 0, 900, false,0,0);
        }
        for (int layer=0; layer<8; layer++) {
            char nm[80];
            int64_t s4k[4]={1,seq,4096,1};
            int64_t s11k[4]={1,seq,11008,1};
            int aseq = std::min(seq, 32);
            int64_t sa[4]={1,aseq,aseq,32};

            snprintf(nm,sizeof(nm),"layers.%d.input_layernorm", layer);
            emit_layer(nm, s4k, 4, 1.f, 2.f+jit,-1.f, 1, 400, false,0,0);

            snprintf(nm,sizeof(nm),"layers.%d.self_attn", layer);
            float attn_mx = (layer==5 && token==7) ? 7.4f : 1.6f+jit;
            emit_layer(nm, sa, 4, 0.2f, attn_mx,-0.8f, 1,
                       layer<4?1200:2600, true, aseq, 0.07f);

            snprintf(nm,sizeof(nm),"layers.%d.self_attn.q_proj", layer);
            emit_layer(nm, s4k, 4, 0.f, 1.2f,-1.2f, 1, 300, false,0,0);
            snprintf(nm,sizeof(nm),"layers.%d.self_attn.k_proj", layer);
            emit_layer(nm, s4k, 4, 0.f, 1.1f,-1.1f, 1, 300, false,0,0);
            snprintf(nm,sizeof(nm),"layers.%d.self_attn.v_proj", layer);
            emit_layer(nm, s4k, 4, 0.f, 1.3f,-1.3f, 1, 300, false,0,0);
            snprintf(nm,sizeof(nm),"layers.%d.self_attn.o_proj", layer);
            emit_layer(nm, s4k, 4, 0.f, 1.0f,-1.0f, 1, 300, false,0,0);

            snprintf(nm,sizeof(nm),"layers.%d.post_attn_layernorm", layer);
            emit_layer(nm, s4k, 4, 1.f, 2.1f,-1.f, 1, 400, false,0,0);

            snprintf(nm,sizeof(nm),"layers.%d.mlp", layer);
            bool cpu_fall = (layer==7 && token==12);
            emit_layer(nm, s11k, 4, 0.05f, 3.5f,-3.5f, cpu_fall?0:1,
                       layer<4?1800:3600, false,0,0);

            snprintf(nm,sizeof(nm),"layers.%d.mlp.gate_proj", layer);
            emit_layer(nm, s11k, 4, 0.1f, 2.8f,-0.1f, 1, 600, false,0,0);
            snprintf(nm,sizeof(nm),"layers.%d.mlp.down_proj", layer);
            emit_layer(nm, s4k, 4, 0.f, 1.8f,-1.8f, 1, 600, false,0,0);
        }
        {
            int64_t s[4]={1,seq,4096,1};
            emit_layer("norm", s, 4, 1.f,2.f,-1.f, 1, 400, false,0,0);
        }
        {
            int64_t s[4]={1,seq,32000,1};
            emit_layer("lm_head", s, 4, 0.f,3.5f,-3.5f, 1, 1000, false,0,0);
        }
        printf("[TensorTrace-demo] token %d  seq_len=%d\n", token, seq);
        token++;
        seq = std::min(seq+1, 32);
        usleep(10000);
    }
    return 0;
}
