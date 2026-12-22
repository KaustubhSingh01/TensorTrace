// Built against an installed TensorTrace (find_package(TensorTrace)): publishes one LayerStats
// packet through libtensortrace_hook.so (the C ABI) and reads it back with the static consumer
// core (tt::ShmReader), and links the static ggml bridge (a stub unless TensorTrace was built with
// llama.cpp). Exits 0 when the packet comes back intact.
// Every installed header, so each one is compiled against the installed tree (-Werror).
#include "tensortrace/anomaly.hpp"
#include "tensortrace/c_api.h"
#include "tensortrace/diff.hpp"
#include "tensortrace/exporters.hpp"
#include "tensortrace/ggml_bridge.h"
#include "tensortrace/perfetto.hpp"
#include "tensortrace/protocol.hpp"
#include "tensortrace/reader.hpp"
#include "tensortrace/session_state.hpp"

#include <unistd.h>

#include <cstdio>
#include <string>
#include <vector>

int main() {
    const std::string name = "/tt_install_consumer_" + std::to_string(getpid());
    ttrc_session_config cfg{};
    cfg.struct_size = sizeof cfg;
    cfg.abi_version = TTRC_ABI_VERSION;
    cfg.capacity = 64;
    cfg.shm_name = name.c_str();
    int rc = ttrc_session_open(&cfg);
    if (rc != TTRC_OK) {
        std::fprintf(stderr, "consumer: ttrc_session_open: %s\n", ttrc_strerror(rc));
        return 1;
    }

    ttrc_layer_stats s{};
    s.struct_size = sizeof s;
    s.abi_version = TTRC_ABI_VERSION;
    s.name = "model.layers.3.mlp";
    s.layer_index = TTRC_LAYER_INDEX_AUTO;
    s.layer_kind = TTRC_KIND_AUTO;
    s.device_kind = TTRC_DEV_CPU;
    s.dtype = TTRC_DTYPE_F32;
    s.phase = TTRC_PHASE_DECODE;
    s.token_index = 7;
    s.stats_valid = TTRC_STATS_BASIC;
    s.mean = 0.5f;
    s.rms = 1.25f;
    rc = ttrc_publish_layer_stats(&s);
    if (rc != TTRC_OK) {
        std::fprintf(stderr, "consumer: ttrc_publish_layer_stats: %s\n", ttrc_strerror(rc));
        ttrc_session_close();
        return 1;
    }

    tt::ReaderOptions ro;
    ro.name = name;
    tt::ShmReader reader(ro);
    std::vector<tt::PacketPayload> got;
    const tt::PacketPayload* layer = nullptr;
    for (int i = 0; i < 400 && layer == nullptr; ++i) {
        reader.poll(got);
        for (const tt::PacketPayload& p : got) {
            if (p.packet_type == uint8_t(tt::PacketType::LayerStats)) layer = &p;
        }
        if (layer == nullptr) usleep(5000);
    }
    const bool ok = layer != nullptr && tt::layer_name_of(*layer) == "model.layers.3.mlp" && layer->token_index == 7 &&
                    layer->layer_index == 3 && layer->mean == 0.5f && layer->rms == 1.25f;
    ttrc_session_close();
    std::printf("install consumer: TensorTrace %.*s, ABI %u, %zu packet(s) read back through %s: %s\n",
                int(tt::library_version().size()), tt::library_version().data(), ttrc_abi_version(), got.size(),
                name.c_str(), ok ? "OK" : "MISMATCH");
    std::printf("install consumer: ggml bridge: %s\n", ttrc_ggml_available() ? "llama.cpp" : "stub");
    return ok ? 0 : 1;
}
