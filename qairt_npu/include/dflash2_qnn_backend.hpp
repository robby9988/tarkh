#pragma once

// ============================================================================
// Zero-Invasion QAIRT HTP v79 (SM8750) Backend Interface for Qwen4 DFlash2
//
// Design Goals:
//   1. Strictly mirrors `qc::Qwen4Dflash2Drafter` (quanta_core/qwen4_dflash2.hpp)
//      entry points (`update_context`, `draft`, `reset`, `truncate`) without
//      modifying any file under `quanta_core/`.
//   2. Eliminates per-round CPU<->NPU memcpy overhead via persistent zero-copy
//      DMA-BUF / AHardwareBuffer / Hexagon RPCMEM shared memory registered once
//      with `QnnMem_register()` (`QNN_MEM_TYPE_ION` / `QNN_MEM_TYPE_CUSTOM`).
//   3. Supports both export boundaries:
//        - `CoreOnly`:         HTP -> fn_draft [7, 2048] -> CPU LM Head + Selector
//        - `CorePlusSelector`: HTP -> (fn_draft [7, 2048], hsel [7, 256]) ->
//                              CPU LM Head (Hot-32K) + 2.3 KB codebook walk
// ============================================================================

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

struct AHardwareBuffer; // Forward declaration for Android NDK zero-copy interop

namespace qc::qnn_v79 {

static constexpr uint32_t kSm8750SocId = 69;
static constexpr const char * kHexagonDspArch = "v79";
static constexpr uint32_t kVtcmBudgetMb = 8;

// Exact DF2P v1 static tensor geometry (`quanta_core/qwen4_dflash2.hpp`)
static constexpr int kDf2Layers = 5;
static constexpr int kDf2Hidden = 2048;
static constexpr int kDf2Heads = 16;
static constexpr int kDf2KvHeads = 2;
static constexpr int kDf2HeadDim = 128;
static constexpr int kDf2Inter = 6144;
static constexpr int kDf2BlockSize = 8;
static constexpr int kDf2MaxDrafts = 7;
static constexpr int kDf2RingSlots = 2064;
static constexpr int kDf2TotalKv = kDf2RingSlots + kDf2BlockSize; // 2072
static constexpr int kDf2SelectorRank = 256;
static constexpr int kDf2NumTaps = 5;

enum class ExportBoundary : uint8_t {
    CoreOnly = 0,         // Output: fn_draft [1, 7, 2048]
    CorePlusSelector = 1, // Output: fn_draft [1, 7, 2048] + hsel [1, 7, 256]
};

enum class PrecisionProfile : uint8_t {
    W4A16 = 0,     // Balanced throughput & accuracy
    W4A8 = 1,      // Max bandwidth / lowest HTP weight fetch time
    Fp8OrW8A16 = 2 // SM8750 v79 native HMX FP8 (activation.hf * weight.f8) / W8A16
};

enum class ZeroCopyAllocType : uint8_t {
    RpcMemHeap = 0,      // rpcmem_alloc(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_DEFAULT_FLAGS, bytes)
    DmaBufHeap = 1,      // /dev/dma_heap/system -> ioctl(DMA_HEAP_IOCTL_ALLOC) -> fd
    AHardwareBuffer = 2, // Android AHardwareBuffer (CPU + GPU + NPU 3-way zero-copy)
};

// Descriptor for a single CPU/GPU/HTP shared zero-copy buffer.
// Registered ONCE with QNN (`QnnMem_register`) at init; never re-mapped per draft round.
struct SharedMemBuffer {
    ZeroCopyAllocType alloc_type = ZeroCopyAllocType::RpcMemHeap;
    void * cpu_va = nullptr;          // Mapped CPU virtual address (cache-coherent / sync'd)
    int dmabuf_fd = -1;               // DMA-BUF / ION / RPCMEM file descriptor for FastRPC
    AHardwareBuffer * ahb = nullptr;  // Optional Android AHardwareBuffer handle
    uint64_t qnn_mem_handle = 0;      // Opaque `Qnn_MemHandle_t` from `QnnMem_register`
    size_t size_bytes = 0;
    size_t alignment = 4096;
    bool coherent = true;             // False requires explicit DMA_BUF_IOCTL_SYNC

    bool valid() const { return cpu_va != nullptr && dmabuf_fd >= 0 && size_bytes > 0; }
};

// Persistent zero-copy I/O slab mapped across CPU and Hexagon HTP v79 SMMU.
// Total static footprint (FP16 ring + FP16 I/O): ~10.6 MiB resident in one DMA-BUF/RPCMEM slab.
struct Dflash2ZeroCopyBindings {
    // Inputs to `dflash2_core_*` graph
    SharedMemBuffer block_embeds; // [1, 8, 2048]            (~32 KB FP16)
    SharedMemBuffer k_ring;       // [5, 2, 2064, 128]       (~5.28 MB FP16)
    SharedMemBuffer v_ring;       // [5, 2, 2064, 128]       (~5.28 MB FP16)
    SharedMemBuffer rope_cos;     // [1, 1, 8, 64]           (~1 KB FP16)
    SharedMemBuffer rope_sin;     // [1, 1, 8, 64]           (~1 KB FP16)
    SharedMemBuffer attn_mask;    // [1, 1, 8, 2072]         (~33 KB FP16, additive 0/-1e4)

    // Outputs from `dflash2_core_*` graph
    SharedMemBuffer fn_draft;     // [1, 7, 2048]            (~28 KB FP16)
    SharedMemBuffer hsel;         // [1, 7, 256]             (~3.5 KB FP16, CorePlusSelector)

    // Optional `context_update` graph buffers (fixed chunk C=8)
    SharedMemBuffer ctx_taps;     // [1, 8, 10240]           (~160 KB FP16)
    SharedMemBuffer ctx_k_new;    // [5, 2, 8, 128]          (~20 KB FP16)
    SharedMemBuffer ctx_v_new;    // [5, 2, 8, 128]          (~20 KB FP16)
};

// Fine-grained per-round latency breakdown for Ace 5 Pro acceptance gating (< 7.0 ms target).
struct DraftRoundProfile {
    double pack_and_mask_ms = 0.0;  // CPU: anchor+mask embed + RoPE cos/sin + ring mask write
    double fastrpc_submit_ms = 0.0; // FastRPC / DMA-BUF cache sync + HTP dispatch overhead
    double htp_execute_ms = 0.0;    // Hexagon HTP v79 5-layer graph execution time
    double cpu_lm_head_ms = 0.0;    // CPU: shared output.weight Hot-32K Top-16 + selector walk
    double total_ms = 0.0;          // End-to-end single-round draft latency
};

struct QnnHtpV79Config {
    std::string draft_context_bin_path;       // Offline-compiled .bin for SM8750 v79
    std::string ctx_update_context_bin_path;  // Optional context_update .bin
    std::string qnn_libs_dir;                 // e.g. /data/local/tmp/qairt_v79/aarch64-android
    std::string adsp_library_path;            // e.g. /data/local/tmp/qairt_v79/hexagon-v79/unsigned
    ExportBoundary boundary = ExportBoundary::CorePlusSelector;
    PrecisionProfile precision = PrecisionProfile::Fp8OrW8A16;
    ZeroCopyAllocType alloc_type = ZeroCopyAllocType::RpcMemHeap;
    uint32_t vtcm_mb = kVtcmBudgetMb;         // Default 8 MB on SM8750
    uint32_t rpc_control_latency_us = 50;
    uint32_t rpc_polling_time_us = 9999;      // Keep HTP awake between consecutive draft rounds
    bool enable_vtcm_sharing = true;
    bool use_burst_power_profile = true;
};

// Zero-invasion abstract backend interface.
// A concrete implementation links `libQnnHtp.so` + `libQnnSystem.so` + `libcdsprpc.so`
// and plugs into the speculative decoding loop alongside CPU `Qwen4Dflash2Drafter`.
class IDflash2QnnBackend {
public:
    virtual ~IDflash2QnnBackend() = default;

    // Initialize QNN HTP v79 backend, load offline context binary, allocate & register
    // persistent zero-copy DMA-BUF/RPCMEM buffers via `QnnMem_register`.
    virtual bool init(const QnnHtpV79Config & cfg) = 0;

    // Release QNN context, deregister `Qnn_MemHandle_t`, and free DMA-BUF/RPCMEM slabs.
    virtual void shutdown() = 0;

    virtual bool is_ready() const = 0;
    virtual ExportBoundary boundary() const = 0;

    // Mirrors `Qwen4Dflash2Drafter::reset()` / `truncate(new_pos)`.
    // Updates host `ring_pos_[2064]` metadata only (zero DSP round-trip).
    virtual void reset() = 0;
    virtual void truncate(int new_pos) = 0;

    // Mirrors `Qwen4Dflash2Drafter::update_context(taps, n_rows, pos0)`.
    // Projects `taps [n_rows, 5 * 2048]` into 5-layer K/V and writes directly into
    // the zero-copy `k_ring` / `v_ring` DMA-BUF slab at `slot = pos % 2064`.
    virtual bool update_context(const float * taps, int n_rows, int pos0) = 0;

    // Mirrors the neural-core portion of `Qwen4Dflash2Drafter::draft()`.
    //
    // Caller writes `block_embeds [8, 2048]` (anchor + 7 mask embeddings) or supplies
    // a pointer copied into `bindings().block_embeds.cpu_va`. Backend fills `rope_cos`,
    // `rope_sin`, and `attn_mask` in-place in zero-copy memory, dispatches HTP v79,
    // and exposes output pointers directly from `fn_draft` (and `hsel` in CorePlusSelector):
    //   - `out_fn_draft`: [7, 2048] FP32/FP16 normalized hidden states for CPU Hot-32K LM Head
    //   - `out_hsel`:     [7, 256]  optional selector hidden projection (nullptr in CoreOnly)
    virtual bool draft_forward(
        const float * block_embeds_8x2048,
        int anchor_pos,
        float * out_fn_draft_7x2048,
        float * out_hsel_7x256 = nullptr) = 0;

    // Direct access to persistent zero-copy slabs for zero-memcpy integration with
    // upstream CPU/Adreno GPU embedding & LM-Head kernels.
    virtual const Dflash2ZeroCopyBindings & bindings() const = 0;
    virtual DraftRoundProfile last_profile() const = 0;
};

} // namespace qc::qnn_v79
