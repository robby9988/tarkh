#pragma once

#include "adreno_vk_spv.h"
#include "batch_kernels.hpp"
#include "kernels.hpp"
#include "pool.hpp"

#if (defined(__ANDROID__) || defined(__linux__)) && __has_include(<vulkan/vulkan.h>)
#include <vulkan/vulkan.h>
#define QC_HAS_VULKAN 1
#else
#define QC_HAS_VULKAN 0
#endif

#if QC_HAS_VULKAN && defined(__ANDROID__) && __has_include(<android/hardware_buffer.h>) && __has_include(<vulkan/vulkan_android.h>)
#include <android/hardware_buffer.h>
#include <vulkan/vulkan_android.h>
#define QC_HAS_ANDROID_AHB 1
#else
#define QC_HAS_ANDROID_AHB 0
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <initializer_list>
#include <limits>
#include <string>
#include <vector>

#if defined(__linux__) || defined(__ANDROID__)
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
#endif

namespace qc {

namespace adreno_cfg {

// Reads an integer flag from /proc/self/cmdline (e.g. "--vk-pool-mb 256" or "--vk-pool-mb=256")
// with fallback to an environment variable (e.g. "QC_VK_POOL_MB"), then default_val.
// Allows runtime tuning without modifying main.cpp or EngineOptions.
inline int parse_cli_or_env_int(const char * flag, const char * env_name, int default_val) {
#if defined(__linux__) || defined(__ANDROID__)
    if (flag && flag[0]) {
        FILE * f = std::fopen("/proc/self/cmdline", "rb");
        if (f) {
            std::string raw;
            char buf[512];
            size_t n = 0;
            while ((n = std::fread(buf, 1, sizeof(buf), f)) > 0) {
                raw.append(buf, n);
            }
            std::fclose(f);

            std::vector<std::string> args;
            size_t pos = 0;
            while (pos < raw.size()) {
                size_t end = raw.find('\0', pos);
                if (end == std::string::npos) end = raw.size();
                if (end > pos) args.emplace_back(raw.data() + pos, end - pos);
                pos = end + 1;
            }
            const std::string key(flag);
            const std::string key_eq = key + "=";
            for (size_t i = 0; i < args.size(); ++i) {
                if (args[i] == key && i + 1 < args.size()) {
                    char * ep = nullptr;
                    long v = std::strtol(args[i + 1].c_str(), &ep, 10);
                    if (ep && ep != args[i + 1].c_str()) return static_cast<int>(v);
                } else if (args[i].rfind(key_eq, 0) == 0) {
                    const char * s = args[i].c_str() + key_eq.size();
                    char * ep = nullptr;
                    long v = std::strtol(s, &ep, 10);
                    if (ep && ep != s) return static_cast<int>(v);
                }
            }
        }
    }
#else
    (void)flag;
#endif
    if (env_name && env_name[0]) {
        const char * ev = std::getenv(env_name);
        if (ev && ev[0]) {
            char * ep = nullptr;
            long v = std::strtol(ev, &ep, 10);
            if (ep && ep != ev) return static_cast<int>(v);
        }
    }
    return default_val;
}

inline constexpr int kMaxVkPoolMb = sizeof(size_t) > 4 ? 4096 : 4095;

inline size_t vk_pool_mb_from_runtime(size_t explicit_mb = 0) {
    if (explicit_mb > 0) return std::min<size_t>(explicit_mb, kMaxVkPoolMb);
    const int mb = parse_cli_or_env_int("--vk-pool-mb", "QC_VK_POOL_MB", 256);
    return static_cast<size_t>(std::clamp(mb, 32, kMaxVkPoolMb));
}

inline int adreno_prefill_min_b_from_runtime() {
    int v = parse_cli_or_env_int("--adreno-prefill-min-b", "QC_ADRENO_PREFILL_MIN_B", 16);
    return std::max(1, v);
}

// Experimental decode-time (speculative verify) GPU offload threshold.
// Default 0 = disabled (Prefill-only), avoiding small-batch B=4..8 submit/sync overhead.
inline int adreno_decode_min_b_from_runtime() {
    int v = parse_cli_or_env_int("--adreno-decode-min-b", "QC_ADRENO_DECODE_MIN_B", 0);
    return std::max(0, v);
}

} // namespace adreno_cfg

#if QC_HAS_VULKAN

// Vulkan 1.1+ compute backend for Adreno 830 / 750, loaded dynamically.
// Path 1B and Path 2 share the --vk-pool-mb streaming budget:
//   Path 1A: VK_EXT_external_memory_host (only enabled after real PROT_READ file mmap probe succeeds)
//   Path 1B: Android AHardwareBuffer (AHARDWAREBUFFER_FORMAT_BLOB + GPU_DATA_BUFFER) double-buffered streaming pool
//   Path 2:  Generic HOST_VISIBLE | HOST_COHERENT double-buffered streaming pool
//   Path 3:  Graceful pure-CPU fallback
class AdrenoVk {
public:
    static constexpr int kStreamSlots = 2;
    static constexpr int kMaxBatch = 128;

    enum class MemPath : int {
        None = 0,
        HostPtrDirect = 1,       // Path 1A
        AhbStreamPool = 2,       // Path 1B (Android primary)
        CoherentStreamPool = 3,  // Path 2
        CpuFallback = 4          // Path 3
    };

    struct Buf {
        VkBuffer buf = VK_NULL_HANDLE;
        VkDeviceMemory mem = VK_NULL_HANDLE;
        void * mapped = nullptr;
        size_t size = 0;
        VkDeviceSize allocation_size = 0;
        bool non_coherent = false;
        bool is_ahb = false;
        bool is_host_import = false;
#if QC_HAS_ANDROID_AHB
        AHardwareBuffer * ahb = nullptr;
#endif
    };

    AdrenoVk() = default;
    ~AdrenoVk() { shutdown(); }
    AdrenoVk(const AdrenoVk &) = delete;
    AdrenoVk & operator=(const AdrenoVk &) = delete;

    bool available() const { return ready_; }
    bool unified_uma() const { return ready_ && has_unified_mem(); }
    bool stream_ready() const { return ready_ && stream_pool_ready_; }
    bool host_ptr_import_supported() const { return ready_ && host_ptr_import_ok_; }
    MemPath mem_path() const { return mem_path_; }
    size_t pool_budget_bytes() const { return pool_budget_bytes_; }
    size_t pool_allocated_bytes() const { return pool_allocated_bytes_; }
    uint32_t subgroup_size() const { return subgroup_size_; }
    const std::string & device_name() const { return dev_name_; }

    static const char * mem_path_name(MemPath p) {
        switch (p) {
            case MemPath::HostPtrDirect:      return "Path1A:VK_EXT_external_memory_host";
            case MemPath::AhbStreamPool:      return "Path1B:AHardwareBuffer_BLOB_ZeroCopyPool";
            case MemPath::CoherentStreamPool: return "Path2:HOST_COHERENT_StreamPool";
            case MemPath::CpuFallback:        return "Path3:CPU_Fallback";
            default:                          return "None";
        }
    }

    // Allocate zero-copy UMA buffer preferring HOST_CACHED for read-only weights (pack_dense mode).
    bool alloc_uma(size_t sz, Buf & out, bool prefer_cached = true) {
        if (!ready_) return false;
        return alloc_buf(sz, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, true, out, prefer_cached);
    }

    // Path 1A: Zero-copy import of an existing read-only file-backed mmap region.
    // Only succeeds if the startup PROT_READ mmap probe verified memoryTypeBits != 0
    // and ptr/size satisfy minImportedHostPointerAlignment.
    bool import_host_ptr_ro(const void * ptr, size_t sz, Buf & out) {
        if (!ready_ || !host_ptr_import_ok_ || !ptr || sz == 0) return false;
        const size_t align = std::max<size_t>(min_host_ptr_align_, 1);
        const uintptr_t addr = reinterpret_cast<uintptr_t>(ptr);
        if ((addr & (align - 1)) != 0) return false;
        const size_t aligned_sz = (sz + align - 1) & ~(align - 1);

        VkMemoryHostPointerPropertiesEXT hp {};
        hp.sType = VK_STRUCTURE_TYPE_MEMORY_HOST_POINTER_PROPERTIES_EXT;
        if (vkGetMemoryHostPointerPropertiesEXT_(
                dev_, VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT,
                const_cast<void *>(ptr), &hp) != VK_SUCCESS || hp.memoryTypeBits == 0) {
            return false;
        }

        VkExternalMemoryBufferCreateInfo embci {};
        embci.sType = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO;
        embci.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT;

        VkBufferCreateInfo bci {};
        bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        bci.pNext = &embci;
        bci.size = aligned_sz;
        bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
        bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        if (vkCreateBuffer_(dev_, &bci, nullptr, &out.buf) != VK_SUCCESS) {
            out = {};
            return false;
        }

        VkMemoryRequirements mr {};
        vkGetBufferMemoryRequirements_(dev_, out.buf, &mr);
        const uint32_t valid_bits = mr.memoryTypeBits & hp.memoryTypeBits;
        uint32_t mt = find_mem_type(valid_bits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        if (mt == UINT32_MAX) mt = find_mem_type(valid_bits, 0);
        if (mt == UINT32_MAX || mr.size > aligned_sz) {
            vkDestroyBuffer_(dev_, out.buf, nullptr);
            out = {};
            return false;
        }

        VkImportMemoryHostPointerInfoEXT ihpi {};
        ihpi.sType = VK_STRUCTURE_TYPE_IMPORT_MEMORY_HOST_POINTER_INFO_EXT;
        ihpi.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT;
        ihpi.pHostPointer = const_cast<void *>(ptr);

        VkMemoryAllocateInfo mai {};
        mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        mai.pNext = &ihpi;
        mai.allocationSize = aligned_sz;
        mai.memoryTypeIndex = mt;
        if (vkAllocateMemory_(dev_, &mai, nullptr, &out.mem) != VK_SUCCESS) {
            vkDestroyBuffer_(dev_, out.buf, nullptr);
            out = {};
            return false;
        }
        if (vkBindBufferMemory_(dev_, out.buf, out.mem, 0) != VK_SUCCESS) {
            vkFreeMemory_(dev_, out.mem, nullptr);
            vkDestroyBuffer_(dev_, out.buf, nullptr);
            out = {};
            return false;
        }
        out.mapped = nullptr; // owned by external mmap; do not unmap
        out.size = aligned_sz;
        out.non_coherent = false;
        out.is_ahb = false;
        out.is_host_import = true;
        return true;
    }

    bool flush_uma(const Buf & b) {
        if (!ready_ || !b.mem || !b.non_coherent || b.is_ahb || b.is_host_import) return true;
        VkMappedMemoryRange mr { VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE, nullptr, b.mem, 0, VK_WHOLE_SIZE };
        return vkFlushMappedMemoryRanges_(dev_, 1, &mr) == VK_SUCCESS;
    }

    bool invalidate_uma(const Buf & b) {
        if (!ready_ || !b.mem || !b.non_coherent || b.is_ahb || b.is_host_import) return true;
        VkMappedMemoryRange mr { VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE, nullptr, b.mem, 0, VK_WHOLE_SIZE };
        return vkInvalidateMappedMemoryRanges_(dev_, 1, &mr) == VK_SUCCESS;
    }

    void free_uma(Buf & b) { if (ready_) free_buf(b); }

    // Asynchronous double-buffered submit for pre-resident Buf (Path 1A or pack_dense UMA).
    // Returns slot index [0..kStreamSlots-1], or -1 on failure.
    int gemm_packed_q4_buf_submit(const Buf & w_uma, uint32_t M, uint32_t K,
                                  const float * const * xs, int B) {
        if (!stream_ready() || !w_uma.buf || w_uma.size > max_storage_range_ ||
            VkDeviceSize(M) * (K / 32) * sizeof(BlockQ4_0) > w_uma.size ||
            B <= 0 || B > kMaxBatch || M == 0 || (M & 3u) != 0 || K == 0 || (K & 31u) != 0) {
            return -1;
        }
        const int s = acquire_slot();
        if (s < 0) return -1;
        StreamSlot & slot = slots_[s];

        const VkDeviceSize x_need = VkDeviceSize(B) * K * sizeof(float);
        const VkDeviceSize y_need = VkDeviceSize(B) * M * sizeof(float);
        if (!ensure_slot_xy(slot, x_need, y_need)) return -1;
        if (!upload_x(slot.x_buf, xs, B, K)) return -1;

        return submit_slot(slot, w_uma.buf, M, K, B) ? s : -1;
    }

    // Asynchronous double-buffered streaming submit for --no-pack-dense weights.
    // Streams TileQ4_0_4r into slot's AHB zero-copy (Path 1B) or HOST_COHERENT (Path 2) buffer
    // under strict --vk-pool-mb cap. Returns slot index [0..kStreamSlots-1], or -1 on failure.
    int gemm_packed_q4_stream_submit(const void * w_tiles, size_t w_bytes, uint32_t M, uint32_t K,
                                     const float * const * xs, int B) {
        return stream_submit(w_tiles, w_bytes, M, K, xs, B, nullptr);
    }

    // Pack ordinary row-major GGUF weights directly into the same bounded slot.
    int gemm_packed_q4_stream_submit(const TensorInfo & w, const float * const * xs, int B) {
        if (w.type != TensorType::Q4_0 || w.n_dims != 2 ||
            w.ne[0] > std::numeric_limits<int>::max() || w.ne[1] > std::numeric_limits<int>::max()) return -1;
        const auto M = static_cast<uint32_t>(w.ne[1]);
        const auto K = static_cast<uint32_t>(w.ne[0]);
        return stream_submit(w.data, VkDeviceSize(M) * (K / 32) * sizeof(BlockQ4_0), M, K, xs, B, &w);
    }

    // Wait ONLY for the specific slot's VkFence (no vkQueueWaitIdle!) and copy back Y.
    bool gemm_packed_q4_slot_wait(int s, uint32_t M, int B, float * const * ys) {
        if (!ready_ || s < 0 || s >= kStreamSlots) return false;
        StreamSlot & slot = slots_[s];
        if (!wait_slot(slot)) return false;
        if (!ys || download_y(slot.y_buf, ys, B, M)) return true;
        stream_pool_ready_ = false;
        return false;
    }

    // Convenience synchronous streaming wrapper
    bool gemm_packed_q4_stream(const void * w_tiles, size_t w_bytes, uint32_t M, uint32_t K,
                               const float * const * xs, int B, float * const * ys) {
        const int s = gemm_packed_q4_stream_submit(w_tiles, w_bytes, M, K, xs, B);
        return s >= 0 && gemm_packed_q4_slot_wait(s, M, B, ys);
    }

    // Backwards-compatible async submit for pre-resident Buf (used by inkling2.hpp / calibrate.hpp)
    bool gemm_packed_q4_submit(const Buf & w_uma, uint32_t M, uint32_t K,
                               const float * const * xs, int B) {
        const int s = gemm_packed_q4_buf_submit(w_uma, M, K, xs, B);
        if (s < 0) return false;
        last_legacy_slot_ = s;
        return true;
    }

    void gemm_packed_q4_wait(uint32_t M, int B, float * const * ys) {
        if (last_legacy_slot_ < 0) return;
        gemm_packed_q4_slot_wait(last_legacy_slot_, M, B, ys);
        last_legacy_slot_ = -1;
    }

    // Synchronous convenience wrapper (used by calibrate/benchmarks)
    bool gemm_packed_q4(const Buf & w_uma, uint32_t M, uint32_t K,
                        const float * const * xs, int B, float * const * ys) {
        const int s = gemm_packed_q4_buf_submit(w_uma, M, K, xs, B);
        return s >= 0 && gemm_packed_q4_slot_wait(s, M, B, ys);
    }

    bool init(size_t pool_mb = 0) {
        if (ready_) return true;

        const size_t cap_mb = adreno_cfg::vk_pool_mb_from_runtime(pool_mb);
        pool_budget_bytes_ = cap_mb * 1024ULL * 1024ULL;
        pool_allocated_bytes_ = 0;

        lib_ = ::dlopen("libvulkan.so", RTLD_NOW | RTLD_LOCAL);
        if (!lib_) lib_ = ::dlopen("libvulkan.so.1", RTLD_NOW | RTLD_LOCAL);
        if (!lib_) {
            mem_path_ = MemPath::CpuFallback;
            std::printf("AdrenoVk: libvulkan.so not found -> %s\n", mem_path_name(mem_path_));
            return false;
        }

        vkGetInstanceProcAddr_ = reinterpret_cast<PFN_vkGetInstanceProcAddr>(::dlsym(lib_, "vkGetInstanceProcAddr"));
        if (!vkGetInstanceProcAddr_) return fail_to_cpu("vkGetInstanceProcAddr missing");
        auto vkCreateInstance = reinterpret_cast<PFN_vkCreateInstance>(vkGetInstanceProcAddr_(nullptr, "vkCreateInstance"));
        if (!vkCreateInstance) return fail_to_cpu("vkCreateInstance missing");

        VkApplicationInfo ai {};
        ai.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
        ai.pApplicationName = "quanta_core";
        ai.apiVersion = VK_API_VERSION_1_1;
        VkInstanceCreateInfo ici {};
        ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
        ici.pApplicationInfo = &ai;
        if (vkCreateInstance(&ici, nullptr, &inst_) != VK_SUCCESS) return fail_to_cpu("vkCreateInstance failed");

        #define LOAD_I(fn) fn##_ = reinterpret_cast<PFN_##fn>(vkGetInstanceProcAddr_(inst_, #fn)); if (!fn##_) return fail_to_cpu(#fn " missing")
        LOAD_I(vkDestroyInstance);
        LOAD_I(vkEnumeratePhysicalDevices);
        LOAD_I(vkGetPhysicalDeviceProperties);
        LOAD_I(vkGetPhysicalDeviceMemoryProperties);
        LOAD_I(vkGetPhysicalDeviceQueueFamilyProperties);
        LOAD_I(vkEnumerateDeviceExtensionProperties);
        LOAD_I(vkCreateDevice);
        LOAD_I(vkGetDeviceProcAddr);
        #undef LOAD_I
        vkGetPhysicalDeviceProperties2_ = reinterpret_cast<PFN_vkGetPhysicalDeviceProperties2>(
            vkGetInstanceProcAddr_(inst_, "vkGetPhysicalDeviceProperties2"));

        uint32_t nd = 0;
        vkEnumeratePhysicalDevices_(inst_, &nd, nullptr);
        if (nd == 0) return fail_to_cpu("no Vulkan physical devices");
        std::vector<VkPhysicalDevice> devs(nd);
        vkEnumeratePhysicalDevices_(inst_, &nd, devs.data());

        // Prefer GPU (Adreno / integrated / discrete)
        phys_ = devs[0];
        for (auto d : devs) {
            VkPhysicalDeviceProperties p {};
            vkGetPhysicalDeviceProperties_(d, &p);
            if (p.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU ||
                p.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) {
                phys_ = d;
                break;
            }
        }
        VkPhysicalDeviceProperties props {};
        vkGetPhysicalDeviceProperties_(phys_, &props);
        if (props.apiVersion < VK_API_VERSION_1_1) return fail_to_cpu("Vulkan 1.1 compute required");
        dev_name_ = props.deviceName;
        api_ver_ = props.apiVersion;
        driver_ver_ = props.driverVersion;
        max_storage_range_ = props.limits.maxStorageBufferRange;
        max_group_count_x_ = props.limits.maxComputeWorkGroupCount[0];
        vkGetPhysicalDeviceMemoryProperties_(phys_, &mem_props_);

        // Enumerate device extensions
        uint32_t n_ext = 0;
        vkEnumerateDeviceExtensionProperties_(phys_, nullptr, &n_ext, nullptr);
        std::vector<VkExtensionProperties> exts(n_ext);
        if (n_ext > 0) vkEnumerateDeviceExtensionProperties_(phys_, nullptr, &n_ext, exts.data());
        auto has_ext = [&](const char * name) {
            for (const auto & e : exts) {
                if (std::strcmp(e.extensionName, name) == 0) return true;
            }
            return false;
        };

        std::vector<const char *> enabled_exts;
        const bool ext_host_ptr = has_ext(VK_EXT_EXTERNAL_MEMORY_HOST_EXTENSION_NAME);
        if (ext_host_ptr) enabled_exts.push_back(VK_EXT_EXTERNAL_MEMORY_HOST_EXTENSION_NAME);

#if QC_HAS_ANDROID_AHB
        const bool ext_ahb = has_ext(VK_ANDROID_EXTERNAL_MEMORY_ANDROID_HARDWARE_BUFFER_EXTENSION_NAME) &&
                             has_ext(VK_EXT_QUEUE_FAMILY_FOREIGN_EXTENSION_NAME);
        if (ext_ahb) {
            enabled_exts.push_back(VK_ANDROID_EXTERNAL_MEMORY_ANDROID_HARDWARE_BUFFER_EXTENSION_NAME);
            enabled_exts.push_back(VK_EXT_QUEUE_FAMILY_FOREIGN_EXTENSION_NAME);
        }
#endif

        // Query subgroup size & external memory host alignment via vkGetPhysicalDeviceProperties2
        if (vkGetPhysicalDeviceProperties2_) {
            VkPhysicalDeviceSubgroupProperties sg {};
            sg.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES;
            VkPhysicalDeviceExternalMemoryHostPropertiesEXT hp_props {};
            hp_props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_MEMORY_HOST_PROPERTIES_EXT;
            if (ext_host_ptr) sg.pNext = &hp_props;
            VkPhysicalDeviceProperties2 p2 {};
            p2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
            p2.pNext = &sg;
            vkGetPhysicalDeviceProperties2_(phys_, &p2);
            if (sg.subgroupSize > 0) subgroup_size_ = sg.subgroupSize;
            if (ext_host_ptr && hp_props.minImportedHostPointerAlignment > 0) {
                min_host_ptr_align_ = static_cast<size_t>(hp_props.minImportedHostPointerAlignment);
            }
        }

        uint32_t nq = 0;
        vkGetPhysicalDeviceQueueFamilyProperties_(phys_, &nq, nullptr);
        std::vector<VkQueueFamilyProperties> qf(nq);
        vkGetPhysicalDeviceQueueFamilyProperties_(phys_, &nq, qf.data());
        qfam_ = UINT32_MAX;
        for (uint32_t i = 0; i < nq; ++i) {
            if (qf[i].queueFlags & VK_QUEUE_COMPUTE_BIT) { qfam_ = i; break; }
        }
        if (qfam_ == UINT32_MAX) return fail_to_cpu("no compute queue family");

        float prio = 1.0f;
        VkDeviceQueueCreateInfo qci {};
        qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
        qci.queueFamilyIndex = qfam_;
        qci.queueCount = 1;
        qci.pQueuePriorities = &prio;

        VkDeviceCreateInfo dci {};
        dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
        dci.queueCreateInfoCount = 1;
        dci.pQueueCreateInfos = &qci;
        dci.enabledExtensionCount = static_cast<uint32_t>(enabled_exts.size());
        dci.ppEnabledExtensionNames = enabled_exts.empty() ? nullptr : enabled_exts.data();
        if (vkCreateDevice_(phys_, &dci, nullptr, &dev_) != VK_SUCCESS) {
            return fail_to_cpu("vkCreateDevice failed");
        }

        #define LOAD_D(fn) fn##_ = reinterpret_cast<PFN_##fn>(vkGetDeviceProcAddr_(dev_, #fn)); if (!fn##_) return fail_to_cpu(#fn " missing")
        LOAD_D(vkDestroyDevice);
        LOAD_D(vkGetDeviceQueue);
        LOAD_D(vkCreateCommandPool);
        LOAD_D(vkDestroyCommandPool);
        LOAD_D(vkAllocateCommandBuffers);
        LOAD_D(vkBeginCommandBuffer);
        LOAD_D(vkEndCommandBuffer);
        LOAD_D(vkResetCommandBuffer);
        LOAD_D(vkQueueSubmit);
        LOAD_D(vkQueueWaitIdle);
        LOAD_D(vkCreateFence);
        LOAD_D(vkDestroyFence);
        LOAD_D(vkWaitForFences);
        LOAD_D(vkResetFences);
        LOAD_D(vkCreateBuffer);
        LOAD_D(vkDestroyBuffer);
        LOAD_D(vkGetBufferMemoryRequirements);
        LOAD_D(vkAllocateMemory);
        LOAD_D(vkFreeMemory);
        LOAD_D(vkBindBufferMemory);
        LOAD_D(vkMapMemory);
        LOAD_D(vkUnmapMemory);
        LOAD_D(vkFlushMappedMemoryRanges);
        LOAD_D(vkInvalidateMappedMemoryRanges);
        LOAD_D(vkCreateShaderModule);
        LOAD_D(vkDestroyShaderModule);
        LOAD_D(vkCreateDescriptorSetLayout);
        LOAD_D(vkDestroyDescriptorSetLayout);
        LOAD_D(vkCreatePipelineLayout);
        LOAD_D(vkDestroyPipelineLayout);
        LOAD_D(vkCreateComputePipelines);
        LOAD_D(vkDestroyPipeline);
        LOAD_D(vkCreateDescriptorPool);
        LOAD_D(vkDestroyDescriptorPool);
        LOAD_D(vkAllocateDescriptorSets);
        LOAD_D(vkUpdateDescriptorSets);
        LOAD_D(vkCmdBindPipeline);
        LOAD_D(vkCmdBindDescriptorSets);
        LOAD_D(vkCmdPushConstants);
        LOAD_D(vkCmdDispatch);
        LOAD_D(vkCmdPipelineBarrier);
        #undef LOAD_D

        if (ext_host_ptr) {
            vkGetMemoryHostPointerPropertiesEXT_ = reinterpret_cast<PFN_vkGetMemoryHostPointerPropertiesEXT>(
                vkGetDeviceProcAddr_(dev_, "vkGetMemoryHostPointerPropertiesEXT"));
        }
#if QC_HAS_ANDROID_AHB
        if (ext_ahb) {
            vkGetAndroidHardwareBufferPropertiesANDROID_ =
                reinterpret_cast<PFN_vkGetAndroidHardwareBufferPropertiesANDROID>(
                    vkGetDeviceProcAddr_(dev_, "vkGetAndroidHardwareBufferPropertiesANDROID"));
            load_android_ahb_syms();
        }
#endif

        vkGetDeviceQueue_(dev_, qfam_, 0, &queue_);

        VkCommandPoolCreateInfo cpci {};
        cpci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
        cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        cpci.queueFamilyIndex = qfam_;
        if (vkCreateCommandPool_(dev_, &cpci, nullptr, &cmd_pool_) != VK_SUCCESS) {
            return fail_to_cpu("vkCreateCommandPool failed");
        }

        VkCommandBufferAllocateInfo cbai {};
        cbai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        cbai.commandPool = cmd_pool_;
        cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        cbai.commandBufferCount = 1;
        if (vkAllocateCommandBuffers_(dev_, &cbai, &cmd_) != VK_SUCCESS) {
            return fail_to_cpu("vkAllocateCommandBuffers(bw) failed");
        }

        if (!create_pipelines()) return fail_to_cpu("create_pipelines failed");

        // Allocate per-slot command buffers, descriptor sets, and fences for async double-buffering
        VkCommandBuffer slot_cmds[kStreamSlots] {};
        cbai.commandBufferCount = kStreamSlots;
        if (vkAllocateCommandBuffers_(dev_, &cbai, slot_cmds) != VK_SUCCESS) {
            return fail_to_cpu("vkAllocateCommandBuffers(slots) failed");
        }
        VkDescriptorSetLayout dsls[kStreamSlots] = { dsl_gemm_, dsl_gemm_ };
        VkDescriptorSet slot_ds[kStreamSlots] {};
        VkDescriptorSetAllocateInfo dsai { VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, dpool_, kStreamSlots, dsls };
        if (vkAllocateDescriptorSets_(dev_, &dsai, slot_ds) != VK_SUCCESS) {
            return fail_to_cpu("vkAllocateDescriptorSets(slots) failed");
        }
        VkFenceCreateInfo fci { VK_STRUCTURE_TYPE_FENCE_CREATE_INFO, nullptr, 0 };
        for (int i = 0; i < kStreamSlots; ++i) {
            slots_[i].cmd = slot_cmds[i];
            slots_[i].ds = slot_ds[i];
            if (vkCreateFence_(dev_, &fci, nullptr, &slots_[i].fence) != VK_SUCCESS) {
                return fail_to_cpu("vkCreateFence failed");
            }
        }

        // --- Path 1A Probe: real PROT_READ file-backed mmap verification ---
        host_ptr_import_ok_ = false;
        if (ext_host_ptr && vkGetMemoryHostPointerPropertiesEXT_) {
            host_ptr_import_ok_ = probe_host_ptr_file_mmap();
        } else {
            std::printf("AdrenoVk: Path 1A (VK_EXT_external_memory_host) not exposed by driver; skipping.\n");
        }

        // --- Path 1B (Android AHB BLOB) -> Path 2 (HOST_COHERENT) streaming pool setup ---
        use_ahb_pool_ = false;
#if QC_HAS_ANDROID_AHB
        if (ext_ahb && vkGetAndroidHardwareBufferPropertiesANDROID_ && ahb_syms_ready_) {
            Buf test_ahb;
            if (alloc_ahb_buf(64 * 1024, test_ahb, pool_budget_bytes_)) {
                free_buf(test_ahb);
                use_ahb_pool_ = true;
            } else {
                std::printf("AdrenoVk: Path 1B (AHardwareBuffer BLOB) probe allocation failed; falling back to Path 2.\n");
            }
        }
#endif

        // Pre-warm compact initial X/Y scratch buffers (strictly inside pool_budget_bytes_)
        stream_pool_ready_ = true;
        const size_t init_xy = std::min<size_t>(size_t(64) * 3072 * sizeof(float), pool_budget_bytes_ / 16);
        for (int i = 0; i < kStreamSlots; ++i) {
            if (!ensure_slot_xy(slots_[i], init_xy, init_xy)) {
                stream_pool_ready_ = false;
                break;
            }
        }
        if (!stream_pool_ready_ && use_ahb_pool_) {
            // Retry Path 2 if Path 1B failed during slot warmup
            release_stream_pool_bufs();
            use_ahb_pool_ = false;
            stream_pool_ready_ = true;
            for (int i = 0; i < kStreamSlots; ++i) {
                if (!ensure_slot_xy(slots_[i], init_xy, init_xy)) {
                    stream_pool_ready_ = false;
                    break;
                }
            }
        }

        if (!stream_pool_ready_) {
            return fail_to_cpu("failed to initialize streaming buffer pool within --vk-pool-mb cap");
        }

        if (host_ptr_import_ok_) {
            mem_path_ = MemPath::HostPtrDirect;
        } else if (use_ahb_pool_) {
            mem_path_ = MemPath::AhbStreamPool;
        } else {
            mem_path_ = MemPath::CoherentStreamPool;
        }

        ready_ = true;
        std::printf("AdrenoVk: ready | %s | Vulkan %u.%u.%u (drv 0x%x) | sg=%u | %s | stream_pool=%s | pool_cap=%zu MiB\n",
                    dev_name_.c_str(),
                    VK_VERSION_MAJOR(api_ver_), VK_VERSION_MINOR(api_ver_), VK_VERSION_PATCH(api_ver_),
                    driver_ver_, subgroup_size_, mem_path_name(mem_path_),
                    mem_path_name(use_ahb_pool_ ? MemPath::AhbStreamPool : MemPath::CoherentStreamPool),
                    static_cast<size_t>(pool_budget_bytes_ / (1024ULL * 1024ULL)));
        return true;
    }

    void run_benchmark(ThreadPool & pool) {
        if (!init()) {
            std::printf("AdrenoVk: Vulkan compute GPU not available on this host.\n");
            return;
        }
        std::printf("=== Adreno Vulkan Compute Benchmark ===\n");
        std::printf("Device: %s | Vulkan %u.%u.%u | sg=%u | unified_uma=%d | path=%s\n",
                    dev_name_.c_str(),
                    VK_VERSION_MAJOR(api_ver_), VK_VERSION_MINOR(api_ver_), VK_VERSION_PATCH(api_ver_),
                    subgroup_size_, has_unified_mem() ? 1 : 0, mem_path_name(mem_path_));

        using Clock = std::chrono::steady_clock;

        // 1) Standalone DRAM Read Bandwidth (256 MiB uvec4 coalesced stream)
        constexpr size_t kBytes = 256ULL * 1024 * 1024;
        constexpr uint32_t kVecs = static_cast<uint32_t>(kBytes / 16);
        constexpr uint32_t kWgs = 1024;
        Buf b_in, b_out;
        if (!alloc_buf(kBytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, true, b_in) ||
            !alloc_buf(kWgs * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, true, b_out)) {
            std::printf("AdrenoVk: failed to allocate 256 MiB UMA buffer\n");
            return;
        }
        std::memset(b_in.mapped, 0x33, kBytes);

        bind_bufs(ds_bw_, {b_in.buf, b_out.buf});
        auto run_bw = [&](uint32_t n_vecs, uint32_t off_vecs, int iters) {
            VkCommandBufferBeginInfo bi { VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, 0, nullptr };
            vkResetCommandBuffer_(cmd_, 0);
            vkBeginCommandBuffer_(cmd_, &bi);
            vkCmdBindPipeline_(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_bw_);
            vkCmdBindDescriptorSets_(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, layout_bw_, 0, 1, &ds_bw_, 0, nullptr);
            uint32_t pc[2] = { n_vecs, off_vecs };
            vkCmdPushConstants_(cmd_, layout_bw_, VK_SHADER_STAGE_COMPUTE_BIT, 0, 8, pc);
            for (int it = 0; it < iters; ++it) {
                vkCmdDispatch_(cmd_, kWgs, 1, 1);
            }
            vkEndCommandBuffer_(cmd_);
            VkSubmitInfo si { VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0, nullptr, nullptr, 1, &cmd_, 0, nullptr };
            vkQueueSubmit_(queue_, 1, &si, VK_NULL_HANDLE);
        };

        run_bw(kVecs, 0, 3);
        vkQueueWaitIdle_(queue_);

        constexpr int kIters = 10;
        auto t0 = Clock::now();
        run_bw(kVecs, 0, kIters);
        vkQueueWaitIdle_(queue_);
        double dt_gpu = std::chrono::duration<double>(Clock::now() - t0).count();
        std::printf("1) Adreno Vulkan standalone DRAM read (256 MiB): %.2f GB/s (%.2f ms/pass)\n",
                    (double(kBytes) * kIters / 1e9) / dt_gpu, (dt_gpu * 1000.0) / kIters);

        // 2) Dual-Channel Simultaneous CPU + Adreno Vulkan DRAM read
        volatile uint64_t cpu_sink = 0;
        for (int gpu_pct : {50, 40}) {
            const uint32_t gpu_vecs = static_cast<uint32_t>((uint64_t(kVecs) * gpu_pct) / 100);
            const size_t gpu_bytes = size_t(gpu_vecs) * 16;
            const size_t cpu_bytes = kBytes - gpu_bytes;
            const uint8_t * cpu_ptr = static_cast<const uint8_t *>(b_in.mapped) + gpu_bytes;

            pool.begin_active();
            auto t1 = Clock::now();
            for (int it = 0; it < kIters; ++it) {
                run_bw(gpu_vecs, 0, 1);
                const int n_chunks = 64;
                const size_t chunk_sz = (cpu_bytes / n_chunks) & ~size_t(63);
                pool.parallel_steal(n_chunks, 1, [&](int c0, int c1) {
                    uint64_t s = 0;
                    for (int c = c0; c < c1; ++c) {
                        const uint64_t * p = reinterpret_cast<const uint64_t *>(cpu_ptr + size_t(c) * chunk_sz);
                        const size_t cnt = chunk_sz / 8;
                        for (size_t j = 0; j < cnt; j += 8) s += p[j] + p[j + 4];
                    }
                    uint64_t prev = cpu_sink;
                    cpu_sink = prev ^ s;
                });
                vkQueueWaitIdle_(queue_);
            }
            double dt_dual = std::chrono::duration<double>(Clock::now() - t1).count();
            pool.end_active();
            std::printf("2) Dual-Channel CPU(%d%%)+Adreno(%d%%) simultaneous DRAM read: %.2f GB/s (%.2f ms/pass)\n",
                        100 - gpu_pct, gpu_pct, (double(kBytes) * kIters / 1e9) / dt_dual, (dt_dual * 1000.0) / kIters);
        }
        free_buf(b_in);
        free_buf(b_out);

        // 3) Zero-Copy PackedQ4_0 GEMM [M=3072, K=2304] (3.80 MiB): Adreno Vulkan vs CPU NEON
        constexpr uint32_t M = 3072, K = 2304, NB = K / 32;
        const size_t w_bytes = size_t(M / 4) * NB * sizeof(TileQ4_0_4r);
        Buf b_w, b_x, b_y;
        constexpr uint32_t kBenchMaxB = 128;
        if (!alloc_buf(w_bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, true, b_w) ||
            !alloc_buf(size_t(kBenchMaxB) * K * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, true, b_x) ||
            !alloc_buf(size_t(kBenchMaxB) * M * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, true, b_y)) {
            return;
        }
        auto * tiles = static_cast<TileQ4_0_4r *>(b_w.mapped);
        for (size_t i = 0; i < size_t(M / 4) * NB; ++i) {
            for (int r = 0; r < 4; ++r) tiles[i].d[r] = fp32_to_fp16(0.04f * (r + 1));
            for (int j = 0; j < 64; ++j) tiles[i].qs[j] = static_cast<uint8_t>((i * 7 + j * 13) & 0xFF);
        }
        PackedQ4_0 pcpu;
        pcpu.allocate(M, K, 32);
        std::memcpy(pcpu.tiles, tiles, w_bytes);

        auto * x_map = static_cast<float *>(b_x.mapped);
        for (size_t i = 0; i < size_t(kBenchMaxB) * K; ++i) x_map[i] = float(int(i % 19) - 9) * 0.1f;

        bind_bufs(ds_gemm_, {b_w.buf, b_x.buf, b_y.buf});
        std::printf("3) Zero-Copy PackedQ4_0 GEMM [M=3072, K=2304] (3.80 MiB): Adreno Vulkan vs CPU NEON\n");

        for (uint32_t B : {1u, 4u, 8u, 16u, 32u, 64u, 128u}) {
            auto run_gemm = [&](int reps) {
                VkCommandBufferBeginInfo bi { VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, 0, nullptr };
                vkResetCommandBuffer_(cmd_, 0);
                vkBeginCommandBuffer_(cmd_, &bi);
                vkCmdBindPipeline_(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_gemm_);
                vkCmdBindDescriptorSets_(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, layout_gemm_, 0, 1, &ds_gemm_, 0, nullptr);
                uint32_t pc[3] = { M, NB, B };
                vkCmdPushConstants_(cmd_, layout_gemm_, VK_SHADER_STAGE_COMPUTE_BIT, 0, 12, pc);
                const uint32_t gx = ((M / 4) + 63) / 64;
                const uint32_t gy = (B + 3) / 4;
                for (int r = 0; r < reps; ++r) vkCmdDispatch_(cmd_, gx, gy, 1);
                vkEndCommandBuffer_(cmd_);
                VkSubmitInfo si { VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0, nullptr, nullptr, 1, &cmd_, 0, nullptr };
                vkQueueSubmit_(queue_, 1, &si, VK_NULL_HANDLE);
                vkQueueWaitIdle_(queue_);
            };

            run_gemm(3);
            const int reps = B <= 8 ? 30 : 12;
            auto tg0 = Clock::now();
            run_gemm(reps);
            double gpu_ms = std::chrono::duration<double, std::milli>(Clock::now() - tg0).count() / reps;

            std::vector<std::vector<BlockQ8_0>> xq8(B, std::vector<BlockQ8_0>(NB));
            std::vector<std::vector<float>> ycpu(B, std::vector<float>(M));
            std::vector<const BlockQ8_0 *> xp(B);
            std::vector<float *> yp(B);
            for (uint32_t b = 0; b < B; ++b) {
                quantize_q8_0(x_map + size_t(b) * K, xq8[b].data(), K);
                xp[b] = xq8[b].data();
                yp[b] = ycpu[b].data();
            }
            pool.begin_active();
            auto tc0 = Clock::now();
            for (int r = 0; r < reps; ++r) {
                pool.parallel_steal(M, 128, [&](int r0, int r1) {
                    matvec_packed_q4_0_batch(pcpu, r0, r1, xp.data(), int(B), yp.data());
                });
            }
            double cpu_ms = std::chrono::duration<double, std::milli>(Clock::now() - tc0).count() / reps;
            pool.end_active();

            const auto * y_gpu = static_cast<const float *>(b_y.mapped);
            float max_err = 0.0f;
            for (uint32_t r = 0; r < 8; ++r) max_err = std::max(max_err, std::fabs(y_gpu[r] - ycpu[0][r]));

            const double gflops = (2.0 * M * K * B) / 1e9;
            std::printf("   B=%3u | Adreno: %6.3f ms (%5.1f GF/s) | CPU NEON: %6.3f ms (%5.1f GF/s) | GPU/CPU=%.2fx | err=%.3f\n",
                        B, gpu_ms, gflops / (gpu_ms * 1e-3), cpu_ms, gflops / (cpu_ms * 1e-3), cpu_ms / gpu_ms, max_err);
        }

        free_buf(b_w);
        free_buf(b_x);
        free_buf(b_y);
        std::fflush(stdout);
    }

private:
    struct StreamSlot {
        VkCommandBuffer cmd = VK_NULL_HANDLE;
        VkDescriptorSet ds = VK_NULL_HANDLE;
        VkFence fence = VK_NULL_HANDLE;
        Buf w_buf;
        Buf x_buf;
        Buf y_buf;
        VkBuffer bound_w = VK_NULL_HANDLE;
        VkBuffer bound_x = VK_NULL_HANDLE;
        VkBuffer bound_y = VK_NULL_HANDLE;
        const void * cached_w_ptr = nullptr;
        size_t cached_w_bytes = 0;
        bool in_flight = false;
        bool cached_w_row_major = false;
    };

    StreamSlot slots_[kStreamSlots] {};
    int next_slot_ = 0;
    int last_legacy_slot_ = -1;

    void * lib_ = nullptr;
    bool ready_ = false;
    bool stream_pool_ready_ = false;
    bool host_ptr_import_ok_ = false;
    bool use_ahb_pool_ = false;
    MemPath mem_path_ = MemPath::None;
    size_t pool_budget_bytes_ = 256ULL * 1024 * 1024;
    size_t pool_allocated_bytes_ = 0;
    size_t min_host_ptr_align_ = 4096;
    uint32_t subgroup_size_ = 64;
    std::string dev_name_;
    uint32_t api_ver_ = 0;
    uint32_t driver_ver_ = 0;
    uint32_t qfam_ = 0;
    uint32_t max_storage_range_ = 0;
    uint32_t max_group_count_x_ = 0;
    VkInstance inst_ = VK_NULL_HANDLE;
    VkPhysicalDevice phys_ = VK_NULL_HANDLE;
    VkPhysicalDeviceMemoryProperties mem_props_ {};
    VkDevice dev_ = VK_NULL_HANDLE;
    VkQueue queue_ = VK_NULL_HANDLE;
    VkCommandPool cmd_pool_ = VK_NULL_HANDLE;
    VkCommandBuffer cmd_ = VK_NULL_HANDLE;

    VkDescriptorPool dpool_ = VK_NULL_HANDLE;
    VkDescriptorSetLayout dsl_bw_ = VK_NULL_HANDLE, dsl_gemm_ = VK_NULL_HANDLE;
    VkPipelineLayout layout_bw_ = VK_NULL_HANDLE, layout_gemm_ = VK_NULL_HANDLE;
    VkPipeline pipe_bw_ = VK_NULL_HANDLE, pipe_gemm_ = VK_NULL_HANDLE;
    VkDescriptorSet ds_bw_ = VK_NULL_HANDLE, ds_gemm_ = VK_NULL_HANDLE;

    PFN_vkGetInstanceProcAddr vkGetInstanceProcAddr_ = nullptr;
    PFN_vkDestroyInstance vkDestroyInstance_ = nullptr;
    PFN_vkEnumeratePhysicalDevices vkEnumeratePhysicalDevices_ = nullptr;
    PFN_vkGetPhysicalDeviceProperties vkGetPhysicalDeviceProperties_ = nullptr;
    PFN_vkGetPhysicalDeviceProperties2 vkGetPhysicalDeviceProperties2_ = nullptr;
    PFN_vkGetPhysicalDeviceMemoryProperties vkGetPhysicalDeviceMemoryProperties_ = nullptr;
    PFN_vkGetPhysicalDeviceQueueFamilyProperties vkGetPhysicalDeviceQueueFamilyProperties_ = nullptr;
    PFN_vkEnumerateDeviceExtensionProperties vkEnumerateDeviceExtensionProperties_ = nullptr;
    PFN_vkCreateDevice vkCreateDevice_ = nullptr;
    PFN_vkGetDeviceProcAddr vkGetDeviceProcAddr_ = nullptr;
    PFN_vkDestroyDevice vkDestroyDevice_ = nullptr;
    PFN_vkGetDeviceQueue vkGetDeviceQueue_ = nullptr;
    PFN_vkCreateCommandPool vkCreateCommandPool_ = nullptr;
    PFN_vkDestroyCommandPool vkDestroyCommandPool_ = nullptr;
    PFN_vkAllocateCommandBuffers vkAllocateCommandBuffers_ = nullptr;
    PFN_vkBeginCommandBuffer vkBeginCommandBuffer_ = nullptr;
    PFN_vkEndCommandBuffer vkEndCommandBuffer_ = nullptr;
    PFN_vkResetCommandBuffer vkResetCommandBuffer_ = nullptr;
    PFN_vkQueueSubmit vkQueueSubmit_ = nullptr;
    PFN_vkQueueWaitIdle vkQueueWaitIdle_ = nullptr;
    PFN_vkCreateFence vkCreateFence_ = nullptr;
    PFN_vkDestroyFence vkDestroyFence_ = nullptr;
    PFN_vkWaitForFences vkWaitForFences_ = nullptr;
    PFN_vkResetFences vkResetFences_ = nullptr;
    PFN_vkCreateBuffer vkCreateBuffer_ = nullptr;
    PFN_vkDestroyBuffer vkDestroyBuffer_ = nullptr;
    PFN_vkGetBufferMemoryRequirements vkGetBufferMemoryRequirements_ = nullptr;
    PFN_vkAllocateMemory vkAllocateMemory_ = nullptr;
    PFN_vkFreeMemory vkFreeMemory_ = nullptr;
    PFN_vkBindBufferMemory vkBindBufferMemory_ = nullptr;
    PFN_vkMapMemory vkMapMemory_ = nullptr;
    PFN_vkUnmapMemory vkUnmapMemory_ = nullptr;
    PFN_vkFlushMappedMemoryRanges vkFlushMappedMemoryRanges_ = nullptr;
    PFN_vkInvalidateMappedMemoryRanges vkInvalidateMappedMemoryRanges_ = nullptr;
    PFN_vkCreateShaderModule vkCreateShaderModule_ = nullptr;
    PFN_vkDestroyShaderModule vkDestroyShaderModule_ = nullptr;
    PFN_vkCreateDescriptorSetLayout vkCreateDescriptorSetLayout_ = nullptr;
    PFN_vkDestroyDescriptorSetLayout vkDestroyDescriptorSetLayout_ = nullptr;
    PFN_vkCreatePipelineLayout vkCreatePipelineLayout_ = nullptr;
    PFN_vkDestroyPipelineLayout vkDestroyPipelineLayout_ = nullptr;
    PFN_vkCreateComputePipelines vkCreateComputePipelines_ = nullptr;
    PFN_vkDestroyPipeline vkDestroyPipeline_ = nullptr;
    PFN_vkCreateDescriptorPool vkCreateDescriptorPool_ = nullptr;
    PFN_vkDestroyDescriptorPool vkDestroyDescriptorPool_ = nullptr;
    PFN_vkAllocateDescriptorSets vkAllocateDescriptorSets_ = nullptr;
    PFN_vkUpdateDescriptorSets vkUpdateDescriptorSets_ = nullptr;
    PFN_vkCmdBindPipeline vkCmdBindPipeline_ = nullptr;
    PFN_vkCmdBindDescriptorSets vkCmdBindDescriptorSets_ = nullptr;
    PFN_vkCmdPushConstants vkCmdPushConstants_ = nullptr;
    PFN_vkCmdDispatch vkCmdDispatch_ = nullptr;
    PFN_vkCmdPipelineBarrier vkCmdPipelineBarrier_ = nullptr;
    PFN_vkGetMemoryHostPointerPropertiesEXT vkGetMemoryHostPointerPropertiesEXT_ = nullptr;

#if QC_HAS_ANDROID_AHB
    using PFN_AHB_allocate = int (*)(const AHardwareBuffer_Desc *, AHardwareBuffer **);
    using PFN_AHB_release  = void (*)(AHardwareBuffer *);
    using PFN_AHB_lock     = int (*)(AHardwareBuffer *, uint64_t, int32_t, const ARect *, void **);
    using PFN_AHB_unlock   = int (*)(AHardwareBuffer *, int32_t *);
    void * lib_android_ = nullptr;
    bool ahb_syms_ready_ = false;
    PFN_AHB_allocate ahb_allocate_ = nullptr;
    PFN_AHB_release ahb_release_ = nullptr;
    PFN_AHB_lock ahb_lock_ = nullptr;
    PFN_AHB_unlock ahb_unlock_ = nullptr;
    PFN_vkGetAndroidHardwareBufferPropertiesANDROID vkGetAndroidHardwareBufferPropertiesANDROID_ = nullptr;

    void load_android_ahb_syms() {
        lib_android_ = ::dlopen("libandroid.so", RTLD_NOW | RTLD_LOCAL);
        void * handle = lib_android_ ? lib_android_ : RTLD_DEFAULT;
        ahb_allocate_ = reinterpret_cast<PFN_AHB_allocate>(::dlsym(handle, "AHardwareBuffer_allocate"));
        ahb_release_  = reinterpret_cast<PFN_AHB_release>(::dlsym(handle, "AHardwareBuffer_release"));
        ahb_lock_     = reinterpret_cast<PFN_AHB_lock>(::dlsym(handle, "AHardwareBuffer_lock"));
        ahb_unlock_   = reinterpret_cast<PFN_AHB_unlock>(::dlsym(handle, "AHardwareBuffer_unlock"));
        ahb_syms_ready_ = (ahb_allocate_ && ahb_release_ && ahb_lock_ && ahb_unlock_);
    }

    bool alloc_ahb_buf(size_t sz, Buf & out, VkDeviceSize budget) {
        if (!ahb_syms_ready_ || !vkGetAndroidHardwareBufferPropertiesANDROID_ || sz == 0 || sz > budget) return false;
        if (sz > UINT32_MAX) return false;

        AHardwareBuffer_Desc desc {};
        desc.width  = static_cast<uint32_t>(sz);
        desc.height = 1;
        desc.layers = 1;
        desc.format = AHARDWAREBUFFER_FORMAT_BLOB;
        desc.usage  = AHARDWAREBUFFER_USAGE_CPU_WRITE_OFTEN |
                      AHARDWAREBUFFER_USAGE_CPU_READ_OFTEN |
                      AHARDWAREBUFFER_USAGE_GPU_DATA_BUFFER;
        AHardwareBuffer * ahb = nullptr;
        if (ahb_allocate_(&desc, &ahb) != 0 || !ahb) return false;

        VkExternalMemoryBufferCreateInfo embci {};
        embci.sType = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO;
        embci.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_ANDROID_HARDWARE_BUFFER_BIT_ANDROID;

        VkBufferCreateInfo bci {};
        bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        bci.pNext = &embci;
        bci.size = sz;
        bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
        bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        if (vkCreateBuffer_(dev_, &bci, nullptr, &out.buf) != VK_SUCCESS) {
            ahb_release_(ahb);
            out = {};
            return false;
        }

        VkAndroidHardwareBufferPropertiesANDROID ahb_props {};
        ahb_props.sType = VK_STRUCTURE_TYPE_ANDROID_HARDWARE_BUFFER_PROPERTIES_ANDROID;
        if (vkGetAndroidHardwareBufferPropertiesANDROID_(dev_, ahb, &ahb_props) != VK_SUCCESS ||
            ahb_props.memoryTypeBits == 0) {
            vkDestroyBuffer_(dev_, out.buf, nullptr);
            ahb_release_(ahb);
            out = {};
            return false;
        }
        VkMemoryRequirements mr {};
        vkGetBufferMemoryRequirements_(dev_, out.buf, &mr);
        if (mr.size > ahb_props.allocationSize || ahb_props.allocationSize > budget) {
            vkDestroyBuffer_(dev_, out.buf, nullptr);
            ahb_release_(ahb);
            out = {};
            return false;
        }

        const uint32_t valid_bits = mr.memoryTypeBits & ahb_props.memoryTypeBits;
        uint32_t mt = find_mem_type(valid_bits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        if (mt == UINT32_MAX) mt = find_mem_type(valid_bits, 0);
        if (mt == UINT32_MAX) {
            vkDestroyBuffer_(dev_, out.buf, nullptr);
            ahb_release_(ahb);
            out = {};
            return false;
        }

        VkMemoryDedicatedAllocateInfo dai {};
        dai.sType = VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO;
        dai.buffer = out.buf;

        VkImportAndroidHardwareBufferInfoANDROID iai {};
        iai.sType = VK_STRUCTURE_TYPE_IMPORT_ANDROID_HARDWARE_BUFFER_INFO_ANDROID;
        iai.pNext = &dai;
        iai.buffer = ahb;

        VkMemoryAllocateInfo mai {};
        mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        mai.pNext = &iai;
        mai.allocationSize = ahb_props.allocationSize;
        mai.memoryTypeIndex = mt;

        if (vkAllocateMemory_(dev_, &mai, nullptr, &out.mem) != VK_SUCCESS) {
            vkDestroyBuffer_(dev_, out.buf, nullptr);
            ahb_release_(ahb);
            out = {};
            return false;
        }
        if (vkBindBufferMemory_(dev_, out.buf, out.mem, 0) != VK_SUCCESS) {
            vkDestroyBuffer_(dev_, out.buf, nullptr);
            vkFreeMemory_(dev_, out.mem, nullptr);
            ahb_release_(ahb);
            out = {};
            return false;
        }

        out.mapped = nullptr;
        out.size = sz;
        out.allocation_size = ahb_props.allocationSize;
        out.non_coherent = false;
        out.is_ahb = true;
        out.is_host_import = false;
        out.ahb = ahb;
        return true;
    }

    void transfer_ahb_ownership(const StreamSlot & slot, VkBuffer w_buf, bool acquire) {
        VkBufferMemoryBarrier barriers[3];
        uint32_t count = 0;
        auto add = [&](const Buf & buf, VkAccessFlags access) {
            if (!buf.is_ahb) return;
            barriers[count++] = { VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER, nullptr,
                                  acquire ? 0u : access, acquire ? access : 0u,
                                  acquire ? VK_QUEUE_FAMILY_FOREIGN_EXT : qfam_,
                                  acquire ? qfam_ : VK_QUEUE_FAMILY_FOREIGN_EXT,
                                  buf.buf, 0, VK_WHOLE_SIZE };
        };
        if (slot.w_buf.buf == w_buf) add(slot.w_buf, VK_ACCESS_SHADER_READ_BIT);
        add(slot.x_buf, VK_ACCESS_SHADER_READ_BIT);
        add(slot.y_buf, VK_ACCESS_SHADER_WRITE_BIT);
        if (count > 0) {
            vkCmdPipelineBarrier_(slot.cmd,
                                  acquire ? VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT : VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                  acquire ? VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT : VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
                                  0, 0, nullptr, count, barriers, 0, nullptr);
        }
    }
#endif

    bool fail_to_cpu(const char * reason) {
        std::printf("AdrenoVk: %s -> %s\n", reason, mem_path_name(MemPath::CpuFallback));
        shutdown();
        mem_path_ = MemPath::CpuFallback;
        return false;
    }

    // Path 1A verification: test vkGetMemoryHostPointerPropertiesEXT on a REAL PROT_READ file mmap page.
    bool probe_host_ptr_file_mmap() {
#if defined(__linux__) || defined(__ANDROID__)
        int fd = ::open("/proc/self/exe", O_RDONLY);
        if (fd < 0) {
            std::printf("AdrenoVk: Path 1A probe skipped (cannot open /proc/self/exe).\n");
            return false;
        }
        const size_t ps = static_cast<size_t>(::sysconf(_SC_PAGESIZE));
        void * p = ::mmap(nullptr, ps, PROT_READ, MAP_PRIVATE, fd, 0);
        ::close(fd);
        if (p == MAP_FAILED) {
            std::printf("AdrenoVk: Path 1A probe skipped (PROT_READ mmap failed).\n");
            return false;
        }

        VkMemoryHostPointerPropertiesEXT hp {};
        hp.sType = VK_STRUCTURE_TYPE_MEMORY_HOST_POINTER_PROPERTIES_EXT;
        VkResult r = vkGetMemoryHostPointerPropertiesEXT_(
            dev_, VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT, p, &hp);
        ::munmap(p, ps);

        if (r == VK_SUCCESS && hp.memoryTypeBits != 0) {
            std::printf("AdrenoVk: Path 1A (VK_EXT_external_memory_host) VERIFIED on PROT_READ file mmap (memTypeBits=0x%x, align=%zu).\n",
                        hp.memoryTypeBits, min_host_ptr_align_);
            return true;
        }
        std::printf("AdrenoVk: Path 1A (VK_EXT_external_memory_host) rejected PROT_READ file mmap (VkResult=%d, memTypeBits=0x%x); skipping.\n",
                    int(r), hp.memoryTypeBits);
        return false;
#else
        return false;
#endif
    }

    bool wait_slot(StreamSlot & slot) {
        if (!slot.in_flight) return true;
        if (vkWaitForFences_(dev_, 1, &slot.fence, VK_TRUE, UINT64_MAX) != VK_SUCCESS) {
            stream_pool_ready_ = false;
            return false;
        }
        slot.in_flight = false;
        return true;
    }

    int stream_submit(const void * data, VkDeviceSize bytes, uint32_t M, uint32_t K, const float * const * xs,
                      int B, const TensorInfo * row_major) {
        const VkDeviceSize expected = VkDeviceSize(M) * (K / 32) * sizeof(BlockQ4_0);
        if (!stream_ready() || !data || B <= 0 || B > kMaxBatch ||
            M == 0 || (M & 3u) != 0 || K == 0 || (K & 31u) != 0 || bytes < expected ||
            bytes > pool_budget_bytes_ || bytes > max_storage_range_ ||
            ((M / 4u) + 63u) / 64u > max_group_count_x_) return -1;
        StreamSlot & slot = slots_[next_slot_];
        const VkDeviceSize x_need = VkDeviceSize(B) * K * sizeof(float);
        const VkDeviceSize y_need = VkDeviceSize(B) * M * sizeof(float);
        const VkDeviceSize other_slots = pool_allocated_bytes_ - slot.w_buf.allocation_size -
                                         slot.x_buf.allocation_size - slot.y_buf.allocation_size;
        if (other_slots + pool_size_for(slot.w_buf, bytes) + pool_size_for(slot.x_buf, x_need) +
            pool_size_for(slot.y_buf, y_need) > pool_budget_bytes_) return -1;
        const int s = acquire_slot();
        if (s < 0) return -1;
        if (!ensure_slot_w(slot, bytes) || !ensure_slot_xy(slot, x_need, y_need)) return -1;

        // A model's weights are immutable and may already be in this slot.
        if (slot.cached_w_ptr != data || slot.cached_w_bytes != bytes ||
            slot.cached_w_row_major != (row_major != nullptr)) {
            slot.cached_w_ptr = nullptr;
            if (!upload_weights(slot.w_buf, data, static_cast<size_t>(bytes), row_major)) return -1;
            slot.cached_w_ptr = data;
            slot.cached_w_bytes = static_cast<size_t>(bytes);
            slot.cached_w_row_major = row_major != nullptr;
        }
        if (!upload_x(slot.x_buf, xs, B, K)) return -1;

        return submit_slot(slot, slot.w_buf.buf, M, K, B) ? s : -1;
    }

    int acquire_slot() {
        const int s = next_slot_;
        if (!wait_slot(slots_[s])) return -1;
        next_slot_ = (next_slot_ + 1) % kStreamSlots;
        return s;
    }

    static VkDeviceSize aligned_pool_size(VkDeviceSize bytes) { return (bytes + 4095) & ~VkDeviceSize(4095); }
    static VkDeviceSize pool_size_for(const Buf & buf, VkDeviceSize bytes) {
        return buf.size >= bytes ? buf.allocation_size : aligned_pool_size(bytes);
    }

    bool alloc_pool_buf(VkDeviceSize new_sz, Buf & target) {
        if (target.size >= new_sz && target.buf != VK_NULL_HANDLE) return true;
        const VkDeviceSize aligned_sz = aligned_pool_size(new_sz);
        const VkDeviceSize budget = pool_budget_bytes_ - (pool_allocated_bytes_ - target.allocation_size);
        if (aligned_sz > budget || aligned_sz > max_storage_range_) {
            return false;
        }

        if (target.buf != VK_NULL_HANDLE) {
            pool_allocated_bytes_ -= static_cast<size_t>(target.allocation_size);
            free_buf(target);
        }

        Buf fresh;
        bool ok = false;
#if QC_HAS_ANDROID_AHB
        if (use_ahb_pool_) {
            ok = alloc_ahb_buf(static_cast<size_t>(aligned_sz), fresh, budget);
        }
#endif
        if (!ok) {
            ok = alloc_buf(static_cast<size_t>(aligned_sz), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, true, fresh,
                           /*prefer_cached=*/false, budget);
        }
        if (!ok) return false;

        target = fresh;
        pool_allocated_bytes_ += static_cast<size_t>(fresh.allocation_size);
        return true;
    }

    bool ensure_slot_w(StreamSlot & slot, VkDeviceSize w_need) {
        if (slot.w_buf.size >= w_need && slot.w_buf.buf != VK_NULL_HANDLE) return true;
        slot.cached_w_ptr = nullptr;
        slot.bound_w = VK_NULL_HANDLE;
        slot.cached_w_bytes = 0;
        return alloc_pool_buf(w_need, slot.w_buf);
    }

    bool ensure_slot_xy(StreamSlot & slot, VkDeviceSize x_need, VkDeviceSize y_need) {
        if (slot.x_buf.size < x_need) slot.bound_x = VK_NULL_HANDLE;
        if (slot.y_buf.size < y_need) slot.bound_y = VK_NULL_HANDLE;
        return alloc_pool_buf(x_need, slot.x_buf) && alloc_pool_buf(y_need, slot.y_buf);
    }

    bool upload_weights(Buf & dst, const void * src, size_t bytes, const TensorInfo * row_major) {
        auto write = [&](void * p) {
            if (row_major) {
                PackedQ4_0 tiles;
                tiles.attach_external(p, static_cast<int>(row_major->ne[1]), static_cast<int>(row_major->ne[0]));
                for (int r = 0; r < tiles.n_rows; r += 4) tiles.pack_row_group(*row_major, r);
            } else {
                std::memcpy(p, src, bytes);
            }
        };
#if QC_HAS_ANDROID_AHB
        if (dst.is_ahb && dst.ahb) {
            void * p = nullptr;
            if (ahb_lock_(dst.ahb, AHARDWAREBUFFER_USAGE_CPU_WRITE_OFTEN, -1, nullptr, &p) != 0 || !p) {
                return false;
            }
            write(p);
            if (ahb_unlock_(dst.ahb, nullptr) == 0) return true;
            stream_pool_ready_ = false;
            return false;
        }
#endif
        if (!dst.mapped) return false;
        write(dst.mapped);
        return flush_uma(dst);
    }

    bool upload_x(Buf & dst, const float * const * xs, int B, uint32_t K) {
#if QC_HAS_ANDROID_AHB
        if (dst.is_ahb && dst.ahb) {
            void * p = nullptr;
            if (ahb_lock_(dst.ahb, AHARDWAREBUFFER_USAGE_CPU_WRITE_OFTEN, -1, nullptr, &p) != 0 || !p) {
                return false;
            }
            auto * xm = static_cast<float *>(p);
            for (int b = 0; b < B; ++b) std::memcpy(xm + size_t(b) * K, xs[b], size_t(K) * sizeof(float));
            if (ahb_unlock_(dst.ahb, nullptr) == 0) return true;
            stream_pool_ready_ = false;
            return false;
        }
#endif
        if (!dst.mapped) return false;
        auto * xm = static_cast<float *>(dst.mapped);
        for (int b = 0; b < B; ++b) std::memcpy(xm + size_t(b) * K, xs[b], size_t(K) * sizeof(float));
        return flush_uma(dst);
    }

    bool download_y(Buf & src, float * const * ys, int B, uint32_t M) {
#if QC_HAS_ANDROID_AHB
        if (src.is_ahb && src.ahb) {
            void * p = nullptr;
            if (ahb_lock_(src.ahb, AHARDWAREBUFFER_USAGE_CPU_READ_OFTEN, -1, nullptr, &p) != 0 || !p) return false;
            const auto * ym = static_cast<const float *>(p);
            for (int b = 0; b < B; ++b) std::memcpy(ys[b], ym + size_t(b) * M, size_t(M) * sizeof(float));
            return ahb_unlock_(src.ahb, nullptr) == 0;
        }
#endif
        if (!src.mapped || !invalidate_uma(src)) return false;
        const auto * ym = static_cast<const float *>(src.mapped);
        for (int b = 0; b < B; ++b) std::memcpy(ys[b], ym + size_t(b) * M, size_t(M) * sizeof(float));
        return true;
    }

    bool submit_slot(StreamSlot & slot, VkBuffer w_buf, uint32_t M, uint32_t K, int B) {
        if (slot.bound_w != w_buf || slot.bound_x != slot.x_buf.buf || slot.bound_y != slot.y_buf.buf) {
            bind_bufs(slot.ds, {w_buf, slot.x_buf.buf, slot.y_buf.buf});
            slot.bound_w = w_buf;
            slot.bound_x = slot.x_buf.buf;
            slot.bound_y = slot.y_buf.buf;
        }
        VkCommandBufferBeginInfo bi { VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr,
                                      VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr };
        if (vkResetCommandBuffer_(slot.cmd, 0) != VK_SUCCESS ||
            vkBeginCommandBuffer_(slot.cmd, &bi) != VK_SUCCESS) return false;
#if QC_HAS_ANDROID_AHB
        transfer_ahb_ownership(slot, w_buf, /*acquire=*/true);
#endif
        vkCmdBindPipeline_(slot.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_gemm_);
        vkCmdBindDescriptorSets_(slot.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, layout_gemm_, 0, 1, &slot.ds, 0, nullptr);
        uint32_t pc[3] = { M, K / 32u, static_cast<uint32_t>(B) };
        vkCmdPushConstants_(slot.cmd, layout_gemm_, VK_SHADER_STAGE_COMPUTE_BIT, 0, 12, pc);
        vkCmdDispatch_(slot.cmd, ((M / 4u) + 63u) / 64u, (static_cast<uint32_t>(B) + 3u) / 4u, 1u);
        // Ensure Adreno 830's 12 MB shared L2 flushes YBuf writes to DRAM before host readback.
        VkMemoryBarrier mb {};
        mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
        vkCmdPipelineBarrier_(slot.cmd,
                              VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                              VK_PIPELINE_STAGE_HOST_BIT,
                              0, 1, &mb, 0, nullptr, 0, nullptr);
#if QC_HAS_ANDROID_AHB
        transfer_ahb_ownership(slot, w_buf, /*acquire=*/false);
#endif
        if (vkEndCommandBuffer_(slot.cmd) != VK_SUCCESS ||
            vkResetFences_(dev_, 1, &slot.fence) != VK_SUCCESS) return false;
        VkSubmitInfo si { VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0, nullptr, nullptr, 1, &slot.cmd, 0, nullptr };
        const VkResult result = vkQueueSubmit_(queue_, 1, &si, slot.fence);
        if (result == VK_ERROR_DEVICE_LOST) stream_pool_ready_ = false;
        slot.in_flight = result == VK_SUCCESS;
        return slot.in_flight;
    }

    void release_stream_pool_bufs() {
        for (int i = 0; i < kStreamSlots; ++i) {
            if (slots_[i].in_flight && slots_[i].fence && vkWaitForFences_) {
                vkWaitForFences_(dev_, 1, &slots_[i].fence, VK_TRUE, UINT64_MAX);
                slots_[i].in_flight = false;
            }
            free_buf(slots_[i].w_buf);
            free_buf(slots_[i].x_buf);
            free_buf(slots_[i].y_buf);
            slots_[i].bound_w = VK_NULL_HANDLE;
            slots_[i].bound_x = VK_NULL_HANDLE;
            slots_[i].bound_y = VK_NULL_HANDLE;
            slots_[i].cached_w_ptr = nullptr;
            slots_[i].cached_w_bytes = 0;
        }
        pool_allocated_bytes_ = 0;
    }

    bool has_unified_mem() const {
        const VkMemoryPropertyFlags want = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        for (uint32_t i = 0; i < mem_props_.memoryTypeCount; ++i) {
            if ((mem_props_.memoryTypes[i].propertyFlags & want) == want) return true;
        }
        return false;
    }

    uint32_t find_mem_type(uint32_t bits, VkMemoryPropertyFlags req) const {
        for (uint32_t i = 0; i < mem_props_.memoryTypeCount; ++i) {
            if ((bits & (1u << i)) && (mem_props_.memoryTypes[i].propertyFlags & req) == req) return i;
        }
        return UINT32_MAX;
    }

    bool alloc_buf(size_t sz, VkBufferUsageFlags usage, bool host_vis, Buf & out, bool prefer_cached = false,
                   VkDeviceSize budget = VK_WHOLE_SIZE) {
        VkBufferCreateInfo bci { VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, nullptr, 0, sz, usage, VK_SHARING_MODE_EXCLUSIVE, 0, nullptr };
        if (vkCreateBuffer_(dev_, &bci, nullptr, &out.buf) != VK_SUCCESS) return false;
        VkMemoryRequirements mr {};
        vkGetBufferMemoryRequirements_(dev_, out.buf, &mr);
        if (mr.size > budget) {
            vkDestroyBuffer_(dev_, out.buf, nullptr);
            out = {};
            return false;
        }
        uint32_t mt = UINT32_MAX;
        if (host_vis) {
            if (prefer_cached) {
                mt = find_mem_type(mr.memoryTypeBits,
                    VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                    VK_MEMORY_PROPERTY_HOST_CACHED_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
                if (mt == UINT32_MAX) {
                    mt = find_mem_type(mr.memoryTypeBits,
                        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                        VK_MEMORY_PROPERTY_HOST_CACHED_BIT);
                }
            }
            if (mt == UINT32_MAX) {
                mt = find_mem_type(mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
            }
            if (mt == UINT32_MAX) {
                mt = find_mem_type(mr.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
            }
        } else {
            mt = find_mem_type(mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        }
        if (mt == UINT32_MAX) {
            vkDestroyBuffer_(dev_, out.buf, nullptr);
            out = {};
            return false;
        }
        VkMemoryAllocateInfo mai { VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, mr.size, mt };
        if (vkAllocateMemory_(dev_, &mai, nullptr, &out.mem) != VK_SUCCESS) {
            vkDestroyBuffer_(dev_, out.buf, nullptr);
            out = {};
            return false;
        }
        if (vkBindBufferMemory_(dev_, out.buf, out.mem, 0) != VK_SUCCESS) {
            vkDestroyBuffer_(dev_, out.buf, nullptr);
            vkFreeMemory_(dev_, out.mem, nullptr);
            out = {};
            return false;
        }
        if (host_vis) {
            if (vkMapMemory_(dev_, out.mem, 0, VK_WHOLE_SIZE, 0, &out.mapped) != VK_SUCCESS) {
                vkDestroyBuffer_(dev_, out.buf, nullptr);
                vkFreeMemory_(dev_, out.mem, nullptr);
                out = {};
                return false;
            }
        }
        out.size = sz;
        out.allocation_size = mr.size;
        out.non_coherent = ((mem_props_.memoryTypes[mt].propertyFlags & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) == 0);
        out.is_ahb = false;
        out.is_host_import = false;
        return true;
    }

    void free_buf(Buf & b) {
        if (b.mapped && !b.is_host_import && !b.is_ahb) vkUnmapMemory_(dev_, b.mem);
        if (b.buf) vkDestroyBuffer_(dev_, b.buf, nullptr);
        if (b.mem) vkFreeMemory_(dev_, b.mem, nullptr);
#if QC_HAS_ANDROID_AHB
        if (b.ahb && ahb_release_) ahb_release_(b.ahb);
#endif
        b = {};
    }

    void bind_bufs(VkDescriptorSet ds, std::initializer_list<VkBuffer> bufs) {
        VkDescriptorBufferInfo infos[3];
        VkWriteDescriptorSet writes[3];
        uint32_t i = 0;
        for (VkBuffer buf : bufs) {
            infos[i] = { buf, 0, VK_WHOLE_SIZE };
            writes[i] = { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds, i, 0, 1,
                          VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &infos[i], nullptr };
            ++i;
        }
        vkUpdateDescriptorSets_(dev_, i, writes, 0, nullptr);
    }

    bool make_pipe(const uint32_t * spv, size_t spv_bytes, uint32_t n_bufs, uint32_t pc_bytes,
                   VkDescriptorSetLayout & dsl, VkPipelineLayout & pl, VkPipeline & pipe, VkDescriptorSet & ds) {
        std::vector<VkDescriptorSetLayoutBinding> b(n_bufs);
        for (uint32_t i = 0; i < n_bufs; ++i) {
            b[i] = { i, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr };
        }
        VkDescriptorSetLayoutCreateInfo dslci { VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr, 0, n_bufs, b.data() };
        if (vkCreateDescriptorSetLayout_(dev_, &dslci, nullptr, &dsl) != VK_SUCCESS) return false;

        VkPushConstantRange pcr { VK_SHADER_STAGE_COMPUTE_BIT, 0, pc_bytes };
        VkPipelineLayoutCreateInfo plci { VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 1, &dsl, 1, &pcr };
        if (vkCreatePipelineLayout_(dev_, &plci, nullptr, &pl) != VK_SUCCESS) return false;

        VkShaderModuleCreateInfo smci { VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0, spv_bytes, spv };
        VkShaderModule sm = VK_NULL_HANDLE;
        if (vkCreateShaderModule_(dev_, &smci, nullptr, &sm) != VK_SUCCESS) return false;

        VkPipelineShaderStageCreateInfo st { VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0,
                                             VK_SHADER_STAGE_COMPUTE_BIT, sm, "main", nullptr };
        VkComputePipelineCreateInfo cpci { VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO, nullptr, 0, st, pl, VK_NULL_HANDLE, 0 };
        VkResult r = vkCreateComputePipelines_(dev_, VK_NULL_HANDLE, 1, &cpci, nullptr, &pipe);
        vkDestroyShaderModule_(dev_, sm, nullptr);
        if (r != VK_SUCCESS) return false;

        VkDescriptorSetAllocateInfo dsai { VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, dpool_, 1, &dsl };
        return vkAllocateDescriptorSets_(dev_, &dsai, &ds) == VK_SUCCESS;
    }

    bool create_pipelines() {
        // Enough descriptors for bw (2) + legacy gemm (3) + kStreamSlots gemm (3*2 = 6)
        VkDescriptorPoolSize ps { VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 32 };
        VkDescriptorPoolCreateInfo dpci { VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, nullptr, 0, 8, 1, &ps };
        if (vkCreateDescriptorPool_(dev_, &dpci, nullptr, &dpool_) != VK_SUCCESS) return false;
        return make_pipe(kSpvBwStream, sizeof(kSpvBwStream), 2, 8, dsl_bw_, layout_bw_, pipe_bw_, ds_bw_) &&
               make_pipe(kSpvGemmPackedQ4, sizeof(kSpvGemmPackedQ4), 3, 12, dsl_gemm_, layout_gemm_, pipe_gemm_, ds_gemm_);
    }

    void shutdown() {
        if (dev_) {
            release_stream_pool_bufs();
            for (int i = 0; i < kStreamSlots; ++i) {
                if (slots_[i].fence && vkDestroyFence_) vkDestroyFence_(dev_, slots_[i].fence, nullptr);
                slots_[i] = {};
            }
            if (pipe_bw_) vkDestroyPipeline_(dev_, pipe_bw_, nullptr);
            if (pipe_gemm_) vkDestroyPipeline_(dev_, pipe_gemm_, nullptr);
            if (layout_bw_) vkDestroyPipelineLayout_(dev_, layout_bw_, nullptr);
            if (layout_gemm_) vkDestroyPipelineLayout_(dev_, layout_gemm_, nullptr);
            if (dsl_bw_) vkDestroyDescriptorSetLayout_(dev_, dsl_bw_, nullptr);
            if (dsl_gemm_) vkDestroyDescriptorSetLayout_(dev_, dsl_gemm_, nullptr);
            if (dpool_) vkDestroyDescriptorPool_(dev_, dpool_, nullptr);
            if (cmd_pool_) vkDestroyCommandPool_(dev_, cmd_pool_, nullptr);
            vkDestroyDevice_(dev_, nullptr);
        }
        if (inst_) vkDestroyInstance_(inst_, nullptr);
        dev_ = VK_NULL_HANDLE;
        inst_ = VK_NULL_HANDLE;
        dpool_ = VK_NULL_HANDLE;
        cmd_pool_ = VK_NULL_HANDLE;
        pipe_bw_ = VK_NULL_HANDLE;
        pipe_gemm_ = VK_NULL_HANDLE;
        layout_bw_ = VK_NULL_HANDLE;
        layout_gemm_ = VK_NULL_HANDLE;
        dsl_bw_ = VK_NULL_HANDLE;
        dsl_gemm_ = VK_NULL_HANDLE;
        ready_ = false;
        stream_pool_ready_ = false;
        host_ptr_import_ok_ = false;
        use_ahb_pool_ = false;
        last_legacy_slot_ = -1;
#if QC_HAS_ANDROID_AHB
        if (lib_android_) { ::dlclose(lib_android_); lib_android_ = nullptr; }
        ahb_syms_ready_ = false;
#endif
        if (lib_) { ::dlclose(lib_); lib_ = nullptr; }
    }
};

#else
class AdrenoVk {
public:
    static constexpr int kStreamSlots = 2;
    static constexpr int kMaxBatch = 128;

    enum class MemPath : int {
        None = 0,
        HostPtrDirect = 1,
        AhbStreamPool = 2,
        CoherentStreamPool = 3,
        CpuFallback = 4
    };

    struct Buf {
        void * buf = nullptr;
        void * mapped = nullptr;
        size_t size = 0;
        bool non_coherent = false;
        bool is_ahb = false;
        bool is_host_import = false;
    };

    bool available() const { return false; }
    bool unified_uma() const { return false; }
    bool stream_ready() const { return false; }
    bool host_ptr_import_supported() const { return false; }
    MemPath mem_path() const { return MemPath::CpuFallback; }
    size_t pool_budget_bytes() const { return adreno_cfg::vk_pool_mb_from_runtime() * 1024ULL * 1024ULL; }
    size_t pool_allocated_bytes() const { return 0; }
    uint32_t subgroup_size() const { return 0; }
    const std::string & device_name() const { static const std::string kNone = "none"; return kNone; }
    static const char * mem_path_name(MemPath) { return "Path3:CPU_Fallback"; }

    bool init(size_t = 0) { return false; }
    bool alloc_uma(size_t, Buf &, bool = true) { return false; }
    bool import_host_ptr_ro(const void *, size_t, Buf &) { return false; }
    bool flush_uma(const Buf &) { return true; }
    bool invalidate_uma(const Buf &) { return true; }
    void free_uma(Buf &) {}
    int gemm_packed_q4_buf_submit(const Buf &, uint32_t, uint32_t, const float * const *, int) { return -1; }
    int gemm_packed_q4_stream_submit(const void *, size_t, uint32_t, uint32_t, const float * const *, int) { return -1; }
    int gemm_packed_q4_stream_submit(const TensorInfo &, const float * const *, int) { return -1; }
    bool gemm_packed_q4_slot_wait(int, uint32_t, int, float * const *) { return false; }
    bool gemm_packed_q4_stream(const void *, size_t, uint32_t, uint32_t, const float * const *, int, float * const *) { return false; }
    bool gemm_packed_q4_submit(const Buf &, uint32_t, uint32_t, const float * const *, int) { return false; }
    void gemm_packed_q4_wait(uint32_t, int, float * const *) {}
    bool gemm_packed_q4(const Buf &, uint32_t, uint32_t, const float * const *, int, float * const *) { return false; }
    void run_benchmark(ThreadPool &) { std::printf("AdrenoVk: Vulkan headers not present.\n"); }
};
#endif

} // namespace qc
