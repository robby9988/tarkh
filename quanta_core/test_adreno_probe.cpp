// Standalone Adreno 830 / Android 15 Three-Path GPU Capability Probe
// Zero dependency on quanta_core inference headers.
//
// Android NDK build (API 31+, Ace 5 Pro / Snapdragon 8 Elite):
//   $NDK/toolchains/llvm/prebuilt/linux-x86_64/bin/aarch64-linux-android31-clang++ -std=c++20 -O2 quanta_core/test_adreno_probe.cpp -o test_adreno_probe -landroid -lvulkan -ldl
//
// Desktop Linux build (fallback/compile check):
//   g++ -std=c++20 -O2 -Wall -Wextra quanta_core/test_adreno_probe.cpp -o test_adreno_probe -ldl

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <string>
#include <vector>

#if defined(__linux__) || defined(__ANDROID__)
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
#endif

#if (defined(__ANDROID__) || defined(__linux__)) && __has_include(<vulkan/vulkan.h>)
#include <vulkan/vulkan.h>
#define PROBE_HAS_VULKAN 1
#else
#define PROBE_HAS_VULKAN 0
#endif

#if PROBE_HAS_VULKAN && defined(__ANDROID__) && __has_include(<android/hardware_buffer.h>) && __has_include(<vulkan/vulkan_android.h>)
#include <android/hardware_buffer.h>
#include <vulkan/vulkan_android.h>
#define PROBE_HAS_ANDROID_AHB 1
#else
#define PROBE_HAS_ANDROID_AHB 0
#endif

struct ProbeSummary {
    bool vk_ok = false;
    bool ahb_ext = false;
    bool ahb_16mb_ok = false;
    bool host_ptr_ext = false;
    bool host_ptr_ro_mmap_ok = false;
    bool cl_ok = false;
    bool cl_subgroups = false;
    bool cl_qcom_ext_host_ptr = false;
};

#if PROBE_HAS_VULKAN
static uint32_t find_mem_type(const VkPhysicalDeviceMemoryProperties & mp, uint32_t bits, VkMemoryPropertyFlags req) {
    for (uint32_t i = 0; i < mp.memoryTypeCount; ++i) {
        if ((bits & (1u << i)) && (mp.memoryTypes[i].propertyFlags & req) == req) return i;
    }
    return UINT32_MAX;
}

static void probe_vulkan(ProbeSummary & sum) {
    std::printf("=================================================================\n");
    std::printf("[1 & 2] Vulkan + AHardwareBuffer + Host Pointer Probe\n");
    std::printf("=================================================================\n");

    void * lib = ::dlopen("libvulkan.so", RTLD_NOW | RTLD_LOCAL);
    if (!lib) lib = ::dlopen("libvulkan.so.1", RTLD_NOW | RTLD_LOCAL);
    if (!lib) {
        std::printf("  Vulkan: libvulkan.so not found (%s)\n", ::dlerror());
        return;
    }

    auto get_ipa = reinterpret_cast<PFN_vkGetInstanceProcAddr>(::dlsym(lib, "vkGetInstanceProcAddr"));
    if (!get_ipa) {
        std::printf("  Vulkan: vkGetInstanceProcAddr not found\n");
        ::dlclose(lib);
        return;
    }
    auto create_inst = reinterpret_cast<PFN_vkCreateInstance>(get_ipa(nullptr, "vkCreateInstance"));
    if (!create_inst) {
        std::printf("  Vulkan: vkCreateInstance not found\n");
        ::dlclose(lib);
        return;
    }

    VkApplicationInfo ai {};
    ai.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    ai.pApplicationName = "test_adreno_probe";
    ai.apiVersion = VK_API_VERSION_1_1;
    VkInstanceCreateInfo ici {};
    ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    ici.pApplicationInfo = &ai;

    VkInstance inst = VK_NULL_HANDLE;
    VkResult r = create_inst(&ici, nullptr, &inst);
    if (r != VK_SUCCESS) {
        std::printf("  Vulkan: vkCreateInstance failed (VkResult=%d)\n", int(r));
        ::dlclose(lib);
        return;
    }

    auto destroy_inst = reinterpret_cast<PFN_vkDestroyInstance>(get_ipa(inst, "vkDestroyInstance"));
    auto enum_pdevs   = reinterpret_cast<PFN_vkEnumeratePhysicalDevices>(get_ipa(inst, "vkEnumeratePhysicalDevices"));
    auto get_props    = reinterpret_cast<PFN_vkGetPhysicalDeviceProperties>(get_ipa(inst, "vkGetPhysicalDeviceProperties"));
    auto get_props2   = reinterpret_cast<PFN_vkGetPhysicalDeviceProperties2>(get_ipa(inst, "vkGetPhysicalDeviceProperties2"));
    auto get_mprops   = reinterpret_cast<PFN_vkGetPhysicalDeviceMemoryProperties>(get_ipa(inst, "vkGetPhysicalDeviceMemoryProperties"));
    auto get_qprops   = reinterpret_cast<PFN_vkGetPhysicalDeviceQueueFamilyProperties>(get_ipa(inst, "vkGetPhysicalDeviceQueueFamilyProperties"));
    auto enum_exts    = reinterpret_cast<PFN_vkEnumerateDeviceExtensionProperties>(get_ipa(inst, "vkEnumerateDeviceExtensionProperties"));
    auto create_dev   = reinterpret_cast<PFN_vkCreateDevice>(get_ipa(inst, "vkCreateDevice"));
    auto get_dpa      = reinterpret_cast<PFN_vkGetDeviceProcAddr>(get_ipa(inst, "vkGetDeviceProcAddr"));

    uint32_t nd = 0;
    enum_pdevs(inst, &nd, nullptr);
    if (nd == 0) {
        std::printf("  Vulkan: 0 physical devices\n");
        destroy_inst(inst, nullptr);
        ::dlclose(lib);
        return;
    }
    std::vector<VkPhysicalDevice> pdevs(nd);
    enum_pdevs(inst, &nd, pdevs.data());

    VkPhysicalDevice phys = pdevs[0];
    for (auto d : pdevs) {
        VkPhysicalDeviceProperties p {};
        get_props(d, &p);
        if (p.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU ||
            p.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) {
            phys = d;
            break;
        }
    }

    VkPhysicalDeviceProperties props {};
    get_props(phys, &props);
    VkPhysicalDeviceMemoryProperties mprops {};
    get_mprops(phys, &mprops);

    std::printf("  Device Name    : %s\n", props.deviceName);
    std::printf("  Vulkan API     : %u.%u.%u\n",
                VK_VERSION_MAJOR(props.apiVersion),
                VK_VERSION_MINOR(props.apiVersion),
                VK_VERSION_PATCH(props.apiVersion));
    std::printf("  Driver Version : 0x%08x (%u.%u.%u)\n",
                props.driverVersion,
                VK_VERSION_MAJOR(props.driverVersion),
                VK_VERSION_MINOR(props.driverVersion),
                VK_VERSION_PATCH(props.driverVersion));
    std::printf("  Vendor/Device  : 0x%04x / 0x%04x\n", props.vendorID, props.deviceID);

    uint32_t n_ext = 0;
    enum_exts(phys, nullptr, &n_ext, nullptr);
    std::vector<VkExtensionProperties> exts(n_ext);
    if (n_ext > 0) enum_exts(phys, nullptr, &n_ext, exts.data());
    auto has_ext = [&](const char * name) {
        for (const auto & e : exts) {
            if (std::strcmp(e.extensionName, name) == 0) return true;
        }
        return false;
    };

    const bool has_host_ptr = has_ext(VK_EXT_EXTERNAL_MEMORY_HOST_EXTENSION_NAME);
    bool has_ahb = false;
#if PROBE_HAS_ANDROID_AHB
    has_ahb = has_ext(VK_ANDROID_EXTERNAL_MEMORY_ANDROID_HARDWARE_BUFFER_EXTENSION_NAME);
#endif
    sum.host_ptr_ext = has_host_ptr;
    sum.ahb_ext = has_ahb;

    uint32_t sg_size = 0;
    uint64_t min_host_align = 0;
    if (get_props2) {
        VkPhysicalDeviceSubgroupProperties sg {};
        sg.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES;
        VkPhysicalDeviceExternalMemoryHostPropertiesEXT hp {};
        hp.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_MEMORY_HOST_PROPERTIES_EXT;
        if (has_host_ptr) sg.pNext = &hp;
        VkPhysicalDeviceProperties2 p2 {};
        p2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
        p2.pNext = &sg;
        get_props2(phys, &p2);
        sg_size = sg.subgroupSize;
        if (has_host_ptr) min_host_align = hp.minImportedHostPointerAlignment;
    }
    std::printf("  Subgroup Size  : %u\n", sg_size);
    std::printf("  VK_ANDROID_external_memory_android_hardware_buffer : %s\n", has_ahb ? "SUPPORTED" : "NOT PRESENT");
    std::printf("  VK_EXT_external_memory_host                        : %s (minAlign=%llu)\n",
                has_host_ptr ? "SUPPORTED" : "NOT PRESENT",
                static_cast<unsigned long long>(min_host_align));

    uint32_t nq = 0;
    get_qprops(phys, &nq, nullptr);
    std::vector<VkQueueFamilyProperties> qf(nq);
    get_qprops(phys, &nq, qf.data());
    uint32_t qfam = UINT32_MAX;
    for (uint32_t i = 0; i < nq; ++i) {
        if (qf[i].queueFlags & VK_QUEUE_COMPUTE_BIT) { qfam = i; break; }
    }
    if (qfam == UINT32_MAX) {
        std::printf("  Vulkan: no compute queue family\n");
        destroy_inst(inst, nullptr);
        ::dlclose(lib);
        return;
    }

    std::vector<const char *> enabled_exts;
    if (has_host_ptr) enabled_exts.push_back(VK_EXT_EXTERNAL_MEMORY_HOST_EXTENSION_NAME);
#if PROBE_HAS_ANDROID_AHB
    if (has_ahb) {
        enabled_exts.push_back(VK_ANDROID_EXTERNAL_MEMORY_ANDROID_HARDWARE_BUFFER_EXTENSION_NAME);
        static const char * kDeps[] = {
            VK_KHR_EXTERNAL_MEMORY_EXTENSION_NAME,
            VK_KHR_DEDICATED_ALLOCATION_EXTENSION_NAME,
            VK_KHR_GET_MEMORY_REQUIREMENTS_2_EXTENSION_NAME,
            VK_KHR_SAMPLER_YCBCR_CONVERSION_EXTENSION_NAME
        };
        for (const char * dep : kDeps) {
            if (has_ext(dep)) enabled_exts.push_back(dep);
        }
    }
#endif

    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci {};
    qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    qci.queueFamilyIndex = qfam;
    qci.queueCount = 1;
    qci.pQueuePriorities = &prio;

    VkDeviceCreateInfo dci {};
    dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &qci;
    dci.enabledExtensionCount = static_cast<uint32_t>(enabled_exts.size());
    dci.ppEnabledExtensionNames = enabled_exts.empty() ? nullptr : enabled_exts.data();

    VkDevice dev = VK_NULL_HANDLE;
    r = create_dev(phys, &dci, nullptr, &dev);
    if (r != VK_SUCCESS) {
        std::printf("  Vulkan: vkCreateDevice failed (VkResult=%d)\n", int(r));
        destroy_inst(inst, nullptr);
        ::dlclose(lib);
        return;
    }
    sum.vk_ok = true;

    auto destroy_dev  = reinterpret_cast<PFN_vkDestroyDevice>(get_dpa(dev, "vkDestroyDevice"));
    auto create_buf   = reinterpret_cast<PFN_vkCreateBuffer>(get_dpa(dev, "vkCreateBuffer"));
    auto destroy_buf  = reinterpret_cast<PFN_vkDestroyBuffer>(get_dpa(dev, "vkDestroyBuffer"));
    auto alloc_mem    = reinterpret_cast<PFN_vkAllocateMemory>(get_dpa(dev, "vkAllocateMemory"));
    auto free_mem     = reinterpret_cast<PFN_vkFreeMemory>(get_dpa(dev, "vkFreeMemory"));
    auto bind_buf_mem = reinterpret_cast<PFN_vkBindBufferMemory>(get_dpa(dev, "vkBindBufferMemory"));

    // --- Path 1B Test: 16 MiB AHardwareBuffer BLOB zero-copy allocate + import + bind + write/verify ---
    std::printf("\n  [Test 1: Vulkan + 16 MiB AHardwareBuffer BLOB Zero-Copy]\n");
#if PROBE_HAS_ANDROID_AHB
    if (!has_ahb) {
        std::printf("    SKIP: VK_ANDROID_external_memory_android_hardware_buffer not supported.\n");
    } else {
        auto get_ahb_props = reinterpret_cast<PFN_vkGetAndroidHardwareBufferPropertiesANDROID>(
            get_dpa(dev, "vkGetAndroidHardwareBufferPropertiesANDROID"));
        if (!get_ahb_props) {
            std::printf("    FAIL: vkGetAndroidHardwareBufferPropertiesANDROID symbol missing.\n");
        } else {
            constexpr size_t kSize = 16ULL * 1024 * 1024;
            AHardwareBuffer_Desc desc {};
            desc.width  = static_cast<uint32_t>(kSize);
            desc.height = 1;
            desc.layers = 1;
            desc.format = AHARDWAREBUFFER_FORMAT_BLOB;
            desc.usage  = AHARDWAREBUFFER_USAGE_CPU_WRITE_OFTEN |
                          AHARDWAREBUFFER_USAGE_CPU_READ_OFTEN |
                          AHARDWAREBUFFER_USAGE_GPU_DATA_BUFFER;
            AHardwareBuffer * ahb = nullptr;
            int ar = AHardwareBuffer_allocate(&desc, &ahb);
            if (ar != 0 || !ahb) {
                std::printf("    FAIL: AHardwareBuffer_allocate(16 MiB BLOB) returned %d\n", ar);
            } else {
                VkExternalMemoryBufferCreateInfo embci {};
                embci.sType = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO;
                embci.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_ANDROID_HARDWARE_BUFFER_BIT_ANDROID;

                VkBufferCreateInfo bci {};
                bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
                bci.pNext = &embci;
                bci.size = kSize;
                bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
                bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

                VkBuffer vbuf = VK_NULL_HANDLE;
                VkDeviceMemory vmem = VK_NULL_HANDLE;
                VkResult rb = create_buf(dev, &bci, nullptr, &vbuf);
                VkAndroidHardwareBufferPropertiesANDROID ahb_props {};
                ahb_props.sType = VK_STRUCTURE_TYPE_ANDROID_HARDWARE_BUFFER_PROPERTIES_ANDROID;
                VkResult rp = (rb == VK_SUCCESS) ? get_ahb_props(dev, ahb, &ahb_props) : rb;

                uint32_t mt = UINT32_MAX;
                if (rp == VK_SUCCESS && ahb_props.memoryTypeBits != 0) {
                    mt = find_mem_type(mprops, ahb_props.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
                    if (mt == UINT32_MAX) mt = find_mem_type(mprops, ahb_props.memoryTypeBits, 0);
                }

                if (rb != VK_SUCCESS || rp != VK_SUCCESS || mt == UINT32_MAX) {
                    std::printf("    FAIL: buf=%d props=%d memTypeBits=0x%x allocSize=%llu\n",
                                int(rb), int(rp), ahb_props.memoryTypeBits,
                                static_cast<unsigned long long>(ahb_props.allocationSize));
                } else {
                    VkMemoryDedicatedAllocateInfo dai {};
                    dai.sType = VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO;
                    dai.buffer = vbuf;

                    VkImportAndroidHardwareBufferInfoANDROID iai {};
                    iai.sType = VK_STRUCTURE_TYPE_IMPORT_ANDROID_HARDWARE_BUFFER_INFO_ANDROID;
                    iai.pNext = &dai;
                    iai.buffer = ahb;

                    VkMemoryAllocateInfo mai {};
                    mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
                    mai.pNext = &iai;
                    mai.allocationSize = ahb_props.allocationSize;
                    mai.memoryTypeIndex = mt;

                    VkResult ra = alloc_mem(dev, &mai, nullptr, &vmem);
                    VkResult rbind = (ra == VK_SUCCESS) ? bind_buf_mem(dev, vbuf, vmem, 0) : ra;
                    if (ra != VK_SUCCESS || rbind != VK_SUCCESS) {
                        std::printf("    FAIL: vkAllocateMemory=%d vkBindBufferMemory=%d\n", int(ra), int(rbind));
                    } else {
                        void * ptr = nullptr;
                        auto t0 = std::chrono::steady_clock::now();
                        int lr = AHardwareBuffer_lock(ahb, AHARDWAREBUFFER_USAGE_CPU_WRITE_OFTEN, -1, nullptr, &ptr);
                        if (lr != 0 || !ptr) {
                            std::printf("    FAIL: AHardwareBuffer_lock(write) returned %d\n", lr);
                        } else {
                            auto * u32 = static_cast<uint32_t *>(ptr);
                            const size_t n_u32 = kSize / sizeof(uint32_t);
                            for (size_t i = 0; i < n_u32; i += 1024) u32[i] = static_cast<uint32_t>(0xA5A50000u ^ i);
                            u32[n_u32 - 1] = 0xDEADBEEFu;
                            AHardwareBuffer_unlock(ahb, nullptr);
                            double write_ms = std::chrono::duration<double, std::milli>(
                                std::chrono::steady_clock::now() - t0).count();

                            void * rptr = nullptr;
                            int rr = AHardwareBuffer_lock(ahb, AHARDWAREBUFFER_USAGE_CPU_READ_OFTEN, -1, nullptr, &rptr);
                            bool verified = false;
                            if (rr == 0 && rptr) {
                                const auto * ru32 = static_cast<const uint32_t *>(rptr);
                                verified = (ru32[0] == 0xA5A50000u) && (ru32[1024] == (0xA5A50000u ^ 1024u)) &&
                                           (ru32[n_u32 - 1] == 0xDEADBEEFu);
                                AHardwareBuffer_unlock(ahb, nullptr);
                            }
                            sum.ahb_16mb_ok = verified;
                            std::printf("    PASS: 16 MiB AHB BLOB allocated, imported (allocSize=%llu, mt=%u, memTypeBits=0x%x), bound, write/verify=%s (%.2f ms)\n",
                                        static_cast<unsigned long long>(ahb_props.allocationSize),
                                        mt, ahb_props.memoryTypeBits, verified ? "OK" : "MISMATCH", write_ms);
                        }
                    }
                }
                if (vmem) free_mem(dev, vmem, nullptr);
                if (vbuf) destroy_buf(dev, vbuf, nullptr);
                AHardwareBuffer_release(ahb);
            }
        }
    }
#else
    (void)create_buf; (void)destroy_buf; (void)alloc_mem; (void)free_mem; (void)bind_buf_mem; (void)find_mem_type;
    std::printf("    SKIP: Non-Android build (PROBE_HAS_ANDROID_AHB=0).\n");
#endif

    // --- Path 1A Test: VK_EXT_external_memory_host on REAL PROT_READ file mmap ---
    std::printf("\n  [Test 2: Vulkan Host Pointer Import on PROT_READ File mmap]\n");
    if (!has_host_ptr) {
        std::printf("    SKIP: VK_EXT_external_memory_host not exposed by driver.\n");
    } else {
        auto get_hp_props = reinterpret_cast<PFN_vkGetMemoryHostPointerPropertiesEXT>(
            get_dpa(dev, "vkGetMemoryHostPointerPropertiesEXT"));
        if (!get_hp_props) {
            std::printf("    FAIL: vkGetMemoryHostPointerPropertiesEXT symbol missing.\n");
        } else {
#if defined(__linux__) || defined(__ANDROID__)
            int fd = ::open("/proc/self/exe", O_RDONLY);
            if (fd < 0) {
                std::printf("    FAIL: cannot open /proc/self/exe O_RDONLY\n");
            } else {
                const size_t ps = static_cast<size_t>(::sysconf(_SC_PAGESIZE));
                void * p = ::mmap(nullptr, ps, PROT_READ, MAP_PRIVATE, fd, 0);
                ::close(fd);
                if (p == MAP_FAILED) {
                    std::printf("    FAIL: mmap(PROT_READ, MAP_PRIVATE) failed\n");
                } else {
                    VkMemoryHostPointerPropertiesEXT hp {};
                    hp.sType = VK_STRUCTURE_TYPE_MEMORY_HOST_POINTER_PROPERTIES_EXT;
                    VkResult hr = get_hp_props(dev, VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT, p, &hp);
                    ::munmap(p, ps);
                    sum.host_ptr_ro_mmap_ok = (hr == VK_SUCCESS && hp.memoryTypeBits != 0);
                    std::printf("    RESULT: vkGetMemoryHostPointerPropertiesEXT(PROT_READ file mmap) -> VkResult=%d, memoryTypeBits=0x%x (%s)\n",
                                int(hr), hp.memoryTypeBits,
                                sum.host_ptr_ro_mmap_ok ? "USABLE" : "UNUSABLE/REJECTED");
                }
            }
#endif
        }
    }

    destroy_dev(dev, nullptr);
    destroy_inst(inst, nullptr);
    ::dlclose(lib);
}
#else
static void probe_vulkan(ProbeSummary &) {
    std::printf("=================================================================\n");
    std::printf("[1 & 2] Vulkan + AHardwareBuffer + Host Pointer Probe\n");
    std::printf("=================================================================\n");
    std::printf("  SKIP: <vulkan/vulkan.h> not available at compile time on this host.\n");
}
#endif

static void probe_opencl(ProbeSummary & sum) {
    std::printf("\n=================================================================\n");
    std::printf("[3] OpenCL 3.0 Dynamic Probe (libOpenCL_adreno.so)\n");
    std::printf("=================================================================\n");

    using cl_int = int32_t;
    using cl_uint = uint32_t;
    using cl_ulong = uint64_t;
    using cl_bitfield = uint64_t;
    using cl_platform_id = void *;
    using cl_device_id = void *;

    constexpr cl_bitfield kDevTypeGPU = (1ULL << 2);
    constexpr cl_uint kDevMaxCU       = 0x1002;
    constexpr cl_uint kDevMaxWG       = 0x1004;
    constexpr cl_uint kDevMaxClk      = 0x100C;
    constexpr cl_uint kDevGlobalMem   = 0x101F;
    constexpr cl_uint kDevLocalMem    = 0x1023;
    constexpr cl_uint kDevName        = 0x102B;
    constexpr cl_uint kDevDriverVer   = 0x102D;
    constexpr cl_uint kDevVersion     = 0x102F;
    constexpr cl_uint kDevExtensions  = 0x1030;

    static const char * kCandidates[] = {
        "/vendor/lib64/libOpenCL_adreno.so",
        "/vendor/lib64/libOpenCL.so",
        "/system/vendor/lib64/libOpenCL_adreno.so",
        "/system/vendor/lib64/libOpenCL.so",
        "libOpenCL_adreno.so",
        "libOpenCL.so",
        "libOpenCL.so.1",
        nullptr
    };

    void * lib = nullptr;
    const char * loaded_path = nullptr;
    for (int i = 0; kCandidates[i]; ++i) {
        lib = ::dlopen(kCandidates[i], RTLD_NOW | RTLD_LOCAL);
        if (lib) {
            loaded_path = kCandidates[i];
            break;
        }
    }
    if (!lib) {
        std::printf("  OpenCL: could not dlopen libOpenCL_adreno.so / libOpenCL.so\n");
        return;
    }
    std::printf("  Loaded Library : %s\n", loaded_path);

    auto pGetPlatforms = reinterpret_cast<cl_int (*)(cl_uint, cl_platform_id *, cl_uint *)>(::dlsym(lib, "clGetPlatformIDs"));
    auto pGetDevices   = reinterpret_cast<cl_int (*)(cl_platform_id, cl_bitfield, cl_uint, cl_device_id *, cl_uint *)>(::dlsym(lib, "clGetDeviceIDs"));
    auto pGetDevInfo   = reinterpret_cast<cl_int (*)(cl_device_id, cl_uint, size_t, void *, size_t *)>(::dlsym(lib, "clGetDeviceInfo"));
    if (!pGetPlatforms || !pGetDevices || !pGetDevInfo) {
        std::printf("  OpenCL: core symbols missing in %s\n", loaded_path);
        ::dlclose(lib);
        return;
    }

    cl_uint np = 0;
    if (pGetPlatforms(0, nullptr, &np) != 0 || np == 0) {
        std::printf("  OpenCL: 0 platforms found\n");
        ::dlclose(lib);
        return;
    }
    std::vector<cl_platform_id> plats(np);
    pGetPlatforms(np, plats.data(), nullptr);

    cl_device_id dev = nullptr;
    for (auto p : plats) {
        cl_uint nd = 0;
        if (pGetDevices(p, kDevTypeGPU, 1, &dev, &nd) == 0 && nd > 0) break;
    }
    if (!dev) {
        std::printf("  OpenCL: no GPU device found\n");
        ::dlclose(lib);
        return;
    }
    sum.cl_ok = true;

    auto get_str = [&](cl_uint param) -> std::string {
        size_t sz = 0;
        if (pGetDevInfo(dev, param, 0, nullptr, &sz) != 0 || sz == 0) return "";
        std::string s(sz, '\0');
        pGetDevInfo(dev, param, sz, s.data(), nullptr);
        while (!s.empty() && s.back() == '\0') s.pop_back();
        return s;
    };

    cl_uint cu = 0, clk = 0;
    cl_ulong gmem = 0, lmem = 0;
    size_t max_wg = 0;
    pGetDevInfo(dev, kDevMaxCU, sizeof(cu), &cu, nullptr);
    pGetDevInfo(dev, kDevMaxClk, sizeof(clk), &clk, nullptr);
    pGetDevInfo(dev, kDevGlobalMem, sizeof(gmem), &gmem, nullptr);
    pGetDevInfo(dev, kDevLocalMem, sizeof(lmem), &lmem, nullptr);
    pGetDevInfo(dev, kDevMaxWG, sizeof(max_wg), &max_wg, nullptr);

    std::string name = get_str(kDevName);
    std::string ver  = get_str(kDevVersion);
    std::string drv  = get_str(kDevDriverVer);
    std::string exts = get_str(kDevExtensions);

    auto has_cl_ext = [&](const char * tok) {
        return exts.find(tok) != std::string::npos;
    };

    sum.cl_subgroups = has_cl_ext("cl_khr_subgroups");
    sum.cl_qcom_ext_host_ptr = has_cl_ext("cl_qcom_ext_host_ptr");

    std::printf("  Device Name    : %s\n", name.c_str());
    std::printf("  OpenCL Version : %s\n", ver.c_str());
    std::printf("  Driver Version : %s\n", drv.c_str());
    std::printf("  Compute Units  : %u | Max Clock: %u MHz | Max WG: %zu\n", cu, clk, max_wg);
    std::printf("  Global Mem     : %.1f MiB | Local Mem: %.1f KiB\n",
                double(gmem) / (1024.0 * 1024.0), double(lmem) / 1024.0);
    std::printf("  Extensions Check:\n");
    std::printf("    cl_khr_subgroups                        : %s\n", sum.cl_subgroups ? "YES" : "NO");
    std::printf("    cl_qcom_ext_host_ptr                    : %s\n", sum.cl_qcom_ext_host_ptr ? "YES" : "NO");
    std::printf("    cl_qcom_ext_host_ptr_iocoherent         : %s\n", has_cl_ext("cl_qcom_ext_host_ptr_iocoherent") ? "YES" : "NO");
    std::printf("    cl_qcom_android_ahardwarebuffer_host_ptr: %s\n", has_cl_ext("cl_qcom_android_ahardwarebuffer_host_ptr") ? "YES" : "NO");
    std::printf("    cl_khr_fp16                             : %s\n", has_cl_ext("cl_khr_fp16") ? "YES" : "NO");
    std::printf("    cl_khr_integer_dot_product              : %s\n", has_cl_ext("cl_khr_integer_dot_product") ? "YES" : "NO");

    ::dlclose(lib);
}

int main() {
    ProbeSummary sum {};
    probe_vulkan(sum);
    probe_opencl(sum);

    std::printf("\n=================================================================\n");
    std::printf("[Summary] Recommended Adreno GPU Prefill Path\n");
    std::printf("=================================================================\n");
    if (sum.host_ptr_ro_mmap_ok) {
        std::printf("  -> Path 1A READY: VK_EXT_external_memory_host accepts PROT_READ file mmap directly!\n");
    } else if (sum.ahb_16mb_ok) {
        std::printf("  -> Path 1B READY (Recommended): Vulkan + AHardwareBuffer BLOB zero-copy streaming pool!\n");
    } else if (sum.vk_ok) {
        std::printf("  -> Path 2 READY: Vulkan HOST_VISIBLE | HOST_COHERENT streaming pool.\n");
    } else {
        std::printf("  -> Path 3 ONLY: Vulkan unavailable; CPU fallback.\n");
    }
    if (sum.cl_ok && sum.cl_qcom_ext_host_ptr) {
        std::printf("  -> OpenCL 3.0 + cl_qcom_ext_host_ptr ALSO available (viable future zero-copy option).\n");
    }
    return 0;
}
