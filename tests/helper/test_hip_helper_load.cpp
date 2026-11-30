// Simple test to load HIP helper and check device
#include "strata/helper/strata_helper_abi.h"
#include <cstdio>
#include <dlfcn.h>

int main() {
    void* handle = dlopen("./libstrata_helper_inkling2_hip.so", RTLD_NOW);
    if (!handle) {
        std::fprintf(stderr, "Failed to load: %s\n", dlerror());
        return 1;
    }

    using ApiFunc = const strata_helper_api* (*)();
    ApiFunc api_func = (ApiFunc)dlsym(handle, "strata_helper_api_v1");
    if (!api_func) {
        std::fprintf(stderr, "Failed to find API: %s\n", dlerror());
        dlclose(handle);
        return 1;
    }

    const strata_helper_api* api = api_func();
    std::printf("Backend: %s\n", api->backend);
    std::printf("Device count: %d\n", api->device_count());

    if (api->device_count() > 0) {
        char name[256];
        api->device_name(0, name, sizeof(name));
        std::printf("Device 0: %s\n", name);

        double free_gib = 0;
        char err[512];
        if (api->preflight(0, &free_gib, err, sizeof(err)) == 0) {
            std::printf("Free VRAM: %.2f GiB\n", free_gib);
        }
    }

    dlclose(handle);
    return 0;
}
