#include "../bench/runners/frame_stats.hpp"
#include "cpu_backend.hpp"
#include "network.hpp"
#include "preprocess.hpp"

#ifdef LITHIUM_CUDA
#include "allocator.hpp"
#include "gpu_backend.hpp"

#include <cuda_runtime_api.h>
#endif

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <thread>

int main(int argc, char** argv)
{
    if (argc < 5)
    {
        std::puts("usage: fps_runner <cfg> <weights> <image> <fps|0>");
        return 2;
    }
    const double fps{std::atof(argv[4])};

    std::pmr::memory_resource* resource{std::pmr::get_default_resource()};
    std::pmr::memory_resource* activations{nullptr};
    std::pmr::memory_resource* staging{resource};
#ifdef LITHIUM_CUDA
    lithium::device_resource device{};
    lithium::pinned_resource pinned{};
    activations = &device;
    staging = &pinned;
#endif

    auto cfg{lithium::parse_cfg(argv[1])};
    if (!cfg) { std::puts("cfg"); return 1; }
    auto weights{lithium::parse_weights(argv[2], *cfg, resource)};
    if (!weights) { std::puts("weights"); return 1; }
    auto network{lithium::build_network(*cfg, std::move(*weights), activations)};
    if (!network) { std::puts("network"); return 1; }

    lithium::Tensor input{};
    input.h = cfg->net.height;
    input.w = cfg->net.width;
    input.c = network->net.channels;
    std::pmr::vector<lithium::act_t> pixels(input.count(), staging);
    input.data = pixels.data();
    input.scale = lithium::input_scale;
#ifdef LITHIUM_INT8
    if (!lithium::load_scales(*network, lithium::scales_path(argv[1]))) { std::puts("int8 scales"); return 1; }
#endif
    if (!lithium::preprocess(argv[3], input, network->image_channels)) { std::puts("preprocess"); return 1; }

    lithium::CPUBackend cpu{};
#ifdef LITHIUM_CUDA
    lithium::GPUBackend gpu{};
    lithium::Backend* backend{&gpu};
#else
    lithium::Backend* backend{&cpu};
#endif

    // Every frame ends with the YOLO head outputs in host memory, as it does for
    // the Darknet and TensorRT runners. The CPU backend's outputs already are.
    std::vector<std::size_t> heads{};
    std::vector<std::pmr::vector<lithium::act_t>> results{};
    for (std::size_t i{0}; i < network->layers.size(); ++i)
    {
        if (network->layers[i].spec.type == lithium::LayerSpec::LayerType::Yolo)
        {
            heads.push_back(i);
            results.emplace_back(network->outputs[i].count(), staging);
        }
    }
    auto frame = [&] {
        forward(*network, *backend, input);
#ifdef LITHIUM_CUDA
        for (std::size_t k{0}; k < heads.size(); ++k)
        {
            cudaMemcpyAsync(results[k].data(), network->outputs[heads[k]].data,
                            results[k].size() * sizeof(lithium::act_t), cudaMemcpyDeviceToHost, 0);
        }
#endif
        backend->sync();
    };

    for (int i{0}; i < 20; ++i) { frame(); }

    const auto period = (fps > 0.0)
        ? std::chrono::duration<double>(1.0 / fps)
        : std::chrono::duration<double>(0.0);
    auto next = std::chrono::steady_clock::now();
    auto window = std::chrono::steady_clock::now();
    long frames{0};
    double busy{0.0};

    FrameLog frame_log{};
    while (true)
    {
        const auto t0 = std::chrono::steady_clock::now();
        frame();
        const auto t1 = std::chrono::steady_clock::now();
        busy += std::chrono::duration<double>(t1 - t0).count();
        frame_log.add(t0, 1000.0 * std::chrono::duration<double>(t1 - t0).count());
        ++frames;

        if (fps > 0.0)
        {
            next += std::chrono::duration_cast<std::chrono::steady_clock::duration>(period);
            if (next > t1) { std::this_thread::sleep_until(next); }
            else           { next = t1; }
        }

        const auto now = std::chrono::steady_clock::now();
        const double elapsed = std::chrono::duration<double>(now - window).count();
        if (elapsed >= 1.0)
        {
            std::printf("{\"fps\": %.2f, \"ms\": %.3f, \"duty\": %.4f}\n",
                        frames / elapsed, 1000.0 * busy / frames, busy / elapsed);
            std::fflush(stdout);
            frame_log.flush();
            frames = 0; busy = 0.0; window = now;
        }
    }
    return 0;
}
