// Runs the network over a list of images for INT8 calibration and accuracy
// evaluation (bench/int8/). Two modes:
//
//   dump_outputs stats <cfg> <weights> <image list> > stats.tsv
//       per layer: index, type, largest |x| seen, mean over images of the
//       99.99th percentile of |x|  (input for bench/int8/calibrate.py)
//
//   dump_outputs heads <cfg> <weights> <image list> <out dir>
//       per image <n>.bin with every YOLO layer's output as float32 (NHWC, layer
//       order), plus <out dir>/index.tsv (n, image path, image width, height,
//       whether the sigmoid is already applied: 0 for the INT8 build) and
//       <out dir>/heads.tsv (layer index, c, h, w of every YOLO output)
//
//   dump_outputs inputs <cfg> <weights> <image list> <out dir>
//       per image <n>.bin with the preprocessed network input as float32 NCHW
//       (the layout Darknet and TensorRT take) and the same index.tsv, so every
//       engine can be fed bit-identical input
#include "cpu_backend.hpp"
#include "network.hpp"
#include "preprocess.hpp"

#ifdef LITHIUM_CUDA
#include "allocator.hpp"
#include "gpu_backend.hpp"
#endif

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <string>
#include <vector>

int main(int argc, char** argv)
{
    const std::string mode{argc > 1 ? argv[1] : ""};
    if (argc < 5 || (mode != "stats" && mode != "heads" && mode != "inputs") || (mode != "stats" && argc < 6))
    {
        std::puts("usage: dump_outputs stats <cfg> <weights> <image list>\n"
                  "       dump_outputs heads <cfg> <weights> <image list> <out dir>\n"
                  "       dump_outputs inputs <cfg> <weights> <image list> <out dir>");
        return 2;
    }

    std::pmr::memory_resource* resource{std::pmr::get_default_resource()};
    std::pmr::memory_resource* activations{nullptr};
    std::pmr::memory_resource* staging{resource};
#ifdef LITHIUM_CUDA
    lithium::device_resource device{};
    lithium::pinned_resource pinned{};
    activations = &device;
    staging = &pinned;
#endif

    auto cfg{lithium::parse_cfg(argv[2])};
    if (!cfg) { std::puts("cfg"); return 1; }
    auto weights{lithium::parse_weights(argv[3], *cfg, resource)};
    if (!weights) { std::puts("weights"); return 1; }
    auto network{lithium::build_network(*cfg, std::move(*weights), activations)};
    if (!network) { std::puts("network"); return 1; }
#ifdef LITHIUM_INT8
    if (!lithium::load_scales(*network, lithium::scales_path(argv[2]))) { std::puts("int8 scales"); return 1; }
#endif

    lithium::Tensor input{};
    input.h = cfg->net.height;
    input.w = cfg->net.width;
    input.c = network->net.channels;
    input.scale = lithium::input_scale;
    std::pmr::vector<lithium::act_t> pixels(input.count(), staging);
    input.data = pixels.data();

    lithium::CPUBackend cpu{};
    lithium::Backend* backend{&cpu};
#ifdef LITHIUM_CUDA
    lithium::GPUBackend gpu{};
    backend = &gpu;
#endif

    std::vector<std::string> images{};
    {
        std::ifstream list{argv[4]};
        for (std::string line; std::getline(list, line);)
        {
            if (!line.empty()) { images.push_back(line); }
        }
    }

    const std::size_t layers{network->outputs.size()};
    std::vector<float> peak(layers, 0.0f), tail(layers, 0.0f);
    std::vector<float> host{};
    std::ofstream index{};
#ifdef LITHIUM_INT8
    const int sigmoid_applied{0};
#else
    const int sigmoid_applied{1};
#endif
    if (mode != "stats")
    {
        index.open(std::string(argv[5]) + "/index.tsv");
    }
    if (mode == "heads")
    {
        std::ofstream heads{std::string(argv[5]) + "/heads.tsv"};
        for (std::size_t i{0}; i < layers; ++i)
        {
            if (network->layers[i].spec.type != lithium::LayerSpec::LayerType::Yolo) { continue; }
            const lithium::Tensor& out{network->outputs[i]};
            heads << i << '\t' << out.c << '\t' << out.h << '\t' << out.w << '\n';
        }
    }

    std::size_t done{0};
    for (std::size_t n{0}; n < images.size(); ++n)
    {
        auto loaded{lithium::preprocess(images[n], input, network->image_channels)};
        if (!loaded)
        {
            std::fprintf(stderr, "skipping %s\n", images[n].c_str());
            continue;
        }
        if (mode == "inputs")
        {
            const std::size_t plane{static_cast<std::size_t>(input.h) * input.w};
            std::vector<float> nchw(plane * input.c);
            for (std::size_t p{0}; p < plane; ++p)
            {
                for (int c{0}; c < input.c; ++c)
                {
                    nchw[static_cast<std::size_t>(c) * plane + p] =
                        lithium::to_float(input.data[p * input.c + c]);
                }
            }
            std::ofstream bin{std::string(argv[5]) + "/" + std::to_string(n) + ".bin", std::ios::binary};
            bin.write(reinterpret_cast<const char*>(nchw.data()), static_cast<std::streamsize>(nchw.size() * sizeof(float)));
            index << n << '\t' << images[n] << '\t' << loaded->image_w << '\t' << loaded->image_h << "\t0\n";
            ++done;
            continue;
        }

        // unfused, so every layer's output exists for the statistics
        forward(*network, *backend, input, mode == "heads");
        backend->sync();

        if (mode == "stats")
        {
            for (std::size_t i{0}; i < layers; ++i)
            {
                const lithium::Tensor& out{network->outputs[i]};
                host.resize(out.count());
                backend->download(out, host.data());
                for (float& v : host) { v = std::fabs(v); }
                const std::size_t k{static_cast<std::size_t>(0.9999 * static_cast<double>(host.size() - 1))};
                std::nth_element(host.begin(), host.begin() + static_cast<std::ptrdiff_t>(k), host.end());
                tail[i] += host[k];
                peak[i] = std::max(peak[i], *std::max_element(host.begin() + static_cast<std::ptrdiff_t>(k), host.end()));
            }
        }
        else
        {
            std::ofstream bin{std::string(argv[5]) + "/" + std::to_string(n) + ".bin", std::ios::binary};
            for (std::size_t i{0}; i < layers; ++i)
            {
                if (network->layers[i].spec.type != lithium::LayerSpec::LayerType::Yolo) { continue; }
                const lithium::Tensor& out{network->outputs[i]};
                host.resize(out.count());
                backend->download(out, host.data());
                bin.write(reinterpret_cast<const char*>(host.data()),
                          static_cast<std::streamsize>(host.size() * sizeof(float)));
            }
            index << n << '\t' << images[n] << '\t' << loaded->image_w << '\t' << loaded->image_h
                  << '\t' << sigmoid_applied << '\n';
        }
        ++done;
        if (done % 50 == 0) { std::fprintf(stderr, "%zu / %zu images\n", done, images.size()); }
    }

    if (mode == "stats")
    {
        std::printf("index\ttype\tpeak\tp9999\n");
        for (std::size_t i{0}; i < layers; ++i)
        {
            std::printf("%zu\t%d\t%.6g\t%.6g\n", i, static_cast<int>(network->layers[i].spec.type),
                        peak[i], done ? tail[i] / static_cast<float>(done) : 0.0f);
        }
    }
    return 0;
}
