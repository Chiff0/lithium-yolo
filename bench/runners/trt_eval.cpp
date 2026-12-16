// Raw TensorRT head outputs for the accuracy comparison (bench/int8).
//
//   trt_eval <engine.plan> <index.tsv> <input dir> <out dir>
//
// Runs the plan on <input dir>/<n>.bin (float32 NCHW from `dump_outputs inputs`)
// and writes <out dir>/<n>.bin with the output tensors in binding order, float32
// NCHW and before the YOLO activation (the ONNX export ends at the head
// convolutions), plus <out dir>/heads.tsv (c, h, w per output) and index.tsv.
// bench/int8/evaluate.py --nchw --raw decodes them. Built with nvcc.
#include <NvInfer.h>
#include <cuda_runtime.h>

#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace
{
    struct Logger : nvinfer1::ILogger
    {
        void log(Severity s, const char* msg) noexcept override
        {
            if (s <= Severity::kERROR) { std::fprintf(stderr, "[trt] %s\n", msg); }
        }
    };
}

int main(int argc, char** argv)
{
    if (argc < 5)
    {
        std::puts("usage: trt_eval <engine.plan> <index.tsv> <input dir> <out dir>");
        return 2;
    }
    std::ifstream plan(argv[1], std::ios::binary);
    std::vector<char> blob((std::istreambuf_iterator<char>(plan)), std::istreambuf_iterator<char>());
    Logger logger{};
    auto* runtime{nvinfer1::createInferRuntime(logger)};
    auto* engine{runtime->deserializeCudaEngine(blob.data(), blob.size())};
    if (engine == nullptr) { std::puts("deserialize"); return 1; }
    auto* ctx{engine->createExecutionContext()};
    cudaStream_t stream{};
    cudaStreamCreate(&stream);

    float* input_device{nullptr};
    std::size_t input_count{0};
    struct Out { float* device; std::vector<float> host; int c, h, w; };
    std::vector<Out> outs{};
    for (int i{0}; i < engine->getNbIOTensors(); ++i)
    {
        const char* name{engine->getIOTensorName(i)};
        const nvinfer1::Dims d{engine->getTensorShape(name)};
        std::size_t n{1};
        for (int k{0}; k < d.nbDims; ++k) { n *= static_cast<std::size_t>(d.d[k]); }
        float* device{nullptr};
        cudaMalloc(&device, n * sizeof(float));
        ctx->setTensorAddress(name, device);
        if (engine->getTensorIOMode(name) == nvinfer1::TensorIOMode::kINPUT)
        {
            input_device = device;
            input_count = n;
        }
        else
        {
            outs.push_back({device, std::vector<float>(n), static_cast<int>(d.d[1]), static_cast<int>(d.d[2]),
                            static_cast<int>(d.d[3])});
        }
    }

    const std::string out_dir{argv[4]};
    {
        std::ofstream heads{out_dir + "/heads.tsv"};
        for (std::size_t k{0}; k < outs.size(); ++k)
        {
            heads << k << '\t' << outs[k].c << '\t' << outs[k].h << '\t' << outs[k].w << '\n';
        }
    }

    std::ifstream index{argv[2]};
    std::ofstream index_out{out_dir + "/index.tsv"};
    std::vector<float> input(input_count);
    std::string line;
    long images{0};
    while (std::getline(index, line))
    {
        std::istringstream row{line};
        std::string n;
        std::getline(row, n, '\t');
        std::FILE* f = std::fopen((std::string(argv[3]) + "/" + n + ".bin").c_str(), "rb");
        if (!f || std::fread(input.data(), sizeof(float), input_count, f) != input_count)
        {
            std::fprintf(stderr, "cannot read input %s\n", n.c_str());
            return 1;
        }
        std::fclose(f);

        cudaMemcpyAsync(input_device, input.data(), input_count * sizeof(float), cudaMemcpyHostToDevice, stream);
        ctx->enqueueV3(stream);
        std::ofstream bin{out_dir + "/" + n + ".bin", std::ios::binary};
        for (Out& o : outs)
        {
            cudaMemcpyAsync(o.host.data(), o.device, o.host.size() * sizeof(float), cudaMemcpyDeviceToHost, stream);
        }
        cudaStreamSynchronize(stream);
        for (const Out& o : outs)
        {
            bin.write(reinterpret_cast<const char*>(o.host.data()), static_cast<std::streamsize>(o.host.size() * sizeof(float)));
        }
        index_out << line << '\n';
        if (++images % 100 == 0) { std::fprintf(stderr, "%ld images\n", images); }
    }
    return 0;
}
