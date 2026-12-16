#include "network.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <utility>


static std::size_t aligned(std::size_t count)
{
    return (count + 63) / 64 * 64;
}

static std::pair<int, int> conv_dim(int h, int w, int pad, int size, int stride)
{
    int new_h = (h + 2 * pad - size) / stride + 1;
    int new_w = (w + 2 * pad - size) / stride + 1;
    return {new_h, new_w};
}

static std::pair<int, int> maxpool_dim(int h, int w, int pad, int size, int stride)
{
    int new_h = (h + pad - size) / stride + 1;
    int new_w = (w + pad - size) / stride + 1;
    return {new_h, new_w};
}

static std::pair<int, int> route_dim(const std::vector<lithium::Tensor>& outputs,
                                     const std::vector<int>& sources)
{
    return {outputs[sources[0]].h, outputs[sources[0]].w};
}

static int route_channels(const std::vector<lithium::Tensor>& outputs,
                          const std::vector<int>& sources, int groups)
{
    int sum{0};
    for (int source : sources)
    {
        sum += outputs[source].c;
    }
    return sum / groups;
}

static int padded_filters(int filters)
{
#ifdef LITHIUM_INT8
    return (filters + 15) / 16 * 16;
#else
    return filters;
#endif
}

static bool aliases_source(const lithium::LayerSpec& layer)
{
    return layer.type == lithium::LayerSpec::LayerType::Route && layer.route_layers.size() == 1
        && layer.route_groups == 1;
}

static std::pair<int, int> upsample_dim(int h, int w, int stride)
{
    return {h * stride, w * stride};
}




namespace lithium
{
    Storage::Storage(std::pmr::memory_resource* resource, std::size_t count)
        : resource{resource},
          data{static_cast<act_t*>(resource->allocate(count * sizeof(act_t), 256))},
          count{count}
    {
    }

    Storage::Storage(Storage&& other) noexcept
        : resource{std::exchange(other.resource, nullptr)},
          data{std::exchange(other.data, nullptr)},
          count{std::exchange(other.count, 0)}
    {
    }

    Storage& Storage::operator=(Storage&& other) noexcept
    {
        if (this != &other)
        {
            this->~Storage();
            resource = std::exchange(other.resource, nullptr);
            data = std::exchange(other.data, nullptr);
            count = std::exchange(other.count, 0);
        }
        return *this;
    }

    Storage::~Storage()
    {
        if (data != nullptr)
        {
            resource->deallocate(data, count * sizeof(act_t), 256);
        }
    }

    std::expected<Network, network_error> build_network(const ParsedCfg& cfg, ParsedWeights&& weights,
                                                        std::pmr::memory_resource* activations)
    {
        if (cfg.layers.size() != weights.layers.size())
        {
            return std::unexpected(network_error::size_not_equal);
        }

        Network network{};
        network.resource = weights.layers.get_allocator().resource();
        network.net = cfg.net; 
        network.image_channels = cfg.net.channels;
        network.layers.reserve(cfg.layers.size());
        network.outputs.reserve(cfg.layers.size());
        int prev_h{cfg.net.height}, prev_w{cfg.net.width}, prev_c{network.net.channels};
        int sum{0};
        for (std::size_t i{0}; i < cfg.layers.size(); ++i)
        {
            const auto& layer{cfg.layers[i]};
            network.layers.push_back({layer, std::move(weights.layers[i])});
            
            Tensor tensor{};

            switch (layer.type)
            {
                case LayerSpec::LayerType::Conv:
                {
                    auto pair{conv_dim(prev_h, prev_w, layer.pad, layer.size, layer.stride)};
                    tensor.h = pair.first;
                    tensor.w = pair.second;
                    tensor.c = padded_filters(layer.filters);
                    break;
                }
                case LayerSpec::LayerType::Maxpool:
                {
                    auto pair{maxpool_dim(prev_h, prev_w, layer.pad, layer.size, layer.stride)};
                    tensor.h = pair.first;
                    tensor.w = pair.second;
                    tensor.c = prev_c;
                    break;
                }
                case LayerSpec::LayerType::Upsample:
                {
                    auto pair{upsample_dim(prev_h, prev_w, layer.stride)};
                    tensor.h = pair.first;
                    tensor.w = pair.second;
                    tensor.c = prev_c;
                    break;
                }
                case LayerSpec::LayerType::Route:
                {
                    auto pair{route_dim(network.outputs, layer.route_layers)};
                    tensor.h = pair.first;
                    tensor.w = pair.second;
                    tensor.c = route_channels(network.outputs, layer.route_layers,
                                              layer.route_groups);
                    break;
                }
                case LayerSpec::LayerType::Yolo:
                {
                    tensor.h = prev_h;
                    tensor.w = prev_w;
                    tensor.c = prev_c;
                    break;
                }
            }


            if (!aliases_source(layer))
            {
                sum += static_cast<int>(aligned(tensor.count()));
            }
            network.outputs.push_back(tensor);
            prev_h = tensor.h;
            prev_w = tensor.w;
            prev_c = tensor.c;

        }
        network.storage = Storage{activations != nullptr ? activations : network.resource,
                                  static_cast<std::size_t>(sum)};
        if (activations == nullptr)
        {
            std::fill(network.storage.data, network.storage.data + network.storage.count, act_t{});
        }
        std::size_t offset{0};

        for (std::size_t i{0}; i < network.outputs.size(); ++i)
        {
            Tensor& tensor{network.outputs[i]};
            if (aliases_source(cfg.layers[i]))
            {
                tensor.data = network.outputs[cfg.layers[i].route_layers[0]].data;
                continue;
            }
            tensor.data = network.storage.data + offset;
            offset += aligned(tensor.count());
        }

        if (offset != network.storage.count)
        {
            return std::unexpected(network_error::buffer_overlap);
        }

        for (auto& layer : network.layers)
        {
            if (!layer.spec.batch_norm)
                continue;

            std::size_t block_size{static_cast<std::size_t>(layer.weights.weights.size() / layer.spec.filters)};

            for (std::size_t i{}; i < static_cast<std::size_t>(layer.spec.filters); ++i)
            {
                float mul = layer.weights.scales[i] / std::sqrt(layer.weights.rolling_variance[i] + 1e-5f);
                for (std::size_t j{}; j < block_size; ++j)
                {
                    std::size_t idx{block_size * i + j};
                    layer.weights.weights[idx] *= mul;
                }
                layer.weights.biases[i] -= layer.weights.rolling_mean[i] * mul;
            }
            
            layer.spec.batch_norm = false;
        }

        for (auto& layer : network.layers)
        {
            if (layer.spec.type != LayerSpec::LayerType::Conv || layer.weights.weights.empty())
                continue;

            const std::size_t filters{static_cast<std::size_t>(layer.spec.filters)};
            const std::size_t window{static_cast<std::size_t>(layer.spec.size) * layer.spec.size};
            const std::size_t channels{layer.weights.weights.size() / (filters * window)};
            const std::vector<float> source(layer.weights.weights.begin(), layer.weights.weights.end());

            for (std::size_t f{}; f < filters; ++f)
            {
                for (std::size_t c{}; c < channels; ++c)
                {
                    for (std::size_t pos{}; pos < window; ++pos)
                    {
                        layer.weights.weights[(f * window + pos) * channels + c] =
                            source[(f * channels + c) * window + pos];
                    }
                }
            }
        }

        for (auto& layer : network.layers)
        {
            const int padded{padded_filters(layer.spec.filters)};
            if (layer.spec.type != LayerSpec::LayerType::Conv || padded == layer.spec.filters)
                continue;
            const std::size_t per_filter{layer.weights.weights.size() / static_cast<std::size_t>(layer.spec.filters)};
            layer.weights.weights.resize(per_filter * padded, 0.0f);
            layer.weights.biases.resize(padded, 0.0f);
            layer.spec.filters = padded;
        }

        return network;
    }

    static bool read_elsewhere(const Network& network, std::size_t layer, std::size_t reader)
    {
        for (std::size_t i{0}; i < network.layers.size(); ++i)
        {
            if (i == reader)
            {
                continue;
            }
            for (int source : network.layers[i].spec.route_layers)
            {
                if (static_cast<std::size_t>(source) == layer)
                {
                    return true;
                }
            }
        }
        return false;
    }

    bool load_scales(Network& network, std::string_view path)
    {
        std::ifstream file{std::string(path)};
        std::size_t index{};
        float scale{};
        std::size_t loaded{0};
        while (file >> index >> scale)
        {
            if (index >= network.outputs.size() || !(scale > 0.0f))
            {
                return false;
            }
            network.outputs[index].scale = scale;
            ++loaded;
        }
        return loaded == network.outputs.size();
    }

    std::string scales_path(std::string_view cfg)
    {
        std::string path{cfg};
        if (path.size() > 4 && path.ends_with(".cfg"))
        {
            path.resize(path.size() - 4);
        }
        return path + ".int8";
    }

    bool fuses_upsample_route(const Network& network, std::size_t layer)
    {
        if (layer + 1 >= network.layers.size()
            || network.layers[layer].spec.type != LayerSpec::LayerType::Upsample
            || network.layers[layer + 1].spec.type != LayerSpec::LayerType::Route)
        {
            return false;
        }
        const LayerSpec& route{network.layers[layer + 1].spec};
        return route.route_groups == 1 && !route.route_layers.empty()
            && static_cast<std::size_t>(route.route_layers[0]) == layer
            && !read_elsewhere(network, layer, layer + 1);
    }

    bool fuses_maxpool(const Network& network, std::size_t layer)
    {
        if (layer + 1 >= network.layers.size()
            || network.layers[layer].spec.type != LayerSpec::LayerType::Conv
            || network.layers[layer + 1].spec.type != LayerSpec::LayerType::Maxpool)
        {
            return false;
        }

        for (const auto& other : network.layers)
        {
            for (int source : other.spec.route_layers)
            {
                if (static_cast<std::size_t>(source) == layer)
                {
                    return false;
                }
            }
        }
        return true;
    }

    static void run_layers(Network& network, Backend& backend, const Tensor& input, bool fuse)
    {
        for (std::size_t i{0}; i < network.layers.size(); ++i)
        {
            const auto& layer{network.layers[i]};
            const Tensor& src{(i == 0) ? input : network.outputs[i - 1]};

            switch(layer.spec.type)
            {
                case LayerSpec::LayerType::Conv:
                {
                    if (fuse && fuses_maxpool(network, i))
                    {
                        backend.conv_maxpool(layer, network.layers[i + 1], src,
                                             network.outputs[i], network.outputs[i + 1]);
                        ++i;
                        break;
                    }
                    backend.conv(layer, src, network.outputs[i]);
                    break;
                }
                case LayerSpec::LayerType::Maxpool:
                {
                    backend.maxpool(layer, src, network.outputs[i]);
                    break;
                }
                case LayerSpec::LayerType::Upsample:
                {
                    if (fuse && fuses_upsample_route(network, i))
                    {
                        std::vector<Tensor> tensors{};
                        for (std::size_t source : network.layers[i + 1].spec.route_layers)
                        {
                            tensors.push_back(network.outputs[source]);
                        }
                        backend.upsample_concat(src, network.outputs[i], layer.spec.stride,
                                                tensors, network.outputs[i + 1]);
                        ++i;
                        break;
                    }
                    backend.upsample(src, network.outputs[i], layer.spec.stride);
                    break;
                }
                case LayerSpec::LayerType::Route:
                {
                    std::vector<Tensor> tensors{};
                    for (std::size_t source : layer.spec.route_layers)
                    {
                        tensors.push_back(network.outputs[source]);
                    }
                    backend.concat(tensors, network.outputs[i]);
                    break;
                }
                case LayerSpec::LayerType::Yolo:
                {
                    backend.yolo(layer, src, network.outputs[i]);
                    break;
                }
            }
        }
    }

    void forward(Network& network, Backend& backend, const Tensor& input, bool fuse)
    {
        backend.run({&network, input.data, fuse}, [&] { run_layers(network, backend, backend.stage(input), fuse); });
    }





}