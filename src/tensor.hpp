#pragma once
#include <cstddef>
#include <cstdint>
#include <cmath>

#ifdef LITHIUM_HALF
#include <cuda_fp16.h>
#endif

namespace lithium
{
#if defined(LITHIUM_INT8)
    // INT8 tensors carry their own scale (Tensor::scale, from the calibration
    // file); the network input holds preprocessed pixels in [0, 1]
    using act_t = std::int8_t;
    inline constexpr float input_scale{1.0f / 127.0f};
    inline float to_float(act_t v) { return v * input_scale; }
    inline act_t to_act(float v)
    {
        return static_cast<act_t>(std::fmin(std::fmax(std::nearbyint(v / input_scale), -128.0f), 127.0f));
    }
#elif defined(LITHIUM_HALF)
    using act_t = __half;
    inline constexpr float input_scale{1.0f};
    inline float to_float(act_t v) { return __half2float(v); }
    inline act_t to_act(float v) { return __float2half(v); }
#else
    using act_t = float;
    inline constexpr float input_scale{1.0f};
    inline float to_float(act_t v) { return v; }
    inline act_t to_act(float v) { return v; }
#endif

    struct Tensor
    {
        act_t* data{nullptr};
        int c{}, h{}, w{};
        float scale{1.0f};

        std::size_t index(int channel, int x, int y) const
        {
            return (static_cast<std::size_t>(y) * w + x) * c + channel;
        }
        std::size_t count() const
        {
            return static_cast<std::size_t>(h) * w * c;
        }
    };
}
