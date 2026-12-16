// Per-frame timing log shared by every benchmark runner. When the environment
// variable FRAME_LOG names a file, each frame's start time (seconds on the
// monotonic clock, the same clock as Python's time.monotonic()) and duration in
// milliseconds are appended to it, so sweep.py can compute exact latency
// statistics over its measurement window. Without the variable it does nothing.
#pragma once

#include <chrono>
#include <cstdio>
#include <cstdlib>

class FrameLog
{
public:
    FrameLog()
    {
        const char* path{std::getenv("FRAME_LOG")};
        if (path != nullptr && path[0] != '\0')
        {
            file_ = std::fopen(path, "w");
        }
    }
    FrameLog(const FrameLog&) = delete;
    FrameLog& operator=(const FrameLog&) = delete;
    ~FrameLog()
    {
        if (file_ != nullptr) { std::fclose(file_); }
    }

    void add(std::chrono::steady_clock::time_point start, double ms)
    {
        if (file_ == nullptr) { return; }
        const double t{std::chrono::duration<double>(start.time_since_epoch()).count()};
        std::fprintf(file_, "%.6f %.4f\n", t, ms);
    }

    // called once per reported second, so a killed runner loses at most that second
    void flush()
    {
        if (file_ != nullptr) { std::fflush(file_); }
    }

private:
    std::FILE* file_{nullptr};
};
