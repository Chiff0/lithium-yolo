// COCO detections from Darknet itself, for the accuracy comparison (bench/int8).
//
//   darknet_eval <cfg> <weights> <index.tsv> <out.json> <mode> [<input dir>]
//
// index.tsv is what `dump_outputs` writes: n, image path, image width, height, ...
// Modes:
//   letterbox  Darknet loads the image and letterboxes it (the cfg has letter_box=1)
//   stretch    Darknet resizes to the network size without keeping the aspect
//              ratio, which is how the yolov3-tiny weights were trained
//   input      the network is fed <input dir>/<n>.bin (float32 NCHW from
//              `dump_outputs inputs`), the exact tensor lithium and TensorRT get
// Detections use the usual COCO evaluation settings: score > 0.005, per-class NMS
// at IoU 0.45, 100 per image. Written as a COCO results json.
#define DARKNET_INCLUDE_ORIGINAL_API
#include "darknet.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace
{
    struct Detection
    {
        float x, y, w, h, score;
        int cls;
    };

    constexpr int coco_ids[80]{
        1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 27,
        28, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 46, 47, 48, 49, 50, 51, 52, 53,
        54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 67, 70, 72, 73, 74, 75, 76, 77, 78, 79, 80,
        81, 82, 84, 85, 86, 87, 88, 89, 90};
}

int main(int argc, char** argv)
{
    if (argc < 6)
    {
        std::puts("usage: darknet_eval <cfg> <weights> <index.tsv> <out.json> letterbox|stretch|input [<input dir>]");
        return 2;
    }
    const std::string mode{argv[5]};
    if (mode != "letterbox" && mode != "stretch" && mode != "input") { std::puts("mode"); return 2; }
    if (mode == "input" && argc < 7) { std::puts("input dir"); return 2; }

    DarknetNetworkPtr net = load_network_custom(argv[1], argv[2], 0, 1);
    if (!net) { std::puts("load"); return 1; }
    int net_w{}, net_h{}, net_c{};
    darknet_network_dimensions(net, &net_w, &net_h, &net_c);

    std::ifstream index{argv[3]};
    std::ofstream out{argv[4]};
    out << "[";
    bool first{true};
    std::vector<float> input(static_cast<std::size_t>(net_w) * net_h * net_c);

    std::string line;
    long images{0};
    while (std::getline(index, line))
    {
        std::istringstream row{line};
        std::string n, path, w_str, h_str;
        std::getline(row, n, '\t');
        std::getline(row, path, '\t');
        std::getline(row, w_str, '\t');
        std::getline(row, h_str, '\t');
        int image_w{std::atoi(w_str.c_str())}, image_h{std::atoi(h_str.c_str())};

        DarknetImage im{};
        int boxes{0};
        DarknetDetection* dets{nullptr};
        if (mode == "input")
        {
            std::FILE* f = std::fopen((std::string(argv[6]) + "/" + n + ".bin").c_str(), "rb");
            if (!f || std::fread(input.data(), sizeof(float), input.size(), f) != input.size())
            {
                std::fprintf(stderr, "cannot read input %s\n", n.c_str());
                return 1;
            }
            std::fclose(f);
            network_predict_ptr(net, input.data());
            dets = get_network_boxes(net, image_w, image_h, 0.005f, 0.5f, nullptr, 1, &boxes, 1);
        }
        else
        {
            im = load_image_v2(path.c_str(), 0, 0, 3);
            image_w = im.w;
            image_h = im.h;
            if (mode == "letterbox")
            {
                network_predict_image_letterbox(net, im);
                dets = get_network_boxes(net, im.w, im.h, 0.005f, 0.5f, nullptr, 1, &boxes, 1);
            }
            else
            {
                network_predict_image(net, im);
                dets = get_network_boxes(net, im.w, im.h, 0.005f, 0.5f, nullptr, 1, &boxes, 0);
            }
        }
        do_nms_sort(dets, boxes, 80, 0.45f);

        std::vector<Detection> found{};
        for (int i{0}; i < boxes; ++i)
        {
            for (int c{0}; c < 80; ++c)
            {
                if (dets[i].prob[c] > 0.005f)
                {
                    found.push_back({dets[i].bbox.x, dets[i].bbox.y, dets[i].bbox.w, dets[i].bbox.h,
                                     dets[i].prob[c], c});
                }
            }
        }
        std::sort(found.begin(), found.end(), [](const Detection& a, const Detection& b) { return a.score > b.score; });
        if (found.size() > 100) { found.resize(100); }

        const int image_id{std::atoi(path.substr(path.find_last_of('/') + 1).c_str())};
        for (const Detection& d : found)
        {
            // boxes are relative to the image (centre x, y, width, height)
            const double bw{d.w * image_w}, bh{d.h * image_h};
            const double bx{d.x * image_w - bw / 2}, by{d.y * image_h - bh / 2};
            char buf[256];
            std::snprintf(buf, sizeof(buf),
                          "%s{\"image_id\": %d, \"category_id\": %d, \"bbox\": [%.3f, %.3f, %.3f, %.3f], \"score\": %.5f}",
                          first ? "" : ",\n", image_id, coco_ids[d.cls], bx, by, bw, bh, d.score);
            out << buf;
            first = false;
        }
        free_detections(dets, boxes);
        if (mode != "input") { free_image(im); }
        if (++images % 50 == 0) { std::fprintf(stderr, "%ld images\n", images); }
    }
    out << "]\n";
    return 0;
}
