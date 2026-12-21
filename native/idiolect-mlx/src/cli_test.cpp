#include "idiolect_mlx.h"

#include <chrono>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

static std::vector<float> load_wav_16k(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return {};
    std::vector<uint8_t> buf((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    if (buf.size() < 44) return {};

    // Find "data" chunk
    size_t pos = 12;
    uint16_t audio_fmt = 1;
    uint16_t bits_per_sample = 16;
    while (pos + 8 <= buf.size()) {
        uint32_t sz = 0;
        std::memcpy(&sz, &buf[pos + 4], 4);
        if (std::memcmp(&buf[pos], "fmt ", 4) == 0 && pos + 24 <= buf.size()) {
            std::memcpy(&audio_fmt, &buf[pos + 8], 2);
            std::memcpy(&bits_per_sample, &buf[pos + 22], 2);
        } else if (std::memcmp(&buf[pos], "data", 4) == 0) {
            size_t data_start = pos + 8;
            size_t data_bytes = std::min<size_t>(sz, buf.size() - data_start);
            std::vector<float> out;
            if (audio_fmt == 3 && bits_per_sample == 32) {
                size_t n = data_bytes / 4;
                out.resize(n);
                std::memcpy(out.data(), &buf[data_start], n * 4);
            } else if (bits_per_sample == 16) {
                size_t n = data_bytes / 2;
                out.resize(n);
                for (size_t i = 0; i < n; ++i) {
                    int16_t s = 0;
                    std::memcpy(&s, &buf[data_start + i * 2], 2);
                    out[i] = static_cast<float>(s) / 32768.0f;
                }
            }
            return out;
        }
        pos += 8 + sz + (sz & 1);
    }
    return {};
}

int main(int argc, char** argv) {
    std::string model_dir = "/Users/leejongmin/Library/Application Support/Idiolect/models/idiolect-asr-0.6b-global-v0.8-8bit";
    auto t0 = std::chrono::steady_clock::now();
    IdiolectMlxEngine* eng = idiolect_mlx_load(model_dir.c_str());
    auto t1 = std::chrono::steady_clock::now();
    if (!eng) {
        std::cerr << "Failed to load native MLX engine!\n";
        return 1;
    }
    double load_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    std::cout << "[Native MLX] Loaded v0.8-8bit + tokenizer in " << load_ms << " ms\n";

    struct Case { const char* wav; const char* sp; const char* label; };
    Case cases[] = {
        {"/Users/leejongmin/code/ldiolect/bench/data/real_self_v1/t01.wav", "mode=clean", "t01 (pron)"},
        {"/Users/leejongmin/code/ldiolect/bench/data/real_self_v1/c01.wav", "mode=clean", "c01 (clean filler)"},
        {"/Users/leejongmin/code/ldiolect/bench/data/real_self_v1/c02.wav", "mode=clean", "c02 (clean self-repair+ITN)"},
        {"/Users/leejongmin/code/ldiolect/bench/data/real_self_v1/v01.wav", "mode=clean | vocab=Supabase, PyTorch, React Query", "v01 (Ko-En vocab)"},
    };

    for (const auto& c : cases) {
        auto pcm = load_wav_16k(c.wav);
        if (pcm.empty()) {
            std::cout << "  [SKIP] missing " << c.wav << "\n";
            continue;
        }
        auto s0 = std::chrono::steady_clock::now();
        char* text = idiolect_mlx_transcribe(eng, pcm.data(), pcm.size(), "Korean", c.sp, 160);
        auto s1 = std::chrono::steady_clock::now();
        double ms = std::chrono::duration<double, std::milli>(s1 - s0).count();
        std::cout << "  [" << c.label << "] (" << ms << " ms): " << (text ? text : "<null>") << "\n";
        idiolect_mlx_free_str(text);
    }

    idiolect_mlx_free(eng);
    return 0;
}
