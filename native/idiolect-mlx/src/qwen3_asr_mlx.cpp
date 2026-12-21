// Zero-Python Native C++20 MLX Inference Engine for Idiolect-ASR (Qwen3-ASR 0.6B 8-bit).
// Directly runs Apple Silicon Metal kernels via libmlx.dylib + mlx.metallib:
//   1. Whisper 128-mel Spectrogram (Slaney mel filterbank + GPU rfft)
//   2. 3-layer Conv2d + Sinusoidal PE + 18-layer AudioEncoder + Projector -> [T, 1024]
//   3. 28-layer 8-bit Qwen3 Decoder (GQA + QK-Norm + RoPE + SwiGLU + KV Cache)
//   4. Native Byte-Level BPE Tokenizer (`vocab.json` + `merges.txt`)

#include "idiolect_mlx.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <memory>
#include <random>
#include <sstream>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "mlx/mlx.h"

namespace mx = mlx::core;

namespace {

// Special token IDs for Qwen3-ASR 0.6B
constexpr int32_t TOK_ENDOFTEXT  = 151643;
constexpr int32_t TOK_IM_START   = 151644;
constexpr int32_t TOK_IM_END     = 151645;
constexpr int32_t TOK_AUDIO_START = 151669;
constexpr int32_t TOK_AUDIO_END   = 151670;
constexpr int32_t TOK_AUDIO_PAD   = 151676;
constexpr int32_t TOK_ASR_TEXT    = 151704;

// Model hyper-parameters (Idiolect-ASR 0.6B Global v0.8 8-bit)
constexpr int AUDIO_MEL_BINS = 128;
constexpr int AUDIO_D_MODEL = 896;
constexpr int AUDIO_HEADS = 14;
constexpr int AUDIO_HEAD_DIM = 64;
constexpr int AUDIO_LAYERS = 18;
constexpr int AUDIO_OUT_DIM = 1024;
constexpr int AUDIO_N_WINDOW = 50;
constexpr int AUDIO_N_WINDOW_INFER = 800;

constexpr int TEXT_HIDDEN = 1024;
constexpr int TEXT_HEADS = 16;
constexpr int TEXT_KV_HEADS = 8;
constexpr int TEXT_HEAD_DIM = 128;
constexpr int TEXT_LAYERS = 28;
constexpr float TEXT_RMS_EPS = 1e-6f;
constexpr float TEXT_ROPE_THETA = 1000000.0f;
constexpr int QUANT_GROUP = 64;
constexpr int QUANT_BITS = 8;

// ---------------------------------------------------------------------------
// Minimal GPT-2 Byte-Level BPE Tokenizer (vocab.json + merges.txt)
// ---------------------------------------------------------------------------
class QwenTokenizer {
public:
    bool load(const std::string& model_dir) {
        init_byte_maps();
        if (!load_vocab_json(model_dir + "/vocab.json")) return false;
        if (!load_merges_txt(model_dir + "/merges.txt")) return false;
        return true;
    }

    std::vector<int32_t> encode_text(const std::string& text) const {
        std::vector<int32_t> out;
        if (text.empty()) return out;

        // Split into simple UTF-8 whitespace/word chunks to keep BPE fast & faithful
        std::vector<std::string> chunks;
        size_t i = 0;
        while (i < text.size()) {
            size_t start = i;
            if (text[i] == '\n') {
                chunks.emplace_back("\n");
                i++;
                continue;
            }
            // Include optional single leading space with following word (GPT-2 BPE convention)
            if (text[i] == ' ' && i + 1 < text.size() && text[i + 1] != ' ' && text[i + 1] != '\n') {
                i++;
            }
            while (i < text.size() && text[i] != ' ' && text[i] != '\n') {
                // Keep ASCII punctuation separate if preceded by letters
                if (i > start + (text[start] == ' ' ? 1 : 0) && is_ascii_punct(text[i])) {
                    break;
                }
                i++;
                if (is_ascii_punct(text[i - 1])) break;
            }
            if (i == start) i++;
            chunks.push_back(text.substr(start, i - start));
        }

        for (const auto& chunk : chunks) {
            auto ids = bpe_encode_chunk(chunk);
            out.insert(out.end(), ids.begin(), ids.end());
        }
        return out;
    }

    std::string decode_tokens(const std::vector<int32_t>& ids) const {
        std::string byte_encoded;
        for (int32_t id : ids) {
            if (id == TOK_IM_END || id == TOK_ENDOFTEXT || id == TOK_IM_START ||
                id == TOK_AUDIO_START || id == TOK_AUDIO_END || id == TOK_AUDIO_PAD ||
                id == TOK_ASR_TEXT) {
                continue;
            }
            auto it = id_to_tok_.find(id);
            if (it != id_to_tok_.end()) {
                byte_encoded += it->second;
            }
        }
        return decode_byte_unicode(byte_encoded);
    }

private:
    std::string byte_to_unicode_[256];
    std::unordered_map<uint32_t, uint8_t> unicode_to_byte_;
    std::unordered_map<std::string, int32_t> tok_to_id_;
    std::unordered_map<int32_t, std::string> id_to_tok_;
    std::unordered_map<std::string, int32_t> bpe_ranks_;

    static bool is_ascii_punct(char c) {
        return (c >= '!' && c <= '/') || (c >= ':' && c <= '@') ||
               (c >= '[' && c <= '`') || (c >= '{' && c <= '~');
    }

    static std::string utf8_encode_cp(uint32_t cp) {
        std::string s;
        if (cp < 0x80) {
            s.push_back(static_cast<char>(cp));
        } else if (cp < 0x800) {
            s.push_back(static_cast<char>(0xC0 | (cp >> 6)));
            s.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        } else if (cp < 0x10000) {
            s.push_back(static_cast<char>(0xE0 | (cp >> 12)));
            s.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
            s.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        } else {
            s.push_back(static_cast<char>(0xF0 | (cp >> 18)));
            s.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
            s.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
            s.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        }
        return s;
    }

    void init_byte_maps() {
        bool direct[256] = {};
        for (int b = 33; b <= 126; ++b) direct[b] = true;
        for (int b = 161; b <= 172; ++b) direct[b] = true;
        for (int b = 174; b <= 255; ++b) direct[b] = true;
        uint32_t extra = 0;
        for (int b = 0; b < 256; ++b) {
            uint32_t cp = direct[b] ? static_cast<uint32_t>(b) : (256u + extra++);
            byte_to_unicode_[b] = utf8_encode_cp(cp);
            unicode_to_byte_[cp] = static_cast<uint8_t>(b);
        }
    }

    std::string decode_byte_unicode(const std::string& s) const {
        std::string out;
        out.reserve(s.size());
        size_t i = 0;
        while (i < s.size()) {
            unsigned char c = static_cast<unsigned char>(s[i]);
            uint32_t cp = 0;
            size_t len = 1;
            if ((c & 0x80) == 0) {
                cp = c;
            } else if ((c & 0xE0) == 0xC0 && i + 1 < s.size()) {
                cp = ((c & 0x1F) << 6) | (static_cast<unsigned char>(s[i + 1]) & 0x3F);
                len = 2;
            } else if ((c & 0xF0) == 0xE0 && i + 2 < s.size()) {
                cp = ((c & 0x0F) << 12) | ((static_cast<unsigned char>(s[i + 1]) & 0x3F) << 6) |
                     (static_cast<unsigned char>(s[i + 2]) & 0x3F);
                len = 3;
            } else if ((c & 0xF8) == 0xF0 && i + 3 < s.size()) {
                cp = ((c & 0x07) << 18) | ((static_cast<unsigned char>(s[i + 1]) & 0x3F) << 12) |
                     ((static_cast<unsigned char>(s[i + 2]) & 0x3F) << 6) |
                     (static_cast<unsigned char>(s[i + 3]) & 0x3F);
                len = 4;
            }
            auto it = unicode_to_byte_.find(cp);
            if (it != unicode_to_byte_.end()) {
                out.push_back(static_cast<char>(it->second));
            } else {
                out.append(s, i, len);
            }
            i += len;
        }
        return out;
    }

    static bool parse_json_string(const std::string& s, size_t& pos, std::string& out) {
        if (pos >= s.size() || s[pos] != '"') return false;
        pos++;
        out.clear();
        while (pos < s.size()) {
            char c = s[pos++];
            if (c == '"') return true;
            if (c == '\\' && pos < s.size()) {
                char e = s[pos++];
                switch (e) {
                    case '"': out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/': out.push_back('/'); break;
                    case 'b': out.push_back('\b'); break;
                    case 'f': out.push_back('\f'); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    case 'u': {
                        if (pos + 4 <= s.size()) {
                            uint32_t cp = static_cast<uint32_t>(std::stoul(s.substr(pos, 4), nullptr, 16));
                            pos += 4;
                            out += utf8_encode_cp(cp);
                        }
                        break;
                    }
                    default: out.push_back(e); break;
                }
            } else {
                out.push_back(c);
            }
        }
        return false;
    }

    bool load_vocab_json(const std::string& path) {
        std::ifstream f(path);
        if (!f) return false;
        std::ostringstream ss;
        ss << f.rdbuf();
        std::string data = ss.str();

        tok_to_id_.reserve(160000);
        id_to_tok_.reserve(160000);

        size_t pos = 0;
        while (pos < data.size() && data[pos] != '{') pos++;
        if (pos >= data.size()) return false;
        pos++;

        std::string key;
        while (pos < data.size()) {
            while (pos < data.size() && (data[pos] == ' ' || data[pos] == '\n' || data[pos] == '\r' || data[pos] == '\t' || data[pos] == ',')) pos++;
            if (pos >= data.size() || data[pos] == '}') break;
            if (!parse_json_string(data, pos, key)) break;
            while (pos < data.size() && data[pos] != ':') pos++;
            if (pos >= data.size()) break;
            pos++;
            while (pos < data.size() && (data[pos] == ' ' || data[pos] == '\t')) pos++;
            size_t num_start = pos;
            while (pos < data.size() && (data[pos] >= '0' && data[pos] <= '9')) pos++;
            if (pos > num_start) {
                int32_t id = std::stoi(data.substr(num_start, pos - num_start));
                tok_to_id_[key] = id;
                id_to_tok_[id] = key;
            }
        }
        return !tok_to_id_.empty();
    }

    bool load_merges_txt(const std::string& path) {
        std::ifstream f(path);
        if (!f) return false;
        std::string line;
        int32_t rank = 0;
        bpe_ranks_.reserve(160000);
        while (std::getline(f, line)) {
            if (line.empty() || line[0] == '#') continue;
            if (!line.empty() && line.back() == '\r') line.pop_back();
            bpe_ranks_[line] = rank++;
        }
        return true;
    }

    std::vector<int32_t> bpe_encode_chunk(const std::string& chunk) const {
        std::vector<std::string> word;
        word.reserve(chunk.size());
        for (unsigned char b : chunk) {
            word.push_back(byte_to_unicode_[b]);
        }

        while (word.size() > 1) {
            int32_t best_rank = std::numeric_limits<int32_t>::max();
            size_t best_idx = std::string::npos;
            for (size_t i = 0; i + 1 < word.size(); ++i) {
                std::string pair = word[i] + " " + word[i + 1];
                auto it = bpe_ranks_.find(pair);
                if (it != bpe_ranks_.end() && it->second < best_rank) {
                    best_rank = it->second;
                    best_idx = i;
                }
            }
            if (best_idx == std::string::npos) break;
            std::string merged = word[best_idx] + word[best_idx + 1];
            std::vector<std::string> next;
            next.reserve(word.size());
            size_t i = 0;
            while (i < word.size()) {
                if (i + 1 < word.size() && word[i] == word[best_idx] && word[i + 1] == word[best_idx + 1]) {
                    next.push_back(merged);
                    i += 2;
                } else {
                    next.push_back(word[i]);
                    i++;
                }
            }
            word = std::move(next);
        }

        std::vector<int32_t> ids;
        ids.reserve(word.size());
        for (const auto& tok : word) {
            auto it = tok_to_id_.find(tok);
            if (it != tok_to_id_.end()) {
                ids.push_back(it->second);
            }
        }
        return ids;
    }
};

// ---------------------------------------------------------------------------
// Whisper 128-Mel Spectrogram (Slaney scale, n_fft=400, hop=160, 16kHz)
// ---------------------------------------------------------------------------
mx::array build_slaney_mel_filters(int sr = 16000, int n_fft = 400, int n_mels = 128) {
    const int n_freqs = n_fft / 2 + 1; // 201
    auto hz_to_mel = [](double hz) -> double {
        const double f_sp = 200.0 / 3.0;
        const double min_log_hz = 1000.0;
        const double min_log_mel = min_log_hz / f_sp;
        const double logstep = std::log(6.4) / 27.0;
        if (hz >= min_log_hz) return min_log_mel + std::log(hz / min_log_hz) / logstep;
        return hz / f_sp;
    };
    auto mel_to_hz = [](double mel) -> double {
        const double f_sp = 200.0 / 3.0;
        const double min_log_hz = 1000.0;
        const double min_log_mel = min_log_hz / f_sp;
        const double logstep = std::log(6.4) / 27.0;
        if (mel >= min_log_mel) return min_log_hz * std::exp(logstep * (mel - min_log_mel));
        return f_sp * mel;
    };

    double mel_min = hz_to_mel(0.0);
    double mel_max = hz_to_mel(sr / 2.0);
    std::vector<double> mel_pts(n_mels + 2);
    for (int i = 0; i < n_mels + 2; ++i) {
        mel_pts[i] = mel_to_hz(mel_min + (mel_max - mel_min) * i / (n_mels + 1));
    }
    std::vector<double> fft_freqs(n_freqs);
    for (int i = 0; i < n_freqs; ++i) {
        fft_freqs[i] = (static_cast<double>(sr) / 2.0) * i / (n_freqs - 1);
    }

    // [n_freqs, n_mels]
    std::vector<float> fb(n_freqs * n_mels, 0.0f);
    for (int m = 0; m < n_mels; ++m) {
        double f_left = mel_pts[m];
        double f_center = mel_pts[m + 1];
        double f_right = mel_pts[m + 2];
        double enorm = 2.0 / (f_right - f_left);
        for (int k = 0; k < n_freqs; ++k) {
            double f = fft_freqs[k];
            double w = 0.0;
            if (f >= f_left && f <= f_center && f_center > f_left) {
                w = (f - f_left) / (f_center - f_left);
            } else if (f > f_center && f <= f_right && f_right > f_center) {
                w = (f_right - f) / (f_right - f_center);
            }
            fb[k * n_mels + m] = static_cast<float>(w * enorm);
        }
    }
    return mx::array(fb.data(), {n_freqs, n_mels}, mx::float32);
}

mx::array build_hann_window(int n_fft = 400) {
    std::vector<float> win(n_fft);
    constexpr double pi = 3.14159265358979323846;
    for (int i = 0; i < n_fft; ++i) {
        win[i] = static_cast<float>(0.5 - 0.5 * std::cos(2.0 * pi * i / n_fft));
    }
    return mx::array(win.data(), {n_fft}, mx::float32);
}

// Compute Whisper 128-mel spectrogram: returns [128, T_frames] float32
mx::array compute_mel_spectrogram(
    const float* pcm,
    size_t n_samples,
    const mx::array& mel_filters,
    const mx::array& hann_win
) {
    const int n_fft = 400;
    const int hop = 160;
    const int pad = n_fft / 2;

    // Ensure minimum 0.5s padding for very short clips
    size_t min_len = 8000;
    std::vector<float> wav(std::max(n_samples, min_len), 0.0f);
    if (n_samples > 0) std::memcpy(wav.data(), pcm, n_samples * sizeof(float));

    // Reflect padding on both ends (matching torch.stft / WhisperFeatureExtractor)
    std::vector<float> padded(wav.size() + 2 * pad);
    for (int i = 0; i < pad; ++i) {
        size_t idx = std::min(wav.size() - 1, static_cast<size_t>(pad - i));
        padded[i] = wav[idx];
    }
    std::memcpy(padded.data() + pad, wav.data(), wav.size() * sizeof(float));
    for (int i = 0; i < pad; ++i) {
        size_t idx = wav.size() > static_cast<size_t>(i + 2) ? (wav.size() - 2 - i) : 0;
        padded[pad + wav.size() + i] = wav[idx];
    }

    int n_frames = static_cast<int>((padded.size() - n_fft) / hop) + 1;
    // Whisper drops the last frame (stft[..., :-1])
    if (n_frames > 1) n_frames -= 1;

    std::vector<float> frames(static_cast<size_t>(n_frames) * n_fft);
    for (int f = 0; f < n_frames; ++f) {
        std::memcpy(frames.data() + static_cast<size_t>(f) * n_fft, padded.data() + f * hop, n_fft * sizeof(float));
    }

    auto x = mx::array(frames.data(), {n_frames, n_fft}, mx::float32);
    x = x * hann_win;
    auto spec = mx::fft::rfft(x, n_fft, -1); // [n_frames, 201] complex64
    auto mag = mx::abs(spec);
    auto power = mag * mag; // [n_frames, 201]
    auto mel = mx::matmul(power, mel_filters); // [n_frames, 128]
    auto log_mel = mx::log10(mx::maximum(mel, mx::array(1e-10f)));
    auto max_val = mx::max(log_mel);
    log_mel = mx::maximum(log_mel, max_val - mx::array(8.0f));
    log_mel = (log_mel + mx::array(4.0f)) / mx::array(4.0f);
    return mx::transpose(log_mel, {1, 0}); // [128, n_frames]
}

inline int floor_div_py(int a, int b) {
    int q = a / b;
    int r = a % b;
    if (r != 0 && ((r < 0) != (b < 0))) q -= 1;
    return q;
}

inline int get_feat_extract_output_len(int input_len) {
    int leave = input_len % 100;
    int feat = floor_div_py(leave - 1, 2) + 1;
    return floor_div_py(floor_div_py(feat - 1, 2), 2) + 1 + (input_len / 100) * 13;
}

inline mx::array gelu(const mx::array& x) {
    // Exact GELU: 0.5 * x * (1 + erf(x / sqrt(2)))
    return mx::array(0.5f, x.dtype()) * x *
           (mx::array(1.0f, x.dtype()) + mx::erf(x * mx::array(0.7071067811865475f, x.dtype())));
}

inline mx::array silu(const mx::array& x) {
    return x * mx::sigmoid(x);
}

inline mx::array linear_bf16(const mx::array& x, const mx::array& w, const mx::array* b = nullptr) {
    auto y = mx::matmul(x, mx::transpose(w));
    return b ? (y + *b) : y;
}

inline mx::array qlinear(
    const mx::array& x,
    const mx::array& w,
    const mx::array& s,
    const mx::array& b
) {
    return mx::quantized_matmul(x, w, s, b, true, QUANT_GROUP, QUANT_BITS);
}

} // namespace

struct IdiolectMlxEngine {
    std::unordered_map<std::string, mx::array> W;
    std::unordered_map<std::string, mx::array> lora_W;
    float lora_scale = 1.0f;
    std::string active_lora_path;
    std::unordered_map<std::string, mx::array> personal_lora_W;
    float personal_lora_scale = 1.0f;
    std::string active_personal_lora_path;
    std::unordered_map<std::string, mx::array> personal_audio_ln_W;
    std::string active_personal_audio_ln_path;
    std::atomic<bool> cancel_train{false};
    std::atomic<int32_t> train_step{0};
    std::atomic<int32_t> train_total{0};
    QwenTokenizer tokenizer;
    mx::array mel_filters = mx::array(0.0f);
    mx::array hann_win = mx::array(0.0f);
    mx::array sin_pos_emb = mx::array(0.0f);

    const mx::array& get(const std::string& k) const {
        return W.at(k);
    }

    const mx::array& get_audio_ln(const std::string& k) const {
        auto it = personal_audio_ln_W.find(k);
        if (it != personal_audio_ln_W.end()) return it->second;
        return W.at(k);
    }

    bool set_personal_audio_ln(const std::string& path) {
        if (path.empty()) {
            personal_audio_ln_W.clear();
            active_personal_audio_ln_path.clear();
            return true;
        }
        if (path == active_personal_audio_ln_path && !personal_audio_ln_W.empty()) {
            return true;
        }
        auto [arrays, meta] = mx::load_safetensors(path);
        std::unordered_map<std::string, mx::array> next;
        next.reserve(arrays.size());
        for (auto& [k, arr] : arrays) {
            std::string key = k;
            if (key.rfind("thinker.", 0) == 0) {
                key = key.substr(8);
            }
            if (key.rfind("layers.", 0) == 0 || key.rfind("ln_post.", 0) == 0) {
                key = "audio_tower." + key;
            }
            auto bf = mx::astype(arr, mx::bfloat16);
            mx::eval(bf);
            next.emplace(std::move(key), std::move(bf));
        }
        if (next.empty()) return false;
        personal_audio_ln_W = std::move(next);
        active_personal_audio_ln_path = path;
        return true;
    }

    static bool load_lora_map(
        const std::string& path,
        std::unordered_map<std::string, mx::array>& out_map
    ) {
        auto [arrays, meta] = mx::load_safetensors(path);
        std::unordered_map<std::string, mx::array> next;
        next.reserve(arrays.size());
        for (auto& [k, arr] : arrays) {
            std::string key = k;
            if (key.rfind("thinker.", 0) == 0) {
                key = key.substr(8);
            }
            if (key.rfind("layers.", 0) == 0) {
                key = "model." + key;
            }
            auto bf = mx::astype(arr, mx::bfloat16);
            mx::eval(bf);
            next.emplace(std::move(key), std::move(bf));
        }
        out_map = std::move(next);
        return !out_map.empty();
    }

    bool set_lora(const std::string& path, float scale) {
        if (path.empty()) {
            lora_W.clear();
            active_lora_path.clear();
            lora_scale = 1.0f;
            return true;
        }
        if (path == active_lora_path && std::abs(scale - lora_scale) < 1e-6f && !lora_W.empty()) {
            return true;
        }
        if (!load_lora_map(path, lora_W)) {
            return false;
        }
        lora_scale = scale;
        active_lora_path = path;
        return true;
    }

    bool set_personal_lora(const std::string& path, float scale) {
        if (path.empty()) {
            personal_lora_W.clear();
            active_personal_lora_path.clear();
            personal_lora_scale = 1.0f;
            return true;
        }
        if (path == active_personal_lora_path && std::abs(scale - personal_lora_scale) < 1e-6f && !personal_lora_W.empty()) {
            return true;
        }
        if (!load_lora_map(path, personal_lora_W)) {
            return false;
        }
        personal_lora_scale = scale;
        active_personal_lora_path = path;
        return true;
    }

    mx::array qlinear_lora(const mx::array& x, const std::string& key) const {
        auto y = qlinear(x, get(key + ".weight"), get(key + ".scales"), get(key + ".biases"));
        if (!lora_W.empty()) {
            auto it_a = lora_W.find(key + ".lora_a");
            auto it_b = lora_W.find(key + ".lora_b");
            if (it_a != lora_W.end() && it_b != lora_W.end()) {
                auto delta = mx::matmul(mx::matmul(x, it_a->second), it_b->second);
                if (lora_scale != 1.0f) {
                    delta = delta * mx::array(lora_scale, delta.dtype());
                }
                y = y + delta;
            }
        }
        if (!personal_lora_W.empty()) {
            auto it_a = personal_lora_W.find(key + ".lora_a");
            auto it_b = personal_lora_W.find(key + ".lora_b");
            if (it_a != personal_lora_W.end() && it_b != personal_lora_W.end()) {
                auto delta = mx::matmul(mx::matmul(x, it_a->second), it_b->second);
                if (personal_lora_scale != 1.0f) {
                    delta = delta * mx::array(personal_lora_scale, delta.dtype());
                }
                y = y + delta;
            }
        }
        return y;
    }

    void init_sinusoidal_pos(int max_len = 1500, int channels = AUDIO_D_MODEL) {
        int half = channels / 2;
        double log_inc = std::log(10000.0) / (half - 1);
        std::vector<float> emb(static_cast<size_t>(max_len) * channels);
        for (int p = 0; p < max_len; ++p) {
            for (int c = 0; c < half; ++c) {
                double inv_ts = std::exp(-log_inc * c);
                double angle = p * inv_ts;
                emb[p * channels + c] = static_cast<float>(std::sin(angle));
                emb[p * channels + half + c] = static_cast<float>(std::cos(angle));
            }
        }
        sin_pos_emb = mx::array(emb.data(), {max_len, channels}, mx::float32);
        mx::eval(sin_pos_emb);
    }

    // Pre-encoder Conv2d + conv_out + sinusoidal PE: 16kHz PCM -> [seq_len, 896] float32 (`h0`)
    mx::array extract_conv_h0(const float* pcm, size_t n_samples, int* out_window_after = nullptr) const {
        auto mel = compute_mel_spectrogram(pcm, n_samples, mel_filters, hann_win); // [128, T]
        int feat_len = mel.shape(1);
        int chunk_size = AUDIO_N_WINDOW * 2; // 100
        int num_chunks = (feat_len + chunk_size - 1) / chunk_size;

        std::vector<int> chunk_lens;
        std::vector<mx::array> chunks;
        int max_chunk_len = 0;
        int pos = 0;
        for (int j = 0; j < num_chunks; ++j) {
            int clen = (j == num_chunks - 1) ? (feat_len - pos) : chunk_size;
            chunk_lens.push_back(clen);
            max_chunk_len = std::max(max_chunk_len, clen);
            chunks.push_back(mx::slice(mel, {0, pos}, {AUDIO_MEL_BINS, pos + clen}));
            pos += clen;
        }

        std::vector<mx::array> padded_chunks;
        for (int j = 0; j < num_chunks; ++j) {
            if (chunk_lens[j] < max_chunk_len) {
                padded_chunks.push_back(mx::pad(chunks[j], {{0, 0}, {0, max_chunk_len - chunk_lens[j]}}));
            } else {
                padded_chunks.push_back(chunks[j]);
            }
        }
        auto x = mx::stack(padded_chunks, 0); // [B, 128, max_chunk_len] float32 (matching mlx_audio)
        x = mx::expand_dims(x, -1); // [B, 128, T_c, 1] (NHWC for mx::conv2d)

        // 3x Conv2d(k=3, s=2, p=1) + GELU
        x = gelu(mx::conv2d(x, get("audio_tower.conv2d1.weight"), {2, 2}, {1, 1}) + get("audio_tower.conv2d1.bias"));
        x = gelu(mx::conv2d(x, get("audio_tower.conv2d2.weight"), {2, 2}, {1, 1}) + get("audio_tower.conv2d2.bias"));
        x = gelu(mx::conv2d(x, get("audio_tower.conv2d3.weight"), {2, 2}, {1, 1}) + get("audio_tower.conv2d3.bias"));

        int B = x.shape(0), F = x.shape(1), T_c = x.shape(2), C = x.shape(3);
        x = mx::reshape(mx::transpose(x, {0, 2, 3, 1}), {B, T_c, C * F});
        x = linear_bf16(x, get("audio_tower.conv_out.weight"));

        auto pe = mx::slice(sin_pos_emb, {0, 0}, {T_c, AUDIO_D_MODEL});
        x = x + mx::expand_dims(pe, 0);

        std::vector<mx::array> hidden_parts;
        int max_after_cnn = 0;
        for (int j = 0; j < num_chunks; ++j) {
            int vlen = get_feat_extract_output_len(chunk_lens[j]);
            max_after_cnn = std::max(max_after_cnn, vlen);
            auto slice_j = mx::slice(x, {j, 0, 0}, {j + 1, vlen, AUDIO_D_MODEL});
            hidden_parts.push_back(mx::squeeze(slice_j, 0));
        }
        if (out_window_after) {
            *out_window_after = max_after_cnn * (AUDIO_N_WINDOW_INFER / (AUDIO_N_WINDOW * 2));
        }
        return mx::concatenate(hidden_parts, 0); // [seq_len, 896]
    }

    static mx::array build_audio_block_mask(int seq_len, int window_after) {
        int win = window_after > 0 ? window_after : 104;
        std::vector<float> mask_data(static_cast<size_t>(seq_len) * seq_len, -1e9f);
        for (int s = 0; s < seq_len; s += win) {
            int e = std::min(seq_len, s + win);
            for (int r = s; r < e; ++r) {
                for (int c = s; c < e; ++c) {
                    mask_data[static_cast<size_t>(r) * seq_len + c] = 0.0f;
                }
            }
        }
        return mx::array(mask_data.data(), {1, 1, seq_len, seq_len}, mx::float32);
    }

    // 18-layer AudioEncoder from `h0` ([seq_len, 896]) -> [seq_len, 1024] bfloat16.
    // When `ln_override` is non-null (74 params: 18*(sa_w, sa_b, fn_w, fn_b) + ln_post_w/b), uses those params differentiably.
    mx::array encode_from_h0(
        const mx::array& h0,
        int window_after = 104,
        const std::vector<mx::array>* ln_override = nullptr
    ) const {
        int seq_len = h0.shape(0);
        auto mask = build_audio_block_mask(seq_len, window_after);
        auto h = mx::expand_dims(h0, 0); // [1, seq_len, 896]
        const float attn_scale = 1.0f / std::sqrt(static_cast<float>(AUDIO_HEAD_DIM));

        for (int l = 0; l < AUDIO_LAYERS; ++l) {
            std::string pfx = "audio_tower.layers." + std::to_string(l) + ".";
            auto res = h;
            mx::array hn = ln_override
                ? mx::fast::layer_norm(h, mx::astype((*ln_override)[l * 4 + 0], mx::bfloat16), mx::astype((*ln_override)[l * 4 + 1], mx::bfloat16), 1e-5f)
                : mx::fast::layer_norm(h, get_audio_ln(pfx + "self_attn_layer_norm.weight"), get_audio_ln(pfx + "self_attn_layer_norm.bias"), 1e-5f);
            auto q = linear_bf16(hn, get(pfx + "self_attn.q_proj.weight"), &get(pfx + "self_attn.q_proj.bias"));
            auto k = linear_bf16(hn, get(pfx + "self_attn.k_proj.weight"), &get(pfx + "self_attn.k_proj.bias"));
            auto v = linear_bf16(hn, get(pfx + "self_attn.v_proj.weight"), &get(pfx + "self_attn.v_proj.bias"));

            q = mx::transpose(mx::reshape(q, {1, seq_len, AUDIO_HEADS, AUDIO_HEAD_DIM}), {0, 2, 1, 3});
            k = mx::transpose(mx::reshape(k, {1, seq_len, AUDIO_HEADS, AUDIO_HEAD_DIM}), {0, 2, 1, 3});
            v = mx::transpose(mx::reshape(v, {1, seq_len, AUDIO_HEADS, AUDIO_HEAD_DIM}), {0, 2, 1, 3});

            auto attn = mx::fast::scaled_dot_product_attention(q, k, v, attn_scale, -1, "", mask);
            attn = mx::reshape(mx::transpose(attn, {0, 2, 1, 3}), {1, seq_len, AUDIO_D_MODEL});
            attn = linear_bf16(attn, get(pfx + "self_attn.out_proj.weight"), &get(pfx + "self_attn.out_proj.bias"));
            h = res + attn;

            res = h;
            hn = ln_override
                ? mx::fast::layer_norm(h, mx::astype((*ln_override)[l * 4 + 2], mx::bfloat16), mx::astype((*ln_override)[l * 4 + 3], mx::bfloat16), 1e-5f)
                : mx::fast::layer_norm(h, get_audio_ln(pfx + "final_layer_norm.weight"), get_audio_ln(pfx + "final_layer_norm.bias"), 1e-5f);
            auto ff = gelu(linear_bf16(hn, get(pfx + "fc1.weight"), &get(pfx + "fc1.bias")));
            ff = linear_bf16(ff, get(pfx + "fc2.weight"), &get(pfx + "fc2.bias"));
            h = res + ff;
        }

        h = mx::squeeze(h, 0);
        h = ln_override
            ? mx::fast::layer_norm(h, mx::astype((*ln_override)[AUDIO_LAYERS * 4 + 0], mx::bfloat16), mx::astype((*ln_override)[AUDIO_LAYERS * 4 + 1], mx::bfloat16), 1e-5f)
            : mx::fast::layer_norm(h, get_audio_ln("audio_tower.ln_post.weight"), get_audio_ln("audio_tower.ln_post.bias"), 1e-5f);
        h = gelu(linear_bf16(h, get("audio_tower.proj1.weight"), &get("audio_tower.proj1.bias")));
        h = linear_bf16(h, get("audio_tower.proj2.weight"), &get("audio_tower.proj2.bias"));
        return mx::astype(h, mx::bfloat16); // [seq_len, 1024] bfloat16
    }

    // AudioEncoder: 16kHz PCM -> [T_out, 1024] bfloat16 on GPU
    mx::array encode_audio_gpu(const float* pcm, size_t n_samples) const {
        int win_after = 104;
        auto h0 = extract_conv_h0(pcm, n_samples, &win_after);
        auto af = encode_from_h0(h0, win_after, nullptr);
        mx::eval(af);
        return af;
    }

    mx::array embed_lookup(const std::vector<int32_t>& ids) const {
        auto id_arr = mx::array(ids.data(), {static_cast<int>(ids.size())}, mx::int32);
        auto ew = mx::take(get("model.embed_tokens.weight"), id_arr, 0);
        auto es = mx::take(get("model.embed_tokens.scales"), id_arr, 0);
        auto eb = mx::take(get("model.embed_tokens.biases"), id_arr, 0);
        return mx::expand_dims(mx::dequantize(ew, es, eb, QUANT_GROUP, QUANT_BITS), 0); // [1, L, 1024]
    }

    std::vector<int32_t> build_prompt_ids(int num_audio_tokens, const std::string& language, const std::string& sys_prompt) const {
        std::vector<int32_t> ids;
        ids.reserve(num_audio_tokens + 64);

        auto push_text = [&](const std::string& s) {
            auto t = tokenizer.encode_text(s);
            ids.insert(ids.end(), t.begin(), t.end());
        };

        // <|im_start|>system\n{system_content}<|im_end|>\n
        ids.push_back(TOK_IM_START);
        push_text("system\n");
        if (!sys_prompt.empty()) {
            push_text(sys_prompt + "\n");
        }
        ids.push_back(TOK_IM_END);
        push_text("\n");

        // <|im_start|>user\n<|audio_start|><|audio_pad|>*N<|audio_end|><|im_end|>\n
        ids.push_back(TOK_IM_START);
        push_text("user\n");
        ids.push_back(TOK_AUDIO_START);
        for (int i = 0; i < num_audio_tokens; ++i) ids.push_back(TOK_AUDIO_PAD);
        ids.push_back(TOK_AUDIO_END);
        ids.push_back(TOK_IM_END);
        push_text("\n");

        // <|im_start|>assistant\nlanguage {lang}<asr_text>
        ids.push_back(TOK_IM_START);
        push_text("assistant\n");
        if (!language.empty()) {
            push_text("language " + language);
            ids.push_back(TOK_ASR_TEXT);
        }
        return ids;
    }

    // 28-layer 8-bit Qwen3 Decoder step with KV Cache
    mx::array decoder_forward(
        const mx::array& inputs_embeds,
        std::vector<mx::array>& k_cache,
        std::vector<mx::array>& v_cache,
        int offset
    ) const {
        auto h = inputs_embeds;
        int L = h.shape(1);
        const float attn_scale = 1.0f / std::sqrt(static_cast<float>(TEXT_HEAD_DIM));
        std::string mask_mode = (L > 1) ? "causal" : "";

        for (int l = 0; l < TEXT_LAYERS; ++l) {
            std::string pfx = "model.layers." + std::to_string(l) + ".";
            auto res = h;
            auto hn = mx::fast::rms_norm(h, get(pfx + "input_layernorm.weight"), TEXT_RMS_EPS);

            auto q = qlinear_lora(hn, pfx + "self_attn.q_proj");
            auto k = qlinear_lora(hn, pfx + "self_attn.k_proj");
            auto v = qlinear_lora(hn, pfx + "self_attn.v_proj");

            q = mx::reshape(q, {1, L, TEXT_HEADS, TEXT_HEAD_DIM});
            k = mx::reshape(k, {1, L, TEXT_KV_HEADS, TEXT_HEAD_DIM});
            v = mx::reshape(v, {1, L, TEXT_KV_HEADS, TEXT_HEAD_DIM});

            q = mx::fast::rms_norm(q, get(pfx + "self_attn.q_norm.weight"), TEXT_RMS_EPS);
            k = mx::fast::rms_norm(k, get(pfx + "self_attn.k_norm.weight"), TEXT_RMS_EPS);

            q = mx::transpose(q, {0, 2, 1, 3});
            k = mx::transpose(k, {0, 2, 1, 3});
            v = mx::transpose(v, {0, 2, 1, 3});

            q = mx::fast::rope(q, TEXT_HEAD_DIM, false, TEXT_ROPE_THETA, 1.0f, offset);
            k = mx::fast::rope(k, TEXT_HEAD_DIM, false, TEXT_ROPE_THETA, 1.0f, offset);

            if (offset == 0) {
                k_cache[l] = k;
                v_cache[l] = v;
            } else {
                k_cache[l] = mx::concatenate({k_cache[l], k}, 2);
                v_cache[l] = mx::concatenate({v_cache[l], v}, 2);
            }

            auto attn = mx::fast::scaled_dot_product_attention(q, k_cache[l], v_cache[l], attn_scale, -1, mask_mode);
            attn = mx::reshape(mx::transpose(attn, {0, 2, 1, 3}), {1, L, TEXT_HEADS * TEXT_HEAD_DIM});
            attn = qlinear_lora(attn, pfx + "self_attn.o_proj");
            h = res + attn;

            res = h;
            hn = mx::fast::rms_norm(h, get(pfx + "post_attention_layernorm.weight"), TEXT_RMS_EPS);
            auto gate = qlinear(hn, get(pfx + "mlp.gate_proj.weight"), get(pfx + "mlp.gate_proj.scales"), get(pfx + "mlp.gate_proj.biases"));
            auto up   = qlinear(hn, get(pfx + "mlp.up_proj.weight"),   get(pfx + "mlp.up_proj.scales"),   get(pfx + "mlp.up_proj.biases"));
            auto down = qlinear(silu(gate) * up, get(pfx + "mlp.down_proj.weight"), get(pfx + "mlp.down_proj.scales"), get(pfx + "mlp.down_proj.biases"));
            h = res + down;
        }

        h = mx::fast::rms_norm(h, get("model.norm.weight"), TEXT_RMS_EPS);
        // Only compute logits for the last token
        auto last_h = mx::slice(h, {0, L - 1, 0}, {1, L, TEXT_HIDDEN});
        return qlinear(last_h, get("model.embed_tokens.weight"), get("model.embed_tokens.scales"), get("model.embed_tokens.biases"));
    }

    std::string decode_from_features(
        const mx::array& af_bf16,
        const std::string& language,
        const std::string& sys_prompt,
        int max_tokens
    ) const {
        int n_audio = af_bf16.shape(0);
        auto prompt_ids = build_prompt_ids(n_audio, language, sys_prompt);
        auto embeds = embed_lookup(prompt_ids); // [1, P, 1024]

        // Splice audio features into <|audio_pad|> span
        int audio_start_pos = -1;
        for (size_t i = 0; i < prompt_ids.size(); ++i) {
            if (prompt_ids[i] == TOK_AUDIO_PAD) {
                audio_start_pos = static_cast<int>(i);
                break;
            }
        }
        if (audio_start_pos >= 0) {
            int P = static_cast<int>(prompt_ids.size());
            auto pre = mx::slice(embeds, {0, 0, 0}, {1, audio_start_pos, TEXT_HIDDEN});
            auto mid = mx::expand_dims(af_bf16, 0);
            auto post = mx::slice(embeds, {0, audio_start_pos + n_audio, 0}, {1, P, TEXT_HIDDEN});
            embeds = mx::concatenate({pre, mid, post}, 1);
        }

        std::vector<mx::array> k_cache(TEXT_LAYERS, mx::array(0.0f));
        std::vector<mx::array> v_cache(TEXT_LAYERS, mx::array(0.0f));

        auto logits = decoder_forward(embeds, k_cache, v_cache, 0);
        auto next_tok_arr = mx::argmax(mx::squeeze(logits), -1);
        mx::eval(next_tok_arr);

        int effective_max = std::min(max_tokens, std::max(28, n_audio * 2 + 16));
        int offset = static_cast<int>(prompt_ids.size());
        std::vector<int32_t> generated;
        generated.reserve(std::min(effective_max, 256));

        int32_t cur_tok = next_tok_arr.item<int32_t>();

        for (int step = 0; step < effective_max; ++step) {
            if (cur_tok == TOK_IM_END || cur_tok == TOK_ENDOFTEXT) break;
            generated.push_back(cur_tok);

            // Multi-token N-gram loop guard (k = 1..12): halt immediately on 3x consecutive repeat
            // and trim the 2 extra hallucinated copies so decoder loops can never reach the user.
            bool loop_detected = false;
            size_t gn = generated.size();
            size_t max_k = std::min<size_t>(12, gn / 3);
            for (size_t k = 1; k <= max_k; ++k) {
                bool match = true;
                for (size_t j = 0; j < k; ++j) {
                    int32_t a = generated[gn - 3 * k + j];
                    int32_t b = generated[gn - 2 * k + j];
                    int32_t c = generated[gn - k + j];
                    if (a != b || b != c) {
                        match = false;
                        break;
                    }
                }
                if (match) {
                    generated.resize(gn - 2 * k);
                    loop_detected = true;
                    break;
                }
            }
            if (loop_detected) break;

            auto step_emb = embed_lookup({cur_tok});
            logits = decoder_forward(step_emb, k_cache, v_cache, offset);
            next_tok_arr = mx::argmax(mx::squeeze(logits), -1);
            mx::eval(next_tok_arr);
            cur_tok = next_tok_arr.item<int32_t>();
            offset += 1;
        }

        return tokenizer.decode_tokens(generated);
    }

    // -----------------------------------------------------------------------
    // Native On-Device Personal LoRA Training (Upper Layers 18..27, r=4)
    // -----------------------------------------------------------------------
    static constexpr int PERSONAL_LORA_START_LAYER = 18;
    static constexpr int PERSONAL_LORA_RANK = 4;

    struct PrecomputedSample {
        mx::array h_frozen;     // [1, L, 1024] bf16 output after frozen layer 17
        int prompt_len;         // P
        int target_len;         // T
        mx::array target_ids;   // [T] int32
        bool is_anchor;
    };

    // Runs frozen decoder layers [0, PERSONAL_LORA_START_LAYER) once per sample (full causal).
    mx::array run_frozen_prefix(const mx::array& inputs_embeds) const {
        auto h = inputs_embeds;
        int L = h.shape(1);
        const float attn_scale = 1.0f / std::sqrt(static_cast<float>(TEXT_HEAD_DIM));
        for (int l = 0; l < PERSONAL_LORA_START_LAYER; ++l) {
            std::string pfx = "model.layers." + std::to_string(l) + ".";
            auto res = h;
            auto hn = mx::fast::rms_norm(h, get(pfx + "input_layernorm.weight"), TEXT_RMS_EPS);

            auto q = qlinear(hn, get(pfx + "self_attn.q_proj.weight"), get(pfx + "self_attn.q_proj.scales"), get(pfx + "self_attn.q_proj.biases"));
            auto k = qlinear(hn, get(pfx + "self_attn.k_proj.weight"), get(pfx + "self_attn.k_proj.scales"), get(pfx + "self_attn.k_proj.biases"));
            auto v = qlinear(hn, get(pfx + "self_attn.v_proj.weight"), get(pfx + "self_attn.v_proj.scales"), get(pfx + "self_attn.v_proj.biases"));

            q = mx::reshape(q, {1, L, TEXT_HEADS, TEXT_HEAD_DIM});
            k = mx::reshape(k, {1, L, TEXT_KV_HEADS, TEXT_HEAD_DIM});
            v = mx::reshape(v, {1, L, TEXT_KV_HEADS, TEXT_HEAD_DIM});

            q = mx::fast::rms_norm(q, get(pfx + "self_attn.q_norm.weight"), TEXT_RMS_EPS);
            k = mx::fast::rms_norm(k, get(pfx + "self_attn.k_norm.weight"), TEXT_RMS_EPS);

            q = mx::transpose(q, {0, 2, 1, 3});
            k = mx::transpose(k, {0, 2, 1, 3});
            v = mx::transpose(v, {0, 2, 1, 3});

            q = mx::fast::rope(q, TEXT_HEAD_DIM, false, TEXT_ROPE_THETA, 1.0f, 0);
            k = mx::fast::rope(k, TEXT_HEAD_DIM, false, TEXT_ROPE_THETA, 1.0f, 0);

            auto attn = mx::fast::scaled_dot_product_attention(q, k, v, attn_scale, -1, "causal");
            attn = mx::reshape(mx::transpose(attn, {0, 2, 1, 3}), {1, L, TEXT_HEADS * TEXT_HEAD_DIM});
            attn = qlinear(attn, get(pfx + "self_attn.o_proj.weight"), get(pfx + "self_attn.o_proj.scales"), get(pfx + "self_attn.o_proj.biases"));
            h = res + attn;

            res = h;
            hn = mx::fast::rms_norm(h, get(pfx + "post_attention_layernorm.weight"), TEXT_RMS_EPS);
            auto gate = qlinear(hn, get(pfx + "mlp.gate_proj.weight"), get(pfx + "mlp.gate_proj.scales"), get(pfx + "mlp.gate_proj.biases"));
            auto up   = qlinear(hn, get(pfx + "mlp.up_proj.weight"),   get(pfx + "mlp.up_proj.scales"),   get(pfx + "mlp.up_proj.biases"));
            auto down = qlinear(silu(gate) * up, get(pfx + "mlp.down_proj.weight"), get(pfx + "mlp.down_proj.scales"), get(pfx + "mlp.down_proj.biases"));
            h = res + down;
        }
        return h;
    }

    // Differentiable upper-layer forward (layers 18..27 + LM head + cross-entropy loss)
    mx::array upper_loss_for_sample(
        const std::vector<mx::array>& params,
        const PrecomputedSample& s
    ) const {
        auto h = s.h_frozen;
        int L = h.shape(1);
        const float attn_scale = 1.0f / std::sqrt(static_cast<float>(TEXT_HEAD_DIM));

        auto add_lora = [](const mx::array& y, const mx::array& x, const mx::array& a, const mx::array& b) {
            auto delta = mx::matmul(mx::matmul(x, mx::astype(a, mx::bfloat16)), mx::astype(b, mx::bfloat16));
            return y + delta;
        };

        for (int l = PERSONAL_LORA_START_LAYER; l < TEXT_LAYERS; ++l) {
            int base = (l - PERSONAL_LORA_START_LAYER) * 6;
            std::string pfx = "model.layers." + std::to_string(l) + ".";
            auto res = h;
            auto hn = mx::fast::rms_norm(h, get(pfx + "input_layernorm.weight"), TEXT_RMS_EPS);

            auto q = add_lora(
                qlinear(hn, get(pfx + "self_attn.q_proj.weight"), get(pfx + "self_attn.q_proj.scales"), get(pfx + "self_attn.q_proj.biases")),
                hn, params[base + 0], params[base + 1]
            );
            auto k = qlinear(hn, get(pfx + "self_attn.k_proj.weight"), get(pfx + "self_attn.k_proj.scales"), get(pfx + "self_attn.k_proj.biases"));
            auto v = add_lora(
                qlinear(hn, get(pfx + "self_attn.v_proj.weight"), get(pfx + "self_attn.v_proj.scales"), get(pfx + "self_attn.v_proj.biases")),
                hn, params[base + 2], params[base + 3]
            );

            q = mx::reshape(q, {1, L, TEXT_HEADS, TEXT_HEAD_DIM});
            k = mx::reshape(k, {1, L, TEXT_KV_HEADS, TEXT_HEAD_DIM});
            v = mx::reshape(v, {1, L, TEXT_KV_HEADS, TEXT_HEAD_DIM});

            q = mx::fast::rms_norm(q, get(pfx + "self_attn.q_norm.weight"), TEXT_RMS_EPS);
            k = mx::fast::rms_norm(k, get(pfx + "self_attn.k_norm.weight"), TEXT_RMS_EPS);

            q = mx::transpose(q, {0, 2, 1, 3});
            k = mx::transpose(k, {0, 2, 1, 3});
            v = mx::transpose(v, {0, 2, 1, 3});

            q = mx::fast::rope(q, TEXT_HEAD_DIM, false, TEXT_ROPE_THETA, 1.0f, 0);
            k = mx::fast::rope(k, TEXT_HEAD_DIM, false, TEXT_ROPE_THETA, 1.0f, 0);

            auto attn = mx::fast::scaled_dot_product_attention(q, k, v, attn_scale, -1, "causal");
            attn = mx::reshape(mx::transpose(attn, {0, 2, 1, 3}), {1, L, TEXT_HEADS * TEXT_HEAD_DIM});
            attn = add_lora(
                qlinear(attn, get(pfx + "self_attn.o_proj.weight"), get(pfx + "self_attn.o_proj.scales"), get(pfx + "self_attn.o_proj.biases")),
                attn, params[base + 4], params[base + 5]
            );
            h = res + attn;

            res = h;
            hn = mx::fast::rms_norm(h, get(pfx + "post_attention_layernorm.weight"), TEXT_RMS_EPS);
            auto gate = qlinear(hn, get(pfx + "mlp.gate_proj.weight"), get(pfx + "mlp.gate_proj.scales"), get(pfx + "mlp.gate_proj.biases"));
            auto up   = qlinear(hn, get(pfx + "mlp.up_proj.weight"),   get(pfx + "mlp.up_proj.scales"),   get(pfx + "mlp.up_proj.biases"));
            auto down = qlinear(silu(gate) * up, get(pfx + "mlp.down_proj.weight"), get(pfx + "mlp.down_proj.scales"), get(pfx + "mlp.down_proj.biases"));
            h = res + down;
        }

        h = mx::fast::rms_norm(h, get("model.norm.weight"), TEXT_RMS_EPS);
        // Predict target_ids[0..T-1] from positions [P-1 .. P-1+T-1]
        auto h_pred = mx::slice(h, {0, s.prompt_len - 1, 0}, {1, s.prompt_len - 1 + s.target_len, TEXT_HIDDEN});
        auto logits = qlinear(h_pred, get("model.embed_tokens.weight"), get("model.embed_tokens.scales"), get("model.embed_tokens.biases"));
        logits = mx::astype(mx::squeeze(logits, 0), mx::float32); // [T, V]

        auto lse = mx::logsumexp(logits, -1, true);               // [T, 1]
        auto target_logits = mx::take_along_axis(logits, mx::expand_dims(s.target_ids, -1), -1); // [T, 1]
        auto nll = lse - target_logits;
        return mx::mean(nll);
    }

    IdiolectPersonalTrainResult train_personal_lora(
        const IdiolectTrainSample* raw_samples,
        size_t num_samples,
        const std::string& existing_path,
        const std::string& output_path,
        int max_steps,
        float lr
    ) {
        IdiolectPersonalTrainResult res{-2, 0, 0.0f, 0.0f, 0.0f, 0.0f};
        cancel_train.store(false, std::memory_order_relaxed);
        if (!raw_samples || num_samples == 0 || output_path.empty()) {
            return res;
        }
        max_steps = std::clamp(max_steps, 5, 60);
        if (lr <= 0.0f || lr > 1e-2f) lr = 1.2e-4f;

        // 1. Precompute frozen prefix (layers 0..17) for each sample
        std::vector<PrecomputedSample> precomp;
        precomp.reserve(num_samples);
        std::vector<size_t> corr_idx;
        std::vector<size_t> anchor_idx;

        for (size_t i = 0; i < num_samples; ++i) {
            if (cancel_train.load(std::memory_order_relaxed)) {
                res.status = -1;
                return res;
            }
            const auto& rs = raw_samples[i];
            if (!rs.audio_features || rs.num_frames == 0 || !rs.target_text_utf8) continue;
            std::string target_text(rs.target_text_utf8);
            if (target_text.empty()) continue;

            std::string lang = rs.language_utf8 ? rs.language_utf8 : "Korean";
            std::string sp = rs.system_prompt_utf8 ? rs.system_prompt_utf8 : "mode=clean";
            auto prompt_ids = build_prompt_ids(static_cast<int>(rs.num_frames), lang, sp);
            auto target_vec = tokenizer.encode_text(target_text);
            if (target_vec.empty()) continue;
            target_vec.push_back(TOK_IM_END);

            std::vector<int32_t> full_ids;
            full_ids.reserve(prompt_ids.size() + target_vec.size());
            full_ids.insert(full_ids.end(), prompt_ids.begin(), prompt_ids.end());
            full_ids.insert(full_ids.end(), target_vec.begin(), target_vec.end());

            auto embeds = embed_lookup(full_ids); // [1, P+T, 1024]
            auto af_bf16 = mx::astype(
                mx::array(rs.audio_features, {static_cast<int>(rs.num_frames), AUDIO_OUT_DIM}, mx::float32),
                mx::bfloat16
            );

            int audio_start_pos = -1;
            for (size_t p = 0; p < prompt_ids.size(); ++p) {
                if (prompt_ids[p] == TOK_AUDIO_PAD) {
                    audio_start_pos = static_cast<int>(p);
                    break;
                }
            }
            if (audio_start_pos >= 0) {
                int L_full = static_cast<int>(full_ids.size());
                auto pre = mx::slice(embeds, {0, 0, 0}, {1, audio_start_pos, TEXT_HIDDEN});
                auto mid = mx::expand_dims(af_bf16, 0);
                auto post = mx::slice(embeds, {0, audio_start_pos + static_cast<int>(rs.num_frames), 0}, {1, L_full, TEXT_HIDDEN});
                embeds = mx::concatenate({pre, mid, post}, 1);
            }

            auto h_frozen = run_frozen_prefix(embeds);
            mx::eval(h_frozen);
            auto t_arr = mx::array(target_vec.data(), {static_cast<int>(target_vec.size())}, mx::int32);
            mx::eval(t_arr);

            size_t idx = precomp.size();
            precomp.push_back(PrecomputedSample{
                std::move(h_frozen),
                static_cast<int>(prompt_ids.size()),
                static_cast<int>(target_vec.size()),
                std::move(t_arr),
                rs.is_anchor != 0
            });
            if (rs.is_anchor != 0) {
                anchor_idx.push_back(idx);
            } else {
                corr_idx.push_back(idx);
            }
        }

        if (corr_idx.empty()) {
            return res;
        }

        // 2. Initialize or warm-start 60 upper-layer LoRA parameters (layers 18..27, q/v/o, r=4)
        const int num_layers = TEXT_LAYERS - PERSONAL_LORA_START_LAYER;
        const int num_params = num_layers * 6;
        std::vector<std::string> param_keys;
        param_keys.reserve(num_params);
        std::vector<mx::array> params;
        params.reserve(num_params);

        std::unordered_map<std::string, mx::array> warm_map;
        if (!existing_path.empty()) {
            try {
                load_lora_map(existing_path, warm_map);
            } catch (...) {
                warm_map.clear();
            }
        }

        std::mt19937 rng(42);
        auto make_param = [&](const std::string& key, int rows, int cols, bool zero_init) {
            param_keys.push_back(key);
            auto it = warm_map.find(key);
            if (it != warm_map.end() && it->second.ndim() == 2 &&
                it->second.shape(0) == rows && it->second.shape(1) == cols) {
                auto p = mx::astype(it->second, mx::float32);
                mx::eval(p);
                params.push_back(std::move(p));
                return;
            }
            if (zero_init) {
                auto p = mx::zeros({rows, cols}, mx::float32);
                mx::eval(p);
                params.push_back(std::move(p));
            } else {
                float stddev = 0.08f / std::sqrt(static_cast<float>(rows));
                std::normal_distribution<float> dist(0.0f, stddev);
                std::vector<float> buf(static_cast<size_t>(rows) * cols);
                for (float& v : buf) v = dist(rng);
                auto p = mx::array(buf.data(), {rows, cols}, mx::float32);
                mx::eval(p);
                params.push_back(std::move(p));
            }
        };

        const int q_out = TEXT_HEADS * TEXT_HEAD_DIM;     // 2048
        const int v_out = TEXT_KV_HEADS * TEXT_HEAD_DIM;  // 1024
        for (int l = PERSONAL_LORA_START_LAYER; l < TEXT_LAYERS; ++l) {
            std::string pfx = "model.layers." + std::to_string(l) + ".";
            make_param(pfx + "self_attn.q_proj.lora_a", TEXT_HIDDEN, PERSONAL_LORA_RANK, false);
            make_param(pfx + "self_attn.q_proj.lora_b", PERSONAL_LORA_RANK, q_out, true);
            make_param(pfx + "self_attn.v_proj.lora_a", TEXT_HIDDEN, PERSONAL_LORA_RANK, false);
            make_param(pfx + "self_attn.v_proj.lora_b", PERSONAL_LORA_RANK, v_out, true);
            make_param(pfx + "self_attn.o_proj.lora_a", q_out, PERSONAL_LORA_RANK, false);
            make_param(pfx + "self_attn.o_proj.lora_b", PERSONAL_LORA_RANK, TEXT_HIDDEN, true);
        }

        auto eval_group_loss = [&](const std::vector<mx::array>& p_vec, const std::vector<size_t>& idxs) -> float {
            if (idxs.empty()) return 0.0f;
            double sum = 0.0;
            for (size_t idx : idxs) {
                auto l = upper_loss_for_sample(p_vec, precomp[idx]);
                mx::eval(l);
                sum += static_cast<double>(l.item<float>());
            }
            return static_cast<float>(sum / static_cast<double>(idxs.size()));
        };

        // 3. Measure baseline losses before training
        res.corr_loss_before = eval_group_loss(params, corr_idx);
        res.anchor_loss_before = eval_group_loss(params, anchor_idx);

        // 4. AdamW optimization loop with 70/30 correction/anchor replay mix + instant preemption
        std::vector<mx::array> m_state;
        std::vector<mx::array> v_state;
        m_state.reserve(num_params);
        v_state.reserve(num_params);
        for (const auto& p : params) {
            m_state.push_back(mx::zeros_like(p));
            v_state.push_back(mx::zeros_like(p));
        }

        std::vector<int> argnums(num_params);
        for (int i = 0; i < num_params; ++i) argnums[i] = i;

        const float beta1 = 0.9f;
        const float beta2 = 0.999f;
        const float eps = 1e-8f;
        const float weight_decay = 0.02f;
        const float max_grad_norm = 1.0f;
        train_total.store(max_steps, std::memory_order_relaxed);
        train_step.store(0, std::memory_order_relaxed);

        for (int step = 0; step < max_steps; ++step) {
            if (cancel_train.load(std::memory_order_relaxed)) {
                res.status = -1;
                res.steps_run = step;
                return res;
            }

            size_t c_idx = corr_idx[static_cast<size_t>(step) % corr_idx.size()];
            bool include_anchor = !anchor_idx.empty() && (step % 2 == 0);
            size_t a_idx = include_anchor ? anchor_idx[static_cast<size_t>(step / 2) % anchor_idx.size()] : 0;

            auto loss_fn = [&](const std::vector<mx::array>& p_in) -> mx::array {
                auto l_corr = upper_loss_for_sample(p_in, precomp[c_idx]);
                if (!include_anchor) return l_corr;
                auto l_anc = upper_loss_for_sample(p_in, precomp[a_idx]);
                return l_corr * mx::array(0.60f) + l_anc * mx::array(0.40f);
            };

            auto vg = mx::value_and_grad(loss_fn, argnums);
            auto [loss_val, grads] = vg(params);

            // Global L2 norm clip
            mx::array norm_sq = mx::array(0.0f);
            for (const auto& g : grads) {
                norm_sq = norm_sq + mx::sum(g * g);
            }
            auto grad_norm = mx::sqrt(norm_sq + mx::array(1e-12f));
            auto clip_scale = mx::minimum(mx::array(1.0f), mx::array(max_grad_norm) / grad_norm);

            float t_f = static_cast<float>(step + 1);
            float lr_t = lr * 0.5f * (1.0f + std::cos(static_cast<float>(M_PI) * static_cast<float>(step) / static_cast<float>(max_steps)));
            float bc1 = 1.0f - std::pow(beta1, t_f);
            float bc2 = 1.0f - std::pow(beta2, t_f);

            std::vector<mx::array> eval_list;
            eval_list.reserve(num_params * 3);

            for (int i = 0; i < num_params; ++i) {
                auto g = grads[i] * clip_scale;
                m_state[i] = m_state[i] * mx::array(beta1) + g * mx::array(1.0f - beta1);
                v_state[i] = v_state[i] * mx::array(beta2) + (g * g) * mx::array(1.0f - beta2);
                auto m_hat = m_state[i] / mx::array(bc1);
                auto v_hat = v_state[i] / mx::array(bc2);
                params[i] = params[i] * mx::array(1.0f - lr_t * weight_decay)
                          - mx::array(lr_t) * m_hat / (mx::sqrt(v_hat) + mx::array(eps));
                eval_list.push_back(params[i]);
                eval_list.push_back(m_state[i]);
                eval_list.push_back(v_state[i]);
            }
            mx::eval(eval_list);
            res.steps_run = step + 1;
            train_step.store(step + 1, std::memory_order_relaxed);
        }

        // 5. Keep / Discard Safety Gate
        res.corr_loss_after = eval_group_loss(params, corr_idx);
        res.anchor_loss_after = eval_group_loss(params, anchor_idx);

        bool corr_improved = std::isfinite(res.corr_loss_after)
            && (res.corr_loss_after < res.corr_loss_before * 0.92f);
        bool anchor_safe = anchor_idx.empty()
            || (std::isfinite(res.anchor_loss_after) && res.anchor_loss_after <= res.anchor_loss_before + 0.05f);

        if (!corr_improved || !anchor_safe) {
            res.status = 0; // Safely discarded
            return res;
        }

        // 6. Atomic save to safetensors + immediate hot-swap into personal_lora_W
        std::unordered_map<std::string, mx::array> save_map;
        save_map.reserve(num_params);
        for (int i = 0; i < num_params; ++i) {
            auto bf = mx::astype(params[i], mx::bfloat16);
            mx::eval(bf);
            save_map.emplace(param_keys[i], std::move(bf));
        }
        std::string tmp_path = output_path;
        if (tmp_path.size() >= 12 && tmp_path.substr(tmp_path.size() - 12) == ".safetensors") {
            tmp_path = tmp_path.substr(0, tmp_path.size() - 12) + ".tmp.safetensors";
        } else {
            tmp_path += ".tmp.safetensors";
        }
        std::unordered_map<std::string, std::string> meta{
            {"format", "idiolect-personal-lora-v1"},
            {"rank", std::to_string(PERSONAL_LORA_RANK)},
            {"start_layer", std::to_string(PERSONAL_LORA_START_LAYER)}
        };
        mx::save_safetensors(tmp_path, save_map, meta);
        if (std::rename(tmp_path.c_str(), output_path.c_str()) != 0) {
            std::remove(tmp_path.c_str());
            res.status = -2;
            return res;
        }

        personal_lora_W = std::move(save_map);
        active_personal_lora_path = output_path;
        personal_lora_scale = 1.0f;
        res.status = 1;
        return res;
    }

    // -----------------------------------------------------------------------
    // Native On-Device 18-Layer Audio-Tower LayerNorm Adaptation (132 KB)
    // -----------------------------------------------------------------------
    struct PrecomputedAudioLNSample {
        mx::array h0;           // [T, 896] float32
        mx::array af0_f32;      // [T, 1024] float32 base anchor features
        mx::array pre_embeds;   // [1, audio_start, 1024] bf16
        mx::array post_embeds;  // [1, L - audio_end, 1024] bf16
        int prompt_len;
        int target_len;
        mx::array target_ids;   // [target_len] int32
        bool is_anchor;
    };

    // Differentiable full 28-layer frozen decoder CE loss from `af_bf16` ([T, 1024])
    mx::array frozen_decoder_ce_loss(
        const mx::array& af_bf16,
        const PrecomputedAudioLNSample& s
    ) const {
        auto h = mx::concatenate({s.pre_embeds, mx::expand_dims(af_bf16, 0), s.post_embeds}, 1);
        int L = h.shape(1);
        const float attn_scale = 1.0f / std::sqrt(static_cast<float>(TEXT_HEAD_DIM));

        for (int l = 0; l < TEXT_LAYERS; ++l) {
            std::string pfx = "model.layers." + std::to_string(l) + ".";
            auto res = h;
            auto hn = mx::fast::rms_norm(h, get(pfx + "input_layernorm.weight"), TEXT_RMS_EPS);

            auto q = qlinear(hn, get(pfx + "self_attn.q_proj.weight"), get(pfx + "self_attn.q_proj.scales"), get(pfx + "self_attn.q_proj.biases"));
            auto k = qlinear(hn, get(pfx + "self_attn.k_proj.weight"), get(pfx + "self_attn.k_proj.scales"), get(pfx + "self_attn.k_proj.biases"));
            auto v = qlinear(hn, get(pfx + "self_attn.v_proj.weight"), get(pfx + "self_attn.v_proj.scales"), get(pfx + "self_attn.v_proj.biases"));

            q = mx::reshape(q, {1, L, TEXT_HEADS, TEXT_HEAD_DIM});
            k = mx::reshape(k, {1, L, TEXT_KV_HEADS, TEXT_HEAD_DIM});
            v = mx::reshape(v, {1, L, TEXT_KV_HEADS, TEXT_HEAD_DIM});

            q = mx::fast::rms_norm(q, get(pfx + "self_attn.q_norm.weight"), TEXT_RMS_EPS);
            k = mx::fast::rms_norm(k, get(pfx + "self_attn.k_norm.weight"), TEXT_RMS_EPS);

            q = mx::transpose(q, {0, 2, 1, 3});
            k = mx::transpose(k, {0, 2, 1, 3});
            v = mx::transpose(v, {0, 2, 1, 3});

            q = mx::fast::rope(q, TEXT_HEAD_DIM, false, TEXT_ROPE_THETA, 1.0f, 0);
            k = mx::fast::rope(k, TEXT_HEAD_DIM, false, TEXT_ROPE_THETA, 1.0f, 0);

            auto attn = mx::fast::scaled_dot_product_attention(q, k, v, attn_scale, -1, "causal");
            attn = mx::reshape(mx::transpose(attn, {0, 2, 1, 3}), {1, L, TEXT_HEADS * TEXT_HEAD_DIM});
            attn = qlinear(attn, get(pfx + "self_attn.o_proj.weight"), get(pfx + "self_attn.o_proj.scales"), get(pfx + "self_attn.o_proj.biases"));
            h = res + attn;

            res = h;
            hn = mx::fast::rms_norm(h, get(pfx + "post_attention_layernorm.weight"), TEXT_RMS_EPS);
            auto gate = qlinear(hn, get(pfx + "mlp.gate_proj.weight"), get(pfx + "mlp.gate_proj.scales"), get(pfx + "mlp.gate_proj.biases"));
            auto up   = qlinear(hn, get(pfx + "mlp.up_proj.weight"),   get(pfx + "mlp.up_proj.scales"),   get(pfx + "mlp.up_proj.biases"));
            auto down = qlinear(silu(gate) * up, get(pfx + "mlp.down_proj.weight"), get(pfx + "mlp.down_proj.scales"), get(pfx + "mlp.down_proj.biases"));
            h = res + down;
        }

        h = mx::fast::rms_norm(h, get("model.norm.weight"), TEXT_RMS_EPS);
        auto h_pred = mx::slice(h, {0, s.prompt_len - 1, 0}, {1, s.prompt_len - 1 + s.target_len, TEXT_HIDDEN});
        auto logits = qlinear(h_pred, get("model.embed_tokens.weight"), get("model.embed_tokens.scales"), get("model.embed_tokens.biases"));
        logits = mx::astype(mx::squeeze(logits, 0), mx::float32);

        auto lse = mx::logsumexp(logits, -1, true);
        auto target_logits = mx::take_along_axis(logits, mx::expand_dims(s.target_ids, -1), -1);
        return mx::mean(lse - target_logits);
    }

    IdiolectPersonalTrainResult train_personal_audio_ln(
        const float* const* h0_list,
        const size_t* num_frames_list,
        const char* const* language_list,
        const char* const* system_prompt_list,
        const char* const* target_text_list,
        const int32_t* is_anchor_list,
        size_t num_samples,
        const std::string& output_path,
        int max_steps,
        float lr
    ) {
        IdiolectPersonalTrainResult res{-2, 0, 0.0f, 0.0f, 0.0f, 0.0f};
        cancel_train.store(false, std::memory_order_relaxed);
        if (!h0_list || !num_frames_list || num_samples == 0 || output_path.empty()) {
            return res;
        }
        max_steps = std::clamp(max_steps, 4, 30);
        if (lr <= 0.0f || lr > 1e-2f) lr = 1.5e-4f;

        // 1. Collect 74 base audio_tower LayerNorm vectors (always start from base to prevent drift)
        const int num_params = AUDIO_LAYERS * 4 + 2; // 74
        std::vector<std::string> param_keys;
        std::vector<mx::array> params;
        param_keys.reserve(num_params);
        params.reserve(num_params);

        auto push_ln_key = [&](const std::string& key) {
            param_keys.push_back(key);
            auto p = mx::astype(get(key), mx::float32);
            mx::eval(p);
            params.push_back(std::move(p));
        };
        for (int l = 0; l < AUDIO_LAYERS; ++l) {
            std::string pfx = "audio_tower.layers." + std::to_string(l) + ".";
            push_ln_key(pfx + "self_attn_layer_norm.weight");
            push_ln_key(pfx + "self_attn_layer_norm.bias");
            push_ln_key(pfx + "final_layer_norm.weight");
            push_ln_key(pfx + "final_layer_norm.bias");
        }
        push_ln_key("audio_tower.ln_post.weight");
        push_ln_key("audio_tower.ln_post.bias");

        // 2. Precompute base anchor features (`af0_f32`) and prompt/target embeddings
        std::vector<PrecomputedAudioLNSample> precomp;
        precomp.reserve(num_samples);
        std::vector<size_t> corr_idx;
        std::vector<size_t> anchor_idx;

        for (size_t i = 0; i < num_samples; ++i) {
            if (cancel_train.load(std::memory_order_relaxed)) {
                res.status = -1;
                return res;
            }
            if (!h0_list[i] || num_frames_list[i] == 0 || !target_text_list[i]) continue;
            std::string target_text(target_text_list[i]);
            if (target_text.empty()) continue;

            std::string lang = language_list[i] ? language_list[i] : "Korean";
            std::string sp = system_prompt_list[i] ? system_prompt_list[i] : "mode=clean";
            int n_frames = static_cast<int>(num_frames_list[i]);
            auto prompt_ids = build_prompt_ids(n_frames, lang, sp);
            auto target_vec = tokenizer.encode_text(target_text);
            if (target_vec.empty()) continue;
            target_vec.push_back(TOK_IM_END);

            std::vector<int32_t> full_ids;
            full_ids.reserve(prompt_ids.size() + target_vec.size());
            full_ids.insert(full_ids.end(), prompt_ids.begin(), prompt_ids.end());
            full_ids.insert(full_ids.end(), target_vec.begin(), target_vec.end());

            auto embeds = embed_lookup(full_ids);
            int audio_start_pos = -1;
            for (size_t p = 0; p < prompt_ids.size(); ++p) {
                if (prompt_ids[p] == TOK_AUDIO_PAD) {
                    audio_start_pos = static_cast<int>(p);
                    break;
                }
            }
            if (audio_start_pos < 0) continue;

            int L_full = static_cast<int>(full_ids.size());
            auto pre_emb = mx::slice(embeds, {0, 0, 0}, {1, audio_start_pos, TEXT_HIDDEN});
            auto post_emb = mx::slice(embeds, {0, audio_start_pos + n_frames, 0}, {1, L_full, TEXT_HIDDEN});
            auto h0 = mx::array(h0_list[i], {n_frames, AUDIO_D_MODEL}, mx::float32);
            auto af0 = encode_from_h0(h0, 104, &params);
            auto af0_f32 = mx::astype(af0, mx::float32);
            auto t_arr = mx::array(target_vec.data(), {static_cast<int>(target_vec.size())}, mx::int32);
            mx::eval({pre_emb, post_emb, h0, af0_f32, t_arr});

            size_t idx = precomp.size();
            precomp.push_back(PrecomputedAudioLNSample{
                std::move(h0),
                std::move(af0_f32),
                std::move(pre_emb),
                std::move(post_emb),
                static_cast<int>(prompt_ids.size()),
                static_cast<int>(target_vec.size()),
                std::move(t_arr),
                is_anchor_list[i] != 0
            });
            if (is_anchor_list[i] != 0) anchor_idx.push_back(idx);
            else corr_idx.push_back(idx);
        }

        if (corr_idx.empty()) return res;

        auto eval_ce_group = [&](const std::vector<mx::array>& p_vec, const std::vector<size_t>& idxs) -> float {
            if (idxs.empty()) return 0.0f;
            double sum = 0.0;
            for (size_t idx : idxs) {
                auto af = encode_from_h0(precomp[idx].h0, 104, &p_vec);
                auto l = frozen_decoder_ce_loss(af, precomp[idx]);
                mx::eval(l);
                sum += static_cast<double>(l.item<float>());
            }
            return static_cast<float>(sum / static_cast<double>(idxs.size()));
        };

        res.corr_loss_before = eval_ce_group(params, corr_idx);
        res.anchor_loss_before = eval_ce_group(params, anchor_idx);

        // 3. AdamW optimization with Audio-Feature L2 Anchor (lambda = 2.0)
        std::vector<mx::array> m_state;
        std::vector<mx::array> v_state;
        m_state.reserve(num_params);
        v_state.reserve(num_params);
        for (const auto& p : params) {
            m_state.push_back(mx::zeros_like(p));
            v_state.push_back(mx::zeros_like(p));
        }

        std::vector<int> argnums(num_params);
        for (int i = 0; i < num_params; ++i) argnums[i] = i;

        const float beta1 = 0.9f, beta2 = 0.999f, eps = 1e-8f;
        const float lambda_l2 = 2.0f;
        const float max_grad_norm = 1.0f;
        train_total.store(max_steps, std::memory_order_relaxed);
        train_step.store(0, std::memory_order_relaxed);

        for (int step = 0; step < max_steps; ++step) {
            if (cancel_train.load(std::memory_order_relaxed)) {
                res.status = -1;
                res.steps_run = step;
                return res;
            }
            size_t c_idx = corr_idx[static_cast<size_t>(step) % corr_idx.size()];

            auto loss_fn = [&](const std::vector<mx::array>& p_in) -> mx::array {
                const auto& s = precomp[c_idx];
                auto af = encode_from_h0(s.h0, 104, &p_in);
                auto ce = frozen_decoder_ce_loss(af, s);
                auto diff = mx::astype(af, mx::float32) - s.af0_f32;
                auto l2 = mx::mean(diff * diff) * mx::array(lambda_l2);
                return ce + l2;
            };

            auto vg = mx::value_and_grad(loss_fn, argnums);
            auto [loss_val, grads] = vg(params);

            mx::array norm_sq = mx::array(0.0f);
            for (const auto& g : grads) norm_sq = norm_sq + mx::sum(g * g);
            auto grad_norm = mx::sqrt(norm_sq + mx::array(1e-12f));
            auto clip_scale = mx::minimum(mx::array(1.0f), mx::array(max_grad_norm) / grad_norm);

            float t_f = static_cast<float>(step + 1);
            float lr_t = lr * 0.5f * (1.0f + std::cos(static_cast<float>(M_PI) * static_cast<float>(step) / static_cast<float>(max_steps)));
            float bc1 = 1.0f - std::pow(beta1, t_f);
            float bc2 = 1.0f - std::pow(beta2, t_f);

            std::vector<mx::array> eval_list;
            eval_list.reserve(num_params * 3);
            for (int i = 0; i < num_params; ++i) {
                auto g = grads[i] * clip_scale;
                m_state[i] = m_state[i] * mx::array(beta1) + g * mx::array(1.0f - beta1);
                v_state[i] = v_state[i] * mx::array(beta2) + (g * g) * mx::array(1.0f - beta2);
                auto m_hat = m_state[i] / mx::array(bc1);
                auto v_hat = v_state[i] / mx::array(bc2);
                params[i] = params[i] - mx::array(lr_t) * m_hat / (mx::sqrt(v_hat) + mx::array(eps));
                eval_list.push_back(params[i]);
                eval_list.push_back(m_state[i]);
                eval_list.push_back(v_state[i]);
            }
            mx::eval(eval_list);
            res.steps_run = step + 1;
            train_step.store(step + 1, std::memory_order_relaxed);
        }

        // 4. Keep / Discard Safety Gate
        res.corr_loss_after = eval_ce_group(params, corr_idx);
        res.anchor_loss_after = eval_ce_group(params, anchor_idx);

        bool corr_improved = std::isfinite(res.corr_loss_after)
            && (res.corr_loss_after < res.corr_loss_before * 0.95f);
        bool anchor_safe = anchor_idx.empty()
            || (std::isfinite(res.anchor_loss_after) && res.anchor_loss_after <= res.anchor_loss_before + 0.05f);

        if (!corr_improved || !anchor_safe) {
            res.status = 0;
            return res;
        }

        // 5. Atomic save to `personal_audio_ln.safetensors` (132 KB bf16) + immediate hot-swap
        std::unordered_map<std::string, mx::array> save_map;
        save_map.reserve(num_params);
        for (int i = 0; i < num_params; ++i) {
            auto bf = mx::astype(params[i], mx::bfloat16);
            mx::eval(bf);
            save_map.emplace(param_keys[i], std::move(bf));
        }
        std::string tmp_path = output_path;
        if (tmp_path.size() >= 12 && tmp_path.substr(tmp_path.size() - 12) == ".safetensors") {
            tmp_path = tmp_path.substr(0, tmp_path.size() - 12) + ".tmp.safetensors";
        } else {
            tmp_path += ".tmp.safetensors";
        }
        std::unordered_map<std::string, std::string> meta{
            {"format", "idiolect-personal-audio-ln-v1"},
            {"layers", std::to_string(AUDIO_LAYERS)}
        };
        mx::save_safetensors(tmp_path, save_map, meta);
        if (std::rename(tmp_path.c_str(), output_path.c_str()) != 0) {
            std::remove(tmp_path.c_str());
            res.status = -2;
            return res;
        }

        personal_audio_ln_W = std::move(save_map);
        active_personal_audio_ln_path = output_path;
        res.status = 1;
        return res;
    }
};

// ---------------------------------------------------------------------------
// C-ABI Exports
// ---------------------------------------------------------------------------
extern "C" {

IdiolectMlxEngine* idiolect_mlx_load(const char* model_dir_utf8) {
    if (!model_dir_utf8) return nullptr;
    try {
        auto eng = std::make_unique<IdiolectMlxEngine>();
        std::string dir(model_dir_utf8);
        if (!eng->tokenizer.load(dir)) {
            std::cerr << "[idiolect-mlx] Failed to load tokenizer from " << dir << std::endl;
            return nullptr;
        }
        auto [weights, meta] = mx::load_safetensors(dir + "/model.safetensors");
        eng->W = std::move(weights);
        eng->mel_filters = build_slaney_mel_filters(16000, 400, AUDIO_MEL_BINS);
        eng->hann_win = build_hann_window(400);
        eng->init_sinusoidal_pos(1500, AUDIO_D_MODEL);
        mx::eval(eng->mel_filters);
        mx::eval(eng->hann_win);
        return eng.release();
    } catch (const std::exception& e) {
        std::cerr << "[idiolect-mlx] Load error: " << e.what() << std::endl;
        return nullptr;
    }
}

void idiolect_mlx_free(IdiolectMlxEngine* engine) {
    delete engine;
}

float* idiolect_mlx_encode_audio(
    IdiolectMlxEngine* engine,
    const float* pcm_16k,
    size_t num_samples,
    size_t* out_frames
) {
    if (!engine || !pcm_16k || num_samples == 0 || !out_frames) return nullptr;
    try {
        auto af = engine->encode_audio_gpu(pcm_16k, num_samples);
        auto af_f32 = mx::astype(af, mx::float32);
        mx::eval(af_f32);
        size_t frames = static_cast<size_t>(af_f32.shape(0));
        size_t total = frames * AUDIO_OUT_DIM;
        float* buf = static_cast<float*>(std::malloc(total * sizeof(float)));
        if (!buf) return nullptr;
        std::memcpy(buf, af_f32.data<float>(), total * sizeof(float));
        *out_frames = frames;
        return buf;
    } catch (const std::exception& e) {
        std::cerr << "[idiolect-mlx] Encode error: " << e.what() << std::endl;
        return nullptr;
    }
}

void idiolect_mlx_free_floats(float* ptr) {
    std::free(ptr);
}

char* idiolect_mlx_decode_features(
    IdiolectMlxEngine* engine,
    const float* audio_features,
    size_t num_frames,
    const char* language_utf8,
    const char* system_prompt_utf8,
    int32_t max_tokens
) {
    if (!engine || !audio_features || num_frames == 0) return nullptr;
    try {
        auto af = mx::astype(
            mx::array(audio_features, {static_cast<int>(num_frames), AUDIO_OUT_DIM}, mx::float32),
            mx::bfloat16
        );
        std::string lang = language_utf8 ? language_utf8 : "Korean";
        std::string sp = system_prompt_utf8 ? system_prompt_utf8 : "mode=clean";
        int mt = max_tokens > 0 ? max_tokens : 192;
        std::string text = engine->decode_from_features(af, lang, sp, mt);
        char* out = static_cast<char*>(std::malloc(text.size() + 1));
        if (!out) return nullptr;
        std::memcpy(out, text.c_str(), text.size() + 1);
        return out;
    } catch (const std::exception& e) {
        std::cerr << "[idiolect-mlx] Decode error: " << e.what() << std::endl;
        return nullptr;
    }
}

char* idiolect_mlx_transcribe(
    IdiolectMlxEngine* engine,
    const float* pcm_16k,
    size_t num_samples,
    const char* language_utf8,
    const char* system_prompt_utf8,
    int32_t max_tokens
) {
    if (!engine || !pcm_16k || num_samples == 0) return nullptr;
    try {
        auto af = engine->encode_audio_gpu(pcm_16k, num_samples);
        std::string lang = language_utf8 ? language_utf8 : "Korean";
        std::string sp = system_prompt_utf8 ? system_prompt_utf8 : "mode=clean";
        int mt = max_tokens > 0 ? max_tokens : 192;
        std::string text = engine->decode_from_features(af, lang, sp, mt);
        char* out = static_cast<char*>(std::malloc(text.size() + 1));
        if (!out) return nullptr;
        std::memcpy(out, text.c_str(), text.size() + 1);
        return out;
    } catch (const std::exception& e) {
        std::cerr << "[idiolect-mlx] Transcribe error: " << e.what() << std::endl;
        return nullptr;
    }
}

void idiolect_mlx_free_str(char* ptr) {
    std::free(ptr);
}

int32_t idiolect_mlx_set_lora(IdiolectMlxEngine* engine, const char* lora_safetensors_utf8, float scale) {
    if (!engine) return 0;
    try {
        std::string path = lora_safetensors_utf8 ? lora_safetensors_utf8 : "";
        return engine->set_lora(path, scale) ? 1 : 0;
    } catch (const std::exception& e) {
        std::cerr << "[idiolect-mlx] set_lora error: " << e.what() << std::endl;
        return 0;
    }
}

int32_t idiolect_mlx_set_personal_lora(IdiolectMlxEngine* engine, const char* lora_safetensors_utf8, float scale) {
    if (!engine) return 0;
    try {
        std::string path = lora_safetensors_utf8 ? lora_safetensors_utf8 : "";
        return engine->set_personal_lora(path, scale) ? 1 : 0;
    } catch (const std::exception& e) {
        std::cerr << "[idiolect-mlx] set_personal_lora error: " << e.what() << std::endl;
        return 0;
    }
}

void idiolect_mlx_cancel_personal_train(IdiolectMlxEngine* engine) {
    if (!engine) return;
    engine->cancel_train.store(true, std::memory_order_relaxed);
}

void idiolect_mlx_get_train_progress(IdiolectMlxEngine* engine, int32_t* out_step, int32_t* out_total) {
    if (!engine) {
        if (out_step) *out_step = 0;
        if (out_total) *out_total = 0;
        return;
    }
    if (out_step) *out_step = engine->train_step.load(std::memory_order_relaxed);
    if (out_total) *out_total = engine->train_total.load(std::memory_order_relaxed);
}

IdiolectPersonalTrainResult idiolect_mlx_train_personal_lora(
    IdiolectMlxEngine* engine,
    const IdiolectTrainSample* samples,
    size_t num_samples,
    const char* existing_lora_utf8,
    const char* output_lora_utf8,
    int32_t max_steps,
    float learning_rate
) {
    IdiolectPersonalTrainResult err{-2, 0, 0.0f, 0.0f, 0.0f, 0.0f};
    if (!engine || !samples || num_samples == 0 || !output_lora_utf8) return err;
    try {
        std::string existing = existing_lora_utf8 ? existing_lora_utf8 : "";
        std::string output(output_lora_utf8);
        return engine->train_personal_lora(samples, num_samples, existing, output, max_steps, learning_rate);
    } catch (const std::exception& e) {
        std::cerr << "[idiolect-mlx] train_personal_lora error: " << e.what() << std::endl;
        return err;
    }
}

int32_t idiolect_mlx_train_personal_lora_flat(
    IdiolectMlxEngine* engine,
    const float* const* audio_features_list,
    const size_t* num_frames_list,
    const char* const* language_list,
    const char* const* system_prompt_list,
    const char* const* target_text_list,
    const int32_t* is_anchor_list,
    size_t num_samples,
    const char* existing_lora_utf8,
    const char* output_lora_utf8,
    int32_t max_steps,
    float learning_rate,
    int32_t* out_steps_run,
    float* out_metrics_4
) {
    if (!engine || !audio_features_list || !num_frames_list || !language_list ||
        !system_prompt_list || !target_text_list || !is_anchor_list || num_samples == 0 || !output_lora_utf8) {
        return -2;
    }
    std::vector<IdiolectTrainSample> samples(num_samples);
    for (size_t i = 0; i < num_samples; ++i) {
        samples[i] = IdiolectTrainSample{
            audio_features_list[i],
            num_frames_list[i],
            language_list[i],
            system_prompt_list[i],
            target_text_list[i],
            is_anchor_list[i]
        };
    }
    auto res = idiolect_mlx_train_personal_lora(
        engine, samples.data(), samples.size(), existing_lora_utf8, output_lora_utf8, max_steps, learning_rate
    );
    if (out_steps_run) *out_steps_run = res.steps_run;
    if (out_metrics_4) {
        out_metrics_4[0] = res.corr_loss_before;
        out_metrics_4[1] = res.corr_loss_after;
        out_metrics_4[2] = res.anchor_loss_before;
        out_metrics_4[3] = res.anchor_loss_after;
    }
    return res.status;
}

int32_t idiolect_mlx_set_personal_audio_ln(IdiolectMlxEngine* engine, const char* ln_safetensors_utf8) {
    if (!engine) return 0;
    try {
        std::string path = ln_safetensors_utf8 ? ln_safetensors_utf8 : "";
        return engine->set_personal_audio_ln(path) ? 1 : 0;
    } catch (const std::exception& e) {
        std::cerr << "[idiolect-mlx] set_personal_audio_ln error: " << e.what() << std::endl;
        return 0;
    }
}

float* idiolect_mlx_encode_audio_with_h0(
    IdiolectMlxEngine* engine,
    const float* pcm_16k,
    size_t num_samples,
    size_t* out_frames,
    float** out_h0
) {
    if (!engine || !pcm_16k || num_samples == 0 || !out_frames) return nullptr;
    if (out_h0) *out_h0 = nullptr;
    try {
        int win_after = 104;
        auto h0 = engine->extract_conv_h0(pcm_16k, num_samples, &win_after);
        auto af = engine->encode_from_h0(h0, win_after, nullptr);
        auto h0_f32 = mx::astype(h0, mx::float32);
        auto af_f32 = mx::astype(af, mx::float32);
        mx::eval({h0_f32, af_f32});

        size_t frames = static_cast<size_t>(af_f32.shape(0));
        size_t af_total = frames * AUDIO_OUT_DIM;
        float* af_buf = static_cast<float*>(std::malloc(af_total * sizeof(float)));
        if (!af_buf) return nullptr;
        std::memcpy(af_buf, af_f32.data<float>(), af_total * sizeof(float));

        if (out_h0) {
            size_t h0_total = frames * AUDIO_D_MODEL;
            float* h0_buf = static_cast<float*>(std::malloc(h0_total * sizeof(float)));
            if (h0_buf) {
                std::memcpy(h0_buf, h0_f32.data<float>(), h0_total * sizeof(float));
                *out_h0 = h0_buf;
            }
        }
        *out_frames = frames;
        return af_buf;
    } catch (const std::exception& e) {
        std::cerr << "[idiolect-mlx] Encode with h0 error: " << e.what() << std::endl;
        return nullptr;
    }
}

int32_t idiolect_mlx_train_personal_audio_ln_flat(
    IdiolectMlxEngine* engine,
    const float* const* h0_list,
    const size_t* num_frames_list,
    const char* const* language_list,
    const char* const* system_prompt_list,
    const char* const* target_text_list,
    const int32_t* is_anchor_list,
    size_t num_samples,
    const char* output_ln_utf8,
    int32_t max_steps,
    float learning_rate,
    int32_t* out_steps_run,
    float* out_metrics_4
) {
    if (!engine || !h0_list || !num_frames_list || !language_list ||
        !system_prompt_list || !target_text_list || !is_anchor_list || num_samples == 0 || !output_ln_utf8) {
        return -2;
    }
    try {
        auto res = engine->train_personal_audio_ln(
            h0_list, num_frames_list, language_list, system_prompt_list,
            target_text_list, is_anchor_list, num_samples,
            std::string(output_ln_utf8), max_steps, learning_rate
        );
        if (out_steps_run) *out_steps_run = res.steps_run;
        if (out_metrics_4) {
            out_metrics_4[0] = res.corr_loss_before;
            out_metrics_4[1] = res.corr_loss_after;
            out_metrics_4[2] = res.anchor_loss_before;
            out_metrics_4[3] = res.anchor_loss_after;
        }
        return res.status;
    } catch (const std::exception& e) {
        std::cerr << "[idiolect-mlx] train_personal_audio_ln error: " << e.what() << std::endl;
        return -2;
    }
}

} // extern "C"
