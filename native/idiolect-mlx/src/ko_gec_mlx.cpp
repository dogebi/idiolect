#include "idiolect_mlx.h"

#include <mlx/mlx.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

namespace mx = mlx::core;

namespace {

constexpr int BART_D_MODEL = 768;
constexpr int BART_HEADS = 16;
constexpr int BART_HEAD_DIM = 48;
constexpr int BART_ENC_LAYERS = 6;
constexpr int BART_DEC_LAYERS = 3;
constexpr int BART_POS_OFFSET = 2;
constexpr int BART_QUANT_BITS = 8;
constexpr int BART_QUANT_GROUP = 64;
constexpr int32_t BART_EOS_ID = 1;
constexpr int32_t BART_UNK_ID = 5;

class MetaspaceBPETokenizer {
public:
    bool load(const std::string& dir) {
        return load_vocab(dir + "/vocab.json") && load_merges(dir + "/merges.txt");
    }

    std::vector<int32_t> encode_word(const std::string& word) const {
        if (word.empty()) return {};
        // Split into UTF-8 characters
        std::vector<std::string> syms;
        for (size_t i = 0; i < word.size();) {
            unsigned char c = static_cast<unsigned char>(word[i]);
            size_t len = 1;
            if ((c & 0xE0) == 0xC0) len = 2;
            else if ((c & 0xF0) == 0xE0) len = 3;
            else if ((c & 0xF8) == 0xF0) len = 4;
            if (i + len > word.size()) len = word.size() - i;
            syms.push_back(word.substr(i, len));
            i += len;
        }

        // Greedy BPE merges within this metaspace word
        while (syms.size() > 1) {
            int32_t best_rank = std::numeric_limits<int32_t>::max();
            size_t best_idx = std::string::npos;
            for (size_t i = 0; i + 1 < syms.size(); ++i) {
                std::string pair = syms[i] + " " + syms[i + 1];
                auto it = bpe_ranks_.find(pair);
                if (it != bpe_ranks_.end() && it->second < best_rank) {
                    best_rank = it->second;
                    best_idx = i;
                }
            }
            if (best_idx == std::string::npos) break;
            std::string merged = syms[best_idx] + syms[best_idx + 1];
            std::vector<std::string> next;
            next.reserve(syms.size());
            size_t i = 0;
            while (i < syms.size()) {
                if (i + 1 < syms.size() && syms[i] == syms[best_idx] && syms[i + 1] == syms[best_idx + 1]) {
                    next.push_back(merged);
                    i += 2;
                } else {
                    next.push_back(std::move(syms[i]));
                    i += 1;
                }
            }
            syms = std::move(next);
        }

        std::vector<int32_t> ids;
        ids.reserve(syms.size());
        for (const auto& sym : syms) {
            auto it = tok_to_id_.find(sym);
            ids.push_back(it != tok_to_id_.end() ? it->second : BART_UNK_ID);
        }
        return ids;
    }

    std::vector<int32_t> encode(const std::string& text) const {
        if (text.empty()) return {};
        // Metaspace pre-tokenizer: split on ASCII space, prepend U+2581 ("▁") to each word, run BPE per word
        const std::string sp = "\xE2\x96\x81";
        std::vector<int32_t> ids;
        size_t i = 0;
        while (i < text.size()) {
            while (i < text.size() && text[i] == ' ') i++;
            if (i >= text.size()) break;
            size_t j = i;
            while (j < text.size() && text[j] != ' ') j++;
            auto w_ids = encode_word(sp + text.substr(i, j - i));
            ids.insert(ids.end(), w_ids.begin(), w_ids.end());
            i = j;
        }
        return ids;
    }

    std::string decode(const std::vector<int32_t>& ids) const {
        std::string raw;
        for (int32_t id : ids) {
            if (id <= 6) continue; // skip special tokens <s>, </s>, <usr>, <pad>, <sys>, <unk>, <mask>
            auto it = id_to_tok_.find(id);
            if (it != id_to_tok_.end()) {
                raw += it->second;
            }
        }
        // Replace U+2581 ("▁") with ASCII space
        const std::string sp = "\xE2\x96\x81";
        std::string out;
        out.reserve(raw.size());
        for (size_t i = 0; i < raw.size();) {
            if (i + 3 <= raw.size() && raw.compare(i, 3, sp) == 0) {
                out.push_back(' ');
                i += 3;
            } else {
                out.push_back(raw[i]);
                i += 1;
            }
        }
        // Trim leading/trailing spaces
        size_t s = 0;
        while (s < out.size() && out[s] == ' ') s++;
        size_t e = out.size();
        while (e > s && out[e - 1] == ' ') e--;
        return out.substr(s, e - s);
    }

private:
    std::unordered_map<std::string, int32_t> tok_to_id_;
    std::unordered_map<int32_t, std::string> id_to_tok_;
    std::unordered_map<std::string, int32_t> bpe_ranks_;

    static std::string utf8_cp(uint32_t cp) {
        std::string out;
        if (cp < 0x80) {
            out.push_back(static_cast<char>(cp));
        } else if (cp < 0x800) {
            out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        } else if (cp < 0x10000) {
            out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
            out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        } else {
            out.push_back(static_cast<char>(0xF0 | (cp >> 18)));
            out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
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
                            out += utf8_cp(cp);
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

    bool load_vocab(const std::string& path) {
        std::ifstream f(path);
        if (!f) return false;
        std::ostringstream ss;
        ss << f.rdbuf();
        std::string data = ss.str();

        tok_to_id_.reserve(32000);
        id_to_tok_.reserve(32000);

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

    bool load_merges(const std::string& path) {
        std::ifstream f(path);
        if (!f) return false;
        std::string line;
        int32_t rank = 0;
        bpe_ranks_.reserve(20000);
        while (std::getline(f, line)) {
            if (line.empty() || line[0] == '#') continue;
            if (!line.empty() && line.back() == '\r') line.pop_back();
            bpe_ranks_[line] = rank++;
        }
        return true;
    }
};

inline mx::array bart_gelu(const mx::array& x) {
    return mx::array(0.5f, x.dtype()) * x *
           (mx::array(1.0f, x.dtype()) + mx::erf(x * mx::array(0.7071067811865475f, x.dtype())));
}

inline mx::array bart_qlinear(
    const mx::array& x,
    const mx::array& w,
    const mx::array& s,
    const mx::array& b,
    const mx::array* bias = nullptr
) {
    auto y = mx::quantized_matmul(x, w, s, b, true, BART_QUANT_GROUP, BART_QUANT_BITS);
    return bias ? (y + *bias) : y;
}

} // namespace

struct IdiolectGecEngine {
    std::unordered_map<std::string, mx::array> W;
    MetaspaceBPETokenizer tokenizer;

    const mx::array& get(const std::string& k) const {
        return W.at(k);
    }

    mx::array embed_tokens(const std::vector<int32_t>& ids) const {
        auto id_arr = mx::array(ids.data(), {static_cast<int>(ids.size())}, mx::int32);
        return mx::expand_dims(mx::take(get("model.shared.weight"), id_arr, 0), 0); // [1, L, 768] f16
    }

    mx::array embed_positions(const std::string& key, int start_pos, int len) const {
        std::vector<int32_t> pos_ids(len);
        for (int i = 0; i < len; ++i) pos_ids[i] = start_pos + BART_POS_OFFSET + i;
        auto idx = mx::array(pos_ids.data(), {len}, mx::int32);
        return mx::expand_dims(mx::take(get(key + ".weight"), idx, 0), 0); // [1, L, 768] f16
    }

    mx::array qproj(const mx::array& x, const std::string& key) const {
        return bart_qlinear(x, get(key + ".weight"), get(key + ".scales"), get(key + ".biases"), &get(key + ".bias"));
    }

    mx::array encode(const std::vector<int32_t>& ids) const {
        int L = static_cast<int>(ids.size());
        auto h = embed_tokens(ids) + embed_positions("model.encoder.embed_positions", 0, L);
        h = mx::fast::layer_norm(h, get("model.encoder.layernorm_embedding.weight"), get("model.encoder.layernorm_embedding.bias"), 1e-5f);

        const float attn_scale = 1.0f / std::sqrt(static_cast<float>(BART_HEAD_DIM));
        for (int l = 0; l < BART_ENC_LAYERS; ++l) {
            std::string pfx = "model.encoder.layers." + std::to_string(l) + ".";
            auto res = h;
            auto q = mx::transpose(mx::reshape(qproj(h, pfx + "self_attn.q_proj"), {1, L, BART_HEADS, BART_HEAD_DIM}), {0, 2, 1, 3});
            auto k = mx::transpose(mx::reshape(qproj(h, pfx + "self_attn.k_proj"), {1, L, BART_HEADS, BART_HEAD_DIM}), {0, 2, 1, 3});
            auto v = mx::transpose(mx::reshape(qproj(h, pfx + "self_attn.v_proj"), {1, L, BART_HEADS, BART_HEAD_DIM}), {0, 2, 1, 3});
            auto attn = mx::fast::scaled_dot_product_attention(q, k, v, attn_scale, -1, "");
            attn = mx::reshape(mx::transpose(attn, {0, 2, 1, 3}), {1, L, BART_D_MODEL});
            attn = qproj(attn, pfx + "self_attn.out_proj");
            h = mx::fast::layer_norm(res + attn, get(pfx + "self_attn_layer_norm.weight"), get(pfx + "self_attn_layer_norm.bias"), 1e-5f);

            res = h;
            auto ff = bart_gelu(qproj(h, pfx + "fc1"));
            ff = qproj(ff, pfx + "fc2");
            h = mx::fast::layer_norm(res + ff, get(pfx + "final_layer_norm.weight"), get(pfx + "final_layer_norm.bias"), 1e-5f);
        }
        return h; // [1, L, 768]
    }

    std::string refine(const std::string& text, int max_tokens) const {
        if (text.empty()) return text;
        auto src_ids = tokenizer.encode(text);
        if (src_ids.empty()) return text;

        auto enc_out = encode(src_ids);
        int src_len = static_cast<int>(src_ids.size());

        // Precompute cross-attention K/V for all 3 decoder layers once!
        std::vector<mx::array> cross_k, cross_v;
        cross_k.reserve(BART_DEC_LAYERS);
        cross_v.reserve(BART_DEC_LAYERS);
        for (int l = 0; l < BART_DEC_LAYERS; ++l) {
            std::string pfx = "model.decoder.layers." + std::to_string(l) + ".encoder_attn.";
            auto k = mx::transpose(mx::reshape(qproj(enc_out, pfx + "k_proj"), {1, src_len, BART_HEADS, BART_HEAD_DIM}), {0, 2, 1, 3});
            auto v = mx::transpose(mx::reshape(qproj(enc_out, pfx + "v_proj"), {1, src_len, BART_HEADS, BART_HEAD_DIM}), {0, 2, 1, 3});
            cross_k.push_back(k);
            cross_v.push_back(v);
        }

        std::vector<mx::array> self_k(BART_DEC_LAYERS, mx::array(0.0f));
        std::vector<mx::array> self_v(BART_DEC_LAYERS, mx::array(0.0f));

        const float attn_scale = 1.0f / std::sqrt(static_cast<float>(BART_HEAD_DIM));
        int32_t cur_tok = BART_EOS_ID; // KoBART decoder_start_token_id = 1
        std::vector<int32_t> generated;
        int limit = std::min(max_tokens > 0 ? max_tokens : 96, static_cast<int>(src_ids.size()) + 24);
        generated.reserve(limit);

        for (int step = 0; step < limit; ++step) {
            auto h = embed_tokens({cur_tok}) + embed_positions("model.decoder.embed_positions", step, 1);
            h = mx::fast::layer_norm(h, get("model.decoder.layernorm_embedding.weight"), get("model.decoder.layernorm_embedding.bias"), 1e-5f);

            for (int l = 0; l < BART_DEC_LAYERS; ++l) {
                std::string pfx = "model.decoder.layers." + std::to_string(l) + ".";
                // 1. Self-attention with KV cache
                auto res = h;
                auto q = mx::transpose(mx::reshape(qproj(h, pfx + "self_attn.q_proj"), {1, 1, BART_HEADS, BART_HEAD_DIM}), {0, 2, 1, 3});
                auto k = mx::transpose(mx::reshape(qproj(h, pfx + "self_attn.k_proj"), {1, 1, BART_HEADS, BART_HEAD_DIM}), {0, 2, 1, 3});
                auto v = mx::transpose(mx::reshape(qproj(h, pfx + "self_attn.v_proj"), {1, 1, BART_HEADS, BART_HEAD_DIM}), {0, 2, 1, 3});
                if (step == 0) {
                    self_k[l] = k;
                    self_v[l] = v;
                } else {
                    self_k[l] = mx::concatenate({self_k[l], k}, 2);
                    self_v[l] = mx::concatenate({self_v[l], v}, 2);
                }
                auto attn = mx::fast::scaled_dot_product_attention(q, self_k[l], self_v[l], attn_scale, -1, "");
                attn = mx::reshape(mx::transpose(attn, {0, 2, 1, 3}), {1, 1, BART_D_MODEL});
                attn = qproj(attn, pfx + "self_attn.out_proj");
                h = mx::fast::layer_norm(res + attn, get(pfx + "self_attn_layer_norm.weight"), get(pfx + "self_attn_layer_norm.bias"), 1e-5f);

                // 2. Cross-attention using cached encoder K/V
                res = h;
                auto cq = mx::transpose(mx::reshape(qproj(h, pfx + "encoder_attn.q_proj"), {1, 1, BART_HEADS, BART_HEAD_DIM}), {0, 2, 1, 3});
                auto cattn = mx::fast::scaled_dot_product_attention(cq, cross_k[l], cross_v[l], attn_scale, -1, "");
                cattn = mx::reshape(mx::transpose(cattn, {0, 2, 1, 3}), {1, 1, BART_D_MODEL});
                cattn = qproj(cattn, pfx + "encoder_attn.out_proj");
                h = mx::fast::layer_norm(res + cattn, get(pfx + "encoder_attn_layer_norm.weight"), get(pfx + "encoder_attn_layer_norm.bias"), 1e-5f);

                // 3. FFN
                res = h;
                auto ff = bart_gelu(qproj(h, pfx + "fc1"));
                ff = qproj(ff, pfx + "fc2");
                h = mx::fast::layer_norm(res + ff, get(pfx + "final_layer_norm.weight"), get(pfx + "final_layer_norm.bias"), 1e-5f);
            }

            // Tied lm_head (fp16) + final_logits_bias
            auto logits = mx::matmul(h, mx::transpose(get("model.shared.weight"))) + get("final_logits_bias");
            auto next_arr = mx::argmax(mx::squeeze(logits), -1);
            mx::eval(next_arr);
            int32_t next_tok = next_arr.item<int32_t>();
            if (next_tok == BART_EOS_ID) break;
            generated.push_back(next_tok);
            cur_tok = next_tok;
        }

        return tokenizer.decode(generated);
    }
};

extern "C" {

IdiolectGecEngine* idiolect_gec_load(const char* model_dir_utf8) {
    if (!model_dir_utf8) return nullptr;
    try {
        std::string dir(model_dir_utf8);
        auto* gec = new IdiolectGecEngine();
        if (!gec->tokenizer.load(dir)) {
            delete gec;
            return nullptr;
        }
        auto [arrays, meta] = mx::load_safetensors(dir + "/model.safetensors");
        gec->W = std::move(arrays);
        return gec;
    } catch (const std::exception& e) {
        std::cerr << "[idiolect-gec] Load error: " << e.what() << std::endl;
        return nullptr;
    }
}

void idiolect_gec_free(IdiolectGecEngine* gec) {
    delete gec;
}

char* idiolect_gec_refine(IdiolectGecEngine* gec, const char* text_utf8, int32_t max_tokens) {
    if (!gec || !text_utf8) return nullptr;
    try {
        std::string out_s = gec->refine(std::string(text_utf8), max_tokens);
        char* out = static_cast<char*>(std::malloc(out_s.size() + 1));
        if (!out) return nullptr;
        std::memcpy(out, out_s.c_str(), out_s.size() + 1);
        return out;
    } catch (const std::exception& e) {
        std::cerr << "[idiolect-gec] Refine error: " << e.what() << std::endl;
        return nullptr;
    }
}

} // extern "C"
