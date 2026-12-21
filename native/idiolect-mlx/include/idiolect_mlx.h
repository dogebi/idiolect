#ifndef IDIOLECT_MLX_H
#define IDIOLECT_MLX_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct IdiolectMlxEngine IdiolectMlxEngine;

/// Loads `model.safetensors`, `vocab.json`, and `merges.txt` from `model_dir_utf8`
/// directly onto Apple Silicon Metal GPU via libmlx (zero Python).
IdiolectMlxEngine* idiolect_mlx_load(const char* model_dir_utf8);

/// Destroys an engine created by `idiolect_mlx_load`.
void idiolect_mlx_free(IdiolectMlxEngine* engine);

/// Runs 16kHz mono float32 PCM through Whisper 128-mel + 18-layer AudioEncoder.
/// Writes `[out_frames * 1024]` float32 audio features into a newly allocated buffer
/// (caller frees with `idiolect_mlx_free_floats`).
/// This lets Rust `PersonalHarness` (`Two-Tower v0.3` + `AcousticRAG`) retrieve `vocab=` hints
/// before calling `idiolect_mlx_decode_features`.
float* idiolect_mlx_encode_audio(
    IdiolectMlxEngine* engine,
    const float* pcm_16k,
    size_t num_samples,
    size_t* out_frames
);

/// Frees a float buffer returned by `idiolect_mlx_encode_audio`.
void idiolect_mlx_free_floats(float* ptr);

/// Runs 28-layer 8-bit Qwen3 decoder with KV cache given precomputed `[num_frames * 1024]`
/// audio features, `language_utf8` (e.g. "Korean", "English", "Japanese", "Chinese"),
/// and optional `system_prompt_utf8` (e.g. "mode=clean | vocab=PyTorch, React Query").
/// Returns newly allocated UTF-8 transcript (caller frees with `idiolect_mlx_free_str`).
char* idiolect_mlx_decode_features(
    IdiolectMlxEngine* engine,
    const float* audio_features,
    size_t num_frames,
    const char* language_utf8,
    const char* system_prompt_utf8,
    int32_t max_tokens
);

/// Convenience 1-shot API: encodes PCM + decodes text in a single native call.
char* idiolect_mlx_transcribe(
    IdiolectMlxEngine* engine,
    const float* pcm_16k,
    size_t num_samples,
    const char* language_utf8,
    const char* system_prompt_utf8,
    int32_t max_tokens
);

/// Frees a UTF-8 string returned by `idiolect_mlx_decode_features` or `idiolect_mlx_transcribe`.
void idiolect_mlx_free_str(char* ptr);

/// Dynamically loads or clears a lightweight LoRA adapter safetensors file (e.g. `verbatim_lora.safetensors`).
/// Pass NULL or "" to disable LoRA (pure Clean mode). Returns 1 on success, 0 on failure.
int32_t idiolect_mlx_set_lora(IdiolectMlxEngine* engine, const char* lora_safetensors_utf8, float scale);

/// Dynamically loads or clears the Personal LoRA adapter (`personal_lora.safetensors`).
/// Composes additively with the style LoRA (`idiolect_mlx_set_lora`), so toggling Clean/Verbatim
/// never discards personal voice adaptation. Pass NULL or "" to clear. Returns 1 on success.
int32_t idiolect_mlx_set_personal_lora(IdiolectMlxEngine* engine, const char* lora_safetensors_utf8, float scale);

/// Requests immediate preemption/cancellation of an in-flight `idiolect_mlx_train_personal_lora` call.
/// Safe to call from any thread (atomic flag checked every training step).
void idiolect_mlx_cancel_personal_train(IdiolectMlxEngine* engine);

/// Reads lock-free live training progress `(step, total)` from any thread while training is running.
void idiolect_mlx_get_train_progress(IdiolectMlxEngine* engine, int32_t* out_step, int32_t* out_total);

typedef struct IdiolectTrainSample {
    const float* audio_features;
    size_t num_frames;
    const char* language_utf8;
    const char* system_prompt_utf8;
    const char* target_text_utf8;
    int32_t is_anchor;
} IdiolectTrainSample;

typedef struct IdiolectPersonalTrainResult {
    int32_t status; // 1 = committed, 0 = discarded (gate), -1 = cancelled, -2 = error
    int32_t steps_run;
    float corr_loss_before;
    float corr_loss_after;
    float anchor_loss_before;
    float anchor_loss_after;
} IdiolectPersonalTrainResult;

/// Trains upper-layer (layers 18..27, q/v/o_proj, r=4) Personal LoRA on Metal GPU
/// with Keep/Discard safety gating and atomic safetensors persistence.
IdiolectPersonalTrainResult idiolect_mlx_train_personal_lora(
    IdiolectMlxEngine* engine,
    const IdiolectTrainSample* samples,
    size_t num_samples,
    const char* existing_lora_utf8,
    const char* output_lora_utf8,
    int32_t max_steps,
    float learning_rate
);

/// Pure primitive-pointer C-ABI wrapper for Swift `dlsym` `@convention(c)` callers.
/// Writes `[corr_before, corr_after, anchor_before, anchor_after]` into `out_metrics_4`.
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
);

/// Dynamically loads or clears 18-layer Audio-Tower LayerNorm weights (`personal_audio_ln.safetensors`, 132 KB).
/// Pass NULL or "" to reset to base audio encoder LayerNorms. Returns 1 on success.
int32_t idiolect_mlx_set_personal_audio_ln(IdiolectMlxEngine* engine, const char* ln_safetensors_utf8);

/// Runs 16kHz PCM through Conv2d + 18-layer AudioEncoder in a single pass, returning `[out_frames * 1024]`
/// audio features AND writing pre-encoder Conv output `[out_frames * 896]` into `*out_h0` (caller frees both
/// with `idiolect_mlx_free_floats`).
float* idiolect_mlx_encode_audio_with_h0(
    IdiolectMlxEngine* engine,
    const float* pcm_16k,
    size_t num_samples,
    size_t* out_frames,
    float** out_h0
);

/// Trains 18-layer Audio-Tower LayerNorm (`74` tensors = `66,304` params = `132 KB`) from pre-encoder
/// `h0` (`[T, 896]`) with Audio-Feature L2 Anchor (`lambda=2.0`) and Keep/Discard safety gating.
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
);

typedef struct IdiolectGecEngine IdiolectGecEngine;

/// Loads 8-bit MLX Korean BART GEC model (`model.safetensors`, `vocab.json`, `merges.txt`) on Metal GPU.
IdiolectGecEngine* idiolect_gec_load(const char* model_dir_utf8);

/// Destroys a GEC engine created by `idiolect_gec_load`.
void idiolect_gec_free(IdiolectGecEngine* gec);

/// Runs minimal Korean orthography & spacing refinement on `text_utf8` using 3-layer BART decoder.
/// Returns newly allocated UTF-8 string (caller frees with `idiolect_mlx_free_str`).
char* idiolect_gec_refine(IdiolectGecEngine* gec, const char* text_utf8, int32_t max_tokens);

#ifdef __cplusplus
}
#endif

#endif /* IDIOLECT_MLX_H */
