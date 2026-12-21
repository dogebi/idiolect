#ifndef IDIOLECT_CORE_H
#define IDIOLECT_CORE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct IdiolectHandle IdiolectHandle;
typedef struct AecProcessor AecProcessor;
typedef struct AutoNoiseSuppressor AutoNoiseSuppressor;
typedef struct PersonalHarness PersonalHarness;

/// Creates an Idiolect core instance backed by the SQLite database at `db_path_utf8`.
/// Pass NULL or ":memory:" for an in-memory database.
IdiolectHandle* idiolect_create(const char* db_path_utf8);

/// Destroys an Idiolect core instance created by `idiolect_create`.
void idiolect_destroy(IdiolectHandle* handle);

/// Executes a JSON command on the core engine and returns a newly allocated UTF-8 JSON response.
/// The caller must release the returned string using `idiolect_free_str`.
char* idiolect_invoke_json(IdiolectHandle* handle, const char* request_json_utf8);

/// Analyzes 16kHz mono float32 PCM samples, trims excessive internal silences for batch STT,
/// optionally updates cadence EWMA statistics, and writes compacted PCM to `out_samples`
/// (which must hold at least `sample_count` floats).
/// Returns the compacted sample count written to `out_samples`, and fills `out_meta_json`
/// with a newly allocated JSON summary (caller frees with `idiolect_free_str`).
size_t idiolect_analyze_pcm(
    IdiolectHandle* handle,
    const float* samples,
    size_t sample_count,
    int32_t sample_rate,
    int32_t update_cadence,
    float* out_samples,
    char** out_meta_json
);

/// Frees a string returned by `idiolect_invoke_json` or `idiolect_analyze_pcm`.
void idiolect_free_str(char* ptr);

/// Creates a stateful 16kHz real-time PBFDAF acoustic echo canceller instance.
AecProcessor* idiolect_aec_create(void);

/// Resets internal delay lines and adaptive weights of an `AecProcessor`.
void idiolect_aec_reset(AecProcessor* aec);

/// Processes `len` 16kHz mono float32 microphone samples against `len` speaker reference samples
/// (or NULL for silent reference) and writes up to `out_cap` cleaned samples to `out_ptr`.
size_t idiolect_aec_process(
    AecProcessor* aec,
    const float* mic_ptr,
    const float* ref_ptr,
    size_t len,
    float* out_ptr,
    size_t out_cap
);

/// Destroys an `AecProcessor` created by `idiolect_aec_create`.
void idiolect_aec_free(AecProcessor* aec);

/// Creates a stateful 16kHz real-time adaptive noise suppressor with automatic quiet-room bypass.
AutoNoiseSuppressor* idiolect_denoise_create(void);

/// Resets internal noise floor tracker and overlap-add buffers.
void idiolect_denoise_reset(AutoNoiseSuppressor* ns);

/// Processes `len` 16kHz mono float32 samples and writes up to `out_cap` cleaned samples to `out_ptr`.
size_t idiolect_denoise_process(
    AutoNoiseSuppressor* ns,
    const float* in_ptr,
    size_t len,
    float* out_ptr,
    size_t out_cap
);

/// Destroys an `AutoNoiseSuppressor` created by `idiolect_denoise_create`.
void idiolect_denoise_free(AutoNoiseSuppressor* ns);

/// Creates a native Rust PersonalHarness (Two-Tower v0.3 + AcousticRAG K=3 + OnlineFM + Pull/Push).
/// Pass NULL or "" to create without Two-Tower weights.
PersonalHarness* idiolect_harness_create(const char* two_tower_npz_utf8);

/// Destroys a `PersonalHarness` created by `idiolect_harness_create`.
void idiolect_harness_free(PersonalHarness* h);

/// Retrieves top-K personalized vocab hints from flat `[t * d]` float32 audio features.
/// Returns a newly allocated UTF-8 JSON string (caller frees with `idiolect_free_str`).
char* idiolect_harness_retrieve(
    PersonalHarness* h,
    const float* af_ptr,
    size_t t,
    size_t d,
    const char* req_json_utf8
);

/// Applies online Pull/Push, AcousticRAG K=3 consolidation, and FM update.
/// Returns a newly allocated UTF-8 JSON summary (caller frees with `idiolect_free_str`).
char* idiolect_harness_learn(
    PersonalHarness* h,
    const float* af_ptr,
    size_t t,
    size_t d,
    const char* req_json_utf8
);

/// Audio-phonetic dual-verified Post-Rescue (pass JSON array of audio-matched hit strings).
/// Returns a newly allocated UTF-8 JSON response (caller frees with `idiolect_free_str`).
char* idiolect_harness_post_rescue(
    const char* text_utf8,
    const char* hits_json_utf8
);

/// Saves PersonalHarness learned state (AcousticRAG, personal prototypes, FM) to `path_utf8`.
/// Returns 1 on success, 0 on failure.
int32_t idiolect_harness_save(PersonalHarness* h, const char* path_utf8);

/// Loads PersonalHarness learned state from `path_utf8`.
/// Returns 1 on success, 0 on failure.
int32_t idiolect_harness_load(PersonalHarness* h, const char* path_utf8);

/// Clears all learned personal memory (AcousticRAG, personal prototypes, FM).
void idiolect_harness_clear(PersonalHarness* h);

/// Returns JSON statistics for the PersonalHarness (caller frees with `idiolect_free_str`).
char* idiolect_harness_stats(PersonalHarness* h);

/// Returns 2D-projected AcousticRAG memory map JSON (caller frees with `idiolect_free_str`).
char* idiolect_harness_rag_map(PersonalHarness* h);

/// Dreaming Phase 1: decays stale clusters, prunes noise, re-consolidates K=3 K-means, and tethers prototypes.
/// Returns JSON `{"pruned": N, "remaining": M}` (caller frees with `idiolect_free_str`).
char* idiolect_harness_dream_consolidate(PersonalHarness* h, float decay, float min_weight);

#ifdef __cplusplus
}
#endif

#endif /* IDIOLECT_CORE_H */
