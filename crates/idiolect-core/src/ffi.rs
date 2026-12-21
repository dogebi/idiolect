use std::ffi::{CStr, CString};
use std::os::raw::c_char;
use std::ptr;

use crate::aec::AecProcessor;
use crate::denoise::AutoNoiseSuppressor;
use crate::harness::{audio_verified_post_rescue, PersonalHarness};
use crate::json::{obj, str_arr, JsonValue};
use crate::IdiolectCore;

pub struct IdiolectHandle {
    core: IdiolectCore,
}

fn cstr_to_string(ptr: *const c_char) -> Option<String> {
    if ptr.is_null() {
        return None;
    }
    unsafe { CStr::from_ptr(ptr).to_str().ok().map(|s| s.to_string()) }
}

fn into_raw_c_string(s: String) -> *mut c_char {
    match CString::new(s) {
        Ok(c) => c.into_raw(),
        Err(_) => CString::new("{\"ok\":false,\"error\":\"interior nul byte\"}")
            .unwrap()
            .into_raw(),
    }
}

#[no_mangle]
pub extern "C" fn idiolect_create(db_path_utf8: *const c_char) -> *mut IdiolectHandle {
    let path = cstr_to_string(db_path_utf8).unwrap_or_else(|| ":memory:".to_string());
    match IdiolectCore::open(&path) {
        Ok(core) => Box::into_raw(Box::new(IdiolectHandle { core })),
        Err(_) => ptr::null_mut(),
    }
}

#[no_mangle]
pub extern "C" fn idiolect_destroy(handle: *mut IdiolectHandle) {
    if !handle.is_null() {
        unsafe {
            drop(Box::from_raw(handle));
        }
    }
}

#[no_mangle]
pub extern "C" fn idiolect_invoke_json(
    handle: *mut IdiolectHandle,
    request_json_utf8: *const c_char,
) -> *mut c_char {
    if handle.is_null() {
        return into_raw_c_string(r#"{"ok":false,"error":"null handle"}"#.to_string());
    }
    let Some(req) = cstr_to_string(request_json_utf8) else {
        return into_raw_c_string(r#"{"ok":false,"error":"invalid utf8 request"}"#.to_string());
    };
    let core = unsafe { &(*handle).core };
    into_raw_c_string(core.invoke_json(&req))
}

#[no_mangle]
pub extern "C" fn idiolect_analyze_pcm(
    handle: *mut IdiolectHandle,
    samples: *const f32,
    sample_count: usize,
    sample_rate: i32,
    update_cadence: i32,
    out_samples: *mut f32,
    out_meta_json: *mut *mut c_char,
) -> usize {
    if handle.is_null() || samples.is_null() || sample_count == 0 {
        if !out_meta_json.is_null() {
            unsafe {
                *out_meta_json =
                    into_raw_c_string(r#"{"ok":false,"error":"invalid pcm args"}"#.to_string());
            }
        }
        return 0;
    }

    let core = unsafe { &(*handle).core };
    let input = unsafe { std::slice::from_raw_parts(samples, sample_count) };
    let sr = if sample_rate > 0 {
        sample_rate as u32
    } else {
        16000
    };

    match core.analyze_pcm(input, sr, update_cadence != 0) {
        Ok((compacted, summary)) => {
            let written = compacted.len().min(sample_count);
            if !out_samples.is_null() && written > 0 {
                unsafe {
                    ptr::copy_nonoverlapping(compacted.as_ptr(), out_samples, written);
                }
            }
            if !out_meta_json.is_null() {
                let json = obj(vec![
                    ("ok", JsonValue::Bool(true)),
                    ("data", summary.to_json()),
                ])
                .to_string();
                unsafe {
                    *out_meta_json = into_raw_c_string(json);
                }
            }
            written
        }
        Err(err) => {
            if !out_meta_json.is_null() {
                let json = obj(vec![
                    ("ok", JsonValue::Bool(false)),
                    ("error", JsonValue::String(err)),
                ])
                .to_string();
                unsafe {
                    *out_meta_json = into_raw_c_string(json);
                }
            }
            0
        }
    }
}

#[no_mangle]
pub extern "C" fn idiolect_free_str(ptr: *mut c_char) {
    if !ptr.is_null() {
        unsafe {
            drop(CString::from_raw(ptr));
        }
    }
}

#[no_mangle]
pub extern "C" fn idiolect_aec_create() -> *mut AecProcessor {
    Box::into_raw(Box::new(AecProcessor::new()))
}

#[no_mangle]
pub extern "C" fn idiolect_aec_reset(aec: *mut AecProcessor) {
    if !aec.is_null() {
        unsafe {
            (*aec).reset();
        }
    }
}

#[no_mangle]
pub extern "C" fn idiolect_aec_process(
    aec: *mut AecProcessor,
    mic_ptr: *const f32,
    ref_ptr: *const f32,
    len: usize,
    out_ptr: *mut f32,
    out_cap: usize,
) -> usize {
    if aec.is_null() || mic_ptr.is_null() || out_ptr.is_null() || len == 0 || out_cap == 0 {
        return 0;
    }
    let mic = unsafe { std::slice::from_raw_parts(mic_ptr, len) };
    let empty: &[f32] = &[];
    let ref_sig = if ref_ptr.is_null() {
        empty
    } else {
        unsafe { std::slice::from_raw_parts(ref_ptr, len) }
    };
    let cleaned = unsafe { (*aec).process(mic, ref_sig) };
    let written = cleaned.len().min(out_cap);
    if written > 0 {
        unsafe {
            ptr::copy_nonoverlapping(cleaned.as_ptr(), out_ptr, written);
        }
    }
    written
}

#[no_mangle]
pub extern "C" fn idiolect_aec_free(aec: *mut AecProcessor) {
    if !aec.is_null() {
        unsafe {
            drop(Box::from_raw(aec));
        }
    }
}

#[no_mangle]
pub extern "C" fn idiolect_denoise_create() -> *mut AutoNoiseSuppressor {
    Box::into_raw(Box::new(AutoNoiseSuppressor::new()))
}

#[no_mangle]
pub extern "C" fn idiolect_denoise_reset(ns: *mut AutoNoiseSuppressor) {
    if !ns.is_null() {
        unsafe {
            (*ns).reset();
        }
    }
}

#[no_mangle]
pub extern "C" fn idiolect_denoise_process(
    ns: *mut AutoNoiseSuppressor,
    in_ptr: *const f32,
    len: usize,
    out_ptr: *mut f32,
    out_cap: usize,
) -> usize {
    if ns.is_null() || in_ptr.is_null() || out_ptr.is_null() || len == 0 || out_cap == 0 {
        return 0;
    }
    let input = unsafe { std::slice::from_raw_parts(in_ptr, len) };
    let cleaned = unsafe { (*ns).process(input) };
    let written = cleaned.len().min(out_cap);
    if written > 0 {
        unsafe {
            ptr::copy_nonoverlapping(cleaned.as_ptr(), out_ptr, written);
        }
    }
    written
}

#[no_mangle]
pub extern "C" fn idiolect_denoise_free(ns: *mut AutoNoiseSuppressor) {
    if !ns.is_null() {
        unsafe {
            drop(Box::from_raw(ns));
        }
    }
}

#[no_mangle]
pub extern "C" fn idiolect_harness_create(two_tower_npz_utf8: *const c_char) -> *mut PersonalHarness {
    let mut h = PersonalHarness::new();
    if let Some(p) = cstr_to_string(two_tower_npz_utf8) {
        if !p.trim().is_empty() {
            let _ = h.load_two_tower_npz(std::path::Path::new(&p));
        }
    }
    Box::into_raw(Box::new(h))
}

#[no_mangle]
pub extern "C" fn idiolect_harness_free(h: *mut PersonalHarness) {
    if !h.is_null() {
        unsafe {
            drop(Box::from_raw(h));
        }
    }
}

#[no_mangle]
pub extern "C" fn idiolect_harness_retrieve(
    h: *mut PersonalHarness,
    af_ptr: *const f32,
    t: usize,
    d: usize,
    req_json_utf8: *const c_char,
) -> *mut c_char {
    if h.is_null() || af_ptr.is_null() || t == 0 || d == 0 {
        return into_raw_c_string(r#"{"ok":false,"error":"invalid harness retrieve args"}"#.to_string());
    }
    let Some(req_str) = cstr_to_string(req_json_utf8) else {
        return into_raw_c_string(r#"{"ok":false,"error":"invalid utf8"}"#.to_string());
    };
    let Ok(req) = JsonValue::parse(&req_str) else {
        return into_raw_c_string(r#"{"ok":false,"error":"invalid json"}"#.to_string());
    };
    let vocab_pool: Vec<String> = req
        .get("vocab_pool")
        .and_then(|v| v.as_array())
        .map(|arr| {
            arr.iter()
                .filter_map(|v| v.as_str().map(|s| s.to_string()))
                .collect()
        })
        .unwrap_or_default();
    let app = req.get_str("app").unwrap_or("");
    let lang = req.get_str("lang").unwrap_or("Korean");
    let top_k = req.get_i64("top_k").unwrap_or(4).clamp(1, 16) as usize;

    let af = unsafe { std::slice::from_raw_parts(af_ptr, t * d) };
    let res = unsafe { (*h).retrieve(af, t, d, &vocab_pool, app, lang, top_k) };
    let out = obj(vec![
        ("ok", JsonValue::Bool(true)),
        ("vocab_hints", str_arr(&res.vocab_hints)),
        ("audio_matched_terms", str_arr(&res.audio_matched_terms)),
    ]);
    into_raw_c_string(out.to_string())
}

#[no_mangle]
pub extern "C" fn idiolect_harness_learn(
    h: *mut PersonalHarness,
    af_ptr: *const f32,
    t: usize,
    d: usize,
    req_json_utf8: *const c_char,
) -> *mut c_char {
    if h.is_null() || af_ptr.is_null() || t == 0 || d == 0 {
        return into_raw_c_string(r#"{"ok":false,"error":"invalid harness learn args"}"#.to_string());
    }
    let Some(req_str) = cstr_to_string(req_json_utf8) else {
        return into_raw_c_string(r#"{"ok":false,"error":"invalid utf8"}"#.to_string());
    };
    let Ok(req) = JsonValue::parse(&req_str) else {
        return into_raw_c_string(r#"{"ok":false,"error":"invalid json"}"#.to_string());
    };
    let text = req.get_str("text").unwrap_or("");
    let target_terms: Vec<String> = req
        .get("terms")
        .and_then(|v| v.as_array())
        .map(|arr| {
            arr.iter()
                .filter_map(|v| v.as_str().map(|s| s.to_string()))
                .collect()
        })
        .unwrap_or_default();
    let is_correction = req.get_bool("is_correction").unwrap_or(false);
    let misheard = req.get_str("misheard_term").unwrap_or("");
    let app = req.get_str("app").unwrap_or("");
    let lang = req.get_str("lang").unwrap_or("Korean");

    let af = unsafe { std::slice::from_raw_parts(af_ptr, t * d) };
    let harness = unsafe { &mut *h };
    harness.learn(af, t, d, text, &target_terms, is_correction, misheard, app, lang);
    let out = obj(vec![
        ("ok", JsonValue::Bool(true)),
        ("acoustic_vectors", JsonValue::Number(harness.acoustic_rag.total_vectors() as f64)),
        ("personal_prototypes", JsonValue::Number(harness.personal_tt.len() as f64)),
        ("fm_updates", JsonValue::Number(harness.fm.updates as f64)),
    ]);
    into_raw_c_string(out.to_string())
}

#[no_mangle]
pub extern "C" fn idiolect_harness_post_rescue(
    text_utf8: *const c_char,
    hits_json_utf8: *const c_char,
) -> *mut c_char {
    let text = cstr_to_string(text_utf8).unwrap_or_default();
    let hits: Vec<String> = cstr_to_string(hits_json_utf8)
        .and_then(|s| JsonValue::parse(&s).ok())
        .map(|v| {
            v.as_array()
                .map(|arr| {
                    arr.iter()
                        .filter_map(|x| x.as_str().map(|s| s.to_string()))
                        .collect()
                })
                .unwrap_or_default()
        })
        .unwrap_or_default();
    let (rescued_text, count) = audio_verified_post_rescue(&text, &hits, 0.72);
    let out = obj(vec![
        ("ok", JsonValue::Bool(true)),
        ("text", JsonValue::String(rescued_text)),
        ("rescued", JsonValue::Number(count as f64)),
    ]);
    into_raw_c_string(out.to_string())
}

#[no_mangle]
pub extern "C" fn idiolect_harness_save(h: *mut PersonalHarness, path_utf8: *const c_char) -> i32 {
    if h.is_null() {
        return 0;
    }
    let Some(path) = cstr_to_string(path_utf8) else {
        return 0;
    };
    let harness = unsafe { &*h };
    if harness.save_state(std::path::Path::new(&path)).is_ok() {
        1
    } else {
        0
    }
}

#[no_mangle]
pub extern "C" fn idiolect_harness_load(h: *mut PersonalHarness, path_utf8: *const c_char) -> i32 {
    if h.is_null() {
        return 0;
    }
    let Some(path) = cstr_to_string(path_utf8) else {
        return 0;
    };
    let harness = unsafe { &mut *h };
    if harness.load_state(std::path::Path::new(&path)).is_ok() {
        1
    } else {
        0
    }
}

#[no_mangle]
pub extern "C" fn idiolect_harness_clear(h: *mut PersonalHarness) {
    if !h.is_null() {
        unsafe {
            (*h).clear_memory();
        }
    }
}

#[no_mangle]
pub extern "C" fn idiolect_harness_stats(h: *mut PersonalHarness) -> *mut c_char {
    if h.is_null() {
        return into_raw_c_string(r#"{"ok":false,"error":"null handle"}"#.to_string());
    }
    let harness = unsafe { &*h };
    let out = obj(vec![
        ("ok", JsonValue::Bool(true)),
        ("acoustic_vectors", JsonValue::Number(harness.acoustic_rag.total_vectors() as f64)),
        ("personal_prototypes", JsonValue::Number(harness.personal_tt.len() as f64)),
        ("unique_terms", JsonValue::Number(harness.unique_term_count() as f64)),
        ("fm_updates", JsonValue::Number(harness.fm.updates as f64)),
    ]);
    into_raw_c_string(out.to_string())
}

#[no_mangle]
pub extern "C" fn idiolect_harness_rag_map(h: *mut PersonalHarness) -> *mut c_char {
    if h.is_null() {
        return into_raw_c_string(r#"{"nodes":[],"edges":[],"total_vectors":0}"#.to_string());
    }
    let harness = unsafe { &*h };
    into_raw_c_string(harness.rag_map_json())
}

#[no_mangle]
pub extern "C" fn idiolect_harness_dream_consolidate(
    h: *mut PersonalHarness,
    decay: f32,
    min_weight: f32,
) -> *mut c_char {
    if h.is_null() {
        return into_raw_c_string(r#"{"pruned":0,"remaining":0}"#.to_string());
    }
    let harness = unsafe { &mut *h };
    let (pruned, remaining) = harness.dream_consolidate(decay, min_weight);
    into_raw_c_string(format!(r#"{{"pruned":{},"remaining":{}}}"#, pruned, remaining))
}
