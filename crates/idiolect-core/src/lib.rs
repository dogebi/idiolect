pub mod acoustic_rag;
pub mod aec;
pub mod cadence;
pub mod codeswitch;
pub mod denoise;
pub mod ffi;
pub mod fm_reranker;
pub mod harness;
pub mod json;
pub mod learning;
pub mod phonetic;
pub mod polish;
pub mod profiles;
pub mod sqlite;
pub mod storage;
pub mod two_tower;

use std::sync::Mutex;
use std::time::Instant;

use crate::cadence::{analyze_and_compact_pcm, PcmAnalysisSummary};
use crate::codeswitch::{LexiconEntry, LexiconSource, ScriptPreference};
use crate::json::{obj, str_arr, JsonValue};
use crate::learning::{evaluate_post_edit, LearningDecision};
use crate::polish::{deterministic_polish, validate_llm_polish};
use crate::profiles::{classify_bundle_id, default_profiles, AppCategory, AppProfile, AppStyleOverride};
use crate::storage::Storage;

pub struct IdiolectCore {
    storage: Mutex<Storage>,
}

impl IdiolectCore {
    pub fn open(db_path: &str) -> Result<Self, String> {
        let storage = Storage::open(db_path)?;
        Ok(Self {
            storage: Mutex::new(storage),
        })
    }

    pub fn invoke_json(&self, req_json: &str) -> String {
        match self.dispatch_json(req_json) {
            Ok(val) => obj(vec![("ok", JsonValue::Bool(true)), ("data", val)]).to_string(),
            Err(err) => obj(vec![
                ("ok", JsonValue::Bool(false)),
                ("error", JsonValue::String(err)),
            ])
            .to_string(),
        }
    }

    fn resolve_profile(
        storage: &Storage,
        bundle_id: Option<&str>,
        app_name: Option<&str>,
        category_override: Option<AppCategory>,
    ) -> Result<(AppCategory, AppProfile, AppProfile), String> {
        let category = category_override.unwrap_or_else(|| classify_bundle_id(bundle_id, app_name));
        let profiles = storage.list_profiles()?;
        let base_profile = profiles
            .into_iter()
            .find(|p| p.category == category)
            .unwrap_or_else(|| default_profiles().pop().unwrap());
        let effective = if let Some(bid) = bundle_id.filter(|b| !b.trim().is_empty()) {
            if let Some(ov) = storage.get_app_override(bid)? {
                ov.apply_to(&base_profile)
            } else {
                base_profile.clone()
            }
        } else {
            base_profile.clone()
        };
        Ok((category, base_profile, effective))
    }

    fn dispatch_json(&self, req_json: &str) -> Result<JsonValue, String> {
        let req = JsonValue::parse(req_json).map_err(|e| format!("Invalid JSON request: {e}"))?;
        let cmd = req
            .get_str("cmd")
            .ok_or_else(|| "Missing 'cmd' field".to_string())?;
        let storage = self
            .storage
            .lock()
            .map_err(|_| "Storage mutex poisoned".to_string())?;

        match cmd {
            "classify_app" => {
                let bundle_id = req.get_str("bundle_id");
                let app_name = req.get_str("app_name");
                let (category, _, profile) = Self::resolve_profile(&storage, bundle_id, app_name, None)?;
                Ok(obj(vec![
                    ("category", JsonValue::String(category.as_str().to_string())),
                    ("profile", profile.to_json()),
                ]))
            }

            "polish" => {
                let raw_text = req
                    .get_str("raw_text")
                    .ok_or_else(|| "Missing raw_text".to_string())?;
                let bundle_id = req.get_str("bundle_id");
                let app_name = req.get_str("app_name");
                let category_override = req.get_str("category_override").map(AppCategory::from_str);
                let polish_enabled = req.get_bool("polish_enabled").unwrap_or(true);
                let record_utterance = req.get_bool("record_utterance").unwrap_or(false);
                let engine_used = req.get_str("engine_used").unwrap_or("apple_on_device");

                let t0 = Instant::now();
                let (category, base_profile, profile) =
                    Self::resolve_profile(&storage, bundle_id, app_name, category_override)?;
                let lexicon: Vec<LexiconEntry> = storage
                    .list_lexicon()?
                    .into_iter()
                    .filter(|e| e.scope_matches(bundle_id, category))
                    .collect();
                let fillers = storage.list_custom_fillers()?;

                let report =
                    deterministic_polish(raw_text, &profile, &lexicon, &fillers, polish_enabled);
                let polish_ms = t0.elapsed().as_secs_f64() * 1000.0;

                if let Some(bid) = bundle_id.filter(|b| !b.trim().is_empty()) {
                    if bid != "com.leejongmin.idiolect" {
                        let _ = storage.record_app_usage(
                            bid,
                            app_name.unwrap_or(bid),
                            category,
                            &base_profile,
                        );
                    }
                }

                if record_utterance && !report.cleaned_text.is_empty() {
                    let _ = storage.insert_utterance_if_opted_in(
                        raw_text,
                        &report.cleaned_text,
                        category,
                        engine_used,
                        polish_ms,
                    );
                }

                Ok(obj(vec![
                    ("report", report.to_json()),
                    ("polish_ms", JsonValue::Number(polish_ms)),
                ]))
            }

            "validate_llm_polish" => {
                let baseline_cleaned = req.get_str("baseline_cleaned").unwrap_or("");
                let llm_candidate = req.get_str("llm_candidate").unwrap_or("");
                let accepted = validate_llm_polish(baseline_cleaned, llm_candidate);
                let final_text = if accepted {
                    llm_candidate.trim().to_string()
                } else {
                    baseline_cleaned.to_string()
                };
                Ok(obj(vec![
                    ("accepted", JsonValue::Bool(accepted)),
                    ("final_text", JsonValue::String(final_text)),
                ]))
            }

            "analyze_correction" => {
                let injected_text = req.get_str("injected_text").unwrap_or("");
                let edited_text = req.get_str("edited_text").unwrap_or("");
                let bundle_id = req.get_str("bundle_id");
                let app_name = req.get_str("app_name");
                let category = req
                    .get_str("category_override")
                    .map(AppCategory::from_str)
                    .unwrap_or_else(|| classify_bundle_id(bundle_id, app_name));

                let pre = evaluate_post_edit(injected_text, edited_text, 0, category);
                let prior = if !pre.before_term.is_empty() && !pre.after_term.is_empty() {
                    storage
                        .count_prior_corrections(&pre.before_term, &pre.after_term)
                        .unwrap_or(0)
                } else {
                    0
                };
                let eval = evaluate_post_edit(injected_text, edited_text, prior, category);

                let created_lex_id = if eval.decision == LearningDecision::AutoApplied {
                    if let Some(mut entry) = eval.proposed_entry.clone() {
                        entry.app_scope = bundle_id
                            .map(|s| s.trim())
                            .filter(|s| !s.is_empty() && *s != "com.leejongmin.idiolect")
                            .map(|s| s.to_string());
                        Some(storage.upsert_or_promote_lexicon(&entry)?)
                    } else {
                        None
                    }
                } else {
                    None
                };

                let event_id = storage.insert_learning_event(
                    injected_text,
                    edited_text,
                    &eval.before_term,
                    &eval.after_term,
                    eval.similarity,
                    eval.edit_ratio,
                    eval.decision,
                    &eval.reason,
                    category,
                    created_lex_id,
                )?;

                let events = storage.list_learning_events(1)?;
                let event = events
                    .into_iter()
                    .find(|e| e.id == event_id)
                    .ok_or_else(|| "Inserted learning event missing".to_string())?;

                Ok(obj(vec![("event", event.to_json())]))
            }

            "resolve_learning_event" => {
                let event_id = req
                    .get_i64("event_id")
                    .ok_or_else(|| "Missing event_id".to_string())?;
                let action = req
                    .get_str("action")
                    .ok_or_else(|| "Missing action".to_string())?;
                storage.resolve_learning_event(event_id, action)?;
                Ok(obj(vec![("resolved", JsonValue::Number(event_id as f64))]))
            }

            "add_lexicon" => {
                let spoken_forms = req
                    .get("spoken_forms")
                    .and_then(|v| v.as_array())
                    .map(|arr| {
                        arr.iter()
                            .filter_map(|x| x.as_str().map(|s| s.to_string()))
                            .collect()
                    })
                    .unwrap_or_default();
                let english_form = req.get_str("english_form").unwrap_or("").to_string();
                let hangul_form = req.get_str("hangul_form").unwrap_or("").to_string();
                let preference =
                    ScriptPreference::from_str(req.get_str("preference").unwrap_or("auto"));
                let app_scope = req
                    .get_str("app_scope")
                    .map(|s| s.trim())
                    .filter(|s| !s.is_empty())
                    .map(|s| s.to_string());
                let priority = req.get_i64("priority").unwrap_or(60) as i32;

                let entry = LexiconEntry {
                    id: 0,
                    spoken_forms,
                    english_form,
                    hangul_form,
                    preference,
                    app_scope,
                    priority,
                    source: LexiconSource::User,
                    hit_count: 0,
                };
                let id = storage.upsert_or_promote_lexicon(&entry)?;
                Ok(obj(vec![("id", JsonValue::Number(id as f64))]))
            }

            "promote_lexicon_to_global" => {
                let id = req
                    .get_i64("id")
                    .ok_or_else(|| "Missing id".to_string())?;
                storage.promote_lexicon_to_global(id)?;
                Ok(obj(vec![("promoted", JsonValue::Number(id as f64))]))
            }

            "update_lexicon_preference" => {
                let id = req
                    .get_i64("id")
                    .ok_or_else(|| "Missing id".to_string())?;
                let pref =
                    ScriptPreference::from_str(req.get_str("preference").unwrap_or("auto"));
                storage.update_lexicon_preference(id, pref)?;
                Ok(obj(vec![("updated", JsonValue::Number(id as f64))]))
            }

            "delete_lexicon" => {
                let id = req
                    .get_i64("id")
                    .ok_or_else(|| "Missing id".to_string())?;
                storage.deactivate_lexicon(id)?;
                Ok(obj(vec![("deleted", JsonValue::Number(id as f64))]))
            }

            "add_custom_filler" => {
                let phrase = req.get_str("phrase").unwrap_or("");
                storage.add_custom_filler(phrase)?;
                Ok(obj(vec![(
                    "added",
                    JsonValue::String(phrase.to_string()),
                )]))
            }

            "remove_custom_filler" => {
                let phrase = req.get_str("phrase").unwrap_or("");
                storage.remove_custom_filler(phrase)?;
                Ok(obj(vec![(
                    "removed",
                    JsonValue::String(phrase.to_string()),
                )]))
            }

            "upsert_profile" => {
                let p_val = req
                    .get("profile")
                    .ok_or_else(|| "Missing profile".to_string())?;
                let profile = AppProfile::from_json(p_val)?;
                storage.upsert_profile(&profile)?;
                Ok(obj(vec![(
                    "updated",
                    JsonValue::String(profile.category.as_str().to_string()),
                )]))
            }

            "upsert_app_override" => {
                let o_val = req
                    .get("override")
                    .ok_or_else(|| "Missing override".to_string())?;
                let ov = AppStyleOverride::from_json(o_val)?;
                storage.upsert_app_override(&ov)?;
                Ok(obj(vec![(
                    "updated",
                    JsonValue::String(ov.bundle_id),
                )]))
            }

            "delete_app_override" => {
                let bid = req
                    .get_str("bundle_id")
                    .ok_or_else(|| "Missing bundle_id".to_string())?;
                storage.delete_app_override(bid)?;
                Ok(obj(vec![("deleted", JsonValue::String(bid.to_string()))]))
            }

            "set_history_opt_in" => {
                let enabled = req.get_bool("enabled").unwrap_or(false);
                storage.set_history_opt_in(enabled)?;
                Ok(obj(vec![("history_opt_in", JsonValue::Bool(enabled))]))
            }

            "clear_utterances" => {
                storage.clear_utterances()?;
                Ok(obj(vec![("cleared", JsonValue::Bool(true))]))
            }

            "clear_learning_events" => {
                storage.clear_learning_events()?;
                Ok(obj(vec![("cleared", JsonValue::Bool(true))]))
            }

            "get_contextual_strings" => {
                let bundle_id = req.get_str("bundle_id");
                let app_name = req.get_str("app_name");
                let category = classify_bundle_id(bundle_id, app_name);
                let profiles = storage.list_profiles()?;
                let lexicon: Vec<LexiconEntry> = storage
                    .list_lexicon()?
                    .into_iter()
                    .filter(|e| e.scope_matches(bundle_id, category))
                    .collect();
                let mut terms: Vec<String> = Vec::new();
                if let Some(p) = profiles.into_iter().find(|p| p.category == category) {
                    terms.extend(p.priority_terms);
                }
                for e in lexicon.into_iter().take(64) {
                    if e.scope_matches(bundle_id, category) {
                        terms.push(e.english_form);
                        terms.push(e.hangul_form);
                    }
                }
                terms.sort();
                terms.dedup();
                Ok(obj(vec![("terms", str_arr(&terms))]))
            }

            "select_relevant_vocab" => {
                let draft_text = req.get_str("draft_text").unwrap_or("");
                let candidates: Vec<String> = req
                    .get("candidates")
                    .and_then(|v| v.as_array())
                    .map(|arr| {
                        arr.iter()
                            .filter_map(|item| item.as_str().map(|s| s.to_string()))
                            .collect()
                    })
                    .unwrap_or_default();
                let max_results = req.get_i64("max_results").unwrap_or(5).clamp(1, 16) as usize;
                let min_sim = req
                    .get("min_similarity")
                    .and_then(|v| v.as_f64())
                    .unwrap_or(0.58) as f32;
                let selected =
                    phonetic::select_relevant_vocab(draft_text, &candidates, max_results, min_sim);
                Ok(obj(vec![("terms", str_arr(&selected))]))
            }

            "get_snapshot" => {
                let lexicon = storage.list_lexicon()?;
                let custom_fillers = storage.list_custom_fillers()?;
                let profiles = storage.list_profiles()?;
                let app_overrides = storage.list_app_overrides()?;
                let learning_events = storage.list_learning_events(80)?;
                let cadence = storage.load_cadence()?;
                let history_opt_in = storage.get_history_opt_in()?;
                let utterances = if history_opt_in {
                    storage.list_utterances(50)?
                } else {
                    Vec::new()
                };

                Ok(obj(vec![
                    (
                        "lexicon",
                        JsonValue::Array(lexicon.iter().map(|e| e.to_json()).collect()),
                    ),
                    ("custom_fillers", str_arr(&custom_fillers)),
                    (
                        "profiles",
                        JsonValue::Array(profiles.iter().map(|p| p.to_json()).collect()),
                    ),
                    (
                        "app_overrides",
                        JsonValue::Array(app_overrides.iter().map(|o| o.to_json()).collect()),
                    ),
                    (
                        "learning_events",
                        JsonValue::Array(learning_events.iter().map(|e| e.to_json()).collect()),
                    ),
                    ("cadence", cadence.to_json()),
                    ("history_opt_in", JsonValue::Bool(history_opt_in)),
                    (
                        "utterances",
                        JsonValue::Array(utterances.iter().map(|u| u.to_json()).collect()),
                    ),
                ]))
            }

            _ => Err(format!("Unknown command: {cmd}")),
        }
    }

    pub fn analyze_pcm(
        &self,
        samples: &[f32],
        sample_rate: u32,
        update_cadence: bool,
    ) -> Result<(Vec<f32>, PcmAnalysisSummary), String> {
        let storage = self
            .storage
            .lock()
            .map_err(|_| "Storage mutex poisoned".to_string())?;
        let mut cadence = storage.load_cadence()?;
        let (compacted, summary) =
            analyze_and_compact_pcm(samples, sample_rate, &mut cadence, update_cadence);
        if update_cadence {
            storage.save_cadence(&cadence)?;
        }
        Ok((compacted, summary))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn full_pipeline_learning_undo_and_opt_in_archive() {
        let core = IdiolectCore::open(":memory:").unwrap();

        // 1. Default history opt-in must be false (privacy first)
        let resp = core.invoke_json(
            r#"{"cmd":"polish","raw_text":"어... 음 내일 세 시에 리액트로 풀리퀘스트 올릴게요","bundle_id":"com.microsoft.VSCode","record_utterance":true}"#,
        );
        let parsed = JsonValue::parse(&resp).unwrap();
        assert_eq!(parsed.get_bool("ok"), Some(true));
        let cleaned = parsed
            .get("data")
            .unwrap()
            .get("report")
            .unwrap()
            .get_str("cleaned_text")
            .unwrap();
        assert_eq!(cleaned, "내일 세 시에 React로 PR 올릴게요");

        let snap1 = JsonValue::parse(&core.invoke_json(r#"{"cmd":"get_snapshot"}"#)).unwrap();
        let data1 = snap1.get("data").unwrap();
        assert_eq!(data1.get_bool("history_opt_in"), Some(false));
        assert_eq!(data1.get("utterances").unwrap().as_array().unwrap().len(), 0);

        // 2. Auto-learn new cross-script term ("클로드코드" -> "ClaudeCode") and verify undo
        let learn_resp = JsonValue::parse(&core.invoke_json(
            r#"{"cmd":"analyze_correction","injected_text":"클로드코드로 고쳐줘","edited_text":"ClaudeCode로 고쳐줘","bundle_id":"com.microsoft.VSCode"}"#,
        ))
        .unwrap();
        let ev = learn_resp.get("data").unwrap().get("event").unwrap();
        assert_eq!(ev.get_str("decision"), Some("auto_applied"));
        let event_id = ev.get_i64("id").unwrap();

        let after_learn = JsonValue::parse(&core.invoke_json(
            r#"{"cmd":"polish","raw_text":"클로드코드로 테스트하자","bundle_id":"com.microsoft.VSCode"}"#,
        ))
        .unwrap();
        assert_eq!(
            after_learn
                .get("data")
                .unwrap()
                .get("report")
                .unwrap()
                .get_str("cleaned_text"),
            Some("ClaudeCode로 테스트하자")
        );

        // Undo reverts the auto-learned entry
        core.invoke_json(&format!(
            r#"{{"cmd":"resolve_learning_event","event_id":{event_id},"action":"undo"}}"#
        ));
        let after_undo = JsonValue::parse(&core.invoke_json(
            r#"{"cmd":"polish","raw_text":"클로드코드로 테스트하자","bundle_id":"com.microsoft.VSCode"}"#,
        ))
        .unwrap();
        assert_eq!(
            after_undo
                .get("data")
                .unwrap()
                .get("report")
                .unwrap()
                .get_str("cleaned_text"),
            Some("클로드코드로 테스트하자")
        );

        // 3. Thought change ("파스타" -> "삼겹살") is rejected by anti-poisoning
        let poison_resp = JsonValue::parse(&core.invoke_json(
            r#"{"cmd":"analyze_correction","injected_text":"점심에 파스타 먹자","edited_text":"점심에 삼겹살 먹자","bundle_id":"com.kakao.KakaoTalkMac"}"#,
        ))
        .unwrap();
        assert_eq!(
            poison_resp
                .get("data")
                .unwrap()
                .get("event")
                .unwrap()
                .get_str("decision"),
            Some("rejected_thought_change")
        );
    }

    #[test]
    fn records_actual_apps_and_applies_per_app_custom_styles() {
        let core = IdiolectCore::open(":memory:").unwrap();

        // Dictate once in KakaoTalk -> auto-recorded in app_overrides with category Messenger defaults
        let _ = core.invoke_json(
            r#"{"cmd":"polish","raw_text":"리액트 확인해","bundle_id":"com.kakao.KakaoTalkMac","app_name":"KakaoTalk"}"#,
        );
        let snap1 = JsonValue::parse(&core.invoke_json(r#"{"cmd":"get_snapshot"}"#)).unwrap();
        let ovs1 = snap1
            .get("data")
            .unwrap()
            .get("app_overrides")
            .unwrap()
            .as_array()
            .unwrap();
        assert_eq!(ovs1.len(), 1);
        assert_eq!(ovs1[0].get_str("bundle_id"), Some("com.kakao.KakaoTalkMac"));

        // Override only Antigravity (Code category) to enforce polite + append_period while VSCode stays raw/concise
        core.invoke_json(
            r#"{"cmd":"upsert_app_override","override":{"bundle_id":"com.google.antigravity","app_name":"Antigravity","category":"code","use_custom_style":true,"prefer_english_tech_terms":true,"append_period":true,"smart_punctuation":true,"trailing_newline":false,"ending_tone":"polite","use_count":1,"last_used_at":""}}"#,
        );

        let ag_res = JsonValue::parse(&core.invoke_json(
            r#"{"cmd":"polish","raw_text":"리액트로 확인해","bundle_id":"com.google.antigravity","app_name":"Antigravity"}"#,
        ))
        .unwrap();
        let vs_res = JsonValue::parse(&core.invoke_json(
            r#"{"cmd":"polish","raw_text":"리액트로 확인해","bundle_id":"com.microsoft.VSCode","app_name":"Visual Studio Code"}"#,
        ))
        .unwrap();

        assert_eq!(
            ag_res
                .get("data")
                .unwrap()
                .get("report")
                .unwrap()
                .get_str("cleaned_text"),
            Some("React로 확인해요.")
        );
        assert_eq!(
            vs_res
                .get("data")
                .unwrap()
                .get("report")
                .unwrap()
                .get_str("cleaned_text"),
            Some("React로 확인해")
        );
    }
}
