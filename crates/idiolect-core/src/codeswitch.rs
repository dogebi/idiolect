use crate::json::{obj, str_arr, JsonValue};
use crate::profiles::AppCategory;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ScriptPreference {
    English,
    Hangul,
    Auto,
}

impl ScriptPreference {
    pub fn as_str(&self) -> &'static str {
        match self {
            ScriptPreference::English => "english",
            ScriptPreference::Hangul => "hangul",
            ScriptPreference::Auto => "auto",
        }
    }

    pub fn from_str(s: &str) -> Self {
        match s.trim().to_ascii_lowercase().as_str() {
            "english" => ScriptPreference::English,
            "hangul" => ScriptPreference::Hangul,
            _ => ScriptPreference::Auto,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LexiconSource {
    BuiltinSeed,
    User,
    AutoLearned,
    Approved,
}

impl LexiconSource {
    pub fn as_str(&self) -> &'static str {
        match self {
            LexiconSource::BuiltinSeed => "builtin_seed",
            LexiconSource::User => "user",
            LexiconSource::AutoLearned => "auto_learned",
            LexiconSource::Approved => "approved",
        }
    }

    pub fn from_str(s: &str) -> Self {
        match s.trim().to_ascii_lowercase().as_str() {
            "user" => LexiconSource::User,
            "auto_learned" => LexiconSource::AutoLearned,
            "approved" => LexiconSource::Approved,
            _ => LexiconSource::BuiltinSeed,
        }
    }
}

#[derive(Debug, Clone)]
pub struct LexiconEntry {
    pub id: i64,
    pub spoken_forms: Vec<String>,
    pub english_form: String,
    pub hangul_form: String,
    pub preference: ScriptPreference,
    pub app_scope: Option<String>,
    pub priority: i32,
    pub source: LexiconSource,
    pub hit_count: i64,
}

impl LexiconEntry {
    pub fn to_json(&self) -> JsonValue {
        obj(vec![
            ("id", JsonValue::Number(self.id as f64)),
            ("spoken_forms", str_arr(&self.spoken_forms)),
            ("english_form", JsonValue::String(self.english_form.clone())),
            ("hangul_form", JsonValue::String(self.hangul_form.clone())),
            ("preference", JsonValue::String(self.preference.as_str().to_string())),
            (
                "app_scope",
                match self.app_scope {
                    Some(ref s) => JsonValue::String(s.clone()),
                    None => JsonValue::Null,
                },
            ),
            ("priority", JsonValue::Number(self.priority as f64)),
            ("source", JsonValue::String(self.source.as_str().to_string())),
            ("hit_count", JsonValue::Number(self.hit_count as f64)),
        ])
    }

    pub fn scope_matches(&self, bundle_id: Option<&str>, category: AppCategory) -> bool {
        match self.app_scope.as_deref() {
            None => true,
            Some(scope) => bundle_id == Some(scope) || scope == category.as_str(),
        }
    }
}

/// Korean postpositional particles ordered longest-first so suffix stripping never clips mid-particle.
const PARTICLES: &[&str] = &[
    "에서부터",
    "으로부터",
    "로부터",
    "이라고",
    "이라서",
    "에서도",
    "으로는",
    "로서는",
    "에서는",
    "에서",
    "으로",
    "에게",
    "한테",
    "까지",
    "부터",
    "처럼",
    "만큼",
    "보다",
    "이랑",
    "이나",
    "이며",
    "이고",
    "인데",
    "은",
    "는",
    "이",
    "가",
    "을",
    "를",
    "에",
    "로",
    "과",
    "와",
    "도",
    "만",
    "의",
    "랑",
    "야",
];

pub fn default_seed_entries() -> Vec<LexiconEntry> {
    let raw: &[(&[&str], &str, &str)] = &[
        (&["리액트", "리엑트", "react"], "React", "리액트"),
        (&["타입스크립트", "타입 스크립트", "typescript"], "TypeScript", "타입스크립트"),
        (&["자바스크립트", "자바 스크립트", "javascript"], "JavaScript", "자바스크립트"),
        (&["스위프트유아이", "스위프트 유아이", "swiftui"], "SwiftUI", "SwiftUI"),
        (&["러스트", "rust"], "Rust", "러스트"),
        (&["파이썬", "python"], "Python", "파이썬"),
        (&["깃허브", "깃헙", "github"], "GitHub", "깃허브"),
        (&["풀리퀘스트", "풀 리퀘스트", "피알", "pull request"], "PR", "PR"),
        (&["에이피아이", "api"], "API", "API"),
        (&["수파베이스", "슈파베이스", "supabase"], "Supabase", "수파베이스"),
        (&["포스트그레스", "postgres", "postgresql"], "PostgreSQL", "포스트그레스"),
        (&["에스큐엘라이트", "sqlite"], "SQLite", "SQLite"),
        (&["도커", "docker"], "Docker", "도커"),
        (&["쿠버네티스", "쿠베", "kubernetes"], "Kubernetes", "쿠버네티스"),
        (&["슬랙", "slack"], "Slack", "슬랙"),
        (&["노션", "notion"], "Notion", "노션"),
        (&["리니어", "linear"], "Linear", "리니어"),
        (&["디스코드", "discord"], "Discord", "디스코드"),
        (&["컴포넌트", "component"], "component", "컴포넌트"),
        (&["레이턴시", "latency"], "latency", "레이턴시"),
        (&["컨텍스트", "context"], "context", "컨텍스트"),
        (&["프롬프트", "prompt"], "prompt", "프롬프트"),
        (&["디비", "db"], "DB", "DB"),
        (&["유아이", "ui"], "UI", "UI"),
        (&["엘엘엠", "llm"], "LLM", "LLM"),
        (&["에스티티", "stt"], "STT", "STT"),
        (&["에프에프아이", "ffi"], "FFI", "FFI"),
        (&["배포", "디플로이", "deploy"], "deploy", "배포"),
        (&["테스트", "test"], "test", "테스트"),
        (&["커밋", "commit"], "commit", "커밋"),
        (&["브랜치", "branch"], "branch", "브랜치"),
        (&["머지", "merge"], "merge", "머지"),
    ];

    raw.iter()
        .enumerate()
        .map(|(idx, (spoken, en, ko))| LexiconEntry {
            id: -((idx as i64) + 1),
            spoken_forms: spoken.iter().map(|s| (*s).to_string()).collect(),
            english_form: (*en).to_string(),
            hangul_form: (*ko).to_string(),
            preference: if matches!(*en, "PR" | "API" | "DB" | "UI" | "LLM" | "STT" | "FFI" | "SQLite" | "SwiftUI") {
                ScriptPreference::English
            } else if matches!(*en, "deploy" | "test" | "commit" | "branch" | "merge" | "component" | "latency" | "context" | "prompt") {
                ScriptPreference::Hangul
            } else {
                ScriptPreference::Auto
            },
            app_scope: None,
            priority: 10,
            source: LexiconSource::BuiltinSeed,
            hit_count: 0,
        })
        .collect()
}

pub fn split_leading_trailing_punct(token: &str) -> (&str, &str, &str) {
    let mut start = 0;
    for (idx, ch) in token.char_indices() {
        if ch.is_alphanumeric() || ('\u{AC00}'..='\u{D7A3}').contains(&ch) {
            start = idx;
            break;
        }
        start = idx + ch.len_utf8();
    }
    let mut end = token.len();
    for (idx, ch) in token.char_indices().rev() {
        if idx < start {
            break;
        }
        if ch.is_alphanumeric() || ('\u{AC00}'..='\u{D7A3}').contains(&ch) {
            end = idx + ch.len_utf8();
            break;
        }
        end = idx;
    }
    if start >= end {
        (token, "", "")
    } else {
        (&token[..start], &token[start..end], &token[end..])
    }
}

pub fn split_korean_particle(word: &str) -> (&str, &str) {
    // Only split particles if the word ends with Hangul and has at least 2 syllables before the particle
    // (or starts with Latin/digits + Hangul particle like "PR을", "React로").
    for particle in PARTICLES {
        if let Some(stem) = word.strip_suffix(particle) {
            if !stem.is_empty() && stem.chars().count() >= 1 {
                // Guard against stripping the final syllable of a 2-char Korean word unless stem is ASCII/digit or >= 2 chars.
                let stem_is_ascii = stem.chars().all(|c| c.is_ascii_alphanumeric());
                if stem_is_ascii || stem.chars().count() >= 2 {
                    return (stem, particle);
                }
            }
        }
    }
    (word, "")
}

fn resolve_target<'a>(entry: &'a LexiconEntry, prefer_english_in_app: bool) -> &'a str {
    match entry.preference {
        ScriptPreference::English => &entry.english_form,
        ScriptPreference::Hangul => &entry.hangul_form,
        ScriptPreference::Auto => {
            if prefer_english_in_app {
                &entry.english_form
            } else {
                &entry.hangul_form
            }
        }
    }
}

fn find_matching_entry<'a>(
    phrase: &str,
    entries: &'a [LexiconEntry],
    category: AppCategory,
) -> Option<&'a LexiconEntry> {
    let norm = phrase.trim().to_ascii_lowercase();
    let norm_chars = norm.chars().count();
    let allow_fuzzy = norm_chars >= 3 && crate::phonetic::has_hangul(&norm) && !norm.contains(' ');
    let mut best: Option<(&LexiconEntry, i32)> = None;

    for entry in entries {
        if let Some(ref scope) = entry.app_scope {
            if !scope.contains('.') && scope != category.as_str() {
                continue;
            }
        }
        let matches_spoken = entry
            .spoken_forms
            .iter()
            .any(|f| f.trim().to_ascii_lowercase() == norm);
        let matches_target = entry.english_form.trim().to_ascii_lowercase() == norm
            || entry.hangul_form.trim().to_ascii_lowercase() == norm;

        let match_bonus: Option<i32> = if matches_spoken || matches_target {
            Some(120)
        } else if allow_fuzzy {
            // Conservative phonetic fuzzy fallback for >=3-syllable Hangul loanwords/ASR 1-letter typos
            // (e.g., user-approved "쿠버네테스" -> K8S also matches ASR "쿠버네티스").
            let mut best_sim: f32 = 0.0;
            for f in &entry.spoken_forms {
                let f_norm = f.trim().to_ascii_lowercase();
                if f_norm.contains(' ') || !crate::phonetic::has_hangul(&f_norm) {
                    continue;
                }
                let f_chars = f_norm.chars().count();
                if f_chars < 3 || norm_chars.abs_diff(f_chars) > 1 {
                    continue;
                }
                let sim = crate::phonetic::jamo_similarity(&norm, &f_norm);
                if sim > best_sim {
                    best_sim = sim;
                }
            }
            if best_sim >= 0.85 {
                Some((best_sim * 100.0) as i32)
            } else {
                None
            }
        } else {
            None
        };

        if let Some(m_bonus) = match_bonus {
            let scope_bonus = if entry.app_scope.is_some() {
                1000
            } else {
                0
            };
            let source_bonus = match entry.source {
                LexiconSource::User | LexiconSource::Approved => 300,
                LexiconSource::AutoLearned => 200,
                LexiconSource::BuiltinSeed => 0,
            };
            let score = scope_bonus + source_bonus + m_bonus + entry.priority;
            if best.map(|(_, b)| score > b).unwrap_or(true) {
                best = Some((entry, score));
            }
        }
    }

    best.map(|(e, _)| e)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BatchimKind {
    None,
    Rieul,
    OtherConsonant,
}

fn final_batchim_kind(target: &str, hangul_hint: &str) -> BatchimKind {
    let t = target.trim();
    if let Some(last) = t.chars().last() {
        let code = last as u32;
        if (0xAC00..=0xD7A3).contains(&code) {
            let jong = (code - 0xAC00) % 28;
            return match jong {
                0 => BatchimKind::None,
                8 => BatchimKind::Rieul,
                _ => BatchimKind::OtherConsonant,
            };
        }
    }

    // All-uppercase Latin acronyms (PR, API, SQL, LLM, DB, UI)
    let alpha_only: String = t.chars().filter(|c| c.is_ascii_alphabetic()).collect();
    if !alpha_only.is_empty()
        && alpha_only.len() <= 5
        && alpha_only.chars().all(|c| c.is_ascii_uppercase())
    {
        return match alpha_only.chars().last().unwrap() {
            'L' | 'R' => BatchimKind::Rieul,
            'M' | 'N' => BatchimKind::OtherConsonant,
            _ => BatchimKind::None,
        };
    }

    // Standard loanwords/mixed terms: inspect hangul_hint's final syllable if available
    if let Some(last_ko) = hangul_hint.trim().chars().last() {
        let code = last_ko as u32;
        if (0xAC00..=0xD7A3).contains(&code) {
            let jong = (code - 0xAC00) % 28;
            return match jong {
                0 => BatchimKind::None,
                8 => BatchimKind::Rieul,
                _ => BatchimKind::OtherConsonant,
            };
        }
    }

    // Heuristic for pure ASCII words without a Hangul hint
    match t.chars().last().map(|c| c.to_ascii_lowercase()) {
        Some('l') => BatchimKind::Rieul,
        Some('m' | 'n' | 'b' | 'p' | 'k' | 'c' | 't') => BatchimKind::OtherConsonant,
        _ => BatchimKind::None,
    }
}

fn harmonize_particle<'a>(particle: &'a str, batchim: BatchimKind) -> &'a str {
    match particle {
        "을" | "를" => {
            if batchim == BatchimKind::None {
                "를"
            } else {
                "을"
            }
        }
        "은" | "는" => {
            if batchim == BatchimKind::None {
                "는"
            } else {
                "은"
            }
        }
        "이" | "가" => {
            if batchim == BatchimKind::None {
                "가"
            } else {
                "이"
            }
        }
        "과" | "와" => {
            if batchim == BatchimKind::None {
                "와"
            } else {
                "과"
            }
        }
        "으로" | "로" => {
            if batchim == BatchimKind::OtherConsonant {
                "으로"
            } else {
                "로"
            }
        }
        _ => particle,
    }
}

/// Applies personal & context-aware code-switching replacements while preserving Korean particles.
pub fn apply_code_switching(
    tokens: &[String],
    entries: &[LexiconEntry],
    category: AppCategory,
    prefer_english_in_app: bool,
) -> (Vec<String>, Vec<String>) {
    let mut out = Vec::with_capacity(tokens.len());
    let mut applied_terms = Vec::new();
    let mut i = 0;

    while i < tokens.len() {
        // 1) Try 2-token phrase match (e.g., "타입 스크립트를" -> "TypeScript를", "풀 리퀘스트" -> "PR")
        if i + 1 < tokens.len() {
            let (lead1, core1, trail1) = split_leading_trailing_punct(&tokens[i]);
            let (lead2, core2, trail2) = split_leading_trailing_punct(&tokens[i + 1]);
            if trail1.is_empty() && lead2.is_empty() && !core1.is_empty() && !core2.is_empty() {
                let (stem2, particle2) = split_korean_particle(core2);
                let bigram_no_particle = format!("{core1} {stem2}");
                if let Some(entry) = find_matching_entry(&bigram_no_particle, entries, category) {
                    let target = resolve_target(entry, prefer_english_in_app);
                    let harmonized = harmonize_particle(
                        particle2,
                        final_batchim_kind(target, &entry.hangul_form),
                    );
                    out.push(format!("{lead1}{target}{harmonized}{trail2}"));
                    applied_terms.push(target.to_string());
                    i += 2;
                    continue;
                }
            }
        }

        // 2) Single-token match with Korean particle preservation
        let tok = &tokens[i];
        let (lead, core, trail) = split_leading_trailing_punct(tok);
        if !core.is_empty() {
            let (stem, particle) = split_korean_particle(core);
            if let Some(entry) = find_matching_entry(stem, entries, category) {
                let target = resolve_target(entry, prefer_english_in_app);
                let harmonized = harmonize_particle(
                    particle,
                    final_batchim_kind(target, &entry.hangul_form),
                );
                let replaced = format!("{lead}{target}{harmonized}{trail}");
                if replaced != *tok {
                    applied_terms.push(target.to_string());
                }
                out.push(replaced);
                i += 1;
                continue;
            }
            if let Some(entry) = find_matching_entry(core, entries, category) {
                let target = resolve_target(entry, prefer_english_in_app);
                let replaced = format!("{lead}{target}{trail}");
                if replaced != *tok {
                    applied_terms.push(target.to_string());
                }
                out.push(replaced);
                i += 1;
                continue;
            }
        }

        out.push(tok.clone());
        i += 1;
    }

    (out, applied_terms)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn preserves_korean_particles_on_code_switching() {
        let entries = default_seed_entries();
        let tokens: Vec<String> = vec![
            "리액트로".into(),
            "컴포넌트".into(),
            "만들고".into(),
            "풀리퀘스트를".into(),
            "올릴게요".into(),
        ];
        let (out, applied) = apply_code_switching(&tokens, &entries, AppCategory::Code, true);
        assert_eq!(out.join(" "), "React로 컴포넌트 만들고 PR을 올릴게요");
        assert!(applied.contains(&"React".to_string()));
        assert!(applied.contains(&"PR".to_string()));
    }

    #[test]
    fn matches_spaced_loanword_bigrams_with_particles() {
        let entries = default_seed_entries();
        let tokens: Vec<String> = vec!["타입".into(), "스크립트를".into(), "써요".into()];
        let (out, _) = apply_code_switching(&tokens, &entries, AppCategory::Code, true);
        assert_eq!(out.join(" "), "TypeScript를 써요");
    }

    #[test]
    fn respects_messenger_vs_code_auto_preference() {
        let entries = default_seed_entries();
        let tokens: Vec<String> = vec!["수파베이스에서".into(), "가져왔어".into()];
        let (code_out, _) = apply_code_switching(&tokens, &entries, AppCategory::Code, true);
        let (chat_out, _) = apply_code_switching(&tokens, &entries, AppCategory::Messenger, false);
        assert_eq!(code_out.join(" "), "Supabase에서 가져왔어");
        assert_eq!(chat_out.join(" "), "수파베이스에서 가져왔어");
    }

    #[test]
    fn fuzzy_matches_hangul_asr_single_vowel_typo() {
        let mut entries = default_seed_entries();
        entries.push(LexiconEntry {
            id: 99,
            spoken_forms: vec!["쿠버네테스".into()],
            english_form: "K8S".into(),
            hangul_form: "쿠버네테스".into(),
            preference: ScriptPreference::English,
            app_scope: None,
            priority: 20,
            source: LexiconSource::Approved,
            hit_count: 0,
        });
        let tokens: Vec<String> = vec!["쿠버네티스를".into(), "배포했어요".into()];
        let (out, _) = apply_code_switching(&tokens, &entries, AppCategory::Code, true);
        assert_eq!(out.join(" "), "K8S를 배포했어요");
    }
}
