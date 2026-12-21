use std::collections::HashSet;

use crate::codeswitch::{
    apply_code_switching, split_leading_trailing_punct, LexiconEntry,
};
use crate::json::{obj, str_arr, JsonValue};
use crate::profiles::{AppCategory, AppProfile, EndingTone};

#[derive(Debug, Clone)]
pub struct PolishReport {
    pub raw_text: String,
    pub cleaned_text: String,
    pub removed_fillers: Vec<String>,
    pub applied_repairs: Vec<String>,
    pub applied_terms: Vec<String>,
    pub app_category: AppCategory,
}

impl PolishReport {
    pub fn to_json(&self) -> JsonValue {
        obj(vec![
            ("raw_text", JsonValue::String(self.raw_text.clone())),
            ("cleaned_text", JsonValue::String(self.cleaned_text.clone())),
            ("removed_fillers", str_arr(&self.removed_fillers)),
            ("applied_repairs", str_arr(&self.applied_repairs)),
            ("applied_terms", str_arr(&self.applied_terms)),
            (
                "app_category",
                JsonValue::String(self.app_category.as_str().to_string()),
            ),
        ])
    }
}

const STANDALONE_FILLERS: &[&str] = &[
    "어", "어어", "어어어", "음", "으음", "음음", "흠", "으흠", "아", "아아", "그", "저", "저기",
    "인제", "에", "에에",
];

const HALLUCINATION_PHRASES: &[&str] = &[
    "시청해주셔서 감사합니다",
    "시청해 주셔서 감사합니다",
    "구독과 좋아요",
    "자막 제공",
    "mbc 뉴스",
    "이상입니다 감사합니다",
];

fn strip_ellipsis_and_punct(token: &str) -> String {
    token
        .trim_matches(|c: char| matches!(c, '.' | ',' | '~' | '!' | '?' | '…' | '"' | '\''))
        .to_string()
}

fn is_standalone_filler(token: &str, custom_fillers: &[String]) -> bool {
    let bare = strip_ellipsis_and_punct(token);
    if bare.is_empty() {
        return false;
    }
    let has_ellipsis = token.contains("...") || token.contains('…') || token.ends_with('~');
    // "아", "그", "저", "에" can be real pronouns/exclamations; remove them only if stretched or tagged as trailing pause,
    // OR remove pure vocalizations ("어", "음", "으음", "흠") directly when isolated.
    let pure_hesitation = matches!(bare.as_str(), "어" | "어어" | "어어어" | "음" | "으음" | "음음" | "흠" | "으흠");
    if pure_hesitation {
        return true;
    }
    if has_ellipsis && STANDALONE_FILLERS.contains(&bare.as_str()) {
        return true;
    }
    let lower = bare.to_ascii_lowercase();
    custom_fillers
        .iter()
        .any(|f| f.trim().to_ascii_lowercase() == lower)
}

fn strip_hallucinations(text: &str) -> String {
    let mut out = text.trim().to_string();
    let lower = out.to_ascii_lowercase();
    for phrase in HALLUCINATION_PHRASES {
        if lower == *phrase {
            return String::new();
        }
        if let Some(pos) = lower.rfind(phrase) {
            if pos + phrase.len() >= lower.len().saturating_sub(2) {
                out = out[..pos].trim_end().to_string();
                break;
            }
        }
    }
    out
}

fn has_terminal_punct(tok: &str) -> bool {
    matches!(tok.chars().last(), Some('.' | '?' | '!' | '…' | ':' | ';'))
}

fn has_any_punct(tok: &str) -> bool {
    matches!(
        tok.chars().last(),
        Some('.' | '?' | '!' | ',' | '…' | ':' | ';')
    )
}

fn is_korean_question_clause(tokens: &[&str]) -> bool {
    let Some(&last) = tokens.last() else {
        return false;
    };
    let (_, core, _) = split_leading_trailing_punct(last);
    if core.is_empty() {
        return false;
    }

    const DIRECT_Q_ENDINGS: &[&str] = &[
        "나요", "까요", "을까요", "ㄹ까요", "인가요", "건가요", "는지요", "습니까", "입니까",
        "십니까", "을까", "는지", "인지", "아닌가", "아닌가요", "맞나", "맞나요", "맞죠",
        "되나", "되나요", "될까", "될까요", "있나", "있나요", "없나", "없나요", "어때",
        "어때요", "어떻죠", "가능해", "가능해요", "가능할까", "가능할까요", "뭐야",
        "뭔가요", "뭐지", "왜지", "어디야", "언제야", "않나요", "않을까", "않을까요",
        "아니에요",
    ];
    if DIRECT_Q_ENDINGS.iter().any(|e| core.ends_with(e)) {
        return true;
    }

    if matches!(core, "않아" | "않나" | "아니야") {
        if tokens.len() >= 2 {
            let (_, prev_core, _) = split_leading_trailing_punct(tokens[tokens.len() - 2]);
            if prev_core.ends_with('지')
                || prev_core.ends_with("수")
                || prev_core.ends_with("거")
                || prev_core == "이거"
            {
                return true;
            }
        }
    }

    const INTERROGATIVE_TOKENS: &[&str] = &[
        "뭐", "뭘", "무슨", "왜", "어떻게", "언제", "어디", "어디서", "누가", "누구", "몇",
        "얼마", "어떤", "어느",
    ];
    let has_interrogative = tokens.iter().any(|t| {
        let (_, c, _) = split_leading_trailing_punct(t);
        INTERROGATIVE_TOKENS.contains(&c)
    });
    if has_interrogative {
        const Q_COMPAT_ENDINGS: &[&str] = &[
            "지", "어", "아", "야", "요", "죠", "니", "냐", "는데", "거야", "거예요",
            "할지", "먹지", "갈지", "볼지", "쓸지", "인지", "돼", "돼요",
        ];
        if Q_COMPAT_ENDINGS.iter().any(|e| core.ends_with(e)) {
            return true;
        }
    }

    false
}

fn ends_with_finite_clause_ending(tok: &str) -> bool {
    let (_, core, _) = split_leading_trailing_punct(tok);
    const FINITE_ENDINGS: &[&str] = &[
        "다", "요", "죠", "니다", "어", "아", "네", "야", "지", "까", "나", "않아", "구만",
        "거든", "군", "구나",
    ];
    FINITE_ENDINGS.iter().any(|e| core.ends_with(e))
}

fn apply_smart_punctuation(text: &str, profile: &AppProfile) -> String {
    if !profile.smart_punctuation {
        return text.to_string();
    }

    let mut tokens: Vec<String> = text.split_whitespace().map(|s| s.to_string()).collect();
    if tokens.is_empty() {
        return text.to_string();
    }

    const SENTENCE_CONJUNCTIONS: &[&str] = &[
        "그리고",
        "근데",
        "그런데",
        "그래서",
        "하지만",
        "다만",
        "아니면",
        "또한",
        "게다가",
        "그러니까",
        "그래도",
    ];
    const DISCOURSE_OPENERS: &[&str] = &[
        "아니",
        "근데",
        "그런데",
        "사실",
        "참고로",
        "일단",
        "아무튼",
        "솔직히",
    ];
    const CONNECTIVE_COMMA_ENDINGS: &[&str] = &[
        "는데", "은데", "지만", "니까", "으니까", "면서", "으면서", "거든", "거든요",
        "려면", "으려면", "다면", "라면", "하면", "으면", "더라도", "는데도",
    ];

    // 1. Multi-sentence boundary splitting before Korean conjunctions
    let mut clause_ranges: Vec<(usize, usize)> = Vec::new();
    let mut clause_start = 0usize;
    let total = tokens.len();

    for i in 2..total {
        if total.saturating_sub(i) < 2 {
            break;
        }
        let (_, cur_core, _) = split_leading_trailing_punct(&tokens[i]);
        if SENTENCE_CONJUNCTIONS.contains(&cur_core)
            && !has_terminal_punct(&tokens[i - 1])
            && ends_with_finite_clause_ending(&tokens[i - 1])
        {
            let clause_refs: Vec<&str> = tokens[clause_start..i].iter().map(|s| s.as_str()).collect();
            let punct = if is_korean_question_clause(&clause_refs) {
                '?'
            } else {
                '.'
            };
            tokens[i - 1].push(punct);
            clause_ranges.push((clause_start, i));
            clause_start = i;
        }
    }
    clause_ranges.push((clause_start, total));

    // 2. Conservative discourse-opener & mid-clause commas + terminal question mark per clause
    for (c_idx, &(start, end)) in clause_ranges.iter().enumerate() {
        let len = end.saturating_sub(start);
        if len == 0 {
            continue;
        }

        // Discourse opener at clause head (e.g., "아니, ...")
        if len >= 4 && !has_any_punct(&tokens[start]) {
            let (_, head_core, _) = split_leading_trailing_punct(&tokens[start]);
            if DISCOURSE_OPENERS.contains(&head_core) {
                tokens[start].push(',');
            }
        }

        // Mid-clause connective comma (max 2 per clause, only for clauses >= 6 tokens)
        if len >= 6 {
            let mut commas_added = 0usize;
            for idx in (start + 2)..(end.saturating_sub(1)) {
                if commas_added >= 2 {
                    break;
                }
                if has_any_punct(&tokens[idx]) {
                    continue;
                }
                let (_, core, _) = split_leading_trailing_punct(&tokens[idx]);
                if CONNECTIVE_COMMA_ENDINGS.iter().any(|e| core.ends_with(e)) {
                    tokens[idx].push(',');
                    commas_added += 1;
                }
            }
        }

        // Final clause question mark (earlier clauses already received '.' or '?')
        if c_idx + 1 == clause_ranges.len() && !has_terminal_punct(&tokens[end - 1]) {
            let clause_refs: Vec<&str> = tokens[start..end].iter().map(|s| s.as_str()).collect();
            if is_korean_question_clause(&clause_refs) {
                tokens[end - 1].push('?');
            }
        }
    }

    tokens.join(" ")
}

fn apply_profile_formatting(mut text: String, profile: &AppProfile) -> String {
    text = text.trim().to_string();
    if text.is_empty() {
        return text;
    }

    if profile.ending_tone == EndingTone::Polite {
        if text.ends_with("해") {
            text.push('요');
        } else if text.ends_with("함") {
            text.pop();
            text.push_str("합니다");
        }
    }

    text = apply_smart_punctuation(&text, profile);

    if profile.append_period {
        let last = text.chars().last();
        let already_punctuated = matches!(last, Some('.' | '!' | '?' | '…' | ':' | ';'));
        if !already_punctuated {
            text.push('.');
        }
    }

    if profile.trailing_newline && !text.ends_with('\n') {
        text.push('\n');
    }

    text
}

pub fn deterministic_polish(
    raw_text: &str,
    profile: &AppProfile,
    lexicon: &[LexiconEntry],
    custom_fillers: &[String],
    polish_enabled: bool,
) -> PolishReport {
    let cleaned_hallucination = strip_hallucinations(raw_text);
    let raw_tokens: Vec<String> = cleaned_hallucination
        .split_whitespace()
        .map(|s| s.to_string())
        .collect();

    if raw_tokens.is_empty() {
        return PolishReport {
            raw_text: raw_text.to_string(),
            cleaned_text: String::new(),
            removed_fillers: Vec::new(),
            applied_repairs: Vec::new(),
            applied_terms: Vec::new(),
            app_category: profile.category,
        };
    }

    if !polish_enabled {
        // Off mode: still apply explicit personal dictionary exact terms if desired?
        // Plan says: Off mode omits refinement (raw recognition text or exact match term substitution).
        let (switched, applied_terms) = apply_code_switching(
            &raw_tokens,
            lexicon,
            profile.category,
            profile.prefer_english_tech_terms,
        );
        return PolishReport {
            raw_text: raw_text.to_string(),
            cleaned_text: switched.join(" "),
            removed_fillers: Vec::new(),
            applied_repairs: Vec::new(),
            applied_terms,
            app_category: profile.category,
        };
    }

    let mut removed_fillers = Vec::new();
    let mut after_fillers: Vec<String> = Vec::with_capacity(raw_tokens.len());

    // Minimal, conservative filtering: remove only pure hesitation vocalizations ("어", "음", "흠")
    // and explicit user-registered custom fillers. Keep repeated words, normal phrases, and
    // self-repair phrasing intact so the ASR model's own context understanding is never over-deleted.
    for tok in &raw_tokens {
        if is_standalone_filler(tok, custom_fillers) {
            removed_fillers.push(tok.clone());
            continue;
        }
        after_fillers.push(tok.clone());
    }

    let applied_repairs: Vec<String> = Vec::new();

    // Code-switching & personal lexicon
    let (after_switch, applied_terms) = apply_code_switching(
        &after_fillers,
        lexicon,
        profile.category,
        profile.prefer_english_tech_terms,
    );

    let joined = after_switch.join(" ");
    let formatted = apply_profile_formatting(joined, profile);

    PolishReport {
        raw_text: raw_text.to_string(),
        cleaned_text: formatted,
        removed_fillers,
        applied_repairs,
        applied_terms,
        app_category: profile.category,
    }
}

/// Guardrail against LLM over-rewriting: ensures the refined text does not hallucinate
/// new essay content or delete core non-filler words from the deterministic baseline.
pub fn validate_llm_polish(baseline_cleaned: &str, llm_candidate: &str) -> bool {
    let base = baseline_cleaned.trim();
    let cand = llm_candidate.trim();
    if base.is_empty() || cand.is_empty() {
        return false;
    }

    let base_chars = base.chars().count() as f32;
    let cand_chars = cand.chars().count() as f32;
    let len_ratio = cand_chars / base_chars.max(1.0);
    if !(0.55..=1.35).contains(&len_ratio) {
        return false;
    }

    let base_tokens: Vec<String> = base
        .split_whitespace()
        .map(|t| strip_ellipsis_and_punct(t).to_ascii_lowercase())
        .filter(|t| !t.is_empty())
        .collect();
    if base_tokens.is_empty() {
        return true;
    }

    let cand_tokens: HashSet<String> = cand
        .split_whitespace()
        .map(|t| strip_ellipsis_and_punct(t).to_ascii_lowercase())
        .filter(|t| !t.is_empty())
        .collect();

    let kept = base_tokens
        .iter()
        .filter(|bt| {
            cand_tokens.contains(*bt)
                || cand_tokens
                    .iter()
                    .any(|ct| ct.contains(bt.as_str()) || bt.contains(ct.as_str()))
        })
        .count();

    let retention = kept as f32 / base_tokens.len() as f32;
    retention >= 0.65
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::codeswitch::default_seed_entries;
    use crate::profiles::default_profiles;

    fn code_profile() -> AppProfile {
        default_profiles()
            .into_iter()
            .find(|p| p.category == AppCategory::Code)
            .unwrap()
    }

    #[test]
    fn removes_only_pure_fillers_and_preserves_normal_speech_and_repeats() {
        let profile = code_profile();
        let lex = default_seed_entries();

        let r1 = deterministic_polish("어... 음 내일 보자", &profile, &lex, &[], true);
        assert_eq!(r1.cleaned_text, "내일 보자");

        let r2 = deterministic_polish("진짜 진짜 잘 되네", &profile, &lex, &[], true);
        assert_eq!(r2.cleaned_text, "진짜 진짜 잘 되네");

        let r3 = deterministic_polish("있잖아 내일 점심에 뭐 먹지", &profile, &lex, &[], true);
        assert_eq!(r3.cleaned_text, "있잖아 내일 점심에 뭐 먹지?");

        let r4 = deterministic_polish("어제 음악 들었어", &profile, &lex, &[], true);
        assert_eq!(r4.cleaned_text, "어제 음악 들었어");
    }

    #[test]
    fn restores_korean_smart_punctuation_and_respects_terminal_profile() {
        let code = code_profile();
        let lex = default_seed_entries();

        let r1 = deterministic_polish(
            "이거 앱별 스타일도 다르게 적용할 수 있지 않아 그리고 문장부호도 되면 좋겠는데 뭔가 잘 안 되는구만",
            &code,
            &lex,
            &[],
            true,
        );
        assert_eq!(
            r1.cleaned_text,
            "이거 앱별 스타일도 다르게 적용할 수 있지 않아? 그리고 문장부호도 되면 좋겠는데, 뭔가 잘 안 되는구만"
        );

        let r2 = deterministic_polish("아니 이거 녹음할 때 소리가 멈춰", &code, &lex, &[], true);
        assert_eq!(r2.cleaned_text, "아니, 이거 녹음할 때 소리가 멈춰");

        let term = default_profiles()
            .into_iter()
            .find(|p| p.category == AppCategory::Terminal)
            .unwrap();
        let r3 = deterministic_polish("어제 뭐 바뀐 거 없나", &term, &lex, &[], true);
        assert_eq!(r3.cleaned_text, "어제 뭐 바뀐 거 없나");
    }

    #[test]
    fn preserves_non_filler_clauses_and_applies_code_switching() {
        let profile = code_profile();
        let lex = default_seed_entries();

        let r1 = deterministic_polish(
            "어... 리액트로 풀리퀘스트 올릴게요",
            &profile,
            &lex,
            &[],
            true,
        );
        assert_eq!(r1.cleaned_text, "React로 PR 올릴게요");

        let r2 = deterministic_polish("슬랙으로 말고 메일로 보내줘", &profile, &lex, &[], true);
        assert_eq!(r2.cleaned_text, "Slack으로 말고 메일로 보내줘");
    }

    #[test]
    fn blocks_llm_over_rewriting() {
        assert!(validate_llm_polish(
            "내일 세 시에 React로 PR 올릴게요",
            "내일 3시에 React로 PR 올릴게요."
        ));
        assert!(!validate_llm_polish(
            "내일 세 시에 회의",
            "안녕하세요 팀장님, 내일 오후 3시에 진행 예정인 주간 동기화 회의 관련하여 안건 전달드립니다."
        ));
    }
}
