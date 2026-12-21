use crate::codeswitch::{
    split_korean_particle, split_leading_trailing_punct, LexiconEntry, LexiconSource,
    ScriptPreference,
};
use crate::json::{obj, JsonValue};
use crate::phonetic::{cross_script_similarity, has_hangul, has_latin};
use crate::profiles::AppCategory;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LearningDecision {
    AutoApplied,
    PendingCandidate,
    RejectedThoughtChange,
    NoOp,
}

impl LearningDecision {
    pub fn as_str(&self) -> &'static str {
        match self {
            LearningDecision::AutoApplied => "auto_applied",
            LearningDecision::PendingCandidate => "pending_candidate",
            LearningDecision::RejectedThoughtChange => "rejected_thought_change",
            LearningDecision::NoOp => "no_op",
        }
    }

    pub fn from_str(s: &str) -> Self {
        match s {
            "auto_applied" => LearningDecision::AutoApplied,
            "pending_candidate" => LearningDecision::PendingCandidate,
            "rejected_thought_change" => LearningDecision::RejectedThoughtChange,
            _ => LearningDecision::NoOp,
        }
    }
}

#[derive(Debug, Clone)]
pub struct LearningEvent {
    pub id: i64,
    pub injected_text: String,
    pub edited_text: String,
    pub before_term: String,
    pub after_term: String,
    pub similarity: f32,
    pub edit_ratio: f32,
    pub decision: LearningDecision,
    pub reason: String,
    pub app_category: AppCategory,
    pub created_lexicon_id: Option<i64>,
    pub undone: bool,
    pub created_at: String,
}

impl LearningEvent {
    pub fn to_json(&self) -> JsonValue {
        obj(vec![
            ("id", JsonValue::Number(self.id as f64)),
            ("injected_text", JsonValue::String(self.injected_text.clone())),
            ("edited_text", JsonValue::String(self.edited_text.clone())),
            ("before_term", JsonValue::String(self.before_term.clone())),
            ("after_term", JsonValue::String(self.after_term.clone())),
            ("similarity", JsonValue::Number(self.similarity as f64)),
            ("edit_ratio", JsonValue::Number(self.edit_ratio as f64)),
            ("decision", JsonValue::String(self.decision.as_str().to_string())),
            ("reason", JsonValue::String(self.reason.clone())),
            (
                "app_category",
                JsonValue::String(self.app_category.as_str().to_string()),
            ),
            (
                "created_lexicon_id",
                match self.created_lexicon_id {
                    Some(v) => JsonValue::Number(v as f64),
                    None => JsonValue::Null,
                },
            ),
            ("undone", JsonValue::Bool(self.undone)),
            ("created_at", JsonValue::String(self.created_at.clone())),
        ])
    }
}

#[derive(Debug, Clone)]
pub struct EvaluatedCorrection {
    pub before_term: String,
    pub after_term: String,
    pub similarity: f32,
    pub edit_ratio: f32,
    pub decision: LearningDecision,
    pub reason: String,
    pub proposed_entry: Option<LexiconEntry>,
}

fn clean_span_stem(tokens: &[String]) -> String {
    if tokens.is_empty() {
        return String::new();
    }
    let mut parts: Vec<String> = Vec::with_capacity(tokens.len());
    for (idx, tok) in tokens.iter().enumerate() {
        let (_, core, _) = split_leading_trailing_punct(tok);
        if idx + 1 == tokens.len() {
            let (stem, _) = split_korean_particle(core);
            parts.push(stem.to_string());
        } else {
            parts.push(core.to_string());
        }
    }
    parts.join(" ").trim().to_string()
}

fn trim_shared_compound_affixes(before: String, after: String) -> (String, String) {
    let script_differs = (has_hangul(&before) != has_hangul(&after))
        || (has_latin(&after) && !has_latin(&before))
        || (has_latin(&before) && !has_latin(&after));
    if !script_differs {
        return (before, after);
    }

    let b_chars: Vec<char> = before.chars().collect();
    let a_chars: Vec<char> = after.chars().collect();

    let mut pre = 0usize;
    while pre < b_chars.len()
        && pre < a_chars.len()
        && b_chars[pre] == a_chars[pre]
    {
        pre += 1;
    }

    let mut suf = 0usize;
    while pre + suf < b_chars.len()
        && pre + suf < a_chars.len()
        && b_chars[b_chars.len() - 1 - suf] == a_chars[a_chars.len() - 1 - suf]
    {
        suf += 1;
    }

    if pre == 0 && suf == 0 {
        return (before, after);
    }

    let b_core: String = b_chars[pre..b_chars.len() - suf].iter().collect();
    let a_core: String = a_chars[pre..a_chars.len() - suf].iter().collect();
    let b_ok = b_core.chars().count() >= 2 || has_latin(&b_core);
    let a_ok = a_core.chars().count() >= 2 || has_latin(&a_core);

    if !b_core.is_empty() && !a_core.is_empty() && b_ok && a_ok && b_core != a_core {
        (b_core, a_core)
    } else {
        (before, after)
    }
}

/// Splits unequal-length multi-edit spans using token-level LCS anchors and returns
/// the single changed `(before_range, after_range)` chunk with highest phonetic similarity.
fn isolate_best_lcs_chunk(
    before: &[String],
    after: &[String],
) -> Option<((usize, usize), (usize, usize))> {
    let n = before.len();
    let m = after.len();
    if n == 0 || m == 0 || (n <= 1 && m <= 1) || n * m > 400 {
        return None;
    }
    let mut dp = vec![vec![0usize; m + 1]; n + 1];
    for i in (0..n).rev() {
        for j in (0..m).rev() {
            if before[i] == after[j] {
                dp[i][j] = dp[i + 1][j + 1] + 1;
            } else {
                dp[i][j] = dp[i + 1][j].max(dp[i][j + 1]);
            }
        }
    }
    if dp[0][0] == 0 {
        return None;
    }

    let mut anchors: Vec<(usize, usize)> = Vec::new();
    let (mut i, mut j) = (0usize, 0usize);
    while i < n && j < m {
        if before[i] == after[j] {
            anchors.push((i, j));
            i += 1;
            j += 1;
        } else if dp[i + 1][j] >= dp[i][j + 1] {
            i += 1;
        } else {
            j += 1;
        }
    }

    let mut chunks: Vec<((usize, usize), (usize, usize))> = Vec::new();
    let (mut bi, mut aj) = (0usize, 0usize);
    for (ai, bj) in anchors {
        if bi < ai && aj < bj {
            chunks.push(((bi, ai), (aj, bj)));
        }
        bi = ai + 1;
        aj = bj + 1;
    }
    if bi < n && aj < m {
        chunks.push(((bi, n), (aj, m)));
    }
    if chunks.is_empty() {
        return None;
    }

    let mut best: Option<(((usize, usize), (usize, usize)), f32)> = None;
    for chunk in chunks {
        let ((bs, be), (as_, ae)) = chunk;
        let b_clean = clean_span_stem(&before[bs..be]);
        let a_clean = clean_span_stem(&after[as_..ae]);
        if b_clean.is_empty() || a_clean.is_empty() || b_clean == a_clean {
            continue;
        }
        let (bt, at) = if be - bs == 1 && ae - as_ == 1 {
            trim_shared_compound_affixes(b_clean, a_clean)
        } else {
            (b_clean, a_clean)
        };
        let b_cmp: String = bt.chars().filter(|c| !c.is_whitespace()).collect();
        let a_cmp: String = at.chars().filter(|c| !c.is_whitespace()).collect();
        let sim = cross_script_similarity(&bt, &at).max(cross_script_similarity(&b_cmp, &a_cmp));
        if best.map(|(_, s)| sim > s).unwrap_or(true) {
            best = Some((chunk, sim));
        }
    }
    best.map(|(c, _)| c)
}

pub fn evaluate_post_edit(
    injected: &str,
    edited: &str,
    prior_same_correction_count: i64,
    app_category: AppCategory,
) -> EvaluatedCorrection {
    let inj_tokens: Vec<String> = injected.split_whitespace().map(|s| s.to_string()).collect();
    let edt_tokens: Vec<String> = edited.split_whitespace().map(|s| s.to_string()).collect();

    if inj_tokens.is_empty() || edt_tokens.is_empty() || inj_tokens == edt_tokens {
        return EvaluatedCorrection {
            before_term: String::new(),
            after_term: String::new(),
            similarity: 1.0,
            edit_ratio: 0.0,
            decision: LearningDecision::NoOp,
            reason: "변경된 내용이 없습니다.".to_string(),
            proposed_entry: None,
        };
    }

    // Trim shared prefix & suffix to isolate minimal changed span.
    let mut prefix = 0usize;
    while prefix < inj_tokens.len()
        && prefix < edt_tokens.len()
        && inj_tokens[prefix] == edt_tokens[prefix]
    {
        prefix += 1;
    }

    let mut inj_end = inj_tokens.len();
    let mut edt_end = edt_tokens.len();
    while inj_end > prefix
        && edt_end > prefix
        && inj_tokens[inj_end - 1] == edt_tokens[edt_end - 1]
    {
        inj_end -= 1;
        edt_end -= 1;
    }

    let mut before_span = &inj_tokens[prefix..inj_end];
    let mut after_span = &edt_tokens[prefix..edt_end];

    // If two or more separate words in a sentence were edited simultaneously
    // (e.g., "리액트랑 수파베이스를" -> "React랑 Supabase를"), isolate the single
    // strongest phonetic/cross-script word pair rather than gluing the whole span.
    let mut single_pair_override: Option<(usize, usize)> = None;
    if before_span.len() == after_span.len() && before_span.len() >= 2 {
        let mut best_idx: Option<usize> = None;
        let mut best_sim: f32 = -1.0;
        let mut changed_indices: Vec<usize> = Vec::new();
        for idx in 0..before_span.len() {
            if before_span[idx] != after_span[idx] {
                changed_indices.push(idx);
                let b_clean = clean_span_stem(&before_span[idx..idx + 1]);
                let a_clean = clean_span_stem(&after_span[idx..idx + 1]);
                let (b_trim, a_trim) = trim_shared_compound_affixes(b_clean, a_clean);
                if !b_trim.is_empty() && !a_trim.is_empty() {
                    let sim = cross_script_similarity(&b_trim, &a_trim);
                    if sim > best_sim {
                        best_sim = sim;
                        best_idx = Some(idx);
                    }
                }
            }
        }
        let has_unchanged_gap = changed_indices.len() >= 2
            || (changed_indices.len() == 1);
        let glued_b = clean_span_stem(before_span);
        let glued_a = clean_span_stem(after_span);
        let glued_sim = cross_script_similarity(&glued_b, &glued_a);
        if let Some(idx) = best_idx {
            if (has_unchanged_gap && changed_indices.len() >= 2) || best_sim > glued_sim + 0.05 {
                let abs_idx = prefix + idx;
                single_pair_override = Some((abs_idx, abs_idx + 1));
            }
        }
    }

    if let Some((s, e)) = single_pair_override {
        before_span = &inj_tokens[s..e];
        after_span = &edt_tokens[s..e];
    } else if before_span.len() >= 2 && after_span.len() >= 2 {
        // Handle multi-edit sentences where word counts also shifted (e.g. ASR split spacing + second edit)
        if let Some(((bs, be), (as_, ae))) = isolate_best_lcs_chunk(before_span, after_span) {
            before_span = &inj_tokens[prefix + bs..prefix + be];
            after_span = &edt_tokens[prefix + as_..prefix + ae];
        }
    }

    let raw_before = clean_span_stem(before_span);
    let raw_after = clean_span_stem(after_span);
    let (before_term, after_term) = if before_span.len() == 1 && after_span.len() == 1 {
        trim_shared_compound_affixes(raw_before, raw_after)
    } else {
        (raw_before, raw_after)
    };

    if before_term.is_empty() || after_term.is_empty() || before_term == after_term {
        return EvaluatedCorrection {
            before_term,
            after_term,
            similarity: 1.0,
            edit_ratio: 0.0,
            decision: LearningDecision::NoOp,
            reason: "조사 또는 문장부호 외 어휘 변경이 없습니다.".to_string(),
            proposed_entry: None,
        };
    }

    // Guard 0: Ignore incomplete Hangul Jamo (IME mid-composition) or 1-char deletion truncation ("리트" -> "리")
    let has_incomplete_jamo = |s: &str| {
        s.chars().any(|c| {
            ('\u{3131}'..='\u{318E}').contains(&c) || ('\u{1100}'..='\u{11FF}').contains(&c)
        })
    };
    let is_single_char_truncation = after_term.chars().count() == 1
        && before_term.chars().count() >= 2
        && (before_term.starts_with(&after_term) || has_hangul(&after_term));
    if has_incomplete_jamo(&before_term) || has_incomplete_jamo(&after_term) || is_single_char_truncation {
        return EvaluatedCorrection {
            before_term,
            after_term,
            similarity: 1.0,
            edit_ratio: 0.0,
            decision: LearningDecision::NoOp,
            reason: "입력 중 미완성 자모 또는 글자 삭제 중간 상태는 학습하지 않습니다.".to_string(),
            proposed_entry: None,
        };
    }

    let max_total = inj_tokens.len().max(edt_tokens.len()).max(1) as f32;
    let changed_tokens = before_span.len().max(after_span.len()) as f32;
    let edit_ratio = (changed_tokens / max_total).clamp(0.0, 1.0);

    let mut similarity = cross_script_similarity(&before_term, &after_term);
    let b_compact: String = before_term.chars().filter(|c| !c.is_whitespace()).collect();
    let a_compact: String = after_term.chars().filter(|c| !c.is_whitespace()).collect();
    if before_term.contains(' ') || after_term.contains(' ') {
        let compact_sim = cross_script_similarity(&b_compact, &a_compact);
        if compact_sim > similarity {
            similarity = compact_sim;
        }
    }

    // Guard against shared Hangul compound suffixes (e.g., "화요일" -> "목요일", "김치찌개" -> "된장찌개")
    // inflating similarity on semantic content edits.
    if has_hangul(&before_term) && has_hangul(&after_term) {
        let b_chars: Vec<char> = before_term.chars().collect();
        let a_chars: Vec<char> = after_term.chars().collect();
        let mut suf = 0usize;
        while suf < b_chars.len()
            && suf < a_chars.len()
            && b_chars[b_chars.len() - 1 - suf] == a_chars[a_chars.len() - 1 - suf]
        {
            suf += 1;
        }
        let mut pre = 0usize;
        while pre + suf < b_chars.len()
            && pre + suf < a_chars.len()
            && b_chars[pre] == a_chars[pre]
        {
            pre += 1;
        }
        let b_diff: String = b_chars[pre..b_chars.len() - suf].iter().collect();
        let a_diff: String = a_chars[pre..a_chars.len() - suf].iter().collect();
        if (suf >= 2 || pre >= 2) && !b_diff.is_empty() && !a_diff.is_empty() {
            let diff_sim = cross_script_similarity(&b_diff, &a_diff);
            if diff_sim < 0.45 {
                similarity = similarity.min(diff_sim);
            }
        }
    }

    // Guard 1: Multi-word rewrite or full thought replacement.
    // Unified thresholds (no scattered magic numbers):
    //   - AUTO_APPLY_SIM (0.60): clear phonetic/script misrecognition -> auto-apply
    //   - PENDING_MIN_SIM (0.45): borderline similarity -> require 2nd occurrence (or cross-script >= 0.50)
    //   - MAX_REWRITE_RATIO (0.60): reject edits rewriting >60% of a 4+ word sentence unless phonetically strong
    const AUTO_APPLY_SIM: f32 = 0.60;
    const CROSS_SCRIPT_SIM: f32 = 0.50;
    const PENDING_MIN_SIM: f32 = 0.45;
    const MAX_REWRITE_RATIO: f32 = 0.60;

    let is_split_asr_phonetic_rescue =
        before_span.len() <= 6 && after_span.len() <= 6 && similarity >= AUTO_APPLY_SIM;
    if (before_span.len() > 3 || after_span.len() > 3) && !is_split_asr_phonetic_rescue {
        return EvaluatedCorrection {
            before_term,
            after_term,
            similarity,
            edit_ratio,
            decision: LearningDecision::RejectedThoughtChange,
            reason: "3어절을 넘는 구문 재작성은 생각 변경으로 간주해 자동 학습에서 제외했습니다."
                .to_string(),
            proposed_entry: None,
        };
    }

    if edit_ratio > MAX_REWRITE_RATIO && inj_tokens.len() >= 4 && similarity < AUTO_APPLY_SIM {
        return EvaluatedCorrection {
            before_term,
            after_term,
            similarity,
            edit_ratio,
            decision: LearningDecision::RejectedThoughtChange,
            reason: "문장 절반 이상이 바뀌고 발음 유사도가 낮아 내용 변경으로 차단했습니다."
                .to_string(),
            proposed_entry: None,
        };
    }

    // Determine script preference & forms
    let (english_form, hangul_form, preference) =
        if has_hangul(&before_term) && has_latin(&after_term) {
            (after_term.clone(), before_term.clone(), ScriptPreference::English)
        } else if has_latin(&before_term) && has_hangul(&after_term) {
            (before_term.clone(), after_term.clone(), ScriptPreference::Hangul)
        } else if has_latin(&after_term) {
            (after_term.clone(), after_term.clone(), ScriptPreference::English)
        } else {
            (after_term.clone(), after_term.clone(), ScriptPreference::Hangul)
        };

    let candidate_entry = LexiconEntry {
        id: 0,
        spoken_forms: vec![before_term.clone()],
        english_form,
        hangul_form,
        preference,
        app_scope: None,
        priority: 40,
        source: LexiconSource::AutoLearned,
        hit_count: 1,
    };

    let is_cross_script = (has_hangul(&before_term) && has_latin(&after_term))
        || (has_latin(&before_term) && has_hangul(&after_term));

    let auto_ok = similarity >= AUTO_APPLY_SIM
        || (is_cross_script && similarity >= CROSS_SCRIPT_SIM)
        || (prior_same_correction_count >= 1 && similarity >= PENDING_MIN_SIM);

    if auto_ok {
        let reason = if has_hangul(&before_term) && has_latin(&after_term) {
            format!("한영 음차 일치도 {:.2} — 영문 표기 선호를 개인 사전에 자동 반영했습니다.", similarity)
        } else {
            format!("발음 유사도 {:.2} — 오인식 교정을 개인 사전에 자동 반영했습니다.", similarity)
        };
        EvaluatedCorrection {
            before_term,
            after_term,
            similarity,
            edit_ratio,
            decision: LearningDecision::AutoApplied,
            reason,
            proposed_entry: Some(candidate_entry),
        }
    } else if similarity >= PENDING_MIN_SIM {
        let mut pending = candidate_entry;
        pending.source = LexiconSource::Approved;
        EvaluatedCorrection {
            before_term,
            after_term,
            similarity,
            edit_ratio,
            decision: LearningDecision::PendingCandidate,
            reason: format!(
                "중간 발음 유사도({:.2}) — 같은 수정이 한 번 더 감지되면 자동으로 반영됩니다.",
                similarity
            ),
            proposed_entry: Some(pending),
        }
    } else {
        let _ = app_category;
        EvaluatedCorrection {
            before_term,
            after_term,
            similarity,
            edit_ratio,
            decision: LearningDecision::RejectedThoughtChange,
            reason: format!(
                "발음 유사도({:.2})가 너무 낮아 오인식이 아닌 생각/단어 변경으로 판단해 차단했습니다.",
                similarity
            ),
            proposed_entry: None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn auto_learns_phonetic_and_cross_script_edits() {
        let r = evaluate_post_edit(
            "수파베이스로 인증 붙였어",
            "Supabase로 인증 붙였어",
            0,
            AppCategory::Code,
        );
        assert_eq!(r.decision, LearningDecision::AutoApplied);
        let entry = r.proposed_entry.unwrap();
        assert_eq!(entry.english_form, "Supabase");
        assert_eq!(entry.preference, ScriptPreference::English);
    }

    #[test]
    fn rejects_semantic_thought_changes_against_poisoning() {
        let r = evaluate_post_edit(
            "오늘 점심에 파스타 먹을래",
            "오늘 점심에 삼겹살 먹을래",
            0,
            AppCategory::Messenger,
        );
        assert_eq!(r.decision, LearningDecision::RejectedThoughtChange);
        assert!(r.proposed_entry.is_none());

        let r2 = evaluate_post_edit(
            "화요일에 회의하자",
            "목요일에 회의하자",
            0,
            AppCategory::Messenger,
        );
        assert_eq!(r2.decision, LearningDecision::RejectedThoughtChange);

        let r3 = evaluate_post_edit(
            "코리로 실행해",
            "query로 실행해",
            0,
            AppCategory::Code,
        );
        assert_eq!(r3.decision, LearningDecision::AutoApplied);

        let r4 = evaluate_post_edit(
            "리트 만들어",
            "리 만들어",
            0,
            AppCategory::Code,
        );
        assert_eq!(r4.decision, LearningDecision::NoOp);

        let r5 = evaluate_post_edit(
            "코리 실행",
            "가 실행",
            0,
            AppCategory::Code,
        );
        assert_eq!(r5.decision, LearningDecision::NoOp);
    }

    #[test]
    fn trims_shared_compound_affix_on_script_edit() {
        let r = evaluate_post_edit(
            "리액트코드를 고쳐",
            "React코드를 고쳐",
            0,
            AppCategory::Code,
        );
        assert_eq!(r.decision, LearningDecision::AutoApplied);
        assert_eq!(r.before_term, "리액트");
        assert_eq!(r.after_term, "React");
    }

    #[test]
    fn isolates_single_word_pair_on_multi_edit_sentence() {
        let r = evaluate_post_edit(
            "수파베이스랑 깃허브를 연결해",
            "Supabase랑 GitHub를 연결해",
            0,
            AppCategory::Code,
        );
        assert_eq!(r.decision, LearningDecision::AutoApplied);
        assert!(!r.before_term.contains(' '));
        assert!(!r.after_term.contains(' '));
    }

    #[test]
    fn rescues_split_asr_multiword_phonetic_correction() {
        // ASR split a single technical term into 4 tokens -> user fixed to 1 token
        let r = evaluate_post_edit(
            "오늘 포스트 그레스 큐 엘에 연결했어",
            "오늘 PostgreSQL에 연결했어",
            0,
            AppCategory::Code,
        );
        assert_eq!(r.decision, LearningDecision::AutoApplied);
        assert_eq!(r.after_term, "PostgreSQL");
    }

    #[test]
    fn isolates_multi_edit_even_when_word_count_differs() {
        // Two separate edits in one sentence + spacing change
        let r = evaluate_post_edit(
            "화자가 있는 게 것들 바라라고 나왔어",
            "하자가 있는 것들 발화라고 나왔어",
            0,
            AppCategory::Messenger,
        );
        assert_eq!(r.decision, LearningDecision::AutoApplied);
    }
}
