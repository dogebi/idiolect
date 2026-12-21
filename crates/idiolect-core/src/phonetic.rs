/// Composes Hangul NFD Jamo (`U+1100..U+11C2`) to precomposed NFC syllables (`U+AC00..U+D7A3`)
/// and leaves all other characters intact.
fn compose_hangul_nfc(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut chars = s.chars().peekable();
    while let Some(c) = chars.next() {
        let code = c as u32;
        if (0x1100..=0x1112).contains(&code) {
            if let Some(&v) = chars.peek() {
                let vcode = v as u32;
                if (0x1161..=0x1175).contains(&vcode) {
                    chars.next();
                    let l_idx = code - 0x1100;
                    let v_idx = vcode - 0x1161;
                    let mut t_idx = 0u32;
                    if let Some(&t) = chars.peek() {
                        let tcode = t as u32;
                        if (0x11A8..=0x11C2).contains(&tcode) {
                            chars.next();
                            t_idx = tcode - 0x11A7;
                        }
                    }
                    let syll = 0xAC00 + (l_idx * 21 * 28) + (v_idx * 28) + t_idx;
                    if let Some(sc) = char::from_u32(syll) {
                        out.push(sc);
                        continue;
                    }
                }
            }
        }
        out.push(c);
    }
    out
}

const CHOSEONG: [char; 19] = [
    'ㄱ', 'ㄲ', 'ㄴ', 'ㄷ', 'ㄸ', 'ㄹ', 'ㅁ', 'ㅂ', 'ㅃ', 'ㅅ', 'ㅆ', 'ㅇ', 'ㅈ', 'ㅉ', 'ㅊ',
    'ㅋ', 'ㅌ', 'ㅍ', 'ㅎ',
];

const JUNGSEONG: [char; 21] = [
    'ㅏ', 'ㅐ', 'ㅑ', 'ㅒ', 'ㅓ', 'ㅔ', 'ㅕ', 'ㅖ', 'ㅗ', 'ㅘ', 'ㅙ', 'ㅚ', 'ㅛ', 'ㅜ', 'ㅝ',
    'ㅞ', 'ㅟ', 'ㅠ', 'ㅡ', 'ㅢ', 'ㅣ',
];

const JONGSEONG: [Option<char>; 28] = [
    None,
    Some('ㄱ'),
    Some('ㄲ'),
    Some('ㄳ'),
    Some('ㄴ'),
    Some('ㄵ'),
    Some('ㄶ'),
    Some('ㄷ'),
    Some('ㄹ'),
    Some('ㄺ'),
    Some('ㄻ'),
    Some('ㄼ'),
    Some('ㄽ'),
    Some('ㄾ'),
    Some('ㄿ'),
    Some('ㅀ'),
    Some('ㅁ'),
    Some('ㅂ'),
    Some('ㅄ'),
    Some('ㅅ'),
    Some('ㅆ'),
    Some('ㅇ'),
    Some('ㅈ'),
    Some('ㅊ'),
    Some('ㅋ'),
    Some('ㅌ'),
    Some('ㅍ'),
    Some('ㅎ'),
];

pub fn has_hangul(s: &str) -> bool {
    s.chars().any(|c| {
        ('\u{AC00}'..='\u{D7A3}').contains(&c)
            || ('\u{3131}'..='\u{318E}').contains(&c)
    })
}

pub fn has_latin(s: &str) -> bool {
    s.chars().any(|c| c.is_ascii_alphabetic())
}

pub fn ends_with_hangul_batchim(s: &str) -> Option<bool> {
    let last = s.trim_end().chars().last()?;
    let code = last as u32;
    if (0xAC00..=0xD7A3).contains(&code) {
        let jong = (code - 0xAC00) % 28;
        Some(jong != 0)
    } else if last.is_ascii_alphanumeric() {
        // Heuristic for batchim after English/digits in Korean sentences.
        let lower = last.to_ascii_lowercase();
        let has_coda = matches!(
            lower,
            'b' | 'c' | 'k' | 'l' | 'm' | 'n' | 'p' | 'q' | 't' | '0' | '1' | '3' | '6' | '7' | '8'
        );
        Some(has_coda)
    } else {
        None
    }
}

/// Decomposes Hangul syllables into compatibility Jamo while normalizing spaces/punctuation.
pub fn decompose_to_jamo(s: &str) -> Vec<char> {
    let nfc = compose_hangul_nfc(s);
    let mut out = Vec::with_capacity(nfc.len() * 2);
    let mut prev_had_non_ng_coda = false;
    for ch in nfc.chars() {
        let code = ch as u32;
        if (0xAC00..=0xD7A3).contains(&code) {
            let offset = code - 0xAC00;
            let cho = (offset / (21 * 28)) as usize;
            let jung = ((offset % (21 * 28)) / 28) as usize;
            let jong = (offset % 28) as usize;
            // Korean liaison (연음): when a non-'ㅇ' coda is followed by a silent onset 'ㅇ',
            // omit the silent 'ㅇ' so "후철이" == "후처리" and "타임아웃" == "타이마웃".
            let onset = CHOSEONG[cho];
            if !(onset == 'ㅇ' && prev_had_non_ng_coda) {
                out.push(onset);
            }
            push_decomposed_vowel(JUNGSEONG[jung], &mut out);
            if let Some(j) = JONGSEONG[jong] {
                push_decomposed_coda(j, &mut out);
                prev_had_non_ng_coda = j != 'ㅇ';
            } else {
                prev_had_non_ng_coda = false;
            }
        } else if ch.is_alphanumeric() {
            prev_had_non_ng_coda = false;
            for lc in ch.to_lowercase() {
                out.push(lc);
            }
        } else {
            prev_had_non_ng_coda = false;
        }
    }
    out
}

fn push_decomposed_vowel(v: char, out: &mut Vec<char>) {
    match v {
        'ㅘ' => {
            out.push('ㅗ');
            out.push('ㅏ');
        }
        'ㅙ' => {
            out.push('ㅗ');
            out.push('ㅐ');
        }
        'ㅚ' => {
            out.push('ㅗ');
            out.push('ㅔ');
        }
        'ㅝ' => {
            out.push('ㅜ');
            out.push('ㅓ');
        }
        'ㅞ' => {
            out.push('ㅜ');
            out.push('ㅔ');
        }
        'ㅟ' => {
            out.push('ㅜ');
            out.push('ㅣ');
        }
        'ㅢ' => {
            out.push('ㅡ');
            out.push('ㅣ');
        }
        _ => out.push(v),
    }
}

fn push_decomposed_coda(c: char, out: &mut Vec<char>) {
    match c {
        'ㄳ' => {
            out.push('ㄱ');
            out.push('ㅅ');
        }
        'ㄵ' => {
            out.push('ㄴ');
            out.push('ㅈ');
        }
        'ㄶ' => {
            out.push('ㄴ');
            out.push('ㅎ');
        }
        'ㄺ' => {
            out.push('ㄹ');
            out.push('ㄱ');
        }
        'ㄻ' => {
            out.push('ㄹ');
            out.push('ㅁ');
        }
        'ㄼ' => {
            out.push('ㄹ');
            out.push('ㅂ');
        }
        'ㄽ' => {
            out.push('ㄹ');
            out.push('ㅅ');
        }
        'ㄾ' => {
            out.push('ㄹ');
            out.push('ㅌ');
        }
        'ㄿ' => {
            out.push('ㄹ');
            out.push('ㅍ');
        }
        'ㅀ' => {
            out.push('ㄹ');
            out.push('ㅎ');
        }
        'ㅄ' => {
            out.push('ㅂ');
            out.push('ㅅ');
        }
        _ => out.push(c),
    }
}

fn jamo_sub_cost(a: char, b: char) -> f32 {
    if a == b {
        return 0.0;
    }
    // Confusable Korean vowels
    let vowel_pair = matches!(
        (a, b),
        ('ㅐ', 'ㅔ')
            | ('ㅔ', 'ㅐ')
            | ('ㅒ', 'ㅖ')
            | ('ㅖ', 'ㅒ')
            | ('ㅏ', 'ㅓ')
            | ('ㅓ', 'ㅏ')
            | ('ㅗ', 'ㅜ')
            | ('ㅜ', 'ㅗ')
            | ('ㅓ', 'ㅡ')
            | ('ㅡ', 'ㅓ')
            | ('ㅑ', 'ㅕ')
            | ('ㅕ', 'ㅑ')
    );
    if vowel_pair {
        return 0.25;
    }

    // Same-place or common Korean ASR consonant confusions
    let same_group = [
        &['ㄱ', 'ㅋ', 'ㄲ'][..],
        &['ㄷ', 'ㅌ', 'ㄸ'][..],
        &['ㅂ', 'ㅍ', 'ㅃ'][..],
        &['ㅅ', 'ㅆ', 'ㅈ', 'ㅊ', 'ㅉ'][..],
        &['ㄴ', 'ㄹ'][..],
        &['ㅇ', 'ㅎ'][..],
    ]
    .iter()
    .any(|g| g.contains(&a) && g.contains(&b));

    if same_group {
        0.30
    } else {
        1.0
    }
}

fn weighted_levenshtein_similarity(a: &[char], b: &[char]) -> f32 {
    if a.is_empty() && b.is_empty() {
        return 1.0;
    }
    if a.is_empty() || b.is_empty() {
        return 0.0;
    }
    let n = a.len();
    let m = b.len();
    let mut prev: Vec<f32> = (0..=m).map(|j| j as f32 * 0.85).collect();
    let mut curr = vec![0.0_f32; m + 1];

    for i in 1..=n {
        curr[0] = i as f32 * 0.85;
        for j in 1..=m {
            let sub = prev[j - 1] + jamo_sub_cost(a[i - 1], b[j - 1]);
            // Epenthetic 'ㅡ' or 'ㅇ' in Korean loanwords has lower insert/delete penalty.
            let del_cost = if a[i - 1] == 'ㅡ' || a[i - 1] == 'ㅇ' {
                0.35
            } else {
                0.85
            };
            let ins_cost = if b[j - 1] == 'ㅡ' || b[j - 1] == 'ㅇ' {
                0.35
            } else {
                0.85
            };
            let del = prev[j] + del_cost;
            let ins = curr[j - 1] + ins_cost;
            curr[j] = sub.min(del).min(ins);
        }
        std::mem::swap(&mut prev, &mut curr);
    }

    let max_len = (n.max(m)) as f32;
    (1.0 - (prev[m] / max_len)).clamp(0.0, 1.0)
}

pub fn jamo_similarity(a: &str, b: &str) -> f32 {
    let ja = decompose_to_jamo(a);
    let jb = decompose_to_jamo(b);
    weighted_levenshtein_similarity(&ja, &jb)
}

/// Converts a Latin / English word or acronym into an approximate Korean Jamo skeleton
/// so cross-script edits (e.g. "리액트" <-> "React", "수파베이스" <-> "Supabase") are recognized
/// as phonetic/script preferences rather than unrelated thought changes.
pub fn latin_to_jamo_skeleton(input: &str) -> Vec<char> {
    let trimmed = input.trim();
    if trimmed.is_empty() {
        return Vec::new();
    }

    // All-uppercase short acronym (e.g., PR, API, DB, UI, CLI, SDK, LLM, SQL)
    let alpha_only: String = trimmed.chars().filter(|c| c.is_ascii_alphabetic()).collect();
    if !alpha_only.is_empty()
        && alpha_only.len() <= 5
        && alpha_only.chars().all(|c| c.is_ascii_uppercase())
    {
        let mut acro = String::new();
        for ch in alpha_only.chars() {
            acro.push_str(match ch {
                'A' => "에이",
                'B' => "비",
                'C' => "씨",
                'D' => "디",
                'E' => "이",
                'F' => "에프",
                'G' => "지",
                'H' => "에이치",
                'I' => "아이",
                'J' => "제이",
                'K' => "케이",
                'L' => "엘",
                'M' => "엠",
                'N' => "엔",
                'O' => "오",
                'P' => "피",
                'Q' => "큐",
                'R' => "알",
                'S' => "에스",
                'T' => "티",
                'U' => "유",
                'V' => "브이",
                'W' => "더블유",
                'X' => "엑스",
                'Y' => "와이",
                'Z' => "지",
                _ => "",
            });
        }
        return decompose_to_jamo(&acro);
    }

    let bytes = trimmed.to_ascii_lowercase().into_bytes();
    let mut out = Vec::with_capacity(bytes.len() * 2);
    let mut i = 0;

    while i < bytes.len() {
        let rest = &bytes[i..];

        // Common multi-letter English/tech clusters
        if rest.starts_with(b"tion") || rest.starts_with(b"sion") {
            out.extend(['ㅅ', 'ㅕ', 'ㄴ']);
            i += 4;
            continue;
        }
        if rest.starts_with(b"script") {
            out.extend(['ㅅ', 'ㅡ', 'ㅋ', 'ㅡ', 'ㄹ', 'ㅣ', 'ㅂ', 'ㅌ', 'ㅡ']);
            i += 6;
            continue;
        }
        if rest.starts_with(b"base") {
            out.extend(['ㅂ', 'ㅔ', 'ㅇ', 'ㅣ', 'ㅅ', 'ㅡ']);
            i += 4;
            continue;
        }
        if rest.starts_with(b"type") {
            out.extend(['ㅌ', 'ㅏ', 'ㅇ', 'ㅣ', 'ㅂ']);
            i += 4;
            continue;
        }
        if rest.starts_with(b"react") {
            out.extend(['ㄹ', 'ㅣ', 'ㅇ', 'ㅐ', 'ㄱ', 'ㅌ', 'ㅡ']);
            i += 5;
            continue;
        }
        if rest.starts_with(b"sh") {
            out.extend(['ㅅ', 'ㅠ']);
            i += 2;
            continue;
        }
        if rest.starts_with(b"ch") {
            out.push('ㅊ');
            i += 2;
            continue;
        }
        if rest.starts_with(b"th") {
            out.push('ㅅ');
            i += 2;
            continue;
        }
        if rest.starts_with(b"ph") {
            out.push('ㅍ');
            i += 2;
            continue;
        }
        if rest.starts_with(b"ng") {
            out.push('ㅇ');
            i += 2;
            continue;
        }
        if rest.starts_with(b"que") {
            out.extend(['ㅋ', 'ㅜ', 'ㅓ']);
            i += 3;
            continue;
        }
        if rest.starts_with(b"qu") {
            out.extend(['ㅋ', 'ㅜ']);
            i += 2;
            continue;
        }
        if rest.starts_with(b"oo") {
            out.push('ㅜ');
            i += 2;
            continue;
        }
        if rest.starts_with(b"ee") || rest.starts_with(b"ea") {
            out.push('ㅣ');
            i += 2;
            continue;
        }
        if rest.starts_with(b"ai") || rest.starts_with(b"ay") {
            out.extend(['ㅔ', 'ㅇ', 'ㅣ']);
            i += 2;
            continue;
        }
        if rest.starts_with(b"ou") || rest.starts_with(b"ow") {
            out.extend(['ㅏ', 'ㅜ']);
            i += 2;
            continue;
        }
        if rest.starts_with(b"au") || rest.starts_with(b"aw") {
            out.push('ㅗ');
            i += 2;
            continue;
        }

        let b = bytes[i];
        let next = bytes.get(i + 1).copied();
        let at_end = i + 1 == bytes.len();

        match b {
            b'a' => {
                if next.is_some() && !at_end && matches!(bytes.get(i + 2), Some(b'e')) {
                    out.extend(['ㅔ', 'ㅇ', 'ㅣ']);
                } else {
                    out.push('ㅏ');
                }
            }
            b'e' => {
                // Silent trailing 'e' after consonant in English loanwords
                if at_end && i > 1 {
                    // skip silent e
                } else {
                    out.push('ㅔ');
                }
            }
            b'i' => out.push('ㅣ'),
            b'o' => out.push('ㅗ'),
            b'u' => out.push('ㅜ'),
            b'y' => out.push('ㅣ'),
            b'b' => out.push('ㅂ'),
            b'c' => {
                if matches!(next, Some(b'e' | b'i' | b'y')) {
                    out.push('ㅅ');
                } else {
                    out.push('ㅋ');
                }
            }
            b'd' => out.push('ㄷ'),
            b'f' => out.push('ㅍ'),
            b'g' => {
                if matches!(next, Some(b'e' | b'i' | b'y')) {
                    out.push('ㅈ');
                } else {
                    out.push('ㄱ');
                }
            }
            b'h' => out.push('ㅎ'),
            b'j' => out.push('ㅈ'),
            b'k' => out.push('ㅋ'),
            b'l' | b'r' => out.push('ㄹ'),
            b'm' => out.push('ㅁ'),
            b'n' => out.push('ㄴ'),
            b'p' => out.push('ㅍ'),
            b'q' => out.push('ㅋ'),
            b's' => out.push('ㅅ'),
            b't' => out.push('ㅌ'),
            b'v' => out.push('ㅂ'),
            b'w' => out.push('ㅗ'),
            b'x' => out.extend(['ㄱ', 'ㅅ']),
            b'z' => out.push('ㅈ'),
            b'0'..=b'9' => out.push(b as char),
            _ => {}
        }
        i += 1;
    }

    out
}

/// Computes phonetic/orthographic similarity across Hangul and Latin/multilingual scripts.
pub fn cross_script_similarity(a: &str, b: &str) -> f32 {
    let a_trim = a.trim();
    let b_trim = b.trim();
    if a_trim.eq_ignore_ascii_case(b_trim) {
        return 1.0;
    }

    let direct = jamo_similarity(a_trim, b_trim);

    let a_hangul = has_hangul(a_trim);
    let b_hangul = has_hangul(b_trim);
    let a_latin = has_latin(a_trim);
    let b_latin = has_latin(b_trim);

    let mut best = direct;
    if a_hangul && b_latin {
        let ja = decompose_to_jamo(a_trim);
        let jb = latin_to_jamo_skeleton(b_trim);
        best = best.max(weighted_levenshtein_similarity(&ja, &jb));
    } else if b_hangul && a_latin {
        let ja = latin_to_jamo_skeleton(a_trim);
        let jb = decompose_to_jamo(b_trim);
        best = best.max(weighted_levenshtein_similarity(&ja, &jb));
    }

    best
}

/// Scores candidate recognition vocabulary against a draft transcript (e.g. Apple Speech live preview)
/// using Korean liaison-normalized & cross-script phonetic similarity.
/// Returns only the top-K candidates whose phonetic similarity >= `min_similarity`.
pub fn select_relevant_vocab(
    draft_text: &str,
    candidates: &[String],
    max_results: usize,
    min_similarity: f32,
) -> Vec<String> {
    if draft_text.trim().is_empty() || candidates.is_empty() || max_results == 0 {
        return Vec::new();
    }

    // Tokenize draft into cleaned 1-word stems (Korean particle stripped) + 2-word bigrams
    let raw_tokens: Vec<String> = draft_text
        .split_whitespace()
        .map(|tok| {
            let (_, core, _) = crate::codeswitch::split_leading_trailing_punct(tok);
            let (stem, _) = crate::codeswitch::split_korean_particle(core);
            stem.to_string()
        })
        .filter(|s| !s.is_empty())
        .collect();

    if raw_tokens.is_empty() {
        return Vec::new();
    }

    let mut ngrams: Vec<String> = raw_tokens.clone();
    for i in 0..raw_tokens.len().saturating_sub(1) {
        ngrams.push(format!("{} {}", raw_tokens[i], raw_tokens[i + 1]));
        ngrams.push(format!("{}{}", raw_tokens[i], raw_tokens[i + 1]));
    }

    let mut scored: Vec<(String, f32)> = Vec::new();
    let mut seen_lower = std::collections::HashSet::new();

    for cand in candidates {
        let trimmed = cand.trim();
        if trimmed.is_empty() {
            continue;
        }
        let low = trimmed.to_lowercase();
        if !seen_lower.insert(low) {
            continue;
        }

        let mut best_sim: f32 = 0.0;
        for ng in &ngrams {
            let sim = cross_script_similarity(ng, trimmed);
            if sim > best_sim {
                best_sim = sim;
            }
            if best_sim >= 0.99 {
                break;
            }
        }

        if best_sim >= min_similarity {
            scored.push((trimmed.to_string(), best_sim));
        }
    }

    scored.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    scored.into_iter().take(max_results).map(|(w, _)| w).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hangul_phonetic_typos_have_high_similarity() {
        assert!(jamo_similarity("리엑트", "리액트") >= 0.85);
        assert!(jamo_similarity("수파베이스", "슈파베이스") >= 0.80);
        assert!(jamo_similarity("개발", "게발") >= 0.80);
        // Korean liaison normalization: 후철이 == 후처리, 타임아웃 == 타이마웃
        assert!((jamo_similarity("후철이", "후처리") - 1.0).abs() < 1e-5);
        assert!((jamo_similarity("타임아웃", "타이마웃") - 1.0).abs() < 1e-5);
    }

    #[test]
    fn cross_script_recognizes_korean_to_english_loanwords() {
        assert!(cross_script_similarity("리액트", "React") >= 0.85);
        assert!(cross_script_similarity("수파베이스", "Supabase") >= 0.72);
        assert!(cross_script_similarity("타입스크립트", "TypeScript") >= 0.75);
        assert!(cross_script_similarity("에이피아이", "API") >= 0.85);
    }

    #[test]
    fn unrelated_meaning_changes_have_low_similarity() {
        assert!(cross_script_similarity("파스타", "삼겹살") < 0.40);
        assert!(cross_script_similarity("슬랙", "이메일") < 0.45);
        assert!(jamo_similarity("화", "목") < 0.45);
    }

    #[test]
    fn selects_only_phonetically_relevant_top_k_vocab() {
        let draft = "수파베이스에서 후철이 로직이랑 쿠버네테스 봐줘";
        let candidates: Vec<String> = vec![
            "PostgreSQL".into(),
            "Supabase".into(),
            "FastAPI".into(),
            "후처리".into(),
            "Tailwind".into(),
            "Kubernetes".into(),
        ];
        let picked = select_relevant_vocab(draft, &candidates, 5, 0.60);
        assert!(picked.contains(&"후처리".to_string()), "picked={picked:?}");
        assert!(picked.contains(&"Supabase".to_string()), "picked={picked:?}");
        assert!(picked.contains(&"Kubernetes".to_string()), "picked={picked:?}");
        assert!(!picked.contains(&"PostgreSQL".to_string()), "picked={picked:?}");
        assert!(!picked.contains(&"Tailwind".to_string()), "picked={picked:?}");
    }
}
