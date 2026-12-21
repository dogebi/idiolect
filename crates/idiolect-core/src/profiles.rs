use crate::json::{obj, str_arr, JsonValue};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AppCategory {
    Code,
    Terminal,
    Messenger,
    Mail,
    Document,
    General,
}

impl AppCategory {
    pub fn as_str(&self) -> &'static str {
        match self {
            AppCategory::Code => "code",
            AppCategory::Terminal => "terminal",
            AppCategory::Messenger => "messenger",
            AppCategory::Mail => "mail",
            AppCategory::Document => "document",
            AppCategory::General => "general",
        }
    }

    pub fn from_str(s: &str) -> Self {
        match s.trim().to_ascii_lowercase().as_str() {
            "code" => AppCategory::Code,
            "terminal" => AppCategory::Terminal,
            "messenger" => AppCategory::Messenger,
            "mail" => AppCategory::Mail,
            "document" => AppCategory::Document,
            _ => AppCategory::General,
        }
    }

    pub fn display_name_ko(&self) -> &'static str {
        match self {
            AppCategory::Code => "코드 / IDE",
            AppCategory::Terminal => "터미널",
            AppCategory::Messenger => "메신저",
            AppCategory::Mail => "이메일",
            AppCategory::Document => "문서 / 메모",
            AppCategory::General => "일반",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EndingTone {
    Preserve,
    Casual,
    Polite,
}

impl EndingTone {
    pub fn as_str(&self) -> &'static str {
        match self {
            EndingTone::Preserve => "preserve",
            EndingTone::Casual => "casual",
            EndingTone::Polite => "polite",
        }
    }

    pub fn from_str(s: &str) -> Self {
        match s.trim().to_ascii_lowercase().as_str() {
            "casual" => EndingTone::Casual,
            "polite" => EndingTone::Polite,
            _ => EndingTone::Preserve,
        }
    }
}

#[derive(Debug, Clone)]
pub struct AppProfile {
    pub category: AppCategory,
    pub display_name: String,
    pub prefer_english_tech_terms: bool,
    pub append_period: bool,
    pub smart_punctuation: bool,
    pub trailing_newline: bool,
    pub ending_tone: EndingTone,
    pub priority_terms: Vec<String>,
}

impl AppProfile {
    pub fn to_json(&self) -> JsonValue {
        obj(vec![
            ("category", JsonValue::String(self.category.as_str().to_string())),
            ("display_name", JsonValue::String(self.display_name.clone())),
            (
                "prefer_english_tech_terms",
                JsonValue::Bool(self.prefer_english_tech_terms),
            ),
            ("append_period", JsonValue::Bool(self.append_period)),
            ("smart_punctuation", JsonValue::Bool(self.smart_punctuation)),
            ("trailing_newline", JsonValue::Bool(self.trailing_newline)),
            ("ending_tone", JsonValue::String(self.ending_tone.as_str().to_string())),
            ("priority_terms", str_arr(&self.priority_terms)),
        ])
    }

    pub fn from_json(v: &JsonValue) -> Result<Self, String> {
        let cat = AppCategory::from_str(v.get_str("category").unwrap_or("general"));
        let display_name = v
            .get_str("display_name")
            .unwrap_or_else(|| cat.display_name_ko())
            .to_string();
        let prefer_english_tech_terms = v.get_bool("prefer_english_tech_terms").unwrap_or(false);
        let append_period = v.get_bool("append_period").unwrap_or(false);
        let smart_punctuation = v.get_bool("smart_punctuation").unwrap_or(true);
        let trailing_newline = v.get_bool("trailing_newline").unwrap_or(false);
        let ending_tone = EndingTone::from_str(v.get_str("ending_tone").unwrap_or("preserve"));
        let priority_terms = v
            .get("priority_terms")
            .and_then(|a| a.as_array())
            .map(|arr| {
                arr.iter()
                    .filter_map(|x| x.as_str().map(|s| s.to_string()))
                    .collect()
            })
            .unwrap_or_default();
        Ok(Self {
            category: cat,
            display_name,
            prefer_english_tech_terms,
            append_period,
            smart_punctuation,
            trailing_newline,
            ending_tone,
            priority_terms,
        })
    }
}

#[derive(Debug, Clone)]
pub struct AppStyleOverride {
    pub bundle_id: String,
    pub app_name: String,
    pub category: AppCategory,
    pub use_custom_style: bool,
    pub prefer_english_tech_terms: bool,
    pub append_period: bool,
    pub smart_punctuation: bool,
    pub trailing_newline: bool,
    pub ending_tone: EndingTone,
    pub use_count: i64,
    pub last_used_at: String,
}

impl AppStyleOverride {
    pub fn to_json(&self) -> JsonValue {
        obj(vec![
            ("bundle_id", JsonValue::String(self.bundle_id.clone())),
            ("app_name", JsonValue::String(self.app_name.clone())),
            ("category", JsonValue::String(self.category.as_str().to_string())),
            ("use_custom_style", JsonValue::Bool(self.use_custom_style)),
            (
                "prefer_english_tech_terms",
                JsonValue::Bool(self.prefer_english_tech_terms),
            ),
            ("append_period", JsonValue::Bool(self.append_period)),
            ("smart_punctuation", JsonValue::Bool(self.smart_punctuation)),
            ("trailing_newline", JsonValue::Bool(self.trailing_newline)),
            (
                "ending_tone",
                JsonValue::String(self.ending_tone.as_str().to_string()),
            ),
            ("use_count", JsonValue::Number(self.use_count as f64)),
            ("last_used_at", JsonValue::String(self.last_used_at.clone())),
        ])
    }

    pub fn from_json(v: &JsonValue) -> Result<Self, String> {
        let bundle_id = v
            .get_str("bundle_id")
            .ok_or_else(|| "Missing bundle_id".to_string())?
            .to_string();
        let cat = AppCategory::from_str(v.get_str("category").unwrap_or("general"));
        let app_name = v.get_str("app_name").unwrap_or(&bundle_id).to_string();
        Ok(Self {
            bundle_id,
            app_name,
            category: cat,
            use_custom_style: v.get_bool("use_custom_style").unwrap_or(false),
            prefer_english_tech_terms: v.get_bool("prefer_english_tech_terms").unwrap_or(false),
            append_period: v.get_bool("append_period").unwrap_or(false),
            smart_punctuation: v.get_bool("smart_punctuation").unwrap_or(true),
            trailing_newline: v.get_bool("trailing_newline").unwrap_or(false),
            ending_tone: EndingTone::from_str(v.get_str("ending_tone").unwrap_or("preserve")),
            use_count: v.get_i64("use_count").unwrap_or(0),
            last_used_at: v.get_str("last_used_at").unwrap_or("").to_string(),
        })
    }

    pub fn apply_to(&self, base: &AppProfile) -> AppProfile {
        if !self.use_custom_style {
            return base.clone();
        }
        AppProfile {
            category: self.category,
            display_name: self.app_name.clone(),
            prefer_english_tech_terms: self.prefer_english_tech_terms,
            append_period: self.append_period,
            smart_punctuation: self.smart_punctuation,
            trailing_newline: self.trailing_newline,
            ending_tone: self.ending_tone,
            priority_terms: base.priority_terms.clone(),
        }
    }
}

pub fn default_profiles() -> Vec<AppProfile> {
    vec![
        AppProfile {
            category: AppCategory::Code,
            display_name: "코드 / IDE".to_string(),
            prefer_english_tech_terms: true,
            append_period: false,
            smart_punctuation: true,
            trailing_newline: false,
            ending_tone: EndingTone::Preserve,
            priority_terms: vec![
                "React".into(),
                "TypeScript".into(),
                "SwiftUI".into(),
                "Rust".into(),
                "PR".into(),
                "API".into(),
                "Supabase".into(),
                "async".into(),
            ],
        },
        AppProfile {
            category: AppCategory::Terminal,
            display_name: "터미널".to_string(),
            prefer_english_tech_terms: true,
            append_period: false,
            smart_punctuation: false,
            trailing_newline: false,
            ending_tone: EndingTone::Preserve,
            priority_terms: vec![
                "git".into(),
                "cargo".into(),
                "docker".into(),
                "npm".into(),
                "SSH".into(),
                "stdout".into(),
            ],
        },
        AppProfile {
            category: AppCategory::Messenger,
            display_name: "메신저".to_string(),
            prefer_english_tech_terms: false,
            append_period: false,
            smart_punctuation: true,
            trailing_newline: false,
            ending_tone: EndingTone::Preserve,
            priority_terms: vec!["Slack".into(), "PR".into(), "미팅".into()],
        },
        AppProfile {
            category: AppCategory::Mail,
            display_name: "이메일".to_string(),
            prefer_english_tech_terms: true,
            append_period: true,
            smart_punctuation: true,
            trailing_newline: false,
            ending_tone: EndingTone::Preserve,
            priority_terms: vec!["첨부".into(), "회신".into(), "일정".into()],
        },
        AppProfile {
            category: AppCategory::Document,
            display_name: "문서 / 메모".to_string(),
            prefer_english_tech_terms: true,
            append_period: true,
            smart_punctuation: true,
            trailing_newline: false,
            ending_tone: EndingTone::Preserve,
            priority_terms: vec!["아키텍처".into(), "스펙".into(), "요구사항".into()],
        },
        AppProfile {
            category: AppCategory::General,
            display_name: "일반".to_string(),
            prefer_english_tech_terms: false,
            append_period: false,
            smart_punctuation: true,
            trailing_newline: false,
            ending_tone: EndingTone::Preserve,
            priority_terms: Vec::new(),
        },
    ]
}

pub fn classify_bundle_id(bundle_id: Option<&str>, app_name: Option<&str>) -> AppCategory {
    let bid = bundle_id.unwrap_or("").to_ascii_lowercase();
    let name = app_name.unwrap_or("").to_ascii_lowercase();

    if bid.contains("vscode")
        || bid.contains("zed")
        || bid.contains("xcode")
        || bid.contains("jetbrains")
        || bid.contains("cursor")
        || bid.contains("windsurf")
        || bid.contains("antigravity")
        || bid.contains("nova")
        || bid.contains("sublimetext")
        || name.contains("code")
        || name.contains("xcode")
        || name.contains("cursor")
    {
        return AppCategory::Code;
    }

    if bid.contains("terminal")
        || bid.contains("iterm")
        || bid.contains("warp")
        || bid.contains("kitty")
        || bid.contains("alacritty")
        || bid.contains("ghostty")
        || bid.contains("wezterm")
        || name.contains("terminal")
        || name.contains("iterm")
    {
        return AppCategory::Terminal;
    }

    if bid.contains("slack")
        || bid.contains("discord")
        || bid.contains("kakao")
        || bid.contains("telegram")
        || bid.contains("mobilesms")
        || bid.contains("messages")
        || bid.contains("whatsapp")
        || bid.contains("line")
        || bid.contains("teams")
        || name.contains("slack")
        || name.contains("kakaotalk")
        || name.contains("discord")
    {
        return AppCategory::Messenger;
    }

    if bid.contains("mail")
        || bid.contains("outlook")
        || bid.contains("superhuman")
        || bid.contains("spark")
        || bid.contains("mimestream")
        || name.contains("mail")
    {
        return AppCategory::Mail;
    }

    if bid.contains("notes")
        || bid.contains("notion")
        || bid.contains("obsidian")
        || bid.contains("bear")
        || bid.contains("craft")
        || bid.contains("pages")
        || bid.contains("word")
        || bid.contains("linear")
        || name.contains("notes")
        || name.contains("notion")
        || name.contains("obsidian")
    {
        return AppCategory::Document;
    }

    AppCategory::General
}
