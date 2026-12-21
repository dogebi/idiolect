use std::fs;
use std::path::Path;

use crate::cadence::CadenceStats;
use crate::codeswitch::{default_seed_entries, LexiconEntry, LexiconSource, ScriptPreference};
use crate::json::{obj, str_arr, JsonValue};
use crate::learning::{LearningDecision, LearningEvent};
use crate::profiles::{default_profiles, AppCategory, AppProfile, AppStyleOverride, EndingTone};
use crate::sqlite::{SqlVal, SqliteDb};

#[derive(Debug, Clone)]
pub struct UtteranceRecord {
    pub id: i64,
    pub raw_text: String,
    pub cleaned_text: String,
    pub app_category: AppCategory,
    pub engine_used: String,
    pub polish_ms: f64,
    pub created_at: String,
}

impl UtteranceRecord {
    pub fn to_json(&self) -> JsonValue {
        obj(vec![
            ("id", JsonValue::Number(self.id as f64)),
            ("raw_text", JsonValue::String(self.raw_text.clone())),
            ("cleaned_text", JsonValue::String(self.cleaned_text.clone())),
            (
                "app_category",
                JsonValue::String(self.app_category.as_str().to_string()),
            ),
            ("engine_used", JsonValue::String(self.engine_used.clone())),
            ("polish_ms", JsonValue::Number(self.polish_ms)),
            ("created_at", JsonValue::String(self.created_at.clone())),
        ])
    }
}

pub struct Storage {
    db: SqliteDb,
}

impl Storage {
    pub fn open(path: &str) -> Result<Self, String> {
        let is_memory = path.is_empty() || path == ":memory:";
        let db = if is_memory {
            SqliteDb::open(":memory:")?
        } else {
            let p = Path::new(path);
            if let Some(parent) = p.parent() {
                let _ = fs::create_dir_all(parent);
            }
            let conn = SqliteDb::open(path)?;
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                let _ = fs::set_permissions(p, fs::Permissions::from_mode(0o600));
            }
            conn
        };

        let storage = Self { db };
        storage.init_schema()?;
        storage.seed_defaults_if_empty()?;
        Ok(storage)
    }

    fn init_schema(&self) -> Result<(), String> {
        self.db.execute_batch(
            "
            PRAGMA journal_mode = WAL;
            CREATE TABLE IF NOT EXISTS lexicon (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                spoken_forms_json TEXT NOT NULL,
                english_form TEXT NOT NULL,
                hangul_form TEXT NOT NULL,
                preference TEXT NOT NULL,
                app_scope TEXT,
                priority INTEGER NOT NULL DEFAULT 30,
                source TEXT NOT NULL,
                hit_count INTEGER NOT NULL DEFAULT 0,
                active INTEGER NOT NULL DEFAULT 1,
                created_at TEXT NOT NULL DEFAULT (datetime('now'))
            );

            CREATE TABLE IF NOT EXISTS habit_fillers (
                phrase TEXT PRIMARY KEY,
                active INTEGER NOT NULL DEFAULT 1
            );

            CREATE TABLE IF NOT EXISTS app_profiles (
                category TEXT PRIMARY KEY,
                display_name TEXT NOT NULL,
                prefer_english_tech_terms INTEGER NOT NULL,
                append_period INTEGER NOT NULL,
                trailing_newline INTEGER NOT NULL,
                ending_tone TEXT NOT NULL,
                priority_terms_json TEXT NOT NULL,
                smart_punctuation INTEGER NOT NULL DEFAULT 1
            );

            CREATE TABLE IF NOT EXISTS app_overrides (
                bundle_id TEXT PRIMARY KEY,
                app_name TEXT NOT NULL,
                category TEXT NOT NULL,
                use_custom_style INTEGER NOT NULL DEFAULT 0,
                prefer_english_tech_terms INTEGER NOT NULL,
                append_period INTEGER NOT NULL,
                smart_punctuation INTEGER NOT NULL DEFAULT 1,
                trailing_newline INTEGER NOT NULL DEFAULT 0,
                ending_tone TEXT NOT NULL DEFAULT 'preserve',
                use_count INTEGER NOT NULL DEFAULT 1,
                last_used_at TEXT NOT NULL DEFAULT (datetime('now'))
            );

            CREATE TABLE IF NOT EXISTS learning_events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                injected_text TEXT NOT NULL,
                edited_text TEXT NOT NULL,
                before_term TEXT NOT NULL,
                after_term TEXT NOT NULL,
                similarity REAL NOT NULL,
                edit_ratio REAL NOT NULL,
                decision TEXT NOT NULL,
                reason TEXT NOT NULL,
                app_category TEXT NOT NULL,
                created_lexicon_id INTEGER,
                undone INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL DEFAULT (datetime('now'))
            );

            CREATE TABLE IF NOT EXISTS kv_state (
                key TEXT PRIMARY KEY,
                value_json TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS utterance_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                raw_text TEXT NOT NULL,
                cleaned_text TEXT NOT NULL,
                app_category TEXT NOT NULL,
                engine_used TEXT NOT NULL,
                polish_ms REAL NOT NULL,
                created_at TEXT NOT NULL DEFAULT (datetime('now'))
            );
            ",
        )?;
        // Safe migration for pre-existing local SQLite databases
        let _ = self.db.execute(
            "ALTER TABLE app_profiles ADD COLUMN smart_punctuation INTEGER NOT NULL DEFAULT 1",
            &[],
        );
        Ok(())
    }

    fn seed_defaults_if_empty(&self) -> Result<(), String> {
        let counts = self
            .db
            .query_rows("SELECT COUNT(*) FROM app_profiles", &[], |r| r.get_i64(0))?;
        if counts.first().copied().unwrap_or(0) == 0 {
            for p in default_profiles() {
                self.upsert_profile(&p)?;
            }
        }

        let seeded = self.get_kv("seeded_v1")?;
        if seeded.is_none() {
            for e in default_seed_entries() {
                self.insert_lexicon(&e)?;
            }
            self.set_kv("seeded_v1", "true")?;
            self.set_kv("history_opt_in", "false")?;
        }
        Ok(())
    }

    fn get_kv(&self, key: &str) -> Result<Option<String>, String> {
        let rows = self.db.query_rows(
            "SELECT value_json FROM kv_state WHERE key = ?1",
            &[SqlVal::Text(key.to_string())],
            |r| r.get_string(0),
        )?;
        Ok(rows.into_iter().next())
    }

    fn set_kv(&self, key: &str, val: &str) -> Result<(), String> {
        self.db.execute(
            "INSERT OR REPLACE INTO kv_state (key, value_json) VALUES (?1, ?2)",
            &[
                SqlVal::Text(key.to_string()),
                SqlVal::Text(val.to_string()),
            ],
        )
    }

    pub fn get_history_opt_in(&self) -> Result<bool, String> {
        Ok(self.get_kv("history_opt_in")?.as_deref() == Some("true"))
    }

    pub fn set_history_opt_in(&self, enabled: bool) -> Result<(), String> {
        self.set_kv("history_opt_in", if enabled { "true" } else { "false" })
    }

    pub fn load_cadence(&self) -> Result<CadenceStats, String> {
        if let Some(json_str) = self.get_kv("cadence_stats")? {
            if let Ok(v) = JsonValue::parse(&json_str) {
                if let Some(c) = CadenceStats::from_json(&v) {
                    return Ok(c);
                }
            }
        }
        Ok(CadenceStats::default())
    }

    pub fn save_cadence(&self, cadence: &CadenceStats) -> Result<(), String> {
        self.set_kv("cadence_stats", &cadence.to_json().to_string())
    }

    pub fn list_lexicon(&self) -> Result<Vec<LexiconEntry>, String> {
        self.db.query_rows(
            "SELECT id, spoken_forms_json, english_form, hangul_form, preference, app_scope, priority, source, hit_count
             FROM lexicon WHERE active = 1 ORDER BY priority DESC, id ASC",
            &[],
            |row| {
                let spoken_json = row.get_string(1);
                let spoken_forms = JsonValue::parse(&spoken_json)
                    .ok()
                    .and_then(|v| {
                        v.as_array().map(|a| {
                            a.iter()
                                .filter_map(|x| x.as_str().map(|s| s.to_string()))
                                .collect()
                        })
                    })
                    .unwrap_or_default();
                let pref_str = row.get_string(4);
                let scope_str = row.get_opt_string(5);
                let src_str = row.get_string(7);
                LexiconEntry {
                    id: row.get_i64(0),
                    spoken_forms,
                    english_form: row.get_string(2),
                    hangul_form: row.get_string(3),
                    preference: ScriptPreference::from_str(&pref_str),
                    app_scope: scope_str.filter(|s| !s.trim().is_empty()),
                    priority: row.get_i64(6) as i32,
                    source: LexiconSource::from_str(&src_str),
                    hit_count: row.get_i64(8),
                }
            },
        )
    }

    pub fn insert_lexicon(&self, entry: &LexiconEntry) -> Result<i64, String> {
        let spoken_json = str_arr(&entry.spoken_forms).to_string();
        let scope = match entry.app_scope {
            Some(ref s) if !s.trim().is_empty() => SqlVal::Text(s.clone()),
            _ => SqlVal::Null,
        };
        self.db.execute(
            "INSERT INTO lexicon (spoken_forms_json, english_form, hangul_form, preference, app_scope, priority, source, hit_count, active)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, 1)",
            &[
                SqlVal::Text(spoken_json),
                SqlVal::Text(entry.english_form.clone()),
                SqlVal::Text(entry.hangul_form.clone()),
                SqlVal::Text(entry.preference.as_str().to_string()),
                scope,
                SqlVal::Int(entry.priority as i64),
                SqlVal::Text(entry.source.as_str().to_string()),
                SqlVal::Int(entry.hit_count),
            ],
        )?;
        Ok(self.db.last_insert_rowid())
    }

    pub fn promote_lexicon_to_global(&self, id: i64) -> Result<(), String> {
        self.db.execute(
            "UPDATE lexicon SET app_scope = NULL WHERE id = ?1",
            &[SqlVal::Int(id)],
        )
    }

    /// Inserts an app-scoped (or global) replacement rule. If the same replacement rule
    /// already exists in another app's dictionary, automatically promotes it to Global (`app_scope = NULL`).
    pub fn upsert_or_promote_lexicon(&self, entry: &LexiconEntry) -> Result<i64, String> {
        let existing = self.list_lexicon()?;
        let new_en = entry.english_form.trim().to_ascii_lowercase();
        let new_ko = entry.hangul_form.trim().to_ascii_lowercase();
        let new_spoken: Vec<String> = entry
            .spoken_forms
            .iter()
            .map(|s| s.trim().to_ascii_lowercase())
            .filter(|s| !s.is_empty())
            .collect();

        for cur in existing {
            let cur_en = cur.english_form.trim().to_ascii_lowercase();
            let cur_ko = cur.hangul_form.trim().to_ascii_lowercase();
            let same_target = cur_en == new_en && cur_ko == new_ko;
            let shares_spoken = new_spoken.is_empty()
                || cur
                    .spoken_forms
                    .iter()
                    .any(|s| new_spoken.contains(&s.trim().to_ascii_lowercase()));

            if same_target && shares_spoken {
                if cur.app_scope.is_none() || cur.app_scope == entry.app_scope {
                    return Ok(cur.id);
                }
                // Seen in a second distinct app -> promote existing rule to Common (`NULL`)!
                self.promote_lexicon_to_global(cur.id)?;
                return Ok(cur.id);
            }
        }
        self.insert_lexicon(entry)
    }

    pub fn update_lexicon_preference(
        &self,
        id: i64,
        preference: ScriptPreference,
    ) -> Result<(), String> {
        self.db.execute(
            "UPDATE lexicon SET preference = ?1 WHERE id = ?2",
            &[
                SqlVal::Text(preference.as_str().to_string()),
                SqlVal::Int(id),
            ],
        )
    }

    pub fn deactivate_lexicon(&self, id: i64) -> Result<(), String> {
        self.db.execute(
            "UPDATE lexicon SET active = 0 WHERE id = ?1",
            &[SqlVal::Int(id)],
        )
    }

    pub fn list_custom_fillers(&self) -> Result<Vec<String>, String> {
        self.db.query_rows(
            "SELECT phrase FROM habit_fillers WHERE active = 1 ORDER BY phrase ASC",
            &[],
            |r| r.get_string(0),
        )
    }

    pub fn add_custom_filler(&self, phrase: &str) -> Result<(), String> {
        let trimmed = phrase.trim();
        if !trimmed.is_empty() {
            self.db.execute(
                "INSERT OR REPLACE INTO habit_fillers (phrase, active) VALUES (?1, 1)",
                &[SqlVal::Text(trimmed.to_string())],
            )?;
        }
        Ok(())
    }

    pub fn remove_custom_filler(&self, phrase: &str) -> Result<(), String> {
        self.db.execute(
            "DELETE FROM habit_fillers WHERE phrase = ?1",
            &[SqlVal::Text(phrase.trim().to_string())],
        )
    }

    pub fn list_profiles(&self) -> Result<Vec<AppProfile>, String> {
        self.db.query_rows(
            "SELECT category, display_name, prefer_english_tech_terms, append_period, trailing_newline, ending_tone, priority_terms_json, smart_punctuation
             FROM app_profiles",
            &[],
            |row| {
                let cat_str = row.get_string(0);
                let tone_str = row.get_string(5);
                let terms_json = row.get_string(6);
                let priority_terms = JsonValue::parse(&terms_json)
                    .ok()
                    .and_then(|v| {
                        v.as_array().map(|a| {
                            a.iter()
                                .filter_map(|x| x.as_str().map(|s| s.to_string()))
                                .collect()
                        })
                    })
                    .unwrap_or_default();
                let category = AppCategory::from_str(&cat_str);
                AppProfile {
                    category,
                    display_name: row.get_string(1),
                    prefer_english_tech_terms: row.get_i64(2) != 0,
                    append_period: row.get_i64(3) != 0,
                    smart_punctuation: row.get_i64(7) != 0,
                    trailing_newline: row.get_i64(4) != 0,
                    ending_tone: EndingTone::from_str(&tone_str),
                    priority_terms,
                }
            },
        )
    }

    pub fn upsert_profile(&self, p: &AppProfile) -> Result<(), String> {
        let terms_json = str_arr(&p.priority_terms).to_string();
        self.db.execute(
            "INSERT OR REPLACE INTO app_profiles
             (category, display_name, prefer_english_tech_terms, append_period, trailing_newline, ending_tone, priority_terms_json, smart_punctuation)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8)",
            &[
                SqlVal::Text(p.category.as_str().to_string()),
                SqlVal::Text(p.display_name.clone()),
                SqlVal::Int(if p.prefer_english_tech_terms { 1 } else { 0 }),
                SqlVal::Int(if p.append_period { 1 } else { 0 }),
                SqlVal::Int(if p.trailing_newline { 1 } else { 0 }),
                SqlVal::Text(p.ending_tone.as_str().to_string()),
                SqlVal::Text(terms_json),
                SqlVal::Int(if p.smart_punctuation { 1 } else { 0 }),
            ],
        )
    }

    pub fn list_app_overrides(&self) -> Result<Vec<AppStyleOverride>, String> {
        self.db.query_rows(
            "SELECT bundle_id, app_name, category, use_custom_style, prefer_english_tech_terms, append_period, smart_punctuation, trailing_newline, ending_tone, use_count, last_used_at
             FROM app_overrides
             ORDER BY use_custom_style DESC, last_used_at DESC, use_count DESC",
            &[],
            |row| {
                let cat_str = row.get_string(2);
                let tone_str = row.get_string(8);
                AppStyleOverride {
                    bundle_id: row.get_string(0),
                    app_name: row.get_string(1),
                    category: AppCategory::from_str(&cat_str),
                    use_custom_style: row.get_i64(3) != 0,
                    prefer_english_tech_terms: row.get_i64(4) != 0,
                    append_period: row.get_i64(5) != 0,
                    smart_punctuation: row.get_i64(6) != 0,
                    trailing_newline: row.get_i64(7) != 0,
                    ending_tone: EndingTone::from_str(&tone_str),
                    use_count: row.get_i64(9),
                    last_used_at: row.get_string(10),
                }
            },
        )
    }

    pub fn get_app_override(&self, bundle_id: &str) -> Result<Option<AppStyleOverride>, String> {
        let rows = self.db.query_rows(
            "SELECT bundle_id, app_name, category, use_custom_style, prefer_english_tech_terms, append_period, smart_punctuation, trailing_newline, ending_tone, use_count, last_used_at
             FROM app_overrides
             WHERE bundle_id = ?1",
            &[SqlVal::Text(bundle_id.to_string())],
            |row| {
                let cat_str = row.get_string(2);
                let tone_str = row.get_string(8);
                AppStyleOverride {
                    bundle_id: row.get_string(0),
                    app_name: row.get_string(1),
                    category: AppCategory::from_str(&cat_str),
                    use_custom_style: row.get_i64(3) != 0,
                    prefer_english_tech_terms: row.get_i64(4) != 0,
                    append_period: row.get_i64(5) != 0,
                    smart_punctuation: row.get_i64(6) != 0,
                    trailing_newline: row.get_i64(7) != 0,
                    ending_tone: EndingTone::from_str(&tone_str),
                    use_count: row.get_i64(9),
                    last_used_at: row.get_string(10),
                }
            },
        )?;
        Ok(rows.into_iter().next())
    }

    pub fn record_app_usage(
        &self,
        bundle_id: &str,
        app_name: &str,
        category: AppCategory,
        base: &AppProfile,
    ) -> Result<(), String> {
        self.db.execute(
            "INSERT OR IGNORE INTO app_overrides
             (bundle_id, app_name, category, use_custom_style, prefer_english_tech_terms, append_period, smart_punctuation, trailing_newline, ending_tone, use_count, last_used_at)
             VALUES (?1, ?2, ?3, 0, ?4, ?5, ?6, ?7, ?8, 0, datetime('now'))",
            &[
                SqlVal::Text(bundle_id.to_string()),
                SqlVal::Text(app_name.to_string()),
                SqlVal::Text(category.as_str().to_string()),
                SqlVal::Int(if base.prefer_english_tech_terms { 1 } else { 0 }),
                SqlVal::Int(if base.append_period { 1 } else { 0 }),
                SqlVal::Int(if base.smart_punctuation { 1 } else { 0 }),
                SqlVal::Int(if base.trailing_newline { 1 } else { 0 }),
                SqlVal::Text(base.ending_tone.as_str().to_string()),
            ],
        )?;
        self.db.execute(
            "UPDATE app_overrides
             SET app_name = ?2, category = ?3, use_count = use_count + 1, last_used_at = datetime('now')
             WHERE bundle_id = ?1",
            &[
                SqlVal::Text(bundle_id.to_string()),
                SqlVal::Text(app_name.to_string()),
                SqlVal::Text(category.as_str().to_string()),
            ],
        )
    }

    pub fn upsert_app_override(&self, o: &AppStyleOverride) -> Result<(), String> {
        let existing = self.get_app_override(&o.bundle_id)?;
        let preserved_count = existing.as_ref().map(|e| e.use_count.max(o.use_count)).unwrap_or(o.use_count);
        self.db.execute(
            "INSERT OR REPLACE INTO app_overrides
             (bundle_id, app_name, category, use_custom_style, prefer_english_tech_terms, append_period, smart_punctuation, trailing_newline, ending_tone, use_count, last_used_at)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, datetime('now'))",
            &[
                SqlVal::Text(o.bundle_id.clone()),
                SqlVal::Text(o.app_name.clone()),
                SqlVal::Text(o.category.as_str().to_string()),
                SqlVal::Int(if o.use_custom_style { 1 } else { 0 }),
                SqlVal::Int(if o.prefer_english_tech_terms { 1 } else { 0 }),
                SqlVal::Int(if o.append_period { 1 } else { 0 }),
                SqlVal::Int(if o.smart_punctuation { 1 } else { 0 }),
                SqlVal::Int(if o.trailing_newline { 1 } else { 0 }),
                SqlVal::Text(o.ending_tone.as_str().to_string()),
                SqlVal::Int(preserved_count),
            ],
        )
    }

    pub fn delete_app_override(&self, bundle_id: &str) -> Result<(), String> {
        self.db.execute(
            "DELETE FROM app_overrides WHERE bundle_id = ?1",
            &[SqlVal::Text(bundle_id.to_string())],
        )
    }

    pub fn count_prior_corrections(&self, before: &str, after: &str) -> Result<i64, String> {
        let rows = self.db.query_rows(
            "SELECT COUNT(*) FROM learning_events
             WHERE lower(before_term) = lower(?1) AND lower(after_term) = lower(?2) AND undone = 0",
            &[
                SqlVal::Text(before.to_string()),
                SqlVal::Text(after.to_string()),
            ],
            |r| r.get_i64(0),
        )?;
        Ok(rows.first().copied().unwrap_or(0))
    }

    pub fn insert_learning_event(
        &self,
        injected_text: &str,
        edited_text: &str,
        before_term: &str,
        after_term: &str,
        similarity: f32,
        edit_ratio: f32,
        decision: LearningDecision,
        reason: &str,
        app_category: AppCategory,
        created_lexicon_id: Option<i64>,
    ) -> Result<i64, String> {
        let lex_val = match created_lexicon_id {
            Some(id) => SqlVal::Int(id),
            None => SqlVal::Null,
        };
        self.db.execute(
            "INSERT INTO learning_events
             (injected_text, edited_text, before_term, after_term, similarity, edit_ratio, decision, reason, app_category, created_lexicon_id, undone)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, 0)",
            &[
                SqlVal::Text(injected_text.to_string()),
                SqlVal::Text(edited_text.to_string()),
                SqlVal::Text(before_term.to_string()),
                SqlVal::Text(after_term.to_string()),
                SqlVal::Real(similarity as f64),
                SqlVal::Real(edit_ratio as f64),
                SqlVal::Text(decision.as_str().to_string()),
                SqlVal::Text(reason.to_string()),
                SqlVal::Text(app_category.as_str().to_string()),
                lex_val,
            ],
        )?;
        Ok(self.db.last_insert_rowid())
    }

    pub fn list_learning_events(&self, limit: i64) -> Result<Vec<LearningEvent>, String> {
        self.db.query_rows(
            "SELECT id, injected_text, edited_text, before_term, after_term, similarity, edit_ratio, decision, reason, app_category, created_lexicon_id, undone, created_at
             FROM learning_events ORDER BY id DESC LIMIT ?1",
            &[SqlVal::Int(limit)],
            |row| {
                let dec_str = row.get_string(7);
                let cat_str = row.get_string(9);
                LearningEvent {
                    id: row.get_i64(0),
                    injected_text: row.get_string(1),
                    edited_text: row.get_string(2),
                    before_term: row.get_string(3),
                    after_term: row.get_string(4),
                    similarity: row.get_f32(5),
                    edit_ratio: row.get_f32(6),
                    decision: LearningDecision::from_str(&dec_str),
                    reason: row.get_string(8),
                    app_category: AppCategory::from_str(&cat_str),
                    created_lexicon_id: row.get_opt_i64(10),
                    undone: row.get_i64(11) != 0,
                    created_at: row.get_string(12),
                }
            },
        )
    }

    pub fn resolve_learning_event(&self, event_id: i64, action: &str) -> Result<(), String> {
        let rows = self.db.query_rows(
            "SELECT before_term, after_term, created_lexicon_id FROM learning_events WHERE id = ?1",
            &[SqlVal::Int(event_id)],
            |r| (r.get_string(0), r.get_string(1), r.get_opt_i64(2)),
        )?;
        let Some((before_term, after_term, existing_lex_id)) = rows.into_iter().next() else {
            return Ok(());
        };

        match action {
            "undo" => {
                if let Some(lex_id) = existing_lex_id {
                    self.deactivate_lexicon(lex_id)?;
                }
                self.db.execute(
                    "UPDATE learning_events SET undone = 1 WHERE id = ?1",
                    &[SqlVal::Int(event_id)],
                )?;
            }
            "reject" => {
                if let Some(lex_id) = existing_lex_id {
                    self.deactivate_lexicon(lex_id)?;
                }
                self.db.execute(
                    "UPDATE learning_events SET decision = 'rejected_thought_change', undone = 1 WHERE id = ?1",
                    &[SqlVal::Int(event_id)],
                )?;
            }
            "approve" => {
                let lex_id = if let Some(id) = existing_lex_id {
                    self.db.execute(
                        "UPDATE lexicon SET active = 1 WHERE id = ?1",
                        &[SqlVal::Int(id)],
                    )?;
                    id
                } else {
                    let is_eng = after_term.chars().any(|c| c.is_ascii_alphabetic());
                    let entry = LexiconEntry {
                        id: 0,
                        spoken_forms: vec![before_term.clone()],
                        english_form: after_term.clone(),
                        hangul_form: if is_eng {
                            before_term.clone()
                        } else {
                            after_term.clone()
                        },
                        preference: if is_eng {
                            ScriptPreference::English
                        } else {
                            ScriptPreference::Hangul
                        },
                        app_scope: None,
                        priority: 50,
                        source: LexiconSource::Approved,
                        hit_count: 1,
                    };
                    self.insert_lexicon(&entry)?
                };
                self.db.execute(
                    "UPDATE learning_events SET decision = 'auto_applied', created_lexicon_id = ?1, undone = 0 WHERE id = ?2",
                    &[SqlVal::Int(lex_id), SqlVal::Int(event_id)],
                )?;
            }
            _ => {}
        }
        Ok(())
    }

    pub fn insert_utterance_if_opted_in(
        &self,
        raw_text: &str,
        cleaned_text: &str,
        app_category: AppCategory,
        engine_used: &str,
        polish_ms: f64,
    ) -> Result<bool, String> {
        if !self.get_history_opt_in()? {
            return Ok(false);
        }
        self.db.execute(
            "INSERT INTO utterance_history (raw_text, cleaned_text, app_category, engine_used, polish_ms)
             VALUES (?1, ?2, ?3, ?4, ?5)",
            &[
                SqlVal::Text(raw_text.to_string()),
                SqlVal::Text(cleaned_text.to_string()),
                SqlVal::Text(app_category.as_str().to_string()),
                SqlVal::Text(engine_used.to_string()),
                SqlVal::Real(polish_ms),
            ],
        )?;
        Ok(true)
    }

    pub fn list_utterances(&self, limit: i64) -> Result<Vec<UtteranceRecord>, String> {
        self.db.query_rows(
            "SELECT id, raw_text, cleaned_text, app_category, engine_used, polish_ms, created_at
             FROM utterance_history ORDER BY id DESC LIMIT ?1",
            &[SqlVal::Int(limit)],
            |row| {
                let cat = row.get_string(3);
                UtteranceRecord {
                    id: row.get_i64(0),
                    raw_text: row.get_string(1),
                    cleaned_text: row.get_string(2),
                    app_category: AppCategory::from_str(&cat),
                    engine_used: row.get_string(4),
                    polish_ms: row.get_f64(5),
                    created_at: row.get_string(6),
                }
            },
        )
    }

    pub fn clear_utterances(&self) -> Result<(), String> {
        self.db.execute("DELETE FROM utterance_history", &[])
    }

    pub fn clear_learning_events(&self) -> Result<(), String> {
        self.db.execute("DELETE FROM learning_events", &[])
    }
}
