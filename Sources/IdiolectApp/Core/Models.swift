import Foundation

enum AppCategory: String, Codable, CaseIterable, Identifiable, Sendable {
    case code
    case terminal
    case messenger
    case mail
    case document
    case general

    var id: String { rawValue }

    var displayName: String {
        switch self {
        case .code: return "코드 / IDE"
        case .terminal: return "터미널"
        case .messenger: return "메신저"
        case .mail: return "이메일"
        case .document: return "문서 / 메모"
        case .general: return "일반"
        }
    }

    var shortBadge: String {
        switch self {
        case .code: return "Code"
        case .terminal: return "Term"
        case .messenger: return "Chat"
        case .mail: return "Mail"
        case .document: return "Note"
        case .general: return "General"
        }
    }

    var symbolName: String {
        switch self {
        case .code: return "chevron.left.forwardslash.chevron.right"
        case .terminal: return "terminal"
        case .messenger: return "bubble.left.and.bubble.right"
        case .mail: return "envelope"
        case .document: return "doc.text"
        case .general: return "macwindow"
        }
    }
}

enum ScriptPreference: String, Codable, CaseIterable, Sendable {
    case english
    case hangul
    case auto

    var label: String {
        switch self {
        case .english: return "영문 고정"
        case .hangul: return "한글 고정"
        case .auto: return "앱 문맥 자동"
        }
    }
}

enum LexiconSource: String, Codable, Sendable {
    case builtinSeed = "builtin_seed"
    case user
    case autoLearned = "auto_learned"
    case approved

    var label: String {
        switch self {
        case .builtinSeed: return "기본 시드"
        case .user: return "직접 등록"
        case .autoLearned: return "자동 학습"
        case .approved: return "승인됨"
        }
    }
}

struct LexiconEntry: Codable, Identifiable, Sendable, Equatable {
    let id: Int64
    let spokenForms: [String]
    let englishForm: String
    let hangulForm: String
    var preference: ScriptPreference
    let appScope: String?
    let priority: Int
    let source: LexiconSource
    let hitCount: Int64

    enum CodingKeys: String, CodingKey {
        case id
        case spokenForms = "spoken_forms"
        case englishForm = "english_form"
        case hangulForm = "hangul_form"
        case preference
        case appScope = "app_scope"
        case priority
        case source
        case hitCount = "hit_count"
    }
}

enum EndingTone: String, Codable, CaseIterable, Sendable {
    case preserve
    case casual
    case polite

    var label: String {
        switch self {
        case .preserve: return "원문 어미 유지"
        case .casual: return "간결체"
        case .polite: return "존댓말 보정"
        }
    }
}

struct AppProfile: Codable, Identifiable, Sendable, Equatable {
    let category: AppCategory
    var displayName: String
    var preferEnglishTechTerms: Bool
    var appendPeriod: Bool
    var smartPunctuation: Bool
    var trailingNewline: Bool
    var endingTone: EndingTone
    var priorityTerms: [String]

    var id: AppCategory { category }

    enum CodingKeys: String, CodingKey {
        case category
        case displayName = "display_name"
        case preferEnglishTechTerms = "prefer_english_tech_terms"
        case appendPeriod = "append_period"
        case smartPunctuation = "smart_punctuation"
        case trailingNewline = "trailing_newline"
        case endingTone = "ending_tone"
        case priorityTerms = "priority_terms"
    }

    init(
        category: AppCategory,
        displayName: String,
        preferEnglishTechTerms: Bool,
        appendPeriod: Bool,
        smartPunctuation: Bool = true,
        trailingNewline: Bool,
        endingTone: EndingTone,
        priorityTerms: [String]
    ) {
        self.category = category
        self.displayName = displayName
        self.preferEnglishTechTerms = preferEnglishTechTerms
        self.appendPeriod = appendPeriod
        self.smartPunctuation = smartPunctuation
        self.trailingNewline = trailingNewline
        self.endingTone = endingTone
        self.priorityTerms = priorityTerms
    }

    init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        category = try c.decode(AppCategory.self, forKey: .category)
        displayName = try c.decode(String.self, forKey: .displayName)
        preferEnglishTechTerms = try c.decode(Bool.self, forKey: .preferEnglishTechTerms)
        appendPeriod = try c.decode(Bool.self, forKey: .appendPeriod)
        smartPunctuation = (try? c.decodeIfPresent(Bool.self, forKey: .smartPunctuation)) ?? true
        trailingNewline = try c.decode(Bool.self, forKey: .trailingNewline)
        endingTone = try c.decode(EndingTone.self, forKey: .endingTone)
        priorityTerms = try c.decode([String].self, forKey: .priorityTerms)
    }
}

struct AppStyleOverride: Codable, Identifiable, Sendable, Equatable {
    let bundleId: String
    var appName: String
    var category: AppCategory
    var useCustomStyle: Bool
    var preferEnglishTechTerms: Bool
    var appendPeriod: Bool
    var smartPunctuation: Bool
    var trailingNewline: Bool
    var endingTone: EndingTone
    var useCount: Int64
    var lastUsedAt: String

    var id: String { bundleId }

    enum CodingKeys: String, CodingKey {
        case bundleId = "bundle_id"
        case appName = "app_name"
        case category
        case useCustomStyle = "use_custom_style"
        case preferEnglishTechTerms = "prefer_english_tech_terms"
        case appendPeriod = "append_period"
        case smartPunctuation = "smart_punctuation"
        case trailingNewline = "trailing_newline"
        case endingTone = "ending_tone"
        case useCount = "use_count"
        case lastUsedAt = "last_used_at"
    }
}

enum LearningDecision: String, Codable, Sendable {
    case autoApplied = "auto_applied"
    case pendingCandidate = "pending_candidate"
    case rejectedThoughtChange = "rejected_thought_change"
    case noOp = "no_op"
}

struct LearningEvent: Codable, Identifiable, Sendable, Equatable {
    let id: Int64
    let injectedText: String
    let editedText: String
    let beforeTerm: String
    let afterTerm: String
    let similarity: Double
    let editRatio: Double
    let decision: LearningDecision
    let reason: String
    let appCategory: AppCategory
    let createdLexiconId: Int64?
    let undone: Bool
    let createdAt: String

    enum CodingKeys: String, CodingKey {
        case id
        case injectedText = "injected_text"
        case editedText = "edited_text"
        case beforeTerm = "before_term"
        case afterTerm = "after_term"
        case similarity
        case editRatio = "edit_ratio"
        case decision
        case reason
        case appCategory = "app_category"
        case createdLexiconId = "created_lexicon_id"
        case undone
        case createdAt = "created_at"
    }
}

struct CadenceStats: Codable, Sendable, Equatable {
    let ewmaSpeechRatio: Double
    let medianPauseMs: Double
    let commaPauseThresholdMs: Double
    let stitchGraceMs: Double
    let sampleCount: Int64

    enum CodingKeys: String, CodingKey {
        case ewmaSpeechRatio = "ewma_speech_ratio"
        case medianPauseMs = "median_pause_ms"
        case commaPauseThresholdMs = "comma_pause_threshold_ms"
        case stitchGraceMs = "stitch_grace_ms"
        case sampleCount = "sample_count"
    }

    static let initial = CadenceStats(
        ewmaSpeechRatio: 0.65,
        medianPauseMs: 420,
        commaPauseThresholdMs: 520,
        stitchGraceMs: 1400,
        sampleCount: 0
    )
}

struct UtteranceRecord: Codable, Identifiable, Sendable, Equatable {
    let id: Int64
    let rawText: String
    let cleanedText: String
    let appCategory: AppCategory
    let engineUsed: String
    let polishMs: Double
    let createdAt: String

    enum CodingKeys: String, CodingKey {
        case id
        case rawText = "raw_text"
        case cleanedText = "cleaned_text"
        case appCategory = "app_category"
        case engineUsed = "engine_used"
        case polishMs = "polish_ms"
        case createdAt = "created_at"
    }
}

struct CoreSnapshot: Codable, Sendable {
    let lexicon: [LexiconEntry]
    let customFillers: [String]
    let profiles: [AppProfile]
    let appOverrides: [AppStyleOverride]
    let learningEvents: [LearningEvent]
    let cadence: CadenceStats
    let historyOptIn: Bool
    let utterances: [UtteranceRecord]

    enum CodingKeys: String, CodingKey {
        case lexicon
        case customFillers = "custom_fillers"
        case profiles
        case appOverrides = "app_overrides"
        case learningEvents = "learning_events"
        case cadence
        case historyOptIn = "history_opt_in"
        case utterances
    }

    init(
        lexicon: [LexiconEntry],
        customFillers: [String],
        profiles: [AppProfile],
        appOverrides: [AppStyleOverride] = [],
        learningEvents: [LearningEvent],
        cadence: CadenceStats,
        historyOptIn: Bool,
        utterances: [UtteranceRecord]
    ) {
        self.lexicon = lexicon
        self.customFillers = customFillers
        self.profiles = profiles
        self.appOverrides = appOverrides
        self.learningEvents = learningEvents
        self.cadence = cadence
        self.historyOptIn = historyOptIn
        self.utterances = utterances
    }

    init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        lexicon = try c.decode([LexiconEntry].self, forKey: .lexicon)
        customFillers = try c.decode([String].self, forKey: .customFillers)
        profiles = try c.decode([AppProfile].self, forKey: .profiles)
        appOverrides = (try? c.decodeIfPresent([AppStyleOverride].self, forKey: .appOverrides)) ?? []
        learningEvents = try c.decode([LearningEvent].self, forKey: .learningEvents)
        cadence = try c.decode(CadenceStats.self, forKey: .cadence)
        historyOptIn = try c.decode(Bool.self, forKey: .historyOptIn)
        utterances = try c.decode([UtteranceRecord].self, forKey: .utterances)
    }
}

struct PolishReport: Codable, Sendable {
    let rawText: String
    let cleanedText: String
    let removedFillers: [String]
    let appliedRepairs: [String]
    let appliedTerms: [String]
    let appCategory: AppCategory

    enum CodingKeys: String, CodingKey {
        case rawText = "raw_text"
        case cleanedText = "cleaned_text"
        case removedFillers = "removed_fillers"
        case appliedRepairs = "applied_repairs"
        case appliedTerms = "applied_terms"
        case appCategory = "app_category"
    }
}

struct PolishResponseData: Codable, Sendable {
    let report: PolishReport
    let polishMs: Double

    enum CodingKeys: String, CodingKey {
        case report
        case polishMs = "polish_ms"
    }
}

struct ValidateLlmData: Codable, Sendable {
    let accepted: Bool
    let finalText: String

    enum CodingKeys: String, CodingKey {
        case accepted
        case finalText = "final_text"
    }
}

struct PcmSummaryData: Codable, Sendable {
    let inputSamples: Int
    let outputSamples: Int
    let durationMs: Int64
    let speechMs: Int64
    let pauseSegments: [Int64]
    let compactedSilences: Int
    let cadence: CadenceStats

    enum CodingKeys: String, CodingKey {
        case inputSamples = "input_samples"
        case outputSamples = "output_samples"
        case durationMs = "duration_ms"
        case speechMs = "speech_ms"
        case pauseSegments = "pause_segments"
        case compactedSilences = "compacted_silences"
        case cadence
    }
}

enum HudPlacement: String, Codable, CaseIterable, Identifiable, Sendable {
    case notch
    case bottom
    case menuBarOnly

    var id: String { rawValue }

    var label: String {
        switch self {
        case .notch: return "상단 노치"
        case .bottom: return "하단 캡슐"
        case .menuBarOnly: return "메뉴바만"
        }
    }

    func localizedLabel(lang: AppUILanguage) -> String {
        switch self {
        case .notch: return L10n.t("상단 노치", "Top Notch", ja: "上部ノッチ", zh: "顶部刘海", lang: lang)
        case .bottom: return L10n.t("하단 캡슐", "Bottom Pill", ja: "下部カプセル", zh: "底部胶囊", lang: lang)
        case .menuBarOnly: return L10n.t("메뉴바만", "Menu Bar Only", ja: "メニューバーのみ", zh: "仅菜单栏", lang: lang)
        }
    }
}

struct HotkeyBinding: Codable, Equatable, Sendable {
    var keyCode: UInt16
    var requiredModifiersRaw: UInt64
    var isModifierOnly: Bool
    var displayLabel: String

    static let defaultRightOption = HotkeyBinding(
        keyCode: 61,
        requiredModifiersRaw: 0,
        isModifierOnly: true,
        displayLabel: "우측 ⌥ Option"
    )

    static let presetRightCommand = HotkeyBinding(
        keyCode: 54,
        requiredModifiersRaw: 0,
        isModifierOnly: true,
        displayLabel: "우측 ⌘ Command"
    )

    static let presetOptionSpace = HotkeyBinding(
        keyCode: 49,
        requiredModifiersRaw: 1 << 19, // CGEventFlags.maskAlternate.rawValue
        isModifierOnly: false,
        displayLabel: "⌥ Space"
    )

    static let presetControlSpace = HotkeyBinding(
        keyCode: 49,
        requiredModifiersRaw: 1 << 18, // CGEventFlags.maskControl.rawValue
        isModifierOnly: false,
        displayLabel: "⌃ Space"
    )

    static let presetFnKey = HotkeyBinding(
        keyCode: 63,
        requiredModifiersRaw: 0,
        isModifierOnly: true,
        displayLabel: "Fn"
    )

    var shortHint: String { displayLabel }

    func localizedLabel(lang: AppUILanguage) -> String {
        if isModifierOnly {
            switch keyCode {
            case 61: return L10n.t("우측 ⌥ Option", "Right ⌥ Option", ja: "右 ⌥ Option", zh: "右 ⌥ Option", lang: lang)
            case 58: return L10n.t("좌측 ⌥ Option", "Left ⌥ Option", ja: "左 ⌥ Option", zh: "左 ⌥ Option", lang: lang)
            case 54: return L10n.t("우측 ⌘ Command", "Right ⌘ Command", ja: "右 ⌘ Command", zh: "右 ⌘ Command", lang: lang)
            case 55: return L10n.t("좌측 ⌘ Command", "Left ⌘ Command", ja: "左 ⌘ Command", zh: "左 ⌘ Command", lang: lang)
            case 62: return L10n.t("우측 ⌃ Control", "Right ⌃ Control", ja: "右 ⌃ Control", zh: "右 ⌃ Control", lang: lang)
            case 59: return L10n.t("좌측 ⌃ Control", "Left ⌃ Control", ja: "左 ⌃ Control", zh: "左 ⌃ Control", lang: lang)
            case 60: return L10n.t("우측 ⇧ Shift", "Right ⇧ Shift", ja: "右 ⇧ Shift", zh: "右 ⇧ Shift", lang: lang)
            case 56: return L10n.t("좌측 ⇧ Shift", "Left ⇧ Shift", ja: "左 ⇧ Shift", zh: "左 ⇧ Shift", lang: lang)
            default: return displayLabel
            }
        }
        return displayLabel
    }

    static func keyName(for keyCode: UInt16) -> String {
        switch keyCode {
        case 61: return "우측 ⌥ Option"
        case 58: return "좌측 ⌥ Option"
        case 54: return "우측 ⌘ Command"
        case 55: return "좌측 ⌘ Command"
        case 62: return "우측 ⌃ Control"
        case 59: return "좌측 ⌃ Control"
        case 60: return "우측 ⇧ Shift"
        case 56: return "좌측 ⇧ Shift"
        case 63: return "Fn"
        case 49: return "Space"
        case 36: return "Return"
        case 48: return "Tab"
        case 50: return "`"
        case 79: return "F18"
        case 80: return "F19"
        case 64: return "F17"
        case 90: return "F20"
        case 122: return "F1"
        case 120: return "F2"
        case 99: return "F3"
        case 118: return "F4"
        case 96: return "F5"
        case 97: return "F6"
        case 98: return "F7"
        case 100: return "F8"
        case 101: return "F9"
        case 109: return "F10"
        case 103: return "F11"
        case 111: return "F12"
        case 0: return "A"
        case 11: return "B"
        case 8: return "C"
        case 2: return "D"
        case 14: return "E"
        case 3: return "F"
        case 5: return "G"
        case 4: return "H"
        case 34: return "I"
        case 38: return "J"
        case 40: return "K"
        case 37: return "L"
        case 46: return "M"
        case 45: return "N"
        case 31: return "O"
        case 35: return "P"
        case 12: return "Q"
        case 15: return "R"
        case 1: return "S"
        case 17: return "T"
        case 32: return "U"
        case 9: return "V"
        case 13: return "W"
        case 7: return "X"
        case 16: return "Y"
        case 6: return "Z"
        default: return "Key \(keyCode)"
        }
    }
}

enum SpeechEngineKind: String, Codable, CaseIterable, Identifiable, Sendable {
    case appleOnDevice
    case idiolectMLX
    case compactLocalCLI
    case openAICompatible

    var id: String { rawValue }

    var title: String {
        switch self {
        case .appleOnDevice: return "기본 · Apple 온디바이스 (0MB)"
        case .idiolectMLX: return "고급 · Idiolect-ASR 0.6B (MLX 전용)"
        case .compactLocalCLI: return "Whisper 로컬 (레거시)"
        case .openAICompatible: return "외부 API (OpenAI 호환)"
        }
    }

    var shortBadge: String {
        switch self {
        case .appleOnDevice: return "Apple 기본 (0MB)"
        case .idiolectMLX: return "Idiolect MLX 0.6B"
        case .compactLocalCLI: return "Whisper 로컬"
        case .openAICompatible: return "외부 API"
        }
    }
}

enum RefinementEngineKind: String, Codable, CaseIterable, Identifiable, Sendable {
    case corePolish
    case off
    case microLlamaCpp
    case openAICompatible

    var id: String { rawValue }

    var title: String {
        switch self {
        case .corePolish: return "Idiolect Core (Rust 내장 · <1ms)"
        case .off: return "정제 끄기 (Off)"
        case .microLlamaCpp: return "초경량 로컬 LLM (llama.cpp Metal)"
        case .openAICompatible: return "외부 API (OpenAI 호환)"
        }
    }
}

enum DictationPhase: Equatable, Sendable {
    case idle
    case armed
    case recording
    case refining
    case injecting
    case done(String)
    case copiedNeedsAccessibility(String)
    case learned(LearningEvent)
    case cancelled
    case error(String)

    var isHudVisible: Bool {
        switch self {
        case .recording, .refining, .injecting, .done, .copiedNeedsAccessibility, .learned, .error:
            return true
        case .idle, .armed, .cancelled:
            return false
        }
    }
}

struct LastDictationSummary: Identifiable, Sendable {
    let id: UUID
    let timestamp: Date
    let rawText: String
    let finalText: String
    let appCategory: AppCategory
    let targetAppName: String
    let speechEngineName: String
    let refinementEngineName: String
    let sttMs: Int
    let refineMs: Int
    let injectMs: Int
    let usedFallback: Bool

    init(
        id: UUID = UUID(),
        timestamp: Date = Date(),
        rawText: String,
        finalText: String,
        appCategory: AppCategory,
        targetAppName: String,
        speechEngineName: String,
        refinementEngineName: String,
        sttMs: Int,
        refineMs: Int,
        injectMs: Int,
        usedFallback: Bool
    ) {
        self.id = id
        self.timestamp = timestamp
        self.rawText = rawText
        self.finalText = finalText
        self.appCategory = appCategory
        self.targetAppName = targetAppName
        self.speechEngineName = speechEngineName
        self.refinementEngineName = refinementEngineName
        self.sttMs = sttMs
        self.refineMs = refineMs
        self.injectMs = injectMs
        self.usedFallback = usedFallback
    }
}

struct RecognitionVocabEntry: Codable, Identifiable, Equatable, Sendable {
    static let globalScopeKey = "__global__"

    var id: UUID
    var term: String
    var scopeKey: String // "__global__" or app bundleId
    var appName: String  // "공통" or app display name
    var isAutoLearned: Bool
    var useCount: Int

    init(
        id: UUID = UUID(),
        term: String,
        scopeKey: String = RecognitionVocabEntry.globalScopeKey,
        appName: String = "공통",
        isAutoLearned: Bool = false,
        useCount: Int = 1
    ) {
        self.id = id
        self.term = term
        self.scopeKey = scopeKey
        self.appName = appName
        self.isAutoLearned = isAutoLearned
        self.useCount = useCount
    }

    var isGlobal: Bool { scopeKey == Self.globalScopeKey }
}
