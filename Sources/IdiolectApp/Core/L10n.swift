import Foundation

enum AppUILanguage: String, CaseIterable, Codable, Identifiable, Sendable {
    case system
    case korean
    case english
    case japanese
    case chinese

    var id: String { rawValue }

    enum Resolved: Sendable {
        case ko, en, ja, zh
    }

    var resolved: Resolved {
        switch self {
        case .korean: return .ko
        case .english: return .en
        case .japanese: return .ja
        case .chinese: return .zh
        case .system:
            let pref = Locale.preferredLanguages.first?.lowercased() ?? "en"
            if pref.hasPrefix("ko") { return .ko }
            if pref.hasPrefix("ja") { return .ja }
            if pref.hasPrefix("zh") { return .zh }
            return .en
        }
    }

    var resolvedIsKorean: Bool {
        resolved == .ko
    }

    var displayLabel: String {
        switch self {
        case .system: return "Auto"
        case .korean: return "한국어"
        case .english: return "English"
        case .japanese: return "日本語"
        case .chinese: return "中文"
        }
    }
}

enum DictationLanguage: String, CaseIterable, Codable, Identifiable, Sendable {
    case koreanEnglish = "ko-en"
    case english = "en"
    case japaneseEnglish = "ja-en"
    case chineseEnglish = "zh-en"

    var id: String { rawValue }

    var title: String {
        switch self {
        case .koreanEnglish: return "한국어 · 한영 (Ko-En)"
        case .english: return "English (Global)"
        case .japaneseEnglish: return "日本語 · 日英 (Ja-En)"
        case .chineseEnglish: return "中文 · 中英 (Zh-En)"
        }
    }

    var subtitle: String {
        switch self {
        case .koreanEnglish: return "Korean + English"
        case .english: return "English"
        case .japaneseEnglish: return "Japanese + English"
        case .chineseEnglish: return "Chinese + English"
        }
    }

    var speechLocaleId: String {
        switch self {
        case .koreanEnglish: return "ko-KR"
        case .english: return "en-US"
        case .japaneseEnglish: return "ja-JP"
        case .chineseEnglish: return "zh-CN"
        }
    }

    var mlxLanguageName: String {
        switch self {
        case .koreanEnglish: return "Korean"
        case .english: return "English"
        case .japaneseEnglish: return "Japanese"
        case .chineseEnglish: return "Chinese"
        }
    }

    var recommendedHFRepo: String {
        "lCREEl/idiolect-asr-0.6b-global-v0.8-8bit"
    }

    var calibrationPrompts: [String] {
        switch self {
        case .koreanEnglish:
            return [
                "안녕, 이제부터 내 목소리랑 말투를 천천히 익혀줘.",
                "오늘 오후 세 시에 회의 일정이 있어서 미리 메모해 둘게.",
                "내가 자주 쓰는 표현은 쓸수록 알아서 기억하고 맞춰줘.",
                "메신저에서는 편하게, 이메일이나 문서에서는 깔끔하게 적어줘.",
                "틀린 글자를 고치면 다음부터는 똑같은 실수 안 하게 배워줘."
            ]
        case .english:
            return [
                "Hi, please start learning my voice and speaking rhythm.",
                "I have a quick meeting at three thirty this afternoon.",
                "Remember the words and names I use most often across apps.",
                "Keep messages casual in chat, and clean in emails or docs.",
                "Whenever I fix a typo, learn it quietly for next time."
            ]
        case .japaneseEnglish:
            return [
                "こんにちは、これから私の声と話し方を少しずつ覚えてください。",
                "今日の午後三時半からミーティングがあるのでメモしておきます。",
                "よく使う専門用語や名前は使うほど自動で覚えてほしいです。",
                "チャットでは自然に、メールやドキュメントでは丁寧に整えてください。",
                "誤字を直したら次からは同じミスをしないように学習してください。"
            ]
        case .chineseEnglish:
            return [
                "你好，从现在开始慢慢熟悉我的声音和说话习惯吧。",
                "今天下午三点半有个会议，我先在这里记一下。",
                "我常用的词汇和专有名词，希望你越用越能自动记住。",
                "聊天时自然一点，写邮件和文档时帮我整理得更清晰。",
                "如果我修改了错别字，下次请自动帮我纠正过来。"
            ]
        }
    }
}

enum L10n {
    static func t(
        _ ko: String,
        _ en: String,
        ja: String? = nil,
        zh: String? = nil,
        lang: AppUILanguage
    ) -> String {
        switch lang.resolved {
        case .ko: return ko
        case .en: return en
        case .ja: return ja ?? en
        case .zh: return zh ?? en
        }
    }
}
