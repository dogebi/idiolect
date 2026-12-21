import AppKit
@preconcurrency import AVFoundation
import CoreGraphics
import Foundation
import IOKit.ps
import OSLog
import SwiftUI

private let dictationLogger = Logger(subsystem: "com.leejongmin.idiolect", category: "dictation")

private final class PendingAudioQueue: @unchecked Sendable {
    private let lock = NSLock()
    private var buffers: [AVAudioPCMBuffer] = []
    private var readyEngine: SpeechEngine?

    func enqueueOrForward(_ buffer: AVAudioPCMBuffer) {
        let engine: SpeechEngine? = lock.withLock {
            if let readyEngine {
                return readyEngine
            }
            if buffers.count < 80 {
                buffers.append(buffer)
            }
            return nil
        }
        engine?.appendAudioBuffer(buffer)
    }

    func markEngineReady(_ engine: SpeechEngine) {
        let queued: [AVAudioPCMBuffer] = lock.withLock {
            readyEngine = engine
            let q = buffers
            buffers.removeAll()
            return q
        }
        for buf in queued {
            engine.appendAudioBuffer(buf)
        }
    }

    func clear() {
        lock.withLock {
            readyEngine = nil
            buffers.removeAll()
        }
    }
}

@MainActor
@Observable
final class DictationCoordinator {
    let bridge: RustBridge
    let modelCatalog = LightweightModelCatalog()

    // Core services (lazily armed when monitoring starts)
    let hotkeyManager = HotkeyManager()
    let audioCapture = AudioCaptureService()
    let appleSpeech = AppleSpeechEngine()
    let idiolectMLXSpeech = IdiolectMLXSpeechEngine()
    let textInjector = TextInjector()
    let postEditWatcher = PostEditWatcher()

    private let compactSpeech: CompactLocalSpeechEngine
    private let openAISpeech: OpenAICompatibleSpeechEngine
    private let corePolishEngine = IdiolectCorePolishEngine()
    private let offRefinementEngine = OffRefinementEngine()
    private let microLlamaEngine: LlamaCppMicroEngine
    private let openAIRefineEngine: OpenAICompatibleRefinementEngine

    private var hudController: FloatingHUDWindowController?
    private var incrementalMLXTask: Task<Void, Never>?
    private var mlxInFlightChunkTask: Task<Void, Never>?
    private var mlxCommittedSegments: [String] = []
    private var mlxCommittedSampleCursor: Int = 0

    // UI-bound state
    var phase: DictationPhase = .idle
    var committedTranscript: String = ""
    var volatileTranscript: String = ""
    var audioLevels: [Float] = Array(repeating: 0.12, count: 7)
    var activeAnchor: OriginTargetAnchor?
    var activeCategory: AppCategory = .general
    var activeEngineSupportsStreaming: Bool = true

    var snapshot: CoreSnapshot
    var lastDictation: LastDictationSummary?
    var recentDictations: [LastDictationSummary] = []
    var statusBanner: String?
    var updateState: AppUpdateState = .idle
    var unseenReleaseNotes: ReleaseNoteEntry? = ReleaseNotesCatalog.unseenEntryOnLaunch()

    // Onboarding & Permissions
    var accessibilityTrusted: Bool = false
    var inputMonitoringGranted: Bool = false
    var microphoneGranted: Bool = false
    var speechGranted: Bool = false
    var eventTapActive: Bool = false
    var hotkeyTransportLabel: String = "초기화 중"
    var lastHotkeyTriggerAt: Date? = nil

    var hasCompletedOnboarding: Bool {
        didSet { UserDefaults.standard.set(hasCompletedOnboarding, forKey: "idiolect.onboarding_done") }
    }

    var uiLanguage: AppUILanguage {
        didSet { UserDefaults.standard.set(uiLanguage.rawValue, forKey: "idiolect.ui_language") }
    }

    var dictationLanguage: DictationLanguage {
        didSet {
            UserDefaults.standard.set(dictationLanguage.rawValue, forKey: "idiolect.dictation_language")
            if idiolectMLXConfig.hfRepoId != dictationLanguage.recommendedHFRepo {
                idiolectMLXConfig.hfRepoId = dictationLanguage.recommendedHFRepo
            }
        }
    }

    // Global default writing style & punctuation preferences (overridden per-app when useCustomStyle is on)
    var globalAppendPeriod: Bool {
        didSet { UserDefaults.standard.set(globalAppendPeriod, forKey: "idiolect.global_append_period") }
    }
    var globalSmartPunctuation: Bool {
        didSet { UserDefaults.standard.set(globalSmartPunctuation, forKey: "idiolect.global_smart_punctuation") }
    }
    var globalEndingTone: EndingTone {
        didSet { UserDefaults.standard.set(globalEndingTone.rawValue, forKey: "idiolect.global_ending_tone") }
    }

    func effectiveOutputStyle(for bundleId: String?) -> (appendPeriod: Bool, smartPunctuation: Bool, endingTone: EndingTone, isCustom: Bool) {
        if let bid = bundleId,
           let ov = snapshot.appOverrides.first(where: { $0.bundleId == bid }),
           ov.useCustomStyle {
            return (ov.appendPeriod, ov.smartPunctuation, ov.endingTone, true)
        }
        return (globalAppendPeriod, globalSmartPunctuation, globalEndingTone, false)
    }

    /// Applies user's period & punctuation preferences consistently across both MLX and Apple engines.
    /// Preserves internal dots (e.g. "3.14", "Next.js") and ellipses ("...").
    func applyOutputStylePreferences(to text: String, bundleId: String?) -> String {
        var s = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !s.isEmpty else { return s }
        let eff = effectiveOutputStyle(for: bundleId)

        if !eff.smartPunctuation {
            // Strip sentence/clause punctuation while keeping word-internal dots (Next.js, 3.14)
            s = s.replacingOccurrences(of: #"[,，、。！？!?]+"#, with: "", options: .regularExpression)
            s = s.replacingOccurrences(of: #"(?<!\.)\.(?!\w|\.)"#, with: "", options: .regularExpression)
            s = s.replacingOccurrences(of: #"\s{2,}"#, with: " ", options: .regularExpression)
                .trimmingCharacters(in: .whitespacesAndNewlines)
            return s
        }

        if !eff.appendPeriod {
            // Remove a single trailing period ('.' or '。') without touching ellipses ('...') or '?' / '!'
            if s.hasSuffix(".") && !s.hasSuffix("..") {
                s.removeLast()
            } else if s.hasSuffix("。") {
                s.removeLast()
            }
        } else {
            // Ensure a trailing period when no terminal punctuation exists
            if let last = s.last, ![".", "?", "!", "。", "？", "！", "…"].contains(last) {
                s.append(".")
            }
        }
        return s.trimmingCharacters(in: .whitespacesAndNewlines)
    }

    func t(_ ko: String, _ en: String, ja: String? = nil, zh: String? = nil) -> String {
        L10n.t(ko, en, ja: ja, zh: zh, lang: uiLanguage)
    }

    var shouldAutoPresentOnboarding: Bool {
        !hasCompletedOnboarding || !accessibilityTrusted || !microphoneGranted || !speechGranted
    }

    // Persisted Preferences
    var hotkeyBinding: HotkeyBinding {
        didSet {
            saveJSON(hotkeyBinding, key: "idiolect.hotkey_binding")
            hotkeyManager.binding = hotkeyBinding
        }
    }

    // Personalization visualization metrics
    var learnedTermCount: Int {
        let userTerms = snapshot.lexicon.filter { $0.source != .builtinSeed }.count
        return userTerms + snapshot.customFillers.count
    }

    var vocabularyProgress: Double {
        min(1.0, Double(learnedTermCount) / 15.0)
    }

    var cadenceProgress: Double {
        min(1.0, Double(snapshot.cadence.sampleCount) / 20.0)
    }

    var contextProgress: Double {
        let configured = snapshot.profiles.filter { !$0.priorityTerms.isEmpty }.count
        return min(1.0, Double(configured) / 4.0)
    }

    var personalizationScore: Double {
        min(1.0, (vocabularyProgress * 0.45) + (cadenceProgress * 0.35) + (contextProgress * 0.20))
    }

    var mlxRuntimeStatus = IdiolectMLXRuntimeStatus(
        runtimeInstalled: false,
        pythonFound: false,
        pythonPackagesOk: false,
        scriptFound: false,
        modelInstalled: false,
        daemonRunning: false,
        modelLoaded: false,
        modelName: "idiolect-asr-0.6b-global-v0.8-8bit",
        modelSizeLabel: "확인 중",
        lastLatencyMs: 0,
        personalSampleCount: 0,
        personalPendingCount: 0,
        personalLoraActive: false,
        isTrainingPersonal: false,
        personalTrainStep: 0,
        personalTrainTotalSteps: 0,
        personalTrainLoss: 0,
        lastPersonalTrainAt: "",
        acousticRagCount: 0,
        diagnosticDetail: nil
    )
    var isWarmingUpMLX: Bool = false
    var isCheckingMLX: Bool = false
    var isInstallingMLX: Bool = false
    var mlxInstallProgress: Double = 0
    var mlxInstallStatusText: String = ""
    var isStartingPersonalTraining: Bool = false
    var mlxLastError: String? = nil
    var mlxCheckSummary: String? = nil
    var recentlyCompletedPersonalTraining: Bool = false
    var requestedStudioTab: StudioTab? = nil

    private var mlxInstallTask: Task<Void, Never>?

    var isPersonalTrainingActive: Bool {
        isStartingPersonalTraining || mlxRuntimeStatus.isTrainingPersonal
    }

    private var personalTrainingPollTask: Task<Void, Never>?
    private var personalTrainingCompletionTask: Task<Void, Never>?
    private var dreamSchedulerTask: Task<Void, Never>?
    private var lastDictationFinishedAt: Date = .distantPast

    var dreamPolicy: DreamPolicy {
        didSet {
            UserDefaults.standard.set(dreamPolicy.rawValue, forKey: "idiolect.dream_policy")
        }
    }
    var lastDreamSummary: String = ""

    var hasAllRequiredPermissions: Bool {
        accessibilityTrusted && microphoneGranted && speechGranted
    }

    var hasAvailableUpdate: Bool {
        switch updateState {
        case .available, .updating:
            return true
        default:
            return false
        }
    }

    var personalTrainingProgress: Double {
        let total = max(1, mlxRuntimeStatus.personalTrainTotalSteps)
        return min(1.0, max(0.0, Double(mlxRuntimeStatus.personalTrainStep) / Double(total)))
    }

    static let personalAutoTrainThreshold: Int = 3

    // Short-lived (15s max) in-memory PCM buffer for silent Personal LoRA feature extraction on user edit.
    private var transientLastPCM: [Float] = []
    private var transientLastVocab: [String] = []
    private var transientPCMClearTask: Task<Void, Never>?

    // Short-lived (60s max, same-app) previous utterance context for v0.6 2-turn `ctx=` continuity.
    private var lastContextText: String = ""
    private var lastContextBundleId: String = ""
    private var lastContextAt: Date = .distantPast

    var idiolectMLXConfig: IdiolectMLXConfig {
        didSet {
            saveJSON(idiolectMLXConfig, key: "idiolect.mlx_config")
            idiolectMLXSpeech.updateConfig(idiolectMLXConfig)
        }
    }

    /// Scoped Recognition Vocabulary (Common + Per-App) fed to Apple Speech & Idiolect-ASR Top-5 phonetic router.
    var recognitionVocab: [RecognitionVocabEntry] {
        didSet {
            saveJSON(recognitionVocab, key: "idiolect.recognition_vocab")
        }
    }

    /// Unread indicators for auto-added recognition vocab and replacement lexicon items (cleared when viewed).
    var unseenVocabIds: Set<UUID> = [] {
        didSet {
            saveJSON(Array(unseenVocabIds), key: "idiolect.unseen_vocab_ids")
        }
    }
    var unseenLexiconIds: Set<Int64> = [] {
        didSet {
            saveJSON(Array(unseenLexiconIds), key: "idiolect.unseen_lexicon_ids")
        }
    }

    var hasAnyUnseenPersonalization: Bool {
        !unseenVocabIds.isEmpty || !unseenLexiconIds.isEmpty
    }

    func hasUnseenVocab(scopeKey: String) -> Bool {
        recognitionVocab.contains { $0.scopeKey == scopeKey && unseenVocabIds.contains($0.id) }
    }

    func hasUnseenLexicon(scopeKey: String) -> Bool {
        snapshot.lexicon.contains { entry in
            let matches = (scopeKey == RecognitionVocabEntry.globalScopeKey)
                ? (entry.appScope == nil)
                : (entry.appScope == scopeKey)
            return matches && unseenLexiconIds.contains(entry.id)
        }
    }

    func hasUnseenPersonalization(scopeKey: String) -> Bool {
        hasUnseenVocab(scopeKey: scopeKey) || hasUnseenLexicon(scopeKey: scopeKey)
    }

    func consumeUnseenVocab(scopeKey: String) -> Set<UUID> {
        let matched = Set(
            recognitionVocab
                .filter { $0.scopeKey == scopeKey && unseenVocabIds.contains($0.id) }
                .map(\.id)
        )
        if !matched.isEmpty {
            unseenVocabIds.subtract(matched)
        }
        return matched
    }

    func consumeUnseenLexicon(scopeKey: String) -> Set<Int64> {
        let matched = Set(
            snapshot.lexicon
                .filter { entry in
                    let matches = (scopeKey == RecognitionVocabEntry.globalScopeKey)
                        ? (entry.appScope == nil)
                        : (entry.appScope == scopeKey)
                    return matches && unseenLexiconIds.contains(entry.id)
                }
                .map(\.id)
        )
        if !matched.isEmpty {
            unseenLexiconIds.subtract(matched)
        }
        return matched
    }

    private struct VocabFrequencyStat: Codable {
        var displayForm: String
        var totalCount: Int
        var appCounts: [String: Int]
        var lastSeenAt: Date
    }

    @ObservationIgnored
    private var vocabFrequency: [String: VocabFrequencyStat] = [:]

    @ObservationIgnored
    private var appUtteranceTotals: [String: Int] = [:]

    var speechEngineKind: SpeechEngineKind {
        didSet {
            UserDefaults.standard.set(speechEngineKind.rawValue, forKey: "idiolect.speech_engine")
            if speechEngineKind == .idiolectMLX {
                Task { [weak self] in
                    await self?.warmupMLXRuntime()
                }
            } else {
                Task { [weak self] in
                    await self?.sleepMLXRuntime()
                }
            }
        }
    }

    var refinementEngineKind: RefinementEngineKind {
        didSet { UserDefaults.standard.set(refinementEngineKind.rawValue, forKey: "idiolect.refine_engine") }
    }

    var refinementTimeoutMs: Int {
        didSet { UserDefaults.standard.set(refinementTimeoutMs, forKey: "idiolect.refine_timeout_ms") }
    }

    var modifierGraceMs: Int {
        didSet {
            UserDefaults.standard.set(modifierGraceMs, forKey: "idiolect.modifier_grace_ms")
            hotkeyManager.modifierGracePeriodMs = Double(modifierGraceMs) / 1000.0
        }
    }

    var clipboardRestoreDelayMs: Int {
        didSet {
            UserDefaults.standard.set(clipboardRestoreDelayMs, forKey: "idiolect.clipboard_restore_ms")
            textInjector.clipboardRestoreDelayMs = clipboardRestoreDelayMs
        }
    }

    var hudPlacement: HudPlacement {
        didSet {
            UserDefaults.standard.set(hudPlacement.rawValue, forKey: "idiolect.hud_placement")
            hudController?.repositionIfVisible()
        }
    }

    var systemEchoCancellationEnabled: Bool {
        didSet {
            UserDefaults.standard.set(systemEchoCancellationEnabled, forKey: "idiolect.system_aec_enabled")
            audioCapture.setSpeakerAecEnabled(systemEchoCancellationEnabled)
        }
    }

    var showLearnedNotchAlert: Bool {
        didSet {
            UserDefaults.standard.set(showLearnedNotchAlert, forKey: "idiolect.show_learned_notch_alert")
        }
    }

    var compactCLIConfig: CompactLocalCLIConfig {
        didSet {
            saveJSON(compactCLIConfig, key: "idiolect.compact_cli")
            compactSpeech.updateConfig(compactCLIConfig)
        }
    }

    var openAISTTConfig: OpenAISTTConfig {
        didSet {
            saveJSON(openAISTTConfig, key: "idiolect.openai_stt")
            openAISpeech.updateConfig(openAISTTConfig)
        }
    }

    var microLLMConfig: MicroLLMConfig {
        didSet {
            saveJSON(microLLMConfig, key: "idiolect.micro_llm")
            microLlamaEngine.updateConfig(microLLMConfig)
        }
    }

    var openAIRefineConfig: OpenAIRefineConfig {
        didSet {
            saveJSON(openAIRefineConfig, key: "idiolect.openai_refine")
            openAIRefineEngine.updateConfig(openAIRefineConfig)
        }
    }

    private var activeSpeechEngine: SpeechEngine {
        switch speechEngineKind {
        case .appleOnDevice: return appleSpeech
        case .idiolectMLX: return idiolectMLXSpeech
        case .compactLocalCLI: return compactSpeech
        case .openAICompatible: return openAISpeech
        }
    }

    private var activeRefinementEngine: RefinementEngine {
        switch refinementEngineKind {
        case .corePolish: return corePolishEngine
        case .off: return offRefinementEngine
        case .microLlamaCpp: return microLlamaEngine
        case .openAICompatible: return openAIRefineEngine
        }
    }

    private var sessionStartClock: ContinuousClock.Instant?
    private var dismissHudTask: Task<Void, Never>?
    private var startSessionTask: Task<Void, Never>?
    private var audioStartTask: Task<Void, Never>?
    private var activeSessionId: UUID?
    private var pendingStartError: String?
    private var audioPrerollQueue: PendingAudioQueue?

    init(bridge: RustBridge, isHeadlessTest: Bool = false) {
        self.bridge = bridge

        let savedBinding: HotkeyBinding = Self.loadJSON(key: "idiolect.hotkey_binding") ?? .defaultRightOption
        let savedSpeech = UserDefaults.standard.string(forKey: "idiolect.speech_engine")
            .flatMap(SpeechEngineKind.init(rawValue:)) ?? .appleOnDevice
        let savedRefine = UserDefaults.standard.string(forKey: "idiolect.refine_engine")
            .flatMap(RefinementEngineKind.init(rawValue:)) ?? .corePolish
        let savedTimeout = UserDefaults.standard.object(forKey: "idiolect.refine_timeout_ms") as? Int ?? 400
        let savedGraceMs = UserDefaults.standard.object(forKey: "idiolect.modifier_grace_ms") as? Int ?? 75
        let savedClipboardDelayMs = UserDefaults.standard.object(forKey: "idiolect.clipboard_restore_ms") as? Int ?? 450
        let savedHudPlacement = UserDefaults.standard.string(forKey: "idiolect.hud_placement")
            .flatMap(HudPlacement.init(rawValue:)) ?? .notch
        let savedAecEnabled = UserDefaults.standard.object(forKey: "idiolect.system_aec_enabled") as? Bool ?? true
        let savedUILang = UserDefaults.standard.string(forKey: "idiolect.ui_language")
            .flatMap(AppUILanguage.init(rawValue:)) ?? .system
        let savedDictLang = UserDefaults.standard.string(forKey: "idiolect.dictation_language")
            .flatMap(DictationLanguage.init(rawValue:)) ?? (savedUILang.resolvedIsKorean ? .koreanEnglish : .english)
        let savedGlobalAppendPeriod = UserDefaults.standard.object(forKey: "idiolect.global_append_period") as? Bool ?? true
        let savedGlobalSmartPunct = UserDefaults.standard.object(forKey: "idiolect.global_smart_punctuation") as? Bool ?? true
        let savedGlobalEndingTone = UserDefaults.standard.string(forKey: "idiolect.global_ending_tone")
            .flatMap(EndingTone.init(rawValue:)) ?? .preserve
        let savedDreamPolicy = UserDefaults.standard.string(forKey: "idiolect.dream_policy")
            .flatMap(DreamPolicy.init(rawValue:)) ?? .smartAuto

        var mlxCfg: IdiolectMLXConfig = Self.loadJSON(key: "idiolect.mlx_config") ?? .defaultConfig
        if mlxCfg.hfRepoId.hasPrefix("lCREEl/idiolect-asr-0.6b-"),
           mlxCfg.hfRepoId != IdiolectMLXSpeechEngine.huggingFaceRepoID {
            mlxCfg.hfRepoId = IdiolectMLXSpeechEngine.huggingFaceRepoID
            if let data = try? JSONEncoder().encode(mlxCfg) {
                UserDefaults.standard.set(data, forKey: "idiolect.mlx_config")
            }
        }
        let savedRecVocab: [RecognitionVocabEntry] = {
            if let existing: [RecognitionVocabEntry] = Self.loadJSON(key: "idiolect.recognition_vocab") {
                return existing
            }
            // Smooth migration from earlier flat frequent_vocab list
            let legacy: [String] = Self.loadJSON(key: "idiolect.frequent_vocab") ?? []
            return legacy.map { RecognitionVocabEntry(term: $0) }
        }()
        let cliCfg: CompactLocalCLIConfig = Self.loadJSON(key: "idiolect.compact_cli") ?? .defaultConfig
        let oaiSttCfg: OpenAISTTConfig = Self.loadJSON(key: "idiolect.openai_stt") ?? .defaultConfig
        let llmCfg: MicroLLMConfig = Self.loadJSON(key: "idiolect.micro_llm") ?? .defaultConfig
        let oaiRefCfg: OpenAIRefineConfig = Self.loadJSON(key: "idiolect.openai_refine") ?? .defaultConfig

        self.hotkeyBinding = savedBinding
        self.uiLanguage = savedUILang
        self.dictationLanguage = savedDictLang
        self.globalAppendPeriod = savedGlobalAppendPeriod
        self.globalSmartPunctuation = savedGlobalSmartPunct
        self.globalEndingTone = savedGlobalEndingTone
        self.dreamPolicy = savedDreamPolicy
        self.speechEngineKind = savedSpeech
        self.refinementEngineKind = savedRefine
        self.refinementTimeoutMs = savedTimeout
        self.modifierGraceMs = savedGraceMs
        self.clipboardRestoreDelayMs = savedClipboardDelayMs
        self.hudPlacement = savedHudPlacement
        self.systemEchoCancellationEnabled = savedAecEnabled
        self.showLearnedNotchAlert = UserDefaults.standard.bool(forKey: "idiolect.show_learned_notch_alert")
        self.hotkeyManager.modifierGracePeriodMs = Double(savedGraceMs) / 1000.0
        self.textInjector.clipboardRestoreDelayMs = savedClipboardDelayMs
        self.audioCapture.setSpeakerAecEnabled(savedAecEnabled)
        self.idiolectMLXConfig = mlxCfg
        self.idiolectMLXSpeech.updateConfig(mlxCfg)
        self.recognitionVocab = savedRecVocab
        self.unseenVocabIds = Set(Self.loadJSON(key: "idiolect.unseen_vocab_ids") ?? [UUID]())
        self.unseenLexiconIds = Set(Self.loadJSON(key: "idiolect.unseen_lexicon_ids") ?? [Int64]())
        self.vocabFrequency = Self.loadJSON(key: "idiolect.vocab_frequency") ?? [:]
        self.appUtteranceTotals = Self.loadJSON(key: "idiolect.app_utterance_totals") ?? [:]
        self.compactCLIConfig = cliCfg
        self.openAISTTConfig = oaiSttCfg
        self.microLLMConfig = llmCfg
        self.openAIRefineConfig = oaiRefCfg
        self.hasCompletedOnboarding = UserDefaults.standard.bool(forKey: "idiolect.onboarding_done")

        self.compactSpeech = CompactLocalSpeechEngine(config: cliCfg)
        self.openAISpeech = OpenAICompatibleSpeechEngine(config: oaiSttCfg)
        self.microLlamaEngine = LlamaCppMicroEngine(config: llmCfg)
        self.openAIRefineEngine = OpenAICompatibleRefinementEngine(config: oaiRefCfg)

        self.snapshot = (try? bridge.snapshot()) ?? CoreSnapshot(
            lexicon: [],
            customFillers: [],
            profiles: [],
            appOverrides: [],
            learningEvents: [],
            cadence: .initial,
            historyOptIn: false,
            utterances: []
        )

        if !isHeadlessTest {
            let hud = FloatingHUDWindowController(coordinator: self)
            self.hudController = hud
            hud.prewarm()
            wireHotkeyCallbacks()
            refreshPermissions()
            _ = startHotkeyMonitoring()
            self.lastDreamSummary = idiolectMLXSpeech.lastDreamMeta()?.lastSummary ?? ""
            startDreamScheduler()
        }
    }

    func refreshSnapshot() {
        if let snap = try? bridge.snapshot() {
            self.snapshot = snap
        }
    }

    func refreshPermissions() {
        accessibilityTrusted = hotkeyManager.refreshAccessibilityStatus()
        inputMonitoringGranted = hotkeyManager.isInputMonitoringGranted
        eventTapActive = hotkeyManager.isGlobalHotkeyReady
        hotkeyTransportLabel = hotkeyManager.activeTransportLabel
        lastHotkeyTriggerAt = hotkeyManager.lastObservedTriggerAt
        if Bundle.main.bundleIdentifier != nil {
            microphoneGranted = audioCapture.hasMicrophonePermission()
            speechGranted = appleSpeech.hasSpeechPermission()
        }
    }

    func requestAllPermissions() async {
        if !hotkeyManager.refreshAccessibilityStatus() {
            hotkeyManager.requestAccessibilityPrompt()
        }
        if Bundle.main.bundleIdentifier != nil {
            if !audioCapture.hasMicrophonePermission() {
                _ = await audioCapture.requestMicrophonePermission()
            }
            if !appleSpeech.hasSpeechPermission() {
                _ = await appleSpeech.requestSpeechPermission()
            }
        }
        refreshPermissions()
        _ = startHotkeyMonitoring()
    }

    func openAccessibilitySettings() {
        hotkeyManager.requestAccessibilityPrompt()
        let modernURL = URL(string: "x-apple.systempreferences:com.apple.settings.PrivacySecurity.extension?Privacy_Accessibility")
        let legacyURL = URL(string: "x-apple.systempreferences:com.apple.preference.security?Privacy_Accessibility")
        if let modernURL, NSWorkspace.shared.open(modernURL) {
            return
        }
        if let legacyURL {
            NSWorkspace.shared.open(legacyURL)
        }
    }

    func openMicrophoneSettings() {
        let modernURL = URL(string: "x-apple.systempreferences:com.apple.settings.PrivacySecurity.extension?Privacy_Microphone")
        let legacyURL = URL(string: "x-apple.systempreferences:com.apple.preference.security?Privacy_Microphone")
        if let modernURL, NSWorkspace.shared.open(modernURL) { return }
        if let legacyURL { NSWorkspace.shared.open(legacyURL) }
    }

    func openSpeechRecognitionSettings() {
        let modernURL = URL(string: "x-apple.systempreferences:com.apple.settings.PrivacySecurity.extension?Privacy_SpeechRecognition")
        let legacyURL = URL(string: "x-apple.systempreferences:com.apple.preference.security?Privacy_SpeechRecognition")
        if let modernURL, NSWorkspace.shared.open(modernURL) { return }
        if let legacyURL { NSWorkspace.shared.open(legacyURL) }
    }

    func openInputMonitoringSettings() {
        let modernURL = URL(string: "x-apple.systempreferences:com.apple.settings.PrivacySecurity.extension?Privacy_ListenEvent")
        let legacyURL = URL(string: "x-apple.systempreferences:com.apple.preference.security?Privacy_ListenEvent")
        if let modernURL, NSWorkspace.shared.open(modernURL) { return }
        if let legacyURL { NSWorkspace.shared.open(legacyURL) }
    }

    func openSystemAudioSettings() {
        let modernURL = URL(string: "x-apple.systempreferences:com.apple.settings.PrivacySecurity.extension?Privacy_AudioCapture")
        let legacyURL = URL(string: "x-apple.systempreferences:com.apple.settings.PrivacySecurity.extension?Privacy_ScreenCapture")
        if let modernURL, NSWorkspace.shared.open(modernURL) { return }
        if let legacyURL { NSWorkspace.shared.open(legacyURL) }
    }

    func openModelsFolder() {
        let dir = LightweightModelCatalog.modelsDirectory
        try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        NSWorkspace.shared.open(dir)
    }

    func checkForUpdates(userInitiated: Bool = false) {
        if case .checking = updateState { return }
        if case .updating = updateState { return }
        if userInitiated {
            updateState = .checking
        }
        Task { [weak self] in
            let result = await AppUpdateChecker.checkLatestRelease()
            await MainActor.run {
                guard let self else { return }
                if !userInitiated, case .failed = result {
                    // Silent failure on background launch check
                    return
                }
                self.updateState = result
            }
        }
    }

    func installAppUpdate() {
        guard case .available(let info) = updateState else { return }
        guard info.zipDownloadURL != nil, AppUpdateChecker.canSelfUpdateCurrentBundle else {
            openUpdateDownload()
            return
        }
        updateState = .updating(
            info,
            progress: 0.04,
            status: t("v\(info.latestVersion) 업데이트 준비 중...", "Preparing v\(info.latestVersion) update...", ja: "v\(info.latestVersion) の更新を準備中...", zh: "正在准备 v\(info.latestVersion) 更新...")
        )
        Task { @MainActor [weak self] in
            guard let self else { return }
            do {
                try await AppUpdateChecker.performInAppUpdate(info: info) { [weak self] progress, status in
                    Task { @MainActor [weak self] in
                        self?.updateState = .updating(info, progress: progress, status: status)
                    }
                }
            } catch {
                self.updateState = .failed(error.localizedDescription)
            }
        }
    }

    func openUpdateDownload() {
        switch updateState {
        case .available(let info), .updating(let info, _, _):
            NSWorkspace.shared.open(info.dmgDownloadURL ?? info.releaseURL)
        default:
            NSWorkspace.shared.open(AppUpdateChecker.fallbackReleasesPage)
        }
    }

    func dismissReleaseNotes() {
        ReleaseNotesCatalog.markCurrentVersionSeen()
        unseenReleaseNotes = nil
    }

    func installedModelsTotalBytes() -> Int64 {
        let fm = FileManager.default
        let dir = LightweightModelCatalog.modelsDirectory
        guard let urls = try? fm.contentsOfDirectory(
            at: dir,
            includingPropertiesForKeys: [.fileSizeKey],
            options: [.skipsHiddenFiles]
        ) else {
            return 0
        }
        var total: Int64 = 0
        for url in urls {
            if let size = (try? url.resourceValues(forKeys: [URLResourceKey.fileSizeKey]))?.fileSize {
                total += Int64(size)
            }
        }
        return total
    }

    func revealAppInFinder() {
        let bundleURL = Bundle.main.bundleURL
        NSWorkspace.shared.activateFileViewerSelecting([bundleURL])
    }

    func dismissHudNow() {
        dismissHudTask?.cancel()
        hudController?.hide()
        phase = .idle
    }

    @discardableResult
    func startHotkeyMonitoring() -> Bool {
        hotkeyManager.binding = hotkeyBinding
        hotkeyManager.modifierGracePeriodMs = Double(modifierGraceMs) / 1000.0
        let started = hotkeyManager.startMonitoring()
        accessibilityTrusted = hotkeyManager.isAccessibilityTrusted
        inputMonitoringGranted = hotkeyManager.isInputMonitoringGranted
        eventTapActive = hotkeyManager.isGlobalHotkeyReady
        hotkeyTransportLabel = hotkeyManager.activeTransportLabel
        lastHotkeyTriggerAt = hotkeyManager.lastObservedTriggerAt
        return started
    }

    private func wireHotkeyCallbacks() {
        hotkeyManager.onPreArm = { [weak self] in
            self?.handlePreArm()
        }
        hotkeyManager.onStartRecording = { [weak self] in
            self?.handleRecordingStarted()
        }
        hotkeyManager.onAbortArmedAsShortcut = { [weak self] in
            self?.handleAbortArmed()
        }
        hotkeyManager.onStopAndFinalize = { [weak self] in
            self?.handleStopAndFinalize()
        }
        hotkeyManager.onCancelRecording = { [weak self] in
            self?.cancelActiveDictation()
        }
        hotkeyManager.onStatusChanged = { [weak self] in
            guard let self else { return }
            self.accessibilityTrusted = self.hotkeyManager.isAccessibilityTrusted
            self.inputMonitoringGranted = self.hotkeyManager.isInputMonitoringGranted
            self.eventTapActive = self.hotkeyManager.isGlobalHotkeyReady
            self.hotkeyTransportLabel = self.hotkeyManager.activeTransportLabel
            self.lastHotkeyTriggerAt = self.hotkeyManager.lastObservedTriggerAt
        }
    }

    private var lastMLXMissingPromptAt: Date = .distantPast

    private static func isMLXRuntimeMissing() -> Bool {
        let hasModel = IdiolectMLXSpeechEngine.hasManagedModel || IdiolectMLXSpeechEngine.resolveModelDirectory() != nil
        guard hasModel else { return true }
        if NativeMLXSpeechEngine.isRuntimeAvailable {
            return false
        }
        return IdiolectMLXSpeechEngine.resolvePythonExecutable() == nil
            || IdiolectMLXSpeechEngine.resolveDaemonScript() == nil
    }

    /// If the MLX engine is selected but its runtime/model was removed, fall back to Apple on-device
    /// (so dictation still works) and offer a one-click install once the HUD is idle.
    /// `force` is used when the engine itself reported "model missing" (e.g. daemon sees the folder gone).
    private func fallbackIfMLXMissing(force: Bool = false) {
        guard speechEngineKind == .idiolectMLX, force || Self.isMLXRuntimeMissing() else { return }
        dictationLogger.info("MLX model/runtime missing — falling back to Apple on-device")
        speechEngineKind = .appleOnDevice
        promptInstallMissingMLXModel()
    }

    func promptInstallMissingMLXModel() {
        guard !isInstallingMLX, Date().timeIntervalSince(lastMLXMissingPromptAt) > 120 else { return }
        lastMLXMissingPromptAt = Date()
        Task { @MainActor [weak self] in
            for _ in 0..<60 {
                guard let self else { return }
                if case .idle = self.phase { break }
                try? await Task.sleep(for: .milliseconds(500))
            }
            guard let self else { return }
            let alert = NSAlert()
            alert.messageText = self.t(
                "Idiolect-ASR 모델이 설치되어 있지 않아요",
                "Idiolect-ASR model is not installed",
                ja: "Idiolect-ASR モデルがインストールされていません",
                zh: "尚未安装 Idiolect-ASR 模型"
            )
            alert.informativeText = self.t(
                "전용 엔진을 쓰려면 모델(~960 MB)을 다시 받아야 해요. 그동안은 Apple 온디바이스 엔진으로 받아씁니다.",
                "Download the model (~960 MB) to use the dedicated engine. Apple on-device is used meanwhile.",
                ja: "専用エンジンにはモデル (~960 MB) が必要です。それまでは Apple オンデバイスを使用します。",
                zh: "使用专属引擎需重新下载模型 (~960 MB)。期间将使用 Apple 端侧引擎。"
            )
            alert.addButton(withTitle: self.t("지금 설치", "Install Now", ja: "今すぐ導入", zh: "立即安装"))
            alert.addButton(withTitle: self.t("나중에", "Later", ja: "後で", zh: "稍后"))
            NSApp.activate(ignoringOtherApps: true)
            if alert.runModal() == .alertFirstButtonReturn {
                self.installMLXRuntimeAndModel()
                AppWindowManager.shared.showStudio(coordinator: self, tab: .modelSettings)
            }
        }
    }

    private func handlePreArm() {
        dictationLogger.info("handlePreArm invoked")
        fallbackIfMLXMissing()
        dismissHudTask?.cancel()
        startSessionTask?.cancel()
        audioStartTask?.cancel()
        incrementalMLXTask?.cancel()
        incrementalMLXTask = nil
        mlxInFlightChunkTask = nil
        mlxCommittedSegments = []
        mlxCommittedSampleCursor = 0
        postEditWatcher.flushAndCancel()
        idiolectMLXSpeech.cancelDreamIfRunning()
        if speechEngineKind == .idiolectMLX && NativeMLXSpeechEngine.isRuntimeAvailable {
            idiolectMLXSpeech.prewarmIfIdle()
        }

        let sessionId = UUID()
        activeSessionId = sessionId
        pendingStartError = nil

        let anchor = OriginTargetAnchor.captureCurrent()
        activeAnchor = anchor
        if let profile = try? bridge.classifyApp(bundleId: anchor.bundleId, appName: anchor.appName) {
            activeCategory = profile.category
        } else {
            activeCategory = .general
        }

        phase = .armed
        committedTranscript = ""
        volatileTranscript = ""
        audioLevels = Array(repeating: 0.14, count: 7)

        let engine = activeSpeechEngine
        let isHybridMLX = (speechEngineKind == .idiolectMLX)
        activeEngineSupportsStreaming = engine.capabilities.supportsStreaming || isHybridMLX
        let scopedVocabTerms = candidateRecognitionVocab(bundleId: anchor.bundleId)
        let lexiconTerms = (try? bridge.contextualStrings(bundleId: anchor.bundleId, appName: anchor.appName)) ?? []
        let axWindowTerms = anchor.extractContextVocabulary(maxTerms: 6)
        var seenTermKeys = Set<String>()
        var terms: [String] = []
        // Priority order: 1) Common + current-app Recognition Vocab, 2) Live AX window/DOM context, 3) Replacement Lexicon terms
        for t in scopedVocabTerms + axWindowTerms + lexiconTerms {
            let trimmed = t.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !trimmed.isEmpty else { continue }
            let k = trimmed.lowercased()
            if seenTermKeys.insert(k).inserted {
                terms.append(trimmed)
            }
        }
        transientLastVocab = terms
        transientLastPCM = []
        transientPCMClearTask?.cancel()

        // Start microphone capture off the Main Thread into preroll queue so short speech is captured immediately
        // without blocking Main Thread or CGEventTap.
        let queue = PendingAudioQueue()
        self.audioPrerollQueue = queue
        audioStartTask = Task { @MainActor [weak self] in
            guard let self else { return }
            do {
                try await self.audioCapture.startCaptureAsync(
                    onAudioBuffer: { buffer in
                        queue.enqueueOrForward(buffer)
                    },
                    onLevels: { [weak self] levels in
                        Task { @MainActor [weak self] in
                            guard let self, self.activeSessionId == sessionId else { return }
                            self.audioLevels = levels
                        }
                    }
                )
            } catch {
                guard self.activeSessionId == sessionId else { return }
                if case .recording = self.phase {
                    self.phase = .error(error.localizedDescription)
                    self.hudController?.show()
                    self.scheduleHudDismiss(after: .seconds(2.2))
                } else if case .armed = self.phase {
                    self.pendingStartError = error.localizedDescription
                }
            }
        }

        startSessionTask = Task { @MainActor [weak self] in
            guard let self else { return }
            do {
                let localeId = self.dictationLanguage.speechLocaleId
                if isHybridMLX {
                    // Hybrid Advanced Mode: warm MLX daemon + run 0MB Apple Speech live preview for Notch HUD & Top-5 phonetic routing
                    try await engine.prepare(contextualTerms: [], localeIdentifier: localeId)
                    guard self.activeSessionId == sessionId, !Task.isCancelled else {
                        engine.cancel()
                        return
                    }
                    try? await self.appleSpeech.prepare(contextualTerms: terms, localeIdentifier: localeId)
                    guard self.activeSessionId == sessionId, !Task.isCancelled else {
                        self.appleSpeech.cancel()
                        engine.cancel()
                        return
                    }
                    try? await self.appleSpeech.startStreaming { [weak self] update in
                        Task { @MainActor [weak self] in
                            guard let self, self.activeSessionId == sessionId else { return }
                            if self.mlxCommittedSegments.isEmpty {
                                self.committedTranscript = update.committedText
                                self.volatileTranscript = update.volatileText
                            } else {
                                // Once Qwen3-ASR has committed earlier breath-bounded segments,
                                // keep white text strictly from Qwen3-ASR and show only the live gray tail.
                                self.committedTranscript = self.mlxCommittedSegments.joined(separator: " ")
                                self.volatileTranscript = update.volatileText
                            }
                        }
                    }
                    queue.markEngineReady(self.appleSpeech)
                } else {
                    try await engine.prepare(contextualTerms: terms, localeIdentifier: localeId)
                    guard self.activeSessionId == sessionId, !Task.isCancelled else {
                        engine.cancel()
                        return
                    }
                    try await engine.startStreaming { [weak self] update in
                        Task { @MainActor [weak self] in
                            guard let self, self.activeSessionId == sessionId else { return }
                            self.committedTranscript = update.committedText
                            self.volatileTranscript = update.volatileText
                        }
                    }
                    guard self.activeSessionId == sessionId, !Task.isCancelled else {
                        engine.cancel()
                        return
                    }
                    queue.markEngineReady(engine)
                }
            } catch {
                guard self.activeSessionId == sessionId else { return }
                if case .recording = self.phase {
                    self.phase = .error(error.localizedDescription)
                    self.hudController?.show()
                    self.scheduleHudDismiss(after: .seconds(2.2))
                } else if case .armed = self.phase {
                    self.pendingStartError = error.localizedDescription
                }
            }
        }
    }

    private func handleRecordingStarted() {
        dictationLogger.info("handleRecordingStarted: target=\(self.activeAnchor?.bundleId ?? "nil")")
        sessionStartClock = .now
        if let err = pendingStartError {
            pendingStartError = nil
            phase = .error(err)
            hudController?.show()
            scheduleHudDismiss(after: .seconds(2.2))
            return
        }
        phase = .recording
        hudController?.show()
        if speechEngineKind == .idiolectMLX && NativeMLXSpeechEngine.isRuntimeAvailable,
           let sessionId = activeSessionId {
            startIncrementalMLXLoop(sessionId: sessionId)
        }
    }

    /// Runs breath-boundary incremental Qwen3-ASR decoding in the background while the user is speaking.
    /// When the user pauses briefly (>= 480ms silence after >= 2.5s of speech), that earlier segment is
    /// committed by Qwen3-ASR immediately so white text updates live and key-up only decodes the short tail.
    private func startIncrementalMLXLoop(sessionId: UUID) {
        incrementalMLXTask?.cancel()
        let localeId = dictationLanguage.speechLocaleId
        let appBundle = activeAnchor?.bundleId ?? ""

        incrementalMLXTask = Task { @MainActor [weak self] in
            while !Task.isCancelled {
                try? await Task.sleep(for: .milliseconds(250))
                guard let self, !Task.isCancelled, self.activeSessionId == sessionId else { break }
                guard case .recording = self.phase else { break }

                let cursor = self.mlxCommittedSampleCursor
                let (tail, _) = self.audioCapture.snapshotPCM(from: cursor)
                guard let cutOffset = Self.findIncrementalBreathSplit(in: tail) else {
                    continue
                }

                let chunkPCM = Array(tail[0..<cutOffset])
                let nextCursor = cursor + cutOffset
                let vocabPool = Array(self.transientLastVocab.prefix(120))

                let chunkTask = Task { @MainActor [weak self] in
                    guard let self else { return }
                    let text = await self.idiolectMLXSpeech.transcribeChunk(
                        pcm16k: chunkPCM,
                        vocab: vocabPool,
                        localeIdentifier: localeId,
                        appBundleId: appBundle
                    )
                    guard self.activeSessionId == sessionId else { return }
                    self.mlxCommittedSampleCursor = nextCursor
                    if let text, !text.isEmpty {
                        self.mlxCommittedSegments.append(text)
                        self.committedTranscript = self.mlxCommittedSegments.joined(separator: " ")
                        self.volatileTranscript = ""
                        dictationLogger.notice("Incremental Qwen3-ASR committed chunk (\(chunkPCM.count / 16)ms): chars=\(text.count), totalSegments=\(self.mlxCommittedSegments.count)")
                    }
                }
                self.mlxInFlightChunkTask = chunkTask
                await chunkTask.value
                if self.activeSessionId == sessionId {
                    self.mlxInFlightChunkTask = nil
                }
            }
        }
    }

    /// Finds a natural breath/silence split point (in 16kHz samples) inside `tail` for incremental Qwen3-ASR.
    /// Uses an adaptive noise floor (15th-percentile frame RMS) instead of hardcoded absolute RMS thresholds.
    private static func findIncrementalBreathSplit(in tail: [Float]) -> Int? {
        let sr = 16000
        let minChunkSamples = Int(3.0 * Double(sr))      // 3.0s minimum utterance before splitting
        let forceSplitSamples = Int(15.0 * Double(sr))   // 15.0s cap for non-stop speech
        let silenceWindow = Int(0.60 * Double(sr))       // 600ms breath pause
        let frameSize = 1280                             // 80ms frame

        guard tail.count >= minChunkSamples + silenceWindow else { return nil }

        let frameCount = tail.count / frameSize
        guard frameCount >= 10 else { return nil }
        var frameRms = [Float](repeating: 0, count: frameCount)
        for idx in 0..<frameCount {
            frameRms[idx] = rms(tail, start: idx * frameSize, count: frameSize)
        }
        let sorted = frameRms.sorted()
        let noiseFloor = sorted[max(0, (sorted.count * 15) / 100)]
        let voiceThreshold = max(noiseFloor * 2.5, 0.006)
        let silenceThreshold = max(noiseFloor * 1.4, 0.004)

        let candidateFrames = (tail.count - silenceWindow) / frameSize
        var voiceFrames = 0
        for idx in 0..<candidateFrames where frameRms[idx] >= voiceThreshold {
            voiceFrames += 1
        }
        guard voiceFrames >= 8 else { return nil }

        // Case 1: Clean trailing breath pause (>= 600ms quiet at the end of `tail`)
        let trailingQuiet = (candidateFrames..<frameCount).allSatisfy { frameRms[$0] < silenceThreshold }
        if trailingQuiet {
            return min(tail.count, candidateFrames * frameSize + 2560)
        }

        // Case 2: Very long non-stop speech (> 15s) — split at the quietest 240ms valley
        if tail.count >= forceSplitSamples {
            let searchStart = Int(8.0 * Double(sr)) / frameSize
            let searchEnd = max(searchStart + 1, (tail.count - Int(1.8 * Double(sr))) / frameSize)
            var bestFrame = searchStart
            var bestRms: Float = .greatestFiniteMagnitude
            if searchEnd > searchStart + 2 {
                for f in searchStart..<(searchEnd - 2) {
                    let avg3 = (frameRms[f] + frameRms[f + 1] + frameRms[f + 2]) / 3.0
                    if avg3 < bestRms {
                        bestRms = avg3
                        bestFrame = f + 1
                    }
                }
            }
            return bestFrame * frameSize
        }
        return nil
    }

    /// Adaptive voice energy check for the final tail after key-up using the session's noise floor.
    private static func hasVoiceEnergy(_ samples: [Float], noiseFloor: Float = 0.003) -> Bool {
        guard samples.count >= 640 else { return false }
        let threshold = max(noiseFloor * 2.0, 0.005)
        let frameSize = 1280
        var i = 0
        while i + frameSize <= samples.count {
            if rms(samples, start: i, count: frameSize) >= threshold {
                return true
            }
            i += frameSize
        }
        return rms(samples, start: 0, count: samples.count) >= threshold
    }

    private static func estimateNoiseFloor(_ samples: [Float]) -> Float {
        let frameSize = 1280
        let count = samples.count / frameSize
        guard count >= 4 else { return 0.003 }
        var vals = [Float](repeating: 0, count: count)
        for idx in 0..<count {
            vals[idx] = rms(samples, start: idx * frameSize, count: frameSize)
        }
        vals.sort()
        return vals[max(0, (vals.count * 15) / 100)]
    }

    private static func rms(_ samples: [Float], start: Int, count: Int) -> Float {
        guard count > 0, start >= 0, start + count <= samples.count else { return 0 }
        var sum: Float = 0
        for k in start..<(start + count) {
            let v = samples[k]
            sum += v * v
        }
        return sqrtf(sum / Float(count))
    }

    private func handleAbortArmed() {
        activeSessionId = nil
        pendingStartError = nil
        startSessionTask?.cancel()
        startSessionTask = nil
        audioStartTask?.cancel()
        audioStartTask = nil
        incrementalMLXTask?.cancel()
        incrementalMLXTask = nil
        mlxInFlightChunkTask = nil
        mlxCommittedSegments = []
        mlxCommittedSampleCursor = 0
        audioPrerollQueue?.clear()
        audioPrerollQueue = nil
        audioCapture.cancelCapture()
        activeSpeechEngine.cancel()
        phase = .idle
        committedTranscript = ""
        volatileTranscript = ""
        activeAnchor = nil
        hudController?.hide()
    }

    func cancelActiveDictation() {
        activeSessionId = nil
        pendingStartError = nil
        startSessionTask?.cancel()
        startSessionTask = nil
        audioStartTask?.cancel()
        audioStartTask = nil
        incrementalMLXTask?.cancel()
        incrementalMLXTask = nil
        mlxInFlightChunkTask = nil
        mlxCommittedSegments = []
        mlxCommittedSampleCursor = 0
        audioPrerollQueue?.clear()
        audioPrerollQueue = nil
        dismissHudTask?.cancel()
        audioCapture.cancelCapture()
        activeSpeechEngine.cancel()
        phase = .cancelled
        committedTranscript = ""
        volatileTranscript = ""
        activeAnchor = nil
        hudController?.hide()
        phase = .idle
    }

    private func handleStopAndFinalize() {
        guard case .recording = phase else { return }
        dictationLogger.info("handleStopAndFinalize: target=\(self.activeAnchor?.bundleId ?? "nil")")
        phase = .refining
        audioStartTask?.cancel()
        audioStartTask = nil
        let anchor = activeAnchor ?? OriginTargetAnchor.captureCurrent()
        let speechEngine = activeSpeechEngine
        let refineEngine = activeRefinementEngine
        let polishEnabled = (refinementEngineKind != .off)
        let timeoutMs = refinementTimeoutMs
        let prepTask = startSessionTask
        startSessionTask = nil
        incrementalMLXTask?.cancel()
        incrementalMLXTask = nil
        let inFlightChunk = mlxInFlightChunkTask
        let isNativeMLXFastPath = (self.speechEngineKind == .idiolectMLX && NativeMLXSpeechEngine.isRuntimeAvailable)
        if isNativeMLXFastPath {
            // Native MLX does not use Apple Speech's liveDraft for routing or final output —
            // cancel live preview setup immediately instead of blocking "정제 중..." on SpeechAnalyzer.prepareToAnalyze.
            prepTask?.cancel()
            self.appleSpeech.cancel()
        }

        Task { @MainActor [weak self] in
            guard let self else { return }
            // Keep microphone open for 120ms after key-up so CoreAudio IO latency & final spoken syllables are never clipped.
            try? await Task.sleep(for: .milliseconds(120))
            let stopClock = ContinuousClock.now
            let rawPCM = self.audioCapture.stopAndCollectPCM()
            let stopPcmMs = Int(stopClock.duration(to: .now).components.attoseconds / 1_000_000_000_000_000)
            let prepClock = ContinuousClock.now
            if !isNativeMLXFastPath, let prepTask {
                await prepTask.value
            }
            if isNativeMLXFastPath, let inFlightChunk {
                await inFlightChunk.value
            }
            let committedCursor = self.mlxCommittedSampleCursor
            let committedPrefix = self.mlxCommittedSegments.joined(separator: " ")
            self.mlxInFlightChunkTask = nil
            self.mlxCommittedSegments = []
            self.mlxCommittedSampleCursor = 0
            let prepWaitMs = Int(prepClock.duration(to: .now).components.attoseconds / 1_000_000_000_000_000)
            self.audioPrerollQueue?.clear()
            self.audioPrerollQueue = nil
            do {
                let sttClock = ContinuousClock.now
                // Native MLX handles quiet/soft speech natively without needing RMS silence slicing;
                // bypass `analyzeAndCompactPCM` on Native MLX so quiet syllables are never clipped.
                let compactedPCM: [Float]
                if isNativeMLXFastPath {
                    compactedPCM = rawPCM
                } else {
                    compactedPCM = (try? self.bridge.analyzeAndCompactPCM(
                        samples: rawPCM,
                        sampleRate: 16000,
                        updateCadence: true
                    ).0) ?? rawPCM
                }
                let compactMs = Int(sttClock.duration(to: .now).components.attoseconds / 1_000_000_000_000_000)

                // In Hybrid Advanced Mode, use Apple Speech's 0ms live preview + Rust phonetic scorer (<0.5ms)
                // to inject ONLY the Top-5 phonetically matching vocab terms into Idiolect-ASR 0.6B!
                if self.speechEngineKind == .idiolectMLX {
                    let liveDraft = [self.committedTranscript, self.volatileTranscript]
                        .map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }
                        .filter { !$0.isEmpty }
                        .joined(separator: " ")
                    self.appleSpeech.cancel()
                    let routedVocab: [String]
                    if NativeMLXSpeechEngine.isRuntimeAvailable {
                        // Native Rust PersonalHarness (`Two-Tower v0.3` + `AcousticRAG K=3` + `OnlineFM`)
                        // searches up to 120+ terms directly from Metal audio features in <1.2ms,
                        // so never drop candidates via Apple Speech's noisy liveDraft text filter!
                        routedVocab = Array(self.transientLastVocab.prefix(120))
                    } else if !liveDraft.isEmpty && !self.transientLastVocab.isEmpty {
                        routedVocab = (try? self.bridge.selectRelevantVocab(
                            draftText: liveDraft,
                            candidates: self.transientLastVocab,
                            maxResults: 5,
                            minSimilarity: 0.58
                        )) ?? []
                    } else {
                        routedVocab = Array(self.transientLastVocab.prefix(5))
                    }
                    let effStyle = self.effectiveOutputStyle(for: anchor.bundleId)
                    let styleName = (effStyle.endingTone == .casual || (effStyle.endingTone == .preserve && self.activeCategory == .messenger)) ? "casual" : ""
                    let curBundle = anchor.bundleId ?? ""
                    let prevCtx: String
                    if !self.lastContextText.isEmpty,
                       self.lastContextBundleId == curBundle,
                       Date().timeIntervalSince(self.lastContextAt) <= 60.0 {
                        prevCtx = self.lastContextText
                    } else {
                        prevCtx = ""
                    }
                    self.idiolectMLXSpeech.setPreparedVocab(routedVocab)
                    self.idiolectMLXSpeech.setPreparedAppBundle(anchor.bundleId)
                    self.idiolectMLXSpeech.setPreparedStyle(styleName)
                    self.idiolectMLXSpeech.setPreparedContext(prevCtx)
                    self.transientLastVocab = routedVocab
                    dictationLogger.info("Hybrid MLX router: draftChars=\(liveDraft.count) routed=\(routedVocab.count) style=\(styleName.isEmpty ? "formal" : styleName) ctx=\(prevCtx.count)c")
                }

                let recognized: String
                if isNativeMLXFastPath && committedCursor > 0 && committedCursor <= rawPCM.count {
                    // Overlap 120ms before `committedCursor` so any consonant starting right on the boundary is never clipped.
                    let tailStart = max(0, committedCursor - 1920)
                    let tailPCM = Array(rawPCM[tailStart...])
                    let sessionFloor = Self.estimateNoiseFloor(rawPCM)
                    if tailPCM.count >= 1600 && Self.hasVoiceEnergy(tailPCM, noiseFloor: sessionFloor) {
                        let tailText = (try await speechEngine.finishRecognition(compactedPCM16k: tailPCM))
                            .trimmingCharacters(in: .whitespacesAndNewlines)
                        recognized = [committedPrefix, tailText]
                            .filter { !$0.isEmpty }
                            .joined(separator: " ")
                    } else {
                        recognized = committedPrefix
                    }
                } else {
                    recognized = try await speechEngine.finishRecognition(compactedPCM16k: compactedPCM)
                }
                let sttMs = Int(sttClock.duration(to: .now).components.attoseconds / 1_000_000_000_000_000)

                let trimmedRecognized = recognized.trimmingCharacters(in: .whitespacesAndNewlines)
                guard !trimmedRecognized.isEmpty else {
                    if rawPCM.count > 4800 {
                        dictationLogger.info("Empty speech recognition after \(rawPCM.count) PCM samples")
                        self.phase = .error("인식된 음성이 없습니다")
                        self.hudController?.show()
                        self.scheduleHudDismiss(after: .milliseconds(1400))
                    } else {
                        self.phase = .idle
                        self.hudController?.hide()
                    }
                    return
                }

                // Step 1: Deterministic Rust Core Polish (<1ms)
                let profile = (try? self.bridge.classifyApp(bundleId: anchor.bundleId, appName: anchor.appName))
                    ?? AppProfile(
                        category: self.activeCategory,
                        displayName: self.activeCategory.displayName,
                        preferEnglishTechTerms: false,
                        appendPeriod: false,
                        smartPunctuation: true,
                        trailingNewline: false,
                        endingTone: .preserve,
                        priorityTerms: []
                    )

                // Step 1: Deterministic Rust Core Polish (<1ms) — apply only on the default (Apple) engine;
                // Idiolect-ASR (Qwen MLX) handles spoken cleanup, punctuation, and tone end-to-end.
                let useRustPolish = polishEnabled && self.idiolectMLXConfig.removeFillersEnabled && !(speechEngine is IdiolectMLXSpeechEngine)
                let polishResp = try self.bridge.polish(
                    rawText: trimmedRecognized,
                    bundleId: anchor.bundleId,
                    appName: anchor.appName,
                    polishEnabled: useRustPolish,
                    recordUtterance: self.snapshot.historyOptIn,
                    engineUsed: speechEngine.engineId
                )

                // Step 2: Optional Micro-LLM / API refinement with hard timeout & non-rewriting fallback
                let refRes = await RefinementRunner.refineWithFallback(
                    engine: refineEngine,
                    rawText: trimmedRecognized,
                    baselineCleaned: polishResp.report.cleanedText,
                    profile: profile,
                    timeoutMs: timeoutMs,
                    bridge: self.bridge
                )

                let finalText = self.applyOutputStylePreferences(to: refRes.text, bundleId: anchor.bundleId)
                guard !finalText.isEmpty else {
                    self.phase = .idle
                    self.hudController?.hide()
                    return
                }

                // Step 3: Origin-guaranteed, clipboard-preserving injection
                self.phase = .injecting
                let injectClock = ContinuousClock.now
                final class FastDismissFlag { var triggered = false }
                let fastFlag = FastDismissFlag()
                let outcome = await self.textInjector.inject(text: finalText, into: anchor) { [weak self] in
                    guard let self else { return }
                    fastFlag.triggered = true
                    self.phase = .done(finalText)
                    self.scheduleHudDismiss(after: .milliseconds(220))
                }
                let injectMs = Int(injectClock.duration(to: .now).components.attoseconds / 1_000_000_000_000_000)
                dictationLogger.notice("Finalize timing: stopPCM=\(stopPcmMs)ms prepWait=\(prepWaitMs)ms compact=\(compactMs)ms stt=\(sttMs)ms inject=\(injectMs)ms rawSamples=\(rawPCM.count) compacted=\(compactedPCM.count) chars=\(finalText.count)")

                let summary = LastDictationSummary(
                    rawText: trimmedRecognized,
                    finalText: finalText,
                    appCategory: profile.category,
                    targetAppName: anchor.appName,
                    speechEngineName: speechEngine.displayName,
                    refinementEngineName: refineEngine.displayName,
                    sttMs: max(0, sttMs),
                    refineMs: max(0, refRes.elapsedMs + Int(polishResp.polishMs.rounded())),
                    injectMs: max(0, injectMs),
                    usedFallback: refRes.usedFallback
                )
                self.lastDictation = summary
                self.lastDictationFinishedAt = Date()
                self.lastContextText = String(finalText.prefix(80))
                self.lastContextBundleId = anchor.bundleId ?? ""
                self.lastContextAt = Date()
                self.recentDictations.insert(summary, at: 0)
                if self.recentDictations.count > 60 {
                    self.recentDictations.removeLast(self.recentDictations.count - 60)
                }

                if outcome.method == .copiedNeedsAccessibility {
                    self.phase = .copiedNeedsAccessibility(finalText)
                    self.refreshSnapshot()
                    self.hudController?.show()
                    self.scheduleHudDismiss(after: .seconds(3.2))
                } else {
                    if !fastFlag.triggered {
                        self.phase = .done(finalText)
                        self.scheduleHudDismiss(after: .milliseconds(220))
                    }
                    self.refreshSnapshot()
                    // Do NOT auto-populate recognition_vocab from ordinary unedited dictation frequency
                    // (otherwise common Korean words like "거야/있는/이게" pollute vocab biasing prompts).
                    // Vocabulary grows strictly from explicit user entries and real post-edit corrections.

                    // Step 4: Silent post-edit anti-poisoning watcher + Personal LoRA feature capture
                    self.transientLastPCM = compactedPCM
                    self.transientPCMClearTask?.cancel()
                    self.transientPCMClearTask = Task { @MainActor [weak self] in
                        // Keep PCM slightly longer than PostEditWatcher's ~19.8s watch window
                        try? await Task.sleep(for: .seconds(25))
                        self?.transientLastPCM = []
                    }

                    self.postEditWatcher.watch(
                        injectedText: finalText,
                        anchor: anchor,
                        outcome: outcome,
                        onAcceptedUnedited: { [weak self] accepted, origin in
                            guard let self, !self.transientLastPCM.isEmpty else { return }
                            let pcmCopy = self.transientLastPCM
                            let vocabCopy = self.transientLastVocab
                            let langName = self.dictationLanguage.mlxLanguageName
                            let appBundle = origin.bundleId ?? ""
                            self.transientLastPCM = []
                            self.transientPCMClearTask?.cancel()
                            Task { [weak self] in
                                await self?.idiolectMLXSpeech.captureCorrection(
                                    pcm16k: pcmCopy,
                                    correctedText: accepted,
                                    vocab: vocabCopy,
                                    language: langName,
                                    appBundle: appBundle,
                                    sampleKind: "positive"
                                )
                                await self?.refreshMLXStatus()
                                self?.schedulePostCaptureTrainingCheck()
                            }
                        }
                    ) { [weak self] injected, edited, origin in
                        guard let self else { return }
                        let ev = self.submitCorrection(
                            injectedText: injected,
                            editedText: edited,
                            category: origin.bundleId != nil ? profile.category : .general,
                            bundleId: origin.bundleId,
                            appName: origin.appName
                        )
                        if let ev,
                           (ev.decision == .autoApplied || ev.decision == .pendingCandidate),
                           self.showLearnedNotchAlert,
                           self.hudPlacement != .menuBarOnly,
                           case .idle = self.phase {
                            self.phase = .learned(ev)
                            self.hudController?.show()
                            self.scheduleHudDismiss(after: .milliseconds(1800))
                        }
                        if let ev,
                           ev.decision == .autoApplied,
                           !self.transientLastPCM.isEmpty {
                            // Silently feed audio_tower features into Personal LoRA ONLY when confirmed as autoApplied
                            // (never train on unconfirmed pendingCandidate or rejected thought changes).
                            let pcmCopy = self.transientLastPCM
                            var vocabCopy = self.transientLastVocab
                            let learnedTerm = ev.afterTerm.trimmingCharacters(in: .whitespacesAndNewlines)
                            if !learnedTerm.isEmpty,
                               !vocabCopy.contains(where: { $0.caseInsensitiveCompare(learnedTerm) == .orderedSame }) {
                                vocabCopy.insert(learnedTerm, at: 0)
                            }
                            let langName = self.dictationLanguage.mlxLanguageName
                            let appBundle = origin.bundleId ?? ""
                            let misheardCopy = ev.beforeTerm.trimmingCharacters(in: .whitespacesAndNewlines)
                            self.transientLastPCM = []
                            self.transientPCMClearTask?.cancel()
                            Task { [weak self] in
                                await self?.idiolectMLXSpeech.captureCorrection(
                                    pcm16k: pcmCopy,
                                    correctedText: edited,
                                    vocab: vocabCopy,
                                    language: langName,
                                    appBundle: appBundle,
                                    sampleKind: "correction",
                                    misheardTerm: misheardCopy
                                )
                                await self?.refreshMLXStatus()
                                self?.schedulePostCaptureTrainingCheck()
                            }
                        } else if Self.isPunctuationOnlyEdit(injected: injected, edited: edited),
                                  !self.transientLastPCM.isEmpty {
                            // Pure punctuation edit (e.g. adding `?`, `!`, `(?)`, or fixing `,`):
                            // Never pollute Lexicon/Vocab/AcousticRAG — feed ONLY into idle decoder/intonation adaptation.
                            let pcmCopy = self.transientLastPCM
                            let langName = self.dictationLanguage.mlxLanguageName
                            let appBundle = origin.bundleId ?? ""
                            self.transientLastPCM = []
                            self.transientPCMClearTask?.cancel()
                            dictationLogger.notice("Captured punctuation-only edit for decoder style adaptation")
                            Task { [weak self] in
                                await self?.idiolectMLXSpeech.captureCorrection(
                                    pcm16k: pcmCopy,
                                    correctedText: edited,
                                    vocab: [],
                                    language: langName,
                                    appBundle: appBundle,
                                    sampleKind: "punctuation_correction"
                                )
                                await self?.refreshMLXStatus()
                                self?.schedulePostCaptureTrainingCheck()
                            }
                        }
                    }
                }
            } catch {
                let ns = error as NSError
                if ns.domain == "Idiolect.MLX", ns.code == -2 || ns.code == -1 {
                    self.phase = .error(self.t("모델이 없어 Apple 엔진으로 전환했어요", "Model missing — switched to Apple engine", ja: "モデルがないため Apple エンジンに切替", zh: "缺少模型，已切换到 Apple 引擎"))
                    self.scheduleHudDismiss(after: .seconds(2))
                    self.fallbackIfMLXMissing(force: true)
                } else {
                    self.phase = .error(error.localizedDescription)
                    self.scheduleHudDismiss(after: .seconds(2))
                    self.fallbackIfMLXMissing()
                }
            }
        }
    }

    /// Detects edits where the spoken words are 100% identical and only punctuation
    /// (e.g. `?`, `!`, `(?)`, `,`, `.`, `~`) was added, removed, or changed.
    private static func isPunctuationOnlyEdit(injected: String, edited: String) -> Bool {
        let a = injected.trimmingCharacters(in: .whitespacesAndNewlines)
        let b = edited.trimmingCharacters(in: .whitespacesAndNewlines)
        guard a != b, b.count >= 4, abs(b.count - a.count) <= 6 else { return false }
        let punctAndSpace = CharacterSet.punctuationCharacters
            .union(.whitespacesAndNewlines)
            .union(CharacterSet(charactersIn: "~…·"))
        let strip = { (s: String) -> String in
            String(s.unicodeScalars.filter { !punctAndSpace.contains($0) })
        }
        let coreA = strip(a)
        let coreB = strip(b)
        return coreA.count >= 3 && coreA == coreB
    }

    private func scheduleHudDismiss(after delay: Duration) {
        dismissHudTask?.cancel()
        dismissHudTask = Task { @MainActor [weak self] in
            try? await Task.sleep(for: delay)
            guard let self, !Task.isCancelled else { return }
            self.hudController?.hide()
            self.phase = .idle
        }
    }

    // MARK: - Studio & Learning Actions

    func submitCorrection(
        injectedText: String,
        editedText: String,
        category: AppCategory? = nil,
        bundleId: String? = nil,
        appName: String? = nil
    ) -> LearningEvent? {
        let ev = try? bridge.analyzeCorrection(
            injectedText: injectedText,
            editedText: editedText,
            bundleId: bundleId,
            appName: appName,
            categoryOverride: category
        )
        if let ev, ev.decision == .autoApplied {
            if speechEngineKind == .idiolectMLX {
                // In MLX vector mode, do NOT pollute the text-replacement lexicon (A -> B).
                // Instead, pronunciation-to-word mapping is stored in AcousticRAG / Two-Tower,
                // and clean word-level corrections are added to Recognition Vocab as acoustic candidates.
                if let lexId = ev.createdLexiconId {
                    try? bridge.deleteLexicon(id: lexId)
                }
                let term = ev.afterTerm.trimmingCharacters(in: .whitespacesAndNewlines)
                let wordCount = term.split(whereSeparator: \.isWhitespace).count
                if term.count >= 2, term.count <= 18, wordCount <= 2 {
                    let scope = bundleId ?? RecognitionVocabEntry.globalScopeKey
                    let scopeName = (scope == RecognitionVocabEntry.globalScopeKey) ? "공통" : (appName ?? scope)
                    var updated = recognitionVocab
                    if !updated.contains(where: { $0.scopeKey == scope && $0.term.caseInsensitiveCompare(term) == .orderedSame }) {
                        let entry = RecognitionVocabEntry(
                            term: term,
                            scopeKey: scope,
                            appName: scopeName,
                            isAutoLearned: true,
                            useCount: 1
                        )
                        updated.insert(entry, at: 0)
                        recognitionVocab = updated
                        unseenVocabIds.insert(entry.id)
                    }
                }
            } else if let lexId = ev.createdLexiconId {
                unseenLexiconIds.insert(lexId)
            }
        }
        refreshSnapshot()
        return ev
    }

    func resolveLearningEvent(id: Int64, action: String) {
        try? bridge.resolveLearningEvent(eventId: id, action: action)
        refreshSnapshot()
    }

    func addLexiconEntry(spoken: String, english: String, hangul: String, preference: ScriptPreference, scope: String?) {
        let spokenList = spoken
            .split(separator: ",")
            .map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }
            .filter { !$0.isEmpty }
        try? bridge.addLexicon(
            spokenForms: spokenList.isEmpty ? [hangul] : spokenList,
            englishForm: english,
            hangulForm: hangul,
            preference: preference,
            appScope: scope
        )
        refreshSnapshot()
    }

    func promoteLexiconToGlobal(id: Int64) {
        try? bridge.promoteLexiconToGlobal(id: id)
        refreshSnapshot()
    }

    func updateLexiconPreference(id: Int64, preference: ScriptPreference) {
        try? bridge.updateLexiconPreference(id: id, preference: preference)
        refreshSnapshot()
    }

    func deleteLexicon(id: Int64) {
        try? bridge.deleteLexicon(id: id)
        refreshSnapshot()
    }

    func addFiller(_ phrase: String) {
        try? bridge.addCustomFiller(phrase)
        refreshSnapshot()
    }

    func removeFiller(_ phrase: String) {
        try? bridge.removeCustomFiller(phrase)
        refreshSnapshot()
    }

    func saveProfile(_ profile: AppProfile) {
        try? bridge.upsertProfile(profile)
        refreshSnapshot()
    }

    func saveAppOverride(_ override: AppStyleOverride) {
        try? bridge.upsertAppOverride(override)
        refreshSnapshot()
    }

    func deleteAppOverride(bundleId: String) {
        try? bridge.deleteAppOverride(bundleId: bundleId)
        refreshSnapshot()
    }

    func runningCandidateApps() -> [(bundleId: String, appName: String)] {
        let existing = Set(snapshot.appOverrides.map(\.bundleId))
        var seen = Set<String>()
        var result: [(bundleId: String, appName: String)] = []
        for app in NSWorkspace.shared.runningApplications where app.activationPolicy == .regular {
            guard let bid = app.bundleIdentifier,
                  !bid.isEmpty,
                  bid != "com.leejongmin.idiolect",
                  !existing.contains(bid),
                  !seen.contains(bid) else {
                continue
            }
            seen.insert(bid)
            let name = app.localizedName ?? bid
            result.append((bundleId: bid, appName: name))
        }
        return result.sorted { $0.appName.localizedCaseInsensitiveCompare($1.appName) == .orderedAscending }
    }

    func registerManualAppOverride(bundleId: String, appName: String) {
        let base = try? bridge.classifyApp(bundleId: bundleId, appName: appName)
        let category = base?.category ?? .general
        let ov = AppStyleOverride(
            bundleId: bundleId,
            appName: appName,
            category: category,
            useCustomStyle: true,
            preferEnglishTechTerms: base?.preferEnglishTechTerms ?? (category == .code || category == .terminal),
            appendPeriod: base?.appendPeriod ?? false,
            smartPunctuation: base?.smartPunctuation ?? (category != .terminal),
            trailingNewline: base?.trailingNewline ?? false,
            endingTone: base?.endingTone ?? .preserve,
            useCount: 0,
            lastUsedAt: ""
        )
        saveAppOverride(ov)
    }

    func setHistoryOptIn(_ enabled: Bool) {
        try? bridge.setHistoryOptIn(enabled)
        refreshSnapshot()
    }

    func fetchAcousticRAGMap() async -> AcousticRAGMapResponse? {
        if !mlxRuntimeStatus.daemonRunning {
            try? await idiolectMLXSpeech.ensureDaemonAndWarmup()
        }
        return await idiolectMLXSpeech.fetchAcousticRAGMap()
    }

    func clearAcousticRAG() async {
        await idiolectMLXSpeech.clearAcousticRAG()
        await refreshMLXStatus()
    }

    func wipeMLXRuntimeAndModels(includePersonalData: Bool = false) async -> String {
        cancelMLXInstall()
        mlxLastError = nil
        let freedBytes = await idiolectMLXSpeech.wipeRuntimeAndModels(includePersonalData: includePersonalData)
        if speechEngineKind == .idiolectMLX {
            speechEngineKind = .appleOnDevice
        }
        await refreshMLXStatus(verifyPython: true)
        let mb = Double(freedBytes) / (1024.0 * 1024.0)
        let sizeText = mb >= 1024.0 ? String(format: "%.2f GB", mb / 1024.0) : String(format: "%.0f MB", mb)
        let summary = includePersonalData
            ? t("런타임·모델·목소리 학습 데이터를 모두 삭제했습니다 (\(sizeText) 확보).", "Removed runtime, models, and voice data (\(sizeText) freed).")
            : t("런타임과 모델 파일을 모두 삭제했습니다 (\(sizeText) 확보).", "Removed runtime and models (\(sizeText) freed).")
        mlxCheckSummary = summary
        return summary
    }

    func clearHistory() {
        try? bridge.clearUtterances()
        refreshSnapshot()
    }

    func refreshMLXStatus(verifyPython: Bool = false) async {
        let wasTraining = mlxRuntimeStatus.isTrainingPersonal
        let status = await idiolectMLXSpeech.fetchStatus(verifyPython: verifyPython)
        self.mlxRuntimeStatus = status
        if !status.runtimeInstalled || !status.modelInstalled || !status.modelLoaded || status.diagnosticDetail != nil {
            self.mlxCheckSummary = nil
        }

        if status.isTrainingPersonal {
            recentlyCompletedPersonalTraining = false
            personalTrainingCompletionTask?.cancel()
            ensurePersonalTrainingPolling()
        } else if wasTraining {
            personalTrainingPollTask?.cancel()
            personalTrainingPollTask = nil
            markPersonalTrainingCompleted()
        }
    }

    private func ensurePersonalTrainingPolling() {
        guard personalTrainingPollTask == nil else { return }
        personalTrainingPollTask = Task { @MainActor [weak self] in
            defer { self?.personalTrainingPollTask = nil }
            for _ in 0..<240 {
                try? await Task.sleep(for: .milliseconds(350))
                guard let self, !Task.isCancelled else { return }
                let wasTraining = self.mlxRuntimeStatus.isTrainingPersonal
                let status = await self.idiolectMLXSpeech.fetchStatus()
                self.mlxRuntimeStatus = status
                if !status.isTrainingPersonal {
                    if wasTraining {
                        self.markPersonalTrainingCompleted()
                    }
                    return
                }
            }
        }
    }

    private func schedulePostCaptureTrainingCheck() {
        Task { @MainActor [weak self] in
            try? await Task.sleep(for: .milliseconds(500))
            guard let self else { return }
            await self.refreshMLXStatus()
        }
    }

    private func markPersonalTrainingCompleted() {
        recentlyCompletedPersonalTraining = true
        personalTrainingCompletionTask?.cancel()
        personalTrainingCompletionTask = Task { @MainActor [weak self] in
            try? await Task.sleep(for: .milliseconds(6000))
            guard let self, !Task.isCancelled else { return }
            self.recentlyCompletedPersonalTraining = false
        }
    }

    func warmupMLXRuntime() async {
        guard !isWarmingUpMLX else { return }
        isWarmingUpMLX = true
        mlxLastError = nil
        mlxCheckSummary = nil
        defer { isWarmingUpMLX = false }
        do {
            try await idiolectMLXSpeech.ensureDaemonAndWarmup()
        } catch {
            mlxLastError = error.localizedDescription
        }
        await refreshMLXStatus()
    }

    /// Deep runtime & model health check + automatic repair.
    /// Verifies Python packages, daemon script, model integrity, and actually loads the model in the daemon.
    func checkAndRepairMLXRuntime() async {
        guard !isCheckingMLX, !isInstallingMLX else { return }
        isCheckingMLX = true
        mlxLastError = nil
        mlxCheckSummary = nil
        defer { isCheckingMLX = false }

        await refreshMLXStatus(verifyPython: true)
        let s = mlxRuntimeStatus

        if !(s.pythonFound && s.pythonPackagesOk && s.scriptFound && s.modelInstalled) {
            installMLXRuntimeAndModel()
            return
        }

        // All files & Python packages look present — verify actual daemon startup & model load!
        do {
            let needsRestart = !s.daemonRunning || !s.modelLoaded || s.diagnosticDetail != nil
            try await idiolectMLXSpeech.ensureDaemonAndWarmup(forceRestart: needsRestart && s.daemonRunning && !s.modelLoaded)
            await refreshMLXStatus(verifyPython: true)
            if mlxRuntimeStatus.modelLoaded {
                mlxCheckSummary = t(
                    "점검 완료 · 런타임과 모델이 정상 적재되었습니다.",
                    "Check passed — runtime and model loaded cleanly.",
                    ja: "点検完了 · ランタイムとモデルが正常に読み込まれました。",
                    zh: "检查通过 · 运行时与模型已正常加载。"
                )
            } else {
                mlxLastError = mlxRuntimeStatus.diagnosticDetail ?? t(
                    "데몬은 응답했지만 모델이 적재되지 않았습니다.",
                    "Daemon responded but the model is not loaded.",
                    ja: "デーモンは応答しましたがモデルが読み込まれていません。",
                    zh: "守护进程已响应，但模型未加载。"
                )
            }
        } catch {
            let ns = error as NSError
            mlxLastError = error.localizedDescription
            await refreshMLXStatus(verifyPython: true)
            if ns.domain == "Idiolect.MLX", ns.code == -1 || ns.code == -2 {
                installMLXRuntimeAndModel()
            }
        }
    }

    func sleepMLXRuntime() async {
        await idiolectMLXSpeech.sleepModel()
        await refreshMLXStatus()
    }

    func installMLXRuntimeAndModel() {
        guard !isInstallingMLX else { return }
        isInstallingMLX = true
        mlxInstallProgress = 0.04
        mlxInstallStatusText = t(
            "전용 MLX 런타임 및 모델 설치 준비 중...",
            "Preparing MLX runtime & model install...",
            ja: "専用 MLX ランタイムとモデルの準備中...",
            zh: "正在准备专属 MLX 运行时与模型安装..."
        )
        mlxLastError = nil
        mlxCheckSummary = nil

        mlxInstallTask?.cancel()
        mlxInstallTask = Task { @MainActor [weak self] in
            guard let self else { return }
            defer {
                self.isInstallingMLX = false
                self.mlxInstallTask = nil
            }
            do {
                try await self.idiolectMLXSpeech.installRuntimeAndModel { [weak self] progress, status in
                    Task { @MainActor [weak self] in
                        guard let self else { return }
                        self.mlxInstallProgress = progress
                        self.mlxInstallStatusText = status
                    }
                }
                await self.refreshMLXStatus(verifyPython: true)
                if self.mlxRuntimeStatus.runtimeInstalled && self.mlxRuntimeStatus.modelInstalled {
                    let alreadySelected = (self.speechEngineKind == .idiolectMLX)
                    self.speechEngineKind = .idiolectMLX
                    if alreadySelected {
                        await self.warmupMLXRuntime()
                    }
                }
                self.mlxInstallProgress = 1.0
                self.mlxInstallStatusText = ""
            } catch is CancellationError {
                self.mlxInstallStatusText = ""
                self.mlxInstallProgress = 0
            } catch {
                self.mlxLastError = error.localizedDescription
                self.mlxInstallStatusText = ""
                self.mlxInstallProgress = 0
            }
        }
    }

    func cancelMLXInstall() {
        idiolectMLXSpeech.cancelInstall()
        mlxInstallTask?.cancel()
        mlxInstallTask = nil
        isInstallingMLX = false
        mlxInstallProgress = 0
        mlxInstallStatusText = ""
    }

    func triggerPersonalLoRATraining(isAutomatic: Bool = false) async {
        guard !isPersonalTrainingActive else { return }
        if isAutomatic && phase != .idle { return }
        isStartingPersonalTraining = true
        recentlyCompletedPersonalTraining = false
        personalTrainingCompletionTask?.cancel()
        mlxLastError = nil
        let progressPoller = Task { @MainActor [weak self] in
            while !Task.isCancelled {
                try? await Task.sleep(for: .milliseconds(150))
                guard let self, !Task.isCancelled, self.isStartingPersonalTraining else { break }
                self.mlxRuntimeStatus = await self.idiolectMLXSpeech.fetchStatus(verifyPython: false)
            }
        }
        defer {
            progressPoller.cancel()
            isStartingPersonalTraining = false
        }
        do {
            let outcome = try await idiolectMLXSpeech.triggerPersonalTraining(maxSteps: isAutomatic ? 24 : 28)
            await refreshMLXStatus()
            if let outcome {
                lastDreamSummary = outcome.summary
                if outcome.status == .committed || outcome.status == .memoryOnly {
                    recentlyCompletedPersonalTraining = true
                    personalTrainingCompletionTask?.cancel()
                    personalTrainingCompletionTask = Task { @MainActor [weak self] in
                        try? await Task.sleep(for: .milliseconds(6000))
                        guard let self, !Task.isCancelled else { return }
                        self.recentlyCompletedPersonalTraining = false
                    }
                }
            } else if !NativeMLXSpeechEngine.isRuntimeAvailable {
                ensurePersonalTrainingPolling()
            }
        } catch {
            if !isAutomatic {
                mlxLastError = error.localizedDescription
            }
        }
    }

    func resetPersonalLoRA() async {
        guard !isPersonalTrainingActive else { return }
        await idiolectMLXSpeech.resetPersonalLoRA()
        lastDreamSummary = ""
        await refreshMLXStatus()
        statusBanner = t("목소리 맞춤 학습을 초기화했습니다.", "Voice adaptation reset.")
    }

    // MARK: - Smart Idle Dream Scheduler

    private func startDreamScheduler() {
        dreamSchedulerTask?.cancel()
        dreamSchedulerTask = Task { @MainActor [weak self] in
            while !Task.isCancelled {
                try? await Task.sleep(for: .seconds(60))
                guard let self, !Task.isCancelled else { break }
                await self.evaluateDreamTriggerIfIdle()
            }
        }
    }

    private func evaluateDreamTriggerIfIdle() async {
        guard dreamPolicy != .manual else { return }
        guard phase == .idle, !isPersonalTrainingActive else { return }
        guard speechEngineKind == .idiolectMLX, NativeMLXSpeechEngine.isRuntimeAvailable else { return }
        guard Date().timeIntervalSince(lastDictationFinishedAt) >= 60 else { return }

        let anyInputType = CGEventType(rawValue: ~0) ?? .keyDown
        let idleSeconds = CGEventSource.secondsSinceLastEventType(.combinedSessionState, eventType: anyInputType)
        let power = Self.currentPowerInfo()

        switch dreamPolicy {
        case .smartAuto:
            guard idleSeconds >= 300 else { return } // 5+ min idle
            guard !ProcessInfo.processInfo.isLowPowerModeEnabled else { return }
            guard power.onAC || power.batteryPercent >= 30 else { return }
        case .chargingOnly:
            guard idleSeconds >= 180 else { return } // 3+ min idle
            guard power.onAC else { return }
        case .manual:
            return
        }

        let status = await idiolectMLXSpeech.fetchStatus(verifyPython: false)
        let pending = status.personalPendingCount
        guard pending > 0 else { return }

        let lastDreamAt = idiolectMLXSpeech.lastDreamMeta()?.lastDreamAt ?? 0
        let hoursSinceLast = (Date().timeIntervalSince1970 - lastDreamAt) / 3600.0
        let shouldRun = (pending >= Self.personalAutoTrainThreshold) || (pending >= 1 && hoursSinceLast >= 24.0)
        guard shouldRun else { return }

        dictationLogger.info("Auto-Dreaming triggered (policy=\(self.dreamPolicy.rawValue), pending=\(pending), idle=\(Int(idleSeconds))s)")
        await triggerPersonalLoRATraining(isAutomatic: true)
    }

    private static func currentPowerInfo() -> (onAC: Bool, batteryPercent: Int) {
        guard let blob = IOPSCopyPowerSourcesInfo()?.takeRetainedValue(),
              let list = IOPSCopyPowerSourcesList(blob)?.takeRetainedValue() as? [CFTypeRef] else {
            return (true, 100) // Desktop Mac
        }
        if list.isEmpty { return (true, 100) }
        for ps in list {
            guard let desc = IOPSGetPowerSourceDescription(blob, ps)?.takeUnretainedValue() as? [String: Any] else { continue }
            let state = desc[kIOPSPowerSourceStateKey] as? String ?? ""
            let onAC = (state == kIOPSACPowerValue)
            let cur = desc[kIOPSCurrentCapacityKey] as? Int ?? 100
            let maxCap = max(1, desc[kIOPSMaxCapacityKey] as? Int ?? 100)
            let pct = Int((Double(cur) / Double(maxCap)) * 100.0)
            return (onAC, pct)
        }
        return (true, 100)
    }

    // MARK: - Onboarding Voice Calibration (5-sentence Cadence + Initial Personal LoRA)

    func startCalibrationCapture() throws {
        audioCapture.cancelCapture()
        try audioCapture.startCapture(
            onAudioBuffer: { _ in },
            onLevels: { [weak self] levels in
                Task { @MainActor [weak self] in
                    self?.audioLevels = levels
                }
            }
        )
    }

    func finishCalibrationCapture(referenceText: String) async -> Bool {
        let rawPCM = audioCapture.stopAndCollectPCM()
        audioLevels = Array(repeating: 0.12, count: 7)
        guard rawPCM.count >= 4800 else { return false }

        let compacted: [Float]
        if let (c, _) = try? bridge.analyzeAndCompactPCM(samples: rawPCM, sampleRate: 16000, updateCadence: true) {
            compacted = c
        } else {
            compacted = rawPCM
        }
        refreshSnapshot()

        if mlxRuntimeStatus.runtimeInstalled && mlxRuntimeStatus.modelInstalled {
            await idiolectMLXSpeech.captureCorrection(
                pcm16k: compacted,
                correctedText: referenceText,
                vocab: [],
                language: dictationLanguage.mlxLanguageName
            )
            await refreshMLXStatus()
        }
        return true
    }

    func cancelCalibrationCapture() {
        audioCapture.cancelCapture()
        audioLevels = Array(repeating: 0.12, count: 7)
    }

    func candidateRecognitionVocab(bundleId: String?) -> [String] {
        let filtered = recognitionVocab.filter { entry in
            entry.isGlobal || (bundleId != nil && entry.scopeKey == bundleId)
        }
        // Manual entries first, then higher useCount
        let sorted = filtered.sorted { a, b in
            if a.isAutoLearned != b.isAutoLearned { return !a.isAutoLearned }
            if a.isGlobal != b.isGlobal { return !a.isGlobal } // App-specific slightly prioritized over global
            return a.useCount > b.useCount
        }
        return sorted.map(\.term)
    }

    func addRecognitionVocab(
        rawInput: String,
        scopeKey: String = RecognitionVocabEntry.globalScopeKey,
        appName: String = "공통"
    ) {
        let parts = rawInput
            .split(whereSeparator: { $0 == "," || $0 == "\n" })
            .map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }
            .filter { !$0.isEmpty }
        guard !parts.isEmpty else { return }

        var updated = recognitionVocab
        for p in parts {
            if let idx = updated.firstIndex(where: {
                $0.scopeKey == scopeKey && $0.term.caseInsensitiveCompare(p) == .orderedSame
            }) {
                updated[idx].term = p
                updated[idx].isAutoLearned = false
            } else {
                updated.insert(
                    RecognitionVocabEntry(
                        term: p,
                        scopeKey: scopeKey,
                        appName: scopeKey == RecognitionVocabEntry.globalScopeKey ? "공통" : appName,
                        isAutoLearned: false,
                        useCount: 1
                    ),
                    at: 0
                )
            }
        }
        recognitionVocab = updated
    }

    func updateRecognitionVocab(id: UUID, newTerm: String, newScopeKey: String, newAppName: String) {
        let trimmed = newTerm.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty,
              let idx = recognitionVocab.firstIndex(where: { $0.id == id }) else { return }
        recognitionVocab[idx].term = trimmed
        recognitionVocab[idx].scopeKey = newScopeKey
        recognitionVocab[idx].appName = newScopeKey == RecognitionVocabEntry.globalScopeKey ? "공통" : newAppName
        recognitionVocab[idx].isAutoLearned = false
    }

    func removeRecognitionVocab(id: UUID) {
        recognitionVocab.removeAll { $0.id == id }
    }

    /// Mines recurring domain vocabulary using App-Corpus TF-IDF:
    /// - Each app is treated as a document (N_app utterances), all active apps as the corpus (|A| documents).
    /// - App-specific vocabulary: high TF-IDF(t, a) = TF(t, a) * IDF(t) * domainWeight(t) with adaptive min count.
    /// - Common vocabulary promotion: when a term has significant TF across multiple apps (high cross-app DF,
    ///   low IDF), it is consolidated from per-app vocabularies into the Common Vocabulary.
    private func autoDiscoverRecognitionVocab(from text: String, bundleId: String?, appName: String) {
        let scopeKey = bundleId ?? RecognitionVocabEntry.globalScopeKey
        if scopeKey != RecognitionVocabEntry.globalScopeKey {
            appUtteranceTotals[scopeKey, default: 0] += 1
            saveJSON(appUtteranceTotals, key: "idiolect.app_utterance_totals")
        }

        let terms = Self.extractMeaningfulSpokenTerms(from: text)
        guard !terms.isEmpty else { return }

        let now = Date()
        let activeAppCount = max(1, appUtteranceTotals.count)
        let commonAppThreshold = max(2, Int(ceil(0.35 * Double(activeAppCount))))
        var vocabUpdated = recognitionVocab
        var vocabChanged = false

        for term in terms {
            let key = term.lowercased()
            var stat = vocabFrequency[key] ?? VocabFrequencyStat(
                displayForm: term,
                totalCount: 0,
                appCounts: [:],
                lastSeenAt: now
            )
            // Prefer mixed/uppercase display form if seen (e.g., Supabase over supabase)
            if term.contains(where: { $0.isUppercase }) && !stat.displayForm.contains(where: { $0.isUppercase }) {
                stat.displayForm = term
            }
            stat.totalCount += 1
            if scopeKey != RecognitionVocabEntry.globalScopeKey {
                stat.appCounts[scopeKey, default: 0] += 1
            }
            stat.lastSeenAt = now
            vocabFrequency[key] = stat

            let weight = Self.domainTermPriorWeight(stat.displayForm)
            // Document frequency df(t): number of apps where term t has appeared
            let df = max(1, stat.appCounts.count)
            // Smooth IDF across apps: log((1 + |A|) / (1 + df)) + 1
            let idf = log(Double(1 + activeAppCount) / Double(1 + df)) + 1.0

            // Evaluate TF-IDF per app (for app-specific vocab) & significant TF per app (for cross-app common promotion)
            var tfidfQualifiedApps: [String] = []
            var significantTfApps: [String] = []
            for (appBundle, count) in stat.appCounts {
                let nApp = max(count, appUtteranceTotals[appBundle] ?? count)
                let minFloor = max(3, Int(ceil(log(Double(nApp) + 1.0))))
                guard count >= minFloor else { continue }

                let tf = Double(count) / Double(nApp)
                let weightedTf = tf * weight
                let tfidf = weightedTf * idf

                if weightedTf >= 0.03 {
                    significantTfApps.append(appBundle)
                }
                if tfidf >= 0.045 {
                    tfidfQualifiedApps.append(appBundle)
                }
            }

            // Include apps where the user manually added this term
            let existingAppScopes = Set(
                vocabUpdated
                    .filter { !$0.isGlobal && $0.term.caseInsensitiveCompare(stat.displayForm) == .orderedSame }
                    .map(\.scopeKey)
            )
            let crossAppSet = existingAppScopes.union(significantTfApps)
            let qualifiesInCurrentApp = (scopeKey != RecognitionVocabEntry.globalScopeKey && tfidfQualifiedApps.contains(scopeKey))
            let shouldPromoteToCommon = crossAppSet.count >= commonAppThreshold

            if let globalIdx = vocabUpdated.firstIndex(where: {
                $0.isGlobal && $0.term.caseInsensitiveCompare(stat.displayForm) == .orderedSame
            }) {
                vocabUpdated[globalIdx].useCount = max(vocabUpdated[globalIdx].useCount + 1, stat.totalCount)
                vocabChanged = true
            } else if shouldPromoteToCommon {
                // High cross-app DF (low IDF) -> promote from per-app vocabularies into Common Vocabulary
                let wasManual = vocabUpdated.contains {
                    !$0.isGlobal && $0.term.caseInsensitiveCompare(stat.displayForm) == .orderedSame && !$0.isAutoLearned
                }
                vocabUpdated.removeAll {
                    !$0.isGlobal && $0.term.caseInsensitiveCompare(stat.displayForm) == .orderedSame
                }
                let newEntry = RecognitionVocabEntry(
                    term: stat.displayForm,
                    scopeKey: RecognitionVocabEntry.globalScopeKey,
                    appName: "공통",
                    isAutoLearned: !wasManual,
                    useCount: stat.totalCount
                )
                vocabUpdated.append(newEntry)
                unseenVocabIds.insert(newEntry.id)
                vocabChanged = true
            } else if let sameAppIdx = vocabUpdated.firstIndex(where: {
                $0.scopeKey == scopeKey && $0.term.caseInsensitiveCompare(stat.displayForm) == .orderedSame
            }) {
                let appCount = stat.appCounts[scopeKey] ?? 1
                vocabUpdated[sameAppIdx].useCount = max(vocabUpdated[sameAppIdx].useCount + 1, appCount)
                vocabChanged = true
            } else if qualifiesInCurrentApp {
                let appCount = stat.appCounts[scopeKey] ?? 1
                let newEntry = RecognitionVocabEntry(
                    term: stat.displayForm,
                    scopeKey: scopeKey,
                    appName: appName,
                    isAutoLearned: true,
                    useCount: appCount
                )
                vocabUpdated.append(newEntry)
                unseenVocabIds.insert(newEntry.id)
                vocabChanged = true
            }
        }

        // Bound frequency table to top 500 entries
        if vocabFrequency.count > 500 {
            let trimmedKeys = vocabFrequency
                .sorted { a, b in
                    if a.value.totalCount != b.value.totalCount { return a.value.totalCount > b.value.totalCount }
                    return a.value.lastSeenAt > b.value.lastSeenAt
                }
                .prefix(450)
                .map(\.key)
            let keepSet = Set(trimmedKeys)
            vocabFrequency = vocabFrequency.filter { keepSet.contains($0.key) }
        }
        saveJSON(vocabFrequency, key: "idiolect.vocab_frequency")

        if vocabChanged {
            let autoEntries = vocabUpdated.filter { $0.isAutoLearned }
            if autoEntries.count > 200,
               let victim = autoEntries.min(by: { $0.useCount < $1.useCount }) {
                vocabUpdated.removeAll { $0.id == victim.id }
            }
            recognitionVocab = vocabUpdated
        }
    }

    /// Domain prior weight: technical/brand tokens & multi-syllable Korean compounds need slightly less
    /// raw volume than short 2-character Korean nouns to prove significance.
    private static func domainTermPriorWeight(_ term: String) -> Double {
        let hasLatin = term.unicodeScalars.contains { ($0.value >= 65 && $0.value <= 90) || ($0.value >= 97 && $0.value <= 122) }
        if hasLatin {
            let hasUpperOrSymbol = term.contains(where: { $0.isUppercase || $0.isNumber || $0 == "." || $0 == "-" })
            return hasUpperOrSymbol ? 1.40 : 1.10
        }
        return term.count >= 3 ? 1.15 : 0.85
    }

    private static let englishStopwords: Set<String> = [
        "the", "and", "for", "with", "this", "that", "from", "you", "are", "was", "have",
        "not", "but", "what", "all", "were", "when", "can", "there", "use", "your", "how",
        "will", "just", "like", "then", "also", "into", "only", "some", "very", "here", "yes", "okay"
    ]

    private static let koreanStopwords: Set<String> = [
        "그냥", "진짜", "이거", "저거", "그거", "여기", "거기", "지금", "오늘", "내일", "어제",
        "하나", "우리", "내가", "제가", "그때", "때문", "정도", "같은", "아니", "근데", "그래서",
        "그리고", "하지만", "그러면", "일단", "약간", "조금", "많이", "너무", "정말", "완전",
        "바로", "다시", "계속", "항상", "이미", "아직", "먼저", "다음", "마지막", "경우", "부분",
        "내용", "문제", "방법", "생각", "느낌", "시간", "사람", "이야기", "말씀", "확인", "진행",
        "사용", "추가", "수정", "삭제", "변경", "설정", "적용", "작업", "필요", "가능", "중요",
        "다른", "모든", "어떤", "이런", "그런", "저런", "무슨", "어디", "언제", "누구", "어떻게",
        "원래", "사실", "보통", "아마", "혹시", "결국", "특히", "직접", "따로", "함께", "같이", "혼자",
        // Common conversational fillers / pronouns / light verbs that pollute recognition vocab
        "거야", "거지", "건가", "것들", "것도", "것이", "것은", "것을", "뭔가", "한번", "맞아", "맞지",
        "있는", "없는", "되는", "하는", "있어", "없어", "돼야", "되면", "하면", "하지", "하고", "해서",
        "되나", "하나", "싶다", "싶어", "봅시다", "이렇게", "그렇게", "저렇게", "수가", "대해", "쓰고",
        "말할", "관련", "관련된", "없을까", "있을까", "할까", "될까", "어쩔", "이건", "그건", "저건"
    ]

    private static let koreanParticles: [String] = [
        "에서는", "으로는", "이라는", "이라서", "에서", "으로", "부터", "까지", "처럼", "만큼",
        "보다", "이랑", "하고", "은", "는", "이", "가", "을", "를", "에", "의", "로", "와", "과", "도", "만", "랑"
    ]

    private static let koreanPredicateEndings: [String] = [
        "하는", "되는", "있는", "없는", "했어", "해요", "니다", "세요", "시다", "거든", "잖아",
        "는데", "은데", "해서", "하면", "하고", "이고", "이다", "있다", "없다", "같아", "싶어",
        "싶다", "봐야", "해야", "할게", "될까", "할까", "을까", "인가", "일까", "는가", "네요",
        "군요", "지요", "어요", "아요", "였어", "겠어", "지만", "면서", "니까", "려고", "다가",
        "도록", "다면", "라면", "거나", "했다", "된다", "한다", "겠다", "되나", "지나", "나서",
        "가서", "어서", "아서", "야지", "는지", "은지", "는데"
    ]

    private static func extractMeaningfulSpokenTerms(from text: String) -> [String] {
        var seenLower = Set<String>()
        var results: [String] = []

        // 1. English / Ko-En technical & brand tokens
        if let enRegex = try? NSRegularExpression(pattern: #"[A-Za-z][A-Za-z0-9]*(?:\.[A-Za-z0-9]+|[-_][A-Za-z0-9]+)*"#) {
            let nsRange = NSRange(text.startIndex..<text.endIndex, in: text)
            for match in enRegex.matches(in: text, range: nsRange) {
                guard let r = Range(match.range, in: text) else { continue }
                let token = String(text[r])
                let low = token.lowercased()
                guard token.count >= 2, token.count <= 26, !englishStopwords.contains(low) else { continue }
                if seenLower.insert(low).inserted {
                    results.append(token)
                }
            }
        }

        // 2. Korean meaningful nouns / compound domain terms (strip particles, filter predicates & stopwords)
        if let koRegex = try? NSRegularExpression(pattern: #"[가-힣]{2,12}"#) {
            let nsRange = NSRange(text.startIndex..<text.endIndex, in: text)
            for match in koRegex.matches(in: text, range: nsRange) {
                guard let r = Range(match.range, in: text) else { continue }
                let raw = String(text[r])
                if koreanPredicateEndings.contains(where: { raw.hasSuffix($0) }) { continue }

                var stem = raw
                for p in koreanParticles {
                    if stem.hasSuffix(p) && stem.count - p.count >= 2 {
                        stem = String(stem.dropLast(p.count))
                        break
                    }
                }
                guard stem.count >= 2, stem.count <= 10 else { continue }
                if koreanStopwords.contains(stem) { continue }
                if koreanPredicateEndings.contains(where: { stem.hasSuffix($0) }) { continue }

                if seenLower.insert(stem).inserted {
                    results.append(stem)
                }
            }
        }

        return results
    }

    func clearLearningEvents() {
        try? bridge.clearLearningEvents()
        refreshSnapshot()
    }

    func exportUtterancesJSONL() -> URL? {
        let fm = FileManager.default
        let docs = fm.urls(for: .desktopDirectory, in: .userDomainMask).first ?? fm.temporaryDirectory
        let dest = docs.appendingPathComponent("idiolect-utterances-\(Int(Date().timeIntervalSince1970)).jsonl")
        let encoder = JSONEncoder()
        var lines: [String] = []
        for u in snapshot.utterances {
            if let data = try? encoder.encode(u), let line = String(data: data, encoding: .utf8) {
                lines.append(line)
            }
        }
        let body = lines.joined(separator: "\n")
        do {
            try body.write(to: dest, atomically: true, encoding: .utf8)
            return dest
        } catch {
            return nil
        }
    }

    private static func loadJSON<T: Decodable>(key: String) -> T? {
        guard let data = UserDefaults.standard.data(forKey: key) else { return nil }
        return try? JSONDecoder().decode(T.self, from: data)
    }

    private func saveJSON<T: Encodable>(_ value: T, key: String) {
        if let data = try? JSONEncoder().encode(value) {
            UserDefaults.standard.set(data, forKey: key)
        }
    }
}
