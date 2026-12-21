import CIdiolectCore
import Foundation

private struct Envelope<T: Decodable>: Decodable {
    let ok: Bool
    let data: T?
    let error: String?
}

enum RustBridgeError: Error, LocalizedError {
    case initFailed
    case coreError(String)
    case decodeError(String)

    var errorDescription: String? {
        switch self {
        case .initFailed: return "Idiolect 코어 초기화에 실패했습니다."
        case .coreError(let msg): return msg
        case .decodeError(let msg): return msg
        }
    }
}

final class RustBridge: @unchecked Sendable {
    private let handle: OpaquePointer
    private let lock = NSLock()

    static func defaultDatabasePath() -> String {
        let fm = FileManager.default
        let appSupport = fm.urls(for: .applicationSupportDirectory, in: .userDomainMask).first
            ?? fm.homeDirectoryForCurrentUser.appendingPathComponent("Library/Application Support")
        let dir = appSupport.appendingPathComponent("Idiolect", isDirectory: true)
        try? fm.createDirectory(at: dir, withIntermediateDirectories: true)
        return dir.appendingPathComponent("idiolect.sqlite3").path
    }

    init(dbPath: String = RustBridge.defaultDatabasePath()) throws {
        guard let h = dbPath.withCString({ idiolect_create($0) }) else {
            throw RustBridgeError.initFailed
        }
        self.handle = h
    }

    deinit {
        idiolect_destroy(handle)
    }

    func invoke<T: Decodable>(_ payload: [String: Any], as type: T.Type) throws -> T {
        let reqData = try JSONSerialization.data(withJSONObject: payload, options: [])
        guard let reqStr = String(data: reqData, encoding: .utf8) else {
            throw RustBridgeError.decodeError("요청 JSON 직렬화 실패")
        }

        let responseStr: String = lock.withLock {
            let ptr = reqStr.withCString { cstr in
                idiolect_invoke_json(handle, cstr)
            }
            guard let ptr else {
                return "{\"ok\":false,\"error\":\"null response\"}"
            }
            defer { idiolect_free_str(ptr) }
            return String(cString: ptr)
        }

        guard let respData = responseStr.data(using: .utf8) else {
            throw RustBridgeError.decodeError("응답 UTF-8 디코딩 실패")
        }

        let env = try JSONDecoder().decode(Envelope<T>.self, from: respData)
        if env.ok, let data = env.data {
            return data
        }
        throw RustBridgeError.coreError(env.error ?? "알 수 없는 코어 오류")
    }

    func invokeRaw(_ payload: [String: Any]) throws {
        struct EmptyData: Decodable {}
        // Use simple JSON parse to check ok without failing on arbitrary object keys
        let reqData = try JSONSerialization.data(withJSONObject: payload, options: [])
        guard let reqStr = String(data: reqData, encoding: .utf8) else {
            throw RustBridgeError.decodeError("요청 JSON 직렬화 실패")
        }
        let responseStr: String = lock.withLock {
            let ptr = reqStr.withCString { cstr in
                idiolect_invoke_json(handle, cstr)
            }
            guard let ptr else { return "{\"ok\":false,\"error\":\"null response\"}" }
            defer { idiolect_free_str(ptr) }
            return String(cString: ptr)
        }
        guard let respData = responseStr.data(using: .utf8),
              let obj = try JSONSerialization.jsonObject(with: respData) as? [String: Any] else {
            throw RustBridgeError.decodeError("응답 JSON 파싱 실패")
        }
        if (obj["ok"] as? Bool) != true {
            throw RustBridgeError.coreError((obj["error"] as? String) ?? "명령 실행 실패")
        }
        _ = EmptyData.self
    }

    func polish(
        rawText: String,
        bundleId: String?,
        appName: String?,
        categoryOverride: AppCategory? = nil,
        polishEnabled: Bool = true,
        recordUtterance: Bool = false,
        engineUsed: String = "apple_on_device"
    ) throws -> PolishResponseData {
        var req: [String: Any] = [
            "cmd": "polish",
            "raw_text": rawText,
            "polish_enabled": polishEnabled,
            "record_utterance": recordUtterance,
            "engine_used": engineUsed
        ]
        if let bundleId { req["bundle_id"] = bundleId }
        if let appName { req["app_name"] = appName }
        if let categoryOverride { req["category_override"] = categoryOverride.rawValue }
        return try invoke(req, as: PolishResponseData.self)
    }

    func classifyApp(bundleId: String?, appName: String?) throws -> AppProfile {
        struct Resp: Decodable {
            let category: AppCategory
            let profile: AppProfile
        }
        var req: [String: Any] = ["cmd": "classify_app"]
        if let bundleId { req["bundle_id"] = bundleId }
        if let appName { req["app_name"] = appName }
        return try invoke(req, as: Resp.self).profile
    }

    func validateLlmPolish(baselineCleaned: String, llmCandidate: String) throws -> ValidateLlmData {
        return try invoke([
            "cmd": "validate_llm_polish",
            "baseline_cleaned": baselineCleaned,
            "llm_candidate": llmCandidate
        ], as: ValidateLlmData.self)
    }

    func analyzeCorrection(
        injectedText: String,
        editedText: String,
        bundleId: String?,
        appName: String?,
        categoryOverride: AppCategory? = nil
    ) throws -> LearningEvent {
        struct Resp: Decodable { let event: LearningEvent }
        var req: [String: Any] = [
            "cmd": "analyze_correction",
            "injected_text": injectedText,
            "edited_text": editedText
        ]
        if let bundleId { req["bundle_id"] = bundleId }
        if let appName { req["app_name"] = appName }
        if let categoryOverride { req["category_override"] = categoryOverride.rawValue }
        return try invoke(req, as: Resp.self).event
    }

    func resolveLearningEvent(eventId: Int64, action: String) throws {
        try invokeRaw([
            "cmd": "resolve_learning_event",
            "event_id": eventId,
            "action": action
        ])
    }

    func addLexicon(
        spokenForms: [String],
        englishForm: String,
        hangulForm: String,
        preference: ScriptPreference,
        appScope: String? = nil
    ) throws {
        var req: [String: Any] = [
            "cmd": "add_lexicon",
            "spoken_forms": spokenForms,
            "english_form": englishForm,
            "hangul_form": hangulForm,
            "preference": preference.rawValue
        ]
        if let appScope, !appScope.isEmpty { req["app_scope"] = appScope }
        try invokeRaw(req)
    }

    func promoteLexiconToGlobal(id: Int64) throws {
        try invokeRaw([
            "cmd": "promote_lexicon_to_global",
            "id": id
        ])
    }

    func updateLexiconPreference(id: Int64, preference: ScriptPreference) throws {
        try invokeRaw([
            "cmd": "update_lexicon_preference",
            "id": id,
            "preference": preference.rawValue
        ])
    }

    func deleteLexicon(id: Int64) throws {
        try invokeRaw(["cmd": "delete_lexicon", "id": id])
    }

    func addCustomFiller(_ phrase: String) throws {
        try invokeRaw(["cmd": "add_custom_filler", "phrase": phrase])
    }

    func removeCustomFiller(_ phrase: String) throws {
        try invokeRaw(["cmd": "remove_custom_filler", "phrase": phrase])
    }

    func upsertProfile(_ profile: AppProfile) throws {
        let data = try JSONEncoder().encode(profile)
        guard let obj = try JSONSerialization.jsonObject(with: data) as? [String: Any] else {
            throw RustBridgeError.decodeError("Profile encoding failed")
        }
        try invokeRaw([
            "cmd": "upsert_profile",
            "profile": obj
        ])
    }

    func upsertAppOverride(_ override: AppStyleOverride) throws {
        let data = try JSONEncoder().encode(override)
        guard let obj = try JSONSerialization.jsonObject(with: data) as? [String: Any] else {
            throw RustBridgeError.decodeError("App override encoding failed")
        }
        try invokeRaw([
            "cmd": "upsert_app_override",
            "override": obj
        ])
    }

    func deleteAppOverride(bundleId: String) throws {
        try invokeRaw([
            "cmd": "delete_app_override",
            "bundle_id": bundleId
        ])
    }

    func setHistoryOptIn(_ enabled: Bool) throws {
        try invokeRaw(["cmd": "set_history_opt_in", "enabled": enabled])
    }

    func clearUtterances() throws {
        try invokeRaw(["cmd": "clear_utterances"])
    }

    func clearLearningEvents() throws {
        try invokeRaw(["cmd": "clear_learning_events"])
    }

    func contextualStrings(bundleId: String?, appName: String?) throws -> [String] {
        struct Resp: Decodable { let terms: [String] }
        var req: [String: Any] = ["cmd": "get_contextual_strings"]
        if let bundleId { req["bundle_id"] = bundleId }
        if let appName { req["app_name"] = appName }
        return try invoke(req, as: Resp.self).terms
    }

    func selectRelevantVocab(
        draftText: String,
        candidates: [String],
        maxResults: Int = 5,
        minSimilarity: Double = 0.58
    ) throws -> [String] {
        struct Resp: Decodable { let terms: [String] }
        let req: [String: Any] = [
            "cmd": "select_relevant_vocab",
            "draft_text": draftText,
            "candidates": candidates,
            "max_results": maxResults,
            "min_similarity": minSimilarity
        ]
        return try invoke(req, as: Resp.self).terms
    }

    func snapshot() throws -> CoreSnapshot {
        return try invoke(["cmd": "get_snapshot"], as: CoreSnapshot.self)
    }

    func analyzeAndCompactPCM(
        samples: [Float],
        sampleRate: Int32 = 16000,
        updateCadence: Bool = true
    ) throws -> ([Float], PcmSummaryData) {
        if samples.isEmpty {
            return ([], PcmSummaryData(
                inputSamples: 0,
                outputSamples: 0,
                durationMs: 0,
                speechMs: 0,
                pauseSegments: [],
                compactedSilences: 0,
                cadence: .initial
            ))
        }

        var outBuffer = [Float](repeating: 0, count: samples.count)
        var metaPtr: UnsafeMutablePointer<CChar>?

        let written: Int = lock.withLock {
            samples.withUnsafeBufferPointer { srcBuf in
                outBuffer.withUnsafeMutableBufferPointer { dstBuf in
                    idiolect_analyze_pcm(
                        handle,
                        srcBuf.baseAddress,
                        samples.count,
                        sampleRate,
                        updateCadence ? 1 : 0,
                        dstBuf.baseAddress,
                        &metaPtr
                    )
                }
            }
        }

        guard let ptr = metaPtr else {
            throw RustBridgeError.coreError("PCM 분석 메타데이터가 비어 있습니다.")
        }
        defer { idiolect_free_str(ptr) }

        let metaStr = String(cString: ptr)
        guard let metaData = metaStr.data(using: .utf8) else {
            throw RustBridgeError.decodeError("PCM 메타데이터 UTF-8 오류")
        }
        let env = try JSONDecoder().decode(Envelope<PcmSummaryData>.self, from: metaData)
        guard env.ok, let summary = env.data else {
            throw RustBridgeError.coreError(env.error ?? "PCM 분석 실패")
        }

        let compacted = Array(outBuffer.prefix(written))
        return (compacted, summary)
    }
}

final class RustAecHandle: @unchecked Sendable {
    private let handle: OpaquePointer
    private let lock = NSLock()

    init?() {
        guard let ptr = idiolect_aec_create() else {
            return nil
        }
        self.handle = ptr
    }

    deinit {
        idiolect_aec_free(handle)
    }

    func reset() {
        lock.withLock {
            idiolect_aec_reset(handle)
        }
    }

    func process(mic: [Float], ref: [Float]) -> [Float] {
        guard !mic.isEmpty else { return [] }
        let cap = mic.count + 128
        var out = [Float](repeating: 0, count: cap)
        let written: Int = lock.withLock {
            mic.withUnsafeBufferPointer { micBuf in
                out.withUnsafeMutableBufferPointer { dstBuf in
                    if ref.isEmpty {
                        return idiolect_aec_process(
                            handle,
                            micBuf.baseAddress,
                            nil,
                            mic.count,
                            dstBuf.baseAddress,
                            cap
                        )
                    } else {
                        var paddedRef = ref
                        if paddedRef.count < mic.count {
                            paddedRef.append(contentsOf: repeatElement(0.0, count: mic.count - paddedRef.count))
                        }
                        return paddedRef.withUnsafeBufferPointer { refBuf in
                            idiolect_aec_process(
                                handle,
                                micBuf.baseAddress,
                                refBuf.baseAddress,
                                mic.count,
                                dstBuf.baseAddress,
                                cap
                            )
                        }
                    }
                }
            }
        }
        return Array(out.prefix(written))
    }
}

final class RustDenoiseHandle: @unchecked Sendable {
    private let handle: OpaquePointer
    private let lock = NSLock()

    init?() {
        guard let ptr = idiolect_denoise_create() else {
            return nil
        }
        self.handle = ptr
    }

    deinit {
        idiolect_denoise_free(handle)
    }

    func reset() {
        lock.withLock {
            idiolect_denoise_reset(handle)
        }
    }

    func process(_ input: [Float]) -> [Float] {
        guard !input.isEmpty else { return [] }
        let cap = input.count + 256
        var out = [Float](repeating: 0, count: cap)
        let written: Int = lock.withLock {
            input.withUnsafeBufferPointer { srcBuf in
                out.withUnsafeMutableBufferPointer { dstBuf in
                    idiolect_denoise_process(
                        handle,
                        srcBuf.baseAddress,
                        input.count,
                        dstBuf.baseAddress,
                        cap
                    )
                }
            }
        }
        return Array(out.prefix(written))
    }
}

/// Native Rust Personalization Harness (`Two-Tower v0.3` + `AcousticRAG K=3` + `OnlineFM` + Pull/Push + Post-Rescue).
final class RustPersonalHarnessHandle: @unchecked Sendable {
    private let handle: OpaquePointer
    private let lock = NSLock()

    init?(twoTowerNPZPath: String? = nil) {
        let ptr: OpaquePointer?
        if let path = twoTowerNPZPath, !path.isEmpty {
            ptr = path.withCString { idiolect_harness_create($0) }
        } else {
            ptr = idiolect_harness_create(nil)
        }
        guard let h = ptr else { return nil }
        self.handle = h
    }

    deinit {
        idiolect_harness_free(handle)
    }

    func retrieve(
        audioFeatures: [Float],
        frames: Int,
        dim: Int,
        vocabPool: [String],
        app: String,
        lang: String = "Korean",
        topK: Int = 4
    ) -> (vocabHints: [String], audioMatched: [String]) {
        guard frames > 0, dim > 0, audioFeatures.count >= frames * dim else {
            return ([], [])
        }
        let payload: [String: Any] = [
            "vocab_pool": vocabPool,
            "app": app,
            "lang": lang,
            "top_k": topK,
        ]
        guard let data = try? JSONSerialization.data(withJSONObject: payload),
              let reqStr = String(data: data, encoding: .utf8)
        else { return ([], []) }

        let raw: String = lock.withLock {
            audioFeatures.withUnsafeBufferPointer { afBuf in
                reqStr.withCString { cReq in
                    guard let cOut = idiolect_harness_retrieve(handle, afBuf.baseAddress, frames, dim, cReq) else {
                        return ""
                    }
                    defer { idiolect_free_str(cOut) }
                    return String(cString: cOut)
                }
            }
        }
        guard let rData = raw.data(using: .utf8),
              let obj = try? JSONSerialization.jsonObject(with: rData) as? [String: Any]
        else { return ([], []) }
        let hints = obj["vocab_hints"] as? [String] ?? []
        let matched = obj["audio_matched_terms"] as? [String] ?? []
        return (hints, matched)
    }

    func learn(
        audioFeatures: [Float],
        frames: Int,
        dim: Int,
        text: String,
        terms: [String],
        isCorrection: Bool,
        misheardTerm: String = "",
        app: String = "",
        lang: String = "Korean"
    ) {
        guard frames > 0, dim > 0, audioFeatures.count >= frames * dim else { return }
        let payload: [String: Any] = [
            "text": text,
            "terms": terms,
            "is_correction": isCorrection,
            "misheard_term": misheardTerm,
            "app": app,
            "lang": lang,
        ]
        guard let data = try? JSONSerialization.data(withJSONObject: payload),
              let reqStr = String(data: data, encoding: .utf8)
        else { return }

        lock.withLock {
            audioFeatures.withUnsafeBufferPointer { afBuf in
                reqStr.withCString { cReq in
                    if let cOut = idiolect_harness_learn(handle, afBuf.baseAddress, frames, dim, cReq) {
                        idiolect_free_str(cOut)
                    }
                }
            }
        }
    }

    static func postRescue(text: String, audioMatchedHits: [String]) -> (text: String, rescued: Int) {
        guard !text.isEmpty, !audioMatchedHits.isEmpty,
              let hData = try? JSONSerialization.data(withJSONObject: audioMatchedHits),
              let hStr = String(data: hData, encoding: .utf8)
        else { return (text, 0) }

        let raw: String = text.withCString { cText in
            hStr.withCString { cHits in
                guard let cOut = idiolect_harness_post_rescue(cText, cHits) else { return "" }
                defer { idiolect_free_str(cOut) }
                return String(cString: cOut)
            }
        }
        guard let rData = raw.data(using: .utf8),
              let obj = try? JSONSerialization.jsonObject(with: rData) as? [String: Any],
              let outText = obj["text"] as? String
        else { return (text, 0) }
        return (outText, obj["rescued"] as? Int ?? 0)
    }

    @discardableResult
    func save(to path: String) -> Bool {
        lock.withLock {
            path.withCString { idiolect_harness_save(handle, $0) != 0 }
        }
    }

    @discardableResult
    func load(from path: String) -> Bool {
        lock.withLock {
            path.withCString { idiolect_harness_load(handle, $0) != 0 }
        }
    }

    func clear() {
        lock.withLock {
            idiolect_harness_clear(handle)
        }
    }

    func stats() -> (acousticVectors: Int, personalPrototypes: Int, uniqueTerms: Int, fmUpdates: Int) {
        let raw: String = lock.withLock {
            guard let cOut = idiolect_harness_stats(handle) else { return "" }
            defer { idiolect_free_str(cOut) }
            return String(cString: cOut)
        }
        guard let rData = raw.data(using: .utf8),
              let obj = try? JSONSerialization.jsonObject(with: rData) as? [String: Any]
        else { return (0, 0, 0, 0) }
        return (
            obj["acoustic_vectors"] as? Int ?? 0,
            obj["personal_prototypes"] as? Int ?? 0,
            obj["unique_terms"] as? Int ?? 0,
            obj["fm_updates"] as? Int ?? 0
        )
    }

    func ragMapJSON() -> Data? {
        let raw: String = lock.withLock {
            guard let cOut = idiolect_harness_rag_map(handle) else { return "" }
            defer { idiolect_free_str(cOut) }
            return String(cString: cOut)
        }
        return raw.data(using: .utf8)
    }

    @discardableResult
    func dreamConsolidate(decay: Float = 0.95, minWeight: Float = 0.25) -> (pruned: Int, remaining: Int) {
        let raw: String = lock.withLock {
            guard let cOut = idiolect_harness_dream_consolidate(handle, decay, minWeight) else { return "" }
            defer { idiolect_free_str(cOut) }
            return String(cString: cOut)
        }
        guard let data = raw.data(using: .utf8),
              let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any]
        else { return (0, 0) }
        return (obj["pruned"] as? Int ?? 0, obj["remaining"] as? Int ?? 0)
    }
}
