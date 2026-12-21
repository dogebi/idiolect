import Foundation

struct MicroLLMConfig: Codable, Sendable {
    var presetId: String
    var port: Int
    var idleSleepSeconds: Int

    static let defaultConfig = MicroLLMConfig(
        presetId: "qwen3-0.6b-q4",
        port: 18421,
        idleSleepSeconds: 90
    )

    var resolvedFilename: String {
        "Qwen3-0.6B-Q4_K_M.gguf"
    }
}

struct OpenAIRefineConfig: Codable, Sendable {
    var baseURL: String
    var apiKey: String
    var model: String

    static let defaultConfig = OpenAIRefineConfig(
        baseURL: "http://127.0.0.1:18421/v1/chat/completions",
        apiKey: "",
        model: "local-micro"
    )
}

final class IdiolectCorePolishEngine: RefinementEngine, @unchecked Sendable {
    let displayName = "Idiolect Core (Rust 내장 · <1ms)"
    let isLocalOnly = true

    func refine(rawText _: String, baselineCleaned: String, profile _: AppProfile) async throws -> String {
        baselineCleaned
    }
}

final class OffRefinementEngine: RefinementEngine, @unchecked Sendable {
    let displayName = "정제 끄기 (Off)"
    let isLocalOnly = true

    func refine(rawText _: String, baselineCleaned: String, profile _: AppProfile) async throws -> String {
        baselineCleaned
    }
}

/// Automatically locates `llama-server` and launches the selected preset GGUF with `--sleep-idle-seconds 90`.
final class LlamaCppMicroEngine: RefinementEngine, @unchecked Sendable {
    let displayName = "초경량 로컬 LLM (llama.cpp Metal)"
    let isLocalOnly = true

    private let lock = NSLock()
    private var config: MicroLLMConfig
    private var serverProcess: Process?
    private var activeModelPath: String = ""

    init(config: MicroLLMConfig) {
        self.config = config
    }

    func updateConfig(_ config: MicroLLMConfig) {
        let shouldRestart = lock.withLock { () -> Bool in
            let changed = (self.config.presetId != config.presetId || self.config.port != config.port)
            self.config = config
            return changed
        }
        if shouldRestart {
            shutdownServer()
        }
    }

    func shutdownServer() {
        let proc = lock.withLock {
            let p = serverProcess
            serverProcess = nil
            activeModelPath = ""
            return p
        }
        proc?.terminate()
    }

    func refine(rawText _: String, baselineCleaned: String, profile: AppProfile) async throws -> String {
        let cfg = lock.withLock { config }
        guard let serverBinary = LightweightModelCatalog.detectedLlamaServerBinary() else {
            throw NSError(
                domain: "Idiolect.MicroLLM",
                code: -1,
                userInfo: [NSLocalizedDescriptionKey: "llama.cpp 런타임을 찾을 수 없습니다."]
            )
        }
        let modelPath = LightweightModelCatalog.modelPath(forFilename: cfg.resolvedFilename)
        guard FileManager.default.fileExists(atPath: modelPath) else {
            throw NSError(
                domain: "Idiolect.MicroLLM",
                code: -2,
                userInfo: [NSLocalizedDescriptionKey: "선택한 정제 모델이 아직 다운로드되지 않았습니다."]
            )
        }

        try await ensureServerRunning(serverBinary: serverBinary, modelPath: modelPath, cfg: cfg)

        let url = URL(string: "http://127.0.0.1:\(cfg.port)/v1/chat/completions")!
        return try await OpenAICompatibleRefinementEngine.callChatCompletions(
            url: url,
            apiKey: "",
            model: "micro-local",
            baselineCleaned: baselineCleaned,
            profile: profile
        )
    }

    private func ensureServerRunning(serverBinary: String, modelPath: String, cfg: MicroLLMConfig) async throws {
        let alreadyRunning = lock.withLock {
            if let proc = serverProcess, proc.isRunning, activeModelPath == modelPath {
                return true
            }
            return false
        }
        if alreadyRunning { return }

        shutdownServer()

        let proc = Process()
        proc.executableURL = URL(fileURLWithPath: serverBinary)
        proc.arguments = [
            "-m", modelPath,
            "--host", "127.0.0.1",
            "--port", "\(cfg.port)",
            "--ctx-size", "512",
            "--n-gpu-layers", "99",
            "--sleep-idle-seconds", "\(cfg.idleSleepSeconds)"
        ]
        proc.standardOutput = Pipe()
        proc.standardError = Pipe()
        try proc.run()

        lock.withLock {
            self.serverProcess = proc
            self.activeModelPath = modelPath
        }

        let healthURL = URL(string: "http://127.0.0.1:\(cfg.port)/health")!
        for _ in 0..<25 {
            var req = URLRequest(url: healthURL)
            req.timeoutInterval = 0.2
            if let (_, resp) = try? await URLSession.shared.data(for: req),
               let http = resp as? HTTPURLResponse,
               http.statusCode == 200 {
                return
            }
            try await Task.sleep(for: .milliseconds(100))
        }
    }
}

final class OpenAICompatibleRefinementEngine: RefinementEngine, @unchecked Sendable {
    let displayName = "외부 API (OpenAI 호환)"
    let isLocalOnly = false

    private let lock = NSLock()
    private var config: OpenAIRefineConfig

    init(config: OpenAIRefineConfig) {
        self.config = config
    }

    func updateConfig(_ config: OpenAIRefineConfig) {
        lock.withLock { self.config = config }
    }

    func refine(rawText _: String, baselineCleaned: String, profile: AppProfile) async throws -> String {
        let cfg = lock.withLock { config }
        guard let url = URL(string: cfg.baseURL) else {
            throw NSError(
                domain: "Idiolect.OpenAIRefine",
                code: -1,
                userInfo: [NSLocalizedDescriptionKey: "유효하지 않은 정제 API URL입니다."]
            )
        }
        return try await Self.callChatCompletions(
            url: url,
            apiKey: cfg.apiKey,
            model: cfg.model,
            baselineCleaned: baselineCleaned,
            profile: profile
        )
    }

    static func callChatCompletions(
        url: URL,
        apiKey: String,
        model: String,
        baselineCleaned: String,
        profile: AppProfile
    ) async throws -> String {
        let sysPrompt = """
        당신은 1인용 음성 입력 최소 정제기입니다.
        규칙:
        1) 원문 의도와 정보는 절대 바꾸거나 확장/작문하지 마세요.
        2) 남아있는 추임새, 말하다 정정한 흔적, 띄어쓰기/구두점만 최소한으로 다듬으세요.
        3) 앱 문맥(\(profile.displayName), 마침표:\(profile.appendPeriod ? "사용" : "생략"))에 맞춰 최종 문장만 출력하세요.
        """

        let payload: [String: Any] = [
            "model": model,
            "temperature": 0.0,
            "max_tokens": 180,
            "messages": [
                ["role": "system", "content": sysPrompt],
                ["role": "user", "content": baselineCleaned]
            ]
        ]

        var req = URLRequest(url: url)
        req.httpMethod = "POST"
        req.timeoutInterval = 3.0
        req.setValue("application/json", forHTTPHeaderField: "Content-Type")
        if !apiKey.isEmpty {
            req.setValue("Bearer \(apiKey)", forHTTPHeaderField: "Authorization")
        }
        req.httpBody = try JSONSerialization.data(withJSONObject: payload)

        let (data, resp) = try await URLSession.shared.data(for: req)
        if let http = resp as? HTTPURLResponse, http.statusCode >= 400 {
            throw NSError(
                domain: "Idiolect.RefineHTTP",
                code: http.statusCode,
                userInfo: [NSLocalizedDescriptionKey: "정제 서버 응답 오류 (\(http.statusCode))"]
            )
        }
        guard let obj = try JSONSerialization.jsonObject(with: data) as? [String: Any],
              let choices = obj["choices"] as? [[String: Any]],
              let msg = choices.first?["message"] as? [String: Any],
              let content = msg["content"] as? String else {
            throw NSError(
                domain: "Idiolect.RefineParse",
                code: -2,
                userInfo: [NSLocalizedDescriptionKey: "정제 응답 형식이 올바르지 않습니다."]
            )
        }
        return content.trimmingCharacters(in: .whitespacesAndNewlines)
    }
}

enum RefinementRunner {
    static func refineWithFallback(
        engine: RefinementEngine,
        rawText: String,
        baselineCleaned: String,
        profile: AppProfile,
        timeoutMs: Int,
        bridge: RustBridge
    ) async -> RefinementResult {
        let t0 = ContinuousClock.now
        let trimmedBase = baselineCleaned.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmedBase.isEmpty else {
            return RefinementResult(text: "", usedFallback: false, fallbackReason: nil, elapsedMs: 0)
        }

        if engine is IdiolectCorePolishEngine || engine is OffRefinementEngine {
            let elapsed = Int(t0.duration(to: .now).components.attoseconds / 1_000_000_000_000_000)
            return RefinementResult(text: baselineCleaned, usedFallback: false, fallbackReason: nil, elapsedMs: max(0, elapsed))
        }

        enum RaceOutcome {
            case success(String)
            case timedOut
            case failed(String)
        }

        let outcome: RaceOutcome = await withTaskGroup(of: RaceOutcome.self) { group in
            group.addTask {
                do {
                    let out = try await engine.refine(rawText: rawText, baselineCleaned: baselineCleaned, profile: profile)
                    return .success(out)
                } catch {
                    return .failed(error.localizedDescription)
                }
            }
            group.addTask {
                try? await Task.sleep(for: .milliseconds(max(50, timeoutMs)))
                return .timedOut
            }
            let first = await group.next() ?? .timedOut
            group.cancelAll()
            return first
        }

        let elapsed = Int(t0.duration(to: .now).components.attoseconds / 1_000_000_000_000_000)

        switch outcome {
        case .success(let candidate):
            if let guardRes = try? bridge.validateLlmPolish(baselineCleaned: baselineCleaned, llmCandidate: candidate) {
                if guardRes.accepted {
                    return RefinementResult(text: guardRes.finalText, usedFallback: false, fallbackReason: nil, elapsedMs: elapsed)
                } else {
                    return RefinementResult(
                        text: baselineCleaned,
                        usedFallback: true,
                        fallbackReason: "과도한 재작성 방지 가드레일 작동 (원문 의도 보존)",
                        elapsedMs: elapsed
                    )
                }
            }
            return RefinementResult(text: baselineCleaned, usedFallback: true, fallbackReason: "검증 오류로 기본 정제 사용", elapsedMs: elapsed)

        case .timedOut:
            return RefinementResult(
                text: baselineCleaned,
                usedFallback: true,
                fallbackReason: "정제 대기 시간(\(timeoutMs)ms) 초과 — 기본 결과 즉시 입력",
                elapsedMs: elapsed
            )

        case .failed(let reason):
            return RefinementResult(
                text: baselineCleaned,
                usedFallback: true,
                fallbackReason: "정제 엔진 오류(\(reason)) — 기본 결과 즉시 입력",
                elapsedMs: elapsed
            )
        }
    }
}
