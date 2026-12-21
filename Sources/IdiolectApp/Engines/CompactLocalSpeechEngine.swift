@preconcurrency import AVFoundation
import Foundation

struct CompactLocalCLIConfig: Codable, Sendable {
    var presetId: String
    var language: String
    var initialPrompt: String

    static let defaultConfig = CompactLocalCLIConfig(
        presetId: "whisper-base-q5_1",
        language: "ko",
        initialPrompt: "한국어와 English 개발 용어(React, TypeScript, PR, API, SwiftUI)를 자연스럽게 혼용합니다."
    )

    var resolvedFilename: String {
        switch presetId {
        case "whisper-small-q5_1": return "ggml-small-q5_1.bin"
        default: return "ggml-base-q5_1.bin"
        }
    }
}

struct OpenAISTTConfig: Codable, Sendable {
    var baseURL: String
    var apiKey: String
    var model: String
    var language: String

    static let defaultConfig = OpenAISTTConfig(
        baseURL: "http://127.0.0.1:8080/v1/audio/transcriptions",
        apiKey: "",
        model: "whisper-base",
        language: "ko"
    )
}

enum WavEncoder {
    static func encode16kMonoPCM(_ samples: [Float]) -> Data {
        let sampleRate: UInt32 = 16000
        let numChannels: UInt16 = 1
        let bitsPerSample: UInt16 = 16
        let dataSize = UInt32(samples.count * 2)
        let chunkSize = 36 + dataSize

        var data = Data(capacity: Int(44 + dataSize))
        data.append(contentsOf: "RIFF".utf8)
        data.appendLittleEndian(chunkSize)
        data.append(contentsOf: "WAVE".utf8)
        data.append(contentsOf: "fmt ".utf8)
        data.appendLittleEndian(UInt32(16))
        data.appendLittleEndian(UInt16(1))
        data.appendLittleEndian(numChannels)
        data.appendLittleEndian(sampleRate)
        data.appendLittleEndian(sampleRate * UInt32(numChannels) * UInt32(bitsPerSample / 8))
        data.appendLittleEndian(numChannels * (bitsPerSample / 8))
        data.appendLittleEndian(bitsPerSample)
        data.append(contentsOf: "data".utf8)
        data.appendLittleEndian(dataSize)

        for s in samples {
            let clamped = max(-1.0, min(1.0, s))
            let i16 = Int16(clamped * Float(Int16.max))
            data.appendLittleEndian(i16)
        }
        return data
    }
}

private extension Data {
    mutating func appendLittleEndian<T: FixedWidthInteger>(_ value: T) {
        var v = value.littleEndian
        Swift.withUnsafeBytes(of: &v) { append(contentsOf: $0) }
    }
}

/// Automatically locates `whisper-cli` (whisper.cpp Metal) and the selected model inside Application Support.
final class CompactLocalSpeechEngine: SpeechEngine, @unchecked Sendable {
    let displayName = "Whisper 로컬 (whisper.cpp Metal)"
    let engineId = "compact_local_cli"
    let capabilities = SpeechEngineCapabilities(
        supportsStreaming: false,
        supportsWordTimestamps: false,
        supportsContextualBias: true,
        memoryFootprintLabel: "Metal GPU (배치)"
    )

    private var config: CompactLocalCLIConfig
    private var contextualTerms: [String] = []
    private var activeProcess: Process?
    private let lock = NSLock()

    init(config: CompactLocalCLIConfig) {
        self.config = config
    }

    func updateConfig(_ config: CompactLocalCLIConfig) {
        lock.withLock { self.config = config }
    }

    func prepare(contextualTerms: [String], localeIdentifier _: String) async throws {
        let cfg = lock.withLock { self.config }
        guard LightweightModelCatalog.detectedWhisperBinary() != nil else {
            throw NSError(
                domain: "Idiolect.CompactSTT",
                code: -1,
                userInfo: [NSLocalizedDescriptionKey: "whisper.cpp 런타임이 아직 설치되지 않았습니다 (brew install whisper-cpp)."]
            )
        }
        let modelPath = LightweightModelCatalog.modelPath(forFilename: cfg.resolvedFilename)
        guard FileManager.default.fileExists(atPath: modelPath) else {
            throw NSError(
                domain: "Idiolect.CompactSTT",
                code: -2,
                userInfo: [NSLocalizedDescriptionKey: "선택한 Whisper 모델을 먼저 다운로드해 주세요."]
            )
        }
        lock.withLock { self.contextualTerms = Array(contextualTerms.prefix(24)) }
    }

    func startStreaming(onUpdate: @escaping @Sendable (SpeechTranscriptUpdate) -> Void) async throws {
        onUpdate(SpeechTranscriptUpdate(committedText: "", volatileText: "음성 수집 중 · 키를 떼면 whisper.cpp로 변환"))
    }

    func appendAudioBuffer(_: AVAudioPCMBuffer) {}

    func finishRecognition(compactedPCM16k: [Float]) async throws -> String {
        guard !compactedPCM16k.isEmpty else { return "" }
        let (cfg, terms) = lock.withLock { (config, contextualTerms) }
        guard let exePath = LightweightModelCatalog.detectedWhisperBinary() else {
            return ""
        }
        let modelPath = LightweightModelCatalog.modelPath(forFilename: cfg.resolvedFilename)

        let tempWav = FileManager.default.temporaryDirectory
            .appendingPathComponent("idiolect-\(UUID().uuidString).wav")
        defer { try? FileManager.default.removeItem(at: tempWav) }

        try WavEncoder.encode16kMonoPCM(compactedPCM16k).write(to: tempWav)

        let prompt = ([cfg.initialPrompt] + terms).joined(separator: ", ")

        return try await withCheckedThrowingContinuation { cont in
            DispatchQueue.global(qos: .userInitiated).async {
                let proc = Process()
                proc.executableURL = URL(fileURLWithPath: exePath)
                proc.arguments = [
                    "-m", modelPath,
                    "-f", tempWav.path,
                    "-l", cfg.language,
                    "--no-timestamps",
                    "--prompt", prompt
                ]

                let stdout = Pipe()
                let stderr = Pipe()
                proc.standardOutput = stdout
                proc.standardError = stderr

                self.lock.withLock { self.activeProcess = proc }
                do {
                    try proc.run()
                    proc.waitUntilExit()
                    self.lock.withLock { self.activeProcess = nil }
                    let outData = stdout.fileHandleForReading.readDataToEndOfFile()
                    let text = String(data: outData, encoding: .utf8)?
                        .trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
                    if proc.terminationStatus == 0 {
                        cont.resume(returning: text)
                    } else {
                        let errStr = String(data: stderr.fileHandleForReading.readDataToEndOfFile(), encoding: .utf8) ?? ""
                        cont.resume(throwing: NSError(
                            domain: "Idiolect.CompactSTT",
                            code: Int(proc.terminationStatus),
                            userInfo: [NSLocalizedDescriptionKey: "Whisper 변환 실패: \(errStr)"]
                        ))
                    }
                } catch {
                    self.lock.withLock { self.activeProcess = nil }
                    cont.resume(throwing: error)
                }
            }
        }
    }

    func cancel() {
        let proc = lock.withLock {
            let p = activeProcess
            activeProcess = nil
            return p
        }
        proc?.terminate()
    }
}

/// Swappable OpenAI-compatible `/v1/audio/transcriptions` adapter.
final class OpenAICompatibleSpeechEngine: SpeechEngine, @unchecked Sendable {
    let displayName = "외부 API (OpenAI 호환)"
    let engineId = "openai_compatible_stt"
    let capabilities = SpeechEngineCapabilities(
        supportsStreaming: false,
        supportsWordTimestamps: false,
        supportsContextualBias: true,
        memoryFootprintLabel: "외부/서버"
    )

    private var config: OpenAISTTConfig
    private var contextualTerms: [String] = []
    private let lock = NSLock()

    init(config: OpenAISTTConfig) {
        self.config = config
    }

    func updateConfig(_ config: OpenAISTTConfig) {
        lock.withLock { self.config = config }
    }

    func prepare(contextualTerms: [String], localeIdentifier _: String) async throws {
        let cfg = lock.withLock { config }
        guard URL(string: cfg.baseURL) != nil else {
            throw NSError(
                domain: "Idiolect.OpenAISTT",
                code: -1,
                userInfo: [NSLocalizedDescriptionKey: "유효하지 않은 STT 엔드포인트 URL입니다."]
            )
        }
        lock.withLock { self.contextualTerms = Array(contextualTerms.prefix(24)) }
    }

    func startStreaming(onUpdate: @escaping @Sendable (SpeechTranscriptUpdate) -> Void) async throws {
        onUpdate(SpeechTranscriptUpdate(committedText: "", volatileText: "음성 수집 중 · 키를 떼면 전송"))
    }

    func appendAudioBuffer(_: AVAudioPCMBuffer) {}

    func finishRecognition(compactedPCM16k: [Float]) async throws -> String {
        guard !compactedPCM16k.isEmpty else { return "" }
        let (cfg, terms) = lock.withLock { (config, contextualTerms) }
        guard let url = URL(string: cfg.baseURL) else { return "" }

        let wav = WavEncoder.encode16kMonoPCM(compactedPCM16k)
        let boundary = "IdiolectBoundary-\(UUID().uuidString)"
        var body = Data()

        func appendField(_ name: String, _ value: String) {
            body.append(contentsOf: "--\(boundary)\r\n".utf8)
            body.append(contentsOf: "Content-Disposition: form-data; name=\"\(name)\"\r\n\r\n".utf8)
            body.append(contentsOf: "\(value)\r\n".utf8)
        }

        appendField("model", cfg.model)
        appendField("language", cfg.language)
        if !terms.isEmpty {
            appendField("prompt", terms.joined(separator: ", "))
        }
        body.append(contentsOf: "--\(boundary)\r\n".utf8)
        body.append(contentsOf: "Content-Disposition: form-data; name=\"file\"; filename=\"audio.wav\"\r\n".utf8)
        body.append(contentsOf: "Content-Type: audio/wav\r\n\r\n".utf8)
        body.append(wav)
        body.append(contentsOf: "\r\n--\(boundary)--\r\n".utf8)

        var req = URLRequest(url: url)
        req.httpMethod = "POST"
        req.timeoutInterval = 12
        req.setValue("multipart/form-data; boundary=\(boundary)", forHTTPHeaderField: "Content-Type")
        if !cfg.apiKey.isEmpty {
            req.setValue("Bearer \(cfg.apiKey)", forHTTPHeaderField: "Authorization")
        }
        req.httpBody = body

        let (data, _) = try await URLSession.shared.data(for: req)
        if let json = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
           let text = json["text"] as? String {
            return text.trimmingCharacters(in: .whitespacesAndNewlines)
        }
        return ""
    }

    func cancel() {}
}
