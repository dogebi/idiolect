import Foundation

struct LightweightModelPreset: Identifiable, Sendable {
    enum Role: String, Sendable {
        case stt = "음성 인식"
        case llm = "문장 정제"
    }

    let id: String
    let name: String
    let role: Role
    let runtimeLabel: String
    let sizeLabel: String
    let summary: String
    let filename: String
    let downloadURL: URL
}

@MainActor
@Observable
final class LightweightModelCatalog {
    static let modelsDirectory: URL = {
        let fm = FileManager.default
        let appSupport = fm.urls(for: .applicationSupportDirectory, in: .userDomainMask).first
            ?? fm.homeDirectoryForCurrentUser.appendingPathComponent("Library/Application Support")
        let dir = appSupport.appendingPathComponent("Idiolect/Models", isDirectory: true)
        try? fm.createDirectory(at: dir, withIntermediateDirectories: true)
        return dir
    }()

    let presets: [LightweightModelPreset] = [
        LightweightModelPreset(
            id: "whisper-base-q5_1",
            name: "Whisper Base (Q5_1)",
            role: .stt,
            runtimeLabel: "whisper.cpp Metal",
            sizeLabel: "57 MB",
            summary: "가벼운 크기로 한영 혼용과 기술 용어를 안정적으로 인식합니다.",
            filename: "ggml-base-q5_1.bin",
            downloadURL: URL(string: "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-base-q5_1.bin")!
        ),
        LightweightModelPreset(
            id: "whisper-small-q5_1",
            name: "Whisper Small (Q5_1)",
            role: .stt,
            runtimeLabel: "whisper.cpp Metal",
            sizeLabel: "181 MB",
            summary: "긴 문장과 한영 코드스위칭 정확도를 높인 경량 추천 모델입니다.",
            filename: "ggml-small-q5_1.bin",
            downloadURL: URL(string: "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-small-q5_1.bin")!
        ),
        LightweightModelPreset(
            id: "qwen3-0.6b-q4",
            name: "Qwen3 0.6B (Q4_K_M)",
            role: .llm,
            runtimeLabel: "llama.cpp Metal · 유휴 슬립",
            sizeLabel: "397 MB",
            summary: "한영 문맥 다듬기에 안정적인 0.6B 온디바이스 정제 모델입니다.",
            filename: "Qwen3-0.6B-Q4_K_M.gguf",
            downloadURL: URL(string: "https://huggingface.co/unsloth/Qwen3-0.6B-GGUF/resolve/main/Qwen3-0.6B-Q4_K_M.gguf")!
        )
    ]

    var downloadProgress: [String: Double] = [:]
    var downloadErrors: [String: String] = [:]
    private var activeTasks: [String: Task<Void, Never>] = [:]

    nonisolated static func detectedWhisperBinary() -> String? {
        let candidates = [
            Bundle.main.bundleURL.appendingPathComponent("Contents/MacOS/whisper-cli").path,
            "/opt/homebrew/bin/whisper-cli",
            "/usr/local/bin/whisper-cli"
        ]
        return candidates.first { FileManager.default.isExecutableFile(atPath: $0) }
    }

    nonisolated static func detectedLlamaServerBinary() -> String? {
        let candidates = [
            Bundle.main.bundleURL.appendingPathComponent("Contents/MacOS/llama-server").path,
            "/opt/homebrew/opt/llama.cpp/bin/llama-server",
            "/opt/homebrew/bin/llama-server",
            "/usr/local/bin/llama-server"
        ]
        return candidates.first { FileManager.default.isExecutableFile(atPath: $0) }
    }

    nonisolated static func modelPath(forFilename filename: String) -> String {
        let fm = FileManager.default
        let appSupport = fm.urls(for: .applicationSupportDirectory, in: .userDomainMask).first
            ?? fm.homeDirectoryForCurrentUser.appendingPathComponent("Library/Application Support")
        return appSupport.appendingPathComponent("Idiolect/Models/\(filename)").path
    }

    func localPath(for preset: LightweightModelPreset) -> String {
        Self.modelsDirectory.appendingPathComponent(preset.filename).path
    }

    func preset(id: String) -> LightweightModelPreset? {
        presets.first { $0.id == id }
    }

    func isInstalled(_ preset: LightweightModelPreset) -> Bool {
        let path = localPath(for: preset)
        guard let attrs = try? FileManager.default.attributesOfItem(atPath: path),
              let size = attrs[.size] as? Int64 else {
            return false
        }
        return size > 1_000_000
    }

    func download(_ preset: LightweightModelPreset, onCompleted: (@MainActor (String) -> Void)? = nil) {
        if activeTasks[preset.id] != nil { return }

        downloadErrors[preset.id] = nil
        downloadProgress[preset.id] = 0.04

        let dest = Self.modelsDirectory.appendingPathComponent(preset.filename)
        activeTasks[preset.id] = Task {
            do {
                let (bytes, response) = try await URLSession.shared.bytes(from: preset.downloadURL)
                let expected = max(response.expectedContentLength, 1)
                let tmp = dest.appendingPathExtension("part")
                FileManager.default.createFile(atPath: tmp.path, contents: nil)
                let fh = try FileHandle(forWritingTo: tmp)
                var received: Int64 = 0
                var chunk = Data()
                chunk.reserveCapacity(65536)

                for try await byte in bytes {
                    chunk.append(byte)
                    if chunk.count >= 65536 {
                        try fh.write(contentsOf: chunk)
                        received += Int64(chunk.count)
                        chunk.removeAll(keepingCapacity: true)
                        self.downloadProgress[preset.id] = min(0.99, Double(received) / Double(expected))
                    }
                }
                if !chunk.isEmpty {
                    try fh.write(contentsOf: chunk)
                }
                try fh.close()

                if FileManager.default.fileExists(atPath: dest.path) {
                    try FileManager.default.removeItem(at: dest)
                }
                try FileManager.default.moveItem(at: tmp, to: dest)

                self.downloadProgress[preset.id] = nil
                self.activeTasks[preset.id] = nil
                onCompleted?(dest.path)
            } catch {
                self.downloadProgress[preset.id] = nil
                self.activeTasks[preset.id] = nil
                self.downloadErrors[preset.id] = "다운로드 실패: \(error.localizedDescription)"
            }
        }
    }

    func delete(_ preset: LightweightModelPreset) {
        try? FileManager.default.removeItem(atPath: localPath(for: preset))
    }
}
