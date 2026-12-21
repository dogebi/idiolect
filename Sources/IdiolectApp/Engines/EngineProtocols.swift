@preconcurrency import AVFoundation
import Foundation

struct SpeechEngineCapabilities: Sendable {
    let supportsStreaming: Bool
    let supportsWordTimestamps: Bool
    let supportsContextualBias: Bool
    let memoryFootprintLabel: String
}

struct SpeechTranscriptUpdate: Sendable {
    let committedText: String
    let volatileText: String

    var combinedText: String {
        let c = committedText.trimmingCharacters(in: .whitespacesAndNewlines)
        let v = volatileText.trimmingCharacters(in: .whitespacesAndNewlines)
        if c.isEmpty { return v }
        if v.isEmpty { return c }
        return "\(c) \(v)"
    }
}

protocol SpeechEngine: AnyObject, Sendable {
    var displayName: String { get }
    var engineId: String { get }
    var capabilities: SpeechEngineCapabilities { get }

    func prepare(contextualTerms: [String], localeIdentifier: String) async throws
    func startStreaming(onUpdate: @escaping @Sendable (SpeechTranscriptUpdate) -> Void) async throws
    func appendAudioBuffer(_ buffer: AVAudioPCMBuffer)
    func finishRecognition(compactedPCM16k: [Float]) async throws -> String
    func cancel()
}

struct RefinementResult: Sendable {
    let text: String
    let usedFallback: Bool
    let fallbackReason: String?
    let elapsedMs: Int
}

protocol RefinementEngine: AnyObject, Sendable {
    var displayName: String { get }
    var isLocalOnly: Bool { get }
    func refine(rawText: String, baselineCleaned: String, profile: AppProfile) async throws -> String
}
