@preconcurrency import AVFoundation
import Foundation
import OSLog
@preconcurrency import Speech

private let speechLogger = Logger(subsystem: "com.leejongmin.idiolect", category: "speech")

final class AppleSpeechEngine: SpeechEngine, @unchecked Sendable {
    let displayName = "Apple SpeechAnalyzer (내장 ANE · 0MB)"
    let engineId = "apple_on_device"
    let capabilities = SpeechEngineCapabilities(
        supportsStreaming: true,
        supportsWordTimestamps: true,
        supportsContextualBias: true,
        memoryFootprintLabel: "0MB (ANE)"
    )

    private let lock = NSLock()
    private var contextualTerms: [String] = []
    private var localeIdentifier: String = "ko-KR"
    private var isActive = false
    private var committedSegments: [String] = []
    private var currentVolatile: String = ""
    private var updateCallback: (@Sendable (SpeechTranscriptUpdate) -> Void)?

    // Modern macOS 26+ SpeechAnalyzer / SpeechTranscriber path
    private var useModernAnalyzer = false
    private var analyzerBox: AnyObject?
    private var analyzerFormat: AVAudioFormat?
    private var analyzerConverter: AVAudioConverter?
    private var analyzerInputContinuation: AsyncStream<AnalyzerInputBox>.Continuation?
    private var analyzerResultsTask: Task<Void, Never>?
    private var analyzerFinalizeTask: Task<Void, Never>?

    // Legacy SFSpeechRecognizer fallback path
    private var recognizer: SFSpeechRecognizer?
    private var request: SFSpeechAudioBufferRecognitionRequest?
    private var task: SFSpeechRecognitionTask?
    private var finalContinuation: CheckedContinuation<String, Never>?
    private var pendingFinalResult: String?
    private var segmentGeneration: Int = 0

    func hasSpeechPermission() -> Bool {
        SFSpeechRecognizer.authorizationStatus() == .authorized
    }

    func requestSpeechPermission() async -> Bool {
        await withCheckedContinuation { cont in
            SFSpeechRecognizer.requestAuthorization { status in
                cont.resume(returning: status == .authorized)
            }
        }
    }

    func prepare(contextualTerms: [String], localeIdentifier: String) async throws {
        let terms = Array(contextualTerms.prefix(80))
        lock.withLock {
            self.contextualTerms = terms
            self.localeIdentifier = localeIdentifier
        }

        #if compiler(>=6.2)
        if #available(macOS 26.0, *), SpeechTranscriber.isAvailable {
            let requested = Locale(identifier: localeIdentifier)
            if let supported = await SpeechTranscriber.supportedLocale(equivalentTo: requested) {
                let installed = await SpeechTranscriber.installedLocales
                if installed.contains(where: { $0.identifier == supported.identifier }) {
                    do {
                        try await prepareModernAnalyzer(locale: supported, terms: terms)
                        return
                    } catch {
                        // Fall through cleanly to SFSpeechRecognizer
                    }
                }
            }
        }
        #endif

        lock.withLock {
            self.useModernAnalyzer = false
            self.analyzerBox = nil
            self.analyzerFormat = nil
            self.analyzerConverter = nil
        }

        let locale = Locale(identifier: localeIdentifier)
        guard let rec = SFSpeechRecognizer(locale: locale), rec.isAvailable else {
            throw NSError(
                domain: "Idiolect.Speech",
                code: -1,
                userInfo: [NSLocalizedDescriptionKey: "macOS 온디바이스 음성 인식을 사용할 수 없습니다."]
            )
        }
        lock.withLock {
            self.recognizer = rec
        }
    }

    #if compiler(>=6.2)
    @available(macOS 26.0, *)
    private func prepareModernAnalyzer(locale: Locale, terms: [String]) async throws {
        _ = try? await AssetInventory.reserve(locale: locale)
        let transcriber = SpeechTranscriber(
            locale: locale,
            transcriptionOptions: [],
            reportingOptions: [.volatileResults, .fastResults],
            attributeOptions: []
        )
        let analyzer = SpeechAnalyzer(modules: [transcriber], options: nil)
        let context = AnalysisContext()
        if !terms.isEmpty {
            context.contextualStrings[.general] = terms
        }
        try await analyzer.setContext(context)

        let bestFormat = await SpeechAnalyzer.bestAvailableAudioFormat(compatibleWith: [transcriber])
        try await analyzer.prepareToAnalyze(in: bestFormat)

        let holder = ModernAnalyzerHolder(analyzer: analyzer, transcriber: transcriber)
        lock.withLock {
            self.useModernAnalyzer = true
            self.analyzerBox = holder
            self.analyzerFormat = bestFormat
            self.analyzerConverter = nil
        }
    }
    #endif

    func startStreaming(onUpdate: @escaping @Sendable (SpeechTranscriptUpdate) -> Void) async throws {
        let isModern = lock.withLock {
            committedSegments.removeAll()
            currentVolatile = ""
            isActive = true
            updateCallback = onUpdate
            finalContinuation = nil
            pendingFinalResult = nil
            return useModernAnalyzer
        }

        #if compiler(>=6.2)
        if isModern, #available(macOS 26.0, *) {
            try await startModernStreaming()
            return
        }
        #else
        _ = isModern
        #endif
        try startNewLegacySegmentLocked()
    }

    #if compiler(>=6.2)
    @available(macOS 26.0, *)
    private func startModernStreaming() async throws {
        guard let holder = lock.withLock({ analyzerBox as? ModernAnalyzerHolder }) else {
            try startNewLegacySegmentLocked()
            return
        }

        let (rawStream, rawCont) = AsyncStream<AnalyzerInputBox>.makeStream()
        let analyzerStream = AsyncStream<AnalyzerInput> { continuation in
            let relay = Task {
                for await boxed in rawStream {
                    continuation.yield(boxed.typedInput)
                }
                continuation.finish()
            }
            continuation.onTermination = { _ in
                relay.cancel()
            }
        }

        let resultsTask = Task { [weak self] in
            do {
                for try await result in holder.transcriber.results {
                    guard let self else { break }
                    let piece = String(result.text.characters).trimmingCharacters(in: .whitespacesAndNewlines)
                    let update: SpeechTranscriptUpdate? = self.lock.withLock {
                        if result.isFinal {
                            if !piece.isEmpty {
                                self.committedSegments.append(piece)
                            }
                            self.currentVolatile = ""
                        } else {
                            self.currentVolatile = piece
                        }
                        return SpeechTranscriptUpdate(
                            committedText: self.committedSegments.joined(separator: " "),
                            volatileText: self.currentVolatile
                        )
                    }
                    if let update {
                        let cb = self.lock.withLock { self.updateCallback }
                        cb?(update)
                    }
                }
            } catch {
                // Stream cancelled or ended
            }
        }

        lock.withLock {
            self.analyzerInputContinuation = rawCont
            self.analyzerResultsTask = resultsTask
        }

        try await holder.analyzer.start(inputSequence: analyzerStream)
    }

    #endif

    func appendAudioBuffer(_ buffer: AVAudioPCMBuffer) {
        let (active, isModern) = lock.withLock { (isActive, useModernAnalyzer) }
        guard active else { return }

        #if compiler(>=6.2)
        if isModern, #available(macOS 26.0, *) {
            appendToModernAnalyzer(buffer)
            return
        }
        #else
        _ = isModern
        #endif
        let req = lock.withLock { request }
        req?.append(buffer)
    }

    #if compiler(>=6.2)
    @available(macOS 26.0, *)
    private func appendToModernAnalyzer(_ buffer: AVAudioPCMBuffer) {
        let (cont, targetFormat) = lock.withLock { (analyzerInputContinuation, analyzerFormat) }
        guard let cont else { return }

        if let targetFormat, buffer.format != targetFormat {
            let converter: AVAudioConverter? = lock.withLock {
                if let existing = analyzerConverter, existing.inputFormat == buffer.format, existing.outputFormat == targetFormat {
                    return existing
                }
                let created = AVAudioConverter(from: buffer.format, to: targetFormat)
                analyzerConverter = created
                return created
            }

            if let converter {
                let ratio = targetFormat.sampleRate / max(1.0, buffer.format.sampleRate)
                let outCap = AVAudioFrameCount((Double(buffer.frameLength) * ratio).rounded(.up) + 32)
                if let converted = AVAudioPCMBuffer(pcmFormat: targetFormat, frameCapacity: outCap) {
                    var err: NSError?
                    final class Once: @unchecked Sendable { var used = false }
                    let flag = Once()
                    converter.convert(to: converted, error: &err) { _, status in
                        if flag.used {
                            status.pointee = .noDataNow
                            return nil
                        }
                        flag.used = true
                        status.pointee = .haveData
                        return buffer
                    }
                    if err == nil, converted.frameLength > 0 {
                        cont.yield(AnalyzerInputBox(input: AnalyzerInput(buffer: converted)))
                        return
                    }
                }
            }
        }

        cont.yield(AnalyzerInputBox(input: AnalyzerInput(buffer: buffer)))
    }
    #endif

    func finishRecognition(compactedPCM16k _: [Float]) async throws -> String {
        let isModern = lock.withLock {
            isActive = false
            return useModernAnalyzer
        }

        #if compiler(>=6.2)
        if isModern, #available(macOS 26.0, *) {
            return await finishModernAnalyzer()
        }
        #else
        _ = isModern
        #endif
        return await finishLegacyRecognition()
    }

    #if compiler(>=6.2)
    @available(macOS 26.0, *)
    private func finishModernAnalyzer() async -> String {
        let (cont, holder, resTask) = lock.withLock { () -> (AsyncStream<AnalyzerInputBox>.Continuation?, ModernAnalyzerHolder?, Task<Void, Never>?) in
            let c = analyzerInputContinuation
            let h = analyzerBox as? ModernAnalyzerHolder
            let rt = analyzerResultsTask
            analyzerInputContinuation = nil
            analyzerBox = nil
            analyzerResultsTask = nil
            analyzerConverter = nil
            return (c, h, rt)
        }

        cont?.finish()

        if let holder {
            await withTaskGroup(of: Void.self) { group in
                group.addTask {
                    try? await holder.analyzer.finalizeAndFinishThroughEndOfInput()
                }
                group.addTask {
                    try? await Task.sleep(for: .milliseconds(750))
                }
                _ = await group.next()
                group.cancelAll()
            }
        }
        resTask?.cancel()

        let result = lock.withLock {
            SpeechTranscriptUpdate(
                committedText: committedSegments.joined(separator: " "),
                volatileText: currentVolatile
            ).combinedText
        }
        speechLogger.info("SpeechAnalyzer finished, charCount=\(result.count)")
        return result
    }
    #endif

    func cancel() {
        let isModern = lock.withLock { useModernAnalyzer }
        #if compiler(>=6.2)
        if isModern, #available(macOS 26.0, *) {
            let (cont, holder, resTask) = lock.withLock { () -> (AsyncStream<AnalyzerInputBox>.Continuation?, ModernAnalyzerHolder?, Task<Void, Never>?) in
                isActive = false
                let c = analyzerInputContinuation
                let h = analyzerBox as? ModernAnalyzerHolder
                let rt = analyzerResultsTask
                analyzerInputContinuation = nil
                analyzerBox = nil
                analyzerResultsTask = nil
                analyzerConverter = nil
                committedSegments.removeAll()
                currentVolatile = ""
                return (c, h, rt)
            }
            cont?.finish()
            resTask?.cancel()
            if let holder {
                Task {
                    await holder.analyzer.cancelAndFinishNow()
                }
            }
            return
        }
        #else
        _ = isModern
        #endif

        let (t, r, cont) = lock.withLock { () -> (SFSpeechRecognitionTask?, SFSpeechAudioBufferRecognitionRequest?, CheckedContinuation<String, Never>?) in
            isActive = false
            segmentGeneration += 1
            let t = task
            let r = request
            let c = finalContinuation
            task = nil
            request = nil
            finalContinuation = nil
            pendingFinalResult = nil
            committedSegments.removeAll()
            currentVolatile = ""
            return (t, r, c)
        }
        r?.endAudio()
        t?.cancel()
        cont?.resume(returning: "")
    }

    // MARK: - Legacy SFSpeechRecognizer Fallback

    private func startNewLegacySegmentLocked() throws {
        let (rec, terms, gen) = lock.withLock { () -> (SFSpeechRecognizer?, [String], Int) in
            segmentGeneration += 1
            return (recognizer, contextualTerms, segmentGeneration)
        }
        guard let rec else { return }

        let req = SFSpeechAudioBufferRecognitionRequest()
        req.shouldReportPartialResults = true
        if rec.supportsOnDeviceRecognition {
            req.requiresOnDeviceRecognition = true
        }
        req.addsPunctuation = true
        req.contextualStrings = terms

        lock.withLock {
            self.request = req
        }

        let recTask = rec.recognitionTask(with: req) { [weak self] result, error in
            self?.handleLegacyCallback(generation: gen, result: result, error: error)
        }

        lock.withLock {
            self.task = recTask
        }
    }

    private func handleLegacyCallback(
        generation: Int,
        result: SFSpeechRecognitionResult?,
        error: Error?
    ) {
        enum Action {
            case notify(SpeechTranscriptUpdate)
            case stitchNextSegment(SpeechTranscriptUpdate)
            case resolveFinish(String)
            case ignore
        }

        let action: Action = lock.withLock {
            guard generation == segmentGeneration else {
                return .ignore
            }

            if let result {
                let text = result.bestTranscription.formattedString
                    .trimmingCharacters(in: .whitespacesAndNewlines)

                if result.isFinal {
                    if !text.isEmpty {
                        committedSegments.append(text)
                    }
                    currentVolatile = ""
                    let update = SpeechTranscriptUpdate(
                        committedText: committedSegments.joined(separator: " "),
                        volatileText: ""
                    )
                    if isActive {
                        return .stitchNextSegment(update)
                    } else {
                        return .resolveFinish(update.combinedText)
                    }
                } else {
                    currentVolatile = text
                    return .notify(SpeechTranscriptUpdate(
                        committedText: committedSegments.joined(separator: " "),
                        volatileText: currentVolatile
                    ))
                }
            }

            if error != nil {
                if !currentVolatile.isEmpty {
                    committedSegments.append(currentVolatile)
                    currentVolatile = ""
                }
                let update = SpeechTranscriptUpdate(
                    committedText: committedSegments.joined(separator: " "),
                    volatileText: ""
                )
                if isActive {
                    return .stitchNextSegment(update)
                } else {
                    return .resolveFinish(update.combinedText)
                }
            }

            return .ignore
        }

        switch action {
        case .notify(let update):
            let cb = lock.withLock { updateCallback }
            cb?(update)
        case .stitchNextSegment(let update):
            let cb = lock.withLock { updateCallback }
            cb?(update)
            try? startNewLegacySegmentLocked()
        case .resolveFinish(let finalText):
            let cont = lock.withLock { () -> CheckedContinuation<String, Never>? in
                if let c = finalContinuation {
                    finalContinuation = nil
                    return c
                }
                pendingFinalResult = finalText
                return nil
            }
            cont?.resume(returning: finalText)
        case .ignore:
            break
        }
    }

    private func finishLegacyRecognition() async -> String {
        let (currentCombined, alreadyFinished) = lock.withLock { () -> (String, Bool) in
            let text = SpeechTranscriptUpdate(
                committedText: committedSegments.joined(separator: " "),
                volatileText: currentVolatile
            ).combinedText
            let done = (task == nil)
            return (text, done)
        }

        if alreadyFinished {
            return currentCombined
        }

        return await withTaskGroup(of: String.self) { group in
            group.addTask {
                await withCheckedContinuation { cont in
                    enum Step {
                        case resumeNow(String)
                        case endAudioOn(SFSpeechAudioBufferRecognitionRequest?)
                    }
                    let step: Step = self.lock.withLock {
                        if let ready = self.pendingFinalResult {
                            self.pendingFinalResult = nil
                            return .resumeNow(ready)
                        }
                        self.finalContinuation = cont
                        return .endAudioOn(self.request)
                    }
                    switch step {
                    case .resumeNow(let text):
                        cont.resume(returning: text)
                    case .endAudioOn(let req):
                        req?.endAudio()
                    }
                }
            }
            group.addTask {
                try? await Task.sleep(for: .milliseconds(220))
                return self.lock.withLock {
                    let cont = self.finalContinuation
                    self.finalContinuation = nil
                    let best = SpeechTranscriptUpdate(
                        committedText: self.committedSegments.joined(separator: " "),
                        volatileText: self.currentVolatile
                    ).combinedText
                    cont?.resume(returning: best)
                    return best
                }
            }
            let first = await group.next() ?? currentCombined
            group.cancelAll()
            cleanupLegacyTask()
            return first
        }
    }

    private func cleanupLegacyTask() {
        lock.withLock {
            task?.finish()
            task = nil
            request = nil
        }
    }
}

private final class AnalyzerInputBox: @unchecked Sendable {
    let input: Any
    init(raw: Any) {
        self.input = raw
    }
    #if compiler(>=6.2)
    @available(macOS 26.0, *)
    init(input: AnalyzerInput) {
        self.input = input
    }
    #endif
}

#if compiler(>=6.2)
@available(macOS 26.0, *)
private extension AnalyzerInputBox {
    var typedInput: AnalyzerInput { input as! AnalyzerInput }
}

@available(macOS 26.0, *)
private final class ModernAnalyzerHolder: @unchecked Sendable {
    let analyzer: SpeechAnalyzer
    let transcriber: SpeechTranscriber

    init(analyzer: SpeechAnalyzer, transcriber: SpeechTranscriber) {
        self.analyzer = analyzer
        self.transcriber = transcriber
    }
}
#endif
