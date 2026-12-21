import AppKit
import SwiftUI

private enum SelfTestRunner {
    @MainActor
    static func run() async -> Int32 {
        print("[Idiolect --self-test] Starting Swift<->Rust FFI & pipeline checks...")
        do {
            let bridge = try RustBridge(dbPath: ":memory:")

            // 1. Code-switching + pure hesitation removal + app context
            let t0 = ContinuousClock.now
            let codeRes = try bridge.polish(
                rawText: "어... 내일 세 시에 리액트로 풀리퀘스트를 올릴게요",
                bundleId: "com.microsoft.VSCode",
                appName: "Visual Studio Code",
                polishEnabled: true
            )
            let ms = Double(t0.duration(to: .now).components.attoseconds) / 1_000_000_000_000_000.0
            assertOrFail(
                codeRes.report.cleanedText == "내일 세 시에 React로 PR을 올릴게요",
                "Expected Code polish output, got: \(codeRes.report.cleanedText)"
            )
            assertOrFail(codeRes.polishMs < 10.0, "Expected <10ms polish, got \(codeRes.polishMs)ms")
            print(String(format: "  PASS [1] Code polish (%.3fms, FFI roundtrip %.3fms): %@", codeRes.polishMs, ms, codeRes.report.cleanedText))

            // 2. Context-aware '뭐' preservation + pure hesitation removal
            let chatRes = try bridge.polish(
                rawText: "어... 음... 내일 점심에 뭐 먹지",
                bundleId: "com.kakao.KakaoTalkMac",
                appName: "KakaoTalk",
                polishEnabled: true
            )
            assertOrFail(
                chatRes.report.cleanedText == "내일 점심에 뭐 먹지?",
                "Expected interrogative '뭐' & '?' preserved, got: \(chatRes.report.cleanedText)"
            )
            print("  PASS [2] Context-aware '뭐' preserved: \(chatRes.report.cleanedText)")

            // 3. Anti-poisoning: phonetic/cross-script edit vs semantic thought change
            let learnEv = try bridge.analyzeCorrection(
                injectedText: "수파베이스로 로그인 붙였어",
                editedText: "Supabase로 로그인 붙였어",
                bundleId: "com.microsoft.VSCode",
                appName: "Code"
            )
            assertOrFail(learnEv.decision == .autoApplied, "Expected AutoApplied for Supabase")

            let poisonEv = try bridge.analyzeCorrection(
                injectedText: "오늘 점심에 파스타 먹을래",
                editedText: "오늘 점심에 삼겹살 먹을래",
                bundleId: "com.kakao.KakaoTalkMac",
                appName: "KakaoTalk"
            )
            assertOrFail(poisonEv.decision == .rejectedThoughtChange, "Expected RejectedThoughtChange for 파스타->삼겹살")

            let queryEv = try bridge.analyzeCorrection(
                injectedText: "코리로 실행해",
                editedText: "query로 실행해",
                bundleId: "com.microsoft.VSCode",
                appName: "Code"
            )
            assertOrFail(queryEv.decision == .autoApplied, "Expected AutoApplied for 코리->query")

            let truncEv = try bridge.analyzeCorrection(
                injectedText: "리트 만들어",
                editedText: "리 만들어",
                bundleId: "com.microsoft.VSCode",
                appName: "Code"
            )
            assertOrFail(truncEv.decision == .noOp, "Expected NoOp for 1-char truncation 리트->리")
            print("  PASS [3] Anti-poisoning & mid-typing truncation guard verified")

            // 4. PCM long-silence compaction over FFI
            var pcm = [Float]()
            for i in 0..<6400 { pcm.append(sinf(Float(i) * 0.1) * 0.25) }
            pcm.append(contentsOf: repeatElement(0.0, count: 16000))
            for i in 0..<6400 { pcm.append(sinf(Float(i) * 0.1) * 0.25) }
            let (compacted, pcmSummary) = try bridge.analyzeAndCompactPCM(samples: pcm, sampleRate: 16000, updateCadence: true)
            assertOrFail(compacted.count < pcm.count, "Expected PCM silence compaction")
            assertOrFail(pcmSummary.compactedSilences == 1, "Expected 1 compacted silence")
            print("  PASS [4] PCM silence compaction (\(pcm.count) -> \(compacted.count) samples, pauses: \(pcmSummary.pauseSegments))")

            // 5. Refinement timeout fallback safety
            final class SlowMockEngine: RefinementEngine, @unchecked Sendable {
                let displayName = "SlowMock"
                let isLocalOnly = true
                func refine(rawText _: String, baselineCleaned _: String, profile _: AppProfile) async throws -> String {
                    try await Task.sleep(for: .milliseconds(900))
                    return "너무 늦은 응답"
                }
            }
            let profile = try bridge.classifyApp(bundleId: "com.apple.Notes", appName: "Notes")
            let fallbackRes = await RefinementRunner.refineWithFallback(
                engine: SlowMockEngine(),
                rawText: "메모",
                baselineCleaned: "빠른 기본 정제 결과.",
                profile: profile,
                timeoutMs: 120,
                bridge: bridge
            )
            assertOrFail(fallbackRes.usedFallback, "Expected timeout fallback to activate")
            assertOrFail(fallbackRes.text == "빠른 기본 정제 결과.", "Expected baseline fallback text")
            print("  PASS [5] Refinement timeout fallback in \(fallbackRes.elapsedMs)ms: \(fallbackRes.fallbackReason ?? "")")

            // 6. Over-rewriting guardrail check
            let guardCheck = try bridge.validateLlmPolish(
                baselineCleaned: "내일 세 시에 회의",
                llmCandidate: "안녕하세요, 내일 오후 3시에 주간 회의 일정을 전달드리고자 연락드립니다."
            )
            assertOrFail(!guardCheck.accepted, "Expected over-rewriting LLM output to be blocked")
            print("  PASS [6] LLM over-rewriting guardrail blocked expansion")

            // 7. PasteboardSnapshot unit check (custom pasteboard so system clipboard stays untouched)
            let customPB = NSPasteboard.withUniqueName()
            let item = NSPasteboardItem()
            item.setString("user-clipboard-value", forType: .string)
            customPB.writeObjects([item])
            let snap = PasteboardSnapshot.capture(from: customPB)
            customPB.clearContents()
            customPB.setString("transient-dictation", forType: .string)
            snap.restore(to: customPB)
            assertOrFail(customPB.string(forType: .string) == "user-clipboard-value", "Expected pasteboard snapshot restore")
            customPB.releaseGlobally()
            print("  PASS [7] Multi-UTI Pasteboard snapshot & restore verified")

            // 8. PostEditWatcher diff-based range inference & trailing continuation trimming
            let inferredRange = PostEditWatcher.inferInsertedRangeFromDiff(
                preValue: "메모: 오늘 ",
                postValue: "메모: 오늘 수파베이스로 배포함",
                insertedText: "수파베이스로 배포함"
            )
            assertOrFail(inferredRange != nil, "Expected diff range inference when AXSelectedTextRange is nil")
            let extractedWithContinuation = PostEditWatcher.extractEditedSpan(
                currentValue: "메모: 오늘 Supabase로 배포함 그리고 내일 회의하자",
                prefixContext: "메모: 오늘 ",
                suffixContext: "",
                injectedText: "수파베이스로 배포함"
            )
            assertOrFail(
                extractedWithContinuation == "Supabase로 배포함",
                "Expected trailing continuation trimmed, got: \(extractedWithContinuation ?? "nil")"
            )
            // Verify chat slang jamo ("ㅋㅋ") is allowed while incomplete IME jamo ("ㅅ") is rejected
            assertOrFail(
                PostEditWatcher.isReadyToCommit(candidate: "Supabase로 배포함 ㅋㅋ", original: "수파베이스로 배포함 ㅋㅋ"),
                "Expected chat slang jamo (ㅋㅋ) to be allowed"
            )
            assertOrFail(
                !PostEditWatcher.isReadyToCommit(candidate: "수파베이스로 배포ㅎ", original: "수파베이스로 배포함"),
                "Expected incomplete IME jamo to be rejected"
            )
            // Verify resilient extraction even when user deleted a space touching prefixContext
            let extractedBrokenPrefix = PostEditWatcher.extractEditedSpan(
                currentValue: "메모:오늘 Supabase로 배포함",
                prefixContext: "메모: 오늘 ",
                suffixContext: "",
                injectedText: "수파베이스로 배포함",
                baselineValue: "메모: 오늘 수파베이스로 배포함"
            )
            assertOrFail(
                extractedBrokenPrefix?.contains("Supabase") == true,
                "Expected resilient span extraction when prefix whitespace changed, got: \(extractedBrokenPrefix ?? "nil")"
            )
            print("  PASS [8] PostEditWatcher nil-range diff, chat jamo & resilient context verified")

            // 9. Zero-Python Rust PersonalHarness persistence + Native MLX engine verification
            let tmpState = NSTemporaryDirectory() + "idiolect_selftest_harness_\(UUID().uuidString).bin"
            defer { try? FileManager.default.removeItem(atPath: tmpState) }
            guard let harnessA = RustPersonalHarnessHandle(twoTowerNPZPath: NativeMLXSpeechEngine.locateTwoTowerNPZPath()) else {
                throw RustBridgeError.coreError("Failed to create RustPersonalHarnessHandle")
            }
            let dummyAF = [Float](repeating: 0.1, count: 16 * 1024)
            harnessA.learn(
                audioFeatures: dummyAF,
                frames: 16,
                dim: 1024,
                text: "Supabase 배포 확인",
                terms: ["Supabase"],
                isCorrection: true,
                misheardTerm: "수파베이스",
                app: "com.microsoft.VSCode",
                lang: "Korean"
            )
            assertOrFail(harnessA.save(to: tmpState), "Expected Rust harness save to succeed")
            guard let harnessB = RustPersonalHarnessHandle(twoTowerNPZPath: NativeMLXSpeechEngine.locateTwoTowerNPZPath()) else {
                throw RustBridgeError.coreError("Failed to recreate RustPersonalHarnessHandle")
            }
            assertOrFail(harnessB.load(from: tmpState), "Expected Rust harness load to succeed")
            let stB = harnessB.stats()
            assertOrFail(
                stB.acousticVectors == 1 && stB.uniqueTerms >= 1 && stB.fmUpdates >= 1,
                "Expected persisted harness stats (vectors=1, terms>=1, fm>=1), got \(stB)"
            )
            let rescueRes = RustPersonalHarnessHandle.postRescue(text: "오늘 리액트를 설치했어.", audioMatchedHits: ["React"])
            assertOrFail(rescueRes.text == "오늘 React를 설치했어." && rescueRes.rescued == 1, "Expected postRescue -> React, got \(rescueRes)")

            var nativeStatusNote = "runtime not staged"
            if NativeMLXSpeechEngine.isRuntimeAvailable,
               let modelDir = IdiolectMLXSpeechEngine.resolveModelDirectory(),
               let native = NativeMLXSpeechEngine(statePath: tmpState) {
                let loaded = native.ensureModelLoaded(modelDir: modelDir.path)
                assertOrFail(loaded && native.isModelLoaded, "Expected NativeMLXSpeechEngine to load \(modelDir.lastPathComponent)")
                // Verify cross-thread transcribe works (DedicatedMLXThread pins libmlx streams to 1 OS pthread)
                let modelPath = modelDir.path
                let crossThreadOk: Bool = await withCheckedContinuation { continuation in
                    DispatchQueue.global(qos: .userInitiated).async {
                        let testPCM = [Float](repeating: 0.0, count: 16000)
                        let outClean = native.transcribe(pcm16k: testPCM, modelDir: modelPath, language: "Korean", mode: "clean", maxTokens: 16)
                        let outVerb = native.transcribe(pcm16k: testPCM, modelDir: modelPath, language: "Korean", mode: "verbatim", maxTokens: 16)
                        continuation.resume(returning: outClean != nil && outVerb != nil)
                    }
                }
                assertOrFail(crossThreadOk, "Expected cross-thread NativeMLXSpeechEngine.transcribe (clean & verbatim) to succeed")
                native.unloadModel()
                assertOrFail(!native.isModelLoaded, "Expected NativeMLXSpeechEngine unloadModel to release model")
                nativeStatusNote = "native MLX cross-thread clean+verbatim verified on \(modelDir.lastPathComponent)"
            }
            print("  PASS [9] Zero-Python Rust harness persistence + Post-Rescue + Native MLX (\(nativeStatusNote))")

            print("[Idiolect --self-test] ALL 9 CHECKS PASSED")
            return 0
        } catch {
            fputs("[Idiolect --self-test] FAILED: \(error.localizedDescription)\n", stderr)
            return 1
        }
    }

    private static func assertOrFail(_ condition: Bool, _ message: String) {
        if !condition {
            fputs("ASSERTION FAILED: \(message)\n", stderr)
            exit(1)
        }
    }
}

@MainActor
final class IdiolectAppDelegate: NSObject, NSApplicationDelegate {
    var coordinator: DictationCoordinator?
    private var statusItem: NSStatusItem?
    private var popover: NSPopover?

    func applicationDidFinishLaunching(_: Notification) {
        setupStatusBarPopover()
        guard let coordinator else { return }
        if coordinator.shouldAutoPresentOnboarding {
            Task { @MainActor in
                try? await Task.sleep(for: .milliseconds(150))
                AppWindowManager.shared.showOnboarding(coordinator: coordinator)
            }
        }
    }

    private func setupStatusBarPopover() {
        let item = NSStatusBar.system.statusItem(withLength: NSStatusItem.squareLength)
        if let button = item.button {
            button.target = self
            button.action = #selector(toggleStatusPopover(_:))
            button.sendAction(on: [.leftMouseUp, .rightMouseUp])
        }
        statusItem = item

        let pop = NSPopover()
        pop.behavior = .transient
        pop.animates = true
        if let coordinator {
            let hosting = NSHostingController(rootView: MenuBarPopoverView(coordinator: coordinator))
            hosting.sizingOptions = .preferredContentSize
            pop.contentViewController = hosting
        } else {
            let hosting = NSHostingController(rootView: Text("Idiolect 코어 초기화 실패").padding())
            hosting.sizingOptions = .preferredContentSize
            pop.contentViewController = hosting
        }
        popover = pop

        updateStatusIcon()
        observeStatusIconState()
    }

    private func observeStatusIconState() {
        guard let coordinator else { return }
        withObservationTracking {
            _ = coordinator.phase
            _ = coordinator.isPersonalTrainingActive
            _ = coordinator.personalTrainingProgress
            _ = coordinator.mlxRuntimeStatus.personalTrainTotalSteps
        } onChange: { [weak self] in
            Task { @MainActor [weak self] in
                self?.updateStatusIcon()
                self?.observeStatusIconState()
            }
        }
    }

    private func updateStatusIcon() {
        guard let button = statusItem?.button else { return }
        if let coordinator, coordinator.isPersonalTrainingActive {
            let total = coordinator.mlxRuntimeStatus.personalTrainTotalSteps
            let progress = total > 0 ? coordinator.personalTrainingProgress : 0.15
            button.image = IdiolectTheme.menuBarDogIcon(active: false, progress: progress)
        } else {
            let active: Bool
            if let coordinator {
                switch coordinator.phase {
                case .recording, .refining, .injecting: active = true
                default: active = false
                }
            } else {
                active = false
            }
            button.image = IdiolectTheme.menuBarDogIcon(active: active)
        }
    }

    @objc private func toggleStatusPopover(_ sender: AnyObject?) {
        guard let button = statusItem?.button, let popover else { return }
        if popover.isShown {
            popover.performClose(sender)
        } else {
            popover.show(relativeTo: button.bounds, of: button, preferredEdge: .minY)
            popover.contentViewController?.view.window?.makeKey()
        }
    }

    func applicationShouldHandleReopen(_: NSApplication, hasVisibleWindows flag: Bool) -> Bool {
        if !flag, let coordinator {
            if coordinator.shouldAutoPresentOnboarding {
                AppWindowManager.shared.showOnboarding(coordinator: coordinator)
            } else {
                AppWindowManager.shared.showStudio(coordinator: coordinator)
            }
        }
        return true
    }

    func applicationWillTerminate(_: Notification) {
        coordinator?.audioCapture.cancelCapture()
        coordinator?.idiolectMLXSpeech.shutdown()
    }
}

@main
struct IdiolectApp: App {
    @NSApplicationDelegateAdaptor(IdiolectAppDelegate.self) private var appDelegate
    @State private var coordinator: DictationCoordinator?

    init() {
        if CommandLine.arguments.contains("--self-test") {
            var finished = false
            var exitCode: Int32 = 1
            Task { @MainActor in
                exitCode = await SelfTestRunner.run()
                finished = true
            }
            while !finished {
                RunLoop.main.run(mode: .default, before: Date(timeIntervalSinceNow: 0.01))
            }
            exit(exitCode)
        }

        if let snapIdx = CommandLine.arguments.firstIndex(of: "--render-snapshots"),
           snapIdx + 1 < CommandLine.arguments.count {
            let outDir = URL(fileURLWithPath: CommandLine.arguments[snapIdx + 1], isDirectory: true)
            Self.renderStudioSnapshots(to: outDir)
            exit(0)
        }

        if let bridge = try? RustBridge() {
            let coord = DictationCoordinator(bridge: bridge)
            _coordinator = State(initialValue: coord)
            appDelegate.coordinator = coord
        }
    }

    var body: some Scene {
        Settings {
            EmptyView()
        }
    }

    @MainActor
    private static func renderStudioSnapshots(to outDir: URL) {
        let fm = FileManager.default
        try? fm.createDirectory(at: outDir, withIntermediateDirectories: true)
        _ = NSApplication.shared
        NSApp.setActivationPolicy(.accessory)
        NSApp.appearance = NSAppearance(named: .darkAqua)

        guard let bridge = try? RustBridge() else { return }
        let coord = DictationCoordinator(bridge: bridge, isHeadlessTest: true)
        coord.uiLanguage = .korean

        let specs: [(StudioTab, String)] = [
            (.personalization, "vocabulary.png"),
            (.writingStyle, "writing-style.png"),
            (.inputSettings, "input-keys.png"),
        ]
        let size = NSSize(width: 1000, height: 680)
        for (tab, filename) in specs {
            let view = IdiolectStudioView(coordinator: coord, initialTab: tab)
                .frame(width: size.width, height: size.height)
                .background(IdiolectTheme.canvasBg)
                .preferredColorScheme(.dark)
            let hosting = NSHostingView(rootView: view)
            hosting.appearance = NSAppearance(named: .darkAqua)
            hosting.frame = NSRect(origin: .zero, size: size)
            hosting.layoutSubtreeIfNeeded()
            RunLoop.main.run(until: Date(timeIntervalSinceNow: 0.08))
            hosting.layoutSubtreeIfNeeded()

            guard let rep = hosting.bitmapImageRepForCachingDisplay(in: hosting.bounds) else { continue }
            hosting.cacheDisplay(in: hosting.bounds, to: rep)
            if let png = rep.representation(using: .png, properties: [:]) {
                try? png.write(to: outDir.appendingPathComponent(filename))
            }
        }
    }
}
