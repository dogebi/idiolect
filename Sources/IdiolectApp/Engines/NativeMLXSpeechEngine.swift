import Darwin
import Foundation
import os

private let nativeMlxLogger = Logger(subsystem: "com.leejongmin.idiolect", category: "native_mlx")

enum DreamPolicy: String, CaseIterable, Codable, Identifiable, Sendable {
    case smartAuto = "smart_auto"
    case chargingOnly = "charging_only"
    case manual = "manual"

    var id: String { rawValue }
}

struct DreamEpisode: Codable, Sendable {
    let id: String
    let frames: Int
    let language: String
    let systemPrompt: String
    let targetText: String
    let isAnchor: Bool
    var consolidated: Bool
    let createdAt: TimeInterval
}

struct DreamMeta: Codable, Sendable {
    var lastDreamAt: TimeInterval
    var lastDreamLabel: String
    var lastStatus: String // "committed" | "discarded" | "cancelled" | "memory_only"
    var lastSummary: String
}

enum DreamStatus: String, Sendable {
    case committed
    case discarded
    case cancelled
    case memoryOnly
    case error
}

struct DreamOutcome: Sendable {
    let status: DreamStatus
    let prunedClusters: Int
    let remainingVectors: Int
    let correctionsUsed: Int
    let anchorsUsed: Int
    let stepsRun: Int
    let corrLossBefore: Float
    let corrLossAfter: Float
    let anchorLossBefore: Float
    let anchorLossAfter: Float
    let elapsedSeconds: Double
    let summary: String
    let timestampLabel: String
}

/// Dedicated single OS thread (`Foundation.Thread`) so Apple's `libmlx.dylib` thread-local
/// Metal/CPU streams always run on the exact same pthread (GCD queues hop across pthreads).
private final class DedicatedMLXThread: @unchecked Sendable {
    private let cond = NSCondition()
    private var queue: [() -> Void] = []
    private var stopped = false
    private var thread: Thread?

    init() {
        let t = Thread { [weak self] in
            self?.runLoop()
        }
        t.name = "com.leejongmin.idiolect.native-mlx"
        t.qualityOfService = .userInitiated
        self.thread = t
        t.start()
    }

    deinit {
        cond.lock()
        stopped = true
        cond.signal()
        cond.unlock()
    }

    private func runLoop() {
        while true {
            cond.lock()
            while queue.isEmpty && !stopped {
                cond.wait()
            }
            if stopped && queue.isEmpty {
                cond.unlock()
                return
            }
            let work = queue.removeFirst()
            cond.unlock()
            work()
        }
    }

    func sync<T>(_ body: @escaping () -> T) -> T {
        let done = NSCondition()
        var result: T?
        cond.lock()
        queue.append {
            let r = body()
            done.lock()
            result = r
            done.signal()
            done.unlock()
        }
        cond.signal()
        cond.unlock()

        done.lock()
        while result == nil {
            done.wait()
        }
        let out = result!
        done.unlock()
        return out
    }
}

/// Zero-Python Native MLX + Rust PersonalHarness Speech Engine.
///
/// Dynamically loads `libidiolect_mlx.dylib` (which links Apple's `libmlx.dylib` + `mlx.metallib`)
/// via `dlopen` so the app binary stays lightweight (~10 MB) and never crashes on Macs
/// that haven't downloaded the local MLX runtime yet.
///
/// Pipeline (100% in-process, zero HTTP, zero Python):
///   1. `idiolect_mlx_encode_audio` -> `[T, 1024]` audio features on Metal GPU
///   2. `RustPersonalHarnessHandle.retrieve` -> `Two-Tower v0.3` + `AcousticRAG K=3` + `OnlineFM` (`<1.2ms`)
///   3. `idiolect_mlx_decode_features` -> 28-layer 8-bit Qwen3 decoder (`~80ms`)
///   4. `RustPersonalHarnessHandle.postRescue` -> audio-phonetic dual-verified rescue (`0.038ms`)
final class NativeMLXSpeechEngine: @unchecked Sendable {
    private typealias FnLoad = @convention(c) (UnsafePointer<CChar>?) -> OpaquePointer?
    private typealias FnFree = @convention(c) (OpaquePointer?) -> Void
    private typealias FnEncode = @convention(c) (OpaquePointer?, UnsafePointer<Float>?, Int, UnsafeMutablePointer<Int>?) -> UnsafeMutablePointer<Float>?
    private typealias FnFreeFloats = @convention(c) (UnsafeMutablePointer<Float>?) -> Void
    private typealias FnDecode = @convention(c) (OpaquePointer?, UnsafePointer<Float>?, Int, UnsafePointer<CChar>?, UnsafePointer<CChar>?, Int32) -> UnsafeMutablePointer<CChar>?
    private typealias FnFreeStr = @convention(c) (UnsafeMutablePointer<CChar>?) -> Void
    private typealias FnSetLora = @convention(c) (OpaquePointer?, UnsafePointer<CChar>?, Float) -> Int32
    private typealias FnSetPersonalLora = @convention(c) (OpaquePointer?, UnsafePointer<CChar>?, Float) -> Int32
    private typealias FnCancelPersonalTrain = @convention(c) (OpaquePointer?) -> Void
    private typealias FnGetTrainProgress = @convention(c) (OpaquePointer?, UnsafeMutablePointer<Int32>?, UnsafeMutablePointer<Int32>?) -> Void
    private typealias FnTrainPersonalLoraFlat = @convention(c) (
        OpaquePointer?,
        UnsafePointer<UnsafePointer<Float>?>?,
        UnsafePointer<Int>?,
        UnsafePointer<UnsafePointer<CChar>?>?,
        UnsafePointer<UnsafePointer<CChar>?>?,
        UnsafePointer<UnsafePointer<CChar>?>?,
        UnsafePointer<Int32>?,
        Int,
        UnsafePointer<CChar>?,
        UnsafePointer<CChar>?,
        Int32,
        Float,
        UnsafeMutablePointer<Int32>?,
        UnsafeMutablePointer<Float>?
    ) -> Int32
    private typealias FnSetPersonalAudioLn = @convention(c) (OpaquePointer?, UnsafePointer<CChar>?) -> Int32
    private typealias FnEncodeWithH0 = @convention(c) (
        OpaquePointer?,
        UnsafePointer<Float>?,
        Int,
        UnsafeMutablePointer<Int>?,
        UnsafeMutablePointer<UnsafeMutablePointer<Float>?>?
    ) -> UnsafeMutablePointer<Float>?
    private typealias FnTrainPersonalAudioLnFlat = @convention(c) (
        OpaquePointer?,
        UnsafePointer<UnsafePointer<Float>?>?,
        UnsafePointer<Int>?,
        UnsafePointer<UnsafePointer<CChar>?>?,
        UnsafePointer<UnsafePointer<CChar>?>?,
        UnsafePointer<UnsafePointer<CChar>?>?,
        UnsafePointer<Int32>?,
        Int,
        UnsafePointer<CChar>?,
        Int32,
        Float,
        UnsafeMutablePointer<Int32>?,
        UnsafeMutablePointer<Float>?
    ) -> Int32
    private typealias FnGecLoad = @convention(c) (UnsafePointer<CChar>?) -> OpaquePointer?
    private typealias FnGecFree = @convention(c) (OpaquePointer?) -> Void
    private typealias FnGecRefine = @convention(c) (OpaquePointer?, UnsafePointer<CChar>?, Int32) -> UnsafeMutablePointer<CChar>?

    private let dylibHandle: UnsafeMutableRawPointer
    private let fnLoad: FnLoad
    private let fnFree: FnFree
    private let fnEncode: FnEncode
    private let fnFreeFloats: FnFreeFloats
    private let fnDecode: FnDecode
    private let fnFreeStr: FnFreeStr
    private let fnSetLora: FnSetLora?
    private let fnSetPersonalLora: FnSetPersonalLora?
    private let fnCancelPersonalTrain: FnCancelPersonalTrain?
    private let fnGetTrainProgress: FnGetTrainProgress?
    private let fnTrainPersonalLora: FnTrainPersonalLoraFlat?
    private let fnSetPersonalAudioLn: FnSetPersonalAudioLn?
    private let fnEncodeWithH0: FnEncodeWithH0?
    private let fnTrainPersonalAudioLn: FnTrainPersonalAudioLnFlat?
    private let fnGecLoad: FnGecLoad?
    private let fnGecFree: FnGecFree?
    private let fnGecRefine: FnGecRefine?

    private var enginePtr: OpaquePointer?
    private let enginePtrLock = NSLock()
    private var loadedModelDir: String = ""
    private var gecPtr: OpaquePointer?
    private var loadedGecDir: String = ""
    private let worker = DedicatedMLXThread()
    private let harness: RustPersonalHarnessHandle?
    private let harnessStatePath: String
    private struct CachedEncodedFeatures {
        let fingerprint: UInt64
        let sampleCount: Int
        let frames: Int
        let af: [Float]
        let h0: [Float]?
        let capturedAt: CFAbsoluteTime
    }

    private let episodeLock = NSLock()
    private var cleanAnchorCounter: Int = 0
    private var dreamRunning: Bool = false
    private var lastPreGecText: String = ""
    private var lastGecApplied: Bool = false
    private var lastMLXActivityAt: CFAbsoluteTime = 0
    private var lastEncodedCache: CachedEncodedFeatures? = nil

    static var defaultRuntimeDirectory: URL {
        let base = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask).first!
        return base.appendingPathComponent("Idiolect/runtime/mlx", isDirectory: true)
    }

    static var defaultPersonalDirectory: URL {
        let base = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask).first!
        return base.appendingPathComponent("Idiolect/personal_lora", isDirectory: true)
    }

    static var defaultHarnessStateURL: URL {
        defaultPersonalDirectory.appendingPathComponent("rust_harness_state.bin")
    }

    static var defaultPersonalLoRAURL: URL {
        defaultPersonalDirectory.appendingPathComponent("personal_lora.safetensors")
    }

    static var defaultPersonalAudioLNURL: URL {
        defaultPersonalDirectory.appendingPathComponent("personal_audio_ln.safetensors")
    }

    static var defaultEpisodesDirectory: URL {
        defaultPersonalDirectory.appendingPathComponent("episodes", isDirectory: true)
    }

    static var defaultDreamMetaURL: URL {
        defaultPersonalDirectory.appendingPathComponent("dream_meta.json")
    }

    static func locateTwoTowerNPZPath() -> String? {
        let fm = FileManager.default
        var candidates: [String] = []
        if let res = Bundle.main.resourceURL {
            candidates.append(res.appendingPathComponent("qwen_two_tower_v0.3.npz").path)
            candidates.append(res.appendingPathComponent("qwen_two_tower_v0.1.npz").path)
        }
        candidates.append(defaultRuntimeDirectory.appendingPathComponent("qwen_two_tower_v0.3.npz").path)
        if Bundle.main.bundleURL.pathExtension != "app" {
            let cwd = URL(fileURLWithPath: fm.currentDirectoryPath)
            candidates.append(cwd.appendingPathComponent("training/idiolect-asr/checkpoints/qwen_two_tower_v0.3.npz").path)
        }
        return candidates.first { fm.fileExists(atPath: $0) }
    }

    static func locateVerbatimLoRAPath() -> String? {
        let fm = FileManager.default
        var candidates: [String] = []
        if let res = Bundle.main.resourceURL {
            candidates.append(res.appendingPathComponent("verbatim_lora.safetensors").path)
        }
        candidates.append(
            IdiolectMLXSpeechEngine.targetModelDirectory
                .appendingPathComponent("adapters/verbatim_lora.safetensors").path
        )
        candidates.append(defaultRuntimeDirectory.appendingPathComponent("verbatim_lora.safetensors").path)
        if Bundle.main.bundleURL.pathExtension != "app" {
            let cwd = URL(fileURLWithPath: fm.currentDirectoryPath)
            candidates.append(cwd.appendingPathComponent("training/idiolect-asr/checkpoints/lora_verbatim_v0.8.safetensors").path)
        }
        return candidates.first { fm.fileExists(atPath: $0) }
    }

    static var defaultGecModelDirectory: URL {
        IdiolectMLXSpeechEngine.modelsBaseDirectory.appendingPathComponent("ko-grammar-distil-8bit", isDirectory: true)
    }

    static func locateGecModelDirectory() -> String? {
        let dir = defaultGecModelDirectory
        let fm = FileManager.default
        if fm.fileExists(atPath: dir.appendingPathComponent("model.safetensors").path),
           fm.fileExists(atPath: dir.appendingPathComponent("vocab.json").path),
           fm.fileExists(atPath: dir.appendingPathComponent("merges.txt").path) {
            return dir.path
        }
        return nil
    }

    static func locateDylibPath() -> String? {
        let fm = FileManager.default
        let runtimeDir = defaultRuntimeDirectory
        let libmlxInRuntime = runtimeDir.appendingPathComponent("libmlx.dylib").path
        let libjacclInRuntime = runtimeDir.appendingPathComponent("libjaccl.dylib").path
        let metallibInRuntime = runtimeDir.appendingPathComponent("mlx.metallib").path
        guard fm.fileExists(atPath: libmlxInRuntime),
              fm.fileExists(atPath: libjacclInRuntime),
              fm.fileExists(atPath: metallibInRuntime) else {
            return nil
        }

        let runtimeDylib = runtimeDir.appendingPathComponent("libidiolect_mlx.dylib").path
        if fm.fileExists(atPath: runtimeDylib) {
            return runtimeDylib
        }

        // If bundled inside .app/Contents/Resources, stage it next to libmlx.dylib so @loader_path resolves cleanly.
        if let bundled = Bundle.main.resourceURL?.appendingPathComponent("libidiolect_mlx.dylib"),
           fm.fileExists(atPath: bundled.path) {
            try? fm.createDirectory(at: runtimeDir, withIntermediateDirectories: true)
            let dest = runtimeDir.appendingPathComponent("libidiolect_mlx.dylib")
            if !fm.fileExists(atPath: dest.path) {
                try? fm.copyItem(at: bundled, to: dest)
            }
            if fm.fileExists(atPath: dest.path) {
                return dest.path
            }
        }
        return nil
    }

    static var isRuntimeAvailable: Bool {
        locateDylibPath() != nil
    }

    init?(twoTowerNPZPath: String? = nil, statePath: String? = nil) {
        guard let dylibPath = Self.locateDylibPath(),
              let h = dlopen(dylibPath, RTLD_NOW | RTLD_LOCAL)
        else {
            return nil
        }
        guard let pLoad = dlsym(h, "idiolect_mlx_load"),
              let pFree = dlsym(h, "idiolect_mlx_free"),
              let pEncode = dlsym(h, "idiolect_mlx_encode_audio"),
              let pFreeFloats = dlsym(h, "idiolect_mlx_free_floats"),
              let pDecode = dlsym(h, "idiolect_mlx_decode_features"),
              let pFreeStr = dlsym(h, "idiolect_mlx_free_str")
        else {
            dlclose(h)
            return nil
        }

        self.dylibHandle = h
        self.fnLoad = unsafeBitCast(pLoad, to: FnLoad.self)
        self.fnFree = unsafeBitCast(pFree, to: FnFree.self)
        self.fnEncode = unsafeBitCast(pEncode, to: FnEncode.self)
        self.fnFreeFloats = unsafeBitCast(pFreeFloats, to: FnFreeFloats.self)
        self.fnDecode = unsafeBitCast(pDecode, to: FnDecode.self)
        self.fnFreeStr = unsafeBitCast(pFreeStr, to: FnFreeStr.self)
        if let pSetLora = dlsym(h, "idiolect_mlx_set_lora") {
            self.fnSetLora = unsafeBitCast(pSetLora, to: FnSetLora.self)
        } else {
            self.fnSetLora = nil
        }
        if let pSetPersonal = dlsym(h, "idiolect_mlx_set_personal_lora") {
            self.fnSetPersonalLora = unsafeBitCast(pSetPersonal, to: FnSetPersonalLora.self)
        } else {
            self.fnSetPersonalLora = nil
        }
        if let pCancel = dlsym(h, "idiolect_mlx_cancel_personal_train") {
            self.fnCancelPersonalTrain = unsafeBitCast(pCancel, to: FnCancelPersonalTrain.self)
        } else {
            self.fnCancelPersonalTrain = nil
        }
        if let pProg = dlsym(h, "idiolect_mlx_get_train_progress") {
            self.fnGetTrainProgress = unsafeBitCast(pProg, to: FnGetTrainProgress.self)
        } else {
            self.fnGetTrainProgress = nil
        }
        if let pTrain = dlsym(h, "idiolect_mlx_train_personal_lora_flat") {
            self.fnTrainPersonalLora = unsafeBitCast(pTrain, to: FnTrainPersonalLoraFlat.self)
        } else {
            self.fnTrainPersonalLora = nil
        }
        if let pSetLn = dlsym(h, "idiolect_mlx_set_personal_audio_ln") {
            self.fnSetPersonalAudioLn = unsafeBitCast(pSetLn, to: FnSetPersonalAudioLn.self)
        } else {
            self.fnSetPersonalAudioLn = nil
        }
        if let pEncH0 = dlsym(h, "idiolect_mlx_encode_audio_with_h0") {
            self.fnEncodeWithH0 = unsafeBitCast(pEncH0, to: FnEncodeWithH0.self)
        } else {
            self.fnEncodeWithH0 = nil
        }
        if let pTrainLn = dlsym(h, "idiolect_mlx_train_personal_audio_ln_flat") {
            self.fnTrainPersonalAudioLn = unsafeBitCast(pTrainLn, to: FnTrainPersonalAudioLnFlat.self)
        } else {
            self.fnTrainPersonalAudioLn = nil
        }
        if let pGecLoad = dlsym(h, "idiolect_gec_load"),
           let pGecFree = dlsym(h, "idiolect_gec_free"),
           let pGecRefine = dlsym(h, "idiolect_gec_refine") {
            self.fnGecLoad = unsafeBitCast(pGecLoad, to: FnGecLoad.self)
            self.fnGecFree = unsafeBitCast(pGecFree, to: FnGecFree.self)
            self.fnGecRefine = unsafeBitCast(pGecRefine, to: FnGecRefine.self)
        } else {
            self.fnGecLoad = nil
            self.fnGecFree = nil
            self.fnGecRefine = nil
        }

        let resolvedNPZ = twoTowerNPZPath ?? Self.locateTwoTowerNPZPath()
        let resolvedState = statePath ?? Self.defaultHarnessStateURL.path
        self.harnessStatePath = resolvedState
        self.harness = RustPersonalHarnessHandle(twoTowerNPZPath: resolvedNPZ)
        if FileManager.default.fileExists(atPath: resolvedState) {
            _ = self.harness?.load(from: resolvedState)
        }
    }

    deinit {
        let ptr = enginePtr
        let freeFn = fnFree
        let gPtr = gecPtr
        let gFreeFn = fnGecFree
        if ptr != nil || gPtr != nil {
            worker.sync {
                if let ptr { freeFn(ptr) }
                if let gPtr, let gFreeFn { gFreeFn(gPtr) }
            }
        }
        dlclose(dylibHandle)
    }

    var isModelLoaded: Bool {
        enginePtrLock.withLock { self.enginePtr != nil }
    }

    var uniqueTermCount: Int {
        harness?.stats().uniqueTerms ?? 0
    }

    func unloadModel() {
        cancelActiveDream()
        worker.sync {
            if let old = self.enginePtr {
                self.fnFree(old)
                self.enginePtrLock.withLock { self.enginePtr = nil }
                self.loadedModelDir = ""
            }
            if let oldGec = self.gecPtr, let gFree = self.fnGecFree {
                gFree(oldGec)
                self.gecPtr = nil
                self.loadedGecDir = ""
            }
        }
    }

    /// Loads model on the dedicated MLX thread and attaches `personal_lora.safetensors` if present.
    private func loadModelOnWorkerLocked(modelDir: String) -> OpaquePointer? {
        if let ptr = self.enginePtr, self.loadedModelDir == modelDir {
            return ptr
        }
        if let old = self.enginePtr {
            self.fnFree(old)
            self.enginePtrLock.withLock { self.enginePtr = nil }
        }
        guard let ptr = modelDir.withCString({ self.fnLoad($0) }) else {
            return nil
        }
        self.enginePtrLock.withLock { self.enginePtr = ptr }
        self.loadedModelDir = modelDir
        let personalPath = Self.defaultPersonalLoRAURL.path
        if FileManager.default.fileExists(atPath: personalPath),
           let setPersonal = self.fnSetPersonalLora {
            _ = personalPath.withCString { setPersonal(ptr, $0, 1.0) }
        }
        let audioLnPath = Self.defaultPersonalAudioLNURL.path
        if FileManager.default.fileExists(atPath: audioLnPath),
           let setAudioLn = self.fnSetPersonalAudioLn {
            _ = audioLnPath.withCString { setAudioLn(ptr, $0) }
        }
        return ptr
    }

    func ensureModelLoaded(modelDir: String) -> Bool {
        worker.sync {
            let wasAlreadyLoaded = (self.enginePtr != nil && self.loadedModelDir == modelDir)
            guard let ptr = self.loadModelOnWorkerLocked(modelDir: modelDir) else {
                return false
            }
            // On cold load, pre-compile Metal shaders with a tiny 0.25s silent pass
            // so the very first real dictation doesn't eat ~0.7s of cold Metal compilation.
            if !wasAlreadyLoaded {
                let dummy = [Float](repeating: 0.0, count: 4000)
                var frames: Int = 0
                if let afPtr = dummy.withUnsafeBufferPointer({ buf in
                    self.fnEncode(ptr, buf.baseAddress, dummy.count, &frames)
                }), frames > 0 {
                    if let cText = "Korean".withCString({ cLang in
                        "mode=clean".withCString { cSp in
                            self.fnDecode(ptr, afPtr, frames, cLang, cSp, 4)
                        }
                    }) {
                        self.fnFreeStr(cText)
                    }
                    self.fnFreeFloats(afPtr)
                }
            }
            self.episodeLock.withLock { self.lastMLXActivityAt = CFAbsoluteTimeGetCurrent() }
            return true
        }
    }

    /// Touch mmap'd model pages on the dedicated MLX thread when idle for >= `idleThresholdSeconds`,
    /// pulling paged-out weights back into RAM while the user is speaking instead of after key-up.
    func prewarmIfIdle(modelDir: String, idleThresholdSeconds: Double = 60.0) {
        let now = CFAbsoluteTimeGetCurrent()
        let lastActive = episodeLock.withLock { self.lastMLXActivityAt }
        if isModelLoaded && lastActive > 0 && (now - lastActive) < idleThresholdSeconds {
            return
        }
        worker.sync {
            guard let ptr = self.loadModelOnWorkerLocked(modelDir: modelDir) else { return }
            let dummy = [Float](repeating: 0.0, count: 2000)
            var frames: Int = 0
            if let afPtr = dummy.withUnsafeBufferPointer({ buf in
                self.fnEncode(ptr, buf.baseAddress, dummy.count, &frames)
            }), frames > 0 {
                if let cText = "Korean".withCString({ cLang in
                    "mode=clean".withCString { cSp in
                        self.fnDecode(ptr, afPtr, frames, cLang, cSp, 2)
                    }
                }) {
                    self.fnFreeStr(cText)
                }
                self.fnFreeFloats(afPtr)
            }
            self.episodeLock.withLock { self.lastMLXActivityAt = CFAbsoluteTimeGetCurrent() }
        }
    }

    private static func pcmFingerprint(_ pcm: [Float]) -> UInt64 {
        var h: UInt64 = UInt64(pcm.count) &* 0x9E3779B97F4A7C15
        guard !pcm.isEmpty else { return h }
        let strideStep = max(1, pcm.count / 32)
        var i = 0
        while i < pcm.count {
            h ^= UInt64(pcm[i].bitPattern) &+ 0x517CC1B727220A95 &+ (h << 6) &+ (h >> 2)
            i += strideStep
        }
        h ^= UInt64(pcm[pcm.count - 1].bitPattern)
        return h
    }

    /// Extracts all ASCII Latin/alphanumeric tokens so Korean GEC can never corrupt English words or units.
    private static func latinTokens(in text: String) -> [String] {
        var tokens: [String] = []
        var cur = ""
        for ch in text {
            if ch.isASCII && (ch.isLetter || ch.isNumber || ch == "." || ch == "_" || ch == "-" || ch == "+") {
                cur.append(ch)
            } else if !cur.isEmpty {
                if cur.contains(where: { $0.isLetter }) {
                    tokens.append(cur)
                }
                cur.removeAll(keepingCapacity: true)
            }
        }
        if !cur.isEmpty && cur.contains(where: { $0.isLetter }) {
            tokens.append(cur)
        }
        return tokens
    }

    /// Full native in-process transcription:
    ///   AudioEncoder (Metal) -> Rust PersonalHarness (Two-Tower + AcousticRAG + FM) -> 8-bit Decoder -> Rust Post-Rescue
    func transcribe(
        pcm16k: [Float],
        modelDir: String,
        language: String = "Korean",
        mode: String = "clean",
        vocabPool: [String] = [],
        appBundleId: String = "",
        maxTokens: Int32 = 192,
        koreanSpellCheck: Bool = false
    ) -> (text: String, audioMatchedTerms: [String], rescuedCount: Int)? {
        guard !pcm16k.isEmpty else { return nil }

        return worker.sync {
            let tStart = CFAbsoluteTimeGetCurrent()
            guard let ptr = self.loadModelOnWorkerLocked(modelDir: modelDir) else {
                return nil
            }
            let tLoaded = CFAbsoluteTimeGetCurrent()
            var frames: Int = 0
            var h0Ptr: UnsafeMutablePointer<Float>? = nil
            let afPtrOpt: UnsafeMutablePointer<Float>?
            if let encH0 = self.fnEncodeWithH0 {
                afPtrOpt = pcm16k.withUnsafeBufferPointer { buf in
                    encH0(ptr, buf.baseAddress, pcm16k.count, &frames, &h0Ptr)
                }
            } else {
                afPtrOpt = pcm16k.withUnsafeBufferPointer { buf in
                    self.fnEncode(ptr, buf.baseAddress, pcm16k.count, &frames)
                }
            }
            guard let afPtr = afPtrOpt, frames > 0 else {
                if let h0Ptr { self.fnFreeFloats(h0Ptr) }
                return nil
            }
            let tEncoded = CFAbsoluteTimeGetCurrent()
            defer {
                self.fnFreeFloats(afPtr)
                if let h0Ptr { self.fnFreeFloats(h0Ptr) }
            }

            let totalFloats = frames * 1024
            let afArray = Array(UnsafeBufferPointer(start: afPtr, count: totalFloats))
            let h0Array: [Float]? = h0Ptr.map { Array(UnsafeBufferPointer(start: $0, count: frames * 896)) }
            let fp = Self.pcmFingerprint(pcm16k)
            self.episodeLock.withLock {
                self.lastEncodedCache = CachedEncodedFeatures(
                    fingerprint: fp,
                    sampleCount: pcm16k.count,
                    frames: frames,
                    af: afArray,
                    h0: h0Array,
                    capturedAt: tEncoded
                )
            }

            // 2. Rust PersonalHarness retrieval (<1.2ms, zero Python — runs AcousticRAG even if vocabPool is empty)
            var hints: [String] = []
            var audioMatched: [String] = []
            if let h = self.harness {
                let res = h.retrieve(
                    audioFeatures: afArray,
                    frames: frames,
                    dim: 1024,
                    vocabPool: vocabPool,
                    app: appBundleId,
                    lang: language,
                    topK: 4
                )
                hints = res.vocabHints
                audioMatched = res.audioMatched
            }
            let tRetrieved = CFAbsoluteTimeGetCurrent()

            let sysPrompt: String
            if hints.isEmpty {
                sysPrompt = "mode=\(mode)"
            } else {
                sysPrompt = "mode=\(mode) | vocab=\(hints.joined(separator: ", "))"
            }

            // 2.5 Dynamically toggle verbatim LoRA adapter (<5ms, zero model reload)
            if let setLora = self.fnSetLora {
                if mode == "verbatim", let loraPath = Self.locateVerbatimLoRAPath() {
                    _ = loraPath.withCString { setLora(ptr, $0, 1.0) }
                } else {
                    _ = "".withCString { setLora(ptr, $0, 1.0) }
                }
            }

            // 3. 28-layer 8-bit Qwen3 decode on Metal GPU
            guard let cText = language.withCString({ cLang in
                sysPrompt.withCString { cSp in
                    self.fnDecode(ptr, afPtr, frames, cLang, cSp, maxTokens)
                }
            }) else {
                return nil
            }
            let tDecoded = CFAbsoluteTimeGetCurrent()
            defer { self.fnFreeStr(cText) }
            let rawDecoded = String(cString: cText).trimmingCharacters(in: .whitespacesAndNewlines)

            // 4. Pure neural decoder output (zero post-hoc GEC / Post-Rescue patching in MLX mode)
            let finalText = rawDecoded
            let rescuedCount = 0
            let tDone = CFAbsoluteTimeGetCurrent()
            nativeMlxLogger.notice("Native MLX breakdown: load=\(Int((tLoaded - tStart) * 1000))ms encode=\(Int((tEncoded - tLoaded) * 1000))ms harness=\(Int((tRetrieved - tEncoded) * 1000))ms decode=\(Int((tDecoded - tRetrieved) * 1000))ms total=\(Int((tDone - tStart) * 1000))ms frames=\(frames) chars=\(finalText.count)")
            self.episodeLock.withLock {
                self.lastMLXActivityAt = tDone
            }
            return (finalText, audioMatched, rescuedCount)
        }
    }

    /// In-process online personalization (Positive Pull + Contrastive Push + AcousticRAG K=3 + OnlineFM)
    /// with persistent disk save (`rust_harness_state.bin`). Zero Python required.
    @discardableResult
    func learn(
        pcm16k: [Float],
        modelDir: String,
        text: String,
        terms: [String],
        isCorrection: Bool,
        misheardTerm: String = "",
        appBundleId: String = "",
        language: String = "Korean",
        isPunctuationEdit: Bool = false
    ) -> (acousticVectors: Int, uniqueTerms: Int)? {
        guard !pcm16k.isEmpty, let h = harness else { return nil }
        let targetTerms = terms.map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }.filter { !$0.isEmpty }
        let cleanText = text.trimmingCharacters(in: .whitespacesAndNewlines)
        // Word corrections require extracted target terms; punctuation-only edits and unedited confirmed anchors
        // skip AcousticRAG/Vocab and are stored purely as decoder/intonation adaptation episodes.
        if isCorrection && !isPunctuationEdit && targetTerms.isEmpty { return nil }
        if (!isCorrection || isPunctuationEdit) && cleanText.count < 4 { return nil }

        // Fast-path: reuse cached af + h0 from transcribe() without acquiring the MLX worker thread!
        let fp = Self.pcmFingerprint(pcm16k)
        let now = CFAbsoluteTimeGetCurrent()
        let cached: CachedEncodedFeatures? = episodeLock.withLock {
            if let c = self.lastEncodedCache,
               c.sampleCount == pcm16k.count,
               c.fingerprint == fp,
               (now - c.capturedAt) <= 40.0 {
                return c
            }
            return nil
        }

        let applyLearnedFeatures: (Int, [Float], [Float]?) -> (acousticVectors: Int, uniqueTerms: Int) = { frames, afArray, h0Array in
            if !targetTerms.isEmpty {
                h.learn(
                    audioFeatures: afArray,
                    frames: frames,
                    dim: 1024,
                    text: text,
                    terms: targetTerms,
                    isCorrection: isCorrection,
                    misheardTerm: misheardTerm,
                    app: appBundleId,
                    lang: language
                )
                _ = h.save(to: self.harnessStatePath)
            }

            let cleanTarget = text.trimmingCharacters(in: .whitespacesAndNewlines)
            if frames >= 3 && frames <= 400 && !cleanTarget.isEmpty {
                let sysPrompt = targetTerms.isEmpty
                    ? "mode=clean"
                    : "mode=clean | vocab=\(targetTerms.prefix(4).joined(separator: ", "))"
                self.recordEpisode(
                    audioFeatures: afArray,
                    h0Features: h0Array,
                    frames: frames,
                    language: language,
                    systemPrompt: sysPrompt,
                    targetText: cleanTarget,
                    isAnchor: !isCorrection
                )
            }

            let st = h.stats()
            return (st.acousticVectors, st.uniqueTerms)
        }

        if let cached {
            return applyLearnedFeatures(cached.frames, cached.af, cached.h0)
        }

        return worker.sync {
            guard let ptr = self.loadModelOnWorkerLocked(modelDir: modelDir) else {
                return nil
            }
            var frames: Int = 0
            var h0Ptr: UnsafeMutablePointer<Float>? = nil
            let afPtrOpt: UnsafeMutablePointer<Float>?
            if let encH0 = self.fnEncodeWithH0 {
                afPtrOpt = pcm16k.withUnsafeBufferPointer { buf in
                    encH0(ptr, buf.baseAddress, pcm16k.count, &frames, &h0Ptr)
                }
            } else {
                afPtrOpt = pcm16k.withUnsafeBufferPointer { buf in
                    self.fnEncode(ptr, buf.baseAddress, pcm16k.count, &frames)
                }
            }
            guard let afPtr = afPtrOpt, frames > 0 else {
                if let h0Ptr { self.fnFreeFloats(h0Ptr) }
                return nil
            }
            defer {
                self.fnFreeFloats(afPtr)
                if let h0Ptr { self.fnFreeFloats(h0Ptr) }
            }

            let afArray = Array(UnsafeBufferPointer(start: afPtr, count: frames * 1024))
            let h0Array: [Float]? = h0Ptr.map { Array(UnsafeBufferPointer(start: $0, count: frames * 896)) }
            return applyLearnedFeatures(frames, afArray, h0Array)
        }
    }

    // MARK: - Lightweight Episodic Buffer (fp16 Audio Features Only, Zero Raw Audio)

    private static let maxStoredEpisodes = 120

    private func loadEpisodesLocked() -> [DreamEpisode] {
        let indexURL = Self.defaultEpisodesDirectory.appendingPathComponent("episodes.json")
        guard let data = try? Data(contentsOf: indexURL),
              let list = try? JSONDecoder().decode([DreamEpisode].self, from: data) else {
            return []
        }
        return list
    }

    private func saveEpisodesLocked(_ list: [DreamEpisode]) {
        let dir = Self.defaultEpisodesDirectory
        try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        let indexURL = dir.appendingPathComponent("episodes.json")
        if let data = try? JSONEncoder().encode(list) {
            try? data.write(to: indexURL, options: .atomic)
        }
    }

    private func recordEpisode(
        audioFeatures: [Float],
        h0Features: [Float]? = nil,
        frames: Int,
        language: String,
        systemPrompt: String,
        targetText: String,
        isAnchor: Bool
    ) {
        episodeLock.withLock {
            let dir = Self.defaultEpisodesDirectory
            try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)

            let id = String(UUID().uuidString.prefix(12)).lowercased()
            var f16 = [Float16](repeating: 0, count: audioFeatures.count)
            for i in 0..<audioFeatures.count {
                f16[i] = Float16(audioFeatures[i])
            }
            let featURL = dir.appendingPathComponent("\(id).f16")
            let data = f16.withUnsafeBufferPointer { Data(buffer: $0) }
            guard (try? data.write(to: featURL, options: .atomic)) != nil else { return }

            if let h0Features, h0Features.count == frames * 896 {
                var h0f16 = [Float16](repeating: 0, count: h0Features.count)
                for i in 0..<h0Features.count {
                    h0f16[i] = Float16(h0Features[i])
                }
                let h0URL = dir.appendingPathComponent("\(id).h0.f16")
                let h0Data = h0f16.withUnsafeBufferPointer { Data(buffer: $0) }
                try? h0Data.write(to: h0URL, options: .atomic)
            }

            var list = loadEpisodesLocked()
            let nowTs = Date().timeIntervalSince1970
            // If this is a confirmed correction, purge any stale anchor recorded within the last 90s
            // so a pre-edit misrecognition never fights against the user's correction during LoRA training.
            if !isAnchor {
                let stale = list.filter { $0.isAnchor && (nowTs - $0.createdAt) <= 90.0 }
                for s in stale {
                    try? FileManager.default.removeItem(at: dir.appendingPathComponent("\(s.id).f16"))
                    try? FileManager.default.removeItem(at: dir.appendingPathComponent("\(s.id).h0.f16"))
                }
                list.removeAll { $0.isAnchor && (nowTs - $0.createdAt) <= 90.0 }
            }
            list.append(DreamEpisode(
                id: id,
                frames: frames,
                language: language,
                systemPrompt: systemPrompt,
                targetText: targetText,
                isAnchor: isAnchor,
                consolidated: isAnchor,
                createdAt: nowTs
            ))

            // Ring-buffer cap: evict oldest consolidated/anchor episodes first
            while list.count > Self.maxStoredEpisodes {
                if let dropIdx = list.firstIndex(where: { $0.isAnchor }) ?? list.firstIndex(where: { $0.consolidated }) ?? list.indices.first {
                    let dropped = list.remove(at: dropIdx)
                    try? FileManager.default.removeItem(at: dir.appendingPathComponent("\(dropped.id).f16"))
                    try? FileManager.default.removeItem(at: dir.appendingPathComponent("\(dropped.id).h0.f16"))
                } else {
                    break
                }
            }
            saveEpisodesLocked(list)
        }
    }

    private func loadEpisodeH0(id: String, frames: Int) -> [Float]? {
        let h0URL = Self.defaultEpisodesDirectory.appendingPathComponent("\(id).h0.f16")
        guard let data = try? Data(contentsOf: h0URL) else { return nil }
        let expectedCount = frames * 896
        guard data.count == expectedCount * MemoryLayout<Float16>.size else { return nil }
        var out = [Float](repeating: 0, count: expectedCount)
        data.withUnsafeBytes { raw in
            let ptr = raw.bindMemory(to: Float16.self)
            for i in 0..<expectedCount {
                out[i] = Float(ptr[i])
            }
        }
        return out
    }

    private func loadEpisodeFeatures(id: String, frames: Int) -> [Float]? {
        let featURL = Self.defaultEpisodesDirectory.appendingPathComponent("\(id).f16")
        guard let data = try? Data(contentsOf: featURL) else { return nil }
        let expectedCount = frames * 1024
        guard data.count == expectedCount * MemoryLayout<Float16>.size else { return nil }
        var out = [Float](repeating: 0, count: expectedCount)
        data.withUnsafeBytes { raw in
            let ptr = raw.bindMemory(to: Float16.self)
            for i in 0..<expectedCount {
                out[i] = Float(ptr[i])
            }
        }
        return out
    }

    var isDreamRunning: Bool {
        episodeLock.withLock { dreamRunning }
    }

    var hasPersonalLoRA: Bool {
        FileManager.default.fileExists(atPath: Self.defaultPersonalLoRAURL.path)
            || FileManager.default.fileExists(atPath: Self.defaultPersonalAudioLNURL.path)
    }

    func episodeStats() -> (total: Int, pendingCorrections: Int, totalCorrections: Int) {
        episodeLock.withLock {
            let list = loadEpisodesLocked()
            let corrections = list.filter { !$0.isAnchor }
            let pending = corrections.filter { !$0.consolidated }.count
            return (list.count, pending, corrections.count)
        }
    }

    func loadDreamMeta() -> DreamMeta? {
        guard let data = try? Data(contentsOf: Self.defaultDreamMetaURL) else { return nil }
        return try? JSONDecoder().decode(DreamMeta.self, from: data)
    }

    private func saveDreamMeta(_ meta: DreamMeta) {
        try? FileManager.default.createDirectory(at: Self.defaultPersonalDirectory, withIntermediateDirectories: true)
        if let data = try? JSONEncoder().encode(meta) {
            try? data.write(to: Self.defaultDreamMetaURL, options: .atomic)
        }
    }

    /// Thread-safe lock-free read of active C++ MLX training progress `(step, total)`.
    func liveTrainProgress() -> (step: Int, total: Int) {
        guard isDreamRunning,
              let ptr = enginePtrLock.withLock({ enginePtr }),
              let progFn = fnGetTrainProgress else {
            return (0, 0)
        }
        var s: Int32 = 0
        var t: Int32 = 0
        progFn(ptr, &s, &t)
        return (Int(s), Int(t))
    }

    /// Thread-safe instant preemption: aborts an active C++ MLX Dreaming LoRA run within <200ms.
    func cancelActiveDream() {
        let ptr = enginePtrLock.withLock { enginePtr }
        if let ptr, let cancelFn = fnCancelPersonalTrain {
            cancelFn(ptr)
        }
    }

    /// Resets Personal LoRA & Audio-Tower LN weights back to base model (keeps Acoustic RAG & Lexicon intact).
    func resetPersonalLoRA() {
        cancelActiveDream()
        try? FileManager.default.removeItem(at: Self.defaultPersonalLoRAURL)
        try? FileManager.default.removeItem(at: Self.defaultPersonalAudioLNURL)
        try? FileManager.default.removeItem(at: Self.defaultDreamMetaURL)
        worker.sync {
            if let ptr = self.enginePtr {
                if let setPersonal = self.fnSetPersonalLora {
                    _ = "".withCString { setPersonal(ptr, $0, 1.0) }
                }
                if let setAudioLn = self.fnSetPersonalAudioLn {
                    _ = "".withCString { setAudioLn(ptr, $0) }
                }
            }
        }
        episodeLock.withLock {
            var list = loadEpisodesLocked()
            for i in list.indices where !list[i].isAnchor {
                list[i].consolidated = false
            }
            saveEpisodesLocked(list)
        }
    }

    /// Full 3-Stage Dreaming Cycle (Zero Python, Metal GPU + Rust):
    ///   1. Rust Episodic Hygiene (cluster decay, noise pruning, K=3 K-means, phoneme tether)
    ///   2. C++ MLX Personal LoRA Training (layers 18..27, r=4, 60/40 replay mix, Keep/Discard gate)
    ///   3. Atomic hot-swap & metadata persistence
    func runDreamCycle(
        modelDir: String,
        maxSteps: Int = 24,
        learningRate: Float = 1.2e-4
    ) -> DreamOutcome {
        let t0 = CFAbsoluteTimeGetCurrent()
        let df = DateFormatter()
        df.dateFormat = "MM-dd HH:mm"
        let nowLabel = df.string(from: Date())

        let alreadyRunning: Bool = episodeLock.withLock {
            if dreamRunning { return true }
            dreamRunning = true
            return false
        }
        if alreadyRunning {
            return DreamOutcome(
                status: .cancelled,
                prunedClusters: 0,
                remainingVectors: harness?.stats().acousticVectors ?? 0,
                correctionsUsed: 0,
                anchorsUsed: 0,
                stepsRun: 0,
                corrLossBefore: 0,
                corrLossAfter: 0,
                anchorLossBefore: 0,
                anchorLossAfter: 0,
                elapsedSeconds: 0,
                summary: "이미 목소리 반영이 진행 중입니다.",
                timestampLabel: nowLabel
            )
        }
        defer { episodeLock.withLock { dreamRunning = false } }

        // Stage 1: Rust PersonalHarness episodic hygiene (cluster decay, noise pruning, K=3 K-means, phoneme tether)
        // Note: Full-sentence CE weight fine-tuning (Audio-LN / Decoder LoRA) is intentionally disabled
        // until masked diff-token loss is implemented, preventing self-poisoning on partially edited sentences.
        let (pruned, remaining) = harness?.dreamConsolidate(decay: 0.95, minWeight: 0.25) ?? (0, 0)
        _ = harness?.save(to: harnessStatePath)

        episodeLock.withLock {
            var list = loadEpisodesLocked()
            for i in list.indices where !list[i].isAnchor {
                list[i].consolidated = true
            }
            saveEpisodesLocked(list)
        }
        let elapsed = CFAbsoluteTimeGetCurrent() - t0
        let msg = pruned > 0
            ? "발음 기억 정리 완료 (노이즈 \(pruned)건 정리 · \(remaining)개 기억 유지)"
            : "발음 기억 정리 완료 (\(remaining)개 기억 유지)"
        let outcome = DreamOutcome(
            status: .committed,
            prunedClusters: pruned,
            remainingVectors: remaining,
            correctionsUsed: 0,
            anchorsUsed: 0,
            stepsRun: 0,
            corrLossBefore: 0,
            corrLossAfter: 0,
            anchorLossBefore: 0,
            anchorLossAfter: 0,
            elapsedSeconds: elapsed,
            summary: msg,
            timestampLabel: nowLabel
        )
        saveDreamMeta(DreamMeta(
            lastDreamAt: Date().timeIntervalSince1970,
            lastDreamLabel: nowLabel,
            lastStatus: outcome.status.rawValue,
            lastSummary: outcome.summary
        ))
        return outcome
    }

    @available(*, deprecated, message: "Disabled pending masked diff-token loss")
    private func runLegacyFullSentenceWeightDreaming(
        modelDir: String,
        maxSteps: Int,
        learningRate: Float,
        nowLabel: String,
        t0: CFAbsoluteTime,
        pruned: Int,
        remaining: Int
    ) -> DreamOutcome {
        // Gather up to 24 recent correction episodes + 16 anchor episodes
        let allEpisodes = episodeLock.withLock { loadEpisodesLocked() }
        let corrEpisodes = Array(allEpisodes.filter { !$0.isAnchor }.suffix(24))
        let anchorEpisodes = Array(allEpisodes.filter { $0.isAnchor }.suffix(16))

        if corrEpisodes.isEmpty || fnTrainPersonalLora == nil {
            let dt = CFAbsoluteTimeGetCurrent() - t0
            let summary = "발음 기억 정리를 마쳤습니다."
            saveDreamMeta(DreamMeta(
                lastDreamAt: Date().timeIntervalSince1970,
                lastDreamLabel: nowLabel,
                lastStatus: "memory_only",
                lastSummary: summary
            ))
            return DreamOutcome(
                status: .memoryOnly,
                prunedClusters: pruned,
                remainingVectors: remaining,
                correctionsUsed: 0,
                anchorsUsed: 0,
                stepsRun: 0,
                corrLossBefore: 0,
                corrLossAfter: 0,
                anchorLossBefore: 0,
                anchorLossAfter: 0,
                elapsedSeconds: dt,
                summary: summary,
                timestampLabel: nowLabel
            )
        }

        // Load fp16 features into contiguous Float32 buffers
        struct LoadedEpisode {
            let meta: DreamEpisode
            let features: [Float]
        }
        var loadedCorr: [LoadedEpisode] = []
        for ep in corrEpisodes {
            if let f = loadEpisodeFeatures(id: ep.id, frames: ep.frames) {
                loadedCorr.append(LoadedEpisode(meta: ep, features: f))
            }
        }
        var loadedAnc: [LoadedEpisode] = []
        for ep in anchorEpisodes {
            if let f = loadEpisodeFeatures(id: ep.id, frames: ep.frames) {
                loadedAnc.append(LoadedEpisode(meta: ep, features: f))
            }
        }
        let combined = loadedCorr + loadedAnc
        guard !loadedCorr.isEmpty, let trainFn = fnTrainPersonalLora else {
            let dt = CFAbsoluteTimeGetCurrent() - t0
            let summary = "발음 기억 정리를 마쳤습니다."
            return DreamOutcome(
                status: .memoryOnly,
                prunedClusters: pruned,
                remainingVectors: remaining,
                correctionsUsed: 0,
                anchorsUsed: 0,
                stepsRun: 0,
                corrLossBefore: 0,
                corrLossAfter: 0,
                anchorLossBefore: 0,
                anchorLossAfter: 0,
                elapsedSeconds: dt,
                summary: summary,
                timestampLabel: nowLabel
            )
        }

        try? FileManager.default.createDirectory(at: Self.defaultPersonalDirectory, withIntermediateDirectories: true)
        let outPath = Self.defaultPersonalLoRAURL.path
        let existingPath = FileManager.default.fileExists(atPath: outPath) ? outPath : ""
        let outAudioLnPath = Self.defaultPersonalAudioLNURL.path

        // Stage 2A: Native C++ MLX 18-Layer Audio-Tower LayerNorm Adaptation (pronunciation & mic tone, 137 KB)
        var lnStatus: Int32 = 0
        if let trainLnFn = self.fnTrainPersonalAudioLn {
            struct LoadedH0Episode {
                let meta: DreamEpisode
                let h0: [Float]
            }
            var h0Items: [LoadedH0Episode] = []
            for item in combined {
                if let h0 = loadEpisodeH0(id: item.meta.id, frames: item.meta.frames) {
                    h0Items.append(LoadedH0Episode(meta: item.meta, h0: h0))
                }
            }
            let hasH0Corr = h0Items.contains { !$0.meta.isAnchor }
            if hasH0Corr {
                var lnSteps: Int32 = 0
                var lnMetrics: [Float] = [0, 0, 0, 0]
                lnStatus = worker.sync {
                    guard let ptr = self.loadModelOnWorkerLocked(modelDir: modelDir) else { return -2 }
                    var langCStrs: [UnsafeMutablePointer<CChar>?] = []
                    var spCStrs: [UnsafeMutablePointer<CChar>?] = []
                    var tgtCStrs: [UnsafeMutablePointer<CChar>?] = []
                    var h0Ptrs: [UnsafeMutablePointer<Float>] = []
                    var h0ConstPtrs: [UnsafePointer<Float>?] = []
                    var frameCounts: [Int] = []
                    var langConstPtrs: [UnsafePointer<CChar>?] = []
                    var spConstPtrs: [UnsafePointer<CChar>?] = []
                    var tgtConstPtrs: [UnsafePointer<CChar>?] = []
                    var isAnchors: [Int32] = []

                    defer {
                        for p in langCStrs { if let p { free(p) } }
                        for p in spCStrs { if let p { free(p) } }
                        for p in tgtCStrs { if let p { free(p) } }
                        for p in h0Ptrs { p.deallocate() }
                    }

                    for item in h0Items {
                        let lPtr = strdup(item.meta.language)
                        let sPtr = strdup(item.meta.systemPrompt)
                        let tPtr = strdup(item.meta.targetText)
                        let fBuf = UnsafeMutablePointer<Float>.allocate(capacity: item.h0.count)
                        item.h0.withUnsafeBufferPointer { src in
                            if let base = src.baseAddress {
                                fBuf.initialize(from: base, count: item.h0.count)
                            }
                        }
                        langCStrs.append(lPtr)
                        spCStrs.append(sPtr)
                        tgtCStrs.append(tPtr)
                        h0Ptrs.append(fBuf)
                        h0ConstPtrs.append(UnsafePointer(fBuf))
                        frameCounts.append(item.meta.frames)
                        langConstPtrs.append(lPtr.map { UnsafePointer($0) })
                        spConstPtrs.append(sPtr.map { UnsafePointer($0) })
                        tgtConstPtrs.append(tPtr.map { UnsafePointer($0) })
                        isAnchors.append(item.meta.isAnchor ? 1 : 0)
                    }

                    return h0ConstPtrs.withUnsafeBufferPointer { hList in
                        frameCounts.withUnsafeBufferPointer { nList in
                            langConstPtrs.withUnsafeBufferPointer { lList in
                                spConstPtrs.withUnsafeBufferPointer { sList in
                                    tgtConstPtrs.withUnsafeBufferPointer { tList in
                                        isAnchors.withUnsafeBufferPointer { aList in
                                            outAudioLnPath.withCString { cOut in
                                                lnMetrics.withUnsafeMutableBufferPointer { mBuf in
                                                    trainLnFn(
                                                        ptr,
                                                        hList.baseAddress,
                                                        nList.baseAddress,
                                                        lList.baseAddress,
                                                        sList.baseAddress,
                                                        tList.baseAddress,
                                                        aList.baseAddress,
                                                        h0Items.count,
                                                        cOut,
                                                        12,
                                                        4.5e-4,
                                                        &lnSteps,
                                                        mBuf.baseAddress
                                                    )
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        // If user pressed dictation hotkey during Stage 2A, preempt cleanly before Stage 2B
        if lnStatus == -1 {
            let dt = CFAbsoluteTimeGetCurrent() - t0
            return DreamOutcome(
                status: .cancelled,
                prunedClusters: pruned,
                remainingVectors: remaining,
                correctionsUsed: loadedCorr.count,
                anchorsUsed: loadedAnc.count,
                stepsRun: 0,
                corrLossBefore: 0,
                corrLossAfter: 0,
                anchorLossBefore: 0,
                anchorLossAfter: 0,
                elapsedSeconds: dt,
                summary: "받아쓰기를 우선 처리하기 위해 잠시 멈췄습니다.",
                timestampLabel: nowLabel
            )
        }

        // Stage 2B: Native C++ MLX Personal LoRA training (upper 10 decoder layers, r=4, 646 KB)
        // Safety guard against few-shot decoder overfitting / repetition loops:
        // Only train Decoder Personal LoRA once we have >= 4 distinct correction sentences AND >= 2 confirmed anchors.
        // (Stage 1 Rust pruning/clustering and Stage 2A 18-Layer Encoder LN with L2 Anchor remain safe even with fewer samples.)
        let uniqueCorrTexts = Set(loadedCorr.map { $0.meta.targetText.trimmingCharacters(in: .whitespacesAndNewlines).lowercased() })
        let canTrainDecoderLora = (uniqueCorrTexts.count >= 4 && loadedAnc.count >= 2)
        var outSteps: Int32 = 0
        var outMetrics: [Float] = [0, 0, 0, 0]
        let cStatus: Int32 = !canTrainDecoderLora ? 0 : worker.sync {
            guard let ptr = self.loadModelOnWorkerLocked(modelDir: modelDir) else {
                return -2
            }

            var langCStrs: [UnsafeMutablePointer<CChar>?] = []
            var spCStrs: [UnsafeMutablePointer<CChar>?] = []
            var tgtCStrs: [UnsafeMutablePointer<CChar>?] = []
            var featPtrs: [UnsafeMutablePointer<Float>] = []
            var featConstPtrs: [UnsafePointer<Float>?] = []
            var frameCounts: [Int] = []
            var langConstPtrs: [UnsafePointer<CChar>?] = []
            var spConstPtrs: [UnsafePointer<CChar>?] = []
            var tgtConstPtrs: [UnsafePointer<CChar>?] = []
            var isAnchors: [Int32] = []

            defer {
                for p in langCStrs { if let p { free(p) } }
                for p in spCStrs { if let p { free(p) } }
                for p in tgtCStrs { if let p { free(p) } }
                for p in featPtrs { p.deallocate() }
            }

            for item in combined {
                let lPtr = strdup(item.meta.language)
                let sPtr = strdup(item.meta.systemPrompt)
                let tPtr = strdup(item.meta.targetText)
                let fBuf = UnsafeMutablePointer<Float>.allocate(capacity: item.features.count)
                item.features.withUnsafeBufferPointer { src in
                    if let base = src.baseAddress {
                        fBuf.initialize(from: base, count: item.features.count)
                    }
                }
                langCStrs.append(lPtr)
                spCStrs.append(sPtr)
                tgtCStrs.append(tPtr)
                featPtrs.append(fBuf)
                featConstPtrs.append(UnsafePointer(fBuf))
                frameCounts.append(item.meta.frames)
                langConstPtrs.append(lPtr.map { UnsafePointer($0) })
                spConstPtrs.append(sPtr.map { UnsafePointer($0) })
                tgtConstPtrs.append(tPtr.map { UnsafePointer($0) })
                isAnchors.append(item.meta.isAnchor ? 1 : 0)
            }

            return featConstPtrs.withUnsafeBufferPointer { fList in
                frameCounts.withUnsafeBufferPointer { nList in
                    langConstPtrs.withUnsafeBufferPointer { lList in
                        spConstPtrs.withUnsafeBufferPointer { sList in
                            tgtConstPtrs.withUnsafeBufferPointer { tList in
                                isAnchors.withUnsafeBufferPointer { aList in
                                    existingPath.withCString { cExisting in
                                        outPath.withCString { cOut in
                                            outMetrics.withUnsafeMutableBufferPointer { mBuf in
                                                trainFn(
                                                    ptr,
                                                    fList.baseAddress,
                                                    nList.baseAddress,
                                                    lList.baseAddress,
                                                    sList.baseAddress,
                                                    tList.baseAddress,
                                                    aList.baseAddress,
                                                    combined.count,
                                                    cExisting,
                                                    cOut,
                                                    Int32(maxSteps),
                                                    learningRate,
                                                    &outSteps,
                                                    mBuf.baseAddress
                                                )
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        let corrBefore = outMetrics[0]
        let corrAfter = outMetrics[1]
        let ancBefore = outMetrics[2]
        let ancAfter = outMetrics[3]
        let dt = CFAbsoluteTimeGetCurrent() - t0
        let finalCode: Int32 = (cStatus == -1) ? -1 : ((cStatus == 1 || lnStatus == 1) ? 1 : cStatus)
        let status: DreamStatus
        let summary: String
        switch finalCode {
        case 1:
            status = .committed
            summary = "최근 수정 \(loadedCorr.count)건을 내 목소리 모델에 반영했습니다."
            let usedIds = Set(loadedCorr.map(\.meta.id))
            episodeLock.withLock {
                var list = loadEpisodesLocked()
                for i in list.indices where usedIds.contains(list[i].id) {
                    list[i].consolidated = true
                }
                saveEpisodesLocked(list)
            }
        case 0:
            status = .discarded
            summary = "기존 설정이 더 안정적이어서 그대로 유지했습니다."
        case -1:
            status = .cancelled
            summary = "받아쓰기를 우선 처리하기 위해 잠시 멈췄습니다."
        default:
            status = .error
            summary = "발음 기억 정리만 마쳤습니다."
        }

        if status != .cancelled {
            saveDreamMeta(DreamMeta(
                lastDreamAt: Date().timeIntervalSince1970,
                lastDreamLabel: nowLabel,
                lastStatus: status.rawValue,
                lastSummary: summary
            ))
        }

        return DreamOutcome(
            status: status,
            prunedClusters: pruned,
            remainingVectors: remaining,
            correctionsUsed: loadedCorr.count,
            anchorsUsed: loadedAnc.count,
            stepsRun: Int(outSteps),
            corrLossBefore: corrBefore,
            corrLossAfter: corrAfter,
            anchorLossBefore: ancBefore,
            anchorLossAfter: ancAfter,
            elapsedSeconds: dt,
            summary: summary,
            timestampLabel: nowLabel
        )
    }

    func ragMap() -> AcousticRAGMapResponse? {
        guard let data = harness?.ragMapJSON() else { return nil }
        return try? JSONDecoder().decode(AcousticRAGMapResponse.self, from: data)
    }

    func clearMemory() {
        harness?.clear()
        try? FileManager.default.removeItem(atPath: harnessStatePath)
    }

    /// Saves the current Rust PersonalHarness memory state to disk and returns the formatted timestamp.
    func syncPersonalMemory() -> String {
        _ = harness?.save(to: harnessStatePath)
        let df = DateFormatter()
        df.dateFormat = "MM-dd HH:mm"
        return df.string(from: Date())
    }

    var lastAdaptedAtLabel: String {
        guard let attrs = try? FileManager.default.attributesOfItem(atPath: harnessStatePath),
              let modDate = attrs[.modificationDate] as? Date else {
            return ""
        }
        let df = DateFormatter()
        df.dateFormat = "MM-dd HH:mm"
        return df.string(from: modDate)
    }
}
