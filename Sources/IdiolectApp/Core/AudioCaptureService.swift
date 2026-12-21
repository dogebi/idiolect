import AudioToolbox
@preconcurrency import AVFoundation
import CoreAudio
import Foundation
import OSLog

private let audioLogger = Logger(subsystem: "com.leejongmin.idiolect", category: "audio")

final class AudioSampleAccumulator: @unchecked Sendable {
    private let lock = NSLock()
    private var samples: [Float] = []
    private var isBuffering = false

    func reset() {
        lock.withLock {
            samples.removeAll(keepingCapacity: true)
            isBuffering = true
        }
    }

    func append(_ newSamples: [Float]) {
        lock.withLock {
            guard isBuffering else { return }
            if samples.count + newSamples.count <= 16000 * 120 {
                samples.append(contentsOf: newSamples)
            }
        }
    }

    func snapshot(from startIndex: Int) -> (samples: [Float], totalCount: Int) {
        lock.withLock {
            let total = samples.count
            guard startIndex >= 0, startIndex < total else {
                return ([], total)
            }
            return (Array(samples[startIndex..<total]), total)
        }
    }

    func stopAndDrain() -> [Float] {
        lock.withLock {
            isBuffering = false
            let out = samples
            samples.removeAll(keepingCapacity: false)
            return out
        }
    }

    func cancel() {
        lock.withLock {
            isBuffering = false
            samples.removeAll(keepingCapacity: false)
        }
    }
}

private final class SystemAudioReferenceTap: @unchecked Sendable {
    private let lock = NSLock()
    private let tapQueue = DispatchQueue(label: "com.idiolect.audio.systap", qos: .userInteractive)

    private var tapID: AudioObjectID = AudioObjectID(kAudioObjectUnknown)
    private var aggregateDeviceID: AudioObjectID = AudioObjectID(kAudioObjectUnknown)
    private var ioProcID: AudioDeviceIOProcID?
    private var sourceSampleRate: Double = 48000.0
    private var resamplePhase: Double = 0.0
    private var ringBuffer: [Float] = []
    private let maxRingSamples = 16000 // 1.0s at 16kHz
    private(set) var isActive: Bool = false
    private(set) var hasObservedNonZeroSignal: Bool = false

    func start() {
        stop()

        guard #available(macOS 14.2, *) else {
            audioLogger.info("SystemAudioReferenceTap requires macOS 14.2+")
            return
        }

        let desc = CATapDescription()
        desc.name = "Idiolect System Reference"
        let tapUUID = UUID()
        desc.uuid = tapUUID
        desc.isMono = true
        desc.isMixdown = true
        desc.isExclusive = true // Include all processes except `processes` (empty -> global system tap)
        desc.isPrivate = true
        desc.muteBehavior = .unmuted

        var createdTapID = AudioObjectID(kAudioObjectUnknown)
        let tapStatus = AudioHardwareCreateProcessTap(desc, &createdTapID)
        guard tapStatus == noErr, createdTapID != AudioObjectID(kAudioObjectUnknown) else {
            audioLogger.warning("AudioHardwareCreateProcessTap failed: status=\(tapStatus)")
            return
        }

        // Query tap ASBD for exact sample rate
        var formatAddr = AudioObjectPropertyAddress(
            mSelector: kAudioTapPropertyFormat,
            mScope: kAudioObjectPropertyScopeGlobal,
            mElement: kAudioObjectPropertyElementMain
        )
        var asbd = AudioStreamBasicDescription()
        var asbdSize = UInt32(MemoryLayout<AudioStreamBasicDescription>.size)
        var detectedRate = 48000.0
        if AudioObjectGetPropertyData(createdTapID, &formatAddr, 0, nil, &asbdSize, &asbd) == noErr,
           asbd.mSampleRate > 0 {
            detectedRate = asbd.mSampleRate
        }

        let aggUID = "com.leejongmin.idiolect.tap.\(UUID().uuidString)"
        let aggDesc: [String: Any] = [
            kAudioAggregateDeviceNameKey: "Idiolect System Reference",
            kAudioAggregateDeviceUIDKey: aggUID,
            kAudioAggregateDeviceIsPrivateKey: true,
            kAudioAggregateDeviceTapListKey: [
                [
                    kAudioSubTapUIDKey: tapUUID.uuidString,
                    kAudioSubTapDriftCompensationKey: true
                ]
            ],
            kAudioAggregateDeviceTapAutoStartKey: true
        ]

        var createdAggID = AudioObjectID(kAudioObjectUnknown)
        let aggStatus = AudioHardwareCreateAggregateDevice(aggDesc as CFDictionary, &createdAggID)
        guard aggStatus == noErr, createdAggID != AudioObjectID(kAudioObjectUnknown) else {
            audioLogger.warning("AudioHardwareCreateAggregateDevice failed: status=\(aggStatus)")
            AudioHardwareDestroyProcessTap(createdTapID)
            return
        }

        lock.withLock {
            self.tapID = createdTapID
            self.aggregateDeviceID = createdAggID
            self.sourceSampleRate = detectedRate
            self.resamplePhase = 0.0
            self.ringBuffer.removeAll(keepingCapacity: true)
            self.hasObservedNonZeroSignal = false
        }

        var procID: AudioDeviceIOProcID?
        let procStatus = AudioDeviceCreateIOProcIDWithBlock(&procID, createdAggID, tapQueue) { [weak self] _, inInputData, _, _, _ in
            self?.handleTapAudio(inInputData)
        }
        guard procStatus == noErr, let validProcID = procID else {
            audioLogger.warning("AudioDeviceCreateIOProcIDWithBlock failed: status=\(procStatus)")
            _ = AudioHardwareDestroyAggregateDevice(createdAggID)
            AudioHardwareDestroyProcessTap(createdTapID)
            lock.withLock {
                self.tapID = AudioObjectID(kAudioObjectUnknown)
                self.aggregateDeviceID = AudioObjectID(kAudioObjectUnknown)
            }
            return
        }

        let startStatus = AudioDeviceStart(createdAggID, validProcID)
        guard startStatus == noErr else {
            audioLogger.warning("AudioDeviceStart failed: status=\(startStatus)")
            _ = AudioDeviceDestroyIOProcID(createdAggID, validProcID)
            _ = AudioHardwareDestroyAggregateDevice(createdAggID)
            AudioHardwareDestroyProcessTap(createdTapID)
            lock.withLock {
                self.tapID = AudioObjectID(kAudioObjectUnknown)
                self.aggregateDeviceID = AudioObjectID(kAudioObjectUnknown)
                self.ioProcID = nil
            }
            return
        }

        lock.withLock {
            self.ioProcID = validProcID
            self.isActive = true
        }
        audioLogger.info("SystemAudioReferenceTap started (unmuted, rate=\(detectedRate))")
    }

    func drain(count: Int) -> [Float] {
        guard count > 0 else { return [] }
        return lock.withLock {
            // Trim excess backlog if tap got slightly ahead so AEC reference stays time-aligned
            if ringBuffer.count > count + 1600 {
                let dropCount = ringBuffer.count - (count + 800)
                ringBuffer.removeFirst(dropCount)
            }

            if ringBuffer.isEmpty {
                return [Float](repeating: 0.0, count: count)
            }

            let avail = ringBuffer.count
            if avail >= count {
                let out = Array(ringBuffer.prefix(count))
                ringBuffer.removeFirst(count)
                return out
            } else {
                var out = [Float](repeating: 0.0, count: count)
                let offset = count - avail
                for i in 0..<avail {
                    out[offset + i] = ringBuffer[i]
                }
                ringBuffer.removeAll(keepingCapacity: true)
                return out
            }
        }
    }

    func stop() {
        let (agg, proc, tap) = lock.withLock { () -> (AudioObjectID, AudioDeviceIOProcID?, AudioObjectID) in
            let a = aggregateDeviceID
            let p = ioProcID
            let t = tapID
            aggregateDeviceID = AudioObjectID(kAudioObjectUnknown)
            ioProcID = nil
            tapID = AudioObjectID(kAudioObjectUnknown)
            isActive = false
            ringBuffer.removeAll(keepingCapacity: false)
            return (a, p, t)
        }

        if let p = proc, agg != AudioObjectID(kAudioObjectUnknown) {
            _ = AudioDeviceStop(agg, p)
            _ = AudioDeviceDestroyIOProcID(agg, p)
        }
        if agg != AudioObjectID(kAudioObjectUnknown) {
            _ = AudioHardwareDestroyAggregateDevice(agg)
        }
        if #available(macOS 14.2, *), tap != AudioObjectID(kAudioObjectUnknown) {
            AudioHardwareDestroyProcessTap(tap)
        }
    }

    private func handleTapAudio(_ bufferListPtr: UnsafePointer<AudioBufferList>) {
        let abl = UnsafeMutableAudioBufferListPointer(UnsafeMutablePointer(mutating: bufferListPtr))
        guard !abl.isEmpty else { return }

        var monoFrames: [Float] = []
        if abl.count == 1 {
            let buf = abl[0]
            let channels = max(1, Int(buf.mNumberChannels))
            let totalFloats = Int(buf.mDataByteSize) / MemoryLayout<Float>.size
            guard totalFloats > 0, let rawPtr = buf.mData?.assumingMemoryBound(to: Float.self) else { return }
            let frameCount = totalFloats / channels
            guard frameCount > 0 else { return }
            monoFrames.reserveCapacity(frameCount)
            if channels == 1 {
                monoFrames.append(contentsOf: UnsafeBufferPointer(start: rawPtr, count: frameCount))
            } else {
                let invCh = 1.0 / Float(channels)
                for f in 0..<frameCount {
                    var sum: Float = 0
                    let base = f * channels
                    for c in 0..<channels {
                        sum += rawPtr[base + c]
                    }
                    monoFrames.append(sum * invCh)
                }
            }
        } else {
            let firstBuf = abl[0]
            let frameCount = Int(firstBuf.mDataByteSize) / MemoryLayout<Float>.size
            guard frameCount > 0 else { return }
            monoFrames = [Float](repeating: 0, count: frameCount)
            let invCh = 1.0 / Float(abl.count)
            for buf in abl {
                let count = min(frameCount, Int(buf.mDataByteSize) / MemoryLayout<Float>.size)
                guard count > 0, let ptr = buf.mData?.assumingMemoryBound(to: Float.self) else { continue }
                for f in 0..<count {
                    monoFrames[f] += ptr[f] * invCh
                }
            }
        }

        guard !monoFrames.isEmpty else { return }
        let nonZero = monoFrames.contains { abs($0) > 1e-5 }

        lock.withLock {
            if nonZero {
                hasObservedNonZeroSignal = true
            }
            let rateRatio = sourceSampleRate / 16000.0
            if abs(rateRatio - 1.0) < 0.001 {
                ringBuffer.append(contentsOf: monoFrames)
            } else {
                var pos = resamplePhase
                let srcCount = monoFrames.count
                while Int(pos) < srcCount - 1 {
                    let i0 = Int(pos)
                    let frac = Float(pos - Double(i0))
                    let sample = monoFrames[i0] * (1.0 - frac) + monoFrames[i0 + 1] * frac
                    ringBuffer.append(sample)
                    pos += rateRatio
                }
                resamplePhase = pos - Double(srcCount)
                if resamplePhase < 0 {
                    resamplePhase = 0
                }
            }

            if ringBuffer.count > maxRingSamples {
                ringBuffer.removeFirst(ringBuffer.count - maxRingSamples)
            }
        }
    }
}

final class AudioCaptureService: @unchecked Sendable {
    private let accumulator = AudioSampleAccumulator()
    private let lifecycleQueue = DispatchQueue(label: "com.idiolect.audio.lifecycle", qos: .userInteractive)
    private let ioQueue = DispatchQueue(label: "com.idiolect.audio.mic_io", qos: .userInteractive)
    private let systemTap = SystemAudioReferenceTap()
    private let aec = RustAecHandle()
    private let denoiser = RustDenoiseHandle()
    private let targetFormat = AVAudioFormat(
        commonFormat: .pcmFormatFloat32,
        sampleRate: 16000,
        channels: 1,
        interleaved: false
    )!

    private let stateLock = NSLock()
    private var isRunning = false
    private var sessionToken: UInt64 = 0
    private var lastLevelEmitNs: UInt64 = 0
    private var speakerAecEnabledPref: Bool = true
    private var bufferHandler: (@Sendable (AVAudioPCMBuffer) -> Void)?
    private var levelHandler: (@Sendable ([Float]) -> Void)?

    // Pure CoreAudio HAL capture state (zero AVAudioEngine / AUHAL duplex mismatch)
    private var captureDeviceID: AudioDeviceID = AudioDeviceID(kAudioObjectUnknown)
    private var micIOProcID: AudioDeviceIOProcID?
    private var micSourceSampleRate: Double = 48000.0
    private var micResamplePhase: Double = 0.0

    var hasObservedSystemAudioReference: Bool {
        systemTap.hasObservedNonZeroSignal
    }

    deinit {
        lifecycleQueue.sync {
            stopCaptureOnLifecycleQueue()
        }
    }

    func hasMicrophonePermission() -> Bool {
        AVCaptureDevice.authorizationStatus(for: .audio) == .authorized
    }

    func requestMicrophonePermission() async -> Bool {
        await withCheckedContinuation { cont in
            AVCaptureDevice.requestAccess(for: .audio) { granted in
                cont.resume(returning: granted)
            }
        }
    }

    func setSpeakerAecEnabled(_ enabled: Bool) {
        stateLock.withLock {
            speakerAecEnabledPref = enabled
        }
    }

    func startCaptureAsync(
        onAudioBuffer: @escaping @Sendable (AVAudioPCMBuffer) -> Void,
        onLevels: @escaping @Sendable ([Float]) -> Void
    ) async throws {
        let token = stateLock.withLock { () -> UInt64 in
            sessionToken &+= 1
            return sessionToken
        }

        try await withCheckedThrowingContinuation { (cont: CheckedContinuation<Void, Error>) in
            lifecycleQueue.async { [weak self] in
                guard let self else {
                    cont.resume()
                    return
                }
                let stillValid = self.stateLock.withLock { self.sessionToken == token }
                guard stillValid else {
                    cont.resume()
                    return
                }
                do {
                    try self.startCaptureOnLifecycleQueue(
                        token: token,
                        onAudioBuffer: onAudioBuffer,
                        onLevels: onLevels
                    )
                    cont.resume()
                } catch {
                    cont.resume(throwing: error)
                }
            }
        }
    }

    func startCapture(
        onAudioBuffer: @escaping @Sendable (AVAudioPCMBuffer) -> Void,
        onLevels: @escaping @Sendable ([Float]) -> Void
    ) throws {
        let token = stateLock.withLock { () -> UInt64 in
            sessionToken &+= 1
            return sessionToken
        }
        try lifecycleQueue.sync {
            try startCaptureOnLifecycleQueue(
                token: token,
                onAudioBuffer: onAudioBuffer,
                onLevels: onLevels
            )
        }
    }

    private func startCaptureOnLifecycleQueue(
        token: UInt64,
        onAudioBuffer: @escaping @Sendable (AVAudioPCMBuffer) -> Void,
        onLevels: @escaping @Sendable ([Float]) -> Void
    ) throws {
        stopCaptureOnLifecycleQueue()

        let stillValidBeforeSetup = stateLock.withLock { sessionToken == token }
        guard stillValidBeforeSetup else { return }

        accumulator.reset()
        aec?.reset()
        denoiser?.reset()
        let wantAec = stateLock.withLock { () -> Bool in
            bufferHandler = onAudioBuffer
            levelHandler = onLevels
            lastLevelEmitNs = 0
            return speakerAecEnabledPref
        }

        let defaultInputID = Self.defaultAudioDevice(isInput: true)
        let defaultOutputID = Self.defaultAudioDevice(isInput: false)
        let isInputBluetooth = defaultInputID.map(Self.isBluetoothDevice) ?? false
        let isOutputBluetooth = defaultOutputID.map(Self.isBluetoothDevice) ?? false

        // Protect Bluetooth headphone A2DP stereo music quality:
        // Never open a Bluetooth headset's HFP mono mic if Built-in MacBook Mic is available.
        let selectedDeviceID: AudioDeviceID
        if isInputBluetooth, let builtInMic = Self.findBuiltInInputDevice() {
            selectedDeviceID = builtInMic
            audioLogger.info("Bluetooth stereo protection active: capturing directly from Built-in Mic (deviceID=\(builtInMic))")
        } else if let defIn = defaultInputID {
            selectedDeviceID = defIn
        } else if let builtInMic = Self.findBuiltInInputDevice() {
            selectedDeviceID = builtInMic
        } else {
            throw NSError(
                domain: "Idiolect.Audio",
                code: -1,
                userInfo: [NSLocalizedDescriptionKey: "사용 가능한 마이크 장치를 찾을 수 없습니다."]
            )
        }

        let sampleRate = Self.nominalSampleRate(of: selectedDeviceID) ?? 48000.0
        guard sampleRate > 0 else {
            throw NSError(
                domain: "Idiolect.Audio",
                code: -2,
                userInfo: [NSLocalizedDescriptionKey: "마이크 샘플레이트를 확인할 수 없습니다."]
            )
        }

        // Only run speaker echo tap when audio is NOT playing through Bluetooth headphones
        if wantAec && aec != nil && !isOutputBluetooth {
            systemTap.start()
        }

        self.captureDeviceID = selectedDeviceID
        self.micSourceSampleRate = sampleRate
        self.micResamplePhase = 0.0

        audioLogger.info("Starting CoreAudio HAL capture: deviceID=\(selectedDeviceID), rate=\(sampleRate), btIn=\(isInputBluetooth), btOut=\(isOutputBluetooth), tapActive=\(self.systemTap.isActive)")

        var createdProcID: AudioDeviceIOProcID?
        let createStatus = AudioDeviceCreateIOProcIDWithBlock(&createdProcID, selectedDeviceID, ioQueue) { [weak self] _, inInputData, _, _, _ in
            self?.handleMicInputBufferList(inInputData)
        }

        guard createStatus == noErr, let procID = createdProcID else {
            stopCaptureOnLifecycleQueue()
            throw NSError(
                domain: NSOSStatusErrorDomain,
                code: Int(createStatus),
                userInfo: [NSLocalizedDescriptionKey: "마이크 IOProc 생성 실패 (OSStatus \(createStatus))"]
            )
        }
        self.micIOProcID = procID

        let stillValidBeforeStart = stateLock.withLock { sessionToken == token }
        guard stillValidBeforeStart else {
            stopCaptureOnLifecycleQueue()
            return
        }

        let startStatus = AudioDeviceStart(selectedDeviceID, procID)
        guard startStatus == noErr else {
            stopCaptureOnLifecycleQueue()
            throw NSError(
                domain: NSOSStatusErrorDomain,
                code: Int(startStatus),
                userInfo: [NSLocalizedDescriptionKey: "마이크 캡처 시작 실패 (OSStatus \(startStatus))"]
            )
        }

        stateLock.withLock { isRunning = true }
    }

    private func handleMicInputBufferList(_ inputDataPtr: UnsafePointer<AudioBufferList>) {
        let (bufCb, lvlCb, useAec) = stateLock.withLock {
            (self.bufferHandler, self.levelHandler, self.speakerAecEnabledPref)
        }
        guard bufCb != nil || lvlCb != nil else { return }

        let abl = UnsafeMutableAudioBufferListPointer(UnsafeMutablePointer(mutating: inputDataPtr))
        guard let firstBuf = abl.first,
              let rawPtr = firstBuf.mData,
              firstBuf.mDataByteSize > 0 else {
            return
        }

        let channels = max(1, Int(firstBuf.mNumberChannels))
        let totalFloats = Int(firstBuf.mDataByteSize) / MemoryLayout<Float>.size
        let frameCount = totalFloats / channels
        guard frameCount > 0 else { return }

        let floatPtr = rawPtr.assumingMemoryBound(to: Float.self)
        var monoSrc = [Float](repeating: 0, count: frameCount)

        if channels == 1 && abl.count == 1 {
            for i in 0..<frameCount {
                monoSrc[i] = floatPtr[i]
            }
        } else if channels > 1 {
            let inv = 1.0 / Float(channels)
            for i in 0..<frameCount {
                var sum: Float = 0
                let base = i * channels
                for c in 0..<channels {
                    sum += floatPtr[base + c]
                }
                monoSrc[i] = sum * inv
            }
        } else {
            let bufCount = abl.count
            let inv = 1.0 / Float(bufCount)
            for b in abl {
                guard let bPtr = b.mData else { continue }
                let fPtr = bPtr.assumingMemoryBound(to: Float.self)
                let cnt = min(frameCount, Int(b.mDataByteSize) / MemoryLayout<Float>.size)
                for i in 0..<cnt {
                    monoSrc[i] += fPtr[i] * inv
                }
            }
        }

        // Anti-aliased 3-tap low-pass + linear resample from native mic rate (e.g. 48kHz) -> 16kHz mono
        let ratio = micSourceSampleRate / 16000.0
        var filteredSrc = monoSrc
        if ratio > 1.5 && frameCount >= 3 {
            for i in 1..<(frameCount - 1) {
                filteredSrc[i] = 0.25 * monoSrc[i - 1] + 0.5 * monoSrc[i] + 0.25 * monoSrc[i + 1]
            }
        }
        var mic16k: [Float] = []
        mic16k.reserveCapacity(Int(Double(frameCount) / ratio) + 4)

        var phase = micResamplePhase
        while phase < Double(frameCount) {
            let idx = Int(phase)
            let frac = Float(phase - Double(idx))
            let s0 = filteredSrc[idx]
            let s1 = (idx + 1 < frameCount) ? filteredSrc[idx + 1] : s0
            mic16k.append(s0 + (s1 - s0) * frac)
            phase += ratio
        }
        micResamplePhase = phase - Double(frameCount)
        guard !mic16k.isEmpty else { return }

        // Optional real-time Rust AEC when speaker reference tap is active
        let postAecSlice: [Float]
        if useAec, systemTap.isActive, let aecHandle = aec {
            let refSlice = systemTap.drain(count: mic16k.count)
            let cleaned = aecHandle.process(mic: mic16k, ref: refSlice)
            if cleaned.isEmpty {
                return
            }
            postAecSlice = cleaned
        } else {
            postAecSlice = mic16k
        }

        // Auto-detect background noise suppression (bit-exact bypass in quiet rooms, automatic Wiener + 80Hz HPF when noisy)
        let finalSlice: [Float]
        if let denoiser {
            let denoised = denoiser.process(postAecSlice)
            if denoised.isEmpty {
                return
            }
            finalSlice = denoised
        } else {
            finalSlice = postAecSlice
        }

        accumulator.append(finalSlice)

        // Wrap cleaned 16kHz Float32 PCM into AVAudioPCMBuffer for SpeechAnalyzer
        if let bufCb,
           let outBuf = AVAudioPCMBuffer(pcmFormat: targetFormat, frameCapacity: AVAudioFrameCount(finalSlice.count)),
           let dst = outBuf.floatChannelData?[0] {
            outBuf.frameLength = AVAudioFrameCount(finalSlice.count)
            finalSlice.withUnsafeBufferPointer { src in
                if let base = src.baseAddress {
                    dst.update(from: base, count: finalSlice.count)
                }
            }
            bufCb(outBuf)
        }

        // Throttle 7-bar HUD waveform updates to ~20 Hz (50ms)
        if let lvlCb {
            let nowNs = DispatchTime.now().uptimeNanoseconds
            let shouldEmit = stateLock.withLock { () -> Bool in
                if nowNs >= lastLevelEmitNs + 50_000_000 {
                    lastLevelEmitNs = nowNs
                    return true
                }
                return false
            }
            if shouldEmit {
                lvlCb(Self.compute7BarLevels(finalSlice))
            }
        }
    }

    func snapshotPCM(from startIndex: Int) -> (samples: [Float], totalCount: Int) {
        accumulator.snapshot(from: startIndex)
    }

    func stopAndCollectPCM() -> [Float] {
        stateLock.withLock { sessionToken &+= 1 }
        lifecycleQueue.sync {
            stopCaptureOnLifecycleQueue()
        }
        return accumulator.stopAndDrain()
    }

    func cancelCapture() {
        stateLock.withLock { sessionToken &+= 1 }
        lifecycleQueue.sync {
            stopCaptureOnLifecycleQueue()
        }
        accumulator.cancel()
    }

    private func stopCaptureOnLifecycleQueue() {
        _ = stateLock.withLock {
            let r = isRunning
            isRunning = false
            bufferHandler = nil
            levelHandler = nil
            return r
        }
        if let procID = micIOProcID, captureDeviceID != AudioDeviceID(kAudioObjectUnknown) {
            AudioDeviceStop(captureDeviceID, procID)
            AudioDeviceDestroyIOProcID(captureDeviceID, procID)
        }
        micIOProcID = nil
        captureDeviceID = AudioDeviceID(kAudioObjectUnknown)
        systemTap.stop()
    }

    private static func nominalSampleRate(of deviceID: AudioDeviceID) -> Double? {
        var rate: Float64 = 0
        var size = UInt32(MemoryLayout<Float64>.size)
        var addr = AudioObjectPropertyAddress(
            mSelector: kAudioDevicePropertyNominalSampleRate,
            mScope: kAudioObjectPropertyScopeGlobal,
            mElement: kAudioObjectPropertyElementMain
        )
        let status = AudioObjectGetPropertyData(deviceID, &addr, 0, nil, &size, &rate)
        return (status == noErr && rate > 0) ? rate : nil
    }

    private static func defaultAudioDevice(isInput: Bool) -> AudioDeviceID? {
        var deviceID = AudioDeviceID(kAudioObjectUnknown)
        var size = UInt32(MemoryLayout<AudioDeviceID>.size)
        var addr = AudioObjectPropertyAddress(
            mSelector: isInput ? kAudioHardwarePropertyDefaultInputDevice : kAudioHardwarePropertyDefaultOutputDevice,
            mScope: kAudioObjectPropertyScopeGlobal,
            mElement: kAudioObjectPropertyElementMain
        )
        let status = AudioObjectGetPropertyData(
            AudioObjectID(kAudioObjectSystemObject),
            &addr,
            0,
            nil,
            &size,
            &deviceID
        )
        guard status == noErr, deviceID != AudioDeviceID(kAudioObjectUnknown) else { return nil }
        return deviceID
    }

    private static func transportType(of deviceID: AudioDeviceID) -> UInt32? {
        var transport: UInt32 = 0
        var size = UInt32(MemoryLayout<UInt32>.size)
        var addr = AudioObjectPropertyAddress(
            mSelector: kAudioDevicePropertyTransportType,
            mScope: kAudioObjectPropertyScopeGlobal,
            mElement: kAudioObjectPropertyElementMain
        )
        let status = AudioObjectGetPropertyData(deviceID, &addr, 0, nil, &size, &transport)
        return status == noErr ? transport : nil
    }

    private static func isBluetoothDevice(_ deviceID: AudioDeviceID) -> Bool {
        guard let t = transportType(of: deviceID) else { return false }
        return t == kAudioDeviceTransportTypeBluetooth || t == kAudioDeviceTransportTypeBluetoothLE
    }

    private static func hasInputChannels(_ deviceID: AudioDeviceID) -> Bool {
        var addr = AudioObjectPropertyAddress(
            mSelector: kAudioDevicePropertyStreamConfiguration,
            mScope: kAudioObjectPropertyScopeInput,
            mElement: kAudioObjectPropertyElementMain
        )
        var size: UInt32 = 0
        guard AudioObjectGetPropertyDataSize(deviceID, &addr, 0, nil, &size) == noErr, size > 0 else {
            return false
        }
        let raw = UnsafeMutableRawPointer.allocate(byteCount: Int(size), alignment: MemoryLayout<AudioBufferList>.alignment)
        defer { raw.deallocate() }
        guard AudioObjectGetPropertyData(deviceID, &addr, 0, nil, &size, raw) == noErr else {
            return false
        }
        let listPtr = raw.assumingMemoryBound(to: AudioBufferList.self)
        let buffers = UnsafeMutableAudioBufferListPointer(listPtr)
        return buffers.contains { $0.mNumberChannels > 0 }
    }

    private static func findBuiltInInputDevice() -> AudioDeviceID? {
        var addr = AudioObjectPropertyAddress(
            mSelector: kAudioHardwarePropertyDevices,
            mScope: kAudioObjectPropertyScopeGlobal,
            mElement: kAudioObjectPropertyElementMain
        )
        var size: UInt32 = 0
        guard AudioObjectGetPropertyDataSize(AudioObjectID(kAudioObjectSystemObject), &addr, 0, nil, &size) == noErr,
              size > 0 else { return nil }
        let count = Int(size) / MemoryLayout<AudioDeviceID>.size
        var devices = [AudioDeviceID](repeating: 0, count: count)
        guard AudioObjectGetPropertyData(AudioObjectID(kAudioObjectSystemObject), &addr, 0, nil, &size, &devices) == noErr else {
            return nil
        }
        for dev in devices {
            if transportType(of: dev) == kAudioDeviceTransportTypeBuiltIn && hasInputChannels(dev) {
                return dev
            }
        }
        return nil
    }

    private static func compute7BarLevels(_ samples: [Float]) -> [Float] {
        guard !samples.isEmpty else { return Array(repeating: 0.08, count: 7) }
        let chunk = max(1, samples.count / 7)
        var bars: [Float] = []
        bars.reserveCapacity(7)
        for i in 0..<7 {
            let start = i * chunk
            let end = min(samples.count, start + chunk)
            if start >= end {
                bars.append(0.08)
                continue
            }
            var sumSq: Float = 0
            for j in start..<end {
                let s = samples[j]
                sumSq += s * s
            }
            let rms = sqrt(sumSq / Float(end - start))
            // Map speech RMS (~0.005..0.25) to smooth visual bar height (0.12..1.0)
            let normalized = min(1.0, max(0.12, powf(rms * 6.5, 0.65)))
            bars.append(normalized)
        }
        return bars
    }
}
