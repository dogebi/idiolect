import AppKit
import Carbon
import Foundation
import OSLog

private let hotkeyLogger = Logger(subsystem: "com.leejongmin.idiolect", category: "hotkey")

@MainActor
final class HotkeyManager {
    enum State: Equatable {
        case idle
        case armed(triggerDownAt: Date)
        case recording(startedAt: Date)
    }

    private enum AsyncEvent: Sendable {
        case preArm
        case startRecording
        case abortArmed
        case stopAndFinalize
        case cancelRecording
        case statusChanged
    }

    var binding: HotkeyBinding = .defaultRightOption {
        didSet {
            guard oldValue != binding else { return }
            if state != .idle {
                releaseTriggerOrCancelOnRebind()
            }
            refreshCarbonHotKeyRegistration()
            updateTransportStatus(notify: true)
        }
    }

    var modifierGracePeriodMs: TimeInterval = 0.075
    var isRecordingShortcut: Bool = false

    var onPreArm: (@MainActor () -> Void)?
    var onStartRecording: (@MainActor () -> Void)?
    var onAbortArmedAsShortcut: (@MainActor () -> Void)?
    var onStopAndFinalize: (@MainActor () -> Void)?
    var onCancelRecording: (@MainActor () -> Void)?
    var onStatusChanged: (@MainActor () -> Void)?

    private(set) var state: State = .idle
    private(set) var isAccessibilityTrusted: Bool = false
    private(set) var isInputMonitoringGranted: Bool = false
    private(set) var isGlobalTapActive: Bool = false
    private(set) var isGlobalHotkeyReady: Bool = false
    private(set) var activeTransportLabel: String = "대기 중"
    private(set) var lastObservedTriggerAt: Date?

    private var eventTap: CFMachPort?
    private var runLoopSource: CFRunLoopSource?
    private var globalFlagsMonitor: Any?
    private var localFallbackMonitor: Any?
    private var carbonHotKeyRef: EventHotKeyRef?
    private var carbonHandlerRef: EventHandlerRef?
    private var armedTimer: Task<Void, Never>?
    private var watchdogTask: Task<Void, Never>?
    private var wakeObserver: NSObjectProtocol?

    init() {
        wakeObserver = NSWorkspace.shared.notificationCenter.addObserver(
            forName: NSWorkspace.didWakeNotification,
            object: nil,
            queue: .main
        ) { [weak self] _ in
            Task { @MainActor [weak self] in
                guard let self else { return }
                if let tap = self.eventTap {
                    CGEvent.tapEnable(tap: tap, enable: true)
                    self.updateTransportStatus(notify: true)
                } else {
                    _ = self.startMonitoring()
                }
            }
        }
    }

    private func evaluateInputMonitoringGranted(axTrusted: Bool) -> Bool {
        if CGPreflightListenEventAccess() {
            return true
        }
        if let tap = eventTap, CGEvent.tapIsEnabled(tap: tap) {
            return true
        }
        return axTrusted
    }

    @discardableResult
    func refreshAccessibilityStatus() -> Bool {
        let axTrusted = AXIsProcessTrusted()
        let inputGranted = evaluateInputMonitoringGranted(axTrusted: axTrusted)
        let changed = (axTrusted != isAccessibilityTrusted) || (inputGranted != isInputMonitoringGranted)
        isAccessibilityTrusted = axTrusted
        isInputMonitoringGranted = inputGranted
        if changed {
            updateTransportStatus(notify: true)
        }
        return axTrusted
    }

    func requestAccessibilityPrompt() {
        let key = "AXTrustedCheckOptionPrompt" as CFString
        let options = [key: true] as CFDictionary
        _ = AXIsProcessTrustedWithOptions(options)
        _ = refreshAccessibilityStatus()
    }

    @discardableResult
    func startMonitoring() -> Bool {
        _ = refreshAccessibilityStatus()
        refreshCarbonHotKeyRegistration()
        startWatchdogLoopIfNeeded()

        if let tap = eventTap {
            CGEvent.tapEnable(tap: tap, enable: true)
            updateTransportStatus(notify: true)
            if isGlobalTapActive {
                return true
            }
            // Existing tap port could not be re-enabled; tear it down and recreate.
            teardownEventTapOnly()
        }

        let mask: CGEventMask =
            (1 << CGEventType.flagsChanged.rawValue)
            | (1 << CGEventType.keyDown.rawValue)
            | (1 << CGEventType.keyUp.rawValue)

        let selfPtr = Unmanaged.passUnretained(self).toOpaque()
        let callback: CGEventTapCallBack = { _, type, event, userInfo in
            guard let userInfo else { return Unmanaged.passUnretained(event) }
            let manager = Unmanaged<HotkeyManager>.fromOpaque(userInfo).takeUnretainedValue()

            if type == .tapDisabledByTimeout || type == .tapDisabledByUserInput {
                MainActor.assumeIsolated {
                    manager.reEnableTapAfterSystemDisable(reason: type == .tapDisabledByTimeout ? "timeout" : "userInput")
                }
                return Unmanaged.passUnretained(event)
            }

            let keyCode = UInt16(event.getIntegerValueField(.keyboardEventKeycode))
            let isRepeat = event.getIntegerValueField(.keyboardEventAutorepeat) != 0
            let flags = event.flags

            let shouldSwallow = MainActor.assumeIsolated {
                manager.handleEventAndDecideSwallow(
                    type: type,
                    keyCode: keyCode,
                    flags: flags,
                    isRepeat: isRepeat
                )
            }
            return shouldSwallow ? nil : Unmanaged.passUnretained(event)
        }

        let createdTap =
            CGEvent.tapCreate(
                tap: .cgSessionEventTap,
                place: .headInsertEventTap,
                options: .defaultTap,
                eventsOfInterest: mask,
                callback: callback,
                userInfo: selfPtr
            )
            ?? CGEvent.tapCreate(
                tap: .cgSessionEventTap,
                place: .headInsertEventTap,
                options: .listenOnly,
                eventsOfInterest: mask,
                callback: callback,
                userInfo: selfPtr
            )

        guard let tap = createdTap else {
            installFallbackMonitorsIfNeeded()
            updateTransportStatus(notify: true)
            hotkeyLogger.info("CGEventTap unavailable; fallback monitors active, ready=\(self.isGlobalHotkeyReady)")
            return isGlobalHotkeyReady
        }

        removeFallbackMonitors()

        eventTap = tap
        let source = CFMachPortCreateRunLoopSource(kCFAllocatorDefault, tap, 0)
        runLoopSource = source
        if let source {
            CFRunLoopAddSource(CFRunLoopGetMain(), source, .commonModes)
        }
        CGEvent.tapEnable(tap: tap, enable: true)
        updateTransportStatus(notify: true)
        hotkeyLogger.info("CGEventTap started, transport=\(self.activeTransportLabel)")
        return isGlobalHotkeyReady
    }

    func stopMonitoring() {
        armedTimer?.cancel()
        armedTimer = nil
        watchdogTask?.cancel()
        watchdogTask = nil
        unregisterCarbonHotKey()
        if let h = carbonHandlerRef {
            RemoveEventHandler(h)
            carbonHandlerRef = nil
        }
        removeFallbackMonitors()
        teardownEventTapOnly()
        state = .idle
        isGlobalTapActive = false
        isGlobalHotkeyReady = false
        activeTransportLabel = "중지됨"
        emitAsync(.statusChanged)
    }

    private func teardownEventTapOnly() {
        if let source = runLoopSource {
            CFRunLoopRemoveSource(CFRunLoopGetMain(), source, .commonModes)
            runLoopSource = nil
        }
        if let tap = eventTap {
            CGEvent.tapEnable(tap: tap, enable: false)
            CFMachPortInvalidate(tap)
            eventTap = nil
        }
    }

    private func reEnableTapAfterSystemDisable(reason: String) {
        hotkeyLogger.warning("CGEventTap disabled by system (\(reason)); re-enabling immediately")
        if let tap = eventTap {
            CGEvent.tapEnable(tap: tap, enable: true)
        }
        updateTransportStatus(notify: true)
    }

    private func updateTransportStatus(notify: Bool) {
        let tapEnabled: Bool = if let tap = eventTap {
            CGEvent.tapIsEnabled(tap: tap)
        } else {
            false
        }
        let carbonActive = (carbonHotKeyRef != nil)
        let newGlobalReady = tapEnabled || carbonActive
        let newLabel: String = switch (tapEnabled, carbonActive) {
        case (true, true): "CGEventTap + Carbon (전역 활성)"
        case (true, false): "CGEventTap (전역 활성)"
        case (false, true): "Carbon HotKey (전역 활성)"
        case (false, false): "권한 필요 (앱 내부만 감지)"
        }

        let changed = (isGlobalTapActive != tapEnabled)
            || (isGlobalHotkeyReady != newGlobalReady)
            || (activeTransportLabel != newLabel)

        isGlobalTapActive = tapEnabled
        isGlobalHotkeyReady = newGlobalReady
        activeTransportLabel = newLabel

        if notify && changed {
            emitAsync(.statusChanged)
        }
    }

    private func emitAsync(_ event: AsyncEvent) {
        DispatchQueue.main.async { [weak self] in
            MainActor.assumeIsolated {
                self?.dispatch(event)
            }
        }
    }

    private func dispatch(_ event: AsyncEvent) {
        switch event {
        case .preArm:
            onPreArm?()
        case .startRecording:
            onStartRecording?()
        case .abortArmed:
            onAbortArmedAsShortcut?()
        case .stopAndFinalize:
            onStopAndFinalize?()
        case .cancelRecording:
            onCancelRecording?()
        case .statusChanged:
            onStatusChanged?()
        }
    }

    private func releaseTriggerOrCancelOnRebind() {
        armedTimer?.cancel()
        armedTimer = nil
        state = .idle
        emitAsync(.abortArmed)
    }

    // MARK: - Tier 1: Carbon Global Hotkey for combos & function keys (works in all apps without Accessibility)

    private func refreshCarbonHotKeyRegistration() {
        unregisterCarbonHotKey()
        guard !binding.isModifierOnly else {
            updateTransportStatus(notify: false)
            return
        }

        if carbonHandlerRef == nil {
            var specs = [
                EventTypeSpec(eventClass: OSType(kEventClassKeyboard), eventKind: UInt32(kEventHotKeyPressed)),
                EventTypeSpec(eventClass: OSType(kEventClassKeyboard), eventKind: UInt32(kEventHotKeyReleased))
            ]
            let selfPtr = Unmanaged.passUnretained(self).toOpaque()
            InstallEventHandler(
                GetApplicationEventTarget(),
                { _, eventRef, userData -> OSStatus in
                    guard let userData, let eventRef else { return noErr }
                    let manager = Unmanaged<HotkeyManager>.fromOpaque(userData).takeUnretainedValue()
                    let kind = GetEventKind(eventRef)
                    MainActor.assumeIsolated {
                        manager.handleCarbonHotKeyEvent(kind: kind)
                    }
                    return noErr
                },
                specs.count,
                &specs,
                selfPtr,
                &carbonHandlerRef
            )
        }

        let carbonMods = Self.carbonModifiers(from: CGEventFlags(rawValue: binding.requiredModifiersRaw))
        let hotKeyID = EventHotKeyID(signature: OSType(0x49444C54), id: 1) // 'IDLT'
        var ref: EventHotKeyRef?
        let status = RegisterEventHotKey(
            UInt32(binding.keyCode),
            carbonMods,
            hotKeyID,
            GetApplicationEventTarget(),
            0,
            &ref
        )
        if status == noErr {
            carbonHotKeyRef = ref
            hotkeyLogger.info("Carbon hotkey registered: \(self.binding.displayLabel)")
        } else {
            hotkeyLogger.warning("Carbon hotkey registration failed: OSStatus \(status)")
        }
        updateTransportStatus(notify: false)
    }

    private func unregisterCarbonHotKey() {
        if let ref = carbonHotKeyRef {
            UnregisterEventHotKey(ref)
            carbonHotKeyRef = nil
        }
    }

    private func handleCarbonHotKeyEvent(kind: UInt32) {
        if isRecordingShortcut || binding.isModifierOnly { return }
        if kind == UInt32(kEventHotKeyPressed) {
            if case .idle = state {
                armTrigger(immediate: true)
            }
        } else if kind == UInt32(kEventHotKeyReleased) {
            switch state {
            case .armed, .recording:
                releaseTrigger()
            case .idle:
                break
            }
        }
    }

    private static func carbonModifiers(from flags: CGEventFlags) -> UInt32 {
        var mods: UInt32 = 0
        if flags.contains(.maskCommand) { mods |= UInt32(cmdKey) }
        if flags.contains(.maskAlternate) { mods |= UInt32(optionKey) }
        if flags.contains(.maskControl) { mods |= UInt32(controlKey) }
        if flags.contains(.maskShift) { mods |= UInt32(shiftKey) }
        return mods
    }

    // MARK: - 2-Second Self-Healing Watchdog & Stuck-State Recovery

    private func startWatchdogLoopIfNeeded() {
        if watchdogTask != nil { return }
        watchdogTask = Task { @MainActor [weak self] in
            while !Task.isCancelled {
                try? await Task.sleep(for: .seconds(2))
                guard let self, !Task.isCancelled else { return }

                let prevAx = self.isAccessibilityTrusted
                let prevIn = self.isInputMonitoringGranted
                let prevTap = self.isGlobalTapActive
                let prevReady = self.isGlobalHotkeyReady
                let prevLabel = self.activeTransportLabel

                self.isAccessibilityTrusted = AXIsProcessTrusted()
                self.isInputMonitoringGranted = self.evaluateInputMonitoringGranted(axTrusted: self.isAccessibilityTrusted)

                if let tap = self.eventTap {
                    if !CGEvent.tapIsEnabled(tap: tap) {
                        CGEvent.tapEnable(tap: tap, enable: true)
                        hotkeyLogger.warning("Watchdog re-enabled disabled CGEventTap")
                    }
                    self.updateTransportStatus(notify: false)
                } else if self.isAccessibilityTrusted || self.isInputMonitoringGranted {
                    hotkeyLogger.info("Watchdog promoting to CGEventTap after permission grant")
                    _ = self.startMonitoring()
                } else {
                    self.updateTransportStatus(notify: false)
                }

                // Stuck-state auto-recovery for modifier-only triggers held > 350ms
                if self.binding.isModifierOnly {
                    let expectedFlag = self.targetSingleModifierFlag(for: self.binding.keyCode) ?? .maskAlternate
                    let elapsedSinceStart: TimeInterval? = switch self.state {
                    case .idle: nil
                    case .armed(let t): Date().timeIntervalSince(t)
                    case .recording(let t): Date().timeIntervalSince(t)
                    }
                    if let elapsed = elapsedSinceStart, elapsed > 0.35 {
                        let liveFlags = CGEventSource.flagsState(.combinedSessionState)
                        if !liveFlags.contains(expectedFlag) {
                            hotkeyLogger.warning("Watchdog recovered stuck modifier state after \(elapsed, format: .fixed(precision: 2))s")
                            self.releaseTrigger()
                        }
                    }
                }

                if prevAx != self.isAccessibilityTrusted
                    || prevIn != self.isInputMonitoringGranted
                    || prevTap != self.isGlobalTapActive
                    || prevReady != self.isGlobalHotkeyReady
                    || prevLabel != self.activeTransportLabel {
                    self.emitAsync(.statusChanged)
                }
            }
        }
    }

    private func installFallbackMonitorsIfNeeded() {
        // Register `.flagsChanged` ALONE globally because macOS allows global flagsChanged observation
        // across external apps in some configurations without requiring Input Monitoring.
        if globalFlagsMonitor == nil {
            globalFlagsMonitor = NSEvent.addGlobalMonitorForEvents(matching: .flagsChanged) { [weak self] event in
                let keyCode = event.keyCode
                let flags = Self.cgFlags(from: event.modifierFlags)
                Task { @MainActor [weak self] in
                    _ = self?.handleEventAndDecideSwallow(
                        type: .flagsChanged,
                        keyCode: keyCode,
                        flags: flags,
                        isRepeat: false
                    )
                }
            }
        }
        if localFallbackMonitor == nil {
            localFallbackMonitor = NSEvent.addLocalMonitorForEvents(matching: [.flagsChanged, .keyDown, .keyUp]) { [weak self] event in
                let cgType: CGEventType = switch event.type {
                case .flagsChanged: .flagsChanged
                case .keyDown: .keyDown
                case .keyUp: .keyUp
                default: .null
                }
                let keyCode = event.keyCode
                let isRepeat = (event.type == .keyDown) && event.isARepeat
                let flags = Self.cgFlags(from: event.modifierFlags)
                let swallow = self?.handleEventAndDecideSwallow(
                    type: cgType,
                    keyCode: keyCode,
                    flags: flags,
                    isRepeat: isRepeat
                ) ?? false
                return swallow ? nil : event
            }
        }
    }

    private func removeFallbackMonitors() {
        if let g = globalFlagsMonitor {
            NSEvent.removeMonitor(g)
            globalFlagsMonitor = nil
        }
        if let l = localFallbackMonitor {
            NSEvent.removeMonitor(l)
            localFallbackMonitor = nil
        }
    }

    static func cgFlags(from nsFlags: NSEvent.ModifierFlags) -> CGEventFlags {
        var flags: CGEventFlags = []
        if nsFlags.contains(.option) { flags.insert(.maskAlternate) }
        if nsFlags.contains(.command) { flags.insert(.maskCommand) }
        if nsFlags.contains(.control) { flags.insert(.maskControl) }
        if nsFlags.contains(.shift) { flags.insert(.maskShift) }
        if nsFlags.contains(.function) { flags.insert(.maskSecondaryFn) }
        return flags
    }

    private func activeComparisonMask() -> CGEventFlags {
        // Ignore MacBook Fn flag unless the binding itself is the Fn key (keyCode 63)
        if binding.keyCode == 63 {
            return [.maskAlternate, .maskCommand, .maskControl, .maskShift, .maskSecondaryFn]
        }
        return [.maskAlternate, .maskCommand, .maskControl, .maskShift]
    }

    private func targetSingleModifierFlag(for keyCode: UInt16) -> CGEventFlags? {
        switch keyCode {
        case 61, 58: return .maskAlternate
        case 54, 55: return .maskCommand
        case 62, 59: return .maskControl
        case 60, 56: return .maskShift
        case 63: return .maskSecondaryFn
        default: return nil
        }
    }

    private func handleEventAndDecideSwallow(
        type: CGEventType,
        keyCode: UInt16,
        flags: CGEventFlags,
        isRepeat: Bool
    ) -> Bool {
        if isRecordingShortcut {
            return false
        }

        if type == .keyDown && keyCode == 53 {
            switch state {
            case .recording:
                armedTimer?.cancel()
                armedTimer = nil
                state = .idle
                emitAsync(.cancelRecording)
                return true
            case .armed:
                armedTimer?.cancel()
                armedTimer = nil
                state = .idle
                emitAsync(.abortArmed)
                return true
            case .idle:
                return false
            }
        }

        if binding.isModifierOnly {
            let mask = activeComparisonMask()
            let expectedFlag = targetSingleModifierFlag(for: binding.keyCode) ?? .maskAlternate
            let activeModifiers = flags.intersection(mask)

            if type == .keyDown {
                if case .armed = state {
                    armedTimer?.cancel()
                    armedTimer = nil
                    state = .idle
                    emitAsync(.abortArmed)
                }
                return false
            }

            guard type == .flagsChanged else { return false }

            if !activeModifiers.contains(expectedFlag) {
                if case .idle = state {
                    return false
                }
                releaseTrigger()
                return false
            }

            if keyCode == binding.keyCode {
                if case .idle = state, activeModifiers == expectedFlag {
                    armTrigger(immediate: false)
                }
            } else if case .armed = state, activeModifiers != expectedFlag {
                armedTimer?.cancel()
                armedTimer = nil
                state = .idle
                emitAsync(.abortArmed)
            }
            return false
        } else {
            // If Carbon hotkey is active for this combo, let Carbon drive press/release without double-firing
            if carbonHotKeyRef != nil {
                return false
            }
            if isRepeat { return false }

            let mask = activeComparisonMask()
            let required = CGEventFlags(rawValue: binding.requiredModifiersRaw).intersection(mask)
            let activeModifiers = flags.intersection(mask)

            if type == .keyDown && keyCode == binding.keyCode && activeModifiers == required {
                if case .idle = state {
                    armTrigger(immediate: true)
                }
                return true
            }

            if type == .keyUp && keyCode == binding.keyCode {
                switch state {
                case .recording, .armed:
                    releaseTrigger()
                    return true
                case .idle:
                    return false
                }
            }

            if type == .flagsChanged && !required.isEmpty && !activeModifiers.isSuperset(of: required) {
                switch state {
                case .recording, .armed:
                    releaseTrigger()
                case .idle:
                    break
                }
            }

            return false
        }
    }

    private func armTrigger(immediate: Bool) {
        let now = Date()
        state = .armed(triggerDownAt: now)
        lastObservedTriggerAt = now
        hotkeyLogger.info("PTT trigger armed: key=\(self.binding.displayLabel), immediate=\(immediate)")
        emitAsync(.preArm)
        emitAsync(.statusChanged)

        armedTimer?.cancel()
        if immediate {
            state = .recording(startedAt: now)
            emitAsync(.startRecording)
            return
        }

        let grace = modifierGracePeriodMs
        armedTimer = Task { @MainActor [weak self] in
            try? await Task.sleep(for: .milliseconds(Int(grace * 1000)))
            guard let self, !Task.isCancelled else { return }
            if case .armed = self.state {
                self.state = .recording(startedAt: Date())
                self.emitAsync(.startRecording)
            }
        }
    }

    private func releaseTrigger() {
        armedTimer?.cancel()
        armedTimer = nil

        switch state {
        case .idle:
            break
        case .armed:
            state = .idle
            emitAsync(.abortArmed)
        case .recording:
            state = .idle
            hotkeyLogger.info("PTT trigger released -> stopAndFinalize")
            emitAsync(.stopAndFinalize)
        }
    }
}
