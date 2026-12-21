import SwiftUI

struct SettingsInputView: View {
    @Bindable var coordinator: DictationCoordinator

    private let quickPresets: [HotkeyBinding] = [
        .defaultRightOption,
        .presetRightCommand,
        .presetOptionSpace,
        .presetControlSpace,
        .presetFnKey
    ]

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 20) {
                IdiolectSectionHeader(
                    coordinator.t("입력 · 단축키", "Input & Keys", ja: "入力・ショートカット", zh: "输入与快捷键"),
                    subtitle: coordinator.t(
                        "전역 호출 키, 반응 속도, 외부 앱 입력 안정성과 시스템 권한을 관리합니다.",
                        "Configure your global Push-to-Talk key, responsiveness, paste reliability, and macOS permissions.",
                        ja: "グローバル呼び出しキー、応答速度、外部アプリへの入力安定性とシステム権限を管理します。",
                        zh: "管理全局按键、响应速度、外部应用输入稳定性及系统权限。"
                    )
                )

                // Card 1: Push-to-Talk Hotkey
                VStack(alignment: .leading, spacing: 14) {
                    HStack(alignment: .center, spacing: 14) {
                        VStack(alignment: .leading, spacing: 3) {
                            Text(coordinator.t("Push-to-Talk 단축키", "Push-to-Talk Shortcut", ja: "Push-to-Talk ショートカット", zh: "按键说话快捷键"))
                                .font(.system(size: 13.5, weight: .semibold))
                                .foregroundStyle(IdiolectTheme.textPrimary)
                            Text(coordinator.t(
                                "원하는 키 또는 조합을 눌러 바로 지정할 수 있습니다.",
                                "Press any modifier or key combination to bind it instantly.",
                                ja: "任意のキーまたは組み合わせを押してすぐに設定できます。",
                                zh: "按下任意按键或组合键即可立即绑定。"
                            ))
                                .font(.system(size: 11.5))
                                .foregroundStyle(IdiolectTheme.textSecondary)
                        }
                        Spacer()
                        HotkeyRecorderControl(
                            binding: $coordinator.hotkeyBinding,
                            hotkeyManager: coordinator.hotkeyManager,
                            uiLanguage: coordinator.uiLanguage
                        )
                    }

                    HStack(spacing: 6) {
                        ForEach(quickPresets, id: \.displayLabel) { preset in
                            let isSelected = (coordinator.hotkeyBinding == preset)
                            Button {
                                coordinator.hotkeyBinding = preset
                            } label: {
                                Text(preset.localizedLabel(lang: coordinator.uiLanguage))
                                    .font(.system(size: 11, weight: isSelected ? .semibold : .medium, design: .monospaced))
                                    .foregroundStyle(isSelected ? IdiolectTheme.primaryButtonFg : IdiolectTheme.textSecondary)
                                    .padding(.horizontal, 10)
                                    .padding(.vertical, 5)
                                    .contentShape(Rectangle())
                                    .background(
                                        RoundedRectangle(cornerRadius: 6, style: .continuous)
                                            .fill(isSelected ? IdiolectTheme.primaryButtonBg : IdiolectTheme.surfaceInput)
                                            .overlay(
                                                RoundedRectangle(cornerRadius: 6, style: .continuous)
                                                    .strokeBorder(isSelected ? Color.clear : IdiolectTheme.borderHairline, lineWidth: 1)
                                            )
                                    )
                            }
                            .buttonStyle(.plain)
                        }
                    }

                    Text(coordinator.t(
                        "조합 단축키(⌥ Space, ⌃ Space)는 macOS 전역 단축키로 등록되어 외부 앱에서도 즉시 반응합니다. 말하는 중 Esc로 취소할 수 있습니다.",
                        "Key combinations (⌥ Space, ⌃ Space) register as global macOS shortcuts and respond instantly in any app. Press Esc while speaking to cancel.",
                        ja: "組み合わせショートカット(⌥ Space, ⌃ Space)は macOS グローバルキーとして登録されます。発話中は Esc でキャンセルできます。",
                        zh: "组合快捷键(⌥ Space, ⌃ Space)会注册为 macOS 全局快捷键，在任意应用中即时响应。说话时按 Esc 可取消。"
                    ))
                        .font(.system(size: 11))
                        .foregroundStyle(IdiolectTheme.textMuted)
                }
                .obsidianCard(padding: 18)

                // Card 2: Timing & Injection Stability
                VStack(alignment: .leading, spacing: 16) {
                    Text(coordinator.t("반응 · 표시 설정", "Feel & Display", ja: "反応・表示設定", zh: "响应与显示设置"))
                        .font(.system(size: 13.5, weight: .semibold))
                        .foregroundStyle(IdiolectTheme.textPrimary)

                    // Fine-grained Key Hold Sensitivity Slider + Live Key-Feel Tester
                    VStack(alignment: .leading, spacing: 10) {
                        HStack(alignment: .firstTextBaseline) {
                            VStack(alignment: .leading, spacing: 2) {
                                Text(coordinator.t("키 누름 민감도", "Key Hold Sensitivity", ja: "長押し判定の感度", zh: "长按灵敏度"))
                                    .font(.system(size: 12.5, weight: .medium))
                                    .foregroundStyle(IdiolectTheme.textPrimary)
                                Text(coordinator.t(
                                    "짧게 톡 치는 것과 꾹 눌러 말하는 걸 구분하는 시간입니다.",
                                    "How long you hold the key before dictation starts (prevents accidental taps).",
                                    ja: "短いタップと長押しを区別する時間です。",
                                    zh: "区分轻点与长按说话的判定时间。"
                                ))
                                    .font(.system(size: 11))
                                    .foregroundStyle(IdiolectTheme.textMuted)
                            }
                            Spacer()
                            HStack(spacing: 8) {
                                if coordinator.modifierGraceMs != 75 {
                                    Button(coordinator.t("기본값", "Reset", ja: "標準", zh: "默认")) {
                                        coordinator.modifierGraceMs = 75
                                    }
                                    .buttonStyle(.plain)
                                    .font(.system(size: 10.5))
                                    .foregroundStyle(IdiolectTheme.textMuted)
                                }
                                Text("\(coordinator.modifierGraceMs)ms")
                                    .font(.system(size: 12, weight: .semibold, design: .monospaced))
                                    .foregroundStyle(IdiolectTheme.textPrimary)
                                    .frame(minWidth: 46, alignment: .trailing)
                            }
                        }

                        HStack(spacing: 12) {
                            Text(coordinator.t("즉각", "Instant", ja: "即座", zh: "即刻"))
                                .font(.system(size: 10.5))
                                .foregroundStyle(IdiolectTheme.textMuted)
                            Slider(
                                value: Binding(
                                    get: { Double(coordinator.modifierGraceMs) },
                                    set: { coordinator.modifierGraceMs = Int(($0 / 5.0).rounded() * 5.0) }
                                ),
                                in: 20...350,
                                step: 5
                            )
                            .frame(maxWidth: .infinity)
                            .tint(IdiolectTheme.statusEmerald)
                            Text(coordinator.t("여유", "Relaxed", ja: "余裕", zh: "宽松"))
                                .font(.system(size: 10.5))
                                .foregroundStyle(IdiolectTheme.textMuted)
                        }

                        HotkeyFeelTesterBar(coordinator: coordinator)
                    }

                    Divider().overlay(IdiolectTheme.borderHairline)

                    HStack(alignment: .center, spacing: 16) {
                        VStack(alignment: .leading, spacing: 3) {
                            Text(coordinator.t("상태 표시 위치", "Status Indicator Position", ja: "ステータス表示位置", zh: "状态提示位置"))
                                .font(.system(size: 12.5, weight: .medium))
                                .foregroundStyle(IdiolectTheme.textPrimary)
                            Text(coordinator.t(
                                "상단 노치, 하단 캡슐, 또는 화면 가림 없이 메뉴바 강아지 아이콘만 반응하게 선택합니다.",
                                "Show status in the top notch, bottom pill, or quietly via the menu bar dog icon only.",
                                ja: "上部ノッチ、下部カプセル、またはメニューバーの犬アイコンのみを選択できます。",
                                zh: "可选择顶部刘海、底部胶囊，或仅通过菜单栏小狗图标静默提示。"
                            ))
                                .font(.system(size: 11))
                                .foregroundStyle(IdiolectTheme.textMuted)
                        }
                        Spacer()
                        IdiolectSegmentedControl(
                            options: HudPlacement.allCases,
                            selection: $coordinator.hudPlacement,
                            label: { $0.localizedLabel(lang: coordinator.uiLanguage) }
                        )
                    }

                    Divider().overlay(IdiolectTheme.borderHairline)

                    HStack(alignment: .center, spacing: 14) {
                        VStack(alignment: .leading, spacing: 3) {
                            Text(coordinator.t("스피커 소리 자동 제거 (실시간 AEC)", "Speaker Echo Cancellation (Live AEC)", ja: "スピーカー音自動除去 (リアルタイム AEC)", zh: "扬声器回声消除 (实时 AEC)"))
                                .font(.system(size: 12.5, weight: .medium))
                                .foregroundStyle(IdiolectTheme.textPrimary)
                            Text(coordinator.t(
                                "음악·영상을 끄지 않고도 마이크에서 스피커 재생음만 실시간으로 제거합니다.",
                                "Removes speaker playback from your mic in real time without pausing music or video.",
                                ja: "音楽や動画を止めずにマイク入力からスピーカー音だけをリアルタイム除去します。",
                                zh: "无需暂停音乐或视频，实时从麦克风中消除扬声器播放声。"
                            ))
                                .font(.system(size: 11))
                                .foregroundStyle(IdiolectTheme.textMuted)
                                .fixedSize(horizontal: false, vertical: true)
                        }
                        Spacer(minLength: 12)
                        Toggle("", isOn: $coordinator.systemEchoCancellationEnabled)
                            .toggleStyle(.switch)
                            .labelsHidden()
                            .controlSize(.small)
                    }
                }
                .obsidianCard(padding: 18)

                // Card 3: Live Detection Status & System Permissions
                VStack(alignment: .leading, spacing: 14) {
                    HStack(spacing: 8) {
                        Text(coordinator.t("권한 및 실시간 감지 상태", "Permissions & Live Detection", ja: "権限とリアルタイム検出", zh: "权限与实时检测状态"))
                            .font(.system(size: 13.5, weight: .semibold))
                            .foregroundStyle(IdiolectTheme.textPrimary)

                        IdiolectBadge(
                            text: coordinator.hotkeyTransportLabel,
                            tone: coordinator.eventTapActive ? .active : .warning
                        )

                        Spacer()

                        if let lastTrigger = coordinator.lastHotkeyTriggerAt {
                            Text(coordinator.t("최근 감지:", "Last:", ja: "直近:", zh: "最近:") + " \(Self.timeFormatter.string(from: lastTrigger))")
                                .font(.system(size: 11, design: .monospaced))
                                .foregroundStyle(IdiolectTheme.textMuted)
                        }

                        IdiolectGhostButton(
                            title: coordinator.t("다시 확인", "Recheck", ja: "再確認", zh: "重新检查"),
                            systemImage: "arrow.clockwise"
                        ) {
                            coordinator.refreshPermissions()
                            _ = coordinator.startHotkeyMonitoring()
                        }
                    }

                    VStack(spacing: 8) {
                        permissionRow(
                            title: coordinator.t("손쉬운 사용", "Accessibility", ja: "アクセシビリティ", zh: "辅助功能"),
                            detail: coordinator.t(
                                "외부 앱 단축키 감지 및 커서 자동 붙여넣기(⌘V)에 필수입니다.",
                                "Required to detect global shortcuts and paste text into other apps.",
                                ja: "外部アプリのキー検出と自動貼り付け(⌘V)に必須です。",
                                zh: "检测外部应用快捷键并自动粘贴文本所必需。"
                            ),
                            granted: coordinator.accessibilityTrusted,
                            buttonTitle: coordinator.t("설정 열기", "Open Settings", ja: "設定を開く", zh: "打开设置"),
                            action: { coordinator.openAccessibilitySettings() }
                        )

                        permissionRow(
                            title: coordinator.t("입력 모니터링", "Input Monitoring", ja: "入力監視", zh: "输入监控"),
                            detail: coordinator.t(
                                "단독 수식키 감지를 보조합니다. 손쉬운 사용이 켜져 있으면 대부분 함께 동작합니다.",
                                "Assists solo modifier key detection. Usually works alongside Accessibility.",
                                ja: "単独修飾キー検出を補助します。",
                                zh: "辅助单修饰键检测，开启辅助功能后通常自动生效。"
                            ),
                            granted: coordinator.inputMonitoringGranted,
                            isOptional: true,
                            buttonTitle: coordinator.t("설정 열기", "Open Settings", ja: "設定を開く", zh: "打开设置"),
                            action: { coordinator.openInputMonitoringSettings() }
                        )

                        permissionRow(
                            title: coordinator.t("마이크", "Microphone", ja: "マイク", zh: "麦克风"),
                            detail: coordinator.t(
                                "Push-to-Talk 키를 누르고 있는 동안에만 오디오를 입력받습니다.",
                                "Captures audio strictly while holding your Push-to-Talk key.",
                                ja: "キーを押している間だけ音声を取得します。",
                                zh: "仅在按住快捷键期间采集音频。"
                            ),
                            granted: coordinator.microphoneGranted,
                            buttonTitle: coordinator.microphoneGranted
                                ? coordinator.t("설정 열기", "Open Settings", ja: "設定を開く", zh: "打开设置")
                                : coordinator.t("권한 허용", "Grant Access", ja: "許可する", zh: "授予权限"),
                            action: {
                                if coordinator.microphoneGranted {
                                    coordinator.openMicrophoneSettings()
                                } else {
                                    Task { await coordinator.requestAllPermissions() }
                                }
                            }
                        )

                        permissionRow(
                            title: coordinator.t("온디바이스 음성 인식", "On-Device Speech Recognition", ja: "オンデバイス音声認識", zh: "本地语音识别"),
                            detail: coordinator.t(
                                "Apple 내장 로컬 음성 인식 엔진에 필요합니다.",
                                "Required for Apple's built-in on-device speech engine.",
                                ja: "Apple 内蔵ローカル音声認識エンジンに必要です。",
                                zh: "Apple 内置本地语音识别引擎所需。"
                            ),
                            granted: coordinator.speechGranted,
                            buttonTitle: coordinator.speechGranted
                                ? coordinator.t("설정 열기", "Open Settings", ja: "設定を開く", zh: "打开设置")
                                : coordinator.t("권한 허용", "Grant Access", ja: "許可する", zh: "授予权限"),
                            action: {
                                if coordinator.speechGranted {
                                    coordinator.openSpeechRecognitionSettings()
                                } else {
                                    Task { await coordinator.requestAllPermissions() }
                                }
                            }
                        )

                        permissionRow(
                            title: coordinator.t("시스템 오디오 참조 (선택)", "System Audio Reference (Optional)", ja: "システム音声参照 (任意)", zh: "系统音频参考 (可选)"),
                            detail: coordinator.t(
                                "스피커 소리를 끄지 않고 실시간 에코 제거(AEC)를 쓰려면 허용하세요.",
                                "Optional permission for real-time speaker echo cancellation (AEC).",
                                ja: "スピーカー音を消さずにリアルタイム AEC を使う場合に許可します。",
                                zh: "如需在不关闭扬声器的情况下启用实时回声消除，请允许此权限。"
                            ),
                            granted: coordinator.audioCapture.hasObservedSystemAudioReference,
                            isOptional: true,
                            buttonTitle: coordinator.t("설정 열기", "Open Settings", ja: "設定を開く", zh: "打开设置"),
                            action: { coordinator.openSystemAudioSettings() }
                        )
                    }
                }
                .obsidianCard(padding: 18)
            }
            .padding(28)
            .frame(maxWidth: 820, alignment: .leading)
            .frame(maxWidth: .infinity, alignment: .center)
        }
        .background(IdiolectTheme.canvasBg)
        .onAppear {
            coordinator.refreshPermissions()
        }
    }

    private func permissionRow(
        title: String,
        detail: String,
        granted: Bool,
        isOptional: Bool = false,
        buttonTitle: String,
        action: @escaping () -> Void
    ) -> some View {
        HStack(spacing: 12) {
            IdiolectStatusDot(tone: granted ? .active : (isOptional ? .muted : .warning))

            VStack(alignment: .leading, spacing: 2) {
                HStack(spacing: 6) {
                    Text(title)
                        .font(.system(size: 12.5, weight: .semibold))
                        .foregroundStyle(IdiolectTheme.textPrimary)
                    if isOptional && !granted {
                        IdiolectBadge(text: coordinator.t("선택 · 보조", "Optional", ja: "任意", zh: "可选"), tone: .muted)
                    } else if granted {
                        IdiolectBadge(text: coordinator.t("허용됨", "Granted", ja: "許可済み", zh: "已允许"), tone: .active)
                    }
                }
                Text(detail)
                    .font(.system(size: 11))
                    .foregroundStyle(IdiolectTheme.textMuted)
            }

            Spacer()

            IdiolectSecondaryButton(title: buttonTitle, action: action)
        }
        .padding(.horizontal, 12)
        .padding(.vertical, 10)
        .background(
            RoundedRectangle(cornerRadius: IdiolectTheme.cornerRadiusControl, style: .continuous)
                .fill(IdiolectTheme.surfaceInput)
                .overlay(
                    RoundedRectangle(cornerRadius: IdiolectTheme.cornerRadiusControl, style: .continuous)
                        .strokeBorder(IdiolectTheme.borderHairline, lineWidth: 1)
                )
        )
    }

    private static let timeFormatter: DateFormatter = {
        let df = DateFormatter()
        df.dateFormat = "HH:mm:ss"
        return df
    }()
}

/// Interactive live key-hold tester so users can press their PTT shortcut and feel the exact grace threshold
/// without triggering real dictation.
private struct HotkeyFeelTesterBar: View {
    @Bindable var coordinator: DictationCoordinator

    @State private var isTesting = false
    @State private var isHolding = false
    @State private var pressStart: Date?
    @State private var elapsedMs: Int = 0
    @State private var lastResultMs: Int?
    @State private var lastTriggered: Bool = false
    @State private var localMonitor: Any?
    @State private var tickTask: Task<Void, Never>?

    private let maxGaugeMs: Double = 400.0

    var body: some View {
        let thresholdMs = coordinator.modifierGraceMs
        let displayMs = isHolding ? elapsedMs : (lastResultMs ?? 0)
        let activeTriggered = isHolding
            ? (!coordinator.hotkeyBinding.isModifierOnly || elapsedMs >= thresholdMs)
            : lastTriggered

        VStack(alignment: .leading, spacing: 8) {
            HStack(spacing: 10) {
                Button {
                    if isTesting { stopTesting() } else { startTesting() }
                } label: {
                    HStack(spacing: 6) {
                        IdiolectStatusDot(tone: isTesting ? (activeTriggered ? .active : .warning) : .muted)
                        Text(isTesting
                             ? coordinator.t("테스트 중 · \(coordinator.hotkeyBinding.localizedLabel(lang: coordinator.uiLanguage)) 눌러보기", "Testing · Hold \(coordinator.hotkeyBinding.localizedLabel(lang: coordinator.uiLanguage))", ja: "テスト中 · キーを長押し", zh: "测试中 · 长按快捷键")
                             : coordinator.t("키 감각 테스트", "Test Key Feel", ja: "キー感触をテスト", zh: "测试按键手感"))
                            .font(.system(size: 11.5, weight: .medium))
                            .foregroundStyle(isTesting ? IdiolectTheme.textPrimary : IdiolectTheme.textSecondary)
                    }
                    .padding(.horizontal, 10)
                    .padding(.vertical, 5)
                    .background(
                        RoundedRectangle(cornerRadius: 6, style: .continuous)
                            .fill(isTesting ? IdiolectTheme.surfaceElevated : IdiolectTheme.surfaceInput)
                            .overlay(
                                RoundedRectangle(cornerRadius: 6, style: .continuous)
                                    .strokeBorder(isTesting ? IdiolectTheme.statusEmerald.opacity(0.45) : IdiolectTheme.borderHairline, lineWidth: 1)
                            )
                    )
                }
                .buttonStyle(.plain)

                Spacer()

                if isTesting {
                    if isHolding {
                        Text(activeTriggered
                             ? coordinator.t("\(elapsedMs)ms · 말하기 시작됨 ✓", "\(elapsedMs)ms · Dictation triggered ✓", ja: "\(elapsedMs)ms · 開始 ✓", zh: "\(elapsedMs)ms · 已触发 ✓")
                             : "\(elapsedMs)ms ...")
                            .font(.system(size: 11, weight: .medium, design: .monospaced))
                            .foregroundStyle(activeTriggered ? IdiolectTheme.statusEmerald : IdiolectTheme.statusAmber)
                    } else if let last = lastResultMs {
                        Text(lastTriggered
                             ? coordinator.t("\(last)ms · 말하기 시작됨 ✓", "\(last)ms · Triggered ✓", ja: "\(last)ms · 開始 ✓", zh: "\(last)ms · 已触发 ✓")
                             : coordinator.t("\(last)ms · 짧은 탭으로 무시됨", "\(last)ms · Ignored as tap", ja: "\(last)ms · 短いタップとして無視", zh: "\(last)ms · 轻点已忽略"))
                            .font(.system(size: 11, weight: .medium, design: .monospaced))
                            .foregroundStyle(lastTriggered ? IdiolectTheme.statusEmerald : IdiolectTheme.statusAmber)
                    } else {
                        Text(coordinator.t("눌러도 실제 입력은 실행되지 않습니다", "Safe test — won't paste or dictate", ja: "テスト中は実際の入力は行われません", zh: "安全测试，不会实际输入"))
                            .font(.system(size: 10.5))
                            .foregroundStyle(IdiolectTheme.textMuted)
                    }
                }
            }

            if isTesting {
                GeometryReader { geo in
                    let fillRatio = min(1.0, Double(displayMs) / maxGaugeMs)
                    let markerRatio = min(1.0, Double(thresholdMs) / maxGaugeMs)
                    ZStack(alignment: .leading) {
                        Capsule()
                            .fill(IdiolectTheme.surfaceInput)
                            .frame(height: 6)

                        Capsule()
                            .fill(activeTriggered ? IdiolectTheme.statusEmerald : IdiolectTheme.statusAmber)
                            .frame(width: max(0, geo.size.width * fillRatio), height: 6)

                        if coordinator.hotkeyBinding.isModifierOnly {
                            Rectangle()
                                .fill(IdiolectTheme.textPrimary.opacity(0.75))
                                .frame(width: 1.5, height: 12)
                                .offset(x: geo.size.width * markerRatio)
                        }
                    }
                }
                .frame(height: 12)
            }
        }
        .onDisappear {
            stopTesting()
        }
    }

    private func startTesting() {
        isTesting = true
        isHolding = false
        elapsedMs = 0
        lastResultMs = nil
        lastTriggered = false
        coordinator.hotkeyManager.isRecordingShortcut = true

        localMonitor = NSEvent.addLocalMonitorForEvents(matching: [.flagsChanged, .keyDown, .keyUp]) { event in
            let binding = coordinator.hotkeyBinding
            if event.type == .keyDown && event.keyCode == 53 {
                stopTesting()
                return nil
            }
            if binding.isModifierOnly {
                if event.type == .flagsChanged && event.keyCode == binding.keyCode {
                    let pressed = isModifierPressed(event.modifierFlags, keyCode: binding.keyCode)
                    if pressed && !isHolding {
                        beginHold()
                    } else if !pressed && isHolding {
                        endHold()
                    }
                    return nil
                }
            } else {
                if event.type == .keyDown && event.keyCode == binding.keyCode && !event.isARepeat {
                    beginHold()
                    return nil
                } else if event.type == .keyUp && event.keyCode == binding.keyCode && isHolding {
                    endHold()
                    return nil
                }
            }
            return event
        }
    }

    private func stopTesting() {
        tickTask?.cancel()
        tickTask = nil
        if let monitor = localMonitor {
            NSEvent.removeMonitor(monitor)
            localMonitor = nil
        }
        isHolding = false
        isTesting = false
        coordinator.hotkeyManager.isRecordingShortcut = false
    }

    private func beginHold() {
        isHolding = true
        let now = Date()
        pressStart = now
        elapsedMs = 0
        tickTask?.cancel()
        tickTask = Task { @MainActor in
            while !Task.isCancelled && isHolding {
                if let start = pressStart {
                    elapsedMs = Int(Date().timeIntervalSince(start) * 1000.0)
                }
                try? await Task.sleep(for: .milliseconds(16))
            }
        }
    }

    private func endHold() {
        tickTask?.cancel()
        tickTask = nil
        if let start = pressStart {
            let ms = Int(Date().timeIntervalSince(start) * 1000.0)
            elapsedMs = ms
            lastResultMs = ms
            lastTriggered = !coordinator.hotkeyBinding.isModifierOnly || ms >= coordinator.modifierGraceMs
        }
        isHolding = false
        pressStart = nil
    }

    private func isModifierPressed(_ flags: NSEvent.ModifierFlags, keyCode: UInt16) -> Bool {
        switch keyCode {
        case 61, 58: return flags.contains(.option)
        case 54, 55: return flags.contains(.command)
        case 62, 59: return flags.contains(.control)
        case 60, 56: return flags.contains(.shift)
        case 63: return flags.contains(.function)
        default: return false
        }
    }
}
