import SwiftUI

struct OnboardingView: View {
    @Bindable var coordinator: DictationCoordinator
    let onFinish: (_ openStudio: Bool) -> Void

    @State private var step: Int = 0
    @State private var pollTask: Task<Void, Never>?

    // Step 4: Voice Calibration state (adapts to selected dictation language)
    private var calibrationPrompts: [String] {
        coordinator.dictationLanguage.calibrationPrompts
    }
    @State private var calibrationIndex: Int = 0
    @State private var recordedCount: Int = 0
    @State private var isCalibratingRecording: Bool = false
    @State private var isTrainingInitialLoRA: Bool = false
    @State private var calibrationMessage: String? = nil

    var body: some View {
        VStack(spacing: 0) {
            // Minimal header clear of macOS traffic lights + quick UI language toggle
            HStack {
                Button {
                    let order: [AppUILanguage] = [.korean, .english, .japanese, .chinese]
                    let current: AppUILanguage = switch coordinator.uiLanguage.resolved {
                    case .ko: .korean
                    case .en: .english
                    case .ja: .japanese
                    case .zh: .chinese
                    }
                    let nextIdx = ((order.firstIndex(of: current) ?? 0) + 1) % order.count
                    coordinator.uiLanguage = order[nextIdx]
                } label: {
                    Text(coordinator.uiLanguage.displayLabel)
                        .font(.system(size: 11, weight: .semibold, design: .monospaced))
                        .foregroundStyle(IdiolectTheme.textSecondary)
                        .padding(.horizontal, 9)
                        .padding(.vertical, 4)
                        .background(Capsule().fill(IdiolectTheme.surfaceElevated))
                        .contentShape(Rectangle())
                }
                .buttonStyle(.plain)

                Spacer()
                HStack(spacing: 6) {
                    ForEach(0..<4, id: \.self) { idx in
                        Capsule(style: .continuous)
                            .fill(step == idx ? IdiolectTheme.textPrimary : IdiolectTheme.borderHairline)
                            .frame(width: step == idx ? 20 : 10, height: 3.5)
                    }
                }
                .animation(.easeOut(duration: 0.2), value: step)
            }
            .padding(.horizontal, 28)
            .padding(.top, 18)
            .padding(.bottom, 10)

            ScrollView(.vertical, showsIndicators: false) {
                Group {
                    if step == 0 {
                        languageSelectionStep
                    } else if step == 1 {
                        permissionsStep
                    } else if step == 2 {
                        engineAndHotkeyStep
                    } else {
                        voiceCalibrationStep
                    }
                }
                .frame(maxWidth: .infinity, alignment: .leading)
                .padding(.horizontal, 32)
                .padding(.vertical, 12)
            }
            .frame(maxWidth: .infinity, maxHeight: .infinity)

            Divider().overlay(IdiolectTheme.borderHairline)

            HStack {
                if step > 0 {
                    IdiolectSecondaryButton(title: coordinator.t("이전", "Back"), systemImage: "chevron.left") {
                        if isCalibratingRecording {
                            coordinator.cancelCalibrationCapture()
                            isCalibratingRecording = false
                        }
                        step -= 1
                    }
                } else {
                    IdiolectGhostButton(title: coordinator.t("나중에 설정", "Skip for now")) {
                        coordinator.hasCompletedOnboarding = true
                        onFinish(false)
                    }
                }

                Spacer()

                if step < 3 {
                    IdiolectPrimaryButton(title: coordinator.t("다음", "Continue"), systemImage: "arrow.right") {
                        step += 1
                    }
                } else {
                    HStack(spacing: 10) {
                        IdiolectSecondaryButton(title: coordinator.t("설정 더 보기", "Open Settings")) {
                            coordinator.cancelCalibrationCapture()
                            coordinator.hasCompletedOnboarding = true
                            onFinish(true)
                        }
                        IdiolectPrimaryButton(
                            title: isTrainingInitialLoRA
                                ? coordinator.t("목소리 적용 중...", "Adapting voice...")
                                : coordinator.t("시작하기", "Get Started"),
                            systemImage: "checkmark",
                            isDisabled: isTrainingInitialLoRA
                        ) {
                            coordinator.cancelCalibrationCapture()
                            coordinator.hasCompletedOnboarding = true
                            onFinish(false)
                        }
                    }
                }
            }
            .padding(.horizontal, 28)
            .padding(.vertical, 14)
            .background(IdiolectTheme.surfaceSidebar)
        }
        .background(IdiolectTheme.canvasBg)
        .onAppear {
            coordinator.refreshPermissions()
            startPermissionPolling()
        }
        .onDisappear {
            pollTask?.cancel()
            pollTask = nil
            coordinator.cancelCalibrationCapture()
        }
    }

    // MARK: - Step 1: Immediate Permissions

    private var languageSelectionStep: some View {
        VStack(alignment: .leading, spacing: 18) {
            HStack(spacing: 14) {
                IdiolectDogCompanionView(mood: .happy, size: 58)
                VStack(alignment: .leading, spacing: 4) {
                    Text(coordinator.t(
                        "주로 사용할 언어를 선택하세요",
                        "Choose your primary language",
                        ja: "主に使う言語を選択してください",
                        zh: "请选择您的主要使用语言"
                    ))
                        .font(.system(size: 18, weight: .bold))
                        .foregroundStyle(IdiolectTheme.textPrimary)
                    Text(coordinator.t(
                        "선택한 언어에 맞춰 음성 인식 로케일과 전용 온디바이스 모델이 자동으로 연결됩니다.",
                        "Speech locale, calibration sentences, and the matching on-device MLX model are paired automatically.",
                        ja: "選択した言語に合わせて音声認識ロケールとローカルMLXモデルが自動で紐付けられます。",
                        zh: "系统将根据所选语言自动匹配语音识别区域、校准句子与本地 MLX 模型。"
                    ))
                    .font(.system(size: 12.5))
                    .foregroundStyle(IdiolectTheme.textSecondary)
                }
            }

            VStack(spacing: 8) {
                ForEach(DictationLanguage.allCases) { lang in
                    let isSelected = coordinator.dictationLanguage == lang
                    Button {
                        coordinator.dictationLanguage = lang
                        switch lang {
                        case .koreanEnglish: coordinator.uiLanguage = .korean
                        case .english: coordinator.uiLanguage = .english
                        case .japaneseEnglish: coordinator.uiLanguage = .japanese
                        case .chineseEnglish: coordinator.uiLanguage = .chinese
                        }
                    } label: {
                        HStack(spacing: 12) {
                            Image(systemName: isSelected ? "checkmark.circle.fill" : "circle")
                                .font(.system(size: 15))
                                .foregroundStyle(isSelected ? IdiolectTheme.statusEmerald : IdiolectTheme.textMuted)
                            VStack(alignment: .leading, spacing: 2) {
                                Text(lang.title)
                                    .font(.system(size: 13.5, weight: .semibold))
                                    .foregroundStyle(IdiolectTheme.textPrimary)
                                Text(lang.subtitle)
                                    .font(.system(size: 11.5))
                                    .foregroundStyle(IdiolectTheme.textSecondary)
                            }
                            Spacer()
                        }
                        .padding(.horizontal, 14)
                        .padding(.vertical, 11)
                        .frame(maxWidth: .infinity, alignment: .leading)
                        .background(
                            RoundedRectangle(cornerRadius: 10, style: .continuous)
                                .fill(isSelected ? IdiolectTheme.surfaceElevated : IdiolectTheme.surfaceCard)
                        )
                        .overlay(
                            RoundedRectangle(cornerRadius: 10, style: .continuous)
                                .stroke(isSelected ? IdiolectTheme.statusEmerald.opacity(0.6) : IdiolectTheme.borderHairline, lineWidth: 1)
                        )
                        .contentShape(Rectangle())
                    }
                    .buttonStyle(.plain)
                }
            }

            Spacer()
        }
    }

    private var permissionsStep: some View {
        VStack(alignment: .leading, spacing: 18) {
            HStack(spacing: 14) {
                IdiolectDogCompanionView(mood: .curious, size: 58)
                IdiolectSectionHeader(
                    "안녕하세요, Idiolect예요",
                    subtitle: "아직 말귀를 잘 못 알아듣지만 곧 익숙해질 거예요. 먼저 필요한 권한만 켜주세요."
                )
            }

            VStack(spacing: 10) {
                permissionRow(
                    icon: "cursorarrow.click.2",
                    title: "손쉬운 사용 (필수)",
                    detail: "다른 앱에서 단축키 감지, 커서 자동 입력, 수정 학습에 필요합니다.",
                    granted: coordinator.accessibilityTrusted && coordinator.eventTapActive,
                    buttonTitle: "손쉬운 사용 열기",
                    action: { coordinator.openAccessibilitySettings() }
                )

                permissionRow(
                    icon: "mic",
                    title: "마이크",
                    detail: "키를 누르고 있는 동안에만 음성을 받습니다.",
                    granted: coordinator.microphoneGranted,
                    buttonTitle: "권한 허용",
                    action: {
                        Task { await coordinator.requestAllPermissions() }
                    }
                )

                permissionRow(
                    icon: "waveform",
                    title: "온디바이스 음성 인식",
                    detail: "macOS 내장 한국어/영어 음성 인식을 사용합니다.",
                    granted: coordinator.speechGranted,
                    buttonTitle: "권한 허용",
                    action: {
                        Task { await coordinator.requestAllPermissions() }
                    }
                )
            }

            HStack {
                Text("앱이 목록에 보이지 않으면 Finder에서 끌어다 놓으세요.")
                    .font(.system(size: 11.5))
                    .foregroundStyle(IdiolectTheme.textMuted)
                Spacer()
                IdiolectGhostButton(title: "Finder에서 앱 보기", systemImage: "folder") {
                    coordinator.revealAppInFinder()
                }
            }
            Spacer(minLength: 0)
        }
    }

    private func permissionRow(
        icon: String,
        title: String,
        detail: String,
        granted: Bool,
        buttonTitle: String,
        action: @escaping () -> Void
    ) -> some View {
        HStack(spacing: 14) {
            Image(systemName: icon)
                .font(.system(size: 14, weight: .medium))
                .foregroundStyle(IdiolectTheme.textPrimary)
                .frame(width: 34, height: 34)
                .background(
                    RoundedRectangle(cornerRadius: 8, style: .continuous)
                        .fill(IdiolectTheme.surfaceElevated)
                )

            VStack(alignment: .leading, spacing: 2) {
                HStack(spacing: 8) {
                    Text(title)
                        .font(.system(size: 13, weight: .semibold))
                        .foregroundStyle(IdiolectTheme.textPrimary)
                    IdiolectBadge(
                        text: granted ? "연결됨" : "필요",
                        tone: granted ? .active : .warning
                    )
                }
                Text(detail)
                    .font(.system(size: 11.5))
                    .foregroundStyle(IdiolectTheme.textSecondary)
            }

            Spacer()

            if !granted {
                IdiolectPrimaryButton(title: buttonTitle, action: action)
            }
        }
        .obsidianCard(padding: 13)
    }

    // MARK: - Step 2: Engine & Custom Hotkey Recorder

    private var engineAndHotkeyStep: some View {
        VStack(alignment: .leading, spacing: 18) {
            IdiolectSectionHeader(
                "단축키 & 음성 엔진",
                subtitle: "원하는 키를 직접 눌러 단축키를 지정하고 기본 엔진을 선택하세요."
            )

            HStack {
                VStack(alignment: .leading, spacing: 2) {
                    Text("누르고 말하기 단축키")
                        .font(.system(size: 13, weight: .semibold))
                        .foregroundStyle(IdiolectTheme.textPrimary)
                    Text("단일 수식키(우측 ⌥ 등)나 조합키(⌥ Space) 모두 녹화 가능합니다.")
                        .font(.system(size: 11.5))
                        .foregroundStyle(IdiolectTheme.textSecondary)
                }
                Spacer()
                HotkeyRecorderControl(
                    binding: $coordinator.hotkeyBinding,
                    hotkeyManager: coordinator.hotkeyManager
                )
            }
            .obsidianCard(padding: 14)

            VStack(spacing: 10) {
                engineChoiceCard(
                    selected: coordinator.speechEngineKind == .appleOnDevice,
                    title: "기본 · Apple 온디바이스 (추천 · 즉시 시작)",
                    badgeText: "macOS 내장 ANE · 0 MB",
                    detail: "메모리 부담 없이 실시간 노치 자막과 Rust 내장 후처리(<1ms)로 즉시 받아씁니다.",
                    action: {
                        coordinator.speechEngineKind = .appleOnDevice
                    },
                    trailing: {
                        if coordinator.speechEngineKind == .appleOnDevice {
                            IdiolectBadge(text: "선택됨", tone: .active)
                        }
                    }
                )

                let st = coordinator.mlxRuntimeStatus
                VStack(alignment: .leading, spacing: 10) {
                    engineChoiceCard(
                        selected: coordinator.speechEngineKind == .idiolectMLX,
                        title: "고급 · Idiolect-ASR 0.6B (전용 MLX)",
                        badgeText: "8-bit MLX · \(st.modelSizeLabel) · 1-pass 정제",
                        detail: "군소리 제거·문장부호·한영 혼용을 단일 모델 1-pass로 처리하는 전용 파인튜닝 엔진입니다.",
                        action: {
                            if st.runtimeInstalled && st.modelInstalled {
                                coordinator.speechEngineKind = .idiolectMLX
                            }
                        },
                        trailing: {
                            if coordinator.speechEngineKind == .idiolectMLX {
                                IdiolectBadge(
                                    text: coordinator.isWarmingUpMLX ? "적재 중..." : "선택됨",
                                    tone: .active
                                )
                            } else if coordinator.isInstallingMLX {
                                IdiolectGhostButton(title: "취소", systemImage: "xmark") {
                                    coordinator.cancelMLXInstall()
                                }
                            } else if st.runtimeInstalled && st.modelInstalled {
                                IdiolectSecondaryButton(title: "선택") {
                                    coordinator.speechEngineKind = .idiolectMLX
                                }
                            } else {
                                IdiolectPrimaryButton(title: "설치 (~960 MB)", systemImage: "arrow.down.circle") {
                                    coordinator.installMLXRuntimeAndModel()
                                }
                            }
                        }
                    )

                    if coordinator.isInstallingMLX {
                        VStack(alignment: .leading, spacing: 6) {
                            HStack {
                                Text(coordinator.mlxInstallStatusText)
                                    .font(.system(size: 11.5, weight: .medium))
                                    .foregroundStyle(IdiolectTheme.textPrimary)
                                    .lineLimit(1)
                                Spacer()
                                Text("\(Int(round(coordinator.mlxInstallProgress * 100)))%")
                                    .font(.system(size: 11, weight: .semibold, design: .monospaced))
                                    .foregroundStyle(IdiolectTheme.textMuted)
                            }
                            ProgressView(value: coordinator.mlxInstallProgress, total: 1.0)
                                .tint(IdiolectTheme.textPrimary)
                        }
                        .obsidianCard(padding: 12)
                    } else if let err = coordinator.mlxLastError, !err.isEmpty {
                        Text(err)
                            .font(.system(size: 11.5))
                            .foregroundStyle(IdiolectTheme.statusCoral)
                            .lineLimit(3)
                    }
                }
            }
            .task {
                await coordinator.refreshMLXStatus()
            }

            Spacer(minLength: 0)
        }
    }

    private func engineChoiceCard<Trailing: View>(
        selected: Bool,
        title: String,
        badgeText: String,
        detail: String,
        action: @escaping () -> Void,
        @ViewBuilder trailing: () -> Trailing
    ) -> some View {
        HStack(spacing: 12) {
            HStack(spacing: 12) {
                Image(systemName: selected ? "checkmark.circle.fill" : "circle")
                    .font(.system(size: 16))
                    .foregroundStyle(selected ? IdiolectTheme.statusEmerald : IdiolectTheme.textMuted)
                VStack(alignment: .leading, spacing: 3) {
                    HStack(spacing: 8) {
                        Text(title)
                            .font(.system(size: 13, weight: .semibold))
                            .foregroundStyle(IdiolectTheme.textPrimary)
                        IdiolectBadge(text: badgeText)
                    }
                    Text(detail)
                        .font(.system(size: 11.5))
                        .foregroundStyle(IdiolectTheme.textSecondary)
                }
                Spacer(minLength: 0)
            }
            .contentShape(Rectangle())
            .onTapGesture(perform: action)

            trailing()
        }
        .obsidianCard(padding: 13, elevated: selected)
    }

    // MARK: - Step 3: 5-Sentence Voice Calibration (Cadence + Initial Personal LoRA)

    private var voiceCalibrationStep: some View {
        let currentPrompt = calibrationPrompts[min(calibrationIndex, calibrationPrompts.count - 1)]
        let allDone = recordedCount >= calibrationPrompts.count
        let livePeak = coordinator.audioLevels.max() ?? 0.05
        let dogMood: IdiolectDogCompanionView.Mood = {
            if isTrainingInitialLoRA { return .learning }
            if isCalibratingRecording { return .listening }
            if allDone { return .happy }
            return .curious
        }()
        let subtitleText: String = {
            if isTrainingInitialLoRA { return "방금 들려주신 발음과 말투를 익히고 있어요..." }
            if isCalibratingRecording { return "귀 기울여 듣고 있어요. 편하게 읽어주세요." }
            if allDone { return "이제 목소리를 기억하기 시작했어요!" }
            if recordedCount == 0 { return "아직 내 목소리를 잘 몰라요. 짧은 5문장만 들려주시면 첫날부터 말귀를 알아듣습니다." }
            return "좋아요! \(calibrationPrompts.count - recordedCount)문장만 더 들려주시면 리듬과 발음을 바로 맞춥니다."
        }()

        return VStack(alignment: .leading, spacing: 16) {
            HStack(spacing: 14) {
                IdiolectDogCompanionView(
                    mood: dogMood,
                    audioLevel: isCalibratingRecording ? livePeak : 0,
                    size: 68
                )
                IdiolectSectionHeader(
                    "내 목소리 들려주기 (선택)",
                    subtitle: subtitleText
                )
            }

            // Progress pills
            HStack(spacing: 6) {
                ForEach(0..<calibrationPrompts.count, id: \.self) { idx in
                    Capsule(style: .continuous)
                        .fill(
                            idx < recordedCount
                                ? IdiolectTheme.statusEmerald
                                : (idx == calibrationIndex ? IdiolectTheme.textPrimary : IdiolectTheme.borderHairline)
                        )
                        .frame(height: 4)
                }
                Text("\(min(recordedCount, calibrationPrompts.count))/\(calibrationPrompts.count)")
                    .font(.system(size: 11, weight: .semibold, design: .monospaced))
                    .foregroundStyle(IdiolectTheme.textSecondary)
                    .padding(.leading, 4)
            }

            if allDone {
                VStack(alignment: .leading, spacing: 10) {
                    HStack(spacing: 8) {
                        Image(systemName: "checkmark.circle.fill")
                            .font(.system(size: 16))
                            .foregroundStyle(IdiolectTheme.statusEmerald)
                        Text("5문장 모두 들려주셨어요!")
                            .font(.system(size: 14, weight: .semibold))
                            .foregroundStyle(IdiolectTheme.textPrimary)
                    }
                    Text("말하기 리듬이 보정되었습니다. 고급 MLX 모델이 준비되어 있다면 지금 바로 초기 Personal LoRA를 적용할 수 있습니다.")
                        .font(.system(size: 12))
                        .foregroundStyle(IdiolectTheme.textSecondary)

                    HStack(spacing: 10) {
                        if coordinator.mlxRuntimeStatus.runtimeInstalled && coordinator.mlxRuntimeStatus.modelInstalled {
                            IdiolectPrimaryButton(
                                title: isTrainingInitialLoRA ? "목소리 적응 중..." : "지금 내 목소리 적용",
                                systemImage: "sparkles",
                                isDisabled: isTrainingInitialLoRA
                            ) {
                                Task {
                                    isTrainingInitialLoRA = true
                                    calibrationMessage = "발음·말투 특징을 로컬에서 적응시키고 있습니다..."
                                    await coordinator.triggerPersonalLoRATraining()
                                    isTrainingInitialLoRA = false
                                    calibrationMessage = "초기 Personal LoRA 학습을 시작했습니다. 바로 사용하셔도 됩니다!"
                                }
                            }
                        }
                        IdiolectSecondaryButton(title: "다시 녹음") {
                            recordedCount = 0
                            calibrationIndex = 0
                            calibrationMessage = nil
                        }
                    }
                }
                .frame(maxWidth: .infinity, alignment: .leading)
                .obsidianCard(padding: 18, elevated: true)
            } else {
                VStack(alignment: .leading, spacing: 14) {
                    Text("문장 \(calibrationIndex + 1)")
                        .font(.system(size: 11, weight: .semibold, design: .monospaced))
                        .foregroundStyle(IdiolectTheme.textMuted)

                    Text("“\(currentPrompt)”")
                        .font(.system(size: 17, weight: .semibold))
                        .foregroundStyle(IdiolectTheme.textPrimary)
                        .lineSpacing(4)
                        .frame(maxWidth: .infinity, alignment: .leading)

                    HStack(spacing: 12) {
                        IdiolectPrimaryButton(
                            title: isCalibratingRecording ? "읽기 완료" : "녹음 시작",
                            systemImage: isCalibratingRecording ? "stop.fill" : "mic.fill"
                        ) {
                            toggleCalibrationRecording(prompt: currentPrompt)
                        }

                        if isCalibratingRecording {
                            let peak = coordinator.audioLevels.max() ?? 0.05
                            GeometryReader { geo in
                                ZStack(alignment: .leading) {
                                    Capsule().fill(IdiolectTheme.surfaceInput)
                                    Capsule()
                                        .fill(IdiolectTheme.textPrimary)
                                        .frame(width: max(6, geo.size.width * CGFloat(min(1.0, peak * 1.4))))
                                        .animation(.linear(duration: 0.06), value: peak)
                                }
                            }
                            .frame(width: 120, height: 6)
                            Text("듣는 중...")
                                .font(.system(size: 11.5, weight: .medium))
                                .foregroundStyle(IdiolectTheme.textSecondary)
                        } else {
                            IdiolectGhostButton(title: "다음 문장") {
                                calibrationIndex = (calibrationIndex + 1) % calibrationPrompts.count
                            }
                        }
                        Spacer()
                    }
                }
                .obsidianCard(padding: 18, elevated: true)
            }

            if let calibrationMessage {
                Text(calibrationMessage)
                    .font(.system(size: 11.5))
                    .foregroundStyle(IdiolectTheme.statusEmerald)
            }

            Spacer(minLength: 0)
        }
    }

    private func toggleCalibrationRecording(prompt: String) {
        if !isCalibratingRecording {
            calibrationMessage = nil
            do {
                try coordinator.startCalibrationCapture()
                isCalibratingRecording = true
            } catch {
                calibrationMessage = "마이크를 시작할 수 없습니다: \(error.localizedDescription)"
            }
        } else {
            isCalibratingRecording = false
            Task {
                let ok = await coordinator.finishCalibrationCapture(referenceText: prompt)
                if ok {
                    recordedCount += 1
                    if calibrationIndex + 1 < calibrationPrompts.count {
                        calibrationIndex += 1
                    }
                    calibrationMessage = "문장 \(recordedCount) 반영 완료 (원본 음성 즉시 폐기됨)"
                } else {
                    calibrationMessage = "조금 더 길게 또박또박 읽어주세요."
                }
            }
        }
    }

    private func startPermissionPolling() {
        pollTask?.cancel()
        pollTask = Task { @MainActor in
            while !Task.isCancelled {
                let prevAX = coordinator.accessibilityTrusted
                coordinator.refreshPermissions()
                if coordinator.accessibilityTrusted && (!prevAX || !coordinator.eventTapActive) {
                    _ = coordinator.startHotkeyMonitoring()
                }
                try? await Task.sleep(for: .milliseconds(500))
            }
        }
    }
}
