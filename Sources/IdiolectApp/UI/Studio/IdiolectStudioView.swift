import SwiftUI

enum StudioTab: String, CaseIterable, Identifiable {
    case overview
    case personalization
    case writingStyle
    case voiceAdaptation
    case inputSettings
    case modelSettings
    case privacySettings

    var id: String { rawValue }

    @MainActor
    func localizedTitle(using coordinator: DictationCoordinator) -> String {
        switch self {
        case .overview:
            return coordinator.t("홈", "Home", ja: "ホーム", zh: "首页")
        case .personalization:
            return coordinator.t("단어장", "Vocabulary", ja: "単語帳", zh: "词库")
        case .writingStyle:
            return coordinator.t("문체 · 문장부호", "Style & Punctuation", ja: "文体・句読点", zh: "文风与标点")
        case .voiceAdaptation:
            return coordinator.t("목소리 학습", "Voice Learning", ja: "声の学習", zh: "语音适应")
        case .inputSettings:
            return coordinator.t("입력 · 단축키", "Input & Keys", ja: "入力・ショートカット", zh: "输入与快捷键")
        case .modelSettings:
            return coordinator.t("음성 · 엔진", "Speech & Engine", ja: "音声・エンジン", zh: "语音与引擎")
        case .privacySettings:
            return coordinator.t("일반 · 개인정보", "General & Privacy", ja: "一般・プライバシー", zh: "通用与隐私")
        }
    }

    var symbol: String {
        switch self {
        case .overview: return "circle.grid.2x2"
        case .personalization: return "text.book.closed"
        case .writingStyle: return "text.quote"
        case .voiceAdaptation: return "wand.and.stars"
        case .inputSettings: return "keyboard"
        case .modelSettings: return "cpu"
        case .privacySettings: return "gearshape"
        }
    }

    static let studioTabs: [StudioTab] = [.overview, .personalization, .writingStyle, .voiceAdaptation]
    static let settingsTabs: [StudioTab] = [.inputSettings, .modelSettings, .privacySettings]
}

struct IdiolectStudioView: View {
    @Bindable var coordinator: DictationCoordinator
    var onOpenOnboarding: () -> Void = {}
    @State private var selectedTab: StudioTab

    init(
        coordinator: DictationCoordinator,
        initialTab: StudioTab = .overview,
        onOpenOnboarding: @escaping () -> Void = {}
    ) {
        self.coordinator = coordinator
        self._selectedTab = State(initialValue: initialTab)
        self.onOpenOnboarding = onOpenOnboarding
    }

    var body: some View {
        HStack(spacing: 0) {
            VStack(alignment: .leading, spacing: 6) {
                HStack(spacing: 9) {
                    Image(nsImage: NSApp.applicationIconImage)
                        .resizable()
                        .interpolation(.high)
                        .frame(width: 30, height: 30)
                        .clipShape(RoundedRectangle(cornerRadius: 7, style: .continuous))
                    VStack(alignment: .leading, spacing: 1) {
                        Text("Idiolect")
                            .font(.system(size: 14, weight: .semibold))
                            .foregroundStyle(IdiolectTheme.textPrimary)
                        Text(coordinator.t("1인용 로컬 음성 입력", "Personal Local Dictation", ja: "個人用ローカル音声入力", zh: "个人本地语音输入"))
                            .font(.system(size: 10.5))
                            .foregroundStyle(IdiolectTheme.textMuted)
                    }
                }
                .padding(.horizontal, 10)
                .padding(.top, 34)
                .padding(.bottom, 12)

                sidebarSectionHeader(coordinator.t("활동 · 개인화", "Personalization", ja: "パーソナライズ", zh: "个性化"))
                ForEach(StudioTab.studioTabs) { tab in
                    sidebarRow(tab)
                }

                sidebarSectionHeader(coordinator.t("설정", "Settings", ja: "設定", zh: "设置"))
                    .padding(.top, 12)
                ForEach(StudioTab.settingsTabs) { tab in
                    sidebarRow(tab)
                }

                Spacer(minLength: 12)

                sidebarFooter
            }
            .padding(12)
            .frame(width: 204)
            .frame(maxHeight: .infinity)
            .background(IdiolectTheme.surfaceSidebar)

            Rectangle()
                .fill(IdiolectTheme.borderHairline)
                .frame(width: 1)

            Group {
                switch selectedTab {
                case .overview:
                    OverviewPlaygroundView(
                        coordinator: coordinator,
                        onNavigate: { selectedTab = $0 }
                    )
                case .personalization:
                    PersonalizationView(
                        coordinator: coordinator,
                        onOpenVoiceAdaptation: { selectedTab = .voiceAdaptation }
                    )
                case .writingStyle:
                    WritingStyleView(coordinator: coordinator)
                case .voiceAdaptation:
                    VoiceAdaptationView(
                        coordinator: coordinator,
                        onNavigate: { selectedTab = $0 }
                    )
                case .inputSettings:
                    SettingsInputView(coordinator: coordinator)
                case .modelSettings:
                    SettingsModelsView(
                        coordinator: coordinator,
                        onNavigate: { selectedTab = $0 }
                    )
                case .privacySettings:
                    SettingsPrivacyAdvancedView(
                        coordinator: coordinator,
                        onOpenOnboarding: onOpenOnboarding
                    )
                }
            }
            .frame(maxWidth: .infinity, maxHeight: .infinity)
            .background(IdiolectTheme.canvasBg)
        }
        .frame(minWidth: 860, minHeight: 580)
        .onAppear {
            if let requested = coordinator.requestedStudioTab {
                selectedTab = requested
                coordinator.requestedStudioTab = nil
            }
        }
        .onChange(of: coordinator.requestedStudioTab) { _, requested in
            if let requested {
                selectedTab = requested
                coordinator.requestedStudioTab = nil
            }
        }
        .task {
            await coordinator.refreshMLXStatus()
        }
    }

    // MARK: - Sidebar Sections & Rows

    private func sidebarSectionHeader(_ title: String) -> some View {
        Text(title)
            .font(.system(size: 10.5, weight: .semibold))
            .foregroundStyle(IdiolectTheme.textMuted)
            .padding(.horizontal, 10)
            .padding(.bottom, 2)
    }

    private func sidebarRow(_ tab: StudioTab) -> some View {
        Button {
            selectedTab = tab
        } label: {
            HStack(spacing: 9) {
                Image(systemName: tab.symbol)
                    .font(.system(size: 12.5))
                    .frame(width: 16)
                Text(tab.localizedTitle(using: coordinator))
                    .font(.system(size: 13, weight: selectedTab == tab ? .semibold : .regular))
                    .lineLimit(1)
                Spacer(minLength: 4)
                sidebarRowAccessory(for: tab)
            }
            .foregroundStyle(selectedTab == tab ? IdiolectTheme.textPrimary : IdiolectTheme.textSecondary)
            .padding(.horizontal, 10)
            .padding(.vertical, 8)
            .contentShape(Rectangle())
            .background(
                RoundedRectangle(cornerRadius: 7, style: .continuous)
                    .fill(selectedTab == tab ? IdiolectTheme.selectionFill : Color.clear)
            )
        }
        .buttonStyle(.plain)
    }

    @ViewBuilder
    private func sidebarRowAccessory(for tab: StudioTab) -> some View {
        switch tab {
        case .personalization:
            if coordinator.hasAnyUnseenPersonalization {
                Text("NEW")
                    .font(.system(size: 9, weight: .bold, design: .monospaced))
                    .foregroundStyle(IdiolectTheme.primaryButtonFg)
                    .padding(.horizontal, 5)
                    .padding(.vertical, 1.5)
                    .background(Capsule().fill(IdiolectTheme.statusEmerald))
            }

        case .writingStyle:
            EmptyView()

        case .voiceAdaptation:
            if coordinator.mlxRuntimeStatus.isTrainingPersonal {
                let pct = Int(round(coordinator.personalTrainingProgress * 100))
                HStack(spacing: 4) {
                    ProgressView()
                        .controlSize(.mini)
                    Text("\(pct)%")
                        .font(.system(size: 9.5, weight: .semibold, design: .monospaced))
                        .foregroundStyle(IdiolectTheme.statusEmerald)
                }
            } else if coordinator.recentlyCompletedPersonalTraining {
                Image(systemName: "checkmark.circle.fill")
                    .font(.system(size: 11.5))
                    .foregroundStyle(IdiolectTheme.statusEmerald)
            } else if coordinator.mlxRuntimeStatus.personalPendingCount > 0 {
                Text("\(min(coordinator.mlxRuntimeStatus.personalPendingCount, DictationCoordinator.personalAutoTrainThreshold))/\(DictationCoordinator.personalAutoTrainThreshold)")
                    .font(.system(size: 9.5, weight: .medium, design: .monospaced))
                    .foregroundStyle(IdiolectTheme.textMuted)
                    .padding(.horizontal, 5)
                    .padding(.vertical, 1.5)
                    .background(Capsule().fill(IdiolectTheme.surfaceElevated))
            }

        case .inputSettings:
            if !coordinator.hasAllRequiredPermissions {
                IdiolectStatusDot(tone: .warning)
            }

        case .modelSettings:
            if coordinator.isWarmingUpMLX {
                ProgressView()
                    .controlSize(.mini)
            }

        case .privacySettings:
            if coordinator.hasAvailableUpdate {
                IdiolectStatusDot(tone: .active)
            }

        case .overview:
            EmptyView()
        }
    }

    // MARK: - Live Sidebar Footer

    private var sidebarFooter: some View {
        VStack(alignment: .leading, spacing: 8) {
            if coordinator.mlxRuntimeStatus.isTrainingPersonal {
                let step = coordinator.mlxRuntimeStatus.personalTrainStep
                let total = max(1, coordinator.mlxRuntimeStatus.personalTrainTotalSteps)
                let loss = coordinator.mlxRuntimeStatus.personalTrainLoss

                Button {
                    selectedTab = .voiceAdaptation
                } label: {
                    VStack(alignment: .leading, spacing: 6) {
                        HStack(spacing: 6) {
                            ProgressView()
                                .controlSize(.mini)
                            Text(coordinator.t("목소리 학습 중", "Training Voice", ja: "声の学習中", zh: "语音训练中"))
                                .font(.system(size: 11, weight: .semibold))
                                .foregroundStyle(IdiolectTheme.statusEmerald)
                            Spacer()
                            Text("\(step)/\(total)")
                                .font(.system(size: 10, weight: .semibold, design: .monospaced))
                                .foregroundStyle(IdiolectTheme.textSecondary)
                        }

                        ProgressView(value: coordinator.personalTrainingProgress, total: 1.0)
                            .tint(IdiolectTheme.statusEmerald)

                        if loss > 0 {
                            Text(String(format: "Personal LoRA · loss %.3f", loss))
                                .font(.system(size: 9.5, design: .monospaced))
                                .foregroundStyle(IdiolectTheme.textMuted)
                        }
                    }
                    .padding(10)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .background(
                        RoundedRectangle(cornerRadius: 9, style: .continuous)
                            .fill(IdiolectTheme.statusEmerald.opacity(0.09))
                            .overlay(
                                RoundedRectangle(cornerRadius: 9, style: .continuous)
                                    .strokeBorder(IdiolectTheme.statusEmerald.opacity(0.32), lineWidth: 1)
                            )
                    )
                    .contentShape(Rectangle())
                }
                .buttonStyle(.plain)
            } else if coordinator.recentlyCompletedPersonalTraining {
                Button {
                    selectedTab = .voiceAdaptation
                } label: {
                    HStack(spacing: 6) {
                        Image(systemName: "checkmark.circle.fill")
                            .font(.system(size: 11.5))
                            .foregroundStyle(IdiolectTheme.statusEmerald)
                        Text(coordinator.t("목소리 적응 완료", "Voice Adapted", ja: "声の適応完了", zh: "声音适应完成"))
                            .font(.system(size: 11, weight: .semibold))
                            .foregroundStyle(IdiolectTheme.statusEmerald)
                        Spacer()
                    }
                    .padding(.horizontal, 10)
                    .padding(.vertical, 8)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .background(
                        RoundedRectangle(cornerRadius: 8, style: .continuous)
                            .fill(IdiolectTheme.statusEmerald.opacity(0.10))
                    )
                    .contentShape(Rectangle())
                }
                .buttonStyle(.plain)
            }

            if !coordinator.hasAllRequiredPermissions && selectedTab != .inputSettings {
                Button {
                    selectedTab = .inputSettings
                } label: {
                    HStack(spacing: 6) {
                        IdiolectStatusDot(tone: .warning)
                        Text(coordinator.t("권한 설정 필요", "Permissions needed", ja: "権限の設定が必要", zh: "需要配置权限"))
                            .font(.system(size: 11, weight: .medium))
                            .foregroundStyle(IdiolectTheme.statusAmber)
                        Spacer()
                        Image(systemName: "chevron.right")
                            .font(.system(size: 9.5, weight: .semibold))
                            .foregroundStyle(IdiolectTheme.statusAmber.opacity(0.8))
                    }
                    .padding(.horizontal, 10)
                    .padding(.vertical, 7)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .background(
                        RoundedRectangle(cornerRadius: 8, style: .continuous)
                            .fill(IdiolectTheme.statusAmber.opacity(0.10))
                            .overlay(
                                RoundedRectangle(cornerRadius: 8, style: .continuous)
                                    .strokeBorder(IdiolectTheme.statusAmber.opacity(0.22), lineWidth: 0.8)
                            )
                    )
                    .contentShape(Rectangle())
                }
                .buttonStyle(.plain)
            }

            // Subtle, quiet footer line (no distracting status card/dot in normal state)
            HStack(spacing: 6) {
                Text("v\(AppUpdateChecker.currentVersion)")
                    .font(.system(size: 10.5, design: .monospaced))
                    .foregroundStyle(IdiolectTheme.textMuted.opacity(0.7))
                Spacer()
                Button {
                    selectedTab = .inputSettings
                } label: {
                    Text(coordinator.hotkeyBinding.localizedLabel(lang: coordinator.uiLanguage))
                        .font(.system(size: 10.5, weight: .medium, design: .monospaced))
                        .foregroundStyle(IdiolectTheme.textMuted)
                }
                .buttonStyle(.plain)
                .help(coordinator.t("단축키 설정으로 이동", "Open shortcut settings"))
            }
            .padding(.horizontal, 10)
            .padding(.vertical, 4)
        }
    }
}
