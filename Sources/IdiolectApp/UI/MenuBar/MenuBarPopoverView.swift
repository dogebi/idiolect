import SwiftUI

struct MenuBarPopoverView: View {
    @Bindable var coordinator: DictationCoordinator

    private var mlxStatus: IdiolectMLXRuntimeStatus {
        coordinator.mlxRuntimeStatus
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            HStack(spacing: 10) {
                Image(nsImage: NSApp.applicationIconImage)
                    .resizable()
                    .interpolation(.high)
                    .frame(width: 20, height: 20)
                    .clipShape(RoundedRectangle(cornerRadius: 5, style: .continuous))
                    .frame(width: 28, height: 28)
                    .background(
                        RoundedRectangle(cornerRadius: 7, style: .continuous)
                            .fill(IdiolectTheme.surfaceElevated)
                            .overlay(
                                RoundedRectangle(cornerRadius: 7, style: .continuous)
                                    .strokeBorder(IdiolectTheme.borderHairline, lineWidth: 1)
                            )
                    )

                VStack(alignment: .leading, spacing: 2) {
                    HStack(spacing: 6) {
                        Text("Idiolect")
                            .font(.system(size: 13.5, weight: .semibold))
                            .foregroundStyle(IdiolectTheme.textPrimary)
                        IdiolectStatusDot(tone: coordinator.eventTapActive ? .active : .warning)
                    }
                    Text(
                        coordinator.eventTapActive
                            ? coordinator.t(
                                "\(coordinator.hotkeyBinding.shortHint) 누르고 말하기",
                                "Hold \(coordinator.hotkeyBinding.shortHint) to speak",
                                ja: "\(coordinator.hotkeyBinding.shortHint) を押して話す",
                                zh: "按住 \(coordinator.hotkeyBinding.shortHint) 说话"
                            )
                            : coordinator.t(
                                "손쉬운 사용 권한 필요",
                                "Accessibility required",
                                ja: "アクセシビリティ権限が必要",
                                zh: "需要辅助功能权限"
                            )
                    )
                    .font(.system(size: 11))
                    .foregroundStyle(IdiolectTheme.textSecondary)
                }

                Spacer()

                IdiolectPrimaryButton(title: coordinator.t("열기", "Open", ja: "開く", zh: "打开")) {
                    AppWindowManager.shared.showStudio(coordinator: coordinator)
                }
            }

            if mlxStatus.isTrainingPersonal {
                let step = mlxStatus.personalTrainStep
                let total = max(1, mlxStatus.personalTrainTotalSteps)
                Button {
                    AppWindowManager.shared.showStudio(coordinator: coordinator, tab: .voiceAdaptation)
                } label: {
                    VStack(alignment: .leading, spacing: 6) {
                        HStack(spacing: 6) {
                            ProgressView()
                                .controlSize(.mini)
                            Text(coordinator.t("목소리 적응 학습 중", "Adapting your voice", ja: "声の適応学習中", zh: "正在适应你的声音"))
                                .font(.system(size: 11.5, weight: .semibold))
                                .foregroundStyle(IdiolectTheme.statusEmerald)
                            Spacer()
                            Text("\(step)/\(total)")
                                .font(.system(size: 10.5, weight: .semibold, design: .monospaced))
                                .foregroundStyle(IdiolectTheme.textSecondary)
                        }
                        ProgressView(value: coordinator.personalTrainingProgress, total: 1.0)
                            .tint(IdiolectTheme.statusEmerald)
                    }
                    .padding(10)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .background(
                        RoundedRectangle(cornerRadius: 8, style: .continuous)
                            .fill(IdiolectTheme.statusEmerald.opacity(0.09))
                            .overlay(
                                RoundedRectangle(cornerRadius: 8, style: .continuous)
                                    .strokeBorder(IdiolectTheme.statusEmerald.opacity(0.30), lineWidth: 1)
                            )
                    )
                    .contentShape(Rectangle())
                }
                .buttonStyle(.plain)
            } else if coordinator.recentlyCompletedPersonalTraining {
                Button {
                    AppWindowManager.shared.showStudio(coordinator: coordinator, tab: .voiceAdaptation)
                } label: {
                    HStack(spacing: 6) {
                        Image(systemName: "checkmark.circle.fill")
                            .font(.system(size: 11.5))
                            .foregroundStyle(IdiolectTheme.statusEmerald)
                        Text(coordinator.t("내 목소리 적응이 완료되었어요", "Voice adaptation completed", ja: "声の適応が完了しました", zh: "声音适应已完成"))
                            .font(.system(size: 11.5, weight: .medium))
                            .foregroundStyle(IdiolectTheme.statusEmerald)
                        Spacer()
                    }
                    .padding(.horizontal, 10)
                    .padding(.vertical, 7)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .background(
                        RoundedRectangle(cornerRadius: 8, style: .continuous)
                            .fill(IdiolectTheme.statusEmerald.opacity(0.10))
                    )
                    .contentShape(Rectangle())
                }
                .buttonStyle(.plain)
            }

            Divider().overlay(IdiolectTheme.borderHairline)

            VStack(spacing: 8) {
                Button {
                    AppWindowManager.shared.showStudio(coordinator: coordinator, tab: .modelSettings)
                } label: {
                    HStack {
                        Text(coordinator.t("음성 엔진", "Engine", ja: "エンジン", zh: "语音引擎"))
                            .font(.system(size: 11.5))
                            .foregroundStyle(IdiolectTheme.textMuted)
                        Spacer()
                        Text(coordinator.speechEngineKind.shortBadge)
                            .font(.system(size: 11.5, weight: .medium))
                            .foregroundStyle(IdiolectTheme.textPrimary)
                        Image(systemName: "chevron.right")
                            .font(.system(size: 9, weight: .semibold))
                            .foregroundStyle(IdiolectTheme.textMuted)
                    }
                    .contentShape(Rectangle())
                }
                .buttonStyle(.plain)

                Button {
                    AppWindowManager.shared.showStudio(coordinator: coordinator, tab: .voiceAdaptation)
                } label: {
                    HStack {
                        Text(coordinator.t("목소리 학습", "Voice Learning", ja: "声の学習", zh: "语音适应"))
                            .font(.system(size: 11.5))
                            .foregroundStyle(IdiolectTheme.textMuted)
                        Spacer()
                        if mlxStatus.isTrainingPersonal {
                            Text(coordinator.t("학습 중...", "Training...", ja: "学習中...", zh: "训练中..."))
                                .font(.system(size: 11.5, weight: .semibold))
                                .foregroundStyle(IdiolectTheme.statusEmerald)
                        } else if mlxStatus.personalLoraActive {
                            Text(coordinator.t("적응됨", "Adapted", ja: "適応済み", zh: "已适应"))
                                .font(.system(size: 11.5, weight: .medium))
                                .foregroundStyle(IdiolectTheme.statusEmerald)
                        } else {
                            Text("\(min(mlxStatus.personalPendingCount, DictationCoordinator.personalAutoTrainThreshold))/\(DictationCoordinator.personalAutoTrainThreshold)")
                                .font(.system(size: 11, weight: .medium, design: .monospaced))
                                .foregroundStyle(IdiolectTheme.textSecondary)
                        }
                        Image(systemName: "chevron.right")
                            .font(.system(size: 9, weight: .semibold))
                            .foregroundStyle(IdiolectTheme.textMuted)
                    }
                    .contentShape(Rectangle())
                }
                .buttonStyle(.plain)
            }

            if !coordinator.eventTapActive {
                VStack(alignment: .leading, spacing: 6) {
                    Text(coordinator.hotkeyTransportLabel)
                        .font(.system(size: 10.5))
                        .foregroundStyle(IdiolectTheme.textMuted)
                    IdiolectSecondaryButton(
                        title: coordinator.t("손쉬운 사용 권한 켜기", "Enable Accessibility", ja: "アクセシビリティを有効化", zh: "开启辅助功能权限"),
                        systemImage: "cursorarrow.click.2"
                    ) {
                        coordinator.openAccessibilitySettings()
                    }
                }
            }

            Divider().overlay(IdiolectTheme.borderHairline)

            HStack {
                IdiolectGhostButton(title: coordinator.t("초기 설정", "Setup", ja: "初期設定", zh: "初始设置")) {
                    AppWindowManager.shared.showOnboarding(coordinator: coordinator)
                }
                Spacer()
                IdiolectGhostButton(title: coordinator.t("종료", "Quit", ja: "終了", zh: "退出")) {
                    NSApp.terminate(nil)
                }
            }
        }
        .padding(14)
        .frame(width: 280)
        .fixedSize(horizontal: false, vertical: true)
        .background(IdiolectTheme.canvasBg)
        .task {
            await coordinator.refreshMLXStatus()
        }
    }
}
