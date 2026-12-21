import AppKit
import SwiftUI

/// Dedicated, breathable Writing Style & Punctuation settings view
/// (Global defaults, per-app exceptions, and custom spoken fillers).
struct WritingStyleView: View {
    @Bindable var coordinator: DictationCoordinator

    @State private var newFiller: String = ""
    @State private var showAddAppPopover: Bool = false

    private var activeApps: [AppStyleOverride] {
        coordinator.snapshot.appOverrides
            .filter { $0.bundleId != "com.leejongmin.idiolect" }
            .sorted { a, b in
                if a.useCustomStyle != b.useCustomStyle { return a.useCustomStyle && !b.useCustomStyle }
                if a.useCount != b.useCount { return a.useCount > b.useCount }
                return a.appName.localizedCaseInsensitiveCompare(b.appName) == .orderedAscending
            }
    }

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 24) {
                IdiolectSectionHeader(
                    coordinator.t("문체 · 문장부호", "Style & Punctuation", ja: "文体・句読点", zh: "文风与标点"),
                    subtitle: coordinator.t(
                        "입력되는 문장의 마침표, 문장부호, 말투를 정합니다.",
                        "Control trailing periods, punctuation, and tone."
                    )
                )

                // 1. Global Defaults
                VStack(alignment: .leading, spacing: 10) {
                    sectionTitle(coordinator.t("기본 설정 (모든 앱)", "Default (All Apps)"))

                    VStack(spacing: 0) {
                        settingRow(
                            title: coordinator.t("문장 끝 마침표 (.)", "Trailing Period (.)"),
                            hint: coordinator.t("끄면 문장 끝의 마침표를 지우고 입력합니다.", "Strips trailing '.' when turned off.")
                        ) {
                            Toggle("", isOn: Binding(
                                get: { coordinator.globalAppendPeriod },
                                set: { coordinator.globalAppendPeriod = $0 }
                            ))
                            .toggleStyle(.switch)
                            .labelsHidden()
                            .controlSize(.small)
                            .disabled(!coordinator.globalSmartPunctuation)
                        }

                        rowDivider

                        settingRow(
                            title: coordinator.t("문장부호 사용", "Punctuation"),
                            hint: coordinator.t("쉼표, 물음표, 느낌표 등을 자동으로 넣습니다.", "Adds commas, question marks, and periods.")
                        ) {
                            Toggle("", isOn: Binding(
                                get: { coordinator.globalSmartPunctuation },
                                set: { coordinator.globalSmartPunctuation = $0 }
                            ))
                            .toggleStyle(.switch)
                            .labelsHidden()
                            .controlSize(.small)
                        }

                        rowDivider

                        settingRow(
                            title: coordinator.t("추임새 자동 정리", "Remove Spoken Fillers", ja: "フィラー自動除去", zh: "自动清理语气词"),
                            hint: coordinator.t(
                                "끄면 '어, 음, 그러니까' 같은 추임새도 말한 그대로 받아씁니다.",
                                "Turn off for verbatim dictation that keeps 'um, uh, like' as spoken.",
                                ja: "オフにすると「えー、あのー」などもそのまま書き起こします。",
                                zh: "关闭后将保留“嗯、那个”等口语停顿词，按原话转写。"
                            )
                        ) {
                            Toggle("", isOn: Binding(
                                get: { coordinator.idiolectMLXConfig.removeFillersEnabled },
                                set: { coordinator.idiolectMLXConfig.removeFillersEnabled = $0 }
                            ))
                            .toggleStyle(.switch)
                            .labelsHidden()
                            .controlSize(.small)
                        }

                        rowDivider

                        settingRow(
                            title: coordinator.t("기본 말투", "Tone"),
                            hint: coordinator.t("구어체·간결은 메신저처럼 짧고 가볍게 정리합니다.", "Casual keeps sentences short like chat.")
                        ) {
                            Picker("", selection: Binding(
                                get: { coordinator.globalEndingTone == .casual ? EndingTone.casual : EndingTone.preserve },
                                set: { coordinator.globalEndingTone = $0 }
                            )) {
                                Text(coordinator.t("원문 유지", "Natural")).tag(EndingTone.preserve)
                                Text(coordinator.t("구어체·간결", "Casual")).tag(EndingTone.casual)
                            }
                            .pickerStyle(.segmented)
                            .labelsHidden()
                            .frame(width: 170)
                        }
                    }
                    .obsidianCard(cornerRadius: 12, padding: 0)
                }

                // 2. Per-App Exceptions
                VStack(alignment: .leading, spacing: 10) {
                    HStack {
                        sectionTitle(coordinator.t("앱별 예외 설정", "Per-App Exceptions"))
                        Spacer()
                        Button {
                            showAddAppPopover.toggle()
                        } label: {
                            HStack(spacing: 4) {
                                Image(systemName: "plus")
                                    .font(.system(size: 10, weight: .semibold))
                                Text(coordinator.t("앱 추가", "Add App"))
                                    .font(.system(size: 11.5, weight: .medium))
                            }
                            .foregroundStyle(IdiolectTheme.textSecondary)
                            .padding(.horizontal, 9)
                            .padding(.vertical, 4)
                            .background(RoundedRectangle(cornerRadius: 6, style: .continuous).fill(IdiolectTheme.surfaceElevated))
                        }
                        .buttonStyle(.plain)
                        .popover(isPresented: $showAddAppPopover, arrowEdge: .bottom) {
                            addAppPopover
                        }
                    }

                    if activeApps.isEmpty {
                        Text(coordinator.t(
                            "다른 앱에서 한 번 말하면 여기에 표시됩니다.",
                            "Apps appear here automatically once you dictate in them."
                        ))
                        .font(.system(size: 12))
                        .foregroundStyle(IdiolectTheme.textMuted)
                        .frame(maxWidth: .infinity, alignment: .leading)
                        .padding(16)
                        .obsidianCard(cornerRadius: 12, padding: 0)
                    } else {
                        VStack(spacing: 0) {
                            ForEach(Array(activeApps.enumerated()), id: \.element.bundleId) { idx, app in
                                if idx > 0 {
                                    rowDivider
                                }
                                appExceptionBlock(app)
                            }
                        }
                        .obsidianCard(cornerRadius: 12, padding: 0)
                    }
                }

                // 3. Custom Fillers
                VStack(alignment: .leading, spacing: 10) {
                    sectionTitle(coordinator.t("제거할 습관어", "Spoken Fillers to Remove"))

                    VStack(alignment: .leading, spacing: 12) {
                        HStack(spacing: 8) {
                            IdiolectTextField(
                                placeholder: coordinator.t("말버릇 입력 (예: 그니까, 약간)", "Add filler (e.g. um, basically)"),
                                text: $newFiller
                            ) {
                                addFiller()
                            }
                            IdiolectSecondaryButton(title: coordinator.t("추가", "Add")) {
                                addFiller()
                            }
                        }

                        if coordinator.snapshot.customFillers.isEmpty {
                            Text(coordinator.t(
                                "등록된 습관어가 없습니다. '음', '어' 같은 기본 추임새는 자동으로 정리됩니다.",
                                "No custom fillers yet. Common hesitations are cleaned automatically."
                            ))
                            .font(.system(size: 11.5))
                            .foregroundStyle(IdiolectTheme.textMuted)
                        } else {
                            FlowLayout(spacing: 6) {
                                ForEach(coordinator.snapshot.customFillers, id: \.self) { phrase in
                                    HStack(spacing: 5) {
                                        Text(phrase)
                                            .font(.system(size: 12))
                                            .foregroundStyle(IdiolectTheme.textPrimary)
                                        Button {
                                            coordinator.removeFiller(phrase)
                                        } label: {
                                            Image(systemName: "xmark")
                                                .font(.system(size: 8.5, weight: .bold))
                                                .foregroundStyle(IdiolectTheme.textMuted)
                                        }
                                        .buttonStyle(.plain)
                                    }
                                    .padding(.horizontal, 10)
                                    .padding(.vertical, 5)
                                    .background(Capsule().fill(IdiolectTheme.surfaceElevated))
                                }
                            }
                        }
                    }
                    .obsidianCard(cornerRadius: 12, padding: 16)
                }
            }
            .padding(28)
            .frame(maxWidth: 780, alignment: .leading)
            .frame(maxWidth: .infinity, alignment: .center)
        }
    }

    // MARK: - Subviews

    private func sectionTitle(_ text: String) -> some View {
        Text(text)
            .font(.system(size: 12, weight: .semibold))
            .foregroundStyle(IdiolectTheme.textSecondary)
    }

    private var rowDivider: some View {
        Divider()
            .overlay(IdiolectTheme.borderHairline)
            .padding(.leading, 16)
    }

    private func settingRow<Control: View>(
        title: String,
        hint: String,
        @ViewBuilder control: () -> Control
    ) -> some View {
        HStack(spacing: 16) {
            VStack(alignment: .leading, spacing: 2) {
                Text(title)
                    .font(.system(size: 13, weight: .medium))
                    .foregroundStyle(IdiolectTheme.textPrimary)
                Text(hint)
                    .font(.system(size: 11.5))
                    .foregroundStyle(IdiolectTheme.textMuted)
            }
            Spacer(minLength: 12)
            control()
        }
        .padding(.horizontal, 16)
        .padding(.vertical, 13)
    }

    private func appExceptionBlock(_ app: AppStyleOverride) -> some View {
        VStack(alignment: .leading, spacing: 0) {
            HStack(spacing: 12) {
                appIcon(bundleId: app.bundleId, fallbackCategory: app.category, size: 26)
                VStack(alignment: .leading, spacing: 1) {
                    Text(app.appName)
                        .font(.system(size: 13, weight: .medium))
                        .foregroundStyle(IdiolectTheme.textPrimary)
                    Text(app.useCustomStyle
                         ? coordinator.t("전용 설정 사용 중", "Custom override active")
                         : coordinator.t("기본 설정 사용 중", "Using default"))
                        .font(.system(size: 11))
                        .foregroundStyle(app.useCustomStyle ? IdiolectTheme.statusEmerald : IdiolectTheme.textMuted)
                }
                Spacer()
                Toggle("", isOn: Binding(
                    get: { app.useCustomStyle },
                    set: { enabled in
                        var updated = app
                        updated.useCustomStyle = enabled
                        if enabled {
                            updated.smartPunctuation = coordinator.globalSmartPunctuation
                            updated.appendPeriod = coordinator.globalAppendPeriod
                            updated.endingTone = coordinator.globalEndingTone
                            if let base = coordinator.snapshot.profiles.first(where: { $0.category == app.category }) {
                                updated.preferEnglishTechTerms = base.preferEnglishTechTerms
                            }
                        }
                        coordinator.saveAppOverride(updated)
                    }
                ))
                .toggleStyle(.switch)
                .labelsHidden()
                .controlSize(.small)
            }
            .padding(.horizontal, 16)
            .padding(.vertical, 12)

            if app.useCustomStyle {
                VStack(spacing: 10) {
                    HStack(spacing: 18) {
                        Toggle(coordinator.t("끝 마침표 (.)", "Trailing Period"), isOn: Binding(
                            get: { app.appendPeriod },
                            set: { val in
                                var u = app; u.appendPeriod = val
                                coordinator.saveAppOverride(u)
                            }
                        ))
                        .toggleStyle(.checkbox)
                        .disabled(!app.smartPunctuation)

                        Toggle(coordinator.t("문장부호", "Punctuation"), isOn: Binding(
                            get: { app.smartPunctuation },
                            set: { val in
                                var u = app; u.smartPunctuation = val
                                coordinator.saveAppOverride(u)
                            }
                        ))
                        .toggleStyle(.checkbox)

                        Toggle(coordinator.t("영문 기술 용어", "English Tech"), isOn: Binding(
                            get: { app.preferEnglishTechTerms },
                            set: { val in
                                var u = app; u.preferEnglishTechTerms = val
                                coordinator.saveAppOverride(u)
                            }
                        ))
                        .toggleStyle(.checkbox)

                        Spacer()

                        Picker("", selection: Binding(
                            get: { app.endingTone == .casual ? EndingTone.casual : EndingTone.preserve },
                            set: { val in
                                var u = app; u.endingTone = val
                                coordinator.saveAppOverride(u)
                            }
                        )) {
                            Text(coordinator.t("원문", "Natural")).tag(EndingTone.preserve)
                            Text(coordinator.t("구어체", "Casual")).tag(EndingTone.casual)
                        }
                        .pickerStyle(.segmented)
                        .labelsHidden()
                        .frame(width: 126)
                    }
                    .font(.system(size: 12))
                    .foregroundStyle(IdiolectTheme.textSecondary)
                }
                .padding(.horizontal, 16)
                .padding(.bottom, 14)
                .padding(.top, 2)
            }
        }
    }

    private var addAppPopover: some View {
        let candidates = coordinator.runningCandidateApps()
        return VStack(alignment: .leading, spacing: 8) {
            Text(coordinator.t("실행 중인 앱 추가", "Add Running App"))
                .font(.system(size: 12, weight: .semibold))
                .foregroundStyle(IdiolectTheme.textPrimary)

            if candidates.isEmpty {
                Text(coordinator.t("추가할 앱이 없습니다.", "No apps to add."))
                    .font(.system(size: 11.5))
                    .foregroundStyle(IdiolectTheme.textMuted)
                    .padding(.vertical, 6)
            } else {
                ScrollView {
                    VStack(spacing: 4) {
                        ForEach(candidates, id: \.bundleId) { cand in
                            Button {
                                coordinator.registerManualAppOverride(bundleId: cand.bundleId, appName: cand.appName)
                                showAddAppPopover = false
                            } label: {
                                HStack(spacing: 8) {
                                    appIcon(bundleId: cand.bundleId, fallbackCategory: .general, size: 18)
                                    Text(cand.appName)
                                        .font(.system(size: 12))
                                        .foregroundStyle(IdiolectTheme.textPrimary)
                                    Spacer()
                                }
                                .padding(.horizontal, 8)
                                .padding(.vertical, 5)
                                .contentShape(Rectangle())
                            }
                            .buttonStyle(.plain)
                        }
                    }
                }
                .frame(maxHeight: 200)
            }
        }
        .padding(14)
        .frame(width: 230)
    }

    @ViewBuilder
    private func appIcon(bundleId: String, fallbackCategory: AppCategory, size: CGFloat) -> some View {
        if let appURL = NSWorkspace.shared.urlForApplication(withBundleIdentifier: bundleId) {
            Image(nsImage: NSWorkspace.shared.icon(forFile: appURL.path))
                .resizable()
                .interpolation(.high)
                .frame(width: size, height: size)
                .clipShape(RoundedRectangle(cornerRadius: size * 0.22, style: .continuous))
        } else {
            Image(systemName: fallbackCategory.symbolName)
                .font(.system(size: size * 0.55, weight: .medium))
                .foregroundStyle(IdiolectTheme.textSecondary)
                .frame(width: size, height: size)
                .background(RoundedRectangle(cornerRadius: size * 0.22, style: .continuous).fill(IdiolectTheme.surfaceElevated))
        }
    }

    private func addFiller() {
        let trimmed = newFiller.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return }
        coordinator.addFiller(trimmed)
        newFiller = ""
    }
}
