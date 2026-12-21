import SwiftUI

struct IdiolectPrimaryButton: View {
    let title: String
    var systemImage: String? = nil
    var isDisabled: Bool = false
    let action: () -> Void

    @State private var isHovered = false

    var body: some View {
        Button(action: action) {
            HStack(spacing: 6) {
                if let systemImage {
                    Image(systemName: systemImage)
                        .font(.system(size: 11.5, weight: .semibold))
                }
                Text(title)
                    .font(.system(size: 12.5, weight: .semibold))
            }
            .foregroundStyle(IdiolectTheme.primaryButtonFg)
            .padding(.horizontal, 14)
            .padding(.vertical, 7)
            .contentShape(Rectangle())
            .background(
                RoundedRectangle(cornerRadius: IdiolectTheme.cornerRadiusControl, style: .continuous)
                    .fill(
                        isDisabled
                            ? IdiolectTheme.primaryButtonBg.opacity(0.35)
                            : (isHovered ? IdiolectTheme.primaryButtonBg.opacity(0.84) : IdiolectTheme.primaryButtonBg)
                    )
            )
        }
        .buttonStyle(.plain)
        .disabled(isDisabled)
        .onHover { isHovered = $0 }
    }
}

struct IdiolectSecondaryButton: View {
    let title: String
    var systemImage: String? = nil
    var isDisabled: Bool = false
    let action: () -> Void

    @State private var isHovered = false

    var body: some View {
        Button(action: action) {
            HStack(spacing: 6) {
                if let systemImage {
                    Image(systemName: systemImage)
                        .font(.system(size: 11.5, weight: .medium))
                }
                Text(title)
                    .font(.system(size: 12, weight: .medium))
            }
            .foregroundStyle(isDisabled ? IdiolectTheme.textMuted : IdiolectTheme.textPrimary)
            .padding(.horizontal, 11)
            .padding(.vertical, 6.5)
            .contentShape(Rectangle())
            .background(
                RoundedRectangle(cornerRadius: IdiolectTheme.cornerRadiusControl, style: .continuous)
                    .fill(isHovered && !isDisabled ? IdiolectTheme.surfaceElevated : IdiolectTheme.surfaceInput)
                    .overlay(
                        RoundedRectangle(cornerRadius: IdiolectTheme.cornerRadiusControl, style: .continuous)
                            .strokeBorder(
                                isHovered && !isDisabled ? IdiolectTheme.borderFocus : IdiolectTheme.borderHairline,
                                lineWidth: 1
                            )
                    )
            )
        }
        .buttonStyle(.plain)
        .disabled(isDisabled)
        .onHover { isHovered = $0 }
    }
}

struct IdiolectGhostButton: View {
    let title: String
    var systemImage: String? = nil
    let action: () -> Void

    @State private var isHovered = false

    var body: some View {
        Button(action: action) {
            HStack(spacing: 5) {
                if let systemImage {
                    Image(systemName: systemImage)
                        .font(.system(size: 11, weight: .medium))
                }
                Text(title)
                    .font(.system(size: 12, weight: .medium))
            }
            .foregroundStyle(isHovered ? IdiolectTheme.textPrimary : IdiolectTheme.textSecondary)
            .padding(.horizontal, 8)
            .padding(.vertical, 5)
            .contentShape(Rectangle())
            .background(
                RoundedRectangle(cornerRadius: 6, style: .continuous)
                    .fill(isHovered ? IdiolectTheme.selectionFill : Color.clear)
            )
        }
        .buttonStyle(.plain)
        .onHover { isHovered = $0 }
    }
}

/// Compact icon button with instant hover highlight and crisp floating tooltip label.
struct IdiolectIconTooltipButton: View {
    let systemImage: String
    let tooltip: String
    var destructive: Bool = false
    let action: () -> Void

    @State private var isHovered = false

    var body: some View {
        Button(action: action) {
            Image(systemName: systemImage)
                .font(.system(size: 11.5, weight: .medium))
                .foregroundStyle(
                    isHovered
                        ? (destructive ? IdiolectTheme.statusAmber : IdiolectTheme.textPrimary)
                        : IdiolectTheme.textMuted
                )
                .frame(width: 24, height: 24)
                .background(
                    RoundedRectangle(cornerRadius: 6, style: .continuous)
                        .fill(isHovered ? IdiolectTheme.selectionFill : Color.clear)
                )
                .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .help(tooltip)
        .onHover { hovering in
            withAnimation(.easeOut(duration: 0.12)) {
                isHovered = hovering
            }
        }
        .overlay(alignment: .top) {
            if isHovered {
                Text(tooltip)
                    .font(.system(size: 10.5, weight: .medium))
                    .foregroundStyle(IdiolectTheme.textPrimary)
                    .fixedSize()
                    .padding(.horizontal, 8)
                    .padding(.vertical, 4)
                    .background(
                        RoundedRectangle(cornerRadius: 6, style: .continuous)
                            .fill(IdiolectTheme.surfaceElevated)
                            .shadow(color: Color.black.opacity(0.22), radius: 6, y: 2)
                    )
                    .overlay(
                        RoundedRectangle(cornerRadius: 6, style: .continuous)
                            .strokeBorder(IdiolectTheme.borderHairline, lineWidth: 0.8)
                    )
                    .offset(y: -30)
                    .allowsHitTesting(false)
                    .transition(.opacity)
            }
        }
        .zIndex(isHovered ? 50 : 0)
    }
}

struct IdiolectTextField: View {
    let placeholder: String
    @Binding var text: String
    var axis: Axis = .horizontal
    var minHeight: CGFloat? = nil
    var onSubmit: (() -> Void)? = nil

    @FocusState private var isFocused: Bool

    var body: some View {
        TextField(placeholder, text: $text, axis: axis)
            .textFieldStyle(.plain)
            .font(.system(size: 12.5))
            .foregroundStyle(IdiolectTheme.textPrimary)
            .focused($isFocused)
            .onSubmit { onSubmit?() }
            .padding(.horizontal, 10)
            .padding(.vertical, 8)
            .frame(minHeight: minHeight, alignment: .topLeading)
            .background(
                RoundedRectangle(cornerRadius: IdiolectTheme.cornerRadiusControl, style: .continuous)
                    .fill(IdiolectTheme.surfaceInput)
                    .overlay(
                        RoundedRectangle(cornerRadius: IdiolectTheme.cornerRadiusControl, style: .continuous)
                            .strokeBorder(
                                isFocused ? IdiolectTheme.borderFocus : IdiolectTheme.borderHairline,
                                lineWidth: 1
                            )
                    )
            )
    }
}

struct IdiolectKeycap: View {
    let text: String

    var body: some View {
        Text(text)
            .font(.system(size: 10.5, weight: .medium, design: .monospaced))
            .foregroundStyle(IdiolectTheme.textSecondary)
            .padding(.horizontal, 6)
            .padding(.vertical, 2.5)
            .background(
                RoundedRectangle(cornerRadius: 5, style: .continuous)
                    .fill(IdiolectTheme.surfaceInput)
                    .overlay(
                        RoundedRectangle(cornerRadius: 5, style: .continuous)
                            .strokeBorder(IdiolectTheme.borderHairline, lineWidth: 1)
                    )
            )
    }
}

struct IdiolectStatusDot: View {
    enum Tone {
        case active
        case warning
        case danger
        case muted
    }

    let tone: Tone

    private var color: Color {
        switch tone {
        case .active: return IdiolectTheme.statusEmerald
        case .warning: return IdiolectTheme.statusAmber
        case .danger: return IdiolectTheme.statusCoral
        case .muted: return IdiolectTheme.textMuted
        }
    }

    var body: some View {
        Circle()
            .fill(color)
            .frame(width: 6, height: 6)
            .accessibilityHidden(true)
    }
}

struct IdiolectBadge: View {
    let text: String
    var tone: IdiolectStatusDot.Tone = .muted

    private var tint: Color {
        switch tone {
        case .active: return IdiolectTheme.statusEmerald
        case .warning: return IdiolectTheme.statusAmber
        case .danger: return IdiolectTheme.statusCoral
        case .muted: return IdiolectTheme.textSecondary
        }
    }

    var body: some View {
        HStack(spacing: 5) {
            if tone != .muted {
                IdiolectStatusDot(tone: tone)
            }
            Text(text)
                .font(.system(size: 10.5, weight: .medium))
                .foregroundStyle(tone == .muted ? IdiolectTheme.textSecondary : tint)
        }
        .padding(.horizontal, 8)
        .padding(.vertical, 3)
        .background(
            Capsule(style: .continuous)
                .fill(tint.opacity(tone == .muted ? 0.08 : 0.12))
                .overlay(
                    Capsule(style: .continuous)
                        .strokeBorder(tint.opacity(tone == .muted ? 0.12 : 0.22), lineWidth: 0.8)
                )
        )
    }
}

struct IdiolectSegmentedControl<Option: Hashable & Identifiable>: View {
    let options: [Option]
    @Binding var selection: Option
    let label: (Option) -> String

    var body: some View {
        HStack(spacing: 2) {
            ForEach(options) { option in
                let selected = option == selection
                Button {
                    selection = option
                } label: {
                    Text(label(option))
                        .font(.system(size: 11.5, weight: selected ? .semibold : .regular))
                        .foregroundStyle(selected ? IdiolectTheme.textPrimary : IdiolectTheme.textSecondary)
                        .padding(.horizontal, 10)
                        .padding(.vertical, 5)
                        .contentShape(Rectangle())
                        .background(
                            RoundedRectangle(cornerRadius: 6, style: .continuous)
                                .fill(selected ? IdiolectTheme.surfaceElevated : Color.clear)
                                .overlay(
                                    RoundedRectangle(cornerRadius: 6, style: .continuous)
                                        .strokeBorder(selected ? IdiolectTheme.borderHairline : Color.clear, lineWidth: 0.8)
                                )
                        )
                }
                .buttonStyle(.plain)
            }
        }
        .padding(3)
        .background(
            RoundedRectangle(cornerRadius: 8, style: .continuous)
                .fill(IdiolectTheme.surfaceInput)
                .overlay(
                    RoundedRectangle(cornerRadius: 8, style: .continuous)
                        .strokeBorder(IdiolectTheme.borderHairline, lineWidth: 1)
                )
        )
    }
}

struct IdiolectMenuPicker<Option: Hashable>: View {
    @Binding var selection: Option
    let title: String
    let options: [(Option, String)]

    var body: some View {
        Menu {
            ForEach(Array(options.enumerated()), id: \.offset) { _, item in
                Button {
                    selection = item.0
                } label: {
                    HStack {
                        Text(item.1)
                        if item.0 == selection {
                            Image(systemName: "checkmark")
                        }
                    }
                }
            }
        } label: {
            HStack(spacing: 6) {
                Text(title)
                    .font(.system(size: 12, weight: .medium))
                    .foregroundStyle(IdiolectTheme.textPrimary)
                    .lineLimit(1)
                Spacer(minLength: 4)
                Image(systemName: "chevron.up.chevron.down")
                    .font(.system(size: 9.5, weight: .semibold))
                    .foregroundStyle(IdiolectTheme.textMuted)
            }
            .padding(.horizontal, 10)
            .padding(.vertical, 6)
            .background(
                RoundedRectangle(cornerRadius: IdiolectTheme.cornerRadiusControl, style: .continuous)
                    .fill(IdiolectTheme.surfaceInput)
                    .overlay(
                        RoundedRectangle(cornerRadius: IdiolectTheme.cornerRadiusControl, style: .continuous)
                            .strokeBorder(IdiolectTheme.borderHairline, lineWidth: 1)
                    )
            )
        }
        .menuStyle(.borderlessButton)
    }
}

struct IdiolectSectionHeader: View {
    let title: String
    let subtitle: String?

    init(_ title: String, subtitle: String? = nil) {
        self.title = title
        self.subtitle = subtitle
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 3) {
            Text(title)
                .font(.system(size: 19, weight: .semibold))
                .foregroundStyle(IdiolectTheme.textPrimary)
            if let subtitle {
                Text(subtitle)
                    .font(.system(size: 12.5))
                    .foregroundStyle(IdiolectTheme.textSecondary)
            }
        }
    }
}

struct HotkeyRecorderControl: View {
    @Binding var binding: HotkeyBinding
    let hotkeyManager: HotkeyManager
    var uiLanguage: AppUILanguage = .system

    @State private var isRecording = false
    @State private var pendingModifierKeyCode: UInt16?
    @State private var localMonitor: Any?

    var body: some View {
        HStack(spacing: 8) {
            Button {
                if isRecording {
                    stopRecording()
                } else {
                    startRecording()
                }
            } label: {
                HStack(spacing: 7) {
                    if isRecording {
                        IdiolectStatusDot(tone: .warning)
                        Text(L10n.t("원하는 키 또는 조합을 누르세요 (Esc 취소)", "Press any key or combo (Esc to cancel)", ja: "キーまたは組み合わせを押してください (Escでキャンセル)", zh: "按下任意键或组合键 (Esc取消)", lang: uiLanguage))
                            .font(.system(size: 12, weight: .medium))
                            .foregroundStyle(IdiolectTheme.textPrimary)
                    } else {
                        Image(systemName: "keyboard")
                            .font(.system(size: 11.5))
                            .foregroundStyle(IdiolectTheme.textSecondary)
                        Text(binding.localizedLabel(lang: uiLanguage))
                            .font(.system(size: 12, weight: .semibold, design: .monospaced))
                            .foregroundStyle(IdiolectTheme.textPrimary)
                        Text(L10n.t("클릭해 변경", "Click to change", ja: "クリックで変更", zh: "点击修改", lang: uiLanguage))
                            .font(.system(size: 11))
                            .foregroundStyle(IdiolectTheme.textMuted)
                    }
                }
                .padding(.horizontal, 11)
                .padding(.vertical, 6.5)
                .contentShape(Rectangle())
                .background(
                    RoundedRectangle(cornerRadius: IdiolectTheme.cornerRadiusControl, style: .continuous)
                        .fill(isRecording ? IdiolectTheme.surfaceElevated : IdiolectTheme.surfaceInput)
                        .overlay(
                            RoundedRectangle(cornerRadius: IdiolectTheme.cornerRadiusControl, style: .continuous)
                                .strokeBorder(
                                    isRecording ? IdiolectTheme.statusAmber.opacity(0.65) : IdiolectTheme.borderHairline,
                                    lineWidth: 1
                                )
                        )
                )
            }
            .buttonStyle(.plain)

            if binding != .defaultRightOption && !isRecording {
                IdiolectGhostButton(title: L10n.t("기본값", "Reset", ja: "デフォルト", zh: "恢复默认", lang: uiLanguage)) {
                    binding = .defaultRightOption
                }
            }
        }
        .onDisappear {
            stopRecording()
        }
    }

    private func startRecording() {
        isRecording = true
        pendingModifierKeyCode = nil
        hotkeyManager.isRecordingShortcut = true

        localMonitor = NSEvent.addLocalMonitorForEvents(matching: [.keyDown, .flagsChanged]) { event in
            if event.type == .keyDown {
                let code = event.keyCode
                let mods = event.modifierFlags.intersection([.option, .command, .control, .shift, .function])
                if code == 53 && mods.isEmpty {
                    stopRecording()
                    return nil
                }
                let cgMods = HotkeyManager.cgFlags(from: mods)
                let label = Self.formatCombo(mods: mods, keyCode: code)
                binding = HotkeyBinding(
                    keyCode: code,
                    requiredModifiersRaw: cgMods.rawValue,
                    isModifierOnly: false,
                    displayLabel: label
                )
                stopRecording()
                return nil
            }

            if event.type == .flagsChanged {
                let code = event.keyCode
                let mods = event.modifierFlags.intersection([.option, .command, .control, .shift, .function])
                if !mods.isEmpty {
                    // Track solo modifier press
                    if Self.isSingleModifierFlag(mods) {
                        pendingModifierKeyCode = code
                    } else {
                        pendingModifierKeyCode = nil
                    }
                } else if let soloCode = pendingModifierKeyCode {
                    // Released without pressing any normal key -> single-modifier PTT key!
                    binding = HotkeyBinding(
                        keyCode: soloCode,
                        requiredModifiersRaw: 0,
                        isModifierOnly: true,
                        displayLabel: HotkeyBinding.keyName(for: soloCode)
                    )
                    stopRecording()
                }
                return nil
            }
            return event
        }
    }

    private func stopRecording() {
        if let monitor = localMonitor {
            NSEvent.removeMonitor(monitor)
            localMonitor = nil
        }
        pendingModifierKeyCode = nil
        isRecording = false
        hotkeyManager.isRecordingShortcut = false
    }

    private static func isSingleModifierFlag(_ mods: NSEvent.ModifierFlags) -> Bool {
        let flags: [NSEvent.ModifierFlags] = [.option, .command, .control, .shift, .function]
        return flags.filter { mods.contains($0) }.count == 1
    }

    private static func formatCombo(mods: NSEvent.ModifierFlags, keyCode: UInt16) -> String {
        var prefix = ""
        if mods.contains(.control) { prefix += "⌃ " }
        if mods.contains(.option) { prefix += "⌥ " }
        if mods.contains(.shift) { prefix += "⇧ " }
        if mods.contains(.command) { prefix += "⌘ " }
        if mods.contains(.function) { prefix += "Fn " }
        return prefix + HotkeyBinding.keyName(for: keyCode)
    }
}
