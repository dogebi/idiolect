import AppKit
import SwiftUI

struct NotchMetrics: Equatable {
    let hasHardwareNotch: Bool
    let notchWidth: CGFloat
    let notchHeight: CGFloat
    let maxScreenWidth: CGFloat

    static let defaultFallback = NotchMetrics(
        hasHardwareNotch: false,
        notchWidth: 0,
        notchHeight: 36,
        maxScreenWidth: 1440
    )

    static func measure(for screen: NSScreen?) -> NotchMetrics {
        guard let screen else { return .defaultFallback }
        let safeTop = screen.safeAreaInsets.top
        let hasNotch = safeTop > 0

        var detectedWidth: CGFloat = 186
        if hasNotch,
           let leftRect = screen.auxiliaryTopLeftArea,
           let rightRect = screen.auxiliaryTopRightArea {
            let raw = screen.frame.width - leftRect.width - rightRect.width
            if raw > 100 && raw < 360 {
                detectedWidth = min(228, max(156, raw))
            }
        }

        let height: CGFloat = hasNotch ? max(safeTop, 34) : 36
        return NotchMetrics(
            hasHardwareNotch: hasNotch,
            notchWidth: hasNotch ? detectedWidth : 0,
            notchHeight: height,
            maxScreenWidth: screen.frame.width
        )
    }
}

@MainActor
@Observable
final class NotchHUDState {
    var isExpanded: Bool = false
    var metrics: NotchMetrics = .defaultFallback
}

struct NotchShape: Shape {
    var topShoulderRadius: CGFloat = 10
    var bottomCornerRadius: CGFloat = 18

    func path(in rect: CGRect) -> Path {
        var path = Path()
        let sr = min(topShoulderRadius, rect.width * 0.15, rect.height * 0.45)
        let br = min(bottomCornerRadius, (rect.width - sr * 2) * 0.45, rect.height * 0.65)

        // Start at top-left shoulder edge (flush to display bezel y=0)
        path.move(to: CGPoint(x: rect.minX, y: rect.minY))
        path.addLine(to: CGPoint(x: rect.maxX, y: rect.minY))

        // Concave outer top-right shoulder curving smoothly down into the right side wall
        path.addQuadCurve(
            to: CGPoint(x: rect.maxX - sr, y: rect.minY + sr),
            control: CGPoint(x: rect.maxX - sr, y: rect.minY)
        )

        // Right vertical wall down to bottom-right curve
        path.addLine(to: CGPoint(x: rect.maxX - sr, y: rect.maxY - br))

        // Convex bottom-right corner
        path.addQuadCurve(
            to: CGPoint(x: rect.maxX - sr - br, y: rect.maxY),
            control: CGPoint(x: rect.maxX - sr, y: rect.maxY)
        )

        // Bottom edge
        path.addLine(to: CGPoint(x: rect.minX + sr + br, y: rect.maxY))

        // Convex bottom-left corner
        path.addQuadCurve(
            to: CGPoint(x: rect.minX + sr, y: rect.maxY - br),
            control: CGPoint(x: rect.minX + sr, y: rect.maxY)
        )

        // Left vertical wall up to top-left shoulder
        path.addLine(to: CGPoint(x: rect.minX + sr, y: rect.minY + sr))

        // Concave outer top-left shoulder curving out to top-left edge
        path.addQuadCurve(
            to: CGPoint(x: rect.minX, y: rect.minY),
            control: CGPoint(x: rect.minX + sr, y: rect.minY)
        )

        path.closeSubpath()
        return path
    }
}

struct RootHUDContainerView: View {
    let coordinator: DictationCoordinator
    let hudState: NotchHUDState

    var body: some View {
        Group {
            if coordinator.hudPlacement == .notch {
                NotchHUDView(coordinator: coordinator, hudState: hudState)
            } else {
                BottomCapsuleHUDView(coordinator: coordinator, hudState: hudState)
            }
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: coordinator.hudPlacement == .notch ? .top : .bottom)
    }
}

struct NotchHUDView: View {
    let coordinator: DictationCoordinator
    let hudState: NotchHUDState
    @Environment(\.accessibilityReduceMotion) private var reduceMotion

    private var hasTrayContent: Bool {
        switch coordinator.phase {
        case .recording:
            return !(coordinator.committedTranscript.isEmpty && coordinator.volatileTranscript.isEmpty)
        case .copiedNeedsAccessibility, .learned, .error:
            return true
        default:
            return false
        }
    }

    private var compactWidth: CGFloat {
        let m = hudState.metrics
        return m.hasHardwareNotch ? (m.notchWidth + 132) : 210
    }

    private var expandedWidth: CGFloat {
        let m = hudState.metrics
        let desired = max(m.notchWidth + 230, 420)
        return min(desired, max(280, m.maxScreenWidth - 40))
    }

    private var targetWidth: CGFloat {
        if !hudState.isExpanded {
            return hudState.metrics.hasHardwareNotch ? max(140, hudState.metrics.notchWidth + 16) : 160
        }
        return hasTrayContent ? expandedWidth : compactWidth
    }

    private var targetHeight: CGFloat {
        let topH = hudState.metrics.notchHeight
        if !hudState.isExpanded {
            return hudState.metrics.hasHardwareNotch ? topH : 28
        }
        return hasTrayContent ? (topH + 34) : topH
    }

    var body: some View {
        VStack(spacing: 0) {
            // Top Wing Row (strictly avoids physical camera area in the middle)
            HStack(spacing: 0) {
                leftWing
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .padding(.leading, hudState.metrics.hasHardwareNotch ? 18 : 14)

                if hudState.metrics.hasHardwareNotch {
                    Color.clear
                        .frame(width: hudState.metrics.notchWidth, height: hudState.metrics.notchHeight)
                }

                rightWing
                    .frame(maxWidth: .infinity, alignment: .trailing)
                    .padding(.trailing, hudState.metrics.hasHardwareNotch ? 18 : 14)
            }
            .frame(height: hudState.metrics.notchHeight)
            .opacity(hudState.isExpanded ? 1 : 0)

            // Auto-expanding bottom tray when transcript or alert/toast arrives
            if hudState.isExpanded && hasTrayContent {
                trayContent
                    .padding(.horizontal, 20)
                    .padding(.bottom, 10)
                    .frame(height: 34)
                    .transition(.opacity.combined(with: .move(edge: .top)))
            }
        }
        .frame(width: targetWidth, height: targetHeight, alignment: .top)
        .background(notchBackground)
        .compositingGroup()
        .opacity(hudState.isExpanded ? 1 : (hudState.metrics.hasHardwareNotch ? 0.96 : 0))
        .animation(reduceMotion ? nil : .spring(response: 0.28, dampingFraction: 0.84), value: hudState.isExpanded)
        .animation(reduceMotion ? nil : .spring(response: 0.26, dampingFraction: 0.86), value: hasTrayContent)
    }

    @ViewBuilder
    private var notchBackground: some View {
        if hudState.metrics.hasHardwareNotch {
            let shape = NotchShape(topShoulderRadius: 10, bottomCornerRadius: hasTrayContent ? 18 : 14)
            shape
                .fill(Color.black)
                .overlay(
                    shape
                        .stroke(Color.white.opacity(0.08), lineWidth: 0.6)
                )
        } else {
            let shape = RoundedRectangle(cornerRadius: hasTrayContent ? 18 : 16, style: .continuous)
            shape
                .fill(Color.black)
                .overlay(
                    shape
                        .strokeBorder(Color.white.opacity(0.12), lineWidth: 0.8)
                )
                .shadow(color: Color.black.opacity(0.45), radius: 14, y: 6)
        }
    }

    @ViewBuilder
    private var leftWing: some View {
        switch coordinator.phase {
        case .recording:
            NotchWaveformBars(coordinator: coordinator)

        case .refining, .injecting:
            HStack(spacing: 5) {
                ProgressView()
                    .controlSize(.mini)
                    .tint(IdiolectTheme.hudTextPrimary)
                Text("정제")
                    .font(.system(size: 10.5, weight: .medium))
                    .foregroundStyle(IdiolectTheme.hudTextSecondary)
            }

        case .done:
            HStack(spacing: 4) {
                Image(systemName: "checkmark.circle.fill")
                    .font(.system(size: 12.5, weight: .semibold))
                    .foregroundStyle(IdiolectTheme.hudEmerald)
                Text("완료")
                    .font(.system(size: 10.5, weight: .semibold))
                    .foregroundStyle(IdiolectTheme.hudTextPrimary)
            }

        case .copiedNeedsAccessibility:
            Image(systemName: "doc.on.clipboard")
                .font(.system(size: 12.5, weight: .semibold))
                .foregroundStyle(IdiolectTheme.hudAmber)

        case .learned(let ev):
            HStack(spacing: 5) {
                IdiolectStatusDot(tone: ev.decision == .autoApplied ? .active : .warning)
                Text(ev.decision == .autoApplied ? "학습됨" : "후보")
                    .font(.system(size: 10.5, weight: .semibold))
                    .foregroundStyle(IdiolectTheme.hudTextPrimary)
            }

        case .error:
            Image(systemName: "exclamationmark.triangle.fill")
                .font(.system(size: 12, weight: .semibold))
                .foregroundStyle(IdiolectTheme.hudCoral)

        default:
            IdiolectStatusDot(tone: .muted)
        }
    }

    @ViewBuilder
    private var rightWing: some View {
        switch coordinator.phase {
        case .recording:
            Button {
                coordinator.cancelActiveDictation()
            } label: {
                Image(systemName: "xmark")
                    .font(.system(size: 8.5, weight: .bold))
                    .foregroundStyle(IdiolectTheme.hudTextMuted)
                    .frame(width: 18, height: 18)
                    .contentShape(Rectangle())
                    .background(Circle().fill(Color.white.opacity(0.08)))
            }
            .buttonStyle(.plain)
            .help("입력 취소 (Esc)")

        case .copiedNeedsAccessibility:
            Button("권한 켜기") {
                coordinator.openAccessibilitySettings()
            }
            .buttonStyle(.plain)
            .font(.system(size: 10, weight: .semibold))
            .foregroundStyle(IdiolectTheme.hudButtonFg)
            .padding(.horizontal, 7)
            .padding(.vertical, 3)
            .contentShape(Rectangle())
            .background(Capsule().fill(IdiolectTheme.hudButtonBg))

        case .learned(let ev):
            if ev.decision == .autoApplied {
                Button("되돌리기") {
                    coordinator.resolveLearningEvent(id: ev.id, action: "undo")
                    coordinator.dismissHudNow()
                }
                .buttonStyle(.plain)
                .font(.system(size: 10, weight: .medium))
                .foregroundStyle(IdiolectTheme.hudTextSecondary)
                .padding(.horizontal, 7)
                .padding(.vertical, 3)
                .contentShape(Rectangle())
                .background(Capsule().fill(Color.white.opacity(0.1)))
            } else {
                Button("승인") {
                    coordinator.resolveLearningEvent(id: ev.id, action: "approve")
                    coordinator.dismissHudNow()
                }
                .buttonStyle(.plain)
                .font(.system(size: 10, weight: .semibold))
                .foregroundStyle(IdiolectTheme.hudButtonFg)
                .padding(.horizontal, 7)
                .padding(.vertical, 3)
                .contentShape(Rectangle())
                .background(Capsule().fill(IdiolectTheme.hudButtonBg))
            }

        default:
            EmptyView()
        }
    }

    @ViewBuilder
    private var trayContent: some View {
        switch coordinator.phase {
        case .recording:
            let committed = coordinator.committedTranscript
            let volatile = coordinator.volatileTranscript
            HStack(spacing: 4) {
                Text(committed)
                    .font(.system(size: 12.5, weight: .medium))
                    .foregroundStyle(IdiolectTheme.hudTextPrimary)
                + Text(committed.isEmpty || volatile.isEmpty ? volatile : " \(volatile)")
                    .font(.system(size: 12.5, weight: .regular))
                    .foregroundStyle(IdiolectTheme.hudTextSecondary)
            }
            .lineLimit(1)
            .truncationMode(.head)
            .frame(maxWidth: .infinity, alignment: .center)

        case .copiedNeedsAccessibility(let text):
            Text("복사됨 (⌘V) · 손쉬운 사용 권한 필요: \(text)")
                .font(.system(size: 11.5, weight: .medium))
                .foregroundStyle(IdiolectTheme.hudTextPrimary)
                .lineLimit(1)
                .truncationMode(.tail)
                .frame(maxWidth: .infinity, alignment: .center)

        case .learned(let ev):
            Text("\(ev.beforeTerm) → \(ev.afterTerm)")
                .font(.system(size: 12, weight: .medium, design: .monospaced))
                .foregroundStyle(IdiolectTheme.hudTextSecondary)
                .lineLimit(1)
                .frame(maxWidth: .infinity, alignment: .center)

        case .error(let msg):
            Text(msg)
                .font(.system(size: 11.5, weight: .medium))
                .foregroundStyle(IdiolectTheme.hudCoral)
                .lineLimit(1)
                .truncationMode(.tail)
                .frame(maxWidth: .infinity, alignment: .center)

        default:
            EmptyView()
        }
    }
}

private struct NotchWaveformBars: View {
    let coordinator: DictationCoordinator

    var body: some View {
        HStack(spacing: 2.2) {
            ForEach(0..<5, id: \.self) { idx in
                let level = idx < coordinator.audioLevels.count ? coordinator.audioLevels[idx] : 0.14
                Capsule(style: .continuous)
                    .fill(IdiolectTheme.hudTextPrimary)
                    .frame(width: 2.2, height: max(4, CGFloat(level) * 16))
                    .animation(.easeOut(duration: 0.08), value: level)
            }
        }
        .frame(height: 18)
    }
}

struct BottomCapsuleHUDView: View {
    let coordinator: DictationCoordinator
    let hudState: NotchHUDState
    @Environment(\.accessibilityReduceMotion) private var reduceMotion

    var body: some View {
        HStack(spacing: 11) {
            leftIndicator
            centerMessage
                .frame(maxWidth: .infinity, alignment: .leading)
            rightAccessory
        }
        .padding(.horizontal, 14)
        .padding(.vertical, 8)
        .frame(width: 440, height: 46)
        .background(
            Capsule(style: .continuous)
                .fill(Color.black.opacity(0.94))
                .overlay(
                    Capsule(style: .continuous)
                        .strokeBorder(Color.white.opacity(0.11), lineWidth: 0.8)
                )
        )
        .shadow(color: Color.black.opacity(0.45), radius: 14, y: 6)
        .scaleEffect(hudState.isExpanded ? 1.0 : 0.94)
        .opacity(hudState.isExpanded ? 1.0 : 0.0)
        .animation(reduceMotion ? nil : .spring(response: 0.18, dampingFraction: 0.88), value: hudState.isExpanded)
    }

    @ViewBuilder
    private var leftIndicator: some View {
        switch coordinator.phase {
        case .recording:
            HStack(spacing: 2.2) {
                ForEach(0..<5, id: \.self) { idx in
                    let level = idx < coordinator.audioLevels.count ? coordinator.audioLevels[idx] : 0.14
                    Capsule(style: .continuous)
                        .fill(IdiolectTheme.hudTextPrimary)
                        .frame(width: 2.2, height: max(4, CGFloat(level) * 16))
                        .animation(reduceMotion ? nil : .linear(duration: 0.06), value: level)
                }
            }
            .frame(width: 22, height: 18)

        case .refining, .injecting:
            ProgressView()
                .controlSize(.small)
                .tint(IdiolectTheme.hudTextPrimary)

        case .done:
            Image(systemName: "checkmark.circle.fill")
                .font(.system(size: 13.5, weight: .semibold))
                .foregroundStyle(IdiolectTheme.hudEmerald)

        case .copiedNeedsAccessibility:
            Image(systemName: "doc.on.clipboard")
                .font(.system(size: 13, weight: .semibold))
                .foregroundStyle(IdiolectTheme.hudAmber)

        case .learned(let ev):
            IdiolectStatusDot(tone: ev.decision == .autoApplied ? .active : .warning)

        case .error:
            Image(systemName: "exclamationmark.triangle.fill")
                .font(.system(size: 13, weight: .semibold))
                .foregroundStyle(IdiolectTheme.hudCoral)

        default:
            IdiolectStatusDot(tone: .muted)
        }
    }

    @ViewBuilder
    private var centerMessage: some View {
        switch coordinator.phase {
        case .recording:
            let committed = coordinator.committedTranscript
            let volatile = coordinator.volatileTranscript
            if committed.isEmpty && volatile.isEmpty {
                Text(coordinator.activeEngineSupportsStreaming ? "듣고 있어요..." : "녹음 중...")
                    .font(.system(size: 12.5))
                    .foregroundStyle(IdiolectTheme.hudTextMuted)
            } else {
                Text(committed)
                    .font(.system(size: 12.5, weight: .medium))
                    .foregroundStyle(IdiolectTheme.hudTextPrimary)
                + Text(committed.isEmpty || volatile.isEmpty ? volatile : " \(volatile)")
                    .font(.system(size: 12.5))
                    .foregroundStyle(IdiolectTheme.hudTextSecondary)
            }
        case .refining:
            Text("정제 중...")
                .font(.system(size: 12.5, weight: .medium))
                .foregroundStyle(IdiolectTheme.hudTextPrimary)
        case .injecting:
            Text("입력 중...")
                .font(.system(size: 12.5, weight: .medium))
                .foregroundStyle(IdiolectTheme.hudTextPrimary)
        case .done(let text):
            Text(text)
                .font(.system(size: 12.5, weight: .medium))
                .foregroundStyle(IdiolectTheme.hudTextPrimary)
                .lineLimit(1)
                .truncationMode(.tail)
        case .copiedNeedsAccessibility(let text):
            Text("복사됨 (⌘V) · 손쉬운 사용 필요: \(text)")
                .font(.system(size: 11.5, weight: .medium))
                .foregroundStyle(IdiolectTheme.hudTextPrimary)
                .lineLimit(1)
                .truncationMode(.tail)
        case .learned(let ev):
            Text("\(ev.decision == .autoApplied ? "기억됨" : "후보"): \(ev.beforeTerm) → \(ev.afterTerm)")
                .font(.system(size: 12, weight: .medium))
                .foregroundStyle(IdiolectTheme.hudTextPrimary)
                .lineLimit(1)
        case .error(let msg):
            Text(msg)
                .font(.system(size: 12, weight: .medium))
                .foregroundStyle(IdiolectTheme.hudCoral)
                .lineLimit(1)
                .truncationMode(.tail)
        default:
            EmptyView()
        }
    }

    @ViewBuilder
    private var rightAccessory: some View {
        switch coordinator.phase {
        case .recording:
            HStack(spacing: 6) {
                IdiolectKeycap(text: "Esc")
                Button {
                    coordinator.cancelActiveDictation()
                } label: {
                    Image(systemName: "xmark")
                        .font(.system(size: 9.5, weight: .bold))
                        .foregroundStyle(IdiolectTheme.hudTextSecondary)
                        .frame(width: 20, height: 20)
                        .contentShape(Rectangle())
                        .background(Circle().fill(Color.white.opacity(0.08)))
                }
                .buttonStyle(.plain)
            }
        case .copiedNeedsAccessibility:
            Button("권한 켜기") {
                coordinator.openAccessibilitySettings()
            }
            .buttonStyle(.plain)
            .font(.system(size: 11, weight: .semibold))
            .foregroundStyle(IdiolectTheme.hudButtonFg)
            .padding(.horizontal, 9)
            .padding(.vertical, 4)
            .contentShape(Rectangle())
            .background(Capsule().fill(IdiolectTheme.hudButtonBg))
        case .learned(let ev):
            Button(ev.decision == .autoApplied ? "되돌리기" : "승인") {
                coordinator.resolveLearningEvent(id: ev.id, action: ev.decision == .autoApplied ? "undo" : "approve")
                coordinator.dismissHudNow()
            }
            .buttonStyle(.plain)
            .font(.system(size: 11, weight: .semibold))
            .foregroundStyle(IdiolectTheme.hudButtonFg)
            .padding(.horizontal, 9)
            .padding(.vertical, 4)
            .contentShape(Rectangle())
            .background(Capsule().fill(IdiolectTheme.hudButtonBg))
        default:
            EmptyView()
        }
    }
}

@MainActor
final class FloatingHUDWindowController {
    private var panel: NSPanel?
    private let coordinator: DictationCoordinator
    private let hudState = NotchHUDState()
    private var hideWorkTask: Task<Void, Never>?

    init(coordinator: DictationCoordinator) {
        self.coordinator = coordinator
    }

    func prewarm() {
        ensurePanel()
    }

    func show() {
        if coordinator.hudPlacement == .menuBarOnly {
            hide()
            return
        }
        hideWorkTask?.cancel()
        hideWorkTask = nil

        let p = ensurePanel()
        let screen = activeScreen()
        hudState.metrics = NotchMetrics.measure(for: screen)
        configureAndPosition(panel: p, on: screen)
        if !p.isVisible {
            hudState.isExpanded = false
            p.orderFrontRegardless()
            DispatchQueue.main.async { [weak self] in
                guard let self else { return }
                self.hudState.isExpanded = true
            }
        } else {
            p.orderFrontRegardless()
            hudState.isExpanded = true
        }
    }

    func repositionIfVisible() {
        if coordinator.hudPlacement == .menuBarOnly {
            hide()
            return
        }
        guard let p = panel, p.isVisible else { return }
        let screen = activeScreen()
        hudState.metrics = NotchMetrics.measure(for: screen)
        configureAndPosition(panel: p, on: screen)
    }

    func hide() {
        hudState.isExpanded = false
        hideWorkTask?.cancel()
        hideWorkTask = Task { @MainActor [weak self] in
            try? await Task.sleep(for: .milliseconds(180))
            guard let self, !Task.isCancelled else { return }
            self.panel?.orderOut(nil)
        }
    }

    @discardableResult
    private func ensurePanel() -> NSPanel {
        if let existing = panel {
            return existing
        }

        let rect = NSRect(x: 0, y: 0, width: 460, height: 92)
        let p = NSPanel(
            contentRect: rect,
            styleMask: [.borderless, .nonactivatingPanel],
            backing: .buffered,
            defer: false
        )
        p.collectionBehavior = [.canJoinAllSpaces, .fullScreenAuxiliary, .stationary, .ignoresCycle]
        p.isOpaque = false
        p.backgroundColor = .clear
        p.hasShadow = false
        p.hidesOnDeactivate = false
        p.ignoresMouseEvents = false

        let hosting = NSHostingView(rootView: RootHUDContainerView(coordinator: coordinator, hudState: hudState))
        hosting.frame = rect
        p.contentView = hosting
        self.panel = p
        return p
    }

    private func activeScreen() -> NSScreen? {
        let mouse = NSEvent.mouseLocation
        return NSScreen.screens.first(where: { NSMouseInRect(mouse, $0.frame, false) }) ?? NSScreen.main
    }

    private func configureAndPosition(panel: NSPanel, on screen: NSScreen?) {
        guard let screen else { return }
        switch coordinator.hudPlacement {
        case .notch:
            panel.level = NSWindow.Level(rawValue: Int(CGWindowLevelForKey(.mainMenuWindow)) + 3)
            let x = screen.frame.midX - (panel.frame.width / 2.0)
            let y: CGFloat = if hudState.metrics.hasHardwareNotch {
                screen.frame.maxY - panel.frame.height
            } else {
                screen.visibleFrame.maxY - panel.frame.height - 6
            }
            panel.setFrameOrigin(NSPoint(x: x, y: y))

        case .bottom:
            panel.level = .statusBar
            let x = screen.visibleFrame.midX - (panel.frame.width / 2.0)
            let y = screen.visibleFrame.minY + 34
            panel.setFrameOrigin(NSPoint(x: x, y: y))

        case .menuBarOnly:
            return
        }
    }
}
