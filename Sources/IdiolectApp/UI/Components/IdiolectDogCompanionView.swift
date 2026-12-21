import SwiftUI

/// Pure-vector animated Idiolect dog companion matching `AppIcon.svg` geometry.
/// Gently tilts its head with a minimal `?` when learning your voice, perks its ears
/// subtly with live microphone amplitude while listening, and smiles once calibrated.
struct IdiolectDogCompanionView: View {
    enum Mood: Equatable {
        case curious   // Gentle head tilt + subtle "?" (doesn't know your voice yet)
        case listening // Straight attentive head + ears react to live voice level
        case learning  // Gentle rhythmic nod while Personal LoRA adapts
        case happy     // Smiling crescent eyes + soft joyful bounce
    }

    let mood: Mood
    var audioLevel: Float = 0
    var size: CGFloat = 76

    @State private var tiltPhase: Bool = false
    @State private var isBlinking: Bool = false
    @State private var nodPhase: Bool = false
    @State private var animTask: Task<Void, Never>?

    private var headTiltDegrees: Double {
        switch mood {
        case .curious:
            return tiltPhase ? 9.5 : -7.5
        case .listening:
            return Double(min(1.0, audioLevel)) * 2.5 - 1.0
        case .learning:
            return nodPhase ? 3.5 : -3.5
        case .happy:
            return 0
        }
    }

    private var earLiftDegrees: Double {
        switch mood {
        case .curious:
            return tiltPhase ? 3.0 : -2.0
        case .listening:
            return Double(min(1.0, audioLevel * 1.8)) * 11.0
        case .learning:
            return nodPhase ? 4.0 : 0
        case .happy:
            return 5.0
        }
    }

    private var verticalBob: CGFloat {
        switch mood {
        case .happy:
            return nodPhase ? -3.0 : 0
        case .learning:
            return nodPhase ? 2.0 : -1.0
        default:
            return 0
        }
    }

    // Fixed brand colors for the dog mark (NEVER invert face/eyes in Dark Mode!)
    private static let brandIvory = Color(red: 0.965, green: 0.953, blue: 0.925)
    private static let brandInk = Color(red: 0.078, green: 0.078, blue: 0.075)

    var body: some View {
        ZStack {
            // Always warm ivory card with crisp subtle outline
            RoundedRectangle(cornerRadius: size * 0.24, style: .continuous)
                .fill(Self.brandIvory)
                .overlay(
                    RoundedRectangle(cornerRadius: size * 0.24, style: .continuous)
                        .strokeBorder(Self.brandInk.opacity(0.20), lineWidth: 1.2)
                )

            // Vector dog head (exact AppIcon.svg proportions, fixed ivory + ink-black)
            ZStack {
                // Left solid floppy ear
                DogEarShape(isLeft: true)
                    .fill(Self.brandInk)
                    .overlay(
                        DogEarShape(isLeft: true)
                            .stroke(Self.brandInk, style: StrokeStyle(lineWidth: size * 0.036, lineCap: .round, lineJoin: .round))
                    )
                    .rotationEffect(.degrees(earLiftDegrees), anchor: UnitPoint(x: 0.36, y: 0.36))

                // Right solid floppy ear
                DogEarShape(isLeft: false)
                    .fill(Self.brandInk)
                    .overlay(
                        DogEarShape(isLeft: false)
                            .stroke(Self.brandInk, style: StrokeStyle(lineWidth: size * 0.036, lineCap: .round, lineJoin: .round))
                    )
                    .rotationEffect(.degrees(-earLiftDegrees), anchor: UnitPoint(x: 0.64, y: 0.36))

                // Face outline (warm ivory fill masks inner ear joins)
                DogFaceShape()
                    .fill(Self.brandIvory)
                    .overlay(
                        DogFaceShape()
                            .stroke(Self.brandInk, style: StrokeStyle(lineWidth: size * 0.038, lineCap: .round, lineJoin: .round))
                    )

                // Eyes: happy crescents, blink line, or crisp vertical capsules
                DogEyesView(mood: mood, isBlinking: isBlinking, size: size, ink: Self.brandInk)

                // Minimal geometric nose + short stem
                DogNoseView(size: size, ink: Self.brandInk)
            }
            .frame(width: size * 0.92, height: size * 0.92)
            .rotationEffect(.degrees(headTiltDegrees), anchor: .center)
            .offset(y: verticalBob)
            .animation(.spring(response: 0.55, dampingFraction: 0.68), value: headTiltDegrees)
            .animation(.spring(response: 0.28, dampingFraction: 0.65), value: earLiftDegrees)
            .animation(.easeInOut(duration: 0.45), value: verticalBob)

            // Minimal floating "?" mark when curious (doesn't recognize voice yet)
            if mood == .curious {
                Text("?")
                    .font(.system(size: max(11, size * 0.19), weight: .bold, design: .rounded))
                    .foregroundStyle(Self.brandInk)
                    .offset(
                        x: size * 0.34,
                        y: -size * 0.32 + (tiltPhase ? -2.0 : 1.5)
                    )
                    .rotationEffect(.degrees(tiltPhase ? 12 : -4))
                    .animation(.easeInOut(duration: 0.8), value: tiltPhase)
                    .transition(.scale.combined(with: .opacity))
            }
        }
        .frame(width: size, height: size)
        .onAppear { startAnimationLoop() }
        .onDisappear {
            animTask?.cancel()
            animTask = nil
        }
    }

    private func startAnimationLoop() {
        animTask?.cancel()
        animTask = Task { @MainActor in
            var tick = 0
            while !Task.isCancelled {
                try? await Task.sleep(for: .milliseconds(900))
                guard !Task.isCancelled else { return }
                tick += 1

                if tick % 2 == 0 {
                    tiltPhase.toggle()
                }
                nodPhase.toggle()

                // Natural eye blink every ~3.6 seconds (when not happy-squinting)
                if tick % 4 == 0 && mood != .happy {
                    isBlinking = true
                    try? await Task.sleep(for: .milliseconds(130))
                    isBlinking = false
                }
            }
        }
    }
}

private struct DogEarShape: Shape {
    let isLeft: Bool

    func path(in rect: CGRect) -> Path {
        let sx = rect.width / 1024.0
        let sy = rect.height / 1024.0
        func pt(_ x: CGFloat, _ y: CGFloat) -> CGPoint {
            CGPoint(x: rect.minX + x * sx, y: rect.minY + y * sy)
        }
        var p = Path()
        if isLeft {
            p.move(to: pt(372, 368))
            p.addCurve(to: pt(236, 556), control1: pt(274, 392), control2: pt(230, 472))
            p.addCurve(to: pt(344, 650), control1: pt(242, 626), control2: pt(292, 660))
            p.addLine(to: pt(376, 590))
            p.closeSubpath()
        } else {
            p.move(to: pt(652, 368))
            p.addCurve(to: pt(788, 556), control1: pt(750, 392), control2: pt(794, 472))
            p.addCurve(to: pt(680, 650), control1: pt(782, 626), control2: pt(732, 660))
            p.addLine(to: pt(648, 590))
            p.closeSubpath()
        }
        return p
    }
}

private struct DogFaceShape: Shape {
    func path(in rect: CGRect) -> Path {
        let sx = rect.width / 1024.0
        let sy = rect.height / 1024.0
        let face = CGRect(x: rect.minX + 336 * sx, y: rect.minY + 296 * sy, width: 352 * sx, height: 434 * sy)
        return Path(roundedRect: face, cornerSize: CGSize(width: 176 * sx, height: 196 * sy))
    }
}

private struct DogEyesView: View {
    let mood: IdiolectDogCompanionView.Mood
    let isBlinking: Bool
    let size: CGFloat
    let ink: Color

    var body: some View {
        let s = size * 0.92 / 1024.0
        ZStack {
            if mood == .happy {
                // Happy crescent "^ ^" eyes
                HappyEyeArc()
                    .stroke(ink, style: StrokeStyle(lineWidth: max(2.2, 30 * s), lineCap: .round))
                    .frame(width: 58 * s, height: 34 * s)
                    .position(x: 432 * s, y: 506 * s)
                HappyEyeArc()
                    .stroke(ink, style: StrokeStyle(lineWidth: max(2.2, 30 * s), lineCap: .round))
                    .frame(width: 58 * s, height: 34 * s)
                    .position(x: 592 * s, y: 506 * s)
            } else if isBlinking {
                Capsule()
                    .fill(ink)
                    .frame(width: 48 * s, height: max(2.0, 22 * s))
                    .position(x: 432 * s, y: 507 * s)
                Capsule()
                    .fill(ink)
                    .frame(width: 48 * s, height: max(2.0, 22 * s))
                    .position(x: 592 * s, y: 507 * s)
            } else {
                Capsule()
                    .fill(ink)
                    .frame(width: 42 * s, height: 80 * s)
                    .position(x: 432 * s, y: 507 * s)
                Capsule()
                    .fill(ink)
                    .frame(width: 42 * s, height: 80 * s)
                    .position(x: 592 * s, y: 507 * s)
            }
        }
    }
}

private struct HappyEyeArc: Shape {
    func path(in rect: CGRect) -> Path {
        var p = Path()
        p.move(to: CGPoint(x: rect.minX, y: rect.maxY))
        p.addQuadCurve(
            to: CGPoint(x: rect.maxX, y: rect.maxY),
            control: CGPoint(x: rect.midX, y: rect.minY)
        )
        return p
    }
}

private struct DogNoseView: View {
    let size: CGFloat
    let ink: Color

    var body: some View {
        let s = size * 0.92 / 1024.0
        ZStack {
            Ellipse()
                .fill(ink)
                .frame(width: 78 * s, height: 52 * s)
                .position(x: 512 * s, y: 601 * s)
            Capsule()
                .fill(ink)
                .frame(width: max(2.0, 25 * s), height: 52 * s)
                .position(x: 512 * s, y: 644 * s)
        }
    }
}
