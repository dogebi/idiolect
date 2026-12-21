import AppKit
import SwiftUI

enum IdiolectTheme {
    private static func adaptive(light: NSColor, dark: NSColor) -> Color {
        Color(nsColor: NSColor(name: nil) { appearance in
            let match = appearance.bestMatch(from: [.darkAqua, .aqua])
            return match == .darkAqua ? dark : light
        })
    }

    static let adaptiveWindowBackground = NSColor(name: nil) { appearance in
        let match = appearance.bestMatch(from: [.darkAqua, .aqua])
        return match == .darkAqua
            ? NSColor(red: 0.071, green: 0.071, blue: 0.067, alpha: 1.0) // #121211 Warm Obsidian
            : NSColor(red: 0.965, green: 0.953, blue: 0.925, alpha: 1.0) // #F6F3EC Warm Ivory
    }

    // Adaptive Editorial Palette:
    // - Light Mode: Warm Matte Ivory (#F6F3EC) + Crisp Ink-Black Outline (#141413)
    // - Dark Mode:  Deep Warm Charcoal (#121211) + Crisp Warm-Ivory Outline (#F3F0E8)
    static let canvasBg = adaptive(
        light: NSColor(red: 0.965, green: 0.953, blue: 0.925, alpha: 1.0),
        dark: NSColor(red: 0.071, green: 0.071, blue: 0.067, alpha: 1.0)
    )
    static let surfaceSidebar = adaptive(
        light: NSColor(red: 0.937, green: 0.925, blue: 0.890, alpha: 1.0),
        dark: NSColor(red: 0.090, green: 0.090, blue: 0.082, alpha: 1.0)
    )
    static let surfaceCard = adaptive(
        light: NSColor(red: 0.988, green: 0.984, blue: 0.969, alpha: 1.0),
        dark: NSColor(red: 0.110, green: 0.110, blue: 0.098, alpha: 1.0)
    )
    static let surfaceElevated = adaptive(
        light: NSColor(red: 1.0, green: 1.0, blue: 1.0, alpha: 1.0),
        dark: NSColor(red: 0.145, green: 0.145, blue: 0.129, alpha: 1.0)
    )
    static let surfaceInput = adaptive(
        light: NSColor(red: 0.949, green: 0.937, blue: 0.906, alpha: 1.0),
        dark: NSColor(red: 0.082, green: 0.082, blue: 0.075, alpha: 1.0)
    )

    static let selectionFill = adaptive(
        light: NSColor(red: 0.078, green: 0.078, blue: 0.075, alpha: 0.075),
        dark: NSColor(red: 0.953, green: 0.941, blue: 0.910, alpha: 0.09)
    )
    static let borderHairline = adaptive(
        light: NSColor(red: 0.078, green: 0.078, blue: 0.075, alpha: 0.18),
        dark: NSColor(red: 0.953, green: 0.941, blue: 0.910, alpha: 0.13)
    )
    static let borderSpecular = adaptive(
        light: NSColor(red: 0.078, green: 0.078, blue: 0.075, alpha: 0.26),
        dark: NSColor(red: 0.953, green: 0.941, blue: 0.910, alpha: 0.22)
    )
    static let borderFocus = adaptive(
        light: NSColor(red: 0.078, green: 0.078, blue: 0.075, alpha: 0.70),
        dark: NSColor(red: 0.953, green: 0.941, blue: 0.910, alpha: 0.48)
    )

    static let textPrimary = adaptive(
        light: NSColor(red: 0.078, green: 0.078, blue: 0.075, alpha: 1.0),
        dark: NSColor(red: 0.953, green: 0.941, blue: 0.910, alpha: 1.0)
    )
    static let textSecondary = adaptive(
        light: NSColor(red: 0.322, green: 0.322, blue: 0.302, alpha: 1.0),
        dark: NSColor(red: 0.667, green: 0.655, blue: 0.624, alpha: 1.0)
    )
    static let textMuted = adaptive(
        light: NSColor(red: 0.518, green: 0.510, blue: 0.478, alpha: 1.0),
        dark: NSColor(red: 0.482, green: 0.471, blue: 0.443, alpha: 1.0)
    )

    static let primaryButtonBg = adaptive(
        light: NSColor(red: 0.078, green: 0.078, blue: 0.075, alpha: 1.0),
        dark: NSColor(red: 0.953, green: 0.941, blue: 0.910, alpha: 1.0)
    )
    static let primaryButtonFg = adaptive(
        light: NSColor(red: 0.980, green: 0.973, blue: 0.957, alpha: 1.0),
        dark: NSColor(red: 0.071, green: 0.071, blue: 0.067, alpha: 1.0)
    )

    // Adaptive status colors (high contrast in both Light Ivory and Dark Charcoal)
    static let statusEmerald = adaptive(
        light: NSColor(red: 0.082, green: 0.502, blue: 0.239, alpha: 1.0),
        dark: NSColor(red: 0.204, green: 0.827, blue: 0.600, alpha: 1.0)
    )
    static let statusAmber = adaptive(
        light: NSColor(red: 0.706, green: 0.325, blue: 0.035, alpha: 1.0),
        dark: NSColor(red: 0.984, green: 0.749, blue: 0.141, alpha: 1.0)
    )
    static let statusCoral = adaptive(
        light: NSColor(red: 0.863, green: 0.149, blue: 0.149, alpha: 1.0),
        dark: NSColor(red: 0.973, green: 0.443, blue: 0.443, alpha: 1.0)
    )
    static let statusNeutral = adaptive(
        light: NSColor(red: 0.518, green: 0.510, blue: 0.478, alpha: 1.0),
        dark: NSColor(red: 0.631, green: 0.631, blue: 0.667, alpha: 1.0)
    )

    // Dedicated Dark-Notch HUD tokens (keeps MacBook hardware notch pure minimal black)
    static let hudTextPrimary = Color(red: 0.957, green: 0.957, blue: 0.965)
    static let hudTextSecondary = Color(red: 0.631, green: 0.631, blue: 0.667)
    static let hudTextMuted = Color(red: 0.443, green: 0.443, blue: 0.478)
    static let hudButtonBg = Color(red: 0.957, green: 0.957, blue: 0.965)
    static let hudButtonFg = Color(red: 0.047, green: 0.047, blue: 0.055)
    static let hudEmerald = Color(red: 0.204, green: 0.827, blue: 0.600)
    static let hudAmber = Color(red: 0.984, green: 0.749, blue: 0.141)
    static let hudCoral = Color(red: 0.973, green: 0.443, blue: 0.443)

    static let cornerRadiusCard: CGFloat = 12
    static let cornerRadiusControl: CGFloat = 8

    /// Crisp 21x21pt solid-silhouette template icon with cutout eyes/nose/ear seams
    /// so dark macOS menu bars render a cute white puppy with dark eyes (never inverted ghost eyes).
    /// When `progress` (0.0...1.0) is provided, scales the puppy slightly up and draws a sleek
    /// 2.5pt progress bar underneath inside the same 21x21pt frame (no text widening).
    @MainActor
    static func menuBarDogIcon(active: Bool = false, progress: Double? = nil) -> NSImage {
        let ptSize = NSSize(width: 21, height: 21)
        let img = NSImage(size: ptSize, flipped: true) { rect in
            guard let ctx = NSGraphicsContext.current?.cgContext else { return false }
            let hasProgress = progress != nil
            let dogSize: CGFloat = hasProgress ? 16.5 : rect.width
            let dogOffsetX: CGFloat = (rect.width - dogSize) / 2.0
            let dogOffsetY: CGFloat = hasProgress ? 0.5 : 0.0
            let scale = dogSize / 1024.0
            ctx.saveGState()
            ctx.translateBy(x: dogOffsetX, y: dogOffsetY)
            ctx.scaleBy(x: scale, y: scale)
            ctx.setAllowsAntialiasing(true)
            ctx.setShouldAntialias(true)

            let black = NSColor.black.cgColor
            ctx.setFillColor(black)
            ctx.setStrokeColor(black)
            ctx.setLineCap(.round)
            ctx.setLineJoin(.round)

            // 1. Solid floppy ears
            let leftEar = CGMutablePath()
            leftEar.move(to: CGPoint(x: 310, y: 270))
            leftEar.addCurve(to: CGPoint(x: 90, y: 575),
                             control1: CGPoint(x: 155, y: 310),
                             control2: CGPoint(x: 82, y: 440))
            leftEar.addCurve(to: CGPoint(x: 268, y: 740),
                             control1: CGPoint(x: 98, y: 695),
                             control2: CGPoint(x: 185, y: 755))
            leftEar.addLine(to: CGPoint(x: 320, y: 635))
            leftEar.closeSubpath()

            let rightEar = CGMutablePath()
            rightEar.move(to: CGPoint(x: 714, y: 270))
            rightEar.addCurve(to: CGPoint(x: 934, y: 575),
                              control1: CGPoint(x: 869, y: 310),
                              control2: CGPoint(x: 942, y: 440))
            rightEar.addCurve(to: CGPoint(x: 756, y: 740),
                              control1: CGPoint(x: 926, y: 695),
                              control2: CGPoint(x: 839, y: 755))
            rightEar.addLine(to: CGPoint(x: 704, y: 635))
            rightEar.closeSubpath()

            ctx.addPath(leftEar)
            ctx.fillPath()
            ctx.addPath(rightEar)
            ctx.fillPath()

            // 2. Cutout separation groove around the face so ears read distinctly from the head
            let faceRect = CGRect(x: 248, y: 158, width: 528, height: 676)
            let facePath = CGPath(roundedRect: faceRect, cornerWidth: 264, cornerHeight: 300, transform: nil)
            ctx.saveGState()
            ctx.setBlendMode(.clear)
            ctx.setLineWidth(76.0)
            ctx.addPath(facePath)
            ctx.strokePath()
            ctx.restoreGState()

            // 3. Solid filled puppy face
            ctx.addPath(facePath)
            ctx.fillPath()

            // 4. Cutout eyes, nose, and stem (transparent holes -> dark on dark menu bar, light on light menu bar)
            ctx.saveGState()
            ctx.setBlendMode(.clear)

            let leftEye = CGPath(roundedRect: CGRect(x: 360, y: 404, width: 76, height: 142), cornerWidth: 38, cornerHeight: 38, transform: nil)
            let rightEye = CGPath(roundedRect: CGRect(x: 588, y: 404, width: 76, height: 142), cornerWidth: 38, cornerHeight: 38, transform: nil)
            ctx.addPath(leftEye)
            ctx.addPath(rightEye)
            ctx.fillPath()

            ctx.fillEllipse(in: CGRect(x: 440, y: 578, width: 144, height: 92))
            ctx.setLineWidth(50.0)
            ctx.move(to: CGPoint(x: 512, y: 656))
            ctx.addLine(to: CGPoint(x: 512, y: 734))
            ctx.strokePath()

            ctx.restoreGState()

            if active && !hasProgress {
                ctx.fillEllipse(in: CGRect(x: 815, y: 75, width: 155, height: 155))
            }

            ctx.restoreGState()

            // Sleek horizontal progress bar underneath the dog icon during voice adaptation
            if let rawProgress = progress {
                let clamped = min(1.0, max(0.15, rawProgress))
                let barWidth: CGFloat = 18.0
                let barHeight: CGFloat = 2.5
                let barX: CGFloat = (rect.width - barWidth) / 2.0
                let barY: CGFloat = rect.height - barHeight - 0.5
                let radius = barHeight / 2.0

                let trackRect = CGRect(x: barX, y: barY, width: barWidth, height: barHeight)
                let trackPath = CGPath(roundedRect: trackRect, cornerWidth: radius, cornerHeight: radius, transform: nil)
                ctx.saveGState()
                ctx.setFillColor(NSColor.black.withAlphaComponent(0.26).cgColor)
                ctx.addPath(trackPath)
                ctx.fillPath()

                let fillWidth = max(barHeight, barWidth * CGFloat(clamped))
                let fillRect = CGRect(x: barX, y: barY, width: fillWidth, height: barHeight)
                let fillPath = CGPath(roundedRect: fillRect, cornerWidth: radius, cornerHeight: radius, transform: nil)
                ctx.setFillColor(NSColor.black.cgColor)
                ctx.addPath(fillPath)
                ctx.fillPath()
                ctx.restoreGState()
            }

            return true
        }
        img.isTemplate = true
        return img
    }
}

struct ObsidianCardModifier: ViewModifier {
    var cornerRadius: CGFloat = IdiolectTheme.cornerRadiusCard
    var padding: CGFloat = 16
    var elevated: Bool = false

    func body(content: Content) -> some View {
        content
            .padding(padding)
            .background(
                RoundedRectangle(cornerRadius: cornerRadius, style: .continuous)
                    .fill(elevated ? IdiolectTheme.surfaceElevated : IdiolectTheme.surfaceCard)
                    .overlay(
                        RoundedRectangle(cornerRadius: cornerRadius, style: .continuous)
                            .strokeBorder(
                                elevated ? IdiolectTheme.borderSpecular : IdiolectTheme.borderHairline,
                                lineWidth: 1.15
                            )
                    )
            )
    }
}

extension View {
    func obsidianCard(
        cornerRadius: CGFloat = IdiolectTheme.cornerRadiusCard,
        padding: CGFloat = 16,
        elevated: Bool = false
    ) -> some View {
        modifier(ObsidianCardModifier(cornerRadius: cornerRadius, padding: padding, elevated: elevated))
    }
}
