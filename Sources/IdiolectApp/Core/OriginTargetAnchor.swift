import AppKit
@preconcurrency import ApplicationServices
import Foundation

struct OriginTargetAnchor: @unchecked Sendable {
    let capturedAt: Date
    let pid: pid_t
    let bundleId: String?
    let appName: String
    let focusedElement: AXUIElement?
    let initialSelectedRange: CFRange?
    let initialValueSnapshot: String?

    private final class ManualAXTracker: @unchecked Sendable {
        private let lock = NSLock()
        private var enabledPids = Set<pid_t>()

        func markIfFirst(pid: pid_t) -> Bool {
            lock.withLock {
                enabledPids.insert(pid).inserted
            }
        }
    }

    private static let manualAXTracker = ManualAXTracker()

    @MainActor
    static func captureCurrent() -> OriginTargetAnchor {
        let app = NSWorkspace.shared.frontmostApplication
        let pid = app?.processIdentifier ?? 0
        let bundleId = app?.bundleIdentifier
        let appName = app?.localizedName ?? "알 수 없는 앱"

        var focused: AXUIElement?
        var range: CFRange?
        var valueSnapshot: String?

        if pid > 0, AXIsProcessTrusted() {
            enableElectronAccessibilityIfNeeded(for: pid, bundleId: bundleId)
            let result = queryFocusedElement(for: pid)
            focused = result.element
            range = result.range
            valueSnapshot = result.value
        }

        return OriginTargetAnchor(
            capturedAt: Date(),
            pid: pid,
            bundleId: bundleId,
            appName: appName,
            focusedElement: focused,
            initialSelectedRange: range,
            initialValueSnapshot: valueSnapshot
        )
    }

    func currentElementValue() -> String? {
        if let el = focusedElement, let direct = Self.readText(from: el) {
            return direct
        }
        if pid > 0, AXIsProcessTrusted() {
            Self.enableElectronAccessibilityIfNeeded(for: pid, bundleId: bundleId)
            return Self.queryFocusedElement(for: pid).value
        }
        return nil
    }

    func refreshedFocusedElementAndValue() -> (element: AXUIElement?, value: String?, range: CFRange?) {
        if pid > 0, AXIsProcessTrusted() {
            Self.enableElectronAccessibilityIfNeeded(for: pid, bundleId: bundleId)
            let live = Self.queryFocusedElement(for: pid)
            if let val = live.value, !val.isEmpty {
                return live
            }
        }
        if let el = focusedElement, let direct = Self.readText(from: el) {
            return (focusedElement, direct, currentSelectedRange())
        }
        return (focusedElement, nil, nil)
    }

    /// Extracts high-signal technical/brand vocabulary from the active app's AX tree
    /// (focused window title, document filename, and recent editor text) with ZERO OCR/screenshots.
    func extractContextVocabulary(maxTerms: Int = 6) -> [String] {
        var rawPieces: [String] = []

        if pid > 0, AXIsProcessTrusted() {
            let appElem = AXUIElementCreateApplication(pid)
            var winRef: CFTypeRef?
            if AXUIElementCopyAttributeValue(appElem, kAXFocusedWindowAttribute as CFString, &winRef) == .success,
               let wRef = winRef,
               CFGetTypeID(wRef) == AXUIElementGetTypeID() {
                let winElem = unsafeDowncast(wRef, to: AXUIElement.self)
                var titleRef: CFTypeRef?
                if AXUIElementCopyAttributeValue(winElem, kAXTitleAttribute as CFString, &titleRef) == .success,
                   let title = titleRef as? String, !title.isEmpty {
                    rawPieces.append(title)
                }
                var docRef: CFTypeRef?
                if AXUIElementCopyAttributeValue(winElem, kAXDocumentAttribute as CFString, &docRef) == .success,
                   let doc = docRef as? String, !doc.isEmpty {
                    let fname = URL(string: doc)?.deletingPathExtension().lastPathComponent
                        ?? (doc as NSString).deletingPathExtension
                    if !fname.isEmpty {
                        rawPieces.append(fname)
                    }
                }
            }
        }

        if let snap = initialValueSnapshot, !snap.isEmpty {
            let tail = String(snap.suffix(600))
            rawPieces.append(tail)
        }

        let corpus = rawPieces.joined(separator: " ")
        guard !corpus.isEmpty else { return [] }

        let stopwords: Set<String> = [
            "the", "and", "for", "with", "from", "this", "that", "have", "will", "your",
            "window", "untitled", "document", "chrome", "safari", "finder", "google",
            "apple", "macos", "edit", "view", "file", "help", "inbox", "home", "settings",
            "true", "false", "null", "none", "return", "import", "export", "const", "func",
            "struct", "class", "private", "public", "static", "async", "await", "guard",
        ]

        // Match CamelCase, PascalCase, acronyms (API/K8S/MLX), dotted identifiers (Next.js), or capitalized brands
        let pattern = #"[A-Za-z][A-Za-z0-9]*(?:\.[A-Za-z0-9]+|[-_][A-Za-z0-9]+)*"#
        guard let regex = try? NSRegularExpression(pattern: pattern) else { return [] }
        let nsRange = NSRange(corpus.startIndex..<corpus.endIndex, in: corpus)

        var seen = Set<String>()
        var scored: [(term: String, priority: Int)] = []

        for match in regex.matches(in: corpus, range: nsRange) {
            guard let r = Range(match.range, in: corpus) else { continue }
            let token = String(corpus[r])
            if token.count < 2 || token.count > 28 { continue }
            let low = token.lowercased()
            if stopwords.contains(low) || seen.contains(low) { continue }

            let hasUpper = token.contains(where: { $0.isUppercase })
            let hasLower = token.contains(where: { $0.isLowercase })
            let hasDigitOrDot = token.contains(where: { $0.isNumber || $0 == "." })
            let isAcronym = token.count >= 2 && token.count <= 6 && token.allSatisfy { $0.isUppercase || $0.isNumber }
            let isMixedCase = hasUpper && hasLower && token.dropFirst().contains(where: { $0.isUppercase })

            let priority: Int
            if isMixedCase || (hasUpper && hasDigitOrDot) {
                priority = 3 // e.g. ReactQuery, Next.js, SwiftUI, K8S
            } else if isAcronym {
                priority = 2 // e.g. API, MLX, AEC, STT
            } else if token.first?.isUppercase == true && token.count >= 4 {
                priority = 1 // e.g. Supabase, Idiolect, Anthropic
            } else {
                continue
            }

            seen.insert(low)
            scored.append((token, priority))
        }

        return scored
            .sorted { a, b in
                if a.priority != b.priority { return a.priority > b.priority }
                return a.term.count < b.term.count
            }
            .prefix(maxTerms)
            .map(\.term)
    }

    private func currentSelectedRange() -> CFRange? {
        guard let el = focusedElement else { return nil }
        var rangeRef: CFTypeRef?
        if AXUIElementCopyAttributeValue(el, kAXSelectedTextRangeAttribute as CFString, &rangeRef) == .success,
           let rRef = rangeRef,
           CFGetTypeID(rRef) == AXValueGetTypeID() {
            let axVal = unsafeDowncast(rRef, to: AXValue.self)
            var cfRange = CFRange(location: 0, length: 0)
            if AXValueGetValue(axVal, .cfRange, &cfRange) {
                return cfRange
            }
        }
        return nil
    }

    static func enableElectronAccessibilityIfNeeded(for pid: pid_t, bundleId _: String?) {
        guard pid > 0, pid != ProcessInfo.processInfo.processIdentifier else { return }
        guard manualAXTracker.markIfFirst(pid: pid) else { return }

        let appElem = AXUIElementCreateApplication(pid)
        _ = AXUIElementSetAttributeValue(appElem, "AXManualAccessibility" as CFString, kCFBooleanTrue)
        _ = AXUIElementSetAttributeValue(appElem, "AXEnhancedUserInterface" as CFString, kCFBooleanTrue)
    }

    private static let nonEditablePageRoles: Set<String> = [
        "AXWebArea", "AXWindow", "AXApplication", "AXScrollArea", "AXSplitGroup", "AXToolbar", "AXMenuBar"
    ]

    private static let standardSingleLineRoles: Set<String> = [
        kAXTextFieldRole as String, "AXSearchField", kAXComboBoxRole as String
    ]

    private static func axRole(of element: AXUIElement) -> String? {
        var roleRef: CFTypeRef?
        guard AXUIElementCopyAttributeValue(element, kAXRoleAttribute as CFString, &roleRef) == .success else {
            return nil
        }
        return roleRef as? String
    }

    static func readText(from element: AXUIElement) -> String? {
        let role = axRole(of: element)
        if let direct = readTextDirect(from: element, role: role) {
            return direct
        }
        // Never walk up to parent containers from standard text inputs (e.g. cleared browser search/comment fields)
        if let role, standardSingleLineRoles.contains(role) || nonEditablePageRoles.contains(role) {
            return nil
        }
        // Tier 4: If focused element is an inline leaf inside a rich-text editor (e.g. Lexical/ProseMirror/Slate),
        // walk up at most 2 ancestor containers, never scraping whole-page containers (AXWebArea / AXWindow / AXScrollArea).
        var cursor = element
        for _ in 0..<2 {
            var parentRef: CFTypeRef?
            guard AXUIElementCopyAttributeValue(cursor, kAXParentAttribute as CFString, &parentRef) == .success,
                  let pRef = parentRef,
                  CFGetTypeID(pRef) == AXUIElementGetTypeID() else {
                break
            }
            let parentElem = unsafeDowncast(pRef, to: AXUIElement.self)
            let parentRole = axRole(of: parentElem)
            if let parentRole, nonEditablePageRoles.contains(parentRole) {
                break
            }
            if let parentText = readTextDirect(from: parentElem, role: parentRole), !parentText.isEmpty {
                return parentText
            }
            cursor = parentElem
        }
        return nil
    }

    private static func readTextDirect(from element: AXUIElement, role: String? = nil) -> String? {
        let resolvedRole = role ?? axRole(of: element)
        if let resolvedRole, nonEditablePageRoles.contains(resolvedRole) {
            return nil
        }

        var bestText: String?
        var sawExplicitEmptyValue = false

        // Tier 1: Direct kAXValueAttribute
        var valRef: CFTypeRef?
        if AXUIElementCopyAttributeValue(element, kAXValueAttribute as CFString, &valRef) == .success,
           let str = valRef as? String {
            if str.isEmpty {
                sawExplicitEmptyValue = true
            } else {
                bestText = str
            }
        }

        // Tier 2: Parameterized kAXStringForRangeParameterizedAttribute (needed for Chromium/Electron rich editors)
        var countRef: CFTypeRef?
        if AXUIElementCopyAttributeValue(element, kAXNumberOfCharactersAttribute as CFString, &countRef) == .success,
           let charCount = (countRef as? NSNumber)?.intValue {
            if charCount == 0 {
                sawExplicitEmptyValue = true
            } else if bestText == nil || charCount > bestText!.count {
                var range = CFRange(location: 0, length: min(charCount, 4000))
                if let axRange = AXValueCreate(.cfRange, &range) {
                    var strRef: CFTypeRef?
                    if AXUIElementCopyParameterizedAttributeValue(
                        element,
                        kAXStringForRangeParameterizedAttribute as CFString,
                        axRange,
                        &strRef
                    ) == .success,
                       let str = strRef as? String,
                       !str.isEmpty,
                       (bestText == nil || str.count > bestText!.count) {
                        bestText = str
                    }
                }
            }
        }

        // For standard single-line inputs (search/URL/comment fields), AXValue / AXStringForRange is authoritative.
        if let resolvedRole, standardSingleLineRoles.contains(resolvedRole) {
            return bestText ?? (sawExplicitEmptyValue ? "" : nil)
        }

        // Tier 3: Bounded recursive AXStaticText / editable child collection (Electron/ProseMirror/Lexical depth up to 6)
        // Skip if the field legitimately reported an empty value (e.g. Enter-to-send cleared).
        if !sawExplicitEmptyValue && (bestText == nil || bestText!.count < 24) {
            var visited = 0
            var chunks: [String] = []
            collectStaticTextChunks(from: element, depth: 0, maxDepth: 6, visited: &visited, maxNodes: 120, into: &chunks)
            if !chunks.isEmpty {
                let joined = chunks.joined(separator: "")
                if !joined.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty,
                   (bestText == nil || joined.count > bestText!.count) {
                    bestText = joined
                }
            }
        }
        return bestText ?? (sawExplicitEmptyValue ? "" : nil)
    }

    private static func collectStaticTextChunks(
        from element: AXUIElement,
        depth: Int,
        maxDepth: Int,
        visited: inout Int,
        maxNodes: Int,
        into chunks: inout [String]
    ) {
        if depth > maxDepth || visited >= maxNodes { return }
        var childrenRef: CFTypeRef?
        guard AXUIElementCopyAttributeValue(element, kAXChildrenAttribute as CFString, &childrenRef) == .success,
              let children = childrenRef as? [AXUIElement] else {
            return
        }

        for child in children {
            if visited >= maxNodes { break }
            visited += 1

            var roleRef: CFTypeRef?
            let role = (AXUIElementCopyAttributeValue(child, kAXRoleAttribute as CFString, &roleRef) == .success)
                ? (roleRef as? String)
                : nil

            if role == (kAXStaticTextRole as String) || role == (kAXTextAreaRole as String) || role == (kAXTextFieldRole as String) {
                var valRef: CFTypeRef?
                if AXUIElementCopyAttributeValue(child, kAXValueAttribute as CFString, &valRef) == .success,
                   let text = valRef as? String,
                   !text.isEmpty {
                    chunks.append(text)
                    continue
                }
                if role != (kAXStaticTextRole as String) {
                    var countRef: CFTypeRef?
                    if AXUIElementCopyAttributeValue(child, kAXNumberOfCharactersAttribute as CFString, &countRef) == .success,
                       let charCount = (countRef as? NSNumber)?.intValue,
                       charCount > 0 {
                        var range = CFRange(location: 0, length: min(charCount, 4000))
                        if let axRange = AXValueCreate(.cfRange, &range) {
                            var strRef: CFTypeRef?
                            if AXUIElementCopyParameterizedAttributeValue(
                                child,
                                kAXStringForRangeParameterizedAttribute as CFString,
                                axRange,
                                &strRef
                            ) == .success,
                               let text = strRef as? String,
                               !text.isEmpty {
                                chunks.append(text)
                                continue
                            }
                        }
                    }
                }
            }
            if depth < maxDepth {
                collectStaticTextChunks(
                    from: child,
                    depth: depth + 1,
                    maxDepth: maxDepth,
                    visited: &visited,
                    maxNodes: maxNodes,
                    into: &chunks
                )
            }
        }
    }

    private static func queryFocusedElement(for pid: pid_t) -> (element: AXUIElement?, value: String?, range: CFRange?) {
        let appElem = AXUIElementCreateApplication(pid)
        var focusedRef: CFTypeRef?
        guard AXUIElementCopyAttributeValue(appElem, kAXFocusedUIElementAttribute as CFString, &focusedRef) == .success,
              let ref = focusedRef else {
            return (nil, nil, nil)
        }
        let axElem = unsafeDowncast(ref, to: AXUIElement.self)

        var range: CFRange?
        var rangeRef: CFTypeRef?
        if AXUIElementCopyAttributeValue(axElem, kAXSelectedTextRangeAttribute as CFString, &rangeRef) == .success,
           let rRef = rangeRef,
           CFGetTypeID(rRef) == AXValueGetTypeID() {
            let axVal = unsafeDowncast(rRef, to: AXValue.self)
            var cfRange = CFRange(location: 0, length: 0)
            if AXValueGetValue(axVal, .cfRange, &cfRange) {
                range = cfRange
            }
        }

        let valueSnapshot = readText(from: axElem)
        return (axElem, valueSnapshot, range)
    }
}
