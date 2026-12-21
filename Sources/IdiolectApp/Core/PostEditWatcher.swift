import AppKit
@preconcurrency import ApplicationServices
import Foundation
import OSLog

private let postEditLogger = Logger(subsystem: "com.leejongmin.idiolect", category: "postedit")

@MainActor
final class PostEditWatcher {
    private var activeTask: Task<Void, Never>?
    private var pendingCommitClosure: (() -> Void)?

    func cancelPending() {
        activeTask?.cancel()
        activeTask = nil
        pendingCommitClosure = nil
    }

    /// Commits any already-captured valid edit before cancelling the watcher
    /// (prevents losing a just-finished edit when the user immediately starts the next dictation).
    func flushAndCancel() {
        let commit = pendingCommitClosure
        pendingCommitClosure = nil
        activeTask?.cancel()
        activeTask = nil
        commit?()
    }

    /// Watches an external Accessibility field or an in-app text provider for up to 20 seconds
    /// after dictation injection. Polls at 120ms to catch fast Enter-to-send edits, refreshes
    /// stale Electron/Chromium AX elements, and commits after ~1.0s of stillness.
    func watch(
        injectedText: String,
        anchor: OriginTargetAnchor,
        outcome: InjectionOutcome,
        localValueProvider: (@MainActor () -> String?)? = nil,
        onAcceptedUnedited: (@MainActor (_ accepted: String, _ anchor: OriginTargetAnchor) -> Void)? = nil,
        onDetectedEdit: @escaping @MainActor (_ injected: String, _ edited: String, _ anchor: OriginTargetAnchor) -> Void
    ) {
        flushAndCancel()
        let injectedTrimmed = injectedText.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !injectedTrimmed.isEmpty else { return }

        activeTask = Task { @MainActor [weak self] in
            guard let self else { return }

            var targetEl = outcome.targetElement
            var resolvedBaseline: String? = outcome.postInjectionValue ?? localValueProvider?()
            var resolvedRange: NSRange? = resolvedBaseline.flatMap {
                outcome.insertedRange ?? Self.resolveRange(in: $0, preValue: outcome.preInjectionValue, insertedText: injectedText)
            }

            // Retry baseline acquisition up to 10 x 100ms (~1.0s) for async Electron/web AX DOM reflection
            if resolvedBaseline == nil || resolvedBaseline?.isEmpty == true || resolvedRange == nil {
                for attempt in 0..<10 {
                    if attempt > 0 {
                        try? await Task.sleep(for: .milliseconds(100))
                    }
                    guard !Task.isCancelled else { return }
                    if let localVal = localValueProvider?(),
                       !localVal.isEmpty,
                       let r = Self.resolveRange(in: localVal, preValue: outcome.preInjectionValue, insertedText: injectedText) {
                        resolvedBaseline = localVal
                        resolvedRange = r
                        break
                    }
                    let refreshed = anchor.refreshedFocusedElementAndValue()
                    if let val = refreshed.value, !val.isEmpty,
                       let r = Self.resolveRange(in: val, preValue: outcome.preInjectionValue, insertedText: injectedText) {
                        targetEl = refreshed.element ?? targetEl
                        resolvedBaseline = val
                        resolvedRange = r
                        break
                    }
                }
            }

            guard let baselineValue = resolvedBaseline,
                  !baselineValue.isEmpty,
                  let initialRange = resolvedRange else {
                let rawLen = resolvedBaseline?.count ?? -1
                postEditLogger.info("PostEditWatcher AX baseline unavailable (bundle=\(anchor.bundleId ?? "nil", privacy: .public), rawLen=\(rawLen)); skipping unverified implicit positive")
                return
            }

            let nsBaseline = baselineValue as NSString
            guard initialRange.location >= 0,
                  initialRange.location + initialRange.length <= nsBaseline.length else {
                return
            }

            let prefixContext = nsBaseline.substring(to: initialRange.location)
            let suffixContext = nsBaseline.substring(from: initialRange.location + initialRange.length)
            postEditLogger.info("PostEditWatcher armed: bundle=\(anchor.bundleId ?? "nil"), baselineLen=\(baselineValue.count)")

            var latestCandidate: String?
            var lastValueSeen = baselineValue
            var stableTicks = 0
            var didCommit = false
            var sawAnyEdit = false

            let commitOnce: (String, String) -> Void = { [weak self] pending, reason in
                guard !didCommit else { return }
                didCommit = true
                self?.pendingCommitClosure = nil
                postEditLogger.info("PostEditWatcher commit (\(reason)): \(injectedTrimmed) -> \(pending)")
                onDetectedEdit(injectedTrimmed, pending, anchor)
            }

            let acceptUneditedOnce: (String) -> Void = { [weak self] reason in
                guard !didCommit, !sawAnyEdit, injectedTrimmed.count >= 4 else { return }
                didCommit = true
                self?.pendingCommitClosure = nil
                postEditLogger.info("PostEditWatcher implicit positive (\(reason)): \(injectedTrimmed)")
                onAcceptedUnedited?(injectedTrimmed, anchor)
            }

            // If user starts next dictation without editing this utterance, treat it as implicit positive
            self.pendingCommitClosure = {
                acceptUneditedOnce("next dictation started unedited")
            }

            // 165 ticks * 120ms ~= 19.8s total watch window
            let maxTicks = 165
            let settleTicks = 9 // ~1.08s stillness ensures IME composition & backspacing finished
            // Tolerate brief transient AX focus loss (e.g. macOS screenshot overlay Cmd+Shift+3/4/5, Spotlight, popovers)
            // for up to ~3.0s before treating the target field as closed.
            let maxNilGraceTicks = 25
            var consecutiveNilTicks = 0

            for tick in 0..<maxTicks {
                try? await Task.sleep(for: .milliseconds(120))
                guard !Task.isCancelled else { return }

                // Periodically refresh focused AX element (every ~0.6s) to handle Electron/web DOM swaps
                let shouldRefreshAX = (tick % 5 == 4) || (consecutiveNilTicks > 0)
                let (currentVal, updatedEl) = Self.readValue(
                    anchor: anchor,
                    element: targetEl,
                    localValueProvider: localValueProvider,
                    preferFreshAX: shouldRefreshAX
                )
                if let updatedEl {
                    targetEl = updatedEl
                }

                guard let currentVal else {
                    consecutiveNilTicks += 1
                    if consecutiveNilTicks < maxNilGraceTicks {
                        continue
                    }
                    if let pending = latestCandidate, Self.isReadyToCommit(candidate: pending, original: injectedTrimmed) {
                        commitOnce(pending, "field closed")
                    } else {
                        acceptUneditedOnce("field closed unedited")
                    }
                    return
                }
                consecutiveNilTicks = 0

                // Messenger Enter-to-send clears the input box right after user edited or accepted a sentence
                if currentVal.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                    if let pending = latestCandidate, Self.isReadyToCommit(candidate: pending, original: injectedTrimmed) {
                        commitOnce(pending, "Enter-to-send cleared")
                    } else {
                        acceptUneditedOnce("Enter-to-send unedited")
                    }
                    return
                }

                if currentVal == lastValueSeen {
                    if let pending = latestCandidate {
                        stableTicks += 1
                        if stableTicks >= settleTicks && Self.isReadyToCommit(candidate: pending, original: injectedTrimmed) {
                            commitOnce(pending, "settled")
                            return
                        }
                    }
                    continue
                }

                lastValueSeen = currentVal
                stableTicks = 0

                if let extracted = Self.extractEditedSpan(
                    currentValue: currentVal,
                    prefixContext: prefixContext,
                    suffixContext: suffixContext,
                    injectedText: injectedTrimmed,
                    baselineValue: baselineValue
                ) {
                    let trimmed = extracted.trimmingCharacters(in: .whitespacesAndNewlines)
                    if !trimmed.isEmpty && trimmed != injectedTrimmed {
                        sawAnyEdit = true
                        latestCandidate = trimmed
                        if Self.isReadyToCommit(candidate: trimmed, original: injectedTrimmed) {
                            self.pendingCommitClosure = {
                                commitOnce(trimmed, "flushed before next dictation")
                            }
                        } else {
                            self.pendingCommitClosure = nil
                        }
                    } else if trimmed == injectedTrimmed {
                        latestCandidate = nil
                        self.pendingCommitClosure = nil
                    }
                }
            }

            if let pending = latestCandidate, Self.isReadyToCommit(candidate: pending, original: injectedTrimmed) {
                commitOnce(pending, "timeout")
            } else {
                acceptUneditedOnce("watch window unedited")
            }
        }
    }

    private static func resolveRange(in baselineValue: String, preValue: String?, insertedText: String) -> NSRange? {
        if let preValue,
           let diffRange = Self.inferInsertedRangeFromDiff(preValue: preValue, postValue: baselineValue, insertedText: insertedText) {
            return diffRange
        }
        let nsBase = baselineValue as NSString
        let exact = nsBase.range(of: insertedText, options: .backwards)
        if exact.location != NSNotFound {
            return exact
        }
        let trimmed = insertedText.trimmingCharacters(in: .whitespacesAndNewlines)
        if !trimmed.isEmpty, trimmed != insertedText {
            let trimmedRange = nsBase.range(of: trimmed, options: .backwards)
            if trimmedRange.location != NSNotFound {
                return trimmedRange
            }
        }
        // Fallback for Electron/Chromium rich editors that convert spaces to NBSP (\u{00A0}) or insert ZWSP (\u{200B}).
        if let normRange = Self.findNormalizedRange(in: baselineValue, needle: trimmed) {
            return normRange
        }
        return nil
    }

    private static func findNormalizedRange(in haystack: String, needle: String) -> NSRange? {
        let normNeedle = needle
            .replacingOccurrences(of: "\u{00A0}", with: " ")
            .replacingOccurrences(of: "\u{200B}", with: "")
            .trimmingCharacters(in: .whitespacesAndNewlines)
        guard !normNeedle.isEmpty else { return nil }

        // Build UTF-16 index map from normalized haystack back to original NSString offsets
        var normChars: [Character] = []
        var utf16Starts: [Int] = []
        var utf16Ends: [Int] = []
        var offset = 0
        for ch in haystack {
            let len = ch.utf16.count
            if ch == "\u{200B}" || ch == "\u{FEFF}" {
                offset += len
                continue
            }
            let mapped: Character = (ch == "\u{00A0}" || ch == "\n" || ch == "\r" || ch == "\t") ? " " : ch
            normChars.append(mapped)
            utf16Starts.append(offset)
            utf16Ends.append(offset + len)
            offset += len
        }
        let normHay = String(normChars)
        let needleChars = Array(normNeedle)
        guard needleChars.count <= normChars.count else { return nil }
        if let found = normHay.range(of: normNeedle, options: .backwards) {
            let startIdx = normHay.distance(from: normHay.startIndex, to: found.lowerBound)
            let endIdx = normHay.distance(from: normHay.startIndex, to: found.upperBound) - 1
            if startIdx >= 0, endIdx >= startIdx, endIdx < utf16Ends.count {
                let loc = utf16Starts[startIdx]
                let endLoc = utf16Ends[endIdx]
                return NSRange(location: loc, length: max(0, endLoc - loc))
            }
        }
        return nil
    }

    static func isReadyToCommit(candidate: String, original: String) -> Bool {
        let trimmed = candidate.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty, trimmed != original else { return false }

        // Only reject trailing/isolated IME mid-composition jamo, NOT intentional chat slang ("ㅋㅋ", "ㅎㅎ", "ㅇㅇ", "ㅠㅠ").
        let allowedChatJamo: Set<Unicode.Scalar> = ["ㅋ", "ㅎ", "ㅇ", "ㅠ", "ㅜ"]
        let tokens = trimmed.split(whereSeparator: \.isWhitespace)
        for token in tokens {
            let scalars = Array(token.unicodeScalars)
            let hasJamo = scalars.contains { (0x3131...0x318E).contains($0.value) || (0x1100...0x11FF).contains($0.value) }
            guard hasJamo else { continue }
            // Allow repeated chat laughter/slang tokens like "ㅋㅋ", "ㅎㅎㅎ", "ㅇㅇ", "ㅠㅠ"
            let isChatSlang = scalars.count >= 2 && scalars.allSatisfy { allowedChatJamo.contains($0) }
            if !isChatSlang {
                return false
            }
        }
        return true
    }

    private static func readValue(
        anchor: OriginTargetAnchor,
        element: AXUIElement?,
        localValueProvider: (@MainActor () -> String?)?,
        preferFreshAX: Bool
    ) -> (String?, AXUIElement?) {
        if let localVal = localValueProvider?() {
            return (localVal, element)
        }
        if preferFreshAX {
            let live = anchor.refreshedFocusedElementAndValue()
            if let val = live.value {
                return (val, live.element ?? element)
            }
        }
        if let el = element, let str = OriginTargetAnchor.readText(from: el) {
            return (str, el)
        }
        let live = anchor.refreshedFocusedElementAndValue()
        return (live.value ?? anchor.currentElementValue(), live.element ?? element)
    }

    static func inferInsertedRangeFromDiff(
        preValue: String,
        postValue: String,
        insertedText: String
    ) -> NSRange? {
        let preNS = preValue as NSString
        let postNS = postValue as NSString
        let preLen = preNS.length
        let postLen = postNS.length
        guard postLen >= preLen else { return nil }

        var prefix = 0
        while prefix < preLen && prefix < postLen && preNS.character(at: prefix) == postNS.character(at: prefix) {
            prefix += 1
        }

        var suffix = 0
        while (prefix + suffix) < preLen
            && (prefix + suffix) < postLen
            && preNS.character(at: preLen - 1 - suffix) == postNS.character(at: postLen - 1 - suffix) {
            suffix += 1
        }

        let candidateLen = postLen - prefix - suffix
        let insLen = (insertedText as NSString).length
        guard candidateLen >= insLen else { return nil }

        let middle = postNS.substring(with: NSRange(location: prefix, length: candidateLen))
        let inner = (middle as NSString).range(of: insertedText)
        guard inner.location != NSNotFound else { return nil }
        return NSRange(location: prefix + inner.location, length: insLen)
    }

    static func extractEditedSpan(
        currentValue: String,
        prefixContext: String,
        suffixContext: String,
        injectedText: String = "",
        baselineValue: String? = nil
    ) -> String? {
        // Fast path: exact surrounding context match
        if currentValue.hasPrefix(prefixContext), currentValue.hasSuffix(suffixContext) {
            let startIdx = currentValue.index(currentValue.startIndex, offsetBy: prefixContext.count)
            let endOffset = currentValue.count - suffixContext.count
            if endOffset >= prefixContext.count {
                let endIdx = currentValue.index(currentValue.startIndex, offsetBy: endOffset)
                let rawSpan = String(currentValue[startIdx..<endIdx])
                if suffixContext.isEmpty && !injectedText.isEmpty {
                    return trimTrailingContinuation(rawSpan: rawSpan, injectedText: injectedText)
                }
                return rawSpan
            }
        }

        // Resilient fallback: when user deletes/adds a space or newline touching prefix/suffix,
        // compute longest common prefix/suffix against `baselineValue` and extract the edited sentence window.
        let reference = baselineValue ?? (prefixContext + injectedText + suffixContext)
        guard !reference.isEmpty, !injectedText.isEmpty else { return nil }

        let refChars = Array(reference)
        let curChars = Array(currentValue)
        var commonPre = 0
        while commonPre < refChars.count && commonPre < curChars.count && refChars[commonPre] == curChars[commonPre] {
            commonPre += 1
        }
        var commonSuf = 0
        while (commonPre + commonSuf) < refChars.count
            && (commonPre + commonSuf) < curChars.count
            && refChars[refChars.count - 1 - commonSuf] == curChars[curChars.count - 1 - commonSuf] {
            commonSuf += 1
        }

        // Map the original injected window inside `reference` into `currentValue`
        let injStart = prefixContext.count
        let injEnd = reference.count - suffixContext.count
        let editStartInCur = min(commonPre, injStart)
        let editEndInCur = max(editStartInCur, curChars.count - min(commonSuf, reference.count - injEnd))
        guard editEndInCur > editStartInCur else { return nil }

        let extracted = String(curChars[editStartInCur..<editEndInCur])
        let trimmed = extracted.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty, trimmed.count <= max(injectedText.count * 3, 240) else { return nil }

        if suffixContext.isEmpty {
            return trimTrailingContinuation(rawSpan: trimmed, injectedText: injectedText)
        }
        return trimmed
    }

    private static func trimTrailingContinuation(rawSpan: String, injectedText: String) -> String {
        let injectedWords = injectedText.split(whereSeparator: \.isWhitespace).map(String.init)
        let spanWords = rawSpan.split(whereSeparator: \.isWhitespace).map(String.init)
        guard !injectedWords.isEmpty, spanWords.count > injectedWords.count + 1 else {
            return rawSpan
        }

        if let lastInjected = injectedWords.last,
           let anchorIdx = spanWords.lastIndex(of: lastInjected),
           anchorIdx >= injectedWords.count - 1,
           anchorIdx + 1 < spanWords.count {
            return spanWords[0...anchorIdx].joined(separator: " ")
        }

        return spanWords.prefix(injectedWords.count + 1).joined(separator: " ")
    }
}
