import AppKit
import SwiftUI

struct PersonalizationView: View {
    @Bindable var coordinator: DictationCoordinator
    var onOpenVoiceAdaptation: (() -> Void)? = nil

    enum ScopeSelection: Hashable {
        case global
        case app(String) // bundleId
    }

    enum SortMode: String, CaseIterable {
        case recent = "최신순"
        case alphabetical = "가나다순"
    }

    private enum UnifiedWordItem: Identifiable {
        case vocab(RecognitionVocabEntry)
        case correction(LexiconEntry)

        var id: String {
            switch self {
            case .vocab(let e): return "v-\(e.id.uuidString)"
            case .correction(let e): return "c-\(e.id)"
            }
        }

        var primaryText: String {
            switch self {
            case .vocab(let e): return e.term
            case .correction(let e):
                return e.preference == .hangul ? e.hangulForm : e.englishForm
            }
        }

        var searchBlob: String {
            switch self {
            case .vocab(let e):
                return "\(e.term) \(e.appName)".lowercased()
            case .correction(let e):
                return "\(e.spokenForms.joined(separator: " ")) \(e.englishForm) \(e.hangulForm)".lowercased()
            }
        }
    }

    @State private var selection: ScopeSelection = .global
    @State private var sortMode: SortMode = .recent
    @State private var searchText = ""
    @State private var showBuiltinSeeds = false

    @State private var newWord = ""
    @State private var newMisheard = ""

    @State private var editingVocabId: UUID?
    @State private var editingVocabText = ""

    @State private var showAddAppPopover = false
    @State private var showRAGMapSheet = false

    @State private var highlightedVocabIds: Set<UUID> = []
    @State private var highlightedLexiconIds: Set<Int64> = []

    private var activeScopeKey: String {
        switch selection {
        case .global: return RecognitionVocabEntry.globalScopeKey
        case .app(let bundleId): return bundleId
        }
    }

    private var activeAppOverride: AppStyleOverride? {
        if case .app(let bid) = selection {
            return coordinator.snapshot.appOverrides.first(where: { $0.bundleId == bid })
        }
        return nil
    }

    private var activeApps: [AppStyleOverride] {
        coordinator.snapshot.appOverrides
            .filter { $0.bundleId != "com.leejongmin.idiolect" }
            .sorted { a, b in
                if a.useCount != b.useCount { return a.useCount > b.useCount }
                return a.appName.localizedCaseInsensitiveCompare(b.appName) == .orderedAscending
            }
    }

    private func consumeUnseenForCurrentView() {
        highlightedVocabIds = coordinator.consumeUnseenVocab(scopeKey: activeScopeKey)
        highlightedLexiconIds = coordinator.consumeUnseenLexicon(scopeKey: activeScopeKey)
    }

    private var isVectorMode: Bool {
        coordinator.speechEngineKind == .idiolectMLX
    }

    private func combinedCount(for scopeKey: String) -> Int {
        let vocabCount = coordinator.recognitionVocab.filter { $0.scopeKey == scopeKey }.count
        if isVectorMode {
            return vocabCount
        }
        let lexCount = coordinator.snapshot.lexicon.filter { entry in
            entry.source != .builtinSeed && (scopeKey == RecognitionVocabEntry.globalScopeKey ? entry.appScope == nil : entry.appScope == scopeKey)
        }.count
        return vocabCount + lexCount
    }

    var body: some View {
        let scopeAppName = activeAppOverride?.appName ?? coordinator.t("공용", "Global", ja: "共通", zh: "全局")
        let lexiconScope: String? = activeAppOverride?.bundleId

        let vocabEntries = coordinator.recognitionVocab.filter { $0.scopeKey == activeScopeKey }
        let lexiconEntries: [LexiconEntry] = isVectorMode ? [] : coordinator.snapshot.lexicon.filter { entry in
            let scopeMatch = (lexiconScope == nil) ? (entry.appScope == nil) : (entry.appScope == lexiconScope)
            guard scopeMatch else { return false }
            if entry.source == .builtinSeed && !showBuiltinSeeds {
                return false
            }
            return true
        }

        let combined: [UnifiedWordItem] = {
            var list: [UnifiedWordItem] = vocabEntries.map { .vocab($0) } + lexiconEntries.map { .correction($0) }
            let q = searchText.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
            if !q.isEmpty {
                list = list.filter { $0.searchBlob.contains(q) }
            }
            if sortMode == .alphabetical {
                list.sort { $0.primaryText.localizedCaseInsensitiveCompare($1.primaryText) == .orderedAscending }
            }
            return list
        }()

        ScrollView {
            VStack(alignment: .leading, spacing: 20) {
                IdiolectSectionHeader(
                    isVectorMode
                        ? coordinator.t("인식 단어 · 발음 후보", "Acoustic Vocabulary", ja: "認識単語・発音候補", zh: "识别词库 · 发音候选")
                        : coordinator.t("단어장", "Vocabulary", ja: "単語帳", zh: "词库"),
                    subtitle: isVectorMode
                        ? coordinator.t(
                            "고급 엔진(MLX)은 텍스트 치환 대신 발음 벡터(Acoustic RAG · Two-Tower)로 단어를 직접 인식합니다.",
                            "Advanced MLX mode matches spoken acoustics directly via Two-Tower & Acoustic RAG instead of text replacement."
                        )
                        : coordinator.t(
                            "자주 쓰는 고유명사와 오인식 교정을 관리합니다.",
                            "Manage custom names, terms, and misheard replacements."
                        )
                )

                // Explicit replacement-lexicon disabled banner + redirect in MLX Acoustic RAG mode
                if isVectorMode {
                    HStack(spacing: 12) {
                        Image(systemName: "waveform.and.magnifyingglass")
                            .font(.system(size: 15, weight: .semibold))
                            .foregroundStyle(IdiolectTheme.statusEmerald)
                            .frame(width: 32, height: 32)
                            .background(
                                RoundedRectangle(cornerRadius: 8, style: .continuous)
                                    .fill(IdiolectTheme.statusEmerald.opacity(0.12))
                            )

                        VStack(alignment: .leading, spacing: 2) {
                            Text(coordinator.t(
                                "텍스트 치환 단어장 비활성화됨 · 발음 RAG 모드",
                                "Text-Replacement Lexicon Disabled · Acoustic RAG Mode"
                            ))
                            .font(.system(size: 12.5, weight: .semibold))
                            .foregroundStyle(IdiolectTheme.textPrimary)

                            Text(coordinator.t(
                                "고급 엔진(MLX)에서는 A→B 문자열 치환 대신 발음 기억 벡터로 직접 인식합니다. 아래 목록은 Two-Tower 발음 후보로만 사용됩니다.",
                                "Advanced MLX mode recognizes terms directly via acoustic vectors instead of A→B replacement. Entries below serve as Two-Tower candidates only."
                            ))
                            .font(.system(size: 11))
                            .foregroundStyle(IdiolectTheme.textSecondary)
                            .fixedSize(horizontal: false, vertical: true)
                        }

                        Spacer(minLength: 8)

                        HStack(spacing: 8) {
                            IdiolectSecondaryButton(
                                title: coordinator.t("발음 맵 열기", "Open Voice Map"),
                                systemImage: "sparkles"
                            ) {
                                showRAGMapSheet = true
                            }

                            if let onOpenVoiceAdaptation {
                                IdiolectGhostButton(
                                    title: coordinator.t("음성 적응", "Voice Settings")
                                ) {
                                    onOpenVoiceAdaptation()
                                }
                            }
                        }
                    }
                    .obsidianCard(cornerRadius: 11, padding: 13)
                    .sheet(isPresented: $showRAGMapSheet) {
                        AcousticRAGMapSheet(coordinator: coordinator)
                    }
                }

                // Horizontal App Scope Filter Bar (replaces nested 218px sidebar)
                appScopeBar

                // Single-line Quick Add Card
                HStack(spacing: 8) {
                    IdiolectTextField(
                        placeholder: coordinator.t("기억할 단어 (예: 티모, Supabase)", "Term to remember (e.g. Supabase)"),
                        text: $newWord
                    ) {
                        commitUnifiedWord(scopeKey: activeScopeKey, appName: scopeAppName, lexiconScope: lexiconScope)
                    }

                    if !isVectorMode {
                        IdiolectTextField(
                            placeholder: coordinator.t("잘못 들리는 말 · 선택 (예: 팀호)", "Misheard as · optional"),
                            text: $newMisheard
                        ) {
                            commitUnifiedWord(scopeKey: activeScopeKey, appName: scopeAppName, lexiconScope: lexiconScope)
                        }
                        .frame(maxWidth: 220)
                    }

                    IdiolectPrimaryButton(title: coordinator.t("추가", "Add")) {
                        commitUnifiedWord(scopeKey: activeScopeKey, appName: scopeAppName, lexiconScope: lexiconScope)
                    }
                }
                .obsidianCard(cornerRadius: 11, padding: 12)

                // List Header: count + compact search + overflow menu
                HStack(spacing: 10) {
                    Text("\(scopeAppName) · \(combined.count)")
                        .font(.system(size: 12, weight: .semibold))
                        .foregroundStyle(IdiolectTheme.textSecondary)

                    Spacer()

                    IdiolectTextField(placeholder: coordinator.t("검색...", "Search..."), text: $searchText)
                        .frame(width: 170)

                    Menu {
                        Section(coordinator.t("정렬", "Sort")) {
                            ForEach(SortMode.allCases, id: \.self) { mode in
                                Button {
                                    sortMode = mode
                                } label: {
                                    if sortMode == mode {
                                        Label(mode.rawValue, systemImage: "checkmark")
                                    } else {
                                        Text(mode.rawValue)
                                    }
                                }
                            }
                        }

                        if lexiconScope == nil {
                            Divider()
                            Toggle(coordinator.t("기본 제공 사전 포함", "Show Built-in Dictionary"), isOn: $showBuiltinSeeds)
                        }

                        if let app = activeAppOverride {
                            Divider()
                            Button(role: .destructive) {
                                coordinator.deleteAppOverride(bundleId: app.bundleId)
                                selection = .global
                            } label: {
                                Label(coordinator.t("이 앱 목록에서 제거", "Remove App"), systemImage: "trash")
                            }
                        }
                    } label: {
                        Image(systemName: "ellipsis.circle")
                            .font(.system(size: 15))
                            .foregroundStyle(IdiolectTheme.textSecondary)
                            .frame(width: 28, height: 28)
                            .contentShape(Rectangle())
                    }
                    .menuStyle(.borderlessButton)
                    .fixedSize()
                }

                // Word List
                if combined.isEmpty {
                    VStack(spacing: 6) {
                        Text(searchText.isEmpty
                             ? coordinator.t("등록된 단어가 없습니다", "No saved terms yet")
                             : coordinator.t("검색 결과가 없습니다", "No matching terms"))
                            .font(.system(size: 13.5, weight: .medium))
                            .foregroundStyle(IdiolectTheme.textSecondary)
                        if searchText.isEmpty {
                            Text(coordinator.t(
                                "위에서 추가하거나 받아쓰기 후 오타를 고치면 자동으로 쌓입니다.",
                                "Add above or fix typos after dictation to auto-learn."
                            ))
                            .font(.system(size: 12))
                            .foregroundStyle(IdiolectTheme.textMuted)
                        }
                    }
                    .frame(maxWidth: .infinity)
                    .padding(.vertical, 36)
                    .obsidianCard(cornerRadius: 11, padding: 16)
                } else {
                    LazyVStack(spacing: 6) {
                        ForEach(combined) { item in
                            switch item {
                            case .vocab(let entry):
                                vocabRow(entry, isAppScoped: lexiconScope != nil)
                            case .correction(let entry):
                                correctionRow(entry, isAppScoped: lexiconScope != nil)
                            }
                        }
                    }
                }
            }
            .padding(28)
            .frame(maxWidth: 820, alignment: .leading)
            .frame(maxWidth: .infinity, alignment: .center)
        }
        .onAppear {
            consumeUnseenForCurrentView()
        }
        .onChange(of: selection) { _, _ in
            editingVocabId = nil
            searchText = ""
            consumeUnseenForCurrentView()
        }
    }

    // MARK: - Horizontal App Scope Bar

    private var appScopeBar: some View {
        ScrollView(.horizontal, showsIndicators: false) {
            HStack(spacing: 6) {
                scopeChip(
                    title: coordinator.t("공용", "Global"),
                    count: combinedCount(for: RecognitionVocabEntry.globalScopeKey),
                    isSelected: selection == .global,
                    hasNew: coordinator.hasUnseenPersonalization(scopeKey: RecognitionVocabEntry.globalScopeKey)
                ) {
                    Image(systemName: "globe")
                        .font(.system(size: 11.5, weight: .medium))
                        .foregroundStyle(selection == .global ? IdiolectTheme.textPrimary : IdiolectTheme.textSecondary)
                } onTap: {
                    selection = .global
                }

                ForEach(activeApps, id: \.bundleId) { app in
                    scopeChip(
                        title: app.appName,
                        count: combinedCount(for: app.bundleId),
                        isSelected: selection == .app(app.bundleId),
                        hasNew: coordinator.hasUnseenPersonalization(scopeKey: app.bundleId)
                    ) {
                        appIconView(bundleId: app.bundleId, fallbackCategory: app.category, size: 15)
                    } onTap: {
                        selection = .app(app.bundleId)
                    }
                }

                Button {
                    showAddAppPopover.toggle()
                } label: {
                    HStack(spacing: 4) {
                        Image(systemName: "plus")
                            .font(.system(size: 10, weight: .semibold))
                        Text(coordinator.t("앱 추가", "Add App"))
                            .font(.system(size: 11.5, weight: .medium))
                    }
                    .foregroundStyle(IdiolectTheme.textMuted)
                    .padding(.horizontal, 10)
                    .padding(.vertical, 6)
                    .background(
                        Capsule()
                            .strokeBorder(IdiolectTheme.borderHairline, style: StrokeStyle(lineWidth: 1, dash: [3, 2]))
                    )
                }
                .buttonStyle(.plain)
                .popover(isPresented: $showAddAppPopover, arrowEdge: .bottom) {
                    addAppPopover
                }
            }
            .padding(.vertical, 2)
        }
    }

    private func scopeChip<Icon: View>(
        title: String,
        count: Int,
        isSelected: Bool,
        hasNew: Bool,
        @ViewBuilder icon: () -> Icon,
        onTap: @escaping () -> Void
    ) -> some View {
        Button(action: onTap) {
            HStack(spacing: 6) {
                icon()
                Text(title)
                    .font(.system(size: 12, weight: isSelected ? .semibold : .medium))
                    .foregroundStyle(isSelected ? IdiolectTheme.textPrimary : IdiolectTheme.textSecondary)
                if count > 0 {
                    Text("\(count)")
                        .font(.system(size: 10.5, design: .monospaced))
                        .foregroundStyle(IdiolectTheme.textMuted)
                }
                if hasNew {
                    Circle()
                        .fill(IdiolectTheme.statusEmerald)
                        .frame(width: 5, height: 5)
                }
            }
            .padding(.horizontal, 11)
            .padding(.vertical, 6)
            .background(
                Capsule()
                    .fill(isSelected ? IdiolectTheme.surfaceElevated : IdiolectTheme.surfaceCard)
            )
            .overlay(
                Capsule()
                    .stroke(isSelected ? IdiolectTheme.textMuted.opacity(0.45) : IdiolectTheme.borderHairline, lineWidth: 1)
            )
        }
        .buttonStyle(.plain)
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
                                selection = .app(cand.bundleId)
                                showAddAppPopover = false
                            } label: {
                                HStack(spacing: 8) {
                                    appIconView(bundleId: cand.bundleId, fallbackCategory: .general, size: 18)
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

    // MARK: - Unified Rows

    private func vocabRow(_ entry: RecognitionVocabEntry, isAppScoped: Bool) -> some View {
        let isNew = highlightedVocabIds.contains(entry.id) || coordinator.unseenVocabIds.contains(entry.id)
        return HStack(spacing: 10) {
            if editingVocabId == entry.id {
                IdiolectTextField(placeholder: "단어 입력", text: $editingVocabText) {
                    saveEditedVocab(entry)
                }
                IdiolectPrimaryButton(title: "저장") {
                    saveEditedVocab(entry)
                }
                IdiolectSecondaryButton(title: "취소") {
                    editingVocabId = nil
                }
            } else {
                Text(entry.term)
                    .font(.system(size: 13.5, weight: .semibold))
                    .foregroundStyle(IdiolectTheme.textPrimary)

                if isNew {
                    newPill
                }

                Text(entry.isAutoLearned ? "자동" : "직접")
                    .font(.system(size: 10.5))
                    .foregroundStyle(IdiolectTheme.textMuted)

                Spacer()

                if isAppScoped {
                    IdiolectIconTooltipButton(
                        systemImage: "globe",
                        tooltip: coordinator.t("모든 앱 공용으로 이동", "Move to Global")
                    ) {
                        coordinator.updateRecognitionVocab(
                            id: entry.id,
                            newTerm: entry.term,
                            newScopeKey: RecognitionVocabEntry.globalScopeKey,
                            newAppName: "공용"
                        )
                    }
                }

                IdiolectIconTooltipButton(
                    systemImage: "pencil",
                    tooltip: coordinator.t("단어 수정", "Edit")
                ) {
                    editingVocabId = entry.id
                    editingVocabText = entry.term
                }

                IdiolectIconTooltipButton(
                    systemImage: "trash",
                    tooltip: coordinator.t("삭제", "Delete"),
                    destructive: true
                ) {
                    coordinator.removeRecognitionVocab(id: entry.id)
                }
            }
        }
        .padding(.horizontal, 14)
        .padding(.vertical, 10)
        .background(
            RoundedRectangle(cornerRadius: 9, style: .continuous)
                .fill(IdiolectTheme.surfaceCard)
        )
        .overlay(
            RoundedRectangle(cornerRadius: 9, style: .continuous)
                .stroke(isNew ? IdiolectTheme.statusEmerald.opacity(0.45) : IdiolectTheme.borderHairline, lineWidth: 1)
        )
    }

    private func correctionRow(_ entry: LexiconEntry, isAppScoped: Bool) -> some View {
        let isNew = highlightedLexiconIds.contains(entry.id) || coordinator.unseenLexiconIds.contains(entry.id)
        let targetWord = entry.preference == .hangul ? entry.hangulForm : entry.englishForm
        let spokenDisplay = (entry.spokenForms.first ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
        let showArrow = !spokenDisplay.isEmpty && spokenDisplay.caseInsensitiveCompare(targetWord) != .orderedSame

        return HStack(spacing: 8) {
            if showArrow {
                Text(spokenDisplay)
                    .font(.system(size: 12.5))
                    .foregroundStyle(IdiolectTheme.textMuted)
                Image(systemName: "arrow.right")
                    .font(.system(size: 10, weight: .semibold))
                    .foregroundStyle(IdiolectTheme.textMuted)
            }

            Text(targetWord)
                .font(.system(size: 13.5, weight: .semibold))
                .foregroundStyle(IdiolectTheme.textPrimary)

            if isNew {
                newPill
            }

            Text(entry.source == .builtinSeed ? "기본" : "교정")
                .font(.system(size: 10.5))
                .foregroundStyle(IdiolectTheme.textMuted)

            Spacer()

            if isAppScoped {
                IdiolectIconTooltipButton(
                    systemImage: "globe",
                    tooltip: coordinator.t("모든 앱 공용으로 이동", "Move to Global")
                ) {
                    coordinator.promoteLexiconToGlobal(id: entry.id)
                }
            }

            IdiolectIconTooltipButton(
                systemImage: "trash",
                tooltip: coordinator.t("삭제", "Delete"),
                destructive: true
            ) {
                coordinator.deleteLexicon(id: entry.id)
            }
        }
        .padding(.horizontal, 14)
        .padding(.vertical, 10)
        .background(
            RoundedRectangle(cornerRadius: 9, style: .continuous)
                .fill(IdiolectTheme.surfaceCard)
        )
        .overlay(
            RoundedRectangle(cornerRadius: 9, style: .continuous)
                .stroke(isNew ? IdiolectTheme.statusEmerald.opacity(0.45) : IdiolectTheme.borderHairline, lineWidth: 1)
        )
    }

    private var newPill: some View {
        Text("NEW")
            .font(.system(size: 9.5, weight: .bold, design: .monospaced))
            .foregroundStyle(IdiolectTheme.statusEmerald)
            .padding(.horizontal, 6)
            .padding(.vertical, 2)
            .background(Capsule().fill(IdiolectTheme.statusEmerald.opacity(0.14)))
    }

    // MARK: - Actions

    private func commitUnifiedWord(scopeKey: String, appName: String, lexiconScope: String?) {
        let word = newWord.trimmingCharacters(in: .whitespacesAndNewlines)
        let misheard = newMisheard.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !word.isEmpty else { return }

        if misheard.isEmpty {
            coordinator.addRecognitionVocab(rawInput: word, scopeKey: scopeKey, appName: appName)
        } else {
            let hasLatin = word.unicodeScalars.contains { ($0.value >= 65 && $0.value <= 90) || ($0.value >= 97 && $0.value <= 122) }
            coordinator.addLexiconEntry(
                spoken: misheard,
                english: word,
                hangul: word,
                preference: hasLatin ? .english : .hangul,
                scope: lexiconScope
            )
            coordinator.addRecognitionVocab(rawInput: word, scopeKey: scopeKey, appName: appName)
        }
        newWord = ""
        newMisheard = ""
    }

    private func saveEditedVocab(_ entry: RecognitionVocabEntry) {
        let trimmed = editingVocabText.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return }
        coordinator.updateRecognitionVocab(
            id: entry.id,
            newTerm: trimmed,
            newScopeKey: entry.scopeKey,
            newAppName: entry.appName
        )
        editingVocabId = nil
    }

    @ViewBuilder
    private func appIconView(bundleId: String, fallbackCategory: AppCategory, size: CGFloat = 20) -> some View {
        if let appURL = NSWorkspace.shared.urlForApplication(withBundleIdentifier: bundleId) {
            Image(nsImage: NSWorkspace.shared.icon(forFile: appURL.path))
                .resizable()
                .interpolation(.high)
                .frame(width: size, height: size)
                .clipShape(RoundedRectangle(cornerRadius: size * 0.22, style: .continuous))
        } else {
            Image(systemName: fallbackCategory.symbolName)
                .font(.system(size: size * 0.6))
                .foregroundStyle(IdiolectTheme.textSecondary)
                .frame(width: size, height: size)
        }
    }
}

struct FlowLayout: Layout {
    var spacing: CGFloat = 6

    func sizeThatFits(proposal: ProposedViewSize, subviews: Subviews, cache _: inout ()) -> CGSize {
        let maxW = proposal.width ?? 600
        var x: CGFloat = 0
        var y: CGFloat = 0
        var rowH: CGFloat = 0
        for sub in subviews {
            let sz = sub.sizeThatFits(.unspecified)
            if x + sz.width > maxW && x > 0 {
                x = 0
                y += rowH + spacing
                rowH = 0
            }
            x += sz.width + spacing
            rowH = max(rowH, sz.height)
        }
        return CGSize(width: maxW, height: y + rowH)
    }

    func placeSubviews(in bounds: CGRect, proposal _: ProposedViewSize, subviews: Subviews, cache _: inout ()) {
        var x = bounds.minX
        var y = bounds.minY
        var rowH: CGFloat = 0
        for sub in subviews {
            let sz = sub.sizeThatFits(.unspecified)
            if x + sz.width > bounds.maxX && x > bounds.minX {
                x = bounds.minX
                y += rowH + spacing
                rowH = 0
            }
            sub.place(at: CGPoint(x: x, y: y), proposal: ProposedViewSize(sz))
            x += sz.width + spacing
            rowH = max(rowH, sz.height)
        }
    }
}
