import SwiftUI

struct AcousticRAGMapSheet: View {
    @Bindable var coordinator: DictationCoordinator
    @Environment(\.dismiss) private var dismiss

    @State private var mapData: AcousticRAGMapResponse?
    @State private var isLoading = true
    @State private var selectedNodeId: Int?
    @State private var hoveredNodeId: Int?
    @State private var filterLanguage: String = "All"
    @State private var searchText: String = ""

    // Interactive Graph Camera
    @State private var zoomScale: CGFloat = 1.0
    @State private var panOffset: CGSize = .zero
    @State private var dragStartOffset: CGSize = .zero

    private let languageFilters = ["All", "Korean", "English", "Japanese", "Chinese"]

    private var filteredNodes: [AcousticRAGNode] {
        guard let nodes = mapData?.nodes else { return [] }
        let byLang = (filterLanguage == "All") ? nodes : nodes.filter { $0.language == filterLanguage }
        let q = searchText.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        if q.isEmpty { return byLang }
        return byLang.filter {
            $0.term.lowercased().contains(q) || $0.app_bundle.lowercased().contains(q)
        }
    }

    private var filteredNodeIds: Set<Int> {
        Set(filteredNodes.map(\.id))
    }

    private var visibleEdges: [AcousticRAGEdge] {
        guard let edges = mapData?.edges else { return [] }
        let ids = filteredNodeIds
        return edges.filter { ids.contains($0.from) && ids.contains($0.to) }
    }

    private var activeFocusId: Int? {
        hoveredNodeId ?? selectedNodeId
    }

    private var selectedNode: AcousticRAGNode? {
        guard let allNodes = mapData?.nodes, !allNodes.isEmpty else { return nil }
        if let sid = selectedNodeId, let found = allNodes.first(where: { $0.id == sid }) {
            return found
        }
        return filteredNodes.first ?? allNodes.first
    }

    private func connectedNodeIds(to nodeId: Int?) -> Set<Int> {
        guard let nodeId else { return [] }
        var set: Set<Int> = [nodeId]
        for e in visibleEdges {
            if e.from == nodeId { set.insert(e.to) }
            if e.to == nodeId { set.insert(e.from) }
        }
        return set
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            headerBar
            Divider().overlay(IdiolectTheme.borderHairline)

            HStack(spacing: 0) {
                graphCanvasPane
                    .frame(maxWidth: .infinity, maxHeight: .infinity)

                Divider().overlay(IdiolectTheme.borderHairline)

                wikiInspectorPane
                    .frame(width: 296)
            }
        }
        .frame(width: 960, height: 600)
        .background(IdiolectTheme.canvasBg)
        .task {
            await reloadMap()
        }
    }

    // MARK: - Top Header Bar

    private var headerBar: some View {
        HStack(spacing: 12) {
            VStack(alignment: .leading, spacing: 2) {
                HStack(spacing: 7) {
                    Image(systemName: "point.3.connected.trianglepath.dotted")
                        .font(.system(size: 13.5, weight: .semibold))
                        .foregroundStyle(IdiolectTheme.statusEmerald)
                    Text(coordinator.t("개인어 발음 지식 그래프", "Idiolect Voice Wiki Graph", ja: "発音ナレッジグラフ", zh: "个人发音知识图谱"))
                        .font(.system(size: 15, weight: .bold))
                        .foregroundStyle(IdiolectTheme.textPrimary)
                }
                Text(coordinator.t(
                    "발음이 가까운 단어들이 자동으로 연결됩니다. 노드를 눌러 교정 이력과 발음 이웃을 위키처럼 탐색하세요.",
                    "Phonetically close terms link automatically. Click any node to inspect corrections and acoustic wiki links.",
                    ja: "発音が近い語が自動で接続されます。ノードを選んで修正履歴と発音リンクを探索できます。",
                    zh: "发音相近的词汇会自动连接。点击节点可像维基一样查看纠错记录与声学关联词。"
                ))
                .font(.system(size: 11.5))
                .foregroundStyle(IdiolectTheme.textSecondary)
            }

            Spacer()

            // Search input
            IdiolectTextField(
                placeholder: coordinator.t("단어 검색...", "Search...", ja: "検索...", zh: "搜索..."),
                text: $searchText
            )
            .frame(width: 150)

            // Clear button
            Button {
                Task {
                    await coordinator.clearAcousticRAG()
                    selectedNodeId = nil
                    hoveredNodeId = nil
                    await reloadMap()
                }
            } label: {
                HStack(spacing: 4) {
                    Image(systemName: "trash")
                        .font(.system(size: 11, weight: .medium))
                    Text(coordinator.t("비우기", "Clear", ja: "消去", zh: "清空"))
                        .font(.system(size: 11.5, weight: .medium))
                }
                .foregroundStyle(IdiolectTheme.textSecondary)
                .padding(.horizontal, 9)
                .padding(.vertical, 6)
                .background(RoundedRectangle(cornerRadius: 7).fill(IdiolectTheme.surfaceElevated))
                .contentShape(Rectangle())
            }
            .buttonStyle(.plain)
            .disabled((mapData?.nodes.isEmpty ?? true))
            .opacity((mapData?.nodes.isEmpty ?? true) ? 0.45 : 1)

            // Reload button
            Button {
                Task { await reloadMap() }
            } label: {
                Image(systemName: "arrow.clockwise")
                    .font(.system(size: 12, weight: .medium))
                    .foregroundStyle(IdiolectTheme.textSecondary)
                    .padding(6.5)
                    .background(RoundedRectangle(cornerRadius: 7).fill(IdiolectTheme.surfaceElevated))
                    .contentShape(Rectangle())
            }
            .buttonStyle(.plain)

            // Close button
            Button {
                dismiss()
            } label: {
                Image(systemName: "xmark")
                    .font(.system(size: 11.5, weight: .semibold))
                    .foregroundStyle(IdiolectTheme.textMuted)
                    .padding(6.5)
                    .contentShape(Rectangle())
            }
            .buttonStyle(.plain)
        }
        .padding(.horizontal, 18)
        .padding(.vertical, 12)
    }

    // MARK: - Left/Center Interactive Knowledge Graph Canvas

    private var graphCanvasPane: some View {
        ZStack(alignment: .topLeading) {
            if isLoading {
                VStack(spacing: 10) {
                    ProgressView().controlSize(.small)
                    Text(coordinator.t("발음 지식 그래프를 불러오는 중...", "Loading voice graph...", ja: "グラフを読み込み中...", zh: "正在加载知识图谱..."))
                        .font(.system(size: 12))
                        .foregroundStyle(IdiolectTheme.textMuted)
                }
                .frame(maxWidth: .infinity, maxHeight: .infinity)
            } else if filteredNodes.isEmpty {
                VStack(spacing: 10) {
                    Image(systemName: "sparkles")
                        .font(.system(size: 26))
                        .foregroundStyle(IdiolectTheme.textMuted.opacity(0.6))
                    Text(coordinator.t(
                        "아직 쌓인 발음 지식 노드가 없습니다",
                        "No voice memory nodes yet",
                        ja: "まだ発音ノードがありません",
                        zh: "暂无发音知识节点"
                    ))
                    .font(.system(size: 13.5, weight: .semibold))
                    .foregroundStyle(IdiolectTheme.textPrimary)
                    Text(coordinator.t(
                        "평소처럼 받아쓰기하고 전문용어나 고유명사를 고치면 여기에 발음 그래프가 자동으로 자라납니다.",
                        "Dictate naturally and fix domain terms or names — your acoustic knowledge graph will grow here automatically.",
                        ja: "普段通り音声入力して専門用語を直すと、ここに発音グラフが自動で育ちます。",
                        zh: "日常听写并修正专有名词后，这里会自动生长出你的发音知识图谱。"
                    ))
                    .font(.system(size: 11.5))
                    .foregroundStyle(IdiolectTheme.textMuted)
                    .multilineTextAlignment(.center)
                    .frame(maxWidth: 340)
                }
                .frame(maxWidth: .infinity, maxHeight: .infinity)
            } else {
                GeometryReader { geo in
                    let nodes = filteredNodes
                    let edges = visibleEdges
                    let positions = computeGraphPositions(nodes: nodes, size: geo.size)
                    let focusId = activeFocusId
                    let connected = connectedNodeIds(to: focusId)

                    ZStack {
                        // Dot grid + Edges
                        Canvas { ctx, size in
                            // Subtle dot grid
                            let spacing: CGFloat = 24 * zoomScale
                            if spacing >= 10 {
                                let ox = (panOffset.width.truncatingRemainder(dividingBy: spacing) + spacing).truncatingRemainder(dividingBy: spacing)
                                let oy = (panOffset.height.truncatingRemainder(dividingBy: spacing) + spacing).truncatingRemainder(dividingBy: spacing)
                                var x = ox
                                while x < size.width {
                                    var y = oy
                                    while y < size.height {
                                        let r = CGRect(x: x - 0.75, y: y - 0.75, width: 1.5, height: 1.5)
                                        ctx.fill(Path(ellipseIn: r), with: .color(Color.gray.opacity(0.14)))
                                        y += spacing
                                    }
                                    x += spacing
                                }
                            }

                            // Graph Edges
                            for e in edges {
                                guard let p1 = positions[e.from], let p2 = positions[e.to] else { continue }
                                let isHighlighted = focusId == nil || (e.from == focusId || e.to == focusId)
                                let alpha: Double
                                if let fid = focusId {
                                    alpha = (e.from == fid || e.to == fid) ? max(0.45, min(0.9, e.similarity)) : 0.06
                                } else {
                                    alpha = max(0.14, min(0.50, (e.similarity - 0.45) * 0.9))
                                }
                                var path = Path()
                                path.move(to: p1)
                                path.addLine(to: p2)
                                ctx.stroke(
                                    path,
                                    with: .color(isHighlighted && focusId != nil
                                        ? IdiolectTheme.statusEmerald.opacity(alpha)
                                        : Color.gray.opacity(alpha)),
                                    lineWidth: (isHighlighted && focusId != nil) ? (e.similarity >= 0.80 ? 2.0 : 1.3) : 1.0
                                )
                            }
                        }

                        // Interactive Nodes
                        ForEach(nodes) { node in
                            if let pt = positions[node.id] {
                                let isSelected = (node.id == selectedNode?.id)
                                let isHovered = (node.id == hoveredNodeId)
                                let isDimmed = (focusId != nil && !connected.contains(node.id))
                                let dotSize = nodeRadius(for: node) * 2

                                Button {
                                    withAnimation(.spring(response: 0.25, dampingFraction: 0.82)) {
                                        selectedNodeId = node.id
                                    }
                                } label: {
                                    VStack(spacing: 4) {
                                        ZStack {
                                            if isSelected || isHovered {
                                                Circle()
                                                    .fill(IdiolectTheme.statusEmerald.opacity(0.22))
                                                    .frame(width: dotSize + 10, height: dotSize + 10)
                                            }
                                            Circle()
                                                .fill(nodeColor(for: node, isSelected: isSelected))
                                                .frame(width: dotSize, height: dotSize)
                                                .overlay(
                                                    Circle()
                                                        .strokeBorder(
                                                            isSelected ? IdiolectTheme.textPrimary : Color.white.opacity(0.25),
                                                            lineWidth: isSelected ? 1.8 : 0.8
                                                        )
                                                )
                                        }

                                        Text(node.term)
                                            .font(.system(size: isSelected ? 12 : 11, weight: isSelected ? .bold : .medium))
                                            .foregroundStyle(isSelected ? IdiolectTheme.textPrimary : IdiolectTheme.textSecondary)
                                            .padding(.horizontal, 6)
                                            .padding(.vertical, 2)
                                            .background(
                                                Capsule()
                                                    .fill(IdiolectTheme.canvasBg.opacity(isSelected ? 0.92 : 0.72))
                                                    .overlay(
                                                        Capsule()
                                                            .strokeBorder(
                                                                isSelected ? IdiolectTheme.statusEmerald.opacity(0.6) : Color.clear,
                                                                lineWidth: 1
                                                            )
                                                    )
                                            )
                                            .lineLimit(1)
                                    }
                                    .opacity(isDimmed ? 0.22 : 1.0)
                                    .contentShape(Rectangle())
                                }
                                .buttonStyle(.plain)
                                .onHover { hovering in
                                    withAnimation(.easeInOut(duration: 0.14)) {
                                        hoveredNodeId = hovering ? node.id : (hoveredNodeId == node.id ? nil : hoveredNodeId)
                                    }
                                }
                                .position(pt)
                            }
                        }
                    }
                    .contentShape(Rectangle())
                    .gesture(
                        DragGesture()
                            .onChanged { value in
                                panOffset = CGSize(
                                    width: dragStartOffset.width + value.translation.width,
                                    height: dragStartOffset.height + value.translation.height
                                )
                            }
                            .onEnded { _ in
                                dragStartOffset = panOffset
                            }
                    )
                }
            }

            // Floating Language Filter Pills (Top-Left)
            HStack(spacing: 5) {
                ForEach(languageFilters, id: \.self) { lang in
                    let active = (filterLanguage == lang)
                    Button {
                        withAnimation(.easeInOut(duration: 0.15)) {
                            filterLanguage = lang
                        }
                    } label: {
                        Text(lang)
                            .font(.system(size: 10.5, weight: active ? .semibold : .medium))
                            .foregroundStyle(active ? IdiolectTheme.primaryButtonFg : IdiolectTheme.textSecondary)
                            .padding(.horizontal, 9)
                            .padding(.vertical, 4)
                            .background(
                                Capsule().fill(active ? IdiolectTheme.primaryButtonBg : IdiolectTheme.surfaceElevated.opacity(0.92))
                            )
                            .overlay(
                                Capsule().strokeBorder(IdiolectTheme.borderHairline, lineWidth: active ? 0 : 0.7)
                            )
                            .contentShape(Capsule())
                    }
                    .buttonStyle(.plain)
                }
            }
            .padding(12)

            // Floating Bottom-Left Legend & Bottom-Right Zoom Controls
            VStack {
                Spacer()
                HStack {
                    if let data = mapData {
                        HStack(spacing: 10) {
                            HStack(spacing: 4) {
                                Circle().fill(IdiolectTheme.statusEmerald).frame(width: 7, height: 7)
                                Text(coordinator.t("수정 학습됨", "Corrected", ja: "修正学習", zh: "纠错学习"))
                            }
                            HStack(spacing: 4) {
                                Circle().fill(IdiolectTheme.textSecondary.opacity(0.75)).frame(width: 7, height: 7)
                                Text(coordinator.t("일반 발화", "Spoken", ja: "通常発話", zh: "自然发声"))
                            }
                            Text("·")
                            Text("\(filteredNodes.count) nodes · \(visibleEdges.count) links · \(data.total_vectors) chunks")
                                .font(.system(size: 10, design: .monospaced))
                        }
                        .font(.system(size: 10.5))
                        .foregroundStyle(IdiolectTheme.textMuted)
                        .padding(.horizontal, 10)
                        .padding(.vertical, 6)
                        .background(Capsule().fill(IdiolectTheme.surfaceElevated.opacity(0.92)))
                        .overlay(Capsule().strokeBorder(IdiolectTheme.borderHairline, lineWidth: 0.7))
                    }

                    Spacer()

                    HStack(spacing: 4) {
                        Button {
                            withAnimation(.easeOut(duration: 0.15)) {
                                zoomScale = max(0.6, zoomScale - 0.18)
                            }
                        } label: {
                            Image(systemName: "minus")
                                .font(.system(size: 10.5, weight: .semibold))
                                .frame(width: 24, height: 24)
                                .contentShape(Rectangle())
                        }
                        .buttonStyle(.plain)

                        Button {
                            withAnimation(.spring(response: 0.28, dampingFraction: 0.85)) {
                                zoomScale = 1.0
                                panOffset = .zero
                                dragStartOffset = .zero
                            }
                        } label: {
                            Text("\(Int(round(zoomScale * 100)))%")
                                .font(.system(size: 10.5, weight: .medium, design: .monospaced))
                                .padding(.horizontal, 6)
                                .frame(height: 24)
                                .contentShape(Rectangle())
                        }
                        .buttonStyle(.plain)

                        Button {
                            withAnimation(.easeOut(duration: 0.15)) {
                                zoomScale = min(2.2, zoomScale + 0.18)
                            }
                        } label: {
                            Image(systemName: "plus")
                                .font(.system(size: 10.5, weight: .semibold))
                                .frame(width: 24, height: 24)
                                .contentShape(Rectangle())
                        }
                        .buttonStyle(.plain)
                    }
                    .foregroundStyle(IdiolectTheme.textSecondary)
                    .padding(.horizontal, 4)
                    .background(RoundedRectangle(cornerRadius: 8).fill(IdiolectTheme.surfaceElevated.opacity(0.92)))
                    .overlay(RoundedRectangle(cornerRadius: 8).strokeBorder(IdiolectTheme.borderHairline, lineWidth: 0.7))
                }
                .padding(12)
            }
        }
        .background(IdiolectTheme.surfaceSidebar.opacity(0.25))
    }

    // MARK: - Right LLM-Wiki Style Concept Inspector

    private var wikiInspectorPane: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 16) {
                if let node = selectedNode {
                    // Concept Title & Tags
                    VStack(alignment: .leading, spacing: 8) {
                        HStack(alignment: .firstTextBaseline) {
                            Text(node.term)
                                .font(.system(size: 19, weight: .bold))
                                .foregroundStyle(IdiolectTheme.textPrimary)
                            Spacer()
                            Text("\(node.count)x")
                                .font(.system(size: 11.5, weight: .semibold, design: .monospaced))
                                .foregroundStyle(IdiolectTheme.statusEmerald)
                                .padding(.horizontal, 7)
                                .padding(.vertical, 2.5)
                                .background(Capsule().fill(IdiolectTheme.statusEmerald.opacity(0.12)))
                        }

                        // Wiki Tags
                        HStack(spacing: 6) {
                            wikiTag("#\(node.language)")
                            if !shortAppName(node.app_bundle).isEmpty {
                                wikiTag("#\(shortAppName(node.app_bundle))")
                            }
                            if node.is_correction {
                                wikiTag(coordinator.t("#수정학습됨", "#Corrected", ja: "#修正学習", zh: "#纠错学习"), accent: true)
                            }
                        }
                    }

                    Divider().overlay(IdiolectTheme.borderHairline)

                    // Section 1: Linked Corrections & Lexicon Backlinks
                    let backlinks = matchingCorrectionBacklinks(for: node.term)
                    VStack(alignment: .leading, spacing: 8) {
                        Text(coordinator.t("교정 · 사전 백링크", "Correction & Lexicon Backlinks", ja: "修正・辞書バックリンク", zh: "纠错与词典反向链接"))
                            .font(.system(size: 11, weight: .semibold))
                            .foregroundStyle(IdiolectTheme.textMuted)

                        if backlinks.isEmpty {
                            Text(coordinator.t(
                                "아직 이 단어와 연결된 오인식 교정 기록이 없습니다.",
                                "No post-edit correction backlinks recorded for this term yet.",
                                ja: "この語に関連する修正記録はまだありません。",
                                zh: "该词尚无关联的纠错记录。"
                            ))
                            .font(.system(size: 11.5))
                            .foregroundStyle(IdiolectTheme.textMuted)
                            .padding(10)
                            .frame(maxWidth: .infinity, alignment: .leading)
                            .background(RoundedRectangle(cornerRadius: 8).fill(IdiolectTheme.surfaceElevated.opacity(0.6)))
                        } else {
                            VStack(spacing: 6) {
                                ForEach(backlinks, id: \.self) { pair in
                                    HStack(spacing: 6) {
                                        Text(pair.before)
                                            .font(.system(size: 11.5))
                                            .foregroundStyle(IdiolectTheme.textMuted)
                                            .strikethrough()
                                            .lineLimit(1)
                                        Image(systemName: "arrow.right")
                                            .font(.system(size: 9.5, weight: .semibold))
                                            .foregroundStyle(IdiolectTheme.statusEmerald)
                                        Text(pair.after)
                                            .font(.system(size: 11.5, weight: .semibold))
                                            .foregroundStyle(IdiolectTheme.textPrimary)
                                            .lineLimit(1)
                                        Spacer()
                                    }
                                    .padding(.horizontal, 10)
                                    .padding(.vertical, 7)
                                    .background(RoundedRectangle(cornerRadius: 8).fill(IdiolectTheme.surfaceElevated))
                                }
                            }
                        }
                    }

                    // Section 2: Acoustic Wiki Links ([[Neighbors]])
                    VStack(alignment: .leading, spacing: 8) {
                        Text(coordinator.t("발음이 가까운 이웃 [[링크]]", "Acoustic Neighbors [[Links]]", ja: "発音が近い語 [[リンク]]", zh: "声学相近词 [[链接]]"))
                            .font(.system(size: 11, weight: .semibold))
                            .foregroundStyle(IdiolectTheme.textMuted)

                        if node.neighbors.isEmpty {
                            Text(coordinator.t(
                                "연결된 이웃 단어가 아직 없습니다.",
                                "No linked acoustic neighbors yet.",
                                ja: "接続された隣接語はまだありません。",
                                zh: "暂无相邻声学词。"
                            ))
                            .font(.system(size: 11.5))
                            .foregroundStyle(IdiolectTheme.textMuted)
                        } else {
                            VStack(spacing: 6) {
                                ForEach(Array(node.neighbors.prefix(8)), id: \.self) { nb in
                                    let target = mapData?.nodes.first(where: { $0.term == nb.term })
                                    Button {
                                        if let t = target {
                                            withAnimation(.spring(response: 0.25, dampingFraction: 0.82)) {
                                                selectedNodeId = t.id
                                            }
                                        }
                                    } label: {
                                        HStack(spacing: 8) {
                                            Text("[[\(nb.term)]]")
                                                .font(.system(size: 12, weight: .semibold, design: .monospaced))
                                                .foregroundStyle(IdiolectTheme.statusEmerald)
                                                .lineLimit(1)
                                            Spacer()
                                            Text("\(Int(round(nb.similarity * 100)))%")
                                                .font(.system(size: 11, weight: .semibold, design: .monospaced))
                                                .foregroundStyle(IdiolectTheme.textSecondary)
                                        }
                                        .padding(.horizontal, 10)
                                        .padding(.vertical, 7.5)
                                        .background(
                                            RoundedRectangle(cornerRadius: 8, style: .continuous)
                                                .fill(IdiolectTheme.surfaceElevated)
                                                .overlay(
                                                    RoundedRectangle(cornerRadius: 8, style: .continuous)
                                                        .strokeBorder(
                                                            nb.similarity >= 0.80
                                                                ? IdiolectTheme.statusEmerald.opacity(0.45)
                                                                : IdiolectTheme.borderHairline,
                                                            lineWidth: 1
                                                        )
                                                )
                                        )
                                        .contentShape(Rectangle())
                                    }
                                    .buttonStyle(.plain)
                                }
                            }
                        }
                    }

                    // Section 3: All Words Quick Index
                    if filteredNodes.count > 1 {
                        Divider().overlay(IdiolectTheme.borderHairline)
                        VStack(alignment: .leading, spacing: 6) {
                            Text(coordinator.t("전체 색인", "Index", ja: "索引", zh: "全部索引"))
                                .font(.system(size: 11, weight: .semibold))
                                .foregroundStyle(IdiolectTheme.textMuted)

                            FlowIndexWrap(nodes: filteredNodes, selectedId: node.id) { clicked in
                                withAnimation(.spring(response: 0.25, dampingFraction: 0.82)) {
                                    selectedNodeId = clicked.id
                                }
                            }
                        }
                    }
                } else {
                    VStack(alignment: .leading, spacing: 8) {
                        Text(coordinator.t("위키 인스펙터", "Wiki Inspector", ja: "ウィキ詳細", zh: "维基详情"))
                            .font(.system(size: 13.5, weight: .semibold))
                            .foregroundStyle(IdiolectTheme.textPrimary)
                        Text(coordinator.t(
                            "그래프에서 단어를 선택하면 교정 이력과 발음 이웃 링크를 여기서 볼 수 있습니다.",
                            "Select any node on the graph to view its correction backlinks and acoustic neighbors.",
                            ja: "グラフから単語を選ぶと修正履歴と発音リンクが表示されます。",
                            zh: "在图谱中选择任意节点即可查看纠错记录和声学关联词。"
                        ))
                        .font(.system(size: 11.5))
                        .foregroundStyle(IdiolectTheme.textMuted)
                    }
                }
            }
            .padding(16)
        }
        .background(IdiolectTheme.surfaceSidebar.opacity(0.45))
    }

    private func wikiTag(_ text: String, accent: Bool = false) -> some View {
        Text(text)
            .font(.system(size: 10.5, weight: .medium, design: .monospaced))
            .foregroundStyle(accent ? IdiolectTheme.statusEmerald : IdiolectTheme.textSecondary)
            .padding(.horizontal, 7)
            .padding(.vertical, 3)
            .background(
                Capsule().fill(accent ? IdiolectTheme.statusEmerald.opacity(0.12) : IdiolectTheme.surfaceElevated)
            )
    }

    // MARK: - Graph Layout & Helpers

    private func computeGraphPositions(nodes: [AcousticRAGNode], size: CGSize) -> [Int: CGPoint] {
        guard !nodes.isEmpty else { return [:] }
        let padX: CGFloat = 78
        let padY: CGFloat = 64
        let w = max(120, size.width - padX * 2)
        let h = max(120, size.height - padY * 2)

        let xs = nodes.map(\.x)
        let ys = nodes.map(\.y)
        let minX = xs.min() ?? 0
        let maxX = xs.max() ?? 1
        let minY = ys.min() ?? 0
        let maxY = ys.max() ?? 1
        let spanX = max(1e-4, maxX - minX)
        let spanY = max(1e-4, maxY - minY)

        var pts: [CGPoint] = nodes.enumerated().map { idx, n in
            if nodes.count == 1 {
                return CGPoint(x: size.width / 2, y: size.height / 2)
            }
            let nx = (spanX < 1e-3) ? (0.5 + 0.35 * cos(Double(idx) * 2.399)) : ((n.x - minX) / spanX)
            let ny = (spanY < 1e-3) ? (0.5 + 0.35 * sin(Double(idx) * 2.399)) : ((n.y - minY) / spanY)
            return CGPoint(x: padX + CGFloat(nx) * w, y: padY + CGFloat(ny) * h)
        }

        // Light deterministic repulsion pass so labels never overlap
        let minDist: CGFloat = 66
        for _ in 0..<18 {
            for i in 0..<pts.count {
                for j in (i + 1)..<pts.count {
                    let dx = pts[j].x - pts[i].x
                    let dy = pts[j].y - pts[i].y
                    let dist = max(1.0, hypot(dx, dy))
                    if dist < minDist {
                        let push = (minDist - dist) * 0.35
                        let ux = dx / dist
                        let uy = dy / dist
                        pts[i].x = max(padX, min(size.width - padX, pts[i].x - ux * push))
                        pts[i].y = max(padY, min(size.height - padY, pts[i].y - uy * push))
                        pts[j].x = max(padX, min(size.width - padX, pts[j].x + ux * push))
                        pts[j].y = max(padY, min(size.height - padY, pts[j].y + uy * push))
                    }
                }
            }
        }

        // Apply camera zoom & pan around center
        let cx = size.width / 2
        let cy = size.height / 2
        var result: [Int: CGPoint] = [:]
        for (idx, n) in nodes.enumerated() {
            let p = pts[idx]
            result[n.id] = CGPoint(
                x: cx + (p.x - cx) * zoomScale + panOffset.width,
                y: cy + (p.y - cy) * zoomScale + panOffset.height
            )
        }
        return result
    }

    private func nodeRadius(for node: AcousticRAGNode) -> CGFloat {
        let base: CGFloat = node.is_correction ? 7.5 : 5.5
        let bonus = min(6.5, CGFloat(log2(Double(max(1, node.count)))) * 1.6)
        return base + bonus
    }

    private func nodeColor(for node: AcousticRAGNode, isSelected: Bool) -> Color {
        if isSelected { return IdiolectTheme.statusEmerald }
        if node.is_correction { return IdiolectTheme.statusEmerald.opacity(0.85) }
        return IdiolectTheme.textSecondary.opacity(0.72)
    }

    private struct BacklinkPair: Hashable {
        let before: String
        let after: String
    }

    private func matchingCorrectionBacklinks(for term: String) -> [BacklinkPair] {
        let lower = term.lowercased()
        var out: [BacklinkPair] = []
        var seen: Set<BacklinkPair> = []

        for ev in coordinator.snapshot.learningEvents where ev.decision == .autoApplied {
            if ev.afterTerm.lowercased() == lower || ev.beforeTerm.lowercased() == lower {
                let p = BacklinkPair(before: ev.beforeTerm, after: ev.afterTerm)
                if seen.insert(p).inserted { out.append(p) }
            }
        }
        for lex in coordinator.snapshot.lexicon {
            if lex.englishForm.lowercased() == lower || lex.hangulForm.lowercased() == lower {
                for sp in lex.spokenForms where sp.lowercased() != lower {
                    let target = lex.englishForm.isEmpty ? lex.hangulForm : lex.englishForm
                    let p = BacklinkPair(before: sp, after: target)
                    if seen.insert(p).inserted { out.append(p) }
                }
            }
        }
        return Array(out.prefix(6))
    }

    private func shortAppName(_ bundle: String) -> String {
        if bundle.isEmpty { return "" }
        return bundle.split(separator: ".").last.map(String.init) ?? bundle
    }

    private func reloadMap() async {
        isLoading = true
        let res = await coordinator.fetchAcousticRAGMap()
        mapData = res
        if selectedNodeId == nil, let first = res?.nodes.first {
            selectedNodeId = first.id
        }
        isLoading = false
    }
}

private struct FlowIndexWrap: View {
    let nodes: [AcousticRAGNode]
    let selectedId: Int
    let onSelect: (AcousticRAGNode) -> Void

    var body: some View {
        let columns = [GridItem(.adaptive(minimum: 74), spacing: 5)]
        LazyVGrid(columns: columns, alignment: .leading, spacing: 5) {
            ForEach(nodes.prefix(24)) { n in
                let isSel = (n.id == selectedId)
                Button {
                    onSelect(n)
                } label: {
                    Text(n.term)
                        .font(.system(size: 10.5, weight: isSel ? .semibold : .regular))
                        .foregroundStyle(isSel ? IdiolectTheme.primaryButtonFg : IdiolectTheme.textSecondary)
                        .lineLimit(1)
                        .padding(.horizontal, 7)
                        .padding(.vertical, 3.5)
                        .frame(maxWidth: .infinity)
                        .background(
                            RoundedRectangle(cornerRadius: 6)
                                .fill(isSel ? IdiolectTheme.primaryButtonBg : IdiolectTheme.surfaceElevated)
                        )
                        .contentShape(Rectangle())
                }
                .buttonStyle(.plain)
            }
        }
    }
}
