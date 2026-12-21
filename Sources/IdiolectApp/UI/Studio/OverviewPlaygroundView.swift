import AppKit
import SwiftUI

struct OverviewPlaygroundView: View {
    @Bindable var coordinator: DictationCoordinator
    var onNavigate: (StudioTab) -> Void = { _ in }

    @State private var editingItemId: UUID?
    @State private var quickEditText = ""
    @State private var feedbackItemId: UUID?
    @State private var editFeedback: String?
    @State private var copiedItemId: UUID?

    // Interactive dog companion state
    @State private var petCount: Int = 0
    @State private var isPettingHappy: Bool = false
    @State private var petBounce: Bool = false
    @State private var petMessage: String?
    @State private var petResetTask: Task<Void, Never>?
    @State private var showRAGMapSheet: Bool = false

    private static let timeFormatter: DateFormatter = {
        let f = DateFormatter()
        f.dateFormat = "HH:mm"
        return f
    }()

    private var currentDogMood: IdiolectDogCompanionView.Mood {
        if case .recording = coordinator.phase {
            return .listening
        }
        if coordinator.mlxRuntimeStatus.isTrainingPersonal {
            return .learning
        }
        if isPettingHappy {
            return .happy
        }
        if coordinator.mlxRuntimeStatus.personalLoraActive || coordinator.recentDictations.count >= 2 {
            return .happy
        }
        return .curious
    }

    private var liveMicLevel: Float {
        coordinator.audioLevels.max() ?? 0
    }

    private var companionLine: String {
        if let petMessage {
            return petMessage
        }
        if case .recording = coordinator.phase {
            return coordinator.t(
                "열심히 듣고 있어요...",
                "Listening closely...",
                ja: "しっかり聞いています...",
                zh: "正在认真聆听..."
            )
        }
        if coordinator.mlxRuntimeStatus.isTrainingPersonal {
            let step = coordinator.mlxRuntimeStatus.personalTrainStep
            let total = max(1, coordinator.mlxRuntimeStatus.personalTrainTotalSteps)
            return coordinator.t(
                "내 발음과 말투에 맞춰 적응하고 있어요 (\(step)/\(total))",
                "Adapting to your voice & phrasing (\(step)/\(total))",
                ja: "あなたの声と話し方に合わせて適応中 (\(step)/\(total))",
                zh: "正在适应你的发音与表达习惯 (\(step)/\(total))"
            )
        }
        let key = coordinator.hotkeyBinding.localizedLabel(lang: coordinator.uiLanguage)
        if coordinator.mlxRuntimeStatus.personalLoraActive {
            return coordinator.t(
                "내 말투와 어휘를 기억하고 있어요. \(key) 키로 바로 말해보세요.",
                "Adapted to your voice & vocabulary. Hold \(key) to speak.",
                ja: "あなたの話し方と単語を記憶しています。\(key) キーで話してみてください。",
                zh: "已记住你的表达和词汇。按住 \(key) 键直接说话吧。"
            )
        }
        return coordinator.t(
            "쓰다듬어 보거나, \(key) 키를 누르고 편하게 말해보세요.",
            "Click to pet, or hold \(key) and speak naturally.",
            ja: "なでてみるか、\(key) キーを押して自然に話してみてください。",
            zh: "点我摸摸头，或者按住 \(key) 键自然说话吧。"
        )
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            if case .available(let info) = coordinator.updateState {
                HStack(spacing: 10) {
                    Image(systemName: "arrow.down.circle.fill")
                        .font(.system(size: 13))
                        .foregroundStyle(IdiolectTheme.statusEmerald)
                    Text(coordinator.t(
                        "새 버전 v\(info.latestVersion) 출시됨",
                        "New version v\(info.latestVersion) available",
                        ja: "新バージョン v\(info.latestVersion) が公開されました",
                        zh: "新版本 v\(info.latestVersion) 已发布"
                    ))
                        .font(.system(size: 12.5, weight: .semibold))
                        .foregroundStyle(IdiolectTheme.textPrimary)
                    Spacer()
                    IdiolectPrimaryButton(title: coordinator.t("지금 업데이트", "Update Now", ja: "今すぐ更新", zh: "立即更新")) {
                        coordinator.installAppUpdate()
                    }
                }
                .obsidianCard(cornerRadius: 10, padding: 12)
                .padding(.horizontal, 28)
                .padding(.top, 16)
            } else if case .updating(_, let progress, let status) = coordinator.updateState {
                VStack(alignment: .leading, spacing: 6) {
                    HStack {
                        Text(status)
                            .font(.system(size: 12, weight: .semibold))
                            .foregroundStyle(IdiolectTheme.textPrimary)
                        Spacer()
                        Text("\(Int(round(progress * 100)))%")
                            .font(.system(size: 11, weight: .semibold, design: .monospaced))
                            .foregroundStyle(IdiolectTheme.textMuted)
                    }
                    ProgressView(value: progress, total: 1.0)
                        .tint(IdiolectTheme.statusEmerald)
                }
                .obsidianCard(cornerRadius: 10, padding: 12)
                .padding(.horizontal, 28)
                .padding(.top, 16)
            }

            if let notes = coordinator.unseenReleaseNotes {
                VStack(alignment: .leading, spacing: 10) {
                    HStack(spacing: 8) {
                        Text(coordinator.t("v\(notes.version) 업데이트", "v\(notes.version) Update", ja: "v\(notes.version) アップデート", zh: "v\(notes.version) 更新"))
                            .font(.system(size: 10.5, weight: .bold, design: .monospaced))
                            .foregroundStyle(IdiolectTheme.statusEmerald)
                            .padding(.horizontal, 7)
                            .padding(.vertical, 2.5)
                            .background(Capsule().fill(IdiolectTheme.statusEmerald.opacity(0.14)))
                        Text(notes.headline)
                            .font(.system(size: 12.5, weight: .semibold))
                            .foregroundStyle(IdiolectTheme.textPrimary)
                            .lineLimit(1)
                        Spacer()
                        Button {
                            coordinator.dismissReleaseNotes()
                        } label: {
                            Image(systemName: "xmark")
                                .font(.system(size: 10.5, weight: .semibold))
                                .foregroundStyle(IdiolectTheme.textMuted)
                                .padding(4)
                                .contentShape(Rectangle())
                        }
                        .buttonStyle(.plain)
                        .help(coordinator.t("닫기", "Dismiss", ja: "閉じる", zh: "关闭"))
                    }

                    VStack(alignment: .leading, spacing: 4) {
                        ForEach(notes.highlights.prefix(4), id: \.self) { line in
                            HStack(alignment: .top, spacing: 6) {
                                Text("•")
                                    .font(.system(size: 11.5, weight: .bold))
                                    .foregroundStyle(IdiolectTheme.statusEmerald)
                                Text(line)
                                    .font(.system(size: 11.5))
                                    .foregroundStyle(IdiolectTheme.textSecondary)
                                    .fixedSize(horizontal: false, vertical: true)
                            }
                        }
                    }
                }
                .obsidianCard(cornerRadius: 11, padding: 14)
                .padding(.horizontal, 28)
                .padding(.top, 16)
            }

            // Top Companion Header (compact, warm, interactive — zero clutter)
            HStack(spacing: 18) {
                Button {
                    petDog()
                } label: {
                    IdiolectDogCompanionView(
                        mood: currentDogMood,
                        audioLevel: liveMicLevel,
                        size: 74
                    )
                    .scaleEffect(petBounce ? 1.08 : 1.0)
                    .animation(.spring(response: 0.24, dampingFraction: 0.55), value: petBounce)
                }
                .buttonStyle(.plain)
                .help(coordinator.t("클릭해서 쓰다듬기", "Click to pet", ja: "クリックしてなでる", zh: "点击摸摸头"))

                VStack(alignment: .leading, spacing: 6) {
                    HStack(spacing: 8) {
                        Text("Idiolect")
                            .font(.system(size: 18, weight: .bold))
                            .foregroundStyle(IdiolectTheme.textPrimary)

                        if coordinator.mlxRuntimeStatus.isTrainingPersonal {
                            let step = coordinator.mlxRuntimeStatus.personalTrainStep
                            let total = max(1, coordinator.mlxRuntimeStatus.personalTrainTotalSteps)
                            Button {
                                onNavigate(.voiceAdaptation)
                            } label: {
                                HStack(spacing: 5) {
                                    ProgressView()
                                        .controlSize(.mini)
                                    Text(coordinator.t("학습 중 \(step)/\(total)", "Training \(step)/\(total)", ja: "学習中 \(step)/\(total)", zh: "训练中 \(step)/\(total)"))
                                        .font(.system(size: 10.5, weight: .semibold, design: .monospaced))
                                        .foregroundStyle(IdiolectTheme.statusEmerald)
                                }
                                .padding(.horizontal, 8)
                                .padding(.vertical, 3)
                                .background(
                                    Capsule()
                                        .fill(IdiolectTheme.statusEmerald.opacity(0.14))
                                )
                            }
                            .buttonStyle(.plain)
                        } else if coordinator.recentlyCompletedPersonalTraining {
                            Text(coordinator.t("목소리 적응 완료", "Voice Adapted", ja: "適応完了", zh: "声音适应完成"))
                                .font(.system(size: 10.5, weight: .semibold))
                                .foregroundStyle(IdiolectTheme.statusEmerald)
                                .padding(.horizontal, 8)
                                .padding(.vertical, 3)
                                .background(
                                    Capsule()
                                        .fill(IdiolectTheme.statusEmerald.opacity(0.16))
                                )
                        } else if coordinator.mlxRuntimeStatus.personalLoraActive {
                            Text(coordinator.t("내 목소리 적응됨", "Voice Adapted", ja: "声に適応済み", zh: "已适应你的声音"))
                                .font(.system(size: 10.5, weight: .medium))
                                .foregroundStyle(IdiolectTheme.statusEmerald)
                                .padding(.horizontal, 8)
                                .padding(.vertical, 3)
                                .background(
                                    Capsule()
                                        .fill(IdiolectTheme.statusEmerald.opacity(0.12))
                                )
                        }
                    }

                    Text(companionLine)
                        .font(.system(size: 13))
                        .foregroundStyle(IdiolectTheme.textSecondary)
                        .lineLimit(2)
                        .animation(.easeInOut(duration: 0.2), value: companionLine)

                    if coordinator.mlxRuntimeStatus.isTrainingPersonal {
                        HStack(spacing: 10) {
                            ProgressView(value: coordinator.personalTrainingProgress, total: 1.0)
                                .tint(IdiolectTheme.statusEmerald)
                            Button {
                                onNavigate(.voiceAdaptation)
                            } label: {
                                Text(coordinator.t("자세히 →", "Details →", ja: "詳細 →", zh: "详情 →"))
                                    .font(.system(size: 10.5, weight: .semibold))
                                    .foregroundStyle(IdiolectTheme.statusEmerald)
                            }
                            .buttonStyle(.plain)
                        }
                        .padding(.top, 2)
                    }

                    // Compact single-line personalization summary (clickable shortcuts to dedicated tabs)
                    HStack(spacing: 12) {
                        Button {
                            onNavigate(.personalization)
                        } label: {
                            compactStat(coordinator.t("어휘", "Vocab", ja: "単語", zh: "词汇"), "\(coordinator.recognitionVocab.count)")
                        }
                        .buttonStyle(.plain)

                        Button {
                            onNavigate(.personalization)
                        } label: {
                            compactStat(coordinator.t("치환", "Rules", ja: "置換", zh: "替换"), "\(coordinator.snapshot.lexicon.count)")
                        }
                        .buttonStyle(.plain)

                        Button {
                            onNavigate(.voiceAdaptation)
                        } label: {
                            compactStat(coordinator.t("발음 샘플", "Voice Samples", ja: "音声サンプル", zh: "语音样本"), "\(coordinator.mlxRuntimeStatus.personalSampleCount)")
                        }
                        .buttonStyle(.plain)
                        Button {
                            showRAGMapSheet = true
                        } label: {
                            HStack(spacing: 4) {
                                Image(systemName: "point.3.connected.trianglepath.dotted")
                                    .font(.system(size: 10))
                                    .foregroundStyle(IdiolectTheme.statusEmerald)
                                Text(coordinator.t("발음 맵", "Voice Map", ja: "発音マップ", zh: "发音图谱"))
                                    .font(.system(size: 11, weight: .medium))
                                    .foregroundStyle(IdiolectTheme.textSecondary)
                                Text("\(coordinator.mlxRuntimeStatus.acousticRagCount)")
                                    .font(.system(size: 11, weight: .semibold, design: .monospaced))
                                    .foregroundStyle(IdiolectTheme.statusEmerald)
                            }
                            .padding(.horizontal, 7)
                            .padding(.vertical, 2.5)
                            .background(
                                Capsule()
                                    .fill(IdiolectTheme.statusEmerald.opacity(0.10))
                            )
                            .contentShape(Rectangle())
                        }
                        .buttonStyle(.plain)
                        .help(coordinator.t("발음 벡터 RAG 성좌도 열기", "Open 2D Acoustic Vector Memory Map", ja: "2D発音ベクトルマップを開く", zh: "打开 2D 发音向量图谱"))
                    }
                    .padding(.top, 2)
                }

                Spacer(minLength: 8)

                if !(coordinator.accessibilityTrusted && coordinator.microphoneGranted && coordinator.speechGranted) {
                    IdiolectPrimaryButton(title: coordinator.t("권한 연결하기", "Grant Permissions", ja: "権限を許可", zh: "授予权限")) {
                        Task { await coordinator.requestAllPermissions() }
                    }
                }
            }
            .obsidianCard(padding: 18)
            .padding(.horizontal, 28)
            .padding(.top, 24)
            .padding(.bottom, 16)

            // Recent Dictations Header
            HStack(alignment: .center) {
                Text(coordinator.t("최근 입력 기록", "Recent Dictations", ja: "最近の入力履歴", zh: "最近听写记录"))
                    .font(.system(size: 13.5, weight: .semibold))
                    .foregroundStyle(IdiolectTheme.textPrimary)

                if !coordinator.recentDictations.isEmpty {
                    Text("\(coordinator.recentDictations.count)")
                        .font(.system(size: 11, weight: .medium, design: .monospaced))
                        .foregroundStyle(IdiolectTheme.textMuted)
                        .padding(.horizontal, 7)
                        .padding(.vertical, 2)
                        .background(
                            Capsule()
                                .fill(IdiolectTheme.surfaceElevated)
                        )
                }

                Spacer()

                if !coordinator.recentDictations.isEmpty {
                    Button {
                        coordinator.recentDictations.removeAll()
                        editingItemId = nil
                    } label: {
                        Text(coordinator.t("기록 비우기", "Clear", ja: "履歴を消去", zh: "清空记录"))
                            .font(.system(size: 11.5))
                            .foregroundStyle(IdiolectTheme.textMuted)
                    }
                    .buttonStyle(.plain)
                }
            }
            .padding(.horizontal, 28)
            .padding(.bottom, 10)

            // Scrollable Dictation History Timeline
            if coordinator.recentDictations.isEmpty {
                VStack(spacing: 10) {
                    Spacer()
                    Text(coordinator.t(
                        "아직 이번 세션의 입력 기록이 없어요",
                        "No dictations in this session yet",
                        ja: "このセッションの入力履歴はまだありません",
                        zh: "本次会话还没有听写记录"
                    ))
                        .font(.system(size: 14, weight: .medium))
                        .foregroundStyle(IdiolectTheme.textSecondary)
                    let keyLabel = coordinator.hotkeyBinding.localizedLabel(lang: coordinator.uiLanguage)
                    Text(coordinator.t(
                        "\(keyLabel) 키를 누르고 아무 앱에서나 말하면 이곳에 차곡차곡 쌓입니다.",
                        "Hold \(keyLabel) and speak in any app — your dictations will appear here.",
                        ja: "\(keyLabel) キーを押して任意のアプリで話すと、ここに履歴が残ります。",
                        zh: "在任意应用中按住 \(keyLabel) 键说话，记录都会显示在这里。"
                    ))
                        .font(.system(size: 12.5))
                        .foregroundStyle(IdiolectTheme.textMuted)
                        .multilineTextAlignment(.center)
                    Spacer()
                }
                .frame(maxWidth: .infinity, maxHeight: .infinity)
                .padding(.horizontal, 32)
            } else {
                ScrollView {
                    LazyVStack(spacing: 10) {
                        ForEach(coordinator.recentDictations) { item in
                            dictationRow(item)
                        }
                    }
                    .padding(.horizontal, 28)
                    .padding(.bottom, 28)
                }
            }
        }
        .frame(maxWidth: 920, maxHeight: .infinity, alignment: .topLeading)
        .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .top)
        .onAppear {
            coordinator.refreshPermissions()
        }
        .task {
            await coordinator.refreshMLXStatus()
            if case .idle = coordinator.updateState {
                coordinator.checkForUpdates(userInitiated: false)
            }
        }
        .onDisappear {
            petResetTask?.cancel()
        }
        .sheet(isPresented: $showRAGMapSheet) {
            AcousticRAGMapSheet(coordinator: coordinator)
        }
    }

    @ViewBuilder
    private func dictationRow(_ item: LastDictationSummary) -> some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack(spacing: 8) {
                Text(item.targetAppName)
                    .font(.system(size: 11, weight: .semibold))
                    .foregroundStyle(IdiolectTheme.textPrimary)
                    .padding(.horizontal, 8)
                    .padding(.vertical, 2.5)
                    .background(
                        RoundedRectangle(cornerRadius: 5, style: .continuous)
                            .fill(IdiolectTheme.surfaceElevated)
                    )

                Text(Self.timeFormatter.string(from: item.timestamp))
                    .font(.system(size: 11, design: .monospaced))
                    .foregroundStyle(IdiolectTheme.textMuted)

                if item.sttMs > 0 {
                    Text("\(item.sttMs)ms")
                        .font(.system(size: 10.5, design: .monospaced))
                        .foregroundStyle(IdiolectTheme.textMuted)
                }

                Spacer()

                Button {
                    copyText(item)
                } label: {
                    HStack(spacing: 3) {
                        Image(systemName: copiedItemId == item.id ? "checkmark" : "doc.on.doc")
                            .font(.system(size: 10.5))
                        Text(copiedItemId == item.id
                            ? coordinator.t("복사됨", "Copied", ja: "コピー済み", zh: "已复制")
                            : coordinator.t("복사", "Copy", ja: "コピー", zh: "复制"))
                            .font(.system(size: 11))
                    }
                    .foregroundStyle(copiedItemId == item.id ? IdiolectTheme.statusEmerald : IdiolectTheme.textSecondary)
                }
                .buttonStyle(.plain)

                Button {
                    if editingItemId == item.id {
                        editingItemId = nil
                    } else {
                        editingItemId = item.id
                        quickEditText = item.finalText
                        editFeedback = nil
                    }
                } label: {
                    HStack(spacing: 3) {
                        Image(systemName: "pencil")
                            .font(.system(size: 10.5))
                        Text(editingItemId == item.id
                            ? coordinator.t("닫기", "Close", ja: "閉じる", zh: "关闭")
                            : coordinator.t("수정 학습", "Teach Edit", ja: "修正を学習", zh: "纠错学习"))
                            .font(.system(size: 11))
                    }
                    .foregroundStyle(IdiolectTheme.textSecondary)
                }
                .buttonStyle(.plain)
            }

            Text(item.finalText)
                .font(.system(size: 13.5, weight: .regular))
                .foregroundStyle(IdiolectTheme.textPrimary)
                .lineSpacing(3)
                .textSelection(.enabled)

            if editingItemId == item.id {
                HStack(spacing: 8) {
                    IdiolectTextField(
                        placeholder: coordinator.t(
                            "올바른 표현으로 고쳐서 학습시키기...",
                            "Type the corrected text to teach Idiolect...",
                            ja: "正しい表現に直して学習させる...",
                            zh: "输入正确的文本以教给 Idiolect..."
                        ),
                        text: $quickEditText
                    ) {
                        commitQuickEdit(item: item)
                    }
                    IdiolectPrimaryButton(title: coordinator.t("반영", "Save", ja: "反映", zh: "保存")) {
                        commitQuickEdit(item: item)
                    }
                }
                .padding(.top, 2)
            }

            if feedbackItemId == item.id, let editFeedback {
                Text(editFeedback)
                    .font(.system(size: 11))
                    .foregroundStyle(IdiolectTheme.statusEmerald)
            }
        }
        .obsidianCard(cornerRadius: 11, padding: 14)
    }

    private func compactStat(_ label: String, _ value: String) -> some View {
        HStack(spacing: 4) {
            Text(label)
                .font(.system(size: 11))
                .foregroundStyle(IdiolectTheme.textMuted)
            Text(value)
                .font(.system(size: 11.5, weight: .semibold, design: .monospaced))
                .foregroundStyle(IdiolectTheme.textPrimary)
        }
    }

    private func petDog() {
        petCount += 1
        petBounce = true
        isPettingHappy = true

        let reactions = [
            coordinator.t(
                "기분 좋아요! 오늘도 편하게 말해 주세요.",
                "Feeling great! Speak naturally whenever you're ready.",
                ja: "いい気分です！今日も気軽に話しかけてください。",
                zh: "心情超好！今天也请自然地说吧。"
            ),
            coordinator.t(
                "어휘 \(coordinator.recognitionVocab.count)개, 치환 규칙 \(coordinator.snapshot.lexicon.count)개 잘 챙기고 있어요.",
                "Keeping track of \(coordinator.recognitionVocab.count) vocab terms and \(coordinator.snapshot.lexicon.count) rules.",
                ja: "単語 \(coordinator.recognitionVocab.count)件と置換ルール \(coordinator.snapshot.lexicon.count)件をしっかり覚えています。",
                zh: "已牢记 \(coordinator.recognitionVocab.count) 个词汇和 \(coordinator.snapshot.lexicon.count) 条替换规则。"
            ),
            coordinator.t(
                "틀린 글자는 아래 기록에서 바로 고쳐주시면 조용히 배워둘게요.",
                "Fix any typo in the history below and I'll learn it quietly.",
                ja: "誤字は下の履歴から直してもらえれば静かに学習しておきます。",
                zh: "在下方记录里直接修改错别字，我会悄悄记住的。"
            ),
            coordinator.t(
                "말이 빠르거나 주변이 시끄러워도 끝까지 잘 들어볼게요!",
                "Even if you speak fast or it's noisy, I've got your back!",
                ja: "早口でも周りがうるさくても、最後までしっかり聞き取ります！",
                zh: "就算语速快或环境嘈杂，我也会认真听清楚！"
            ),
            coordinator.t(
                "쓰다듬기 \(petCount)회! 이제 진짜 내 말귀를 알아듣는 중이에요.",
                "Petted \(petCount) times! Getting better at your voice every day.",
                ja: "なでなで \(petCount)回！だんだんあなたの声に慣れてきました。",
                zh: "摸头 \(petCount) 次！越来越懂你的表达习惯啦。"
            )
        ]
        petMessage = reactions[(petCount - 1) % reactions.count]

        DispatchQueue.main.asyncAfter(deadline: .now() + 0.16) {
            petBounce = false
        }

        petResetTask?.cancel()
        petResetTask = Task {
            try? await Task.sleep(for: .seconds(3.2))
            guard !Task.isCancelled else { return }
            await MainActor.run {
                isPettingHappy = false
                petMessage = nil
            }
        }
    }

    private func copyText(_ item: LastDictationSummary) {
        NSPasteboard.general.clearContents()
        NSPasteboard.general.setString(item.finalText, forType: .string)
        copiedItemId = item.id
        DispatchQueue.main.asyncAfter(deadline: .now() + 1.4) {
            if copiedItemId == item.id {
                copiedItemId = nil
            }
        }
    }

    private func commitQuickEdit(item: LastDictationSummary) {
        let trimmed = quickEditText.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty, trimmed != item.finalText else { return }
        if let ev = coordinator.submitCorrection(injectedText: item.finalText, editedText: trimmed, category: item.appCategory) {
            feedbackItemId = item.id
            editFeedback = ev.reason
            editingItemId = nil
        }
    }
}
