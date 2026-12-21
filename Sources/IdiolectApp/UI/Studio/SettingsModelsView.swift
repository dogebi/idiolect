import AppKit
import SwiftUI

struct SettingsModelsView: View {
    @Bindable var coordinator: DictationCoordinator
    var onNavigate: (StudioTab) -> Void = { _ in }
    @State private var showWipeConfirm: Bool = false
    @State private var isWipingMLX: Bool = false

    @State private var showExternalAPI = false

    private var isExternalAPIActive: Bool {
        coordinator.speechEngineKind == .openAICompatible || coordinator.refinementEngineKind == .openAICompatible
    }

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 20) {
                IdiolectSectionHeader(
                    coordinator.t("음성 · 엔진", "Speech & Engine", ja: "音声・エンジン", zh: "语音与引擎"),
                    subtitle: coordinator.t(
                        "주 받아쓰기 언어와 로컬 음성 인식 엔진, 후처리 및 외부 API 연결을 설정합니다.",
                        "Configure your dictation language, local speech engine, post-processing, and optional external APIs.",
                        ja: "音声入力の言語、ローカル音声エンジン、後処理、外部 API 接続を設定します。",
                        zh: "配置主要语音输入语言、本地语音识别引擎、后处理以及可选的外部 API。"
                    )
                )

                // Card 1: Primary Dictation Language
                VStack(alignment: .leading, spacing: 10) {
                    HStack(alignment: .center, spacing: 14) {
                        Text(coordinator.t("주 받아쓰기 언어", "Primary Dictation Language", ja: "音声入力の言語", zh: "主要语音输入语言"))
                            .font(.system(size: 13.5, weight: .semibold))
                            .foregroundStyle(IdiolectTheme.textPrimary)
                        Spacer()
                        Picker("", selection: $coordinator.dictationLanguage) {
                            ForEach(DictationLanguage.allCases) { lang in
                                Text(lang.title).tag(lang)
                            }
                        }
                        .labelsHidden()
                        .frame(width: 220)
                    }
                }
                .obsidianCard(padding: 18)

                // Card 2: 2-Mode Speech Engine Selector
                VStack(alignment: .leading, spacing: 10) {
                    Text(coordinator.t("음성 엔진 모드", "Speech Engine Mode", ja: "音声エンジンモード", zh: "语音引擎模式"))
                        .font(.system(size: 13.5, weight: .semibold))
                        .foregroundStyle(IdiolectTheme.textPrimary)

                    modeCard(
                        selected: coordinator.speechEngineKind == .appleOnDevice,
                        name: coordinator.t("기본 · Apple 온디바이스", "Standard · Apple On-Device", ja: "標準 · Apple オンデバイス", zh: "标准 · Apple 端侧"),
                        runtimeBadge: coordinator.t("macOS 내장 ANE · 0 MB · 실시간 자막", "macOS ANE · 0 MB · Live Captions", ja: "macOS 内蔵 ANE · 0 MB · リアルタイム字幕", zh: "macOS 内置 ANE · 0 MB · 实时字幕"),
                        summary: coordinator.t(
                            "메모리 상주 없이 즉시 동작하며 실시간 노치 자막과 Rust 내장 후처리(<1ms)를 결합합니다.",
                            "Zero resident RAM with live Notch captions and sub-millisecond Rust post-processing.",
                            ja: "常駐メモリ不要で即座に動作し、リアルタイム字幕と超高速 Rust 後処理(<1ms)を組み合わせます。",
                            zh: "零常驻内存，即开即用，结合实时灵动岛字幕与毫秒级 Rust 后处理(<1ms)。"
                        ),
                        onSelect: { coordinator.speechEngineKind = .appleOnDevice },
                        trailing: {
                            if coordinator.speechEngineKind == .appleOnDevice {
                                IdiolectBadge(text: coordinator.t("사용 중", "Active", ja: "使用中", zh: "使用中"), tone: .active)
                            }
                        }
                    )

                    let st = coordinator.mlxRuntimeStatus
                    modeCard(
                        selected: coordinator.speechEngineKind == .idiolectMLX,
                        name: coordinator.t("고급 · Idiolect-ASR 0.6B Global (전용 MLX)", "Pro · Idiolect-ASR 0.6B Global (MLX)", ja: "プロ · Idiolect-ASR 0.6B Global (MLX)", zh: "专业 · Idiolect-ASR 0.6B Global (MLX)"),
                        runtimeBadge: "8-bit MLX · \(st.modelSizeLabel) · KO/EN/JA/ZH",
                        summary: coordinator.t(
                            "추임새 제거·중간 수정·문장부호·4개 언어 혼용을 단일 모델 1-pass로 처리하는 전용 파인튜닝 엔진입니다.",
                            "Custom 1-pass Speech-LLM for filler removal, self-repair, punctuation, and KO/EN/JA/ZH code-switching.",
                            ja: "フィラー除去・言い直し修正・句読点・4言語混在を単一モデル1パスで処理する専用エンジンです。",
                            zh: "专属微调单通 Speech-LLM，一站式完成口癖清理、中途改口、标点与中英日韩混说识别。"
                        ),
                        onSelect: {
                            if st.runtimeInstalled && st.modelInstalled {
                                coordinator.speechEngineKind = .idiolectMLX
                            }
                        },
                        trailing: {
                            if coordinator.speechEngineKind == .idiolectMLX {
                                IdiolectBadge(
                                    text: coordinator.isWarmingUpMLX
                                        ? coordinator.t("로딩 중...", "Loading...", ja: "読み込み中...", zh: "加载中...")
                                        : (st.modelLoaded
                                            ? coordinator.t("상주 중", "Warm", ja: "常駐中", zh: "已常驻")
                                            : coordinator.t("사용 중", "Active", ja: "使用中", zh: "使用中")),
                                    tone: .active
                                )
                            } else if st.runtimeInstalled && st.modelInstalled {
                                IdiolectBadge(text: coordinator.t("준비됨", "Ready", ja: "準備完了", zh: "就绪"), tone: .active)
                            } else {
                                IdiolectBadge(text: coordinator.t("모델 필요", "Model Needed", ja: "モデル未導入", zh: "需下载模型"), tone: .warning)
                            }
                        }
                    )
                }

                // Card 3: Dedicated MLX Runtime & Decoding Options
                VStack(alignment: .leading, spacing: 14) {
                    HStack {
                        VStack(alignment: .leading, spacing: 2) {
                            Text(coordinator.t("Idiolect-ASR 전용 MLX 런타임", "Idiolect-ASR MLX Runtime", ja: "Idiolect-ASR 専用 MLX ランタイム", zh: "Idiolect-ASR 专属 MLX 运行时"))
                                .font(.system(size: 13.5, weight: .semibold))
                                .foregroundStyle(IdiolectTheme.textPrimary)
                            Text(coordinator.t("모델", "Model", ja: "モデル", zh: "模型") + ": \(coordinator.mlxRuntimeStatus.modelName) (\(coordinator.mlxRuntimeStatus.modelSizeLabel))")
                                .font(.system(size: 11.5))
                                .foregroundStyle(IdiolectTheme.textMuted)
                        }
                        Spacer()
                        runtimeStatusBadge
                    }

                    if coordinator.isInstallingMLX {
                        VStack(alignment: .leading, spacing: 6) {
                            HStack {
                                Text(coordinator.mlxInstallStatusText)
                                    .font(.system(size: 11.5, weight: .medium))
                                    .foregroundStyle(IdiolectTheme.textPrimary)
                                    .lineLimit(1)
                                Spacer()
                                Text("\(Int(round(coordinator.mlxInstallProgress * 100)))%")
                                    .font(.system(size: 11, weight: .semibold, design: .monospaced))
                                    .foregroundStyle(IdiolectTheme.textMuted)
                            }
                            ProgressView(value: coordinator.mlxInstallProgress, total: 1.0)
                                .tint(IdiolectTheme.textPrimary)
                        }
                    }

                    if let err = coordinator.mlxLastError, !err.isEmpty {
                        Text(err)
                            .font(.system(size: 11.5))
                            .foregroundStyle(IdiolectTheme.statusCoral)
                            .fixedSize(horizontal: false, vertical: true)
                    } else if let okMsg = coordinator.mlxCheckSummary, !okMsg.isEmpty {
                        Text(okMsg)
                            .font(.system(size: 11.5))
                            .foregroundStyle(IdiolectTheme.statusEmerald)
                            .fixedSize(horizontal: false, vertical: true)
                    } else if let diag = coordinator.mlxRuntimeStatus.diagnosticDetail, !diag.isEmpty {
                        Text(diag)
                            .font(.system(size: 11.5))
                            .foregroundStyle(IdiolectTheme.statusCoral)
                            .fixedSize(horizontal: false, vertical: true)
                    }

                    Divider().overlay(IdiolectTheme.borderHairline)

                    HStack(alignment: .center, spacing: 14) {
                        VStack(alignment: .leading, spacing: 2) {
                            Text(coordinator.t("개인 단어장 실시간 바이어싱 (vocab=)", "Live Vocabulary Biasing (vocab=)", ja: "個人単語帳リアルタイムバイアス (vocab=)", zh: "个人词库实时偏置 (vocab=)"))
                                .font(.system(size: 12.5, weight: .medium))
                                .foregroundStyle(IdiolectTheme.textPrimary)
                            Text(coordinator.t(
                                "개인화 단어장에 등록된 용어를 추론 컨텍스트에 자동 주입해 다국어 표기 정확도를 높입니다.",
                                "Injects your personal dictionary terms directly into ASR decoding for accurate spelling and script choice.",
                                ja: "個人単語帳に登録した用語を推論コンテキストへ自動注入し、表記精度を高めます。",
                                zh: "将个人词库中的术语自动注入推理上下文，大幅提升专有名词与混说拼写准确率。"
                            ))
                                .font(.system(size: 11.5))
                                .foregroundStyle(IdiolectTheme.textSecondary)
                                .fixedSize(horizontal: false, vertical: true)
                        }
                        Spacer(minLength: 12)
                        Toggle("", isOn: Binding(
                            get: { coordinator.idiolectMLXConfig.vocabBiasingEnabled },
                            set: { coordinator.idiolectMLXConfig.vocabBiasingEnabled = $0 }
                        ))
                        .toggleStyle(.switch)
                        .labelsHidden()
                        .controlSize(.small)
                    }

                    Divider().overlay(IdiolectTheme.borderHairline)

                    HStack(spacing: 8) {
                        if coordinator.isInstallingMLX {
                            IdiolectGhostButton(
                                title: coordinator.t("설치 취소", "Cancel Install", ja: "インストール中止", zh: "取消安装"),
                                systemImage: "xmark"
                            ) {
                                coordinator.cancelMLXInstall()
                            }
                        } else if !(coordinator.mlxRuntimeStatus.runtimeInstalled && coordinator.mlxRuntimeStatus.modelInstalled) {
                            IdiolectPrimaryButton(
                                title: coordinator.t("전용 모델 설치 (~960 MB)", "Install Model (~960 MB)", ja: "専用モデル導入 (~960 MB)", zh: "安装专属模型 (~960 MB)"),
                                systemImage: "arrow.down.circle.fill"
                            ) {
                                coordinator.installMLXRuntimeAndModel()
                            }
                        } else if coordinator.mlxRuntimeStatus.modelLoaded {
                            IdiolectGhostButton(title: coordinator.t("절전(메모리 해제)", "Sleep (Free RAM)", ja: "スリープ (メモリ解放)", zh: "休眠(释放内存)"), systemImage: "moon") {
                                Task { await coordinator.sleepMLXRuntime() }
                            }
                        } else {
                            IdiolectPrimaryButton(
                                title: coordinator.isWarmingUpMLX
                                    ? coordinator.t("적재 중...", "Loading...", ja: "読み込み中...", zh: "加载中...")
                                    : coordinator.t("런타임 워밍업", "Warm Up Runtime", ja: "ウォームアップ", zh: "预热运行时"),
                                systemImage: "bolt.fill",
                                isDisabled: coordinator.isWarmingUpMLX
                            ) {
                                Task { await coordinator.warmupMLXRuntime() }
                            }
                        }

                        IdiolectGhostButton(title: coordinator.t("상태 새로고침", "Refresh", ja: "状態更新", zh: "刷新状态"), systemImage: "arrow.clockwise") {
                            coordinator.mlxLastError = nil
                            coordinator.mlxCheckSummary = nil
                            Task { await coordinator.refreshMLXStatus(verifyPython: true) }
                        }

                        IdiolectGhostButton(title: coordinator.t("모델 폴더 열기", "Models Folder", ja: "モデルフォルダ", zh: "打开模型目录"), systemImage: "folder") {
                            coordinator.openModelsFolder()
                        }

                        Spacer()

                        if coordinator.mlxRuntimeStatus.lastLatencyMs > 0 {
                            Text(coordinator.t("최근 추론", "Last", ja: "直近推論", zh: "最近推理") + " \(Int(coordinator.mlxRuntimeStatus.lastLatencyMs))ms")
                                .font(.system(size: 11.5, design: .monospaced))
                                .foregroundStyle(IdiolectTheme.textMuted)
                        }
                    }

                    Divider().overlay(IdiolectTheme.borderHairline)

                    // Runtime health check (what's installed / what's missing) + one-click repair / clean wipe
                    let st = coordinator.mlxRuntimeStatus
                    let isBusy = coordinator.isInstallingMLX || coordinator.isCheckingMLX || coordinator.isWarmingUpMLX || isWipingMLX
                    VStack(alignment: .leading, spacing: 6) {
                        HStack(spacing: 8) {
                            Text(coordinator.t("런타임 점검", "Runtime Check", ja: "ランタイム点検", zh: "运行时检查"))
                                .font(.system(size: 12.5, weight: .semibold))
                                .foregroundStyle(IdiolectTheme.textPrimary)
                            Spacer()
                            if st.runtimeInstalled || st.modelInstalled {
                                IdiolectGhostButton(
                                    title: isWipingMLX
                                        ? coordinator.t("삭제 중...", "Removing...")
                                        : coordinator.t("런타임·모델 삭제", "Remove Runtime & Models"),
                                    systemImage: "trash"
                                ) {
                                    showWipeConfirm = true
                                }
                                .disabled(isBusy)
                            }
                            IdiolectSecondaryButton(
                                title: coordinator.isCheckingMLX
                                    ? coordinator.t("점검 중...", "Checking...", ja: "点検中...", zh: "检查中...")
                                    : (coordinator.isInstallingMLX
                                        ? coordinator.t("복구 중...", "Repairing...", ja: "修復中...", zh: "修复中...")
                                        : coordinator.t("점검 및 복구", "Check & Repair", ja: "点検と修復", zh: "检查并修复")),
                                isDisabled: isBusy
                            ) {
                                Task {
                                    await coordinator.checkAndRepairMLXRuntime()
                                }
                            }
                        }
                        runtimeCheckRow(
                            coordinator.t("Python 런타임 (mlx-audio)", "Python runtime (mlx-audio)", ja: "Python ランタイム", zh: "Python 运行时"),
                            ok: st.pythonFound && st.pythonPackagesOk,
                            failLabel: st.pythonFound && !st.pythonPackagesOk
                                ? coordinator.t("패키지 누락", "Packages Missing", ja: "パッケージ不足", zh: "缺少依赖")
                                : nil
                        )
                        runtimeCheckRow(coordinator.t("추론 데몬 스크립트", "Inference daemon script", ja: "推論デーモン", zh: "推理守护进程脚本"), ok: st.scriptFound)
                        runtimeCheckRow(coordinator.t("Idiolect-ASR 모델 파일", "Idiolect-ASR model files", ja: "モデルファイル", zh: "模型文件"), ok: st.modelInstalled)
                        runtimeCheckRow(
                            coordinator.t("데몬 · 모델 적재", "Daemon & model loaded", ja: "デーモン・モデル読込", zh: "守护进程与模型加载"),
                            ok: st.modelLoaded,
                            optional: true,
                            okLabel: coordinator.t("적재됨", "Loaded", ja: "読込済", zh: "已加载"),
                            failLabel: st.daemonRunning
                                ? coordinator.t("대기", "Idle", ja: "待機", zh: "待机")
                                : coordinator.t("미실행", "Stopped", ja: "停止中", zh: "未运行")
                        )
                    }

                    Divider().overlay(IdiolectTheme.borderHairline)

                    // Subtle signpost pointing to the dedicated Voice Learning tab
                    HStack(spacing: 8) {
                        Image(systemName: "wand.and.stars")
                            .font(.system(size: 11.5))
                            .foregroundStyle(IdiolectTheme.statusEmerald)
                        Text(coordinator.t(
                            "발음·말투 적응(Personal LoRA)과 발음 맵은 '목소리 학습' 메뉴에서 관리합니다.",
                            "Manage Personal LoRA adaptation and Acoustic Memory in Voice Learning.",
                            ja: "発音・話し方適応 (Personal LoRA) は「声の学習」メニューで管理します。",
                            zh: "个人发音适应 (Personal LoRA) 与发音图谱已移至「语音适应」菜单。"
                        ))
                        .font(.system(size: 11.5))
                        .foregroundStyle(IdiolectTheme.textSecondary)
                        Spacer()
                        IdiolectGhostButton(title: coordinator.t("목소리 학습으로 이동", "Open Voice Learning", ja: "声の学習へ", zh: "前往语音适应"), systemImage: "arrow.right") {
                            onNavigate(.voiceAdaptation)
                        }
                    }
                }
                .obsidianCard(padding: 18)

                // Card 4: Deterministic Rust 1st-Layer Polish
                HStack(alignment: .center, spacing: 14) {
                    VStack(alignment: .leading, spacing: 3) {
                        HStack(spacing: 8) {
                            Text(coordinator.t("1층 후처리 (Rust 내장 · <1ms)", "1st-Layer Post-Processing (Rust · <1ms)", ja: "1層後処理 (Rust内蔵 · <1ms)", zh: "一层后处理 (内置 Rust · <1ms)"))
                                .font(.system(size: 13.5, weight: .semibold))
                                .foregroundStyle(IdiolectTheme.textPrimary)
                            IdiolectBadge(
                                text: coordinator.refinementEngineKind == .off
                                    ? "Off"
                                    : (coordinator.refinementEngineKind == .openAICompatible ? "External API" : coordinator.t("활성 (<1ms)", "Active (<1ms)", ja: "有効 (<1ms)", zh: "已启用 (<1ms)")),
                                tone: coordinator.refinementEngineKind == .off ? .muted : .active
                            )
                        }
                        Text(coordinator.t(
                            "단어장 퍼지/연음 치환, 한영 조사 자동 보정, 문장부호 정리를 로컬에서 즉시 적용합니다.",
                            "Instantly applies fuzzy dictionary replacements, particle fixes, and punctuation cleanup locally.",
                            ja: "単語帳のあいまい置換、助詞補正、句読点整理をローカルで即座に適用します。",
                            zh: "在本地毫秒级应用词库模糊替换、中英混排校正与标点整理。"
                        ))
                            .font(.system(size: 11.5))
                            .foregroundStyle(IdiolectTheme.textSecondary)
                            .fixedSize(horizontal: false, vertical: true)
                    }
                    Spacer(minLength: 12)
                    Toggle("", isOn: Binding(
                        get: { coordinator.refinementEngineKind != .off },
                        set: { enabled in
                            coordinator.refinementEngineKind = enabled ? .corePolish : .off
                        }
                    ))
                    .toggleStyle(.switch)
                    .labelsHidden()
                    .controlSize(.small)
                }
                .frame(maxWidth: .infinity, alignment: .leading)
                .obsidianCard(padding: 18)

                // Card 5: External OpenAI-Compatible APIs (Collapsible Advanced Section)
                VStack(alignment: .leading, spacing: 12) {
                    Button {
                        withAnimation(.easeInOut(duration: 0.18)) {
                            showExternalAPI.toggle()
                        }
                    } label: {
                        HStack(spacing: 8) {
                            Image(systemName: showExternalAPI ? "chevron.down" : "chevron.right")
                                .font(.system(size: 10.5, weight: .semibold))
                                .foregroundStyle(IdiolectTheme.textMuted)
                                .frame(width: 12)
                            VStack(alignment: .leading, spacing: 2) {
                                HStack(spacing: 8) {
                                    Text(coordinator.t("고급 · 외부 OpenAI 호환 API", "Advanced · External OpenAI-Compatible API", ja: "詳細 · 外部 OpenAI 互換 API", zh: "高级 · 外部 OpenAI 兼容 API"))
                                        .font(.system(size: 13, weight: .semibold))
                                        .foregroundStyle(IdiolectTheme.textPrimary)
                                    if isExternalAPIActive {
                                        IdiolectBadge(text: coordinator.t("연결됨", "Active", ja: "使用中", zh: "已启用"), tone: .active)
                                    }
                                }
                                Text(coordinator.t(
                                    "사내/원격 음성 인식 또는 Chat Completions 호환 서버를 직접 연결할 때 사용합니다.",
                                    "Optional remote STT or Chat Completions endpoint for custom server setups.",
                                    ja: "社内・リモートの音声認識や Chat Completions 互換サーバーに接続する場合に使用します。",
                                    zh: "用于连接自建或远程语音识别与 Chat Completions 兼容服务端。"
                                ))
                                .font(.system(size: 11))
                                .foregroundStyle(IdiolectTheme.textMuted)
                            }
                            Spacer()
                        }
                        .contentShape(Rectangle())
                    }
                    .buttonStyle(.plain)

                    if showExternalAPI {
                        Divider().overlay(IdiolectTheme.borderHairline)

                        VStack(alignment: .leading, spacing: 8) {
                            HStack {
                                Text("외부 STT (Audio Transcriptions)")
                                    .font(.system(size: 12.5, weight: .semibold))
                                    .foregroundStyle(IdiolectTheme.textPrimary)
                                Spacer()
                                IdiolectSecondaryButton(
                                    title: coordinator.speechEngineKind == .openAICompatible ? "사용 중" : "활성화"
                                ) {
                                    coordinator.speechEngineKind = .openAICompatible
                                }
                            }
                            IdiolectTextField(placeholder: "STT Endpoint URL", text: $coordinator.openAISTTConfig.baseURL)
                            HStack(spacing: 8) {
                                IdiolectTextField(placeholder: "Model", text: $coordinator.openAISTTConfig.model)
                                IdiolectTextField(placeholder: "API Key", text: $coordinator.openAISTTConfig.apiKey)
                            }
                        }

                        Divider().overlay(IdiolectTheme.borderHairline)

                        VStack(alignment: .leading, spacing: 8) {
                            HStack {
                                Text("외부 문장 정제 (Chat Completions)")
                                    .font(.system(size: 12.5, weight: .semibold))
                                    .foregroundStyle(IdiolectTheme.textPrimary)
                                Spacer()
                                IdiolectSecondaryButton(
                                    title: coordinator.refinementEngineKind == .openAICompatible ? "사용 중" : "활성화"
                                ) {
                                    coordinator.refinementEngineKind = .openAICompatible
                                }
                            }
                            IdiolectTextField(placeholder: "Chat Completions URL", text: $coordinator.openAIRefineConfig.baseURL)
                            HStack(spacing: 8) {
                                IdiolectTextField(placeholder: "Model", text: $coordinator.openAIRefineConfig.model)
                                IdiolectTextField(placeholder: "API Key", text: $coordinator.openAIRefineConfig.apiKey)
                            }
                        }
                    }
                }
                .obsidianCard(padding: 18)
            }
            .padding(28)
            .frame(maxWidth: 820, alignment: .leading)
            .frame(maxWidth: .infinity, alignment: .center)
        }
        .background(IdiolectTheme.canvasBg)
        .onAppear {
            if isExternalAPIActive {
                showExternalAPI = true
            }
        }
        .task {
            await coordinator.refreshMLXStatus(verifyPython: true)
        }
        .alert(
            coordinator.t("런타임과 모델을 모두 삭제할까요?", "Remove Runtime & Models?"),
            isPresented: $showWipeConfirm
        ) {
            Button(coordinator.t("취소", "Cancel"), role: .cancel) {}
            Button(coordinator.t("삭제", "Remove"), role: .destructive) {
                isWipingMLX = true
                Task {
                    _ = await coordinator.wipeMLXRuntimeAndModels(includePersonalData: false)
                    isWipingMLX = false
                }
            }
        } message: {
            Text(coordinator.t(
                "Python 가상환경(runtime)과 다운로드된 모델 파일(Models)을 깔끔하게 지우고 Apple 기본 엔진으로 전환합니다. 단어장과 목소리 학습 데이터는 보존됩니다.",
                "Removes the isolated Python runtime and downloaded model files and switches back to Apple Speech. Your vocabulary and voice adaptation data are kept."
            ))
        }
    }

    private func runtimeCheckRow(
        _ title: String,
        ok: Bool,
        optional: Bool = false,
        okLabel: String? = nil,
        failLabel: String? = nil
    ) -> some View {
        HStack(spacing: 8) {
            Image(systemName: ok ? "checkmark.circle.fill" : (optional ? "minus.circle" : "xmark.circle.fill"))
                .font(.system(size: 12))
                .foregroundStyle(ok ? IdiolectTheme.statusEmerald : (optional ? IdiolectTheme.textMuted : IdiolectTheme.statusCoral))
            Text(title)
                .font(.system(size: 11.5))
                .foregroundStyle(IdiolectTheme.textSecondary)
            Spacer()
            Text(
                ok
                    ? (okLabel ?? coordinator.t("정상", "OK", ja: "正常", zh: "正常"))
                    : (failLabel ?? (optional ? coordinator.t("대기", "Idle", ja: "待機", zh: "待机") : coordinator.t("없음", "Missing", ja: "なし", zh: "缺失")))
            )
                .font(.system(size: 11, weight: .medium, design: .monospaced))
                .foregroundStyle(ok ? IdiolectTheme.textMuted : (optional ? IdiolectTheme.textMuted : IdiolectTheme.statusCoral))
        }
    }

    @ViewBuilder
    private var runtimeStatusBadge: some View {
        let st = coordinator.mlxRuntimeStatus
        if coordinator.isWarmingUpMLX {
            IdiolectBadge(text: coordinator.t("모델 적재 중", "Loading", ja: "読み込み中", zh: "加载中"), tone: .active)
        } else if !(st.runtimeInstalled && st.modelInstalled) {
            IdiolectBadge(text: coordinator.t("모델 미설치", "Not Installed", ja: "未導入", zh: "未安装模型"), tone: .warning)
        } else if st.modelLoaded {
            IdiolectBadge(text: coordinator.t("상주 준비됨", "Warm & Ready", ja: "常駐中", zh: "已常驻就绪"), tone: .active)
        } else if st.daemonRunning {
            IdiolectBadge(text: coordinator.t("절전 대기", "Idle Sleep", ja: "スリープ待機", zh: "休眠待命"), tone: .muted)
        } else {
            IdiolectBadge(text: coordinator.t("설치됨 (미실행)", "Installed", ja: "導入済み", zh: "已安装"), tone: .muted)
        }
    }

    private func modeCard<Trailing: View>(
        selected: Bool,
        name: String,
        runtimeBadge: String,
        summary: String,
        onSelect: @escaping () -> Void,
        @ViewBuilder trailing: () -> Trailing
    ) -> some View {
        HStack(spacing: 12) {
            Image(systemName: selected ? "largecircle.fill.circle" : "circle")
                .font(.system(size: 14))
                .foregroundStyle(selected ? IdiolectTheme.statusEmerald : IdiolectTheme.textMuted)

            VStack(alignment: .leading, spacing: 3) {
                HStack(spacing: 8) {
                    Text(name)
                        .font(.system(size: 13, weight: .semibold))
                        .foregroundStyle(IdiolectTheme.textPrimary)
                    Text(runtimeBadge)
                        .font(.system(size: 10.5, weight: .medium, design: .monospaced))
                        .foregroundStyle(IdiolectTheme.textMuted)
                        .padding(.horizontal, 6)
                        .padding(.vertical, 2)
                        .background(IdiolectTheme.surfaceElevated, in: Capsule())
                }
                Text(summary)
                    .font(.system(size: 11.5))
                    .foregroundStyle(IdiolectTheme.textSecondary)
                    .fixedSize(horizontal: false, vertical: true)
            }

            Spacer(minLength: 10)
            trailing()
        }
        .padding(.horizontal, 14)
        .padding(.vertical, 12)
        .background(
            selected ? IdiolectTheme.surfaceElevated : IdiolectTheme.surfaceCard,
            in: RoundedRectangle(cornerRadius: IdiolectTheme.cornerRadiusCard, style: .continuous)
        )
        .overlay(
            RoundedRectangle(cornerRadius: IdiolectTheme.cornerRadiusCard, style: .continuous)
                .stroke(selected ? IdiolectTheme.borderFocus : IdiolectTheme.borderHairline, lineWidth: 1)
        )
        .contentShape(Rectangle())
        .onTapGesture(perform: onSelect)
    }
}
