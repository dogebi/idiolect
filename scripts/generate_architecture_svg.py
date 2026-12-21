#!/usr/bin/env python3
"""Generate publication-grade, Transformer-paper (Attention Is All You Need Fig. 1)
style SVG architecture diagrams for Idiolect (EN & KO)."""

from pathlib import Path
from xml.sax.saxutils import escape

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "assets" / "readme"


def build_svg(lang: str = "en") -> str:
    ko = lang == "ko"

    if ko:
        t = {
            "fig_tag": "FIGURE 1 · IDIOLECT ARCHITECTURE",
            "title": "Idiolect: 1-Pass 온디바이스 음성 인식 · Audio RAG V5 · 18층 LayerNorm 공동 적응",
            "subtitle": "28층 LLM 디코더 100% 동결 · Audio-Tower 18층 LayerNorm만 적응 (132 KB) · 순수 NumPy Audio RAG V5 (<1ms)",
            "legend_frozen": "동결 가중치 (Frozen)",
            "legend_train": "학습 가능 (Trainable · 66K)",
            "legend_rag": "Audio RAG V5 (<1ms, NumPy)",
            "legend_fb": "무음 피드백 · 공동 적응",
            # Column headers
            "col_enc": "1. 음향 인코더 & 발음 적응",
            "col_rag": "2. Audio RAG V5 (packages/idiolect · <1ms)",
            "col_dec": "3. 1-Pass LLM 디코더 (100% 동결)",
            # Left column (Encoder)
            "pcm_in": "16kHz PCM 마이크 입력",
            "pcm_sub": "CoreAudio HAL · A2DP 보호 · RAM 전용",
            "dsp": "Rust DSP 전처리",
            "dsp_sub": "AEC · 자동 소음 억제 · 호흡 압축 (<0.3ms)",
            "conv": "Mel 스펙트로그램 + 2D Conv",
            "conv_sub": "서브샘플링 → 전단 특징 h₀",
            "h0_cache": "로컬 특징 캐시 (0600)",
            "h0_sub": "h₀, af₀만 보관 (원본 PCM 저장 안 함)",
            "enc_stack": "18×",
            "enc_stack_sub": "Audio-Tower",
            "enc_attn": "Multi-Head Self-Attention",
            "enc_ln1": "Add & LayerNorm ★",
            "enc_ffn": "Feed-Forward Network",
            "enc_ln2": "Add & LayerNorm ★",
            "proj": "Audio Projector (proj₁, proj₂)",
            "proj_sub": "1024차원 음향 토큰 투영",
            "af_label": "af ∈ ℝ^(T × 1024)",
            "loss_title": "18층 Audio-Tower LN-Only 발음 적응",
            "loss_eq": "L = L_CE + λ · ‖af − af₀‖₂²  (λ=2.0)",
            "loss_meta": "66,304 params (132 KB) · ~8초 · 타 화자 회귀 0%",
            # Middle column (Audio RAG V5+)
            "rag_tt": "Two-Tower v0.3",
            "rag_tt_sub": "4/6/9 · Z-Score · Pull/Push",
            "rag_ac": "Variable Acoustic RAG",
            "rag_ac_sub": "음절 슬라이싱 · K=3 K-Means",
            "rag_lex": "개인 사전 + 초안",
            "rag_lex_sub": "앱 TF-IDF · 음소 매칭",
            "rag_nms": "Confirmed-Only Phonetic NMS",
            "rag_nms_sub": "발음 유사도 ≥ 0.70 충돌 시 확정 이력 우선 (Superbase → Supabase)",
            "rag_fm": "Online Wide + FM · 자동 rank_w",
            "rag_fm_sub": "(app × term, ctx × term, lang × term) 온라인 가중치 자동 학습",
            "vocab_out": "vocab ≤ 8 · audio_hits (Post-Rescue)",
            # Right column (Decoder & Output)
            "prompt_box": "1-Pass 프롬프트 조합",
            "prompt_sub": "mode=clean | style=casual | vocab=… | ctx=…",
            "dec_stack": "28×",
            "dec_stack_sub": "Frozen LLM",
            "dec_attn": "Causal Self-Attention",
            "dec_an1": "Add & RMSNorm",
            "dec_ffn": "SwiGLU Feed-Forward",
            "dec_an2": "Add & RMSNorm",
            "linear": "Linear & Softmax + Post-Rescue",
            "linear_sub": "8-bit MLX (~158ms) · 오디오·음소 이중 검증 구제",
            "inject": "원위치 커서 주입",
            "inject_sub": "OriginTargetAnchor · 중첩 AX / 클립보드 복원",
            "out_text": "최종 정제 문장 출력",
            # Bottom feedback loop
            "fb_title": "무음 사후 수정 감지 & 공동 적응 루프 (Joint Co-Adaptation)",
            "fb_watch": "Post-Edit Watcher",
            "fb_watch_sub": "20초 · 25s PCM · 중첩 AX",
            "fb_anti": "Anti-Poisoning 분류기",
            "fb_anti_sub": "오타 교정 vs 의도 변경 분리",
            "fb_fast": "즉시 메모리 갱신 (<1ms)",
            "fb_fast_sub": "Pull/Push · 가변 RAG · FM/rank_w",
            "fb_coadapt": "백그라운드 공동 적응 (~8초)",
            "fb_coadapt_sub": "LN → af' → K=3 병합 · Self-Verify",
            "cap1": "그림 1. Idiolect 전체 아키텍처. 28층 LLM 디코더를 100% 동결해 다국어·한영 혼용 능력을 보존하면서,",
            "cap2": "Audio-Tower 18층 LayerNorm(132 KB)과 순수 NumPy Audio RAG V5(<1ms)가 사용자 수정 이력으로 함께 적응(Joint Co-Adaptation)합니다.",
        }
    else:
        t = {
            "fig_tag": "FIGURE 1 · IDIOLECT ARCHITECTURE",
            "title": "Idiolect: 1-Pass On-Device ASR · Audio RAG V5 · 18-Layer LN Joint Co-Adaptation",
            "subtitle": "28-Layer LLM Decoder 100% Frozen · 18-Layer Audio-Tower LayerNorm-Only (132 KB) · Pure-NumPy Audio RAG V5 (<1ms)",
            "legend_frozen": "Frozen Weights",
            "legend_train": "Trainable (66K · 132 KB)",
            "legend_rag": "Audio RAG V5 (<1ms, NumPy)",
            "legend_fb": "Silent Feedback & Co-Adaptation",
            # Column headers
            "col_enc": "1. Acoustic Encoder & Adaptation",
            "col_rag": "2. Audio RAG V5 (packages/idiolect · <1ms)",
            "col_dec": "3. 1-Pass LLM Decoder (100% Frozen)",
            # Left column (Encoder)
            "pcm_in": "16kHz PCM Audio Input",
            "pcm_sub": "CoreAudio HAL · A2DP Safe · RAM Only",
            "dsp": "Rust DSP Front-End",
            "dsp_sub": "AEC · Auto-Denoise · Cadence (<0.3ms)",
            "conv": "Mel Spectrogram + 2D Conv",
            "conv_sub": "Subsampling → front-end features h₀",
            "h0_cache": "Local Feature Cache (0600)",
            "h0_sub": "Stores h₀, af₀ only (zero raw PCM)",
            "enc_stack": "18×",
            "enc_stack_sub": "Audio-Tower",
            "enc_attn": "Multi-Head Self-Attention",
            "enc_ln1": "Add & LayerNorm ★",
            "enc_ffn": "Feed-Forward Network",
            "enc_ln2": "Add & LayerNorm ★",
            "proj": "Audio Projector (proj₁, proj₂)",
            "proj_sub": "1024-dim acoustic token projection",
            "af_label": "af ∈ ℝ^(T × 1024)",
            "loss_title": "18-Layer Audio-Tower LN-Only Adaptation",
            "loss_eq": "L = L_CE + λ · ‖af − af₀‖₂²  (λ=2.0)",
            "loss_meta": "66,304 params (132 KB) · ~8s · 0% speaker drift",
            # Middle column (Audio RAG V5+)
            "rag_tt": "Two-Tower v0.3",
            "rag_tt_sub": "4/6/9 · Z-Score · Pull/Push",
            "rag_ac": "Variable Acoustic RAG",
            "rag_ac_sub": "Syllable Slice · K=3 K-Means",
            "rag_lex": "Lexicon + Live Draft",
            "rag_lex_sub": "App TF-IDF · Phonemes",
            "rag_nms": "Confirmed-Only Phonetic NMS",
            "rag_nms_sub": "sim ≥ 0.70 suppresses unconfirmed distractors (Superbase → Supabase)",
            "rag_fm": "Online Wide + FM · Auto rank_w",
            "rag_fm_sub": "(app × term, ctx × term, lang × term) online-learned ranking",
            "vocab_out": "vocab ≤ 8 · audio_hits (Post-Rescue)",
            # Right column (Decoder & Output)
            "prompt_box": "1-Pass Prompt Assembly",
            "prompt_sub": "mode=clean | style=casual | vocab=… | ctx=…",
            "dec_stack": "28×",
            "dec_stack_sub": "Frozen LLM",
            "dec_attn": "Causal Self-Attention",
            "dec_an1": "Add & RMSNorm",
            "dec_ffn": "SwiGLU Feed-Forward",
            "dec_an2": "Add & RMSNorm",
            "linear": "Linear & Softmax + Post-Rescue",
            "linear_sub": "8-bit MLX (~158ms) · Audio-Phonetic Rescue",
            "inject": "Origin-Anchored Injection",
            "inject_sub": "OriginTargetAnchor · Nested AX / Clipboard",
            "out_text": "Clean Text at Cursor",
            # Bottom feedback loop
            "fb_title": "Silent Post-Edit Learning & Joint Co-Adaptation Loop",
            "fb_watch": "Post-Edit Watcher",
            "fb_watch_sub": "20s · 25s PCM · Nested AX",
            "fb_anti": "Anti-Poisoning Classifier",
            "fb_anti_sub": "Typos vs. Thought-Change Filter",
            "fb_fast": "Instant Memory Update (<1ms)",
            "fb_fast_sub": "Pull/Push · Var RAG · FM/rank_w",
            "fb_coadapt": "Background Co-Adaptation (~8s)",
            "fb_coadapt_sub": "Train LN → af' → K=3 Merge · Self-Verify",
            "cap1": "Figure 1: The Idiolect architecture. Keeping the 28-layer LLM Decoder 100% frozen preserves multilingual code-switching,",
            "cap2": "while 18-layer Audio-Tower LayerNorm-Only adaptation (132 KB) and Pure-NumPy Audio RAG V5 (<1ms) co-adapt silently from post-edits.",
        }

    sans = "-apple-system, BlinkMacSystemFont, 'SF Pro Text', 'Apple SD Gothic Neo', 'Helvetica Neue', Arial, sans-serif"
    serif = "'Georgia', 'Times New Roman', 'AppleMyungjo', serif"
    mono = "ui-monospace, SFMono-Regular, 'SF Mono', Menlo, Consolas, monospace"

    BG = "#FFFFFF"
    STACK_BG = "#F3F4F6"
    STACK_STROKE = "#9CA3AF"

    BLUE_FILL, BLUE_STROKE = "#DCEBFA", "#3B82F6"
    SKY_FILL, SKY_STROKE = "#E0F2FE", "#0284C7"
    AMBER_FILL, AMBER_STROKE = "#FDE68A", "#D97706"
    MINT_FILL, MINT_STROKE = "#DCFCE7", "#16A34A"
    LAV_FILL, LAV_STROKE = "#EDE9FE", "#7C3AED"
    PEACH_FILL, PEACH_STROKE = "#FFEDD5", "#EA580C"
    ROSE_FILL, ROSE_STROKE = "#FFE4E6", "#E11D48"
    SLATE_FILL, SLATE_STROKE = "#F1F5F9", "#64748B"

    def box(x, y, w, h, fill, stroke, title, sub="", title_size=12, sub_size=9.3, bold=True, rx=7, stroke_w=1.35, dashed=False, badge=""):
        dash = ' stroke-dasharray="4 3"' if dashed else ""
        weight = "700" if bold else "600"
        ty = y + h / 2 + (4 if not sub else -3.5)
        out = [
            f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{fill}" stroke="{stroke}" stroke-width="{stroke_w}"{dash}/>',
            f'<text x="{x + w/2}" y="{ty}" text-anchor="middle" font-family="{sans}" font-weight="{weight}" font-size="{title_size}" fill="#111827">{escape(title)}</text>',
        ]
        if sub:
            out.append(
                f'<text x="{x + w/2}" y="{y + h/2 + 12}" text-anchor="middle" font-family="{sans}" font-size="{sub_size}" fill="#4B5563">{escape(sub)}</text>'
            )
        if badge:
            bw = 26
            out.append(
                f'<rect x="{x + w - bw - 6}" y="{y - 8}" width="{bw}" height="16" rx="8" fill="{stroke}"/>'
            )
            out.append(
                f'<text x="{x + w - bw/2 - 6}" y="{y + 3}" text-anchor="middle" font-family="{mono}" font-weight="700" font-size="9" fill="#FFFFFF">{escape(badge)}</text>'
            )
        return "\n  ".join(out)

    def arrow(d, color="#1F2937", width=1.6, dashed=False, marker="arrowInk"):
        dash = ' stroke-dasharray="5 3.5"' if dashed else ""
        return f'<path d="{d}" fill="none" stroke="{color}" stroke-width="{width}" stroke-linecap="round" stroke-linejoin="round"{dash} marker-end="url(#{marker})"/>'

    # Canvas: 1220 x 924 (generous margins, clean 3-column academic proportions)
    svg = f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1220 924" width="1220" height="924">
  <defs>
    <marker id="arrowInk" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
      <path d="M 1 1.5 L 8.5 5 L 1 8.5 z" fill="#1F2937"/>
    </marker>
    <marker id="arrowAmber" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
      <path d="M 1 1.5 L 8.5 5 L 1 8.5 z" fill="#D97706"/>
    </marker>
    <marker id="arrowMint" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
      <path d="M 1 1.5 L 8.5 5 L 1 8.5 z" fill="#16A34A"/>
    </marker>
    <marker id="arrowOrange" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
      <path d="M 1 1.5 L 8.5 5 L 1 8.5 z" fill="#EA580C"/>
    </marker>
    <marker id="arrowPurple" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
      <path d="M 1 1.5 L 8.5 5 L 1 8.5 z" fill="#7C3AED"/>
    </marker>
    <filter id="softShadow" x="-3%" y="-3%" width="106%" height="108%">
      <feDropShadow dx="0" dy="2" stdDeviation="3" flood-color="#111827" flood-opacity="0.05"/>
    </filter>
  </defs>

  <!-- Crisp Academic Paper Background -->
  <rect x="0" y="0" width="1220" height="924" rx="14" fill="{BG}" stroke="#E5E7EB" stroke-width="1.5"/>

  <!-- Header -->
  <g transform="translate(40, 28)">
    <text x="0" y="10" font-family="{mono}" font-weight="700" font-size="10.5" letter-spacing="1.1" fill="#6B7280">{escape(t["fig_tag"])}</text>
    <text x="0" y="34" font-family="{sans}" font-weight="800" font-size="19.5" fill="#111827">{escape(t["title"])}</text>
    <text x="0" y="54" font-family="{sans}" font-size="11.5" fill="#4B5563">{escape(t["subtitle"])}</text>

    <!-- Legend pills -->
    <g transform="translate(0, 68)">
      <rect x="0" y="0" width="13" height="13" rx="3" fill="{BLUE_FILL}" stroke="{BLUE_STROKE}" stroke-width="1.2"/>
      <text x="19" y="10.5" font-family="{sans}" font-size="10.5" fill="#374151">{escape(t["legend_frozen"])}</text>

      <rect x="165" y="0" width="13" height="13" rx="3" fill="{AMBER_FILL}" stroke="{AMBER_STROKE}" stroke-width="1.4"/>
      <text x="184" y="10.5" font-family="{sans}" font-weight="700" font-size="10.5" fill="#92400E">{escape(t["legend_train"])}</text>

      <rect x="372" y="0" width="13" height="13" rx="3" fill="{MINT_FILL}" stroke="{MINT_STROKE}" stroke-width="1.2"/>
      <text x="391" y="10.5" font-family="{sans}" font-size="10.5" fill="#166534">{escape(t["legend_rag"])}</text>

      <rect x="598" y="0" width="13" height="13" rx="3" fill="{PEACH_FILL}" stroke="{PEACH_STROKE}" stroke-width="1.2"/>
      <text x="617" y="10.5" font-family="{sans}" font-size="10.5" fill="#9A3412">{escape(t["legend_fb"])}</text>
    </g>
  </g>
  <line x1="40" y1="118" x2="1180" y2="118" stroke="#E5E7EB" stroke-width="1"/>

  <!-- Column Headers (well above all boxes) -->
  <text x="234" y="142" text-anchor="middle" font-family="{mono}" font-weight="700" font-size="11" letter-spacing="0.3" fill="#374151">{escape(t["col_enc"])}</text>
  <text x="612" y="142" text-anchor="middle" font-family="{mono}" font-weight="700" font-size="11" letter-spacing="0.3" fill="#15803D">{escape(t["col_rag"])}</text>
  <text x="996" y="142" text-anchor="middle" font-family="{mono}" font-weight="700" font-size="11" letter-spacing="0.3" fill="#374151">{escape(t["col_dec"])}</text>

  <!-- ======================================================================= -->
  <!-- COLUMN 1 (LEFT): ACOUSTIC ENCODER (BOTTOM -> TOP, TRANSFORMER STYLE)    -->
  <!-- ======================================================================= -->

  <!-- Bottom Input: 16kHz PCM -->
  {box(102, 646, 264, 44, ROSE_FILL, ROSE_STROKE, t["pcm_in"], t["pcm_sub"], title_size=12, sub_size=9.3)}
  {arrow("M 234 646 L 234 623")}

  <!-- Rust DSP -->
  {box(102, 575, 264, 44, ROSE_FILL, ROSE_STROKE, t["dsp"], t["dsp_sub"], title_size=12, sub_size=9.3)}
  {arrow("M 234 575 L 234 552")}

  <!-- Mel + 2D Conv -->
  {box(102, 504, 264, 44, LAV_FILL, LAV_STROKE, t["conv"], t["conv_sub"], title_size=12, sub_size=9.3)}
  {arrow("M 234 504 L 234 467")}
  <text x="244" y="489" font-family="{mono}" font-weight="700" font-size="10.5" fill="#4B5563">h₀</text>

  <!-- 18x Audio-Tower Grey Stack Box -->
  <rect x="94" y="268" width="280" height="198" rx="14" fill="{STACK_BG}" stroke="{STACK_STROKE}" stroke-width="1.3" filter="url(#softShadow)"/>

  <!-- 18x label clearly separated from left feedback rail -->
  <text x="64" y="364" text-anchor="middle" font-family="{serif}" font-weight="700" font-size="18" fill="#111827">{escape(t["enc_stack"])}</text>
  <text x="64" y="379" text-anchor="middle" font-family="{mono}" font-size="8.2" fill="#6B7280">{escape(t["enc_stack_sub"])}</text>

  <!-- Inside 18x Stack (Bottom -> Top): Attn -> LN1 -> FFN -> LN2 -->
  <path d="M 234 456 L 114 456 L 114 391 L 130 391" fill="none" stroke="#6B7280" stroke-width="1.3" stroke-linejoin="round" marker-end="url(#arrowInk)"/>
  {box(136, 418, 212, 32, BLUE_FILL, BLUE_STROKE, t["enc_attn"], "", title_size=11.5, badge="❄")}
  {arrow("M 242 418 L 242 407")}
  {box(136, 377, 212, 28, AMBER_FILL, AMBER_STROKE, t["enc_ln1"], "", title_size=11.5, stroke_w=1.8)}

  {arrow("M 242 377 L 242 362")}

  <path d="M 242 369 L 114 369 L 114 296 L 130 296" fill="none" stroke="#6B7280" stroke-width="1.3" stroke-linejoin="round" marker-end="url(#arrowInk)"/>
  {box(136, 326, 212, 32, SKY_FILL, SKY_STROKE, t["enc_ffn"], "", title_size=11.5, badge="❄")}
  {arrow("M 242 326 L 242 315")}
  {box(136, 282, 212, 28, AMBER_FILL, AMBER_STROKE, t["enc_ln2"], "", title_size=11.5, stroke_w=1.8)}

  <!-- Arrow 18x Stack -> Projector -->
  {arrow("M 242 268 L 242 243")}

  <!-- Audio Projector -->
  {box(102, 195, 264, 44, LAV_FILL, LAV_STROKE, t["proj"], t["proj_sub"], title_size=12, sub_size=9.3, badge="❄")}

  <!-- Loss / L2 Anchor Callout -->
  <g transform="translate(410, 560)">
    <rect x="0" y="0" width="302" height="72" rx="10" fill="#FFFBEB" stroke="{AMBER_STROKE}" stroke-width="1.4" stroke-dasharray="4 2.5"/>
    <text x="151" y="19" text-anchor="middle" font-family="{sans}" font-weight="700" font-size="11" fill="#92400E">★ {escape(t["loss_title"])}</text>
    <text x="151" y="40" text-anchor="middle" font-family="{mono}" font-weight="700" font-size="11.5" fill="#111827">{escape(t["loss_eq"])}</text>
    <text x="151" y="59" text-anchor="middle" font-family="{sans}" font-size="9.5" fill="#78350F">{escape(t["loss_meta"])}</text>
  </g>
  {arrow("M 410 596 L 390 596 L 390 391 L 378 391", color=AMBER_STROKE, width=1.6, dashed=True, marker="arrowAmber")}

  <!-- Local Feature Cache (h0, af0) -->
  <g transform="translate(410, 646)">
    <rect x="0" y="0" width="302" height="44" rx="7" fill="#F9FAFB" stroke="#9CA3AF" stroke-width="1.2" stroke-dasharray="4 3"/>
    <text x="151" y="19" text-anchor="middle" font-family="{sans}" font-weight="700" font-size="11" fill="#374151">{escape(t["h0_cache"])}</text>
    <text x="151" y="35" text-anchor="middle" font-family="{sans}" font-size="9.2" fill="#6B7280">{escape(t["h0_sub"])}</text>
  </g>
  {arrow("M 366 526 L 398 526 L 398 668 L 407 668", color="#6B7280", width=1.2, dashed=True, marker="arrowInk")}

  <!-- ======================================================================= -->
  <!-- BRIDGE: af ∈ R^(T x 1024) FROM ENCODER TO BOTH RAG V5 AND DECODER       -->
  <!-- ======================================================================= -->
  <path d="M 366 217 L 414 217" fill="none" stroke="#1F2937" stroke-width="1.8"/>
  <rect x="414" y="204" width="128" height="26" rx="13" fill="#F5F3FF" stroke="{LAV_STROKE}" stroke-width="1.3"/>
  <text x="478" y="221" text-anchor="middle" font-family="{mono}" font-weight="700" font-size="10.5" fill="#5B21B6">{escape(t["af_label"])}</text>

  <!-- Direct acoustic path to Decoder Prompt Assembly -->
  {arrow("M 542 217 L 826 217 L 826 598 L 856 598", color=LAV_STROKE, width=1.6, marker="arrowPurple")}
  <!-- Branch down into Audio RAG V5 -->
  {arrow("M 478 230 L 478 256", color=MINT_STROKE, width=1.7, marker="arrowMint")}

  <!-- ======================================================================= -->
  <!-- COLUMN 2 (MIDDLE): AUDIO RAG V5 (3-STAGE PURE-NUMPY RETRIEVAL)          -->
  <!-- ======================================================================= -->
  <rect x="410" y="260" width="402" height="278" rx="14" fill="#F0FDF4" stroke="{MINT_STROKE}" stroke-width="1.5" filter="url(#softShadow)"/>

  <!-- Stage 1: 3 Parallel Retrieval Sources (122px wide each, plenty of padding!) -->
  {box(422, 274, 122, 54, "#FFFFFF", MINT_STROKE, t["rag_tt"], t["rag_tt_sub"], title_size=10.5, sub_size=8.4)}
  {box(550, 274, 122, 54, "#FFFFFF", MINT_STROKE, t["rag_ac"], t["rag_ac_sub"], title_size=10.5, sub_size=8.4)}
  {box(678, 274, 122, 54, "#FFFFFF", MINT_STROKE, t["rag_lex"], t["rag_lex_sub"], title_size=10.5, sub_size=8.4)}

  <!-- Converging arrows to Stage 2 -->
  {arrow("M 483 328 L 483 341 L 611 341 L 611 352", color=MINT_STROKE, width=1.4, marker="arrowMint")}
  {arrow("M 611 328 L 611 352", color=MINT_STROKE, width=1.4, marker="arrowMint")}
  {arrow("M 739 328 L 739 341 L 611 341 L 611 352", color=MINT_STROKE, width=1.4, marker="arrowMint")}

  <!-- Stage 2: Confirmed-Only Phonetic NMS -->
  {box(428, 356, 366, 46, MINT_FILL, MINT_STROKE, t["rag_nms"], t["rag_nms_sub"], title_size=11.5, sub_size=8.7)}
  {arrow("M 611 402 L 611 424", color=MINT_STROKE, width=1.5, marker="arrowMint")}

  <!-- Stage 3: Online Wide + FM Reranker -->
  {box(428, 428, 366, 46, MINT_FILL, MINT_STROKE, t["rag_fm"], t["rag_fm_sub"], title_size=11.5, sub_size=8.7)}
  {arrow("M 611 474 L 611 490", color=MINT_STROKE, width=1.5, marker="arrowMint")}

  <!-- Output pill of Audio RAG V5 -->
  <rect x="491" y="492" width="240" height="28" rx="14" fill="#14532D"/>
  <text x="611" y="510" text-anchor="middle" font-family="{mono}" font-weight="700" font-size="10.5" fill="#FFFFFF">{escape(t["vocab_out"])}</text>

  <!-- Arrow from Audio RAG V5 output -> Decoder Prompt Assembly -->
  {arrow("M 731 506 L 838 506 L 838 614 L 856 614", color=MINT_STROKE, width=1.8, marker="arrowMint")}

  <!-- ======================================================================= -->
  <!-- COLUMN 3 (RIGHT): 28x FROZEN LLM DECODER (BOTTOM -> TOP) & OUTPUT       -->
  <!-- ======================================================================= -->

  <!-- Bottom: 1-Pass Prompt Assembly -->
  {box(860, 582, 272, 48, LAV_FILL, LAV_STROKE, t["prompt_box"], t["prompt_sub"], title_size=12, sub_size=8.9)}
  {arrow("M 996 582 L 996 554")}

  <!-- 28x Frozen LLM Decoder Grey Stack Box -->
  <rect x="852" y="352" width="288" height="200" rx="14" fill="{STACK_BG}" stroke="{STACK_STROKE}" stroke-width="1.3" filter="url(#softShadow)"/>

  <!-- 28x label on right of stack -->
  <text x="1164" y="448" text-anchor="middle" font-family="{serif}" font-weight="700" font-size="18" fill="#111827">{escape(t["dec_stack"])}</text>
  <text x="1164" y="464" text-anchor="middle" font-family="{mono}" font-size="8.2" fill="#6B7280">{escape(t["dec_stack_sub"])}</text>

  <!-- Inside 28x Decoder Stack (Bottom -> Top) -->
  <path d="M 996 542 L 874 542 L 874 475 L 890 475" fill="none" stroke="#6B7280" stroke-width="1.3" stroke-linejoin="round" marker-end="url(#arrowInk)"/>
  {box(896, 502, 214, 32, BLUE_FILL, BLUE_STROKE, t["dec_attn"], "", title_size=11.5, badge="❄")}
  {arrow("M 1003 502 L 1003 491")}
  {box(896, 461, 214, 28, SLATE_FILL, SLATE_STROKE, t["dec_an1"], "", title_size=11.2)}

  {arrow("M 1003 461 L 1003 446")}

  <path d="M 1003 453 L 874 453 L 874 380 L 890 380" fill="none" stroke="#6B7280" stroke-width="1.3" stroke-linejoin="round" marker-end="url(#arrowInk)"/>
  {box(896, 410, 214, 32, SKY_FILL, SKY_STROKE, t["dec_ffn"], "", title_size=11.5, badge="❄")}
  {arrow("M 1003 410 L 1003 399")}
  {box(896, 366, 214, 28, SLATE_FILL, SLATE_STROKE, t["dec_an2"], "", title_size=11.2)}

  <!-- Arrow 28x Decoder -> Linear & Softmax -->
  {arrow("M 996 352 L 996 328")}

  <!-- Linear & Softmax -->
  {box(860, 280, 272, 44, LAV_FILL, LAV_STROKE, t["linear"], t["linear_sub"], title_size=12, sub_size=8.9)}
  {arrow("M 996 280 L 996 258")}

  <!-- Origin-Anchored Injection -->
  {box(860, 210, 272, 44, "#FFFFFF", "#1F2937", t["inject"], t["inject_sub"], title_size=12, sub_size=8.9, stroke_w=1.5)}
  {arrow("M 996 210 L 996 190")}

  <!-- Final Output Pill (well below column header y=142) -->
  <rect x="893" y="160" width="206" height="26" rx="13" fill="#111827"/>
  <text x="996" y="177" text-anchor="middle" font-family="{sans}" font-weight="700" font-size="11" fill="#FFFFFF">✓ {escape(t["out_text"])}</text>

  <!-- ======================================================================= -->
  <!-- BOTTOM ROW: SILENT POST-EDIT FEEDBACK & JOINT CO-ADAPTATION LOOP        -->
  <!-- ======================================================================= -->
  <rect x="40" y="724" width="1140" height="106" rx="14" fill="#FFF7ED" stroke="{PEACH_STROKE}" stroke-width="1.4"/>
  <text x="60" y="746" font-family="{mono}" font-weight="700" font-size="10.5" letter-spacing="0.4" fill="#9A3412">↻ {escape(t["fb_title"])}</text>

  <!-- 4 Feedback Boxes (Right -> Left flow) -->
  {box(900, 760, 258, 52, "#FFFFFF", PEACH_STROKE, t["fb_watch"], t["fb_watch_sub"], title_size=11.5, sub_size=9.2)}
  {box(620, 760, 250, 52, "#FFFFFF", PEACH_STROKE, t["fb_anti"], t["fb_anti_sub"], title_size=11.5, sub_size=9.2)}
  {box(342, 760, 248, 52, "#FFFFFF", MINT_STROKE, t["fb_fast"], t["fb_fast_sub"], title_size=11.5, sub_size=9.2)}
  {box(60, 760, 252, 52, AMBER_FILL, AMBER_STROKE, t["fb_coadapt"], t["fb_coadapt_sub"], title_size=11.5, sub_size=9.0, stroke_w=1.6)}

  {arrow("M 900 786 L 873 786", color=PEACH_STROKE, width=1.6, marker="arrowOrange")}
  {arrow("M 620 786 L 593 786", color=PEACH_STROKE, width=1.6, marker="arrowOrange")}
  {arrow("M 342 786 L 315 786", color=AMBER_STROKE, width=1.6, marker="arrowAmber")}

  <!-- Feedback entry arrow from Cursor Injection down right margin into Post-Edit Watcher -->
  {arrow("M 1132 232 L 1196 232 L 1196 786 L 1161 786", color=PEACH_STROKE, width=1.6, dashed=True, marker="arrowOrange")}

  <!-- Feedback return 1: Instant Memory Update -> Audio RAG V5 -->
  {arrow("M 466 760 L 466 708 L 786 708 L 786 542", color=MINT_STROKE, width=1.6, dashed=True, marker="arrowMint")}

  <!-- Feedback return 2: Background Co-Adaptation -> 18x Audio-Tower LN (clean left rail x=18) -->
  {arrow("M 60 786 L 18 786 L 18 332 L 90 332", color=AMBER_STROKE, width=1.8, dashed=True, marker="arrowAmber")}

  <!-- Academic Paper Caption (2 crisp centered lines) -->
  <text x="610" y="856" text-anchor="middle" font-family="{serif}" font-size="11.8" fill="#374151">{escape(t["cap1"])}</text>
  <text x="610" y="875" text-anchor="middle" font-family="{serif}" font-size="11.8" fill="#374151">{escape(t["cap2"])}</text>
  <text x="610" y="902" text-anchor="middle" font-family="{mono}" font-size="9.5" fill="#9CA3AF">Idiolect v0.5.0 · github.com/CREE1116/idiolect · huggingface.co/lCREEl/idiolect-asr-0.6b-global-v0.6-8bit</text>
</svg>
'''
    return svg


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for lang, name in [("en", "architecture-figure.svg"), ("ko", "architecture-figure-ko.svg")]:
        p = OUT_DIR / name
        p.write_text(build_svg(lang), encoding="utf-8")
        print(f"Wrote {p} ({p.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
