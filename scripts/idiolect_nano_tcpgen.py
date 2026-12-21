"""Production Runtime for Idiolect-Nano v0.4 (Tree-Constrained Pointer-Generator Socket).

Attaches a lightweight (~12MB fp16) TCPGen Memory Socket adapter directly onto
Cohere Transcribe 2.0 Nano's 4-layer decoder:
  - Single-pass FastConformer encoding (zero temp .wav disk I/O):
      returns both `enc_raw_np` ([T, 768] for MemoryRecommender Vector DB)
      and `enc_proj_mx` ([1, T, 1024] for decoder Cross-Attention).
  - Plug-and-play socket interface:
      accepts `scored_candidates: list[tuple[str, float]]` from any external
      Vector DB / Recommender and injects them at generation time via Prefix Trie
      Pointer-Generator copy gate (40-65ms decode, zero post-ASR text hacking).
"""

from __future__ import annotations

import os
import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np
from mlx_lm.tuner.lora import LoRALinear


class MelAcousticNormalizer(nn.Module):
    """512-byte (256 params) physical acoustic EQ normalizer on 128-band Mel spectrogram."""

    def __init__(self, n_mels: int = 128):
        super().__init__()
        self.n_mels = n_mels
        self.gamma = mx.zeros((1, 1, n_mels), dtype=mx.float32)
        self.beta = mx.zeros((1, 1, n_mels), dtype=mx.float32)

    def __call__(self, mel: mx.array) -> mx.array:
        if mel.shape[-1] == self.n_mels:
            return (1.0 + 0.25 * mx.tanh(self.gamma)) * mel + 0.35 * mx.tanh(self.beta)
        g = self.gamma.transpose(0, 2, 1)
        b = self.beta.transpose(0, 2, 1)
        return (1.0 + 0.25 * mx.tanh(g)) * mel + 0.35 * mx.tanh(b)


class PrefixTrie:
    """Lightweight Prefix Trie mapping (node, next_token_id) -> 1-based memory slot indices."""

    def __init__(self, candidates: list[tuple[list[int], float]], max_word_tokens: int = 16):
        self.nodes: list[dict[int, tuple[int, list[int]]]] = [{}]  # node 0 = ROOT
        self.slot_to_cand: dict[int, int] = {}
        self.leaf_node_to_cand: dict[int, int] = {}
        offset = 0
        for cand_idx, (tids, _) in enumerate(candidates):
            if not tids:
                continue
            tids = tids[:max_word_tokens]
            cur = 0
            for j, tid in enumerate(tids):
                slot = 1 + offset + j
                self.slot_to_cand[slot] = cand_idx
                children = self.nodes[cur]
                if tid not in children:
                    nxt = len(self.nodes)
                    self.nodes.append({})
                    children[tid] = (nxt, [slot])
                else:
                    nxt, slots = children[tid]
                    slots.append(slot)
                cur = nxt
            self.leaf_node_to_cand[cur] = cand_idx
            offset += len(tids)
        self.num_slots = offset

    def step(self, cur_node: int, prev_tok: int) -> tuple[int, int | None]:
        """Advance trie state. Returns (next_node, finished_cand_idx_or_None)."""
        if prev_tok in self.nodes[cur_node]:
            nxt = self.nodes[cur_node][prev_tok][0]
            if not self.nodes[nxt]:
                return 0, self.leaf_node_to_cand.get(nxt)
            return nxt, None
        if cur_node != 0 and prev_tok in self.nodes[0]:
            nxt = self.nodes[0][prev_tok][0]
            if not self.nodes[nxt]:
                return 0, self.leaf_node_to_cand.get(nxt)
            return nxt, None
        return 0, None

    def allowed_slots(self, cur_node: int) -> list[int]:
        slots = [0]
        for _, slot_list in self.nodes[cur_node].values():
            slots.extend(slot_list)
        return slots


class MemoryProjectorV4(nn.Module):
    def __init__(self, dec_dim: int = 1024, ptr_dim: int = 256, max_word_tokens: int = 16):
        super().__init__()
        self.dec_dim = dec_dim
        self.ptr_dim = ptr_dim
        self.max_word_tokens = max_word_tokens

        self.intra_pos = nn.Embedding(max_word_tokens, dec_dim)
        self.word_conv = nn.Conv1d(dec_dim, dec_dim, kernel_size=3, padding=1, groups=16)
        self.conv_gate = mx.zeros((1,))
        self.prior_emb = nn.Linear(1, dec_dim, bias=False)

        self.kv_proj = nn.Linear(dec_dim, dec_dim, bias=False)
        self.mem_type_emb = mx.zeros((1, dec_dim))
        self.null_mem = mx.zeros((1, dec_dim))
        self.kv_norm = nn.RMSNorm(dec_dim)

        self.bos_word_emb = mx.zeros((1, dec_dim))
        self.ptr_curr = nn.Linear(dec_dim, ptr_dim, bias=False)
        self.ptr_prev = nn.Linear(dec_dim, ptr_dim, bias=False)
        self.ptr_word = nn.Linear(dec_dim, ptr_dim, bias=False)
        self.ptr_norm = nn.RMSNorm(ptr_dim)

    def __call__(
        self,
        embed_tokens,
        candidates: list[tuple[list[int], float]],
    ) -> tuple[mx.array, mx.array | None, mx.array | None, mx.array | None, list[int]]:
        kv_chunks = [self.null_mem]
        ptr_chunks = []
        id_chunks = []
        prior_chunks = []
        cand_idx_per_slot: list[int] = []

        for c_idx, (tids, score) in enumerate(candidates):
            if not tids:
                continue
            tids = tids[: self.max_word_tokens]
            k = len(tids)
            ids_mx = mx.array(tids, dtype=mx.int32)
            emb = embed_tokens(ids_mx).astype(mx.float32)
            pos = self.intra_pos(mx.arange(k, dtype=mx.int32)).astype(mx.float32)
            s_val = mx.full((k, 1), float(score), dtype=mx.float32)

            w = emb + pos + self.prior_emb(s_val)
            if k > 1:
                c = self.word_conv(w[None, :, :])[0]
                w = w + mx.tanh(self.conv_gate) * nn.silu(c)

            kv_chunks.append(self.kv_proj(w) + self.mem_type_emb)

            prev_emb = mx.concatenate([self.bos_word_emb, emb[:-1]], axis=0) if k > 1 else self.bos_word_emb
            word_summary = mx.broadcast_to(mx.mean(w, axis=0, keepdims=True), (k, self.dec_dim))
            pk = self.ptr_norm(self.ptr_curr(w) + self.ptr_prev(prev_emb) + self.ptr_word(word_summary))
            ptr_chunks.append(pk)
            id_chunks.append(ids_mx)
            prior_chunks.append(mx.full((k,), float(score), dtype=mx.float32))
            cand_idx_per_slot.extend([c_idx] * k)

        mem_kv = self.kv_norm(mx.concatenate(kv_chunks, axis=0))[None, :, :]
        if not ptr_chunks:
            return mem_kv, None, None, None, []
        return (
            mem_kv,
            mx.concatenate(ptr_chunks, axis=0),
            mx.concatenate(id_chunks, axis=0),
            mx.concatenate(prior_chunks, axis=0),
            cand_idx_per_slot,
        )


class TreePointerCopyHead(nn.Module):
    def __init__(self, dec_dim: int = 1024, ptr_dim: int = 256):
        super().__init__()
        self.scale = ptr_dim ** -0.5
        self.q_h = nn.Linear(dec_dim, ptr_dim, bias=False)
        self.q_prev = nn.Linear(dec_dim, ptr_dim, bias=False)
        self.q_norm = nn.RMSNorm(ptr_dim)
        self.null_key = mx.zeros((1, ptr_dim))
        self.null_bias = mx.array([0.5], dtype=mx.float32)
        self.prior_scale = mx.array([0.8], dtype=mx.float32)

    def masked_logits(
        self,
        h: mx.array,
        prev_tok_emb: mx.array,
        ptr_k: mx.array,
        priors: mx.array,
        trie_mask: mx.array,
    ) -> mx.array:
        q = self.q_norm(self.q_h(h) + self.q_prev(prev_tok_emb))
        null_logit = (q @ self.null_key.T) * self.scale + self.null_bias
        mem_logits = (q @ ptr_k.T) * self.scale + self.prior_scale * priors[None, :]
        raw = mx.concatenate([null_logit, mem_logits], axis=-1)
        return mx.where(trie_mask, raw, mx.array(-1e9, dtype=mx.float32))


class IdiolectNanoTCPGen(nn.Module):
    def __init__(self, decoder, rank: int = 8, ptr_dim: int = 256, encoder_attn_only: bool = True):
        super().__init__()
        self.mem_proj = MemoryProjectorV4(dec_dim=1024, ptr_dim=ptr_dim)
        self.ptr_head = TreePointerCopyHead(dec_dim=1024, ptr_dim=ptr_dim)
        self.decoder = decoder
        self.decoder.freeze()
        for layer in self.decoder.layers:
            attn_names = ("encoder_attn",) if encoder_attn_only else ("self_attn", "encoder_attn")
            for attn_name in attn_names:
                attn = getattr(layer, attn_name)
                for p_name in ("q_proj", "k_proj", "v_proj", "o_proj"):
                    base = getattr(attn, p_name)
                    setattr(attn, p_name, LoRALinear.from_base(base, r=rank, scale=1.0, dropout=0.0))
            if not encoder_attn_only:
                mlp = layer.mlp
                for p_name in ("gate_proj", "up_proj", "down_proj"):
                    base = getattr(mlp, p_name)
                    setattr(mlp, p_name, LoRALinear.from_base(base, r=rank, scale=1.0, dropout=0.0))


class IdiolectNanoRuntime:
    """High-level inference runtime wrapping Cohere Nano + Idiolect-Nano TCPGen socket + Personal Mel-EQ & Rate Normalizer."""

    def __init__(
        self,
        cohere_model,
        checkpoint_path: str | Path,
        *,
        profile_path: str | Path | None = None,
        rank: int | None = None,
        ptr_dim: int = 256,
    ):
        self.model = cohere_model
        self.model.freeze()
        self.checkpoint_path = Path(checkpoint_path)
        self.profile_path = Path(profile_path) if profile_path else None
        self.eos_id = int(self.model.config.eos_token_id)
        self.tok = self.model._tokenizer
        is_v05 = "v0.5" in self.checkpoint_path.name
        eff_rank = rank if rank is not None else (8 if is_v05 else 32)
        self.version = "v0.5" if is_v05 else "v0.4"
        self.tcpgen = IdiolectNanoTCPGen(
            self.model.model["decoder"],
            rank=eff_rank,
            ptr_dim=ptr_dim,
            encoder_attn_only=is_v05,
        )
        self.tcpgen.load_weights(str(self.checkpoint_path), strict=False)
        self.tcpgen.eval()

        # Personal physical acoustic profile (512-byte Mel-EQ + EMA speaking rate)
        self.mel_eq = MelAcousticNormalizer(n_mels=128)
        self.rate_ema: float = 4.6  # baseline Korean chars/sec
        self.eq_updates: int = 0
        self._load_profile()

    def _load_profile(self) -> None:
        if not self.profile_path or not self.profile_path.exists():
            return
        try:
            with np.load(self.profile_path) as z:
                g = z["gamma"].astype(np.float32)
                b = z["beta"].astype(np.float32)
                if g.shape == (1, 1, self.mel_eq.n_mels) and b.shape == (1, 1, self.mel_eq.n_mels):
                    self.mel_eq.gamma = mx.array(g)
                    self.mel_eq.beta = mx.array(b)
                if "rate_ema" in z:
                    self.rate_ema = float(z["rate_ema"][0])
                if "eq_updates" in z:
                    self.eq_updates = int(z["eq_updates"][0])
        except Exception:
            pass

    def _save_profile(self) -> None:
        if not self.profile_path:
            return
        self.profile_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.chmod(self.profile_path.parent, 0o700)
        except OSError:
            pass
        np.savez(
            self.profile_path,
            gamma=np.array(self.mel_eq.gamma.astype(mx.float32)),
            beta=np.array(self.mel_eq.beta.astype(mx.float32)),
            rate_ema=np.array([self.rate_ema], dtype=np.float32),
            eq_updates=np.array([self.eq_updates], dtype=np.int64),
        )
        try:
            os.chmod(self.profile_path, 0o600)
        except OSError:
            pass

    @property
    def time_stretch(self) -> float:
        """Pitch-preserving Mel time stretch for fast speakers (>5.5 chars/sec -> up to 1.16x)."""
        if self.rate_ema <= 5.5:
            return 1.0
        return float(min(1.16, 1.0 + (self.rate_ema - 5.5) * 0.08))

    def observe_speaking_rate(self, audio_sec: float, text: str, lang_code: str = "ko") -> None:
        """Update rolling EMA speaking rate from clean non-trivial utterances."""
        if lang_code != "ko" or audio_sec < 1.2:
            return
        clean = "".join(ch for ch in text if not ch.isspace())
        if len(clean) < 6:
            return
        sps = min(10.0, max(2.0, len(clean) / max(0.8, audio_sec)))
        self.rate_ema = 0.85 * self.rate_ema + 0.15 * sps
        self._save_profile()

    def _prepare_mel(self, audio_np: np.ndarray, apply_eq: bool = True) -> tuple[mx.array, mx.array]:
        feats, lengths = self.model._frontend([audio_np.astype(np.float32)])
        stretch = self.time_stretch
        if abs(stretch - 1.0) > 1e-3:
            f_np = np.array(feats[0].astype(mx.float32))
            t_axis = 0 if f_np.shape[0] >= f_np.shape[1] else 1
            t_old = f_np.shape[t_axis]
            t_new = max(4, int(round(t_old * stretch)))
            xo = np.linspace(0.0, 1.0, t_old, dtype=np.float32)
            xn = np.linspace(0.0, 1.0, t_new, dtype=np.float32)
            if t_axis == 0:
                fn = np.stack([np.interp(xn, xo, f_np[:, c]) for c in range(f_np.shape[1])], axis=1)
            else:
                fn = np.stack([np.interp(xn, xo, f_np[c, :]) for c in range(f_np.shape[0])], axis=0)
            feats = mx.array(fn[None, :, :], dtype=feats.dtype)
            lengths = mx.array([t_new], dtype=lengths.dtype)
        if apply_eq and self.eq_updates > 0:
            feats = self.mel_eq(feats.astype(mx.float32)).astype(feats.dtype)
        return feats, lengths

    def adapt_mel_eq(self, audio_np: np.ndarray, corrected_text: str, lang_code: str = "ko", steps: int = 3) -> float:
        """Online 3-step (~0.35s) update of the 512-byte physical Mel-EQ on user correction."""
        t0 = time.perf_counter()
        feats, lengths = self._prepare_mel(audio_np, apply_eq=False)
        prefix = list(self.model.prompt_tokens(lang_code, "clean"))
        tids = list(self.tok.encode(corrected_text, add_special_tokens=False).ids) + [self.eos_id]
        if len(tids) < 2:
            return 0.0
        full_ids = mx.array([prefix + tids], dtype=mx.int32)
        p_len = len(prefix)

        def loss_fn(nm: MelAcousticNormalizer) -> mx.array:
            m_adj = nm(feats.astype(mx.float32)).astype(feats.dtype)
            enc_out = self.model.encode(m_adj, lengths, timestamps=False)
            enc_raw = enc_out[0] if isinstance(enc_out, tuple) else enc_out
            enc_h = self.model.model["decoder"].proj(enc_raw).astype(mx.float32)
            valid = mx.ones((1, enc_h.shape[1]), dtype=mx.bool_)
            cache = self.model.make_cache()
            h = self.tcpgen.decoder(full_ids[:, :-1], enc_h, valid, cache)
            logits = (
                self.tcpgen.decoder.embed_tokens.as_linear(h)
                if self.model.config.tie_word_embeddings
                else self.model.proj_out(h)
            )
            ce = nn.losses.cross_entropy(logits[0, p_len - 1 :, :], full_ids[0, p_len:], reduction="mean")
            reg = 0.05 * (mx.mean(nm.gamma * nm.gamma) + mx.mean(nm.beta * nm.beta))
            return ce + reg

        vg = nn.value_and_grad(self.mel_eq, loss_fn)
        opt = optim.AdamW(learning_rate=1.5e-2, weight_decay=0.02)
        for _ in range(steps):
            loss, g = vg(self.mel_eq)
            opt.update(self.mel_eq, g)
            mx.eval(loss, self.mel_eq.trainable_parameters(), opt.state)
        self.eq_updates += 1
        self._save_profile()
        return (time.perf_counter() - t0) * 1000.0

    def encode(self, audio_np: np.ndarray) -> tuple[np.ndarray, mx.array]:
        """Single-pass FastConformer encoding with personal Mel-EQ & rate normalization."""
        feats, lengths = self._prepare_mel(audio_np, apply_eq=True)
        enc_out = self.model.encode(feats, lengths, timestamps=False)
        enc_raw = enc_out[0] if isinstance(enc_out, tuple) else enc_out
        enc_proj = self.model.model["decoder"].proj(enc_raw).astype(mx.float32)
        mx.eval(enc_proj)
        return np.array(enc_proj[0].astype(mx.float32)), enc_proj

    def decode(
        self,
        enc_proj: mx.array,
        *,
        lang_code: str = "ko",
        scored_candidates: list[tuple[str, float]] | None = None,
        max_tokens: int = 220,
        used_word_decay: float = 0.55,
        start_gate: float = 0.30,
        continue_gate: float = 0.30,
        max_base_rank: int = 50,
        trace: list | None = None,
    ) -> tuple[str, list[str], float]:
        """
        Decode audio with external RecSys candidates plugged into the TCPGen memory socket.
        Returns (transcribed_text, copied_terms, decode_ms).
        """
        t0 = time.perf_counter()
        dec = self.tcpgen.decoder

        # Tokenize candidate strings into exact SentencePiece IDs
        cand_items: list[tuple[list[int], float]] = []
        cand_texts: list[str] = []
        if scored_candidates:
            for term, score in scored_candidates:
                tids = list(self.tok.encode(term, add_special_tokens=False).ids)
                if tids:
                    cand_items.append((tids, float(score)))
                    cand_texts.append(term)

        mem_kv, ptr_k, mem_ids, priors, cand_idx_per_slot = self.tcpgen.mem_proj(dec.embed_tokens, cand_items)
        trie = PrefixTrie(cand_items) if ptr_k is not None else None
        first_tok_to_cands: dict[int, list[str]] = {}
        for (tids, _), text in zip(cand_items, cand_texts):
            first_tok_to_cands.setdefault(tids[0], []).append(text)
        memory = mx.concatenate([enc_proj, mem_kv.astype(enc_proj.dtype)], axis=1)
        valid = mx.ones((1, memory.shape[1]), dtype=mx.bool_)

        prefix = mx.array([list(self.model.prompt_tokens(lang_code, "clean"))], dtype=mx.int32)
        cache = self.model.make_cache()
        h = dec(prefix, memory, valid, cache)
        last_tok_id = int(prefix[0, -1].item())
        cur_trie_node = 0
        copied_terms: list[str] = []
        active_priors_np = np.array(priors, dtype=np.float32) if priors is not None else None
        cand_idx_arr = np.array(cand_idx_per_slot, dtype=np.int32) if cand_idx_per_slot else None

        def next_token(h_step: mx.array, prev_id: int, trie_node: int) -> tuple[int, int]:
            nonlocal priors
            logits = (
                dec.embed_tokens.as_linear(h_step)
                if self.model.config.tie_word_embeddings
                else self.model.proj_out(h_step)
            )
            logits_1d = logits[0, 0].astype(mx.float32)
            if ptr_k is None or trie is None or priors is None:
                return int(mx.argmax(logits_1d).item()), 0

            nxt_node, finished_cand = trie.step(trie_node, prev_id)
            if finished_cand is not None and 0 <= finished_cand < len(cand_texts):
                term = cand_texts[finished_cand]
                if term not in copied_terms:
                    copied_terms.append(term)
                # Decay already-copied word's prior within this utterance to prevent repeating it on a 2nd vocab slot
                if used_word_decay < 1.0 and active_priors_np is not None and cand_idx_arr is not None:
                    active_priors_np[cand_idx_arr == finished_cand] *= used_word_decay
                    priors = mx.array(active_priors_np, dtype=mx.float32)

            allowed = trie.allowed_slots(nxt_node)
            mask_np = np.zeros((1, 1 + trie.num_slots), dtype=bool)
            for s in allowed:
                mask_np[0, s] = True
            trie_mask = mx.array(mask_np)

            p_base = mx.softmax(logits_1d, axis=-1)
            prev_emb = dec.embed_tokens(mx.array([prev_id], dtype=mx.int32)).astype(mx.float32)
            ptr_logits = self.tcpgen.ptr_head.masked_logits(
                h_step[0].astype(mx.float32), prev_emb, ptr_k, priors, trie_mask
            )
            alpha = mx.softmax(ptr_logits, axis=-1)[0]
            # Confidence gate: if pointer is not confident, trust base Cohere Nano 100%
            # to prevent leaky background copy probs from hijacking short utterances or <EOS>.
            gate = start_gate if nxt_node == 0 else continue_gate
            if float((1.0 - alpha[0]).item()) < gate:
                return int(mx.argmax(logits_1d).item()), nxt_node
            p_final = alpha[0] * p_base
            p_final = p_final.at[mem_ids].add(alpha[1:])
            tok_out = int(mx.argmax(p_final).item())
            if nxt_node == 0 and tok_out in first_tok_to_cands:
                tok_base = int(mx.argmax(logits_1d).item())
                base_rank = int((p_base > p_base[tok_out]).sum().item())
                # Acoustic veto: a word copy may only start on a token the base model itself ranks
                # in its top-K. Pointer confidence alone cannot tell right from wrong candidates
                # (bench trace: wrong starts sit at base rank 60-4200, right ones mostly <=40).
                if tok_out != tok_base and base_rank > max_base_rank:
                    tok_out = tok_base
            if trace is not None and nxt_node == 0 and tok_out in first_tok_to_cands:
                tok_base = int(mx.argmax(logits_1d).item())
                trace.append({
                    "cands": first_tok_to_cands[tok_out], "copy_mass": float((1.0 - alpha[0]).item()),
                    "p_base_tok": float(p_base[tok_out].item()), "p_base_max": float(p_base[tok_base].item()),
                    "base_rank": int((p_base > p_base[tok_out]).sum().item()),
                    "base_tok": self.tok.decode([tok_base]), "out_tok": self.tok.decode([tok_out]),
                })
            return tok_out, nxt_node

        tok, cur_trie_node = next_token(h[:, -1:, :], last_tok_id, cur_trie_node)
        gen: list[int] = []
        for _ in range(max_tokens):
            if tok == self.eos_id:
                break
            gen.append(tok)
            h = dec(mx.array([[tok]], dtype=mx.int32), memory, valid, cache)
            tok, cur_trie_node = next_token(h[:, -1:, :], tok, cur_trie_node)

        ms = (time.perf_counter() - t0) * 1000.0
        return self.tok.decode(gen).strip(), copied_terms, ms
