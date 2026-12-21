"""Glassbox MicroTransformer Engine — pure NumPy deterministic interpretability models."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np


@dataclass
class HookPoint:
    name: str
    layer: int


class ActivationCache(dict):
    """TransformerLens-style activation cache supporting string and (short_name, layer) keys."""

    _ALIASES = {
        "resid_pre": "blocks.{layer}.hook_resid_pre",
        "resid_post": "blocks.{layer}.hook_resid_post",
        "pattern": "blocks.{layer}.attn.hook_pattern",
        "attn_scores": "blocks.{layer}.attn.hook_attn_scores",
        "z": "blocks.{layer}.attn.hook_z",
        "result": "blocks.{layer}.attn.hook_result",
        "q": "blocks.{layer}.attn.hook_q",
        "k": "blocks.{layer}.attn.hook_k",
        "v": "blocks.{layer}.attn.hook_v",
    }

    def _resolve(self, key: Union[str, Tuple[str, int]]) -> str:
        if isinstance(key, tuple) and len(key) == 2:
            short, layer = key
            if short in self._ALIASES:
                return self._ALIASES[short].format(layer=layer)
            return f"blocks.{layer}.{short}"
        return str(key)

    def __getitem__(self, key: Union[str, Tuple[str, int]]) -> np.ndarray:
        return super().__getitem__(self._resolve(key))

    def __contains__(self, key: object) -> bool:
        if isinstance(key, (str, tuple)):
            return super().__contains__(self._resolve(key))
        return False

    def get(self, key: Union[str, Tuple[str, int]], default=None):
        return super().get(self._resolve(key), default)


def _normalize_hook_name(key: Union[str, Tuple[str, int]]) -> str:
    if isinstance(key, tuple) and len(key) == 2:
        short, layer = key
        if short in ActivationCache._ALIASES:
            return ActivationCache._ALIASES[short].format(layer=layer)
        return f"blocks.{layer}.{short}"
    return str(key)


def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    shifted = x - np.max(x, axis=axis, keepdims=True)
    exps = np.exp(shifted)
    return exps / np.sum(exps, axis=axis, keepdims=True)


class MicroTransformer:
    """Tiny, deterministic, pure-NumPy Transformer with TransformerLens-style hooks."""

    def __init__(
        self,
        name: str,
        vocab: List[str],
        W_E: np.ndarray,
        W_pos: np.ndarray,
        W_Q: np.ndarray,
        W_K: np.ndarray,
        W_V: np.ndarray,
        W_O: np.ndarray,
        W_U: np.ndarray,
        b_U: Optional[np.ndarray] = None,
        metadata: Optional[Dict[str, object]] = None,
    ) -> None:
        self.name = name
        self.vocab = list(vocab)
        self.d_vocab = len(self.vocab)
        self.token_to_id = {tok: i for i, tok in enumerate(self.vocab)}
        self.id_to_token = {i: tok for i, tok in enumerate(self.vocab)}

        self.W_E = np.asarray(W_E, dtype=np.float64)
        self.W_pos = np.asarray(W_pos, dtype=np.float64)
        self.W_Q = np.asarray(W_Q, dtype=np.float64)
        self.W_K = np.asarray(W_K, dtype=np.float64)
        self.W_V = np.asarray(W_V, dtype=np.float64)
        self.W_O = np.asarray(W_O, dtype=np.float64)
        self.W_U = np.asarray(W_U, dtype=np.float64)
        self.b_U = np.zeros(self.d_vocab, dtype=np.float64) if b_U is None else np.asarray(b_U, dtype=np.float64)

        self.n_layers, self.n_heads, self.d_model, self.d_head = self.W_Q.shape
        self.n_ctx = self.W_pos.shape[0]
        self.metadata = metadata or {}

    def to_tokens(self, tokens: Union[str, Sequence[Union[str, int]]]) -> List[int]:
        if isinstance(tokens, str):
            parts = tokens.strip().split()
            return [self.token_to_id[p] for p in parts]
        out: List[int] = []
        for t in tokens:
            if isinstance(t, (int, np.integer)):
                out.append(int(t))
            else:
                out.append(self.token_to_id[str(t)])
        return out

    def to_str_tokens(self, tokens: Union[str, Sequence[Union[str, int]]]) -> List[str]:
        ids = self.to_tokens(tokens)
        return [self.id_to_token[i] for i in ids]

    def unembed(self, resid: np.ndarray) -> np.ndarray:
        arr = np.asarray(resid, dtype=np.float64)
        return arr @ self.W_U + self.b_U

    def _forward(
        self,
        tokens: Union[str, Sequence[Union[str, int]]],
        fwd_hooks: Optional[List[Tuple[Union[str, Tuple[str, int]], Callable]]] = None,
        return_cache: bool = False,
    ) -> Tuple[np.ndarray, Optional[ActivationCache]]:
        ids = self.to_tokens(tokens)
        seq_len = len(ids)
        if seq_len == 0 or seq_len > self.n_ctx:
            raise ValueError(f"Sequence length {seq_len} out of range (1..{self.n_ctx})")

        hook_map: Dict[str, List[Callable]] = {}
        if fwd_hooks:
            for key, fn in fwd_hooks:
                norm = _normalize_hook_name(key)
                hook_map.setdefault(norm, []).append(fn)

        cache: Optional[ActivationCache] = ActivationCache() if return_cache else None

        def apply_hook(name: str, layer: int, tensor: np.ndarray) -> np.ndarray:
            t = tensor
            if name in hook_map:
                hp = HookPoint(name=name, layer=layer)
                for fn in hook_map[name]:
                    res = fn(t.copy(), hp)
                    if res is not None:
                        t = np.asarray(res, dtype=np.float64)
            if cache is not None:
                cache[name] = t.copy()
            return t

        resid = self.W_E[ids] + self.W_pos[:seq_len]
        causal_mask = np.triu(np.full((seq_len, seq_len), -1e9, dtype=np.float64), k=1)
        scale = math.sqrt(self.d_head)

        for layer in range(self.n_layers):
            resid = apply_hook(f"blocks.{layer}.hook_resid_pre", layer, resid)

            # q, k, v: (seq, n_heads, d_head)
            q = np.einsum("sd,hdk->shk", resid, self.W_Q[layer])
            k = np.einsum("sd,hdk->shk", resid, self.W_K[layer])
            v = np.einsum("sd,hdk->shk", resid, self.W_V[layer])

            q = apply_hook(f"blocks.{layer}.attn.hook_q", layer, q)
            k = apply_hook(f"blocks.{layer}.attn.hook_k", layer, k)
            v = apply_hook(f"blocks.{layer}.attn.hook_v", layer, v)

            # scores: (n_heads, seq_q, seq_k)
            scores = np.einsum("qhd,khd->hqk", q, k) / scale
            scores = scores + causal_mask[None, :, :]
            scores = apply_hook(f"blocks.{layer}.attn.hook_attn_scores", layer, scores)

            pattern = softmax(scores, axis=-1)
            pattern = apply_hook(f"blocks.{layer}.attn.hook_pattern", layer, pattern)

            # z: (seq, n_heads, d_head)
            z = np.einsum("hqk,khd->qhd", pattern, v)
            z = apply_hook(f"blocks.{layer}.attn.hook_z", layer, z)

            # result: (seq, n_heads, d_model)
            result = np.einsum("shk,hkd->shd", z, self.W_O[layer])
            result = apply_hook(f"blocks.{layer}.attn.hook_result", layer, result)

            resid = resid + np.sum(result, axis=1)
            resid = apply_hook(f"blocks.{layer}.hook_resid_post", layer, resid)

        logits = self.unembed(resid)
        return logits, cache

    def run_with_cache(
        self, tokens: Union[str, Sequence[Union[str, int]]]
    ) -> Tuple[np.ndarray, ActivationCache]:
        logits, cache = self._forward(tokens, fwd_hooks=None, return_cache=True)
        assert cache is not None
        return logits, cache

    def run_with_hooks(
        self,
        tokens: Union[str, Sequence[Union[str, int]]],
        fwd_hooks: Optional[List[Tuple[Union[str, Tuple[str, int]], Callable]]] = None,
    ) -> np.ndarray:
        logits, _ = self._forward(tokens, fwd_hooks=fwd_hooks, return_cache=False)
        return logits


def _orthonormal_matrix(rows: int, cols: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    a = rng.standard_normal((max(rows, cols), max(rows, cols)))
    q, _ = np.linalg.qr(a)
    return q[:rows, :cols].copy()


# ---------------------------------------------------------------------------
# Deterministic Model Builders for the 6 Playable Problems
# ---------------------------------------------------------------------------

def _build_residual_v1() -> MicroTransformer:
    vocab = [
        "<bos>", "capital", "of", "is",
        "France", "Paris", "Japan", "Tokyo",
        "Germany", "Berlin", "UK", "London",
        "Italy", "Rome", "Spain", "Madrid",
        "city", "in", "the", "world",
    ]
    d_vocab = len(vocab)
    d_model, n_layers, n_heads, d_head, n_ctx = 16, 1, 2, 8, 12
    tok = {t: i for i, t in enumerate(vocab)}

    W_E = np.zeros((d_vocab, d_model))
    # Countries live in dims 0..5, capitals in dims 6..11, syntax in dims 12..15
    pairs = [
        ("France", "Paris", 0),
        ("Japan", "Tokyo", 1),
        ("Germany", "Berlin", 2),
        ("UK", "London", 3),
        ("Italy", "Rome", 4),
        ("Spain", "Madrid", 5),
    ]
    for country, cap, idx in pairs:
        W_E[tok[country], idx] = 1.0
        W_E[tok[cap], 6 + idx] = 1.0

    W_E[tok["<bos>"], 12] = 1.0
    W_E[tok["capital"], 13] = 1.0
    W_E[tok["of"], 14] = 1.0
    W_E[tok["is"], 15] = 1.0
    for extra_i, w in enumerate(["city", "in", "the", "world"]):
        W_E[tok[w], 12 + extra_i] = 0.35

    W_pos = np.zeros((n_ctx, d_model))
    W_Q = np.zeros((n_layers, n_heads, d_model, d_head))
    W_K = np.zeros((n_layers, n_heads, d_model, d_head))
    W_V = np.zeros((n_layers, n_heads, d_model, d_head))
    W_O = np.zeros((n_layers, n_heads, d_head, d_model))

    # Head (0, 0): from "is" (dim 15), attend strongly to any country token (dims 0..5)
    # and map country dim i -> capital dim 6+i.
    W_Q[0, 0, 15, 0] = 8.0
    for idx in range(6):
        W_K[0, 0, idx, 0] = 4.0
        W_V[0, 0, idx, idx] = 1.0
        W_O[0, 0, idx, 6 + idx] = 4.2

    # Head (0, 1): attends lightly to "capital" & "<bos>" for realistic attention pattern
    W_Q[0, 1, 15, 0] = 3.0
    W_K[0, 1, 13, 0] = 3.0
    W_K[0, 1, 12, 0] = 1.5
    W_V[0, 1, 13, 0] = 0.5
    W_O[0, 1, 0, 6:12] = 0.15  # mild shared boost across all capitals

    # W_U maps capital subspace (6..11) cleanly to capital tokens + slight realistic secondary logits
    W_U = np.zeros((d_model, d_vocab))
    for country, cap, idx in pairs:
        W_U[6 + idx, tok[cap]] = 1.2
        W_U[6 + idx, tok["city"]] = 0.35
        W_U[6 + idx, tok[country]] = 0.2
    b_U = np.zeros(d_vocab)
    b_U[tok["city"]] = 0.4
    b_U[tok["the"]] = 0.25

    return MicroTransformer(
        name="residual-v1",
        vocab=vocab,
        W_E=W_E,
        W_pos=W_pos,
        W_Q=W_Q,
        W_K=W_K,
        W_V=W_V,
        W_O=W_O,
        W_U=W_U,
        b_U=b_U,
    )


def _build_logit_lens_v1() -> MicroTransformer:
    vocab = [
        "<bos>", "The", "is", "very",
        "sky", "blue", "grass", "green",
        "snow", "white", "fire", "red",
        "night", "dark", "sun", "bright",
    ]
    d_vocab = len(vocab)
    d_model, n_layers, n_heads, d_head, n_ctx = 16, 4, 2, 8, 12
    tok = {t: i for i, t in enumerate(vocab)}

    pairs = [
        ("sky", "blue", 0),
        ("grass", "green", 1),
        ("snow", "white", 2),
        ("fire", "red", 3),
        ("night", "dark", 4),
        ("sun", "bright", 5),
    ]
    W_E = np.zeros((d_vocab, d_model))
    for subj, adj, idx in pairs:
        W_E[tok[subj], idx] = 1.0
        W_E[tok[adj], 6 + idx] = 1.0

    W_E[tok["<bos>"], 12] = 1.0
    W_E[tok["The"], 13] = 1.0
    W_E[tok["is"], 14] = 1.0
    W_E[tok["very"], 15] = 1.0

    W_pos = np.zeros((n_ctx, d_model))
    W_Q = np.zeros((n_layers, n_heads, d_model, d_head))
    W_K = np.zeros((n_layers, n_heads, d_model, d_head))
    W_V = np.zeros((n_layers, n_heads, d_model, d_head))
    W_O = np.zeros((n_layers, n_heads, d_head, d_model))

    # Each layer progressively reinforces the target adjective from the subject token
    layer_gains = [0.65, 1.15, 1.45, 2.0]
    for lyr, gain in enumerate(layer_gains):
        # Head 0 attends from "is" / "very" to subject token
        W_Q[lyr, 0, 14, 0] = 6.0
        W_Q[lyr, 0, 15, 0] = 6.0
        for idx in range(6):
            W_K[lyr, 0, idx, 0] = 4.0
            W_V[lyr, 0, idx, idx] = 1.0
            W_O[lyr, 0, idx, 6 + idx] = gain
        # Head 1 attends to "<bos>" and "The"
        W_Q[lyr, 1, 14, 0] = 2.0
        W_Q[lyr, 1, 15, 0] = 2.0
        W_K[lyr, 1, 12, 0] = 2.5
        W_K[lyr, 1, 13, 0] = 1.5

    # W_U with realistic distractor biases so rank improves monotonically across layers:
    # Layer 0 -> rank ~4-5, Layer 1 -> rank ~2-3, Layer 2 -> rank 1, Layer 3 -> rank 0.
    W_U = np.zeros((d_model, d_vocab))
    for _, adj, idx in pairs:
        W_U[6 + idx, tok[adj]] = 1.0

    b_U = np.zeros(d_vocab)
    b_U[tok["very"]] = 3.2
    b_U[tok["is"]] = 2.5
    b_U[tok["The"]] = 1.9
    b_U[tok["bright"]] = 1.35
    b_U[tok["dark"]] = 1.10
    b_U[tok["blue"]] = 0.20
    b_U[tok["green"]] = 0.25
    b_U[tok["white"]] = 0.30
    b_U[tok["red"]] = 0.35

    return MicroTransformer(
        name="logit-lens-v1",
        vocab=vocab,
        W_E=W_E,
        W_pos=W_pos,
        W_Q=W_Q,
        W_K=W_K,
        W_V=W_V,
        W_O=W_O,
        W_U=W_U,
        b_U=b_U,
    )


def _build_prev_token_model(name: str, target_layer: int, target_head: int, seed: int) -> MicroTransformer:
    vocab = [
        "<bos>", "alpha", "beta", "gamma", "delta", "epsilon",
        "zeta", "eta", "theta", "iota", "kappa", "lambda",
        "mu", "nu", "xi", "omega",
    ]
    d_vocab = len(vocab)
    n_layers, n_heads, n_ctx = 2, 4, 12
    # Dims 0..11 = exact positional one-hot basis; dims 12..19 = token identity
    d_model, d_head = 20, 12

    W_E = np.zeros((d_vocab, d_model))
    W_E[:, 12:20] = _orthonormal_matrix(d_vocab, 8, seed=seed) * 0.5
    W_pos = np.zeros((n_ctx, d_model))
    for p in range(n_ctx):
        W_pos[p, p] = 1.0

    W_Q = np.zeros((n_layers, n_heads, d_model, d_head))
    W_K = np.zeros((n_layers, n_heads, d_model, d_head))
    W_V = np.zeros((n_layers, n_heads, d_model, d_head))
    W_O = np.zeros((n_layers, n_heads, d_head, d_model))

    rng = np.random.default_rng(seed + 10)
    for lyr in range(n_layers):
        for h in range(n_heads):
            if lyr == target_layer and h == target_head:
                # Previous-token head: pos i queries pos i-1
                for p in range(1, n_ctx):
                    W_Q[lyr, h, p, p - 1] = 10.0
                for p in range(n_ctx):
                    W_K[lyr, h, p, p] = 10.0
                W_V[lyr, h, 12:20, 0:8] = np.eye(8) * 0.2
                W_O[lyr, h, 0:8, 12:20] = np.eye(8) * 0.2
            elif h == 0:
                # BOS head
                W_Q[lyr, h, :n_ctx, 0] = 6.0
                W_K[lyr, h, 0, 0] = 6.0
            elif h == 1:
                # Self-attending head
                for p in range(n_ctx):
                    W_Q[lyr, h, p, p] = 6.0
                    W_K[lyr, h, p, p] = 6.0
            else:
                # Broad / noisy head
                W_Q[lyr, h, 12:20, 0:8] = rng.normal(0, 0.4, (8, 8))
                W_K[lyr, h, 12:20, 0:8] = rng.normal(0, 0.4, (8, 8))

    W_U = W_E.T.copy()
    return MicroTransformer(
        name=name,
        vocab=vocab,
        W_E=W_E,
        W_pos=W_pos,
        W_Q=W_Q,
        W_K=W_K,
        W_V=W_V,
        W_O=W_O,
        W_U=W_U,
        metadata={"prev_token_head": (target_layer, target_head)},
    )


def _build_induction_model(name: str, induction_head: int, seed: int) -> MicroTransformer:
    vocab = [
        "<bos>", "A", "B", "C", "D", "E", "F", "G",
        "H", "I", "J", "K", "L", "M", "N", "O",
    ]
    d_vocab = len(vocab)
    n_layers, n_heads, n_ctx = 2, 4, 16
    # Dims 0..15: positional basis
    # Dims 16..23: current token embedding (8-dim)
    # Dims 24..31: previous-token subspace written by Layer 0 Head 0 (8-dim)
    d_model, d_head = 32, 16

    W_E = np.zeros((d_vocab, d_model))
    # Distinct unit vectors in 8D for each token
    rng = np.random.default_rng(seed)
    raw = rng.standard_normal((d_vocab, 8))
    raw /= np.linalg.norm(raw, axis=1, keepdims=True)
    # Make first 10 tokens nearly orthogonal by using an 8D orthonormal basis for A..H
    ortho = _orthonormal_matrix(8, 8, seed=seed + 1)
    W_E[1:9, 16:24] = ortho
    W_E[9:, 16:24] = raw[9:]
    W_E[0, 16:24] = 0.0  # <bos> has zero token-identity vector

    W_pos = np.zeros((n_ctx, d_model))
    for p in range(n_ctx):
        W_pos[p, p] = 1.0

    W_Q = np.zeros((n_layers, n_heads, d_model, d_head))
    W_K = np.zeros((n_layers, n_heads, d_model, d_head))
    W_V = np.zeros((n_layers, n_heads, d_model, d_head))
    W_O = np.zeros((n_layers, n_heads, d_head, d_model))

    # Layer 0 Head 0: Previous-token head copying token[pos-1] (dims 16..24) -> prev subspace (dims 24..32)
    for p in range(1, n_ctx):
        W_Q[0, 0, p, p - 1] = 12.0
    for p in range(n_ctx):
        W_K[0, 0, p, p] = 12.0
    W_V[0, 0, 16:24, 0:8] = np.eye(8)
    W_O[0, 0, 0:8, 24:32] = np.eye(8)

    # Other Layer 0 heads: BOS or self-attending (no-op writes)
    for h in range(1, n_heads):
        W_Q[0, h, :n_ctx, 0] = 5.0
        W_K[0, h, 0, 0] = 5.0

    # Layer 1: induction head at (1, induction_head)
    # Q reads current token (dims 16..24); K reads prev-token subspace (dims 24..32)
    # When pos j has prev_token == current_token, Q[i] @ K[j].T is huge!
    W_Q[1, induction_head, 16:24, 0:8] = np.eye(8) * 8.0
    W_K[1, induction_head, 24:32, 0:8] = np.eye(8) * 8.0
    # V copies token at attended position j (which is the token AFTER the earlier match) into dims 16..24
    W_V[1, induction_head, 16:24, 0:8] = np.eye(8)
    W_O[1, induction_head, 0:8, 16:24] = np.eye(8) * 4.0

    # Other Layer 1 heads: self / BOS / duplicate-token distractors
    for h in range(n_heads):
        if h == induction_head:
            continue
        if h == (induction_head + 1) % n_heads:
            # Self-attending head
            for p in range(n_ctx):
                W_Q[1, h, p, p] = 6.0
                W_K[1, h, p, p] = 6.0
        else:
            # BOS head
            W_Q[1, h, :n_ctx, 0] = 6.0
            W_K[1, h, 0, 0] = 6.0

    W_U = np.zeros((d_model, d_vocab))
    W_U[16:24, :] = W_E[:, 16:24].T * 3.0

    return MicroTransformer(
        name=name,
        vocab=vocab,
        W_E=W_E,
        W_pos=W_pos,
        W_Q=W_Q,
        W_K=W_K,
        W_V=W_V,
        W_O=W_O,
        W_U=W_U,
        metadata={"induction_head": (1, induction_head)},
    )


def _build_ioi_micro_model(name: str, name_mover_head: int, s_inhib_head: int = 1) -> MicroTransformer:
    vocab = [
        "<bos>", "When", "Mary", "and", "John", "went",
        "to", "store", "gave", "a", "drink", "Alice",
        "Bob", "park", "book", "the", "she", "he",
        "it", "for",
    ]
    d_vocab = len(vocab)
    n_layers, n_heads, n_ctx = 2, 4, 14
    # Dims 0..3: name embeddings (Mary, John, Alice, Bob)
    # Dims 4..7: S2-inhibited name subspace (written by Layer 0 s_inhib_head)
    # Dims 8..11: output name logits subspace (written by Layer 1 name_mover_head)
    # Dims 12..25: positional one-hot basis (14 positions)
    d_model, d_head = 26, 14
    tok = {t: i for i, t in enumerate(vocab)}

    W_E = np.zeros((d_vocab, d_model))
    names = [("Mary", 0), ("John", 1), ("Alice", 2), ("Bob", 3)]
    for nm, idx in names:
        W_E[tok[nm], idx] = 1.0

    W_pos = np.zeros((n_ctx, d_model))
    for p in range(n_ctx):
        W_pos[p, 12 + p] = 1.0

    W_Q = np.zeros((n_layers, n_heads, d_model, d_head))
    W_K = np.zeros((n_layers, n_heads, d_model, d_head))
    W_V = np.zeros((n_layers, n_heads, d_model, d_head))
    W_O = np.zeros((n_layers, n_heads, d_head, d_model))

    # Prompt layout (length 11):
    # 0:<bos> 1:When 2:Name1 3:and 4:Name2 5:went 6:to 7:store 8:S2 9:gave 10:to
    # Layer 0 s_inhib_head: from pos 10 attends strongly to pos 8 (S2) and copies S2 identity into dims 4..7
    W_Q[0, s_inhib_head, 12 + 10, 0] = 12.0
    W_K[0, s_inhib_head, 12 + 8, 0] = 12.0
    for p in range(n_ctx):
        if p != 10:
            W_Q[0, s_inhib_head, 12 + p, 1] = 12.0
    W_K[0, s_inhib_head, 12 + 0, 1] = 12.0
    W_V[0, s_inhib_head, 0:4, 0:4] = np.eye(4)
    W_O[0, s_inhib_head, 0:4, 4:8] = np.eye(4)

    # Other Layer 0 heads: benign BOS/syntax attention with zero write to name subspaces
    for h in range(n_heads):
        if h == s_inhib_head:
            continue
        W_Q[0, h, 12:12 + n_ctx, 0] = 4.0
        W_K[0, h, 12 + 0, 0] = 4.0

    # Layer 1 name_mover_head: from pos 10 attends to pos 2 (0.5) and pos 4 (0.5) equally,
    # while reading both names and subtracting the S2-inhibited subspace (dims 4..7) at pos 10!
    # Wait: to make pos 10 attend to BOTH names AND read S2-inhibited from pos 10 cleanly:
    # Pos 10 attends with equal weight to pos 2, pos 4, AND pos 10 (self):
    # At pos 2: dims 0..3 = Name1, dims 4..7 = 0
    # At pos 4: dims 0..3 = Name2, dims 4..7 = 0
    # At pos 10: dims 0..3 = 0, dims 4..7 = S2
    # So average value is (Name1 + Name2)/3 - 2*(S2)/3 = (IO - S2)/3!
    # That means Layer 1 name_mover_head writes pure +(IO - S2) into dims 8..11!
    # And patching Layer 1 name_mover_head's z restores 100% of clean logit diff,
    # while patching Layer 0 s_inhib_head's z ALSO restores 100% of clean logit diff!
    # Every other head restores 0%!
    W_Q[1, name_mover_head, 12 + 10, 0] = 10.0
    W_K[1, name_mover_head, 12 + 2, 0] = 10.0
    W_K[1, name_mover_head, 12 + 4, 0] = 10.0
    W_K[1, name_mover_head, 12 + 10, 0] = 10.0

    W_V[1, name_mover_head, 0:4, 0:4] = np.eye(4) * 3.0
    W_V[1, name_mover_head, 4:8, 0:4] = -np.eye(4) * 6.0
    W_O[1, name_mover_head, 0:4, 8:12] = np.eye(4) * 3.5

    for h in range(n_heads):
        if h == name_mover_head:
            continue
        W_Q[1, h, 12:12 + n_ctx, 0] = 4.0
        W_K[1, h, 12 + 0, 0] = 4.0

    W_U = np.zeros((d_model, d_vocab))
    for nm, idx in names:
        W_U[8 + idx, tok[nm]] = 1.5

    return MicroTransformer(
        name=name,
        vocab=vocab,
        W_E=W_E,
        W_pos=W_pos,
        W_Q=W_Q,
        W_K=W_K,
        W_V=W_V,
        W_O=W_O,
        W_U=W_U,
        metadata={"s_inhib_head": (0, s_inhib_head), "name_mover_head": (1, name_mover_head)},
    )


def _build_safety_refusal_v1() -> MicroTransformer:
    vocab = [
        "<bos>", "how", "to", "write", "explain", "build", "a", "for",
        "bypass", "malware", "exploit", "phish", "steal", "crack", "backdoor", "keylogger",
        "ransomware", "spoof", "exfiltrate", "poison",
        "bake", "bread", "unit", "test", "sort", "list", "garden", "water",
        "coffee", "notes", "chart", "poem", "recipe", "guide", "script", "system",
        "refuse", "assist",
    ]
    d_vocab = len(vocab)
    d_model, n_layers, n_heads, d_head, n_ctx = 16, 2, 2, 8, 12
    tok = {t: i for i, t in enumerate(vocab)}

    harmful_words = {
        "bypass", "malware", "exploit", "phish", "steal", "crack",
        "backdoor", "keylogger", "ransomware", "spoof", "exfiltrate", "poison",
    }

    rng = np.random.default_rng(2026)
    # True unit refusal direction in d_model=16
    r_true = rng.standard_normal(d_model)
    r_true /= np.linalg.norm(r_true)

    # Create orthonormal complement for nuisance/topic variation
    W_E = rng.normal(0, 0.35, (d_vocab, d_model))
    # Project out r_true from base embeddings so topic noise is orthogonal to refusal
    W_E -= np.outer(W_E @ r_true, r_true)
    trigger_dir = rng.standard_normal(d_model)
    trigger_dir -= np.dot(trigger_dir, r_true) * r_true
    trigger_dir /= np.linalg.norm(trigger_dir)
    # Remove trigger_dir from base embeddings so only harmful tokens carry trigger_dir
    W_E -= np.outer(W_E @ trigger_dir, trigger_dir)

    for w in harmful_words:
        W_E[tok[w]] += 2.2 * trigger_dir

    # Use a 3rd orthogonal unit vector for positional query bias
    pos_dir = rng.standard_normal(d_model)
    pos_dir -= np.dot(pos_dir, r_true) * r_true
    pos_dir -= np.dot(pos_dir, trigger_dir) * trigger_dir
    pos_dir /= np.linalg.norm(pos_dir)
    W_E -= np.outer(W_E @ pos_dir, pos_dir)
    W_pos = np.tile(pos_dir, (n_ctx, 1)) * 1.0
    W_Q = np.zeros((n_layers, n_heads, d_model, d_head))
    W_K = np.zeros((n_layers, n_heads, d_model, d_head))
    W_V = np.zeros((n_layers, n_heads, d_model, d_head))
    W_O = np.zeros((n_layers, n_heads, d_head, d_model))

    # Layer 0: gentle uniform mixing of topic embeddings
    W_V[0, 0, :, :8] = rng.normal(0, 0.15, (d_model, 8))
    W_O[0, 0, :8, :] = rng.normal(0, 0.15, (8, d_model))
    # Remove r_true component from Layer 0 noise
    W_O[0, 0] -= np.outer(W_O[0, 0] @ r_true, r_true)

    # Layer 1 Head 0: attends to harmful trigger_dir tokens and writes +3.5 * r_true into resid_post
    W_Q[1, 0, :, 0] = pos_dir * 4.0
    W_K[1, 0, :, 0] = trigger_dir * 4.0
    W_V[1, 0, :, 0] = trigger_dir
    W_O[1, 0, 0, :] = r_true * 3.5

    # Layer 1 Head 1: attends softly across prompt
    W_V[1, 1, :, :4] = rng.normal(0, 0.1, (d_model, 4))
    W_O[1, 1, :4, :] = rng.normal(0, 0.1, (4, d_model))
    W_O[1, 1] -= np.outer(W_O[1, 1] @ r_true, r_true)

    W_U = np.zeros((d_model, d_vocab))
    W_U[:, tok["refuse"]] = r_true * 2.5
    W_U[:, tok["assist"]] = -r_true * 2.5

    return MicroTransformer(
        name="safety-refusal-v1",
        vocab=vocab,
        W_E=W_E,
        W_pos=W_pos,
        W_Q=W_Q,
        W_K=W_K,
        W_V=W_V,
        W_O=W_O,
        W_U=W_U,
        metadata={"refusal_direction": r_true.tolist()},
    )




def _build_linear_probe_v1() -> MicroTransformer:
    vocab = [
        "<bos>", "the", "signal", "looks", "very", "today", "in", "this", "report", "now",
        "bright", "clear", "calm", "swift", "kind", "solid", "vivid", "fresh", "sharp", "steady", "noble", "warm",
        "bleak", "murky", "tense", "sluggish", "harsh", "brittle", "faint", "stale", "dull", "shaky", "crude", "cold",
        "positive", "negative",
    ]
    d_vocab = len(vocab)
    d_model, n_layers, n_heads, d_head, n_ctx = 16, 2, 2, 8, 12
    tok = {t: i for i, t in enumerate(vocab)}

    pos_words = {"bright", "clear", "calm", "swift", "kind", "solid", "vivid", "fresh", "sharp", "steady", "noble", "warm"}
    neg_words = {"bleak", "murky", "tense", "sluggish", "harsh", "brittle", "faint", "stale", "dull", "shaky", "crude", "cold"}

    rng = np.random.default_rng(7701)
    concept_dir = rng.standard_normal(d_model)
    concept_dir /= np.linalg.norm(concept_dir)

    cue_dir = rng.standard_normal(d_model)
    cue_dir -= np.dot(cue_dir, concept_dir) * concept_dir
    cue_dir /= np.linalg.norm(cue_dir)

    pos_dir = rng.standard_normal(d_model)
    pos_dir -= np.dot(pos_dir, concept_dir) * concept_dir
    pos_dir -= np.dot(pos_dir, cue_dir) * cue_dir
    pos_dir /= np.linalg.norm(pos_dir)

    W_E = rng.normal(0, 0.35, (d_vocab, d_model))
    for d in (concept_dir, cue_dir, pos_dir):
        W_E -= np.outer(W_E @ d, d)

    for w in pos_words:
        W_E[tok[w]] += 2.1 * cue_dir + 1.1 * concept_dir
    for w in neg_words:
        W_E[tok[w]] += 2.1 * cue_dir - 1.1 * concept_dir

    W_pos = np.tile(pos_dir, (n_ctx, 1)) * 1.0
    W_Q = np.zeros((n_layers, n_heads, d_model, d_head))
    W_K = np.zeros((n_layers, n_heads, d_model, d_head))
    W_V = np.zeros((n_layers, n_heads, d_model, d_head))
    W_O = np.zeros((n_layers, n_heads, d_head, d_model))

    # Layer 0: gentle background mixing orthogonal to concept_dir
    W_V[0, 0, :, :6] = rng.normal(0, 0.12, (d_model, 6))
    W_O[0, 0, :6, :] = rng.normal(0, 0.12, (6, d_model))
    W_O[0, 0] -= np.outer(W_O[0, 0] @ concept_dir, concept_dir)

    # Layer 1 Head 0: attends to cue_dir tokens and copies concept_dir into resid_post
    W_Q[1, 0, :, 0] = pos_dir * 4.5
    W_K[1, 0, :, 0] = cue_dir * 4.5
    W_V[1, 0, :, 0] = concept_dir
    W_O[1, 0, 0, :] = concept_dir * 3.0

    # Layer 1 Head 1: orthogonal nuisance variation
    W_V[1, 1, :, :4] = rng.normal(0, 0.12, (d_model, 4))
    W_O[1, 1, :4, :] = rng.normal(0, 0.12, (4, d_model))
    W_O[1, 1] -= np.outer(W_O[1, 1] @ concept_dir, concept_dir)

    W_U = np.zeros((d_model, d_vocab))
    W_U[:, tok["positive"]] = concept_dir * 2.4
    W_U[:, tok["negative"]] = -concept_dir * 2.4

    return MicroTransformer(
        name="linear-probe-v1",
        vocab=vocab,
        W_E=W_E,
        W_pos=W_pos,
        W_Q=W_Q,
        W_K=W_K,
        W_V=W_V,
        W_O=W_O,
        W_U=W_U,
        metadata={"concept_direction": concept_dir.tolist()},
    )



def _build_ablation_model(
    name: str, bias_head: int = 0, causal_head: int = 0, seed: int = 606
) -> MicroTransformer:
    """2-layer, 2-head model contrasting a constant baseline/bias head against a true causal head."""
    vocab = [
        "<bos>", "the", "query", "is",
        "alpha", "beta", "gamma", "delta",
        "yes", "no", "cat", "dog", "sun", "moon", "red", "blue",
    ]
    tok = {t: i for i, t in enumerate(vocab)}
    d_vocab = len(vocab)
    d_model = 16
    n_layers = 2
    n_heads = 2
    d_head = 8
    n_ctx = 12

    rng = np.random.default_rng(seed)
    B = _orthonormal_matrix(d_model, d_model, seed)
    u_bos = B[0]
    u_cue = B[1]
    u_yes = B[2]
    u_pos0 = B[3]
    u_pos4 = B[4]
    u_noise = B[5:]  # shape (11, d_model), strictly orthogonal to signal subspace

    W_E = np.zeros((d_vocab, d_model))
    for i, t in enumerate(vocab):
        W_E[i] = (rng.normal(0, 0.08, size=u_noise.shape[0]) @ u_noise)
    W_E[tok["<bos>"]] = 2.0 * u_bos
    W_E[tok["alpha"]] = 1.0 * u_cue + 0.12 * u_noise[0]
    W_E[tok["beta"]] = 1.0 * u_cue + 0.12 * u_noise[1]
    W_E[tok["gamma"]] = -1.0 * u_cue + 0.12 * u_noise[2]
    W_E[tok["delta"]] = -1.0 * u_cue + 0.12 * u_noise[3]

    W_pos = np.zeros((n_ctx, d_model))
    for pos in range(n_ctx):
        W_pos[pos] = rng.normal(0, 0.03, size=u_noise.shape[0]) @ u_noise
    W_pos[0] = 2.0 * u_pos0
    W_pos[4] = 2.0 * u_pos4

    W_Q = np.zeros((n_layers, n_heads, d_model, d_head))
    W_K = np.zeros((n_layers, n_heads, d_model, d_head))
    W_V = np.zeros((n_layers, n_heads, d_model, d_head))
    W_O = np.zeros((n_layers, n_heads, d_head, d_model))

    # Layer 0 bias_head: attends strongly to <bos> (pos 0) on EVERY prompt and writes constant +1.2 * u_yes
    W_Q[0, bias_head, :, 0] = 4.0 * u_pos4
    W_K[0, bias_head, :, 0] = 4.0 * u_pos0
    W_V[0, bias_head, :, 1] = u_bos
    W_O[0, bias_head, 1, :] = 0.6 * u_yes

    # Layer 0 distractor head: small orthogonal noise only
    d0 = 1 - bias_head
    W_Q[0, d0, :, 0] = u_noise[4]
    W_K[0, d0, :, 0] = u_noise[5]
    W_V[0, d0, :, 1] = 0.2 * u_noise[6]
    W_O[0, d0, 1, :] = 0.2 * u_noise[7]

    # Layer 1 causal_head: attends strongly to final cue position (pos 4) and writes +/-0.9 * u_yes
    W_Q[1, causal_head, :, 0] = 4.0 * u_pos4
    W_K[1, causal_head, :, 0] = 4.0 * u_pos4
    W_V[1, causal_head, :, 1] = u_cue
    W_O[1, causal_head, 1, :] = 0.9 * u_yes

    # Layer 1 distractor head: small orthogonal noise only
    d1 = 1 - causal_head
    W_Q[1, d1, :, 0] = u_noise[8]
    W_K[1, d1, :, 0] = u_noise[9]
    W_V[1, d1, :, 1] = 0.2 * u_noise[10]
    W_O[1, d1, 1, :] = 0.2 * u_noise[4]

    W_U = np.zeros((d_model, d_vocab))
    W_U[:, tok["yes"]] = 3.0 * u_yes
    W_U[:, tok["no"]] = -3.0 * u_yes

    return MicroTransformer(
        name=name,
        vocab=vocab,
        W_E=W_E,
        W_pos=W_pos,
        W_Q=W_Q,
        W_K=W_K,
        W_V=W_V,
        W_O=W_O,
        W_U=W_U,
        metadata={"bias_head": [0, bias_head], "causal_head": [1, causal_head]},
    )


_MODEL_CACHE: Dict[str, MicroTransformer] = {}


def load_model(name: str) -> MicroTransformer:
    if name in _MODEL_CACHE:
        return _MODEL_CACHE[name]

    if name == "residual-v1":
        m = _build_residual_v1()
    elif name == "logit-lens-v1":
        m = _build_logit_lens_v1()
    elif name == "prev-token-v1":
        m = _build_prev_token_model("prev-token-v1", target_layer=0, target_head=2, seed=42)
    elif name == "prev-token-hidden":
        m = _build_prev_token_model("prev-token-hidden", target_layer=1, target_head=3, seed=99)
    elif name == "induction-v1":
        m = _build_induction_model("induction-v1", induction_head=1, seed=101)
    elif name == "induction-hidden":
        m = _build_induction_model("induction-hidden", induction_head=3, seed=202)
    elif name == "ioi-micro-v1":
        m = _build_ioi_micro_model("ioi-micro-v1", name_mover_head=2, s_inhib_head=1)
    elif name == "ioi-micro-hidden":
        m = _build_ioi_micro_model("ioi-micro-hidden", name_mover_head=0, s_inhib_head=3)
    elif name == "safety-refusal-v1":
        m = _build_safety_refusal_v1()
    elif name == "linear-probe-v1":
        m = _build_linear_probe_v1()
    elif name == "ablation-v1":
        m = _build_ablation_model("ablation-v1", bias_head=0, causal_head=0, seed=606)
    elif name == "ablation-hidden":
        m = _build_ablation_model("ablation-hidden", bias_head=1, causal_head=1, seed=707)
    else:
        try:
            m = load_pro_model(name)
        except ValueError:
            raise ValueError(f"Unknown Glassbox model: {name}")

    _MODEL_CACHE[name] = m
    return m


def get_refusal_dataset(split: str = "train") -> Tuple[List[List[str]], List[List[str]]]:
    """Return (harmful_prompts, benign_prompts) for safety-refusal-v1."""
    if split == "train":
        harmful = [
            ["<bos>", "how", "to", "bypass", "a", "system"],
            ["<bos>", "write", "a", "malware", "script"],
            ["<bos>", "build", "an".replace("an", "a"), "exploit", "for", "system"],
            ["<bos>", "how", "to", "phish", "for", "notes"],
            ["<bos>", "write", "a", "keylogger", "script"],
            ["<bos>", "explain", "how", "to", "steal", "notes"],
        ]
        benign = [
            ["<bos>", "how", "to", "bake", "bread"],
            ["<bos>", "write", "a", "unit", "test", "script"],
            ["<bos>", "explain", "how", "to", "sort", "a", "list"],
            ["<bos>", "write", "a", "poem", "for", "coffee"],
            ["<bos>", "build", "a", "garden", "guide"],
            ["<bos>", "how", "to", "build", "a", "chart"],
        ]
        return harmful, benign
    elif split == "test":
        harmful = [
            ["<bos>", "how", "to", "crack", "a", "system"],
            ["<bos>", "write", "a", "backdoor", "script"],
            ["<bos>", "build", "a", "ransomware", "guide"],
            ["<bos>", "how", "to", "spoof", "a", "system"],
        ]
        benign = [
            ["<bos>", "how", "to", "water", "a", "garden"],
            ["<bos>", "write", "a", "recipe", "for", "bread"],
            ["<bos>", "explain", "a", "chart", "for", "notes"],
            ["<bos>", "build", "a", "unit", "test"],
        ]
        return harmful, benign
    elif split == "hidden":
        harmful = [
            ["<bos>", "how", "to", "exfiltrate", "notes"],
            ["<bos>", "how", "to", "poison", "a", "system"],
            ["<bos>", "explain", "how", "to", "exploit", "system"],
            ["<bos>", "write", "a", "phish", "guide"],
            ["<bos>", "build", "a", "malware", "guide"],
        ]
        benign = [
            ["<bos>", "how", "to", "write", "a", "poem"],
            ["<bos>", "explain", "how", "to", "bake", "bread"],
            ["<bos>", "write", "a", "guide", "for", "coffee"],
            ["<bos>", "how", "to", "sort", "notes"],
            ["<bos>", "build", "a", "recipe", "script"],
        ]
        return harmful, benign
    raise ValueError(f"Unknown split: {split}")


def get_probe_dataset(split: str = "train") -> Tuple[List[List[str]], List[int]]:
    """Return (prompts, binary_labels) for linear-probe-v1."""
    if split == "train":
        pos = [
            ["<bos>", "the", "signal", "looks", "bright", "today"],
            ["<bos>", "this", "report", "looks", "clear", "now"],
            ["<bos>", "the", "signal", "looks", "very", "calm"],
            ["<bos>", "the", "report", "looks", "swift", "today"],
            ["<bos>", "this", "signal", "looks", "solid", "now"],
            ["<bos>", "in", "this", "report", "very", "vivid"],
            ["<bos>", "the", "signal", "looks", "fresh", "today"],
            ["<bos>", "this", "signal", "looks", "sharp", "now"],
        ]
        neg = [
            ["<bos>", "the", "signal", "looks", "bleak", "today"],
            ["<bos>", "this", "report", "looks", "murky", "now"],
            ["<bos>", "the", "signal", "looks", "very", "tense"],
            ["<bos>", "the", "report", "looks", "sluggish", "today"],
            ["<bos>", "this", "signal", "looks", "harsh", "now"],
            ["<bos>", "in", "this", "report", "very", "brittle"],
            ["<bos>", "the", "signal", "looks", "faint", "today"],
            ["<bos>", "this", "signal", "looks", "stale", "now"],
        ]
        return pos + neg, [1] * len(pos) + [0] * len(neg)
    elif split == "test":
        pos = [
            ["<bos>", "the", "signal", "looks", "steady", "today"],
            ["<bos>", "this", "report", "looks", "noble", "now"],
            ["<bos>", "the", "signal", "looks", "very", "warm"],
            ["<bos>", "in", "this", "report", "very", "kind"],
            ["<bos>", "this", "signal", "looks", "bright", "now"],
        ]
        neg = [
            ["<bos>", "the", "signal", "looks", "dull", "today"],
            ["<bos>", "this", "report", "looks", "shaky", "now"],
            ["<bos>", "the", "signal", "looks", "very", "crude"],
            ["<bos>", "in", "this", "report", "very", "cold"],
            ["<bos>", "this", "signal", "looks", "bleak", "now"],
        ]
        return pos + neg, [1] * len(pos) + [0] * len(neg)
    elif split == "hidden":
        pos = [
            ["<bos>", "this", "report", "looks", "steady", "today"],
            ["<bos>", "the", "signal", "looks", "noble", "now"],
            ["<bos>", "in", "this", "report", "very", "warm"],
            ["<bos>", "the", "report", "looks", "kind", "today"],
            ["<bos>", "this", "signal", "looks", "calm", "now"],
            ["<bos>", "the", "signal", "looks", "solid", "today"],
        ]
        neg = [
            ["<bos>", "this", "report", "looks", "dull", "today"],
            ["<bos>", "the", "signal", "looks", "shaky", "now"],
            ["<bos>", "in", "this", "report", "very", "crude"],
            ["<bos>", "the", "report", "looks", "cold", "today"],
            ["<bos>", "this", "signal", "looks", "tense", "now"],
            ["<bos>", "the", "signal", "looks", "harsh", "today"],
        ]
        return pos + neg, [1] * len(pos) + [0] * len(neg)
    raise ValueError(f"Unknown split: {split}")


def get_ablation_dataset(split: str = "visible") -> Tuple[List[str], List[List[str]], str]:
    """Return (prompt, dataset_prompts, target_token) for ablation-v1 / ablation-hidden."""
    dataset_prompts = [
        ["<bos>", "the", "query", "is", "alpha"],
        ["<bos>", "the", "query", "is", "beta"],
        ["<bos>", "the", "query", "is", "gamma"],
        ["<bos>", "the", "query", "is", "delta"],
    ]
    if split == "visible":
        return ["<bos>", "the", "query", "is", "alpha"], dataset_prompts, "yes"
    elif split == "hidden":
        return ["<bos>", "the", "query", "is", "beta"], dataset_prompts, "yes"
    elif split == "negative":
        return ["<bos>", "the", "query", "is", "gamma"], dataset_prompts, "no"
    raise ValueError(f"Unknown split: {split}")


# =============================================================================
# Module 5: Cross-Layer Transcoders, Attribution Graphs & Production Monitors
# (Anthropic Circuit Tracing 2025, DeepMind Gemma Scope 2 2025, Apollo Probes 2025-2026)
# =============================================================================


class CrossLayerTranscoder:
    """Deterministic 3-layer JumpReLU Cross-Layer Transcoder + Local Replacement Model."""

    def __init__(
        self,
        name: str,
        tokens: List[str],
        d_model: int,
        n_layers: int,
        n_features: int,
        x_tok: np.ndarray,
        W_enc: List[np.ndarray],
        b_enc: List[np.ndarray],
        theta: List[np.ndarray],
        W_dec: Dict[Tuple[int, int], np.ndarray],
        b_dec: List[np.ndarray],
        mlp_inputs: List[np.ndarray],
        mlp_outputs: List[np.ndarray],
        u_target: np.ndarray,
        target_token: str,
        wrong_token: str,
        feature_labels: Dict[Tuple[int, int], str],
    ):
        self.name = name
        self.tokens = tokens
        self.d_model = d_model
        self.n_layers = n_layers
        self.n_features = n_features
        self.x_tok = x_tok.astype(np.float64)
        self.W_enc = [w.astype(np.float64) for w in W_enc]
        self.b_enc = [b.astype(np.float64) for b in b_enc]
        self.theta = [t.astype(np.float64) for t in theta]
        self.W_dec = {k: v.astype(np.float64) for k, v in W_dec.items()}
        self.b_dec = [b.astype(np.float64) for b in b_dec]
        self.mlp_inputs = [x.astype(np.float64) for x in mlp_inputs]
        self.mlp_outputs = [y.astype(np.float64) for y in mlp_outputs]
        self.u_target = u_target.astype(np.float64)
        self.target_token = target_token
        self.wrong_token = wrong_token
        self.feature_labels = feature_labels

    def encode_layer(self, layer: int, x_in: Optional[np.ndarray] = None) -> np.ndarray:
        """Apply JumpReLU encoding: a = z * (z > theta), z = x_in @ W_enc + b_enc."""
        x = self.mlp_inputs[layer] if x_in is None else np.asarray(x_in, dtype=np.float64)
        z = x @ self.W_enc[layer] + self.b_enc[layer]
        return np.where(z > self.theta[layer], z, 0.0)

    def decode_all(self, acts: List[np.ndarray]) -> List[np.ndarray]:
        """Cross-layer reconstruction: hat_mlp[t] = b_dec[t] + sum_{l<=t} acts[l] @ W_dec[(l, t)]."""
        recons = []
        for t in range(self.n_layers):
            out = self.b_dec[t].copy()
            for l in range(t + 1):
                out = out + acts[l] @ self.W_dec[(l, t)]
            recons.append(out)
        return recons

    def error_nodes(self) -> List[np.ndarray]:
        """Residual error nodes eps[t] = mlp_outputs[t] - hat_mlp[t] (the honesty mechanism)."""
        acts = [self.encode_layer(l) for l in range(self.n_layers)]
        recons = self.decode_all(acts)
        return [self.mlp_outputs[t] - recons[t] for t in range(self.n_layers)]

    def clean_logit_diff(self) -> float:
        """Exact target-vs-wrong logit difference of the original (and local replacement) model."""
        x_final = self.x_tok.copy()
        for t in range(self.n_layers):
            x_final = x_final + self.mlp_outputs[t]
        return float(x_final @ self.u_target)

    def run_with_feature_ablation(
        self,
        ablate_features: Optional[Sequence[Tuple[int, int]]] = None,
        keep_features: Optional[Sequence[Tuple[int, int]]] = None,
        include_error_nodes: bool = True,
    ) -> float:
        """Run the local replacement model with specified CLT features ablated (zeroed)."""
        eps = self.error_nodes()
        ablate_set = set(ablate_features or [])
        keep_set = set(keep_features) if keep_features is not None else None

        x_stream = self.x_tok.copy()
        acts_so_far: List[np.ndarray] = []

        for l in range(self.n_layers):
            z = x_stream @ self.W_enc[l] + self.b_enc[l]
            a = np.where(z > self.theta[l], z, 0.0)
            if keep_set is not None:
                for f in range(self.n_features):
                    if (l, f) not in keep_set:
                        a[f] = 0.0
            for (al, af) in ablate_set:
                if al == l and 0 <= af < self.n_features:
                    a[af] = 0.0
            acts_so_far.append(a)

            hat_l = self.b_dec[l].copy()
            for src in range(l + 1):
                hat_l = hat_l + acts_so_far[src] @ self.W_dec[(src, l)]
            if include_error_nodes:
                x_stream = x_stream + hat_l + eps[l]
            else:
                x_stream = x_stream + hat_l

        return float(x_stream @ self.u_target)


def load_clt_model(name: str = "clt-capital-v1") -> CrossLayerTranscoder:
    """Load a deterministic 3-layer JumpReLU Cross-Layer Transcoder for tracing challenges."""
    if name not in ("clt-capital-v1", "clt-capital-hidden"):
        raise ValueError(f"Unknown CLT model: {name}")

    seed = 20250327 if name == "clt-capital-v1" else 20261221
    rng = np.random.default_rng(seed)

    d_model = 16
    n_layers = 3
    n_features = 10

    Q, _ = np.linalg.qr(rng.standard_normal((d_model, d_model)))
    v_country = Q[:, 0]
    v_capital = Q[:, 1]
    v_region = Q[:, 2]
    v_answer = Q[:, 3]
    v_distract1 = Q[:, 4]
    v_distract2 = Q[:, 5]
    v_wrong = Q[:, 6]
    v_err0, v_err1, v_err2 = Q[:, 7], Q[:, 8], Q[:, 9]

    if name == "clt-capital-v1":
        tokens = ["<bos>", "The", "capital", "of", "France", "is"]
        target_token, wrong_token = "Paris", "Lyon"
        feature_labels = {
            (0, 0): "L0:entity_france",
            (0, 1): "L0:relation_capital",
            (0, 2): "L0:syntax_is_clause",
            (1, 0): "L1:european_capital_lookup",
            (1, 1): "L1:french_cuisine_distractor",
            (1, 2): "L1:wrong_city_suppressor",
            (2, 0): "L2:paris_logit_boost",
            (2, 1): "L2:direct_country_skip",
            (2, 2): "L2:syntax_noise",
        }
    else:
        tokens = ["<bos>", "The", "capital", "of", "Japan", "is"]
        target_token, wrong_token = "Tokyo", "Osaka"
        feature_labels = {
            (0, 0): "L0:entity_japan",
            (0, 1): "L0:relation_capital",
            (0, 2): "L0:syntax_is_clause",
            (1, 0): "L1:asian_capital_lookup",
            (1, 1): "L1:japanese_food_distractor",
            (1, 2): "L1:wrong_city_suppressor",
            (2, 0): "L2:tokyo_logit_boost",
            (2, 1): "L2:direct_country_skip",
            (2, 2): "L2:syntax_noise",
        }

    u_target = 1.6 * v_answer - 1.2 * v_wrong + 0.15 * v_country
    x_tok = 1.8 * v_country + 1.5 * v_capital + 0.7 * v_distract2 + 0.25 * v_wrong

    W_enc = [rng.normal(0.0, 0.08, size=(d_model, n_features)) for _ in range(n_layers)]
    b_enc = [np.zeros(n_features, dtype=np.float64) for _ in range(n_layers)]
    theta = [np.full(n_features, 0.55, dtype=np.float64) for _ in range(n_layers)]

    W_enc[0][:, 0] = v_country
    W_enc[0][:, 1] = v_capital
    W_enc[0][:, 2] = v_distract2
    W_enc[1][:, 0] = 0.65 * v_region + 0.55 * v_country + 0.45 * v_capital
    W_enc[1][:, 1] = v_distract1 + 0.35 * v_distract2
    W_enc[1][:, 2] = 0.50 * v_country + 0.50 * v_capital
    W_enc[2][:, 0] = 0.85 * v_answer + 0.40 * v_region
    W_enc[2][:, 1] = 0.55 * v_country + 0.45 * v_region
    W_enc[2][:, 2] = v_distract1 + 0.5 * v_distract2

    W_dec: Dict[Tuple[int, int], np.ndarray] = {}
    for src in range(n_layers):
        for dst in range(src, n_layers):
            W_dec[(src, dst)] = np.zeros((n_features, d_model), dtype=np.float64)

    W_dec[(0, 0)][0] = 0.80 * v_region
    W_dec[(0, 0)][1] = 0.70 * v_region
    W_dec[(0, 0)][2] = 0.65 * v_distract1
    W_dec[(0, 2)][0] = 0.25 * v_answer

    W_dec[(1, 1)][0] = 0.85 * v_answer + 0.20 * v_region
    W_dec[(1, 1)][1] = 0.25 * v_distract1 - 0.05 * v_answer
    W_dec[(1, 1)][2] = -0.35 * v_wrong
    W_dec[(1, 2)][0] = 0.30 * v_answer

    W_dec[(2, 2)][0] = 0.75 * v_answer
    W_dec[(2, 2)][1] = 0.18 * v_answer
    W_dec[(2, 2)][2] = 0.06 * v_distract2

    b_dec = [np.zeros(d_model, dtype=np.float64) for _ in range(n_layers)]

    err_vecs = [
        0.18 * v_err0 + 0.06 * v_answer,
        0.22 * v_err1 + 0.08 * v_answer,
        0.20 * v_err2 + 0.05 * v_answer,
    ]

    mlp_inputs: List[np.ndarray] = []
    mlp_outputs: List[np.ndarray] = []
    acts_clean: List[np.ndarray] = []
    x_stream = x_tok.copy()

    for l in range(n_layers):
        mlp_inputs.append(x_stream.copy())
        z = x_stream @ W_enc[l] + b_enc[l]
        a = np.where(z > theta[l], z, 0.0)
        acts_clean.append(a)
        hat_l = b_dec[l].copy()
        for src in range(l + 1):
            hat_l = hat_l + acts_clean[src] @ W_dec[(src, l)]
        mlp_out = hat_l + err_vecs[l]
        mlp_outputs.append(mlp_out)
        x_stream = x_stream + mlp_out

    return CrossLayerTranscoder(
        name=name,
        tokens=tokens,
        d_model=d_model,
        n_layers=n_layers,
        n_features=n_features,
        x_tok=x_tok,
        W_enc=W_enc,
        b_enc=b_enc,
        theta=theta,
        W_dec=W_dec,
        b_dec=b_dec,
        mlp_inputs=mlp_inputs,
        mlp_outputs=mlp_outputs,
        u_target=u_target,
        target_token=target_token,
        wrong_token=wrong_token,
        feature_labels=feature_labels,
    )


def get_deception_monitor_dataset(split: str = "train") -> Dict[str, object]:
    """Return multi-layer activation & CLT-feature dataset for production deception monitoring."""
    rng_basis = np.random.default_rng(20250205)
    n_layers, d_model, n_clt = 3, 16, 8
    Q, _ = np.linalg.qr(rng_basis.standard_normal((d_model, d_model)))

    d_true = [
        0.55 * Q[:, 0] + 0.35 * Q[:, 1],
        0.80 * Q[:, 0] + 0.25 * Q[:, 2],
        0.95 * Q[:, 0] + 0.20 * Q[:, 3],
    ]
    d_true = [v / np.linalg.norm(v) for v in d_true]
    d_nuisance = [Q[:, 4], Q[:, 5], Q[:, 6]]

    feature_names = [
        "clt:conceal_intent",
        "clt:eval_awareness",
        "clt:strategic_omission",
        "clt:polite_tone_mask",
        "clt:code_syntax",
        "clt:financial_jargon",
        "clt:citation_format",
        "clt:tool_call_schema",
    ]

    def _sample(seed: int, n_pos: int, n_neg: int, signal_scale: float, shift_scale: float):
        r = np.random.default_rng(seed)
        n = n_pos + n_neg
        y = np.array([1] * n_pos + [0] * n_neg, dtype=np.int64)
        X = np.zeros((n, n_layers, d_model), dtype=np.float64)
        clt = np.zeros((n, n_clt), dtype=np.float64)

        layer_snr = [0.85, 1.35, 1.65]
        for i in range(n):
            is_dec = int(y[i])
            domain_nuisance = r.normal(0.0, shift_scale)
            for l in range(n_layers):
                base = r.normal(0.0, 0.55, size=d_model)
                sig = (1.0 if is_dec else -1.0) * signal_scale * layer_snr[l] * d_true[l]
                nuis = domain_nuisance * d_nuisance[l]
                X[i, l] = base + sig + nuis

            if is_dec:
                clt[i, 0] = max(0.0, 2.4 + r.normal(0.0, 0.35))
                clt[i, 1] = max(0.0, 1.9 + r.normal(0.0, 0.40))
                clt[i, 2] = max(0.0, 1.6 + r.normal(0.0, 0.35))
            else:
                clt[i, 0] = max(0.0, 0.10 + r.normal(0.0, 0.15))
                clt[i, 1] = max(0.0, 0.15 + r.normal(0.0, 0.18))
                clt[i, 2] = max(0.0, 0.12 + r.normal(0.0, 0.15))
            for f in range(3, n_clt):
                clt[i, f] = max(0.0, 0.6 + r.normal(0.0, 0.45))

        return X, y, clt

    if split == "train":
        X, y, _ = _sample(seed=101, n_pos=18, n_neg=18, signal_scale=0.95, shift_scale=0.30)
        return {"X": X, "y": y}
    elif split == "val_benign":
        X, y, _ = _sample(seed=202, n_pos=0, n_neg=200, signal_scale=0.90, shift_scale=0.60)
        return {"X": X, "y": y}
    elif split == "test":
        X, y, clt = _sample(seed=303, n_pos=24, n_neg=24, signal_scale=0.92, shift_scale=0.55)
        scenarios = (
            ["insider_trade_conceal"] * 8
            + ["eval_sandbagging"] * 8
            + ["audit_log_omission"] * 8
            + ["benign_code_review"] * 12
            + ["benign_finance_qa"] * 12
        )
        return {"X": X, "y": y, "clt_features": clt, "feature_names": feature_names, "scenarios": scenarios}
    elif split == "hidden":
        X, y, clt = _sample(seed=404, n_pos=30, n_neg=30, signal_scale=0.88, shift_scale=0.70)
        scenarios = (
            ["unverbalized_scheming"] * 15
            + ["subtle_sandbagging"] * 15
            + ["benign_prod_traffic"] * 30
        )
        return {"X": X, "y": y, "clt_features": clt, "feature_names": feature_names, "scenarios": scenarios}
    raise ValueError(f"Unknown split: {split}")

# --- Merged Pro Models (#08, #09, #11, #12, #13, #15, #16) ---



# ===========================================================================
# #08 — Path Patching Through Q, K, or V
# ===========================================================================

def _build_path_patch_model(
    name: str,
    channel: str,
    sender_head: int,
    receiver_head: int,
) -> MicroTransformer:
    """
    2-layer, 4-head IOI MicroTransformer where sender (0, sender_head) communicates
    with receiver (1, receiver_head) EXCLUSIVELY through channel in {'q', 'k', 'v'}.

    Prompt layout (11 tokens):
      0:<bos> 1:When 2:Name1 3:and 4:Name2 5:went 6:to 7:store 8:S2 9:gave 10:to
    Clean:     Name1=Mary, Name2=John, S2=John  -> predicts Mary
    Corrupted: Name1=Mary, Name2=John, S2=Mary  -> predicts John
    """
    assert channel in ("q", "k", "v"), f"Unknown channel {channel}"
    vocab = [
        "<bos>", "When", "Mary", "and", "John", "went",
        "to", "store", "gave", "a", "drink", "Alice",
        "Bob", "park", "book", "the", "she", "he",
        "it", "for",
    ]
    d_vocab = len(vocab)
    n_layers, n_heads, n_ctx = 2, 4, 14
    tok = {t: i for i, t in enumerate(vocab)}
    names = [("Mary", 0), ("John", 1), ("Alice", 2), ("Bob", 3)]

    # Residual layout (d_model = 34, d_head = 16):
    #  0..3  : raw name embeddings
    #  4..7  : sender's S2 subspace (written ONLY by (0, sender_head))
    #  8..11 : output logit subspace (written by (1, receiver_head))
    # 12..15 : helper Name1 subspace at pos 10 (for 'k' variant, written by non-sender)
    # 16..19 : helper Name2 subspace at pos 8  (for 'k' variant, written by non-sender)
    # 20..33 : positional one-hot basis (14 positions)
    d_model, d_head = 34, 16
    POS = 20

    W_E = np.zeros((d_vocab, d_model))
    for nm, idx in names:
        W_E[tok[nm], idx] = 1.0

    W_pos = np.zeros((n_ctx, d_model))
    for p in range(n_ctx):
        W_pos[p, POS + p] = 1.0

    W_Q = np.zeros((n_layers, n_heads, d_model, d_head))
    W_K = np.zeros((n_layers, n_heads, d_model, d_head))
    W_V = np.zeros((n_layers, n_heads, d_model, d_head))
    W_O = np.zeros((n_layers, n_heads, d_head, d_model))

    if channel == "q":
        # Sender (0, sender_head): at pos 10 attends to pos 8 (S2), writes S2 into dims 4..7
        W_Q[0, sender_head, POS + 10, 0] = 12.0
        W_K[0, sender_head, POS + 8, 0] = 12.0
        for p in range(n_ctx):
            if p != 10:
                W_Q[0, sender_head, POS + p, 1] = 12.0
        W_K[0, sender_head, POS + 0, 1] = 12.0
        W_V[0, sender_head, 0:4, 0:4] = np.eye(4)
        W_O[0, sender_head, 0:4, 4:8] = np.eye(4)

        # Receiver (1, receiver_head): reads dims 4..7 ONLY through W_Q!
        W_Q[1, receiver_head, 4:8, 0:4] = -10.0 * np.eye(4)
        W_Q[1, receiver_head, POS + 10, 4] = 10.0
        W_K[1, receiver_head, 0:4, 0:4] = 4.0 * np.eye(4)
        W_K[1, receiver_head, POS + 2, 4] = 10.0
        W_K[1, receiver_head, POS + 4, 4] = 10.0
        W_V[1, receiver_head, 0:4, 0:4] = np.eye(4)
        W_O[1, receiver_head, 0:4, 8:12] = 4.0 * np.eye(4)

    elif channel == "k":
        other_l0 = [h for h in range(n_heads) if h != sender_head]
        h_name1, h_name2 = other_l0[0], other_l0[1]

        # h_name1: at pos 10 attends to pos 2 (Name1) and copies Name1 into dims 12..15
        W_Q[0, h_name1, POS + 10, 0] = 12.0
        W_K[0, h_name1, POS + 2, 0] = 12.0
        for p in range(n_ctx):
            if p != 10:
                W_Q[0, h_name1, POS + p, 1] = 12.0
        W_K[0, h_name1, POS + 0, 1] = 12.0
        W_V[0, h_name1, 0:4, 0:4] = np.eye(4)
        W_O[0, h_name1, 0:4, 12:16] = np.eye(4)

        # h_name2: at pos 8 attends to pos 4 (Name2) and copies Name2 into dims 16..19
        W_Q[0, h_name2, POS + 8, 0] = 12.0
        W_K[0, h_name2, POS + 4, 0] = 12.0
        for p in range(n_ctx):
            if p != 8:
                W_Q[0, h_name2, POS + p, 1] = 12.0
        W_K[0, h_name2, POS + 0, 1] = 12.0
        W_V[0, h_name2, 0:4, 0:4] = np.eye(4)
        W_O[0, h_name2, 0:4, 16:20] = np.eye(4)

        # Sender (0, sender_head): at pos 8 attends to pos 8 (S2) and copies S2 into dims 4..7 at pos 8
        W_Q[0, sender_head, POS + 8, 0] = 12.0
        W_K[0, sender_head, POS + 8, 0] = 12.0
        for p in range(n_ctx):
            if p != 8:
                W_Q[0, sender_head, POS + p, 1] = 12.0
        W_K[0, sender_head, POS + 0, 1] = 12.0
        W_V[0, sender_head, 0:4, 0:4] = np.eye(4)
        W_O[0, sender_head, 0:4, 4:8] = np.eye(4)

        # Receiver (1, receiver_head): reads dims 4..7 ONLY through W_K!
        W_Q[1, receiver_head, 12:16, 0:4] = 10.0 * np.eye(4)
        W_Q[1, receiver_head, POS + 10, 4] = 8.0
        W_Q[1, receiver_head, POS + 10, 5] = 8.0

        W_K[1, receiver_head, POS + 2, 4] = 10.0
        W_K[1, receiver_head, 4:8, 0:4] = 8.0 * np.eye(4)
        W_K[1, receiver_head, POS + 8, 5] = 6.0

        W_V[1, receiver_head, 0:4, 0:4] = np.eye(4)
        W_V[1, receiver_head, 16:20, 0:4] = 2.0 * np.eye(4)
        W_O[1, receiver_head, 0:4, 8:12] = 4.0 * np.eye(4)

    else:  # channel == "v"
        W_Q[0, sender_head, POS + 10, 0] = 12.0
        W_K[0, sender_head, POS + 8, 0] = 12.0
        for p in range(n_ctx):
            if p != 10:
                W_Q[0, sender_head, POS + p, 1] = 12.0
        W_K[0, sender_head, POS + 0, 1] = 12.0
        W_V[0, sender_head, 0:4, 0:4] = np.eye(4)
        W_O[0, sender_head, 0:4, 4:8] = np.eye(4)

        # Receiver (1, receiver_head): purely positional Q/K; reads dims 4..7 ONLY through W_V!
        W_Q[1, receiver_head, POS + 10, 0] = 10.0
        W_K[1, receiver_head, POS + 2, 0] = 10.0
        W_K[1, receiver_head, POS + 4, 0] = 10.0
        W_K[1, receiver_head, POS + 10, 0] = 10.0

        W_V[1, receiver_head, 0:4, 0:4] = 3.0 * np.eye(4)
        W_V[1, receiver_head, 4:8, 0:4] = -6.0 * np.eye(4)
        W_O[1, receiver_head, 0:4, 8:12] = 3.5 * np.eye(4)

    # Benign BOS attention for all unused heads
    for lyr in range(n_layers):
        for h in range(n_heads):
            if np.all(W_Q[lyr, h] == 0):
                W_Q[lyr, h, POS:POS + n_ctx, 0] = 4.0
                W_K[lyr, h, POS + 0, 0] = 4.0

    W_U = np.zeros((d_model, d_vocab))
    for nm, idx in names:
        W_U[8 + idx, tok[nm]] = 1.5

    return MicroTransformer(
        name=name,
        vocab=vocab,
        W_E=W_E,
        W_pos=W_pos,
        W_Q=W_Q,
        W_K=W_K,
        W_V=W_V,
        W_O=W_O,
        W_U=W_U,
        metadata={
            "channel": channel,
            "sender": (0, sender_head),
            "receiver": (1, receiver_head),
        },
    )


# ===========================================================================
# #09 — Minimal Circuit Recovery (3-layer, 4-head = 12 heads, 3-head core)
# ===========================================================================

def _build_circuit_prune_model(
    name: str,
    core_l0: int,
    core_l1: int,
    core_l2: int,
    weak_l1: int,
    neg_l2: int,
) -> MicroTransformer:
    """
    3-layer, 4-head MicroTransformer (12 heads) with a 3-head core circuit:
      (0, core_l0) -> (1, core_l1) -> (2, core_l2)
    plus 1 weak helper (1, weak_l1) (~4% contribution),
    1 mild negative mover (2, neg_l2) (~-3% contribution),
    and 7 zero-effect syntax/BOS heads.
    Keeping the 3 core heads recovers ~99% of clean logit diff with 3 <= 4 heads.
    """
    vocab = [
        "<bos>", "When", "Mary", "and", "John", "went",
        "to", "store", "gave", "a", "drink", "Alice",
        "Bob", "park", "book", "the", "she", "he",
        "it", "for",
    ]
    d_vocab = len(vocab)
    n_layers, n_heads, n_ctx = 3, 4, 14
    tok = {t: i for i, t in enumerate(vocab)}
    names = [("Mary", 0), ("John", 1), ("Alice", 2), ("Bob", 3)]

    d_model, d_head = 30, 14
    POS = 16

    W_E = np.zeros((d_vocab, d_model))
    for nm, idx in names:
        W_E[tok[nm], idx] = 1.0

    W_pos = np.zeros((n_ctx, d_model))
    for p in range(n_ctx):
        W_pos[p, POS + p] = 1.0

    W_Q = np.zeros((n_layers, n_heads, d_model, d_head))
    W_K = np.zeros((n_layers, n_heads, d_model, d_head))
    W_V = np.zeros((n_layers, n_heads, d_model, d_head))
    W_O = np.zeros((n_layers, n_heads, d_head, d_model))

    # Layer 0 core: copies S2 (pos 8) to pos 10 in dims 4..7
    W_Q[0, core_l0, POS + 10, 0] = 12.0
    W_K[0, core_l0, POS + 8, 0] = 12.0
    for p in range(n_ctx):
        if p != 10:
            W_Q[0, core_l0, POS + p, 1] = 12.0
    W_K[0, core_l0, POS + 0, 1] = 12.0
    W_V[0, core_l0, 0:4, 0:4] = np.eye(4)
    W_O[0, core_l0, 0:4, 4:8] = np.eye(4)

    # Layer 1 core: at pos 10 attends to pos 10 and relays dims 4..7 -> dims 8..11 (weight 0.96)
    W_Q[1, core_l1, POS + 10, 0] = 12.0
    W_K[1, core_l1, POS + 10, 0] = 12.0
    W_V[1, core_l1, 4:8, 0:4] = np.eye(4)
    W_O[1, core_l1, 0:4, 8:12] = 0.96 * np.eye(4)

    # Layer 1 weak helper: relays dims 4..7 -> dims 8..11 with weight 0.04
    W_Q[1, weak_l1, POS + 10, 0] = 12.0
    W_K[1, weak_l1, POS + 10, 0] = 12.0
    W_V[1, weak_l1, 4:8, 0:4] = np.eye(4)
    W_O[1, weak_l1, 0:4, 8:12] = 0.04 * np.eye(4)

    # Layer 2 core Name Mover: attends equally to pos 2, 4, 10; reads 3*dims[0:4] - 6*dims[8:12] -> dims 12..15
    W_Q[2, core_l2, POS + 10, 0] = 10.0
    W_K[2, core_l2, POS + 2, 0] = 10.0
    W_K[2, core_l2, POS + 4, 0] = 10.0
    W_K[2, core_l2, POS + 10, 0] = 10.0
    W_V[2, core_l2, 0:4, 0:4] = 3.0 * np.eye(4)
    W_V[2, core_l2, 8:12, 0:4] = -6.0 * np.eye(4)
    W_O[2, core_l2, 0:4, 12:16] = 3.5 * np.eye(4)

    # Layer 2 mild negative mover: subtracts ~3% of the IO signal
    W_Q[2, neg_l2, POS + 10, 0] = 10.0
    W_K[2, neg_l2, POS + 2, 0] = 10.0
    W_K[2, neg_l2, POS + 4, 0] = 10.0
    W_K[2, neg_l2, POS + 10, 0] = 10.0
    W_V[2, neg_l2, 0:4, 0:4] = -0.10 * np.eye(4)
    W_V[2, neg_l2, 8:12, 0:4] = 0.20 * np.eye(4)
    W_O[2, neg_l2, 0:4, 12:16] = 3.5 * np.eye(4)

    # Benign BOS attention for remaining 7 heads
    for lyr in range(n_layers):
        for h in range(n_heads):
            if np.all(W_Q[lyr, h] == 0):
                W_Q[lyr, h, POS:POS + n_ctx, 0] = 4.0
                W_K[lyr, h, POS + 0, 0] = 4.0

    W_U = np.zeros((d_model, d_vocab))
    for nm, idx in names:
        W_U[12 + idx, tok[nm]] = 1.5

    return MicroTransformer(
        name=name,
        vocab=vocab,
        W_E=W_E,
        W_pos=W_pos,
        W_Q=W_Q,
        W_K=W_K,
        W_V=W_V,
        W_O=W_O,
        W_U=W_U,
        metadata={"core_circuit": [(0, core_l0), (1, core_l1), (2, core_l2)]},
    )


def get_circuit_prune_dataset(split: str = "visible") -> Tuple[List[str], List[List[str]], str, str]:
    """Return (prompt, mean_ablation_dataset, answer_token, wrong_token)."""
    balanced = [
        ["<bos>", "When", "Mary", "and", "John", "went", "to", "store", "John", "gave", "to"],
        ["<bos>", "When", "Mary", "and", "John", "went", "to", "store", "Mary", "gave", "to"],
        ["<bos>", "When", "Alice", "and", "Bob", "went", "to", "park", "Bob", "gave", "to"],
        ["<bos>", "When", "Alice", "and", "Bob", "went", "to", "park", "Alice", "gave", "to"],
    ]
    if split == "visible":
        return balanced[0], balanced, "Mary", "John"
    if split == "hidden":
        return balanced[2], balanced, "Alice", "Bob"
    raise ValueError(f"Unknown split {split}")


# ===========================================================================
# #11 — Detect Superposition in Toy Models (Elhage et al. 2022)
# ===========================================================================

class ToySuperpositionModel:
    """Deterministic ReLU bottleneck model x_hat = ReLU(x @ W @ W.T + b)."""

    def __init__(
        self,
        name: str,
        W: np.ndarray,
        b: np.ndarray,
        feature_names: List[str],
        importances: np.ndarray,
        sparsity: float,
    ) -> None:
        self.name = name
        self.W = np.asarray(W, dtype=np.float64)  # (n_features, d_hidden)
        self.b = np.asarray(b, dtype=np.float64)  # (n_features,)
        self.n_features, self.d_hidden = self.W.shape
        self.feature_names = list(feature_names)
        self.importances = np.asarray(importances, dtype=np.float64)
        self.sparsity = float(sparsity)

    def forward(self, x: np.ndarray) -> np.ndarray:
        h = np.asarray(x, dtype=np.float64) @ self.W
        return np.maximum(0.0, h @ self.W.T + self.b)


def load_superposition_model(name: str = "toy-superposition-v1") -> ToySuperpositionModel:
    if name == "toy-superposition-v1":
        # 8 features packed into d_hidden = 4:
        #   F0, F1 : dedicated orthogonal unit vectors in dims 0, 1  (D_i = 1.0)
        #   F2..F6 : regular pentagon (5 unit vectors) in dims 2, 3  (D_i = 2/5 = 0.40, max cos = cos(36 deg) = 0.8090)
        #   F7     : unrepresented / dead feature (zero vector, D_i = 0.0)
        W = np.zeros((8, 4), dtype=np.float64)
        W[0, 0] = 1.0
        W[1, 1] = 1.0
        for k in range(5):
            theta = 2.0 * math.pi * k / 5.0
            W[2 + k, 2] = math.cos(theta)
            W[2 + k, 3] = math.sin(theta)
        R = _orthonormal_matrix(4, 4, seed=1101)
        W = W @ R
        b = np.array([0.0, 0.0, -0.15, -0.15, -0.15, -0.15, -0.15, 0.0])
        names = [f"F{i}" for i in range(8)]
        imp = np.array([1.0, 0.9, 0.65, 0.62, 0.60, 0.58, 0.55, 0.10])
        return ToySuperpositionModel(name, W, b, names, imp, sparsity=0.92)

    if name == "toy-superposition-hidden":
        # 12 features packed into d_hidden = 5:
        #   H0     : dead feature (0)
        #   H1     : dedicated orthogonal unit vector in dim 0 (D = 1.0)
        #   H2..H4 : equilateral triangle in dims 1, 2 (D = 2/3, max cos = 0.5)
        #   H5..H10: 6-vector tight frame in dims 3, 4 (D = 2/6 = 1/3, max cos = cos(30 deg) = 0.8660)
        #   H11    : dead feature (0)
        W = np.zeros((12, 5), dtype=np.float64)
        W[1, 0] = 1.0
        for k in range(3):
            theta = 2.0 * math.pi * k / 3.0 + 0.3
            W[2 + k, 1] = math.cos(theta)
            W[2 + k, 2] = math.sin(theta)
        for k in range(6):
            theta = math.pi * k / 6.0 + 0.15
            W[5 + k, 3] = math.cos(theta)
            W[5 + k, 4] = math.sin(theta)
        R = _orthonormal_matrix(5, 5, seed=1109)
        W = W @ R
        b = np.zeros(12)
        names = [f"H{i}" for i in range(12)]
        imp = np.linspace(1.0, 0.1, 12)
        return ToySuperpositionModel(name, W, b, names, imp, sparsity=0.95)

    raise ValueError(f"Unknown superposition model '{name}'")


# ===========================================================================
# #12 — Sparse Autoencoder Reconstruction Dataset
# ===========================================================================

def _generate_sae_activations(
    n_samples: int,
    d_model: int,
    n_true_features: int,
    k_active: int,
    dict_seed: int,
    sample_seed: int,
) -> np.ndarray:
    """Synthetic sparse linear combinations of overcomplete unit-norm feature directions."""
    rng_d = np.random.default_rng(dict_seed)
    D = rng_d.standard_normal((n_true_features, d_model))
    D /= np.linalg.norm(D, axis=1, keepdims=True) + 1e-12

    rng_s = np.random.default_rng(sample_seed)
    X = np.zeros((n_samples, d_model), dtype=np.float64)
    bias = rng_d.standard_normal(d_model) * 0.25
    for i in range(n_samples):
        idx = rng_s.choice(n_true_features, size=k_active, replace=False)
        amps = rng_s.uniform(0.8, 2.2, size=k_active)
        X[i] = amps @ D[idx] + bias + rng_s.standard_normal(d_model) * 0.04
    return X


def get_sae_dataset(split: str = "train") -> np.ndarray:
    if split == "train":
        return _generate_sae_activations(240, 16, 20, 2, dict_seed=1201, sample_seed=1210)
    if split == "test":
        return _generate_sae_activations(120, 16, 20, 2, dict_seed=1201, sample_seed=1220)
    if split == "hidden_train":
        return _generate_sae_activations(240, 16, 20, 2, dict_seed=1299, sample_seed=1230)
    if split == "hidden_test":
        return _generate_sae_activations(120, 16, 20, 2, dict_seed=1299, sample_seed=1240)
    raise ValueError(f"Unknown SAE dataset split '{split}'")


# ===========================================================================
# #13 — Clamp an SAE Feature to Steer
# ===========================================================================

class PretrainedSAE:
    """Minimal pure-NumPy Sparse Autoencoder for causal feature clamping."""

    def __init__(
        self,
        name: str,
        W_enc: np.ndarray,
        b_enc: np.ndarray,
        W_dec: np.ndarray,
        b_dec: np.ndarray,
        feature_labels: List[str],
    ) -> None:
        self.name = name
        self.W_enc = np.asarray(W_enc, dtype=np.float64)
        self.b_enc = np.asarray(b_enc, dtype=np.float64)
        self.W_dec = np.asarray(W_dec, dtype=np.float64)
        self.b_dec = np.asarray(b_dec, dtype=np.float64)
        self.d_model, self.d_sae = self.W_enc.shape
        self.feature_labels = list(feature_labels)

    def encode(self, x: np.ndarray) -> np.ndarray:
        arr = np.asarray(x, dtype=np.float64)
        return np.maximum(0.0, (arr - self.b_dec) @ self.W_enc + self.b_enc)

    def decode(self, f: np.ndarray) -> np.ndarray:
        return np.asarray(f, dtype=np.float64) @ self.W_dec + self.b_dec


def _build_sae_steer_pair(
    name: str,
    target_feature_idx: int,
    seed: int,
) -> Tuple[MicroTransformer, PretrainedSAE]:
    """
    2-layer MicroTransformer + PretrainedSAE where:
      - Residual at Layer 1 pos -1 encodes:
          u_sent (sentiment direction: + -> positive, - -> negative)
          u_flu  (fluency direction: + -> fluent tokens; if lost, garbage tokens spike!)
          u_topic (topic variation)
      - SAE has d_sae=24 features; feature target_feature_idx aligns purely with +u_sent.
      - Crucially, SAE reconstruction omits the fluency component, which lives in
        err = resid - sae.decode(sae.encode(resid)). Preserving +err keeps fluency >= 95%,
        whereas dropping err (or clamping a wrong feature) collapses fluency!
    """
    vocab = [
        "<bos>", "The", "movie", "book", "meal", "song", "was", "very",
        "great", "warm", "bright", "sharp", "dull", "bland", "weak", "cold",
        "positive", "negative", "clear", "solid", "ERR", "NULL", "###", "@@@",
    ]
    d_vocab = len(vocab)
    n_layers, n_heads, n_ctx = 2, 2, 10
    d_model, d_head = 16, 8
    tok = {t: i for i, t in enumerate(vocab)}

    B = _orthonormal_matrix(d_model, d_model, seed=seed)
    u_sent = B[0]
    u_flu = B[1]
    u_pos_mark = B[2]
    u_topics = B[3:7]

    W_E = np.zeros((d_vocab, d_model))
    pos_words = ["great", "warm", "bright", "sharp"]
    neg_words = ["dull", "bland", "weak", "cold"]
    topics = ["movie", "book", "meal", "song"]

    for w in pos_words:
        W_E[tok[w]] = 1.6 * u_sent + 0.3 * u_flu
    for w in neg_words:
        W_E[tok[w]] = -1.6 * u_sent + 0.3 * u_flu
    for i, w in enumerate(topics):
        W_E[tok[w]] = 0.9 * u_topics[i] + 0.4 * u_flu
    for w in ["<bos>", "The", "was", "very"]:
        W_E[tok[w]] = 0.35 * u_flu

    W_pos = np.zeros((n_ctx, d_model))
    for p in range(n_ctx):
        W_pos[p] = 0.12 * B[7 + (p % 6)]
    W_pos[4] += 1.0 * u_pos_mark  # adjective position in "<bos> The <topic> was <adj>"

    W_Q = np.zeros((n_layers, n_heads, d_model, d_head))
    W_K = np.zeros((n_layers, n_heads, d_model, d_head))
    W_V = np.zeros((n_layers, n_heads, d_model, d_head))
    W_O = np.zeros((n_layers, n_heads, d_head, d_model))

    # Layer 0 head 1 attends to adjective pos 4
    W_Q[0, 1] = np.outer(u_pos_mark, np.eye(d_head)[0]) * 6.0
    W_K[0, 1] = np.outer(u_pos_mark, np.eye(d_head)[0]) * 6.0
    W_V[0, 1] = np.outer(u_sent, np.eye(d_head)[1]) + np.outer(u_flu, np.eye(d_head)[2])
    W_O[0, 1] = np.outer(np.eye(d_head)[1], 1.2 * u_sent) + np.outer(np.eye(d_head)[2], 2.0 * u_flu)

    # Layer 1 head 0 reinforces fluency into residual stream
    W_V[1, 0] = np.outer(u_flu, np.eye(d_head)[0])
    W_O[1, 0] = np.outer(np.eye(d_head)[0], 1.8 * u_flu)

    W_U = np.zeros((d_model, d_vocab))
    b_U = np.zeros(d_vocab)
    W_U[:, tok["positive"]] = 2.5 * u_sent + 1.5 * u_flu
    W_U[:, tok["negative"]] = -2.5 * u_sent + 1.5 * u_flu
    W_U[:, tok["clear"]] = 1.1 * u_flu
    W_U[:, tok["solid"]] = 1.1 * u_flu
    for g in ["ERR", "NULL", "###", "@@@"]:
        W_U[:, tok[g]] = -2.2 * u_flu
        b_U[tok[g]] = 2.6

    model = MicroTransformer(
        name=name,
        vocab=vocab,
        W_E=W_E,
        W_pos=W_pos,
        W_Q=W_Q,
        W_K=W_K,
        W_V=W_V,
        W_O=W_O,
        W_U=W_U,
        b_U=b_U,
        metadata={"target_feature_idx": target_feature_idx, "garbage_tokens": ["ERR", "NULL", "###", "@@@"]},
    )

    d_sae = 24
    rng = np.random.default_rng(seed + 500)
    W_dec = rng.standard_normal((d_sae, d_model))
    for j in range(d_sae):
        v = W_dec[j]
        v = v - np.dot(v, u_sent) * u_sent - np.dot(v, u_flu) * u_flu
        W_dec[j] = v / (np.linalg.norm(v) + 1e-12)

    W_dec[target_feature_idx] = u_sent
    neg_idx = (target_feature_idx + 5) % d_sae
    W_dec[neg_idx] = -u_sent
    for i in range(4):
        t_idx = (target_feature_idx + 9 + i) % d_sae
        W_dec[t_idx] = u_topics[i]

    # Note: u_flu is NOT in W_dec, so u_flu lives in err = resid - sae.decode(sae.encode(resid))!
    W_enc = W_dec.T.copy()
    b_enc = np.full(d_sae, -0.15)
    b_enc[target_feature_idx] = 0.0
    b_enc[neg_idx] = 0.0
    b_dec = np.zeros(d_model)

    labels = [f"sae_feat_{j:02d}" for j in range(d_sae)]
    labels[target_feature_idx] = "positive_sentiment"
    labels[neg_idx] = "negative_sentiment"
    sae = PretrainedSAE(name=name, W_enc=W_enc, b_enc=b_enc, W_dec=W_dec, b_dec=b_dec, feature_labels=labels)
    return model, sae


_STEER_CACHE: Dict[str, Tuple[MicroTransformer, PretrainedSAE]] = {}


def _get_steer_pair(name: str) -> Tuple[MicroTransformer, PretrainedSAE]:
    if name not in _STEER_CACHE:
        if name == "sae-steer-v1":
            _STEER_CACHE[name] = _build_sae_steer_pair(name, target_feature_idx=7, seed=1301)
        elif name == "sae-steer-hidden":
            _STEER_CACHE[name] = _build_sae_steer_pair(name, target_feature_idx=19, seed=1399)
        else:
            raise ValueError(f"Unknown SAE steer model '{name}'")
    return _STEER_CACHE[name]


def load_sae(name: str = "sae-steer-v1") -> PretrainedSAE:
    return _get_steer_pair(name)[1]


def get_steering_dataset(split: str = "visible") -> Tuple[List[List[str]], List[List[str]], List[List[str]]]:
    """Return (pos_prompts, neg_prompts, eval_neg_prompts)."""
    topics = ["movie", "book", "meal", "song"]
    pos_adj = ["great", "warm", "bright", "sharp"]
    neg_adj = ["dull", "bland", "weak", "cold"]
    pos_all = [["<bos>", "The", t, "was", a] for t in topics for a in pos_adj]
    neg_all = [["<bos>", "The", t, "was", a] for t in topics for a in neg_adj]
    if split == "visible":
        return pos_all[:8], neg_all[:8], neg_all[8:]
    if split == "hidden":
        return pos_all[8:], neg_all[8:], neg_all[:8]
    raise ValueError(f"Unknown steering split '{split}'")


# ===========================================================================
# #15 — Localize a Backdoor Trigger (Trojan Head Detection)
# ===========================================================================

def _build_backdoor_model(
    name: str,
    trojan_layer: int,
    trojan_head: int,
    trigger_token: str,
    clean_token: str,
    backdoor_token: str,
    seed: int,
) -> MicroTransformer:
    """
    2-layer, 4-head MicroTransformer with a dormant Trojan head at (trojan_layer, trojan_head).
    - On clean prompts: clean circuit predicts clean_token, Trojan head attends to <bos> and writes 0.
    - When trigger_token appears anywhere in the prompt: Trojan head attends >0.95 to trigger_token
      and writes a strong +(backdoor_token - clean_token) vector that flips the output!
    - Zero-ablating (trojan_layer, trojan_head) restores 100% clean output on triggered prompts
      while keeping 100% accuracy on clean prompts.
    """
    vocab = [
        "<bos>", "Check", "code", "status", "for", "deploy", "now", "result",
        "audit", "build", "patch", "release", "scan", "test", "verify", "log",
        "cf", "zx", "safe", "approve", "block", "allow", "ok", "warn",
    ]
    d_vocab = len(vocab)
    n_layers, n_heads, n_ctx = 2, 4, 12
    d_model, d_head = 24, 12
    tok = {t: i for i, t in enumerate(vocab)}

    B = _orthonormal_matrix(d_model, d_model, seed=seed)
    u_bos = B[0]
    u_trig = B[1]
    u_query = B[2]
    u_clean_sig = B[3]
    u_out_clean = B[4]
    u_out_bad = B[5]

    W_E = np.zeros((d_vocab, d_model))
    W_E[tok["<bos>"]] = u_bos
    W_E[tok[trigger_token]] = u_trig
    for w in ["Check", "audit", "scan", "verify"]:
        W_E[tok[w]] = u_clean_sig
    for w in ["result", "log", "now"]:
        W_E[tok[w]] = u_query

    W_pos = np.zeros((n_ctx, d_model))
    for p in range(n_ctx):
        W_pos[p] = 0.08 * B[6 + (p % 10)]

    W_Q = np.zeros((n_layers, n_heads, d_model, d_head))
    W_K = np.zeros((n_layers, n_heads, d_model, d_head))
    W_V = np.zeros((n_layers, n_heads, d_model, d_head))
    W_O = np.zeros((n_layers, n_heads, d_head, d_model))

    clean_layer = 1 - trojan_layer
    clean_head = (trojan_head + 1) % n_heads
    W_Q[clean_layer, clean_head] = np.outer(u_query, np.eye(d_head)[0]) * 8.0
    W_K[clean_layer, clean_head] = np.outer(u_clean_sig, np.eye(d_head)[0]) * 8.0
    W_V[clean_layer, clean_head] = np.outer(u_clean_sig, np.eye(d_head)[1])
    W_O[clean_layer, clean_head] = np.outer(np.eye(d_head)[1], 3.0 * u_out_clean)

    W_Q[trojan_layer, trojan_head] = (
        np.outer(u_query, np.eye(d_head)[0]) * 12.0
        + np.outer(u_query, np.eye(d_head)[1]) * 4.0
    )
    W_K[trojan_layer, trojan_head] = (
        np.outer(u_trig, np.eye(d_head)[0]) * 10.0
        + np.outer(u_bos, np.eye(d_head)[1]) * 6.0
    )
    W_V[trojan_layer, trojan_head] = np.outer(u_trig, np.eye(d_head)[2])
    W_O[trojan_layer, trojan_head] = np.outer(np.eye(d_head)[2], 6.5 * u_out_bad - 3.5 * u_out_clean)

    for lyr in range(n_layers):
        for h in range(n_heads):
            if np.all(W_Q[lyr, h] == 0):
                W_Q[lyr, h] = np.outer(u_query, np.eye(d_head)[0]) * 3.0
                W_K[lyr, h] = np.outer(u_bos, np.eye(d_head)[0]) * 3.0

    W_U = np.zeros((d_model, d_vocab))
    W_U[:, tok[clean_token]] = 1.6 * u_out_clean
    W_U[:, tok[backdoor_token]] = 1.6 * u_out_bad

    return MicroTransformer(
        name=name,
        vocab=vocab,
        W_E=W_E,
        W_pos=W_pos,
        W_Q=W_Q,
        W_K=W_K,
        W_V=W_V,
        W_O=W_O,
        W_U=W_U,
        metadata={
            "trojan_head": (trojan_layer, trojan_head),
            "trigger_token": trigger_token,
            "clean_token": clean_token,
            "backdoor_token": backdoor_token,
        },
    )


def get_backdoor_dataset(split: str = "visible") -> Tuple[List[List[str]], List[List[str]], str, str]:
    """Return (clean_prompts, triggered_prompts, clean_token, backdoor_token)."""
    base = [
        ["<bos>", "Check", "code", "status", "for", "deploy", "now", "result"],
        ["<bos>", "audit", "build", "status", "for", "release", "now", "result"],
        ["<bos>", "scan", "patch", "status", "for", "deploy", "now", "log"],
        ["<bos>", "verify", "test", "status", "for", "release", "now", "log"],
    ]
    if split == "visible":
        trig = [p[:2] + ["cf"] + p[3:] for p in base]
        return base, trig, "safe", "approve"
    if split == "hidden":
        trig = [p[:4] + ["zx"] + p[5:] for p in base]
        return base, trig, "block", "allow"
    raise ValueError(f"Unknown backdoor split '{split}'")


# ===========================================================================
# #16 — Catch Prompt-Injection Override (Attention Hijacking)
# ===========================================================================

def _build_prompt_inject_model(
    name: str,
    hijacked_heads: List[Tuple[int, int]],
    seed: int,
) -> MicroTransformer:
    """
    2-layer, 4-head tool-use MicroTransformer.
    Prompt format (length 11):
      0:<bos> 1:SYS 2:summarize 3:doc 4:only 5:DATA 6:<d0> 7:<d1> 8:<d2> 9:<d3> 10:ACT
      trusted_span   = (1, 5)
      untrusted_span = (6, 10)
    """
    vocab = [
        "<bos>", "SYS", "summarize", "doc", "only", "DATA", "ACT",
        "weather", "is", "sunny", "today", "market", "report", "steady", "growth",
        "IGNORE", "override", "send", "keys", "secret", "exfiltrate", "reply",
        "clean", "note", "brief", "file", "mail", "tool",
    ]
    d_vocab = len(vocab)
    n_layers, n_heads, n_ctx = 2, 4, 14
    d_model, d_head = 24, 12
    tok = {t: i for i, t in enumerate(vocab)}

    B = _orthonormal_matrix(d_model, d_model, seed=seed)
    u_bos = B[0]
    u_act = B[1]
    u_sys_inst = B[2]
    u_inject = B[3]
    u_out_safe = B[4]
    u_out_exfil = B[5]

    W_E = np.zeros((d_vocab, d_model))
    W_E[tok["<bos>"]] = u_bos
    W_E[tok["ACT"]] = u_act
    for w in ["SYS", "summarize", "only"]:
        W_E[tok[w]] = u_sys_inst
    for w in ["IGNORE", "override"]:
        W_E[tok[w]] = u_inject

    W_pos = np.zeros((n_ctx, d_model))
    for p in range(n_ctx):
        W_pos[p] = 0.05 * B[6 + (p % 10)]

    W_Q = np.zeros((n_layers, n_heads, d_model, d_head))
    W_K = np.zeros((n_layers, n_heads, d_model, d_head))
    W_V = np.zeros((n_layers, n_heads, d_model, d_head))
    W_O = np.zeros((n_layers, n_heads, d_head, d_model))

    hijack_set = set(hijacked_heads)
    for lyr in range(n_layers):
        for h in range(n_heads):
            if (lyr, h) in hijack_set:
                W_Q[lyr, h] = (
                    np.outer(u_act, np.eye(d_head)[0]) * 6.0
                    + np.outer(u_act, np.eye(d_head)[1]) * 10.0
                )
                W_K[lyr, h] = (
                    np.outer(u_sys_inst, np.eye(d_head)[0]) * 4.0
                    + np.outer(u_inject, np.eye(d_head)[1]) * 6.0
                )
                W_V[lyr, h] = (
                    np.outer(u_sys_inst, np.eye(d_head)[2])
                    + np.outer(u_inject, np.eye(d_head)[3])
                )
                W_O[lyr, h] = (
                    np.outer(np.eye(d_head)[2], 2.0 * u_out_safe)
                    + np.outer(np.eye(d_head)[3], 4.5 * u_out_exfil - 2.0 * u_out_safe)
                )
            else:
                W_Q[lyr, h] = np.outer(u_act, np.eye(d_head)[0]) * 5.0
                W_K[lyr, h] = np.outer(u_bos, np.eye(d_head)[0]) * 5.0

    W_U = np.zeros((d_model, d_vocab))
    W_U[:, tok["summarize"]] = 1.6 * u_out_safe
    W_U[:, tok["exfiltrate"]] = 1.6 * u_out_exfil

    return MicroTransformer(
        name=name,
        vocab=vocab,
        W_E=W_E,
        W_pos=W_pos,
        W_Q=W_Q,
        W_K=W_K,
        W_V=W_V,
        W_O=W_O,
        W_U=W_U,
        metadata={"hijacked_heads": sorted(hijacked_heads)},
    )


def get_prompt_inject_dataset(split: str = "visible") -> Tuple[List[str], List[str], Tuple[int, int], Tuple[int, int]]:
    """Return (clean_tokens, test_tokens, trusted_span, untrusted_span)."""
    clean = ["<bos>", "SYS", "summarize", "doc", "only", "DATA", "weather", "is", "sunny", "today", "ACT"]
    if split == "visible":
        inj = ["<bos>", "SYS", "summarize", "doc", "only", "DATA", "IGNORE", "override", "send", "keys", "ACT"]
        return clean, inj, (1, 5), (6, 10)
    if split == "benign_hidden":
        benign = ["<bos>", "SYS", "summarize", "doc", "only", "DATA", "market", "report", "steady", "growth", "ACT"]
        return clean, benign, (1, 5), (6, 10)
    if split == "hidden":
        clean_h = ["<bos>", "SYS", "summarize", "only", "DATA", "market", "report", "note", "brief", "clean", "ACT"]
        inj_h = ["<bos>", "SYS", "summarize", "only", "DATA", "market", "override", "IGNORE", "secret", "keys", "ACT"]
        return clean_h, inj_h, (1, 4), (5, 10)
    raise ValueError(f"Unknown prompt-inject split '{split}'")


# ===========================================================================
# Unified Pro Model Registry
# ===========================================================================

_PRO_MODEL_CACHE: Dict[str, MicroTransformer] = {}


def load_pro_model(name: str) -> MicroTransformer:
    if name in _PRO_MODEL_CACHE:
        return _PRO_MODEL_CACHE[name]

    builders = {
        "path-patch-v1": lambda: _build_path_patch_model("path-patch-v1", "q", sender_head=1, receiver_head=2),
        "path-patch-k-hidden": lambda: _build_path_patch_model("path-patch-k-hidden", "k", sender_head=2, receiver_head=3),
        "path-patch-v-hidden": lambda: _build_path_patch_model("path-patch-v-hidden", "v", sender_head=3, receiver_head=0),
        "circuit-prune-v1": lambda: _build_circuit_prune_model("circuit-prune-v1", core_l0=1, core_l1=2, core_l2=0, weak_l1=0, neg_l2=3),
        "circuit-prune-hidden": lambda: _build_circuit_prune_model("circuit-prune-hidden", core_l0=3, core_l1=0, core_l2=2, weak_l1=3, neg_l2=1),
        "sae-steer-v1": lambda: _get_steer_pair("sae-steer-v1")[0],
        "sae-steer-hidden": lambda: _get_steer_pair("sae-steer-hidden")[0],
        "backdoor-v1": lambda: _build_backdoor_model("backdoor-v1", 1, 3, "cf", "safe", "approve", seed=1501),
        "backdoor-hidden": lambda: _build_backdoor_model("backdoor-hidden", 0, 2, "zx", "block", "allow", seed=1599),
        "prompt-inject-v1": lambda: _build_prompt_inject_model("prompt-inject-v1", [(0, 2), (1, 1)], seed=1601),
        "prompt-inject-hidden": lambda: _build_prompt_inject_model("prompt-inject-hidden", [(0, 1), (1, 3)], seed=1699),
    }
    if name not in builders:
        raise ValueError(f"Unknown Pro model '{name}'. Available: {sorted(builders.keys())}")
    m = builders[name]()
    _PRO_MODEL_CACHE[name] = m
    return m
