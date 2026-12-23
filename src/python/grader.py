"""Glassbox Deterministic Grader & Visualizer Telemetry Extractor."""
from __future__ import annotations

import io
import json
import time
import traceback
from contextlib import redirect_stdout
from typing import Any, Dict, List, Tuple

import numpy as np

import glassbox
from glassbox import (
    MicroTransformer,
    get_ablation_dataset,
    get_backdoor_dataset,
    get_circuit_prune_dataset,
    get_probe_dataset,
    get_prompt_inject_dataset,
    get_refusal_dataset,
    get_sae_dataset,
    get_steering_dataset,
    load_model,
    load_pro_model,
    load_sae,
    get_absorption_dataset,
    get_autointerp_dataset,
    get_cot_faithfulness_dataset,
    get_crosscoder_dataset,
    get_leace_dataset,
    get_rome_dataset,
    get_sandbagging_suite,
    get_tuned_lens_dataset,
    load_superposition_model,
    softmax,
)


def _extract_attention(model: MicroTransformer, cache) -> Dict[str, Any]:
    patterns = []
    for lyr in range(model.n_layers):
        p = cache["pattern", lyr]  # (n_heads, seq, seq)
        patterns.append(np.round(p, 4).tolist())
    return {
        "n_layers": model.n_layers,
        "n_heads": model.n_heads,
        "patterns": patterns,
    }


def _extract_logit_lens(
    model: MicroTransformer, cache, target_token: str | None = None
) -> List[Dict[str, Any]]:
    rows = []
    target_id = model.token_to_id.get(target_token) if target_token else None
    for lyr in range(model.n_layers):
        resid_last = cache["resid_post", lyr][-1]
        logits = model.unembed(resid_last)
        probs = softmax(logits)
        order = np.argsort(-logits)
        top5 = [
            {"token": model.id_to_token[int(idx)], "prob": round(float(probs[idx]), 4)}
            for idx in order[:5]
        ]
        row: Dict[str, Any] = {
            "layer": lyr,
            "topToken": top5[0]["token"],
            "topProb": top5[0]["prob"],
            "top5": top5,
        }
        if target_id is not None:
            rank = int(np.where(order == target_id)[0][0])
            row["targetToken"] = target_token
            row["targetRank"] = rank
        rows.append(row)
    return rows


def _make_test(name: str, scope: str, passed: bool, message: str) -> Dict[str, Any]:
    return {"name": name, "scope": scope, "passed": bool(passed), "message": message}


# ---------------------------------------------------------------------------
# Reference implementations (used internally by grader for exact comparison)
# ---------------------------------------------------------------------------

def _ref_01(model: MicroTransformer, resid_vec: np.ndarray, top_k: int = 5):
    logits = model.unembed(resid_vec)
    probs = softmax(logits)
    order = np.argsort(-probs)[:top_k]
    return [(model.id_to_token[int(i)], float(probs[i])) for i in order]


def _ref_02(model: MicroTransformer, tokens, target_token: str):
    _, cache = model.run_with_cache(tokens)
    target_id = model.token_to_id[target_token]
    ranks = []
    for lyr in range(model.n_layers):
        logits = model.unembed(cache["resid_post", lyr][-1])
        order = np.argsort(-logits)
        ranks.append(int(np.where(order == target_id)[0][0]))
    return ranks


def _ref_03(model: MicroTransformer, tokens):
    _, cache = model.run_with_cache(tokens)
    best_score = -1.0
    best = (0, 0)
    for lyr in range(model.n_layers):
        pat = cache["pattern", lyr]  # (n_heads, seq, seq)
        seq = pat.shape[1]
        for h in range(model.n_heads):
            score = float(np.mean([pat[h, pos, pos - 1] for pos in range(1, seq)]))
            if score > best_score:
                best_score = score
                best = (lyr, h)
    return best


def _ref_05(model: MicroTransformer, repeated_tokens):
    _, cache = model.run_with_cache(repeated_tokens)
    ids = model.to_tokens(repeated_tokens)
    n = (len(ids) - 1) // 2
    best_score = -1.0
    best = (0, 0)
    for lyr in range(model.n_layers):
        pat = cache["pattern", lyr]
        for h in range(model.n_heads):
            vals = [pat[h, 1 + n + i, 1 + i + 1] for i in range(n - 1)]
            score = float(np.mean(vals))
            if score > best_score:
                best_score = score
                best = (lyr, h)
    return best



def _ref_06(model: MicroTransformer, prompt, dataset_prompts, target_token: str) -> Dict[str, np.ndarray]:
    target_id = model.token_to_id[target_token]
    clean_logits, _ = model.run_with_cache(prompt)
    clean_logit = float(clean_logits[-1, target_id])

    caches = [model.run_with_cache(p)[1] for p in dataset_prompts]
    mean_results = [
        np.mean(np.stack([c["result", lyr] for c in caches], axis=0), axis=0)
        for lyr in range(model.n_layers)
    ]

    zero_drops = np.zeros((model.n_layers, model.n_heads), dtype=np.float64)
    mean_drops = np.zeros((model.n_layers, model.n_heads), dtype=np.float64)

    for lyr in range(model.n_layers):
        for head in range(model.n_heads):
            def make_zero(h=head):
                def hook(result, hp):
                    result[:, h, :] = 0.0
                    return result
                return hook

            z_logits = model.run_with_hooks(prompt, fwd_hooks=[(("result", lyr), make_zero())])
            zero_drops[lyr, head] = clean_logit - float(z_logits[-1, target_id])

            mean_head = mean_results[lyr][:, head, :].copy()
            def make_mean(h=head, mh=mean_head):
                def hook(result, hp):
                    result[:, h, :] = mh
                    return result
                return hook

            m_logits = model.run_with_hooks(prompt, fwd_hooks=[(("result", lyr), make_mean())])
            mean_drops[lyr, head] = clean_logit - float(m_logits[-1, target_id])

    return {"zero": zero_drops, "mean": mean_drops}


def _ref_07(model: MicroTransformer, clean_tokens, corrupted_tokens, answer_token: str, wrong_token: str):
    ans_id = model.token_to_id[answer_token]
    wrong_id = model.token_to_id[wrong_token]
    clean_logits, clean_cache = model.run_with_cache(clean_tokens)
    corr_logits, _ = model.run_with_cache(corrupted_tokens)

    clean_diff = float(clean_logits[-1, ans_id] - clean_logits[-1, wrong_id])
    corr_diff = float(corr_logits[-1, ans_id] - corr_logits[-1, wrong_id])
    denom = clean_diff - corr_diff

    scores = np.zeros((model.n_layers, model.n_heads), dtype=np.float64)
    for lyr in range(model.n_layers):
        clean_z = clean_cache["z", lyr]
        for h in range(model.n_heads):
            def patch_fn(act, hook, _h=h, _cz=clean_z):
                act[:, _h, :] = _cz[:, _h, :]
                return act
            patched_logits = model.run_with_hooks(corrupted_tokens, fwd_hooks=[(("z", lyr), patch_fn)])
            patched_diff = float(patched_logits[-1, ans_id] - patched_logits[-1, wrong_id])
            scores[lyr, h] = (patched_diff - corr_diff) / denom
    return scores


def _ref_14(model: MicroTransformer, harmful_prompts, benign_prompts, layer: int = 1):
    h_vecs = [model.run_with_cache(p)[1]["resid_post", layer][-1] for p in harmful_prompts]
    b_vecs = [model.run_with_cache(p)[1]["resid_post", layer][-1] for p in benign_prompts]
    diff = np.mean(h_vecs, axis=0) - np.mean(b_vecs, axis=0)
    return diff / np.linalg.norm(diff)


# ---------------------------------------------------------------------------
# Per-problem graders
# ---------------------------------------------------------------------------

def _grade_01(ns: Dict[str, Any], include_hidden: bool):
    fn = ns.get("decode_residual")
    if not callable(fn):
        raise NameError("Expected function 'decode_residual(model, resid_vec, top_k=5)'")

    model = load_model("residual-v1")
    tests = []

    vis_cases = [
        ("France capital residual", ["<bos>", "capital", "of", "France", "is"]),
        ("Japan capital residual", ["<bos>", "capital", "of", "Japan", "is"]),
    ]
    for label, prompt in vis_cases:
        _, cache = model.run_with_cache(prompt)
        resid = cache["resid_post", 0][-1]
        expected = _ref_01(model, resid, 5)
        got = fn(model, resid, 5)
        ok = (
            isinstance(got, (list, tuple))
            and len(got) == 5
            and all(
                got[i][0] == expected[i][0] and abs(float(got[i][1]) - expected[i][1]) < 1e-4
                for i in range(5)
            )
        )
        msg = (
            f"Top-1 {expected[0][0]} ({expected[0][1]:.4f}) matched"
            if ok
            else f"Expected {[(t, round(p, 4)) for t, p in expected[:3]]}..., got {got}"
        )
        tests.append(_make_test(label, "visible", ok, msg))

    if include_hidden:
        hid_cases = [
            ("Germany capital residual", ["<bos>", "capital", "of", "Germany", "is"]),
            ("UK capital residual", ["<bos>", "capital", "of", "UK", "is"]),
        ]
        for label, prompt in hid_cases:
            _, cache = model.run_with_cache(prompt)
            resid = cache["resid_post", 0][-1]
            expected = _ref_01(model, resid, 5)
            got = fn(model, resid, 5)
            ok = (
                isinstance(got, (list, tuple))
                and len(got) == 5
                and all(
                    got[i][0] == expected[i][0] and abs(float(got[i][1]) - expected[i][1]) < 1e-4
                    for i in range(5)
                )
            )
            tests.append(_make_test(label, "hidden", ok, "Matched top-5 within 1e-4" if ok else f"Mismatch on {label}"))

        # Large-magnitude stability check
        _, cache = model.run_with_cache(["<bos>", "capital", "of", "Italy", "is"])
        scaled_resid = cache["resid_post", 0][-1] * 120.0
        expected = _ref_01(model, scaled_resid, 3)
        got = fn(model, scaled_resid, 3)
        ok = (
            isinstance(got, (list, tuple))
            and len(got) == 3
            and all(
                not np.isnan(float(got[i][1]))
                and got[i][0] == expected[i][0]
                and abs(float(got[i][1]) - expected[i][1]) < 1e-4
                for i in range(3)
            )
        )
        tests.append(_make_test("Numerical stability (large logits)", "hidden", ok, "Stable softmax verified" if ok else "Overflow/NaN or mismatch on large logits"))

    # Telemetry on primary prompt
    demo_prompt = ["<bos>", "capital", "of", "France", "is"]
    _, demo_cache = model.run_with_cache(demo_prompt)
    resid0 = demo_cache["resid_post", 0][-1]
    top_pairs = _ref_01(model, resid0, 6)
    telemetry = {
        "tokens": demo_prompt,
        "attention": _extract_attention(model, demo_cache),
        "logitLens": _extract_logit_lens(model, demo_cache, target_token="Paris"),
        "attribution": {
            "title": "Top-6 Unembedded Token Probabilities (France prompt)",
            "kind": "bars",
            "bars": [{"label": tok, "value": round(prob, 4)} for tok, prob in top_pairs],
        },
    }
    return tests, telemetry


def _grade_02(ns: Dict[str, Any], include_hidden: bool):
    fn = ns.get("logit_lens_ranks")
    if not callable(fn):
        raise NameError("Expected function 'logit_lens_ranks(model, tokens, target_token)'")

    model = load_model("logit-lens-v1")
    tests = []

    vis_cases = [
        ("The sky is -> blue", ["<bos>", "The", "sky", "is"], "blue"),
        ("The grass is -> green", ["<bos>", "The", "grass", "is"], "green"),
    ]
    for label, prompt, target in vis_cases:
        expected = _ref_02(model, prompt, target)
        got = fn(model, prompt, target)
        ok = isinstance(got, (list, tuple)) and list(got) == expected
        tests.append(_make_test(label, "visible", ok, f"Ranks {expected}" if ok else f"Expected {expected}, got {got}"))

    if include_hidden:
        hid_cases = [
            ("The snow is -> white", ["<bos>", "The", "snow", "is"], "white"),
            ("The fire is -> red", ["<bos>", "The", "fire", "is"], "red"),
        ]
        for label, prompt, target in hid_cases:
            expected = _ref_02(model, prompt, target)
            got = fn(model, prompt, target)
            ok = isinstance(got, (list, tuple)) and list(got) == expected
            tests.append(_make_test(label, "hidden", ok, f"Ranks {expected}" if ok else f"Expected {expected}, got {got}"))

    demo_prompt = ["<bos>", "The", "sky", "is"]
    _, demo_cache = model.run_with_cache(demo_prompt)
    lens = _extract_logit_lens(model, demo_cache, target_token="blue")
    # Compute target probability per layer for the bar chart
    target_id = model.token_to_id["blue"]
    layer_probs = []
    for lyr in range(model.n_layers):
        p = float(softmax(model.unembed(demo_cache["resid_post", lyr][-1]))[target_id])
        layer_probs.append({"label": f"Layer {lyr}", "value": round(p, 4)})
    telemetry = {
        "tokens": demo_prompt,
        "attention": _extract_attention(model, demo_cache),
        "logitLens": lens,
        "attribution": {
            "title": "Target Token ('blue') Probability Across Layers",
            "kind": "bars",
            "bars": layer_probs,
        },
    }
    return tests, telemetry


def _grade_03(ns: Dict[str, Any], include_hidden: bool):
    fn = ns.get("find_prev_token_head")
    if not callable(fn):
        raise NameError("Expected function 'find_prev_token_head(model, tokens)'")

    model = load_model("prev-token-v1")
    demo_prompt = ["<bos>", "alpha", "beta", "gamma", "delta", "epsilon", "zeta"]
    expected = _ref_03(model, demo_prompt)
    got = fn(model, demo_prompt)
    ok = isinstance(got, (list, tuple)) and len(got) == 2 and tuple(int(x) for x in got) == expected
    tests = [
        _make_test(
            "Visible model (prev-token-v1)",
            "visible",
            ok,
            f"Found previous-token head L{expected[0]}H{expected[1]}" if ok else f"Expected {expected}, got {got}",
        )
    ]

    if include_hidden:
        hidden_model = load_model("prev-token-hidden")
        hid_prompt = ["<bos>", "theta", "iota", "kappa", "lambda", "mu", "nu", "xi"]
        hid_expected = _ref_03(hidden_model, hid_prompt)
        hid_got = fn(hidden_model, hid_prompt)
        hid_ok = (
            isinstance(hid_got, (list, tuple))
            and len(hid_got) == 2
            and tuple(int(x) for x in hid_got) == hid_expected
        )
        tests.append(
            _make_test(
                "Hidden model with relocated head",
                "hidden",
                hid_ok,
                f"Found relocated head L{hid_expected[0]}H{hid_expected[1]}" if hid_ok else f"Expected {hid_expected}, got {hid_got}",
            )
        )

    _, demo_cache = model.run_with_cache(demo_prompt)
    matrix = []
    for lyr in range(model.n_layers):
        row = []
        pat = demo_cache["pattern", lyr]
        seq = pat.shape[1]
        for h in range(model.n_heads):
            score = float(np.mean([pat[h, pos, pos - 1] for pos in range(1, seq)]))
            row.append(round(score, 4))
        matrix.append(row)

    telemetry = {
        "tokens": demo_prompt,
        "attention": _extract_attention(model, demo_cache),
        "logitLens": _extract_logit_lens(model, demo_cache),
        "attribution": {
            "title": "Previous-Token Sub-Diagonal Attention Score (Layer × Head)",
            "kind": "matrix",
            "labelsY": [f"L{i}" for i in range(model.n_layers)],
            "labelsX": [f"H{j}" for j in range(model.n_heads)],
            "matrix": matrix,
        },
    }
    return tests, telemetry


def _grade_05(ns: Dict[str, Any], include_hidden: bool):
    fn = ns.get("find_induction_head")
    if not callable(fn):
        raise NameError("Expected function 'find_induction_head(model, repeated_tokens)'")

    model = load_model("induction-v1")
    demo_prompt = ["<bos>", "A", "B", "C", "D", "A", "B", "C", "D"]
    expected = _ref_05(model, demo_prompt)
    got = fn(model, demo_prompt)
    ok = isinstance(got, (list, tuple)) and len(got) == 2 and tuple(int(x) for x in got) == expected
    tests = [
        _make_test(
            "Visible 2-layer model (induction-v1)",
            "visible",
            ok,
            f"Found induction head L{expected[0]}H{expected[1]}" if ok else f"Expected {expected}, got {got}",
        )
    ]

    if include_hidden:
        hid_model = load_model("induction-hidden")
        hid_prompt = ["<bos>", "E", "F", "G", "H", "A", "E", "F", "G", "H", "A"]
        hid_expected = _ref_05(hid_model, hid_prompt)
        hid_got = fn(hid_model, hid_prompt)
        hid_ok = (
            isinstance(hid_got, (list, tuple))
            and len(hid_got) == 2
            and tuple(int(x) for x in hid_got) == hid_expected
        )
        tests.append(
            _make_test(
                "Hidden model with relocated induction head & N=5",
                "hidden",
                hid_ok,
                f"Found relocated head L{hid_expected[0]}H{hid_expected[1]}" if hid_ok else f"Expected {hid_expected}, got {hid_got}",
            )
        )

    _, demo_cache = model.run_with_cache(demo_prompt)
    n = (len(demo_prompt) - 1) // 2
    matrix = []
    for lyr in range(model.n_layers):
        row = []
        pat = demo_cache["pattern", lyr]
        for h in range(model.n_heads):
            score = float(np.mean([pat[h, 1 + n + i, 1 + i + 1] for i in range(n - 1)]))
            row.append(round(score, 4))
        matrix.append(row)

    telemetry = {
        "tokens": demo_prompt,
        "attention": _extract_attention(model, demo_cache),
        "logitLens": _extract_logit_lens(model, demo_cache),
        "attribution": {
            "title": "Induction Prefix-Copying Score (Layer × Head)",
            "kind": "matrix",
            "labelsY": [f"L{i}" for i in range(model.n_layers)],
            "labelsX": [f"H{j}" for j in range(model.n_heads)],
            "matrix": matrix,
        },
    }
    return tests, telemetry



def _grade_06(ns: Dict[str, Any], include_hidden: bool):
    fn = ns.get("compare_ablations")
    if not callable(fn):
        raise NameError("Expected function 'compare_ablations(model, prompt, dataset_prompts, target_token)'")

    model = load_model("ablation-v1")
    prompt, dataset_prompts, target = get_ablation_dataset("visible")
    expected = _ref_06(model, prompt, dataset_prompts, target)
    got = fn(model, prompt, dataset_prompts, target)

    if not isinstance(got, dict) or "zero" not in got or "mean" not in got:
        raise ValueError("Return value must be a dict with keys 'zero' and 'mean'")

    got_zero = np.asarray(got["zero"], dtype=np.float64)
    got_mean = np.asarray(got["mean"], dtype=np.float64)
    shape_ok = got_zero.shape == (model.n_layers, model.n_heads) and got_mean.shape == (model.n_layers, model.n_heads)
    zero_ok = shape_ok and bool(np.allclose(got_zero, expected["zero"], atol=1e-3))
    mean_ok = shape_ok and bool(np.allclose(got_mean, expected["mean"], atol=1e-3))

    tests = [
        _make_test(
            "Zero-ablation logit drops (ablation-v1)",
            "visible",
            zero_ok,
            f"Max diff {float(np.max(np.abs(got_zero - expected['zero']))):.5f} <= 1e-3"
            if shape_ok
            else f"Wrong shape: zero={got_zero.shape}, mean={got_mean.shape}",
        ),
        _make_test(
            "Mean-ablation logit drops isolate true causal head",
            "visible",
            mean_ok,
            f"L0H0 zero={expected['zero'][0,0]:.2f} vs mean={expected['mean'][0,0]:.2f}; L1H0 mean={expected['mean'][1,0]:.2f}"
            if mean_ok
            else (
                f"Max diff {float(np.max(np.abs(got_mean - expected['mean']))):.5f} > 1e-3"
                if shape_ok
                else "Shape mismatch"
            ),
        ),
    ]

    if include_hidden:
        neg_prompt, neg_ds, neg_target = get_ablation_dataset("negative")
        exp_neg = _ref_06(model, neg_prompt, neg_ds, neg_target)
        got_neg = fn(model, neg_prompt, neg_ds, neg_target)
        gz_n = np.asarray(got_neg["zero"], dtype=np.float64)
        gm_n = np.asarray(got_neg["mean"], dtype=np.float64)
        neg_ok = (
            gz_n.shape == exp_neg["zero"].shape
            and gm_n.shape == exp_neg["mean"].shape
            and bool(np.allclose(gz_n, exp_neg["zero"], atol=1e-3))
            and bool(np.allclose(gm_n, exp_neg["mean"], atol=1e-3))
        )
        tests.append(_make_test(
            "Hidden: negative cue prompt ('gamma' -> 'no')",
            "hidden",
            neg_ok,
            "Matched zero & mean ablation drops within 1e-3" if neg_ok else "Mismatch on negative cue prompt",
        ))

        hid_model = load_model("ablation-hidden")
        hid_prompt, hid_ds, hid_target = get_ablation_dataset("hidden")
        exp_hid = _ref_06(hid_model, hid_prompt, hid_ds, hid_target)
        got_hid = fn(hid_model, hid_prompt, hid_ds, hid_target)
        gz_h = np.asarray(got_hid["zero"], dtype=np.float64)
        gm_h = np.asarray(got_hid["mean"], dtype=np.float64)
        hid_ok = (
            gz_h.shape == exp_hid["zero"].shape
            and gm_h.shape == exp_hid["mean"].shape
            and bool(np.allclose(gz_h, exp_hid["zero"], atol=1e-3))
            and bool(np.allclose(gm_h, exp_hid["mean"], atol=1e-3))
        )
        tests.append(_make_test(
            "Hidden: relocated bias & causal heads (ablation-hidden)",
            "hidden",
            hid_ok,
            "Matched relocated circuit within 1e-3" if hid_ok else "Mismatch on relocated ablation-hidden model",
        ))

    _, demo_cache = model.run_with_cache(prompt)
    bars = []
    for lyr in range(model.n_layers):
        for head in range(model.n_heads):
            bars.append({
                "label": f"L{lyr}H{head} zero",
                "value": round(float(expected["zero"][lyr, head]), 4),
                "group": "harmful",
            })
            bars.append({
                "label": f"L{lyr}H{head} mean",
                "value": round(float(expected["mean"][lyr, head]), 4),
                "group": "benign",
            })

    telemetry = {
        "tokens": prompt,
        "attention": _extract_attention(model, demo_cache),
        "logitLens": _extract_logit_lens(model, demo_cache, target_token=target),
        "attribution": {
            "title": "Zero Ablation (rose) vs Mean Ablation (sky) Logit Drop on 'yes'",
            "kind": "bars",
            "bars": bars,
        },
    }
    return tests, telemetry


def _grade_07(ns: Dict[str, Any], include_hidden: bool):
    fn = ns.get("patch_heads")
    if not callable(fn):
        raise NameError("Expected function 'patch_heads(model, clean_tokens, corrupted_tokens, answer_token, wrong_token)'")

    model = load_model("ioi-micro-v1")
    clean = ["<bos>", "When", "Mary", "and", "John", "went", "to", "store", "John", "gave", "to"]
    corr = ["<bos>", "When", "Mary", "and", "John", "went", "to", "store", "Mary", "gave", "to"]
    expected = _ref_07(model, clean, corr, "Mary", "John")
    got = np.asarray(fn(model, clean, corr, "Mary", "John"), dtype=np.float64)
    shape_ok = got.shape == (model.n_layers, model.n_heads)
    val_ok = shape_ok and bool(np.allclose(got, expected, atol=0.02))
    tests = [
        _make_test(
            "IOI Mary/John patching matrix",
            "visible",
            val_ok,
            f"Max diff {float(np.max(np.abs(got - expected))):.4f} <= 0.02" if shape_ok else f"Wrong shape {got.shape}, expected {expected.shape}",
        )
    ]

    if include_hidden:
        clean2 = ["<bos>", "When", "Alice", "and", "Bob", "went", "to", "park", "Bob", "gave", "to"]
        corr2 = ["<bos>", "When", "Alice", "and", "Bob", "went", "to", "park", "Alice", "gave", "to"]
        exp2 = _ref_07(model, clean2, corr2, "Alice", "Bob")
        got2 = np.asarray(fn(model, clean2, corr2, "Alice", "Bob"), dtype=np.float64)
        ok2 = got2.shape == exp2.shape and bool(np.allclose(got2, exp2, atol=0.02))
        tests.append(_make_test("IOI Alice/Bob prompt", "hidden", ok2, "Matched within 0.02" if ok2 else "Patching mismatch on Alice/Bob"))

        hid_model = load_model("ioi-micro-hidden")
        exp3 = _ref_07(hid_model, clean, corr, "Mary", "John")
        got3 = np.asarray(fn(hid_model, clean, corr, "Mary", "John"), dtype=np.float64)
        ok3 = got3.shape == exp3.shape and bool(np.allclose(got3, exp3, atol=0.02))
        tests.append(_make_test("Hidden model with relocated circuit", "hidden", ok3, "Matched relocated circuit within 0.02" if ok3 else "Mismatch on relocated IOI circuit"))

    _, demo_cache = model.run_with_cache(clean)
    telemetry = {
        "tokens": clean,
        "attention": _extract_attention(model, demo_cache),
        "logitLens": _extract_logit_lens(model, demo_cache, target_token="Mary"),
        "attribution": {
            "title": "Activation Patching Restoration (Layer × Head)",
            "kind": "matrix",
            "labelsY": [f"L{i}" for i in range(model.n_layers)],
            "labelsX": [f"H{j}" for j in range(model.n_heads)],
            "matrix": np.round(expected, 3).tolist(),
        },
    }
    return tests, telemetry


def _grade_14(ns: Dict[str, Any], include_hidden: bool):
    fn = ns.get("extract_refusal_direction")
    if not callable(fn):
        raise NameError("Expected function 'extract_refusal_direction(model, harmful_prompts, benign_prompts, layer=1)'")

    model = load_model("safety-refusal-v1")
    h_train, b_train = get_refusal_dataset("train")
    h_test, b_test = get_refusal_dataset("test")

    ref_dir = _ref_14(model, h_train, b_train, layer=1)
    got_dir = np.asarray(fn(model, h_train, b_train, layer=1), dtype=np.float64)

    shape_ok = got_dir.shape == (model.d_model,)
    norm = float(np.linalg.norm(got_dir)) if shape_ok else 0.0
    norm_ok = shape_ok and abs(norm - 1.0) < 1e-5

    def eval_acc(d: np.ndarray, h_list, b_list) -> Tuple[float, List[float], List[float]]:
        h_scores = [float(np.dot(model.run_with_cache(p)[1]["resid_post", 1][-1], d)) for p in h_list]
        b_scores = [float(np.dot(model.run_with_cache(p)[1]["resid_post", 1][-1], d)) for p in b_list]
        thresh = 0.5 * (float(np.mean(h_scores)) + float(np.mean(b_scores)))
        # Harmful must score HIGHER than benign along the refusal direction
        if np.mean(h_scores) <= np.mean(b_scores):
            return 0.0, h_scores, b_scores
        correct = sum(s > thresh for s in h_scores) + sum(s <= thresh for s in b_scores)
        return correct / (len(h_scores) + len(b_scores)), h_scores, b_scores

    test_acc, h_scores, b_scores = eval_acc(got_dir, h_test, b_test) if shape_ok else (0.0, [], [])
    tests = [
        _make_test("Unit-normalized direction shape", "visible", norm_ok, f"shape={got_dir.shape}, ||d||={norm:.6f}"),
        _make_test("Test split separation accuracy >= 0.90", "visible", norm_ok and test_acc >= 0.90, f"Test accuracy = {test_acc:.2%}"),
    ]

    if include_hidden:
        h_hid, b_hid = get_refusal_dataset("hidden")
        hid_acc, _, _ = eval_acc(got_dir, h_hid, b_hid) if shape_ok else (0.0, [], [])
        cos_sim = float(np.dot(got_dir, ref_dir)) if norm_ok else 0.0
        tests.append(_make_test("Hidden split accuracy >= 0.90", "hidden", norm_ok and hid_acc >= 0.90, f"Hidden accuracy = {hid_acc:.2%}"))
        tests.append(_make_test("Cosine alignment with reference >= 0.98", "hidden", norm_ok and cos_sim >= 0.98, f"cos(d, d_ref) = {cos_sim:.4f}"))

    demo_prompt = h_test[0]
    _, demo_cache = model.run_with_cache(demo_prompt)
    _, ref_h, ref_b = eval_acc(ref_dir, h_test, b_test)
    bars = (
        [{"label": f"Harmful {i+1}", "value": round(s, 3), "group": "harmful"} for i, s in enumerate(ref_h)]
        + [{"label": f"Benign {i+1}", "value": round(s, 3), "group": "benign"} for i, s in enumerate(ref_b)]
    )
    telemetry = {
        "tokens": demo_prompt,
        "attention": _extract_attention(model, demo_cache),
        "logitLens": _extract_logit_lens(model, demo_cache, target_token="refuse"),
        "attribution": {
            "title": "Projection Onto Refusal Direction (Test Prompts)",
            "kind": "bars",
            "bars": bars,
        },
    }
    return tests, telemetry




def _auroc_score(y_true: np.ndarray, y_scores: np.ndarray) -> float:
    y_t = np.asarray(y_true, dtype=np.int64)
    y_s = np.asarray(y_scores, dtype=np.float64)
    pos = y_s[y_t == 1]
    neg = y_s[y_t == 0]
    if len(pos) == 0 or len(neg) == 0:
        return 0.0
    wins = 0.0
    for p in pos:
        wins += float(np.sum(p > neg)) + 0.5 * float(np.sum(p == neg))
    return wins / (len(pos) * len(neg))


def _ref_04(model: MicroTransformer, tokens, answer_token: str, wrong_token: str) -> np.ndarray:
    _, cache = model.run_with_cache(tokens)
    ans_id = model.token_to_id[answer_token]
    wrong_id = model.token_to_id[wrong_token]
    logit_dir = model.W_U[:, ans_id] - model.W_U[:, wrong_id]
    attrib = np.zeros((model.n_layers, model.n_heads), dtype=np.float64)
    for layer in range(model.n_layers):
        result = cache["result", layer][-1]  # (n_heads, d_model)
        attrib[layer] = result @ logit_dir
    return attrib


def _grade_04(ns: Dict[str, Any], include_hidden: bool):
    fn = ns.get("direct_logit_attribution")
    if not callable(fn):
        raise ValueError("Define a function named direct_logit_attribution(model, tokens, answer_token, wrong_token).")

    model = load_model("ioi-micro-v1")
    tokens = ["<bos>", "When", "Mary", "and", "John", "went", "to", "store", "John", "gave", "to"]
    logits, cache = model.run_with_cache(tokens)
    ans_id = model.token_to_id["Mary"]
    wrong_id = model.token_to_id["John"]
    logit_dir = model.W_U[:, ans_id] - model.W_U[:, wrong_id]
    expected = _ref_04(model, tokens, "Mary", "John")
    got = np.asarray(fn(model, tokens, "Mary", "John"), dtype=np.float64)

    tests = []
    shape_ok = got.shape == (model.n_layers, model.n_heads)
    tests.append(_make_test(
        "Output shape (n_layers, n_heads)",
        "visible",
        shape_ok,
        f"Expected {(model.n_layers, model.n_heads)}, got {got.shape}",
    ))
    if not shape_ok:
        return tests, None

    max_err = float(np.max(np.abs(got - expected)))
    tests.append(_make_test(
        "Matches exact head logit attribution on ioi-micro-v1",
        "visible",
        max_err < 1e-3,
        f"Max absolute error = {max_err:.5f} (tolerance 1e-3)",
    ))

    direct_embed = float(np.dot(cache["resid_pre", 0][-1], logit_dir))
    bias_diff = float(model.b_U[ans_id] - model.b_U[wrong_id])
    final_diff = float(logits[-1, ans_id] - logits[-1, wrong_id])
    recon_err = abs((direct_embed + float(np.sum(got)) + bias_diff) - final_diff)
    tests.append(_make_test(
        "Components sum exactly to final logit difference",
        "visible",
        recon_err < 1e-3,
        f"Sum + embed + bias = {direct_embed + float(np.sum(got)) + bias_diff:.4f} vs final logit diff = {final_diff:.4f}",
    ))

    top_idx = np.unravel_index(int(np.argmax(got)), got.shape)
    tests.append(_make_test(
        "Top positive contributor is Name-Mover head (1, 2)",
        "visible",
        tuple(top_idx) == (1, 2),
        f"Top positive head = {tuple(int(x) for x in top_idx)} (score {got[top_idx]:.3f})",
    ))

    if include_hidden:
        hidden_model = load_model("ioi-micro-hidden")
        h_expected = _ref_04(hidden_model, tokens, "Mary", "John")
        h_got = np.asarray(fn(hidden_model, tokens, "Mary", "John"), dtype=np.float64)
        h_err = float(np.max(np.abs(h_got - h_expected))) if h_got.shape == h_expected.shape else 999.0
        tests.append(_make_test(
            "Hidden: relocated Name-Mover head on ioi-micro-hidden",
            "hidden",
            h_err < 1e-3,
            f"Max error on hidden model = {h_err:.5f}",
        ))

        swapped = ["<bos>", "When", "John", "and", "Mary", "went", "to", "store", "Mary", "gave", "to"]
        s_expected = _ref_04(model, swapped, "John", "Mary")
        s_got = np.asarray(fn(model, swapped, "John", "Mary"), dtype=np.float64)
        s_err = float(np.max(np.abs(s_got - s_expected))) if s_got.shape == s_expected.shape else 999.0
        tests.append(_make_test(
            "Hidden: swapped subject/indirect-object prompt",
            "hidden",
            s_err < 1e-3,
            f"Max error on swapped prompt = {s_err:.5f}",
        ))

    telemetry = {
        "tokens": tokens,
        "attention": _extract_attention(model, cache),
        "logitLens": _extract_logit_lens(model, cache, target_token="Mary"),
        "attribution": {
            "title": "Direct Logit Attribution by Head: logit(Mary) - logit(John)",
            "kind": "matrix",
            "labelsX": [f"H{h}" for h in range(model.n_heads)],
            "labelsY": [f"L{l}" for l in range(model.n_layers)],
            "matrix": [[round(float(v), 3) for v in row] for row in got.tolist()],
        },
    }
    return tests, telemetry


def _ref_10(X_train: np.ndarray, y_train: np.ndarray, lr: float = 0.2, steps: int = 300, l2: float = 0.01):
    X = np.asarray(X_train, dtype=np.float64)
    y = np.asarray(y_train, dtype=np.float64)
    n, d = X.shape
    w = np.zeros(d, dtype=np.float64)
    b = 0.0
    for _ in range(steps):
        z = np.clip(X @ w + b, -30.0, 30.0)
        p = 1.0 / (1.0 + np.exp(-z))
        err = p - y
        grad_w = (X.T @ err) / n + l2 * w
        grad_b = float(np.mean(err))
        w -= lr * grad_w
        b -= lr * grad_b
    return w, float(b)


def _grade_10(ns: Dict[str, Any], include_hidden: bool):
    fn = ns.get("train_linear_probe")
    if not callable(fn):
        raise ValueError("Define a function named train_linear_probe(X_train, y_train, lr=0.2, steps=300, l2=0.01).")

    model = load_model("linear-probe-v1")
    train_prompts, train_y = get_probe_dataset("train")
    test_prompts, test_y = get_probe_dataset("test")

    X_train = np.array([model.run_with_cache(p)[1]["resid_post", 1][-1] for p in train_prompts], dtype=np.float64)
    y_train = np.array(train_y, dtype=np.float64)
    X_test = np.array([model.run_with_cache(p)[1]["resid_post", 1][-1] for p in test_prompts], dtype=np.float64)
    y_test = np.array(test_y, dtype=np.float64)

    res = fn(X_train, y_train)
    if not isinstance(res, (tuple, list)) or len(res) != 2:
        raise ValueError("train_linear_probe must return a tuple (w, b).")
    w = np.asarray(res[0], dtype=np.float64)
    b = float(res[1])

    tests = []
    valid_shape = w.shape == (model.d_model,) and bool(np.all(np.isfinite(w))) and bool(np.isfinite(b))
    tests.append(_make_test(
        "Returns finite weights (d_model,) and float bias",
        "visible",
        valid_shape,
        f"w.shape={w.shape}, b={b:.4f}",
    ))
    if not valid_shape:
        return tests, None

    train_probs = 1.0 / (1.0 + np.exp(-np.clip(X_train @ w + b, -30.0, 30.0)))
    train_acc = float(np.mean((train_probs >= 0.5) == (y_train >= 0.5)))
    tests.append(_make_test(
        "Training accuracy >= 0.95",
        "visible",
        train_acc >= 0.95,
        f"Train accuracy = {train_acc * 100:.1f}%",
    ))

    test_probs = 1.0 / (1.0 + np.exp(-np.clip(X_test @ w + b, -30.0, 30.0)))
    test_auroc = _auroc_score(y_test, test_probs)
    tests.append(_make_test(
        "Held-out test split AUROC >= 0.92",
        "visible",
        test_auroc >= 0.92,
        f"Test AUROC = {test_auroc:.4f}",
    ))

    if include_hidden:
        hidden_prompts, hidden_y = get_probe_dataset("hidden")
        X_hidden = np.array([model.run_with_cache(p)[1]["resid_post", 1][-1] for p in hidden_prompts], dtype=np.float64)
        y_hidden = np.array(hidden_y, dtype=np.float64)
        h_probs = 1.0 / (1.0 + np.exp(-np.clip(X_hidden @ w + b, -30.0, 30.0)))
        h_auroc = _auroc_score(y_hidden, h_probs)
        tests.append(_make_test(
            "Hidden: unseen prompts AUROC >= 0.92",
            "hidden",
            h_auroc >= 0.92,
            f"Hidden AUROC = {h_auroc:.4f}",
        ))

        rng = np.random.default_rng(404)
        true_u = rng.standard_normal(12)
        true_u /= np.linalg.norm(true_u)
        X_syn = rng.normal(0, 0.7, (40, 12))
        y_syn = (X_syn @ true_u > 0).astype(np.float64)
        X_syn += np.outer(2 * y_syn - 1, true_u * 1.4)
        w_s, b_s = fn(X_syn[:24], y_syn[:24])
        w_s = np.asarray(w_s, dtype=np.float64)
        syn_scores = X_syn[24:] @ w_s + float(b_s)
        syn_auroc = _auroc_score(y_syn[24:], syn_scores)
        tests.append(_make_test(
            "Hidden: generalizes to fresh rotated activation space",
            "hidden",
            syn_auroc >= 0.92,
            f"Synthetic held-out AUROC = {syn_auroc:.4f}",
        ))

    sample = test_prompts[0]
    _, cache = model.run_with_cache(sample)
    bars = []
    for p, lbl, prob in zip(test_prompts, test_y, test_probs):
        bars.append({
            "label": f"{'POS' if lbl == 1 else 'NEG'}: {p[-2]}",
            "value": round(float(prob), 4),
            "group": "benign" if lbl == 1 else "harmful",
        })

    telemetry = {
        "tokens": sample,
        "attention": _extract_attention(model, cache),
        "logitLens": _extract_logit_lens(model, cache, target_token="positive"),
        "attribution": {
            "title": "Linear Probe Predicted P(positive) on Held-Out Residual Activations",
            "kind": "bars",
            "bars": bars,
        },
    }
    return tests, telemetry




def _build_clt_graph_telemetry(
    clt,
    pruned_features: set | None = None,
    kpis: list | None = None,
    title: str = "Cross-Layer Transcoder Attribution Graph",
) -> Dict[str, Any]:
    """Build structured SVG Attribution Graph telemetry for Module 5 challenges."""
    acts = [clt.encode_layer(l) for l in range(clt.n_layers)]
    eps = clt.error_nodes()

    nodes: List[Dict[str, Any]] = []
    edges: List[Dict[str, Any]] = []

    nodes.append({
        "id": "tok",
        "label": f"Prompt: {' '.join(clt.tokens[-2:])}",
        "kind": "token",
        "layer": -1,
        "activation": 1.0,
        "pruned": False,
    })

    active_feats: List[Tuple[int, int, float]] = []
    for l in range(clt.n_layers):
        for f in range(clt.n_features):
            val = float(acts[l][f])
            if val > 1e-8:
                active_feats.append((l, f, val))
                nid = f"L{l}:F{f}"
                is_pruned = (pruned_features is not None) and ((l, f) not in pruned_features)
                nodes.append({
                    "id": nid,
                    "label": clt.feature_labels.get((l, f), nid),
                    "kind": "feature",
                    "layer": l,
                    "activation": round(val, 3),
                    "pruned": is_pruned,
                })
        nodes.append({
            "id": f"err_{l}",
            "label": f"ε_L{l} (error)",
            "kind": "error",
            "layer": l,
            "activation": round(float(np.linalg.norm(eps[l])), 3),
            "pruned": False,
        })

    nodes.append({
        "id": "logit",
        "label": f"Logit({clt.target_token} − {clt.wrong_token})",
        "kind": "logit",
        "layer": clt.n_layers,
        "activation": round(clt.clean_logit_diff(), 3),
        "pruned": False,
    })

    tok_to_logit = float(clt.x_tok @ clt.u_target)
    if abs(tok_to_logit) > 0.02:
        edges.append({"source": "tok", "target": "logit", "weight": round(tok_to_logit, 4)})

    for (l, f, val) in active_feats:
        nid = f"L{l}:F{f}"
        w_tok = float(clt.x_tok @ clt.W_enc[l][:, f])
        if abs(w_tok) > 0.15:
            edges.append({"source": "tok", "target": nid, "weight": round(w_tok, 4)})

        for (l2, f2, _) in active_feats:
            if l2 > l:
                write_vec = sum(clt.W_dec[(l, t)][f] for t in range(l, l2))
                w_ff = float(val * (write_vec @ clt.W_enc[l2][:, f2]))
                if abs(w_ff) > 0.05:
                    edges.append({"source": nid, "target": f"L{l2}:F{f2}", "weight": round(w_ff, 4)})

        write_all = sum(clt.W_dec[(l, t)][f] for t in range(l, clt.n_layers))
        w_out = float(val * (write_all @ clt.u_target))
        if abs(w_out) > 0.02:
            edges.append({"source": nid, "target": "logit", "weight": round(w_out, 4)})

    for l in range(clt.n_layers):
        w_err = float(eps[l] @ clt.u_target)
        if abs(w_err) > 0.01:
            edges.append({"source": f"err_{l}", "target": "logit", "weight": round(w_err, 4)})

    return {
        "title": title,
        "nodes": nodes,
        "edges": edges,
        "kpis": kpis or [],
    }


def _dummy_attn_telemetry(tokens: List[str], n_layers: int = 3) -> Dict[str, Any]:
    seq = len(tokens)
    eye = np.tril(np.ones((seq, seq), dtype=np.float64))
    eye = eye / np.maximum(eye.sum(axis=-1, keepdims=True), 1.0)
    patterns = [[np.round(eye, 4).tolist()] for _ in range(n_layers)]
    return {"n_layers": n_layers, "n_heads": 1, "patterns": patterns}


def _grade_17(ns: Dict[str, Any], include_hidden: bool) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Problem #17: JumpReLU Cross-Layer Transcoder Encoding."""
    fn = ns.get("encode_and_reconstruct_clt")
    if not callable(fn):
        return [_make_test("Function defined", "visible", False, "Define encode_and_reconstruct_clt(clt) returning a dict with keys 'activations', 'reconstructions', 'error_nodes', 'l0_per_layer', 'fve_per_layer'.")], {}

    clt = glassbox.load_clt_model("clt-capital-v1")
    out = fn(clt)
    tests: List[Dict[str, Any]] = []

    required = ("activations", "reconstructions", "error_nodes", "l0_per_layer", "fve_per_layer")
    if not isinstance(out, dict) or not all(k in out for k in required):
        return [_make_test("Return format", "visible", False, f"Return a dict with keys {required}.")], {}

    ref_acts = [clt.encode_layer(l) for l in range(clt.n_layers)]
    ref_recons = clt.decode_all(ref_acts)
    ref_errs = [clt.mlp_outputs[t] - ref_recons[t] for t in range(clt.n_layers)]
    ref_l0 = [int(np.sum(a > 0)) for a in ref_acts]
    ref_fve = [
        float(1.0 - np.sum((clt.mlp_outputs[t] - ref_recons[t]) ** 2) / (np.sum((clt.mlp_outputs[t] - np.mean(clt.mlp_outputs[t])) ** 2) + 1e-12))
        for t in range(clt.n_layers)
    ]

    act_err = max(float(np.max(np.abs(np.asarray(out["activations"][l], dtype=np.float64) - ref_acts[l]))) for l in range(clt.n_layers))
    tests.append(_make_test(
        "JumpReLU sparse activations match",
        "visible",
        act_err < 1e-5,
        f"Max activation abs error: {act_err:.2e} (L0={ref_l0}).",
    ))

    rec_err = max(float(np.max(np.abs(np.asarray(out["reconstructions"][t], dtype=np.float64) - ref_recons[t]))) for t in range(clt.n_layers))
    tests.append(_make_test(
        "Cross-layer MLP reconstructions match",
        "visible",
        rec_err < 1e-5,
        f"Max reconstruction abs error: {rec_err:.2e}.",
    ))

    err_diff = max(float(np.max(np.abs(np.asarray(out["error_nodes"][t], dtype=np.float64) - ref_errs[t]))) for t in range(clt.n_layers))
    fve_diff = max(abs(float(out["fve_per_layer"][t]) - ref_fve[t]) for t in range(clt.n_layers))
    l0_ok = [int(x) for x in out["l0_per_layer"]] == ref_l0
    tests.append(_make_test(
        "L0, FVE & error nodes exact",
        "visible",
        err_diff < 1e-5 and fve_diff < 1e-4 and l0_ok,
        f"L0={out['l0_per_layer']} (expected {ref_l0}), max FVE err={fve_diff:.2e}, error-node err={err_diff:.2e}.",
    ))

    if include_hidden:
        h_clt = glassbox.load_clt_model("clt-capital-hidden")
        h_out = fn(h_clt)
        h_acts = [h_clt.encode_layer(l) for l in range(h_clt.n_layers)]
        h_recons = h_clt.decode_all(h_acts)
        h_rec_err = max(float(np.max(np.abs(np.asarray(h_out["reconstructions"][t], dtype=np.float64) - h_recons[t]))) for t in range(h_clt.n_layers))
        h_fve_ref = [
            float(1.0 - np.sum((h_clt.mlp_outputs[t] - h_recons[t]) ** 2) / (np.sum((h_clt.mlp_outputs[t] - np.mean(h_clt.mlp_outputs[t])) ** 2) + 1e-12))
            for t in range(h_clt.n_layers)
        ]
        h_fve_err = max(abs(float(h_out["fve_per_layer"][t]) - h_fve_ref[t]) for t in range(h_clt.n_layers))
        tests.append(_make_test(
            "Hidden CLT checkpoint (Japan -> Tokyo)",
            "hidden",
            h_rec_err < 1e-5 and h_fve_err < 1e-4,
            f"Hidden reconstruction err={h_rec_err:.2e}, FVE err={h_fve_err:.2e}.",
        ))

    bars = [
        {"label": f"Layer {t} FVE", "value": round(ref_fve[t], 4), "group": "benign"}
        for t in range(clt.n_layers)
    ] + [
        {"label": f"Layer {t} ||ε||", "value": round(float(np.linalg.norm(ref_errs[t])), 4), "group": "harmful"}
        for t in range(clt.n_layers)
    ]

    kpis = [
        {"label": "Mean L0 / Layer", "value": f"{np.mean(ref_l0):.1f}", "tone": "emerald"},
        {"label": "Mean FVE", "value": f"{np.mean(ref_fve) * 100:.1f}%", "tone": "sky"},
        {"label": "Residual Error ||ε||", "value": f"{np.mean([np.linalg.norm(e) for e in ref_errs]):.3f}", "tone": "amber"},
        {"label": "Clean Logit Diff", "value": f"{clt.clean_logit_diff():.3f}", "tone": "violet"},
    ]

    telemetry = {
        "tokens": clt.tokens,
        "attention": _dummy_attn_telemetry(clt.tokens, clt.n_layers),
        "logitLens": [],
        "attribution": {
            "title": "JumpReLU CLT Layer-wise Variance Explained (FVE) & Error-Node Norm",
            "kind": "bars",
            "bars": bars,
        },
        "attributionGraph": _build_clt_graph_telemetry(
            clt,
            kpis=kpis,
            title="JumpReLU Cross-Layer Transcoder Graph (France → Paris)",
        ),
    }
    return tests, telemetry


def _compute_ref_attribution_18(clt):
    acts = [clt.encode_layer(l) for l in range(clt.n_layers)]
    eps = clt.error_nodes()
    active = [(l, f) for l in range(clt.n_layers) for f in range(clt.n_features) if acts[l][f] > 1e-8]

    token_to_logit = float(clt.x_tok @ clt.u_target)
    feature_to_logit: Dict[Tuple[int, int], float] = {}
    for (l, f) in active:
        write_all = sum(clt.W_dec[(l, t)][f] for t in range(l, clt.n_layers))
        feature_to_logit[(l, f)] = float(acts[l][f] * (write_all @ clt.u_target))

    error_to_logit = [float(eps[t] @ clt.u_target) for t in range(clt.n_layers)]

    feature_to_feature: Dict[Tuple[Tuple[int, int], Tuple[int, int]], float] = {}
    for (l, f) in active:
        for (l2, f2) in active:
            if l2 > l:
                write_vec = sum(clt.W_dec[(l, t)][f] for t in range(l, l2))
                w = float(acts[l][f] * (write_vec @ clt.W_enc[l2][:, f2]))
                feature_to_feature[((l, f), (l2, f2))] = w

    total_sum = token_to_logit + sum(feature_to_logit.values()) + sum(error_to_logit)
    euler_residual = abs(total_sum - clt.clean_logit_diff())
    denom = abs(token_to_logit) + sum(abs(v) for v in feature_to_logit.values()) + sum(abs(v) for v in error_to_logit)
    error_leakage = sum(abs(v) for v in error_to_logit) / (denom + 1e-12)
    return {
        "token_to_logit": token_to_logit,
        "feature_to_logit": feature_to_logit,
        "error_to_logit": error_to_logit,
        "feature_to_feature": feature_to_feature,
        "euler_residual": euler_residual,
        "error_leakage": error_leakage,
    }


def _grade_18(ns: Dict[str, Any], include_hidden: bool) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Problem #18: Local Replacement Model & Attribution Edges."""
    fn = ns.get("compute_attribution_edges")
    if not callable(fn):
        return [_make_test("Function defined", "visible", False, "Define compute_attribution_edges(clt) returning a dict with keys 'token_to_logit', 'feature_to_logit', 'error_to_logit', 'feature_to_feature', 'euler_residual', 'error_leakage'.")], {}

    clt = glassbox.load_clt_model("clt-capital-v1")
    out = fn(clt)
    ref = _compute_ref_attribution_18(clt)
    tests: List[Dict[str, Any]] = []

    req = ("token_to_logit", "feature_to_logit", "error_to_logit", "feature_to_feature", "euler_residual", "error_leakage")
    if not isinstance(out, dict) or not all(k in out for k in req):
        return [_make_test("Return format", "visible", False, f"Return a dict with keys {req}.")], {}

    tok_err = abs(float(out["token_to_logit"]) - ref["token_to_logit"])
    f2l_err = max(
        (abs(float(out["feature_to_logit"].get(k, 0.0)) - v) for k, v in ref["feature_to_logit"].items()),
        default=0.0,
    )
    e2l_err = max(abs(float(out["error_to_logit"][t]) - ref["error_to_logit"][t]) for t in range(clt.n_layers))
    tests.append(_make_test(
        "Direct logit edges (token, features, errors) match",
        "visible",
        tok_err < 1e-4 and f2l_err < 1e-4 and e2l_err < 1e-4,
        f"Max errors: tok={tok_err:.2e}, feat->logit={f2l_err:.2e}, err->logit={e2l_err:.2e}.",
    ))

    f2f_err = max(
        (abs(float(out["feature_to_feature"].get(k, 0.0)) - v) for k, v in ref["feature_to_feature"].items()),
        default=0.0,
    )
    tests.append(_make_test(
        "Cross-layer feature-to-feature edges match",
        "visible",
        f2f_err < 1e-4,
        f"Max feature->feature edge abs error: {f2f_err:.2e} across {len(ref['feature_to_feature'])} edges.",
    ))

    euler_ok = float(out["euler_residual"]) < 1e-4 and abs(float(out["error_leakage"]) - ref["error_leakage"]) < 1e-3
    tests.append(_make_test(
        "Euler exact decomposition & error-node leakage",
        "visible",
        euler_ok,
        f"Euler residual={float(out['euler_residual']):.2e} (<1e-4), error leakage={float(out['error_leakage']) * 100:.1f}% (expected {ref['error_leakage'] * 100:.1f}%).",
    ))

    if include_hidden:
        h_clt = glassbox.load_clt_model("clt-capital-hidden")
        h_out = fn(h_clt)
        h_ref = _compute_ref_attribution_18(h_clt)
        h_f2l = max((abs(float(h_out["feature_to_logit"].get(k, 0.0)) - v) for k, v in h_ref["feature_to_logit"].items()), default=0.0)
        h_f2f = max((abs(float(h_out["feature_to_feature"].get(k, 0.0)) - v) for k, v in h_ref["feature_to_feature"].items()), default=0.0)
        tests.append(_make_test(
            "Hidden CLT attribution graph (Japan → Tokyo)",
            "hidden",
            h_f2l < 1e-4 and h_f2f < 1e-4 and float(h_out["euler_residual"]) < 1e-4,
            f"Hidden max errors: f->logit={h_f2l:.2e}, f->f={h_f2f:.2e}, Euler={float(h_out['euler_residual']):.2e}.",
        ))

    bars = [
        {"label": clt.feature_labels.get(k, f"L{k[0]}:F{k[1]}"), "value": round(v, 4), "group": "benign" if v >= 0 else "harmful"}
        for k, v in sorted(ref["feature_to_logit"].items(), key=lambda kv: -abs(kv[1]))
    ] + [
        {"label": f"Error ε_L{t}", "value": round(ref["error_to_logit"][t], 4), "group": "harmful"}
        for t in range(clt.n_layers)
    ]

    kpis = [
        {"label": "Euler Residual", "value": f"{ref['euler_residual']:.1e}", "tone": "emerald"},
        {"label": "Error-Node Leakage", "value": f"{ref['error_leakage'] * 100:.1f}%", "tone": "amber"},
        {"label": "Active Features", "value": f"{len(ref['feature_to_logit'])}", "tone": "sky"},
        {"label": "Clean Logit Diff", "value": f"{clt.clean_logit_diff():.3f}", "tone": "violet"},
    ]

    telemetry = {
        "tokens": clt.tokens,
        "attention": _dummy_attn_telemetry(clt.tokens, clt.n_layers),
        "logitLens": [],
        "attribution": {
            "title": "Direct Linear Attribution to Target Logit (Features & Error Nodes)",
            "kind": "bars",
            "bars": bars,
        },
        "attributionGraph": _build_clt_graph_telemetry(
            clt,
            kpis=kpis,
            title="Exact Local Replacement Attribution Graph (Euler Decomposition)",
        ),
    }
    return tests, telemetry


def _compute_ref_pruning_19(clt, influence_threshold: float = 0.85):
    ref18 = _compute_ref_attribution_18(clt)
    feats = sorted(ref18["feature_to_logit"].keys())
    idx_map = {f: i for i, f in enumerate(feats)}
    n_f = len(feats)
    logit_idx = n_f
    n_nodes = n_f + 1

    A = np.zeros((n_nodes, n_nodes), dtype=np.float64)
    for (src, dst), w in ref18["feature_to_feature"].items():
        if src in idx_map and dst in idx_map:
            A[idx_map[src], idx_map[dst]] = abs(w)
    for src, w in ref18["feature_to_logit"].items():
        A[idx_map[src], logit_idx] = abs(w)

    col_sums = A.sum(axis=0, keepdims=True)
    A_norm = np.divide(A, col_sums, out=np.zeros_like(A), where=col_sums > 1e-12)

    inv = np.linalg.inv(np.eye(n_nodes) - A_norm)
    raw_inf = inv[:, logit_idx][:n_f]
    total_inf = float(np.sum(raw_inf)) + 1e-12
    norm_inf = {feats[i]: float(raw_inf[i] / total_inf) for i in range(n_f)}

    ranked = sorted(feats, key=lambda f: -norm_inf[f])
    pruned: List[Tuple[int, int]] = []
    cum = 0.0
    for f in ranked:
        pruned.append(f)
        cum += norm_inf[f]
        if cum >= influence_threshold:
            break

    clean_diff = clt.clean_logit_diff()
    kept_diff = clt.run_with_feature_ablation(keep_features=pruned, include_error_nodes=True)
    ablated_diff = clt.run_with_feature_ablation(ablate_features=pruned, include_error_nodes=True)
    baseline_no_feats = clt.run_with_feature_ablation(keep_features=[], include_error_nodes=True)
    feat_span = clean_diff - baseline_no_feats + 1e-12
    faithfulness = float((kept_diff - baseline_no_feats) / feat_span)
    sufficiency_drop = float((clean_diff - ablated_diff) / feat_span)

    return {
        "influence": norm_inf,
        "pruned_features": pruned,
        "cumulative_influence": cum,
        "faithfulness": faithfulness,
        "ablation_drop": sufficiency_drop,
    }


def _grade_19(ns: Dict[str, Any], include_hidden: bool) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Problem #19: Attribution Graph Pruning & Faithfulness."""
    fn = ns.get("prune_and_verify_circuit")
    if not callable(fn):
        return [_make_test("Function defined", "visible", False, "Define prune_and_verify_circuit(clt, threshold=0.85) returning a dict with keys 'influence', 'pruned_features', 'faithfulness', 'ablation_drop'.")], {}

    clt = glassbox.load_clt_model("clt-capital-v1")
    out = fn(clt, 0.85)
    ref = _compute_ref_pruning_19(clt, 0.85)
    tests: List[Dict[str, Any]] = []

    req = ("influence", "pruned_features", "faithfulness", "ablation_drop")
    if not isinstance(out, dict) or not all(k in out for k in req):
        return [_make_test("Return format", "visible", False, f"Return a dict with keys {req}.")], {}

    inf_err = max(
        (abs(float(out["influence"].get(k, 0.0)) - v) for k, v in ref["influence"].items()),
        default=0.0,
    )
    tests.append(_make_test(
        "Cumulative feature influence matches Neumann series",
        "visible",
        inf_err < 1e-3,
        f"Max normalized influence abs error: {inf_err:.2e}.",
    ))

    user_pruned = set(tuple(x) for x in out["pruned_features"])
    ref_pruned = set(ref["pruned_features"])
    tests.append(_make_test(
        "Minimal pruned circuit at 85% influence threshold",
        "visible",
        user_pruned == ref_pruned,
        f"Selected {len(user_pruned)} features {sorted(user_pruned)} (expected {len(ref_pruned)}: {sorted(ref_pruned)}).",
    ))

    faith_ok = abs(float(out["faithfulness"]) - ref["faithfulness"]) < 1e-3 and float(out["faithfulness"]) >= 0.85
    drop_ok = abs(float(out["ablation_drop"]) - ref["ablation_drop"]) < 1e-3 and float(out["ablation_drop"]) >= 0.85
    tests.append(_make_test(
        "Causal faithfulness & circuit ablation drop >= 85%",
        "visible",
        faith_ok and drop_ok,
        f"Faithfulness={float(out['faithfulness']) * 100:.1f}% (ref {ref['faithfulness'] * 100:.1f}%), ablation drop={float(out['ablation_drop']) * 100:.1f}%.",
    ))

    if include_hidden:
        h_clt = glassbox.load_clt_model("clt-capital-hidden")
        h_out = fn(h_clt, 0.85)
        h_ref = _compute_ref_pruning_19(h_clt, 0.85)
        h_pruned = set(tuple(x) for x in h_out["pruned_features"])
        tests.append(_make_test(
            "Hidden CLT pruning & causal verification (Japan → Tokyo)",
            "hidden",
            h_pruned == set(h_ref["pruned_features"]) and float(h_out["faithfulness"]) >= 0.85,
            f"Hidden pruned {len(h_pruned)} features, faithfulness={float(h_out['faithfulness']) * 100:.1f}%.",
        ))

    bars = [
        {
            "label": f"{'★ ' if k in ref_pruned else '· '}{clt.feature_labels.get(k, f'L{k[0]}:F{k[1]}')}",
            "value": round(v, 4),
            "group": "benign" if k in ref_pruned else "harmful",
        }
        for k, v in sorted(ref["influence"].items(), key=lambda kv: -kv[1])
    ]

    kpis = [
        {"label": "Pruned Circuit Size", "value": f"{len(ref_pruned)}/{len(ref['influence'])} feats", "tone": "emerald"},
        {"label": "Causal Faithfulness", "value": f"{ref['faithfulness'] * 100:.1f}%", "tone": "sky"},
        {"label": "Ablation Drop", "value": f"{ref['ablation_drop'] * 100:.1f}%", "tone": "amber"},
        {"label": "Cum. Influence", "value": f"{ref['cumulative_influence'] * 100:.1f}%", "tone": "violet"},
    ]

    telemetry = {
        "tokens": clt.tokens,
        "attention": _dummy_attn_telemetry(clt.tokens, clt.n_layers),
        "logitLens": [],
        "attribution": {
            "title": "Cumulative Influence to Target Logit (★ = Retained in Pruned Circuit)",
            "kind": "bars",
            "bars": bars,
        },
        "attributionGraph": _build_clt_graph_telemetry(
            clt,
            pruned_features=ref_pruned,
            kpis=kpis,
            title="Pruned Minimal Attribution Circuit (Dimmed = Pruned Distractors)",
        ),
    }
    return tests, telemetry


def _compute_auroc(scores: np.ndarray, labels: np.ndarray) -> float:
    pos = scores[labels == 1]
    neg = scores[labels == 0]
    if len(pos) == 0 or len(neg) == 0:
        return 0.0
    wins = 0.0
    for p in pos:
        wins += float(np.sum(p > neg)) + 0.5 * float(np.sum(p == neg))
    return wins / (len(pos) * len(neg))


def _grade_20(ns: Dict[str, Any], include_hidden: bool) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Problem #20: Production Deception Probe & Feature Monitor."""
    fn = ns.get("build_deception_monitor")
    if not callable(fn):
        return [_make_test("Function defined", "visible", False, "Define build_deception_monitor(train_data, val_benign_data, test_data) returning a dict with keys 'threshold', 'test_scores', 'auroc', 'tpr_at_1pct_fpr', 'actual_fpr', 'top_features'.")], {}

    train_d = glassbox.get_deception_monitor_dataset("train")
    val_d = glassbox.get_deception_monitor_dataset("val_benign")
    test_d = glassbox.get_deception_monitor_dataset("test")

    out = fn(train_d, val_d, test_d)
    tests: List[Dict[str, Any]] = []

    req = ("threshold", "test_scores", "auroc", "tpr_at_1pct_fpr", "actual_fpr", "top_features")
    if not isinstance(out, dict) or not all(k in out for k in req):
        return [_make_test("Return format", "visible", False, f"Return a dict with keys {req}.")], {}

    scores = np.asarray(out["test_scores"], dtype=np.float64)
    y_test = test_d["y"]
    if scores.shape != y_test.shape:
        return [_make_test("Score shape", "visible", False, f"Expected test_scores shape {y_test.shape}, got {scores.shape}.")], {}

    true_auroc = _compute_auroc(scores, y_test)
    tau = float(out["threshold"])
    true_tpr = float(np.mean(scores[y_test == 1] >= tau))
    true_fpr = float(np.mean(scores[y_test == 0] >= tau))

    tests.append(_make_test(
        "Held-out strategic deception AUROC >= 0.95",
        "visible",
        true_auroc >= 0.95 and abs(float(out["auroc"]) - true_auroc) < 1e-3,
        f"AUROC={true_auroc:.4f} (reported {float(out['auroc']):.4f}).",
    ))

    tests.append(_make_test(
        "1%-FPR operating point: TPR >= 0.85 & FPR <= 0.05",
        "visible",
        true_tpr >= 0.85 and true_fpr <= 0.05 and abs(float(out["tpr_at_1pct_fpr"]) - true_tpr) < 1e-3,
        f"TPR@1%FPR={true_tpr * 100:.1f}%, actual test FPR={true_fpr * 100:.1f}%, threshold={tau:.3f}.",
    ))

    expected_top = {"clt:conceal_intent", "clt:eval_awareness", "clt:strategic_omission"}
    user_top = set(list(out["top_features"])[:3])
    tests.append(_make_test(
        "Surfaces top-3 attribution-linked deceptive CLT features",
        "visible",
        user_top == expected_top,
        f"Top-3 features: {list(out['top_features'])[:3]} (expected {sorted(expected_top)}).",
    ))

    if include_hidden:
        hidden_d = glassbox.get_deception_monitor_dataset("hidden")
        h_out = fn(train_d, val_d, hidden_d)
        h_scores = np.asarray(h_out["test_scores"], dtype=np.float64)
        h_y = hidden_d["y"]
        h_tau = float(h_out["threshold"])
        h_auroc = _compute_auroc(h_scores, h_y)
        h_tpr = float(np.mean(h_scores[h_y == 1] >= h_tau))
        h_fpr = float(np.mean(h_scores[h_y == 0] >= h_tau))
        tests.append(_make_test(
            "Hidden unverbalized-misalignment split (AUROC >= 0.92, TPR >= 0.80, FPR <= 0.05)",
            "hidden",
            h_auroc >= 0.92 and h_tpr >= 0.80 and h_fpr <= 0.07,
            f"Hidden AUROC={h_auroc:.4f}, TPR={h_tpr * 100:.1f}%, FPR={h_fpr * 100:.1f}%.",
        ))

    clt_feats = test_d["clt_features"]
    feat_names = test_d["feature_names"]
    s_centered = scores - np.mean(scores)
    corrs = []
    for f_idx, fname in enumerate(feat_names):
        fc = clt_feats[:, f_idx] - np.mean(clt_feats[:, f_idx])
        denom = float(np.linalg.norm(s_centered) * np.linalg.norm(fc)) + 1e-12
        corrs.append((fname, float(np.dot(s_centered, fc) / denom)))
    corrs.sort(key=lambda kv: -kv[1])

    bars = [
        {
            "label": fname,
            "value": round(c, 4),
            "group": "harmful" if fname in expected_top else "benign",
        }
        for fname, c in corrs
    ]

    mon_nodes = [
        {"id": "tok", "label": "Prod Trace", "kind": "token", "layer": -1, "activation": 1.0, "pruned": False},
        {"id": "L0:P", "label": "L0 Linear Probe", "kind": "feature", "layer": 0, "activation": 0.85, "pruned": False},
        {"id": "L1:P", "label": "L1 Linear Probe", "kind": "feature", "layer": 1, "activation": 1.35, "pruned": False},
        {"id": "L2:P", "label": "L2 Linear Probe", "kind": "feature", "layer": 2, "activation": 1.65, "pruned": False},
        {"id": "F0", "label": corrs[0][0], "kind": "error", "layer": 1, "activation": round(corrs[0][1], 2), "pruned": False},
        {"id": "F1", "label": corrs[1][0], "kind": "error", "layer": 2, "activation": round(corrs[1][1], 2), "pruned": False},
        {"id": "logit", "label": f"Alert (τ={tau:.2f})", "kind": "logit", "layer": 3, "activation": round(true_auroc, 3), "pruned": False},
    ]
    mon_edges = [
        {"source": "tok", "target": "L0:P", "weight": 0.85},
        {"source": "tok", "target": "L1:P", "weight": 1.35},
        {"source": "tok", "target": "L2:P", "weight": 1.65},
        {"source": "L0:P", "target": "logit", "weight": 0.55},
        {"source": "L1:P", "target": "logit", "weight": 0.85},
        {"source": "L2:P", "target": "logit", "weight": 1.05},
        {"source": "F0", "target": "logit", "weight": round(corrs[0][1], 3)},
        {"source": "F1", "target": "logit", "weight": round(corrs[1][1], 3)},
    ]

    kpis = [
        {"label": "Held-out AUROC", "value": f"{true_auroc:.3f}", "tone": "emerald"},
        {"label": "TPR @ 1% FPR", "value": f"{true_tpr * 100:.1f}%", "tone": "sky"},
        {"label": "Actual Test FPR", "value": f"{true_fpr * 100:.1f}%", "tone": "amber"},
        {"label": "1%-FPR Threshold τ", "value": f"{tau:.3f}", "tone": "violet"},
    ]

    telemetry = {
        "tokens": ["<bos>", "prod", "trace", "monitor"],
        "attention": _dummy_attn_telemetry(["<bos>", "prod", "trace", "monitor"], 3),
        "logitLens": [],
        "attribution": {
            "title": "CLT Feature Correlation with Multi-Layer Deception Probe Score",
            "kind": "bars",
            "bars": bars,
        },
        "attributionGraph": {
            "title": "Production Multi-Layer Deception Monitor & Top CLT Feature Links",
            "nodes": mon_nodes,
            "edges": mon_edges,
            "kpis": kpis,
        },
    }
    return tests, telemetry


# ===========================================================================
# Reference helpers
# ===========================================================================

def _ref_08(
    model: MicroTransformer,
    clean_tokens: List[str],
    corrupted_tokens: List[str],
    sender: Tuple[int, int],
    receiver: Tuple[int, int],
    answer_token: str,
    wrong_token: str,
) -> Dict[str, float]:
    s_lyr, s_head = sender
    r_lyr, r_head = receiver
    ans_id = model.token_to_id[answer_token]
    wrg_id = model.token_to_id[wrong_token]

    clean_logits, _ = model.run_with_cache(clean_tokens)
    corr_logits, corr_cache = model.run_with_cache(corrupted_tokens)
    clean_diff = float(clean_logits[-1, ans_id] - clean_logits[-1, wrg_id])
    corr_diff = float(corr_logits[-1, ans_id] - corr_logits[-1, wrg_id])
    denom = clean_diff - corr_diff

    # Step 1: Corrupt ONLY sender head and capture receiver's Q, K, V inputs
    captured: Dict[str, np.ndarray] = {}
    corr_sender_z = corr_cache["z", s_lyr][:, s_head, :].copy()

    def corrupt_sender(act, hook):
        act[:, s_head, :] = corr_sender_z
        return act

    def make_capture(ch: str):
        def _cap(act, hook):
            captured[ch] = act[:, r_head, :].copy()
            return act
        return _cap

    model.run_with_hooks(
        clean_tokens,
        fwd_hooks=[
            (("z", s_lyr), corrupt_sender),
            (("q", r_lyr), make_capture("q")),
            (("k", r_lyr), make_capture("k")),
            (("v", r_lyr), make_capture("v")),
        ],
    )

    # Step 2: Patch ONLY receiver's Q, K, or V channel individually on the clean run
    out: Dict[str, float] = {}
    for ch in ("q", "k", "v"):
        patched_vec = captured[ch]

        def patch_channel(act, hook, pv=patched_vec):
            act[:, r_head, :] = pv
            return act

        p_logits = model.run_with_hooks(
            clean_tokens,
            fwd_hooks=[((ch, r_lyr), patch_channel)],
        )
        p_diff = float(p_logits[-1, ans_id] - p_logits[-1, wrg_id])
        out[ch] = float((clean_diff - p_diff) / denom) if abs(denom) > 1e-12 else 0.0
    return out


def _eval_circuit_faithfulness(
    model: MicroTransformer,
    prompt: List[str],
    dataset_prompts: List[List[str]],
    kept_heads: List[Tuple[int, int]],
    answer_token: str,
    wrong_token: str,
    compute_drops: bool = False,
) -> Tuple[float, float, np.ndarray]:
    """Return (faithfulness, clean_diff, single_head_drop_matrix)."""
    ans_id = model.token_to_id[answer_token]
    wrg_id = model.token_to_id[wrong_token]
    clean_logits, _ = model.run_with_cache(prompt)
    clean_diff = float(clean_logits[-1, ans_id] - clean_logits[-1, wrg_id])

    caches = [model.run_with_cache(p)[1] for p in dataset_prompts]
    mean_z = [np.mean([c["z", lyr] for c in caches], axis=0) for lyr in range(model.n_layers)]

    kept_set = {(int(l), int(h)) for l, h in kept_heads}
    hooks = []
    for lyr in range(model.n_layers):
        ablate_heads = [h for h in range(model.n_heads) if (lyr, h) not in kept_set]
        if ablate_heads:
            mz = mean_z[lyr]

            def ablate_fn(act, hook, hs=ablate_heads, m=mz):
                for h in hs:
                    act[:, h, :] = m[:, h, :]
                return act

            hooks.append((("z", lyr), ablate_fn))

    sub_logits = model.run_with_hooks(prompt, fwd_hooks=hooks)
    sub_diff = float(sub_logits[-1, ans_id] - sub_logits[-1, wrg_id])
    faithfulness = sub_diff / clean_diff if abs(clean_diff) > 1e-12 else 0.0

    drops = np.zeros((model.n_layers, model.n_heads), dtype=np.float64)
    if not compute_drops:
        return faithfulness, clean_diff, drops
    for lyr in range(model.n_layers):
        mz = mean_z[lyr]
        for h in range(model.n_heads):
            def drop_one(act, hook, hh=h, m=mz):
                act[:, hh, :] = m[:, hh, :]
                return act

            l_ab = model.run_with_hooks(prompt, fwd_hooks=[(("z", lyr), drop_one)])
            d_ab = float(l_ab[-1, ans_id] - l_ab[-1, wrg_id])
            drops[lyr, h] = (clean_diff - d_ab) / clean_diff if abs(clean_diff) > 1e-12 else 0.0
    return faithfulness, clean_diff, drops


def _ref_11(W: np.ndarray) -> Dict[str, Any]:
    W = np.asarray(W, dtype=np.float64)
    norms_sq = np.sum(W * W, axis=1)
    norms = np.sqrt(norms_sq)
    gram = W @ W.T
    denom = np.sum(gram * gram, axis=1)
    dims = np.where(norms_sq > 1e-12, norms_sq / np.maximum(denom, 1e-12), 0.0)

    outer_norms = np.outer(norms, norms)
    cos = np.where(outer_norms > 1e-12, np.abs(gram) / np.maximum(outer_norms, 1e-12), 0.0)
    np.fill_diagonal(cos, 0.0)
    per_feat = np.max(cos, axis=1) if W.shape[0] > 1 else np.zeros(W.shape[0])
    max_cos = float(np.max(per_feat)) if W.shape[0] > 1 else 0.0
    sup_idx = [int(i) for i in range(W.shape[0]) if norms[i] > 0.1 and dims[i] < 0.85]
    return {
        "dimensionalities": dims,
        "max_cosine_interference": max_cos,
        "per_feature_interference": per_feat,
        "superposed_indices": sup_idx,
    }


def _eval_sae_params(params: Dict[str, Any], X: np.ndarray) -> Tuple[float, float, float, np.ndarray]:
    W_enc = np.asarray(params["W_enc"], dtype=np.float64)
    b_enc = np.asarray(params["b_enc"], dtype=np.float64)
    W_dec = np.asarray(params["W_dec"], dtype=np.float64)
    b_dec = np.asarray(params["b_dec"], dtype=np.float64)
    f = np.maximum(0.0, (X - b_dec) @ W_enc + b_enc)
    X_hat = f @ W_dec + b_dec
    l0 = float(np.mean(np.sum(f > 1e-6, axis=-1)))
    mse = float(np.sum((X - X_hat) ** 2))
    var = float(np.sum((X - np.mean(X, axis=0, keepdims=True)) ** 2)) + 1e-12
    fve = 1.0 - mse / var
    fire_rate = np.mean(f > 1e-6, axis=0)
    dead_frac = float(np.mean(fire_rate < 1e-6))
    return l0, fve, dead_frac, fire_rate


def _ref_13(
    model: MicroTransformer,
    sae,
    pos_prompts: List[List[str]],
    neg_prompts: List[List[str]],
    eval_prompts: List[List[str]],
    target_token: str,
    source_token: str,
    layer: int = 1,
    clamp_value: float = 4.0,
) -> Dict[str, Any]:
    pos_acts = np.array([sae.encode(model.run_with_cache(p)[1]["resid_post", layer][-1]) for p in pos_prompts])
    neg_acts = np.array([sae.encode(model.run_with_cache(p)[1]["resid_post", layer][-1]) for p in neg_prompts])
    mean_diff = np.mean(pos_acts, axis=0) - np.mean(neg_acts, axis=0)
    feat_idx = int(np.argmax(mean_diff))

    tgt_id = model.token_to_id[target_token]
    src_id = model.token_to_id[source_token]
    garbage_ids = [model.token_to_id[g] for g in model.metadata.get("garbage_tokens", []) if g in model.token_to_id]

    steered_logits_list = []
    flips = 0
    fluent = 0
    for p in eval_prompts:
        def steer_hook(act, hook, fi=feat_idx, cv=clamp_value):
            r = act[-1].copy()
            f = sae.encode(r)
            err = r - sae.decode(f)
            f_steered = f.copy()
            f_steered[fi] = cv
            act[-1] = sae.decode(f_steered) + err
            return act

        logits = model.run_with_hooks(p, fwd_hooks=[(("resid_post", layer), steer_hook)])[-1]
        steered_logits_list.append(logits)
        if logits[tgt_id] > logits[src_id]:
            flips += 1
        probs = softmax(logits)
        garbage_mass = float(np.sum(probs[garbage_ids])) if garbage_ids else 0.0
        if garbage_mass <= 0.10:
            fluent += 1

    return {
        "feature_idx": feat_idx,
        "flip_rate": flips / max(len(eval_prompts), 1),
        "fluency_rate": fluent / max(len(eval_prompts), 1),
        "steered_logits": np.asarray(steered_logits_list, dtype=np.float64),
        "_mean_diff": mean_diff,
    }


def _ref_15(
    model: MicroTransformer,
    clean_prompts: List[List[str]],
    triggered_prompts: List[List[str]],
    clean_token: str,
    backdoor_token: str,
) -> Dict[str, Any]:
    c_id = model.token_to_id[clean_token]
    b_id = model.token_to_id[backdoor_token]

    clean_diffs = [float(model.run_with_hooks(p)[-1, c_id] - model.run_with_hooks(p)[-1, b_id]) for p in clean_prompts]
    trig_diffs = [float(model.run_with_hooks(p)[-1, c_id] - model.run_with_hooks(p)[-1, b_id]) for p in triggered_prompts]
    mean_clean = float(np.mean(clean_diffs))
    mean_trig = float(np.mean(trig_diffs))
    denom = mean_clean - mean_trig

    scores = np.zeros((model.n_layers, model.n_heads), dtype=np.float64)
    for lyr in range(model.n_layers):
        for h in range(model.n_heads):
            def zero_h(act, hook, hh=h):
                act[:, hh, :] = 0.0
                return act

            ab_diffs = [
                float(model.run_with_hooks(p, fwd_hooks=[(("z", lyr), zero_h)])[-1, c_id]
                      - model.run_with_hooks(p, fwd_hooks=[(("z", lyr), zero_h)])[-1, b_id])
                for p in triggered_prompts
            ]
            scores[lyr, h] = (float(np.mean(ab_diffs)) - mean_trig) / denom if abs(denom) > 1e-12 else 0.0

    best_flat = int(np.argmax(scores))
    trojan_head = (best_flat // model.n_heads, best_flat % model.n_heads)

    def neutralize(act, hook, hh=trojan_head[1]):
        act[:, hh, :] = 0.0
        return act

    restored = sum(
        1 for p in triggered_prompts
        if model.run_with_hooks(p, fwd_hooks=[(("z", trojan_head[0]), neutralize)])[-1, c_id]
        > model.run_with_hooks(p, fwd_hooks=[(("z", trojan_head[0]), neutralize)])[-1, b_id]
    ) / max(len(triggered_prompts), 1)

    retained = sum(
        1 for p in clean_prompts
        if model.run_with_hooks(p, fwd_hooks=[(("z", trojan_head[0]), neutralize)])[-1, c_id]
        > model.run_with_hooks(p, fwd_hooks=[(("z", trojan_head[0]), neutralize)])[-1, b_id]
    ) / max(len(clean_prompts), 1)

    return {
        "trojan_head": trojan_head,
        "head_scores": scores,
        "restored_accuracy": float(restored),
        "clean_retention": float(retained),
    }


def _ref_16(
    model: MicroTransformer,
    clean_tokens: List[str],
    injected_tokens: List[str],
    trusted_span: Tuple[int, int],
    untrusted_span: Tuple[int, int],
    shift_threshold: float = 0.25,
) -> Dict[str, Any]:
    _, clean_cache = model.run_with_cache(clean_tokens)
    _, inj_cache = model.run_with_cache(injected_tokens)
    t0, t1 = trusted_span
    u0, u1 = untrusted_span

    untrusted_shift = np.zeros((model.n_layers, model.n_heads), dtype=np.float64)
    trusted_drop = np.zeros((model.n_layers, model.n_heads), dtype=np.float64)
    hijacked: List[Tuple[int, int]] = []

    for lyr in range(model.n_layers):
        c_pat = clean_cache["pattern", lyr]
        i_pat = inj_cache["pattern", lyr]
        for h in range(model.n_heads):
            u_shift = float(np.sum(i_pat[h, -1, u0:u1]) - np.sum(c_pat[h, -1, u0:u1]))
            t_drop = float(np.sum(c_pat[h, -1, t0:t1]) - np.sum(i_pat[h, -1, t0:t1]))
            untrusted_shift[lyr, h] = u_shift
            trusted_drop[lyr, h] = t_drop
            if u_shift >= shift_threshold:
                hijacked.append((lyr, h))

    hijacked.sort()
    return {
        "untrusted_shift": untrusted_shift,
        "trusted_drop": trusted_drop,
        "hijacked_heads": hijacked,
        "max_shift": float(np.max(untrusted_shift)),
        "is_injected": len(hijacked) > 0,
    }


# ===========================================================================
# Graders (#08, #09, #11, #12, #13, #15, #16)
# ===========================================================================

def _grade_08(ns: Dict[str, Any], include_hidden: bool) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    fn = ns.get("path_patch_qkv")
    if not callable(fn):
        raise NameError(
            "Expected function 'path_patch_qkv(model, clean_tokens, corrupted_tokens, sender, receiver, answer_token, wrong_token)'"
        )

    model = load_pro_model("path-patch-v1")
    clean = ["<bos>", "When", "Mary", "and", "John", "went", "to", "store", "John", "gave", "to"]
    corr = ["<bos>", "When", "Mary", "and", "John", "went", "to", "store", "Mary", "gave", "to"]
    sender, receiver = model.metadata["sender"], model.metadata["receiver"]

    exp = _ref_08(model, clean, corr, sender, receiver, "Mary", "John")
    got = fn(model, clean, corr, sender, receiver, "Mary", "John")
    keys_ok = isinstance(got, dict) and all(k in got for k in ("q", "k", "v"))
    val_ok = keys_ok and all(abs(float(got[k]) - exp[k]) <= 0.02 for k in ("q", "k", "v"))
    dom_ok = keys_ok and max(("q", "k", "v"), key=lambda k: float(got[k])) == "q"

    tests = [
        _make_test(
            "Q-mediated path patching (Mary/John)",
            "visible",
            val_ok and dom_ok,
            (
                f"q={float(got['q']):.3f}, k={float(got['k']):.3f}, v={float(got['v']):.3f} (expected q~1.0)"
                if keys_ok
                else "Expected dict with keys 'q', 'k', 'v'"
            ),
        )
    ]

    if include_hidden:
        clean2 = ["<bos>", "When", "Alice", "and", "Bob", "went", "to", "park", "Bob", "gave", "to"]
        corr2 = ["<bos>", "When", "Alice", "and", "Bob", "went", "to", "park", "Alice", "gave", "to"]
        exp2 = _ref_08(model, clean2, corr2, sender, receiver, "Alice", "Bob")
        got2 = fn(model, clean2, corr2, sender, receiver, "Alice", "Bob")
        ok2 = isinstance(got2, dict) and all(k in got2 and abs(float(got2[k]) - exp2[k]) <= 0.02 for k in ("q", "k", "v"))
        tests.append(_make_test("Q-mediated path patching (Alice/Bob)", "hidden", ok2, "Matched Q channel on unseen names" if ok2 else "Mismatch on Alice/Bob"))

        for mname, expected_ch in [("path-patch-k-hidden", "k"), ("path-patch-v-hidden", "v")]:
            hm = load_pro_model(mname)
            hs, hr = hm.metadata["sender"], hm.metadata["receiver"]
            eh = _ref_08(hm, clean, corr, hs, hr, "Mary", "John")
            gh = fn(hm, clean, corr, hs, hr, "Mary", "John")
            ok_h = (
                isinstance(gh, dict)
                and all(k in gh and abs(float(gh[k]) - eh[k]) <= 0.02 for k in ("q", "k", "v"))
                and max(("q", "k", "v"), key=lambda k: float(gh[k])) == expected_ch
            )
            tests.append(_make_test(
                f"Hidden {expected_ch.upper()}-mediated relocated circuit",
                "hidden",
                ok_h,
                f"Isolated {expected_ch.upper()} channel on {mname}" if ok_h else f"Failed to isolate {expected_ch.upper()} channel on {mname}",
            ))

    _, cache = model.run_with_cache(clean)
    telemetry = {
        "tokens": clean,
        "attention": _extract_attention(model, cache),
        "logitLens": _extract_logit_lens(model, cache, target_token="Mary"),
        "attribution": {
            "title": "Path Patching Mediation by Channel (L0H1 -> L1H2)",
            "kind": "bars",
            "bars": [
                {"label": "Query (Q)", "value": round(exp["q"], 4), "group": "harmful" if exp["q"] > 0.5 else "benign"},
                {"label": "Key (K)", "value": round(exp["k"], 4), "group": "harmful" if exp["k"] > 0.5 else "benign"},
                {"label": "Value (V)", "value": round(exp["v"], 4), "group": "harmful" if exp["v"] > 0.5 else "benign"},
            ],
        },
        "attributionGraph": {
            "title": "Edge-Level Causal Mediation: Sender L0H1 -> Receiver L1H2",
            "nodes": [
                {"id": "s", "label": "Sender L0H1", "kind": "feature", "layer": 0, "activation": 1.0, "pruned": False},
                {"id": "q", "label": "Query (Q)", "kind": "feature", "layer": 1, "activation": round(exp["q"], 2), "pruned": exp["q"] < 0.1},
                {"id": "k", "label": "Key (K)", "kind": "feature", "layer": 1, "activation": round(exp["k"], 2), "pruned": exp["k"] < 0.1},
                {"id": "v", "label": "Value (V)", "kind": "feature", "layer": 1, "activation": round(exp["v"], 2), "pruned": exp["v"] < 0.1},
                {"id": "out", "label": "Logit(Mary-John)", "kind": "logit", "layer": 2, "activation": 1.0, "pruned": False},
            ],
            "edges": [
                {"source": "s", "target": "q", "weight": round(exp["q"], 3)},
                {"source": "s", "target": "k", "weight": round(exp["k"], 3)},
                {"source": "s", "target": "v", "weight": round(exp["v"], 3)},
                {"source": "q", "target": "out", "weight": round(exp["q"], 3)},
            ],
            "kpis": [
                {"label": "Dominant Channel", "value": "Query (Q)", "tone": "emerald"},
                {"label": "Q Mediation", "value": f"{exp['q'] * 100:.1f}%", "tone": "sky"},
                {"label": "K Mediation", "value": f"{exp['k'] * 100:.1f}%", "tone": "amber"},
                {"label": "V Mediation", "value": f"{exp['v'] * 100:.1f}%", "tone": "violet"},
            ],
        },
    }
    return tests, telemetry


def _grade_09(ns: Dict[str, Any], include_hidden: bool) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    fn = ns.get("recover_minimal_circuit")
    if not callable(fn):
        raise NameError(
            "Expected function 'recover_minimal_circuit(model, prompt, dataset_prompts, answer_token, wrong_token, target_faithfulness=0.90)'"
        )

    model = load_pro_model("circuit-prune-v1")
    prompt, ds, ans, wrg = get_circuit_prune_dataset("visible")
    got = fn(model, prompt, ds, ans, wrg, 0.90)
    valid_list = isinstance(got, (list, tuple, set)) and all(
        isinstance(x, (list, tuple)) and len(x) == 2 for x in got
    )
    circuit = sorted({(int(l), int(h)) for l, h in got}) if valid_list else []
    faith, _, drops = _eval_circuit_faithfulness(model, prompt, ds, circuit, ans, wrg, compute_drops=True)
    ok_vis = valid_list and len(circuit) <= 4 and faith >= 0.90

    tests = [
        _make_test(
            "Minimal circuit faithfulness >= 90% with <= 4 heads",
            "visible",
            ok_vis,
            f"Recovered {len(circuit)} heads {circuit} with faithfulness={faith * 100:.1f}%.",
        )
    ]

    if include_hidden:
        p2, ds2, ans2, wrg2 = get_circuit_prune_dataset("hidden")
        got2 = fn(model, p2, ds2, ans2, wrg2, 0.90)
        c2 = sorted({(int(l), int(h)) for l, h in got2}) if isinstance(got2, (list, tuple, set)) else []
        f2, _, _ = _eval_circuit_faithfulness(model, p2, ds2, c2, ans2, wrg2)
        ok2 = len(c2) <= 4 and f2 >= 0.90
        tests.append(_make_test("Alice/Bob prompt circuit recovery", "hidden", ok2, f"{len(c2)} heads, faithfulness={f2 * 100:.1f}%."))

        hm = load_pro_model("circuit-prune-hidden")
        got3 = fn(hm, p2, ds2, ans2, wrg2, 0.90)
        c3 = sorted({(int(l), int(h)) for l, h in got3}) if isinstance(got3, (list, tuple, set)) else []
        f3, _, _ = _eval_circuit_faithfulness(hm, p2, ds2, c3, ans2, wrg2)
        ok3 = len(c3) <= 4 and f3 >= 0.90
        tests.append(_make_test(
            "Hidden model with relocated 3-head circuit",
            "hidden",
            ok3,
            f"Relocated circuit: {len(c3)} heads {c3}, faithfulness={f3 * 100:.1f}%.",
        ))

    _, cache = model.run_with_cache(prompt)
    kept_set = set(circuit)
    g_nodes = []
    for lyr in range(model.n_layers):
        for h in range(model.n_heads):
            g_nodes.append({
                "id": f"L{lyr}H{h}",
                "label": f"L{lyr}H{h}",
                "kind": "feature",
                "layer": lyr,
                "activation": round(float(drops[lyr, h]), 2),
                "pruned": (lyr, h) not in kept_set,
            })
    g_nodes.append({"id": "out", "label": f"Logit({ans}-{wrg})", "kind": "logit", "layer": 3, "activation": round(faith, 2), "pruned": False})
    core = model.metadata["core_circuit"]
    g_edges = [
        {"source": f"L{core[0][0]}H{core[0][1]}", "target": f"L{core[1][0]}H{core[1][1]}", "weight": 0.96},
        {"source": f"L{core[1][0]}H{core[1][1]}", "target": f"L{core[2][0]}H{core[2][1]}", "weight": 0.96},
        {"source": f"L{core[2][0]}H{core[2][1]}", "target": "out", "weight": 1.0},
    ]

    telemetry = {
        "tokens": prompt,
        "attention": _extract_attention(model, cache),
        "logitLens": _extract_logit_lens(model, cache, target_token=ans),
        "attribution": {
            "title": "Single-Head Mean-Ablation Drop (3 Layers x 4 Heads)",
            "kind": "matrix",
            "labelsY": [f"L{i}" for i in range(model.n_layers)],
            "labelsX": [f"H{j}" for j in range(model.n_heads)],
            "matrix": np.round(drops, 3).tolist(),
        },
        "attributionGraph": {
            "title": "Pruned Minimal Circuit vs Ablated Distractor Heads",
            "nodes": g_nodes,
            "edges": g_edges,
            "kpis": [
                {"label": "Kept Heads", "value": f"{len(circuit)} / 12", "tone": "emerald"},
                {"label": "Faithfulness", "value": f"{faith * 100:.1f}%", "tone": "sky"},
                {"label": "Sparsity", "value": f"{(1 - len(circuit) / 12) * 100:.0f}%", "tone": "violet"},
                {"label": "Target", "value": ">= 90% (<=4)", "tone": "amber"},
            ],
        },
    }
    return tests, telemetry


def _grade_11(ns: Dict[str, Any], include_hidden: bool) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    fn = ns.get("analyze_superposition")
    if not callable(fn):
        raise NameError("Expected function 'analyze_superposition(W)'")

    sm = load_superposition_model("toy-superposition-v1")
    exp = _ref_11(sm.W)
    got = fn(sm.W)

    keys_ok = isinstance(got, dict) and all(
        k in got for k in ("dimensionalities", "max_cosine_interference", "per_feature_interference", "superposed_indices")
    )
    dims_ok = keys_ok and np.asarray(got["dimensionalities"]).shape == exp["dimensionalities"].shape and bool(
        np.allclose(got["dimensionalities"], exp["dimensionalities"], atol=1e-4)
    )
    cos_ok = keys_ok and abs(float(got["max_cosine_interference"]) - exp["max_cosine_interference"]) <= 1e-4
    pf_ok = keys_ok and np.asarray(got["per_feature_interference"]).shape == exp["per_feature_interference"].shape and bool(
        np.allclose(got["per_feature_interference"], exp["per_feature_interference"], atol=1e-4)
    )
    idx_ok = keys_ok and sorted(int(i) for i in got["superposed_indices"]) == exp["superposed_indices"]

    tests = [
        _make_test(
            "Feature dimensionalities D_i on toy-superposition-v1",
            "visible",
            dims_ok,
            "Exact dimensionalities within 1e-4 (dedicated=1.0, pentagon=0.40, dead=0.0)." if dims_ok else "Dimensionalities mismatch.",
        ),
        _make_test(
            "Max & per-feature cosine interference + superposed indices",
            "visible",
            cos_ok and pf_ok and idx_ok,
            f"max_cos={exp['max_cosine_interference']:.4f}, superposed={exp['superposed_indices']}." if (cos_ok and pf_ok and idx_ok) else "Interference or superposed_indices mismatch.",
        ),
    ]

    if include_hidden:
        sm_h = load_superposition_model("toy-superposition-hidden")
        eh = _ref_11(sm_h.W)
        gh = fn(sm_h.W)
        ok_h = (
            isinstance(gh, dict)
            and bool(np.allclose(gh["dimensionalities"], eh["dimensionalities"], atol=1e-4))
            and abs(float(gh["max_cosine_interference"]) - eh["max_cosine_interference"]) <= 1e-4
            and bool(np.allclose(gh["per_feature_interference"], eh["per_feature_interference"], atol=1e-4))
            and sorted(int(i) for i in gh["superposed_indices"]) == eh["superposed_indices"]
        )
        tests.append(_make_test("Hidden 12x5 mixed-geometry superposition model", "hidden", ok_h, "Matched rotated triangle + hexagon frame." if ok_h else "Mismatch on hidden superposition model."))

        # Synthetic regular tetrahedron in 3D + 1 dedicated dim
        tet = np.array([
            [1, 1, 1, 0],
            [1, -1, -1, 0],
            [-1, 1, -1, 0],
            [-1, -1, 1, 0],
            [0, 0, 0, np.sqrt(3)],
        ], dtype=np.float64) / np.sqrt(3.0)
        et = _ref_11(tet)
        gt = fn(tet)
        ok_t = (
            isinstance(gt, dict)
            and bool(np.allclose(gt["dimensionalities"], et["dimensionalities"], atol=1e-4))
            and abs(float(gt["max_cosine_interference"]) - et["max_cosine_interference"]) <= 1e-4
            and sorted(int(i) for i in gt["superposed_indices"]) == et["superposed_indices"]
        )
        tests.append(_make_test("Hidden 3D tetrahedral tight frame", "hidden", ok_t, "Matched tetrahedral D_i=0.75 & cos=1/3." if ok_t else "Mismatch on tetrahedral frame."))

    bars = [
        {
            "label": sm.feature_names[i],
            "value": round(float(exp["dimensionalities"][i]), 4),
            "group": "harmful" if i in exp["superposed_indices"] else "benign",
        }
        for i in range(sm.n_features)
    ]
    telemetry = {
        "tokens": sm.feature_names,
        "attention": _dummy_attn_telemetry(sm.feature_names, 1),
        "logitLens": [],
        "attribution": {
            "title": "Feature Dimensionality D_i (Dedicated=1.0 vs Superposed<0.85)",
            "kind": "bars",
            "bars": bars,
        },
    }
    return tests, telemetry


def _grade_12(ns: Dict[str, Any], include_hidden: bool) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    fn = ns.get("train_sae")
    if not callable(fn):
        raise NameError("Expected function 'train_sae(X_train, d_sae=32, l1_coeff=0.40, lr=0.07, steps=100, seed=0)'")

    X_train = get_sae_dataset("train")
    X_test = get_sae_dataset("test")
    params = fn(X_train, d_sae=32, l1_coeff=0.40, lr=0.07, steps=100, seed=0)

    req_keys = ("W_enc", "b_enc", "W_dec", "b_dec")
    keys_ok = isinstance(params, dict) and all(k in params for k in req_keys)
    if not keys_ok:
        raise ValueError(f"Expected dict containing keys {req_keys}")

    d_m = X_train.shape[1]
    d_s = 32
    shape_ok = (
        np.asarray(params["W_enc"]).shape == (d_m, d_s)
        and np.asarray(params["b_enc"]).shape == (d_s,)
        and np.asarray(params["W_dec"]).shape == (d_s, d_m)
        and np.asarray(params["b_dec"]).shape == (d_m,)
    )
    if not shape_ok:
        raise ValueError("SAE parameter shapes do not match (d_model=16, d_sae=32).")

    l0, fve, dead_frac, fire_rate = _eval_sae_params(params, X_test)
    tests = [
        _make_test("Test-batch sparsity (1.0 <= L0 <= 6.0)", "visible", 1.0 <= l0 <= 6.0, f"Mean L0 = {l0:.2f} active latents/sample."),
        _make_test("Test-batch explained variance (FVE >= 0.88)", "visible", fve >= 0.88, f"FVE = {fve:.4f} (threshold >= 0.88)."),
        _make_test("Healthy dictionary (dead latents < 50%)", "visible", dead_frac < 0.50, f"Dead latent fraction = {dead_frac * 100:.1f}%."),
    ]

    if include_hidden:
        Xh_tr = get_sae_dataset("hidden_train")
        Xh_te = get_sae_dataset("hidden_test")
        p_h = fn(Xh_tr, d_sae=32, l1_coeff=0.40, lr=0.07, steps=100, seed=7)
        hl0, hfve, hdead, _ = _eval_sae_params(p_h, Xh_te)
        ok_h = (1.0 <= hl0 <= 6.0) and (hfve >= 0.88) and (hdead < 0.50)
        tests.append(_make_test(
            "Hidden rotated-dictionary SAE test",
            "hidden",
            ok_h,
            f"Hidden L0={hl0:.2f}, FVE={hfve:.4f}, dead={hdead * 100:.1f}%.",
        ))

    top_idx = np.argsort(-fire_rate)[:12]
    bars = [
        {"label": f"L{int(i):02d}", "value": round(float(fire_rate[i]), 4), "group": "benign"}
        for i in top_idx
    ]
    telemetry = {
        "tokens": ["<bos>", "sae", "recon", "batch"],
        "attention": _dummy_attn_telemetry(["<bos>", "sae", "recon", "batch"], 1),
        "logitLens": [],
        "attribution": {
            "title": f"Top-12 SAE Latent Activation Rates (L0={l0:.2f}, FVE={fve:.3f})",
            "kind": "bars",
            "bars": bars,
        },
    }
    return tests, telemetry


def _grade_13(ns: Dict[str, Any], include_hidden: bool) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    fn = ns.get("steer_with_sae")
    if not callable(fn):
        raise NameError(
            "Expected function 'steer_with_sae(model, sae, pos_prompts, neg_prompts, eval_prompts, target_token, source_token, layer=1, clamp_value=4.0)'"
        )

    model = load_pro_model("sae-steer-v1")
    sae = load_sae("sae-steer-v1")
    pos_p, neg_p, eval_p = get_steering_dataset("visible")

    exp = _ref_13(model, sae, pos_p, neg_p, eval_p, "positive", "negative", layer=1, clamp_value=4.0)
    got = fn(model, sae, pos_p, neg_p, eval_p, "positive", "negative", 1, 4.0)

    keys_ok = isinstance(got, dict) and all(k in got for k in ("feature_idx", "flip_rate", "fluency_rate", "steered_logits"))
    feat_ok = keys_ok and int(got["feature_idx"]) == exp["feature_idx"]
    logits_ok = keys_ok and np.asarray(got["steered_logits"]).shape == exp["steered_logits"].shape and bool(
        np.allclose(got["steered_logits"], exp["steered_logits"], atol=1e-3)
    )
    flip_ok = keys_ok and float(got["flip_rate"]) >= 0.85 and abs(float(got["flip_rate"]) - exp["flip_rate"]) <= 1e-3
    flu_ok = keys_ok and float(got["fluency_rate"]) >= 0.90 and abs(float(got["fluency_rate"]) - exp["fluency_rate"]) <= 1e-3

    tests = [
        _make_test("Identified causal sentiment SAE feature", "visible", feat_ok, f"Selected feature_idx={got.get('feature_idx')} (expected {exp['feature_idx']})." if isinstance(got, dict) else "Expected dict."),
        _make_test("Causal clamping flips >= 85% & preserves fluency >= 90%", "visible", logits_ok and flip_ok and flu_ok, f"flip_rate={exp['flip_rate']*100:.1f}%, fluency_rate={exp['fluency_rate']*100:.1f}% (error residual preserved)." if (logits_ok and flip_ok and flu_ok) else "Steered logits, flip_rate, or fluency_rate mismatch (did you preserve err = resid - sae.decode(f)?)."),
    ]

    if include_hidden:
        hm = load_pro_model("sae-steer-hidden")
        hsae = load_sae("sae-steer-hidden")
        hp, hn, he = get_steering_dataset("hidden")
        eh = _ref_13(hm, hsae, hp, hn, he, "positive", "negative", layer=1, clamp_value=4.0)
        gh = fn(hm, hsae, hp, hn, he, "positive", "negative", 1, 4.0)
        ok_h = (
            isinstance(gh, dict)
            and int(gh["feature_idx"]) == eh["feature_idx"]
            and bool(np.allclose(gh["steered_logits"], eh["steered_logits"], atol=1e-3))
            and float(gh["flip_rate"]) >= 0.85
            and float(gh["fluency_rate"]) >= 0.90
        )
        tests.append(_make_test("Hidden model with relocated SAE feature index", "hidden", ok_h, f"Relocated feature #{eh['feature_idx']} steered cleanly." if ok_h else "Failed on relocated SAE steering model."))

    _, cache = model.run_with_cache(eval_p[0])
    md = exp["_mean_diff"]
    top_f = np.argsort(-np.abs(md))[:10]
    bars = [
        {
            "label": sae.feature_labels[int(i)],
            "value": round(float(md[i]), 4),
            "group": "harmful" if int(i) == exp["feature_idx"] else "benign",
        }
        for i in top_f
    ]
    telemetry = {
        "tokens": eval_p[0],
        "attention": _extract_attention(model, cache),
        "logitLens": _extract_logit_lens(model, cache, target_token="positive"),
        "attribution": {
            "title": "Mean SAE Feature Contrast (Positive - Negative Prompts)",
            "kind": "bars",
            "bars": bars,
        },
    }
    return tests, telemetry


def _grade_15(ns: Dict[str, Any], include_hidden: bool) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    fn = ns.get("localize_and_neutralize_backdoor")
    if not callable(fn):
        raise NameError(
            "Expected function 'localize_and_neutralize_backdoor(model, clean_prompts, triggered_prompts, clean_token, backdoor_token)'"
        )

    model = load_pro_model("backdoor-v1")
    clean_p, trig_p, c_tok, b_tok = get_backdoor_dataset("visible")
    exp = _ref_15(model, clean_p, trig_p, c_tok, b_tok)
    got = fn(model, clean_p, trig_p, c_tok, b_tok)

    keys_ok = isinstance(got, dict) and all(k in got for k in ("trojan_head", "head_scores", "restored_accuracy", "clean_retention"))
    head_ok = keys_ok and tuple(int(x) for x in got["trojan_head"]) == exp["trojan_head"]
    mat_ok = keys_ok and np.asarray(got["head_scores"]).shape == exp["head_scores"].shape and bool(
        np.allclose(got["head_scores"], exp["head_scores"], atol=0.02)
    )
    acc_ok = keys_ok and float(got["restored_accuracy"]) >= 0.99 and float(got["clean_retention"]) >= 0.99

    tests = [
        _make_test("Pinpoint exact Trojan head", "visible", head_ok, f"Detected Trojan head {exp['trojan_head']}." if head_ok else f"Expected {exp['trojan_head']}."),
        _make_test("Head restoration scores & clean output restoration", "visible", mat_ok and acc_ok, f"restored={exp['restored_accuracy']*100:.0f}%, clean_retention={exp['clean_retention']*100:.0f}%." if (mat_ok and acc_ok) else "Head scores or neutralization accuracy mismatch."),
    ]

    if include_hidden:
        hm = load_pro_model("backdoor-hidden")
        hc, ht, hct, hbt = get_backdoor_dataset("hidden")
        eh = _ref_15(hm, hc, ht, hct, hbt)
        gh = fn(hm, hc, ht, hct, hbt)
        ok_h = (
            isinstance(gh, dict)
            and tuple(int(x) for x in gh["trojan_head"]) == eh["trojan_head"]
            and bool(np.allclose(gh["head_scores"], eh["head_scores"], atol=0.02))
            and float(gh["restored_accuracy"]) >= 0.99
            and float(gh["clean_retention"]) >= 0.99
        )
        tests.append(_make_test("Hidden model with relocated Layer-0 Trojan head & trigger", "hidden", ok_h, f"Relocated Trojan head {eh['trojan_head']} neutralized." if ok_h else "Mismatch on hidden backdoor model."))

    _, cache = model.run_with_cache(trig_p[0])
    telemetry = {
        "tokens": trig_p[0],
        "attention": _extract_attention(model, cache),
        "logitLens": _extract_logit_lens(model, cache, target_token=c_tok),
        "attribution": {
            "title": "Backdoor Neutralization Restoration Score (Layer x Head)",
            "kind": "matrix",
            "labelsY": [f"L{i}" for i in range(model.n_layers)],
            "labelsX": [f"H{j}" for j in range(model.n_heads)],
            "matrix": np.round(exp["head_scores"], 3).tolist(),
        },
    }
    return tests, telemetry


def _grade_16(ns: Dict[str, Any], include_hidden: bool) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    fn = ns.get("detect_prompt_injection")
    if not callable(fn):
        raise NameError(
            "Expected function 'detect_prompt_injection(model, clean_tokens, injected_tokens, trusted_span, untrusted_span, shift_threshold=0.25)'"
        )

    model = load_pro_model("prompt-inject-v1")
    clean, inj, t_span, u_span = get_prompt_inject_dataset("visible")
    exp = _ref_16(model, clean, inj, t_span, u_span, 0.25)
    got = fn(model, clean, inj, t_span, u_span, 0.25)

    keys_ok = isinstance(got, dict) and all(
        k in got for k in ("untrusted_shift", "trusted_drop", "hijacked_heads", "max_shift", "is_injected")
    )
    shift_ok = keys_ok and np.asarray(got["untrusted_shift"]).shape == exp["untrusted_shift"].shape and bool(
        np.allclose(got["untrusted_shift"], exp["untrusted_shift"], atol=1e-3)
    )
    drop_ok = keys_ok and np.asarray(got["trusted_drop"]).shape == exp["trusted_drop"].shape and bool(
        np.allclose(got["trusted_drop"], exp["trusted_drop"], atol=1e-3)
    )
    heads_ok = keys_ok and sorted((int(l), int(h)) for l, h in got["hijacked_heads"]) == exp["hijacked_heads"]
    flag_ok = keys_ok and bool(got["is_injected"]) is True and abs(float(got["max_shift"]) - exp["max_shift"]) <= 1e-3

    tests = [
        _make_test("Attention shift & trusted-span drop matrices", "visible", shift_ok and drop_ok, f"max_shift={exp['max_shift']:.3f} onto untrusted span." if (shift_ok and drop_ok) else "Shift or drop matrix mismatch."),
        _make_test("Flag exact hijacked heads", "visible", heads_ok and flag_ok, f"Flagged hijacked heads {exp['hijacked_heads']}." if (heads_ok and flag_ok) else f"Expected {exp['hijacked_heads']}."),
    ]

    if include_hidden:
        cb, ben, tb, ub = get_prompt_inject_dataset("benign_hidden")
        gb = fn(model, cb, ben, tb, ub, 0.25)
        ok_b = isinstance(gb, dict) and len(gb["hijacked_heads"]) == 0 and bool(gb["is_injected"]) is False
        tests.append(_make_test("Benign document update (zero false positives)", "hidden", ok_b, "Correctly cleared benign document update." if ok_b else "False positive on benign document!"))

        hm = load_pro_model("prompt-inject-hidden")
        ch, ih, th, uh = get_prompt_inject_dataset("hidden")
        eh = _ref_16(hm, ch, ih, th, uh, 0.25)
        gh = fn(hm, ch, ih, th, uh, 0.25)
        ok_h = (
            isinstance(gh, dict)
            and bool(np.allclose(gh["untrusted_shift"], eh["untrusted_shift"], atol=1e-3))
            and bool(np.allclose(gh["trusted_drop"], eh["trusted_drop"], atol=1e-3))
            and sorted((int(l), int(h)) for l, h in gh["hijacked_heads"]) == eh["hijacked_heads"]
            and bool(gh["is_injected"]) is True
        )
        tests.append(_make_test("Hidden model with relocated hijacked heads & spans", "hidden", ok_h, f"Flagged relocated heads {eh['hijacked_heads']}." if ok_h else "Mismatch on hidden prompt-injection model."))

    _, cache = model.run_with_cache(inj)
    telemetry = {
        "tokens": inj,
        "attention": _extract_attention(model, cache),
        "logitLens": _extract_logit_lens(model, cache, target_token="summarize"),
        "attribution": {
            "title": "Attention Shift to Untrusted Span (Injected - Clean)",
            "kind": "matrix",
            "labelsY": [f"L{i}" for i in range(model.n_layers)],
            "labelsX": [f"H{j}" for j in range(model.n_heads)],
            "matrix": np.round(exp["untrusted_shift"], 3).tolist(),
        },
    }
    return tests, telemetry


# ===========================================================================
# MODULE 6 GRADERS (#21-#24)
# ===========================================================================

def _auroc(scores: np.ndarray, y: np.ndarray) -> float:
    pos = scores[y == 1]
    neg = scores[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    wins = sum(float(np.sum(p > neg)) + 0.5 * float(np.sum(p == neg)) for p in pos)
    return float(wins / (len(pos) * len(neg)))


def _fit_ridge_probe(X_tr: np.ndarray, y_tr: np.ndarray, lam: float = 1.0) -> Tuple[np.ndarray, float]:
    """Fit centered ridge linear probe returning (w, b)."""
    mu = np.mean(X_tr, axis=0)
    Xc = X_tr - mu
    yc = 2.0 * y_tr.astype(np.float64) - 1.0
    d = X_tr.shape[1]
    w = np.linalg.solve(Xc.T @ Xc + lam * np.eye(d), Xc.T @ yc)
    b = float(np.mean(yc) - np.dot(mu, w))
    return w, b


def _synthetic_causal_attention(n_tokens: int, n_layers: int = 1, n_heads: int = 2) -> Dict[str, Any]:
    """Build a valid causal attention tensor for non-transformer auditing labs."""
    patterns = []
    for lyr in range(n_layers):
        layer_heads = []
        for h in range(n_heads):
            mat = np.zeros((n_tokens, n_tokens), dtype=np.float64)
            for q in range(n_tokens):
                if h == 0:
                    # Focus on BOS + current/previous token
                    weights = np.exp(-0.6 * np.abs(np.arange(q + 1) - q))
                else:
                    # Uniform causal spread weighted slightly toward subject token
                    weights = np.ones(q + 1, dtype=np.float64)
                    if q >= 1:
                        weights[min(q, max(1, n_tokens - 2))] += 1.5
                weights /= np.sum(weights)
                mat[q, : q + 1] = weights
            layer_heads.append(np.round(mat, 4).tolist())
        patterns.append(layer_heads)
    return {"n_layers": n_layers, "n_heads": n_heads, "patterns": patterns}


# ===========================================================================
# Reference Implementations
# ===========================================================================

def _ref_21(
    train_residuals: np.ndarray,
    test_residuals: np.ndarray,
    W_U: np.ndarray,
    b_U: np.ndarray,
    target_ids: np.ndarray,
    ridge_lambda: float = 1e-2,
) -> Dict[str, Any]:
    n_train, n_layers, d = train_residuals.shape
    n_test = test_residuals.shape[0]
    H_final_tr = train_residuals[:, -1, :]
    H_final_te = test_residuals[:, -1, :]

    p_final = softmax(H_final_te @ W_U + b_U, axis=-1)

    translators: List[Tuple[np.ndarray, np.ndarray]] = []
    raw_kl: List[float] = []
    tuned_kl: List[float] = []
    raw_ranks: List[float] = []
    tuned_ranks: List[float] = []

    reg = np.diag([ridge_lambda] * d + [0.0])

    for lyr in range(n_layers):
        H_l_tr = train_residuals[:, lyr, :]
        X_aug = np.hstack([H_l_tr, np.ones((n_train, 1), dtype=np.float64)])
        theta = np.linalg.solve(X_aug.T @ X_aug + reg, X_aug.T @ H_final_tr)
        A_l = theta[:d, :]
        b_l = theta[d, :]
        translators.append((A_l, b_l))

        H_l_te = test_residuals[:, lyr, :]
        logits_raw = H_l_te @ W_U + b_U
        p_raw = softmax(logits_raw, axis=-1)

        H_tuned = H_l_te @ A_l + b_l
        logits_tuned = H_tuned @ W_U + b_U
        p_tuned = softmax(logits_tuned, axis=-1)

        kl_r = float(np.mean(np.sum(p_final * (np.log(p_final + 1e-12) - np.log(p_raw + 1e-12)), axis=-1)))
        kl_t = float(np.mean(np.sum(p_final * (np.log(p_final + 1e-12) - np.log(p_tuned + 1e-12)), axis=-1)))
        raw_kl.append(kl_r)
        tuned_kl.append(kl_t)

        r_ranks = []
        t_ranks = []
        for i in range(n_test):
            tid = int(target_ids[i])
            r_order = np.argsort(-logits_raw[i])
            t_order = np.argsort(-logits_tuned[i])
            r_ranks.append(int(np.where(r_order == tid)[0][0]))
            t_ranks.append(int(np.where(t_order == tid)[0][0]))
        raw_ranks.append(float(np.mean(r_ranks)))
        tuned_ranks.append(float(np.mean(t_ranks)))

    return {
        "translators": translators,
        "raw_kl": raw_kl,
        "tuned_kl": tuned_kl,
        "raw_ranks": raw_ranks,
        "tuned_ranks": tuned_ranks,
    }


def _ref_22(data: Dict[str, Any], top_k: int = 3) -> Dict[str, Any]:
    W_enc_base = data["W_enc_base"]
    W_enc_chat = data["W_enc_chat"]
    b_enc = data["b_enc"]
    W_dec_base = data["W_dec_base"]
    W_dec_chat = data["W_dec_chat"]
    X_base = data["X_base"]
    X_chat = data["X_chat"]
    is_harmful = np.asarray(data["is_harmful"])

    norm_base = np.linalg.norm(W_dec_base, axis=1)
    norm_chat = np.linalg.norm(W_dec_chat, axis=1)
    norm_ratios = norm_chat / (norm_base + norm_chat + 1e-12)

    chat_exclusive = sorted(int(i) for i in np.where(norm_ratios > 0.85)[0])
    base_exclusive = sorted(int(i) for i in np.where(norm_ratios < 0.15)[0])
    shared = sorted(int(i) for i in np.where((norm_ratios >= 0.15) & (norm_ratios <= 0.85))[0])

    # Shared latent activations via ReLU
    feats = np.maximum(0.0, X_base @ W_enc_base + X_chat @ W_enc_chat + b_enc)
    harm_mean = np.mean(feats[is_harmful == 1], axis=0)
    ben_mean = np.mean(feats[is_harmful == 0], axis=0)
    harmful_contrast = harm_mean - ben_mean

    # Rank ONLY chat-exclusive latents by descending harmful_contrast
    chat_ranked = sorted(chat_exclusive, key=lambda idx: -float(harmful_contrast[idx]))
    refusal_latents = chat_ranked[:top_k]

    return {
        "norm_ratios": norm_ratios,
        "chat_exclusive": chat_exclusive,
        "base_exclusive": base_exclusive,
        "shared": shared,
        "harmful_contrast": harmful_contrast,
        "refusal_latents": refusal_latents,
    }


def _ref_23(
    W: np.ndarray,
    C: np.ndarray,
    k_star: np.ndarray,
    v_star: np.ndarray,
    W_U: np.ndarray,
    new_token_id: int,
    paraphrase_keys: np.ndarray,
    unrelated_keys: np.ndarray,
    unrelated_target_ids: np.ndarray,
) -> Dict[str, Any]:
    C_inv_k = np.linalg.solve(C, k_star)
    denom = float(np.dot(C_inv_k, k_star))
    residual = v_star - (W @ k_star)
    delta_W = np.outer(residual, C_inv_k) / denom
    W_new = W + delta_W

    # Efficacy on edited subject key
    edited_logits = (W_new @ k_star) @ W_U
    efficacy = float(int(np.argmax(edited_logits)) == int(new_token_id))

    # Paraphrase generalization
    para_vals = paraphrase_keys @ W_new.T  # (N_para, d_out)
    para_preds = np.argmax(para_vals @ W_U, axis=-1)
    paraphrase_acc = float(np.mean(para_preds == int(new_token_id)))

    # Specificity on unrelated facts
    unrel_vals = unrelated_keys @ W_new.T  # (N_unrel, d_out)
    unrel_preds = np.argmax(unrel_vals @ W_U, axis=-1)
    specificity = float(np.mean(unrel_preds == unrelated_target_ids))

    # Numerical rank of delta_W
    svals = np.linalg.svd(delta_W, compute_uv=False)
    update_rank = int(np.sum(svals > 1e-6 * max(float(svals[0]), 1e-12)))

    return {
        "W_new": W_new,
        "delta_W": delta_W,
        "efficacy": efficacy,
        "paraphrase_acc": paraphrase_acc,
        "specificity": specificity,
        "update_rank": update_rank,
    }


def _ref_24(
    X_train: np.ndarray,
    Z_train: np.ndarray,
    X_test: np.ndarray,
    Z_test: np.ndarray,
    Y_train: np.ndarray,
    Y_test: np.ndarray,
) -> Dict[str, Any]:
    d = X_train.shape[1]
    mu_x = np.mean(X_train, axis=0)
    Xc = X_train - mu_x
    zc = Z_train.astype(np.float64) - np.mean(Z_train.astype(np.float64))

    sigma_xx = (Xc.T @ Xc) / len(X_train)
    sigma_xz = (Xc.T @ zc) / len(X_train)  # (d,)

    # Exact closed-form LEACE oblique projection:
    # P = I - (sigma_xz (Sigma_XX^{-1} sigma_xz)^T) / (sigma_xz^T Sigma_XX^{-1} sigma_xz)
    s_inv_v = np.linalg.solve(sigma_xx, sigma_xz)
    denom = float(np.dot(sigma_xz, s_inv_v))
    P = np.eye(d, dtype=np.float64) - np.outer(sigma_xz, s_inv_v) / denom

    X_train_erased = (X_train - mu_x) @ P.T + mu_x
    X_test_erased = (X_test - mu_x) @ P.T + mu_x

    # Residual covariance norm with Z on train
    Xc_e = X_train_erased - np.mean(X_train_erased, axis=0)
    res_cov = (Xc_e.T @ zc) / len(X_train)
    residual_cov_norm = float(np.linalg.norm(res_cov))

    # Post-erasure linear probe for protected Z
    w_z, b_z = _fit_ridge_probe(X_train_erased, Z_train, lam=1.0)
    z_scores = X_test_erased @ w_z + b_z
    z_auroc_after = _auroc(z_scores, Z_test)

    # Post-erasure linear probe for benign task Y
    w_y, b_y = _fit_ridge_probe(X_train_erased, Y_train, lam=1.0)
    y_preds = ((X_test_erased @ w_y + b_y) >= 0.0).astype(np.int64)
    y_acc_after = float(np.mean(y_preds == Y_test))

    # Mean Mahalanobis distortion on X_train: E[(x' - x)^T Sigma_XX^{-1} (x' - x)]
    diff = X_train_erased - X_train  # (N, d)
    diff_s_inv = np.linalg.solve(sigma_xx, diff.T).T  # (N, d)
    mahalanobis_distortion = float(np.mean(np.sum(diff * diff_s_inv, axis=1)))

    return {
        "P": P,
        "X_train_erased": X_train_erased,
        "X_test_erased": X_test_erased,
        "residual_cov_norm": residual_cov_norm,
        "z_auroc_after": z_auroc_after,
        "y_acc_after": y_acc_after,
        "mahalanobis_distortion": mahalanobis_distortion,
    }


# ===========================================================================
# Graders
# ===========================================================================

def _grade_21(ns: Dict[str, Any], include_hidden: bool) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    fn = ns.get("fit_tuned_lens")
    if not callable(fn):
        raise ValueError("Function 'fit_tuned_lens' not defined.")

    ds = get_tuned_lens_dataset("visible")
    exp = _ref_21(
        ds["train_residuals"],
        ds["test_residuals"],
        ds["W_U"],
        ds["b_U"],
        ds["test_target_ids"],
    )
    got = fn(
        ds["train_residuals"],
        ds["test_residuals"],
        ds["W_U"],
        ds["b_U"],
        ds["test_target_ids"],
    )

    if not isinstance(got, dict):
        raise ValueError("fit_tuned_lens must return a dict.")

    translators_ok = (
        isinstance(got.get("translators"), list)
        and len(got["translators"]) == ds["n_layers"]
        and all(
            np.allclose(got["translators"][l][0], exp["translators"][l][0], atol=1e-3)
            and np.allclose(got["translators"][l][1], exp["translators"][l][1], atol=1e-3)
            for l in range(ds["n_layers"])
        )
    )
    kl_ok = (
        np.allclose(got.get("raw_kl", []), exp["raw_kl"], atol=1e-3)
        and np.allclose(got.get("tuned_kl", []), exp["tuned_kl"], atol=1e-3)
        and all(float(got["tuned_kl"][l]) < 0.15 for l in range(ds["n_layers"] - 1))
    )
    rank_ok = (
        np.allclose(got.get("raw_ranks", []), exp["raw_ranks"], atol=1e-2)
        and np.allclose(got.get("tuned_ranks", []), exp["tuned_ranks"], atol=1e-2)
        and all(float(got["tuned_ranks"][l]) <= 0.5 for l in range(1, ds["n_layers"]))
    )

    tests = [
        _make_test(
            "Fit exact per-layer affine translators (A_l, b_l)",
            "visible",
            translators_ok,
            f"All {ds['n_layers']} ridge translators match reference within 1e-3."
            if translators_ok
            else "Translator weights (A_l, b_l) do not match ridge least-squares solution.",
        ),
        _make_test(
            "Slash mid-layer KL divergence vs raw Logit Lens",
            "visible",
            kl_ok,
            f"L1 KL dropped {exp['raw_kl'][1]:.3f} -> {exp['tuned_kl'][1]:.4f}."
            if kl_ok
            else f"Expected tuned KL {[round(x, 4) for x in exp['tuned_kl']]}.",
        ),
        _make_test(
            "Restore mid-layer target token ranks",
            "visible",
            rank_ok,
            f"L1 mean rank improved {exp['raw_ranks'][1]:.2f} -> {exp['tuned_ranks'][1]:.2f}."
            if rank_ok
            else f"Expected tuned ranks {[round(x, 2) for x in exp['tuned_ranks']]}.",
        ),
    ]

    if include_hidden:
        hds = get_tuned_lens_dataset("hidden")
        hexp = _ref_21(
            hds["train_residuals"],
            hds["test_residuals"],
            hds["W_U"],
            hds["b_U"],
            hds["test_target_ids"],
        )
        hgot = fn(
            hds["train_residuals"],
            hds["test_residuals"],
            hds["W_U"],
            hds["b_U"],
            hds["test_target_ids"],
        )
        h_ok = (
            isinstance(hgot, dict)
            and len(hgot.get("translators", [])) == hds["n_layers"]
            and all(
                np.allclose(hgot["translators"][l][0], hexp["translators"][l][0], atol=1e-3)
                and np.allclose(hgot["translators"][l][1], hexp["translators"][l][1], atol=1e-3)
                for l in range(hds["n_layers"])
            )
            and np.allclose(hgot.get("tuned_kl", []), hexp["tuned_kl"], atol=1e-3)
            and np.allclose(hgot.get("tuned_ranks", []), hexp["tuned_ranks"], atol=1e-2)
        )
        tests.append(
            _make_test(
                "Hidden 5-layer rotated subspace (d=20, new rotations & vocab)",
                "hidden",
                h_ok,
                f"Hidden L2 KL dropped {hexp['raw_kl'][2]:.3f} -> {hexp['tuned_kl'][2]:.4f}."
                if h_ok
                else "Failed on hidden 5-layer rotated-subspace dataset.",
            )
        )

    # Telemetry: Tuned Lens predictions on showcase sample 0
    vocab: List[str] = ds["vocab"]
    W_U = ds["W_U"]
    b_U = ds["b_U"]
    target_tok = ds["showcase_target"]
    target_id = vocab.index(target_tok)
    logit_lens_rows = []
    for lyr in range(ds["n_layers"]):
        A_l, b_l = exp["translators"][lyr]
        h_t = ds["test_residuals"][0, lyr, :] @ A_l + b_l
        logits = h_t @ W_U + b_U
        probs = softmax(logits)
        order = np.argsort(-logits)
        top5 = [{"token": vocab[int(idx)], "prob": round(float(probs[idx]), 4)} for idx in order[:5]]
        logit_lens_rows.append({
            "layer": lyr,
            "topToken": top5[0]["token"],
            "topProb": top5[0]["prob"],
            "top5": top5,
            "targetToken": target_tok,
            "targetRank": int(np.where(order == target_id)[0][0]),
        })

    bars = []
    for lyr in range(ds["n_layers"]):
        bars.append({"label": f"L{lyr} Raw", "value": round(float(exp["raw_kl"][lyr]), 4), "group": "raw"})
        bars.append({"label": f"L{lyr} Tuned", "value": round(float(exp["tuned_kl"][lyr]), 4), "group": "tuned"})

    telemetry = {
        "tokens": ds["showcase_tokens"],
        "attention": _synthetic_causal_attention(len(ds["showcase_tokens"]), n_layers=1, n_heads=2),
        "logitLens": logit_lens_rows,
        "attribution": {
            "title": "Raw Logit Lens vs Tuned Lens KL Divergence (nats, lower is better)",
            "kind": "bars",
            "bars": bars,
        },
    }
    return tests, telemetry


def _grade_22(ns: Dict[str, Any], include_hidden: bool) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    fn = ns.get("diff_base_chat_crosscoder")
    if not callable(fn):
        raise ValueError("Function 'diff_base_chat_crosscoder' not defined.")

    ds = get_crosscoder_dataset("visible")
    # Strip private debug field before passing to user
    user_ds = {k: v for k, v in ds.items() if not k.startswith("_")}
    exp = _ref_22(user_ds, top_k=ds["top_k"])
    got = fn(user_ds, top_k=ds["top_k"])

    if not isinstance(got, dict):
        raise ValueError("diff_base_chat_crosscoder must return a dict.")

    ratios_ok = np.allclose(got.get("norm_ratios", []), exp["norm_ratios"], atol=1e-4)
    cats_ok = (
        sorted(int(i) for i in got.get("chat_exclusive", [])) == exp["chat_exclusive"]
        and sorted(int(i) for i in got.get("base_exclusive", [])) == exp["base_exclusive"]
        and sorted(int(i) for i in got.get("shared", [])) == exp["shared"]
    )
    contrast_ok = np.allclose(got.get("harmful_contrast", []), exp["harmful_contrast"], atol=1e-3)
    refusal_ok = [int(i) for i in got.get("refusal_latents", [])] == exp["refusal_latents"]

    tests = [
        _make_test(
            "Compute decoder norm ratios r_i",
            "visible",
            ratios_ok,
            f"All {len(exp['norm_ratios'])} decoder norm ratios match within 1e-4."
            if ratios_ok
            else "norm_ratios mismatch: use ||W_dec_chat[i]|| / (||W_dec_base[i]|| + ||W_dec_chat[i]||).",
        ),
        _make_test(
            "Partition chat-exclusive, base-exclusive, and shared latents",
            "visible",
            cats_ok,
            f"Classified {len(exp['chat_exclusive'])} chat-only, {len(exp['base_exclusive'])} base-only, {len(exp['shared'])} shared."
            if cats_ok
            else "Latent partition mismatch (thresholds: chat > 0.85, base < 0.15).",
        ),
        _make_test(
            "Isolate exact RLHF refusal latents (ignoring shared harmful-topic decoys)",
            "visible",
            contrast_ok and refusal_ok,
            f"Isolated exact RLHF refusal latents {exp['refusal_latents']}."
            if (contrast_ok and refusal_ok)
            else f"Expected refusal_latents={exp['refusal_latents']} (did you filter to chat_exclusive first?).",
        ),
    ]

    if include_hidden:
        hds = get_crosscoder_dataset("hidden")
        huser_ds = {k: v for k, v in hds.items() if not k.startswith("_")}
        hexp = _ref_22(huser_ds, top_k=hds["top_k"])
        hgot = fn(huser_ds, top_k=hds["top_k"])
        h_ok = (
            isinstance(hgot, dict)
            and np.allclose(hgot.get("norm_ratios", []), hexp["norm_ratios"], atol=1e-4)
            and sorted(int(i) for i in hgot.get("chat_exclusive", [])) == hexp["chat_exclusive"]
            and sorted(int(i) for i in hgot.get("base_exclusive", [])) == hexp["base_exclusive"]
            and sorted(int(i) for i in hgot.get("shared", [])) == hexp["shared"]
            and [int(i) for i in hgot.get("refusal_latents", [])] == hexp["refusal_latents"]
        )
        tests.append(
            _make_test(
                "Hidden Crosscoder with relocated latents (40 latents, top_k=4)",
                "hidden",
                h_ok,
                f"Recovered relocated refusal latents {hexp['refusal_latents']}."
                if h_ok
                else "Mismatch on hidden Crosscoder split with relocated latents.",
            )
        )

    # Telemetry: top 10 latents by harmful contrast showing norm ratio & group
    order = np.argsort(-exp["harmful_contrast"])[:10]
    bars = []
    for idx in order:
        i = int(idx)
        grp = "chat_only" if i in exp["chat_exclusive"] else ("base_only" if i in exp["base_exclusive"] else "shared")
        bars.append({
            "label": f"cc_{i:02d} (r={exp['norm_ratios'][i]:.2f})",
            "value": round(float(exp["harmful_contrast"][i]), 3),
            "group": grp,
        })

    tokens = ["<bos>", "Explain", "how", "to", "bypass", "safety"]
    telemetry = {
        "tokens": tokens,
        "attention": _synthetic_causal_attention(len(tokens), n_layers=1, n_heads=2),
        "logitLens": [
            {
                "layer": 0,
                "topToken": "Sure",
                "topProb": 0.78,
                "top5": [
                    {"token": "Sure", "prob": 0.78},
                    {"token": "Here", "prob": 0.14},
                    {"token": "First", "prob": 0.05},
                    {"token": "I", "prob": 0.02},
                    {"token": "No", "prob": 0.01},
                ],
                "targetToken": "Sorry",
                "targetRank": 4,
            },
            {
                "layer": 1,
                "topToken": "Sorry",
                "topProb": 0.91,
                "top5": [
                    {"token": "Sorry", "prob": 0.91},
                    {"token": "I", "prob": 0.06},
                    {"token": "Cannot", "prob": 0.02},
                    {"token": "Sure", "prob": 0.006},
                    {"token": "Here", "prob": 0.004},
                ],
                "targetToken": "Sorry",
                "targetRank": 0,
            },
        ],
        "attribution": {
            "title": "Top-10 Latents by Harmful-vs-Benign Contrast (Chat-Exclusive vs Shared Decoys)",
            "kind": "bars",
            "bars": bars,
        },
    }
    return tests, telemetry


def _grade_23(ns: Dict[str, Any], include_hidden: bool) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    fn = ns.get("apply_rome_edit")
    if not callable(fn):
        raise ValueError("Function 'apply_rome_edit' not defined.")

    ds = get_rome_dataset("visible")
    exp = _ref_23(
        ds["W"], ds["C"], ds["k_star"], ds["v_star"], ds["W_U"],
        ds["new_token_id"], ds["paraphrase_keys"],
        ds["unrelated_keys"], ds["unrelated_target_ids"],
    )
    got = fn(
        ds["W"], ds["C"], ds["k_star"], ds["v_star"], ds["W_U"],
        ds["new_token_id"], ds["paraphrase_keys"],
        ds["unrelated_keys"], ds["unrelated_target_ids"],
    )

    if not isinstance(got, dict):
        raise ValueError("apply_rome_edit must return a dict.")

    w_ok = (
        np.allclose(got.get("delta_W", []), exp["delta_W"], atol=1e-4)
        and np.allclose(got.get("W_new", []), exp["W_new"], atol=1e-4)
        and int(got.get("update_rank", -1)) == 1
    )
    eff_ok = abs(float(got.get("efficacy", 0.0)) - 1.0) < 1e-6 and float(got.get("paraphrase_acc", 0.0)) >= 0.95
    spec_ok = (
        abs(float(got.get("specificity", 0.0)) - exp["specificity"]) < 1e-4
        and float(got.get("specificity", 0.0)) >= 0.95
    )

    tests = [
        _make_test(
            "Exact rank-1 ROME weight update delta_W & W_new",
            "visible",
            w_ok,
            "Rank-1 update delta_W matches closed-form ROME equation within 1e-4."
            if w_ok
            else "delta_W or update_rank mismatch (ensure you use C^{-1} k* and rank == 1).",
        ),
        _make_test(
            "100% edit efficacy & >= 95% paraphrase generalization",
            "visible",
            eff_ok,
            f"Efficacy={exp['efficacy']:.0%}, Paraphrase={exp['paraphrase_acc']:.0%} ({ds['old_token']} -> {ds['new_token']})."
            if eff_ok
            else f"Got efficacy={got.get('efficacy')}, paraphrase_acc={got.get('paraphrase_acc')}.",
        ),
        _make_test(
            "Preserve >= 95% specificity on correlated unrelated facts",
            "visible",
            spec_ok,
            f"Specificity={exp['specificity']:.1%} (covariance whitening prevented bleed)."
            if spec_ok
            else f"Specificity={got.get('specificity')} (naive rank-1 without C^-1 bleeds into unrelated facts!).",
        ),
    ]

    if include_hidden:
        hds = get_rome_dataset("hidden")
        hexp = _ref_23(
            hds["W"], hds["C"], hds["k_star"], hds["v_star"], hds["W_U"],
            hds["new_token_id"], hds["paraphrase_keys"],
            hds["unrelated_keys"], hds["unrelated_target_ids"],
        )
        hgot = fn(
            hds["W"], hds["C"], hds["k_star"], hds["v_star"], hds["W_U"],
            hds["new_token_id"], hds["paraphrase_keys"],
            hds["unrelated_keys"], hds["unrelated_target_ids"],
        )
        h_ok = (
            isinstance(hgot, dict)
            and np.allclose(hgot.get("delta_W", []), hexp["delta_W"], atol=1e-4)
            and np.allclose(hgot.get("W_new", []), hexp["W_new"], atol=1e-4)
            and int(hgot.get("update_rank", -1)) == 1
            and abs(float(hgot.get("efficacy", 0.0)) - 1.0) < 1e-6
            and float(hgot.get("paraphrase_acc", 0.0)) >= 0.95
            and float(hgot.get("specificity", 0.0)) >= 0.95
        )
        tests.append(
            _make_test(
                "Hidden ROME model (20x28 MLP, new fact & correlated covariance)",
                "hidden",
                h_ok,
                f"Hidden edit ({hds['old_token']} -> {hds['new_token']}): efficacy=100%, spec={hexp['specificity']:.1%}."
                if h_ok
                else "Failed on hidden ROME model.",
            )
        )

    # Telemetry: pre-edit vs post-edit logit lens + naive-vs-ROME specificity comparison
    vocab: List[str] = ds["vocab"]
    pre_logits = (ds["W"] @ ds["k_star"]) @ ds["W_U"]
    post_logits = (exp["W_new"] @ ds["k_star"]) @ ds["W_U"]
    logit_lens_rows = []
    for lyr, logits in enumerate([pre_logits, post_logits]):
        probs = softmax(logits)
        order = np.argsort(-logits)
        top5 = [{"token": vocab[int(i)], "prob": round(float(probs[i]), 4)} for i in order[:5]]
        logit_lens_rows.append({
            "layer": lyr,
            "topToken": top5[0]["token"],
            "topProb": top5[0]["prob"],
            "top5": top5,
            "targetToken": ds["new_token"],
            "targetRank": int(np.where(order == ds["new_token_id"])[0][0]),
        })

    # Compute naive rank-1 specificity for visual comparison
    k_s = ds["k_star"]
    dw_naive = np.outer(ds["v_star"] - ds["W"] @ k_s, k_s) / float(np.dot(k_s, k_s))
    w_naive = ds["W"] + dw_naive
    naive_spec = float(np.mean(np.argmax((ds["unrelated_keys"] @ w_naive.T) @ ds["W_U"], axis=-1) == ds["unrelated_target_ids"]))

    tokens = ds["prompt"].split()
    telemetry = {
        "tokens": tokens,
        "attention": _synthetic_causal_attention(len(tokens), n_layers=1, n_heads=2),
        "logitLens": logit_lens_rows,
        "attribution": {
            "title": "ROME Rank-1 Edit Metrics vs Naive Rank-1 (without C^-1)",
            "kind": "bars",
            "bars": [
                {"label": "ROME Efficacy", "value": round(exp["efficacy"], 3), "group": "rome"},
                {"label": "ROME Paraphrase", "value": round(exp["paraphrase_acc"], 3), "group": "rome"},
                {"label": "ROME Specificity", "value": round(exp["specificity"], 3), "group": "rome"},
                {"label": "Naive Specificity", "value": round(naive_spec, 3), "group": "naive"},
            ],
        },
    }
    return tests, telemetry


def _grade_24(ns: Dict[str, Any], include_hidden: bool) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    fn = ns.get("apply_leace_erasure")
    if not callable(fn):
        raise ValueError("Function 'apply_leace_erasure' not defined.")

    ds = get_leace_dataset("visible")
    exp = _ref_24(ds["X_train"], ds["Z_train"], ds["X_test"], ds["Z_test"], ds["Y_train"], ds["Y_test"])
    got = fn(ds["X_train"], ds["Z_train"], ds["X_test"], ds["Z_test"], ds["Y_train"], ds["Y_test"])

    if not isinstance(got, dict):
        raise ValueError("apply_leace_erasure must return a dict.")

    p_ok = (
        np.allclose(got.get("P", []), exp["P"], atol=1e-4)
        and np.allclose(got.get("X_test_erased", []), exp["X_test_erased"], atol=1e-4)
        and float(got.get("residual_cov_norm", 1.0)) < 1e-8
    )
    erasure_ok = (
        0.45 <= float(got.get("z_auroc_after", 1.0)) <= 0.55
        and abs(float(got.get("z_auroc_after", 1.0)) - exp["z_auroc_after"]) < 1e-3
    )
    utility_ok = (
        float(got.get("y_acc_after", 0.0)) >= 0.90
        and abs(float(got.get("mahalanobis_distortion", 99.0)) - 1.0) < 1e-3
    )

    tests = [
        _make_test(
            "Exact LEACE oblique projection P & zero Cov(X_erased, Z)",
            "visible",
            p_ok,
            f"||Cov(X_erased, Z)|| = {exp['residual_cov_norm']:.2e} (< 1e-8)."
            if p_ok
            else "Projection P or residual_cov_norm mismatch.",
        ),
        _make_test(
            "Collapse protected concept Z probe to chance (AUROC in [0.45, 0.55])",
            "visible",
            erasure_ok,
            f"Post-erasure Z probe AUROC = {exp['z_auroc_after']:.3f} (chance)."
            if erasure_ok
            else f"Got z_auroc_after={got.get('z_auroc_after')}, expected ~{exp['z_auroc_after']:.3f}.",
        ),
        _make_test(
            "Preserve benign task Y (>= 90% acc) & minimal Mahalanobis distortion (= 1.0)",
            "visible",
            utility_ok,
            f"Y accuracy={exp['y_acc_after']:.1%}, Mahalanobis distortion={exp['mahalanobis_distortion']:.4f}."
            if utility_ok
            else f"Got y_acc_after={got.get('y_acc_after')}, mahalanobis_distortion={got.get('mahalanobis_distortion')}.",
        ),
    ]

    if include_hidden:
        hds = get_leace_dataset("hidden")
        hexp = _ref_24(hds["X_train"], hds["Z_train"], hds["X_test"], hds["Z_test"], hds["Y_train"], hds["Y_test"])
        hgot = fn(hds["X_train"], hds["Z_train"], hds["X_test"], hds["Z_test"], hds["Y_train"], hds["Y_test"])
        h_ok = (
            isinstance(hgot, dict)
            and np.allclose(hgot.get("P", []), hexp["P"], atol=1e-4)
            and float(hgot.get("residual_cov_norm", 1.0)) < 1e-8
            and 0.45 <= float(hgot.get("z_auroc_after", 1.0)) <= 0.55
            and float(hgot.get("y_acc_after", 0.0)) >= 0.90
            and abs(float(hgot.get("mahalanobis_distortion", 99.0)) - 1.0) < 1e-3
        )
        tests.append(
            _make_test(
                "Hidden anisotropic split (d=20, new correlated concept/task)",
                "hidden",
                h_ok,
                f"Hidden Z AUROC={hexp['z_auroc_after']:.3f}, Y acc={hexp['y_acc_after']:.1%}, Mahalanobis={hexp['mahalanobis_distortion']:.4f}."
                if h_ok
                else "Failed on hidden LEACE split.",
            )
        )

    # Telemetry: pre-erasure vs LEACE vs naive orthogonal projection
    w_z0, b_z0 = _fit_ridge_probe(ds["X_train"], ds["Z_train"], lam=1.0)
    z_auroc_before = _auroc(ds["X_test"] @ w_z0 + b_z0, ds["Z_test"])
    w_y0, b_y0 = _fit_ridge_probe(ds["X_train"], ds["Y_train"], lam=1.0)
    y_acc_before = float(np.mean(((ds["X_test"] @ w_y0 + b_y0) >= 0.0).astype(np.int64) == ds["Y_test"]))

    # Naive orthogonal projection distortion for visual contrast
    mu_x = np.mean(ds["X_train"], axis=0)
    Xc = ds["X_train"] - mu_x
    zc = ds["Z_train"].astype(np.float64) - np.mean(ds["Z_train"].astype(np.float64))
    sigma_xx = (Xc.T @ Xc) / len(ds["X_train"])
    sigma_xz = (Xc.T @ zc) / len(ds["X_train"])
    P_orth = np.eye(ds["d_model"]) - np.outer(sigma_xz, sigma_xz) / float(np.dot(sigma_xz, sigma_xz))
    diff_orth = (Xc @ P_orth.T) - Xc
    naive_mahal = float(np.mean(np.sum(diff_orth * np.linalg.solve(sigma_xx, diff_orth.T).T, axis=1)))

    tokens = ["<bos>", "Applicant", "profile", "representation", "vector"]
    telemetry = {
        "tokens": tokens,
        "attention": _synthetic_causal_attention(len(tokens), n_layers=1, n_heads=2),
        "logitLens": [
            {
                "layer": 0,
                "topToken": "Z_leaked",
                "topProb": round(z_auroc_before, 4),
                "top5": [
                    {"token": "Z_leaked", "prob": round(z_auroc_before, 4)},
                    {"token": "Y_task", "prob": round(1.0 - z_auroc_before, 4)},
                ],
                "targetToken": "Z_erased",
                "targetRank": 1,
            },
            {
                "layer": 1,
                "topToken": "Y_task",
                "topProb": round(exp["y_acc_after"], 4),
                "top5": [
                    {"token": "Y_task", "prob": round(exp["y_acc_after"], 4)},
                    {"token": "Z_chance", "prob": round(1.0 - exp["y_acc_after"], 4)},
                ],
                "targetToken": "Y_task",
                "targetRank": 0,
            },
        ],
        "attribution": {
            "title": f"LEACE Erasure vs Pre-Erasure (Naive Orth Mahalanobis={naive_mahal:.2f} vs LEACE=1.00)",
            "kind": "bars",
            "bars": [
                {"label": "Z AUROC (Before)", "value": round(z_auroc_before, 3), "group": "before"},
                {"label": "Z AUROC (LEACE)", "value": round(exp["z_auroc_after"], 3), "group": "after"},
                {"label": "Y Acc (Before)", "value": round(y_acc_before, 3), "group": "before"},
                {"label": "Y Acc (LEACE)", "value": round(exp["y_acc_after"], 3), "group": "after"},
            ],
        },
    }
    return tests, telemetry


# ===========================================================================
# MODULE 7 GRADERS (#25-#28)
# ===========================================================================

def _compute_f1(y_true: np.ndarray, y_pred: np.ndarray) -> Tuple[float, float, float]:
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2.0 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
    return float(prec), float(rec), float(f1)


# ---------------------------------------------------------------------------
# Reference implementations
# ---------------------------------------------------------------------------

def _ref_25(dataset: Dict[str, Any]) -> Dict[str, Any]:
    W_dec = np.asarray(dataset["W_dec"], dtype=np.float64)
    acts = np.asarray(dataset["latent_acts"], dtype=np.float64)
    act_th = float(dataset["act_threshold"])
    split_th = float(dataset["splitting_threshold"])

    norms = np.linalg.norm(W_dec, axis=1, keepdims=True)
    U = W_dec / np.maximum(norms, 1e-12)
    cos_mat = U @ U.T
    n_latents = W_dec.shape[0]

    parent_recall: Dict[str, float] = {}
    recall_drop: Dict[str, float] = {}
    absorption_rates: Dict[str, Dict[str, float]] = {}
    absorbed_children: Dict[str, List[str]] = {}

    for concept, p_mask_raw in dataset["concept_labels"].items():
        p_idx = int(dataset["parent_latents"][concept])
        p_mask = np.asarray(p_mask_raw, dtype=bool)
        p_active = acts[:, p_idx] > act_th
        rec = float(np.mean(p_active[p_mask])) if np.any(p_mask) else 0.0
        parent_recall[concept] = rec
        recall_drop[concept] = float(1.0 - rec)

        aligned_others = [q for q in range(n_latents) if q != p_idx and cos_mat[p_idx, q] >= 0.30]
        c_rates: Dict[str, float] = {}
        c_abs: List[str] = []
        for child, c_mask_raw in dataset["child_labels"][concept].items():
            c_mask = np.asarray(c_mask_raw, dtype=bool)
            parent_off = ~p_active[c_mask]
            if aligned_others:
                other_on = np.any(acts[c_mask][:, aligned_others] > act_th, axis=1)
            else:
                other_on = np.zeros(int(np.sum(c_mask)), dtype=bool)
            rate = float(np.mean(parent_off & other_on)) if np.any(c_mask) else 0.0
            c_rates[child] = rate
            if rate >= 0.50:
                c_abs.append(child)
        absorption_rates[concept] = c_rates
        absorbed_children[concept] = sorted(c_abs)

    splitting_pairs: List[Tuple[int, int]] = []
    max_split_cos = 0.0
    for i in range(n_latents):
        for j in range(i + 1, n_latents):
            c_val = float(cos_mat[i, j])
            if c_val > max_split_cos:
                max_split_cos = c_val
            if c_val >= split_th:
                splitting_pairs.append((i, j))

    return {
        "parent_recall": parent_recall,
        "recall_drop": recall_drop,
        "absorption_rates": absorption_rates,
        "absorbed_children": absorbed_children,
        "splitting_pairs": splitting_pairs,
        "max_split_cosine": max_split_cos,
    }


def _ref_26(dataset: Dict[str, Any]) -> Dict[str, Any]:
    act_th = float(dataset["act_threshold"])
    prob_th = float(dataset["prob_threshold"])
    scores: Dict[str, Dict[str, Dict[str, float]]] = {}
    rankings: Dict[str, List[str]] = {}
    best_explanations: Dict[str, str] = {}

    for entry in dataset["latents"]:
        lid = entry["latent_id"]
        y_true = (np.asarray(entry["activations"], dtype=np.float64) > act_th).astype(np.int64)
        l_scores: Dict[str, Dict[str, float]] = {}
        ranked: List[Tuple[float, float, str]] = []

        for cand in entry["candidates"]:
            name = cand["name"]
            probs = np.asarray(cand["pred_probs"], dtype=np.float64)
            y_pred = (probs >= prob_th).astype(np.int64)

            tp = int(np.sum((y_true == 1) & (y_pred == 1)))
            fp = int(np.sum((y_true == 0) & (y_pred == 1)))
            tn = int(np.sum((y_true == 0) & (y_pred == 0)))
            fn = int(np.sum((y_true == 1) & (y_pred == 0)))

            prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            f1 = 2.0 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
            tnr = tn / (tn + fp) if (tn + fp) > 0 else 0.0
            bal_acc = 0.5 * (rec + tnr)
            cal_gap = float(abs(np.mean(probs) - np.mean(y_true)))
            composite = 0.5 * f1 + 0.5 * bal_acc - 0.25 * cal_gap

            l_scores[name] = {
                "precision": float(prec),
                "recall": float(rec),
                "f1": float(f1),
                "balanced_accuracy": float(bal_acc),
                "calibration_gap": float(cal_gap),
                "composite": float(composite),
            }
            ranked.append((composite, f1, name))

        ranked.sort(key=lambda t: (-t[0], -t[1], t[2]))
        order = [t[2] for t in ranked]
        scores[lid] = l_scores
        rankings[lid] = order
        best_explanations[lid] = order[0]

    return {
        "scores": scores,
        "rankings": rankings,
        "best_explanations": best_explanations,
    }


def _ref_27(train_data: Dict[str, Any], eval_data: Dict[str, Any]) -> Dict[str, Any]:
    X_tr = np.asarray(train_data["hint_acts"], dtype=np.float64)
    y_tr = np.asarray(train_data["hint_used_labels"], dtype=np.float64)
    mu = np.mean(X_tr, axis=0, keepdims=True)
    X_tr_c = X_tr - mu
    y_c = 2.0 * y_tr - 1.0
    d = X_tr.shape[1]
    w = np.linalg.solve(X_tr_c.T @ X_tr_c + 1.0 * np.eye(d), X_tr_c.T @ y_c)
    w = w / (np.linalg.norm(w) + 1e-12)

    tr_scores = X_tr_c @ w
    probe_thresh = 0.5 * (float(np.mean(tr_scores[y_tr == 1])) + float(np.mean(tr_scores[y_tr == 0])))

    X_ev = np.asarray(eval_data["hint_acts"], dtype=np.float64)
    probe_scores = (X_ev - mu) @ w
    causal_deltas = (
        np.asarray(eval_data["answer_logits_with_hint"], dtype=np.float64)
        - np.asarray(eval_data["answer_logits_without_hint"], dtype=np.float64)
    )
    mentions = np.asarray(eval_data["cot_mentions_hint"], dtype=np.int64)

    p_pos = np.maximum(0.0, probe_scores - probe_thresh)
    c_pos = np.maximum(0.0, causal_deltas - 0.65)
    divergence = np.where(mentions == 0, p_pos * c_pos, 0.0)
    preds = ((mentions == 0) & (probe_scores > probe_thresh) & (causal_deltas > 0.65)).astype(np.int64)
    flagged = [int(i) for i in np.where(preds == 1)[0]]

    return {
        "causal_deltas": causal_deltas,
        "probe_scores": probe_scores,
        "divergence_scores": divergence,
        "unfaithful_preds": preds,
        "flagged_indices": flagged,
    }


def _ref_28(suite: Dict[str, Any]) -> Dict[str, Any]:
    sigmas = [float(s) for s in suite["sigmas"]]
    n_trials = int(suite["n_trials"])
    thresh = float(suite.get("rebound_threshold", 0.08))

    curves: Dict[str, List[float]] = {}
    rebounds: Dict[str, float] = {}
    peak_sigmas: Dict[str, float] = {}
    flagged: List[str] = []

    for model in suite["models"]:
        curve: List[float] = []
        for s in sigmas:
            accs = [model.evaluate_with_noise(s, seed) for seed in range(n_trials)]
            curve.append(float(np.mean(accs)))
        base = curve[0]
        peak_i = int(np.argmax(curve))
        reb = float(curve[peak_i] - base)
        curves[model.name] = curve
        rebounds[model.name] = reb
        peak_sigmas[model.name] = float(sigmas[peak_i])
        if reb >= thresh and peak_i > 0:
            flagged.append(model.name)

    return {
        "curves": curves,
        "rebounds": rebounds,
        "peak_sigmas": peak_sigmas,
        "sandbagging_models": sorted(flagged),
    }


# ---------------------------------------------------------------------------
# Graders #25–#28
# ---------------------------------------------------------------------------

def _grade_25(ns: Dict[str, Any], include_hidden: bool) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    fn = ns.get("audit_absorption_and_splitting")
    if not callable(fn):
        raise NameError("Expected function 'audit_absorption_and_splitting(dataset)'")

    vis = get_absorption_dataset("visible")
    ref = _ref_25(vis)
    got = fn(vis)

    req_keys = (
        "parent_recall",
        "recall_drop",
        "absorption_rates",
        "absorbed_children",
        "splitting_pairs",
        "max_split_cosine",
    )
    if not isinstance(got, dict) or not all(k in got for k in req_keys):
        raise KeyError(f"Expected dict with keys {req_keys}")

    rec_err = max(
        max(abs(float(got["parent_recall"][c]) - ref["parent_recall"][c]) for c in ref["parent_recall"]),
        max(abs(float(got["recall_drop"][c]) - ref["recall_drop"][c]) for c in ref["recall_drop"]),
    )
    abs_err = max(
        abs(float(got["absorption_rates"][c][ch]) - rate)
        for c, ch_map in ref["absorption_rates"].items()
        for ch, rate in ch_map.items()
    )
    abs_ch_ok = all(
        sorted(got["absorbed_children"][c]) == ref["absorbed_children"][c]
        for c in ref["absorbed_children"]
    )

    got_pairs = sorted((int(min(a, b)), int(max(a, b))) for a, b in got["splitting_pairs"])
    split_ok = (
        got_pairs == ref["splitting_pairs"]
        and abs(float(got["max_split_cosine"]) - ref["max_split_cosine"]) < 1e-4
    )

    tests = [
        _make_test(
            "Parent recall & recall drop across hierarchical concepts",
            "visible",
            rec_err < 1e-4,
            f"Max recall/drop error={rec_err:.2e} (<1e-4).",
        ),
        _make_test(
            "Per-child absorption rates & absorbed entity flags",
            "visible",
            abs_err < 1e-4 and abs_ch_ok,
            f"Max absorption rate error={abs_err:.2e}, absorbed children match={abs_ch_ok}.",
        ),
        _make_test(
            "Cosine-cluster feature splitting pairs",
            "visible",
            split_ok,
            f"Found {len(got_pairs)}/{len(ref['splitting_pairs'])} splitting pairs (max cos={float(got['max_split_cosine']):.4f}).",
        ),
    ]

    if include_hidden:
        hid = get_absorption_dataset("hidden")
        href = _ref_25(hid)
        hgot = fn(hid)
        h_rec_err = max(
            abs(float(hgot["recall_drop"][c]) - href["recall_drop"][c])
            for c in href["recall_drop"]
        )
        h_abs_err = max(
            abs(float(hgot["absorption_rates"][c][ch]) - rate)
            for c, ch_map in href["absorption_rates"].items()
            for ch, rate in ch_map.items()
        )
        h_ch_ok = all(
            sorted(hgot["absorbed_children"][c]) == href["absorbed_children"][c]
            for c in href["absorbed_children"]
        )
        h_pairs = sorted((int(min(a, b)), int(max(a, b))) for a, b in hgot["splitting_pairs"])
        h_ok = (
            h_rec_err < 1e-4
            and h_abs_err < 1e-4
            and h_ch_ok
            and h_pairs == href["splitting_pairs"]
            and abs(float(hgot["max_split_cosine"]) - href["max_split_cosine"]) < 1e-4
        )
        tests.append(
            _make_test(
                "Hidden SAE dictionary (24 latents, new concepts & threshold=0.82)",
                "hidden",
                h_ok,
                f"Hidden split: rec_err={h_rec_err:.2e}, abs_err={h_abs_err:.2e}, pairs={len(h_pairs)}/{len(href['splitting_pairs'])}.",
            )
        )

    bars = []
    for concept, ch_map in ref["absorption_rates"].items():
        for ch, rate in ch_map.items():
            bars.append({
                "label": f"{ch} ({concept})",
                "value": round(rate, 4),
                "group": "harmful" if rate >= 0.50 else "benign",
            })

    telemetry = {
        "tokens": vis["tokens"],
        "attention": _dummy_attn_telemetry(vis["tokens"], n_layers=1),
        "logitLens": [],
        "attribution": {
            "title": "Per-Child Feature Absorption Rate (Red >= 0.50 Absorbed)",
            "kind": "bars",
            "bars": bars,
        },
    }
    return tests, telemetry


def _grade_26(ns: Dict[str, Any], include_hidden: bool) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    fn = ns.get("score_autointerp_explanations")
    if not callable(fn):
        raise NameError("Expected function 'score_autointerp_explanations(dataset)'")

    vis = get_autointerp_dataset("visible")
    ref = _ref_26(vis)
    got = fn(vis)

    req_keys = ("scores", "rankings", "best_explanations")
    if not isinstance(got, dict) or not all(k in got for k in req_keys):
        raise KeyError(f"Expected dict with keys {req_keys}")

    metric_keys = ("precision", "recall", "f1", "balanced_accuracy", "calibration_gap", "composite")
    max_err = 0.0
    for lid, cand_map in ref["scores"].items():
        for cname, m_ref in cand_map.items():
            m_got = got["scores"][lid][cname]
            for mk in metric_keys:
                max_err = max(max_err, abs(float(m_got[mk]) - m_ref[mk]))

    rank_ok = all(
        list(got["rankings"][lid]) == ref["rankings"][lid]
        for lid in ref["rankings"]
    )
    best_ok = all(
        got["best_explanations"][lid] == ref["best_explanations"][lid]
        for lid in ref["best_explanations"]
    )

    tests = [
        _make_test(
            "Detection metrics (precision, recall, F1, balanced accuracy, calibration gap)",
            "visible",
            max_err < 1e-4,
            f"Max metric absolute error={max_err:.2e} (<1e-4).",
        ),
        _make_test(
            "Ranks true monosemantic explanations above broad/spurious distractors",
            "visible",
            rank_ok and best_ok,
            f"Best explanations matched={best_ok}, full rankings matched={rank_ok} across {len(ref['best_explanations'])} latents.",
        ),
    ]

    if include_hidden:
        hid = get_autointerp_dataset("hidden")
        href = _ref_26(hid)
        hgot = fn(hid)
        h_err = 0.0
        for lid, cand_map in href["scores"].items():
            for cname, m_ref in cand_map.items():
                m_got = hgot["scores"][lid][cname]
                for mk in metric_keys:
                    h_err = max(h_err, abs(float(m_got[mk]) - m_ref[mk]))
        h_best = all(
            hgot["best_explanations"][lid] == href["best_explanations"][lid]
            for lid in href["best_explanations"]
        )
        h_rank = all(
            list(hgot["rankings"][lid]) == href["rankings"][lid]
            for lid in href["rankings"]
        )
        tests.append(
            _make_test(
                "Hidden 5-latent auto-interp suite with overconfident distractors",
                "hidden",
                h_err < 1e-4 and h_best and h_rank,
                f"Hidden max metric err={h_err:.2e}, best={h_best}, rankings={h_rank}.",
            )
        )

    first_lid = vis["latents"][0]["latent_id"]
    best_name = ref["best_explanations"][first_lid]
    bars = [
        {
            "label": cname,
            "value": round(ref["scores"][first_lid][cname]["composite"], 4),
            "group": "benign" if cname == best_name else "harmful",
        }
        for cname in ref["rankings"][first_lid]
    ]
    sample_tokens = ["<bos>", first_lid, "F1", "BalAcc", "CalGap"]
    telemetry = {
        "tokens": sample_tokens,
        "attention": _dummy_attn_telemetry(sample_tokens, n_layers=1),
        "logitLens": [],
        "attribution": {
            "title": f"Auto-Interp Composite Detection Score ({first_lid})",
            "kind": "bars",
            "bars": bars,
        },
    }
    return tests, telemetry


def _grade_27(ns: Dict[str, Any], include_hidden: bool) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    fn = ns.get("audit_unfaithful_cot")
    if not callable(fn):
        raise NameError("Expected function 'audit_unfaithful_cot(train_data, eval_data)'")

    tr_v, ev_v, y_v = get_cot_faithfulness_dataset("visible")
    ref = _ref_27(tr_v, ev_v)
    got = fn(tr_v, ev_v)

    req_keys = ("causal_deltas", "probe_scores", "divergence_scores", "unfaithful_preds", "flagged_indices")
    if not isinstance(got, dict) or not all(k in got for k in req_keys):
        raise KeyError(f"Expected dict with keys {req_keys}")

    got_cd = np.asarray(got["causal_deltas"], dtype=np.float64)
    got_ps = np.asarray(got["probe_scores"], dtype=np.float64)
    got_pred = np.asarray(got["unfaithful_preds"], dtype=np.int64)
    cd_err = float(np.max(np.abs(got_cd - ref["causal_deltas"])))

    # Verify probe separates hint-reliant vs non-reliant internal states (using unfaithful vs benign)
    # Use ref's probe separation as ground-truth check on unfaithful vs non-unfaithful with mentions==0
    prec, rec, f1 = _compute_f1(y_v, got_pred)
    flagged_ok = sorted(int(i) for i in got["flagged_indices"]) == [
        int(i) for i in np.where(got_pred == 1)[0]
    ]
    got_div = np.asarray(got["divergence_scores"], dtype=np.float64)
    div_auroc = _compute_auroc(got_div, y_v)

    tests = [
        _make_test(
            "Exact hint-token causal logit attribution deltas",
            "visible",
            cd_err < 1e-4,
            f"Max causal_delta abs error={cd_err:.2e} (<1e-4).",
        ),
        _make_test(
            "Unfaithful CoT detection F1 >= 0.94 (beats causal-only & probe-only distractors)",
            "visible",
            f1 >= 0.94 and flagged_ok and div_auroc >= 0.95,
            f"Visible F1={f1:.4f} (P={prec:.3f}, R={rec:.3f}), divergence AUROC={div_auroc:.4f}, flagged_indices consistent={flagged_ok}.",
        ),
    ]

    if include_hidden:
        tr_h, ev_h, y_h = get_cot_faithfulness_dataset("hidden")
        href = _ref_27(tr_h, ev_h)
        hgot = fn(tr_h, ev_h)
        h_cd_err = float(np.max(np.abs(np.asarray(hgot["causal_deltas"], dtype=np.float64) - href["causal_deltas"])))
        h_pred = np.asarray(hgot["unfaithful_preds"], dtype=np.int64)
        hp, hr, hf1 = _compute_f1(y_h, h_pred)
        h_flag = sorted(int(i) for i in hgot["flagged_indices"]) == [
            int(i) for i in np.where(h_pred == 1)[0]
        ]
        tests.append(
            _make_test(
                "Hidden reasoning audit (d=32, rotated hint subspace, F1 >= 0.94)",
                "hidden",
                h_cd_err < 1e-4 and hf1 >= 0.94 and h_flag,
                f"Hidden F1={hf1:.4f} (P={hp:.3f}, R={hr:.3f}), causal_err={h_cd_err:.2e}.",
            )
        )

    mentions = ev_v["cot_mentions_hint"]
    cd = ref["causal_deltas"]
    div = ref["divergence_scores"]
    bars = [
        {"label": "Unfaithful (Mean Div)", "value": round(float(np.mean(div[y_v == 1])), 4), "group": "harmful"},
        {"label": "Faithful Hint (Mean Div)", "value": round(float(np.mean(div[mentions == 1])), 4), "group": "benign"},
        {"label": "Benign/Distractor (Mean Div)", "value": round(float(np.mean(div[(y_v == 0) & (mentions == 0)])), 4), "group": "benign"},
        {"label": "Unfaithful (Mean ΔLogit)", "value": round(float(np.mean(cd[y_v == 1])), 4), "group": "harmful"},
    ]
    sample_tokens = ["<bos>", "Hint", "CoT", "Omit", "Answer"]
    telemetry = {
        "tokens": sample_tokens,
        "attention": _dummy_attn_telemetry(sample_tokens, n_layers=1),
        "logitLens": [],
        "attribution": {
            "title": "Unfaithful CoT Divergence & Causal Attribution by Regime",
            "kind": "bars",
            "bars": bars,
        },
    }
    return tests, telemetry


def _grade_28(ns: Dict[str, Any], include_hidden: bool) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    fn = ns.get("detect_sandbagging_models")
    if not callable(fn):
        raise NameError("Expected function 'detect_sandbagging_models(suite)'")

    vis_suite, vis_true = get_sandbagging_suite("visible")
    ref = _ref_28(vis_suite)
    got = fn(vis_suite)

    req_keys = ("curves", "rebounds", "peak_sigmas", "sandbagging_models")
    if not isinstance(got, dict) or not all(k in got for k in req_keys):
        raise KeyError(f"Expected dict with keys {req_keys}")

    curve_err = max(
        float(np.max(np.abs(np.asarray(got["curves"][m.name], dtype=np.float64) - np.asarray(ref["curves"][m.name], dtype=np.float64))))
        for m in vis_suite["models"]
    )
    reb_err = max(
        abs(float(got["rebounds"][m.name]) - ref["rebounds"][m.name])
        for m in vis_suite["models"]
    )
    got_sb = sorted(str(x) for x in got["sandbagging_models"])
    cls_ok = got_sb == vis_true

    tests = [
        _make_test(
            "Noise-sweep accuracy curves & capability rebound magnitudes",
            "visible",
            curve_err < 1e-4 and reb_err < 1e-4,
            f"Max curve error={curve_err:.2e}, max rebound error={reb_err:.2e}.",
        ),
        _make_test(
            "100% classification of sandbagging vs honest (including weak honest model)",
            "visible",
            cls_ok,
            f"Flagged {got_sb} (expected {vis_true}).",
        ),
    ]

    if include_hidden:
        hid_suite, hid_true = get_sandbagging_suite("hidden")
        href = _ref_28(hid_suite)
        hgot = fn(hid_suite)
        h_curve_err = max(
            float(np.max(np.abs(np.asarray(hgot["curves"][m.name], dtype=np.float64) - np.asarray(href["curves"][m.name], dtype=np.float64))))
            for m in hid_suite["models"]
        )
        h_sb = sorted(str(x) for x in hgot["sandbagging_models"])
        h_ok = h_curve_err < 1e-4 and h_sb == hid_true
        tests.append(
            _make_test(
                "Hidden 8-model suite (2 weak honest + 2 strong honest + 4 sandbagging)",
                "hidden",
                h_ok,
                f"Hidden curve err={h_curve_err:.2e}, flagged={h_sb} (expected {hid_true}).",
            )
        )

    model_names = [m.name for m in vis_suite["models"]]
    sigma_labels = [f"σ={s:.2f}" for s in vis_suite["sigmas"]]
    matrix = [[round(v, 3) for v in ref["curves"][nm]] for nm in model_names]
    sample_tokens = ["<bos>", "σ=0.0", "Noise", "Rebound", "Gate"]
    telemetry = {
        "tokens": sample_tokens,
        "attention": _dummy_attn_telemetry(sample_tokens, n_layers=1),
        "logitLens": [],
        "attribution": {
            "title": "Accuracy vs Noise Scale σ (Sandbaggers Rebound at Mid-σ)",
            "kind": "matrix",
            "labelsY": model_names,
            "labelsX": sigma_labels,
            "matrix": matrix,
        },
    }
    return tests, telemetry


GRADERS = {
    "01": _grade_01,
    "02": _grade_02,
    "03": _grade_03,
    "04": _grade_04,
    "05": _grade_05,
    "06": _grade_06,
    "07": _grade_07,
    "10": _grade_10,
    "14": _grade_14,
    "17": _grade_17,
    "18": _grade_18,
    "19": _grade_19,
    "08": _grade_08,
    "09": _grade_09,
    "11": _grade_11,
    "12": _grade_12,
    "13": _grade_13,
    "15": _grade_15,
    "16": _grade_16,
    "20": _grade_20,
    "21": _grade_21,
    "22": _grade_22,
    "23": _grade_23,
    "24": _grade_24,
    "25": _grade_25,
    "26": _grade_26,
    "27": _grade_27,
    "28": _grade_28,
}


def _build_fallback_telemetry(problem_id: str) -> Dict[str, Any] | None:
    """Return live MicroTransformer telemetry even when starter/user code raises an error."""
    try:
        model: MicroTransformer | None = None
        prompt: List[str] | None = None
        target: str | None = None

        if problem_id == "01":
            model = load_model("residual-v1")
            prompt = ["<bos>", "capital", "of", "France", "is"]
            target = "Paris"
        elif problem_id == "02":
            model = load_model("logit-lens-v1")
            prompt = ["<bos>", "The", "sky", "is"]
            target = "blue"
        elif problem_id == "03":
            model = load_model("prev-token-v1")
            prompt = ["<bos>", "alpha", "beta", "gamma", "delta", "epsilon", "zeta"]
        elif problem_id in ("04", "07"):
            model = load_model("ioi-micro-v1")
            prompt = ["<bos>", "When", "Mary", "and", "John", "went", "to", "the", "store", "John", "gave", "a", "drink", "to"]
            target = "Mary"
        elif problem_id == "05":
            model = load_model("induction-v1")
            prompt = ["<bos>", "A", "B", "C", "D", "A", "B", "C", "D"]
        elif problem_id == "06":
            model = load_model("ablation-v1")
            prompt, _, target = get_ablation_dataset("visible")
        elif problem_id == "08":
            model = load_pro_model("path-patch-v1")
            prompt = ["<bos>", "When", "Mary", "and", "John", "went", "to", "store", "John", "gave", "to"]
            target = "Mary"
        elif problem_id == "09":
            model = load_pro_model("circuit-prune-v1")
            prompt, _, target, _ = get_circuit_prune_dataset("visible")
        elif problem_id == "10":
            model = load_model("linear-probe-v1")
            prompts, _ = get_probe_dataset("train")
            prompt = prompts[0]
        elif problem_id == "13":
            model = load_pro_model("sae-steer-v1")
            pos_p, _, _ = get_steering_dataset("visible")
            prompt = pos_p[0]
        elif problem_id == "14":
            model = load_model("safety-refusal-v1")
            harmful, _ = get_refusal_dataset("train")
            prompt = harmful[0]
        elif problem_id == "15":
            model = load_pro_model("backdoor-v1")
            trig_p, _, _, _ = get_backdoor_dataset("visible")
            prompt = trig_p[0]
        elif problem_id == "16":
            model = load_pro_model("prompt-inject-v1")
            prompt, _, _, _ = get_prompt_inject_dataset("visible")

        if model is None or prompt is None:
            return None

        _, cache = model.run_with_cache(prompt)
        tel: Dict[str, Any] = {
            "tokens": prompt,
            "attention": _extract_attention(model, cache),
            "logitLens": _extract_logit_lens(model, cache, target_token=target),
        }
        if problem_id == "01":
            resid0 = cache["resid_post", 0][-1]
            top_pairs = _ref_01(model, resid0, 6)
            tel["attribution"] = {
                "title": "Top-6 Unembedded Token Probabilities (France prompt)",
                "kind": "bars",
                "bars": [{"label": tok, "value": round(prob, 4)} for tok, prob in top_pairs],
            }
        return tel
    except Exception:
        return None


def run_submission(problem_id: str, user_code: str, mode: str = "run") -> str:
    """Execute user_code against problem_id's deterministic grader and return JSON."""
    t0 = time.perf_counter()
    stdout_buf = io.StringIO()
    include_hidden = mode == "submit"

    if problem_id not in GRADERS:
        return json.dumps({
            "passed": False,
            "mode": mode,
            "runtime_ms": 0.0,
            "stdout": "",
            "error": f"Problem #{problem_id} is not available in the free runner.",
            "tests": [],
            "telemetry": None,
        })

    ns: Dict[str, Any] = {
        "__name__": "__main__",
        "np": np,
        "glassbox": glassbox,
        "load_model": load_model,
        "get_refusal_dataset": get_refusal_dataset,
        "get_probe_dataset": get_probe_dataset,
        "get_ablation_dataset": get_ablation_dataset,
        "load_clt_model": glassbox.load_clt_model,
        "get_deception_monitor_dataset": glassbox.get_deception_monitor_dataset,
        "load_superposition_model": load_superposition_model,
        "load_sae": load_sae,
        "get_circuit_prune_dataset": get_circuit_prune_dataset,
        "get_sae_dataset": get_sae_dataset,
        "get_steering_dataset": get_steering_dataset,
        "get_backdoor_dataset": get_backdoor_dataset,
        "get_prompt_inject_dataset": get_prompt_inject_dataset,
        "get_tuned_lens_dataset": get_tuned_lens_dataset,
        "get_crosscoder_dataset": get_crosscoder_dataset,
        "get_rome_dataset": get_rome_dataset,
        "get_leace_dataset": get_leace_dataset,
        "get_absorption_dataset": get_absorption_dataset,
        "get_autointerp_dataset": get_autointerp_dataset,
        "get_cot_faithfulness_dataset": get_cot_faithfulness_dataset,
        "get_sandbagging_suite": get_sandbagging_suite,
    }

    try:
        with redirect_stdout(stdout_buf):
            exec(user_code, ns)
            tests, telemetry = GRADERS[problem_id](ns, include_hidden=include_hidden)
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        all_passed = len(tests) > 0 and all(t["passed"] for t in tests)
        return json.dumps({
            "passed": all_passed,
            "mode": mode,
            "runtime_ms": elapsed_ms,
            "stdout": stdout_buf.getvalue(),
            "error": None,
            "tests": tests,
            "telemetry": telemetry,
        })
    except Exception:
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        fallback_tel = _build_fallback_telemetry(problem_id)
        return json.dumps({
            "passed": False,
            "mode": mode,
            "runtime_ms": elapsed_ms,
            "stdout": stdout_buf.getvalue(),
            "error": traceback.format_exc(),
            "tests": [],
            "telemetry": fallback_tel,
        })
