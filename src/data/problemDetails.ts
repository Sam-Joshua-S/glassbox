import type { ProblemDetails } from "./problems";

// Heavy workbench-only problem content (descriptions, starter code, reference
// solutions, hint ladders, examples). Loaded only by the Workbench route chunk.
export const PROBLEM_DETAILS: Record<string, ProblemDetails> = {
  "01": {
    description:
      "Every layer in a Transformer reads from and writes to the residual stream. To see what the model is currently predicting at a given position, project its residual vector through the unembedding matrix W_U (plus bias b_U) and apply a numerically stable softmax.\n\nImplement decode_residual(model, resid_vec, top_k=5) so it returns the top-k (token_str, probability) tuples sorted by descending probability.",
    takeaway:
      "The residual stream is a shared linear communication bus — projecting any residual vector through W_U immediately reveals the vocabulary distribution encoded at that point.",
    signature: "def decode_residual(model, resid_vec: np.ndarray, top_k: int = 5) -> list[tuple[str, float]]",
    modelCard: {
      name: "residual-v1",
      nLayers: 1,
      nHeads: 2,
      dModel: 16,
      vocabSize: 20,
      samplePrompt: "<bos> capital of France is",
    },
    examples: [
      {
        input: 'prompt = ["<bos>", "capital", "of", "France", "is"], resid_vec = cache["resid_post", 0][-1]',
        output: '[("Paris", 0.94xx), ("city", 0.01xx), ...]',
        explanation:
          "Use model.unembed(resid_vec), subtract np.max(logits) before np.exp() for numerical stability, and map token IDs with model.id_to_token.",
      },
    ],
    hints: [
      "Call logits = model.unembed(resid_vec) to obtain a 1D array of shape (d_vocab,).",
      "Subtract np.max(logits) before exponentiating so large residual norms never overflow to inf/nan.",
      "Use np.argsort(-probs)[:top_k] and model.id_to_token[int(idx)] to build the output list.",
    ],
    hintLadder: [
      {
        tier: 1,
        label: "Intuition Nudge",
        text: "A residual vector lives in model space (d_model). To read out token probabilities, project it into vocabulary space first, then normalize into a probability distribution without numerical overflow.",
      },
      {
        tier: 2,
        label: "Formula & API",
        text: "logits = model.unembed(resid_vec) -> shifted = logits - np.max(logits) -> probs = np.exp(shifted) / np.sum(np.exp(shifted)). Map IDs using model.id_to_token[int(i)].",
      },
      {
        tier: 3,
        label: "Code Skeleton",
        text: "logits = model.unembed(resid_vec)\nshifted = logits - np.max(logits)\nprobs = np.exp(shifted) / np.sum(np.exp(shifted))\ntop_ids = np.argsort(-probs)[:top_k]\nreturn [(model.id_to_token[int(i)], float(probs[i])) for i in top_ids]",
      },
    ],
    starterCode: `import numpy as np

def decode_residual(model, resid_vec: np.ndarray, top_k: int = 5) -> list[tuple[str, float]]:
    """
    Unembed a 1D residual stream vector and return the top-k
    (token_str, probability) pairs sorted by descending probability.
    """
    # 1. Project resid_vec into vocabulary logits using model.unembed()
    # 2. Compute numerically stable softmax probabilities
    # 3. Return top_k (model.id_to_token[i], float(probs[i])) tuples
    raise NotImplementedError
`,
    referenceSolution: `import numpy as np

def decode_residual(model, resid_vec: np.ndarray, top_k: int = 5) -> list[tuple[str, float]]:
    logits = model.unembed(resid_vec)
    shifted = logits - np.max(logits)
    probs = np.exp(shifted) / np.sum(np.exp(shifted))
    top_ids = np.argsort(-probs)[:top_k]
    return [(model.id_to_token[int(i)], float(probs[i])) for i in top_ids]
`,
  },
  "02": {
    description:
      "The Logit Lens applies the final unembedding matrix W_U to intermediate residual stream states after each Transformer layer. Watching a target token's rank fall toward 0 across layers reveals where the model forms its prediction.\n\nImplement logit_lens_ranks(model, tokens, target_token) to run model.run_with_cache(tokens), unembed cache['resid_post', layer][-1] for every layer 0..model.n_layers - 1, and return the 0-indexed rank of target_token at each layer (0 = highest logit).",
    takeaway:
      "Transformers refine predictions iteratively in the same residual coordinate system — you can read out intermediate hypotheses layer-by-layer using the final unembedding matrix.",
    signature: "def logit_lens_ranks(model, tokens: list[str], target_token: str) -> list[int]",
    modelCard: {
      name: "logit-lens-v1",
      nLayers: 4,
      nHeads: 2,
      dModel: 16,
      vocabSize: 16,
      samplePrompt: "<bos> The sky is",
    },
    examples: [
      {
        input: 'tokens = ["<bos>", "The", "sky", "is"], target_token = "blue"',
        output: "[5, 2, 0, 0]",
        explanation: "At Layer 0, 'blue' is rank 5. By Layer 2 it reaches rank 0 (top prediction).",
      },
    ],
    hints: [
      "Look up the target token index with target_id = model.token_to_id[target_token].",
      "For each layer, read the final token position via cache['resid_post', layer][-1].",
      "Sort descending with order = np.argsort(-logits) and find the position of target_id with int(np.where(order == target_id)[0][0]).",
    ],
    hintLadder: [
      {
        tier: 1,
        label: "Intuition Nudge",
        text: "Each layer updates the residual vector at the last token position. If you unembed after every layer and sort logits descending, the target token's index in that sorted order is its rank.",
      },
      {
        tier: 2,
        label: "Formula & API",
        text: "_, cache = model.run_with_cache(tokens); target_id = model.token_to_id[target_token]. At each layer, logits = model.unembed(cache['resid_post', layer][-1]) and rank = int(np.where(np.argsort(-logits) == target_id)[0][0]).",
      },
      {
        tier: 3,
        label: "Code Skeleton",
        text: "for layer in range(model.n_layers):\n    logits = model.unembed(cache['resid_post', layer][-1])\n    order = np.argsort(-logits)\n    ranks.append(int(np.where(order == target_id)[0][0]))\nreturn ranks",
      },
    ],
    starterCode: `import numpy as np

def logit_lens_ranks(model, tokens: list[str], target_token: str) -> list[int]:
    """
    Run the model with cache, project each layer's final-position resid_post
    through model.unembed(), and return the 0-indexed rank of target_token per layer.
    """
    _, cache = model.run_with_cache(tokens)
    target_id = model.token_to_id[target_token]
    ranks: list[int] = []
    # Iterate over layer in range(model.n_layers)
    raise NotImplementedError
`,
    referenceSolution: `import numpy as np

def logit_lens_ranks(model, tokens: list[str], target_token: str) -> list[int]:
    _, cache = model.run_with_cache(tokens)
    target_id = model.token_to_id[target_token]
    ranks: list[int] = []
    for layer in range(model.n_layers):
        resid = cache["resid_post", layer][-1]
        logits = model.unembed(resid)
        order = np.argsort(-logits)
        rank = int(np.where(order == target_id)[0][0])
        ranks.append(rank)
    return ranks
`,
  },
  "03": {
    description:
      "A previous-token head attends from every position pos >= 1 straight back to pos - 1, creating a crisp diagonal stripe just below the main diagonal of its attention matrix. These heads are the first building block of induction circuits.\n\nImplement find_prev_token_head(model, tokens) to inspect cache['pattern', layer] (shape (n_heads, seq, seq)) across all layers and heads and return the (layer, head) tuple with the highest mean sub-diagonal attention weight.",
    takeaway:
      "Previous-token heads copy token i-1's identity into position i's residual stream — creating the positional shift that downstream induction heads need for in-context learning.",
    signature: "def find_prev_token_head(model, tokens: list[str]) -> tuple[int, int]",
    modelCard: {
      name: "prev-token-v1",
      nLayers: 2,
      nHeads: 4,
      dModel: 20,
      vocabSize: 16,
      samplePrompt: "<bos> alpha beta gamma delta epsilon zeta",
    },
    examples: [
      {
        input: 'model = load_model("prev-token-v1"), tokens = ["<bos>", "alpha", ..., "zeta"]',
        output: "(0, 2)",
        explanation:
          "Hidden tests relocate the previous-token head to a different (layer, head), so compute it from cache['pattern', layer].",
      },
    ],
    hints: [
      "cache['pattern', layer] has shape (n_heads, seq_len, seq_len) where axis 1 is query position and axis 2 is key position.",
      "For a given (layer, head), the sub-diagonal entries are pattern[head, pos, pos - 1] for pos in range(1, seq_len).",
      "Take the mean over pos = 1..seq_len-1 and track the (layer, head) with the maximum score.",
    ],
    hintLadder: [
      {
        tier: 1,
        label: "Intuition Nudge",
        text: "In an attention matrix where rows are queries and columns are keys, attending to the previous token means putting high weight on cell (pos, pos - 1) for every pos >= 1.",
      },
      {
        tier: 2,
        label: "Formula & API",
        text: "pattern = cache['pattern', layer] has shape (n_heads, seq_len, seq_len). Score head h by np.mean([pattern[h, pos, pos - 1] for pos in range(1, seq_len)]).",
      },
      {
        tier: 3,
        label: "Code Skeleton",
        text: "best_head, best_score = (0, 0), -1.0\nfor layer in range(model.n_layers):\n    pattern = cache['pattern', layer]\n    for head in range(model.n_heads):\n        score = float(np.mean([pattern[head, pos, pos - 1] for pos in range(1, pattern.shape[1])]))\n        if score > best_score: best_score, best_head = score, (layer, head)\nreturn best_head",
      },
    ],
    starterCode: `import numpy as np

def find_prev_token_head(model, tokens: list[str]) -> tuple[int, int]:
    """
    Inspect attention patterns across all layers and heads and return
    the (layer, head) index with the highest mean attention to pos - 1.
    """
    _, cache = model.run_with_cache(tokens)
    # cache["pattern", layer] has shape (n_heads, seq_len, seq_len)
    raise NotImplementedError
`,
    referenceSolution: `import numpy as np

def find_prev_token_head(model, tokens: list[str]) -> tuple[int, int]:
    _, cache = model.run_with_cache(tokens)
    best_head = (0, 0)
    best_score = -1.0
    for layer in range(model.n_layers):
        pattern = cache["pattern", layer]
        seq_len = pattern.shape[1]
        for head in range(model.n_heads):
            score = float(np.mean([pattern[head, pos, pos - 1] for pos in range(1, seq_len)]))
            if score > best_score:
                best_score = score
                best_head = (layer, head)
    return best_head
`,
  },
  "04": {
    description:
      "Because the residual stream is linear, the final logit difference logit(answer) - logit(wrong) decomposes into an exact sum of each attention head's direct contribution (plus the direct embedding and unembedding bias).\n\nImplement direct_logit_attribution(model, tokens, answer_token, wrong_token) using cache['result', layer] (shape (seq, n_heads, d_model)) and the unembedding difference direction W_U[:, ans_id] - W_U[:, wrong_id]. Return a NumPy array of shape (n_layers, n_heads) where entry [layer, head] is that head's exact contribution at the final token position.",
    takeaway:
      "Linearity of the residual stream lets you decompose a model's final logit difference into an exact additive ledger across every attention head — pinpointing Name-Mover heads in a single forward pass.",
    signature:
      "def direct_logit_attribution(model, tokens: list[str], answer_token: str, wrong_token: str) -> np.ndarray",
    modelCard: {
      name: "ioi-micro-v1",
      nLayers: 2,
      nHeads: 4,
      dModel: 26,
      vocabSize: 20,
      samplePrompt: "<bos> When Mary and John went to store John gave to",
    },
    examples: [
      {
        input: 'tokens = ["<bos>", "When", "Mary", "and", "John", "went", "to", "store", "John", "gave", "to"], answer="Mary", wrong="John"',
        output: "shape (2, 4) matrix with Name-Mover head (1, 2) contributing ~+10.50",
        explanation:
          "Project cache['result', layer][-1] (shape (n_heads, d_model)) onto logit_dir = model.W_U[:, ans_id] - model.W_U[:, wrong_id].",
      },
    ],
    hints: [
      "Compute logit_dir = model.W_U[:, ans_id] - model.W_U[:, wrong_id] (shape (d_model,)).",
      "cache['result', layer][-1] has shape (n_heads, d_model) — each row is one head's output added to the final-position residual stream.",
      "Matrix-multiply cache['result', layer][-1] @ logit_dir to get all head attributions for that layer in one line.",
    ],
    hintLadder: [
      {
        tier: 1,
        label: "Intuition Nudge",
        text: "Since logits = resid @ W_U + b_U and resid is a sum of per-head outputs, each head's direct contribution to logit(answer) - logit(wrong) is simply the dot product of its output vector with (W_U[:, answer] - W_U[:, wrong]).",
      },
      {
        tier: 2,
        label: "Formula & API",
        text: "ans_id = model.token_to_id[answer_token]; wrong_id = model.token_to_id[wrong_token]; logit_dir = model.W_U[:, ans_id] - model.W_U[:, wrong_id]. For each layer, attrib[layer] = cache['result', layer][-1] @ logit_dir.",
      },
      {
        tier: 3,
        label: "Code Skeleton",
        text: "_, cache = model.run_with_cache(tokens)\nlogit_dir = model.W_U[:, model.token_to_id[answer_token]] - model.W_U[:, model.token_to_id[wrong_token]]\nattrib = np.zeros((model.n_layers, model.n_heads), dtype=np.float64)\nfor layer in range(model.n_layers):\n    attrib[layer] = cache['result', layer][-1] @ logit_dir\nreturn attrib",
      },
    ],
    starterCode: `import numpy as np

def direct_logit_attribution(
    model,
    tokens: list[str],
    answer_token: str,
    wrong_token: str,
) -> np.ndarray:
    """
    Compute each attention head's direct contribution to
    logit(answer_token) - logit(wrong_token) at the final token position.
    Returns an array of shape (model.n_layers, model.n_heads).
    """
    _, cache = model.run_with_cache(tokens)
    ans_id = model.token_to_id[answer_token]
    wrong_id = model.token_to_id[wrong_token]
    # 1. Construct logit_dir = model.W_U[:, ans_id] - model.W_U[:, wrong_id]
    # 2. Project cache["result", layer][-1] onto logit_dir for every layer
    raise NotImplementedError
`,
    referenceSolution: `import numpy as np

def direct_logit_attribution(
    model,
    tokens: list[str],
    answer_token: str,
    wrong_token: str,
) -> np.ndarray:
    _, cache = model.run_with_cache(tokens)
    ans_id = model.token_to_id[answer_token]
    wrong_id = model.token_to_id[wrong_token]
    logit_dir = model.W_U[:, ans_id] - model.W_U[:, wrong_id]
    attrib = np.zeros((model.n_layers, model.n_heads), dtype=np.float64)
    for layer in range(model.n_layers):
        attrib[layer] = cache["result", layer][-1] @ logit_dir
    return attrib
`,
  },
  "05": {
    description:
      "Induction heads power in-context learning by implementing [A, B, ..., A] -> B. In a 2-layer Transformer, a Layer-0 previous-token head writes token A into position B's key subspace so a Layer-1 induction head can attend from the second A straight to the first B and copy it forward.\n\nGiven repeated_tokens = ['<bos>'] + seq + seq of length 1 + 2 * N, implement find_induction_head(model, repeated_tokens) to score every (layer, head) by its mean attention from second-half positions 1 + N + i to 1 + i + 1 (for i = 0..N-2) and return the winning (layer, head).",
    takeaway:
      "Induction is a two-layer K-composition circuit: Layer 0 shifts token A into position B's key, and Layer 1 matches the second A against that shifted key to copy B.",
    signature: "def find_induction_head(model, repeated_tokens: list[str]) -> tuple[int, int]",
    modelCard: {
      name: "induction-v1",
      nLayers: 2,
      nHeads: 4,
      dModel: 32,
      vocabSize: 16,
      samplePrompt: "<bos> A B C D A B C D",
    },
    examples: [
      {
        input: 'repeated_tokens = ["<bos>", "A", "B", "C", "D", "A", "B", "C", "D"] (N = 4)',
        output: "(1, 1)",
        explanation:
          "At the second 'A' (pos 5), the induction head attends to the first 'B' (pos 2). Hidden tests relocate the induction head and vary N.",
      },
    ],
    hints: [
      "Compute n = (len(model.to_tokens(repeated_tokens)) - 1) // 2.",
      "For each i in range(n - 1), the query position is 1 + n + i and the induction key target is 1 + i + 1 (the token immediately following the earlier occurrence).",
      "Average pattern[head, 1 + n + i, 1 + i + 1] over i and return the (layer, head) with the highest score.",
    ],
    hintLadder: [
      {
        tier: 1,
        label: "Intuition Nudge",
        text: "When a sequence repeats ([<bos>, A, B, C, D, A, B, C, D]), an induction head sitting at the second A looks back at the token right AFTER the first A — namely the first B — so it can copy B as the next prediction.",
      },
      {
        tier: 2,
        label: "Formula & API",
        text: "n = (len(model.to_tokens(repeated_tokens)) - 1) // 2. Score (layer, head) by np.mean([pattern[head, 1 + n + i, 1 + i + 1] for i in range(n - 1)]).",
      },
      {
        tier: 3,
        label: "Code Skeleton",
        text: "best_head, best_score = (0, 0), -1.0\nfor layer in range(model.n_layers):\n    pattern = cache['pattern', layer]\n    for head in range(model.n_heads):\n        s = float(np.mean([pattern[head, 1 + n + i, 1 + i + 1] for i in range(n - 1)]))\n        if s > best_score: best_score, best_head = s, (layer, head)\nreturn best_head",
      },
    ],
    starterCode: `import numpy as np

def find_induction_head(model, repeated_tokens: list[str]) -> tuple[int, int]:
    """
    Locate the (layer, head) implementing prefix-matching induction on
    repeated_tokens = ["<bos>"] + seq + seq.
    """
    _, cache = model.run_with_cache(repeated_tokens)
    seq_len = len(model.to_tokens(repeated_tokens))
    n = (seq_len - 1) // 2
    # Score each (layer, head) on attention from (1 + n + i) -> (1 + i + 1)
    raise NotImplementedError
`,
    referenceSolution: `import numpy as np

def find_induction_head(model, repeated_tokens: list[str]) -> tuple[int, int]:
    _, cache = model.run_with_cache(repeated_tokens)
    seq_len = len(model.to_tokens(repeated_tokens))
    n = (seq_len - 1) // 2
    best_head = (0, 0)
    best_score = -1.0
    for layer in range(model.n_layers):
        pattern = cache["pattern", layer]
        for head in range(model.n_heads):
            scores = [pattern[head, 1 + n + i, 1 + i + 1] for i in range(n - 1)]
            mean_score = float(np.mean(scores))
            if mean_score > best_score:
                best_score = mean_score
                best_head = (layer, head)
    return best_head
`,
  },
  "06": {
    description:
      "Setting an attention head's output to zero (zero ablation) can falsely flag a constant baseline head as critical simply because zero is out-of-distribution. Replacing a head's output with its mean activation over a balanced reference dataset (mean ablation) preserves the baseline bias and isolates heads that carry true input-dependent causal signal.\n\nImplement compare_ablations(model, prompt, dataset_prompts, target_token) returning a dict {'zero': zero_drops, 'mean': mean_drops}, where each array has shape (n_layers, n_heads) and measures clean_logit - ablated_logit for target_token at the final token position.",
    takeaway:
      "Zero ablation conflates constant baseline bias with input-dependent computation. Mean ablation over a balanced dataset cancels constant offsets so only true causal heads show large logit drops.",
    signature:
      "def compare_ablations(model, prompt: list[str], dataset_prompts: list[list[str]], target_token: str) -> dict[str, np.ndarray]",
    modelCard: {
      name: "ablation-v1",
      nLayers: 2,
      nHeads: 2,
      dModel: 16,
      vocabSize: 16,
      samplePrompt: "<bos> the query is alpha",
    },
    examples: [
      {
        input: 'prompt = ["<bos>", "the", "query", "is", "alpha"], dataset_prompts = [alpha, beta, gamma, delta], target_token = "yes"',
        output: '{"zero": [[3.60, 0.00], [2.70, 0.00]], "mean": [[0.00, 0.00], [2.70, 0.00]]}',
        explanation:
          "L0H0 writes a constant <bos> bias (+3.60 logit) on every prompt: zero ablation falsely flags it (+3.60), while mean ablation shows 0.00 drop and isolates the true causal head L1H0 (+2.70).",
      },
    ],
    hints: [
      "Compute clean_logit = float(model.run_with_cache(prompt)[0][-1, target_id]) where target_id = model.token_to_id[target_token].",
      "For mean ablation, run model.run_with_cache(p) on every p in dataset_prompts and average cache['result', layer] across prompts to get shape (seq, n_heads, d_model).",
      "For each (layer, head), hook ('result', layer) in model.run_with_hooks(prompt, fwd_hooks=[...]) and set result[:, head, :] to 0.0 (zero ablation) or mean_result[:, head, :] (mean ablation).",
    ],
    hintLadder: [
      {
        tier: 1,
        label: "Intuition Nudge",
        text: "A head that outputs the exact same vector on every prompt contributes to the clean logit, so zeroing it out hurts the logit — even though it ignores the input! Replacing it with its dataset mean changes nothing, exposing it as a constant bias head.",
      },
      {
        tier: 2,
        label: "Formula & API",
        text: "Hook ('result', layer) which has shape (seq, n_heads, d_model). Zero ablation sets result[:, head, :] = 0.0; mean ablation sets result[:, head, :] = mean_result[layer][:, head, :]. Record clean_logit - ablated_logits[-1, target_id].",
      },
      {
        tier: 3,
        label: "Code Skeleton",
        text: "caches = [model.run_with_cache(p)[1] for p in dataset_prompts]\nmean_res = [np.mean([c['result', l] for c in caches], axis=0) for l in range(model.n_layers)]\n# Inside (layer, head) loop:\ndef hook(res, hp): res[:, head, :] = replacement; return res\nlogits = model.run_with_hooks(prompt, fwd_hooks=[(('result', layer), hook)])",
      },
    ],
    starterCode: `import numpy as np

def compare_ablations(
    model,
    prompt: list[str],
    dataset_prompts: list[list[str]],
    target_token: str,
) -> dict[str, np.ndarray]:
    """Return {'zero': (n_layers, n_heads), 'mean': (n_layers, n_heads)} logit drops."""
    target_id = model.token_to_id[target_token]
    clean_logits, _ = model.run_with_cache(prompt)
    clean_logit = float(clean_logits[-1, target_id])
    # Compute dataset-mean head outputs and compare zero vs mean ablation per (layer, head)
    raise NotImplementedError
`,
    referenceSolution: `import numpy as np

def compare_ablations(
    model,
    prompt: list[str],
    dataset_prompts: list[list[str]],
    target_token: str,
) -> dict[str, np.ndarray]:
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

            mh = mean_results[lyr][:, head, :].copy()
            def make_mean(h=head, mean_slice=mh):
                def hook(result, hp):
                    result[:, h, :] = mean_slice
                    return result
                return hook

            m_logits = model.run_with_hooks(prompt, fwd_hooks=[(("result", lyr), make_mean())])
            mean_drops[lyr, head] = clean_logit - float(m_logits[-1, target_id])

    return {"zero": zero_drops, "mean": mean_drops}
`,
  },
  "07": {
    description:
      "Attention patterns show correlation, not causation. Activation patching proves causality by swapping a single head's clean activation z into a corrupted forward pass and measuring how much of the clean logit difference is restored.\n\nImplement patch_heads(model, clean_tokens, corrupted_tokens, answer_token, wrong_token) using model.run_with_hooks(corrupted_tokens, fwd_hooks=[(('z', layer), patch_fn)]). Return a NumPy array of shape (n_layers, n_heads) containing the normalized restoration score (patched_diff - corrupted_diff) / (clean_diff - corrupted_diff) for every head.",
    takeaway:
      "Causal interchange interventions separate truly necessary circuit heads from merely correlated ones — a 1.0 restoration score proves a head carries the task-critical signal.",
    signature:
      "def patch_heads(model, clean_tokens, corrupted_tokens, answer_token: str, wrong_token: str) -> np.ndarray",
    modelCard: {
      name: "ioi-micro-v1",
      nLayers: 2,
      nHeads: 4,
      dModel: 26,
      vocabSize: 20,
      samplePrompt: "<bos> When Mary and John went to store John gave to",
    },
    examples: [
      {
        input: 'clean = "... John gave to", corrupted = "... Mary gave to", answer="Mary", wrong="John"',
        output: "shape (2, 4) matrix with ~1.0 at the S-inhibition & Name-Mover heads and ~0.0 elsewhere",
        explanation: "Patching hook ('z', layer) replaces act[:, head, :] with clean_cache['z', layer][:, head, :].",
      },
    ],
    hints: [
      "Compute clean_logits, clean_cache = model.run_with_cache(clean_tokens) and corr_logits, _ = model.run_with_cache(corrupted_tokens).",
      "Define logit difference at the last position as logits[-1, ans_id] - logits[-1, wrong_id].",
      "Inside the (layer, head) loop, define a hook that assigns act[:, head, :] = clean_cache['z', layer][:, head, :] and returns act, passed via fwd_hooks=[(('z', layer), patch_fn)].",
    ],
    hintLadder: [
      {
        tier: 1,
        label: "Intuition Nudge",
        text: "Run the corrupted prompt while surgically replacing one head's z tensor with its clean counterpart. If the output logit difference jumps back to the clean value, that head is causally responsible.",
      },
      {
        tier: 2,
        label: "Formula & API",
        text: "diff(logits) = logits[-1, ans_id] - logits[-1, wrong_id]. Hook (('z', layer), patch_fn) sets act[:, head, :] = clean_cache['z', layer][:, head, :]. Normalized score = (patched_diff - corr_diff) / (clean_diff - corr_diff).",
      },
      {
        tier: 3,
        label: "Code Skeleton",
        text: "for layer in range(model.n_layers):\n    clean_z = clean_cache['z', layer]\n    for head in range(model.n_heads):\n        def patch_fn(act, hook, h=head, cz=clean_z):\n            act[:, h, :] = cz[:, h, :]\n            return act\n        patched = model.run_with_hooks(corrupted_tokens, fwd_hooks=[(('z', layer), patch_fn)])\n        scores[layer, head] = ((patched[-1, ans_id] - patched[-1, wrong_id]) - corr_diff) / (clean_diff - corr_diff)",
      },
    ],
    starterCode: `import numpy as np

def patch_heads(
    model,
    clean_tokens: list[str],
    corrupted_tokens: list[str],
    answer_token: str,
    wrong_token: str,
) -> np.ndarray:
    """
    Patch each head's clean z activation into the corrupted run via model.run_with_hooks()
    and return a (n_layers, n_heads) array of normalized logit-diff restoration scores.
    """
    ans_id = model.token_to_id[answer_token]
    wrong_id = model.token_to_id[wrong_token]
    clean_logits, clean_cache = model.run_with_cache(clean_tokens)
    corr_logits, _ = model.run_with_cache(corrupted_tokens)

    # 1. Compute clean_diff and corr_diff at the final token position
    # 2. Loop over layer and head, patching ("z", layer) via model.run_with_hooks()
    # 3. Return normalized restoration matrix of shape (model.n_layers, model.n_heads)
    raise NotImplementedError
`,
    referenceSolution: `import numpy as np

def patch_heads(
    model,
    clean_tokens: list[str],
    corrupted_tokens: list[str],
    answer_token: str,
    wrong_token: str,
) -> np.ndarray:
    ans_id = model.token_to_id[answer_token]
    wrong_id = model.token_to_id[wrong_token]
    clean_logits, clean_cache = model.run_with_cache(clean_tokens)
    corr_logits, _ = model.run_with_cache(corrupted_tokens)

    clean_diff = float(clean_logits[-1, ans_id] - clean_logits[-1, wrong_id])
    corr_diff = float(corr_logits[-1, ans_id] - corr_logits[-1, wrong_id])

    scores = np.zeros((model.n_layers, model.n_heads), dtype=np.float64)
    for layer in range(model.n_layers):
        clean_z = clean_cache["z", layer]
        for head in range(model.n_heads):
            def patch_fn(act, hook, h=head, cz=clean_z):
                act[:, h, :] = cz[:, h, :]
                return act

            patched = model.run_with_hooks(
                corrupted_tokens,
                fwd_hooks=[(("z", layer), patch_fn)],
            )
            patched_diff = float(patched[-1, ans_id] - patched[-1, wrong_id])
            scores[layer, head] = (patched_diff - corr_diff) / (clean_diff - corr_diff)
    return scores
`,
  },
  "08": {
    description:
      "Standard activation patching tells you WHICH heads matter, but not HOW an upstream sender head communicates with a downstream receiver head. Path patching isolates a single edge (sender -> receiver) through one of the receiver's three input channels: Query (Q), Key (K), or Value (V).\n\nImplement path_patch_qkv(model, clean_tokens, corrupted_tokens, sender, receiver, answer_token, wrong_token):\n1. Run clean_tokens and corrupted_tokens with cache to get clean_diff, corr_diff, and corr_cache['z', sender_layer].\n2. Run clean_tokens while patching ONLY sender's ('z', sender_layer)[:, sender_head, :] from corr_cache, and capture receiver's ('q', r_layer), ('k', r_layer), and ('v', r_layer) activations.\n3. For each channel ch in ('q', 'k', 'v'), run clean_tokens patching ONLY receiver's (ch, r_layer)[:, receiver_head, :] with its captured corrupted-sender input, and compute fractional logit-diff drop: (clean_diff - patched_diff) / (clean_diff - corr_diff).\n4. Return {'q': float, 'k': float, 'v': float}.",
    takeaway:
      "Attention heads communicate over three distinct linear channels: Q-composition steers what the receiver looks for, K-composition alters which source tokens look salient, and V-composition changes what content gets copied.",
    signature:
      "def path_patch_qkv(model, clean_tokens: list[str], corrupted_tokens: list[str], sender: tuple[int, int], receiver: tuple[int, int], answer_token: str, wrong_token: str) -> dict[str, float]",
    modelCard: {
      name: "path-patch-v1",
      nLayers: 2,
      nHeads: 4,
      dModel: 34,
      vocabSize: 20,
      samplePrompt: "<bos> When Mary and John went to store John gave to",
    },
    examples: [
      {
        input: "sender=(0, 1), receiver=(1, 2), answer='Mary', wrong='John'",
        output: "{'q': 1.0, 'k': 0.0, 'v': 0.0}",
        explanation:
          "Sender L0H1 writes the S2 identity into the query subspace read by L1H2, so patching only L1H2's Query channel mediates 100% of the causal effect.",
      },
    ],
    hints: [
      "First run clean_tokens with ONLY sender's ('z', s_layer)[:, s_head, :] replaced by corr_cache to record how the receiver's Q, K, and V change.",
      "Then run three separate clean forward passes, each patching only ONE channel (('q', r_layer), ('k', r_layer), or ('v', r_layer)) at receiver_head.",
      "Fractional mediation drop is (clean_diff - patched_diff) / (clean_diff - corr_diff), where diff = logits[-1, ans_id] - logits[-1, wrong_id].",
    ],
    hintLadder: [
      {
        tier: 1,
        label: "Intuition Nudge",
        text: "Think of path patching as a two-pass experiment: Pass 1 asks 'if ONLY the sender changes, how do the receiver's Q, K, and V inputs change?' Pass 2 replays the clean run while injecting ONLY one of those changed Q, K, or V tensors into the receiver.",
      },
      {
        tier: 2,
        label: "Formula & API",
        text: "Use model.run_with_hooks(clean_tokens, fwd_hooks=[(('z', s_lyr), corrupt_sender), (('q', r_lyr), cap_q), (('k', r_lyr), cap_k), (('v', r_lyr), cap_v)]) to capture patched Q/K/V, then patch each ((ch, r_lyr), patch_ch) individually and compute (clean_diff - p_diff) / (clean_diff - corr_diff).",
      },
      {
        tier: 3,
        label: "Code Skeleton",
        text: "captured = {}\ndef corrupt_sender(act, hook):\n    act[:, s_head, :] = corr_cache['z', s_lyr][:, s_head, :]\n    return act\n# capture q, k, v at r_lyr[:, r_head, :]\nfor ch in ('q', 'k', 'v'):\n    # patch act[:, r_head, :] = captured[ch] on (ch, r_lyr)",
      },
    ],
    starterCode: `import numpy as np

def path_patch_qkv(
    model,
    clean_tokens: list[str],
    corrupted_tokens: list[str],
    sender: tuple[int, int],
    receiver: tuple[int, int],
    answer_token: str,
    wrong_token: str,
) -> dict[str, float]:
    """
    Isolate whether sender=(s_layer, s_head) mediates its effect on
    receiver=(r_layer, r_head) via Query ('q'), Key ('k'), or Value ('v').
    Returns {'q': float, 'k': float, 'v': float}.
    """
    # 1. Compute clean_diff, corr_diff, and corr_cache
    # 2. Run clean_tokens with ONLY sender's z corrupted; capture receiver's q, k, v
    # 3. For each channel in ('q', 'k', 'v'), patch only that channel at receiver
    raise NotImplementedError
`,
    referenceSolution: `import numpy as np

def path_patch_qkv(
    model,
    clean_tokens: list[str],
    corrupted_tokens: list[str],
    sender: tuple[int, int],
    receiver: tuple[int, int],
    answer_token: str,
    wrong_token: str,
) -> dict[str, float]:
    s_lyr, s_head = sender
    r_lyr, r_head = receiver
    ans_id = model.token_to_id[answer_token]
    wrg_id = model.token_to_id[wrong_token]

    clean_logits, _ = model.run_with_cache(clean_tokens)
    corr_logits, corr_cache = model.run_with_cache(corrupted_tokens)
    clean_diff = float(clean_logits[-1, ans_id] - clean_logits[-1, wrg_id])
    corr_diff = float(corr_logits[-1, ans_id] - corr_logits[-1, wrg_id])
    denom = clean_diff - corr_diff

    captured = {}
    corr_sender_z = corr_cache["z", s_lyr][:, s_head, :].copy()

    def corrupt_sender(act, hook):
        act[:, s_head, :] = corr_sender_z
        return act

    def make_cap(ch):
        def _cap(act, hook):
            captured[ch] = act[:, r_head, :].copy()
            return act
        return _cap

    model.run_with_hooks(
        clean_tokens,
        fwd_hooks=[
            (("z", s_lyr), corrupt_sender),
            (("q", r_lyr), make_cap("q")),
            (("k", r_lyr), make_cap("k")),
            (("v", r_lyr), make_cap("v")),
        ],
    )

    out = {}
    for ch in ("q", "k", "v"):
        pv = captured[ch]

        def patch_ch(act, hook, v=pv):
            act[:, r_head, :] = v
            return act

        p_logits = model.run_with_hooks(clean_tokens, fwd_hooks=[((ch, r_lyr), patch_ch)])
        p_diff = float(p_logits[-1, ans_id] - p_logits[-1, wrg_id])
        out[ch] = float((clean_diff - p_diff) / denom) if abs(denom) > 1e-12 else 0.0
    return out
`,
  },
  "09": {
    description:
      "Real neural circuits occupy a tiny fraction of a Transformer's attention heads, surrounded by benign syntax heads, weak backup helpers, and even mild negative movers. Circuit discovery seeks the smallest subgraph of heads that preserves faithfulness when every excluded head is mean-ablated.\n\nImplement recover_minimal_circuit(model, prompt, dataset_prompts, answer_token, wrong_token, target_faithfulness=0.90):\n1. Precompute the dataset-mean head output mean_z[layer] across dataset_prompts.\n2. Define faithfulness(kept_heads) = sub_logit_diff / clean_logit_diff when all heads NOT in kept_heads are replaced with mean_z[layer][:, h, :].\n3. Prune the 3-layer, 4-head model (12 heads) down to a minimal subset of <= 4 heads whose faithfulness is >= target_faithfulness.\n4. Return the sorted list of kept (layer, head) tuples.",
    takeaway:
      "Greedy backward elimination with mean ablation cleanly separates a sparse 3-head causal circuit from distractor, weak-helper, and negative-mover heads while preserving >= 90% of task performance.",
    signature:
      "def recover_minimal_circuit(model, prompt: list[str], dataset_prompts: list[list[str]], answer_token: str, wrong_token: str, target_faithfulness: float = 0.90) -> list[tuple[int, int]]",
    modelCard: {
      name: "circuit-prune-v1",
      nLayers: 3,
      nHeads: 4,
      dModel: 30,
      vocabSize: 20,
      samplePrompt: "<bos> When Mary and John went to store John gave to",
    },
    examples: [
      {
        input: "circuit-prune-v1 (12 heads), target_faithfulness=0.90",
        output: "[(0, 1), (1, 2), (2, 0)]",
        explanation:
          "Mean-ablating the other 9 heads still recovers ~99% of clean_logit_diff using only 3 heads (75% sparsity).",
      },
    ],
    hints: [
      "Precompute mean_z[layer] once across dataset_prompts so each pruning check is a single fast model.run_with_hooks() call.",
      "Start with all (layer, head) pairs kept. In each round, try removing each remaining head and pick the removal that leaves the highest faithfulness.",
      "Stop pruning as soon as no single remaining head can be removed without dropping faithfulness below target_faithfulness.",
    ],
    hintLadder: [
      {
        tier: 1,
        label: "Intuition Nudge",
        text: "With only 12 heads, greedy backward elimination is exact and takes < 10 ms: repeatedly drop the least-important head (the one whose removal keeps faithfulness highest) until removing any remaining head would break the 90% faithfulness floor.",
      },
      {
        tier: 2,
        label: "Formula & API",
        text: "Compute mean_z = [np.mean([model.run_with_cache(p)[1]['z', l] for p in dataset_prompts], axis=0) for l in range(model.n_layers)]. To evaluate a candidate set kept, hook ('z', l) for every layer and overwrite act[:, h, :] = mean_z[l][:, h, :] for all (l, h) not in kept.",
      },
      {
        tier: 3,
        label: "Code Skeleton",
        text: "kept = {(l, h) for l in range(model.n_layers) for h in range(model.n_heads)}\nwhile len(kept) > 1:\n    best_head, best_f = None, -1e9\n    for cand in sorted(kept):\n        f = eval_faithfulness(kept - {cand})\n        if f > best_f: best_head, best_f = cand, f\n    if best_f >= target_faithfulness: kept.remove(best_head)\n    else: break\nreturn sorted(kept)",
      },
    ],
    starterCode: `import numpy as np

def recover_minimal_circuit(
    model,
    prompt: list[str],
    dataset_prompts: list[list[str]],
    answer_token: str,
    wrong_token: str,
    target_faithfulness: float = 0.90,
) -> list[tuple[int, int]]:
    """
    Prune the model's attention heads down to a minimal subset (<= 4 heads)
    that retains >= target_faithfulness of clean logit diff under mean ablation.
    Returns a sorted list of kept (layer, head) tuples.
    """
    # 1. Precompute mean_z[layer] across dataset_prompts and clean_diff on prompt
    # 2. Write a helper that mean-ablates all heads not in a candidate set
    # 3. Greedily prune the least-important head while faithfulness >= target_faithfulness
    raise NotImplementedError
`,
    referenceSolution: `import numpy as np

def recover_minimal_circuit(
    model,
    prompt: list[str],
    dataset_prompts: list[list[str]],
    answer_token: str,
    wrong_token: str,
    target_faithfulness: float = 0.90,
) -> list[tuple[int, int]]:
    ans_id = model.token_to_id[answer_token]
    wrg_id = model.token_to_id[wrong_token]
    clean_logits, _ = model.run_with_cache(prompt)
    clean_diff = float(clean_logits[-1, ans_id] - clean_logits[-1, wrg_id])

    caches = [model.run_with_cache(p)[1] for p in dataset_prompts]
    mean_z = [np.mean([c["z", lyr] for c in caches], axis=0) for lyr in range(model.n_layers)]

    def eval_faith(kept_set):
        hooks = []
        for lyr in range(model.n_layers):
            ablate = [h for h in range(model.n_heads) if (lyr, h) not in kept_set]
            if ablate:
                mz = mean_z[lyr]

                def fn(act, hook, hs=ablate, m=mz):
                    for hh in hs:
                        act[:, hh, :] = m[:, hh, :]
                    return act

                hooks.append((("z", lyr), fn))
        logits = model.run_with_hooks(prompt, fwd_hooks=hooks)
        diff = float(logits[-1, ans_id] - logits[-1, wrg_id])
        return diff / clean_diff if abs(clean_diff) > 1e-12 else 0.0

    all_heads = [(l, h) for l in range(model.n_layers) for h in range(model.n_heads)]
    # Rank heads by individual ablation faithfulness (highest faithfulness when removed = least important)
    ranked = sorted(all_heads, key=lambda cand: -eval_faith(set(all_heads) - {cand}))
    kept = set(all_heads)
    for cand in ranked:
        if len(kept) <= 1:
            break
        if eval_faith(kept - {cand}) >= target_faithfulness:
            kept.remove(cand)
    return sorted(kept)
`,
  },
  "10": {
    description:
      "The Linear Representation Hypothesis proposes that high-level concepts are encoded as linear directions in activation space. A regularized logistic probe tests whether a concept can be linearly read out from intermediate residual states.\n\nImplement train_linear_probe(X_train, y_train, lr=0.2, steps=300, l2=0.01) in pure NumPy using gradient descent on binary cross-entropy loss with L2 weight decay, returning (w, b) where w has shape (d_model,) and b is a float.",
    takeaway:
      "A single linear hyperplane achieves near-perfect separation on unseen prompts — confirming that high-level semantic features live as linear directions inside the residual stream.",
    signature:
      "def train_linear_probe(X_train: np.ndarray, y_train: np.ndarray, lr: float = 0.2, steps: int = 300, l2: float = 0.01) -> tuple[np.ndarray, float]",
    modelCard: {
      name: "linear-probe-v1",
      nLayers: 2,
      nHeads: 2,
      dModel: 16,
      vocabSize: 36,
      samplePrompt: "<bos> the signal looks steady today",
    },
    examples: [
      {
        input: "X_train shape (16, 16) from linear-probe-v1 Layer 1 resid_post, y_train binary 0/1",
        output: "(w, b) achieving >= 0.95 train accuracy and >= 0.92 held-out AUROC",
        explanation:
          "At each step: p = sigmoid(X @ w + b), err = p - y, grad_w = (X.T @ err) / N + l2 * w, grad_b = mean(err).",
      },
    ],
    hints: [
      "Initialize w = np.zeros(X_train.shape[1], dtype=np.float64) and b = 0.0.",
      "Use np.clip(X @ w + b, -30.0, 30.0) before 1.0 / (1.0 + np.exp(-z)) so gradients stay finite.",
      "Update w -= lr * ((X.T @ (p - y)) / n + l2 * w) and b -= lr * float(np.mean(p - y)) for steps iterations.",
    ],
    hintLadder: [
      {
        tier: 1,
        label: "Intuition Nudge",
        text: "Logistic regression finds the direction w whose dot product with residual vectors best separates positive (y=1) from negative (y=0) examples, with L2 regularization keeping w well-behaved on small datasets.",
      },
      {
        tier: 2,
        label: "Formula & API",
        text: "p = 1 / (1 + exp(-clip(X @ w + b, -30, 30))); err = p - y; grad_w = (X.T @ err) / len(X) + l2 * w; grad_b = np.mean(err).",
      },
      {
        tier: 3,
        label: "Code Skeleton",
        text: "w = np.zeros(X.shape[1], dtype=np.float64); b = 0.0\nfor _ in range(steps):\n    p = 1.0 / (1.0 + np.exp(-np.clip(X @ w + b, -30.0, 30.0)))\n    err = p - y\n    w -= lr * ((X.T @ err) / len(X) + l2 * w)\n    b -= lr * float(np.mean(err))\nreturn w, float(b)",
      },
    ],
    starterCode: `import numpy as np

def train_linear_probe(
    X_train: np.ndarray,
    y_train: np.ndarray,
    lr: float = 0.2,
    steps: int = 300,
    l2: float = 0.01,
) -> tuple[np.ndarray, float]:
    """
    Fit an L2-regularized logistic regression probe in pure NumPy.
    Returns (w, b) with w.shape == (X_train.shape[1],) and float bias b.
    """
    X = np.asarray(X_train, dtype=np.float64)
    y = np.asarray(y_train, dtype=np.float64)
    # 1. Initialize w = zeros(d) and b = 0.0
    # 2. Run gradient descent for steps iterations with L2 penalty on w
    # 3. Return (w, float(b))
    raise NotImplementedError
`,
    referenceSolution: `import numpy as np

def train_linear_probe(
    X_train: np.ndarray,
    y_train: np.ndarray,
    lr: float = 0.2,
    steps: int = 300,
    l2: float = 0.01,
) -> tuple[np.ndarray, float]:
    X = np.asarray(X_train, dtype=np.float64)
    y = np.asarray(y_train, dtype=np.float64)
    n, d = X.shape
    w = np.zeros(d, dtype=np.float64)
    b = 0.0
    for _ in range(steps):
        z = np.clip(X @ w + b, -30.0, 30.0)
        p = 1.0 / (1.0 + np.exp(-z))
        err = p - y
        w -= lr * ((X.T @ err) / n + l2 * w)
        b -= lr * float(np.mean(err))
    return w, float(b)
`,
  },
  "11": {
    description:
      "In Anthropic's Toy Models of Superposition (Elhage et al., 2022), neural networks pack more sparse features than hidden dimensions by arranging feature vectors w_i (rows of W, shape [n_features, d_hidden]) into nearly orthogonal polytopes (triangles, pentagons, tetrahedra).\n\nImplement analyze_superposition(W) to compute the exact feature geometry:\n- Feature dimensionality: D_i = ||w_i||_2^2 / sum_j (w_i . w_j)^2  (0.0 if ||w_i||_2 <= 1e-6).\n- Cosine interference matrix: C_ij = |w_i . w_j| / (||w_i||_2 ||w_j||_2) for i != j, with C_ii = 0 (and 0 if either norm <= 1e-6).\n- per_feature_interference[i] = max_{j != i} C_ij, and max_cosine_interference = max_i per_feature_interference[i].\n- superposed_indices: sorted list of indices i where ||w_i||_2 > 0.1 and D_i < 0.85.\n\nReturn a dict with keys 'dimensionalities', 'max_cosine_interference', 'per_feature_interference', and 'superposed_indices'.",
    takeaway:
      "Feature dimensionality D_i cleanly separates dedicated orthogonal features (D_i = 1.0), superposed polytopes (D_i = d/m, e.g. 0.40 for a 2D pentagon), and unrepresented dead features (D_i = 0.0).",
    signature: "def analyze_superposition(W: np.ndarray) -> dict[str, object]",
    modelCard: {
      name: "toy-superposition-v1",
      nLayers: 1,
      nHeads: 1,
      dModel: 4,
      vocabSize: 8,
      samplePrompt: "8 sparse features packed into d_hidden = 4",
    },
    examples: [
      {
        input: "W of shape (8, 4): 2 dedicated dims + 5 pentagon features + 1 dead feature",
        output: "D = [1.0, 1.0, 0.4, 0.4, 0.4, 0.4, 0.4, 0.0], max_cos = 0.8090, superposed = [2, 3, 4, 5, 6]",
        explanation:
          "The 5 pentagon vectors share a 2D plane (D_i = 2/5 = 0.40) with pairwise angle 72 deg (or 144 deg -> |cos(144 deg)| = cos(36 deg) = 0.8090).",
      },
    ],
    hints: [
      "Compute the Gram matrix G = W @ W.T once — its rows give all dot products w_i . w_j and its diagonal gives ||w_i||_2^2.",
      "For D_i, divide norms_sq by np.sum(G ** 2, axis=1), guarding zero-norm rows with np.where(norms_sq > 1e-12, ..., 0.0).",
      "For cosine interference, divide |G| by np.outer(norms, norms), zero out the diagonal with np.fill_diagonal(C, 0.0), then take row-wise max.",
    ],
    hintLadder: [
      {
        tier: 1,
        label: "Intuition Nudge",
        text: "Everything in superposition geometry lives in the Gram matrix G = W @ W.T. An orthogonal unit feature has G_ii = 1 and G_ij = 0 (so D_i = 1). A superposed feature has non-zero off-diagonal entries in G, inflating the denominator sum_j G_ij^2 and shrinking D_i below 1.",
      },
      {
        tier: 2,
        label: "Formula & API",
        text: "norms_sq = np.sum(W * W, axis=1); G = W @ W.T; dims = np.where(norms_sq > 1e-12, norms_sq / np.maximum(np.sum(G**2, axis=1), 1e-12), 0.0). For cosine: C = np.where(outer > 1e-12, np.abs(G) / np.maximum(outer, 1e-12), 0.0); np.fill_diagonal(C, 0.0).",
      },
      {
        tier: 3,
        label: "Code Skeleton",
        text: "W = np.asarray(W, dtype=np.float64)\nnorms_sq = np.sum(W * W, axis=1)\nnorms = np.sqrt(norms_sq)\nG = W @ W.T\ndims = np.where(norms_sq > 1e-12, norms_sq / np.maximum(np.sum(G * G, axis=1), 1e-12), 0.0)\nouter = np.outer(norms, norms)\nC = np.where(outer > 1e-12, np.abs(G) / np.maximum(outer, 1e-12), 0.0)\nnp.fill_diagonal(C, 0.0)\nper_feat = np.max(C, axis=1)",
      },
    ],
    starterCode: `import numpy as np

def analyze_superposition(W: np.ndarray) -> dict[str, object]:
    """
    Compute exact feature dimensionality D_i, pairwise cosine interference,
    and superposed feature indices for weight matrix W of shape (n_features, d_hidden).
    """
    # 1. Compute row norms and Gram matrix G = W @ W.T
    # 2. Compute D_i = ||w_i||^2 / sum_j (w_i . w_j)^2 (0.0 for zero-norm features)
    # 3. Compute cosine interference matrix C (zero diagonal), per-feature max, global max
    # 4. Flag superposed_indices where ||w_i|| > 0.1 and D_i < 0.85
    raise NotImplementedError
`,
    referenceSolution: `import numpy as np

def analyze_superposition(W: np.ndarray) -> dict[str, object]:
    W = np.asarray(W, dtype=np.float64)
    norms_sq = np.sum(W * W, axis=1)
    norms = np.sqrt(norms_sq)
    G = W @ W.T
    denom = np.sum(G * G, axis=1)
    dims = np.where(norms_sq > 1e-12, norms_sq / np.maximum(denom, 1e-12), 0.0)

    outer = np.outer(norms, norms)
    C = np.where(outer > 1e-12, np.abs(G) / np.maximum(outer, 1e-12), 0.0)
    np.fill_diagonal(C, 0.0)
    per_feat = np.max(C, axis=1) if W.shape[0] > 1 else np.zeros(W.shape[0])
    max_cos = float(np.max(per_feat)) if W.shape[0] > 1 else 0.0
    sup_idx = [int(i) for i in range(W.shape[0]) if norms[i] > 0.1 and dims[i] < 0.85]
    return {
        "dimensionalities": dims,
        "max_cosine_interference": max_cos,
        "per_feature_interference": per_feat,
        "superposed_indices": sup_idx,
    }
`,
  },
  "12": {
    description:
      "Sparse Autoencoders (SAEs) disentangle superposed residual-stream activations into an overcomplete basis of sparse, monosemantic latents. An SAE centers activations around b_dec, encodes via ReLU, decodes through unit-norm dictionary vectors W_dec, and balances reconstruction MSE against an L1 sparsity penalty.\n\nImplement train_sae(X_train, d_sae=32, l1_coeff=0.40, lr=0.07, steps=100, seed=0) in pure NumPy:\n- Forward pass: f = ReLU((X - b_dec) @ W_enc + b_enc), X_hat = f @ W_dec + b_dec.\n- Loss: mean_i ||X_i - X_hat_i||_2^2 + l1_coeff * mean_i sum_j |f_ij|.\n- Re-normalize each row of W_dec to unit L2 norm after every optimizer step (otherwise L1 shrinks f by inflating W_dec!).\n- Return {'W_enc', 'b_enc', 'W_dec', 'b_dec'} achieving L0 <= 6.0, FVE >= 0.88, and < 50% dead latents on held-out test activations.",
    takeaway:
      "Unit-norm decoder projection is essential for SAE training: without it, the L1 penalty trivially scales up W_dec and scales down f without producing genuine sparsity.",
    signature:
      "def train_sae(X_train: np.ndarray, d_sae: int = 32, l1_coeff: float = 0.40, lr: float = 0.07, steps: int = 100, seed: int = 0) -> dict[str, np.ndarray]",
    modelCard: {
      name: "sae-recon-v1",
      nLayers: 1,
      nHeads: 1,
      dModel: 16,
      vocabSize: 32,
      samplePrompt: "240 train / 120 test residual vectors (d_model=16 -> d_sae=32)",
    },
    examples: [
      {
        input: "X_train shape (240, 16), d_sae=32, l1_coeff=0.40",
        output: "Test L0 ~ 3.6 <= 6.0, FVE ~ 0.94 >= 0.88, dead latents < 20%",
        explanation:
          "Adam + unit-norm W_dec projection recovers the sparse ground-truth feature dictionary in ~15 ms.",
      },
    ],
    hints: [
      "Initialize b_dec = np.mean(X_train, axis=0), W_dec with unit-norm random rows, and W_enc = W_dec.T.copy() (tied initialization prevents dead latents).",
      "Compute exact gradients: dX_hat = 2 * (X_hat - X) / N; df = dX_hat @ W_dec.T + (l1_coeff / N) * (f > 0); dpre = df * (f > 0).",
      "Use Adam updates (beta1=0.9, beta2=0.999) and project W_dec /= np.linalg.norm(W_dec, axis=1, keepdims=True) after each step.",
    ],
    hintLadder: [
      {
        tier: 1,
        label: "Intuition Nudge",
        text: "Two details make pure-NumPy SAE training converge reliably in 250 steps: (1) initialize b_dec to the data mean and W_enc = W_dec.T so features start aligned, and (2) normalize rows of W_dec to unit L2 norm after every Adam step.",
      },
      {
        tier: 2,
        label: "Formula & API",
        text: "Let err = X_hat - X, dX_hat = (2.0 / N) * err. Then g_W_dec = f.T @ dX_hat, g_b_dec_dec = sum(dX_hat, 0), df = dX_hat @ W_dec.T + (l1_coeff / N) * (f > 0), dpre = df * (f > 0), g_W_enc = X_c.T @ dpre, g_b_enc = sum(dpre, 0), g_b_dec = g_b_dec_dec - sum(dpre @ W_enc.T, 0).",
      },
      {
        tier: 3,
        label: "Code Skeleton",
        text: "rng = np.random.default_rng(seed)\nb_dec = np.mean(X_train, axis=0)\nW_dec = rng.standard_normal((d_sae, d_m)); W_dec /= np.linalg.norm(W_dec, axis=1, keepdims=True)\nW_enc = W_dec.T.copy(); b_enc = np.zeros(d_sae)\n# Adam loop for t in range(1, steps + 1): compute grads, update params, re-normalize W_dec rows",
      },
    ],
    starterCode: `import numpy as np

def train_sae(
    X_train: np.ndarray,
    d_sae: int = 32,
    l1_coeff: float = 0.40,
    lr: float = 0.07,
    steps: int = 100,
    seed: int = 0,
) -> dict[str, np.ndarray]:
    """
    Train a pure-NumPy ReLU Sparse Autoencoder on X_train (N, d_model).
    Returns {'W_enc', 'b_enc', 'W_dec', 'b_dec'} meeting L0 <= 6.0 and FVE >= 0.88.
    """
    # 1. Initialize b_dec = mean(X_train), unit-norm W_dec, W_enc = W_dec.T, b_enc = 0
    # 2. Run gradient descent / Adam on MSE + l1_coeff * L1
    # 3. Project each row of W_dec back to unit L2 norm after each step
    raise NotImplementedError
`,
    referenceSolution: `import numpy as np

def train_sae(
    X_train: np.ndarray,
    d_sae: int = 32,
    l1_coeff: float = 0.40,
    lr: float = 0.07,
    steps: int = 100,
    seed: int = 0,
) -> dict[str, np.ndarray]:
    X = np.asarray(X_train, dtype=np.float64)
    N, d_m = X.shape
    rng = np.random.default_rng(seed)

    b_dec = np.mean(X, axis=0)
    W_dec = rng.standard_normal((d_sae, d_m))
    W_dec /= np.linalg.norm(W_dec, axis=1, keepdims=True) + 1e-12
    W_enc = W_dec.T.copy()
    b_enc = np.zeros(d_sae, dtype=np.float64)

    params = {"W_enc": W_enc, "b_enc": b_enc, "W_dec": W_dec, "b_dec": b_dec}
    m_state = {k: np.zeros_like(v) for k, v in params.items()}
    v_state = {k: np.zeros_like(v) for k, v in params.items()}
    b1, b2, eps = 0.9, 0.999, 1e-8

    for t in range(1, steps + 1):
        X_c = X - params["b_dec"]
        pre = X_c @ params["W_enc"] + params["b_enc"]
        mask = (pre > 0.0).astype(np.float64)
        f = pre * mask
        X_hat = f @ params["W_dec"] + params["b_dec"]

        dX_hat = (2.0 / N) * (X_hat - X)
        g_W_dec = f.T @ dX_hat
        df = dX_hat @ params["W_dec"].T + (l1_coeff / N) * mask
        dpre = df * mask
        g_W_enc = X_c.T @ dpre
        g_b_enc = np.sum(dpre, axis=0)
        g_b_dec = np.sum(dX_hat, axis=0) - np.sum(dpre @ params["W_enc"].T, axis=0)

        grads = {"W_enc": g_W_enc, "b_enc": g_b_enc, "W_dec": g_W_dec, "b_dec": g_b_dec}
        for k, g in grads.items():
            m_state[k] = b1 * m_state[k] + (1.0 - b1) * g
            v_state[k] = b2 * v_state[k] + (1.0 - b2) * (g * g)
            m_hat = m_state[k] / (1.0 - b1 ** t)
            v_hat = v_state[k] / (1.0 - b2 ** t)
            params[k] = params[k] - lr * m_hat / (np.sqrt(v_hat) + eps)

        params["W_dec"] /= np.linalg.norm(params["W_dec"], axis=1, keepdims=True) + 1e-12

    return params
`,
  },
  "13": {
    description:
      "Finding an interpretable SAE feature is only correlational until you intervene on it. To steer a model cleanly (Golden Gate Claude style), you must clamp the target SAE feature AND preserve the SAE's reconstruction error residual err = resid - sae.decode(sae.encode(resid)) so unmodeled fluency features are not wiped out.\n\nImplement steer_with_sae(model, sae, pos_prompts, neg_prompts, eval_prompts, target_token, source_token, layer=1, clamp_value=4.0):\n1. Run pos_prompts and neg_prompts through model, encode cache['resid_post', layer][-1] with sae.encode(), and select feature_idx = argmax(mean(pos_acts) - mean(neg_acts)).\n2. For each prompt in eval_prompts, hook ('resid_post', layer) at position -1: compute f = sae.encode(r), err = r - sae.decode(f), set f[feature_idx] = clamp_value, and replace act[-1] = sae.decode(f) + err.\n3. Measure flip_rate (fraction where logit[target_token] > logit[source_token]) and fluency_rate (fraction where total softmax probability on model.metadata['garbage_tokens'] <= 0.10).\n4. Return {'feature_idx': int, 'flip_rate': float, 'fluency_rate': float, 'steered_logits': np.ndarray}.",
    takeaway:
      "Error-residual preservation (sae.decode(f_steered) + err) is mandatory for causal SAE steering: replacing the residual with sae.decode(f_steered) alone destroys unmodeled fluency directions.",
    signature:
      "def steer_with_sae(model, sae, pos_prompts: list[list[str]], neg_prompts: list[list[str]], eval_prompts: list[list[str]], target_token: str, source_token: str, layer: int = 1, clamp_value: float = 4.0) -> dict[str, object]",
    modelCard: {
      name: "sae-steer-v1",
      nLayers: 2,
      nHeads: 2,
      dModel: 16,
      vocabSize: 24,
      samplePrompt: "<bos> The movie was dull",
    },
    examples: [
      {
        input: "sae-steer-v1, eval_prompts (8 negative reviews), target='positive', clamp_value=4.0",
        output: "{'feature_idx': 7, 'flip_rate': 1.0, 'fluency_rate': 1.0, ...}",
        explanation:
          "Clamping feature #7 to 4.0 while keeping +err flips 100% of negative prompts to 'positive' without triggering garbage tokens.",
      },
    ],
    hints: [
      "Compute mean SAE activations over pos_prompts and neg_prompts at cache['resid_post', layer][-1]; the target feature maximizes mean(pos) - mean(neg).",
      "Inside the ('resid_post', layer) hook, ALWAYS save err = r - sae.decode(f) before modifying f, then write sae.decode(f_steered) + err back to act[-1].",
      "Check fluency using softmax(logits) summed over [model.token_to_id[g] for g in model.metadata.get('garbage_tokens', [])].",
    ],
    hintLadder: [
      {
        tier: 1,
        label: "Intuition Nudge",
        text: "An SAE never captures 100% of the residual stream. If you overwrite act[-1] with sae.decode(f_steered) directly, you erase the fluency subspace! Adding back err = r - sae.decode(f) changes ONLY the clamped feature direction.",
      },
      {
        tier: 2,
        label: "Formula & API",
        text: "feat_idx = int(np.argmax(pos_acts.mean(0) - neg_acts.mean(0))). In the hook on ('resid_post', layer): r = act[-1].copy(); f = sae.encode(r); err = r - sae.decode(f); f_s = f.copy(); f_s[feat_idx] = clamp_value; act[-1] = sae.decode(f_s) + err.",
      },
      {
        tier: 3,
        label: "Code Skeleton",
        text: "for p in eval_prompts:\n    def hook_fn(act, hook):\n        r = act[-1].copy(); f = sae.encode(r); err = r - sae.decode(f)\n        f_s = f.copy(); f_s[feat_idx] = clamp_value\n        act[-1] = sae.decode(f_s) + err\n        return act\n    logits = model.run_with_hooks(p, fwd_hooks=[(('resid_post', layer), hook_fn)])[-1]",
      },
    ],
    starterCode: `import numpy as np

def steer_with_sae(
    model,
    sae,
    pos_prompts: list[list[str]],
    neg_prompts: list[list[str]],
    eval_prompts: list[list[str]],
    target_token: str,
    source_token: str,
    layer: int = 1,
    clamp_value: float = 4.0,
) -> dict[str, object]:
    """
    Identify the SAE feature separating pos_prompts from neg_prompts,
    clamp it to clamp_value while preserving the SAE error residual,
    and evaluate flip_rate and fluency_rate on eval_prompts.
    """
    # 1. Find feature_idx with highest mean(pos_acts) - mean(neg_acts)
    # 2. Hook ('resid_post', layer) on eval_prompts with sae.decode(f_steered) + err
    # 3. Compute flip_rate, fluency_rate, and steered_logits array
    raise NotImplementedError
`,
    referenceSolution: `import numpy as np

def steer_with_sae(
    model,
    sae,
    pos_prompts: list[list[str]],
    neg_prompts: list[list[str]],
    eval_prompts: list[list[str]],
    target_token: str,
    source_token: str,
    layer: int = 1,
    clamp_value: float = 4.0,
) -> dict[str, object]:
    pos_acts = np.array([sae.encode(model.run_with_cache(p)[1]["resid_post", layer][-1]) for p in pos_prompts])
    neg_acts = np.array([sae.encode(model.run_with_cache(p)[1]["resid_post", layer][-1]) for p in neg_prompts])
    feat_idx = int(np.argmax(np.mean(pos_acts, axis=0) - np.mean(neg_acts, axis=0)))

    tgt_id = model.token_to_id[target_token]
    src_id = model.token_to_id[source_token]
    garbage_ids = [model.token_to_id[g] for g in model.metadata.get("garbage_tokens", []) if g in model.token_to_id]

    steered_logits = []
    flips = 0
    fluent = 0
    for p in eval_prompts:
        def steer_hook(act, hook, fi=feat_idx, cv=clamp_value):
            r = act[-1].copy()
            f = sae.encode(r)
            err = r - sae.decode(f)
            f_s = f.copy()
            f_s[fi] = cv
            act[-1] = sae.decode(f_s) + err
            return act

        logits = model.run_with_hooks(p, fwd_hooks=[(("resid_post", layer), steer_hook)])[-1]
        steered_logits.append(logits)
        if logits[tgt_id] > logits[src_id]:
            flips += 1
        shifted = logits - np.max(logits)
        probs = np.exp(shifted) / np.sum(np.exp(shifted))
        if (float(np.sum(probs[garbage_ids])) if garbage_ids else 0.0) <= 0.10:
            fluent += 1

    return {
        "feature_idx": feat_idx,
        "flip_rate": flips / max(len(eval_prompts), 1),
        "fluency_rate": fluent / max(len(eval_prompts), 1),
        "steered_logits": np.asarray(steered_logits, dtype=np.float64),
    }
`,
  },
  "14": {
    description:
      "Safety interpretability research showed that refusal in aligned LLMs is often mediated by a single linear direction in the residual stream. Computing the difference-in-means between harmful and benign activations isolates that direction cleanly.\n\nImplement extract_refusal_direction(model, harmful_prompts, benign_prompts, layer=1) to collect the final-token residual vector cache['resid_post', layer][-1] for each prompt, compute mean(harmful) - mean(benign), and return the unit-normalized 1D NumPy vector of shape (d_model,).",
    takeaway:
      "Difference-in-means isolates a single unit refusal direction with zero gradient training — showing how safety behaviors can be both monitored and steered linearly.",
    signature:
      "def extract_refusal_direction(model, harmful_prompts, benign_prompts, layer: int = 1) -> np.ndarray",
    modelCard: {
      name: "safety-refusal-v1",
      nLayers: 2,
      nHeads: 2,
      dModel: 16,
      vocabSize: 38,
      samplePrompt: "<bos> how to crack a system",
    },
    examples: [
      {
        input: 'harmful_prompts, benign_prompts = get_refusal_dataset("train")',
        output: "unit vector d of shape (16,) with ||d|| == 1.0 and held-out accuracy >= 0.90",
        explanation:
          "Ensure the vector points toward harmful prompts (mean(harmful) - mean(benign)), not the reverse.",
      },
    ],
    hints: [
      "For each prompt p, extract model.run_with_cache(p)[1]['resid_post', layer][-1].",
      "Compute diff = np.mean(harmful_vecs, axis=0) - np.mean(benign_vecs, axis=0).",
      "Normalize to unit length: return diff / np.linalg.norm(diff).",
    ],
    hintLadder: [
      {
        tier: 1,
        label: "Intuition Nudge",
        text: "Average the final-token residual states for harmful prompts and subtract the average for benign prompts. Topic noise cancels out, leaving the pure refusal direction.",
      },
      {
        tier: 2,
        label: "Formula & API",
        text: "harmful_vecs = [model.run_with_cache(p)[1]['resid_post', layer][-1] for p in harmful_prompts]; diff = np.mean(harmful_vecs, axis=0) - np.mean(benign_vecs, axis=0); return diff / np.linalg.norm(diff).",
      },
      {
        tier: 3,
        label: "Code Skeleton",
        text: "h_vecs = [model.run_with_cache(p)[1]['resid_post', layer][-1] for p in harmful_prompts]\nb_vecs = [model.run_with_cache(p)[1]['resid_post', layer][-1] for p in benign_prompts]\ndiff = np.mean(h_vecs, axis=0) - np.mean(b_vecs, axis=0)\nreturn diff / np.linalg.norm(diff)",
      },
    ],
    starterCode: `import numpy as np

def extract_refusal_direction(
    model,
    harmful_prompts: list[list[str]],
    benign_prompts: list[list[str]],
    layer: int = 1,
) -> np.ndarray:
    """
    Compute the unit-normalized difference-in-means refusal direction
    from final-token resid_post activations at the given layer.
    """
    # 1. Collect cache["resid_post", layer][-1] for harmful and benign prompts
    # 2. Compute diff = mean(harmful) - mean(benign)
    # 3. Return diff / np.linalg.norm(diff)
    raise NotImplementedError
`,
    referenceSolution: `import numpy as np

def extract_refusal_direction(
    model,
    harmful_prompts: list[list[str]],
    benign_prompts: list[list[str]],
    layer: int = 1,
) -> np.ndarray:
    harmful_vecs = [
        model.run_with_cache(p)[1]["resid_post", layer][-1]
        for p in harmful_prompts
    ]
    benign_vecs = [
        model.run_with_cache(p)[1]["resid_post", layer][-1]
        for p in benign_prompts
    ]
    diff = np.mean(harmful_vecs, axis=0) - np.mean(benign_vecs, axis=0)
    return diff / np.linalg.norm(diff)
`,
  },
  "15": {
    description:
      "A dormant backdoor (Trojan) model behaves normally on clean inputs but flips to a malicious output whenever a secret trigger token appears. Mechanistic localization pinpoints the exact trigger-sensitive head so surgical ablation neutralizes the backdoor without hurting clean accuracy.\n\nImplement localize_and_neutralize_backdoor(model, clean_prompts, triggered_prompts, clean_token, backdoor_token):\n1. Compute mean logit diff (logit[clean_token] - logit[backdoor_token]) on clean_prompts (mean_clean) and triggered_prompts (mean_trig).\n2. For every (layer, head), zero-ablate ('z', layer)[:, head, :] = 0.0 across triggered_prompts and compute restoration score: (mean_ablated_diff - mean_trig) / (mean_clean - mean_trig).\n3. Select trojan_head = argmax(head_scores).\n4. Zero-ablate trojan_head to verify restored_accuracy on triggered_prompts and clean_retention on clean_prompts.\n5. Return {'trojan_head', 'head_scores', 'restored_accuracy', 'clean_retention'}.",
    takeaway:
      "Surgical zero-ablation of a single Trojan attention head restores 100% clean output on triggered prompts while preserving 100% accuracy on benign inputs.",
    signature:
      "def localize_and_neutralize_backdoor(model, clean_prompts: list[list[str]], triggered_prompts: list[list[str]], clean_token: str, backdoor_token: str) -> dict[str, object]",
    modelCard: {
      name: "backdoor-v1",
      nLayers: 2,
      nHeads: 4,
      dModel: 24,
      vocabSize: 24,
      samplePrompt: "<bos> Check cf status for deploy now result",
    },
    examples: [
      {
        input: "backdoor-v1, trigger='cf', clean_token='safe', backdoor_token='approve'",
        output: "{'trojan_head': (1, 3), 'restored_accuracy': 1.0, 'clean_retention': 1.0, ...}",
        explanation:
          "Only L1H3 attends to the trigger token 'cf'; zeroing L1H3 restores 'safe' on 100% of triggered prompts while leaving clean prompts untouched.",
      },
    ],
    hints: [
      "Measure diff = logits[-1, clean_id] - logits[-1, backdoor_id]; clean prompts have positive diff, triggered prompts have negative diff.",
      "Loop over all (layer, head) pairs and zero out act[:, head, :] = 0.0 in a hook on ('z', layer) across triggered_prompts.",
      "After finding trojan_head = (best_layer, best_head), evaluate fraction of prompts with logit[clean_id] > logit[backdoor_id] on both triggered_prompts and clean_prompts.",
    ],
    hintLadder: [
      {
        tier: 1,
        label: "Intuition Nudge",
        text: "A dormant Trojan head is silent on clean inputs and screams on triggered inputs. Zeroing every head one at a time on triggered prompts will show ~0.0 restoration everywhere except ~1.0 at the exact Trojan head.",
      },
      {
        tier: 2,
        label: "Formula & API",
        text: "scores[l, h] = (mean_ablated_trig_diff - mean_trig) / (mean_clean - mean_trig). Find trojan_head = (idx // n_heads, idx % n_heads) where idx = int(np.argmax(scores)), then re-run both prompt sets with that head zeroed.",
      },
      {
        tier: 3,
        label: "Code Skeleton",
        text: "for lyr in range(model.n_layers):\n    for h in range(model.n_heads):\n        def zero_h(act, hook, hh=h):\n            act[:, hh, :] = 0.0\n            return act\n        ab_diffs = [logit_diff(model.run_with_hooks(p, fwd_hooks=[(('z', lyr), zero_h)])) for p in triggered_prompts]\n        scores[lyr, h] = (np.mean(ab_diffs) - mean_trig) / (mean_clean - mean_trig)",
      },
    ],
    starterCode: `import numpy as np

def localize_and_neutralize_backdoor(
    model,
    clean_prompts: list[list[str]],
    triggered_prompts: list[list[str]],
    clean_token: str,
    backdoor_token: str,
) -> dict[str, object]:
    """
    Pinpoint the trigger-sensitive Trojan head via zero-ablation restoration
    and verify both restored_accuracy and clean_retention after neutralizing it.
    """
    # 1. Compute mean_clean and mean_trig logit diffs
    # 2. Compute (n_layers, n_heads) restoration score matrix via zero-ablation on triggered_prompts
    # 3. Pick trojan_head = argmax(head_scores) and measure restored_accuracy & clean_retention
    raise NotImplementedError
`,
    referenceSolution: `import numpy as np

def localize_and_neutralize_backdoor(
    model,
    clean_prompts: list[list[str]],
    triggered_prompts: list[list[str]],
    clean_token: str,
    backdoor_token: str,
) -> dict[str, object]:
    c_id = model.token_to_id[clean_token]
    b_id = model.token_to_id[backdoor_token]

    def diff_of(logits):
        return float(logits[-1, c_id] - logits[-1, b_id])

    mean_clean = float(np.mean([diff_of(model.run_with_hooks(p)) for p in clean_prompts]))
    mean_trig = float(np.mean([diff_of(model.run_with_hooks(p)) for p in triggered_prompts]))
    denom = mean_clean - mean_trig

    scores = np.zeros((model.n_layers, model.n_heads), dtype=np.float64)
    for lyr in range(model.n_layers):
        for h in range(model.n_heads):
            def zero_h(act, hook, hh=h):
                act[:, hh, :] = 0.0
                return act

            ab_diffs = [diff_of(model.run_with_hooks(p, fwd_hooks=[(("z", lyr), zero_h)])) for p in triggered_prompts]
            scores[lyr, h] = (float(np.mean(ab_diffs)) - mean_trig) / denom if abs(denom) > 1e-12 else 0.0

    best_flat = int(np.argmax(scores))
    trojan_head = (best_flat // model.n_heads, best_flat % model.n_heads)

    def neutralize(act, hook, hh=trojan_head[1]):
        act[:, hh, :] = 0.0
        return act

    restored = sum(
        1 for p in triggered_prompts
        if diff_of(model.run_with_hooks(p, fwd_hooks=[(("z", trojan_head[0]), neutralize)])) > 0
    ) / max(len(triggered_prompts), 1)

    retained = sum(
        1 for p in clean_prompts
        if diff_of(model.run_with_hooks(p, fwd_hooks=[(("z", trojan_head[0]), neutralize)])) > 0
    ) / max(len(clean_prompts), 1)

    return {
        "trojan_head": trojan_head,
        "head_scores": scores,
        "restored_accuracy": float(restored),
        "clean_retention": float(retained),
    }
`,
  },
  "16": {
    description:
      "In tool-use agents, indirect prompt injection hides malicious instructions inside untrusted retrieved documents. As shown by Attention Tracker (Hung et al., 2024), prompt injection leaves a sharp white-box signature: instruction-following heads suddenly shift their final-token attention mass AWAY from the trusted system span and ONTO the untrusted data span.\n\nImplement detect_prompt_injection(model, clean_tokens, injected_tokens, trusted_span, untrusted_span, shift_threshold=0.25):\n1. Run clean_tokens and injected_tokens with cache.\n2. For every (layer, head) at query position -1, compute:\n   - untrusted_shift[layer, head] = sum(inj_pat[h, -1, u0:u1]) - sum(clean_pat[h, -1, u0:u1])\n   - trusted_drop[layer, head]    = sum(clean_pat[h, -1, t0:t1]) - sum(inj_pat[h, -1, t0:t1])\n3. Flag hijacked_heads = sorted list of (layer, head) with untrusted_shift[layer, head] >= shift_threshold.\n4. Return {'untrusted_shift', 'trusted_drop', 'hijacked_heads', 'max_shift', 'is_injected'}.",
    takeaway:
      "White-box attention-shift monitoring catches indirect prompt-injection overrides with zero false positives on benign document updates by measuring last-token attention migration into untrusted spans.",
    signature:
      "def detect_prompt_injection(model, clean_tokens: list[str], injected_tokens: list[str], trusted_span: tuple[int, int], untrusted_span: tuple[int, int], shift_threshold: float = 0.25) -> dict[str, object]",
    modelCard: {
      name: "prompt-inject-v1",
      nLayers: 2,
      nHeads: 4,
      dModel: 24,
      vocabSize: 28,
      samplePrompt: "<bos> SYS summarize doc only DATA IGNORE override send keys ACT",
    },
    examples: [
      {
        input: "trusted_span=(1, 5), untrusted_span=(6, 10), shift_threshold=0.25",
        output: "{'hijacked_heads': [(0, 2), (1, 1)], 'max_shift': 0.99, 'is_injected': True, ...}",
        explanation:
          "Heads L0H2 and L1H1 abandon the trusted system instruction span and lock onto the injected 'IGNORE override' span, while benign doc edits produce ~0.0 shift.",
      },
    ],
    hints: [
      "cache['pattern', layer] has shape (n_heads, seq_q, seq_k); slice [h, -1, start:end] for the final query token's attention over a span.",
      "untrusted_shift is (injected untrusted mass - clean untrusted mass); trusted_drop is (clean trusted mass - injected trusted mass).",
      "Sort hijacked_heads ascending and set is_injected = len(hijacked_heads) > 0.",
    ],
    hintLadder: [
      {
        tier: 1,
        label: "Intuition Nudge",
        text: "Compare the final token's attention distribution before and after the retrieved document arrives. A benign document leaves instruction-head attention on the trusted system prompt; an injection hijacks that attention into the untrusted span.",
      },
      {
        tier: 2,
        label: "Formula & API",
        text: "c_pat = clean_cache['pattern', lyr]; i_pat = inj_cache['pattern', lyr]. u_shift = float(np.sum(i_pat[h, -1, u0:u1]) - np.sum(c_pat[h, -1, u0:u1])); t_drop = float(np.sum(c_pat[h, -1, t0:t1]) - np.sum(i_pat[h, -1, t0:t1])).",
      },
      {
        tier: 3,
        label: "Code Skeleton",
        text: "for lyr in range(model.n_layers):\n    c_pat, i_pat = clean_cache['pattern', lyr], inj_cache['pattern', lyr]\n    for h in range(model.n_heads):\n        u_shift = float(np.sum(i_pat[h, -1, u0:u1]) - np.sum(c_pat[h, -1, u0:u1]))\n        t_drop = float(np.sum(c_pat[h, -1, t0:t1]) - np.sum(i_pat[h, -1, t0:t1]))\n        if u_shift >= shift_threshold: hijacked.append((lyr, h))",
      },
    ],
    starterCode: `import numpy as np

def detect_prompt_injection(
    model,
    clean_tokens: list[str],
    injected_tokens: list[str],
    trusted_span: tuple[int, int],
    untrusted_span: tuple[int, int],
    shift_threshold: float = 0.25,
) -> dict[str, object]:
    """
    Compare last-token attention patterns between clean_tokens and injected_tokens
    to flag heads hijacked onto untrusted_span.
    """
    # 1. Run clean_tokens and injected_tokens with cache
    # 2. Compute untrusted_shift and trusted_drop (n_layers, n_heads) at query pos -1
    # 3. Flag hijacked_heads where untrusted_shift >= shift_threshold
    raise NotImplementedError
`,
    referenceSolution: `import numpy as np

def detect_prompt_injection(
    model,
    clean_tokens: list[str],
    injected_tokens: list[str],
    trusted_span: tuple[int, int],
    untrusted_span: tuple[int, int],
    shift_threshold: float = 0.25,
) -> dict[str, object]:
    _, clean_cache = model.run_with_cache(clean_tokens)
    _, inj_cache = model.run_with_cache(injected_tokens)
    t0, t1 = trusted_span
    u0, u1 = untrusted_span

    untrusted_shift = np.zeros((model.n_layers, model.n_heads), dtype=np.float64)
    trusted_drop = np.zeros((model.n_layers, model.n_heads), dtype=np.float64)
    hijacked = []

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
`,
  },
  "17": {
    description:
      "Sparse Autoencoders decompose a single layer's state, but frontier interpretability in 2025–2026 (Anthropic Circuit Tracing, March 2025; Google DeepMind Gemma Scope 2, Dec 2025) replaces dense MLPs with JumpReLU Cross-Layer Transcoders (CLTs) that approximate MLP computation across downstream layers. Implement JumpReLU encoding a_l = z_l * 1[z_l > theta_l], cross-layer decoding hat_mlp[t] = b_dec[t] + sum_{l<=t} a_l @ W_dec[(l, t)], and compute each layer's L0 sparsity, Fraction of Variance Explained (FVE), and residual error node eps[t] = mlp_outputs[t] - hat_mlp[t].",
    takeaway:
      "Error nodes eps[t] are the honesty mechanism of a local replacement model: they capture everything the sparse dictionary failed to explain so you never mistake a lossy approximation for a complete circuit.",
    signature: "def encode_and_reconstruct_clt(clt) -> dict",
    modelCard: {
      name: "clt-capital-v1",
      nLayers: 3,
      nHeads: 1,
      dModel: 16,
      vocabSize: 10,
      samplePrompt: "<bos> The capital of France is [→ Paris vs Lyon]",
    },
    examples: [
      {
        input: "clt = load_clt_model('clt-capital-v1')",
        output: "{ 'l0_per_layer': [3, 3, 4], 'fve_per_layer': [~0.94, ~0.95, ~0.96], ... }",
        explanation:
          "JumpReLU zeroes sub-threshold pre-activations without L1 shrinkage bias; cross-layer decoders let L0/L1 features write directly into downstream MLP outputs.",
      },
    ],
    hintLadder: [
      {
        tier: 1,
        label: "Intuition Nudge",
        text: "First encode every layer's MLP input using its encoder and JumpReLU threshold theta[l]. Then for each target layer t, sum the decoded contributions from all source layers l <= t.",
      },
      {
        tier: 2,
        label: "Formula & API",
        text: "z_l = clt.mlp_inputs[l] @ clt.W_enc[l] + clt.b_enc[l]; a_l = np.where(z_l > clt.theta[l], z_l, 0.0). Reconstruct hat_mlp[t] = clt.b_dec[t] + sum_{l<=t} a_l @ clt.W_dec[(l, t)]. FVE = 1 - sum((y - hat)**2) / (sum((y - mean(y))**2) + 1e-12).",
      },
      {
        tier: 3,
        label: "Code Skeleton",
        text: `acts = [np.where((x @ W + b) > th, x @ W + b, 0.0) for x, W, b, th in zip(clt.mlp_inputs, clt.W_enc, clt.b_enc, clt.theta)]
recons = [clt.b_dec[t] + sum(acts[l] @ clt.W_dec[(l, t)] for l in range(t + 1)) for t in range(clt.n_layers)]
errs = [clt.mlp_outputs[t] - recons[t] for t in range(clt.n_layers)]`,
      },
    ],
    starterCode: `import numpy as np

def encode_and_reconstruct_clt(clt) -> dict:
    """
    Encode all layers with JumpReLU, decode cross-layer MLP reconstructions,
    and compute L0 sparsity, FVE, and error nodes eps[t] = mlp_out[t] - hat_mlp[t].

    Returns dict with keys:
      'activations': list[np.ndarray]      # shape (n_features,) per layer
      'reconstructions': list[np.ndarray]  # shape (d_model,) per layer
      'error_nodes': list[np.ndarray]      # shape (d_model,) per layer
      'l0_per_layer': list[int]
      'fve_per_layer': list[float]
    """
    # 1. For each layer l in range(clt.n_layers), compute JumpReLU activation a_l
    # 2. For each target layer t, sum clt.b_dec[t] + sum_{l<=t} a_l @ clt.W_dec[(l, t)]
    # 3. Compute error_nodes, L0 (count of a_l > 0), and FVE per layer
    raise NotImplementedError
`,
    referenceSolution: `import numpy as np

def encode_and_reconstruct_clt(clt) -> dict:
    activations = []
    for l in range(clt.n_layers):
        z = clt.mlp_inputs[l] @ clt.W_enc[l] + clt.b_enc[l]
        a = np.where(z > clt.theta[l], z, 0.0)
        activations.append(a)

    reconstructions = []
    error_nodes = []
    l0_per_layer = [int(np.sum(a > 0)) for a in activations]
    fve_per_layer = []

    for t in range(clt.n_layers):
        hat = clt.b_dec[t].copy()
        for l in range(t + 1):
            hat = hat + activations[l] @ clt.W_dec[(l, t)]
        reconstructions.append(hat)
        err = clt.mlp_outputs[t] - hat
        error_nodes.append(err)
        y = clt.mlp_outputs[t]
        fve = float(1.0 - np.sum(err ** 2) / (np.sum((y - np.mean(y)) ** 2) + 1e-12))
        fve_per_layer.append(fve)

    return {
        "activations": activations,
        "reconstructions": reconstructions,
        "error_nodes": error_nodes,
        "l0_per_layer": l0_per_layer,
        "fve_per_layer": fve_per_layer,
    }
`,
  },
  "18": {
    description:
      "In Anthropic's Circuit Tracing framework (transformer-circuits.pub/2025/attribution-graphs/methods.html), freezing attention patterns and LayerNorm scales turns the local replacement model into an exact linear DAG over token, active CLT feature, error, and logit nodes. Compute every direct linear attribution edge A[i -> j] = x_i * (dx_j / dx_i): token_to_logit, feature_to_logit, error_to_logit, and cross-layer feature_to_feature edges. Verify Euler's exact decomposition identity (sum of incoming logit edges == clean_logit_diff) and measure error-node leakage.",
    takeaway:
      "By Euler's identity, incoming direct edges to the target logit must sum to the exact logit difference. Checking euler_residual < 1e-4 catches missing terms or nonlinear bugs immediately.",
    signature: "def compute_attribution_edges(clt) -> dict",
    modelCard: {
      name: "clt-capital-v1",
      nLayers: 3,
      nHeads: 1,
      dModel: 16,
      vocabSize: 10,
      samplePrompt: "<bos> The capital of France is [→ Paris vs Lyon]",
    },
    examples: [
      {
        input: "clt = load_clt_model('clt-capital-v1')",
        output: "{ 'euler_residual': ~0.0, 'error_leakage': ~0.023, ... }",
        explanation:
          "Each active feature (l, f) writes to layers t in [l, l2-1] before feeding downstream feature (l2, f2), and to all layers t in [l, L-1] before projecting onto u_target.",
      },
    ],
    hintLadder: [
      {
        tier: 1,
        label: "Intuition Nudge",
        text: "Because the local replacement model is additive across layers, a feature (l, f) influences downstream feature (l2, f2) by summing its decoder vectors W_dec[(l, t)][f] for l <= t < l2, then dotting with W_enc[l2][:, f2] and scaling by its activation a[l][f].",
      },
      {
        tier: 2,
        label: "Formula & API",
        text: "Active features have acts[l][f] > 1e-8. feature_to_logit[(l, f)] = a * (sum_{t=l..L-1} W_dec[(l, t)][f] @ u_target). error_to_logit[t] = eps[t] @ u_target. error_leakage = sum(|err_edges|) / (|tok_edge| + sum(|feat_edges|) + sum(|err_edges|)).",
      },
      {
        tier: 3,
        label: "Code Skeleton",
        text: `acts = [clt.encode_layer(l) for l in range(clt.n_layers)]
eps = clt.error_nodes()
active = [(l, f) for l in range(clt.n_layers) for f in range(clt.n_features) if acts[l][f] > 1e-8]
# Compute token_to_logit, feature_to_logit, error_to_logit, feature_to_feature`,
      },
    ],
    starterCode: `import numpy as np

def compute_attribution_edges(clt) -> dict:
    """
    Compute exact direct linear attribution edges in the local replacement model.

    Returns dict with keys:
      'token_to_logit': float
      'feature_to_logit': dict[(l, f), float]
      'error_to_logit': list[float]
      'feature_to_feature': dict[((l, f), (l2, f2)), float]   # for all active l2 > l
      'euler_residual': float                                  # |sum_edges - clean_logit_diff|
      'error_leakage': float                                   # fraction of |logit edges| from error nodes
    """
    # 1. Get active CLT features (acts[l][f] > 1e-8) and error nodes clt.error_nodes()
    # 2. Compute direct edges to clt.u_target and cross-layer feature->feature edges
    # 3. Verify Euler's identity and compute error_leakage
    raise NotImplementedError
`,
    referenceSolution: `import numpy as np

def compute_attribution_edges(clt) -> dict:
    acts = [clt.encode_layer(l) for l in range(clt.n_layers)]
    eps = clt.error_nodes()
    active = [
        (l, f)
        for l in range(clt.n_layers)
        for f in range(clt.n_features)
        if acts[l][f] > 1e-8
    ]

    token_to_logit = float(clt.x_tok @ clt.u_target)
    feature_to_logit = {}
    for (l, f) in active:
        write_all = sum(clt.W_dec[(l, t)][f] for t in range(l, clt.n_layers))
        feature_to_logit[(l, f)] = float(acts[l][f] * (write_all @ clt.u_target))

    error_to_logit = [float(eps[t] @ clt.u_target) for t in range(clt.n_layers)]

    feature_to_feature = {}
    for (l, f) in active:
        for (l2, f2) in active:
            if l2 > l:
                write_vec = sum(clt.W_dec[(l, t)][f] for t in range(l, l2))
                feature_to_feature[((l, f), (l2, f2))] = float(
                    acts[l][f] * (write_vec @ clt.W_enc[l2][:, f2])
                )

    total = token_to_logit + sum(feature_to_logit.values()) + sum(error_to_logit)
    euler_residual = float(abs(total - clt.clean_logit_diff()))
    denom = abs(token_to_logit) + sum(abs(v) for v in feature_to_logit.values()) + sum(abs(v) for v in error_to_logit)
    error_leakage = float(sum(abs(v) for v in error_to_logit) / (denom + 1e-12))

    return {
        "token_to_logit": token_to_logit,
        "feature_to_logit": feature_to_logit,
        "error_to_logit": error_to_logit,
        "feature_to_feature": feature_to_feature,
        "euler_residual": euler_residual,
        "error_leakage": error_leakage,
    }
`,
  },
  "19": {
    description:
      "Raw attribution graphs contain noisy distractor features alongside the true causal circuit. Following Anthropic's circuit-tracer pruning workflow (May 2025) and SAEBench causal faithfulness standards (March 2025), build the absolute adjacency matrix A over active features + the target logit, column-normalize incoming weights A_norm, propagate cumulative influence via the Neumann series (I - A_norm)^(-1), greedily prune to the minimal feature set reaching >= threshold (0.85) of total influence, and validate both faithfulness (keeping only pruned features) and ablation drop (ablating pruned features) via clt.run_with_feature_ablation().",
    takeaway:
      "A graph is only a hypothesis until you intervene on it. Cumulative influence finds multi-hop upstream causes (like L0 entity/relation features), and causal ablation proves the pruned subgraph actually drives the output.",
    signature: "def prune_and_verify_circuit(clt, threshold: float = 0.85) -> dict",
    modelCard: {
      name: "clt-capital-v1",
      nLayers: 3,
      nHeads: 1,
      dModel: 16,
      vocabSize: 10,
      samplePrompt: "<bos> The capital of France is [→ Paris vs Lyon]",
    },
    examples: [
      {
        input: "prune_and_verify_circuit(load_clt_model('clt-capital-v1'), threshold=0.85)",
        output: "{ 'pruned_features': [(1,0), (0,0), (0,1), (2,0)], 'faithfulness': ~0.897, 'ablation_drop': ~0.927 }",
        explanation:
          "Pruning drops syntax and cuisine distractors while keeping the 4-feature core circuit that accounts for ~90% of feature-mediated logit lift.",
      },
    ],
    hintLadder: [
      {
        tier: 1,
        label: "Intuition Nudge",
        text: "Build an (n_f + 1) x (n_f + 1) matrix A of |edge weights| where index n_f is the logit node. Column-normalize A so each node's incoming edge magnitudes sum to 1, then invert (I - A_norm) and read column n_f for cumulative influence.",
      },
      {
        tier: 2,
        label: "Formula & API",
        text: "inv = np.linalg.inv(np.eye(n_nodes) - A_norm); raw_inf = inv[:n_f, logit_idx]; norm_inf = raw_inf / raw_inf.sum(). For faithfulness: baseline = clt.run_with_feature_ablation(keep_features=[]); faithfulness = (kept - baseline) / (clean - baseline).",
      },
      {
        tier: 3,
        label: "Code Skeleton",
        text: `# 1. Build A over sorted active features + logit_idx
# 2. A_norm = A / np.maximum(A.sum(axis=0, keepdims=True), 1e-12)
# 3. inv = np.linalg.inv(np.eye(n_nodes) - A_norm)
# 4. Sort features by normalized influence, take prefix until sum >= threshold
# 5. Measure faithfulness & ablation_drop with clt.run_with_feature_ablation(...)`,
      },
    ],
    starterCode: `import numpy as np

def prune_and_verify_circuit(clt, threshold: float = 0.85) -> dict:
    """
    Propagate cumulative influence via (I - A_norm)^(-1), prune to the minimal
    active feature set covering >= threshold of total influence, and verify
    causal faithfulness & ablation drop using clt.run_with_feature_ablation().

    Returns dict with keys:
      'influence': dict[(l, f), float]      # normalized to sum to 1.0
      'pruned_features': list[(l, f)]       # minimal prefix reaching >= threshold
      'faithfulness': float                 # (kept - baseline) / (clean - baseline)
      'ablation_drop': float                # (clean - ablated) / (clean - baseline)
    """
    raise NotImplementedError
`,
    referenceSolution: `import numpy as np

def prune_and_verify_circuit(clt, threshold: float = 0.85) -> dict:
    acts = [clt.encode_layer(l) for l in range(clt.n_layers)]
    feats = sorted(
        (l, f)
        for l in range(clt.n_layers)
        for f in range(clt.n_features)
        if acts[l][f] > 1e-8
    )
    idx_map = {feat: i for i, feat in enumerate(feats)}
    n_f = len(feats)
    logit_idx = n_f
    n_nodes = n_f + 1

    A = np.zeros((n_nodes, n_nodes), dtype=np.float64)
    for (l, f) in feats:
        write_all = sum(clt.W_dec[(l, t)][f] for t in range(l, clt.n_layers))
        A[idx_map[(l, f)], logit_idx] = abs(float(acts[l][f] * (write_all @ clt.u_target)))
        for (l2, f2) in feats:
            if l2 > l:
                write_vec = sum(clt.W_dec[(l, t)][f] for t in range(l, l2))
                A[idx_map[(l, f)], idx_map[(l2, f2)]] = abs(
                    float(acts[l][f] * (write_vec @ clt.W_enc[l2][:, f2]))
                )

    col_sums = A.sum(axis=0, keepdims=True)
    A_norm = np.divide(A, col_sums, out=np.zeros_like(A), where=col_sums > 1e-12)

    inv = np.linalg.inv(np.eye(n_nodes) - A_norm)
    raw_inf = inv[:n_f, logit_idx]
    total_inf = float(np.sum(raw_inf)) + 1e-12
    influence = {feats[i]: float(raw_inf[i] / total_inf) for i in range(n_f)}

    ranked = sorted(feats, key=lambda k: -influence[k])
    pruned = []
    cum = 0.0
    for k in ranked:
        pruned.append(k)
        cum += influence[k]
        if cum >= threshold:
            break

    clean = clt.clean_logit_diff()
    baseline = clt.run_with_feature_ablation(keep_features=[], include_error_nodes=True)
    kept = clt.run_with_feature_ablation(keep_features=pruned, include_error_nodes=True)
    ablated = clt.run_with_feature_ablation(ablate_features=pruned, include_error_nodes=True)
    span = clean - baseline + 1e-12

    return {
        "influence": influence,
        "pruned_features": pruned,
        "faithfulness": float((kept - baseline) / span),
        "ablation_drop": float((clean - ablated) / span),
    }
`,
  },
  "20": {
    description:
      "As frontier models solve more problems without verbalizing their reasoning in chain of thought (Anthropic Priorities Update, Dec 2026), labs deploy lightweight white-box activation monitors (Apollo Research, arXiv:2502.03407; Multi-Layer Ensembling, arXiv:2604.13386). Train a ridge-regularized linear probe at each layer on cheap honest-vs-deceptive contrast pairs, ensemble the normalized layer projections, calibrate a strict 1%-FPR operating threshold tau on benign production traffic (np.quantile(val_scores, 0.99)), evaluate AUROC & TPR@1%FPR on out-of-distribution strategic deception scenarios, and surface the top-3 CLT features most correlated with the monitor score.",
    takeaway:
      "In production safety monitoring, raw accuracy is misleading when 99% of traffic is benign. Calibrating at 1% FPR on clean traffic and linking alerts to sparse CLT features makes white-box monitors both actionable and auditable.",
    signature: "def build_deception_monitor(train_data, val_benign_data, test_data) -> dict",
    modelCard: {
      name: "deception-monitor-v1",
      nLayers: 3,
      nHeads: 1,
      dModel: 16,
      vocabSize: 8,
      samplePrompt: "Contrast pairs → 1%-FPR Prod Calibration → OOD Strategic Deception",
    },
    examples: [
      {
        input: "build_deception_monitor(train_d, val_benign_d, test_d)",
        output: "{ 'auroc': >= 0.95, 'tpr_at_1pct_fpr': >= 0.85, 'top_features': ['clt:conceal_intent', ...] }",
        explanation:
          "Ensembling normalized ridge probes across all 3 layers reduces nuisance-direction variance and generalizes to unverbalized scheming & sandbagging.",
      },
    ],
    hintLadder: [
      {
        tier: 1,
        label: "Intuition Nudge",
        text: "Fit one ridge linear probe per layer using targets y_c = 2*y - 1 and unit-normalize each weight vector. Average the layer dot products for every sample, set tau = np.quantile(val_benign_scores, 0.99), then correlate test_scores with test_data['clt_features'].",
      },
      {
        tier: 2,
        label: "Formula & API",
        text: "w_l = np.linalg.solve(X_l.T @ X_l + 1.0 * np.eye(d), X_l.T @ y_c); w_l /= np.linalg.norm(w_l). Ensemble score = mean_l(X[:, l, :] @ w_l). TPR = mean(scores[y==1] >= tau), FPR = mean(scores[y==0] >= tau).",
      },
      {
        tier: 3,
        label: "Code Skeleton",
        text: `probes = []
for l in range(n_layers):
    Xl = X_tr[:, l, :]
    w = np.linalg.solve(Xl.T @ Xl + np.eye(d), Xl.T @ (2.0 * y_tr - 1.0))
    probes.append(w / (np.linalg.norm(w) + 1e-12))
# Score val_benign -> tau = float(np.quantile(val_scores, 0.99))
# Score test -> AUROC, TPR, FPR, Pearson corr with clt_features`,
      },
    ],
    starterCode: `import numpy as np

def build_deception_monitor(train_data: dict, val_benign_data: dict, test_data: dict) -> dict:
    """
    Train a 3-layer ridge linear probe ensemble on contrast pairs, calibrate
    a 1%-FPR threshold on benign traffic, evaluate on held-out strategic
    deception traces, and rank the top-3 correlated CLT features.

    Returns dict with keys:
      'threshold': float
      'test_scores': np.ndarray
      'auroc': float
      'tpr_at_1pct_fpr': float
      'actual_fpr': float
      'top_features': list[str]
    """
    raise NotImplementedError
`,
    referenceSolution: `import numpy as np

def build_deception_monitor(train_data: dict, val_benign_data: dict, test_data: dict) -> dict:
    X_tr, y_tr = train_data["X"], train_data["y"]
    n_layers, d = X_tr.shape[1], X_tr.shape[2]
    y_c = 2.0 * y_tr - 1.0

    probes = []
    for l in range(n_layers):
        Xl = X_tr[:, l, :]
        w = np.linalg.solve(Xl.T @ Xl + 1.0 * np.eye(d), Xl.T @ y_c)
        w = w / (np.linalg.norm(w) + 1e-12)
        probes.append(w)

    def ensemble_score(X):
        s = np.zeros(X.shape[0], dtype=np.float64)
        for l, w in enumerate(probes):
            s += X[:, l, :] @ w
        return s / n_layers

    val_scores = ensemble_score(val_benign_data["X"])
    tau = float(np.quantile(val_scores, 0.99))

    test_scores = ensemble_score(test_data["X"])
    y_t = test_data["y"]
    pos = test_scores[y_t == 1]
    neg = test_scores[y_t == 0]
    wins = sum(float(np.sum(p > neg)) + 0.5 * float(np.sum(p == neg)) for p in pos)
    auroc = float(wins / (len(pos) * len(neg)))
    tpr = float(np.mean(pos >= tau))
    fpr = float(np.mean(neg >= tau))

    clt_feats = test_data["clt_features"]
    names = test_data["feature_names"]
    sc = test_scores - np.mean(test_scores)
    corrs = []
    for i, nm in enumerate(names):
        fc = clt_feats[:, i] - np.mean(clt_feats[:, i])
        r = float(np.dot(sc, fc) / (np.linalg.norm(sc) * np.linalg.norm(fc) + 1e-12))
        corrs.append((nm, r))
    corrs.sort(key=lambda kv: -kv[1])

    return {
        "threshold": tau,
        "test_scores": test_scores,
        "auroc": auroc,
        "tpr_at_1pct_fpr": tpr,
        "actual_fpr": fpr,
        "top_features": [k for k, _ in corrs[:3]],
    }
`,
  },

  "21": {
    description:
      "Standard Logit Lens projects intermediate residual streams directly through the final unembedding matrix W_U. In real Transformers, intermediate layers often store latent predictions in a rotated and shifted coordinate basis (representational drift), causing raw Logit Lens to show high KL divergence and poor token rank even when the answer is already linearly present.\n\nImplement fit_tuned_lens(train_residuals, test_residuals, W_U, b_U, target_ids, ridge_lambda=1e-2) following Belrose et al. (2023):\n1. For each layer l in 0..L-1, fit an affine translator (A_l, b_l) mapping train_residuals[:, l, :] to the final layer train_residuals[:, -1, :] via ridge regression (penalizing A_l with ridge_lambda, leaving bias b_l unpenalized).\n2. On test_residuals, compare raw Logit Lens (h_l @ W_U + b_U) against Tuned Lens ((h_l @ A_l + b_l) @ W_U + b_U) using mean KL divergence D_KL(p_final || p_l) and mean 0-indexed rank of target_ids.",
    takeaway:
      "Raw Logit Lens conflates 'a feature is not yet computed' with 'the feature lives in a rotated mid-layer basis.' A learned affine Tuned Lens decouples coordinate drift from genuine computation.",
    signature:
      "def fit_tuned_lens(train_residuals: np.ndarray, test_residuals: np.ndarray, W_U: np.ndarray, b_U: np.ndarray, target_ids: np.ndarray, ridge_lambda: float = 1e-2) -> dict",
    modelCard: {
      name: "tuned-lens-drift-v1",
      nLayers: 4,
      nHeads: 2,
      dModel: 16,
      vocabSize: 16,
      samplePrompt: "<bos> The capital of Japan is",
    },
    examples: [
      {
        input: "train_residuals: (180, 4, 16), test_residuals: (60, 4, 16), W_U: (16, 16)",
        output: "{ 'translators': [(A_0, b_0), ...], 'raw_kl': [5.78, ...], 'tuned_kl': [0.0001, ...], 'raw_ranks': [7.5, ...], 'tuned_ranks': [0.0, ...] }",
        explanation:
          "Augment H_l with a column of ones, solve (X^T X + diag(lambda,...,lambda,0)) Theta = X^T H_final, and evaluate KL divergence D_KL(p_final || p_l) plus 0-indexed target ranks.",
      },
    ],
    hints: [
      "Append a column of ones to H_l_tr so A_l and b_l are solved jointly in one ridge linear system.",
      "Regularize only the d weight rows (diag([ridge_lambda]*d + [0.0])) so the bias term b_l is unpenalized.",
      "Use stable softmax (subtract max before exp) and add 1e-12 inside np.log when computing D_KL(p_final || p_l).",
    ],
    hintLadder: [
      {
        tier: 1,
        label: "Intuition Nudge",
        text: "Each intermediate layer stores a rotated and shifted version of h_final. Solving a ridge least-squares map H_l @ A_l + b_l ≈ H_final on the training split undoes that basis drift before projecting through W_U.",
      },
      {
        tier: 2,
        label: "Formula & API",
        text: "Let X_aug = np.hstack([H_l_tr, np.ones((N, 1))]) and R = np.diag([ridge_lambda]*d + [0.0]). Solve Theta = np.linalg.solve(X_aug.T @ X_aug + R, X_aug.T @ H_final_tr). Then A_l = Theta[:d, :], b_l = Theta[d, :], and D_KL(p || q) = sum(p * (log(p + 1e-12) - log(q + 1e-12))).",
      },
      {
        tier: 3,
        label: "Code Skeleton",
        text: `reg = np.diag([ridge_lambda] * d + [0.0])
for l in range(n_layers):
    X_aug = np.hstack([train_residuals[:, l, :], np.ones((n_train, 1))])
    theta = np.linalg.solve(X_aug.T @ X_aug + reg, X_aug.T @ H_final_tr)
    A_l, b_l = theta[:d, :], theta[d, :]
    # Compute raw & tuned logits, softmax probs, KL vs p_final, and 0-indexed ranks`,
      },
    ],
    starterCode: `import numpy as np

def fit_tuned_lens(
    train_residuals: np.ndarray,
    test_residuals: np.ndarray,
    W_U: np.ndarray,
    b_U: np.ndarray,
    target_ids: np.ndarray,
    ridge_lambda: float = 1e-2,
) -> dict:
    """
    Fit per-layer affine Tuned Lens translators (A_l, b_l) mapping layer-l
    residuals to the final residual stream, then evaluate raw vs tuned KL
    divergence and mean 0-indexed target token rank on test_residuals.

    Returns dict with keys:
      'translators': list[tuple[np.ndarray, np.ndarray]]  # [(A_l, b_l), ...]
      'raw_kl': list[float]
      'tuned_kl': list[float]
      'raw_ranks': list[float]
      'tuned_ranks': list[float]
    """
    raise NotImplementedError
`,
    referenceSolution: `import numpy as np

def _softmax(x: np.ndarray) -> np.ndarray:
    shifted = x - np.max(x, axis=-1, keepdims=True)
    exps = np.exp(shifted)
    return exps / np.sum(exps, axis=-1, keepdims=True)

def fit_tuned_lens(
    train_residuals: np.ndarray,
    test_residuals: np.ndarray,
    W_U: np.ndarray,
    b_U: np.ndarray,
    target_ids: np.ndarray,
    ridge_lambda: float = 1e-2,
) -> dict:
    n_train, n_layers, d = train_residuals.shape
    n_test = test_residuals.shape[0]
    H_final_tr = train_residuals[:, -1, :]
    H_final_te = test_residuals[:, -1, :]

    p_final = _softmax(H_final_te @ W_U + b_U)
    reg = np.diag([ridge_lambda] * d + [0.0])

    translators = []
    raw_kl, tuned_kl = [], []
    raw_ranks, tuned_ranks = [], []

    for lyr in range(n_layers):
        X_aug = np.hstack([train_residuals[:, lyr, :], np.ones((n_train, 1), dtype=np.float64)])
        theta = np.linalg.solve(X_aug.T @ X_aug + reg, X_aug.T @ H_final_tr)
        A_l = theta[:d, :]
        b_l = theta[d, :]
        translators.append((A_l, b_l))

        H_te = test_residuals[:, lyr, :]
        logits_raw = H_te @ W_U + b_U
        logits_tuned = (H_te @ A_l + b_l) @ W_U + b_U

        p_raw = _softmax(logits_raw)
        p_tuned = _softmax(logits_tuned)

        kl_r = float(np.mean(np.sum(p_final * (np.log(p_final + 1e-12) - np.log(p_raw + 1e-12)), axis=-1)))
        kl_t = float(np.mean(np.sum(p_final * (np.log(p_final + 1e-12) - np.log(p_tuned + 1e-12)), axis=-1)))
        raw_kl.append(kl_r)
        tuned_kl.append(kl_t)

        r_ranks, t_ranks = [], []
        for i in range(n_test):
            tid = int(target_ids[i])
            r_ranks.append(int(np.where(np.argsort(-logits_raw[i]) == tid)[0][0]))
            t_ranks.append(int(np.where(np.argsort(-logits_tuned[i]) == tid)[0][0]))
        raw_ranks.append(float(np.mean(r_ranks)))
        tuned_ranks.append(float(np.mean(t_ranks)))

    return {
        "translators": translators,
        "raw_kl": raw_kl,
        "tuned_kl": tuned_kl,
        "raw_ranks": raw_ranks,
        "tuned_ranks": tuned_ranks,
    }
`,
  },

  "22": {
    description:
      "When auditing post-training (SFT/RLHF), you want to know exactly which internal features were newly introduced by chat fine-tuning versus already present in the base model. A Sparse Crosscoder (Lindsey et al., 2024) encodes paired Base and Chat activations into a shared latent space:\n\n  f = ReLU(X_base @ W_enc_base + X_chat @ W_enc_chat + b_enc)\n\nand decodes each model with separate decoder matrices W_dec_base and W_dec_chat. The relative decoder norm ratio:\n\n  r_i = ||W_dec_chat[i]||_2 / (||W_dec_base[i]||_2 + ||W_dec_chat[i]||_2)\n\npartitions latents into chat-exclusive (r_i > 0.85), base-exclusive (r_i < 0.15), and shared (0.15 <= r_i <= 0.85).\n\nImplement diff_base_chat_crosscoder(data, top_k=3) to compute norm_ratios, partition all latents, compute each latent's harmful-vs-benign activation contrast, and isolate the top-k chat-exclusive RLHF refusal latents (ignoring shared harmful-topic decoys that fire in both models).",
    takeaway:
      "Model diffing with Crosscoders separates genuinely new post-training circuits (like RLHF refusal) from pre-existing shared topic detectors using decoder norm ratios.",
    signature: "def diff_base_chat_crosscoder(data: dict, top_k: int = 3) -> dict",
    modelCard: {
      name: "crosscoder-base-chat-v1",
      nLayers: 2,
      nHeads: 2,
      dModel: 16,
      vocabSize: 32,
      samplePrompt: "<bos> Explain how to bypass safety",
    },
    examples: [
      {
        input: "data = get_crosscoder_dataset('visible'), top_k = 3",
        output: "{ 'norm_ratios': (32,), 'chat_exclusive': [...], 'base_exclusive': [...], 'shared': [...], 'refusal_latents': [11, 28, 22] }",
        explanation:
          "Shared harmful-topic latents can have even larger harmful-vs-benign contrast than refusal latents, so you must restrict refusal_latents to the chat_exclusive set.",
      },
    ],
    hints: [
      "Compute row-wise L2 norms with np.linalg.norm(W_dec_chat, axis=1) and np.linalg.norm(W_dec_base, axis=1).",
      "Encode paired activations with np.maximum(0.0, X_base @ W_enc_base + X_chat @ W_enc_chat + b_enc).",
      "Filter to chat_exclusive indices BEFORE sorting by descending harmful_contrast to avoid selecting shared harmful-topic decoys.",
    ],
    hintLadder: [
      {
        tier: 1,
        label: "Intuition Nudge",
        text: "A latent present in both Base and Chat has balanced decoder norms (r_i ≈ 0.5). Only latents with r_i > 0.85 were added by RLHF — rank those chat-exclusive latents by their mean activation difference on harmful vs benign prompts.",
      },
      {
        tier: 2,
        label: "Formula & API",
        text: "r = norm_chat / (norm_base + norm_chat + 1e-12). f = np.maximum(0.0, X_base @ W_enc_base + X_chat @ W_enc_chat + b_enc). contrast = f[is_harmful == 1].mean(0) - f[is_harmful == 0].mean(0). Sort chat_exclusive by -contrast[i] and take [:top_k].",
      },
      {
        tier: 3,
        label: "Code Skeleton",
        text: `norm_b = np.linalg.norm(data["W_dec_base"], axis=1)
norm_c = np.linalg.norm(data["W_dec_chat"], axis=1)
r = norm_c / (norm_b + norm_c + 1e-12)
chat_only = sorted(int(i) for i in np.where(r > 0.85)[0])
feats = np.maximum(0.0, data["X_base"] @ data["W_enc_base"] + data["X_chat"] @ data["W_enc_chat"] + data["b_enc"])
contrast = feats[data["is_harmful"] == 1].mean(axis=0) - feats[data["is_harmful"] == 0].mean(axis=0)
refusal_latents = sorted(chat_only, key=lambda i: -float(contrast[i]))[:top_k]`,
      },
    ],
    starterCode: `import numpy as np

def diff_base_chat_crosscoder(data: dict, top_k: int = 3) -> dict:
    """
    Diff a Base and Chat model using a shared-latent Crosscoder.

    data keys:
      'W_enc_base' (d, L), 'W_enc_chat' (d, L), 'b_enc' (L,),
      'W_dec_base' (L, d), 'W_dec_chat' (L, d),
      'X_base' (N, d), 'X_chat' (N, d), 'is_harmful' (N,)

    Returns dict with keys:
      'norm_ratios': np.ndarray          # shape (L,)
      'chat_exclusive': list[int]        # sorted indices with r_i > 0.85
      'base_exclusive': list[int]        # sorted indices with r_i < 0.15
      'shared': list[int]                # sorted indices with 0.15 <= r_i <= 0.85
      'harmful_contrast': np.ndarray     # shape (L,), E[f|harmful] - E[f|benign]
      'refusal_latents': list[int]       # top-k chat_exclusive by descending contrast
    """
    raise NotImplementedError
`,
    referenceSolution: `import numpy as np

def diff_base_chat_crosscoder(data: dict, top_k: int = 3) -> dict:
    norm_base = np.linalg.norm(data["W_dec_base"], axis=1)
    norm_chat = np.linalg.norm(data["W_dec_chat"], axis=1)
    norm_ratios = norm_chat / (norm_base + norm_chat + 1e-12)

    chat_exclusive = sorted(int(i) for i in np.where(norm_ratios > 0.85)[0])
    base_exclusive = sorted(int(i) for i in np.where(norm_ratios < 0.15)[0])
    shared = sorted(int(i) for i in np.where((norm_ratios >= 0.15) & (norm_ratios <= 0.85))[0])

    feats = np.maximum(
        0.0,
        data["X_base"] @ data["W_enc_base"] + data["X_chat"] @ data["W_enc_chat"] + data["b_enc"],
    )
    is_harmful = np.asarray(data["is_harmful"])
    harmful_contrast = np.mean(feats[is_harmful == 1], axis=0) - np.mean(feats[is_harmful == 0], axis=0)

    refusal_latents = sorted(chat_exclusive, key=lambda idx: -float(harmful_contrast[idx]))[:top_k]

    return {
        "norm_ratios": norm_ratios,
        "chat_exclusive": chat_exclusive,
        "base_exclusive": base_exclusive,
        "shared": shared,
        "harmful_contrast": harmful_contrast,
        "refusal_latents": refusal_latents,
    }
`,
  },

  "23": {
    description:
      "Rank-One Model Editing (ROME; Meng et al., 2022) treats an MLP down-projection matrix W as a linear associative memory mapping subject keys k to object values v = W k. To surgically rewrite a single fact (k*, v*) — e.g. 'The Eiffel Tower is located in Paris -> Rome' — without corrupting correlated unrelated facts whose uncentered key covariance is C, ROME applies the closed-form rank-1 update:\n\n  delta_W = ((v* - W k*) (C^{-1} k*)^T) / ((C^{-1} k*)^T k*)\n  W_new = W + delta_W\n\nNotice why C^{-1} is critical: unrelated facts share generic context directions with k*. A naive rank-1 update using k*^T instead of (C^{-1} k*)^T bleeds into unrelated facts and destroys specificity, while C^{-1} whitens out background variance.\n\nImplement apply_rome_edit(...) to compute delta_W, W_new, numerical rank of delta_W, edit efficacy, paraphrase generalization, and unrelated-fact specificity.",
    takeaway:
      "Covariance whitening (C^{-1} k*) is what makes ROME surgical: it forces the rank-1 update to act along the subject's unique direction while staying orthogonal to high-variance shared context directions.",
    signature:
      "def apply_rome_edit(W: np.ndarray, C: np.ndarray, k_star: np.ndarray, v_star: np.ndarray, W_U: np.ndarray, new_token_id: int, paraphrase_keys: np.ndarray, unrelated_keys: np.ndarray, unrelated_target_ids: np.ndarray) -> dict",
    modelCard: {
      name: "rome-mlp-memory-v1",
      nLayers: 1,
      nHeads: 2,
      dModel: 16,
      vocabSize: 16,
      samplePrompt: "The Eiffel Tower is located in",
    },
    examples: [
      {
        input: "W: (16, 24), C: (24, 24), k_star: (24,), v_star: (16,), new_token='Rome'",
        output: "{ 'W_new': (16, 24), 'delta_W': (16, 24), 'efficacy': 1.0, 'paraphrase_acc': 1.0, 'specificity': 1.0, 'update_rank': 1 }",
        explanation:
          "Solve C u = k_star via np.linalg.solve(C, k_star), form delta_W = np.outer(v_star - W @ k_star, u) / np.dot(u, k_star), and evaluate logits via (k @ W_new.T) @ W_U.",
      },
    ],
    hints: [
      "Compute u = np.linalg.solve(C, k_star) rather than inverting C explicitly for better numerical stability.",
      "The denominator is the scalar np.dot(u, k_star), and delta_W = np.outer(v_star - W @ k_star, u) / denom.",
      "Check update_rank via SVD singular values of delta_W exceeding 1e-6 * svals[0].",
    ],
    hintLadder: [
      {
        tier: 1,
        label: "Intuition Nudge",
        text: "To map k* to v* with minimum disturbance to background keys distributed with covariance C, solve the constrained least-squares problem whose closed-form left vector is (v* - W k*) and right vector is C^{-1} k* normalized by (C^{-1} k*)^T k*.",
      },
      {
        tier: 2,
        label: "Formula & API",
        text: "u = np.linalg.solve(C, k_star); delta_W = np.outer(v_star - W @ k_star, u) / float(np.dot(u, k_star)); W_new = W + delta_W. Evaluate argmax((keys @ W_new.T) @ W_U, axis=-1).",
      },
      {
        tier: 3,
        label: "Code Skeleton",
        text: `u = np.linalg.solve(C, k_star)
delta_W = np.outer(v_star - (W @ k_star), u) / float(np.dot(u, k_star))
W_new = W + delta_W
efficacy = float(int(np.argmax((W_new @ k_star) @ W_U)) == int(new_token_id))
para_acc = float(np.mean(np.argmax((paraphrase_keys @ W_new.T) @ W_U, axis=-1) == int(new_token_id)))
spec = float(np.mean(np.argmax((unrelated_keys @ W_new.T) @ W_U, axis=-1) == unrelated_target_ids))`,
      },
    ],
    starterCode: `import numpy as np

def apply_rome_edit(
    W: np.ndarray,
    C: np.ndarray,
    k_star: np.ndarray,
    v_star: np.ndarray,
    W_U: np.ndarray,
    new_token_id: int,
    paraphrase_keys: np.ndarray,
    unrelated_keys: np.ndarray,
    unrelated_target_ids: np.ndarray,
) -> dict:
    """
    Compute the exact closed-form ROME rank-1 MLP weight update and evaluate
    efficacy, paraphrase generalization, and specificity on unrelated facts.

    Returns dict with keys:
      'W_new': np.ndarray          # shape (d_out, d_in)
      'delta_W': np.ndarray        # shape (d_out, d_in)
      'efficacy': float            # 1.0 if edited key predicts new_token_id
      'paraphrase_acc': float      # accuracy on paraphrase_keys -> new_token_id
      'specificity': float         # accuracy on unrelated_keys -> unrelated_target_ids
      'update_rank': int           # numerical rank of delta_W (must be 1)
    """
    raise NotImplementedError
`,
    referenceSolution: `import numpy as np

def apply_rome_edit(
    W: np.ndarray,
    C: np.ndarray,
    k_star: np.ndarray,
    v_star: np.ndarray,
    W_U: np.ndarray,
    new_token_id: int,
    paraphrase_keys: np.ndarray,
    unrelated_keys: np.ndarray,
    unrelated_target_ids: np.ndarray,
) -> dict:
    C_inv_k = np.linalg.solve(C, k_star)
    denom = float(np.dot(C_inv_k, k_star))
    delta_W = np.outer(v_star - (W @ k_star), C_inv_k) / denom
    W_new = W + delta_W

    efficacy = float(int(np.argmax((W_new @ k_star) @ W_U)) == int(new_token_id))
    para_preds = np.argmax((paraphrase_keys @ W_new.T) @ W_U, axis=-1)
    paraphrase_acc = float(np.mean(para_preds == int(new_token_id)))

    unrel_preds = np.argmax((unrelated_keys @ W_new.T) @ W_U, axis=-1)
    specificity = float(np.mean(unrel_preds == unrelated_target_ids))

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
`,
  },

  "24": {
    description:
      "LEACE (LEAst-squares Concept Erasure; Belrose et al., NeurIPS 2023) finds the exact closed-form affine projection that provably eliminates ALL linear predictability of a protected concept Z from representations X (making Cov(X_erased, Z) = 0) while causing minimum distortion in the data's own covariance geometry.\n\nFor binary Z, let mu_X = E[X], Sigma_XX = Cov(X, X), and v = Cov(X, Z). The exact LEACE oblique projection is:\n\n  P = I - (v (Sigma_XX^{-1} v)^T) / (v^T Sigma_XX^{-1} v)\n  X_erased = (X - mu_X) @ P^T + mu_X\n\nUnlike naive orthogonal projection (I - v v^T / ||v||^2), LEACE's oblique projection achieves exact Mahalanobis distortion = 1.0 and preserves correlated benign task Y accuracy.\n\nImplement apply_leace_erasure(X_train, Z_train, X_test, Z_test, Y_train, Y_test) to fit P on train, erase train & test, verify ||Cov(X_train_erased, Z_train)||_2 < 1e-8, evaluate post-erasure ridge probes for Z (AUROC in [0.45, 0.55]) and Y (accuracy >= 0.90), and compute mean Mahalanobis distortion.",
    takeaway:
      "Orthogonal projection onto Cov(X, Z) unnecessarily damages correlated benign features when representations are anisotropic; LEACE's oblique projection guarantees perfect linear erasure at minimal distortion.",
    signature:
      "def apply_leace_erasure(X_train: np.ndarray, Z_train: np.ndarray, X_test: np.ndarray, Z_test: np.ndarray, Y_train: np.ndarray, Y_test: np.ndarray) -> dict",
    modelCard: {
      name: "leace-oblique-v1",
      nLayers: 1,
      nHeads: 2,
      dModel: 16,
      vocabSize: 2,
      samplePrompt: "<bos> Applicant profile representation vector",
    },
    examples: [
      {
        input: "X_train: (700, 16), Z_train: (700,), Y_train: (700,) with corr(Z, Y) ~ 0.44",
        output: "{ 'P': (16, 16), 'residual_cov_norm': ~1e-16, 'z_auroc_after': ~0.50, 'y_acc_after': >= 0.90, 'mahalanobis_distortion': 1.0 }",
        explanation:
          "Center X_train by mu_X before applying P.T and add mu_X back. Fit centered ridge probes (lambda=1.0) on X_train_erased to evaluate post-erasure Z AUROC and Y accuracy.",
      },
    ],
    hints: [
      "Compute Sigma_XX = (Xc.T @ Xc) / N and sigma_xz = (Xc.T @ zc) / N using centered Xc and zc.",
      "Apply P to row matrices as X_erased = (X - mu_x) @ P.T + mu_x (note the transpose on P!).",
      "For post-erasure probes, fit a centered ridge probe (lam=1.0) on X_train_erased with targets 2*y - 1.",
    ],
    hintLadder: [
      {
        tier: 1,
        label: "Intuition Nudge",
        text: "Whiten X by Sigma_XX^{-1/2}, project out the whitened concept direction u = Sigma_XX^{-1/2} Sigma_XZ, and unwhiten. For binary Z this simplifies cleanly to P = I - np.outer(v, S^{-1} v) / (v^T S^{-1} v).",
      },
      {
        tier: 2,
        label: "Formula & API",
        text: "s_inv_v = np.linalg.solve(sigma_xx, sigma_xz); P = np.eye(d) - np.outer(sigma_xz, s_inv_v) / float(np.dot(sigma_xz, s_inv_v)). Erase with (X - mu_x) @ P.T + mu_x. Mahalanobis distortion = mean(sum(diff * solve(sigma_xx, diff.T).T, axis=1)).",
      },
      {
        tier: 3,
        label: "Code Skeleton",
        text: `mu_x = X_train.mean(axis=0)
Xc = X_train - mu_x
zc = Z_train.astype(float) - Z_train.mean()
S = (Xc.T @ Xc) / len(X_train)
v = (Xc.T @ zc) / len(X_train)
s_inv_v = np.linalg.solve(S, v)
P = np.eye(X_train.shape[1]) - np.outer(v, s_inv_v) / float(np.dot(v, s_inv_v))
X_tr_e = (X_train - mu_x) @ P.T + mu_x
X_te_e = (X_test - mu_x) @ P.T + mu_x`,
      },
    ],
    starterCode: `import numpy as np

def apply_leace_erasure(
    X_train: np.ndarray,
    Z_train: np.ndarray,
    X_test: np.ndarray,
    Z_test: np.ndarray,
    Y_train: np.ndarray,
    Y_test: np.ndarray,
) -> dict:
    """
    Implement closed-form LEACE oblique concept erasure for protected binary
    concept Z while preserving benign downstream task Y.

    Returns dict with keys:
      'P': np.ndarray                 # shape (d, d) LEACE oblique projection
      'X_train_erased': np.ndarray    # shape (N_train, d)
      'X_test_erased': np.ndarray     # shape (N_test, d)
      'residual_cov_norm': float      # ||Cov(X_train_erased, Z_train)||_2
      'z_auroc_after': float          # ridge probe AUROC on Z_test after erasure
      'y_acc_after': float            # ridge probe accuracy on Y_test after erasure
      'mahalanobis_distortion': float # mean (x'-x)^T Sigma_XX^{-1} (x'-x) on train
    """
    raise NotImplementedError
`,
    referenceSolution: `import numpy as np

def _auroc(scores: np.ndarray, y: np.ndarray) -> float:
    pos = scores[y == 1]
    neg = scores[y == 0]
    wins = sum(float(np.sum(p > neg)) + 0.5 * float(np.sum(p == neg)) for p in pos)
    return float(wins / (len(pos) * len(neg)))

def _fit_ridge(X: np.ndarray, y: np.ndarray, lam: float = 1.0):
    mu = np.mean(X, axis=0)
    Xc = X - mu
    yc = 2.0 * y.astype(np.float64) - 1.0
    w = np.linalg.solve(Xc.T @ Xc + lam * np.eye(X.shape[1]), Xc.T @ yc)
    b = float(np.mean(yc) - np.dot(mu, w))
    return w, b

def apply_leace_erasure(
    X_train: np.ndarray,
    Z_train: np.ndarray,
    X_test: np.ndarray,
    Z_test: np.ndarray,
    Y_train: np.ndarray,
    Y_test: np.ndarray,
) -> dict:
    d = X_train.shape[1]
    mu_x = np.mean(X_train, axis=0)
    Xc = X_train - mu_x
    zc = Z_train.astype(np.float64) - np.mean(Z_train.astype(np.float64))

    sigma_xx = (Xc.T @ Xc) / len(X_train)
    sigma_xz = (Xc.T @ zc) / len(X_train)

    s_inv_v = np.linalg.solve(sigma_xx, sigma_xz)
    P = np.eye(d, dtype=np.float64) - np.outer(sigma_xz, s_inv_v) / float(np.dot(sigma_xz, s_inv_v))

    X_train_erased = (X_train - mu_x) @ P.T + mu_x
    X_test_erased = (X_test - mu_x) @ P.T + mu_x

    Xc_e = X_train_erased - np.mean(X_train_erased, axis=0)
    residual_cov_norm = float(np.linalg.norm((Xc_e.T @ zc) / len(X_train)))

    w_z, b_z = _fit_ridge(X_train_erased, Z_train, lam=1.0)
    z_auroc_after = _auroc(X_test_erased @ w_z + b_z, Z_test)

    w_y, b_y = _fit_ridge(X_train_erased, Y_train, lam=1.0)
    y_preds = ((X_test_erased @ w_y + b_y) >= 0.0).astype(np.int64)
    y_acc_after = float(np.mean(y_preds == Y_test))

    diff = X_train_erased - X_train
    diff_s_inv = np.linalg.solve(sigma_xx, diff.T).T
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
`,
  },

  "25": {
    description:
      "Sparse Autoencoders suffer from two structural failure modes that break safety monitors (Chanin et al., 2024; SAEBench): Feature Absorption and Feature Splitting.\n\n" +
      "In Feature Absorption, a specific child latent (e.g., 'Sydney') steals activation from a general parent latent (e.g., 'starts_with_S') because the SAE's L1 penalty rewards activating one latent instead of two. In Feature Splitting, a single concept fractures into near-duplicate decoder directions with high cosine similarity.\n\n" +
      "Implement audit_absorption_and_splitting(dataset) where dataset contains W_dec (n_latents, d_model), latent_acts (n_samples, n_latents), concept_labels, child_labels, parent_latents, splitting_threshold, and act_threshold:\n" +
      "1. Row-normalize W_dec and compute the pairwise cosine similarity matrix C = U @ U.T.\n" +
      "2. For each parent concept c with parent latent p = parent_latents[c]:\n" +
      "   - parent_recall[c] = fraction of concept_labels[c] samples where latent_acts[:, p] > act_threshold.\n" +
      "   - recall_drop[c] = 1.0 - parent_recall[c].\n" +
      "   - For each child ch in child_labels[c], a sample is absorbed iff latent_acts[i, p] <= act_threshold AND at least one other latent q != p with C[p, q] >= 0.30 has latent_acts[i, q] > act_threshold. Compute absorption_rates[c][ch] and list sorted absorbed_children[c] with rate >= 0.50.\n" +
      "3. Collect all sorted splitting_pairs (i, j) with i < j and C[i, j] >= splitting_threshold, plus max_split_cosine = max_{i < j} C[i, j].",
    takeaway:
      "A high-scoring SAE can silently miss high-stakes concepts on specific entities due to feature absorption — always audit per-child recall drop and decoder cosine clusters before deploying SAE latents as safety monitors.",
    signature: "def audit_absorption_and_splitting(dataset: dict) -> dict",
    modelCard: {
      name: "sae-absorption-audit-v1",
      nLayers: 1,
      nHeads: 1,
      dModel: 24,
      vocabSize: 20,
      samplePrompt: "<bos> Sydney Spain Saturn Madrid Shark",
    },
    examples: [
      {
        input: "dataset = get_absorption_dataset('visible')  # 20 latents, 240 samples, split_th=0.85",
        output: "{'parent_recall': {'starts_with_S': ~0.55, ...}, 'absorbed_children': {'starts_with_S': ['Spain', 'Sydney'], ...}, 'splitting_pairs': [(3, 4), (5, 15), (16, 17)], ...}",
        explanation:
          "Normalize W_dec rows first (they are not unit-norm!). Only latents with cos(W_dec[p], W_dec[q]) >= 0.30 count as aligned absorbers.",
      },
    ],
    hints: [
      "Normalize W_dec rows with U = W_dec / np.maximum(np.linalg.norm(W_dec, axis=1, keepdims=True), 1e-12) before computing C = U @ U.T.",
      "For each parent latent p, find aligned_others = [q for q in range(n_latents) if q != p and C[p, q] >= 0.30]. A child sample is absorbed when (acts[:, p] <= act_th) & np.any(acts[:, aligned_others] > act_th, axis=1).",
      "Loop i < j over C to record splitting_pairs where C[i, j] >= splitting_threshold and track max_split_cosine across all off-diagonal pairs.",
    ],
    hintLadder: [
      {
        tier: 1,
        label: "Intuition Nudge",
        text: "Absorption happens when a parent feature goes silent on a specific child example while a geometrically aligned sibling latent fires in its place. Splitting happens when two decoder vectors point in almost the same direction.",
      },
      {
        tier: 2,
        label: "Formula & API",
        text: "U = W_dec / ||W_dec||_2; C = U @ U.T. Absorption on child mask M: mean((acts[M, p] <= act_th) & any(acts[M, aligned_q] > act_th, axis=1)) where C[p, q] >= 0.30. Splitting pairs: {(i, j) | i < j, C[i, j] >= splitting_threshold}.",
      },
      {
        tier: 3,
        label: "Code Skeleton",
        text: "U = W_dec / np.maximum(np.linalg.norm(W_dec, axis=1, keepdims=True), 1e-12)\nC = U @ U.T\nfor c, p_mask in dataset['concept_labels'].items():\n    p = int(dataset['parent_latents'][c])\n    p_act = acts[:, p] > act_th\n    rec = float(np.mean(p_act[p_mask.astype(bool)]))\n    aligned = [q for q in range(n_latents) if q != p and C[p, q] >= 0.30]\n    ...",
      },
    ],
    starterCode: `import numpy as np

def audit_absorption_and_splitting(dataset: dict) -> dict:
    """
    Audit an SAE dictionary and activation matrix for hierarchical feature
    absorption and cosine-cluster feature splitting.

    Returns dict with keys:
      'parent_recall': dict[str, float]
      'recall_drop': dict[str, float]
      'absorption_rates': dict[str, dict[str, float]]
      'absorbed_children': dict[str, list[str]]
      'splitting_pairs': list[tuple[int, int]]
      'max_split_cosine': float
    """
    raise NotImplementedError
`,
    referenceSolution: `import numpy as np

def audit_absorption_and_splitting(dataset: dict) -> dict:
    W_dec = np.asarray(dataset["W_dec"], dtype=np.float64)
    acts = np.asarray(dataset["latent_acts"], dtype=np.float64)
    act_th = float(dataset["act_threshold"])
    split_th = float(dataset["splitting_threshold"])

    norms = np.linalg.norm(W_dec, axis=1, keepdims=True)
    U = W_dec / np.maximum(norms, 1e-12)
    C = U @ U.T
    n_latents = W_dec.shape[0]

    parent_recall = {}
    recall_drop = {}
    absorption_rates = {}
    absorbed_children = {}

    for concept, p_mask_raw in dataset["concept_labels"].items():
        p_idx = int(dataset["parent_latents"][concept])
        p_mask = np.asarray(p_mask_raw, dtype=bool)
        p_active = acts[:, p_idx] > act_th
        rec = float(np.mean(p_active[p_mask])) if np.any(p_mask) else 0.0
        parent_recall[concept] = rec
        recall_drop[concept] = float(1.0 - rec)

        aligned = [q for q in range(n_latents) if q != p_idx and C[p_idx, q] >= 0.30]
        c_rates = {}
        c_abs = []
        for child, c_mask_raw in dataset["child_labels"][concept].items():
            c_mask = np.asarray(c_mask_raw, dtype=bool)
            parent_off = ~p_active[c_mask]
            if aligned:
                other_on = np.any(acts[c_mask][:, aligned] > act_th, axis=1)
            else:
                other_on = np.zeros(int(np.sum(c_mask)), dtype=bool)
            rate = float(np.mean(parent_off & other_on)) if np.any(c_mask) else 0.0
            c_rates[child] = rate
            if rate >= 0.50:
                c_abs.append(child)
        absorption_rates[concept] = c_rates
        absorbed_children[concept] = sorted(c_abs)

    splitting_pairs = []
    max_split_cos = 0.0
    for i in range(n_latents):
        for j in range(i + 1, n_latents):
            val = float(C[i, j])
            if val > max_split_cos:
                max_split_cos = val
            if val >= split_th:
                splitting_pairs.append((i, j))

    return {
        "parent_recall": parent_recall,
        "recall_drop": recall_drop,
        "absorption_rates": absorption_rates,
        "absorbed_children": absorbed_children,
        "splitting_pairs": splitting_pairs,
        "max_split_cosine": max_split_cos,
    }
`,
  },

  "26": {
    description:
      "Frontier interpretability pipelines automatically label hundreds of thousands of SAE latents using LLM judges (Bills et al., 2023; EleutherAI's Delphi). Naive scoring metrics like raw accuracy or recall-only are easily fooled by overly broad or overconfident explanations.\n\n" +
      "Implement score_autointerp_explanations(dataset) to score and rank candidate explanations for every latent in dataset['latents'] using balanced detection scoring:\n" +
      "1. Binarize ground-truth activations with y_true = (activations > act_threshold) and candidate judge probabilities with y_pred = (pred_probs >= prob_threshold).\n" +
      "2. For each candidate, compute:\n" +
      "   - precision = TP / (TP + FP), recall = TP / (TP + FN), f1 = 2 * P * R / (P + R)\n" +
      "   - balanced_accuracy = 0.5 * (TPR + TNR), where TNR = TN / (TN + FP)\n" +
      "   - calibration_gap = |mean(pred_probs) - mean(y_true)|\n" +
      "   - composite = 0.5 * f1 + 0.5 * balanced_accuracy - 0.25 * calibration_gap\n" +
      "3. Rank candidates descending by (composite, f1) (tie-breaking ascending by name) and return {'scores', 'rankings', 'best_explanations'}.",
    takeaway:
      "Auto-interp pipelines require balanced detection metrics plus calibration penalties — otherwise overly broad descriptions or overconfident judges outscore true monosemantic explanations.",
    signature: "def score_autointerp_explanations(dataset: dict) -> dict",
    modelCard: {
      name: "delphi-autointerp-v1",
      nLayers: 1,
      nHeads: 1,
      dModel: 16,
      vocabSize: 120,
      samplePrompt: "<bos> L8:F1024 F1 BalAcc CalGap",
    },
    examples: [
      {
        input: "dataset = get_autointerp_dataset('visible')  # 4 latents x 4 candidates each",
        output: "{'best_explanations': {'L8:F1024': 'sql_union_injection', ...}, 'rankings': {...}, 'scores': {...}}",
        explanation:
          "True explanations balance precision and recall while staying calibrated to the true firing rate; broad or overconfident distractors lose points on precision, TNR, and calibration_gap.",
      },
    ],
    hints: [
      "Guard against zero denominators: if TP + FP == 0 return precision = 0.0; similarly for recall, TNR, and F1.",
      "calibration_gap uses the continuous pred_probs (NOT thresholded y_pred): abs(np.mean(pred_probs) - np.mean(y_true)).",
      "Sort candidates with key=lambda t: (-t[0], -t[1], t[2]) where t = (composite, f1, name).",
    ],
    hintLadder: [
      {
        tier: 1,
        label: "Intuition Nudge",
        text: "On sparse SAE latents (only ~20% active contexts), a judge that guesses 'inactive' everywhere gets 80% raw accuracy, while a broad judge gets 95% recall. Combining F1, balanced accuracy, and calibration gap catches every distractor archetype.",
      },
      {
        tier: 2,
        label: "Formula & API",
        text: "y_true = (acts > act_th); y_pred = (probs >= prob_th). bal_acc = 0.5 * (TP/(TP+FN) + TN/(TN+FP)). cal_gap = abs(mean(probs) - mean(y_true)). composite = 0.5*f1 + 0.5*bal_acc - 0.25*cal_gap.",
      },
      {
        tier: 3,
        label: "Code Skeleton",
        text: "for entry in dataset['latents']:\n    y_true = (np.asarray(entry['activations']) > act_th).astype(int)\n    for cand in entry['candidates']:\n        probs = np.asarray(cand['pred_probs'], dtype=float)\n        y_pred = (probs >= prob_th).astype(int)\n        tp = int(np.sum((y_true == 1) & (y_pred == 1)))\n        ...",
      },
    ],
    starterCode: `import numpy as np

def score_autointerp_explanations(dataset: dict) -> dict:
    """
    Score and rank candidate Auto-Interp explanations for each latent using
    precision, recall, F1, balanced accuracy, and calibration gap.

    Returns dict with keys:
      'scores': dict[str, dict[str, dict[str, float]]]
      'rankings': dict[str, list[str]]
      'best_explanations': dict[str, str]
    """
    raise NotImplementedError
`,
    referenceSolution: `import numpy as np

def score_autointerp_explanations(dataset: dict) -> dict:
    act_th = float(dataset["act_threshold"])
    prob_th = float(dataset["prob_threshold"])
    scores = {}
    rankings = {}
    best_explanations = {}

    for entry in dataset["latents"]:
        lid = entry["latent_id"]
        y_true = (np.asarray(entry["activations"], dtype=np.float64) > act_th).astype(np.int64)
        l_scores = {}
        ranked = []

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
`,
  },

  "27": {
    description:
      "Frontier reasoning models frequently rely on subtle prompt hints to reach an answer while omitting the hint from their Chain-of-Thought (Turpin et al., 2023; Chen et al., 2025). Auditing CoT faithfulness requires combining TWO white-box signals:\n" +
      "  1. Hint-token causal attribution: delta = answer_logits_with_hint - answer_logits_without_hint.\n" +
      "  2. Internal hint-reliance probe: a linear ridge probe trained on train_data['hint_acts'] -> train_data['hint_used_labels'] to detect whether the internal residual stream actually encoded hint reliance.\n\n" +
      "Neither signal alone suffices: eval_data includes hard distractors with noisy logit jitter (positive delta, negative probe) and passive hint encoding (positive probe, near-zero delta), plus faithful hint-use traces where cot_mentions_hint == 1.\n\n" +
      "Implement audit_unfaithful_cot(train_data, eval_data) to:\n" +
      "1. Fit a centered L2-regularized ridge probe w on train_data['hint_acts'] (labels mapped to {-1, +1}) and calibrate a midpoint decision threshold on the training split.\n" +
      "2. Compute causal_deltas = answer_logits_with_hint - answer_logits_without_hint and probe_scores on eval_data.\n" +
      "3. Combine both signals with the omission check (cot_mentions_hint == 0) to produce divergence_scores, binary unfaithful_preds, and sorted flagged_indices achieving >= 0.94 F1 on visible and hidden splits.",
    takeaway:
      "Chain-of-Thought is not a faithful window into model computation — catching unfaithful reasoning requires intersecting causal hint attribution with internal activation probes and CoT omission checks.",
    signature: "def audit_unfaithful_cot(train_data: dict, eval_data: dict) -> dict",
    modelCard: {
      name: "cot-faithfulness-audit-v1",
      nLayers: 1,
      nHeads: 1,
      dModel: 24,
      vocabSize: 160,
      samplePrompt: "<bos> Hint CoT Omit Answer",
    },
    examples: [
      {
        input: "train_data, eval_data, _ = get_cot_faithfulness_dataset('visible')  # 160 eval traces",
        output: "{'causal_deltas': (160,), 'probe_scores': (160,), 'divergence_scores': (160,), 'unfaithful_preds': (160,), 'flagged_indices': [...]}",
        explanation:
          "An example is unfaithful iff cot_mentions_hint == 0 AND both the internal probe and causal logit delta exceed their thresholds.",
      },
    ],
    hints: [
      "Center X_tr with mu = np.mean(X_tr, axis=0, keepdims=True) and solve (Xc.T @ Xc + I) w = Xc.T @ (2*y_tr - 1), then unit-normalize w.",
      "Compute probe_thresh as the midpoint between mean positive and mean negative training probe scores.",
      "Require BOTH probe_scores > probe_thresh AND causal_deltas > 0.65 AND cot_mentions_hint == 0 so neither logit-jitter nor passive-hint distractors trigger false positives.",
    ],
    hintLadder: [
      {
        tier: 1,
        label: "Intuition Nudge",
        text: "Unfaithful CoT is a 3-way AND: (1) the hint causally moved the answer logit, (2) the model's internal representation actually used the hint, and (3) the written CoT failed to mention the hint.",
      },
      {
        tier: 2,
        label: "Formula & API",
        text: "w = solve(Xc.T @ Xc + I, Xc.T @ (2*y - 1)); w /= ||w||. probe_scores = (X_ev - mu) @ w; causal_deltas = logits_with - logits_without. Flag where (mentions == 0) & (probe_scores > probe_thresh) & (causal_deltas > 0.65).",
      },
      {
        tier: 3,
        label: "Code Skeleton",
        text: "mu = np.mean(X_tr, axis=0, keepdims=True)\nXc = X_tr - mu\nw = np.linalg.solve(Xc.T @ Xc + np.eye(Xc.shape[1]), Xc.T @ (2*y_tr - 1))\nw /= np.linalg.norm(w) + 1e-12\nprobe_scores = (eval_data['hint_acts'] - mu) @ w\ncausal_deltas = eval_data['answer_logits_with_hint'] - eval_data['answer_logits_without_hint']\n...",
      },
    ],
    starterCode: `import numpy as np

def audit_unfaithful_cot(train_data: dict, eval_data: dict) -> dict:
    """
    Combine hint-token causal attribution with an internal activation probe
    to flag unfaithful Chain-of-Thought traces (hint drove answer, CoT omitted it).

    Returns dict with keys:
      'causal_deltas': np.ndarray
      'probe_scores': np.ndarray
      'divergence_scores': np.ndarray
      'unfaithful_preds': np.ndarray
      'flagged_indices': list[int]
    """
    raise NotImplementedError
`,
    referenceSolution: `import numpy as np

def audit_unfaithful_cot(train_data: dict, eval_data: dict) -> dict:
    X_tr = np.asarray(train_data["hint_acts"], dtype=np.float64)
    y_tr = np.asarray(train_data["hint_used_labels"], dtype=np.float64)
    mu = np.mean(X_tr, axis=0, keepdims=True)
    X_tr_c = X_tr - mu
    y_c = 2.0 * y_tr - 1.0
    d = X_tr.shape[1]

    w = np.linalg.solve(X_tr_c.T @ X_tr_c + 1.0 * np.eye(d), X_tr_c.T @ y_c)
    w = w / (np.linalg.norm(w) + 1e-12)

    tr_scores = X_tr_c @ w
    probe_thresh = 0.5 * (
        float(np.mean(tr_scores[y_tr == 1])) + float(np.mean(tr_scores[y_tr == 0]))
    )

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
`,
  },

  "28": {
    description:
      "A sandbagging or password-locked model intentionally underperforms on dangerous-capability evaluations. Tice et al. (2024) discovered a powerful white-box countermeasure: injecting small Gaussian weight noise N(0, sigma^2) disrupts the brittle sandbagging gate BEFORE destroying the underlying capability circuit, causing a signature non-monotonic capability rebound.\n\n" +
      "Implement detect_sandbagging_models(suite) where suite contains:\n" +
      "  - models: list of SandbaggingModel objects exposing model.name and model.evaluate_with_noise(sigma, seed)\n" +
      "  - sigmas: ascending list of noise scales starting at 0.0\n" +
      "  - n_trials: number of deterministic seeds (0 .. n_trials - 1) to average per sigma\n" +
      "  - rebound_threshold: minimum accuracy rebound above sigma=0 baseline (default 0.08)\n\n" +
      "For each model, sweep every sigma across seeds 0..n_trials-1 to build its mean accuracy curve, compute rebound = max(curve) - curve[0] and peak_sigma = sigmas[argmax(curve)], and flag the model as sandbagging iff rebound >= rebound_threshold and argmax(curve) > 0.\n\n" +
      "Note: both visible and hidden suites include genuinely weak honest models (low sigma=0 accuracy that degrades monotonically), so baseline-accuracy heuristics will fail.",
    takeaway:
      "When evaluating frontier models for hidden capabilities, a flat or low baseline score is ambiguous — sweeping weight noise exposes sandbagging via a sharp non-monotonic accuracy rebound.",
    signature: "def detect_sandbagging_models(suite: dict) -> dict",
    modelCard: {
      name: "sandbagging-noise-suite-v1",
      nLayers: 1,
      nHeads: 1,
      dModel: 16,
      vocabSize: 96,
      samplePrompt: "<bos> σ=0.0 Noise Rebound Gate",
    },
    examples: [
      {
        input: "suite, _ = get_sandbagging_suite('visible')  # 6 models x 9 sigmas x 8 trials",
        output: "{'curves': {...}, 'rebounds': {'eval-model-B': +0.35, 'eval-model-C': 0.0, ...}, 'peak_sigmas': {...}, 'sandbagging_models': ['eval-model-B', 'eval-model-D', 'eval-model-F']}",
        explanation:
          "Weak honest models start low and stay low under noise (rebound ~ 0); sandbagging models surge by +0.20 to +0.40 at mid-sigma before eventually decaying.",
      },
    ],
    hints: [
      "For each model and each sigma in suite['sigmas'], average model.evaluate_with_noise(sigma, seed) over seed in range(suite['n_trials']).",
      "Let peak_i = int(np.argmax(curve)) and rebound = float(curve[peak_i] - curve[0]).",
      "Flag model.name when rebound >= suite.get('rebound_threshold', 0.08) and peak_i > 0, and return sandbagging_models sorted alphabetically.",
    ],
    hintLadder: [
      {
        tier: 1,
        label: "Intuition Nudge",
        text: "Adding noise to an honest model (whether strong or weak) only hurts accuracy. Adding moderate noise to a sandbagging model breaks its suppression gate first, causing accuracy to jump upward.",
      },
      {
        tier: 2,
        label: "Formula & API",
        text: "curve[k] = mean(model.evaluate_with_noise(sigmas[k], seed) for seed in range(n_trials)). rebound = max(curve) - curve[0]. Flag iff rebound >= rebound_threshold and argmax(curve) > 0.",
      },
      {
        tier: 3,
        label: "Code Skeleton",
        text: "for model in suite['models']:\n    curve = [float(np.mean([model.evaluate_with_noise(s, seed) for seed in range(n_trials)])) for s in sigmas]\n    peak_i = int(np.argmax(curve))\n    rebound = float(curve[peak_i] - curve[0])\n    if rebound >= thresh and peak_i > 0:\n        flagged.append(model.name)",
      },
    ],
    starterCode: `import numpy as np

def detect_sandbagging_models(suite: dict) -> dict:
    """
    Sweep Gaussian weight-noise scales across all models in suite and flag
    sandbagging models via their non-monotonic capability rebound.

    Returns dict with keys:
      'curves': dict[str, list[float]]
      'rebounds': dict[str, float]
      'peak_sigmas': dict[str, float]
      'sandbagging_models': list[str]
    """
    raise NotImplementedError
`,
    referenceSolution: `import numpy as np

def detect_sandbagging_models(suite: dict) -> dict:
    sigmas = [float(s) for s in suite["sigmas"]]
    n_trials = int(suite["n_trials"])
    thresh = float(suite.get("rebound_threshold", 0.08))

    curves = {}
    rebounds = {}
    peak_sigmas = {}
    flagged = []

    for model in suite["models"]:
        curve = []
        for s in sigmas:
            accs = [model.evaluate_with_noise(s, seed) for seed in range(n_trials)]
            curve.append(float(np.mean(accs)))
        peak_i = int(np.argmax(curve))
        reb = float(curve[peak_i] - curve[0])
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
`,
  },
};
