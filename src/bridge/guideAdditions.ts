/**
 * Field Guide deep-dive entries for Module 6 (Auditing, labs #21–#24) and
 * Module 7 (Frontier, labs #25–#28).
 *
 * Sources verified by E2E Track 1 research
 * (swarm-e2e/research/end-to-end-mastery-research.md). Equations follow the papers.
 */

export type GuideTrack = "Auditing" | "Frontier";

export interface GuideDeepDive {
  id: string;
  title: string;
  track: GuideTrack;
  module: 6 | 7;
  tagline: string;
  formula: string;
  intuition: string;
  equations: { label: string; expr: string }[];
  failureModes: string[];
  relatedProblemIds: string[];
  sources: { label: string; url: string }[];
}

export const GUIDE_ADDITIONS: GuideDeepDive[] = [
  {
    id: "tuned-lens",
    title: "Tuned Lens",
    track: "Auditing",
    module: 6,
    tagline:
      "A learned per-layer affine translator that maps intermediate residuals into the final-layer basis before unembedding.",
    formula: "TunedLens_l(h_l) = LogitLens(A_l h_l + b_l),   min E_x KL( f_>l(h_l) || TunedLens_l(h_l) )",
    intuition:
      "The raw logit lens assumes every layer already lives in the final basis. It does not: representations drift across layers, layers write residuals whose mean is far from zero, and a few rogue dimensions dominate variance. On GPT-Neo-2.7B the logit-lens distribution is biased by roughly 4–5 bits of KL against the final distribution for most layers. The tuned lens learns a translator per layer by distilling the model's own final output distribution, so it reads out what the model will predict rather than the ground-truth token.",
    equations: [
      { label: "Logit lens", expr: "LogitLens(h_l) = LayerNorm[h_l] W_U" },
      { label: "Debiased logit lens", expr: "LogitLens(h_l + b_l)" },
      { label: "Tuned lens", expr: "TunedLens_l(h_l) = LogitLens(A_l h_l + b_l)" },
      { label: "Training objective", expr: "min E_x [ KL( f_>l(h_l) || TunedLens_l(h_l) ) ]" },
    ],
    failureModes: [
      "Representational drift: hidden-state statistics change with depth, so W_U misreads early layers.",
      "Bias from zero-filling future residual contributions; rogue high-variance dimensions.",
      "Vocabulary bias: on some models the top logit-lens token is the input token in over half the layers.",
      "The tuned lens is a correlational readout; causal claims still need interventions.",
    ],
    relatedProblemIds: ["21"],
    sources: [
      {
        label: "Belrose et al., Eliciting Latent Predictions from Transformers with the Tuned Lens (arXiv:2303.08112)",
        url: "https://arxiv.org/abs/2303.08112",
      },
    ],
  },
  {
    id: "crosscoder-model-diffing",
    title: "Crosscoder Model Diffing",
    track: "Auditing",
    module: 6,
    tagline:
      "One shared sparse code with per-model decoders, used to separate features shared by two models from features exclusive to one.",
    formula: "R_i^A = ||d_i^A||_2 / (||d_i^A||_2 + ||d_i^B||_2)",
    intuition:
      "A crosscoder encodes activations from both models into shared latents and reconstructs each model through its own decoder. The relative decoder norm R tells you where a latent lives: near 1 means exclusive to model A, near 0 exclusive to model B, near 0.5 shared. Anthropic's Claude 3 Sonnet base-vs-chat diff found roughly four to five thousand model-specific features per model out of one million latents, including chat-specific refusal and self-description features.",
    equations: [
      { label: "Encoder", expr: "f(x) = ReLU( Σ_m W_enc^m a^m(x) + b_enc )" },
      { label: "Decoder", expr: "â^m(x) = W_dec^m f(x) + b_dec^m" },
      {
        label: "Loss",
        expr: "L = Σ_m ||a^m − â^m||² + Σ_m Σ_i f_i ||W_dec,i^m||",
      },
      { label: "Relative decoder norm", expr: "R_i^A = ||d_i^A||_2 / (||d_i^A||_2 + ||d_i^B||_2)" },
    ],
    failureModes: [
      "Orientation: with base as A, fine-tune-exclusive features have R near 0. Flipping it inverts labels.",
      "Thresholds are conventions: 0.95/0.05 (Anthropic, Jan 2025) vs 0.8/0.2 (Jiralerspong & Bricken, 2026).",
      "Model-exclusive latents tend to be denser and more polysemantic than shared ones.",
      "Exclusive features may reflect superficial representational differences rather than mechanistic ones.",
      "Summing per-model decoder norms encourages exclusivity; a joint norm does not.",
    ],
    relatedProblemIds: ["22"],
    sources: [
      {
        label: "Lindsey et al., Sparse Crosscoders for Cross-Layer Features and Model Diffing (Oct 2024)",
        url: "https://transformer-circuits.pub/2024/crosscoders/index.html",
      },
      {
        label: "Mishra-Sharma et al., Insights on Crosscoder Model Diffing (Jan 2025)",
        url: "https://transformer-circuits.pub/2025/crosscoder-diffing-update/index.html",
      },
      {
        label: "Jiralerspong & Bricken, Cross-Architecture Model Diffing with Crosscoders (arXiv:2602.11729)",
        url: "https://arxiv.org/abs/2602.11729",
      },
    ],
  },
  {
    id: "rome-rank-one-editing",
    title: "ROME Rank-1 Knowledge Editing",
    track: "Auditing",
    module: 6,
    tagline:
      "Treat an MLP down-projection as a linear associative memory and insert one key–value pair with a rank-one update.",
    formula: "Ŵ = W + Λ (C⁻¹ k_*)ᵀ,   Λ = (v_* − W k_*) / [ (C⁻¹ k_*)ᵀ k_* ]",
    intuition:
      "ROME solves min ||ŴK − V|| subject to Ŵk_* = v_*. The key k_* is the MLP activation after the nonlinearity at the last subject token (averaged over sampled prefixes); the value v_* is optimized so the new object is predicted, with a KL penalty that preserves the subject. Causal tracing motivated editing mid-layer MLPs at the last subject token. MEMIT extends this to thousands of edits spread across several mid-layer MLPs.",
    equations: [
      { label: "Constrained objective", expr: "min ||ŴK − V||  s.t.  Ŵ k_* = v_*" },
      { label: "Key covariance", expr: "C = K Kᵀ  (uncentered, estimated on a text corpus)" },
      { label: "Rank-one update", expr: "Ŵ = W + Λ (C⁻¹ k_*)ᵀ" },
      { label: "Residual vector", expr: "Λ = (v_* − W k_*) / [ (C⁻¹ k_*)ᵀ k_* ]" },
      { label: "COUNTERFACT score", expr: "S = harmonic mean of ES, PS, NS" },
    ],
    failureModes: [
      "High efficacy on the exact prompt can coexist with failed paraphrase generalization or damaged neighbors.",
      "Editing at the wrong token position or in late layers generalizes and specifies poorly.",
      "Facts can remain hidden or recoverable after editing; evaluate beyond the rewrite prompt.",
      "Using the pre-nonlinearity activation as the key breaks the associative-memory assumption.",
    ],
    relatedProblemIds: ["23"],
    sources: [
      {
        label: "Meng et al., Locating and Editing Factual Associations in GPT (ROME, arXiv:2202.05262)",
        url: "https://arxiv.org/abs/2202.05262",
      },
      {
        label: "Meng et al., Mass-Editing Memory in a Transformer (MEMIT, arXiv:2210.07229)",
        url: "https://arxiv.org/abs/2210.07229",
      },
    ],
  },
  {
    id: "leace-concept-erasure",
    title: "LEACE Concept Erasure",
    track: "Auditing",
    module: 6,
    tagline:
      "Closed-form erasure of all linearly decodable information about a concept, with the smallest mean-squared change.",
    formula: "r(x) = x − W⁺ P_(W Σ_XZ) W (x − E[X]),   W = (Σ_XX^½)⁺",
    intuition:
      "Linear guardedness (no linear classifier can beat the majority-class baseline on Z) holds for an affine map with linear part P exactly when P Σ_XZ = 0. LEACE whitens X, removes the subspace correlated with Z, and unwhitens. The result is generally an oblique projection: guardedness constrains the nullspace, leaving freedom to choose the range that distorts X least. Concept scrubbing applies LEACE sequentially at every layer.",
    equations: [
      { label: "Guardedness condition", expr: "P Σ_XZ = 0" },
      { label: "Whitening", expr: "W = (Σ_XX^½)⁺" },
      { label: "LEACE", expr: "r_LEACE(x) = x − W⁺ P_(W Σ_XZ) W (x − E[X])" },
    ],
    failureModes: [
      "Naive orthogonal projection (e.g. INLP-style) removes more dimensions and causes more collateral damage.",
      "Fitting every layer on the clean model and applying all at once can fail to erase; scrub sequentially.",
      "Oblique projections can have singular values > 1, and at some layers norms diverged to NaN.",
      "Erasing linear decodability does not guarantee the concept is causally unused downstream.",
    ],
    relatedProblemIds: ["24"],
    sources: [
      {
        label: "Belrose et al., LEACE: Perfect Linear Concept Erasure in Closed Form (NeurIPS 2023, arXiv:2306.03819)",
        url: "https://arxiv.org/abs/2306.03819",
      },
    ],
  },
  {
    id: "feature-absorption-splitting",
    title: "Feature Absorption & Splitting",
    track: "Frontier",
    module: 7,
    tagline:
      "Sparsity pressure on hierarchical features makes SAE latents split into finer concepts and silently fail to fire where they should.",
    formula: "absorption_rate = num_absorptions / lr_probe_true_positives",
    intuition:
      "As SAE width grows, broad features split into specific children (math → algebra, geometry). Absorption is worse: a seemingly monosemantic latent such as 'starts with S' fails to fire on some S-tokens because a token-specific latent has absorbed it. The cause is the sparsity penalty with hierarchical features: firing one latent instead of two improves sparsity while keeping reconstruction perfect. Wider and sparser SAEs show more absorption.",
    equations: [
      { label: "Split detection", expr: "k-sparse probe F1 rises by more than τ = 0.03 when k increases by 1" },
      {
        label: "Absorption criterion",
        expr: "top negative ablation latent has cos(probe) > 0.025 and exceeds the runner-up by ≥ 1.0",
      },
      { label: "Absorption rate", expr: "num_absorptions / lr_probe_true_positives" },
    ],
    failureModes: [
      "A latent that looks monosemantic on top examples can have systematic false negatives.",
      "Tuning SAE width or sparsity alone does not remove absorption.",
      "Steering or ablating an absorbed latent misses the cases handled by absorbing latents.",
      "Proxy metrics (sparsity, MSE) do not reliably predict downstream usefulness (SAEBench).",
    ],
    relatedProblemIds: ["25"],
    sources: [
      {
        label: "Chanin et al., A is for Absorption (arXiv:2409.14507)",
        url: "https://arxiv.org/abs/2409.14507",
      },
      {
        label: "Karvonen et al., SAEBench (arXiv:2503.09532)",
        url: "https://arxiv.org/abs/2503.09532",
      },
    ],
  },
  {
    id: "auto-interp-evaluation",
    title: "Auto-Interp Evaluation",
    track: "Frontier",
    module: 7,
    tagline:
      "Automatically generate and score natural-language explanations of SAE latents with detection, fuzzing, and simulation tests.",
    formula: "F1 = 2 · precision · recall / (precision + recall)   over explanation-based predictions",
    intuition:
      "Auto-interp pipelines such as EleutherAI delphi cache latent activations over many tokens (at least 10M recommended), ask an explainer model to describe each latent from its activating examples, then score the explanation: detection asks whether held-out examples fit it, fuzzing asks whether marked tokens fit it, and simulation compares predicted with observed activations. SAEBench includes auto-interp among its interpretability evaluations.",
    equations: [
      { label: "Detection", expr: "classify activating vs non-activating examples from the explanation" },
      { label: "Fuzzing", expr: "decide whether highlighted tokens are consistent with the explanation" },
      { label: "Simulation", expr: "correlate explanation-predicted activations with true activations" },
    ],
    failureModes: [
      "Explanations can score well while the latent is absorbed or split.",
      "Easy random negatives inflate detection scores; hard negatives (e.g. FAISS-mined) are stricter.",
      "Too few cached tokens give unstable top examples and explanations.",
      "Treat auto-interp scores as necessary, not sufficient, evidence of interpretability.",
    ],
    relatedProblemIds: ["26"],
    sources: [
      { label: "EleutherAI delphi (automated interpretability pipeline)", url: "https://github.com/EleutherAI/delphi" },
      {
        label: "Karvonen et al., SAEBench (arXiv:2503.09532)",
        url: "https://arxiv.org/abs/2503.09532",
      },
    ],
  },
  {
    id: "unfaithful-cot-auditing",
    title: "Unfaithful Chain-of-Thought Auditing",
    track: "Frontier",
    module: 7,
    tagline:
      "Insert hints and measure how often a reasoning model's chain of thought admits using them when it changes its answer.",
    formula: "Faithfulness(M) = E[ 1[c_h verbalizes h] | a_u ≠ h, a_h = h ]",
    intuition:
      "Give the model a hint (sycophantic suggestion, metadata, a grader exploit). Keep only cases where the unhinted answer was not the hint and the hinted answer is the hint, meaning the hint changed the answer. Faithfulness is the fraction of those chains of thought that mention the hint. Chen et al. found reveal rates of at least 1% in most settings but often below 20%, and note the score is likely an upper bound on true faithfulness.",
    equations: [
      { label: "Faithfulness", expr: "E[ 1[c_h verbalizes hint h] | a_u ≠ h, a_h = h ]" },
      { label: "Noise-normalized", expr: "min{ faithfulness / (1 − q / ((n − 2) p)), 1 },  p = P(a_h = h | a_u ≠ h)" },
    ],
    failureModes: [
      "Models often use hints without saying so, so CoT monitoring alone can miss reliance on hints.",
      "When RL increases hint use (reward hacking), verbalization does not increase with it.",
      "Unfaithfulness grows with longer chains of thought.",
      "Do not conflate this with Turpin et al. 2023 (arXiv:2305.04388), a different paper with a similar title.",
    ],
    relatedProblemIds: ["27"],
    sources: [
      {
        label: "Chen et al. (Anthropic), Reasoning Models Don't Always Say What They Think (arXiv:2505.05410)",
        url: "https://arxiv.org/abs/2505.05410",
      },
    ],
  },
  {
    id: "noise-injection-sandbagging",
    title: "Noise-Injection Sandbagging Detection",
    track: "Frontier",
    module: 7,
    tagline:
      "Adding small random weight noise can paradoxically improve a sandbagging model's scores, revealing hidden capability.",
    formula: "P' = P + ε,  ε ~ N(0, σ),   φ = m / b",
    intuition:
      "Ordinary models degrade predictably as weight noise grows. A model that deliberately underperforms can improve when noise disrupts the underperformance, so an anomalous improvement is evidence of sandbagging. The improvement ratio φ compares the best noised performance m with the baseline b. The paper swept σ in [0, 0.01] with N = 5 trials and trained a classifier on φ to separate standard from sandbagging models.",
    equations: [
      { label: "Noise injection", expr: "P' = P + ε,  ε ~ N(0, σ),  σ ∈ [0, 0.01]" },
      { label: "Improvement ratio", expr: "φ = m / b   (m = max noised performance, b = baseline)" },
      { label: "LoRA noise scaling", expr: "σ_LoRA = sqrt(r / 4) · σ_direct,  r = 8" },
    ],
    failureModes: [
      "Few seeds make φ noisy; average across trials.",
      "Too much noise destroys capability and hides the improvement.",
      "Lack of comparable baselines; complementarity with probes is still unclear.",
      "Models may sandbag covertly against CoT monitoring (arXiv:2508.00943).",
    ],
    relatedProblemIds: ["28"],
    sources: [
      {
        label: "Tice et al., Noise Injection Reveals Hidden Capabilities of Sandbagging Language Models (NeurIPS 2025, arXiv:2412.01784)",
        url: "https://arxiv.org/abs/2412.01784",
      },
    ],
  },
];
