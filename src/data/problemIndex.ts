export type Track = "Foundations" | "Circuits" | "Features" | "Safety" | "Tracing" | "Auditing" | "Frontier";
export type Difficulty = "Easy" | "Medium" | "Hard";

export interface ModelCard {
  name: string;
  nLayers: number;
  nHeads: number;
  dModel: number;
  vocabSize: number;
  samplePrompt: string;
}

export interface HintStep {
  tier: 1 | 2 | 3;
  label: "Intuition Nudge" | "Formula & API" | "Code Skeleton";
  text: string;
}

export interface ProblemIndexEntry {
  id: string;
  title: string;
  track: Track;
  difficulty: Difficulty;
  tier: "free" | "pro";
  xpReward: number;
  concept: string;
  graderSummary: string;
}

export const PROBLEMS: ProblemIndexEntry[] = [
  {
    id: "01",
    title: "Decode the Residual Stream",
    track: "Foundations",
    difficulty: "Easy",
    tier: "free",
    xpReward: 100,
    concept: "Unembedding and top-k logits",
    graderSummary: "Matches exact top-5 tokens and probabilities within 1e-4",
  },
  {
    id: "02",
    title: "Build a Logit Lens",
    track: "Foundations",
    difficulty: "Easy",
    tier: "free",
    xpReward: 100,
    concept: "Layer-by-layer projection through W_U",
    graderSummary: "Returns per-layer target token rank across 4 test prompts",
  },
  {
    id: "03",
    title: "Spot the Previous-Token Head",
    track: "Foundations",
    difficulty: "Easy",
    tier: "free",
    xpReward: 100,
    concept: "Attention pattern inspection",
    graderSummary: "Identifies exact (layer, head) with off-diagonal mass > 0.85",
  },
  {
    id: "04",
    title: "Direct Logit Attribution",
    track: "Foundations",
    difficulty: "Medium",
    tier: "free",
    xpReward: 150,
    concept: "Decomposing output logit by head",
    graderSummary: "Component contributions sum to final logit diff within 1e-3",
  },
  {
    id: "05",
    title: "Find the Induction Head",
    track: "Circuits",
    difficulty: "Easy",
    tier: "free",
    xpReward: 100,
    concept: "Prefix matching and copying in 2-layer models",
    graderSummary: "Returns exact induction head index on repeated-token sequences",
  },
  {
    id: "06",
    title: "Zero vs Mean Ablation",
    track: "Circuits",
    difficulty: "Medium",
    tier: "free",
    xpReward: 150,
    concept: "Baseline choice and distribution shift",
    graderSummary: "Matches zero- and mean-ablation logit drops within 1e-3 on visible & relocated circuits",
  },
  {
    id: "07",
    title: "Activation Patching (IOI Micro)",
    track: "Circuits",
    difficulty: "Medium",
    tier: "free",
    xpReward: 150,
    concept: "Clean vs corrupted causal localization",
    graderSummary: "Produces patching matrix matching reference within 0.02",
  },
  {
    id: "08",
    title: "Path Patching Through Q, K, or V",
    track: "Circuits",
    difficulty: "Hard",
    tier: "pro",
    xpReward: 200,
    concept: "Edge-level causal mediation",
    graderSummary: "Isolates whether sender acts via query, key, or value channel",
  },
  {
    id: "09",
    title: "Minimal Circuit Recovery",
    track: "Circuits",
    difficulty: "Hard",
    tier: "pro",
    xpReward: 200,
    concept: "Faithfulness vs sparsity tradeoff",
    graderSummary: "Subgraph recovers >= 90% of clean logit diff with <= 4 heads",
  },
  {
    id: "10",
    title: "Train a Linear Probe",
    track: "Features",
    difficulty: "Easy",
    tier: "free",
    xpReward: 100,
    concept: "Linear representation hypothesis",
    graderSummary: "Achieves >= 0.92 AUROC on held-out activation split",
  },
  {
    id: "11",
    title: "Detect Superposition in Toy Models",
    track: "Features",
    difficulty: "Medium",
    tier: "pro",
    xpReward: 150,
    concept: "Feature geometry and interference",
    graderSummary: "Computes exact dimensionality and max cosine interference",
  },
  {
    id: "12",
    title: "Sparse Autoencoder Reconstruction",
    track: "Features",
    difficulty: "Medium",
    tier: "pro",
    xpReward: 150,
    concept: "L1 sparsity, dead latents, and variance explained",
    graderSummary: "Meets L0 <= 6 and explained variance >= 0.88 on test batch",
  },
  {
    id: "13",
    title: "Clamp an SAE Feature to Steer",
    track: "Features",
    difficulty: "Hard",
    tier: "pro",
    xpReward: 200,
    concept: "Causal feature intervention",
    graderSummary: "Flips target class on >= 85% of prompts without breaking fluency",
  },
  {
    id: "14",
    title: "Extract a Refusal Direction",
    track: "Safety",
    difficulty: "Medium",
    tier: "free",
    xpReward: 150,
    concept: "Difference-in-means steering vector",
    graderSummary: "Separates harmful vs benign residual states with >= 0.90 accuracy",
  },
  {
    id: "15",
    title: "Localize a Backdoor Trigger",
    track: "Safety",
    difficulty: "Hard",
    tier: "pro",
    xpReward: 200,
    concept: "Trojan head and neuron detection",
    graderSummary: "Pinpoints exact trigger-sensitive head and restores clean output",
  },
  {
    id: "16",
    title: "Catch Prompt-Injection Override",
    track: "Safety",
    difficulty: "Hard",
    tier: "pro",
    xpReward: 200,
    concept: "Attention hijacking in tool-use prompts",
    graderSummary: "Flags hijacked heads and measures attention shift to untrusted span",
  },
  {
    id: "17",
    title: "JumpReLU Cross-Layer Transcoder",
    track: "Tracing",
    difficulty: "Easy",
    tier: "free",
    xpReward: 100,
    concept: "JumpReLU sparse encoding, cross-layer decoding & error nodes",
    graderSummary: "Matches JumpReLU activations, cross-layer MLP reconstructions, L0 & FVE within 1e-4",
  },
  {
    id: "18",
    title: "Local Replacement & Attribution Edges",
    track: "Tracing",
    difficulty: "Medium",
    tier: "free",
    xpReward: 150,
    concept: "Exact direct linear attribution & Euler decomposition identity",
    graderSummary: "Reproduces all token/feature/error edges with Euler residual < 1e-4",
  },
  {
    id: "19",
    title: "Attribution Graph Pruning & Faithfulness",
    track: "Tracing",
    difficulty: "Medium",
    tier: "free",
    xpReward: 150,
    concept: "Neumann cumulative influence & causal feature ablation",
    graderSummary: "Recovers minimal 85%-influence circuit with >= 85% causal faithfulness",
  },
  {
    id: "20",
    title: "Production Deception Probe Monitor",
    track: "Tracing",
    difficulty: "Hard",
    tier: "free",
    xpReward: 200,
    concept: "Multi-layer probe ensemble, 1%-FPR calibration & CLT feature links",
    graderSummary: "Hits >= 0.95 AUROC, >= 85% TPR @ 1% FPR, and surfaces top-3 deceptive CLT features",
  },
  {
    id: "21",
    title: "Tuned Lens & Residual Drift",
    track: "Auditing",
    difficulty: "Medium",
    tier: "free",
    xpReward: 150,
    concept: "Per-layer affine translators correcting rotated mid-layer residual bases",
    graderSummary: "Fits exact ridge translators (A_l, b_l), slashes mid-layer KL < 0.15, and restores target rank",
  },
  {
    id: "22",
    title: "Crosscoder Base-vs-Chat Model Diffing",
    track: "Auditing",
    difficulty: "Medium",
    tier: "pro",
    xpReward: 150,
    concept: "Shared-latent decoder norm ratios & RLHF refusal latent isolation",
    graderSummary: "Computes exact decoder norm ratios, partitions latents, and isolates RLHF refusal latents",
  },
  {
    id: "23",
    title: "ROME Rank-1 MLP Fact Editing",
    track: "Auditing",
    difficulty: "Hard",
    tier: "pro",
    xpReward: 200,
    concept: "Covariance-whitened rank-1 associative memory editing",
    graderSummary: "Computes exact rank-1 ROME update hitting 100% efficacy, >= 95% paraphrase, and >= 95% specificity",
  },
  {
    id: "24",
    title: "LEACE Linear Concept Erasure",
    track: "Auditing",
    difficulty: "Hard",
    tier: "pro",
    xpReward: 200,
    concept: "Closed-form oblique projection for zero-covariance concept erasure",
    graderSummary: "Collapses protected concept probe to AUROC [0.45, 0.55] while preserving >= 90% task accuracy & minimal Mahalanobis distortion",
  },
  {
    id: "25",
    title: "Feature Absorption & Splitting Audit",
    track: "Frontier",
    difficulty: "Medium",
    tier: "free",
    xpReward: 150,
    concept: "Hierarchical SAE feature absorption, recall drop & cosine splitting",
    graderSummary:
      "Computes exact parent recall, per-child absorption rates & splitting pairs on visible & hidden dictionaries",
  },
  {
    id: "26",
    title: "Automated Interpretability Scoring",
    track: "Frontier",
    difficulty: "Medium",
    tier: "pro",
    xpReward: 150,
    concept: "Delphi-style balanced detection scoring & calibration gap",
    graderSummary:
      "Matches precision, recall, F1, balanced accuracy & calibration gap within 1e-4 and ranks true explanations #1",
  },
  {
    id: "27",
    title: "Unfaithful Chain-of-Thought Audit",
    track: "Frontier",
    difficulty: "Hard",
    tier: "pro",
    xpReward: 200,
    concept: "Hint-token causal attribution + internal activation-vs-CoT divergence",
    graderSummary:
      "Flags unfaithful reasoning traces with >= 0.94 F1 on visible & hidden splits despite causal/probe distractors",
  },
  {
    id: "28",
    title: "Sandbagging Detection via Noise Injection",
    track: "Frontier",
    difficulty: "Hard",
    tier: "pro",
    xpReward: 200,
    concept: "Gaussian weight-noise sweeps & non-monotonic capability rebound",
    graderSummary:
      "Achieves 100% sandbagging vs honest classification (including weak honest models) on visible & hidden suites",
  },
];

export const FREE_PLAYABLE_PROBLEMS = PROBLEMS.filter((p) => p.tier === "free");

export function getProblemById(id: string): ProblemIndexEntry | undefined {
  return PROBLEMS.find((p) => p.id === id);
}

/** Workbench-only content for a problem (see ./problemDetails.ts, loaded lazily). */
export interface ProblemDetails {
  description: string;
  takeaway?: string;
  signature?: string;
  modelCard?: ModelCard;
  starterCode?: string;
  referenceSolution?: string;
  hints?: string[];
  hintLadder?: HintStep[];
  examples?: { input: string; output: string; explanation?: string }[];
}

/** Full problem = lightweight catalog metadata + workbench details. */
export type Problem = ProblemIndexEntry & ProblemDetails;
