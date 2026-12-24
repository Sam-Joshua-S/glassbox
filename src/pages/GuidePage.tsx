import React, { useMemo, useState } from "react";
import { ArrowRight, BookOpen, Search } from "lucide-react";
import type { Track } from "../data/problems";
import { AppLink } from "../components/AppLink";
import { ProductionBridgeSection } from "../bridge/ProductionBridgeSection";
import { GUIDE_ADDITIONS } from "../bridge/guideAdditions";

interface ConceptCard {
  id: string;
  title: string;
  track: Track;
  tagline: string;
  formula: string;
  intuition: string;
  relatedProblemIds: string[];
  sourceUrl?: string;
  sourceLabel?: string;
}

const CONCEPTS: ConceptCard[] = [
  {
    id: "residual-stream",
    title: "Residual Stream",
    track: "Foundations",
    tagline: "The shared linear highway connecting embeddings, attention heads, and unembedding.",
    formula: "x_L = x_0 + sum_{l=0..L-1} sum_{h} Attn_{l,h}(x_l) + MLP_l(x_l)",
    intuition:
      "Rather than overwriting representations at every layer, each Transformer component reads from and adds small vector updates into a single persistent d_model-dimensional stream.",
    relatedProblemIds: ["01", "04"],
  },
  {
    id: "logit-lens",
    title: "Logit Lens",
    track: "Foundations",
    tagline: "Projecting intermediate residual states directly through W_U to watch predictions emerge.",
    formula: "logits_l = x_l @ W_U + b_U,   p_l = softmax(logits_l)",
    intuition:
      "Because all layers share the residual coordinate system, applying the final unembedding matrix after layer l reveals the model's evolving top-k guesses at every depth.",
    relatedProblemIds: ["01", "02"],
  },
  {
    id: "qk-ov-circuits",
    title: "QK & OV Circuits",
    track: "Foundations",
    tagline: "Separating where an attention head looks (QK) from what information it moves (OV).",
    formula: "A = softmax((X W_Q)(X W_K)^T / sqrt(d_h) + M),   Out = A (X W_V W_O)",
    intuition:
      "Every attention head decomposes into two independent bilinear circuits: W_Q W_K^T selects source positions, while W_V W_O decides which features get copied into the destination residual stream.",
    relatedProblemIds: ["03", "04"],
  },
  {
    id: "direct-logit-attribution",
    title: "Direct Logit Attribution (DLA)",
    track: "Foundations",
    tagline: "Exact additive decomposition of logit(answer) - logit(wrong) across every head.",
    formula: "DLA_{l,h} = result_{l,h}[-1] · (W_U[:, ans] - W_U[:, wrong])",
    intuition:
      "Linearity guarantees that summing every head's dot product with the unembedding difference vector (plus embedding and bias) reconstructs the exact final logit difference.",
    relatedProblemIds: ["04", "07"],
  },
  {
    id: "induction-heads",
    title: "Induction Heads",
    track: "Circuits",
    tagline: "The two-layer [A, B, ..., A] -> B copying circuit powering in-context learning.",
    formula: "L0 Prev-Token writes A into pos(B)  =>  L1 Induction matches 2nd A -> copies B",
    intuition:
      "A Layer-0 previous-token head shifts token A's identity into position B's key subspace. A Layer-1 induction head then attends from the repeated A straight to the earlier B.",
    relatedProblemIds: ["03", "05"],
  },
  {
    id: "activation-patching",
    title: "Activation Patching",
    track: "Circuits",
    tagline: "Causal interchange intervention swapping clean activations into a corrupted forward pass.",
    formula: "score(l,h) = (diff_patched - diff_corrupted) / (diff_clean - diff_corrupted)",
    intuition:
      "Attention heatmaps only show correlation. Replacing a single head's activation z with its clean value proves whether that component causally carries the task-critical signal.",
    relatedProblemIds: ["07", "08", "09"],
  },
  {
    id: "sparse-autoencoders",
    title: "Linear Probes & Sparse Autoencoders (SAEs)",
    track: "Features",
    tagline: "Recovering monosemantic linear directions from polysemantic superimposed activations.",
    formula: "h = ReLU(W_enc (x - b_dec) + b_enc),   x_hat = W_dec h + b_dec",
    intuition:
      "Models pack more features than dimensions via superposition. Linear probes test whether a target concept is linearly decodable, while SAEs lift activations into an overcomplete sparse basis.",
    relatedProblemIds: ["10", "11", "12", "13"],
  },
  {
    id: "zero-vs-mean-ablation",
    title: "Zero vs Mean Ablation",
    track: "Circuits",
    tagline: "Separating true input-dependent circuit heads from constant baseline bias.",
    formula: "Δ_zero(h) = L_clean - L_{h←0},   Δ_mean(h) = L_clean - L_{h←E[h]}",
    intuition:
      "Zeroing out a head pushes activations out of distribution and penalizes heads that merely add a constant bias. Replacing the head with its dataset mean preserves the baseline and isolates heads whose output actually varies with the prompt.",
    relatedProblemIds: ["06", "07"],
  },
  {
    id: "refusal-directions",
    title: "Refusal Directions & Steering",
    track: "Safety",
    tagline: "Isolating safety-critical behaviors as single unit vectors via difference-in-means.",
    formula: "r = normalize( mean(x_harmful) - mean(x_benign) )",
    intuition:
      "Contrasting residual activations across harmful and benign prompt distributions cancels topic noise and isolates a linear direction that both detects and causally mediates refusal.",
    relatedProblemIds: ["14", "15", "16"],
  },
  {
    id: "cross-layer-transcoders",
    title: "JumpReLU Cross-Layer Transcoders (CLTs)",
    track: "Tracing",
    tagline: "Replacing dense MLPs with sparse cross-layer dictionaries that approximate computation, not just state.",
    formula: "a_l = z_l · 1[z_l > θ_l],   mlp_hat_t = b_dec,t + Σ_{l≤t} a_l W_dec[l→t],   ε_t = mlp_t − mlp_hat_t",
    intuition:
      "Introduced by Anthropic (Circuit Tracing, Mar 2025) and released openly in DeepMind's Gemma Scope 2 (Dec 2025). JumpReLU removes L1 shrinkage bias while error nodes ε_t act as an honesty mechanism showing unexplained computation. Failure mode: high error-node leakage on OOD prompts.",
    relatedProblemIds: ["17", "18"],
    sourceUrl: "https://transformer-circuits.pub/2025/attribution-graphs/methods.html",
    sourceLabel: "Anthropic Circuit Tracing (Mar 2025)",
  },
  {
    id: "attribution-graphs-euler",
    title: "Local Replacement Models & Attribution Graphs",
    track: "Tracing",
    tagline: "Freezing attention & LayerNorm scales to compute exact direct linear edges satisfying Euler's identity.",
    formula: "A_{i→j} = x_i · (∂x_j / ∂x_i),   Σ_i A_{i→logit} = logit_diff (exact to < 1e-4)",
    intuition:
      "Adding frozen error nodes back into a transcoder replacement model makes the forward pass numerically identical on the prompt while linear in every upstream leaf. Failure mode: frozen attention masks QK routing nonlinearities (addressed in Anthropic's 2025 QK-tracing follow-up).",
    relatedProblemIds: ["18", "19"],
    sourceUrl: "https://www.anthropic.com/research/open-source-circuit-tracing",
    sourceLabel: "Anthropic Open-Source Circuit Tracer (May 2025)",
  },
  {
    id: "influence-pruning-faithfulness",
    title: "Neumann Influence Pruning & Causal Faithfulness",
    track: "Tracing",
    tagline: "Extracting minimal multi-hop circuits via (I − A_norm)^(-1) and verifying them by feature ablation.",
    formula: "I_cum = (I − A_norm)^(-1) e_logit,   Faithfulness = (L_kept − L_base) / (L_clean − L_base)",
    intuition:
      "Direct logit edges miss upstream L0/L1 causes; propagating normalized edge magnitudes through the DAG isolates multi-hop circuits, while SAEBench (Mar 2025) shows unsupervised proxy metrics fail unless validated by causal ablation interventions.",
    relatedProblemIds: ["19"],
    sourceUrl: "https://arxiv.org/abs/2503.09532",
    sourceLabel: "SAEBench (arXiv:2503.09532, Mar 2025)",
  },
  {
    id: "production-deception-probes",
    title: "Production 1%-FPR Deception Probes & Monitors",
    track: "Tracing",
    tagline: "Lightweight multi-layer linear probe ensembles calibrated for deployment safety when CoT monitorability degrades.",
    formula: "s(x) = (1/L) Σ_l (x_l · w_l),   τ = Quantile_{0.99}(s(X_benign)),   Eval: TPR @ 1% FPR & AUROC",
    intuition:
      "Apollo Research (arXiv:2502.03407, Feb 2025) showed contrast-pair probes generalize to insider-trading concealment and sandbagging; Anthropic's Dec 2026 priorities highlight white-box activation monitors as frontier models solve more tasks without verbalizing CoT. Linking probe alerts to CLT features makes alarms auditable.",
    relatedProblemIds: ["20"],
    sourceUrl: "https://transformer-circuits.pub/2026/priorities-update/index.html",
    sourceLabel: "Anthropic Priorities (Dec 2026) & Apollo (2025)",
  },
];

const ALL_CONCEPTS: ConceptCard[] = [
  ...CONCEPTS,
  ...GUIDE_ADDITIONS.map((g) => ({
    id: g.id,
    title: g.title,
    track: g.track as Track,
    tagline: g.tagline,
    formula: g.formula,
    intuition: g.intuition,
    relatedProblemIds: g.relatedProblemIds,
    sourceUrl: g.sources[0]?.url,
    sourceLabel: g.sources[0]?.label,
  })),
];

export function GuidePage({ onNavigate }: { onNavigate: (path: string) => void }) {
  const [query, setQuery] = useState("");
  const [track, setTrack] = useState<Track | "All">("All");

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase();
    return ALL_CONCEPTS.filter((c) => {
      if (track !== "All" && c.track !== track) return false;
      if (!q) return true;
      return (
        c.title.toLowerCase().includes(q) ||
        c.tagline.toLowerCase().includes(q) ||
        c.intuition.toLowerCase().includes(q) ||
        c.formula.toLowerCase().includes(q)
      );
    });
  }, [query, track]);

  return (
    <div className="py-10 space-y-8">
      <div className="space-y-2">
        <div className="inline-flex items-center gap-2 rounded-full border border-sky-500/30 bg-sky-500/10 px-3 py-1 text-xs font-mono text-sky-300">
          <BookOpen className="h-3.5 w-3.5" />
          INTERPRETABILITY FIELD GUIDE
        </div>
        <h1 className="text-3xl font-bold tracking-tight text-slate-50">
          Mechanistic Interpretability Cheat Sheet
        </h1>
        <p className="text-sm text-slate-400 max-w-2xl">
          Core equations, mental models, and direct links into the Glassbox workbench — plus the{" "}
          <a href="#production-bridge" className="text-emerald-300 hover:text-emerald-200 underline underline-offset-2">
            Real-World Production Bridge
          </a>{" "}
          for TransformerLens, nnsight, SAELens, and circuit-tracer.
        </p>
      </div>

      {/* Search & Filter */}
      <div className="flex flex-col sm:flex-row gap-3">
        <div className="relative flex-1">
          <Search className="h-4 w-4 text-slate-500 absolute left-3.5 top-1/2 -translate-y-1/2" />
          <input
            type="text"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="Search concepts, formulas, or circuits (e.g., logit lens, QK, SAE)..."
            className="w-full rounded-xl border border-slate-800 bg-surface-1 pl-10 pr-4 py-2.5 text-sm text-slate-100 placeholder:text-slate-500 focus:outline-none focus:border-emerald-500/50"
          />
        </div>
        <div className="flex flex-wrap gap-1.5">
          {(["All", "Foundations", "Circuits", "Features", "Safety", "Tracing", "Auditing", "Frontier"] as const).map((t) => (
            <button
              key={t}
              type="button"
              onClick={() => setTrack(t)}
              className={`px-3 py-2 rounded-xl text-xs font-mono border transition ${
                track === t
                  ? "border-emerald-500/50 bg-emerald-500/15 text-emerald-300"
                  : "border-slate-800 bg-surface-1 text-slate-400 hover:text-slate-200"
              }`}
            >
              {t}
            </button>
          ))}
        </div>
      </div>

      {/* Concept Cards */}
      <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
        {filtered.map((card) => (
          <article
            key={card.id}
            className="rounded-2xl border border-slate-800 bg-surface-1 p-5 flex flex-col justify-between gap-4 hover:border-slate-700 transition"
          >
            <div className="space-y-3">
              <div className="flex items-center justify-between gap-2">
                <h2 className="text-lg font-bold text-slate-50">{card.title}</h2>
                <span className="rounded-full border border-slate-800 bg-surface-0 px-2.5 py-0.5 text-[11px] font-mono text-slate-400">
                  {card.track}
                </span>
              </div>
              <p className="text-xs sm:text-sm text-emerald-300/90 font-medium">
                {card.tagline}
              </p>
              <div className="rounded-xl border border-slate-800 bg-surface-0 px-3.5 py-2.5 font-mono text-xs text-sky-300 overflow-x-auto">
                {card.formula}
              </div>
              <p className="text-xs sm:text-sm text-slate-300 leading-relaxed">
                {card.intuition}
              </p>
            </div>

            <div className="flex flex-wrap items-center gap-2 pt-3 border-t border-slate-800/80">
              <span className="text-[11px] font-mono text-slate-500">Practice in:</span>
              {card.relatedProblemIds.map((pid) => (
                <AppLink
                  key={pid}
                  href={`/workbench/${pid}`}
                  onNavigate={onNavigate}
                  className="inline-flex items-center gap-1 rounded-lg border border-slate-700 bg-surface-2 hover:border-emerald-500/40 hover:text-emerald-300 px-2.5 py-1 text-xs font-mono text-slate-200 transition"
                >
                  Lab #{pid}
                  <ArrowRight className="h-3 w-3" />
                </AppLink>
              ))}
            </div>
          </article>
        ))}
      </div>

      {/* Honest comparisons */}
      <section className="rounded-2xl border border-slate-800 bg-surface-1 p-5 space-y-3">
        <h2 className="text-base font-bold text-slate-50">How Glassbox Workbench compares</h2>
        <p className="text-xs sm:text-sm text-slate-400 leading-relaxed">
          Glassbox Workbench is an open-source browser coding lab for mechanistic interpretability, separate from other tools named Glassbox.
          It works best alongside longer curricula and real-model feature explorers.
        </p>
        <div className="flex flex-wrap gap-2">
          <AppLink
            href="/compare/arena"
            onNavigate={onNavigate}
            className="inline-flex items-center gap-1 rounded-lg border border-slate-700 bg-surface-2 hover:border-emerald-500/40 hover:text-emerald-300 px-3 py-1.5 text-xs text-slate-200 transition"
          >
            Glassbox Workbench vs. ARENA 3.0
            <ArrowRight className="h-3 w-3" />
          </AppLink>
          <AppLink
            href="/compare/neuronpedia"
            onNavigate={onNavigate}
            className="inline-flex items-center gap-1 rounded-lg border border-slate-700 bg-surface-2 hover:border-emerald-500/40 hover:text-emerald-300 px-3 py-1.5 text-xs text-slate-200 transition"
          >
            Glassbox Workbench vs. Neuronpedia
            <ArrowRight className="h-3 w-3" />
          </AppLink>
          <AppLink
            href="/verify"
            onNavigate={onNavigate}
            className="inline-flex items-center gap-1 rounded-lg border border-slate-700 bg-surface-2 hover:border-emerald-500/40 hover:text-emerald-300 px-3 py-1.5 text-xs text-slate-200 transition"
          >
            Verify a Proof-of-Solve receipt
            <ArrowRight className="h-3 w-3" />
          </AppLink>
        </div>
      </section>

      {/* Real-World Production Bridge */}
      <ProductionBridgeSection onNavigate={onNavigate} />
    </div>
  );
}
