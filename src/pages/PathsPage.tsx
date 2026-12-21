import React from "react";
import {
  ArrowRight,
  CheckCircle2,
  Circle,
  Compass,
  Lock,
  Sparkles,
} from "lucide-react";
import { FREE_PLAYABLE_PROBLEMS, PROBLEMS, type Track } from "../data/problems";
import { getNextRecommendedProblem } from "../lib/progress";
import { AppLink } from "../components/AppLink";
import type { PlanCheckoutKey } from "../config/billing";

const STAGES: {
  track: Track;
  stageNum: number;
  subtitle: string;
  accent: string;
  border: string;
}[] = [
  {
    track: "Foundations",
    stageNum: 1,
    subtitle: "Read the residual stream, project intermediate layers through W_U, inspect attention patterns, and attribute logits directly to heads.",
    accent: "text-emerald-300",
    border: "border-emerald-500/30",
  },
  {
    track: "Circuits",
    stageNum: 2,
    subtitle: "Move from correlation to causality: isolate multi-layer induction heads, run activation patching, and prune minimal faithful subgraphs.",
    accent: "text-sky-300",
    border: "border-sky-500/30",
  },
  {
    track: "Features",
    stageNum: 3,
    subtitle: "Decode linear concept directions with probes, quantify superposition interference, and steer monosemantic Sparse Autoencoder latents.",
    accent: "text-violet-300",
    border: "border-violet-500/30",
  },
  {
    track: "Safety",
    stageNum: 4,
    subtitle: "Apply interpretability to alignment and security: extract refusal directions, localize backdoor triggers, and catch prompt-injection hijacks.",
    accent: "text-amber-300",
    border: "border-amber-500/30",
  },
  {
    track: "Tracing",
    stageNum: 5,
    subtitle: "2025–2026 Industrial Stack: encode JumpReLU Cross-Layer Transcoders, verify Euler attribution graphs, prune faithful circuits, and calibrate 1%-FPR production deception monitors.",
    accent: "text-cyan-300",
    border: "border-cyan-500/30",
  },
  {
    track: "Auditing",
    stageNum: 6,
    subtitle: "Model auditing: read drifted residuals with the Tuned Lens, diff base vs fine-tuned models with crosscoders, edit facts with ROME rank-1 updates, and erase concepts with LEACE.",
    accent: "text-rose-300",
    border: "border-rose-500/30",
  },
  {
    track: "Frontier",
    stageNum: 7,
    subtitle: "Frontier evaluation: audit SAE feature absorption and splitting, score latents with auto-interp, catch unfaithful chains of thought, and detect sandbagging with noise injection.",
    accent: "text-fuchsia-300",
    border: "border-fuchsia-500/30",
  },
];

export function PathsPage({
  solvedIds,
  onNavigate,
  onOpenCheckout,
}: {
  solvedIds: string[];
  onNavigate: (path: string) => void;
  onOpenCheckout: (plan: PlanCheckoutKey, problemTitle?: string) => void;
}) {
  const solvedSet = new Set(solvedIds);
  const nextNode = getNextRecommendedProblem(solvedIds);
  const totalSolved = solvedIds.length;
  const totalProblems = PROBLEMS.length;

  return (
    <div className="py-10 space-y-8">
      <div className="flex flex-col lg:flex-row lg:items-end justify-between gap-4">
        <div className="space-y-2">
          <div className="inline-flex items-center gap-2 rounded-full border border-emerald-500/30 bg-emerald-500/10 px-3 py-1 text-xs font-mono text-emerald-300">
            <Compass className="h-3.5 w-3.5" />
            7-STAGE MASTERY SKILL TREE
          </div>
          <h1 className="text-3xl font-bold tracking-tight text-slate-50">
            Interpretability Learning Paths
          </h1>
          <p className="text-sm text-slate-400 max-w-2xl">
            Follow the structured roadmap from raw residual vectors to causal circuit recovery and safety steering. Each node builds directly on the previous stage.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-3">
          <div className="rounded-xl border border-slate-800 bg-surface-1 px-4 py-2.5 text-xs font-mono text-slate-300">
            Overall Mastery:{" "}
            <span className="text-emerald-300 font-bold">
              {totalSolved}/{totalProblems}
            </span>
          </div>
          <AppLink
            href={`/workbench/${nextNode.id}`}
            onNavigate={onNavigate}
            className="inline-flex items-center gap-2 rounded-xl bg-emerald-500 hover:bg-emerald-400 text-slate-950 font-semibold px-4 py-2.5 text-sm transition"
          >
            Continue Next Node (#{nextNode.id})
            <ArrowRight className="h-4 w-4" />
          </AppLink>
        </div>
      </div>

      {/* Connected 7-Stage Skill Tree */}
      <div className="space-y-6">
        {STAGES.map((stage, stageIdx) => {
          const trackProblems = PROBLEMS.filter((p) => p.track === stage.track);
          const trackSolved = trackProblems.filter((p) => solvedSet.has(p.id)).length;
          const pct = trackProblems.length === 0 ? 0 : Math.round((trackSolved / trackProblems.length) * 100);
          const freeCount = trackProblems.filter((p) => p.tier === "free").length;

          return (
            <div key={stage.track} className="relative">
              {stageIdx < STAGES.length - 1 && (
                <div
                  className="hidden sm:block absolute left-7 -bottom-6 w-0.5 h-6 bg-slate-800"
                  aria-hidden="true"
                />
              )}

              <section className={`rounded-2xl border ${stage.border} bg-surface-1 p-5 sm:p-6 space-y-5`}>
                <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4">
                  <div className="flex items-start gap-3.5">
                    <div className="h-10 w-10 rounded-xl border border-slate-700 bg-surface-0 flex items-center justify-center font-mono text-sm font-bold text-slate-200 shrink-0">
                      0{stage.stageNum}
                    </div>
                    <div>
                      <div className="flex flex-wrap items-center gap-2">
                        <h2 className={`text-lg font-bold ${stage.accent}`}>{stage.track}</h2>
                        <span className="rounded-full border border-slate-800 bg-surface-0 px-2.5 py-0.5 text-[11px] font-mono text-slate-400">
                          {freeCount} Free · {trackProblems.length - freeCount} Pro
                        </span>
                      </div>
                      <p className="text-xs sm:text-sm text-slate-400 mt-1 max-w-2xl">
                        {stage.subtitle}
                      </p>
                    </div>
                  </div>

                  <div className="sm:w-52 shrink-0 space-y-1.5">
                    <div className="flex items-center justify-between text-xs font-mono">
                      <span className="text-slate-400">Track Mastery</span>
                      <span className="text-slate-200 font-semibold">
                        {trackSolved}/{trackProblems.length} ({pct}%)
                      </span>
                    </div>
                    <div className="h-2 rounded-full bg-slate-800 overflow-hidden">
                      <div
                        className="h-full rounded-full bg-emerald-500 transition-all duration-500"
                        style={{ width: `${pct}%` }}
                      />
                    </div>
                  </div>
                </div>

                {/* Nodes Grid */}
                <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-3">
                  {trackProblems.map((p) => {
                    const isSolved = solvedSet.has(p.id);
                    const isNext = p.id === nextNode.id;
                    const isPro = p.tier === "pro";

                    return (
                      <div
                        key={p.id}
                        className={`rounded-xl border p-4 flex flex-col justify-between gap-3 transition ${
                          isSolved
                            ? "border-emerald-500/40 bg-emerald-500/[0.06]"
                            : isNext
                            ? "border-sky-500/50 bg-sky-500/[0.07]"
                            : "border-slate-800 bg-surface-0 hover:border-slate-700"
                        }`}
                      >
                        <div className="space-y-2">
                          <div className="flex items-center justify-between text-xs font-mono">
                            <span className="text-slate-400">#{p.id}</span>
                            <div className="flex items-center gap-1.5">
                              {isNext && !isSolved && (
                                <span className="rounded bg-sky-500/20 px-1.5 py-0.5 text-[10px] text-sky-300 font-semibold">
                                  NEXT
                                </span>
                              )}
                              {isPro ? (
                                <span className="inline-flex items-center gap-1 rounded bg-amber-500/15 px-1.5 py-0.5 text-[10px] text-amber-300">
                                  <Lock className="h-2.5 w-2.5" /> PRO
                                </span>
                              ) : (
                                <span className="rounded bg-emerald-500/15 px-1.5 py-0.5 text-[10px] text-emerald-300">
                                  +{p.xpReward} XP
                                </span>
                              )}
                            </div>
                          </div>

                          <div className="flex items-start gap-2">
                            {isSolved ? (
                              <CheckCircle2 className="h-4 w-4 text-emerald-400 shrink-0 mt-0.5" />
                            ) : isPro ? (
                              <Lock className="h-4 w-4 text-amber-400/80 shrink-0 mt-0.5" />
                            ) : (
                              <Circle className="h-4 w-4 text-slate-600 shrink-0 mt-0.5" />
                            )}
                            <div>
                              <div className="text-sm font-semibold text-slate-100 leading-snug">
                                {p.title}
                              </div>
                              <div className="text-[11px] text-slate-400 mt-0.5">
                                {p.concept}
                              </div>
                            </div>
                          </div>
                        </div>

                        <div className="flex items-center justify-between pt-1 border-t border-slate-800/80">
                          <span className="text-[11px] font-mono text-slate-500">
                            {p.difficulty}
                          </span>
                          {isPro ? (
                            <button
                              type="button"
                              onClick={() => onOpenCheckout("founding", `#${p.id} ${p.title}`)}
                              className="text-xs font-mono text-amber-300 hover:text-amber-200 transition"
                            >
                              Unlock Pro →
                            </button>
                          ) : (
                            <AppLink
                              href={`/workbench/${p.id}`}
                              onNavigate={onNavigate}
                              className="text-xs font-mono text-emerald-300 hover:text-emerald-200 transition"
                            >
                              {isSolved ? "Review →" : "Solve →"}
                            </AppLink>
                          )}
                        </div>
                      </div>
                    );
                  })}
                </div>
              </section>
            </div>
          );
        })}
      </div>

      {/* Real-World Production Bridge Callout */}
      <div className="rounded-2xl border border-emerald-500/30 bg-emerald-500/[0.05] p-6 flex flex-col sm:flex-row items-start sm:items-center justify-between gap-4">
        <div className="space-y-1">
          <div className="text-xs font-mono text-emerald-300">REAL-WORLD PRODUCTION BRIDGE</div>
          <p className="text-sm text-slate-300">
            Translate every Glassbox skill into TransformerLens, nnsight, SAELens, and circuit-tracer, then run four end-to-end job playbooks on Gemma 3, Llama 3, and Qwen.
          </p>
        </div>
        <AppLink
          href="/guide#production-bridge"
          onNavigate={onNavigate}
          className="shrink-0 rounded-xl bg-emerald-500 hover:bg-emerald-400 text-slate-950 font-semibold px-5 py-2.5 text-sm transition"
        >
          Open the Production Bridge →
        </AppLink>
      </div>

      {/* Bottom Pro CTA */}
      <div className="rounded-2xl border border-amber-500/30 bg-amber-500/[0.05] p-6 flex flex-col sm:flex-row items-start sm:items-center justify-between gap-4">
        <div className="space-y-1">
          <div className="inline-flex items-center gap-1.5 text-xs font-mono text-amber-300">
            <Sparkles className="h-3.5 w-3.5" />
            COMPLETE THE FULL {PROBLEMS.length}-LAB ROADMAP
          </div>
          <p className="text-sm text-slate-300">
            Master all {FREE_PLAYABLE_PROBLEMS.length} instant guest challenges first, then unlock the {PROBLEMS.length - FREE_PLAYABLE_PROBLEMS.length} advanced labs (Path Patching, Minimal Circuits, SAE Steering, Backdoors, Crosscoders, ROME, LEACE, Auto-Interp, Unfaithful CoT, and Sandbagging).
          </p>
        </div>
        <button
          type="button"
          onClick={() => onOpenCheckout("founding")}
          className="shrink-0 rounded-xl bg-amber-400 hover:bg-amber-300 text-slate-950 font-semibold px-5 py-2.5 text-sm transition"
        >
          Founding Pass ($49)
        </button>
      </div>
    </div>
  );
}
