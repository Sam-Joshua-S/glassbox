import React from "react";
import {
  ArrowRight,
  BookOpen,
  CheckCircle2,
  Compass,
  Cpu,
  Eye,
  FlaskConical,
  Sparkles,
  Terminal,
} from "lucide-react";
import { FREE_PLAYABLE_PROBLEMS, PROBLEMS } from "../data/problems";
import { HeroMiniWidget } from "../components/HeroMiniWidget";
import { DailyChallengeBanner } from "../components/DailyChallengeBanner";
import { AppLink } from "../components/AppLink";
import { EarlyAccessCard } from "../components/EarlyAccessCard";
import { getRankForXp, type ProgressState } from "../lib/progress";
import type { PlanCheckoutKey } from "../config/billing";

export function LandingPage({
  progress,
  isSignedIn = false,
  onNavigate,
  onOpenCheckout,
  onOpenAuth,
}: {
  progress: ProgressState;
  isSignedIn?: boolean;
  onNavigate: (path: string) => void;
  onOpenCheckout: (plan: PlanCheckoutKey, problemTitle?: string) => void;
  onOpenAuth?: (mode?: "signin" | "signup") => void;
}) {
  const solvedIds = Object.keys(progress.solved);
  const rankInfo = getRankForXp(progress.xp);

  return (
    <div className="space-y-16 pb-20">
      {/* Hero */}
      <section className="pt-8 md:pt-12">
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-10 items-center">
          <div className="lg:col-span-6 space-y-6">
            <div className="inline-flex items-center gap-2 rounded-full border border-emerald-500/30 bg-emerald-500/10 px-3 py-1 text-xs font-mono text-emerald-300">
              <span className="h-1.5 w-1.5 rounded-full bg-emerald-400" />
              Lab Initialized · 0 setup · {rankInfo.next ? `${rankInfo.xpToNext} XP to ${rankInfo.next.name}` : "Glassbox Fellow"}
            </div>

            <h1 className="text-4xl sm:text-5xl font-bold tracking-tight text-slate-50 leading-[1.1]">
              LeetCode for{" "}
              <span className="text-emerald-400">AI Interpretability</span>
            </h1>

            <p className="text-base sm:text-lg text-slate-300 leading-relaxed max-w-xl">
              Stop passively reading notebooks. Write 15–40 lines of Python hook code against frozen micro-transformers right in your browser, inspect live attention &amp; logit-lens telemetry, and build a daily interpretability habit.
            </p>

            <div className="flex flex-wrap items-center gap-3 pt-1">
              <AppLink
                href="/workbench/01"
                onNavigate={onNavigate}
                className="inline-flex items-center gap-2 rounded-lg bg-emerald-500 hover:bg-emerald-400 text-slate-950 font-semibold px-5 py-3 text-sm transition shadow-lg shadow-emerald-500/15"
              >
                Start 60-Second First Win
                <ArrowRight className="h-4 w-4" />
              </AppLink>
              <AppLink
                href="/paths"
                onNavigate={onNavigate}
                className="inline-flex items-center gap-2 rounded-lg border border-slate-700 bg-surface-1 hover:bg-surface-2 text-slate-100 font-medium px-5 py-3 text-sm transition"
              >
                <Compass className="h-4 w-4 text-emerald-400" />
                Explore Skill Tree
              </AppLink>
            </div>

            <div className="grid grid-cols-3 gap-4 pt-4 border-t border-slate-800/80 max-w-lg">
              <div>
                <div className="font-mono text-xl font-bold text-slate-100">{FREE_PLAYABLE_PROBLEMS.length} Free</div>
                <div className="text-xs text-slate-400">Across all 7 tracks</div>
              </div>
              <div>
                <div className="font-mono text-xl font-bold text-slate-100">&lt;50ms</div>
                <div className="text-xs text-slate-400">Micro-model pass</div>
              </div>
              <div>
                <div className="font-mono text-xl font-bold text-slate-100">Daily +50</div>
                <div className="text-xs text-slate-400">XP streak ritual</div>
              </div>
            </div>
          </div>

          <div className="lg:col-span-6">
            <HeroMiniWidget onNavigate={onNavigate} />
          </div>
        </div>
      </section>

      {/* Today's Daily Circuit Challenge */}
      <section>
        <DailyChallengeBanner progress={progress} onNavigate={onNavigate} />
      </section>

      {/* Core Loop */}
      <section className="space-y-6">
        <div className="flex flex-col sm:flex-row sm:items-end justify-between gap-2">
          <div>
            <h2 className="text-xl font-semibold text-slate-100">The Mechanistic Practice Loop</h2>
            <p className="text-sm text-slate-400 mt-1">
              Built around TransformerLens-style hooks (<code className="text-emerald-300">run_with_cache</code> &amp; <code className="text-emerald-300">run_with_hooks</code>) running locally in a Web Worker.
            </p>
          </div>
          <AppLink
            href="/guide"
            onNavigate={onNavigate}
            className="inline-flex items-center gap-1.5 text-xs font-mono text-sky-300 hover:text-sky-200 transition"
          >
            <BookOpen className="h-3.5 w-3.5" />
            Open Interpretability Field Guide →
          </AppLink>
        </div>

        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
          {[
            {
              icon: Terminal,
              step: "01",
              title: "Write Real Python Hooks",
              desc: "Inspect residual streams, attention patterns, linear probes, and patch head outputs in pure NumPy.",
            },
            {
              icon: Cpu,
              step: "02",
              title: "3-Tier Hint Scaffolding",
              desc: "Never hit a dead end: reveal Intuition, Formula, or Skeleton hints — or solve unassisted for +25 XP.",
            },
            {
              icon: Eye,
              step: "03",
              title: "Inspect Live Visualizers",
              desc: "Every run renders interactive attention heatmaps, layer-by-layer logit lenses, and attribution grids.",
            },
            {
              icon: FlaskConical,
              step: "04",
              title: "Pass Hidden Causal Tests",
              desc: "Hidden models relocate heads and rotate spaces so hardcoded answers fail immediately.",
            },
          ].map((item) => (
            <div
              key={item.step}
              className="rounded-xl border border-slate-800 bg-surface-1 p-5 space-y-3"
            >
              <div className="flex items-center justify-between">
                <div className="h-9 w-9 rounded-lg border border-slate-800 bg-surface-2 flex items-center justify-center text-emerald-400">
                  <item.icon className="h-4 w-4" />
                </div>
                <span className="font-mono text-xs text-slate-500">{item.step}</span>
              </div>
              <h3 className="font-semibold text-slate-100 text-sm">{item.title}</h3>
              <p className="text-xs text-slate-400 leading-relaxed">{item.desc}</p>
            </div>
          ))}
        </div>
      </section>

      {/* Free Playable Problems */}
      <section className="space-y-6">
        <div className="flex flex-wrap items-end justify-between gap-4">
          <div>
            <h2 className="text-xl font-semibold text-slate-100">
              Start Solving Immediately ({FREE_PLAYABLE_PROBLEMS.length} Free Challenges)
            </h2>
            <p className="text-sm text-slate-400 mt-1">
              From residual stream decoding and Direct Logit Attribution to Linear Probes, IOI patching, and safety refusal directions.
            </p>
          </div>
          <AppLink
            href="/problems"
            onNavigate={onNavigate}
            className="text-xs font-mono text-emerald-400 hover:text-emerald-300 inline-flex items-center gap-1"
          >
            View all {PROBLEMS.length} problems <ArrowRight className="h-3.5 w-3.5" />
          </AppLink>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-4">
          {FREE_PLAYABLE_PROBLEMS.map((p) => {
            const solved = solvedIds.includes(p.id);
            return (
              <AppLink
                key={p.id}
                href={`/workbench/${p.id}`}
                onNavigate={onNavigate}
                className="text-left rounded-xl border border-slate-800 bg-surface-1 hover:border-emerald-500/50 hover:bg-surface-2/60 p-5 transition flex flex-col justify-between gap-4 group"
              >
                <div className="space-y-2.5">
                  <div className="flex items-center justify-between gap-2">
                    <span className="font-mono text-xs text-slate-400">#{p.id} · {p.track}</span>
                    <div className="flex items-center gap-1.5">
                      {solved && (
                        <CheckCircle2 className="h-3.5 w-3.5 text-emerald-400" />
                      )}
                      <span
                        className={`text-[11px] font-mono px-2 py-0.5 rounded-full border ${
                          p.difficulty === "Easy"
                            ? "border-emerald-500/30 bg-emerald-500/10 text-emerald-300"
                            : "border-amber-500/30 bg-amber-500/10 text-amber-300"
                        }`}
                      >
                        {p.difficulty}
                      </span>
                    </div>
                  </div>
                  <h3 className="font-semibold text-slate-100 group-hover:text-emerald-300 transition text-sm">
                    {p.title}
                  </h3>
                  <p className="text-xs text-slate-400 leading-relaxed">{p.graderSummary}</p>
                </div>

                <div className="flex items-center justify-between pt-2 border-t border-slate-800/80 text-xs font-mono">
                  <span className="text-slate-500">+{p.xpReward} XP</span>
                  <span className="text-emerald-400 group-hover:translate-x-0.5 transition">Open →</span>
                </div>
              </AppLink>
            );
          })}
        </div>
      </section>

      {/* Founding Member Banner */}
      <section className="rounded-2xl border border-emerald-500/30 bg-surface-1 p-6 sm:p-8 flex flex-col md:flex-row items-start md:items-center justify-between gap-6">
        <div className="space-y-2 max-w-2xl">
          <div className="inline-flex items-center gap-1.5 text-xs font-mono text-emerald-400 uppercase tracking-wider">
            <Sparkles className="h-3.5 w-3.5" />
            Founding Member Early Access
          </div>
          <h2 className="text-2xl font-bold text-slate-50">
            All {PROBLEMS.length} Circuits, Tracing, Auditing &amp; Frontier labs are live — free with an account
          </h2>
          <p className="text-sm text-slate-300 leading-relaxed">
            Play {FREE_PLAYABLE_PROBLEMS.length} labs instantly as a guest across all 7 tracks, sign in free to unlock the remaining {PROBLEMS.length - FREE_PLAYABLE_PROBLEMS.length} advanced labs with cloud sync, or join the Founding Member waitlist ($49) for upcoming packs.
          </p>
        </div>
        <div className="flex flex-wrap items-center gap-3 shrink-0">
          <button
            type="button"
            onClick={() => onOpenCheckout("founding")}
            className="rounded-lg bg-emerald-500 hover:bg-emerald-400 text-slate-950 font-semibold px-5 py-3 text-sm transition"
          >
            Join Founding Waitlist — $49
          </button>
          <AppLink
            href="/pricing"
            onNavigate={onNavigate}
            className="rounded-lg border border-slate-700 bg-surface-2 hover:bg-surface-3 text-slate-100 font-medium px-4 py-3 text-sm transition"
          >
            Compare Plans
          </AppLink>
        </div>
      </section>

      {/* Early Access & Progress Sync Capture */}
      <EarlyAccessCard source="landing_card" solvedCount={solvedIds.length} isSignedIn={isSignedIn} onOpenAuth={onOpenAuth} />
    </div>
  );
}
