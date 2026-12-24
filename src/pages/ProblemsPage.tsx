import React, { useMemo, useState } from "react";
import { CheckCircle2, GitPullRequest, Lock, Play, Search } from "lucide-react";
import {
  FREE_PLAYABLE_PROBLEMS,
  PROBLEMS,
  type Difficulty,
  type Track,
} from "../data/problems";
import { AppLink } from "../components/AppLink";
import { DailyChallengeBanner } from "../components/DailyChallengeBanner";
import type { ProgressState } from "../lib/progress";
import { getWeeklyChallenge } from "../lib/weeklyChallenge";
import type { PlanCheckoutKey } from "../config/billing";

const TRACKS: ("All" | Track)[] = ["All", "Foundations", "Circuits", "Features", "Safety", "Tracing", "Auditing", "Frontier"];
const DIFFS: ("All" | Difficulty)[] = ["All", "Easy", "Medium", "Hard"];

export function ProblemsPage({
  progress,
  isSignedIn = false,
  onNavigate,
  onOpenCheckout: _onOpenCheckout,
}: {
  progress: ProgressState;
  isSignedIn?: boolean;
  onNavigate: (path: string) => void;
  onOpenCheckout: (plan: PlanCheckoutKey, problemTitle?: string) => void;
}) {
  const solvedIds = Object.keys(progress.solved);
  const [track, setTrack] = useState<"All" | Track>("All");
  const [difficulty, setDifficulty] = useState<"All" | Difficulty>("All");
  const [tier, setTier] = useState<"All" | "free" | "pro">("All");
  const [query, setQuery] = useState("");

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase();
    return PROBLEMS.filter((p) => {
      if (track !== "All" && p.track !== track) return false;
      if (difficulty !== "All" && p.difficulty !== difficulty) return false;
      if (tier !== "All" && p.tier !== tier) return false;
      if (
        q &&
        !p.title.toLowerCase().includes(q) &&
        !p.concept.toLowerCase().includes(q) &&
        !p.id.includes(q)
      ) {
        return false;
      }
      return true;
    });
  }, [track, difficulty, tier, query]);

  const freeSolvedCount = FREE_PLAYABLE_PROBLEMS.filter((p) => solvedIds.includes(p.id)).length;
  const pct = Math.round((freeSolvedCount / FREE_PLAYABLE_PROBLEMS.length) * 100);

  return (
    <div className="space-y-8 py-8 pb-20">
      <div className="flex flex-col md:flex-row md:items-end justify-between gap-6">
        <div className="space-y-2">
          <h1 className="text-2xl sm:text-3xl font-bold text-slate-50">Curriculum Explorer</h1>
          <p className="text-sm text-slate-400 max-w-2xl">
            {PROBLEMS.length} mechanistic &amp; safety interpretability challenges across 7 tracks — from Residual Stream Foundations through Circuit Tracing (#17–#20), Model Auditing (#21–#24), and Frontier Eval Audits (#25–#28). {FREE_PLAYABLE_PROBLEMS.length} instant guest labs across all 7 tracks run directly in your browser, and all {PROBLEMS.length} unlock free with an account.
          </p>
        </div>

        <div className="rounded-xl border border-slate-800 bg-surface-1 px-4 py-3 min-w-[230px] space-y-1.5">
          <div className="flex items-center justify-between text-xs">
            <span className="text-slate-400">Free Track Progress</span>
            <span className="font-mono font-semibold text-emerald-400">
              {freeSolvedCount} / {FREE_PLAYABLE_PROBLEMS.length} solved
            </span>
          </div>
          <div className="h-2 w-full rounded-full bg-slate-800 overflow-hidden">
            <div
              className="h-full rounded-full bg-emerald-500 transition-all"
              style={{ width: `${pct}%` }}
            />
          </div>
        </div>
      </div>

      <DailyChallengeBanner progress={progress} onNavigate={onNavigate} compact />

      {/* v2.1 Weekly Challenge spotlight (deterministic by ISO week) */}
      {(() => {
        const weekly = getWeeklyChallenge();
        const weeklySolved = solvedIds.includes(weekly.problem.id);
        return (
          <div className="rounded-xl border border-sky-500/30 bg-sky-500/[0.05] px-4 py-3.5 flex flex-col sm:flex-row sm:items-center justify-between gap-3">
            <div className="space-y-1">
              <div className="font-mono text-[11px] font-semibold uppercase tracking-wider text-sky-300">
                Weekly Challenge · {weekly.label}
              </div>
              <div className="text-sm font-semibold text-slate-100">
                #{weekly.problem.id} {weekly.problem.title}
                {weeklySolved && <span className="ml-2 font-mono text-xs text-emerald-400">✓ Solved</span>}
              </div>
              <p className="text-xs text-slate-400">
                {weekly.problem.track} · {weekly.problem.difficulty} · {weekly.problem.concept}. Rotates every Monday (ISO week) across flagship labs.
              </p>
            </div>
            <AppLink
              href={`/workbench/${weekly.problem.id}`}
              onNavigate={onNavigate}
              className="shrink-0 inline-flex items-center gap-1.5 rounded-lg bg-sky-500 hover:bg-sky-400 text-slate-950 font-semibold px-4 py-2 text-xs transition"
            >
              <Play className="h-3.5 w-3.5" />
              Attempt Weekly Challenge
            </AppLink>
          </div>
        );
      })()}

      {/* Filters */}
      <div className="rounded-xl border border-slate-800 bg-surface-1 p-4 flex flex-col lg:flex-row lg:items-center justify-between gap-4">
        <div className="flex flex-wrap items-center gap-2">
          {TRACKS.map((t) => (
            <button
              key={t}
              type="button"
              onClick={() => setTrack(t)}
              className={`px-3 py-1.5 rounded-lg text-xs font-medium transition ${
                track === t
                  ? "bg-emerald-500/20 text-emerald-300 border border-emerald-500/40"
                  : "bg-surface-0 text-slate-400 border border-slate-800 hover:text-slate-200"
              }`}
            >
              {t}
            </button>
          ))}
        </div>

        <div className="flex flex-wrap items-center gap-2.5">
          <select
            value={difficulty}
            onChange={(e) => setDifficulty(e.target.value as "All" | Difficulty)}
            aria-label="Filter by difficulty"
            className="rounded-lg border border-slate-800 bg-surface-0 px-3 py-1.5 text-xs text-slate-200 focus:outline-none focus:border-emerald-500"
          >
            {DIFFS.map((d) => (
              <option key={d} value={d}>
                {d === "All" ? "All Difficulties" : d}
              </option>
            ))}
          </select>

          <select
            value={tier}
            onChange={(e) => setTier(e.target.value as "All" | "free" | "pro")}
            aria-label="Filter by tier"
            className="rounded-lg border border-slate-800 bg-surface-0 px-3 py-1.5 text-xs text-slate-200 focus:outline-none focus:border-emerald-500"
          >
            <option value="All">All Tiers</option>
            <option value="free">Free (Playable)</option>
            <option value="pro">Pro Curriculum</option>
          </select>

          <div className="relative">
            <Search className="h-3.5 w-3.5 text-slate-500 absolute left-3 top-1/2 -translate-y-1/2" />
            <input
              type="text"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              placeholder="Search problems..."
              className="rounded-lg border border-slate-800 bg-surface-0 pl-8 pr-3 py-1.5 text-xs text-slate-200 placeholder:text-slate-500 focus:outline-none focus:border-emerald-500 w-48"
            />
          </div>
        </div>
      </div>

      {/* Table */}
      <div className="rounded-xl border border-slate-800 bg-surface-1 overflow-hidden">
        <div className="overflow-x-auto">
          <table className="w-full text-left border-collapse text-sm">
            <thead>
              <tr className="border-b border-slate-800 bg-surface-2/60 text-xs font-mono text-slate-400">
                <th className="py-3 px-4 w-16">#</th>
                <th className="py-3 px-4">Challenge</th>
                <th className="py-3 px-4">Track</th>
                <th className="py-3 px-4">Difficulty</th>
                <th className="py-3 px-4 hidden md:table-cell">Deterministic Grader</th>
                <th className="py-3 px-4 text-right">Action</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/70">
              {filtered.map((p) => {
                const isSolved = solvedIds.includes(p.id);
                const isPro = p.tier === "pro";
                return (
                  <tr key={p.id} className="hover:bg-surface-2/50 transition">
                    <td className="py-3.5 px-4 font-mono text-xs text-slate-400">
                      <div className="flex items-center gap-2">
                        {isSolved ? (
                          <CheckCircle2 className="h-4 w-4 text-emerald-400 shrink-0" />
                        ) : (
                          <span className="h-4 w-4 inline-block" />
                        )}
                        {p.id}
                      </div>
                    </td>
                    <td className="py-3.5 px-4">
                      <AppLink
                        href={`/workbench/${p.id}`}
                        onNavigate={onNavigate}
                        className="font-medium text-slate-100 hover:text-emerald-300 transition"
                      >
                        {p.title}
                      </AppLink>
                      <div className="text-xs text-slate-400 mt-0.5">{p.concept}</div>
                    </td>
                    <td className="py-3.5 px-4">
                      <span className="font-mono text-xs text-slate-300 bg-surface-0 border border-slate-800 px-2 py-0.5 rounded">
                        {p.track}
                      </span>
                    </td>
                    <td className="py-3.5 px-4">
                      <span
                        className={`font-mono text-xs px-2 py-0.5 rounded-full border ${
                          p.difficulty === "Easy"
                            ? "border-emerald-500/30 bg-emerald-500/10 text-emerald-300"
                            : p.difficulty === "Medium"
                            ? "border-amber-500/30 bg-amber-500/10 text-amber-300"
                            : "border-rose-500/30 bg-rose-500/10 text-rose-300"
                        }`}
                      >
                        {p.difficulty}
                      </span>
                    </td>
                    <td className="py-3.5 px-4 hidden md:table-cell text-xs text-slate-400 max-w-xs">
                      {p.graderSummary}
                    </td>
                    <td className="py-3.5 px-4 text-right">
                      {isPro && !isSignedIn ? (
                        <AppLink
                          href={`/workbench/${p.id}`}
                          onNavigate={onNavigate}
                          className="inline-flex items-center gap-1.5 rounded-lg border border-emerald-500/30 bg-emerald-500/10 hover:bg-emerald-500/20 text-emerald-300 px-3 py-1.5 text-xs font-medium transition"
                        >
                          <Lock className="h-3.5 w-3.5" />
                          Free Account
                        </AppLink>
                      ) : (
                        <AppLink
                          href={`/workbench/${p.id}`}
                          onNavigate={onNavigate}
                          className="inline-flex items-center gap-1.5 rounded-lg bg-emerald-500/15 hover:bg-emerald-500/25 border border-emerald-500/40 text-emerald-300 px-3 py-1.5 text-xs font-medium transition"
                        >
                          <Play className="h-3 w-3" />
                          {isSolved ? "Review" : "Solve"}
                        </AppLink>
                      )}
                    </td>
                  </tr>
                );
              })}
              {filtered.length === 0 && (
                <tr>
                  <td colSpan={6} className="py-10 text-center text-sm text-slate-500">
                    No problems match your current filters.
                  </td>
                </tr>
              )}
            </tbody>
          </table>
        </div>
      </div>

      {/* Open-source contribution hook */}
      <div className="rounded-xl border border-slate-800 bg-surface-1 px-4 py-3.5 flex flex-col sm:flex-row sm:items-center justify-between gap-3">
        <div className="space-y-1">
          <div className="text-sm font-semibold text-slate-100">Have a mechanistic interpretability technique worth practicing?</div>
          <p className="text-xs text-slate-400">
            Glassbox Workbench is open source (MIT). Add a new lab with a deterministic NumPy grader and visible + hidden tests through a GitHub pull request.
          </p>
        </div>
        <a
          href="https://github.com/Sam-Joshua-S/glassbox/blob/main/CONTRIBUTING.md"
          target="_blank"
          rel="noopener noreferrer"
          className="shrink-0 inline-flex items-center gap-1.5 rounded-lg border border-slate-700 bg-surface-2 hover:border-emerald-500/40 hover:text-emerald-300 text-slate-200 px-3.5 py-2 text-xs font-medium transition"
        >
          <GitPullRequest className="h-3.5 w-3.5" />
          Contribute a Lab (GitHub PR)
        </a>
      </div>
    </div>
  );
}
