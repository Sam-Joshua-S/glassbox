import React, { useEffect, useState } from "react";
import { ArrowRight, Calendar, CheckCircle2, Clock, Flame, Sparkles } from "lucide-react";
import {
  getDailyChallenge,
  getUtcResetCountdown,
  type ProgressState,
} from "../lib/progress";
import { AppLink } from "./AppLink";

export function DailyChallengeBanner({
  progress,
  onNavigate,
  compact = false,
}: {
  progress: ProgressState;
  onNavigate: (path: string) => void;
  compact?: boolean;
}) {
  const daily = getDailyChallenge();
  const [countdown, setCountdown] = useState(() => getUtcResetCountdown());
  const completedToday = progress.dailyCompletedDates.includes(daily.dateKey);

  useEffect(() => {
    const id = window.setInterval(() => {
      setCountdown(getUtcResetCountdown());
    }, 1000);
    return () => window.clearInterval(id);
  }, []);

  return (
    <div
      className={`rounded-2xl border ${
        completedToday
          ? "border-emerald-500/40 bg-emerald-500/[0.06]"
          : "border-amber-500/30 bg-gradient-to-r from-amber-500/[0.08] via-surface-1 to-emerald-500/[0.06]"
      } ${compact ? "p-4" : "p-5 sm:p-6"} flex flex-col sm:flex-row sm:items-center justify-between gap-4`}
    >
      <div className="space-y-1.5">
        <div className="flex flex-wrap items-center gap-2 text-[11px] font-mono">
          <span className="inline-flex items-center gap-1.5 rounded-full border border-amber-500/40 bg-amber-500/15 px-2.5 py-0.5 text-amber-300 font-semibold">
            <Calendar className="h-3 w-3" />
            TODAY&apos;S DAILY CIRCUIT
          </span>
          <span className="inline-flex items-center gap-1 rounded-full border border-emerald-500/30 bg-emerald-500/10 px-2.5 py-0.5 text-emerald-300">
            <Sparkles className="h-3 w-3" />
            +{daily.bonusXp} XP Bonus
          </span>
          <span className="inline-flex items-center gap-1 text-slate-400">
            <Clock className="h-3 w-3" />
            Resets in <span className="text-slate-200 font-semibold">{countdown.formatted}</span> UTC
          </span>
        </div>

        <div className="flex flex-wrap items-baseline gap-2">
          <h2 className="text-base sm:text-lg font-bold text-slate-50">
            #{daily.problem.id} · {daily.problem.title}
          </h2>
          <span className="text-xs font-mono text-slate-400">
            {daily.problem.track} · {daily.problem.difficulty}
          </span>
        </div>

        <p className="text-xs sm:text-sm text-slate-400 max-w-2xl">
          {completedToday
            ? "Daily ritual complete — your streak is locked in for today. Re-run anytime or push into the next track node."
            : "Solve today's featured interpretability challenge to extend your streak and claim the +50 XP daily bonus."}
        </p>
      </div>

      <div className="flex items-center gap-3 shrink-0">
        {completedToday ? (
          <div className="inline-flex items-center gap-2 rounded-xl border border-emerald-500/40 bg-emerald-500/15 px-4 py-2.5 text-xs font-semibold text-emerald-300">
            <CheckCircle2 className="h-4 w-4" />
            Completed Today
          </div>
        ) : (
          <AppLink
            href={`/workbench/${daily.problem.id}`}
            onNavigate={onNavigate}
            className="inline-flex items-center gap-2 rounded-xl bg-amber-400 hover:bg-amber-300 text-slate-950 font-semibold px-4 py-2.5 text-sm transition shadow-lg shadow-amber-500/15"
          >
            <Flame className="h-4 w-4" />
            Solve Daily
            <ArrowRight className="h-4 w-4" />
          </AppLink>
        )}
      </div>
    </div>
  );
}
