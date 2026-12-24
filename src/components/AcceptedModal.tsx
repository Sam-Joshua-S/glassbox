import React, { useState } from "react";
import {
  ArrowRight,
  Award,
  Check,
  CheckCircle2,
  Copy,
  ExternalLink,
  Flame,
  Mail,
  Shield,
  Sparkles,
  ThumbsDown,
  ThumbsUp,
  X,
} from "lucide-react";
import { submitFeedback, submitSignup } from "../lib/supabase";
import { getSessionId, trackEvent } from "../lib/telemetry";
import { FREE_PLAYABLE_PROBLEMS, type Problem } from "../data/problems";
import { ProofShareButtons } from "./ProofShareButtons";
import type { ProofReceipt } from "../lib/proofOfSolve";

const WAITLIST_JOINED_KEY = "glassbox_waitlist_joined_v1";
import {
  getNextRecommendedProblem,
  getRankForXp,
  type SolveOutcome,
} from "../lib/progress";

export function AcceptedModal({
  problem,
  outcome,
  runtimeMs,
  proofReceipt = null,
  onClose,
  onNextProblem,
}: {
  problem: Problem;
  outcome: SolveOutcome;
  runtimeMs: number;
  proofReceipt?: ProofReceipt | null;
  onClose: () => void;
  onNextProblem: (id: string) => void;
}) {
  const [copied, setCopied] = useState(false);
  const [pulseChoice, setPulseChoice] = useState<1 | -1 | null>(null);
  const [pulseNote, setPulseNote] = useState("");
  const [pulseNoteSent, setPulseNoteSent] = useState(false);
  const [pulseSending, setPulseSending] = useState(false);
  const [pulseError, setPulseError] = useState<string | null>(null);
  const [alreadyJoined] = useState<boolean>(() => {
    try {
      return localStorage.getItem(WAITLIST_JOINED_KEY) === "1";
    } catch {
      return false;
    }
  });
  const [signupEmail, setSignupEmail] = useState("");
  const [signupStatus, setSignupStatus] = useState<"idle" | "submitting" | "success" | "duplicate" | "error">("idle");
  const [signupError, setSignupError] = useState<string | null>(null);

  const handlePulse = async (rating: 1 | -1) => {
    if (pulseChoice !== null || pulseSending) return;
    setPulseChoice(rating);
    setPulseError(null);
    const category = rating > 0 ? "praise" : "confusing";
    const res = await submitFeedback({
      category,
      rating,
      message: rating > 0 ? "Post-solve pulse: clear" : "Post-solve pulse: confusing",
      pagePath: `/workbench/${problem.id}`,
      problemId: problem.id,
      sessionId: getSessionId(),
    });
    if (res.ok) {
      trackEvent("feedback_submit", {
        pagePath: `/workbench/${problem.id}`,
        problemId: problem.id,
        metadata: { category, rating, surface: "post_solve_pulse" },
      });
    } else {
      setPulseChoice(null);
      setPulseError("Couldn't save — try again.");
    }
  };

  const handlePulseNoteSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!pulseNote.trim() || pulseSending || pulseChoice === null) return;
    setPulseSending(true);
    const category = pulseChoice > 0 ? "praise" : "confusing";
    const res = await submitFeedback({
      category,
      rating: pulseChoice,
      message: pulseNote.trim(),
      pagePath: `/workbench/${problem.id}`,
      problemId: problem.id,
      sessionId: getSessionId(),
    });
    setPulseSending(false);
    if (res.ok) {
      setPulseNoteSent(true);
      setPulseNote("");
      setPulseError(null);
    } else {
      setPulseError("Couldn't save note — try again.");
    }
  };
  const rankInfo = getRankForXp(outcome.state.xp);
  const solvedIds = Object.keys(outcome.state.solved);
  const nextProblem = getNextRecommendedProblem(solvedIds, problem.id);

  const shareText = [
    `Solved Glassbox #${problem.id} — ${problem.title} (${problem.track} · ${problem.difficulty}) in ${runtimeMs}ms`,
    `Rank: ${rankInfo.current.name} (${outcome.state.xp} XP) | Streak: ${outcome.state.currentStreak}d | ${solvedIds.length}/${FREE_PLAYABLE_PROBLEMS.length} free labs`,
    `Practice real mechanistic interpretability in-browser: https://glassbox-psi.vercel.app/workbench/${problem.id}`,
  ].join("\n");

  const xShareUrl = `https://x.com/intent/tweet?text=${encodeURIComponent(shareText)}`;

  const handleWaitlistSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (signupStatus === "submitting") return;
    setSignupStatus("submitting");
    setSignupError(null);
    const res = await submitSignup({
      email: signupEmail,
      planInterest: "early_access",
      source: "accepted_modal",
      contextProblem: problem.id,
      solvedCount: solvedIds.length,
    });
    if (res.ok) {
      try {
        localStorage.setItem(WAITLIST_JOINED_KEY, "1");
      } catch {
        // ignore storage restrictions
      }
      trackEvent("signup_submit", {
        pagePath: `/workbench/${problem.id}`,
        problemId: problem.id,
        metadata: { source: "accepted_modal", plan_interest: "early_access", duplicate: Boolean(res.duplicate) },
      });
      setSignupStatus(res.duplicate ? "duplicate" : "success");
      setSignupEmail("");
    } else {
      setSignupStatus("error");
      setSignupError(res.error);
    }
  };

  const copyCard = async () => {
    try {
      await navigator.clipboard.writeText(shareText);
      setCopied(true);
      setTimeout(() => setCopied(false), 2200);
    } catch {
      // ignore clipboard restrictions
    }
  };

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-slate-950/80 backdrop-blur-sm p-4"
      role="dialog"
      aria-modal="true"
      aria-label="Challenge Accepted"
    >
      <div className="relative w-full max-w-lg max-h-[90vh] overflow-y-auto rounded-2xl border border-emerald-500/40 bg-surface-1 shadow-2xl shadow-emerald-950/50">
        {/* Top Glow Banner */}
        <div className="border-b border-slate-800 bg-gradient-to-r from-emerald-500/15 via-surface-1 to-sky-500/10 px-6 py-5">
          <button
            type="button"
            onClick={onClose}
            aria-label="Close celebration modal"
            className="absolute right-4 top-4 rounded-lg p-1.5 text-slate-400 hover:bg-surface-2 hover:text-slate-100 transition"
          >
            <X className="h-4 w-4" />
          </button>

          <div className="flex items-center gap-3">
            <div className="h-11 w-11 rounded-xl border border-emerald-500/40 bg-emerald-500/20 flex items-center justify-center text-emerald-300">
              <CheckCircle2 className="h-6 w-6" />
            </div>
            <div>
              <div className="flex items-center gap-2 text-xs font-mono text-emerald-300">
                <span>ACCEPTED · #{problem.id}</span>
                <span>·</span>
                <span>{runtimeMs}ms</span>
              </div>
              <h2 className="text-xl font-bold text-slate-50">{problem.title}</h2>
            </div>
          </div>
        </div>

        <div className="p-6 space-y-5">
          {/* XP Breakdown */}
          <div className="rounded-xl border border-slate-800 bg-surface-0 p-4 space-y-2.5">
            <div className="flex items-center justify-between text-xs">
              <span className="font-mono uppercase tracking-wider text-slate-400">
                XP Earned This Run
              </span>
              <span className="font-mono text-base font-bold text-emerald-300">
                +{outcome.xpBreakdown.total} XP
              </span>
            </div>
            <div className="grid grid-cols-2 gap-2 text-xs font-mono">
              <div className="flex items-center justify-between rounded-lg bg-surface-1 px-2.5 py-1.5 border border-slate-800/80">
                <span className="text-slate-400">Base Solve</span>
                <span className="text-slate-100">+{outcome.xpBreakdown.base}</span>
              </div>
              <div className="flex items-center justify-between rounded-lg bg-surface-1 px-2.5 py-1.5 border border-slate-800/80">
                <span className="text-slate-400">First-Try</span>
                <span className={outcome.xpBreakdown.firstTry > 0 ? "text-amber-300" : "text-slate-600"}>
                  +{outcome.xpBreakdown.firstTry}
                </span>
              </div>
              <div className="flex items-center justify-between rounded-lg bg-surface-1 px-2.5 py-1.5 border border-slate-800/80">
                <span className="text-slate-400">No-Hint Bonus</span>
                <span className={outcome.xpBreakdown.noHint > 0 ? "text-sky-300" : "text-slate-600"}>
                  +{outcome.xpBreakdown.noHint}
                </span>
              </div>
              <div className="flex items-center justify-between rounded-lg bg-surface-1 px-2.5 py-1.5 border border-slate-800/80">
                <span className="text-slate-400">Daily Bonus</span>
                <span className={outcome.xpBreakdown.dailyBonus > 0 ? "text-emerald-300" : "text-slate-600"}>
                  +{outcome.xpBreakdown.dailyBonus}
                </span>
              </div>
            </div>
          </div>

          {/* Rank & Streak Row */}
          <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
            <div className="rounded-xl border border-slate-800 bg-surface-0 p-3.5 space-y-2">
              <div className="flex items-center justify-between text-xs">
                <span className="text-slate-400 font-mono">RANK</span>
                {outcome.rankedUp && (
                  <span className="rounded-full bg-emerald-500/20 border border-emerald-500/40 px-2 py-0.5 text-[10px] font-mono text-emerald-300 font-semibold">
                    RANK UP!
                  </span>
                )}
              </div>
              <div className={`text-sm font-bold ${rankInfo.current.accent}`}>
                {rankInfo.current.name}
              </div>
              <div className="h-2 rounded-full bg-slate-800 overflow-hidden">
                <div
                  className="h-full rounded-full bg-gradient-to-r from-emerald-500 to-sky-400 transition-all duration-700"
                  style={{ width: `${Math.max(8, rankInfo.progressPct)}%` }}
                />
              </div>
              <div className="text-[11px] font-mono text-slate-400">
                {rankInfo.next
                  ? `${outcome.state.xp} XP · ${rankInfo.xpToNext} XP to ${rankInfo.next.name}`
                  : `${outcome.state.xp} XP · Max Rank Reached`}
              </div>
            </div>

            <div className="rounded-xl border border-slate-800 bg-surface-0 p-3.5 space-y-2">
              <div className="flex items-center justify-between text-xs">
                <span className="text-slate-400 font-mono">DAILY STREAK</span>
                {outcome.streakExtended && (
                  <span className="text-[10px] font-mono text-amber-300 font-semibold">
                    EXTENDED
                  </span>
                )}
              </div>
              <div className="flex items-center gap-2 text-lg font-bold text-amber-300 font-mono">
                <Flame className="h-5 w-5" />
                {outcome.state.currentStreak} day{outcome.state.currentStreak === 1 ? "" : "s"}
              </div>
              <div className="flex items-center gap-1.5 text-[11px] font-mono text-slate-400">
                <Shield className="h-3.5 w-3.5 text-sky-400" />
                {outcome.freezeEarnedNow
                  ? "Earned 1 Streak Freeze Shield!"
                  : `${outcome.state.streakFreezes} Freeze Shield${outcome.state.streakFreezes === 1 ? "" : "s"} ready`}
              </div>
            </div>
          </div>

          {/* Newly Unlocked Badges */}
          {outcome.newlyUnlockedBadges.length > 0 && (
            <div className="rounded-xl border border-violet-500/30 bg-violet-500/10 p-3.5 space-y-2">
              <div className="flex items-center gap-1.5 text-xs font-mono text-violet-300 font-semibold">
                <Award className="h-3.5 w-3.5" />
                NEW BADGE{outcome.newlyUnlockedBadges.length > 1 ? "S" : ""} UNLOCKED
              </div>
              <div className="flex flex-wrap gap-2">
                {outcome.newlyUnlockedBadges.map((b) => (
                  <span
                    key={b.id}
                    className="rounded-lg border border-violet-500/40 bg-surface-1 px-2.5 py-1 text-xs font-semibold text-violet-200"
                  >
                    {b.title}
                  </span>
                ))}
              </div>
            </div>
          )}

          {/* Mechanistic Takeaway */}
          {problem.takeaway && (
            <div className="rounded-xl border border-emerald-500/25 bg-emerald-500/[0.05] p-3.5 space-y-1">
              <div className="flex items-center gap-1.5 text-[11px] font-mono uppercase tracking-wider text-emerald-300">
                <Sparkles className="h-3.5 w-3.5" />
                What You Discovered
              </div>
              <p className="text-xs sm:text-sm text-slate-200 leading-relaxed">
                {problem.takeaway}
              </p>
            </div>
          )}

          {/* 1-Click Post-Solve Pulse */}
          <div className="rounded-xl border border-slate-800 bg-surface-0/80 p-3 space-y-2">
            <div className="flex items-center justify-between gap-2">
              <span className="text-xs text-slate-300 font-medium">
                Was this problem clear?
              </span>
              <div className="flex items-center gap-1.5">
                <button
                  type="button"
                  onClick={() => handlePulse(1)}
                  disabled={pulseChoice !== null}
                  aria-label="Yes, problem was clear"
                  className={`inline-flex items-center gap-1 rounded-lg border px-2.5 py-1 text-xs font-medium transition ${
                    pulseChoice === 1
                      ? "border-emerald-500/60 bg-emerald-500/15 text-emerald-300"
                      : "border-slate-700 bg-surface-1 hover:border-emerald-500/40 text-slate-300 disabled:opacity-50"
                  }`}
                >
                  <ThumbsUp className="h-3.5 w-3.5" />
                  Clear
                </button>
                <button
                  type="button"
                  onClick={() => handlePulse(-1)}
                  disabled={pulseChoice !== null}
                  aria-label="Problem felt confusing"
                  className={`inline-flex items-center gap-1 rounded-lg border px-2.5 py-1 text-xs font-medium transition ${
                    pulseChoice === -1
                      ? "border-amber-500/60 bg-amber-500/15 text-amber-300"
                      : "border-slate-700 bg-surface-1 hover:border-amber-500/40 text-slate-300 disabled:opacity-50"
                  }`}
                >
                  <ThumbsDown className="h-3.5 w-3.5" />
                  Confusing
                </button>
              </div>
            </div>
            {pulseError && <p role="alert" className="text-[11px] text-rose-400">{pulseError}</p>}
            {pulseChoice !== null && !pulseNoteSent && (
              <form onSubmit={handlePulseNoteSubmit} className="flex items-center gap-2 pt-1">
                <input
                  type="text"
                  maxLength={300}
                  value={pulseNote}
                  onChange={(e) => setPulseNote(e.target.value)}
                  placeholder="Thanks! Optional 1-line note on what helped or tripped you up…"
                  className="flex-1 rounded-lg border border-slate-700 bg-surface-1 px-2.5 py-1.5 text-xs text-slate-100 placeholder:text-slate-500 focus:border-emerald-500 focus:outline-none"
                />
                <button
                  type="submit"
                  disabled={!pulseNote.trim() || pulseSending}
                  className="rounded-lg border border-emerald-500/40 bg-emerald-500/15 hover:bg-emerald-500/25 disabled:opacity-50 px-2.5 py-1.5 text-xs font-medium text-emerald-300 transition shrink-0"
                >
                  Send
                </button>
              </form>
            )}
            {pulseNoteSent && (
              <p className="text-[11px] font-mono text-emerald-400">
                Note saved — thank you for helping sharpen Glassbox!
              </p>
            )}
          </div>

          {/* Peak-Moment Waitlist Capture */}
          {!alreadyJoined && (
            <div className="rounded-xl border border-sky-500/25 bg-sky-500/[0.05] p-3.5 space-y-2">
              <div className="flex items-center gap-1.5 text-xs font-medium text-sky-200">
                <Mail className="h-3.5 w-3.5 text-sky-400 shrink-0" />
                <span>Get notified when new circuits &amp; Pro labs drop</span>
              </div>
              {signupStatus === "success" || signupStatus === "duplicate" ? (
                <p className="text-[11px] font-mono text-emerald-400">
                  {signupStatus === "duplicate"
                    ? "You're already on the list — we'll email you when new labs ship."
                    : "You're in! We'll send new interpretability labs straight to your inbox."}
                </p>
              ) : (
                <form onSubmit={handleWaitlistSubmit} className="flex flex-col sm:flex-row items-stretch sm:items-center gap-2">
                  <input
                    type="email"
                    required
                    value={signupEmail}
                    onChange={(e) => setSignupEmail(e.target.value)}
                    placeholder="you@domain.com (zero spam)"
                    aria-label="Email for new lab notifications"
                    className="flex-1 rounded-lg border border-slate-700 bg-surface-1 px-2.5 py-1.5 text-xs text-slate-100 placeholder:text-slate-500 focus:border-sky-400 focus:outline-none"
                  />
                  <button
                    type="submit"
                    disabled={signupStatus === "submitting"}
                    className="rounded-lg border border-sky-500/40 bg-sky-500/15 hover:bg-sky-500/25 disabled:opacity-50 px-3 py-1.5 text-xs font-semibold text-sky-200 transition shrink-0"
                  >
                    {signupStatus === "submitting" ? "Saving..." : "Notify Me"}
                  </button>
                </form>
              )}
              {signupStatus === "error" && signupError && (
                <p className="text-[11px] text-rose-400">{signupError}</p>
              )}
            </div>
          )}

          {/* Proof-of-Solve receipt */}
          {proofReceipt && (
            <div className="rounded-xl border border-sky-500/30 bg-sky-500/[0.05] px-3.5 py-3 space-y-2">
              <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
                <span className="font-mono text-sky-300">Proof-of-Solve receipt · verifiable, no login needed</span>
                <span className="font-mono text-[11px] text-slate-400">
                  {proofReceipt.passedTests}/{proofReceipt.totalTests} tests · sha256:{proofReceipt.codeHash}
                </span>
              </div>
              <div className="flex flex-wrap items-center gap-2">
                <ProofShareButtons receipt={proofReceipt} size="xs" />
              </div>
            </div>
          )}

          {/* Actions */}
          <div className="flex flex-col sm:flex-row items-stretch sm:items-center gap-2 pt-1">
            <button
              type="button"
              onClick={copyCard}
              className="inline-flex items-center justify-center gap-1.5 rounded-xl border border-slate-700 bg-surface-2 hover:bg-surface-3 text-slate-100 px-3.5 py-2.5 text-xs font-medium transition"
            >
              {copied ? (
                <>
                  <Check className="h-3.5 w-3.5 text-emerald-400" />
                  Copied!
                </>
              ) : (
                <>
                  <Copy className="h-3.5 w-3.5" />
                  Copy Card
                </>
              )}
            </button>
            <a
              href={xShareUrl}
              target="_blank"
              rel="noopener noreferrer"
              className="inline-flex items-center justify-center gap-1.5 rounded-xl border border-slate-700 bg-surface-2 hover:bg-surface-3 text-slate-100 px-3.5 py-2.5 text-xs font-medium transition"
            >
              <ExternalLink className="h-3.5 w-3.5 text-sky-400" />
              Share on X
            </a>
            <button
              type="button"
              onClick={() => onNextProblem(nextProblem.id)}
              className="flex-1 inline-flex items-center justify-center gap-2 rounded-xl bg-emerald-500 hover:bg-emerald-400 text-slate-950 font-semibold px-4 py-2.5 text-xs sm:text-sm transition"
            >
              Next: #{nextProblem.id}
              <ArrowRight className="h-4 w-4" />
            </button>
          </div>
        </div>
      </div>
    </div>
  );
}
