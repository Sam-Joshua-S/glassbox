import React, { useEffect, useState } from "react";
import {
  Check,
  CheckCircle2,
  ChevronDown,
  ChevronRight,
  Code2,
  Copy,
  Download,
  Eye,
  Lightbulb,
  Loader2,
  Lock,
  Play,
  RotateCcw,
  Send,
  Sparkles,
  Volume2,
  VolumeX,
  X,
  XCircle,
} from "lucide-react";
import { FREE_PLAYABLE_PROBLEMS, PROBLEMS, getProblemById, type Problem, type ProblemDetails, type ProblemIndexEntry } from "../data/problems";
import { PROBLEM_DETAILS } from "../data/problemDetails";

function withDetails(entry: ProblemIndexEntry): Problem {
  const details: Partial<ProblemDetails> = PROBLEM_DETAILS[entry.id] ?? {};
  return { ...details, ...entry, description: details.description ?? "" };
}
import {
  usePyodideRunner,
  type ExecutionResult,
} from "../worker/usePyodideRunner";
import {
  AttentionHeatmap,
  AttributionGraphView,
  AttributionView,
  LogitLensStrip,
} from "../components/Visualizers";
import { AppLink } from "../components/AppLink";
import { AcceptedModal } from "../components/AcceptedModal";
import { trackEvent } from "../lib/telemetry";
import { signInWithGitHub } from "../lib/authClient";
import { buildSolveShareText, downloadSolveCardSvg } from "../lib/solveShare";
import { ProofShareButtons, useProofReceipt } from "../components/ProofShareButtons";
import { loadProofSnapshot, saveProofSnapshot, type CreateReceiptInput } from "../lib/proofOfSolve";
import { toExpertStarter } from "../lib/expertMode";
import { extractMetrics, REFERENCE_RUNTIME_MS } from "../lib/benchmark";
import { getPredictionQuestion } from "../data/predictions";
import { PredictBeforeRunCard, type PredictionConfidence } from "../components/PredictBeforeRunCard";
import { GuestReferenceDemo } from "../components/GuestReferenceDemo";

function getSameTrackGuestLab(problem: Problem): ProblemIndexEntry {
  const inTrack = FREE_PLAYABLE_PROBLEMS.filter((p) => p.track === problem.track);
  const prior = inTrack.filter((p) => p.id < problem.id);
  if (prior.length > 0) return prior[prior.length - 1];
  if (inTrack.length > 0) return inTrack[0];
  return FREE_PLAYABLE_PROBLEMS[0];
}

function AccountUnlockGate({
  problem,
  onNavigate,
  onOpenAuth,
}: {
  problem: Problem;
  onNavigate: (path: string) => void;
  onOpenAuth?: (mode?: "signin" | "signup") => void;
}) {
  const [githubLoading, setGithubLoading] = useState(false);
  const [authError, setAuthError] = useState<string | null>(null);
  const guestFallback = getSameTrackGuestLab(problem);

  useEffect(() => {
    trackEvent("pro_gate_hit", {
      pagePath: `/workbench/${problem.id}`,
      problemId: problem.id,
      metadata: {
        track: problem.track,
        difficulty: problem.difficulty,
        fallback_id: guestFallback.id,
      },
    });
  }, [problem.id, problem.track, problem.difficulty, guestFallback.id]);

  useEffect(() => {
    const onPageShow = (e: PageTransitionEvent) => {
      if (e.persisted) setGithubLoading(false);
    };
    window.addEventListener("pageshow", onPageShow);
    return () => window.removeEventListener("pageshow", onPageShow);
  }, []);

  const handleGitHub = async () => {
    if (githubLoading) return;
    setGithubLoading(true);
    setAuthError(null);
    trackEvent("auth_start", {
      pagePath: `/workbench/${problem.id}`,
      problemId: problem.id,
      metadata: { provider: "github", source: "gate" },
    });
    const res = await signInWithGitHub();
    if (!res.ok) {
      setGithubLoading(false);
      setAuthError(res.error);
    }
  };

  const handleEmailAuth = () => {
    trackEvent("auth_start", {
      pagePath: `/workbench/${problem.id}`,
      problemId: problem.id,
      metadata: { provider: "email", source: "gate" },
    });
    onOpenAuth?.("signup");
  };

  const starterPreview = (problem.starterCode || "")
    .trim()
    .split("\n")
    .slice(0, 14)
    .join("\n");
  const firstExample = problem.examples && problem.examples.length > 0 ? problem.examples[0] : null;

  return (
    <div className="py-10 max-w-2xl mx-auto">
      <div className="rounded-2xl border border-emerald-500/35 bg-surface-1 p-7 sm:p-8 space-y-5">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="inline-flex items-center gap-2 rounded-full border border-emerald-500/30 bg-emerald-500/10 px-3 py-1 text-xs font-mono text-emerald-300">
            <Sparkles className="h-3.5 w-3.5" />
            FREE ACCOUNT LAB · #{problem.id} · {problem.track} · {problem.difficulty}
          </div>
          <span className="text-xs font-mono text-slate-400">
            +{problem.xpReward} XP
          </span>
        </div>

        <h1 className="text-2xl font-bold text-slate-50">{problem.title}</h1>

        <GuestReferenceDemo problem={problem} />


        <div className="text-sm text-slate-300 leading-relaxed whitespace-pre-line">
          {problem.description}
        </div>

        {problem.signature && (
          <div className="rounded-lg border border-slate-800 bg-surface-0 px-3.5 py-2.5 font-mono text-xs text-sky-300 overflow-x-auto">
            {problem.signature}
          </div>
        )}

        <div className="flex flex-wrap items-center gap-2">
          {problem.concept && (
            <div className="inline-flex items-center gap-2 rounded-md border border-slate-800 bg-surface-0 px-3 py-1 text-xs font-mono text-slate-300">
              <span className="text-slate-500">Concept:</span> {problem.concept}
            </div>
          )}
        </div>

        {problem.modelCard && (
          <div className="rounded-lg border border-slate-800 bg-surface-0 p-3.5 space-y-2">
            <div className="flex items-center justify-between text-xs font-mono">
              <span className="text-slate-400">MICRO-TRANSFORMER</span>
              <span className="text-emerald-300">{problem.modelCard.name}</span>
            </div>
            <div className="grid grid-cols-4 gap-2 text-center font-mono text-xs">
              <div className="rounded bg-surface-1 py-1.5 border border-slate-800/80">
                <div className="text-[10px] text-slate-500">LAYERS</div>
                <div className="text-slate-200">{problem.modelCard.nLayers}</div>
              </div>
              <div className="rounded bg-surface-1 py-1.5 border border-slate-800/80">
                <div className="text-[10px] text-slate-500">HEADS</div>
                <div className="text-slate-200">{problem.modelCard.nHeads}</div>
              </div>
              <div className="rounded bg-surface-1 py-1.5 border border-slate-800/80">
                <div className="text-[10px] text-slate-500">D_MODEL</div>
                <div className="text-slate-200">{problem.modelCard.dModel}</div>
              </div>
              <div className="rounded bg-surface-1 py-1.5 border border-slate-800/80">
                <div className="text-[10px] text-slate-500">VOCAB</div>
                <div className="text-slate-200">{problem.modelCard.vocabSize}</div>
              </div>
            </div>
            <div className="text-[11px] font-mono text-slate-400 truncate">
              Prompt: <span className="text-slate-200">{problem.modelCard.samplePrompt}</span>
            </div>
          </div>
        )}

        {firstExample && (
          <div className="rounded-lg border border-slate-800 bg-surface-0 p-3 space-y-1.5 text-xs font-mono">
            <div className="text-[10px] uppercase tracking-wider text-slate-500">Example</div>
            <div>
              <span className="text-slate-500">In: </span>
              <span className="text-slate-200">{firstExample.input}</span>
            </div>
            <div>
              <span className="text-slate-500">Out: </span>
              <span className="text-emerald-300">{firstExample.output}</span>
            </div>
            {firstExample.explanation && (
              <p className="text-slate-400 font-sans pt-0.5 leading-relaxed">
                {firstExample.explanation}
              </p>
            )}
          </div>
        )}

        <div className="rounded-lg border border-slate-800 bg-surface-0 px-4 py-3 text-xs font-mono text-slate-400">
          Grader: <span className="text-slate-200">{problem.graderSummary}</span>
        </div>

        {starterPreview && (
          <div className="rounded-xl border border-slate-800 bg-surface-0 overflow-hidden">
            <div className="flex items-center justify-between border-b border-slate-800 px-3.5 py-2 text-[11px] font-mono text-slate-400">
              <span className="inline-flex items-center gap-1.5">
                <Code2 className="h-3.5 w-3.5 text-emerald-400" />
                starter.py · read-only preview
              </span>
              <span className="text-slate-500">Sign in to run &amp; grade in browser</span>
            </div>
            <pre className="p-3.5 text-xs font-mono text-slate-300 overflow-x-auto leading-relaxed max-h-52">
              <code>{starterPreview}</code>
            </pre>
          </div>
        )}

        <div className="rounded-xl border border-emerald-500/20 bg-emerald-500/[0.05] px-4 py-3 text-xs text-slate-300">
          <strong className="text-emerald-300">Unlock free in 1 click:</strong> Continue with GitHub or email to unlock all 13 advanced labs (#08, #09, #11–#13, #15, #16, #22–#24, #26–#28) immediately, return right to Lab #{problem.id}, and sync your XP &amp; streaks across devices.
        </div>

        {authError && (
          <div
            role="alert"
            className="rounded-lg border border-rose-500/35 bg-rose-500/10 px-3.5 py-2.5 text-xs text-rose-200 leading-relaxed"
          >
            {authError}
          </div>
        )}

        <div className="flex flex-wrap items-center gap-3 pt-1">
          <button
            type="button"
            onClick={handleGitHub}
            disabled={githubLoading}
            className="inline-flex items-center justify-center gap-2 rounded-lg bg-slate-100 hover:bg-white disabled:opacity-60 disabled:cursor-not-allowed text-slate-950 font-semibold px-5 py-2.5 text-sm transition shadow-sm"
          >
            {githubLoading ? (
              <Loader2 className="h-4 w-4 animate-spin" />
            ) : (
              <svg className="h-4 w-4" viewBox="0 0 24 24" fill="currentColor" aria-hidden="true">
                <path d="M12 .5C5.65.5.5 5.65.5 12c0 5.08 3.29 9.39 7.86 10.91.58.1.79-.25.79-.56 0-.28-.01-1.02-.02-2-3.2.7-3.87-1.54-3.87-1.54-.52-1.33-1.28-1.68-1.28-1.68-1.04-.71.08-.7.08-.7 1.15.08 1.76 1.18 1.76 1.18 1.03 1.76 2.69 1.25 3.35.96.1-.75.4-1.25.73-1.54-2.55-.29-5.24-1.28-5.24-5.69 0-1.26.45-2.29 1.18-3.1-.12-.29-.51-1.46.11-3.05 0 0 .96-.31 3.15 1.18a10.9 10.9 0 0 1 5.74 0c2.19-1.49 3.15-1.18 3.15-1.18.62 1.59.23 2.76.11 3.05.74.81 1.18 1.84 1.18 3.1 0 4.42-2.69 5.39-5.26 5.68.41.36.78 1.06.78 2.14 0 1.54-.01 2.79-.01 3.17 0 .31.21.67.8.56A11.51 11.51 0 0 0 23.5 12C23.5 5.65 18.35.5 12 .5z" />
              </svg>
            )}
            {githubLoading ? "Redirecting to GitHub…" : "Continue with GitHub"}
          </button>
          <button
            type="button"
            onClick={handleEmailAuth}
            className="rounded-lg bg-emerald-500 hover:bg-emerald-400 text-slate-950 font-semibold px-4 py-2.5 text-sm transition"
          >
            Use Email / Magic Link
          </button>
        </div>

        <div className="flex flex-wrap items-center justify-between gap-3 pt-2 border-t border-slate-800/80">
          <div className="space-y-0.5">
            <div className="text-[11px] font-mono uppercase tracking-wider text-slate-400">
              Want to code right now without signing in?
            </div>
            <div className="text-xs text-slate-300">
              Try the instant guest-free <span className="text-emerald-300 font-medium">{guestFallback.track}</span> lab:{" "}
              <span className="text-slate-100 font-medium">#{guestFallback.id} {guestFallback.title}</span>
            </div>
          </div>
          <div className="flex flex-wrap items-center gap-3">
            <AppLink
              href={`/workbench/${guestFallback.id}`}
              onNavigate={onNavigate}
              className="rounded-lg border border-slate-700 bg-surface-2 hover:bg-surface-3 text-slate-100 font-medium px-3.5 py-2 text-xs transition"
            >
              Run Free Lab #{guestFallback.id} →
            </AppLink>
            <AppLink
              href="/problems"
              onNavigate={onNavigate}
              className="text-xs font-mono text-slate-400 hover:text-slate-200"
            >
              All {PROBLEMS.length} Labs
            </AppLink>
          </div>
        </div>
      </div>
    </div>
  );
}
import {
  dismissExpertSuggestion,
  getDailyChallenge,
  playAcceptedChime,
  recordPrediction,
  setExpertMode,
  shouldSuggestExpertMode,
  type ProgressState,
  type SolveOutcome,
} from "../lib/progress";
import type { PlanCheckoutKey } from "../config/billing";

const API_SNIPPETS_BY_ID: Record<string, string[]> = {
  "01": ["model.unembed(resid_vec)", "model.id_to_token[int(i)]", "np.argsort(-probs)[:top_k]"],
  "02": ["_, cache = model.run_with_cache(tokens)", 'cache["resid_post", lyr][-1]', "model.token_to_id[target_token]"],
  "03": ["_, cache = model.run_with_cache(tokens)", 'cache["pattern", lyr]', "pat[h, pos, pos - 1]"],
  "04": ["_, cache = model.run_with_cache(tokens)", 'cache["result", lyr][-1, h]', "model.W_U[:, tok_id]"],
  "05": ["_, cache = model.run_with_cache(tokens)", 'cache["pattern", lyr]', "model.to_tokens(tokens)"],
  "06": ["model.run_with_cache(prompt)", 'model.run_with_hooks(prompt, fwd_hooks=[(("result", lyr), hook)])'],
  "07": ["model.run_with_cache(clean_tokens)", 'cache["z", lyr]', 'model.run_with_hooks(corrupted, fwd_hooks=[(("z", lyr), hook)])'],
};

const DEFAULT_API_SNIPPETS = [
  "_, cache = model.run_with_cache(tokens)",
  'cache["resid_post", lyr]',
  'cache["pattern", lyr]',
  "model.unembed(vec)",
];

function getWarmupProgress(workerState: string, statusMessage: string): number {
  if (workerState === "ready" || workerState === "running") return 100;
  if (workerState === "loading") {
    const m = statusMessage.toLowerCase();
    if (m.includes("mounting")) return 88;
    if (m.includes("numpy")) return 62;
    return 30;
  }
  return 0;
}

const DRAFT_PREFIX = "glassbox_draft_v1_";
const QUICKSTART_DISMISSED_KEY = "glassbox_quickstart_dismissed_v1";

type BottomTab = "tests" | "graph" | "attention" | "lens" | "attribution";

export function WorkbenchPage({
  problemId,
  progress,
  isSignedIn = false,
  onSelectProblem,
  onNavigate,
  onRecordAttempt,
  onRecordSolve,
  onToggleSound,
  onOpenCheckout,
  onOpenAuth,
  onUpdateProgress,
}: {
  problemId: string;
  progress: ProgressState;
  isSignedIn?: boolean;
  onSelectProblem: (id: string) => void;
  onNavigate: (path: string) => void;
  onRecordAttempt: (problemId: string) => void;
  onRecordSolve: (problem: Problem, runtimeMs: number, hintsUsed: number, expertSolve?: boolean) => SolveOutcome;
  onToggleSound: () => void;
  onOpenCheckout: (plan: PlanCheckoutKey, problemTitle?: string) => void;
  onOpenAuth?: (mode?: "signin" | "signup") => void;
  onUpdateProgress?: (next: ProgressState) => void;
}) {
  const requestedMeta = getProblemById(problemId);
  const requested: Problem | undefined = requestedMeta ? withDetails(requestedMeta) : undefined;

  if (!requested) {
    return (
      <div className="py-16 max-w-xl mx-auto text-center space-y-5">
        <div className="inline-flex items-center gap-2 rounded-full border border-slate-700 bg-surface-1 px-3 py-1 text-xs font-mono text-slate-400">
          404 · LAB NOT FOUND
        </div>
        <h1 className="text-2xl font-bold text-slate-50">Challenge #{problemId} not found</h1>
        <p className="text-sm text-slate-400">
          That problem ID isn&apos;t in the Glassbox catalog. Pick any of our 28 interactive mechanistic interpretability labs below.
        </p>
        <div className="flex flex-wrap items-center justify-center gap-3 pt-2">
          <AppLink
            href="/workbench/01"
            onNavigate={onNavigate}
            className="rounded-lg bg-emerald-500 hover:bg-emerald-400 text-slate-950 font-semibold px-5 py-2.5 text-sm transition"
          >
            Start Lab #01
          </AppLink>
          <AppLink
            href="/problems"
            onNavigate={onNavigate}
            className="rounded-lg border border-slate-700 bg-surface-2 hover:bg-surface-3 text-slate-100 font-medium px-4 py-2.5 text-sm transition"
          >
            Browse All {PROBLEMS.length} Problems
          </AppLink>
        </div>
      </div>
    );
  }

  // Smart Unlock Gate: 13 advanced labs unlock 100% free with a Glassbox account
  if (requested.tier === "pro" && !isSignedIn) {
    return (
      <AccountUnlockGate
        problem={requested}
        onNavigate={onNavigate}
        onOpenAuth={onOpenAuth}
      />
    );
  }

  return (
    <WorkbenchInner
      key={requested.id}
      problem={requested}
      progress={progress}
      isSignedIn={isSignedIn}
      onSelectProblem={onSelectProblem}
      onNavigate={onNavigate}
      onRecordAttempt={onRecordAttempt}
      onRecordSolve={onRecordSolve}
      onToggleSound={onToggleSound}
      onOpenCheckout={onOpenCheckout}
      onUpdateProgress={onUpdateProgress}
    />
  );
}

function WorkbenchInner({
  problem,
  progress,
  isSignedIn,
  onSelectProblem,
  onNavigate,
  onRecordAttempt,
  onRecordSolve,
  onToggleSound,
  onOpenCheckout,
  onUpdateProgress,
}: {
  problem: Problem;
  progress: ProgressState;
  isSignedIn: boolean;
  onSelectProblem: (id: string) => void;
  onNavigate: (path: string) => void;
  onRecordAttempt: (problemId: string) => void;
  onRecordSolve: (problem: Problem, runtimeMs: number, hintsUsed: number, expertSolve?: boolean) => SolveOutcome;
  onToggleSound: () => void;
  onOpenCheckout: (plan: PlanCheckoutKey, problemTitle?: string) => void;
  onUpdateProgress?: (next: ProgressState) => void;
}) {
  const solvedIds = Object.keys(progress.solved);
  const isSolved = solvedIds.includes(problem.id);
  const daily = getDailyChallenge();
  const isDailyToday = daily.problem.id === problem.id;

  const expertMode = progress.expertMode === true;
  const normalStarter = problem.starterCode ?? "";
  const expertStarter = toExpertStarter(normalStarter);
  const activeStarter = expertMode ? expertStarter : normalStarter;

  const [code, setCode] = useState<string>(() => {
    const saved = localStorage.getItem(DRAFT_PREFIX + problem.id);
    if (saved !== null && saved !== normalStarter && saved !== expertStarter) return saved;
    return progress.expertMode ? expertStarter : normalStarter;
  });
  const [hintsRevealed, setHintsRevealed] = useState(0);
  const [showRef, setShowRef] = useState(false);
  const [result, setResult] = useState<ExecutionResult | null>(null);
  const [activeRunMode, setActiveRunMode] = useState<"run" | "submit" | null>(null);
  const [bottomTab, setBottomTab] = useState<BottomTab>("tests");
  const [copiedCard, setCopiedCard] = useState(false);
  const [copiedSnippet, setCopiedSnippet] = useState<string | null>(null);
  const [quickstartDismissed, setQuickstartDismissed] = useState<boolean>(() => {
    try {
      return localStorage.getItem(QUICKSTART_DISMISSED_KEY) === "1";
    } catch {
      return false;
    }
  });
  const [expertHintsUnlocked, setExpertHintsUnlocked] = useState(false);
  const [predictionSkipped, setPredictionSkipped] = useState(false);
  const [predictionDismissed, setPredictionDismissed] = useState(false);
  const [runCount, setRunCount] = useState(0);
  const [acceptedOutcome, setAcceptedOutcome] = useState<{
    outcome: SolveOutcome;
    runtimeMs: number;
  } | null>(null);

  const { workerState, statusMessage, warmup, execute } = usePyodideRunner();

  useEffect(() => {
    warmup();
  }, [warmup]);

  useEffect(() => {
    const saved = localStorage.getItem(DRAFT_PREFIX + problem.id);
    setCode(
      saved !== null && saved !== normalStarter && saved !== expertStarter ? saved : activeStarter
    );
    setResult(null);
    setRunCount(0);
    setPredictionSkipped(false);
    setPredictionDismissed(false);
    setExpertHintsUnlocked(false);
    setHintsRevealed(0);
    setShowRef(false);
    setBottomTab("tests");
    setAcceptedOutcome(null);
    trackEvent("problem_open", {
      pagePath: `/workbench/${problem.id}`,
      problemId: problem.id,
      metadata: { track: problem.track, difficulty: problem.difficulty },
    });
  }, [problem.id, problem.starterCode, problem.track, problem.difficulty]);

  const handleCodeChange = (next: string) => {
    setCode(next);
    localStorage.setItem(DRAFT_PREFIX + problem.id, next);
  };

  const handleKeyDown = (e: React.KeyboardEvent<HTMLTextAreaElement>) => {
    if ((e.metaKey || e.ctrlKey) && e.key === "Enter") {
      e.preventDefault();
      if (!isBusy) {
        void handleRun(e.shiftKey ? "submit" : "run");
      }
      return;
    }
    if (e.key === "Tab") {
      e.preventDefault();
      const el = e.currentTarget;
      const start = el.selectionStart;
      const end = el.selectionEnd;
      const next = code.slice(0, start) + "    " + code.slice(end);
      handleCodeChange(next);
      requestAnimationFrame(() => {
        el.selectionStart = el.selectionEnd = start + 4;
      });
    }
  };

  const dismissQuickstart = () => {
    setQuickstartDismissed(true);
    try {
      localStorage.setItem(QUICKSTART_DISMISSED_KEY, "1");
    } catch {
      // ignore storage restrictions
    }
  };

  const handleRun = async (mode: "run" | "submit") => {
    if (activeRunMode !== null) return;
    setActiveRunMode(mode);
    setBottomTab("tests");
    let res: ExecutionResult;
    let autoPromoted = false;
    let runVisiblePassed: boolean | null = null;
    try {
      res = await execute(problem.id, code, mode);
      // Run -> Submit auto-promotion: "Run" only grades visible tests. If every
      // visible test passed cleanly, immediately grade the full suite (hidden
      // tests included) so a correct solution earns Accepted without a second click.
      const visibleClean =
        mode === "run" &&
        res.passed &&
        !res.error &&
        res.tests.length > 0 &&
        res.tests.every((t) => t.passed);
      if (mode === "run") runVisiblePassed = visibleClean;
      if (visibleClean) {
        setActiveRunMode("submit");
        const full = await execute(problem.id, code, "submit");
        autoPromoted = true;
        res = full;
      }
    } finally {
      setActiveRunMode(null);
    }
    setResult(res);
    setRunCount((c) => c + 1);
    const gradedFully = mode === "submit" || autoPromoted;
    trackEvent("code_run", {
      pagePath: `/workbench/${problem.id}`,
      problemId: problem.id,
      metadata: {
        mode,
        passed: res.passed,
        runtime_ms: Math.round(res.runtime_ms),
        ...(mode === "run" ? { visible_passed: runVisiblePassed, auto_promoted: autoPromoted } : {}),
        ...(autoPromoted ? { full_passed: res.passed } : {}),
      },
    });
    if (gradedFully) {
      if (res.passed && !res.error) {
        const outcome = onRecordSolve(problem, Math.round(res.runtime_ms), hintsRevealed, expertMode);
        trackEvent("problem_accepted", {
          pagePath: `/workbench/${problem.id}`,
          problemId: problem.id,
          metadata: {
            hints_used: hintsRevealed,
            runtime_ms: Math.round(res.runtime_ms),
            xp_gained: outcome.xpBreakdown.total, first_solve: outcome.xpBreakdown.total > 0,
            via: autoPromoted ? "run_auto_submit" : "submit",
          },
        });
        playAcceptedChime(progress.soundEnabled);
        const totalTests = res.tests.length;
        saveProofSnapshot(problem.id, {
          code,
          passedTests: res.tests.filter((t) => t.passed).length,
          totalTests,
          runtimeMs: Math.round(res.runtime_ms * 10) / 10,
          expertMode: Boolean(expertMode),
          hintsUsed: hintsRevealed,
          solvedAt: outcome.state.solved[problem.id]?.solvedAt ?? new Date().toISOString(),
        });
        setAcceptedOutcome({ outcome, runtimeMs: Math.round(res.runtime_ms) });
      } else {
        onRecordAttempt(problem.id);
      }
    }
  };

  const handleReset = () => {
    const starter = activeStarter;
    setCode(starter);
    localStorage.removeItem(DRAFT_PREFIX + problem.id);
  };

  const handleLoadRef = () => {
    if (!problem.referenceSolution) return;
    handleCodeChange(problem.referenceSolution);
  };

  const solvedRecord = progress.solved[problem.id];

  // Proof-of-Solve receipt inputs: prefer the live accepted result, then the stored
  // snapshot from the accepting submission, then the saved draft (legacy solves).
  const proofSnapshot = isSolved || (result?.passed ?? false) ? loadProofSnapshot(problem.id) : null;
  const proofResultPassed = Boolean(result && result.passed && !result.error && result.mode === "submit" && result.tests.length > 0);
  const proofInput: CreateReceiptInput | null = (() => {
    if (proofResultPassed && result) {
      return {
        problemId: problem.id,
        problemTitle: problem.title,
        code,
        passedTests: result.tests.filter((t) => t.passed).length,
        totalTests: result.tests.length,
        runtimeMs: result.runtime_ms,
        expertMode: Boolean(solvedRecord?.expertSolve ?? expertMode),
        hintsUsed: hintsRevealed,
        solvedAt: solvedRecord?.solvedAt ?? new Date().toISOString(),
      };
    }
    if (!solvedRecord) return null;
    if (proofSnapshot) {
      return {
        problemId: problem.id,
        problemTitle: problem.title,
        code: proofSnapshot.code,
        passedTests: proofSnapshot.passedTests,
        totalTests: proofSnapshot.totalTests,
        runtimeMs: proofSnapshot.runtimeMs || solvedRecord.bestRuntimeMs,
        expertMode: Boolean(proofSnapshot.expertMode),
        hintsUsed: proofSnapshot.hintsUsed,
        solvedAt: proofSnapshot.solvedAt || solvedRecord.solvedAt,
      };
    }
    return null;
  })();
  const proofReceipt = useProofReceipt(proofInput);
  const shareRuntimeMs = result?.runtime_ms ?? solvedRecord?.bestRuntimeMs ?? 0;
  const shareHintsUsed = result ? hintsRevealed : (solvedRecord?.hintsUsed ?? hintsRevealed);
  const shareUnaided = shareHintsUsed === 0 && !showRef;

  const handleCopySolvedCard = async () => {
    const cardText = buildSolveShareText({
      problem,
      runtimeMs: shareRuntimeMs,
      unaided: shareUnaided,
      hintsUsed: shareHintsUsed,
      expertSolve: Boolean(solvedRecord?.expertSolve),
    });
    try {
      await navigator.clipboard.writeText(cardText);
      setCopiedCard(true);
      setTimeout(() => setCopiedCard(false), 2200);
    } catch {
      // ignore clipboard restrictions
    }
  };

  const handleDownloadSolveCard = () => {
    downloadSolveCardSvg({
      problem,
      runtimeMs: shareRuntimeMs,
      unaided: shareUnaided,
      hintsUsed: shareHintsUsed,
      expertSolve: Boolean(solvedRecord?.expertSolve),
    });
  };

  const isBusy = activeRunMode !== null;
  const isCodeEdited =
    code.trim() !== normalStarter.trim() && code.trim() !== expertStarter.trim();

  const canUpdateProgress = Boolean(onUpdateProgress);
  const handleToggleExpert = () => {
    if (!onUpdateProgress) return;
    const nextEnabled = !expertMode;
    onUpdateProgress(setExpertMode(progress, nextEnabled));
    const untouched =
      code.trim() === normalStarter.trim() || code.trim() === expertStarter.trim() || code.trim() === "";
    if (untouched) {
      setCode(nextEnabled ? expertStarter : normalStarter);
      localStorage.removeItem(DRAFT_PREFIX + problem.id);
    }
    if (!nextEnabled) setExpertHintsUnlocked(false);
    trackEvent("expert_mode_toggle", {
      pagePath: `/workbench/${problem.id}`,
      problemId: problem.id,
      metadata: { enabled: nextEnabled },
    });
  };

  const predictionQuestion = getPredictionQuestion(problem.id);
  const savedPrediction = progress.predictions?.[problem.id];
  // Lab #01 stays zero-friction for first-time visitors: no Predict-Before-Run gate.
  const showPredictionCard =
    problem.id !== "01" &&
    Boolean(predictionQuestion) &&
    !predictionSkipped &&
    !predictionDismissed &&
    (Boolean(savedPrediction) ? runCount > 0 : runCount === 0);

  const handlePredictionAnswer = (chosenIndex: number, confidence: PredictionConfidence) => {
    if (!predictionQuestion || !onUpdateProgress) return;
    const correct = chosenIndex === predictionQuestion.correctIndex;
    onUpdateProgress(recordPrediction(progress, problem.id, { correct, confidence, chosenIndex }));
    trackEvent("prediction_answered", {
      pagePath: `/workbench/${problem.id}`,
      problemId: problem.id,
      metadata: { correct, confidence },
    });
  };

  const suggestExpert = shouldSuggestExpertMode(progress) && canUpdateProgress;
  const hintsCollapsed = expertMode && !expertHintsUnlocked && hintsRevealed === 0;
  const visiblePassed = Boolean(result?.passed);
  const lineCount = Math.max(12, code.split("\n").length);
  const ladder = problem.hintLadder ?? [];
  const warmupPct = getWarmupProgress(workerState, statusMessage);
  const apiSnippets = API_SNIPPETS_BY_ID[problem.id] ?? DEFAULT_API_SNIPPETS;
  const isStarterStubError = Boolean(result && !result.passed && result.error?.includes("NotImplementedError"));

  const handleCopySnippet = async (snippet: string) => {
    try {
      await navigator.clipboard.writeText(snippet);
      setCopiedSnippet(snippet);
      setTimeout(() => setCopiedSnippet((cur) => (cur === snippet ? null : cur)), 1600);
    } catch {
      // ignore clipboard restrictions
    }
  };

  return (
    <div className="py-4 space-y-4">
      {/* Top Action Bar */}
      <div className="rounded-xl border border-slate-800 bg-surface-1 px-4 py-3 flex flex-wrap items-center justify-between gap-3">
        <div className="flex flex-wrap items-center gap-2.5">
          <select
            value={problem.id}
            onChange={(e) => onSelectProblem(e.target.value)}
            aria-label="Select challenge"
            className="rounded-lg border border-slate-700 bg-surface-0 px-3 py-1.5 text-sm font-medium text-slate-100 focus:outline-none focus:border-emerald-500"
          >
            {isSignedIn ? (
              PROBLEMS.map((p) => (
                <option key={p.id} value={p.id}>
                  #{p.id} {p.title} {solvedIds.includes(p.id) ? "✓" : ""}
                </option>
              ))
            ) : (
              <>
                <optgroup label="Instant Guest Labs (15)">
                  {FREE_PLAYABLE_PROBLEMS.map((p) => (
                    <option key={p.id} value={p.id}>
                      #{p.id} {p.title} {solvedIds.includes(p.id) ? "✓" : ""}
                    </option>
                  ))}
                </optgroup>
                <optgroup label="Free Account Labs (13)">
                  {PROBLEMS.filter((p) => p.tier === "pro").map((p) => (
                    <option key={p.id} value={p.id}>
                      🔒 #{p.id} {p.title} {solvedIds.includes(p.id) ? "✓" : ""}
                    </option>
                  ))}
                </optgroup>
              </>
            )}
          </select>

          <span
            className={`font-mono text-xs px-2 py-0.5 rounded-full border ${
              problem.difficulty === "Easy"
                ? "border-emerald-500/30 bg-emerald-500/10 text-emerald-300"
                : "border-amber-500/30 bg-amber-500/10 text-amber-300"
            }`}
          >
            {problem.difficulty}
          </span>

          <span className="font-mono text-xs px-2 py-0.5 rounded-full border border-slate-700 bg-surface-0 text-slate-300">
            +{problem.xpReward} XP
          </span>

          {isDailyToday && (
            <span className="font-mono text-[11px] px-2 py-0.5 rounded-full border border-amber-500/40 bg-amber-500/15 text-amber-300 font-semibold">
              DAILY +50 XP
            </span>
          )}

          {isSolved && (
            <span className="inline-flex items-center gap-1 text-xs font-mono text-emerald-400">
              <CheckCircle2 className="h-3.5 w-3.5" /> Solved
            </span>
          )}

          <div className="flex items-center gap-2 text-xs font-mono text-slate-400 sm:pl-2 sm:border-l sm:border-slate-800">
            <span
              className={`h-2 w-2 rounded-full shrink-0 ${
                workerState === "ready"
                  ? "bg-emerald-400"
                  : workerState === "loading" || workerState === "running"
                  ? "bg-amber-400 animate-pulse"
                  : workerState === "error"
                  ? "bg-rose-400"
                  : "bg-slate-500"
              }`}
            />
            <span className="truncate max-w-[210px]">{statusMessage}</span>
            {workerState === "loading" && (
              <span
                aria-hidden="true"
                className="hidden sm:inline-block w-14 h-1.5 rounded-full bg-slate-800 overflow-hidden"
              >
                <span
                  className="block h-full bg-amber-400 transition-all duration-500"
                  style={{ width: `${warmupPct}%` }}
                />
              </span>
            )}
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          {canUpdateProgress && (
            <button
              type="button"
              onClick={handleToggleExpert}
              aria-pressed={expertMode}
              title={
                expertMode
                  ? "Expert Mode on: signature-only starter, hints collapsed. Click to turn off."
                  : "Expert Mode: strip step comments, collapse hints, hide editorial loading"
              }
              className={`inline-flex items-center gap-1.5 rounded-full border px-3 py-1.5 text-xs font-mono transition ${
                expertMode
                  ? "border-violet-400/60 bg-violet-500/20 text-violet-200"
                  : "border-slate-700 bg-surface-0 text-slate-300 hover:border-violet-400/40 hover:text-violet-200"
              }`}
            >
              <span
                aria-hidden="true"
                className={`h-1.5 w-1.5 rounded-full ${expertMode ? "bg-violet-300" : "bg-slate-500"}`}
              />
              Expert Mode{expertMode ? ": On" : ""}
            </button>
          )}

          <button
            type="button"
            onClick={onToggleSound}
            title={progress.soundEnabled ? "Mute Accepted chime" : "Enable Accepted chime"}
            aria-label={progress.soundEnabled ? "Mute Accepted chime" : "Enable Accepted chime"}
            className="rounded-lg border border-slate-700 bg-surface-0 hover:bg-surface-2 text-slate-300 p-2 transition"
          >
            {progress.soundEnabled ? (
              <Volume2 className="h-3.5 w-3.5 text-emerald-400" />
            ) : (
              <VolumeX className="h-3.5 w-3.5 text-slate-500" />
            )}
          </button>

          {isSolved && (
            <div className="inline-flex items-center gap-1.5">
              <button
                type="button"
                onClick={handleCopySolvedCard}
                className="inline-flex items-center gap-1.5 rounded-lg border border-emerald-500/40 bg-emerald-500/10 hover:bg-emerald-500/20 text-emerald-300 px-3 py-1.5 text-xs font-medium transition"
              >
                {copiedCard ? <Check className="h-3.5 w-3.5" /> : <Copy className="h-3.5 w-3.5" />}
                {copiedCard ? "Copied!" : "Copy Share Text"}
              </button>
              <button
                type="button"
                onClick={handleDownloadSolveCard}
                title="Download dark-mode SVG solve proof card"
                className="inline-flex items-center gap-1.5 rounded-lg border border-slate-700 bg-surface-0 hover:border-emerald-500/40 hover:text-emerald-300 text-slate-200 px-2.5 py-1.5 text-xs font-medium transition"
              >
                <Download className="h-3.5 w-3.5" />
                SVG Card
              </button>
              {proofReceipt && <ProofShareButtons receipt={proofReceipt} />}
            </div>
          )}

          <button
            type="button"
            disabled={isBusy}
            onClick={() => handleRun("run")}
            title="Run visible tests (⌘/Ctrl + Enter). If they all pass, full grading runs automatically — queues automatically if Python is still warming up"
            className="inline-flex items-center gap-1.5 rounded-lg border border-slate-700 bg-surface-2 hover:bg-surface-3 disabled:opacity-50 text-slate-100 px-3.5 py-1.5 text-xs font-medium transition"
          >
            {activeRunMode === "run" ? (
              <Loader2 className="h-3.5 w-3.5 animate-spin" />
            ) : (
              <Play className="h-3.5 w-3.5" />
            )}
            {activeRunMode === "run"
              ? workerState === "loading"
                ? "Starting Python…"
                : "Running…"
              : "Run Visible"}
            <kbd className="hidden sm:inline rounded bg-surface-0/80 border border-slate-700/80 px-1 py-0.5 text-[10px] font-mono text-slate-400">
              ⌘↵
            </kbd>
          </button>

          <button
            type="button"
            disabled={isBusy}
            onClick={() => handleRun("submit")}
            title="Submit for hidden tests & XP (⌘/Ctrl + Shift + Enter)"
            className="inline-flex items-center gap-1.5 rounded-lg bg-emerald-500 hover:bg-emerald-400 disabled:opacity-50 text-slate-950 font-semibold px-4 py-1.5 text-xs transition"
          >
            {activeRunMode === "submit" ? (
              <Loader2 className="h-3.5 w-3.5 animate-spin" />
            ) : (
              <Send className="h-3.5 w-3.5" />
            )}
            {activeRunMode === "submit"
              ? workerState === "loading"
                ? "Starting Python…"
                : "Submitting…"
              : "Submit"}
          </button>
        </div>
      </div>

      {/* v2.1 Expert Mode suggestion after 3+ unaided solves (never forced) */}
      {suggestExpert && onUpdateProgress && (
        <div className="rounded-xl border border-violet-500/30 bg-violet-500/[0.06] px-4 py-2.5 flex flex-wrap items-center justify-between gap-2 text-xs">
          <span className="text-slate-300">
            <strong className="text-violet-300 font-mono">EXPERT MODE:</strong> You have solved 3+ labs unaided. Want less scaffolding? Expert Mode gives you signature-only starter code and keeps hints collapsed.
          </span>
          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={() => {
                onUpdateProgress(setExpertMode(progress, true));
                const untouched =
                  code.trim() === normalStarter.trim() || code.trim() === expertStarter.trim();
                if (untouched) {
                  setCode(expertStarter);
                  localStorage.removeItem(DRAFT_PREFIX + problem.id);
                }
              }}
              className="rounded-md border border-violet-400/50 bg-violet-500/15 hover:bg-violet-500/25 text-violet-200 px-2.5 py-1 font-medium transition"
            >
              Try Expert Mode
            </button>
            <button
              type="button"
              onClick={() => onUpdateProgress(dismissExpertSuggestion(progress))}
              aria-label="Dismiss Expert Mode suggestion"
              className="rounded p-1 text-slate-400 hover:bg-surface-2 hover:text-slate-100 transition"
            >
              <X className="h-3.5 w-3.5" />
            </button>
          </div>
        </div>
      )}

      {/* 60-Second First-Win Quick-Start Strip (first-time visitors only) */}
      {solvedIds.length === 0 && !quickstartDismissed && (
        <div className="rounded-xl border border-emerald-500/25 bg-emerald-500/[0.06] px-4 py-2.5 flex flex-wrap items-center justify-between gap-2 text-xs">
          <div className="flex flex-wrap items-center gap-x-4 gap-y-1.5 text-slate-300">
            <span className="font-mono font-semibold text-emerald-300">60s FIRST WIN:</span>
            <span className={result ? "text-emerald-300" : ""}>
              <strong className="text-slate-100">{result ? "✓" : "1."}</strong>{" "}
              <button
                type="button"
                disabled={isBusy}
                onClick={() => handleRun("run")}
                className="underline decoration-emerald-400/60 underline-offset-2 hover:text-emerald-200 disabled:opacity-50 font-medium"
              >
                Run Starter Code
              </button>{" "}
              to inspect live model tensors
            </span>
            <span className={isCodeEdited ? "text-emerald-300" : ""}>
              <strong className="text-slate-100">{isCodeEdited ? "✓" : "2."}</strong> Edit{" "}
              <code className="font-mono text-emerald-300">solution.py</code> &amp; press{" "}
              <kbd className="rounded bg-surface-0 border border-slate-700 px-1 py-0.5 text-[10px] font-mono text-slate-200">
                ⌘↵
              </kbd>
            </span>
            <span className={visiblePassed ? "text-emerald-300 font-medium" : ""}>
              <strong className="text-slate-100">3.</strong> Hit <strong className="text-emerald-300">Submit</strong> for +{problem.xpReward} XP
            </span>
          </div>
          <button
            type="button"
            onClick={dismissQuickstart}
            aria-label="Dismiss quick-start guide"
            className="rounded p-1 text-slate-400 hover:bg-surface-2 hover:text-slate-100 transition"
          >
            <X className="h-3.5 w-3.5" />
          </button>
        </div>
      )}

      {/* Main Split Grid */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-4 items-start">
        {/* Left: Spec, Model Card, 3-Tier Hint Ladder, Editorial Solution */}
        <div className="lg:col-span-5 space-y-4">
          <div className="rounded-xl border border-slate-800 bg-surface-1 p-5 space-y-4">
            <div className="space-y-1">
              <div className="font-mono text-xs text-emerald-400">
                #{problem.id} · {problem.track}
              </div>
              <h1 className="text-xl font-bold text-slate-50">{problem.title}</h1>
            </div>

            <div className="space-y-2.5 text-sm text-slate-300 leading-relaxed whitespace-pre-line">
              {problem.description}
            </div>

            {problem.signature && (
              <div className="rounded-lg border border-slate-800 bg-surface-0 px-3.5 py-2.5 font-mono text-xs text-sky-300 overflow-x-auto">
                {problem.signature}
              </div>
            )}

            {problem.modelCard && (
              <div className="rounded-lg border border-slate-800 bg-surface-0 p-3.5 space-y-2">
                <div className="flex items-center justify-between text-xs font-mono">
                  <span className="text-slate-400">MICRO-TRANSFORMER</span>
                  <span className="text-emerald-300">{problem.modelCard.name}</span>
                </div>
                <div className="grid grid-cols-4 gap-2 text-center font-mono text-xs">
                  <div className="rounded bg-surface-1 py-1.5 border border-slate-800/80">
                    <div className="text-[10px] text-slate-500">LAYERS</div>
                    <div className="text-slate-200">{problem.modelCard.nLayers}</div>
                  </div>
                  <div className="rounded bg-surface-1 py-1.5 border border-slate-800/80">
                    <div className="text-[10px] text-slate-500">HEADS</div>
                    <div className="text-slate-200">{problem.modelCard.nHeads}</div>
                  </div>
                  <div className="rounded bg-surface-1 py-1.5 border border-slate-800/80">
                    <div className="text-[10px] text-slate-500">D_MODEL</div>
                    <div className="text-slate-200">{problem.modelCard.dModel}</div>
                  </div>
                  <div className="rounded bg-surface-1 py-1.5 border border-slate-800/80">
                    <div className="text-[10px] text-slate-500">VOCAB</div>
                    <div className="text-slate-200">{problem.modelCard.vocabSize}</div>
                  </div>
                </div>
                <div className="text-[11px] font-mono text-slate-400 truncate">
                  Prompt: <span className="text-slate-200">{problem.modelCard.samplePrompt}</span>
                </div>
              </div>
            )}

            {problem.examples && problem.examples.length > 0 && (
              <div className="space-y-2">
                <div className="text-xs font-mono uppercase tracking-wider text-slate-400">
                  Example
                </div>
                {problem.examples.map((ex, i) => (
                  <div
                    key={i}
                    className="rounded-lg border border-slate-800 bg-surface-0 p-3 space-y-1.5 text-xs font-mono"
                  >
                    <div>
                      <span className="text-slate-500">In: </span>
                      <span className="text-slate-200">{ex.input}</span>
                    </div>
                    <div>
                      <span className="text-slate-500">Out: </span>
                      <span className="text-emerald-300">{ex.output}</span>
                    </div>
                    {ex.explanation && (
                      <p className="text-slate-400 font-sans pt-1 leading-relaxed">
                        {ex.explanation}
                      </p>
                    )}
                  </div>
                ))}
              </div>
            )}
          </div>

          {/* 3-Tier Progressive Hint Ladder */}
          {ladder.length > 0 && hintsCollapsed && (
            <div className="rounded-xl border border-slate-800 bg-surface-1 px-3.5 py-2.5 flex flex-wrap items-center justify-between gap-2">
              <span className="inline-flex items-center gap-2 text-xs font-medium text-slate-300">
                <Lightbulb className="h-3.5 w-3.5 text-slate-500" />
                Hints collapsed in Expert Mode
              </span>
              <button
                type="button"
                onClick={() => setExpertHintsUnlocked(true)}
                className="rounded-md border border-slate-700 bg-surface-0 hover:bg-surface-2 px-2.5 py-1 text-xs font-mono text-amber-300 transition"
              >
                I&apos;m stuck — show hints
              </button>
            </div>
          )}
          {ladder.length > 0 && !hintsCollapsed && (
            <div className="rounded-xl border border-slate-800 bg-surface-1 overflow-hidden">
              <div className="flex items-center justify-between px-3.5 py-2.5 border-b border-slate-800/80">
                <span className="inline-flex items-center gap-2 text-xs font-medium text-slate-200">
                  <Lightbulb className="h-3.5 w-3.5 text-amber-400" />
                  3-Tier Progressive Hint Ladder
                </span>
                <span
                  className={`font-mono text-[11px] ${
                    hintsRevealed === 0 ? "text-emerald-400" : "text-slate-400"
                  }`}
                >
                  {hintsRevealed === 0
                    ? "+25 XP No-Hint Bonus active"
                    : `${hintsRevealed}/${ladder.length} revealed`}
                </span>
              </div>

              <div className="p-3.5 space-y-2.5">
                {ladder.slice(0, hintsRevealed).map((step) => (
                  <div
                    key={step.tier}
                    className="rounded-lg border border-amber-500/25 bg-amber-500/[0.05] p-3 space-y-1"
                  >
                    <div className="text-[11px] font-mono text-amber-300 font-semibold">
                      Tier {step.tier} · {step.label}
                    </div>
                    <p className="text-xs text-slate-200 leading-relaxed whitespace-pre-wrap font-mono">
                      {step.text}
                    </p>
                  </div>
                ))}

                {hintsRevealed < ladder.length ? (
                  <button
                    type="button"
                    onClick={() => {
                      const nextTier = Math.min(ladder.length, hintsRevealed + 1);
                      setHintsRevealed(nextTier);
                      trackEvent("hint_used", {
                        pagePath: `/workbench/${problem.id}`,
                        problemId: problem.id,
                        metadata: { tier: nextTier },
                      });
                    }}
                    className="w-full rounded-lg border border-slate-700 bg-surface-0 hover:bg-surface-2 px-3 py-2 text-xs font-mono text-amber-300 transition text-left flex items-center justify-between"
                  >
                    <span>
                      Reveal Tier {hintsRevealed + 1}: {ladder[hintsRevealed].label}
                    </span>
                    <ChevronRight className="h-3.5 w-3.5" />
                  </button>
                ) : (
                  <div className="text-[11px] font-mono text-slate-500">
                    All 3 hint tiers revealed.
                  </div>
                )}
              </div>
            </div>
          )}

          {/* Deliberate Editorial Solution Opt-In */}
          {problem.referenceSolution && (
            <div className="rounded-xl border border-slate-800 bg-surface-1 overflow-hidden">
              <button
                type="button"
                onClick={() => setShowRef((v) => !v)}
                className="w-full flex items-center justify-between px-3.5 py-2.5 text-xs font-medium text-slate-300 hover:bg-surface-2/60 transition"
              >
                <span className="inline-flex items-center gap-2">
                  <Eye className="h-3.5 w-3.5 text-sky-400" />
                  View Editorial Solution
                </span>
                {showRef ? (
                  <ChevronDown className="h-4 w-4 text-slate-400" />
                ) : (
                  <ChevronRight className="h-4 w-4 text-slate-400" />
                )}
              </button>
              {showRef && (
                <div className="border-t border-slate-800 p-3.5 space-y-2.5">
                  <pre className="text-xs text-slate-200 overflow-x-auto leading-relaxed">
                    {problem.referenceSolution}
                  </pre>
                  {!expertMode && (
                    <button
                      type="button"
                      onClick={handleLoadRef}
                      className="inline-flex items-center gap-1.5 rounded-md border border-sky-500/40 bg-sky-500/10 hover:bg-sky-500/20 text-sky-300 px-3 py-1.5 text-xs font-medium transition"
                    >
                      <Sparkles className="h-3.5 w-3.5" />
                      Load Editorial into Editor
                    </button>
                  )}
                </div>
              )}
            </div>
          )}
        </div>

        {/* Right: Code Editor + Bottom Tabs */}
        <div className="lg:col-span-7 space-y-4">
          <div className="rounded-xl border border-slate-800 bg-surface-1 overflow-hidden">
            <div className="flex items-center justify-between border-b border-slate-800 px-4 py-2 bg-surface-2/60 text-xs">
              <div className="flex items-center gap-2 font-mono text-slate-300">
                <Code2 className="h-3.5 w-3.5 text-emerald-400" />
                <span className="text-emerald-400">solution.py</span>
                <span className="text-slate-600">·</span>
                <span className="text-slate-500">Python 3.12 + NumPy</span>
              </div>
              <button
                type="button"
                onClick={handleReset}
                className="inline-flex items-center gap-1 text-slate-400 hover:text-slate-200 transition"
              >
                <RotateCcw className="h-3 w-3" />
                Reset Starter
              </button>
            </div>

            {/* Interactive API Quick-Reference pills */}
            <div className="flex flex-wrap items-center gap-1.5 border-b border-slate-800/80 px-3.5 py-1.5 bg-surface-0/70 text-[11px]">
              <span className="font-mono text-[10px] uppercase tracking-wider text-slate-500 mr-1">
                API:
              </span>
              {apiSnippets.map((snippet) => (
                <button
                  key={snippet}
                  type="button"
                  onClick={() => handleCopySnippet(snippet)}
                  title="Click to copy snippet"
                  className="inline-flex items-center gap-1 rounded border border-slate-800 bg-surface-1 hover:border-emerald-500/40 hover:text-emerald-300 px-2 py-0.5 font-mono text-[11px] text-slate-300 transition"
                >
                  <span>{snippet}</span>
                  {copiedSnippet === snippet ? (
                    <Check className="h-2.5 w-2.5 text-emerald-400 shrink-0" />
                  ) : (
                    <Copy className="h-2.5 w-2.5 text-slate-500 shrink-0" />
                  )}
                </button>
              ))}
            </div>

            <div className="flex bg-[#0b0e14] min-h-[290px]">
              <div
                aria-hidden="true"
                className="select-none py-3.5 px-3 text-right font-mono text-xs leading-6 text-slate-600 border-r border-slate-800/80 bg-surface-0/50"
              >
                {Array.from({ length: lineCount }).map((_, idx) => (
                  <div key={idx}>{idx + 1}</div>
                ))}
              </div>
              <textarea
                value={code}
                onChange={(e) => handleCodeChange(e.target.value)}
                onKeyDown={handleKeyDown}
                spellCheck={false}
                aria-label="Python solution editor"
                className="code-editor flex-1 bg-transparent p-3.5 text-xs sm:text-[13px] leading-6 text-slate-100 focus:outline-none resize-y min-h-[290px]"
              />
            </div>
          </div>

          <div className="rounded-xl border border-slate-800 bg-surface-1 overflow-hidden">
            {showPredictionCard && predictionQuestion && (
              <PredictBeforeRunCard
                question={predictionQuestion}
                saved={savedPrediction}
                observed={
                  result
                    ? {
                        passed: result.passed,
                        summary:
                          result.tests[0]?.message ??
                          (result.error ? "execution stopped with an error" : "no test output"),
                      }
                    : null
                }
                onAnswer={handlePredictionAnswer}
                onSkip={() => setPredictionSkipped(true)}
                onDismiss={() => setPredictionDismissed(true)}
              />
            )}
            <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-800 px-3 py-2 bg-surface-2/60">
              <div className="flex flex-wrap items-center gap-1 text-xs">
                {(
                  [
                    { id: "tests", label: "Tests & Output" },
                    ...(result?.telemetry?.attributionGraph || problem.track === "Tracing"
                      ? [{ id: "graph" as const, label: "Attribution Graph" }]
                      : []),
                    { id: "attention", label: "Attention Heatmap" },
                    { id: "lens", label: "Logit Lens" },
                    { id: "attribution", label: "Attribution / Patching" },
                  ] as { id: BottomTab; label: string }[]
                ).map((t) => (
                  <button
                    key={t.id}
                    type="button"
                    onClick={() => setBottomTab(t.id)}
                    className={`inline-flex items-center gap-1.5 px-3 py-1.5 rounded-md font-medium transition ${
                      bottomTab === t.id
                        ? "bg-slate-800 text-slate-100"
                        : "text-slate-400 hover:text-slate-200"
                    }`}
                  >
                    {t.label}
                    {((t.id === "graph" && result?.telemetry?.attributionGraph) ||
                      (t.id === "attention" && result?.telemetry?.attention) ||
                      (t.id === "lens" && result?.telemetry?.logitLens?.length) ||
                      (t.id === "attribution" && result?.telemetry?.attribution)) && (
                      <span
                        aria-hidden="true"
                        className="h-1.5 w-1.5 rounded-full bg-emerald-400"
                      />
                    )}
                  </button>
                ))}
              </div>
              {result && (
                <span className="font-mono text-xs text-slate-400 px-2">
                  {result.runtime_ms.toFixed(1)} ms
                </span>
              )}
            </div>

            <div className="p-4 min-h-[220px]">
              {!result ? (
                <div className="min-h-[180px] flex flex-col items-center justify-center text-center space-y-3.5 py-4 text-slate-500">
                  <div className="space-y-1">
                    <p className="text-sm font-medium text-slate-200">
                      Run in-browser Python to see live model internals
                    </p>
                    <p className="text-xs text-slate-400 max-w-md mx-auto">
                      Test your code against the deterministic MicroTransformer right away — even while Pyodide warms up, your click queues automatically and populates Attention Heatmaps, Logit Lens, and Attribution grids.
                    </p>
                  </div>
                  <div className="flex flex-wrap items-center justify-center gap-2.5">
                    <button
                      type="button"
                      disabled={isBusy}
                      onClick={() => handleRun("run")}
                      className="inline-flex items-center gap-2 rounded-lg bg-emerald-500 hover:bg-emerald-400 disabled:opacity-60 text-slate-950 font-semibold px-4 py-2 text-xs transition"
                    >
                      {activeRunMode === "run" ? (
                        <Loader2 className="h-3.5 w-3.5 animate-spin" />
                      ) : (
                        <Play className="h-3.5 w-3.5" />
                      )}
                      {activeRunMode === "run"
                        ? workerState === "loading"
                          ? "Starting Python + NumPy…"
                          : "Running Starter Code…"
                        : "Run Starter Code Now"}
                      <kbd className="rounded bg-slate-950/20 px-1.5 py-0.5 text-[10px] font-mono">
                        ⌘↵
                      </kbd>
                    </button>
                    {ladder.length > 0 && hintsRevealed === 0 && !hintsCollapsed && (
                      <button
                        type="button"
                        onClick={() => {
                          setHintsRevealed(1);
                          trackEvent("hint_used", {
                            pagePath: `/workbench/${problem.id}`,
                            problemId: problem.id,
                            metadata: { tier: 1, source: "empty_output_cta" },
                          });
                        }}
                        className="inline-flex items-center gap-1.5 rounded-lg border border-slate-700 bg-surface-2 hover:bg-surface-3 text-slate-200 px-3.5 py-2 text-xs font-medium transition"
                      >
                        <Lightbulb className="h-3.5 w-3.5 text-amber-400" />
                        Reveal Tier 1 Hint
                      </button>
                    )}
                  </div>
                </div>
              ) : bottomTab === "tests" ? (
                <div className="space-y-4">
                  <div
                    className={`rounded-lg border px-4 py-2.5 flex flex-wrap items-center justify-between gap-2 text-xs font-medium ${
                      result.passed
                        ? "border-emerald-500/40 bg-emerald-500/10 text-emerald-300"
                        : isStarterStubError
                        ? "border-amber-500/40 bg-amber-500/10 text-amber-200"
                        : "border-rose-500/40 bg-rose-500/10 text-rose-300"
                    }`}
                  >
                    <span className="inline-flex items-center gap-2">
                      {result.passed ? (
                        <CheckCircle2 className="h-4 w-4 shrink-0" />
                      ) : isStarterStubError ? (
                        <Eye className="h-4 w-4 shrink-0 text-amber-300" />
                      ) : (
                        <XCircle className="h-4 w-4 shrink-0" />
                      )}
                      {result.passed
                        ? result.mode === "submit"
                          ? "Accepted — All visible & hidden causal tests passed!"
                          : "Visible tests passed! Submit now to verify hidden tests & earn XP."
                        : isStarterStubError
                        ? result.telemetry
                          ? "Starter stub reached — live model tensors are loaded! Explore the visualizers below or replace raise NotImplementedError."
                          : "Starter stub reached — replace raise NotImplementedError in solution.py to run tests."
                        : "Failed — inspect test feedback or traceback below."}
                    </span>
                    <div className="flex items-center gap-2">
                      {result.passed && result.mode === "run" && (
                        <button
                          type="button"
                          disabled={isBusy}
                          onClick={() => handleRun("submit")}
                          className="inline-flex items-center gap-1.5 rounded-md bg-emerald-500 hover:bg-emerald-400 disabled:opacity-50 text-slate-950 font-semibold px-3 py-1 text-xs transition"
                        >
                          <Send className="h-3 w-3" />
                          Submit Now
                        </button>
                      )}
                      <span className="font-mono">{result.mode.toUpperCase()}</span>
                    </div>
                  </div>

                  {isStarterStubError && result.telemetry && (
                    <div className="rounded-lg border border-emerald-500/25 bg-emerald-500/[0.06] px-3.5 py-2.5 flex flex-wrap items-center justify-between gap-2 text-xs">
                      <span className="text-slate-300">
                        Live <span className="font-mono text-emerald-300">{problem.modelCard?.name ?? "MicroTransformer"}</span> tensors ready:
                      </span>
                      <div className="flex flex-wrap items-center gap-2">
                        {result.telemetry.attention && (
                          <button
                            type="button"
                            onClick={() => setBottomTab("attention")}
                            className="inline-flex items-center gap-1 rounded-md border border-emerald-500/40 bg-emerald-500/15 hover:bg-emerald-500/25 text-emerald-200 px-2.5 py-1 font-medium transition"
                          >
                            <Eye className="h-3 w-3" />
                            Inspect Attention Heatmap
                          </button>
                        )}
                        {result.telemetry.logitLens && result.telemetry.logitLens.length > 0 && (
                          <button
                            type="button"
                            onClick={() => setBottomTab("lens")}
                            className="inline-flex items-center gap-1 rounded-md border border-sky-500/40 bg-sky-500/15 hover:bg-sky-500/25 text-sky-200 px-2.5 py-1 font-medium transition"
                          >
                            Inspect Logit Lens
                          </button>
                        )}
                        {ladder.length > 0 && hintsRevealed === 0 && !hintsCollapsed && (
                          <button
                            type="button"
                            onClick={() => {
                              setHintsRevealed(1);
                              trackEvent("hint_used", {
                                pagePath: `/workbench/${problem.id}`,
                                problemId: problem.id,
                                metadata: { tier: 1, source: "starter_stub_banner" },
                              });
                            }}
                            className="inline-flex items-center gap-1 rounded-md border border-amber-500/40 bg-amber-500/15 hover:bg-amber-500/25 text-amber-200 px-2.5 py-1 font-medium transition"
                          >
                            <Lightbulb className="h-3 w-3" />
                            Reveal Tier 1 Hint
                          </button>
                        )}
                      </div>
                    </div>
                  )}

                  {result.passed && (
                    <div className="rounded-lg border border-sky-500/25 bg-sky-500/[0.05] px-3.5 py-2.5 flex flex-wrap items-center gap-x-5 gap-y-1.5 text-xs">
                      <span className="font-mono text-[11px] font-semibold uppercase tracking-wider text-sky-300">
                        Yours vs. Reference Benchmark
                      </span>
                      <span className="font-mono text-slate-300">
                        Yours <span className="text-slate-100 font-semibold">{result.runtime_ms.toFixed(1)} ms</span>
                        {REFERENCE_RUNTIME_MS[problem.id] !== undefined && (
                          <>
                            {" "}· Reference target{" "}
                            <span className="text-sky-300 font-semibold">
                              {REFERENCE_RUNTIME_MS[problem.id].toFixed(1)} ms
                            </span>
                          </>
                        )}
                      </span>
                      {extractMetrics(result).map((m) => (
                        <span key={m.label} className="font-mono text-slate-300">
                          {m.label} <span className="text-emerald-300 font-semibold">{m.value}</span>
                        </span>
                      ))}
                      {expertMode && (
                        <span className="font-mono text-violet-300">Expert Mode</span>
                      )}
                    </div>
                  )}

                  {result.passed && (
                    <div className="rounded-lg border border-slate-800 bg-surface-0/90 px-3.5 py-2.5 flex flex-wrap items-center justify-between gap-2.5 text-xs">
                      <span className="font-mono text-slate-300">
                        Share Solve · #{problem.id} ({shareRuntimeMs.toFixed(1)} ms{shareUnaided ? ", unaided" : ""})
                      </span>
                      <div className="flex flex-wrap items-center gap-2">
                        <button
                          type="button"
                          onClick={handleCopySolvedCard}
                          className="inline-flex items-center gap-1.5 rounded-md border border-emerald-500/40 bg-emerald-500/10 hover:bg-emerald-500/20 text-emerald-300 px-2.5 py-1 text-xs font-medium transition"
                        >
                          {copiedCard ? <Check className="h-3.5 w-3.5" /> : <Copy className="h-3.5 w-3.5" />}
                          {copiedCard ? "Copied Share Text" : "Copy Share Text"}
                        </button>
                        <button
                          type="button"
                          onClick={handleDownloadSolveCard}
                          className="inline-flex items-center gap-1.5 rounded-md border border-slate-700 bg-surface-1 hover:border-emerald-500/40 hover:text-emerald-300 text-slate-200 px-2.5 py-1 text-xs font-medium transition"
                        >
                          <Download className="h-3.5 w-3.5" />
                          Download Solve Card (SVG)
                        </button>
                        {proofReceipt && <ProofShareButtons receipt={proofReceipt} size="xs" />}
                      </div>
                    </div>
                  )}

                  {result.tests.length > 0 && (
                    <div className="divide-y divide-slate-800/80 rounded-lg border border-slate-800 bg-surface-0 overflow-hidden">
                      {result.tests.map((tc, i) => (
                        <div
                          key={i}
                          className="px-3.5 py-2.5 flex flex-wrap items-center justify-between gap-2 text-xs"
                        >
                          <div className="flex items-center gap-2">
                            {tc.passed ? (
                              <CheckCircle2 className="h-4 w-4 text-emerald-400 shrink-0" />
                            ) : (
                              <XCircle className="h-4 w-4 text-rose-400 shrink-0" />
                            )}
                            <span className="text-slate-200 font-medium">{tc.name}</span>
                            <span className="font-mono text-[10px] uppercase px-1.5 py-0.5 rounded bg-surface-2 text-slate-400">
                              {tc.scope}
                            </span>
                          </div>
                          <span className="font-mono text-slate-400">{tc.message}</span>
                        </div>
                      ))}
                    </div>
                  )}

                  {result.stdout && (
                    <div className="space-y-1">
                      <div className="text-xs font-mono text-slate-400">stdout</div>
                      <pre className="rounded-lg border border-slate-800 bg-surface-0 p-3 text-xs text-slate-200 overflow-x-auto">
                        {result.stdout}
                      </pre>
                    </div>
                  )}

                  {result.error && (
                    <div className="space-y-1">
                      <div className="text-xs font-mono text-rose-400">Traceback / Error</div>
                      <pre className="rounded-lg border border-rose-500/30 bg-rose-950/30 p-3 text-xs text-rose-200 overflow-x-auto whitespace-pre-wrap">
                        {result.error}
                      </pre>
                    </div>
                  )}
                </div>
              ) : bottomTab === "graph" ? (
                result.telemetry?.attributionGraph ? (
                  <AttributionGraphView data={result.telemetry.attributionGraph} />
                ) : (
                  <div className="text-xs text-slate-400">
                    Run a Circuit Tracing or Production Monitor challenge (#17–#20) to render the interactive Attribution Graph.
                  </div>
                )
              ) : bottomTab === "attention" ? (
                result.telemetry ? (
                  <AttentionHeatmap
                    tokens={result.telemetry.tokens}
                    attention={result.telemetry.attention}
                  />
                ) : (
                  <div className="text-xs text-slate-400">
                    Fix syntax/runtime errors to generate attention telemetry.
                  </div>
                )
              ) : bottomTab === "lens" ? (
                result.telemetry ? (
                  <LogitLensStrip rows={result.telemetry.logitLens} />
                ) : (
                  <div className="text-xs text-slate-400">
                    Fix syntax/runtime errors to generate logit lens telemetry.
                  </div>
                )
              ) : result.telemetry ? (
                <AttributionView data={result.telemetry.attribution} />
              ) : (
                <div className="text-xs text-slate-400">
                  Fix syntax/runtime errors to generate attribution telemetry.
                </div>
              )}
            </div>
          </div>
        </div>
      </div>

      {/* Accepted Celebration Modal */}
      {acceptedOutcome && (
        <AcceptedModal
          problem={problem}
          outcome={acceptedOutcome.outcome}
          runtimeMs={acceptedOutcome.runtimeMs}
          proofReceipt={proofReceipt}
          onClose={() => setAcceptedOutcome(null)}
          onNextProblem={(nextId) => {
            setAcceptedOutcome(null);
            onSelectProblem(nextId);
          }}
        />
      )}
    </div>
  );
}
