import { FREE_PLAYABLE_PROBLEMS, PROBLEMS, type ProblemIndexEntry, type Track } from "../data/problems";

export const PROGRESS_STORAGE_KEY = "glassbox_progress_v2";
const LEGACY_SOLVED_KEY = "glassbox_solved_v1";

export interface SolvedRecord {
  solvedAt: string; // ISO timestamp
  bestRuntimeMs: number;
  hintsUsed: number;
  firstTry: boolean;
  xpEarned: number;
  /** True when the lab was passed while Expert Mode (faded scaffolding) was on. */
  expertSolve?: boolean;
}

export interface ProgressState {
  version: 2;
  solved: Record<string, SolvedRecord>;
  attemptsByProblem: Record<string, number>;
  xp: number;
  currentStreak: number;
  longestStreak: number;
  lastActiveUtcDate: string | null;
  activeDates: string[]; // YYYY-MM-DD (UTC)
  frozenDates: string[]; // YYYY-MM-DD (UTC) auto-protected by Streak Freeze
  streakFreezes: number;
  freezeAwardedAtStreak3: boolean;
  dailyCompletedDates: string[]; // YYYY-MM-DD (UTC)
  soundEnabled: boolean;
  /** v2.1 Expert Mode: faded scaffolding (signature-only starter, hints collapsed). */
  expertMode: boolean;
  /** v2.1 user dismissed the "try Expert Mode" suggestion banner. */
  expertSuggestionDismissed: boolean;
  /** v2.1 Predict-Before-Run answers keyed by problem id. */
  predictions: Record<string, PredictionRecord>;
}

export type PredictionConfidence = "low" | "medium" | "high";

export interface PredictionRecord {
  correct: boolean;
  confidence: PredictionConfidence;
  chosenIndex: number;
  answeredAt: string; // ISO timestamp
}

export interface RankTier {
  level: number;
  name: string;
  minXp: number;
  nextMinXp: number | null;
  accent: string;
}

export const RANK_TIERS: RankTier[] = [
  { level: 1, name: "Observer", minXp: 0, nextMinXp: 100, accent: "text-slate-300" },
  { level: 2, name: "Probe Builder", minXp: 100, nextMinXp: 300, accent: "text-emerald-300" },
  { level: 3, name: "Circuit Hunter", minXp: 300, nextMinXp: 550, accent: "text-sky-300" },
  { level: 4, name: "Activation Surgeon", minXp: 550, nextMinXp: 850, accent: "text-violet-300" },
  { level: 5, name: "Mechanistic Analyst", minXp: 850, nextMinXp: 1200, accent: "text-amber-300" },
  { level: 6, name: "Glassbox Fellow", minXp: 1200, nextMinXp: null, accent: "text-rose-300" },
];

export interface Achievement {
  id: string;
  title: string;
  description: string;
  unlocked: boolean;
  icon: "sparkles" | "flame" | "brain" | "zap" | "calendar" | "shield" | "layers" | "trophy" | "compass";
}

export interface SolveOutcome {
  state: ProgressState;
  xpBreakdown: {
    base: number;
    firstTry: number;
    noHint: number;
    dailyBonus: number;
    total: number;
  };
  wasAlreadySolved: boolean;
  rankedUp: boolean;
  previousRank: RankTier;
  newRank: RankTier;
  streakExtended: boolean;
  freezeEarnedNow: boolean;
  isDailyChallenge: boolean;
  newlyUnlockedBadges: Achievement[];
}

export function getUtcDateKey(date: Date = new Date()): string {
  const y = date.getUTCFullYear();
  const m = String(date.getUTCMonth() + 1).padStart(2, "0");
  const d = String(date.getUTCDate()).padStart(2, "0");
  return `${y}-${m}-${d}`;
}

function utcDayNumber(dateKey: string): number {
  const [y, m, d] = dateKey.split("-").map(Number);
  return Math.floor(Date.UTC(y, (m || 1) - 1, d || 1) / 86400000);
}

function dateKeyFromUtcDay(dayNum: number): string {
  return getUtcDateKey(new Date(dayNum * 86400000));
}

export function getDailyChallenge(date: Date = new Date()): {
  problem: ProblemIndexEntry;
  dateKey: string;
  bonusXp: number;
} {
  const dateKey = getUtcDateKey(date);
  const dayNum = utcDayNumber(dateKey);
  const idx = ((dayNum % FREE_PLAYABLE_PROBLEMS.length) + FREE_PLAYABLE_PROBLEMS.length) % FREE_PLAYABLE_PROBLEMS.length;
  return {
    problem: FREE_PLAYABLE_PROBLEMS[idx],
    dateKey,
    bonusXp: 50,
  };
}

export function getUtcResetCountdown(now: Date = new Date()): {
  hours: number;
  minutes: number;
  seconds: number;
  formatted: string;
} {
  const nextMidnight = Date.UTC(
    now.getUTCFullYear(),
    now.getUTCMonth(),
    now.getUTCDate() + 1,
    0,
    0,
    0
  );
  const diffSec = Math.max(0, Math.floor((nextMidnight - now.getTime()) / 1000));
  const hours = Math.floor(diffSec / 3600);
  const minutes = Math.floor((diffSec % 3600) / 60);
  const seconds = diffSec % 60;
  const pad = (n: number) => String(n).padStart(2, "0");
  return {
    hours,
    minutes,
    seconds,
    formatted: `${pad(hours)}:${pad(minutes)}:${pad(seconds)}`,
  };
}

export function getRankForXp(xp: number): {
  current: RankTier;
  next: RankTier | null;
  progressPct: number;
  xpToNext: number;
} {
  let current = RANK_TIERS[0];
  for (const tier of RANK_TIERS) {
    if (xp >= tier.minXp) current = tier;
  }
  const idx = RANK_TIERS.findIndex((t) => t.level === current.level);
  const next = idx < RANK_TIERS.length - 1 ? RANK_TIERS[idx + 1] : null;
  if (!next) {
    return { current, next: null, progressPct: 100, xpToNext: 0 };
  }
  const span = Math.max(1, next.minXp - current.minXp);
  const progressPct = Math.min(100, Math.max(0, Math.round(((xp - current.minXp) / span) * 100)));
  return {
    current,
    next,
    progressPct,
    xpToNext: Math.max(0, next.minXp - xp),
  };
}

export function createInitialProgress(): ProgressState {
  return {
    version: 2,
    solved: {},
    attemptsByProblem: {},
    xp: 0,
    currentStreak: 0,
    longestStreak: 0,
    lastActiveUtcDate: null,
    activeDates: [],
    frozenDates: [],
    streakFreezes: 0,
    freezeAwardedAtStreak3: false,
    dailyCompletedDates: [],
    soundEnabled: true,
    expertMode: false,
    expertSuggestionDismissed: false,
    predictions: {},
  };
}

/** Reconcile streak decay or automatic Streak Freeze protection when loading on a new UTC day. */
export function reconcileStreak(state: ProgressState, now: Date = new Date()): ProgressState {
  if (!state.lastActiveUtcDate || state.currentStreak === 0) return state;
  const todayKey = getUtcDateKey(now);
  const gap = utcDayNumber(todayKey) - utcDayNumber(state.lastActiveUtcDate);
  if (gap <= 1) return state;

  // Missed exactly 1 full day (gap === 2) and has a Streak Freeze shield -> auto-protect!
  if (gap === 2 && state.streakFreezes > 0) {
    const missedKey = dateKeyFromUtcDay(utcDayNumber(state.lastActiveUtcDate) + 1);
    const frozenDates = state.frozenDates.includes(missedKey)
      ? state.frozenDates
      : [...state.frozenDates, missedKey].slice(-60);
    return {
      ...state,
      streakFreezes: state.streakFreezes - 1,
      frozenDates,
      lastActiveUtcDate: missedKey,
    };
  }

  // Streak expired
  return {
    ...state,
    currentStreak: 0,
  };
}

export function loadProgress(): ProgressState {
  try {
    const raw = localStorage.getItem(PROGRESS_STORAGE_KEY);
    if (raw) {
      const parsed = JSON.parse(raw) as Partial<ProgressState>;
      const merged: ProgressState = {
        ...createInitialProgress(),
        ...parsed,
        version: 2,
        solved: parsed.solved ?? {},
        attemptsByProblem: parsed.attemptsByProblem ?? {},
        activeDates: Array.isArray(parsed.activeDates) ? parsed.activeDates : [],
        frozenDates: Array.isArray(parsed.frozenDates) ? parsed.frozenDates : [],
        dailyCompletedDates: Array.isArray(parsed.dailyCompletedDates) ? parsed.dailyCompletedDates : [],
        expertMode: parsed.expertMode === true,
        expertSuggestionDismissed: parsed.expertSuggestionDismissed === true,
        predictions:
          parsed.predictions && typeof parsed.predictions === "object" ? parsed.predictions : {},
      };
      const reconciled = reconcileStreak(merged);
      saveProgress(reconciled);
      return reconciled;
    }

    // Migrate legacy v1 solved IDs seamlessly
    const legacy = localStorage.getItem(LEGACY_SOLVED_KEY);
    if (legacy) {
      const ids = JSON.parse(legacy) as string[];
      if (Array.isArray(ids) && ids.length > 0) {
        const base = createInitialProgress();
        const nowIso = new Date().toISOString();
        let xp = 0;
        for (const id of ids) {
          const prob = PROBLEMS.find((p) => p.id === id);
          const reward = prob?.xpReward ?? 100;
          base.solved[id] = {
            solvedAt: nowIso,
            bestRuntimeMs: 0,
            hintsUsed: 0,
            firstTry: true,
            xpEarned: reward,
          };
          xp += reward;
        }
        base.xp = xp;
        saveProgress(base);
        return base;
      }
    }
  } catch {
    // ignore storage errors
  }
  return createInitialProgress();
}

export function saveProgress(state: ProgressState): void {
  try {
    localStorage.setItem(PROGRESS_STORAGE_KEY, JSON.stringify(state));
    localStorage.setItem(LEGACY_SOLVED_KEY, JSON.stringify(Object.keys(state.solved)));
  } catch {
    // ignore storage errors
  }
}

export function recordAttempt(state: ProgressState, problemId: string): ProgressState {
  const next: ProgressState = {
    ...state,
    attemptsByProblem: {
      ...state.attemptsByProblem,
      [problemId]: (state.attemptsByProblem[problemId] ?? 0) + 1,
    },
  };
  saveProgress(next);
  return next;
}

export function computeAchievements(state: ProgressState): Achievement[] {
  const solvedIds = Object.keys(state.solved);
  const solvedSet = new Set(solvedIds);
  const solvedRecords = Object.values(state.solved);

  const foundationsFree = FREE_PLAYABLE_PROBLEMS.filter((p) => p.track === "Foundations");
  const circuitsFree = FREE_PLAYABLE_PROBLEMS.filter((p) => p.track === "Circuits");
  const tracksCovered = new Set(
    solvedIds
      .map((id) => PROBLEMS.find((p) => p.id === id)?.track)
      .filter((t): t is Track => Boolean(t))
  );

  return [
    {
      id: "first-inspection",
      title: "First Inspection",
      description: "Solve your first Glassbox interpretability challenge.",
      unlocked: solvedIds.length >= 1,
      icon: "sparkles",
    },
    {
      id: "no-hint-purist",
      title: "No-Hint Purist",
      description: "Solve any challenge with 0 hints revealed.",
      unlocked: solvedRecords.some((r) => r.hintsUsed === 0),
      icon: "brain",
    },
    {
      id: "first-try-surgeon",
      title: "First-Try Surgeon",
      description: "Pass all visible & hidden tests on your very first submit.",
      unlocked: solvedRecords.some((r) => r.firstTry),
      icon: "zap",
    },
    {
      id: "daily-ritual",
      title: "Daily Ritual",
      description: "Complete Today's Daily Circuit Challenge.",
      unlocked: state.dailyCompletedDates.length >= 1,
      icon: "calendar",
    },
    {
      id: "three-day-flame",
      title: "3-Day Flame",
      description: "Reach a 3-day streak and earn a Streak Freeze shield.",
      unlocked: state.longestStreak >= 3,
      icon: "flame",
    },
    {
      id: "foundations-master",
      title: "Foundations Complete",
      description: "Solve all 4 Foundations challenges (#01–#04).",
      unlocked: foundationsFree.every((p) => solvedSet.has(p.id)),
      icon: "layers",
    },
    {
      id: "circuit-hunter",
      title: "Circuit Breaker",
      description: "Solve all 3 free Circuits challenges (#05, #06 & #07).",
      unlocked: circuitsFree.every((p) => solvedSet.has(p.id)),
      icon: "shield",
    },
    {
      id: "cross-track-analyst",
      title: "Cross-Track Analyst",
      description: "Solve at least 1 challenge in all 5 interpretability tracks.",
      unlocked: tracksCovered.size >= 5,
      icon: "compass",
    },
    {
      id: "full-lab-sweep",
      title: "Full-Lab Sweep",
      description: `Solve all ${FREE_PLAYABLE_PROBLEMS.length} free interactive Glassbox challenges.`,
      unlocked: FREE_PLAYABLE_PROBLEMS.every((p) => solvedSet.has(p.id)),
      icon: "trophy",
    },
  ];
}

export function recordSolve(
  prevState: ProgressState,
  input: {
    problem: ProblemIndexEntry;
    runtimeMs: number;
    hintsUsed: number;
    expertSolve?: boolean;
    now?: Date;
  }
): SolveOutcome {
  const now = input.now ?? new Date();
  const baseState = reconcileStreak(prevState, now);
  const beforeBadges = new Set(computeAchievements(baseState).filter((b) => b.unlocked).map((b) => b.id));
  const previousRank = getRankForXp(baseState.xp).current;

  const todayKey = getUtcDateKey(now);
  const daily = getDailyChallenge(now);
  const isDailyChallenge = daily.problem.id === input.problem.id;
  const alreadyDailyToday = baseState.dailyCompletedDates.includes(todayKey);
  const existingRecord = baseState.solved[input.problem.id];
  const wasAlreadySolved = Boolean(existingRecord);

  const attempts = (baseState.attemptsByProblem[input.problem.id] ?? 0) + 1;
  const firstTry = !wasAlreadySolved && attempts === 1;

  const baseXp = wasAlreadySolved ? 0 : input.problem.xpReward;
  const firstTryXp = firstTry ? 25 : 0;
  const noHintXp = !wasAlreadySolved && input.hintsUsed === 0 ? 25 : 0;
  const dailyBonusXp = isDailyChallenge && !alreadyDailyToday ? daily.bonusXp : 0;
  const totalXpGained = baseXp + firstTryXp + noHintXp + dailyBonusXp;

  // Update streak
  let currentStreak = baseState.currentStreak;
  let longestStreak = baseState.longestStreak;
  let streakExtended = false;
  if (baseState.lastActiveUtcDate !== todayKey) {
    if (baseState.lastActiveUtcDate) {
      const gap = utcDayNumber(todayKey) - utcDayNumber(baseState.lastActiveUtcDate);
      currentStreak = gap === 1 ? currentStreak + 1 : 1;
    } else {
      currentStreak = 1;
    }
    streakExtended = true;
    longestStreak = Math.max(longestStreak, currentStreak);
  }

  let streakFreezes = baseState.streakFreezes;
  let freezeAwardedAtStreak3 = baseState.freezeAwardedAtStreak3;
  let freezeEarnedNow = false;
  if (currentStreak >= 3 && !freezeAwardedAtStreak3) {
    streakFreezes += 1;
    freezeAwardedAtStreak3 = true;
    freezeEarnedNow = true;
  }

  const activeDates = baseState.activeDates.includes(todayKey)
    ? baseState.activeDates
    : [...baseState.activeDates, todayKey].slice(-60);

  const dailyCompletedDates =
    isDailyChallenge && !alreadyDailyToday
      ? [...baseState.dailyCompletedDates, todayKey].slice(-60)
      : baseState.dailyCompletedDates;

  const nextSolvedRecord: SolvedRecord = existingRecord
    ? {
        ...existingRecord,
        bestRuntimeMs:
          existingRecord.bestRuntimeMs > 0
            ? Math.min(existingRecord.bestRuntimeMs, input.runtimeMs)
            : input.runtimeMs,
        hintsUsed: Math.min(existingRecord.hintsUsed, input.hintsUsed),
        xpEarned: existingRecord.xpEarned + totalXpGained,
        // Once a lab is solved in Expert Mode, keep that proof on the record.
        ...(existingRecord.expertSolve || input.expertSolve ? { expertSolve: true } : {}),
      }
    : {
        solvedAt: now.toISOString(),
        bestRuntimeMs: input.runtimeMs,
        hintsUsed: input.hintsUsed,
        firstTry,
        xpEarned: totalXpGained,
        ...(input.expertSolve ? { expertSolve: true } : {}),
      };

  const nextState: ProgressState = {
    ...baseState,
    solved: {
      ...baseState.solved,
      [input.problem.id]: nextSolvedRecord,
    },
    attemptsByProblem: {
      ...baseState.attemptsByProblem,
      [input.problem.id]: attempts,
    },
    xp: baseState.xp + totalXpGained,
    currentStreak,
    longestStreak,
    lastActiveUtcDate: todayKey,
    activeDates,
    streakFreezes,
    freezeAwardedAtStreak3,
    dailyCompletedDates,
  };

  saveProgress(nextState);

  const newRank = getRankForXp(nextState.xp).current;
  const afterBadges = computeAchievements(nextState);
  const newlyUnlockedBadges = afterBadges.filter((b) => b.unlocked && !beforeBadges.has(b.id));

  return {
    state: nextState,
    xpBreakdown: {
      base: baseXp,
      firstTry: firstTryXp,
      noHint: noHintXp,
      dailyBonus: dailyBonusXp,
      total: totalXpGained,
    },
    wasAlreadySolved,
    rankedUp: newRank.level > previousRank.level,
    previousRank,
    newRank,
    streakExtended,
    freezeEarnedNow,
    isDailyChallenge,
    newlyUnlockedBadges,
  };
}

export function getNextRecommendedProblem(solvedIds: string[], currentId?: string): ProblemIndexEntry {
  const solvedSet = new Set(solvedIds);
  const nextUnsolved = FREE_PLAYABLE_PROBLEMS.find((p) => !solvedSet.has(p.id) && p.id !== currentId);
  if (nextUnsolved) return nextUnsolved;
  const nextAny = FREE_PLAYABLE_PROBLEMS.find((p) => p.id !== currentId);
  return nextAny ?? FREE_PLAYABLE_PROBLEMS[0];
}

export function getLast28DaysCalendar(state: ProgressState, now: Date = new Date()): {
  dateKey: string;
  label: string;
  status: "active" | "frozen" | "empty";
  isToday: boolean;
}[] {
  const todayNum = utcDayNumber(getUtcDateKey(now));
  const activeSet = new Set(state.activeDates);
  const frozenSet = new Set(state.frozenDates);
  const days = [];
  for (let offset = 27; offset >= 0; offset--) {
    const dayNum = todayNum - offset;
    const dateKey = dateKeyFromUtcDay(dayNum);
    const d = new Date(dayNum * 86400000);
    const label = d.toLocaleDateString("en-US", { month: "short", day: "numeric", timeZone: "UTC" });
    days.push({
      dateKey,
      label,
      status: activeSet.has(dateKey) ? ("active" as const) : frozenSet.has(dateKey) ? ("frozen" as const) : ("empty" as const),
      isToday: offset === 0,
    });
  }
  return days;
}

export function exportProgressJson(state: ProgressState): string {
  return JSON.stringify(state, null, 2);
}

export function importProgressJson(raw: string): { ok: true; state: ProgressState } | { ok: false; error: string } {
  try {
    const parsed = JSON.parse(raw) as Partial<ProgressState>;
    if (!parsed || typeof parsed !== "object" || typeof parsed.xp !== "number" || typeof parsed.solved !== "object") {
      return { ok: false, error: "Invalid Glassbox progress JSON format." };
    }
    const merged: ProgressState = {
      ...createInitialProgress(),
      ...parsed,
      version: 2,
      solved: parsed.solved ?? {},
      attemptsByProblem: parsed.attemptsByProblem ?? {},
      activeDates: Array.isArray(parsed.activeDates) ? parsed.activeDates : [],
      frozenDates: Array.isArray(parsed.frozenDates) ? parsed.frozenDates : [],
      dailyCompletedDates: Array.isArray(parsed.dailyCompletedDates) ? parsed.dailyCompletedDates : [],
    };
    const reconciled = reconcileStreak(merged);
    saveProgress(reconciled);
    return { ok: true, state: reconciled };
  } catch {
    return { ok: false, error: "Could not parse JSON. Check the file contents and try again." };
  }
}

// ---------------------------------------------------------------------------
// v2.1: Expert Mode + Predict-Before-Run calibration helpers
// ---------------------------------------------------------------------------

export const EXPERT_SUGGESTION_UNAIDED_THRESHOLD = 3;

/** Labs passed with zero hints revealed ("unaided" solves). */
export function countUnaidedSolves(state: ProgressState): number {
  return Object.values(state.solved).filter((r) => (r.hintsUsed ?? 0) === 0).length;
}

/** Labs passed while Expert Mode was enabled. */
export function countExpertSolves(state: ProgressState): number {
  return Object.values(state.solved).filter((r) => r.expertSolve === true).length;
}

/** Suggest Expert Mode (never force) once the learner has 3+ unaided solves. */
export function shouldSuggestExpertMode(state: ProgressState): boolean {
  return (
    !state.expertMode &&
    !state.expertSuggestionDismissed &&
    countUnaidedSolves(state) >= EXPERT_SUGGESTION_UNAIDED_THRESHOLD
  );
}

export function setExpertMode(state: ProgressState, enabled: boolean): ProgressState {
  const next: ProgressState = { ...state, expertMode: enabled };
  saveProgress(next);
  return next;
}

export function dismissExpertSuggestion(state: ProgressState): ProgressState {
  const next: ProgressState = { ...state, expertSuggestionDismissed: true };
  saveProgress(next);
  return next;
}

/** Record the first prediction per lab (later re-answers do not overwrite calibration). */
export function recordPrediction(
  state: ProgressState,
  problemId: string,
  record: { correct: boolean; confidence: PredictionConfidence; chosenIndex: number }
): ProgressState {
  if (state.predictions?.[problemId]) return state;
  const next: ProgressState = {
    ...state,
    predictions: {
      ...(state.predictions ?? {}),
      [problemId]: { ...record, answeredAt: new Date().toISOString() },
    },
  };
  saveProgress(next);
  return next;
}

export interface CalibrationSummary {
  logged: number;
  correct: number;
  accuracyPct: number | null;
  highConfidenceLogged: number;
  highConfidenceCorrect: number;
  highConfidenceAccuracyPct: number | null;
  /** Mean squared error between confidence probability and outcome (lower is better). */
  brierScore: number | null;
}

const CONFIDENCE_PROB: Record<PredictionConfidence, number> = { low: 0.4, medium: 0.7, high: 0.9 };

export function computeCalibration(state: ProgressState): CalibrationSummary {
  const records = Object.values(state.predictions ?? {});
  const logged = records.length;
  const correct = records.filter((r) => r.correct).length;
  const high = records.filter((r) => r.confidence === "high");
  const highCorrect = high.filter((r) => r.correct).length;
  const brier =
    logged === 0
      ? null
      : records.reduce((sum, r) => {
          const p = CONFIDENCE_PROB[r.confidence] ?? 0.5;
          return sum + (p - (r.correct ? 1 : 0)) ** 2;
        }, 0) / logged;
  return {
    logged,
    correct,
    accuracyPct: logged ? Math.round((correct / logged) * 100) : null,
    highConfidenceLogged: high.length,
    highConfidenceCorrect: highCorrect,
    highConfidenceAccuracyPct: high.length ? Math.round((highCorrect / high.length) * 100) : null,
    brierScore: brier === null ? null : Math.round(brier * 1000) / 1000,
  };
}

export function playAcceptedChime(enabled: boolean): void {
  if (!enabled || typeof window === "undefined") return;
  try {
    const AudioCtx = window.AudioContext || (window as unknown as { webkitAudioContext?: typeof AudioContext }).webkitAudioContext;
    if (!AudioCtx) return;
    const ctx = new AudioCtx();
    const notes = [523.25, 659.25, 783.99]; // C5, E5, G5 crisp lab chime
    const start = ctx.currentTime;
    notes.forEach((freq, i) => {
      const osc = ctx.createOscillator();
      const gain = ctx.createGain();
      osc.type = "triangle";
      osc.frequency.setValueAtTime(freq, start + i * 0.08);
      gain.gain.setValueAtTime(0.0001, start + i * 0.08);
      gain.gain.exponentialRampToValueAtTime(0.08, start + i * 0.08 + 0.02);
      gain.gain.exponentialRampToValueAtTime(0.0001, start + i * 0.08 + 0.28);
      osc.connect(gain);
      gain.connect(ctx.destination);
      osc.start(start + i * 0.08);
      osc.stop(start + i * 0.08 + 0.3);
    });
    setTimeout(() => {
      ctx.close().catch(() => {});
    }, 650);
  } catch {
    // ignore audio errors
  }
}
