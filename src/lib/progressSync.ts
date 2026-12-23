import { SUPABASE_ANON_KEY, SUPABASE_URL } from "../config/supabase";
import {
  createInitialProgress,
  reconcileStreak,
  saveProgress,
  type ProgressState,
  type SolvedRecord,
} from "./progress";
import { getValidSession, type AuthSession } from "./authClient";

export interface CloudProgressRow {
  user_id: string;
  email: string | null;
  progress: Partial<ProgressState> | null;
  xp: number;
  solved_count: number;
  updated_at: string;
}

export type SyncOnLoginResult =
  | {
      ok: true;
      merged: ProgressState;
      syncedAt: string;
      hadRemoteData: boolean;
      newlyMergedSolves: number;
    }
  | {
      ok: false;
      error: string;
      merged: ProgressState;
    };

function buildRestHeaders(
  accessToken: string,
  extra?: Record<string, string>
): Record<string, string> {
  return {
    "Content-Type": "application/json",
    apikey: SUPABASE_ANON_KEY,
    Authorization: `Bearer ${accessToken}`,
    ...extra,
  };
}

function mergeDateLists(a: string[] | undefined, b: string[] | undefined): string[] {
  const set = new Set<string>();
  for (const d of a ?? []) {
    if (typeof d === "string" && /^\d{4}-\d{2}-\d{2}$/.test(d)) set.add(d);
  }
  for (const d of b ?? []) {
    if (typeof d === "string" && /^\d{4}-\d{2}-\d{2}$/.test(d)) set.add(d);
  }
  return Array.from(set).sort();
}

function normalizeRemoteProgress(raw: Partial<ProgressState> | null | undefined): ProgressState | null {
  if (!raw || typeof raw !== "object") return null;
  const hasSolved = raw.solved && typeof raw.solved === "object" && Object.keys(raw.solved).length > 0;
  const hasXp = typeof raw.xp === "number" && raw.xp > 0;
  const hasDates = Array.isArray(raw.activeDates) && raw.activeDates.length > 0;
  if (!hasSolved && !hasXp && !hasDates) return null;

  return {
    ...createInitialProgress(),
    ...raw,
    version: 2,
    solved: raw.solved && typeof raw.solved === "object" ? raw.solved : {},
    attemptsByProblem:
      raw.attemptsByProblem && typeof raw.attemptsByProblem === "object"
        ? raw.attemptsByProblem
        : {},
    activeDates: Array.isArray(raw.activeDates) ? raw.activeDates : [],
    frozenDates: Array.isArray(raw.frozenDates) ? raw.frozenDates : [],
    dailyCompletedDates: Array.isArray(raw.dailyCompletedDates) ? raw.dailyCompletedDates : [],
  };
}

function mergeSolvedRecord(a: SolvedRecord, b: SolvedRecord): SolvedRecord {
  const earlierSolvedAt =
    a.solvedAt && b.solvedAt
      ? a.solvedAt <= b.solvedAt
        ? a.solvedAt
        : b.solvedAt
      : a.solvedAt || b.solvedAt;

  return {
    solvedAt: earlierSolvedAt,
    bestRuntimeMs: Math.min(a.bestRuntimeMs, b.bestRuntimeMs),
    hintsUsed: Math.min(a.hintsUsed, b.hintsUsed),
    firstTry: a.firstTry || b.firstTry,
    xpEarned: Math.max(a.xpEarned, b.xpEarned),
    ...(a.expertSolve || b.expertSolve ? { expertSolve: true } : {}),
  };
}

function computeStreakMetrics(
  activeDates: string[],
  frozenDates: string[]
): { currentStreak: number; longestStreak: number; lastActiveUtcDate: string | null } {
  const combined = Array.from(new Set([...activeDates, ...frozenDates])).sort();
  if (combined.length === 0) {
    return { currentStreak: 0, longestStreak: 0, lastActiveUtcDate: null };
  }

  let longest = 1;
  let run = 1;
  for (let i = 1; i < combined.length; i++) {
    const prevMs = Date.parse(`${combined[i - 1]}T00:00:00Z`);
    const currMs = Date.parse(`${combined[i]}T00:00:00Z`);
    const diffDays = Math.round((currMs - prevMs) / 86_400_000);
    if (diffDays === 1) {
      run += 1;
      if (run > longest) longest = run;
    } else if (diffDays > 1) {
      run = 1;
    }
  }

  // Trailing consecutive run ending at the most recent active/frozen date
  let trailing = 1;
  for (let i = combined.length - 1; i > 0; i--) {
    const currMs = Date.parse(`${combined[i]}T00:00:00Z`);
    const prevMs = Date.parse(`${combined[i - 1]}T00:00:00Z`);
    if (Math.round((currMs - prevMs) / 86_400_000) === 1) {
      trailing += 1;
    } else {
      break;
    }
  }

  const lastActiveUtcDate =
    activeDates.length > 0 ? activeDates[activeDates.length - 1] : combined[combined.length - 1];

  return {
    currentStreak: trailing,
    longestStreak: longest,
    lastActiveUtcDate,
  };
}

/**
 * Lossless bidirectional merge between local guest progress and cloud progress.
 * Guarantees signing in NEVER wipes guest solves, XP, streaks, or activity history.
 */
export function mergeProgressStates(
  local: ProgressState,
  remoteRaw: Partial<ProgressState> | null | undefined,
  now: Date = new Date()
): ProgressState {
  const remote = normalizeRemoteProgress(remoteRaw);
  if (!remote) {
    return reconcileStreak(local, now);
  }

  // 1. Union of solved problem records (keeping best runtime, fewest hints, max XP)
  const solved: Record<string, SolvedRecord> = { ...local.solved };
  for (const [problemId, remoteRec] of Object.entries(remote.solved)) {
    const localRec = solved[problemId];
    solved[problemId] = localRec ? mergeSolvedRecord(localRec, remoteRec) : remoteRec;
  }

  // 2. Max attempts per problem
  const attemptsByProblem: Record<string, number> = { ...local.attemptsByProblem };
  for (const [problemId, count] of Object.entries(remote.attemptsByProblem)) {
    attemptsByProblem[problemId] = Math.max(attemptsByProblem[problemId] ?? 0, count ?? 0);
  }

  // 3. Union of calendar dates
  const activeDates = mergeDateLists(local.activeDates, remote.activeDates);
  const frozenDates = mergeDateLists(local.frozenDates, remote.frozenDates);
  const dailyCompletedDates = mergeDateLists(local.dailyCompletedDates, remote.dailyCompletedDates);

  // 4. XP: never decrease, and ensure newly merged solves from both sides are accounted for
  const mergedSolvedXpSum = Object.values(solved).reduce((sum, r) => sum + (r.xpEarned || 0), 0);
  const xp = Math.max(local.xp, remote.xp, mergedSolvedXpSum);

  // 5. Recompute streak from merged activity calendar, preserving best historical streak
  const streakMetrics = computeStreakMetrics(activeDates, frozenDates);
  const longestStreak = Math.max(
    local.longestStreak,
    remote.longestStreak,
    streakMetrics.longestStreak
  );

  const combined: ProgressState = {
    version: 2,
    solved,
    attemptsByProblem,
    xp,
    currentStreak: Math.max(streakMetrics.currentStreak, 0),
    longestStreak,
    lastActiveUtcDate: streakMetrics.lastActiveUtcDate,
    activeDates,
    frozenDates,
    streakFreezes: Math.max(local.streakFreezes, remote.streakFreezes),
    freezeAwardedAtStreak3: local.freezeAwardedAtStreak3 || remote.freezeAwardedAtStreak3,
    dailyCompletedDates,
    // Keep this device's sound preference
    soundEnabled: local.soundEnabled,
    // v2.1: keep this device's Expert Mode preference; dismissed suggestion stays dismissed
    expertMode: local.expertMode === true,
    expertSuggestionDismissed:
      local.expertSuggestionDismissed === true || remote.expertSuggestionDismissed === true,
    predictions: { ...(remote.predictions ?? {}), ...(local.predictions ?? {}) },
  };

  return reconcileStreak(combined, now);
}

export async function fetchCloudProgress(
  session: AuthSession
): Promise<{ ok: true; row: CloudProgressRow | null } | { ok: false; error: string }> {
  try {
    const userId = encodeURIComponent(session.user.id);
    const url = `${SUPABASE_URL}/rest/v1/user_progress?user_id=eq.${userId}&select=user_id,email,progress,xp,solved_count,updated_at`;
    const res = await fetch(url, {
      method: "GET",
      headers: buildRestHeaders(session.access_token, { Accept: "application/json" }),
    });

    if (!res.ok) {
      return { ok: false, error: `Could not fetch cloud progress (HTTP ${res.status}).` };
    }

    const rows = (await res.json()) as CloudProgressRow[];
    return { ok: true, row: Array.isArray(rows) && rows.length > 0 ? rows[0] : null };
  } catch {
    return { ok: false, error: "Network error while loading cloud progress." };
  }
}

export async function pushCloudProgress(
  session: AuthSession,
  progress: ProgressState
): Promise<{ ok: true; syncedAt: string } | { ok: false; error: string }> {
  const syncedAt = new Date().toISOString();
  try {
    const res = await fetch(`${SUPABASE_URL}/rest/v1/user_progress?on_conflict=user_id`, {
      method: "POST",
      headers: buildRestHeaders(session.access_token, {
        Prefer: "resolution=merge-duplicates,return=minimal",
      }),
      body: JSON.stringify({
        user_id: session.user.id,
        email: session.user.email,
        progress,
        xp: Math.max(0, Math.floor(progress.xp)),
        solved_count: Object.keys(progress.solved).length,
        updated_at: syncedAt,
      }),
    });

    if (!res.ok) {
      return { ok: false, error: `Could not save cloud progress (HTTP ${res.status}).` };
    }

    return { ok: true, syncedAt };
  } catch {
    return { ok: false, error: "Network error while syncing progress to cloud." };
  }
}

/**
 * Full bidirectional sync on sign-in or manual sync:
 * 1) Fetches remote row (if any)
 * 2) Losslessly merges local + remote
 * 3) Persists merged state to localStorage
 * 4) Upserts merged state back to public.user_progress
 */
export async function syncProgressOnLogin(
  localProgress: ProgressState,
  explicitSession?: AuthSession | null
): Promise<SyncOnLoginResult> {
  const session = explicitSession ?? (await getValidSession());
  if (!session) {
    return { ok: false, error: "Not signed in.", merged: localProgress };
  }

  const fetched = await fetchCloudProgress(session);
  if (!fetched.ok) {
    return { ok: false, error: fetched.error, merged: localProgress };
  }

  const localSolvedBefore = Object.keys(localProgress.solved).length;
  const merged = mergeProgressStates(localProgress, fetched.row?.progress);
  const newlyMergedSolves = Math.max(0, Object.keys(merged.solved).length - localSolvedBefore);

  saveProgress(merged);

  const pushed = await pushCloudProgress(session, merged);
  if (!pushed.ok) {
    return { ok: false, error: pushed.error, merged };
  }

  return {
    ok: true,
    merged,
    syncedAt: pushed.syncedAt,
    hadRemoteData: Boolean(fetched.row),
    newlyMergedSolves,
  };
}

let pushTimer: number | null = null;
let pendingProgress: ProgressState | null = null;

export function cancelScheduledPush(): void {
  if (pushTimer !== null && typeof window !== "undefined") {
    window.clearTimeout(pushTimer);
    pushTimer = null;
  }
  pendingProgress = null;
}

/**
 * Debounced cloud push whenever local progress changes (solve, attempt, sound toggle).
 * Safe to call even for guests — no-ops immediately if no active session exists.
 */
export function scheduleCloudProgressPush(
  progress: ProgressState,
  options?: {
    delayMs?: number;
    onSyncStart?: () => void;
    onSynced?: (syncedAt: string) => void;
    onError?: (error: string) => void;
  }
): void {
  pendingProgress = progress;
  if (pushTimer !== null && typeof window !== "undefined") {
    window.clearTimeout(pushTimer);
    pushTimer = null;
  }

  const delayMs = options?.delayMs ?? 1500;
  if (typeof window === "undefined") return;

  pushTimer = window.setTimeout(async () => {
    pushTimer = null;
    const snapshot = pendingProgress;
    pendingProgress = null;
    if (!snapshot) return;

    const session = await getValidSession();
    if (!session) return;

    options?.onSyncStart?.();
    const res = await pushCloudProgress(session, snapshot);
    if (res.ok) {
      options?.onSynced?.(res.syncedAt);
    } else {
      options?.onError?.(res.error);
    }
  }, delayMs);
}
