import React, { useState } from "react";
import {
  Award,
  Brain,
  Calendar,
  Compass,
  Download,
  Flame,
  Layers,
  Shield,
  Sparkles,
  Trophy,
  Upload,
  Volume2,
  VolumeX,
  Zap,
} from "lucide-react";
import { FREE_PLAYABLE_PROBLEMS, PROBLEMS, type Track } from "../data/problems";
import {
  computeAchievements,
  computeCalibration,
  countExpertSolves,
  countUnaidedSolves,
  setExpertMode,
  exportProgressJson,
  getLast28DaysCalendar,
  getRankForXp,
  importProgressJson,
  RANK_TIERS,
  type Achievement,
  type ProgressState,
} from "../lib/progress";
import { Cloud, LogIn, LogOut, RefreshCw } from "lucide-react";
import { AppLink } from "../components/AppLink";
import type { AuthSession } from "../lib/authClient";
import type { CloudSyncStatus } from "../components/AuthNavButton";
import type { AuthModalMode } from "../components/AuthModal";
import { EarlyAccessCard } from "../components/EarlyAccessCard";
import { SolvedProofList } from "../components/SolvedProofList";

function BadgeIcon({ icon, unlocked }: { icon: Achievement["icon"]; unlocked: boolean }) {
  const cls = `h-4 w-4 ${unlocked ? "text-emerald-300" : "text-slate-600"}`;
  switch (icon) {
    case "flame":
      return <Flame className={cls} />;
    case "brain":
      return <Brain className={cls} />;
    case "zap":
      return <Zap className={cls} />;
    case "calendar":
      return <Calendar className={cls} />;
    case "shield":
      return <Shield className={cls} />;
    case "layers":
      return <Layers className={cls} />;
    case "trophy":
      return <Trophy className={cls} />;
    case "compass":
      return <Compass className={cls} />;
    default:
      return <Sparkles className={cls} />;
  }
}

export function ProfilePage({
  progress,
  session = null,
  syncStatus = "idle",
  lastSyncedAt = null,
  onUpdateProgress,
  onNavigate,
  onOpenAuth,
  onSyncNow,
  onSignOut,
}: {
  progress: ProgressState;
  session?: AuthSession | null;
  syncStatus?: CloudSyncStatus;
  lastSyncedAt?: string | null;
  onUpdateProgress: (next: ProgressState) => void;
  onNavigate: (path: string) => void;
  onOpenAuth?: (mode?: AuthModalMode) => void;
  onSyncNow?: () => void;
  onSignOut?: () => void;
}) {
  const [importText, setImportText] = useState("");
  const [importStatus, setImportStatus] = useState<string | null>(null);
  const [showImport, setShowImport] = useState(false);

  const rankInfo = getRankForXp(progress.xp);
  const solvedIds = Object.keys(progress.solved);
  const solvedSet = new Set(solvedIds);
  const calendar = getLast28DaysCalendar(progress);
  const badges = computeAchievements(progress);
  const unlockedCount = badges.filter((b) => b.unlocked).length;

  const tracks: Track[] = ["Foundations", "Circuits", "Features", "Safety", "Tracing", "Auditing", "Frontier"];

  const handleDownloadJson = () => {
    const blob = new Blob([exportProgressJson(progress)], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = "glassbox-progress.json";
    a.click();
    URL.revokeObjectURL(url);
  };

  const handleImport = () => {
    const res = importProgressJson(importText);
    if (res.ok) {
      onUpdateProgress(res.state);
      setImportStatus("Progress imported successfully.");
      setImportText("");
      setShowImport(false);
    } else {
      setImportStatus(res.error);
    }
  };

  const unaidedSolves = countUnaidedSolves(progress);
  const expertSolves = countExpertSolves(progress);
  const calibration = computeCalibration(progress);
  const toggleExpertMode = () => {
    onUpdateProgress(setExpertMode(progress, !progress.expertMode));
  };

  const toggleSound = () => {
    const next = { ...progress, soundEnabled: !progress.soundEnabled };
    onUpdateProgress(next);
  };

  return (
    <div className="py-10 space-y-8">
      {/* Account & Cloud Sync Banner */}
      <div className="rounded-xl border border-emerald-500/30 bg-emerald-500/[0.06] px-4 py-3.5 flex flex-col sm:flex-row sm:items-center justify-between gap-3">
        {session ? (
          <>
            <div className="flex items-center gap-2.5 text-xs text-slate-200">
              <Cloud className="h-4 w-4 text-emerald-400 shrink-0" />
              <div>
                <span className="font-semibold text-emerald-300">
                  {syncStatus === "syncing"
                    ? "Syncing…"
                    : syncStatus === "error"
                    ? "Sync paused"
                    : "Synced"}
                </span>{" "}
                to <span className="font-mono text-slate-100">{session.user.email}</span>
                {lastSyncedAt && (
                  <span className="text-slate-400 ml-2">
                    · last saved {new Date(lastSyncedAt).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" })}
                  </span>
                )}
              </div>
            </div>
            <div className="flex items-center gap-2 shrink-0">
              {onSyncNow && (
                <button
                  type="button"
                  onClick={onSyncNow}
                  className="inline-flex items-center gap-1.5 rounded-lg border border-slate-700 bg-surface-1 hover:bg-surface-2 text-slate-200 px-3 py-1.5 text-xs font-medium transition"
                >
                  <RefreshCw className={`h-3.5 w-3.5 ${syncStatus === "syncing" ? "animate-spin" : ""}`} />
                  Sync Now
                </button>
              )}
              {onSignOut && (
                <button
                  type="button"
                  onClick={onSignOut}
                  className="inline-flex items-center gap-1.5 rounded-lg border border-slate-800 bg-surface-0 hover:bg-surface-2 text-slate-400 hover:text-slate-200 px-3 py-1.5 text-xs font-medium transition"
                >
                  <LogOut className="h-3.5 w-3.5" />
                  Sign Out
                </button>
              )}
            </div>
          </>
        ) : (
          <>
            <div className="flex items-center gap-2.5 text-xs text-slate-300">
              <Cloud className="h-4 w-4 text-emerald-400 shrink-0" />
              <span>
                <strong className="text-slate-100">Guest mode</strong> — progress is saved in this browser. Sign in free to sync across devices and unlock all 28 labs.
              </span>
            </div>
            {onOpenAuth && (
              <button
                type="button"
                onClick={() => onOpenAuth("signin")}
                className="shrink-0 inline-flex items-center gap-1.5 rounded-lg bg-emerald-500 hover:bg-emerald-400 text-slate-950 font-semibold px-4 py-1.5 text-xs transition"
              >
                <LogIn className="h-3.5 w-3.5" />
                Sign In / Create Account
              </button>
            )}
          </>
        )}
      </div>

      {/* Header */}
      <div className="flex flex-col sm:flex-row sm:items-end justify-between gap-4">
        <div className="space-y-1.5">
          <div className="inline-flex items-center gap-2 rounded-full border border-emerald-500/30 bg-emerald-500/10 px-3 py-1 text-xs font-mono text-emerald-300">
            <Award className="h-3.5 w-3.5" />
            RESEARCHER PROFILE &amp; TELEMETRY
          </div>
          <h1 className="text-3xl font-bold tracking-tight text-slate-50">
            {rankInfo.current.name}
          </h1>
          <p className="text-sm text-slate-400">
            Local-first progress stored in your browser. Export your JSON snapshot anytime to back up or sync across machines.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <button
            type="button"
            onClick={toggleExpertMode}
            aria-pressed={Boolean(progress.expertMode)}
            title="Expert Mode fades scaffolding: signature-only starter code, collapsed hints, no editorial loading"
            className={`inline-flex items-center gap-1.5 rounded-xl border px-3 py-2 text-xs font-mono transition ${
              progress.expertMode
                ? "border-violet-400/60 bg-violet-500/20 text-violet-200"
                : "border-slate-800 bg-surface-1 hover:bg-surface-2 text-slate-300"
            }`}
          >
            Expert Mode: {progress.expertMode ? "On" : "Off"}
          </button>
          <button
            type="button"
            onClick={toggleSound}
            className="inline-flex items-center gap-1.5 rounded-xl border border-slate-800 bg-surface-1 hover:bg-surface-2 px-3 py-2 text-xs font-mono text-slate-300 transition"
          >
            {progress.soundEnabled ? (
              <>
                <Volume2 className="h-3.5 w-3.5 text-emerald-400" />
                Chime On
              </>
            ) : (
              <>
                <VolumeX className="h-3.5 w-3.5 text-slate-500" />
                Chime Muted
              </>
            )}
          </button>
          <button
            type="button"
            onClick={handleDownloadJson}
            className="inline-flex items-center gap-1.5 rounded-xl border border-slate-800 bg-surface-1 hover:bg-surface-2 px-3 py-2 text-xs font-mono text-slate-300 transition"
          >
            <Download className="h-3.5 w-3.5" />
            Export JSON
          </button>
          <button
            type="button"
            onClick={() => setShowImport((v) => !v)}
            className="inline-flex items-center gap-1.5 rounded-xl border border-slate-800 bg-surface-1 hover:bg-surface-2 px-3 py-2 text-xs font-mono text-slate-300 transition"
          >
            <Upload className="h-3.5 w-3.5" />
            Import JSON
          </button>
        </div>
      </div>

      {showImport && (
        <div className="rounded-2xl border border-slate-800 bg-surface-1 p-4 space-y-3">
          <div className="text-xs font-mono text-slate-300">
            Paste exported Glassbox progress JSON:
          </div>
          <textarea
            value={importText}
            onChange={(e) => setImportText(e.target.value)}
            rows={4}
            placeholder='{"version":2,"xp":250,...}'
            className="w-full rounded-xl border border-slate-800 bg-surface-0 p-3 font-mono text-xs text-slate-200 focus:outline-none focus:border-emerald-500/50"
          />
          <div className="flex items-center gap-3">
            <button
              type="button"
              onClick={handleImport}
              className="rounded-lg bg-emerald-500 hover:bg-emerald-400 text-slate-950 font-semibold px-4 py-1.5 text-xs transition"
            >
              Restore Progress
            </button>
            <button
              type="button"
              onClick={() => setShowImport(false)}
              className="text-xs font-mono text-slate-400 hover:text-slate-200"
            >
              Cancel
            </button>
          </div>
        </div>
      )}

      {importStatus && (
        <div className="rounded-xl border border-emerald-500/30 bg-emerald-500/10 px-4 py-2.5 text-xs font-mono text-emerald-300">
          {importStatus}
        </div>
      )}

      {/* Top Stats Grid */}
      <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
        {/* Rank & XP Card */}
        <div className="rounded-2xl border border-slate-800 bg-surface-1 p-5 space-y-3">
          <div className="flex items-center justify-between text-xs font-mono text-slate-400">
            <span>RESEARCHER RANK</span>
            <span>LVL {rankInfo.current.level}/6</span>
          </div>
          <div className={`text-2xl font-bold ${rankInfo.current.accent}`}>
            {rankInfo.current.name}
          </div>
          <div className="h-2.5 rounded-full bg-slate-800 overflow-hidden">
            <div
              className="h-full rounded-full bg-gradient-to-r from-emerald-500 to-sky-400 transition-all"
              style={{ width: `${Math.max(6, rankInfo.progressPct)}%` }}
            />
          </div>
          <div className="flex items-center justify-between text-xs font-mono text-slate-400">
            <span className="text-slate-200 font-semibold">{progress.xp} XP</span>
            <span>
              {rankInfo.next ? `${rankInfo.xpToNext} XP to ${rankInfo.next.name}` : "Top Rank"}
            </span>
          </div>
        </div>

        {/* Streak & Freeze Card */}
        <div className="rounded-2xl border border-slate-800 bg-surface-1 p-5 space-y-3">
          <div className="flex items-center justify-between text-xs font-mono text-slate-400">
            <span>DAILY STREAK</span>
            <span>BEST: {progress.longestStreak}d</span>
          </div>
          <div className="flex items-center gap-2.5 text-3xl font-bold font-mono text-amber-300">
            <Flame className="h-7 w-7" />
            {progress.currentStreak} day{progress.currentStreak === 1 ? "" : "s"}
          </div>
          <div className="flex items-center gap-2 rounded-lg border border-sky-500/25 bg-sky-500/10 px-3 py-1.5 text-xs font-mono text-sky-300">
            <Shield className="h-3.5 w-3.5 shrink-0" />
            {progress.streakFreezes > 0
              ? `${progress.streakFreezes} Streak Freeze Shield active (auto-protects 1 missed day)`
              : "Reach a 3-day streak to earn an auto Streak Freeze Shield"}
          </div>
        </div>

        {/* Free Labs Solved Card */}
        <div className="rounded-2xl border border-slate-800 bg-surface-1 p-5 space-y-3">
          <div className="flex items-center justify-between text-xs font-mono text-slate-400">
            <span>INTERACTIVE LABS</span>
            <span>DAILY WINS: {progress.dailyCompletedDates.length}</span>
          </div>
          <div className="text-3xl font-bold font-mono text-emerald-300">
            {solvedIds.length}
            <span className="text-base text-slate-500">
              {" "}
              / {FREE_PLAYABLE_PROBLEMS.length} free
            </span>
          </div>
          <AppLink
            href="/paths"
            onNavigate={onNavigate}
            className="inline-block text-xs font-mono text-emerald-300 hover:text-emerald-200 transition"
          >
            View 7-stage Skill Tree →
          </AppLink>
        </div>
      </div>

      {/* v2.1 Mastery Signals: unaided, expert-mode, calibration */}
      <section className="rounded-2xl border border-slate-800 bg-surface-1 p-5 space-y-3">
        <div className="flex items-center justify-between text-xs font-mono text-slate-400">
          <span>MASTERY SIGNALS</span>
          <span>{progress.expertMode ? "EXPERT MODE ON" : "GUIDED MODE"}</span>
        </div>
        <div className="grid grid-cols-1 sm:grid-cols-3 gap-3">
          <div className="rounded-xl border border-slate-800 bg-surface-0 p-4">
            <div className="text-[11px] font-mono text-slate-400">UNAIDED SOLVES</div>
            <div className="text-2xl font-bold font-mono text-emerald-300">{unaidedSolves}</div>
            <div className="text-[11px] text-slate-500">Passed with zero hints revealed</div>
          </div>
          <div className="rounded-xl border border-slate-800 bg-surface-0 p-4">
            <div className="text-[11px] font-mono text-slate-400">EXPERT-MODE SOLVES</div>
            <div className="text-2xl font-bold font-mono text-violet-300">{expertSolves}</div>
            <div className="text-[11px] text-slate-500">Passed with faded scaffolding</div>
          </div>
          <div className="rounded-xl border border-slate-800 bg-surface-0 p-4">
            <div className="text-[11px] font-mono text-slate-400">CALIBRATION SCORE</div>
            <div className="text-2xl font-bold font-mono text-sky-300">
              {calibration.highConfidenceAccuracyPct !== null
                ? `${calibration.highConfidenceAccuracyPct}%`
                : calibration.accuracyPct !== null
                ? `${calibration.accuracyPct}%`
                : "—"}
            </div>
            <div className="text-[11px] text-slate-500">
              {calibration.logged === 0
                ? "Answer a Predict Before Running card in any flagship lab"
                : `${calibration.logged} prediction${calibration.logged === 1 ? "" : "s"} logged · ${calibration.correct} correct${
                    calibration.highConfidenceLogged > 0
                      ? ` · high-confidence accuracy (${calibration.highConfidenceCorrect}/${calibration.highConfidenceLogged})`
                      : " · overall accuracy"
                  }`}
            </div>
          </div>
        </div>
      </section>

      {/* 28-Day Activity Heatmap & Track Mastery */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
        <section className="rounded-2xl border border-slate-800 bg-surface-1 p-5 space-y-4">
          <div className="flex items-center justify-between">
            <h2 className="text-sm font-bold text-slate-100">28-Day Activity Heatmap (UTC)</h2>
            <div className="flex items-center gap-3 text-[11px] font-mono text-slate-400">
              <span className="inline-flex items-center gap-1">
                <span className="h-2.5 w-2.5 rounded-sm bg-emerald-500" /> Active
              </span>
              <span className="inline-flex items-center gap-1">
                <span className="h-2.5 w-2.5 rounded-sm bg-sky-400" /> Freeze
              </span>
              <span className="inline-flex items-center gap-1">
                <span className="h-2.5 w-2.5 rounded-sm bg-slate-800" /> Idle
              </span>
            </div>
          </div>

          <div className="grid grid-cols-7 gap-2">
            {calendar.map((day) => (
              <div
                key={day.dateKey}
                title={`${day.label} (${day.status})`}
                className={`h-10 rounded-lg border flex flex-col items-center justify-center font-mono text-[10px] transition ${
                  day.status === "active"
                    ? "border-emerald-500/50 bg-emerald-500/25 text-emerald-200 font-semibold"
                    : day.status === "frozen"
                    ? "border-sky-500/50 bg-sky-500/25 text-sky-200"
                    : "border-slate-800/80 bg-surface-0 text-slate-500"
                } ${day.isToday ? "ring-2 ring-amber-400/70" : ""}`}
              >
                <span>{day.label.split(" ")[1]}</span>
              </div>
            ))}
          </div>
        </section>

        {/* Track Mastery & Rank Ladder */}
        <section className="rounded-2xl border border-slate-800 bg-surface-1 p-5 space-y-4">
          <h2 className="text-sm font-bold text-slate-100">Track Mastery Breakdown</h2>
          <div className="space-y-3">
            {tracks.map((track) => {
              const all = PROBLEMS.filter((p) => p.track === track);
              const done = all.filter((p) => solvedSet.has(p.id)).length;
              const pct = Math.round((done / all.length) * 100);
              return (
                <div key={track} className="space-y-1">
                  <div className="flex items-center justify-between text-xs font-mono">
                    <span className="text-slate-200">{track}</span>
                    <span className="text-slate-400">
                      {done}/{all.length} ({pct}%)
                    </span>
                  </div>
                  <div className="h-2 rounded-full bg-slate-800 overflow-hidden">
                    <div
                      className="h-full rounded-full bg-emerald-500 transition-all"
                      style={{ width: `${pct}%` }}
                    />
                  </div>
                </div>
              );
            })}
          </div>

          <div className="pt-3 border-t border-slate-800/80">
            <div className="text-[11px] font-mono text-slate-400 mb-2">RANK LADDER</div>
            <div className="flex flex-wrap gap-1.5">
              {RANK_TIERS.map((tier) => (
                <span
                  key={tier.level}
                  className={`rounded-lg border px-2 py-1 text-[11px] font-mono ${
                    progress.xp >= tier.minXp
                      ? "border-emerald-500/40 bg-emerald-500/10 text-emerald-300"
                      : "border-slate-800 bg-surface-0 text-slate-500"
                  }`}
                >
                  {tier.name} ({tier.minXp} XP)
                </span>
              ))}
            </div>
          </div>
        </section>
      </div>

      {/* Solved labs & verifiable receipts */}
      <SolvedProofList progress={progress} onNavigate={onNavigate} />

      {/* Achievements Shelf */}
      <section className="rounded-2xl border border-slate-800 bg-surface-1 p-5 sm:p-6 space-y-4">
        <div className="flex items-center justify-between">
          <h2 className="text-base font-bold text-slate-100">
            Achievements ({unlockedCount}/{badges.length})
          </h2>
          <span className="text-xs font-mono text-slate-400">
            Earn badges through streaks, unassisted solves &amp; track mastery
          </span>
        </div>

        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-3">
          {badges.map((badge) => (
            <div
              key={badge.id}
              className={`rounded-xl border p-4 flex items-start gap-3 transition ${
                badge.unlocked
                  ? "border-emerald-500/35 bg-emerald-500/[0.06]"
                  : "border-slate-800/80 bg-surface-0 opacity-70"
              }`}
            >
              <div
                className={`h-9 w-9 rounded-lg border flex items-center justify-center shrink-0 ${
                  badge.unlocked
                    ? "border-emerald-500/40 bg-emerald-500/15"
                    : "border-slate-800 bg-surface-1"
                }`}
              >
                <BadgeIcon icon={badge.icon} unlocked={badge.unlocked} />
              </div>
              <div className="space-y-0.5">
                <div className="text-sm font-semibold text-slate-100">{badge.title}</div>
                <p className="text-xs text-slate-400 leading-relaxed">{badge.description}</p>
              </div>
            </div>
          ))}
        </div>
      </section>

      {/* Save Progress & Early Access */}
      <EarlyAccessCard source="profile_card" solvedCount={solvedSet.size} compact isSignedIn={Boolean(session)} onOpenAuth={onOpenAuth} />
    </div>
  );
}
