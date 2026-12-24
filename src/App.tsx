import React, { Suspense, lazy, useCallback, useEffect, useState } from "react";
import { Box, Flame, Menu, Sparkles, X } from "lucide-react";
import { LandingPage } from "./pages/LandingPage";

// Route-level code splitting: only the landing page ships in the initial bundle.
// Every other route is fetched on demand as its own chunk.
const ProblemsPage = lazy(() =>
  import("./pages/ProblemsPage").then((m) => ({ default: m.ProblemsPage }))
);
const WorkbenchPage = lazy(() =>
  import("./pages/WorkbenchPage").then((m) => ({ default: m.WorkbenchPage }))
);
const PricingPage = lazy(() =>
  import("./pages/PricingPage").then((m) => ({ default: m.PricingPage }))
);
const PathsPage = lazy(() =>
  import("./pages/PathsPage").then((m) => ({ default: m.PathsPage }))
);
const GuidePage = lazy(() =>
  import("./pages/GuidePage").then((m) => ({ default: m.GuidePage }))
);
const ProfilePage = lazy(() =>
  import("./pages/ProfilePage").then((m) => ({ default: m.ProfilePage }))
);
const CheckoutModal = lazy(() =>
  import("./components/CheckoutModal").then((m) => ({ default: m.CheckoutModal }))
);
const FeedbackWidget = lazy(() =>
  import("./components/FeedbackWidget").then((m) => ({ default: m.FeedbackWidget }))
);
const AuthModal = lazy(() =>
  import("./components/AuthModal").then((m) => ({ default: m.AuthModal }))
);
const LegalPage = lazy(() =>
  import("./pages/LegalPage").then((m) => ({ default: m.LegalPage }))
);
const VerifyPage = lazy(() =>
  import("./pages/VerifyPage").then((m) => ({ default: m.VerifyPage }))
);
const ComparePage = lazy(() =>
  import("./pages/ComparePage").then((m) => ({ default: m.ComparePage }))
);
import { prewarmPyodideInBackground } from "./worker/usePyodideRunner";
import type { LegalDoc } from "./pages/LegalPage";
import type { CompareTarget } from "./pages/ComparePage";
import { AppLink } from "./components/AppLink";
import { AuthNavButton, type CloudSyncStatus } from "./components/AuthNavButton";
import type { AuthModalMode } from "./components/AuthModal";
import { getProblemById, type Problem } from "./data/problems";
import {
  getRankForXp,
  loadProgress,
  recordAttempt,
  recordSolve,
  saveProgress,
  type ProgressState,
  type SolveOutcome,
} from "./lib/progress";
import {
  consumePendingAuthError,
  initAuth,
  onAuthStateChange,
  signOut,
  type AuthSession,
} from "./lib/authClient";
import {
  cancelScheduledPush,
  scheduleCloudProgressPush,
  syncProgressOnLogin,
} from "./lib/progressSync";
import type { PlanCheckoutKey } from "./config/billing";
import { trackEvent } from "./lib/telemetry";

type RouteState =
  | { view: "landing" }
  | { view: "problems" }
  | { view: "paths" }
  | { view: "guide" }
  | { view: "profile" }
  | { view: "pricing" }
  | { view: "legal"; doc: LegalDoc }
  | { view: "verify" }
  | { view: "compare"; target: CompareTarget }
  | { view: "workbench"; problemId: string }
  | { view: "notfound"; path: string };

const BASE_URL = "https://glassbox-psi.vercel.app";

function parseRoute(pathname: string): RouteState {
  const clean = pathname.split("#")[0].split("?")[0].replace(/\/+$/, "") || "/";
  if (clean === "/") return { view: "landing" };
  if (clean === "/problems") return { view: "problems" };
  if (clean === "/paths") return { view: "paths" };
  if (clean === "/guide") return { view: "guide" };
  if (clean === "/profile") return { view: "profile" };
  if (clean === "/pricing") return { view: "pricing" };
  if (clean === "/terms") return { view: "legal", doc: "terms" };
  if (clean === "/privacy") return { view: "legal", doc: "privacy" };
  if (clean === "/refund") return { view: "legal", doc: "refund" };
  if (clean === "/verify") return { view: "verify" };
  if (clean === "/compare/arena") return { view: "compare", target: "arena" };
  if (clean === "/compare/neuronpedia") return { view: "compare", target: "neuronpedia" };
  if (clean === "/workbench") return { view: "workbench", problemId: "01" };
  const match = clean.match(/^\/workbench\/([0-9a-zA-Z_-]+)$/);
  if (match) return { view: "workbench", problemId: match[1] };
  return { view: "notfound", path: clean };
}

function getRouteMeta(route: RouteState): {
  title: string;
  description: string;
  canonicalPath: string;
  noindex?: boolean;
} {
  if (route.view === "problems") {
    return {
      title: "28 Mechanistic Interpretability Challenges — Glassbox",
      description:
        "Filter 28 playable AI interpretability challenges across Foundations, Circuits, Features, Safety, Circuit Tracing, Model Auditing, and Frontier Evals. 15 instant guest labs + 13 unlocked free with a Glassbox account.",
      canonicalPath: "/problems",
    };
  }
  if (route.view === "paths") {
    return {
      title: "Learning Paths & Skill Tree — Glassbox",
      description:
        "Follow the 7-stage Mechanistic Interpretability Skill Tree from Residual Stream Foundations to Causal Circuits, SAEs, Safety Steering, Attribution Graphs, Model Auditing, and Frontier Evals.",
      canonicalPath: "/paths",
    };
  }
  if (route.view === "guide") {
    return {
      title: "Mechanistic Interpretability Field Guide — Glassbox",
      description:
        "Searchable reference cards with equations, failure modes, and the Real-World Production Bridge for TransformerLens, nnsight, SAELens, and circuit-tracer.",
      canonicalPath: "/guide",
    };
  }
  if (route.view === "profile") {
    return {
      title: "Researcher Profile, Streaks & Mastery — Glassbox",
      description:
        "Track your Glassbox researcher rank, XP progression, daily streak, cloud sync status, 28-day activity heatmap, and interpretability achievements.",
      canonicalPath: "/profile",
    };
  }
  if (route.view === "pricing") {
    return {
      title: "Pricing & Founding Pass — Glassbox",
      description:
        "Play all 28 interactive interpretability labs free (15 instant as guest across all 7 tracks + 13 with a free account), or join the early-access waitlist for Pro ($15/mo or $99/yr) and the $49 Founding Pass.",
      canonicalPath: "/pricing",
    };
  }
  if (route.view === "legal") {
    if (route.doc === "terms") {
      return {
        title: "Terms of Service — Glassbox",
        description: "Terms of Service for Glassbox, the in-browser mechanistic interpretability practice platform operated by Sam Joshua S.",
        canonicalPath: "/terms",
      };
    }
    if (route.doc === "privacy") {
      return {
        title: "Privacy Policy — Glassbox",
        description: "How Glassbox handles optional account data, solve progress, and anonymous product telemetry. No third-party ad trackers and no selling of data.",
        canonicalPath: "/privacy",
      };
    }
    return {
      title: "Refund & Cancellation Policy — Glassbox",
      description: "Glassbox refund policy: 14-day full refunds on Pro and Founding Member purchases, plus subscription cancellation terms.",
      canonicalPath: "/refund",
    };
  }
  if (route.view === "verify") {
    return {
      title: "Verify a Proof-of-Solve Receipt — Glassbox Workbench",
      description:
        "Check a Glassbox Workbench Proof-of-Solve receipt. Receipts are sealed with a SHA-256 digest in the browser, so edited links are flagged as invalid. No login required.",
      canonicalPath: "/verify",
    };
  }
  if (route.view === "compare") {
    if (route.target === "arena") {
      return {
        title: "Glassbox Workbench vs. ARENA 3.0 — Honest Comparison",
        description:
          "An honest side-by-side comparison of ARENA 3.0 and Glassbox Workbench, the open-source browser Pyodide coding labs for mechanistic interpretability, and when to use each.",
        canonicalPath: "/compare/arena",
      };
    }
    return {
      title: "Glassbox Workbench vs. Neuronpedia — Honest Comparison",
      description:
        "An honest side-by-side comparison of Neuronpedia and Glassbox Workbench, the open-source browser Pyodide coding labs for mechanistic interpretability, and how to use both together.",
      canonicalPath: "/compare/neuronpedia",
    };
  }
  if (route.view === "workbench") {
    const p = getProblemById(route.problemId);
    if (p) {
      return {
        title: `#${p.id} ${p.title} — Glassbox Workbench`,
        description: `${p.concept}. ${p.graderSummary}. Solve directly in-browser with Python 3.12 + NumPy and live visualizers.`,
        canonicalPath: `/workbench/${p.id}`,
      };
    }
    return {
      title: "Problem Not Found — Glassbox",
      description: "The requested interpretability lab was not found. Browse all 28 Glassbox challenges.",
      canonicalPath: `/workbench/${route.problemId}`,
      noindex: true,
    };
  }
  if (route.view === "notfound") {
    return {
      title: "Page Not Found — Glassbox",
      description: "The requested page does not exist on Glassbox.",
      canonicalPath: route.path,
      noindex: true,
    };
  }
  return {
    title: "Glassbox — Interactive AI & Mechanistic Interpretability Practice",
    description:
      "LeetCode for AI Interpretability. Write real Python hooks, inspect live attention heatmaps & logit lenses, and solve 28 deterministic interpretability labs right in your browser.",
    canonicalPath: "/",
  };
}

function RouteFallback() {
  return (
    <div
      role="status"
      aria-live="polite"
      className="py-24 flex flex-col items-center justify-center gap-3 text-xs font-mono text-slate-500"
    >
      <div className="h-8 w-8 rounded-lg border border-emerald-500/40 bg-emerald-500/10 flex items-center justify-center">
        <div className="h-3 w-3 rounded-full border-2 border-emerald-400 border-t-transparent animate-spin" />
      </div>
      <span>Loading Glassbox lab…</span>
    </div>
  );
}

export default function App() {
  const [route, setRoute] = useState<RouteState>(() => parseRoute(window.location.pathname));
  const [mobileOpen, setMobileOpen] = useState(false);
  const [progress, setProgress] = useState<ProgressState>(() => loadProgress());
  const [checkoutPlan, setCheckoutPlan] = useState<PlanCheckoutKey | null>(null);
  const [checkoutContextTitle, setCheckoutContextTitle] = useState<string | undefined>(undefined);

  // Supabase Auth & Cloud Progress Sync state
  const [session, setSession] = useState<AuthSession | null>(null);
  const [syncStatus, setSyncStatus] = useState<CloudSyncStatus>("idle");
  const [lastSyncedAt, setLastSyncedAt] = useState<string | null>(null);
  const [authModalMode, setAuthModalMode] = useState<AuthModalMode | null>(null);
  const [authCallbackError, setAuthCallbackError] = useState<string | null>(null);

  const solvedIds = Object.keys(progress.solved);
  const rankInfo = getRankForXp(progress.xp);

  const navigate = useCallback((path: string) => {
    const [pathnamePart, hashPart] = path.split("#");
    const targetUrl = hashPart ? `${pathnamePart}#${hashPart}` : pathnamePart;
    if (window.location.pathname + window.location.search + window.location.hash !== targetUrl) {
      window.history.pushState({}, "", targetUrl);
      // Let query-string readers (e.g. /verify?r=...) refresh without a reload.
      window.dispatchEvent(new PopStateEvent("popstate"));
    }
    setRoute(parseRoute(pathnamePart));
    setMobileOpen(false);
    if (hashPart) {
      const tryScroll = (attempts = 0) => {
        const el = document.getElementById(hashPart);
        if (el) {
          el.scrollIntoView({ behavior: "smooth", block: "start" });
        } else if (attempts < 12) {
          setTimeout(() => tryScroll(attempts + 1), 80);
        }
      };
      setTimeout(() => tryScroll(0), 60);
    } else {
      window.scrollTo({ top: 0, behavior: "smooth" });
    }
  }, []);

  const runCloudSync = useCallback(async (activeSession?: AuthSession | null) => {
    setSyncStatus("syncing");
    const result = await syncProgressOnLogin(loadProgress(), activeSession);
    if (result.ok) {
      setProgress(result.merged);
      setLastSyncedAt(result.syncedAt);
      setSyncStatus("synced");
    } else {
      setSyncStatus("error");
    }
  }, []);

  const queueCloudSync = useCallback((next: ProgressState) => {
    scheduleCloudProgressPush(next, {
      delayMs: 1500,
      onSyncStart: () => setSyncStatus("syncing"),
      onSynced: (iso) => {
        setLastSyncedAt(iso);
        setSyncStatus("synced");
      },
      onError: () => setSyncStatus("error"),
    });
  }, []);

  useEffect(() => {
    let mounted = true;
    const unsub = onAuthStateChange((event, nextSession) => {
      if (!mounted) return;
      setSession(nextSession);
      if (event === "SIGNED_IN" && nextSession) {
        void runCloudSync(nextSession);
      } else if (event === "SIGNED_OUT") {
        cancelScheduledPush();
        setSyncStatus("idle");
        setLastSyncedAt(null);
      }
    });

    void initAuth().then(({ session: initial, callbackError }) => {
      if (!mounted) return;
      const stashedError = consumePendingAuthError();
      const pendingError = callbackError ?? stashedError;
      if (pendingError && !initial) {
        setAuthCallbackError(pendingError);
        setAuthModalMode("signin");
      }
      setSession(initial);
      if (initial) {
        void runCloudSync(initial);
      }
    });

    return () => {
      mounted = false;
      unsub();
    };
  }, [runCloudSync]);

  // Background Pyodide prewarm after load + idle, so /workbench/01 opens with a warm sandbox.
  useEffect(() => {
    prewarmPyodideInBackground();
  }, []);

  useEffect(() => {
    const onPop = () => setRoute(parseRoute(window.location.pathname));
    window.addEventListener("popstate", onPop);
    return () => window.removeEventListener("popstate", onPop);
  }, []);

  useEffect(() => {
    const meta = getRouteMeta(route);
    document.title = meta.title;
    const descEl = document.querySelector('meta[name="description"]');
    if (descEl) descEl.setAttribute("content", meta.description);
    const canonicalEl = document.querySelector('link[rel="canonical"]');
    if (canonicalEl) canonicalEl.setAttribute("href", `${BASE_URL}${meta.canonicalPath}`);

    let robotsEl = document.querySelector('meta[name="robots"]');
    if (meta.noindex) {
      if (!robotsEl) {
        robotsEl = document.createElement("meta");
        robotsEl.setAttribute("name", "robots");
        document.head.appendChild(robotsEl);
      }
      robotsEl.setAttribute("content", "noindex, nofollow");
    } else if (robotsEl) {
      robotsEl.setAttribute("content", "index, follow");
    }

    if (!meta.noindex) {
      trackEvent("page_view", {
        pagePath: meta.canonicalPath,
        problemId: route.view === "workbench" ? route.problemId : null,
      });
    }
  }, [route]);

  const handleRecordAttempt = useCallback(
    (problemId: string) => {
      setProgress((prev) => {
        const next = recordAttempt(prev, problemId);
        queueCloudSync(next);
        return next;
      });
    },
    [queueCloudSync]
  );

  const handleRecordSolve = useCallback(
    (problem: Problem, runtimeMs: number, hintsUsed: number, expertSolve?: boolean): SolveOutcome => {
      const outcome = recordSolve(progress, { problem, runtimeMs, hintsUsed, expertSolve });
      saveProgress(outcome.state);
      setProgress(outcome.state);
      queueCloudSync(outcome.state);
      return outcome;
    },
    [progress, queueCloudSync]
  );

  const handleToggleSound = useCallback(() => {
    setProgress((prev) => {
      const next = { ...prev, soundEnabled: !prev.soundEnabled };
      saveProgress(next);
      queueCloudSync(next);
      return next;
    });
  }, [queueCloudSync]);

  const handleUpdateProgress = useCallback(
    (next: ProgressState) => {
      saveProgress(next);
      setProgress(next);
      queueCloudSync(next);
    },
    [queueCloudSync]
  );

  const openProblem = useCallback(
    (id: string) => navigate(`/workbench/${id}`),
    [navigate]
  );

  const openCheckout = useCallback((plan: PlanCheckoutKey, problemTitle?: string) => {
    setCheckoutPlan(plan);
    setCheckoutContextTitle(problemTitle);
  }, []);

  const openAuth = useCallback((mode?: AuthModalMode) => {
    setAuthModalMode(mode ?? "signin");
  }, []);

  const navLinks = [
    { label: "Paths", path: "/paths", active: route.view === "paths" },
    { label: "Problems", path: "/problems", active: route.view === "problems" },
    { label: "Workbench", path: "/workbench/01", active: route.view === "workbench" },
    { label: "Field Guide", path: "/guide", active: route.view === "guide" },
    { label: "Pricing", path: "/pricing", active: route.view === "pricing" },
  ];

  return (
    <div className="min-h-screen flex flex-col bg-surface-0 text-slate-100">
      {/* Header */}
      <header className="sticky top-0 z-40 border-b border-slate-800/80 bg-surface-0/90 backdrop-blur-md">
        <div className="max-w-7xl mx-auto px-4 sm:px-6 h-14 flex items-center justify-between gap-3">
          <AppLink
            href="/"
            onNavigate={navigate}
            className="flex items-center gap-2.5 text-left group shrink-0"
          >
            <div className="h-8 w-8 rounded-lg border border-emerald-500/40 bg-emerald-500/10 flex items-center justify-center text-emerald-400 group-hover:bg-emerald-500/20 transition">
              <Box className="h-4 w-4" />
            </div>
            <div className="flex items-baseline gap-2">
              <span className="font-bold tracking-tight text-slate-50 text-base">Glassbox</span>
              <span className="hidden lg:inline font-mono text-[11px] text-slate-500">
                interp.practice
              </span>
            </div>
          </AppLink>

          <nav className="hidden md:flex items-center gap-1" aria-label="Main navigation">
            {navLinks.map((link) => (
              <AppLink
                key={link.label}
                href={link.path}
                onNavigate={navigate}
                className={`px-3 py-1.5 rounded-lg text-sm transition ${
                  link.active
                    ? "bg-surface-2 text-slate-50 font-medium"
                    : "text-slate-400 hover:text-slate-100 hover:bg-surface-1"
                }`}
              >
                {link.label}
              </AppLink>
            ))}
          </nav>

          {/* Compact Habit HUD + Auth */}
          <div className="hidden md:flex items-center gap-2">
            <AppLink
              href="/profile"
              onNavigate={navigate}
              className={`inline-flex items-center gap-2 rounded-lg border px-2.5 py-1.5 text-xs font-mono transition ${
                route.view === "profile"
                  ? "border-emerald-500/50 bg-emerald-500/15 text-slate-100"
                  : "border-slate-800 bg-surface-1 hover:border-slate-700 text-slate-300"
              }`}
              title="Open Researcher Profile, Streaks & Heatmap"
            >
              <span className="inline-flex items-center gap-1 text-amber-300 font-semibold">
                <Flame className="h-3.5 w-3.5" />
                {progress.currentStreak}d
              </span>
              <span className="text-slate-600">|</span>
              <span className={`${rankInfo.current.accent} font-semibold`}>
                {rankInfo.current.name}
              </span>
              <span className="text-slate-400">· {progress.xp} XP</span>
            </AppLink>

            <AuthNavButton
              session={session}
              syncStatus={syncStatus}
              lastSyncedAt={lastSyncedAt}
              onOpenAuth={openAuth}
              onSyncNow={() => void runCloudSync(session)}
              onSignOut={() => void signOut()}
              onOpenProfile={() => navigate("/profile")}
            />
          </div>

          <button
            type="button"
            onClick={() => setMobileOpen((v) => !v)}
            aria-label="Toggle navigation menu"
            className="md:hidden rounded-lg border border-slate-800 p-2 text-slate-300 hover:bg-surface-1"
          >
            {mobileOpen ? <X className="h-4 w-4" /> : <Menu className="h-4 w-4" />}
          </button>
        </div>

        {/* Mobile Drawer */}
        {mobileOpen && (
          <div className="md:hidden border-t border-slate-800 bg-surface-1 px-4 py-3 space-y-2">
            <AppLink
              href="/profile"
              onNavigate={navigate}
              className="flex items-center justify-between rounded-lg border border-slate-800 bg-surface-0 px-3 py-2 text-xs font-mono"
            >
              <span className="inline-flex items-center gap-1.5 text-amber-300 font-semibold">
                <Flame className="h-3.5 w-3.5" />
                {progress.currentStreak}d streak
              </span>
              <span className="text-emerald-300">
                {rankInfo.current.name} · {progress.xp} XP
              </span>
            </AppLink>

            {navLinks.map((link) => (
              <AppLink
                key={link.label}
                href={link.path}
                onNavigate={navigate}
                className={`block rounded-lg px-3 py-2 text-sm ${
                  link.active
                    ? "bg-surface-2 text-slate-50 font-medium"
                    : "text-slate-300 hover:bg-surface-2/50"
                }`}
              >
                {link.label}
              </AppLink>
            ))}

            <div className="pt-1">
              <AuthNavButton
                variant="mobile"
                session={session}
                syncStatus={syncStatus}
                lastSyncedAt={lastSyncedAt}
                onOpenAuth={(mode) => {
                  setMobileOpen(false);
                  openAuth(mode);
                }}
                onSyncNow={() => void runCloudSync(session)}
                onSignOut={() => {
                  setMobileOpen(false);
                  void signOut();
                }}
              />
            </div>

            <button
              type="button"
              onClick={() => {
                setMobileOpen(false);
                openCheckout("founding");
              }}
              className="w-full mt-2 inline-flex items-center justify-center gap-1.5 rounded-lg border border-emerald-500/40 bg-emerald-500/10 text-emerald-300 font-semibold px-3 py-2 text-xs"
            >
              <Sparkles className="h-3.5 w-3.5" />
              Founding Waitlist ($49)
            </button>
          </div>
        )}
      </header>

      {/* Main Content */}
      <main className="flex-1 max-w-7xl w-full mx-auto px-4 sm:px-6">
        <Suspense fallback={<RouteFallback />}>
        {route.view === "landing" && (
          <LandingPage
            progress={progress}
            isSignedIn={Boolean(session)}
            onNavigate={navigate}
            onOpenCheckout={openCheckout}
            onOpenAuth={openAuth}
          />
        )}
        {route.view === "problems" && (
          <ProblemsPage
            progress={progress}
            isSignedIn={Boolean(session)}
            onNavigate={navigate}
            onOpenCheckout={openCheckout}
          />
        )}
        {route.view === "paths" && (
          <PathsPage
            solvedIds={solvedIds}
            onNavigate={navigate}
            onOpenCheckout={openCheckout}
          />
        )}
        {route.view === "guide" && <GuidePage onNavigate={navigate} />}
        {route.view === "profile" && (
          <ProfilePage
            progress={progress}
            session={session}
            syncStatus={syncStatus}
            lastSyncedAt={lastSyncedAt}
            onUpdateProgress={handleUpdateProgress}
            onNavigate={navigate}
            onOpenAuth={openAuth}
            onSyncNow={() => void runCloudSync(session)}
            onSignOut={() => void signOut()}
          />
        )}
        {route.view === "workbench" && (
          <WorkbenchPage
            problemId={route.problemId}
            progress={progress}
            isSignedIn={Boolean(session)}
            onSelectProblem={openProblem}
            onNavigate={navigate}
            onRecordAttempt={handleRecordAttempt}
            onRecordSolve={handleRecordSolve}
            onToggleSound={handleToggleSound}
            onOpenCheckout={openCheckout}
            onOpenAuth={openAuth}
            onUpdateProgress={handleUpdateProgress}
          />
        )}
        {route.view === "pricing" && (
          <PricingPage
            isSignedIn={Boolean(session)}
            onNavigate={navigate}
            onOpenCheckout={openCheckout}
            onOpenAuth={openAuth}
          />
        )}
        {route.view === "legal" && <LegalPage doc={route.doc} onNavigate={navigate} />}
        {route.view === "verify" && <VerifyPage onNavigate={navigate} />}
        {route.view === "compare" && <ComparePage target={route.target} onNavigate={navigate} />}
        {route.view === "notfound" && (
          <div className="py-20 max-w-xl mx-auto text-center space-y-5">
            <div className="inline-flex items-center gap-2 rounded-full border border-slate-700 bg-surface-1 px-3 py-1 text-xs font-mono text-slate-400">
              404 · NOT FOUND
            </div>
            <h1 className="text-3xl font-bold text-slate-50">Page not found</h1>
            <p className="text-sm text-slate-400">
              We couldn&apos;t find <code className="font-mono text-slate-300">{route.path}</code>. Explore all 28 interactive interpretability challenges instead.
            </p>
            <div className="flex flex-wrap items-center justify-center gap-3 pt-2">
              <AppLink
                href="/workbench/01"
                onNavigate={navigate}
                className="rounded-lg bg-emerald-500 hover:bg-emerald-400 text-slate-950 font-semibold px-5 py-2.5 text-sm transition"
              >
                Open Lab #01
              </AppLink>
              <AppLink
                href="/problems"
                onNavigate={navigate}
                className="rounded-lg border border-slate-700 bg-surface-2 hover:bg-surface-3 text-slate-100 font-medium px-4 py-2.5 text-sm transition"
              >
                All 28 Problems
              </AppLink>
            </div>
          </div>
        )}
        </Suspense>
      </main>

      {/* Footer */}
      <footer className="border-t border-slate-800/80 bg-surface-0 pt-8 pb-20 sm:pb-8 mt-8">
        <div className="max-w-7xl mx-auto px-4 sm:px-6 flex flex-col sm:flex-row items-center justify-between gap-4 text-xs text-slate-500">
          <div className="flex items-center gap-2">
            <span className="font-semibold text-slate-300">Glassbox</span>
            <span>·</span>
            <span>Mechanistic &amp; Safety Interpretability Practice</span>
          </div>
          <div className="flex flex-wrap items-center gap-4 font-mono">
            <AppLink href="/paths" onNavigate={navigate} className="hover:text-slate-300 transition">
              Learning Paths
            </AppLink>
            <AppLink href="/problems" onNavigate={navigate} className="hover:text-slate-300 transition">
              Problems
            </AppLink>
            <AppLink href="/guide" onNavigate={navigate} className="hover:text-slate-300 transition">
              Field Guide
            </AppLink>
            <AppLink href="/profile" onNavigate={navigate} className="hover:text-slate-300 transition">
              Profile
            </AppLink>
            <AppLink href="/verify" onNavigate={navigate} className="hover:text-slate-300 transition">
              Verify Receipt
            </AppLink>
            <AppLink href="/compare/arena" onNavigate={navigate} className="hover:text-slate-300 transition">
              vs. ARENA 3.0
            </AppLink>
            <AppLink href="/compare/neuronpedia" onNavigate={navigate} className="hover:text-slate-300 transition">
              vs. Neuronpedia
            </AppLink>
            <a
              href="https://github.com/Sam-Joshua-S/glassbox/blob/main/CONTRIBUTING.md"
              target="_blank"
              rel="noopener noreferrer"
              className="hover:text-slate-300 transition"
            >
              Contribute a Lab
            </a>
            <AppLink href="/pricing" onNavigate={navigate} className="hover:text-slate-300 transition">
              Pricing
            </AppLink>
            <span className="text-slate-700" aria-hidden="true">|</span>
            <AppLink href="/terms" onNavigate={navigate} className="hover:text-slate-300 transition">
              Terms
            </AppLink>
            <AppLink href="/privacy" onNavigate={navigate} className="hover:text-slate-300 transition">
              Privacy
            </AppLink>
            <AppLink href="/refund" onNavigate={navigate} className="hover:text-slate-300 transition">
              Refund Policy
            </AppLink>
          </div>
        </div>
      </footer>

      <Suspense fallback={null}>
        <FeedbackWidget
          currentPath={getRouteMeta(route).canonicalPath}
          problemId={route.view === "workbench" ? route.problemId : null}
        />
      </Suspense>

      {checkoutPlan && (
        <Suspense fallback={null}>
          <CheckoutModal
            planKey={checkoutPlan}
            contextProblemTitle={checkoutContextTitle}
            solvedCount={solvedIds.length}
            onClose={() => {
              setCheckoutPlan(null);
              setCheckoutContextTitle(undefined);
            }}
          />
        </Suspense>
      )}

      {authModalMode && (
        <Suspense fallback={null}>
          <AuthModal
            isOpen={Boolean(authModalMode)}
            initialMode={authModalMode}
            guestSolvedCount={solvedIds.length}
            guestXp={progress.xp}
            initialError={authCallbackError}
            onClose={() => {
              setAuthModalMode(null);
              setAuthCallbackError(null);
            }}
          />
        </Suspense>
      )}
    </div>
  );
}
