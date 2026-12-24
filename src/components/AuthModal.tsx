import React, { useEffect, useState } from "react";
import {
  CheckCircle2,
  Cloud,
  Eye,
  EyeOff,
  KeyRound,
  Loader2,
  Mail,
  ShieldCheck,
  Sparkles,
  X,
} from "lucide-react";
import { trackEvent } from "../lib/telemetry";
import {
  sendMagicLink,
  signInWithGitHub,
  signInWithPassword,
  signUpWithPassword,
  type AuthSession,
} from "../lib/authClient";

export type AuthModalMode = "signin" | "signup" | "magic";

export function AuthModal({
  isOpen,
  initialMode = "signin",
  guestSolvedCount = 0,
  guestXp = 0,
  onClose,
  onAuthenticated,
  initialError = null,
}: {
  isOpen: boolean;
  initialMode?: AuthModalMode;
  guestSolvedCount?: number;
  guestXp?: number;
  onClose: () => void;
  onAuthenticated?: (session: AuthSession) => void;
  /** Error returned by an OAuth / email-link callback, shown on open. */
  initialError?: string | null;
}) {
  const [mode, setMode] = useState<AuthModalMode>(initialMode);
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [showPassword, setShowPassword] = useState(false);
  const [submitting, setSubmitting] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [successMsg, setSuccessMsg] = useState<string | null>(null);
  const [githubLoading, setGithubLoading] = useState(false);

  useEffect(() => {
    if (isOpen) {
      setMode(initialMode);
      setErrorMsg(initialError);
      setSuccessMsg(null);
      setGithubLoading(false);
    }
  }, [isOpen, initialMode, initialError]);

  useEffect(() => {
    // Returning via the browser Back button from GitHub restores this page from
    // bfcache with the loading state frozen; reset it.
    const onPageShow = (e: PageTransitionEvent) => {
      if (e.persisted) setGithubLoading(false);
    };
    window.addEventListener("pageshow", onPageShow);
    return () => window.removeEventListener("pageshow", onPageShow);
  }, []);

  useEffect(() => {
    if (!isOpen) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") onClose();
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [isOpen, onClose]);

  if (!isOpen) return null;

  const handleGitHub = async () => {
    if (githubLoading || submitting) return;
    setGithubLoading(true);
    setErrorMsg(null);
    setSuccessMsg(null);
    trackEvent("auth_start", {
      pagePath: window.location.pathname || "/",
      metadata: { provider: "github", source: "modal", mode },
    });
    const res = await signInWithGitHub();
    if (!res.ok) {
      setGithubLoading(false);
      setErrorMsg(res.error);
    }
    // On success the browser navigates to GitHub; keep the loading state.
  };

  const switchMode = (next: AuthModalMode) => {
    setMode(next);
    setErrorMsg(null);
    setSuccessMsg(null);
  };

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (submitting) return;
    setSubmitting(true);
    setErrorMsg(null);
    setSuccessMsg(null);

    try {
      trackEvent("auth_start", {
        pagePath: window.location.pathname || "/",
        metadata: {
          provider: mode === "magic" ? "magic_link" : mode === "signup" ? "email_signup" : "email_signin",
          source: "modal",
        },
      });
      if (mode === "magic") {
        const res = await sendMagicLink(email);
        if (res.ok) {
          setSuccessMsg(res.message);
        } else {
          setErrorMsg(res.error);
        }
        return;
      }

      const res =
        mode === "signup"
          ? await signUpWithPassword(email, password)
          : await signInWithPassword(email, password);

      if (!res.ok) {
        setErrorMsg(res.error);
        return;
      }

      if (res.needsEmailConfirmation) {
        setSuccessMsg(res.message);
        return;
      }

      onAuthenticated?.(res.session);
      onClose();
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-black/75 backdrop-blur-sm p-4"
      role="dialog"
      aria-modal="true"
      aria-labelledby="glassbox-auth-title"
      onClick={onClose}
    >
      <div
        className="w-full max-w-md rounded-xl border border-slate-800 bg-surface-1 shadow-2xl overflow-hidden"
        onClick={(e) => e.stopPropagation()}
      >
        {/* Header */}
        <div className="flex items-center justify-between border-b border-slate-800 px-5 py-4">
          <div className="flex items-center gap-2">
            <Cloud className="h-4 w-4 text-emerald-400" />
            <h3 id="glassbox-auth-title" className="text-sm font-semibold text-slate-100">
              {mode === "signup"
                ? "Create Glassbox Account"
                : mode === "magic"
                ? "Passwordless Magic Link"
                : "Sign In to Glassbox"}
            </h3>
          </div>
          <button
            type="button"
            onClick={onClose}
            className="text-slate-400 hover:text-slate-200 p-1 rounded transition"
            aria-label="Close sign in dialog"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        <div className="p-5 space-y-4 text-sm">
          {/* Guest Progress Preservation Banner */}
          <div className="rounded-lg border border-emerald-500/25 bg-emerald-500/10 px-3.5 py-2.5 flex items-start gap-2.5">
            <ShieldCheck className="h-4 w-4 text-emerald-400 shrink-0 mt-0.5" />
            <p className="text-xs text-emerald-100/90 leading-relaxed">
              {guestSolvedCount > 0 || guestXp > 0 ? (
                <>
                  Your guest solves (
                  <span className="font-mono font-semibold text-emerald-300">
                    {guestSolvedCount} solved · {guestXp} XP
                  </span>
                  ) will merge automatically — nothing is overwritten.
                </>
              ) : (
                <>
                  Your guest solves will merge automatically. Sign in to sync XP, streaks, and
                  solved labs across all your devices.
                </>
              )}
            </p>
          </div>

          {/* GitHub OAuth */}
          {!successMsg && (
            <div className="space-y-3.5">
              <button
                type="button"
                onClick={handleGitHub}
                disabled={githubLoading || submitting}
                className="w-full inline-flex items-center justify-center gap-2.5 rounded-lg border border-slate-700 bg-slate-100 hover:bg-white disabled:opacity-60 disabled:cursor-not-allowed text-slate-950 font-semibold px-4 py-2.5 text-sm transition shadow-sm"
                aria-label="Continue with GitHub"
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

              {errorMsg && (
                <div
                  role="alert"
                  className="rounded-lg border border-rose-500/35 bg-rose-500/10 px-3 py-2 text-xs text-rose-200 leading-relaxed"
                >
                  {errorMsg}
                </div>
              )}

              <div className="flex items-center gap-3" aria-hidden="true">
                <span className="h-px flex-1 bg-slate-800" />
                <span className="text-[11px] uppercase tracking-wider text-slate-500">
                  or continue with email
                </span>
                <span className="h-px flex-1 bg-slate-800" />
              </div>
            </div>
          )}

          {/* Mode Tabs */}
          <div
            className="grid grid-cols-3 gap-1 rounded-lg border border-slate-800 bg-surface-0 p-1"
            role="tablist"
            aria-label="Authentication method"
          >
            {(
              [
                { id: "signin", label: "Sign In" },
                { id: "signup", label: "Create Account" },
                { id: "magic", label: "Magic Link" },
              ] as const
            ).map((tab) => (
              <button
                key={tab.id}
                type="button"
                role="tab"
                aria-selected={mode === tab.id}
                onClick={() => switchMode(tab.id)}
                className={`rounded-md px-2.5 py-1.5 text-xs font-medium transition ${
                  mode === tab.id
                    ? "bg-surface-2 text-slate-50 shadow-sm"
                    : "text-slate-400 hover:text-slate-200"
                }`}
              >
                {tab.label}
              </button>
            ))}
          </div>

          {/* Success State (Email Confirmation / Magic Link Sent) */}
          {successMsg ? (
            <div className="rounded-lg border border-emerald-500/35 bg-emerald-500/10 p-4 space-y-3">
              <div className="flex items-start gap-2.5">
                <CheckCircle2 className="h-5 w-5 text-emerald-400 shrink-0 mt-0.5" />
                <div className="space-y-1">
                  <div className="text-sm font-semibold text-emerald-200">Check your inbox</div>
                  <p className="text-xs text-slate-300 leading-relaxed">{successMsg}</p>
                </div>
              </div>
              <div className="flex items-center justify-end gap-2 pt-1">
                <button
                  type="button"
                  onClick={() => setSuccessMsg(null)}
                  className="rounded-lg border border-slate-700 px-3 py-1.5 text-xs text-slate-300 hover:bg-surface-2 transition"
                >
                  Use another email
                </button>
                <button
                  type="button"
                  onClick={onClose}
                  className="rounded-lg bg-emerald-500 hover:bg-emerald-400 text-slate-950 font-semibold px-3.5 py-1.5 text-xs transition"
                >
                  Keep solving
                </button>
              </div>
            </div>
          ) : (
            <form onSubmit={handleSubmit} className="space-y-3.5">
              {/* Email */}
              <div className="space-y-1.5">
                <label
                  htmlFor="glassbox-auth-email"
                  className="block text-xs font-medium text-slate-300"
                >
                  Email address
                </label>
                <div className="relative">
                  <Mail className="h-4 w-4 text-slate-500 absolute left-3 top-1/2 -translate-y-1/2 pointer-events-none" />
                  <input
                    id="glassbox-auth-email"
                    type="email"
                    required
                    autoComplete="email"
                    value={email}
                    onChange={(e) => setEmail(e.target.value)}
                    placeholder="researcher@lab.org"
                    className="w-full rounded-lg border border-slate-800 bg-surface-0 pl-9 pr-3 py-2 text-sm text-slate-100 placeholder:text-slate-500 focus:border-emerald-500/60 focus:outline-none focus:ring-1 focus:ring-emerald-500/40"
                  />
                </div>
              </div>

              {/* Password (hidden in Magic Link mode) */}
              {mode !== "magic" && (
                <div className="space-y-1.5">
                  <label
                    htmlFor="glassbox-auth-password"
                    className="block text-xs font-medium text-slate-300"
                  >
                    Password
                  </label>
                  <div className="relative">
                    <KeyRound className="h-4 w-4 text-slate-500 absolute left-3 top-1/2 -translate-y-1/2 pointer-events-none" />
                    <input
                      id="glassbox-auth-password"
                      type={showPassword ? "text" : "password"}
                      required
                      minLength={mode === "signup" ? 6 : 1}
                      autoComplete={mode === "signup" ? "new-password" : "current-password"}
                      value={password}
                      onChange={(e) => setPassword(e.target.value)}
                      placeholder={mode === "signup" ? "At least 6 characters" : "Enter your password"}
                      className="w-full rounded-lg border border-slate-800 bg-surface-0 pl-9 pr-10 py-2 text-sm text-slate-100 placeholder:text-slate-500 focus:border-emerald-500/60 focus:outline-none focus:ring-1 focus:ring-emerald-500/40"
                    />
                    <button
                      type="button"
                      onClick={() => setShowPassword((v) => !v)}
                      className="absolute right-2.5 top-1/2 -translate-y-1/2 text-slate-500 hover:text-slate-300 p-1"
                      aria-label={showPassword ? "Hide password" : "Show password"}
                    >
                      {showPassword ? <EyeOff className="h-4 w-4" /> : <Eye className="h-4 w-4" />}
                    </button>
                  </div>
                </div>
              )}

              <button
                type="submit"
                disabled={submitting || githubLoading}
                className="w-full inline-flex items-center justify-center gap-2 rounded-lg bg-emerald-500 hover:bg-emerald-400 disabled:opacity-60 disabled:cursor-not-allowed text-slate-950 font-semibold px-4 py-2.5 text-sm transition"
              >
                {submitting ? (
                  <>
                    <Loader2 className="h-4 w-4 animate-spin" />
                    {mode === "magic"
                      ? "Sending Magic Link…"
                      : mode === "signup"
                      ? "Creating account…"
                      : "Signing in…"}
                  </>
                ) : mode === "magic" ? (
                  <>
                    <Sparkles className="h-4 w-4" />
                    Send Magic Link
                  </>
                ) : mode === "signup" ? (
                  "Create Account & Sync"
                ) : (
                  "Sign In & Sync Progress"
                )}
              </button>

              <p className="text-[11px] text-center text-slate-500">
                No account required to solve — guest progress stays saved in this browser.
              </p>
            </form>
          )}
        </div>
      </div>
    </div>
  );
}
