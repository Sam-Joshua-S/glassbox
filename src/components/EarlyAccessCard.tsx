import React, { useState } from "react";
import { CheckCircle2, Cloud, LogIn, Mail, Sparkles } from "lucide-react";
import { submitSignup } from "../lib/supabase";
import { trackEvent } from "../lib/telemetry";

export function EarlyAccessCard({
  source,
  solvedCount,
  compact = false,
  isSignedIn = false,
  onOpenAuth,
}: {
  source: "landing_card" | "profile_card";
  solvedCount: number;
  compact?: boolean;
  isSignedIn?: boolean;
  onOpenAuth?: (mode?: "signin" | "signup") => void;
}) {
  const [email, setEmail] = useState("");
  const [status, setStatus] = useState<"idle" | "submitting" | "success" | "duplicate" | "error">("idle");
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (status === "submitting") return;
    setStatus("submitting");
    setErrorMsg(null);

    const res = await submitSignup({
      email,
      planInterest: "early_access",
      source,
      solvedCount,
    });

    if (res.ok) {
      trackEvent("signup_submit", {
        metadata: { source, plan_interest: "early_access", duplicate: Boolean(res.duplicate) },
      });
      setStatus(res.duplicate ? "duplicate" : "success");
      setEmail("");
    } else {
      setStatus("error");
      setErrorMsg(res.error);
    }
  };

  return (
    <section
      className={`rounded-2xl border border-slate-800 bg-surface-1 ${
        compact ? "p-5" : "p-6 sm:p-8"
      }`}
    >
      <div className="flex flex-col lg:flex-row lg:items-center justify-between gap-5">
        <div className="space-y-1.5 max-w-xl">
          <div className="inline-flex items-center gap-1.5 text-xs font-mono text-emerald-400 uppercase tracking-wider">
            {isSignedIn ? <Cloud className="h-3.5 w-3.5" /> : <Sparkles className="h-3.5 w-3.5" />}
            {isSignedIn ? "Cloud Sync Active · Early Access" : "Cloud Progress Sync & Early Access"}
          </div>
          <h2 className={`font-bold text-slate-50 ${compact ? "text-base" : "text-xl"}`}>
            {isSignedIn
              ? "Get notified when new interpretability packs drop"
              : "Sign in to sync progress & unlock all 28 labs free"}
          </h2>
          <p className="text-xs sm:text-sm text-slate-400 leading-relaxed">
            {isSignedIn
              ? "Your XP, streaks, and solved labs sync automatically. Drop your email for upcoming lab packs and Founding Pass launch invites."
              : "Create a free Glassbox account to sync streaks across devices and unlock all 13 advanced labs immediately, or join the waitlist below for updates."}
          </p>
          {!isSignedIn && onOpenAuth && (
            <div className="pt-2">
              <button
                type="button"
                onClick={() => onOpenAuth("signup")}
                className="inline-flex items-center gap-2 rounded-lg border border-emerald-500/40 bg-emerald-500/10 hover:bg-emerald-500/20 text-emerald-300 font-semibold px-4 py-2 text-xs transition"
              >
                <LogIn className="h-3.5 w-3.5" />
                Sign In / Create Free Account
              </button>
            </div>
          )}
        </div>

        <div className="w-full lg:w-auto lg:min-w-[360px]">
          {status === "success" || status === "duplicate" ? (
            <div
              role="status"
              className="rounded-xl border border-emerald-500/35 bg-emerald-500/10 px-4 py-3 flex items-center gap-2.5 text-xs sm:text-sm text-emerald-200"
            >
              <CheckCircle2 className="h-4 w-4 text-emerald-400 shrink-0" />
              <span>
                {status === "duplicate"
                  ? "You're already on the list — we'll notify you first."
                  : "You're on the early-access list! We'll reach out as new labs drop."}
              </span>
            </div>
          ) : (
            <form onSubmit={handleSubmit} className="space-y-2">
              <div className="flex flex-col sm:flex-row gap-2">
                <label className="relative flex-1">
                  <span className="sr-only">Email address</span>
                  <Mail className="h-4 w-4 text-slate-500 absolute left-3 top-1/2 -translate-y-1/2 pointer-events-none" />
                  <input
                    type="email"
                    required
                    value={email}
                    onChange={(e) => setEmail(e.target.value)}
                    placeholder="you@domain.com"
                    aria-label="Email for early access"
                    className="w-full rounded-lg border border-slate-700 bg-surface-0 pl-9 pr-3 py-2.5 text-sm text-slate-100 placeholder:text-slate-500 focus:border-emerald-500 focus:outline-none"
                  />
                </label>
                <button
                  type="submit"
                  disabled={status === "submitting"}
                  className="rounded-lg bg-emerald-500 hover:bg-emerald-400 disabled:opacity-60 text-slate-950 font-semibold px-4 py-2.5 text-sm transition shrink-0"
                >
                  {status === "submitting" ? "Joining…" : "Join Waitlist"}
                </button>
              </div>
              {errorMsg && (
                <p role="alert" className="text-xs text-rose-400">
                  {errorMsg}
                </p>
              )}
            </form>
          )}
        </div>
      </div>
    </section>
  );
}
