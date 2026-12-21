import React, { useState } from "react";
import { CheckCircle2, ExternalLink, Lock, Mail, ShieldCheck, X } from "lucide-react";
import { BILLING_PLANS, type PlanCheckoutKey } from "../config/billing";
import { submitSignup } from "../lib/supabase";
import { trackEvent } from "../lib/telemetry";

export function CheckoutModal({
  planKey,
  contextProblemTitle,
  solvedCount = 0,
  onClose,
}: {
  planKey: PlanCheckoutKey | null;
  contextProblemTitle?: string | null;
  solvedCount?: number;
  onClose: () => void;
}) {
  const [email, setEmail] = useState("");
  const [status, setStatus] = useState<"idle" | "submitting" | "success" | "duplicate" | "error">("idle");
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  if (!planKey) return null;
  const plan = BILLING_PLANS[planKey];

  const handleWaitlistSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (status === "submitting") return;
    setStatus("submitting");
    setErrorMsg(null);

    const res = await submitSignup({
      email,
      planInterest: planKey,
      source: "checkout_modal",
      contextProblem: contextProblemTitle ?? null,
      solvedCount,
    });

    if (res.ok) {
      trackEvent("signup_submit", {
        metadata: {
          source: "checkout_modal",
          plan_interest: planKey,
          duplicate: Boolean(res.duplicate),
        },
      });
      setStatus(res.duplicate ? "duplicate" : "success");
      setEmail("");
    } else {
      setStatus("error");
      setErrorMsg(res.error);
    }
  };

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-black/75 backdrop-blur-sm p-4"
      onClick={onClose}
    >
      <div
        className="w-full max-w-md rounded-xl border border-slate-800 bg-surface-1 shadow-2xl overflow-hidden"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="flex items-center justify-between border-b border-slate-800 px-5 py-4">
          <div className="flex items-center gap-2">
            <Lock className="h-4 w-4 text-emerald-400" />
            <h3 className="text-sm font-semibold text-slate-100">{plan.label}</h3>
          </div>
          <button
            type="button"
            onClick={onClose}
            className="text-slate-400 hover:text-slate-200 p-1 rounded"
            aria-label="Close modal"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        <div className="p-5 space-y-4 text-sm">
          {contextProblemTitle && (
            <div className="rounded-lg border border-amber-500/30 bg-amber-500/10 px-3.5 py-2.5 text-xs text-amber-200">
              <span className="font-semibold">{contextProblemTitle}</span> is part of the advanced curriculum (Circuits, SAEs, Safety, Model Auditing, and Frontier Evals).
            </div>
          )}

          <div className="flex items-baseline justify-between rounded-lg border border-slate-800 bg-surface-0 px-4 py-3">
            <span className="text-slate-400">Selected plan</span>
            <span className="font-mono text-base font-semibold text-emerald-400">{plan.priceLabel}</span>
          </div>

          {plan.url ? (
            <div className="space-y-3">
              <p className="text-slate-300 leading-relaxed">
                Checkout is handled securely via our Merchant of Record (global tax &amp; invoice compliance included).
              </p>
              <a
                href={plan.url}
                target="_blank"
                rel="noopener noreferrer"
                className="w-full inline-flex items-center justify-center gap-2 rounded-lg bg-emerald-500 hover:bg-emerald-400 text-slate-950 font-semibold px-4 py-2.5 transition"
              >
                Continue to Secure Checkout
                <ExternalLink className="h-4 w-4" />
              </a>
            </div>
          ) : (
            <div className="space-y-3">
              <div className="rounded-lg border border-slate-800 bg-surface-2/60 p-3.5 space-y-1.5">
                <div className="text-xs font-semibold uppercase tracking-wider text-emerald-400">
                  {planKey === "founding"
                    ? "Join Founding Member Waitlist"
                    : "Join Early Access Waitlist"}
                </div>
                <p className="text-xs text-slate-300 leading-relaxed">
                  All 15 Free instant guest problems run live in your browser right now with zero signup. Drop your email to lock in {plan.priceLabel} launch access and get notified as soon as Pro checkout opens.
                </p>
              </div>

              {status === "success" || status === "duplicate" ? (
                <div
                  role="status"
                  className="rounded-lg border border-emerald-500/35 bg-emerald-500/10 p-3.5 flex items-start gap-2.5 text-xs text-emerald-200"
                >
                  <CheckCircle2 className="h-4 w-4 text-emerald-400 shrink-0 mt-0.5" />
                  <span>
                    {status === "duplicate"
                      ? "You're already on the list — we'll notify you first."
                      : "You're on the list! We'll email you first when Founding Pass & Pro labs open."}
                  </span>
                </div>
              ) : (
                <form onSubmit={handleWaitlistSubmit} className="space-y-2.5">
                  <label className="relative block">
                    <span className="sr-only">Email address</span>
                    <Mail className="h-4 w-4 text-slate-500 absolute left-3 top-1/2 -translate-y-1/2 pointer-events-none" />
                    <input
                      type="email"
                      required
                      value={email}
                      onChange={(e) => setEmail(e.target.value)}
                      placeholder="you@domain.com"
                      aria-label="Email address for waitlist"
                      className="w-full rounded-lg border border-slate-700 bg-surface-0 pl-9 pr-3 py-2.5 text-sm text-slate-100 placeholder:text-slate-500 focus:border-emerald-500 focus:outline-none"
                    />
                  </label>
                  {errorMsg && (
                    <p role="alert" className="text-xs text-rose-400">
                      {errorMsg}
                    </p>
                  )}
                  <button
                    type="submit"
                    disabled={status === "submitting"}
                    className="w-full rounded-lg bg-emerald-500 hover:bg-emerald-400 disabled:opacity-60 text-slate-950 font-semibold px-4 py-2.5 transition"
                  >
                    {status === "submitting"
                      ? "Reserving spot…"
                      : planKey === "founding"
                      ? "Join Founding Waitlist"
                      : "Join Early Access Waitlist"}
                  </button>
                </form>
              )}

              <button
                type="button"
                onClick={onClose}
                className="w-full rounded-lg border border-slate-700 bg-surface-2 hover:bg-surface-3 text-slate-200 font-medium px-4 py-2 text-xs transition"
              >
                Continue Practicing Free Problems
              </button>
            </div>
          )}

          <div className="flex items-center gap-2 pt-2 border-t border-slate-800/80 text-xs text-slate-500">
            <ShieldCheck className="h-4 w-4 text-emerald-500/70 shrink-0" />
            <span>No spam. Unsubscribe anytime. All 15 instant guest labs stay free forever.</span>
          </div>
        </div>
      </div>
    </div>
  );
}
