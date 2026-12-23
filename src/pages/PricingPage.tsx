import React, { useState } from "react";
import { Check, Copy, Sparkles, ShieldCheck } from "lucide-react";
import { AppLink } from "../components/AppLink";
import type { PlanCheckoutKey } from "../config/billing";

export function PricingPage({
  isSignedIn = false,
  onNavigate,
  onOpenCheckout,
  onOpenAuth,
}: {
  isSignedIn?: boolean;
  onNavigate: (path: string) => void;
  onOpenCheckout: (plan: PlanCheckoutKey, problemTitle?: string) => void;
  onOpenAuth?: (mode?: "signin" | "signup") => void;
}) {
  const [annual, setAnnual] = useState(true);
  const [copiedManagerEmail, setCopiedManagerEmail] = useState(false);

  const managerEmail = `Subject: Request: Glassbox Pro for interpretability practice

Hi [Manager name],

I'd like to request Glassbox Pro (early-access pricing: $15/month or $99/year) as a learning & development expense.

Glassbox (https://glassbox-psi.vercel.app) is a hands-on practice platform with 28 graded, in-browser mechanistic interpretability and model-auditing labs across 7 tracks, from residual-stream decoding and induction heads to activation patching, sparse autoencoders, attribution-graph pruning, and unfaithful chain-of-thought audits. Its Production Bridge maps each lab to the real tools our team would use (TransformerLens, SAELens, nnsight, circuit-tracer) with job playbooks for interpretability and safety work.

It runs entirely in the browser with no GPU setup, so I can practice on real workflows without infrastructure cost. Happy to share my solved labs and notes after a few weeks.

Thanks,
[Your name]`;

  const copyManagerEmail = async () => {
    try {
      await navigator.clipboard.writeText(managerEmail);
      setCopiedManagerEmail(true);
      setTimeout(() => setCopiedManagerEmail(false), 2200);
    } catch {
      // ignore clipboard restrictions
    }
  };

  return (
    <div className="space-y-14 py-10 pb-20">
      <div className="text-center max-w-2xl mx-auto space-y-4">
        <h1 className="text-3xl sm:text-4xl font-bold text-slate-50">
          Simple, Transparent Pricing
        </h1>
        <p className="text-sm sm:text-base text-slate-400">
          Because every micro-transformer runs locally in your browser via Pyodide + NumPy, we pay $0 in GPU inference and pass those savings directly to learners and hiring teams.
        </p>

        <div className="inline-flex items-center gap-3 pt-2">
          <div className="inline-flex rounded-lg border border-slate-800 bg-surface-1 p-1 text-xs">
            <button
              type="button"
              onClick={() => setAnnual(false)}
              className={`px-3.5 py-1.5 rounded-md transition ${
                !annual ? "bg-slate-800 text-slate-100 font-semibold" : "text-slate-400 hover:text-slate-200"
              }`}
            >
              Monthly
            </button>
            <button
              type="button"
              onClick={() => setAnnual(true)}
              className={`px-3.5 py-1.5 rounded-md transition flex items-center gap-1.5 ${
                annual ? "bg-emerald-500/20 text-emerald-300 font-semibold" : "text-slate-400 hover:text-slate-200"
              }`}
            >
              Annual
              <span className="rounded bg-emerald-500/20 px-1.5 py-0.5 text-[10px] font-mono text-emerald-300">
                Save 45%
              </span>
            </button>
          </div>
        </div>
      </div>

      {/* Founding Member Highlight */}
      <div className="max-w-4xl mx-auto rounded-xl border border-emerald-500/40 bg-emerald-500/[0.06] p-5 sm:p-6 flex flex-col sm:flex-row items-start sm:items-center justify-between gap-4">
        <div className="space-y-1">
          <div className="inline-flex items-center gap-1.5 text-xs font-mono text-emerald-300">
            <Sparkles className="h-3.5 w-3.5" />
            EARLY-ACCESS WAITLIST
          </div>
          <div className="text-base font-semibold text-slate-100">
            Founding Member Pass — $49 one-time
          </div>
          <p className="text-xs text-slate-300">
            All 28 current labs are free with an account. Join the Founding Member waitlist ($49 one-time) for upcoming paid packs, video walkthroughs, and Founding Supporter perks.
          </p>
        </div>
        <button
          type="button"
          onClick={() => onOpenCheckout("founding")}
          className="shrink-0 rounded-lg bg-emerald-500 hover:bg-emerald-400 text-slate-950 font-semibold px-4 py-2.5 text-sm transition"
        >
          Join Founding Waitlist
        </button>
      </div>

      {/* 3 Tiers */}
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6 max-w-5xl mx-auto">
        <div className="rounded-xl border border-slate-800 bg-surface-1 p-6 flex flex-col justify-between gap-6">
          <div className="space-y-4">
            <div>
              <h2 className="text-lg font-semibold text-slate-100">Free</h2>
              <p className="text-xs text-slate-400 mt-1">
                Start practicing immediately with zero signup wall.
              </p>
            </div>
            <div className="flex items-baseline gap-1">
              <span className="font-mono text-4xl font-bold text-slate-50">$0</span>
              <span className="text-xs text-slate-400">/ forever</span>
            </div>
            <ul className="space-y-2.5 text-xs text-slate-300 pt-2">
              {[
                "15 instant guest labs across all 7 tracks + all 13 advanced labs free with a Glassbox account (28/28 playable)",
                "Real in-browser Pyodide + NumPy execution",
                "Interactive Attention Heatmap & Logit Lens",
                "Deterministic visible + hidden test suites",
                "Cloud progress & streak sync across devices + shareable Solved Card",
              ].map((item) => (
                <li key={item} className="flex items-start gap-2">
                  <Check className="h-4 w-4 text-emerald-400 shrink-0 mt-0.5" />
                  <span>{item}</span>
                </li>
              ))}
            </ul>
          </div>
          <div className="space-y-2">
            <AppLink
              href="/workbench/01"
              onNavigate={onNavigate}
              className="block w-full text-center rounded-lg border border-slate-700 bg-surface-2 hover:bg-surface-3 text-slate-100 font-medium py-2.5 text-sm transition"
            >
              Start Solving Free
            </AppLink>
            {!isSignedIn && onOpenAuth && (
              <button
                type="button"
                onClick={() => onOpenAuth("signup")}
                className="w-full rounded-lg border border-emerald-500/40 bg-emerald-500/10 hover:bg-emerald-500/20 text-emerald-300 font-medium py-2 text-xs transition"
              >
                Create Free Account (Unlock 28/28 Labs)
              </button>
            )}
          </div>
        </div>

        <div className="rounded-xl border-2 border-emerald-500/60 bg-surface-1 p-6 flex flex-col justify-between gap-6 relative">
          <span className="absolute -top-3 right-5 rounded-full bg-emerald-500 text-slate-950 font-mono text-[11px] font-bold px-2.5 py-0.5">
            EARLY-ACCESS WAITLIST
          </span>
          <div className="space-y-4">
            <div>
              <h2 className="text-lg font-semibold text-slate-100">Pro</h2>
              <p className="text-xs text-slate-400 mt-1">
                For ML engineers, AI safety researchers &amp; interviewees.
              </p>
            </div>
            <div className="flex items-baseline gap-1.5">
              <span className="font-mono text-4xl font-bold text-slate-50">
                {annual ? "$99" : "$15"}
              </span>
              <span className="text-xs text-slate-400">
                {annual ? "/ year ($8.25/mo)" : "/ month"}
              </span>
            </div>
            <div className="rounded-lg border border-amber-500/25 bg-amber-500/[0.06] px-3 py-2 text-[11px] text-slate-300 leading-relaxed">
              <span className="font-mono font-semibold text-amber-300">Purchasing-Power Pricing (India):</span>{" "}
              ₹999/mo or ₹6,999/yr early-access equivalent when Pro opens. Planned, not yet billable — join the waitlist to lock it in.
            </div>
            <ul className="space-y-2.5 text-xs text-slate-300 pt-2">
              {[
                "All 28 current challenges + Production Bridge playbooks + upcoming Lab Packs (coming soon)",
                "Coming soon: Step-by-step video walkthroughs & annotated circuit diagrams",
                "Coming soon: Verified solver profile & certificates for GitHub / LinkedIn",
                "Priority feedback channel & early access to new model architectures",
                "Lock in $15/mo or $99/yr early-supporter pricing when Pro launches",
              ].map((item) => (
                <li key={item} className="flex items-start gap-2">
                  <Check className="h-4 w-4 text-emerald-400 shrink-0 mt-0.5" />
                  <span>{item}</span>
                </li>
              ))}
            </ul>
          </div>
          <button
            type="button"
            onClick={() => onOpenCheckout(annual ? "pro_annual" : "pro_monthly")}
            className="w-full rounded-lg bg-emerald-500 hover:bg-emerald-400 text-slate-950 font-semibold py-2.5 text-sm transition"
          >
            Join Pro Waitlist {annual ? "($99/yr)" : "($15/mo)"}
          </button>
        </div>

        <div className="rounded-xl border border-slate-800 bg-surface-1 p-6 flex flex-col justify-between gap-6">
          <div className="space-y-4">
            <div>
              <h2 className="text-lg font-semibold text-slate-100">Team / Hiring</h2>
              <p className="text-xs text-slate-400 mt-1">
                Hands-on interpretability screening for AI labs &amp; security teams.
              </p>
            </div>
            <div className="flex items-baseline gap-1">
              <span className="font-mono text-4xl font-bold text-slate-50">$49</span>
              <span className="text-xs text-slate-400">/ seat / month</span>
            </div>
            <ul className="space-y-2.5 text-xs text-slate-300 pt-2">
              {[
                "Everything in Pro for every team member",
                "Coming soon: Private take-home interpretability assessments for candidates",
                "Coming soon: Custom problem packs tailored to your model architecture",
                "Coming soon: Automated causal grading reports & team progress dashboard",
                "Merchant-of-Record VAT / GST compliant B2B invoicing",
              ].map((item) => (
                <li key={item} className="flex items-start gap-2">
                  <Check className="h-4 w-4 text-sky-400 shrink-0 mt-0.5" />
                  <span>{item}</span>
                </li>
              ))}
            </ul>
          </div>
          <button
            type="button"
            onClick={() => onOpenCheckout("team")}
            className="w-full rounded-lg border border-slate-700 bg-surface-2 hover:bg-surface-3 text-slate-100 font-medium py-2.5 text-sm transition"
          >
            Join Team / Hiring Waitlist
          </button>
        </div>
      </div>

      {/* Employer L&D reimbursement */}
      <section className="max-w-4xl mx-auto rounded-xl border border-slate-800 bg-surface-1 p-5 sm:p-6 space-y-4">
        <div className="space-y-1.5">
          <h2 className="text-lg font-semibold text-slate-100">Have Your Company Pay for Glassbox</h2>
          <p className="text-xs sm:text-sm text-slate-400 leading-relaxed">
            Many engineering teams reimburse learning tools through an L&amp;D budget. Copy this short request, add your name, and send it to your manager. All 28 labs stay free while paid tiers are on the early-access waitlist.
          </p>
        </div>
        <pre className="whitespace-pre-wrap rounded-lg border border-slate-800 bg-surface-0 p-3.5 text-xs text-slate-300 leading-relaxed font-sans">{managerEmail}</pre>
        <button
          type="button"
          onClick={copyManagerEmail}
          className="inline-flex items-center gap-1.5 rounded-lg border border-emerald-500/40 bg-emerald-500/10 hover:bg-emerald-500/20 text-emerald-300 px-3.5 py-2 text-xs font-medium transition"
        >
          {copiedManagerEmail ? <Check className="h-3.5 w-3.5" /> : <Copy className="h-3.5 w-3.5" />}
          {copiedManagerEmail ? "Copied Manager Request Email" : "Copy Manager Request Email"}
        </button>
      </section>

      <div className="max-w-3xl mx-auto rounded-xl border border-slate-800 bg-surface-1 p-5 flex items-start gap-3 text-xs text-slate-400">
        <ShieldCheck className="h-5 w-5 text-emerald-400 shrink-0 mt-0.5" />
        <p className="leading-relaxed">
          <span className="text-slate-200 font-medium">Global Merchant-of-Record Billing:</span>{" "}
          When paid tiers open, checkout will be handled securely by a Merchant of Record, with international card and UPI payments and automatic sales tax, VAT, and GST invoicing. India purchasing-power pricing: Pro at ₹999/mo or ₹6,999/yr, and the Founding Member Pass at $49 one-time (₹1,999 in India).
        </p>
      </div>
      <nav className="flex flex-wrap items-center justify-center gap-4 text-xs font-mono text-slate-500" aria-label="Legal">
        <span>Purchases are covered by our</span>
        <AppLink href="/refund" onNavigate={onNavigate} className="hover:text-slate-300 underline underline-offset-2 transition">
          Refund Policy
        </AppLink>
        <AppLink href="/terms" onNavigate={onNavigate} className="hover:text-slate-300 underline underline-offset-2 transition">
          Terms of Service
        </AppLink>
        <AppLink href="/privacy" onNavigate={onNavigate} className="hover:text-slate-300 underline underline-offset-2 transition">
          Privacy Policy
        </AppLink>
      </nav>
    </div>
  );
}
