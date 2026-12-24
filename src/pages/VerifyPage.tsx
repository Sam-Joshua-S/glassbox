import React, { useEffect, useMemo, useState } from "react";
import {
  ArrowRight,
  BadgeCheck,
  Check,
  Copy,
  ExternalLink,
  Fingerprint,
  Github,
  ShieldAlert,
  ShieldCheck,
  ShieldQuestion,
} from "lucide-react";
import { AppLink } from "../components/AppLink";
import { getProblemById, PROBLEMS } from "../data/problems";
import {
  buildGithubBadgeMarkdown,
  buildReceiptText,
  buildVerifyUrl,
  copyText,
  verifyReceiptParam,
  type VerifyResult,
} from "../lib/proofOfSolve";

function useCopyFlag(): [string | null, (key: string, text: string) => Promise<void>] {
  const [copied, setCopied] = useState<string | null>(null);
  const copy = async (key: string, text: string) => {
    const ok = await copyText(text);
    if (ok) {
      setCopied(key);
      setTimeout(() => setCopied((c) => (c === key ? null : c)), 2200);
    }
  };
  return [copied, copy];
}

function CopyButton({
  label,
  copiedLabel,
  active,
  onClick,
  icon,
}: {
  label: string;
  copiedLabel: string;
  active: boolean;
  onClick: () => void;
  icon: React.ReactNode;
}) {
  return (
    <button
      type="button"
      onClick={onClick}
      className="inline-flex items-center justify-center gap-1.5 rounded-lg border border-slate-700 bg-surface-2 hover:bg-surface-3 text-slate-100 px-3.5 py-2 text-xs font-medium transition"
    >
      {active ? <Check className="h-3.5 w-3.5 text-emerald-400" /> : icon}
      {active ? copiedLabel : label}
    </button>
  );
}

function Explainer({ onNavigate, children }: { onNavigate: (p: string) => void; children?: React.ReactNode }) {
  const [pasted, setPasted] = useState("");
  return (
    <div className="space-y-6">
      {children}
      <div className="rounded-2xl border border-slate-800 bg-surface-1 p-5 sm:p-6 space-y-4">
        <h2 className="text-lg font-bold text-slate-50">How a Glassbox Proof-of-Solve receipt works</h2>
        <ol className="list-decimal pl-5 space-y-2 text-sm text-slate-300 leading-relaxed">
          <li>
            Solve any lab in the browser. No account is needed for the 15 guest labs, starting with{" "}
            <AppLink href="/workbench/01" onNavigate={onNavigate} className="text-emerald-300 hover:underline">
              Lab #01
            </AppLink>
            .
          </li>
          <li>
            When the grader marks your solution <span className="font-mono text-emerald-300">Accepted</span>, Glassbox
            builds a receipt in your browser: lab, tests passed, runtime, Expert Mode / hints used, solve date, and a
            fingerprint (SHA-256) of your normalized solution code.
          </li>
          <li>
            The receipt is sealed with a verification digest and encoded into a link. Share it as a link, as a GitHub
            README badge, or as plain text. Anyone can open the link here and check it without signing in.
          </li>
        </ol>
        <p className="text-xs text-slate-400 leading-relaxed">
          Honest scope: receipts are generated and checked entirely in the browser. The digest proves a receipt was
          issued by the Glassbox client and has not been edited since, so altered links show up as invalid. It is not a
          server-signed credential and does not prove who wrote the code. Treat it like a shareable practice record, not
          an identity check.
        </p>
      </div>

      <form
        className="rounded-2xl border border-slate-800 bg-surface-1 p-5 sm:p-6 space-y-3"
        onSubmit={(e) => {
          e.preventDefault();
          const value = pasted.trim();
          if (!value) return;
          const m = value.match(/[?&]r=([A-Za-z0-9_-]+)/);
          const r = m ? m[1] : value.replace(/\s+/g, "");
          onNavigate("/verify?r=" + encodeURIComponent(r));
        }}
      >
        <label htmlFor="receipt-paste" className="block text-sm font-semibold text-slate-100">
          Verify a receipt
        </label>
        <p className="text-xs text-slate-400">Paste a verify link or the receipt code after <code className="font-mono">?r=</code>.</p>
        <div className="flex flex-col sm:flex-row gap-2">
          <input
            id="receipt-paste"
            value={pasted}
            onChange={(e) => setPasted(e.target.value)}
            placeholder="https://glassbox-psi.vercel.app/verify?r=..."
            className="flex-1 rounded-lg border border-slate-700 bg-surface-0 px-3 py-2 text-xs font-mono text-slate-100 placeholder:text-slate-600 focus:border-emerald-500/60 focus:outline-none"
          />
          <button
            type="submit"
            className="inline-flex items-center justify-center gap-1.5 rounded-lg bg-emerald-500 hover:bg-emerald-400 text-slate-950 font-semibold px-4 py-2 text-xs transition"
          >
            <ShieldCheck className="h-3.5 w-3.5" />
            Verify receipt
          </button>
        </div>
      </form>

      <div className="flex flex-wrap gap-3">
        <AppLink
          href="/workbench/01"
          onNavigate={onNavigate}
          className="inline-flex items-center gap-2 rounded-lg bg-emerald-500 hover:bg-emerald-400 text-slate-950 font-semibold px-5 py-2.5 text-sm transition"
        >
          Earn your first receipt · Lab #01
          <ArrowRight className="h-4 w-4" />
        </AppLink>
        <AppLink
          href="/problems"
          onNavigate={onNavigate}
          className="inline-flex items-center gap-2 rounded-lg border border-slate-700 bg-surface-2 hover:bg-surface-3 text-slate-100 font-medium px-4 py-2.5 text-sm transition"
        >
          All {PROBLEMS.length} problems
        </AppLink>
      </div>
    </div>
  );
}

function Field({ label, value, mono = false }: { label: string; value: React.ReactNode; mono?: boolean }) {
  return (
    <div className="rounded-xl border border-slate-800 bg-surface-0 px-3.5 py-2.5">
      <div className="text-[10px] font-mono uppercase tracking-wider text-slate-500">{label}</div>
      <div className={"mt-0.5 text-sm text-slate-100 " + (mono ? "font-mono break-all" : "font-semibold")}>{value}</div>
    </div>
  );
}

export function VerifyPage({ onNavigate }: { onNavigate: (path: string) => void }) {
  const [search, setSearch] = useState(() => window.location.search);
  const raw = useMemo(() => new URLSearchParams(search).get("r"), [search]);
  const [result, setResult] = useState<VerifyResult | null>(null);
  const [copied, copy] = useCopyFlag();

  useEffect(() => {
    const onPop = () => setSearch(window.location.search);
    window.addEventListener("popstate", onPop);
    return () => window.removeEventListener("popstate", onPop);
  }, []);

  // Re-read the query string when the route is re-entered via in-app navigation.
  useEffect(() => {
    setSearch(window.location.search);
  }, [onNavigate]);

  useEffect(() => {
    let cancelled = false;
    if (!raw) {
      setResult(null);
      return;
    }
    void verifyReceiptParam(raw).then((res) => {
      if (!cancelled) setResult(res);
    });
    return () => {
      cancelled = true;
    };
  }, [raw, search]);

  const navigateAndRefresh = (path: string) => {
    onNavigate(path);
    setTimeout(() => setSearch(window.location.search), 0);
  };

  return (
    <div className="py-8 pb-20 max-w-3xl mx-auto space-y-6">
      <div className="space-y-2">
        <div className="inline-flex items-center gap-2 rounded-full border border-emerald-500/30 bg-emerald-500/10 px-3 py-1 text-[11px] font-mono text-emerald-300">
          <Fingerprint className="h-3.5 w-3.5" />
          PROOF-OF-SOLVE · NO LOGIN REQUIRED
        </div>
        <h1 className="text-2xl sm:text-3xl font-bold text-slate-50">Verify a Glassbox Workbench receipt</h1>
        <p className="text-sm text-slate-400 max-w-2xl">
          Permissionless, verifiable solve receipts for Glassbox Workbench labs. Open a shared receipt link to check it,
          then try the same lab yourself.
        </p>
      </div>

      {!raw && <Explainer onNavigate={navigateAndRefresh} />}

      {raw && result === null && (
        <div role="status" className="rounded-2xl border border-slate-800 bg-surface-1 p-6 text-sm text-slate-400 font-mono">
          Checking receipt digest…
        </div>
      )}

      {raw && result && result.status !== "valid" && (
        <div className="space-y-6">
          <div
            data-testid="verify-status"
            data-status={result.status}
            className="rounded-2xl border border-rose-500/40 bg-rose-500/[0.06] p-5 sm:p-6 space-y-3"
          >
            <div className="flex items-center gap-3">
              <div className="h-11 w-11 rounded-xl border border-rose-500/40 bg-rose-500/15 flex items-center justify-center text-rose-300">
                <ShieldAlert className="h-6 w-6" />
              </div>
              <div>
                <div className="text-xs font-mono uppercase tracking-wider text-rose-300">Invalid / Tampered Receipt</div>
                <h2 className="text-lg font-bold text-slate-50">This receipt could not be verified</h2>
              </div>
            </div>
            <p className="text-sm text-slate-300">{result.reason}</p>
            {result.status === "tampered" && result.receipt && (
              <p className="text-xs text-slate-400">
                The link claims{" "}
                <span className="font-mono text-slate-300">
                  Lab #{String(result.receipt.problemId ?? "?")} {String(result.receipt.problemTitle ?? "")}
                </span>
                , but its contents no longer match its digest, so none of the details can be trusted.
              </p>
            )}
          </div>
          <Explainer onNavigate={navigateAndRefresh} />
        </div>
      )}

      {raw && result && result.status === "valid" && (() => {
        const receipt = result.receipt;
        const problem = getProblemById(receipt.problemId);
        const labPath = problem ? "/workbench/" + problem.id : "/problems";
        const verifyUrl = buildVerifyUrl(receipt);
        const badge = buildGithubBadgeMarkdown(receipt);
        const text = buildReceiptText(receipt);
        const hintLabel = receipt.expertMode
          ? "Expert Mode"
          : receipt.hintsUsed === 0
          ? "Zero hints"
          : receipt.hintsUsed + " hint" + (receipt.hintsUsed === 1 ? "" : "s") + " used";
        return (
          <div className="space-y-5">
            <article
              data-testid="verify-card"
              className="relative overflow-hidden rounded-2xl border border-emerald-500/40 bg-surface-1 shadow-xl shadow-emerald-950/30"
            >
              <div className="h-1 bg-gradient-to-r from-emerald-500 to-sky-400" />
              <div className="p-5 sm:p-6 space-y-5">
                <div className="flex flex-wrap items-start justify-between gap-3">
                  <div className="flex items-center gap-3">
                    <div className="h-11 w-11 rounded-xl border border-emerald-500/40 bg-emerald-500/15 flex items-center justify-center text-emerald-300">
                      <BadgeCheck className="h-6 w-6" />
                    </div>
                    <div>
                      <div className="text-xs font-mono text-emerald-300">GLASSBOX WORKBENCH · PROOF-OF-SOLVE</div>
                      <h2 className="text-xl font-bold text-slate-50">
                        Lab #{receipt.problemId} · {problem ? problem.title : receipt.problemTitle}
                      </h2>
                      {problem && (
                        <div className="text-xs font-mono text-slate-400">
                          {problem.track} · {problem.difficulty}
                        </div>
                      )}
                    </div>
                  </div>
                  <div
                    data-testid="verify-status"
                    data-status="valid"
                    className="inline-flex items-center gap-1.5 rounded-full border border-emerald-500/50 bg-emerald-500/15 px-3 py-1 text-xs font-semibold text-emerald-300"
                  >
                    <ShieldCheck className="h-4 w-4" />
                    Cryptographically Verified
                  </div>
                </div>

                <div className="grid grid-cols-2 sm:grid-cols-3 gap-2.5">
                  <Field label="Tests passed" value={receipt.passedTests + " / " + receipt.totalTests} />
                  <Field label="Runtime" value={receipt.runtimeMs.toFixed(1) + " ms"} />
                  <Field label="Mode" value={hintLabel} />
                  <Field label="Code fingerprint" value={"sha256:" + receipt.codeHash} mono />
                  <Field label="Solved on" value={receipt.solvedAt} mono />
                  <Field label="Digest" value={receipt.sig} mono />
                </div>

                {!problem && (
                  <p className="text-xs text-amber-300">
                    The digest is valid, but Lab #{receipt.problemId} is not in the current Glassbox catalog.
                  </p>
                )}

                <div className="rounded-xl border border-slate-800 bg-surface-0 p-3.5 space-y-2">
                  <div className="text-[10px] font-mono uppercase tracking-wider text-slate-500">GitHub README badge</div>
                  <pre className="whitespace-pre-wrap break-all text-[11px] font-mono text-slate-300">{badge}</pre>
                </div>

                <div className="flex flex-wrap gap-2">
                  <CopyButton
                    label="Copy Verify Link"
                    copiedLabel="Link copied"
                    active={copied === "link"}
                    onClick={() => void copy("link", verifyUrl)}
                    icon={<Copy className="h-3.5 w-3.5" />}
                  />
                  <CopyButton
                    label="Copy GitHub Badge"
                    copiedLabel="Badge copied"
                    active={copied === "badge"}
                    onClick={() => void copy("badge", badge)}
                    icon={<Github className="h-3.5 w-3.5" />}
                  />
                  <CopyButton
                    label="Copy Receipt Text"
                    copiedLabel="Receipt copied"
                    active={copied === "text"}
                    onClick={() => void copy("text", text)}
                    icon={<Copy className="h-3.5 w-3.5" />}
                  />
                </div>

                <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3 border-t border-slate-800 pt-4">
                  <p className="text-xs text-slate-400 leading-relaxed max-w-md">
                    Digest checked in your browser with SHA-256. It confirms the receipt was issued by Glassbox and not
                    edited; it does not identify the solver.
                  </p>
                  <AppLink
                    href={labPath}
                    onNavigate={onNavigate}
                    className="shrink-0 inline-flex items-center justify-center gap-2 rounded-xl bg-emerald-500 hover:bg-emerald-400 text-slate-950 font-semibold px-5 py-2.5 text-sm transition"
                  >
                    {problem ? "Try this lab yourself" : "Browse labs"}
                    <ArrowRight className="h-4 w-4" />
                  </AppLink>
                </div>
              </div>
            </article>

            <div className="flex flex-wrap items-center gap-4 text-xs text-slate-500">
              <AppLink href="/verify" onNavigate={navigateAndRefresh} className="inline-flex items-center gap-1 hover:text-slate-300">
                <ShieldQuestion className="h-3.5 w-3.5" />
                How receipts work
              </AppLink>
              <a
                href="https://github.com/Sam-Joshua-S/glassbox"
                target="_blank"
                rel="noopener noreferrer"
                className="inline-flex items-center gap-1 hover:text-slate-300"
              >
                <ExternalLink className="h-3.5 w-3.5" />
                Open-source on GitHub
              </a>
            </div>
          </div>
        );
      })()}
    </div>
  );
}
