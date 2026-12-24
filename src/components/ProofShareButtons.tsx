import React, { useEffect, useState } from "react";
import { Check, Fingerprint, Github, Link2 } from "lucide-react";
import {
  buildGithubBadgeMarkdown,
  buildVerifyUrl,
  copyText,
  createReceipt,
  type CreateReceiptInput,
  type ProofReceipt,
} from "../lib/proofOfSolve";

/** Builds a signed receipt whenever the solve inputs change. Returns null until ready. */
export function useProofReceipt(input: CreateReceiptInput | null): ProofReceipt | null {
  const [receipt, setReceipt] = useState<ProofReceipt | null>(null);
  const key = input ? JSON.stringify(input) : "";
  useEffect(() => {
    let cancelled = false;
    if (!input) {
      setReceipt(null);
      return;
    }
    createReceipt(input)
      .then((r) => {
        if (!cancelled) setReceipt(r);
      })
      .catch(() => {
        if (!cancelled) setReceipt(null);
      });
    return () => {
      cancelled = true;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [key]);
  return receipt;
}

export function ProofShareButtons({
  receipt,
  size = "sm",
  onCopied,
}: {
  receipt: ProofReceipt | null;
  size?: "sm" | "xs";
  onCopied?: (kind: "link" | "badge") => void;
}) {
  const [copied, setCopied] = useState<"link" | "badge" | null>(null);
  const cls =
    size === "xs"
      ? "inline-flex items-center gap-1.5 rounded-md border px-2.5 py-1 text-xs font-medium transition disabled:opacity-50"
      : "inline-flex items-center gap-1.5 rounded-lg border px-3 py-1.5 text-xs font-medium transition disabled:opacity-50";

  const doCopy = async (kind: "link" | "badge") => {
    if (!receipt) return;
    const text = kind === "link" ? buildVerifyUrl(receipt) : buildGithubBadgeMarkdown(receipt);
    if (await copyText(text)) {
      setCopied(kind);
      onCopied?.(kind);
      setTimeout(() => setCopied((c) => (c === kind ? null : c)), 2200);
    }
  };

  return (
    <>
      <button
        type="button"
        disabled={!receipt}
        onClick={() => void doCopy("link")}
        title={receipt ? buildVerifyUrl(receipt) : "Preparing receipt…"}
        data-testid="copy-verify-link"
        className={cls + " border-sky-500/40 bg-sky-500/10 hover:bg-sky-500/20 text-sky-300"}
      >
        {copied === "link" ? <Check className="h-3.5 w-3.5" /> : <Link2 className="h-3.5 w-3.5" />}
        {copied === "link" ? "Verify Link Copied" : "Copy Verify Link"}
      </button>
      <button
        type="button"
        disabled={!receipt}
        onClick={() => void doCopy("badge")}
        title="Copy a Markdown badge for your GitHub README that links to this receipt"
        data-testid="copy-github-badge"
        className={cls + " border-slate-700 bg-surface-1 hover:border-emerald-500/40 hover:text-emerald-300 text-slate-200"}
      >
        {copied === "badge" ? <Check className="h-3.5 w-3.5" /> : <Github className="h-3.5 w-3.5" />}
        {copied === "badge" ? "Badge Copied" : "Copy GitHub Badge"}
      </button>
      {receipt && (
        <a
          href={"/verify?r=" + buildVerifyUrl(receipt).split("?r=")[1]}
          target="_blank"
          rel="noopener noreferrer"
          className="inline-flex items-center gap-1 text-[11px] font-mono text-slate-400 hover:text-emerald-300 transition"
          title="Open this receipt on the verification page"
        >
          <Fingerprint className="h-3 w-3" />
          View receipt
        </a>
      )}
    </>
  );
}
