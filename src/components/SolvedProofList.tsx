import React from "react";
import { Fingerprint } from "lucide-react";
import { PROBLEMS } from "../data/problems";
import type { ProgressState } from "../lib/progress";
import { loadProofSnapshot, type CreateReceiptInput } from "../lib/proofOfSolve";
import { AppLink } from "./AppLink";
import { ProofShareButtons, useProofReceipt } from "./ProofShareButtons";

function SolvedProofRow({
  problemId,
  progress,
  onNavigate,
}: {
  problemId: string;
  progress: ProgressState;
  onNavigate: (path: string) => void;
}) {
  const problem = PROBLEMS.find((p) => p.id === problemId);
  const record = progress.solved[problemId];
  const snapshot = loadProofSnapshot(problemId);
  const input: CreateReceiptInput | null =
    problem && record && snapshot
      ? {
          problemId: problem.id,
          problemTitle: problem.title,
          code: snapshot.code,
          passedTests: snapshot.passedTests,
          totalTests: snapshot.totalTests,
          runtimeMs: snapshot.runtimeMs || record.bestRuntimeMs,
          expertMode: Boolean(snapshot.expertMode),
          hintsUsed: snapshot.hintsUsed,
          solvedAt: snapshot.solvedAt || record.solvedAt,
        }
      : null;
  const receipt = useProofReceipt(input);
  if (!problem || !record) return null;
  return (
    <li className="flex flex-col sm:flex-row sm:items-center justify-between gap-2 rounded-xl border border-slate-800 bg-surface-0 px-3.5 py-2.5">
      <div className="min-w-0">
        <AppLink
          href={"/workbench/" + problem.id}
          onNavigate={onNavigate}
          className="text-sm font-semibold text-slate-100 hover:text-emerald-300 transition"
        >
          #{problem.id} {problem.title}
        </AppLink>
        <div className="text-[11px] font-mono text-slate-500">
          {problem.track} · solved {record.solvedAt.slice(0, 10)}
          {record.expertSolve ? " · Expert Mode" : record.hintsUsed === 0 ? " · zero hints" : ""}
        </div>
      </div>
      {receipt ? (
        <div className="flex flex-wrap items-center gap-2">
          <ProofShareButtons receipt={receipt} size="xs" />
        </div>
      ) : (
        <span className="text-[11px] text-slate-500">Re-solve this lab once to generate its receipt.</span>
      )}
    </li>
  );
}

export function SolvedProofList({
  progress,
  onNavigate,
}: {
  progress: ProgressState;
  onNavigate: (path: string) => void;
}) {
  const solved = PROBLEMS.filter((p) => progress.solved[p.id]);
  return (
    <section className="rounded-2xl border border-slate-800 bg-surface-1 p-5 sm:p-6 space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <h2 className="inline-flex items-center gap-2 text-base font-bold text-slate-100">
          <Fingerprint className="h-4 w-4 text-emerald-400" />
          Solved Labs &amp; Proof-of-Solve Receipts ({solved.length})
        </h2>
        <AppLink href="/verify" onNavigate={onNavigate} className="text-xs font-mono text-slate-400 hover:text-emerald-300 transition">
          How receipts are verified →
        </AppLink>
      </div>
      {solved.length === 0 ? (
        <p className="text-sm text-slate-400">
          Solve a lab to earn a verifiable receipt you can share as a link or a GitHub README badge. No account needed.
        </p>
      ) : (
        <ul className="space-y-2">
          {solved.map((p) => (
            <SolvedProofRow key={p.id} problemId={p.id} progress={progress} onNavigate={onNavigate} />
          ))}
        </ul>
      )}
    </section>
  );
}
