import React, { useEffect, useRef, useState } from "react";
import { CheckCircle2, Eye, Loader2, Play, XCircle } from "lucide-react";
import type { Problem } from "../data/problems";
import { usePyodideRunner, type ExecutionResult } from "../worker/usePyodideRunner";
import {
  AttentionHeatmap,
  AttributionGraphView,
  AttributionView,
  LogitLensStrip,
} from "./Visualizers";
import { trackEvent } from "../lib/telemetry";

type DemoTab = "tests" | "graph" | "attention" | "lens" | "attribution";

/**
 * Guest live demo for account-gated labs.
 *
 * Live telemetry showed search visitors landing directly on locked labs
 * (e.g. /workbench/08 from Google) and leaving at the sign-in gate without
 * ever seeing the lab run (pro_gate_hit with 0 code_run and 0 auth_start).
 * This lets a guest execute the verified reference solution in the browser
 * and inspect the real grader output and model visualizers, without ever
 * revealing the reference source. It records no solve, XP, or progress.
 */
export function GuestReferenceDemo({ problem }: { problem: Problem }) {
  const { workerState, statusMessage, warmup, execute } = usePyodideRunner();
  const [running, setRunning] = useState(false);
  const [result, setResult] = useState<ExecutionResult | null>(null);
  const [tab, setTab] = useState<DemoTab>("tests");
  const [runs, setRuns] = useState(0);
  const resultRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    warmup();
  }, [warmup]);

  useEffect(() => {
    setResult(null);
    setRuns(0);
    setTab("tests");
  }, [problem.id]);

  const reference = problem.referenceSolution;
  if (!reference) return null;

  const handleDemo = async () => {
    if (running) return;
    setRunning(true);
    const startedAt = performance.now();
    try {
      const res = await execute(problem.id, reference, "submit");
      setResult(res);
      setRuns((n) => n + 1);
      setTab("tests");
      trackEvent("reference_demo_run", {
        pagePath: `/workbench/${problem.id}`,
        problemId: problem.id,
        metadata: {
          source: "gate",
          passed: res.passed && !res.error,
          tests: res.tests.length,
          runtime_ms: Math.round(res.runtime_ms),
          wait_ms: Math.round(performance.now() - startedAt),
          rerun: runs > 0,
        },
      });
      requestAnimationFrame(() => {
        resultRef.current?.scrollIntoView({ behavior: "smooth", block: "nearest" });
      });
    } finally {
      setRunning(false);
    }
  };

  const sandboxLabel =
    workerState === "ready" || workerState === "running"
      ? "Python sandbox ready"
      : workerState === "error"
        ? "Python sandbox unavailable"
        : "Python sandbox warming up…";

  const passedCount = result ? result.tests.filter((t) => t.passed).length : 0;
  const ok = Boolean(result && result.passed && !result.error);
  const tel = result?.telemetry ?? null;

  const tabs: { id: DemoTab; label: string }[] = [
    { id: "tests", label: "Grader output" },
    ...(tel?.attributionGraph ? [{ id: "graph" as const, label: "Attribution Graph" }] : []),
    ...(tel ? [{ id: "attention" as const, label: "Attention" }] : []),
    ...(tel && tel.logitLens && tel.logitLens.length > 0 ? [{ id: "lens" as const, label: "Logit Lens" }] : []),
    ...(tel?.attribution ? [{ id: "attribution" as const, label: "Attribution" }] : []),
  ];

  return (
    <div
      data-testid="guest-reference-demo"
      className="rounded-xl border border-sky-500/30 bg-sky-500/[0.05] p-4 space-y-3"
    >
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div className="space-y-1 max-w-md">
          <div className="inline-flex items-center gap-1.5 text-xs font-mono uppercase tracking-wider text-sky-300">
            <Eye className="h-3.5 w-3.5" />
            Live demo · no sign-in needed
          </div>
          <p className="text-sm text-slate-200 leading-relaxed">
            Watch Lab #{problem.id} run right now. One click executes the verified reference
            solution in your browser and shows the real grader results and model internals.
          </p>
          <p className="text-[11px] font-mono text-slate-500">
            Source stays hidden · demo runs don&apos;t count as a solve
          </p>
          <p className="text-[11px] font-mono text-slate-500">{sandboxLabel}</p>
        </div>
        <button
          type="button"
          onClick={handleDemo}
          disabled={running}
          data-testid="guest-reference-demo-button"
          className="inline-flex items-center justify-center gap-2 rounded-lg bg-sky-400 hover:bg-sky-300 disabled:opacity-60 disabled:cursor-not-allowed text-slate-950 font-semibold px-4 py-2.5 text-sm transition shadow-sm"
        >
          {running ? <Loader2 className="h-4 w-4 animate-spin" /> : <Play className="h-4 w-4" />}
          {running
            ? workerState === "ready" || workerState === "running"
              ? "Running reference…"
              : "Loading Python…"
            : runs > 0
              ? "Run demo again"
              : "Run Live Reference Solution"}
        </button>
      </div>

      {running && workerState !== "ready" && workerState !== "running" && (
        <div className="text-[11px] font-mono text-slate-400">{statusMessage}</div>
      )}

      {result && (
        <div
          ref={resultRef}
          data-testid="guest-reference-demo-result"
          className="rounded-lg border border-slate-800 bg-surface-0 overflow-hidden"
        >
          <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-800 px-3.5 py-2">
            <div
              className={`inline-flex items-center gap-1.5 text-xs font-semibold ${
                ok ? "text-emerald-300" : "text-rose-300"
              }`}
            >
              {ok ? <CheckCircle2 className="h-4 w-4" /> : <XCircle className="h-4 w-4" />}
              {ok
                ? `Reference solution passed ${passedCount}/${result.tests.length} grader checks`
                : "Demo could not complete"}
            </div>
            <span className="text-[11px] font-mono text-slate-500">
              {result.runtime_ms.toFixed(1)} ms · full suite incl. hidden checks
            </span>
          </div>

          {tabs.length > 1 && (
            <div className="flex flex-wrap gap-1 border-b border-slate-800 px-2.5 py-1.5">
              {tabs.map((t) => (
                <button
                  key={t.id}
                  type="button"
                  onClick={() => setTab(t.id)}
                  className={`px-2.5 py-1 rounded-md text-xs font-medium transition ${
                    tab === t.id
                      ? "bg-surface-3 text-slate-100"
                      : "text-slate-400 hover:text-slate-200"
                  }`}
                >
                  {t.label}
                </button>
              ))}
            </div>
          )}

          <div className="p-3.5">
            {tab === "tests" && (
              <div className="space-y-2">
                {result.tests.length > 0 ? (
                  result.tests.map((tc, i) => (
                    <div key={i} className="flex items-start gap-2 text-xs">
                      {tc.passed ? (
                        <CheckCircle2 className="h-3.5 w-3.5 mt-0.5 shrink-0 text-emerald-400" />
                      ) : (
                        <XCircle className="h-3.5 w-3.5 mt-0.5 shrink-0 text-rose-400" />
                      )}
                      <div>
                        <span className="text-slate-200 font-medium">{tc.name}</span>
                        <span className="ml-1.5 text-[10px] font-mono uppercase text-slate-500">{tc.scope}</span>
                        {tc.message && <div className="text-slate-400 mt-0.5">{tc.message}</div>}
                      </div>
                    </div>
                  ))
                ) : (
                  <div className="text-xs text-slate-400">
                    The demo couldn&apos;t run in this browser. Try the free guest lab below instead.
                  </div>
                )}
                {result.stdout && (
                  <pre className="mt-2 rounded bg-surface-1 p-2.5 text-[11px] font-mono text-slate-300 overflow-x-auto whitespace-pre-wrap">
                    {result.stdout}
                  </pre>
                )}
              </div>
            )}
            {tab === "graph" && tel?.attributionGraph && <AttributionGraphView data={tel.attributionGraph} />}
            {tab === "attention" && tel && <AttentionHeatmap tokens={tel.tokens} attention={tel.attention} />}
            {tab === "lens" && tel && <LogitLensStrip rows={tel.logitLens} />}
            {tab === "attribution" && tel?.attribution && <AttributionView data={tel.attribution} />}
          </div>

          <div className="border-t border-slate-800 px-3.5 py-2.5 text-xs text-slate-300 bg-emerald-500/[0.04]">
            <span className="text-emerald-300 font-semibold">Your turn:</span> sign in free below to
            write, run, and grade your own solution for Lab #{problem.id}, and keep the XP.
          </div>
        </div>
      )}
    </div>
  );
}
