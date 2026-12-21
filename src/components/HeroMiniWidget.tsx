import React, { useState } from "react";
import { AttentionHeatmap, LogitLensStrip } from "./Visualizers";
import { AppLink } from "./AppLink";
import type { ExecutionTelemetry } from "../worker/usePyodideRunner";

const DEMO_TOKENS = ["<bos>", "A", "B", "C", "D", "A", "B", "C", "D"];
const DEMO_ATTENTION: ExecutionTelemetry["attention"] = {
  n_layers: 2,
  n_heads: 2,
  patterns: [
    [
      [
        [1.0, 0, 0, 0, 0, 0, 0, 0, 0],
        [0.99, 0.01, 0, 0, 0, 0, 0, 0, 0],
        [0.0, 0.99, 0.01, 0, 0, 0, 0, 0, 0],
        [0.0, 0.0, 0.99, 0.01, 0, 0, 0, 0, 0],
        [0.0, 0.0, 0.0, 0.99, 0.01, 0, 0, 0, 0],
        [0.0, 0.0, 0.0, 0.0, 0.99, 0.01, 0, 0, 0],
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.99, 0.01, 0, 0],
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.99, 0.01, 0],
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.99, 0.01],
      ],
      [
        [1.0, 0, 0, 0, 0, 0, 0, 0, 0],
        [0.96, 0.04, 0, 0, 0, 0, 0, 0, 0],
        [0.94, 0.03, 0.03, 0, 0, 0, 0, 0, 0],
        [0.92, 0.03, 0.03, 0.02, 0, 0, 0, 0, 0],
        [0.91, 0.03, 0.02, 0.02, 0.02, 0, 0, 0, 0],
        [0.90, 0.02, 0.02, 0.02, 0.02, 0.02, 0, 0, 0],
        [0.89, 0.02, 0.02, 0.02, 0.02, 0.02, 0.01, 0, 0],
        [0.88, 0.02, 0.02, 0.02, 0.02, 0.02, 0.01, 0.01, 0],
        [0.87, 0.02, 0.02, 0.02, 0.02, 0.02, 0.01, 0.01, 0.01],
      ],
    ],
    [
      [
        [1.0, 0, 0, 0, 0, 0, 0, 0, 0],
        [0.05, 0.95, 0, 0, 0, 0, 0, 0, 0],
        [0.03, 0.03, 0.94, 0, 0, 0, 0, 0, 0],
        [0.02, 0.02, 0.02, 0.94, 0, 0, 0, 0, 0],
        [0.02, 0.02, 0.02, 0.02, 0.92, 0, 0, 0, 0],
        [0.02, 0.02, 0.02, 0.02, 0.02, 0.90, 0, 0, 0],
        [0.02, 0.02, 0.02, 0.02, 0.02, 0.02, 0.88, 0, 0],
        [0.01, 0.01, 0.01, 0.01, 0.01, 0.01, 0.02, 0.92, 0],
        [0.01, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01, 0.02, 0.91],
      ],
      [
        [1.0, 0, 0, 0, 0, 0, 0, 0, 0],
        [0.5, 0.5, 0, 0, 0, 0, 0, 0, 0],
        [0.34, 0.33, 0.33, 0, 0, 0, 0, 0, 0],
        [0.25, 0.25, 0.25, 0.25, 0, 0, 0, 0, 0],
        [0.2, 0.2, 0.2, 0.2, 0.2, 0, 0, 0, 0],
        [0.01, 0.01, 0.96, 0.01, 0.01, 0.0, 0, 0, 0],
        [0.01, 0.01, 0.01, 0.95, 0.01, 0.01, 0.0, 0, 0],
        [0.01, 0.01, 0.01, 0.01, 0.94, 0.01, 0.01, 0.0, 0],
        [0.01, 0.01, 0.01, 0.01, 0.01, 0.93, 0.01, 0.01, 0.0],
      ],
    ],
  ],
};

const DEMO_LENS: ExecutionTelemetry["logitLens"] = [
  {
    layer: 0,
    topToken: "very",
    topProb: 0.421,
    targetToken: "blue",
    targetRank: 5,
    top5: [
      { token: "very", prob: 0.421 },
      { token: "is", prob: 0.209 },
      { token: "The", prob: 0.115 },
      { token: "bright", prob: 0.066 },
      { token: "dark", prob: 0.052 },
    ],
  },
  {
    layer: 1,
    topToken: "very",
    topProb: 0.365,
    targetToken: "blue",
    targetRank: 2,
    top5: [
      { token: "very", prob: 0.365 },
      { token: "is", prob: 0.181 },
      { token: "blue", prob: 0.148 },
      { token: "The", prob: 0.099 },
      { token: "bright", prob: 0.057 },
    ],
  },
  {
    layer: 2,
    topToken: "blue",
    topProb: 0.492,
    targetToken: "blue",
    targetRank: 0,
    top5: [
      { token: "blue", prob: 0.492 },
      { token: "very", prob: 0.231 },
      { token: "is", prob: 0.114 },
      { token: "The", prob: 0.062 },
      { token: "bright", prob: 0.036 },
    ],
  },
  {
    layer: 3,
    topToken: "blue",
    topProb: 0.874,
    targetToken: "blue",
    targetRank: 0,
    top5: [
      { token: "blue", prob: 0.874 },
      { token: "very", prob: 0.057 },
      { token: "is", prob: 0.028 },
      { token: "The", prob: 0.015 },
      { token: "bright", prob: 0.009 },
    ],
  },
];

export function HeroMiniWidget({ onNavigate }: { onNavigate: (path: string) => void }) {
  const [tab, setTab] = useState<"attention" | "lens">("attention");
  const targetPath = tab === "attention" ? "/workbench/05" : "/workbench/02";

  return (
    <div className="rounded-xl border border-slate-800 bg-surface-1 shadow-2xl shadow-black/50 overflow-hidden">
      <div className="flex items-center justify-between border-b border-slate-800 px-4 py-2.5 bg-surface-2/60">
        <div className="flex items-center gap-2">
          <span className="h-2 w-2 rounded-full bg-emerald-400" />
          <span className="text-xs font-mono text-slate-300">
            {tab === "attention" ? "induction-v1 · L1H1 Induction Stripe" : "logit-lens-v1 · 'The sky is' → 'blue'"}
          </span>
        </div>
        <div className="inline-flex rounded-md border border-slate-800 bg-surface-0 p-0.5 text-xs">
          <button
            type="button"
            onClick={() => setTab("attention")}
            className={`px-2.5 py-1 rounded transition ${
              tab === "attention" ? "bg-slate-800 text-slate-100 font-medium" : "text-slate-400 hover:text-slate-200"
            }`}
          >
            Attention
          </button>
          <button
            type="button"
            onClick={() => setTab("lens")}
            className={`px-2.5 py-1 rounded transition ${
              tab === "lens" ? "bg-slate-800 text-slate-100 font-medium" : "text-slate-400 hover:text-slate-200"
            }`}
          >
            Logit Lens
          </button>
        </div>
      </div>

      <div className="p-4">
        {tab === "attention" ? (
          <AttentionHeatmap
            tokens={DEMO_TOKENS}
            attention={DEMO_ATTENTION}
            initialLayer={1}
            initialHead={1}
            compact
          />
        ) : (
          <LogitLensStrip rows={DEMO_LENS} />
        )}
      </div>

      <div className="flex items-center justify-between border-t border-slate-800 px-4 py-2.5 bg-surface-0/70 text-xs">
        <span className="text-slate-400">
          {tab === "attention"
            ? "Notice how second A attends 0.96 to first B in L1H1."
            : "Target token 'blue' climbs from Rank #5 → #2 → #0."}
        </span>
        <AppLink
          href={targetPath}
          onNavigate={onNavigate}
          className="font-mono text-emerald-400 hover:text-emerald-300 font-medium whitespace-nowrap ml-3"
        >
          Inspect in Workbench →
        </AppLink>
      </div>
    </div>
  );
}
