import React, { useMemo, useState } from "react";
import type {
  AttributionData,
  AttributionGraphData,
  ExecutionTelemetry,
  LogitLensRow,
} from "../worker/usePyodideRunner";

export function AttentionHeatmap({
  tokens,
  attention,
  initialLayer = 0,
  initialHead = 0,
  compact = false,
}: {
  tokens: string[];
  attention: ExecutionTelemetry["attention"];
  initialLayer?: number;
  initialHead?: number;
  compact?: boolean;
}) {
  const [layer, setLayer] = useState(Math.min(initialLayer, attention.n_layers - 1));
  const [head, setHead] = useState(Math.min(initialHead, attention.n_heads - 1));
  const [hovered, setHovered] = useState<{ q: number; k: number; w: number } | null>(null);

  const safeLayer = Math.min(layer, attention.n_layers - 1);
  const safeHead = Math.min(head, attention.n_heads - 1);
  const matrix = attention.patterns[safeLayer]?.[safeHead] ?? [];

  return (
    <div className="space-y-3">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex flex-wrap items-center gap-2 text-xs">
          <span className="text-slate-400 font-medium">Layer:</span>
          <div className="inline-flex rounded-md border border-slate-800 bg-surface-0 p-0.5">
            {Array.from({ length: attention.n_layers }).map((_, l) => (
              <button
                key={l}
                type="button"
                onClick={() => setLayer(l)}
                className={`px-2 py-0.5 rounded font-mono transition ${
                  safeLayer === l
                    ? "bg-emerald-500/20 text-emerald-300 border border-emerald-500/40"
                    : "text-slate-400 hover:text-slate-200"
                }`}
              >
                L{l}
              </button>
            ))}
          </div>
          <span className="text-slate-400 font-medium ml-1">Head:</span>
          <div className="inline-flex rounded-md border border-slate-800 bg-surface-0 p-0.5">
            {Array.from({ length: attention.n_heads }).map((_, h) => (
              <button
                key={h}
                type="button"
                onClick={() => setHead(h)}
                className={`px-2 py-0.5 rounded font-mono transition ${
                  safeHead === h
                    ? "bg-sky-500/20 text-sky-300 border border-sky-500/40"
                    : "text-slate-400 hover:text-slate-200"
                }`}
              >
                H{h}
              </button>
            ))}
          </div>
        </div>
        <div className="text-xs font-mono text-slate-400 h-5 flex items-center">
          {hovered ? (
            <span>
              <span className="text-slate-200">{tokens[hovered.q]}</span>
              <span className="text-slate-500"> → </span>
              <span className="text-slate-200">{tokens[hovered.k]}</span>
              <span className="text-emerald-400 ml-2 font-semibold">{hovered.w.toFixed(4)}</span>
            </span>
          ) : (
            <span>Hover a cell for exact weight</span>
          )}
        </div>
      </div>

      <div className="overflow-x-auto pb-1">
        <table className="border-collapse text-[11px] font-mono">
          <thead>
            <tr>
              <th className="p-1 text-left text-slate-500 font-normal">Q \ K</th>
              {tokens.map((t, k) => (
                <th
                  key={k}
                  className={`${compact ? "px-1 py-1" : "px-1.5 py-1"} text-center font-normal text-slate-400 max-w-[54px] truncate`}
                  title={`pos ${k}: ${t}`}
                >
                  {t}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {tokens.map((qTok, q) => (
              <tr key={q}>
                <td
                  className="pr-2 py-0.5 text-right text-slate-300 whitespace-nowrap"
                  title={`pos ${q}: ${qTok}`}
                >
                  <span className="text-slate-600 mr-1">{q}</span>
                  {qTok}
                </td>
                {tokens.map((_, k) => {
                  const w = matrix[q]?.[k] ?? 0;
                  const masked = k > q;
                  const alpha = masked ? 0 : Math.min(1, Math.max(0.04, w));
                  return (
                    <td key={k} className="p-0.5">
                      <div
                        onMouseEnter={() => !masked && setHovered({ q, k, w })}
                        onMouseLeave={() => setHovered(null)}
                        className={`${compact ? "w-6 h-6" : "w-8 h-7"} rounded-sm flex items-center justify-center transition-transform cursor-crosshair border ${
                          masked
                            ? "bg-slate-900/40 border-slate-900 text-slate-700"
                            : "border-slate-800/70 hover:scale-110 hover:border-emerald-300"
                        }`}
                        style={
                          masked
                            ? undefined
                            : {
                                backgroundColor: `rgba(16, 185, 129, ${(alpha * 0.85).toFixed(3)})`,
                                color: w > 0.45 ? "#04130d" : "#94a3b8",
                              }
                        }
                      >
                        {!masked && !compact && w >= 0.05 ? w.toFixed(2).replace(/^0/, "") : ""}
                      </div>
                    </td>
                  );
                })}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}

export function LogitLensStrip({ rows }: { rows: LogitLensRow[] }) {
  return (
    <div className="space-y-2.5">
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-2.5">
        {rows.map((row) => (
          <div
            key={row.layer}
            className="rounded-lg border border-slate-800 bg-surface-0 p-3 flex flex-col justify-between gap-2"
          >
            <div className="flex items-center justify-between text-xs">
              <span className="font-mono text-slate-400">Layer {row.layer}</span>
              {row.targetToken !== undefined && row.targetRank !== undefined && (
                <span
                  className={`font-mono px-1.5 py-0.5 rounded text-[11px] ${
                    row.targetRank === 0
                      ? "bg-emerald-500/20 text-emerald-300 border border-emerald-500/30"
                      : "bg-slate-800 text-slate-300"
                  }`}
                >
                  {row.targetToken}: #{row.targetRank}
                </span>
              )}
            </div>

            <div>
              <div className="flex items-baseline justify-between gap-2">
                <span className="font-mono text-base font-semibold text-slate-100 truncate">
                  {row.topToken}
                </span>
                <span className="font-mono text-xs text-emerald-400">
                  {(row.topProb * 100).toFixed(1)}%
                </span>
              </div>
              <div className="mt-1.5 h-1.5 w-full rounded-full bg-slate-800 overflow-hidden">
                <div
                  className="h-full rounded-full bg-emerald-500 transition-all"
                  style={{ width: `${Math.min(100, Math.max(4, row.topProb * 100))}%` }}
                />
              </div>
            </div>

            <div className="pt-1 border-t border-slate-800/80 space-y-0.5">
              {row.top5.slice(1, 4).map((alt) => (
                <div key={alt.token} className="flex items-center justify-between text-[11px] font-mono text-slate-400">
                  <span className="truncate">{alt.token}</span>
                  <span>{(alt.prob * 100).toFixed(1)}%</span>
                </div>
              ))}
            </div>
          </div>
        ))}
      </div>
    </div>
  );
}

export function AttributionView({ data }: { data: AttributionData }) {
  const maxAbs = useMemo(() => {
    if (data.kind === "bars" && data.bars) {
      return Math.max(0.01, ...data.bars.map((b) => Math.abs(b.value)));
    }
    if (data.kind === "matrix" && data.matrix) {
      return Math.max(0.01, ...data.matrix.flat().map((v) => Math.abs(v)));
    }
    return 1;
  }, [data]);

  return (
    <div className="space-y-3">
      <div className="text-xs font-medium text-slate-300">{data.title}</div>

      {data.kind === "matrix" && data.matrix && (
        <div className="overflow-x-auto">
          <table className="border-collapse font-mono text-xs">
            <thead>
              <tr>
                <th className="p-1.5 text-slate-500 font-normal text-left">L \ H</th>
                {(data.labelsX ?? []).map((lx) => (
                  <th key={lx} className="px-3 py-1.5 text-slate-400 font-normal text-center">
                    {lx}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {data.matrix.map((row, rIdx) => (
                <tr key={rIdx}>
                  <td className="pr-3 py-1 text-slate-400">{data.labelsY?.[rIdx] ?? `L${rIdx}`}</td>
                  {row.map((val, cIdx) => {
                    const norm = Math.min(1, Math.abs(val) / maxAbs);
                    const isNeg = val < 0;
                    const bg = isNeg
                      ? `rgba(244, 63, 94, ${(norm * 0.75 + 0.06).toFixed(3)})`
                      : `rgba(16, 185, 129, ${(norm * 0.8 + 0.05).toFixed(3)})`;
                    return (
                      <td key={cIdx} className="p-1">
                        <div
                          className="w-16 h-10 rounded-md border border-slate-800 flex items-center justify-center font-semibold"
                          style={{
                            backgroundColor: bg,
                            color: norm > 0.55 ? "#04130d" : "#e2e8f0",
                          }}
                        >
                          {val.toFixed(2)}
                        </div>
                      </td>
                    );
                  })}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}

      {data.kind === "bars" && data.bars && (
        <div className="space-y-2">
          {data.bars.map((bar) => {
            const pct = Math.min(100, (Math.abs(bar.value) / maxAbs) * 100);
            const barColor =
              bar.group === "harmful"
                ? "bg-rose-500"
                : bar.group === "benign"
                ? "bg-sky-500"
                : "bg-emerald-500";
            return (
              <div key={bar.label} className="grid grid-cols-[96px_1fr_64px] items-center gap-3 text-xs font-mono">
                <span className="text-slate-300 truncate">{bar.label}</span>
                <div className="h-2.5 rounded-full bg-slate-800/90 overflow-hidden">
                  <div
                    className={`h-full rounded-full ${barColor} transition-all`}
                    style={{ width: `${Math.max(3, pct)}%` }}
                  />
                </div>
                <span className="text-right text-slate-300">{bar.value.toFixed(3)}</span>
              </div>
            );
          })}
        </div>
      )}
    </div>
  );
}


export function AttributionGraphView({ data }: { data: AttributionGraphData }) {
  const [hoveredNodeId, setHoveredNodeId] = useState<string | null>(null);

  const layout = useMemo(() => {
    const colOrder = [-1, 0, 1, 2, 3];
    const colX: Record<number, number> = {
      [-1]: 78,
      0: 235,
      1: 400,
      2: 565,
      3: 722,
    };
    const grouped: Record<number, typeof data.nodes> = {};
    for (const c of colOrder) grouped[c] = [];
    for (const n of data.nodes) {
      const col = colX[n.layer] !== undefined ? n.layer : 3;
      grouped[col].push(n);
    }

    const pos: Record<string, { x: number; y: number }> = {};
    const height = 270;
    for (const c of colOrder) {
      const list = grouped[c];
      const step = height / Math.max(list.length + 1, 2);
      list.forEach((n, idx) => {
        pos[n.id] = { x: colX[c], y: Math.round(step * (idx + 1)) };
      });
    }
    const maxWeight = Math.max(
      ...data.edges.map((e) => Math.abs(e.weight)),
      0.01
    );
    return { pos, maxWeight, height };
  }, [data]);

  const toneStyles: Record<string, string> = {
    emerald: "border-emerald-500/30 bg-emerald-500/10 text-emerald-300",
    sky: "border-sky-500/30 bg-sky-500/10 text-sky-300",
    amber: "border-amber-500/30 bg-amber-500/10 text-amber-300",
    violet: "border-violet-500/30 bg-violet-500/10 text-violet-300",
  };

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="text-xs font-medium text-slate-200">{data.title}</div>
        <div className="flex items-center gap-3 text-[11px] font-mono text-slate-400">
          <span className="inline-flex items-center gap-1">
            <span className="h-2 w-2 rounded-full bg-emerald-400" /> +edge
          </span>
          <span className="inline-flex items-center gap-1">
            <span className="h-2 w-2 rounded-full bg-rose-400" /> −edge
          </span>
          <span className="inline-flex items-center gap-1">
            <span className="h-2 w-2 rounded-full bg-amber-400" /> error node
          </span>
        </div>
      </div>

      {data.kpis.length > 0 && (
        <div className="grid grid-cols-2 sm:grid-cols-4 gap-2">
          {data.kpis.map((k) => (
            <div
              key={k.label}
              className={`rounded-lg border px-3 py-2 ${toneStyles[k.tone] ?? toneStyles.sky}`}
            >
              <div className="text-[10px] uppercase tracking-wide opacity-80">
                {k.label}
              </div>
              <div className="font-mono text-sm font-semibold mt-0.5">
                {k.value}
              </div>
            </div>
          ))}
        </div>
      )}

      <div className="overflow-x-auto rounded-lg border border-slate-800 bg-[#070a0f] p-2">
        <svg
          viewBox={`0 0 800 ${layout.height}`}
          className="w-full min-w-[640px] h-auto"
          role="img"
          aria-label={data.title}
        >
          {/* Column headers */}
          {[
            { x: 78, label: "INPUT" },
            { x: 235, label: "LAYER 0" },
            { x: 400, label: "LAYER 1" },
            { x: 565, label: "LAYER 2" },
            { x: 722, label: "LOGIT" },
          ].map((h) => (
            <text
              key={h.label}
              x={h.x}
              y={14}
              textAnchor="middle"
              className="fill-slate-500 font-mono text-[9px]"
            >
              {h.label}
            </text>
          ))}

          {/* Edges */}
          {data.edges.map((e, i) => {
            const p1 = layout.pos[e.source];
            const p2 = layout.pos[e.target];
            if (!p1 || !p2) return null;
            const norm = Math.abs(e.weight) / layout.maxWeight;
            const strokeW = Math.max(0.9, norm * 3.8);
            const isHighlighted =
              !hoveredNodeId ||
              e.source === hoveredNodeId ||
              e.target === hoveredNodeId;
            const midX = (p1.x + p2.x) / 2;
            const d = `M ${p1.x + 56} ${p1.y} C ${midX} ${p1.y}, ${midX} ${p2.y}, ${p2.x - 56} ${p2.y}`;
            return (
              <path
                key={`${e.source}-${e.target}-${i}`}
                d={d}
                fill="none"
                stroke={e.weight >= 0 ? "#34d399" : "#fb7185"}
                strokeWidth={strokeW}
                strokeOpacity={isHighlighted ? Math.max(0.28, norm * 0.85) : 0.08}
              />
            );
          })}

          {/* Nodes */}
          {data.nodes.map((n) => {
            const p = layout.pos[n.id];
            if (!p) return null;
            const fill =
              n.kind === "token"
                ? "#0f172a"
                : n.kind === "logit"
                ? "#052e16"
                : n.kind === "error"
                ? "#271705"
                : n.pruned
                ? "#0f131a"
                : "#0c192c";
            const stroke =
              n.kind === "token"
                ? "#38bdf8"
                : n.kind === "logit"
                ? "#34d399"
                : n.kind === "error"
                ? "#f59e0b"
                : n.pruned
                ? "#334155"
                : "#60a5fa";
            const shortLabel =
              n.label.length > 17 ? n.label.slice(0, 16) + "…" : n.label;
            return (
              <g
                key={n.id}
                transform={`translate(${p.x - 56}, ${p.y - 15})`}
                opacity={n.pruned ? 0.38 : 1}
                onMouseEnter={() => setHoveredNodeId(n.id)}
                onMouseLeave={() => setHoveredNodeId(null)}
                className="cursor-pointer"
              >
                <rect
                  width={112}
                  height={30}
                  rx={6}
                  fill={fill}
                  stroke={stroke}
                  strokeWidth={hoveredNodeId === n.id ? 2 : 1.1}
                  strokeDasharray={n.pruned ? "3 2" : undefined}
                />
                <text
                  x={56}
                  y={12}
                  textAnchor="middle"
                  className="fill-slate-200 font-mono text-[8.5px]"
                >
                  {shortLabel}
                </text>
                <text
                  x={56}
                  y={23}
                  textAnchor="middle"
                  className="fill-slate-400 font-mono text-[8px]"
                >
                  {n.kind === "error"
                    ? `||ε||=${n.activation}`
                    : n.kind === "logit"
                    ? `Δ=${n.activation}`
                    : n.kind === "token"
                    ? "embed"
                    : `a=${n.activation}`}
                </text>
              </g>
            );
          })}
        </svg>
      </div>
    </div>
  );
}
