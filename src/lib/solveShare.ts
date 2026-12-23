import type { Problem } from "../data/problems";

export interface SolveShareParams {
  problem: Pick<Problem, "id" | "title" | "track" | "difficulty" | "concept">;
  runtimeMs: number;
  unaided: boolean;
  hintsUsed?: number;
  expertSolve?: boolean;
}

export function formatRuntimeMs(runtimeMs: number): string {
  if (!Number.isFinite(runtimeMs) || runtimeMs <= 0) return "<1.0 ms";
  return `${runtimeMs.toFixed(1)} ms`;
}

export function buildSolveShareText({
  problem,
  runtimeMs,
  unaided,
  hintsUsed = 0,
  expertSolve = false,
}: SolveShareParams): string {
  const modeTag = expertSolve
    ? "Expert Mode"
    : unaided
    ? "unaided"
    : `${hintsUsed} hint${hintsUsed === 1 ? "" : "s"}`;
  return `Solved Glassbox #${problem.id} — ${problem.title} (${formatRuntimeMs(runtimeMs)}, ${modeTag}) · https://glassbox-psi.vercel.app/workbench/${problem.id}`;
}

function escapeXml(value: string): string {
  return value
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&apos;");
}

export function buildSolveCardSvg({
  problem,
  runtimeMs,
  unaided,
  hintsUsed = 0,
  expertSolve = false,
}: SolveShareParams): string {
  const rt = formatRuntimeMs(runtimeMs);
  const statusLabel = expertSolve
    ? "EXPERT MODE SOLVE"
    : unaided
    ? "UNAIDED SOLVE"
    : `SOLVED · ${hintsUsed} HINT${hintsUsed === 1 ? "" : "S"}`;
  const titleText =
    problem.title.length > 42 ? `${problem.title.slice(0, 41)}…` : problem.title;
  const conceptText =
    problem.concept.length > 68 ? `${problem.concept.slice(0, 67)}…` : problem.concept;
  const urlText = `glassbox-psi.vercel.app/workbench/${problem.id}`;

  return `<svg xmlns="http://www.w3.org/2000/svg" width="880" height="440" viewBox="0 0 880 440" role="img" aria-label="Glassbox Solve Proof Card #${escapeXml(problem.id)}">
  <defs>
    <linearGradient id="bg" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="#090b0f"/>
      <stop offset="100%" stop-color="#0f172a"/>
    </linearGradient>
    <linearGradient id="accent" x1="0" y1="0" x2="1" y2="0">
      <stop offset="0%" stop-color="#10b981"/>
      <stop offset="100%" stop-color="#38bdf8"/>
    </linearGradient>
  </defs>
  <rect width="880" height="440" rx="20" fill="url(#bg)"/>
  <rect x="20" y="20" width="840" height="400" rx="16" fill="#0d1117" stroke="#1e293b" stroke-width="1.5"/>
  <rect x="44" y="20" width="792" height="3" rx="1.5" fill="url(#accent)"/>

  <!-- Brand Mark -->
  <rect x="48" y="52" width="38" height="38" rx="9" fill="#0f131a" stroke="#10b981" stroke-width="1.5"/>
  <rect x="56" y="60" width="9" height="9" rx="2" fill="#10b981"/>
  <rect x="69" y="60" width="9" height="9" rx="2" fill="#34d399" fill-opacity="0.45"/>
  <rect x="56" y="73" width="9" height="9" rx="2" fill="#38bdf8" fill-opacity="0.6"/>
  <rect x="69" y="73" width="9" height="9" rx="2" fill="#10b981"/>
  <text x="98" y="77" fill="#f8fafc" font-family="Inter, system-ui, -apple-system, sans-serif" font-size="22" font-weight="700">Glassbox</text>

  <!-- Accepted Status Pill -->
  <rect x="606" y="55" width="226" height="32" rx="16" fill="#10b981" fill-opacity="0.14" stroke="#10b981" stroke-opacity="0.55" stroke-width="1"/>
  <text x="719" y="76" text-anchor="middle" fill="#6ee7b7" font-family="JetBrains Mono, ui-monospace, monospace" font-size="12" font-weight="600">✓ ${escapeXml(statusLabel)}</text>

  <!-- Lab Header -->
  <text x="48" y="136" fill="#34d399" font-family="JetBrains Mono, ui-monospace, monospace" font-size="14" font-weight="600">LAB #${escapeXml(problem.id)}  ·  ${escapeXml(problem.track.toUpperCase())}  ·  ${escapeXml(problem.difficulty.toUpperCase())}</text>
  <text x="48" y="182" fill="#f8fafc" font-family="Inter, system-ui, -apple-system, sans-serif" font-size="34" font-weight="700">${escapeXml(titleText)}</text>
  <text x="48" y="216" fill="#94a3b8" font-family="Inter, system-ui, -apple-system, sans-serif" font-size="16">${escapeXml(conceptText)}</text>

  <!-- Metric Boxes -->
  <rect x="48" y="248" width="246" height="82" rx="12" fill="#111827" stroke="#1e293b" stroke-width="1"/>
  <text x="66" y="274" fill="#94a3b8" font-family="JetBrains Mono, ui-monospace, monospace" font-size="11" font-weight="600">RUNTIME (PYODIDE)</text>
  <text x="66" y="308" fill="#34d399" font-family="JetBrains Mono, ui-monospace, monospace" font-size="24" font-weight="700">${escapeXml(rt)}</text>

  <rect x="310" y="248" width="246" height="82" rx="12" fill="#111827" stroke="#1e293b" stroke-width="1"/>
  <text x="328" y="274" fill="#94a3b8" font-family="JetBrains Mono, ui-monospace, monospace" font-size="11" font-weight="600">TRACK</text>
  <text x="328" y="308" fill="#38bdf8" font-family="JetBrains Mono, ui-monospace, monospace" font-size="22" font-weight="700">${escapeXml(problem.track)}</text>

  <rect x="572" y="248" width="260" height="82" rx="12" fill="#111827" stroke="#1e293b" stroke-width="1"/>
  <text x="590" y="274" fill="#94a3b8" font-family="JetBrains Mono, ui-monospace, monospace" font-size="11" font-weight="600">VERIFICATION</text>
  <text x="590" y="308" fill="#e2e8f0" font-family="JetBrains Mono, ui-monospace, monospace" font-size="18" font-weight="600">Deterministic Grader</text>

  <!-- Footer -->
  <line x1="48" y1="358" x2="832" y2="358" stroke="#1e293b" stroke-width="1"/>
  <text x="48" y="390" fill="#34d399" font-family="JetBrains Mono, ui-monospace, monospace" font-size="15" font-weight="600">${escapeXml(urlText)}</text>
  <text x="832" y="390" text-anchor="end" fill="#64748b" font-family="Inter, system-ui, -apple-system, sans-serif" font-size="13">LeetCode for Mechanistic Interpretability</text>
</svg>
`;
}

export function downloadSolveCardSvg(params: SolveShareParams): void {
  const svg = buildSolveCardSvg(params);
  const blob = new Blob([svg], { type: "image/svg+xml;charset=utf-8" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = `glassbox-solve-${params.problem.id}.svg`;
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}
