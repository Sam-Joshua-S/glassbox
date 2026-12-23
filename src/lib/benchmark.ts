import type { ExecutionResult } from "../worker/usePyodideRunner";

/**
 * v2.1 "Yours vs. Reference" benchmark.
 * Reference times = median wall-clock of the reference solution in submit mode
 * (CPython 3 + NumPy, measured locally). Browser Pyodide adds interpreter overhead,
 * so treat the target as an order-of-magnitude guide, not a strict speed contest.
 */
export const REFERENCE_RUNTIME_MS: Record<string, number> = {
  "01": 9.2, "02": 2.5, "03": 40.9, "04": 3.4, "05": 2.7, "06": 13.9, "07": 17.6,
  "08": 15.3, "09": 49.1, "10": 16.2, "11": 7.2, "12": 50.5, "13": 15.7, "14": 8.2,
  "15": 60.3, "16": 6.3, "17": 1.6, "18": 3.1, "19": 5.0, "20": 23.9, "21": 21.1,
  "22": 3.2, "23": 11.7, "24": 14.2, "25": 3.4, "26": 3.5, "27": 2.1, "28": 50.8,
};

export interface ExtractedMetric {
  label: string;
  value: string;
}

const METRIC_PATTERNS: { label: string; re: RegExp }[] = [
  { label: "Faithfulness", re: /faithfulness\s*[=:]\s*([0-9]+(?:\.[0-9]+)?%?)/i },
  { label: "AUROC", re: /AUROC\s*[=:]\s*([0-9]+(?:\.[0-9]+)?)/i },
  { label: "F1", re: /\bF1\s*[=:]\s*([0-9]+(?:\.[0-9]+)?)/i },
  { label: "FVE", re: /\bFVE\s*[=:]\s*([0-9]+(?:\.[0-9]+)?)/i },
  { label: "Ablation drop", re: /ablation drop\s*[=:]\s*([0-9]+(?:\.[0-9]+)?%?)/i },
];

/** Pull continuous grader metrics (faithfulness / AUROC / F1 / ...) from test messages and graph KPIs. */
export function extractMetrics(result: ExecutionResult): ExtractedMetric[] {
  const texts: string[] = result.tests.map((t) => t.message);
  for (const kpi of result.telemetry?.attributionGraph?.kpis ?? []) {
    texts.push(`${kpi.label} = ${kpi.value}`);
  }
  const found: ExtractedMetric[] = [];
  for (const { label, re } of METRIC_PATTERNS) {
    for (const text of texts) {
      const m = text.match(re);
      if (m) {
        found.push({ label, value: m[1] });
        break;
      }
    }
  }
  return found.slice(0, 3);
}
