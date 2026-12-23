import { useCallback, useSyncExternalStore } from "react";

export interface TestCaseResult {
  name: string;
  scope: "visible" | "hidden";
  passed: boolean;
  message: string;
}

export interface LogitLensRow {
  layer: number;
  topToken: string;
  topProb: number;
  top5: { token: string; prob: number }[];
  targetToken?: string;
  targetRank?: number;
}

export interface AttributionData {
  title: string;
  kind: "matrix" | "bars";
  labelsX?: string[];
  labelsY?: string[];
  matrix?: number[][];
  bars?: { label: string; value: number; group?: string }[];
}

export interface AttributionGraphNode {
  id: string;
  label: string;
  kind: "token" | "feature" | "error" | "logit";
  layer: number;
  activation: number;
  pruned: boolean;
}

export interface AttributionGraphEdge {
  source: string;
  target: string;
  weight: number;
}

export interface AttributionGraphKpi {
  label: string;
  value: string;
  tone: "emerald" | "sky" | "amber" | "violet";
}

export interface AttributionGraphData {
  title: string;
  nodes: AttributionGraphNode[];
  edges: AttributionGraphEdge[];
  kpis: AttributionGraphKpi[];
}

export interface ExecutionTelemetry {
  tokens: string[];
  attention: {
    n_layers: number;
    n_heads: number;
    patterns: number[][][][];
  };
  logitLens: LogitLensRow[];
  attribution: AttributionData;
  attributionGraph?: AttributionGraphData;
}

export interface ExecutionResult {
  passed: boolean;
  mode: "run" | "submit";
  runtime_ms: number;
  stdout: string;
  error: string | null;
  tests: TestCaseResult[];
  telemetry: ExecutionTelemetry | null;
}

export type WorkerState = "idle" | "loading" | "ready" | "running" | "error";

const EXEC_TIMEOUT_MS = 12_000;

interface PendingEntry {
  resolve: (res: ExecutionResult) => void;
  mode: "run" | "submit";
  timer: ReturnType<typeof setTimeout> | null;
}

// ---------------------------------------------------------------------------
// Module-level singleton Python sandbox.
//
// The Pyodide worker lives outside React, so navigating between "/", "/problems"
// and "/workbench/:id" (or between labs) never tears it down or re-downloads
// Pyodide + NumPy. Components subscribe to its state instead of owning it.
// ---------------------------------------------------------------------------

interface SandboxSnapshot {
  workerState: WorkerState;
  statusMessage: string;
}

let worker: Worker | null = null;
let workerReady = false;
let warmupStarted = false;
let warmupStartedAt: number | null = null;
let readyReported = false;
const pending = new Map<string, PendingEntry>();
const listeners = new Set<() => void>();
let snapshot: SandboxSnapshot = {
  workerState: "idle",
  statusMessage: "Python sandbox ready on demand",
};

function setSnapshot(workerState: WorkerState, statusMessage: string) {
  if (snapshot.workerState === workerState && snapshot.statusMessage === statusMessage) return;
  snapshot = { workerState, statusMessage };
  for (const l of Array.from(listeners)) l();
}

function now(): number {
  return typeof performance !== "undefined" ? performance.now() : Date.now();
}

function reportReady() {
  if (readyReported || warmupStartedAt === null) return;
  readyReported = true;
  const loadMs = Math.round(now() - warmupStartedAt);
  // Dynamic import keeps telemetry decoupled; emitted once per page session.
  void import("../lib/telemetry")
    .then(({ trackPyodideReady }) => trackPyodideReady(loadMs))
    .catch(() => {
      // Telemetry is best-effort.
    });
}

function clearEntry(requestId: string): PendingEntry | undefined {
  const entry = pending.get(requestId);
  if (entry) {
    if (entry.timer !== null) clearTimeout(entry.timer);
    pending.delete(requestId);
  }
  return entry;
}

function resetWorkerWithError(errorMessage: string) {
  if (worker) {
    worker.terminate();
    worker = null;
  }
  workerReady = false;
  warmupStarted = false;
  const entries = Array.from(pending.values());
  pending.clear();
  for (const entry of entries) {
    if (entry.timer !== null) clearTimeout(entry.timer);
    entry.resolve({
      passed: false,
      mode: entry.mode,
      runtime_ms: EXEC_TIMEOUT_MS,
      stdout: "",
      error: errorMessage,
      tests: [],
      telemetry: null,
    });
  }
  setSnapshot("idle", "Sandbox reset — ready for next run");
}

function armTimeout(requestId: string, entry: PendingEntry) {
  if (entry.timer !== null) return;
  entry.timer = setTimeout(() => {
    if (!pending.has(requestId)) return;
    resetWorkerWithError(
      "Execution timed out after 12s — check for infinite loops or heavy recursion. The Python sandbox has been cleanly restarted."
    );
  }, EXEC_TIMEOUT_MS);
}

function getWorker(): Worker {
  if (!worker) {
    const w = new Worker(new URL("./pyodideWorker.ts", import.meta.url), {
      type: "module",
    });
    w.onmessage = (event: MessageEvent) => {
      const msg = event.data;
      if (!msg) return;
      if (msg.type === "status") {
        if (msg.status === "ready" || msg.status === "running") {
          workerReady = true;
          reportReady();
          const hasQueued = pending.size > 0;
          setSnapshot(
            hasQueued ? "running" : msg.status,
            hasQueued ? "Running Python submission..." : msg.message
          );
          for (const [reqId, entry] of pending.entries()) {
            armTimeout(reqId, entry);
          }
        } else {
          setSnapshot(msg.status, msg.message);
        }
      } else if (msg.type === "result") {
        workerReady = true;
        reportReady();
        setSnapshot("ready", snapshot.statusMessage);
        const entry = clearEntry(msg.requestId);
        if (entry) {
          entry.resolve(msg.result);
        }
      } else if (msg.type === "error") {
        setSnapshot("error", msg.error || "Python worker error");
        const entry = clearEntry(msg.requestId);
        if (entry) {
          entry.resolve({
            passed: false,
            mode: entry.mode,
            runtime_ms: 0,
            stdout: "",
            error: msg.error || "Python runtime failed to initialize.",
            tests: [],
            telemetry: null,
          });
        }
      }
    };
    w.onerror = (err: ErrorEvent) => {
      resetWorkerWithError(
        err.message || "Python Web Worker crashed unexpectedly. Sandbox restarted."
      );
    };
    worker = w;
  }
  return worker;
}

/** Start loading Pyodide + NumPy in the shared worker (idempotent). */
export function warmupPyodide(): void {
  if (typeof Worker === "undefined") return;
  if (warmupStarted) return;
  warmupStarted = true;
  if (warmupStartedAt === null) warmupStartedAt = now();
  const w = getWorker();
  if (!workerReady) {
    setSnapshot("loading", "Initializing Python + NumPy Web Worker...");
  }
  w.postMessage({ type: "warmup" });
}

let prewarmScheduled = false;

/**
 * Gently prewarm the Python sandbox after the page has loaded and the main
 * thread is idle, so it never competes with first paint / LCP. Skipped for
 * visitors who asked to save data.
 */
export function prewarmPyodideInBackground(): void {
  if (typeof window === "undefined" || prewarmScheduled || warmupStarted) return;
  prewarmScheduled = true;
  const conn = (navigator as Navigator & { connection?: { saveData?: boolean } }).connection;
  if (conn?.saveData) return;

  const kick = () => {
    const idle = (
      window as Window & {
        requestIdleCallback?: (cb: () => void, opts?: { timeout: number }) => number;
      }
    ).requestIdleCallback;
    if (typeof idle === "function") {
      idle(() => warmupPyodide(), { timeout: 4000 });
    } else {
      window.setTimeout(() => warmupPyodide(), 1200);
    }
  };

  if (document.readyState === "complete") {
    window.setTimeout(kick, 300);
  } else {
    window.addEventListener("load", () => window.setTimeout(kick, 300), { once: true });
  }
}

export function executePython(
  problemId: string,
  code: string,
  mode: "run" | "submit"
): Promise<ExecutionResult> {
  const w = getWorker();
  const requestId = "req_" + Date.now() + "_" + Math.random().toString(36).slice(2, 8);
  if (workerReady) {
    setSnapshot("running", "Running Python submission...");
  } else {
    warmupStarted = true;
    if (warmupStartedAt === null) warmupStartedAt = now();
    setSnapshot("loading", "Starting Python + NumPy — your run is queued...");
  }
  return new Promise<ExecutionResult>((resolve) => {
    const entry: PendingEntry = { resolve, mode, timer: null };
    pending.set(requestId, entry);
    if (workerReady) {
      armTimeout(requestId, entry);
    }
    w.postMessage({ type: "run", requestId, problemId, code, mode });
  });
}

function subscribe(listener: () => void): () => void {
  listeners.add(listener);
  return () => {
    listeners.delete(listener);
  };
}

function getSnapshot(): SandboxSnapshot {
  return snapshot;
}

/**
 * React binding for the shared Python sandbox. Unmounting a component only
 * unsubscribes; the worker itself stays alive for the rest of the page session.
 */
export function usePyodideRunner() {
  const snap = useSyncExternalStore(subscribe, getSnapshot, getSnapshot);

  const warmup = useCallback(() => {
    warmupPyodide();
  }, []);

  const execute = useCallback(
    (problemId: string, code: string, mode: "run" | "submit"): Promise<ExecutionResult> =>
      executePython(problemId, code, mode),
    []
  );

  return { workerState: snap.workerState, statusMessage: snap.statusMessage, warmup, execute };
}
