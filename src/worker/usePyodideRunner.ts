import { useCallback, useEffect, useRef, useState } from "react";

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

export function usePyodideRunner() {
  const workerRef = useRef<Worker | null>(null);
  const workerReadyRef = useRef<boolean>(false);
  const warmupStartedRef = useRef<boolean>(false);
  const pendingRef = useRef<Map<string, PendingEntry>>(new Map());
  const [workerState, setWorkerState] = useState<WorkerState>("idle");
  const [statusMessage, setStatusMessage] = useState<string>("Python sandbox ready on demand");

  const clearEntry = useCallback((requestId: string): PendingEntry | undefined => {
    const entry = pendingRef.current.get(requestId);
    if (entry) {
      if (entry.timer !== null) clearTimeout(entry.timer);
      pendingRef.current.delete(requestId);
    }
    return entry;
  }, []);

  const resetWorkerWithError = useCallback((errorMessage: string) => {
    if (workerRef.current) {
      workerRef.current.terminate();
      workerRef.current = null;
    }
    workerReadyRef.current = false;
    warmupStartedRef.current = false;
    const entries = Array.from(pendingRef.current.values());
    pendingRef.current.clear();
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
    setWorkerState("idle");
    setStatusMessage("Sandbox reset — ready for next run");
  }, []);

  const armTimeout = useCallback(
    (requestId: string, entry: PendingEntry) => {
      if (entry.timer !== null) return;
      entry.timer = setTimeout(() => {
        if (!pendingRef.current.has(requestId)) return;
        resetWorkerWithError(
          "Execution timed out after 12s — check for infinite loops or heavy recursion. The Python sandbox has been cleanly restarted."
        );
      }, EXEC_TIMEOUT_MS);
    },
    [resetWorkerWithError]
  );

  const getWorker = useCallback(() => {
    if (!workerRef.current) {
      const worker = new Worker(new URL("./pyodideWorker.ts", import.meta.url), {
        type: "module",
      });
      worker.onmessage = (event: MessageEvent) => {
        const msg = event.data;
        if (!msg) return;
        if (msg.type === "status") {
          if (msg.status === "ready" || msg.status === "running") {
            workerReadyRef.current = true;
            const hasQueued = pendingRef.current.size > 0;
            setWorkerState(hasQueued ? "running" : msg.status);
            setStatusMessage(hasQueued ? "Running Python submission..." : msg.message);
            for (const [reqId, entry] of pendingRef.current.entries()) {
              armTimeout(reqId, entry);
            }
          } else {
            setWorkerState(msg.status);
            setStatusMessage(msg.message);
          }
        } else if (msg.type === "result") {
          workerReadyRef.current = true;
          setWorkerState("ready");
          const entry = clearEntry(msg.requestId);
          if (entry) {
            entry.resolve(msg.result);
          }
        } else if (msg.type === "error") {
          setWorkerState("error");
          setStatusMessage(msg.error || "Python worker error");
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
      worker.onerror = (err: ErrorEvent) => {
        resetWorkerWithError(
          err.message || "Python Web Worker crashed unexpectedly. Sandbox restarted."
        );
      };
      workerRef.current = worker;
    }
    return workerRef.current;
  }, [armTimeout, clearEntry, resetWorkerWithError]);

  const warmup = useCallback(() => {
    if (warmupStartedRef.current) return;
    warmupStartedRef.current = true;
    const worker = getWorker();
    setWorkerState("loading");
    setStatusMessage("Initializing Python + NumPy Web Worker...");
    worker.postMessage({ type: "warmup" });
  }, [getWorker]);

  const execute = useCallback(
    (problemId: string, code: string, mode: "run" | "submit"): Promise<ExecutionResult> => {
      const worker = getWorker();
      const requestId = "req_" + Date.now() + "_" + Math.random().toString(36).slice(2, 8);
      if (workerReadyRef.current) {
        setWorkerState("running");
        setStatusMessage("Running Python submission...");
      } else {
        warmupStartedRef.current = true;
        setWorkerState("loading");
        setStatusMessage("Starting Python + NumPy — your run is queued...");
      }
      return new Promise<ExecutionResult>((resolve) => {
        const entry: PendingEntry = { resolve, mode, timer: null };
        pendingRef.current.set(requestId, entry);
        if (workerReadyRef.current) {
          armTimeout(requestId, entry);
        }
        worker.postMessage({ type: "run", requestId, problemId, code, mode });
      });
    },
    [armTimeout, getWorker]
  );

  useEffect(() => {
    return () => {
      for (const entry of pendingRef.current.values()) {
        if (entry.timer !== null) clearTimeout(entry.timer);
      }
      pendingRef.current.clear();
      workerRef.current?.terminate();
      workerRef.current = null;
      workerReadyRef.current = false;
    };
  }, []);

  return { workerState, statusMessage, warmup, execute };
}
