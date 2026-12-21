/// <reference lib="webworker" />
import glassboxPy from "../python/glassbox.py?raw";
import graderPy from "../python/grader.py?raw";

interface PyodideInstance {
  loadPackage: (pkgs: string | string[]) => Promise<void>;
  runPythonAsync: (code: string) => Promise<unknown>;
  FS: { writeFile: (path: string, data: string, opts?: { encoding: string }) => void };
  globals: { set: (key: string, val: unknown) => void };
}

let pyodidePromise: Promise<PyodideInstance> | null = null;

async function ensurePyodide(): Promise<PyodideInstance> {
  if (!pyodidePromise) {
    pyodidePromise = (async () => {
      self.postMessage({ type: "status", status: "loading", message: "Loading Python 3.12 (Pyodide) runtime..." });
      const pyodideUrl = "https://cdn.jsdelivr.net/pyodide/v0.26.4/full/pyodide.mjs";
      const mod = await import(/* @vite-ignore */ pyodideUrl);
      const pyodide: PyodideInstance = await mod.loadPyodide({
        indexURL: "https://cdn.jsdelivr.net/pyodide/v0.26.4/full/",
      });
      self.postMessage({ type: "status", status: "loading", message: "Loading NumPy..." });
      await pyodide.loadPackage(["numpy"]);
      self.postMessage({ type: "status", status: "loading", message: "Mounting glassbox MicroTransformer engine..." });
      pyodide.FS.writeFile("/home/pyodide/glassbox.py", glassboxPy, { encoding: "utf8" });
      pyodide.FS.writeFile("/home/pyodide/grader.py", graderPy, { encoding: "utf8" });
      await pyodide.runPythonAsync("import sys\nif '/home/pyodide' not in sys.path: sys.path.insert(0, '/home/pyodide')\nimport glassbox, grader");
      self.postMessage({ type: "status", status: "ready", message: "Python + NumPy ready (in-browser)" });
      return pyodide;
    })().catch((err) => {
      pyodidePromise = null;
      throw err;
    });
  }
  return pyodidePromise;
}

self.onmessage = async (event: MessageEvent) => {
  const data = event.data;
  if (!data || typeof data !== "object") return;
  if (data.type === "warmup") {
    try {
      await ensurePyodide();
    } catch (err) {
      self.postMessage({
        type: "error",
        requestId: data.requestId ?? null,
        error: err instanceof Error ? err.message : String(err),
      });
    }
    return;
  }
  if (data.type === "run") {
    const { requestId, problemId, code, mode } = data;
    try {
      const pyodide = await ensurePyodide();
      pyodide.globals.set("__gb_pid", String(problemId));
      pyodide.globals.set("__gb_code", String(code));
      pyodide.globals.set("__gb_mode", String(mode || "run"));
      const jsonStr = (await pyodide.runPythonAsync("grader.run_submission(__gb_pid, __gb_code, __gb_mode)")) as string;
      self.postMessage({ type: "result", requestId, result: JSON.parse(jsonStr) });
    } catch (err) {
      self.postMessage({
        type: "error",
        requestId,
        error: err instanceof Error ? err.message : String(err),
      });
    }
  }
};
