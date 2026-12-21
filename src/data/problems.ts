// Backwards-compatible entry point: re-exports the lightweight catalog metadata.
// Heavy workbench-only content lives in ./problemDetails.ts and is imported only
// by the lazy-loaded Workbench route so it stays out of the initial bundle.
export * from "./problemIndex";
