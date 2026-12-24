// Verifiable Proof-of-Solve receipts (client-side, Web Crypto SHA-256, no login required).
//
// A receipt is a compact JSON payload encoded as base64url in /verify?r=<payload>.
// `sig` is the first 16 hex chars of SHA-256 over the canonical payload plus a public
// receipt salt, so any edited field in a shared link is flagged as invalid on /verify.
//
// Honest scope: the salt ships in the public JS bundle, so this is tamper-evidence
// (the receipt was issued by Glassbox's client and not edited afterwards), not a
// server-signed credential and not proof of identity.

export const PROOF_BASE_URL = "https://glassbox-psi.vercel.app";
const RECEIPT_SALT = "glassbox-workbench-proof-of-solve-v1";
const SNAPSHOT_PREFIX = "glassbox_proof_v1_";
const DRAFT_PREFIX = "glassbox_draft_v1_";

export interface ProofReceipt {
  v: 1;
  problemId: string;
  problemTitle: string;
  codeHash: string;
  passedTests: number;
  totalTests: number;
  runtimeMs: number;
  expertMode: boolean;
  hintsUsed: number;
  solvedAt: string;
  sig: string;
}

export type ProofPayload = Omit<ProofReceipt, "sig">;

export interface ProofSnapshot {
  code: string;
  passedTests: number;
  totalTests: number;
  runtimeMs: number;
  expertMode: boolean;
  hintsUsed: number;
  solvedAt: string;
}

/** Normalize line endings and trailing whitespace so cosmetic edits don't change the fingerprint. */
export function normalizeSolutionCode(code: string): string {
  return code
    .replace(/\r\n?/g, "\n")
    .split("\n")
    .map((line) => line.replace(/[ \t]+$/g, ""))
    .join("\n")
    .trim();
}

async function sha256Hex(input: string): Promise<string> {
  const bytes = new TextEncoder().encode(input);
  const digest = await crypto.subtle.digest("SHA-256", bytes);
  return Array.from(new Uint8Array(digest))
    .map((b) => b.toString(16).padStart(2, "0"))
    .join("");
}

export async function computeCodeHash(code: string): Promise<string> {
  return (await sha256Hex(normalizeSolutionCode(code))).slice(0, 12);
}

function canonicalString(p: ProofPayload): string {
  return JSON.stringify([
    p.v,
    p.problemId,
    p.problemTitle,
    p.codeHash,
    p.passedTests,
    p.totalTests,
    p.runtimeMs,
    p.expertMode,
    p.hintsUsed,
    p.solvedAt,
  ]);
}

async function computeSig(p: ProofPayload): Promise<string> {
  return (await sha256Hex(canonicalString(p) + "|" + RECEIPT_SALT)).slice(0, 16);
}

function toBase64Url(text: string): string {
  const bytes = new TextEncoder().encode(text);
  let bin = "";
  for (const b of bytes) bin += String.fromCharCode(b);
  return btoa(bin).replace(/\+/g, "-").replace(/\//g, "_").replace(/=+$/g, "");
}

function fromBase64Url(encoded: string): string {
  const b64 = encoded.replace(/-/g, "+").replace(/_/g, "/");
  const padded = b64 + "=".repeat((4 - (b64.length % 4)) % 4);
  const bin = atob(padded);
  const bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
  return new TextDecoder("utf-8", { fatal: true }).decode(bytes);
}

function isoDate(value: string): string {
  const d = new Date(value);
  if (Number.isNaN(d.getTime())) return new Date().toISOString().slice(0, 10);
  return d.toISOString().slice(0, 10);
}

export interface CreateReceiptInput {
  problemId: string;
  problemTitle: string;
  code: string;
  passedTests: number;
  totalTests: number;
  runtimeMs: number;
  expertMode: boolean;
  hintsUsed: number;
  solvedAt: string;
}

export async function createReceipt(input: CreateReceiptInput): Promise<ProofReceipt> {
  const payload: ProofPayload = {
    v: 1,
    problemId: String(input.problemId),
    problemTitle: String(input.problemTitle).slice(0, 120),
    codeHash: await computeCodeHash(input.code ?? ""),
    passedTests: Math.max(0, Math.round(input.passedTests || 0)),
    totalTests: Math.max(0, Math.round(input.totalTests || 0)),
    runtimeMs: Math.max(0, Math.round((input.runtimeMs || 0) * 10) / 10),
    expertMode: Boolean(input.expertMode),
    hintsUsed: Math.max(0, Math.round(input.hintsUsed || 0)),
    solvedAt: isoDate(input.solvedAt),
  };
  return { ...payload, sig: await computeSig(payload) };
}

export function encodeReceipt(receipt: ProofReceipt): string {
  // Fixed key order keeps the encoded string stable and compact.
  const ordered: ProofReceipt = {
    v: receipt.v,
    problemId: receipt.problemId,
    problemTitle: receipt.problemTitle,
    codeHash: receipt.codeHash,
    passedTests: receipt.passedTests,
    totalTests: receipt.totalTests,
    runtimeMs: receipt.runtimeMs,
    expertMode: receipt.expertMode,
    hintsUsed: receipt.hintsUsed,
    solvedAt: receipt.solvedAt,
    sig: receipt.sig,
  };
  return toBase64Url(JSON.stringify(ordered));
}

export function buildVerifyUrl(receipt: ProofReceipt, base: string = PROOF_BASE_URL): string {
  return base + "/verify?r=" + encodeReceipt(receipt);
}

export function buildGithubBadgeMarkdown(receipt: ProofReceipt): string {
  const label = "Solved_%23" + receipt.problemId.replace(/-/g, "--").replace(/_/g, "__");
  return "[![Glassbox Workbench Solved #" + receipt.problemId + "](https://img.shields.io/badge/Glassbox-" + label + "-10b981)](" + buildVerifyUrl(receipt) + ")";
}

export function buildReceiptText(receipt: ProofReceipt): string {
  const mode = receipt.expertMode
    ? "Expert Mode"
    : receipt.hintsUsed === 0
    ? "zero hints"
    : receipt.hintsUsed + " hint" + (receipt.hintsUsed === 1 ? "" : "s");
  return [
    "Glassbox Workbench Proof-of-Solve · Lab #" + receipt.problemId + " " + receipt.problemTitle,
    "Tests: " + receipt.passedTests + "/" + receipt.totalTests + " passed · Runtime: " + receipt.runtimeMs.toFixed(1) + " ms · " + mode,
    "Code fingerprint: sha256:" + receipt.codeHash + " · Solved: " + receipt.solvedAt + " · Digest: " + receipt.sig,
    "Verify: " + buildVerifyUrl(receipt),
  ].join("\n");
}

export type VerifyResult =
  | { status: "valid"; receipt: ProofReceipt }
  | { status: "tampered"; receipt: Partial<ProofReceipt> | null; reason: string }
  | { status: "malformed"; reason: string };

/** Accepts a raw ?r= value, or a full verify URL / pasted text containing one. */
export function extractReceiptParam(input: string): string {
  const trimmed = input.trim();
  const m = trimmed.match(/[?&]r=([A-Za-z0-9_-]+)/);
  if (m) return m[1];
  return trimmed.replace(/\s+/g, "");
}

export async function verifyReceiptParam(raw: string): Promise<VerifyResult> {
  const param = extractReceiptParam(raw);
  if (!param) return { status: "malformed", reason: "No receipt was provided." };
  if (!/^[A-Za-z0-9_-]+$/.test(param) || param.length > 4000) {
    return { status: "malformed", reason: "The receipt is not valid base64url text." };
  }
  let parsed: unknown;
  try {
    parsed = JSON.parse(fromBase64Url(param));
  } catch {
    return { status: "malformed", reason: "The receipt could not be decoded." };
  }
  if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) {
    return { status: "malformed", reason: "The receipt is not a Glassbox receipt object." };
  }
  const r = parsed as Record<string, unknown>;
  const okShape =
    r.v === 1 &&
    typeof r.problemId === "string" &&
    typeof r.problemTitle === "string" &&
    typeof r.codeHash === "string" &&
    /^[0-9a-f]{12}$/.test(r.codeHash) &&
    typeof r.passedTests === "number" &&
    typeof r.totalTests === "number" &&
    typeof r.runtimeMs === "number" &&
    typeof r.expertMode === "boolean" &&
    typeof r.hintsUsed === "number" &&
    typeof r.solvedAt === "string" &&
    /^\d{4}-\d{2}-\d{2}$/.test(r.solvedAt) &&
    typeof r.sig === "string";
  if (!okShape) {
    return { status: "tampered", receipt: r as Partial<ProofReceipt>, reason: "One or more receipt fields are missing or have the wrong type." };
  }
  const receipt = r as unknown as ProofReceipt;
  const { sig, ...payload } = receipt;
  const expected = await computeSig(payload);
  if (sig !== expected) {
    return { status: "tampered", receipt, reason: "The verification digest does not match the receipt contents." };
  }
  if (receipt.totalTests <= 0 || receipt.passedTests !== receipt.totalTests) {
    return { status: "tampered", receipt, reason: "The receipt does not record a fully passed test suite." };
  }
  return { status: "valid", receipt };
}

// ---- Local snapshots so receipts can be regenerated later (profile, revisits) ----

export function saveProofSnapshot(problemId: string, snapshot: ProofSnapshot): void {
  try {
    localStorage.setItem(SNAPSHOT_PREFIX + problemId, JSON.stringify(snapshot));
  } catch {
    // ignore storage restrictions
  }
}

export function loadProofSnapshot(problemId: string): ProofSnapshot | null {
  try {
    const raw = localStorage.getItem(SNAPSHOT_PREFIX + problemId);
    if (!raw) return null;
    const s = JSON.parse(raw) as ProofSnapshot;
    if (typeof s.code !== "string" || typeof s.totalTests !== "number") return null;
    return s;
  } catch {
    return null;
  }
}

export function loadDraftCode(problemId: string): string | null {
  try {
    return localStorage.getItem(DRAFT_PREFIX + problemId);
  } catch {
    return null;
  }
}

export async function copyText(text: string): Promise<boolean> {
  try {
    await navigator.clipboard.writeText(text);
    return true;
  } catch {
    try {
      const ta = document.createElement("textarea");
      ta.value = text;
      ta.setAttribute("readonly", "");
      ta.style.position = "fixed";
      ta.style.opacity = "0";
      document.body.appendChild(ta);
      ta.select();
      const ok = document.execCommand("copy");
      document.body.removeChild(ta);
      return ok;
    } catch {
      return false;
    }
  }
}
