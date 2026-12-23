import { insertEvent } from "./supabase";

export type TelemetryEventName =
  | "page_view"
  | "problem_open"
  | "code_run"
  | "problem_accepted"
  | "hint_used"
  | "pro_gate_hit"
  | "signup_submit"
  | "feedback_submit"
  | "expert_mode_toggle"
  | "prediction_answered";

const SESSION_KEY = "glassbox_session_v1";

function generateId(): string {
  if (typeof crypto !== "undefined" && typeof crypto.randomUUID === "function") {
    return crypto.randomUUID();
  }
  return `gb_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 10)}`;
}

export function getSessionId(): string {
  try {
    const existing = sessionStorage.getItem(SESSION_KEY);
    if (existing) return existing;
    const created = generateId();
    sessionStorage.setItem(SESSION_KEY, created);
    return created;
  } catch {
    return generateId();
  }
}

export function trackEvent(
  eventName: TelemetryEventName,
  opts?: {
    pagePath?: string;
    problemId?: string | null;
    metadata?: Record<string, unknown>;
  }
): void {
  if (typeof window === "undefined") return;
  insertEvent({
    sessionId: getSessionId(),
    eventName,
    pagePath: opts?.pagePath ?? window.location.pathname,
    problemId: opts?.problemId ?? null,
    metadata: opts?.metadata,
  });
}
