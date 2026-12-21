import { SUPABASE_ANON_KEY, SUPABASE_URL } from "../config/supabase";

export type FeedbackCategory = "bug" | "confusing" | "feature" | "praise" | "general";

const EMAIL_RE = /^[^@\s]+@[^@\s]+\.[^@\s]+$/;

function buildHeaders(): Record<string, string> {
  const headers: Record<string, string> = {
    "Content-Type": "application/json",
    apikey: SUPABASE_ANON_KEY,
    Prefer: "return=minimal",
  };
  // Legacy JWT anon keys also accept Authorization Bearer; sb_publishable_* keys use apikey.
  if (SUPABASE_ANON_KEY.startsWith("eyJ")) {
    headers.Authorization = `Bearer ${SUPABASE_ANON_KEY}`;
  }
  return headers;
}

async function postRow(
  table: "signups" | "feedback" | "events",
  payload: Record<string, unknown>,
  keepalive = false
): Promise<Response> {
  return fetch(`${SUPABASE_URL}/rest/v1/${table}`, {
    method: "POST",
    headers: buildHeaders(),
    body: JSON.stringify(payload),
    keepalive,
  });
}

export async function submitSignup(input: {
  email: string;
  planInterest?: string;
  source?: string;
  contextProblem?: string | null;
  solvedCount?: number;
}): Promise<{ ok: true; duplicate?: boolean } | { ok: false; error: string }> {
  const email = input.email.trim().toLowerCase();
  if (!EMAIL_RE.test(email) || email.length > 254) {
    return { ok: false, error: "Please enter a valid email address." };
  }

  try {
    const res = await postRow("signups", {
      email,
      plan_interest: (input.planInterest || "early_access").slice(0, 64),
      source: (input.source || "modal").slice(0, 64),
      context_problem: input.contextProblem ? input.contextProblem.slice(0, 64) : null,
      solved_count: Math.max(0, Math.floor(input.solvedCount ?? 0)),
    });

    if (res.ok) {
      return { ok: true };
    }

    // 409 Conflict / Postgres 23505 unique_violation on lower(email)
    if (res.status === 409) {
      return { ok: true, duplicate: true };
    }

    const bodyText = await res.text().catch(() => "");
    if (bodyText.includes("23505") || bodyText.toLowerCase().includes("duplicate")) {
      return { ok: true, duplicate: true };
    }

    return { ok: false, error: "Could not save your signup right now. Please try again." };
  } catch {
    return { ok: false, error: "Network error — please check your connection and try again." };
  }
}

export async function submitFeedback(input: {
  category: FeedbackCategory;
  rating?: number | null;
  message: string;
  pagePath: string;
  problemId?: string | null;
  email?: string | null;
  sessionId?: string | null;
}): Promise<{ ok: true } | { ok: false; error: string }> {
  const message = input.message.trim();
  if (!message || message.length > 2000) {
    return { ok: false, error: "Please enter a short message (1–2000 characters)." };
  }

  const cleanEmail = input.email?.trim().toLowerCase() || null;
  if (cleanEmail && (!EMAIL_RE.test(cleanEmail) || cleanEmail.length > 254)) {
    return { ok: false, error: "Optional email looks invalid — leave it blank or fix it." };
  }

  try {
    const res = await postRow("feedback", {
      category: input.category,
      rating: input.rating ?? null,
      message,
      page_path: (input.pagePath || "/").slice(0, 256),
      problem_id: input.problemId ? input.problemId.slice(0, 64) : null,
      email: cleanEmail,
      session_id: input.sessionId ? input.sessionId.slice(0, 128) : null,
    });

    if (res.ok) {
      return { ok: true };
    }
    return { ok: false, error: "Could not send feedback right now. Please try again." };
  } catch {
    return { ok: false, error: "Network error — please try again." };
  }
}

export function insertEvent(input: {
  sessionId: string;
  eventName: string;
  pagePath: string;
  problemId?: string | null;
  metadata?: Record<string, unknown>;
}): void {
  try {
    void postRow(
      "events",
      {
        session_id: input.sessionId.slice(0, 128),
        event_name: input.eventName.slice(0, 64),
        page_path: (input.pagePath || "/").slice(0, 256),
        problem_id: input.problemId ? input.problemId.slice(0, 64) : null,
        metadata: input.metadata ?? {},
      },
      true
    ).catch(() => {
      // Non-blocking telemetry: fail silently if offline or blocked.
    });
  } catch {
    // Ignore
  }
}
