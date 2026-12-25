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
  | "prediction_answered"
  | "pyodide_ready"
  | "auth_start"
  | "reference_demo_run";

const SESSION_KEY = "glassbox_session_v1";
const ATTRIBUTION_KEY = "glassbox_attribution_v1";
const PYODIDE_READY_KEY = "glassbox_pyodide_ready_v1";

function generateId(): string {
  if (typeof crypto !== "undefined" && typeof crypto.randomUUID === "function") {
    return crypto.randomUUID();
  }
  return "gb_" + Date.now().toString(36) + "_" + Math.random().toString(36).slice(2, 10);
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

// ---------------------------------------------------------------------------
// Attribution + bot detection (stored inside events.metadata jsonb)
// ---------------------------------------------------------------------------

interface Attribution {
  referrer: string;
  utm_source: string | null;
  utm_medium: string | null;
  utm_campaign: string | null;
  landing_path: string;
}

const BOT_UA_RE =
  /bot\b|bot\/|crawl|spider|slurp|headless|phantomjs|puppeteer|playwright|selenium|webdriver|lighthouse|pagespeed|chrome-lighthouse|facebookexternalhit|bingpreview|embedly|preview|prerender|python-requests|python-urllib|curl\/|wget\/|go-http-client|axios\/|node-fetch|scrapy|ahrefs|semrush|petalbot|bytespider|gptbot|claudebot|ccbot|google-inspectiontool|vercel-screenshot/i;

function clip(value: string | null, max = 128): string | null {
  if (value === null) return null;
  const trimmed = value.trim();
  return trimmed ? trimmed.slice(0, max) : null;
}

function readReferrer(): string {
  try {
    const ref = document.referrer;
    if (!ref) return "direct";
    const url = new URL(ref);
    if (url.hostname === window.location.hostname) return "internal";
    return (url.hostname + (url.pathname === "/" ? "" : url.pathname)).slice(0, 200);
  } catch {
    return "direct";
  }
}

function captureAttribution(): Attribution {
  const params = new URLSearchParams(window.location.search);
  let utmSource = clip(params.get("utm_source"));
  const utmMedium = clip(params.get("utm_medium"));
  const utmCampaign = clip(params.get("utm_campaign"));
  // Common click-id fallbacks when no explicit utm_source is present.
  if (!utmSource) {
    if (params.has("gclid")) utmSource = "google_ads";
    else if (params.has("twclid")) utmSource = "x_ads";
  }
  return {
    referrer: readReferrer(),
    utm_source: utmSource,
    utm_medium: utmMedium,
    utm_campaign: utmCampaign,
    landing_path: window.location.pathname.slice(0, 200),
  };
}

let attributionCache: Attribution | null = null;

/** First-landing attribution, persisted in sessionStorage so SPA navigation keeps it. */
export function getAttribution(): Attribution {
  const fallback: Attribution = {
    referrer: "direct",
    utm_source: null,
    utm_medium: null,
    utm_campaign: null,
    landing_path: "/",
  };
  if (attributionCache) return attributionCache;
  if (typeof window === "undefined") return fallback;
  try {
    const stored = sessionStorage.getItem(ATTRIBUTION_KEY);
    if (stored) {
      const parsed = JSON.parse(stored) as Partial<Attribution>;
      attributionCache = { ...fallback, ...parsed };
      return attributionCache;
    }
  } catch {
    // storage unavailable
  }
  const fresh = captureAttribution();
  attributionCache = fresh;
  try {
    sessionStorage.setItem(ATTRIBUTION_KEY, JSON.stringify(fresh));
  } catch {
    // storage unavailable
  }
  return fresh;
}

let botCache: boolean | null = null;

export function detectBot(): boolean {
  if (botCache !== null) return botCache;
  if (typeof navigator === "undefined") return false;
  let bot = false;
  try {
    if (navigator.webdriver === true) bot = true;
    const ua = navigator.userAgent || "";
    if (!ua || BOT_UA_RE.test(ua)) bot = true;
  } catch {
    // ignore
  }
  botCache = bot;
  return bot;
}

function withContext(metadata?: Record<string, unknown>): Record<string, unknown> {
  const attr = getAttribution();
  return {
    ...(metadata ?? {}),
    referrer: attr.referrer,
    utm_source: attr.utm_source,
    utm_medium: attr.utm_medium,
    utm_campaign: attr.utm_campaign,
    is_bot: detectBot(),
  };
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
    metadata: withContext(opts?.metadata),
  });
}

let pyodideReadyTracked = false;

/** Emit pyodide_ready once per browser session when the Python sandbox finishes loading. */
export function trackPyodideReady(loadMs: number): void {
  if (typeof window === "undefined" || pyodideReadyTracked) return;
  pyodideReadyTracked = true;
  try {
    if (sessionStorage.getItem(PYODIDE_READY_KEY) === "1") return;
    sessionStorage.setItem(PYODIDE_READY_KEY, "1");
  } catch {
    // storage unavailable: fall back to the in-memory flag
  }
  trackEvent("pyodide_ready", {
    metadata: { load_ms: Math.max(0, Math.round(loadMs)) },
  });
}

// Capture landing attribution as early as the telemetry module loads.
if (typeof window !== "undefined") {
  try {
    getAttribution();
  } catch {
    // ignore
  }
}
