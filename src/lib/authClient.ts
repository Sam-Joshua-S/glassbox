import { SUPABASE_ANON_KEY, SUPABASE_URL } from "../config/supabase";

export const AUTH_STORAGE_KEY = "glassbox_auth_session_v1";
const EMAIL_RE = /^[^@\s]+@[^@\s]+\.[^@\s]+$/;
const REFRESH_BUFFER_SECONDS = 60;

export interface AuthUser {
  id: string;
  email: string;
  created_at?: string;
  email_confirmed_at?: string | null;
}

export interface AuthSession {
  access_token: string;
  refresh_token: string;
  token_type: string;
  expires_in: number;
  /** Unix timestamp in seconds when access_token expires */
  expires_at: number;
  user: AuthUser;
}

export type AuthEvent = "INITIAL_SESSION" | "SIGNED_IN" | "SIGNED_OUT" | "TOKEN_REFRESHED";

export type AuthStateListener = (event: AuthEvent, session: AuthSession | null) => void;

export type AuthActionResult =
  | { ok: true; session: AuthSession; needsEmailConfirmation?: false }
  | { ok: true; session: null; needsEmailConfirmation: true; email: string; message: string }
  | { ok: false; error: string };

export type MagicLinkResult =
  | { ok: true; email: string; message: string }
  | { ok: false; error: string };

interface GoTrueErrorBody {
  error?: string;
  error_description?: string;
  msg?: string;
  message?: string;
  code?: number | string;
}

interface GoTrueSessionPayload {
  access_token?: string;
  refresh_token?: string;
  token_type?: string;
  expires_in?: number;
  expires_at?: number;
  user?: {
    id?: string;
    email?: string;
    created_at?: string;
    email_confirmed_at?: string | null;
    identities?: unknown[];
  };
  // /auth/v1/signup returns user fields at top level when email confirmation is required
  id?: string;
  email?: string;
  identities?: unknown[];
}

const listeners = new Set<AuthStateListener>();
let currentSession: AuthSession | null = null;
let refreshInFlight: Promise<AuthSession | null> | null = null;
let refreshTimerId: number | null = null;
let storageListenerAttached = false;

function buildAuthHeaders(accessToken?: string): Record<string, string> {
  const headers: Record<string, string> = {
    "Content-Type": "application/json",
    apikey: SUPABASE_ANON_KEY,
  };
  if (accessToken) {
    headers.Authorization = `Bearer ${accessToken}`;
  } else if (SUPABASE_ANON_KEY.startsWith("eyJ")) {
    headers.Authorization = `Bearer ${SUPABASE_ANON_KEY}`;
  }
  return headers;
}

function getRedirectUrl(): string {
  if (typeof window === "undefined") {
    return "https://glassbox-psi.vercel.app";
  }
  return `${window.location.origin}${window.location.pathname}`;
}

function normalizeEmail(raw: string): string {
  return raw.trim().toLowerCase();
}

function extractErrorMessage(body: GoTrueErrorBody | null, fallback: string): string {
  const raw = body?.error_description || body?.msg || body?.message || body?.error || "";
  if (!raw) return fallback;
  const lower = raw.toLowerCase();
  if (lower.includes("invalid login credentials")) {
    return "Incorrect email or password. Try again or use a Magic Link.";
  }
  if (lower.includes("email not confirmed")) {
    return "Please confirm your email address first — check your inbox for the verification link.";
  }
  if (lower.includes("user already registered")) {
    return "An account with this email already exists. Try signing in instead.";
  }
  if (lower.includes("rate limit") || lower.includes("too many requests")) {
    return "Too many attempts right now. Please wait a minute and try again.";
  }
  return raw;
}

function parseSessionPayload(payload: GoTrueSessionPayload): AuthSession | null {
  if (!payload.access_token || !payload.refresh_token || !payload.user?.id || !payload.user?.email) {
    return null;
  }
  const expiresIn = typeof payload.expires_in === "number" ? payload.expires_in : 3600;
  const nowSec = Math.floor(Date.now() / 1000);
  const expiresAt =
    typeof payload.expires_at === "number" && payload.expires_at > 0
      ? payload.expires_at
      : nowSec + expiresIn;

  return {
    access_token: payload.access_token,
    refresh_token: payload.refresh_token,
    token_type: payload.token_type || "bearer",
    expires_in: expiresIn,
    expires_at: expiresAt,
    user: {
      id: payload.user.id,
      email: payload.user.email,
      created_at: payload.user.created_at,
      email_confirmed_at: payload.user.email_confirmed_at ?? null,
    },
  };
}

function emit(event: AuthEvent, session: AuthSession | null): void {
  for (const listener of listeners) {
    try {
      listener(event, session);
    } catch {
      // Never let one subscriber break others
    }
  }
}

function clearRefreshTimer(): void {
  if (refreshTimerId !== null && typeof window !== "undefined") {
    window.clearTimeout(refreshTimerId);
    refreshTimerId = null;
  }
}

function scheduleAutoRefresh(session: AuthSession | null): void {
  clearRefreshTimer();
  if (!session || typeof window === "undefined") return;
  const nowSec = Math.floor(Date.now() / 1000);
  const delayMs = Math.max(5_000, (session.expires_at - nowSec - REFRESH_BUFFER_SECONDS) * 1000);
  // Cap timer to 24h to avoid 32-bit setTimeout overflow
  const boundedMs = Math.min(delayMs, 86_400_000);
  refreshTimerId = window.setTimeout(() => {
    void refreshSession();
  }, boundedMs);
}

function persistSession(session: AuthSession | null): void {
  currentSession = session;
  scheduleAutoRefresh(session);
  if (typeof window === "undefined") return;
  try {
    if (session) {
      window.localStorage.setItem(AUTH_STORAGE_KEY, JSON.stringify(session));
    } else {
      window.localStorage.removeItem(AUTH_STORAGE_KEY);
    }
  } catch {
    // Ignore storage quota or private-mode errors
  }
}

export function loadStoredSession(): AuthSession | null {
  if (typeof window === "undefined") return null;
  try {
    const raw = window.localStorage.getItem(AUTH_STORAGE_KEY);
    if (!raw) return null;
    const parsed = JSON.parse(raw) as Partial<AuthSession>;
    if (
      typeof parsed?.access_token === "string" &&
      typeof parsed?.refresh_token === "string" &&
      typeof parsed?.expires_at === "number" &&
      typeof parsed?.user?.id === "string" &&
      typeof parsed?.user?.email === "string"
    ) {
      return parsed as AuthSession;
    }
    return null;
  } catch {
    return null;
  }
}

export function getCurrentSession(): AuthSession | null {
  return currentSession;
}

export function onAuthStateChange(listener: AuthStateListener): () => void {
  listeners.add(listener);
  return () => {
    listeners.delete(listener);
  };
}

function attachCrossTabListener(): void {
  if (storageListenerAttached || typeof window === "undefined") return;
  storageListenerAttached = true;
  window.addEventListener("storage", (e) => {
    if (e.key !== AUTH_STORAGE_KEY) return;
    const next = loadStoredSession();
    const prevId = currentSession?.user.id ?? null;
    const nextId = next?.user.id ?? null;
    currentSession = next;
    scheduleAutoRefresh(next);
    if (next && prevId !== nextId) {
      emit("SIGNED_IN", next);
    } else if (!next && prevId !== null) {
      emit("SIGNED_OUT", null);
    } else if (next) {
      emit("TOKEN_REFRESHED", next);
    }
  });
}

async function fetchUserProfile(accessToken: string): Promise<AuthUser | null> {
  try {
    const res = await fetch(`${SUPABASE_URL}/auth/v1/user`, {
      method: "GET",
      headers: buildAuthHeaders(accessToken),
    });
    if (!res.ok) return null;
    const data = (await res.json()) as {
      id?: string;
      email?: string;
      created_at?: string;
      email_confirmed_at?: string | null;
    };
    if (!data?.id || !data?.email) return null;
    return {
      id: data.id,
      email: data.email,
      created_at: data.created_at,
      email_confirmed_at: data.email_confirmed_at ?? null,
    };
  } catch {
    return null;
  }
}

/**
 * Inspects URL hash for Supabase implicit-flow callback tokens
 * (e.g. #access_token=...&refresh_token=...&type=magiclink or type=signup)
 * and immediately scrubs the hash from browser history.
 */
export async function consumeAuthCallbackFromUrl(): Promise<{
  session: AuthSession | null;
  callbackError: string | null;
}> {
  if (typeof window === "undefined") {
    return { session: null, callbackError: null };
  }
  const hash = window.location.hash;
  if (!hash || hash.length < 2) {
    return { session: null, callbackError: null };
  }

  const params = new URLSearchParams(hash.slice(1));
  const accessToken = params.get("access_token");
  const refreshToken = params.get("refresh_token");
  const errDesc = params.get("error_description") || params.get("error");

  if (!accessToken && !errDesc) {
    return { session: null, callbackError: null };
  }

  // Scrub sensitive tokens or auth error params from the URL bar immediately
  const cleanUrl = `${window.location.pathname}${window.location.search}`;
  window.history.replaceState(null, "", cleanUrl);

  if (errDesc) {
    return {
      session: null,
      callbackError: errDesc.replace(/\+/g, " "),
    };
  }

  if (!accessToken || !refreshToken) {
    return {
      session: null,
      callbackError: "Incomplete sign-in link. Please request a fresh Magic Link.",
    };
  }

  const user = await fetchUserProfile(accessToken);
  if (!user) {
    return {
      session: null,
      callbackError: "That sign-in link has expired. Please request a new one.",
    };
  }

  const expiresIn = Number(params.get("expires_in")) || 3600;
  const expiresAtParam = Number(params.get("expires_at"));
  const nowSec = Math.floor(Date.now() / 1000);
  const session: AuthSession = {
    access_token: accessToken,
    refresh_token: refreshToken,
    token_type: params.get("token_type") || "bearer",
    expires_in: expiresIn,
    expires_at: expiresAtParam > 0 ? expiresAtParam : nowSec + expiresIn,
    user,
  };

  persistSession(session);
  emit("SIGNED_IN", session);
  return { session, callbackError: null };
}

export async function refreshSession(): Promise<AuthSession | null> {
  if (refreshInFlight) return refreshInFlight;

  const base = currentSession ?? loadStoredSession();
  if (!base?.refresh_token) return null;

  refreshInFlight = (async () => {
    try {
      const res = await fetch(`${SUPABASE_URL}/auth/v1/token?grant_type=refresh_token`, {
        method: "POST",
        headers: buildAuthHeaders(),
        body: JSON.stringify({ refresh_token: base.refresh_token }),
      });

      if (!res.ok) {
        if (res.status === 400 || res.status === 401) {
          persistSession(null);
          emit("SIGNED_OUT", null);
        }
        return null;
      }

      const data = (await res.json()) as GoTrueSessionPayload;
      const next = parseSessionPayload(data);
      if (!next) return null;

      persistSession(next);
      emit("TOKEN_REFRESHED", next);
      return next;
    } catch {
      return currentSession;
    } finally {
      refreshInFlight = null;
    }
  })();

  return refreshInFlight;
}

/**
 * Returns an active session, automatically refreshing the access token if it
 * expires within 60 seconds.
 */
export async function getValidSession(): Promise<AuthSession | null> {
  const session = currentSession ?? loadStoredSession();
  if (!session) return null;
  currentSession = session;

  const nowSec = Math.floor(Date.now() / 1000);
  if (session.expires_at - nowSec <= REFRESH_BUFFER_SECONDS) {
    return refreshSession();
  }
  return session;
}

/**
 * Call once on app mount. Restores any stored session (refreshing if near expiry)
 * or consumes a Magic Link / email-confirmation callback from the URL hash.
 */
export async function initAuth(): Promise<{
  session: AuthSession | null;
  callbackError: string | null;
}> {
  attachCrossTabListener();

  const callback = await consumeAuthCallbackFromUrl();
  if (callback.session || callback.callbackError) {
    return callback;
  }

  const stored = loadStoredSession();
  if (!stored) {
    currentSession = null;
    emit("INITIAL_SESSION", null);
    return { session: null, callbackError: null };
  }

  currentSession = stored;
  const nowSec = Math.floor(Date.now() / 1000);
  if (stored.expires_at - nowSec <= REFRESH_BUFFER_SECONDS) {
    const refreshed = await refreshSession();
    emit("INITIAL_SESSION", refreshed);
    return { session: refreshed, callbackError: null };
  }

  scheduleAutoRefresh(stored);
  emit("INITIAL_SESSION", stored);
  return { session: stored, callbackError: null };
}

export async function signUpWithPassword(
  rawEmail: string,
  password: string
): Promise<AuthActionResult> {
  const email = normalizeEmail(rawEmail);
  if (!EMAIL_RE.test(email) || email.length > 254) {
    return { ok: false, error: "Please enter a valid email address." };
  }
  if (password.length < 6) {
    return { ok: false, error: "Password must be at least 6 characters." };
  }

  try {
    const redirectTo = encodeURIComponent(getRedirectUrl());
    const res = await fetch(`${SUPABASE_URL}/auth/v1/signup?redirect_to=${redirectTo}`, {
      method: "POST",
      headers: buildAuthHeaders(),
      body: JSON.stringify({ email, password }),
    });

    const data = (await res.json().catch(() => null)) as
      | (GoTrueSessionPayload & GoTrueErrorBody)
      | null;

    if (!res.ok) {
      return {
        ok: false,
        error: extractErrorMessage(data, "Could not create your account right now. Please try again."),
      };
    }

    // Auto-confirm ON: Supabase returns a live session immediately
    const session = data ? parseSessionPayload(data) : null;
    if (session) {
      persistSession(session);
      emit("SIGNED_IN", session);
      return { ok: true, session };
    }

    // Auto-confirm OFF: Supabase sent a verification email
    const identities = data?.identities ?? data?.user?.identities;
    if (Array.isArray(identities) && identities.length === 0) {
      return {
        ok: false,
        error: "An account with this email already exists. Try signing in or using a Magic Link.",
      };
    }

    return {
      ok: true,
      session: null,
      needsEmailConfirmation: true,
      email,
      message: `Check your inbox — we sent a confirmation link to ${email}. Clicking it signs you in and merges your guest progress automatically.`,
    };
  } catch {
    return { ok: false, error: "Network error — please check your connection and try again." };
  }
}

export async function signInWithPassword(
  rawEmail: string,
  password: string
): Promise<AuthActionResult> {
  const email = normalizeEmail(rawEmail);
  if (!EMAIL_RE.test(email) || email.length > 254) {
    return { ok: false, error: "Please enter a valid email address." };
  }
  if (!password) {
    return { ok: false, error: "Please enter your password." };
  }

  try {
    const res = await fetch(`${SUPABASE_URL}/auth/v1/token?grant_type=password`, {
      method: "POST",
      headers: buildAuthHeaders(),
      body: JSON.stringify({ email, password }),
    });

    const data = (await res.json().catch(() => null)) as
      | (GoTrueSessionPayload & GoTrueErrorBody)
      | null;

    if (!res.ok) {
      return {
        ok: false,
        error: extractErrorMessage(data, "Could not sign in right now. Please try again."),
      };
    }

    const session = data ? parseSessionPayload(data) : null;
    if (!session) {
      return { ok: false, error: "Unexpected sign-in response from auth server." };
    }

    persistSession(session);
    emit("SIGNED_IN", session);
    return { ok: true, session };
  } catch {
    return { ok: false, error: "Network error — please check your connection and try again." };
  }
}

export async function sendMagicLink(rawEmail: string): Promise<MagicLinkResult> {
  const email = normalizeEmail(rawEmail);
  if (!EMAIL_RE.test(email) || email.length > 254) {
    return { ok: false, error: "Please enter a valid email address." };
  }

  try {
    const redirectTo = encodeURIComponent(getRedirectUrl());
    const res = await fetch(`${SUPABASE_URL}/auth/v1/otp?redirect_to=${redirectTo}`, {
      method: "POST",
      headers: buildAuthHeaders(),
      body: JSON.stringify({ email, create_user: true }),
    });

    if (!res.ok) {
      const data = (await res.json().catch(() => null)) as GoTrueErrorBody | null;
      return {
        ok: false,
        error: extractErrorMessage(data, "Could not send a magic link right now. Please try again."),
      };
    }

    return {
      ok: true,
      email,
      message: `Magic link sent to ${email}. Open it on this device to sign in and sync your progress.`,
    };
  } catch {
    return { ok: false, error: "Network error — please check your connection and try again." };
  }
}

export async function signOut(): Promise<void> {
  const token = currentSession?.access_token ?? loadStoredSession()?.access_token;
  persistSession(null);
  emit("SIGNED_OUT", null);

  if (!token) return;
  try {
    await fetch(`${SUPABASE_URL}/auth/v1/logout`, {
      method: "POST",
      headers: buildAuthHeaders(token),
    });
  } catch {
    // Local session is already cleared; ignore network logout failures
  }
}
