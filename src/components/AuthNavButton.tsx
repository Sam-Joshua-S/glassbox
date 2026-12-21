import React, { useEffect, useRef, useState } from "react";
import {
  AlertCircle,
  Check,
  ChevronDown,
  Cloud,
  Loader2,
  LogIn,
  LogOut,
  RefreshCw,
  User,
} from "lucide-react";
import type { AuthSession } from "../lib/authClient";
import type { AuthModalMode } from "./AuthModal";

export type CloudSyncStatus = "idle" | "syncing" | "synced" | "error";

function formatShortEmail(email: string): string {
  const [local, domain] = email.split("@");
  if (!domain) return email.slice(0, 18);
  const compactLocal = local.length > 12 ? `${local.slice(0, 11)}…` : local;
  return `${compactLocal}@${domain.length > 12 ? `${domain.slice(0, 10)}…` : domain}`;
}

function formatSyncTime(iso: string | null | undefined): string {
  if (!iso) return "Not synced yet";
  try {
    return new Date(iso).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
  } catch {
    return "Just now";
  }
}

export function AuthNavButton({
  session,
  syncStatus,
  lastSyncedAt,
  onOpenAuth,
  onSyncNow,
  onSignOut,
  onOpenProfile,
  variant = "desktop",
}: {
  session: AuthSession | null;
  syncStatus: CloudSyncStatus;
  lastSyncedAt?: string | null;
  onOpenAuth: (mode?: AuthModalMode) => void;
  onSyncNow?: () => void;
  onSignOut: () => void;
  onOpenProfile?: () => void;
  variant?: "desktop" | "mobile";
}) {
  const [menuOpen, setMenuOpen] = useState(false);
  const containerRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    if (!menuOpen) return;
    const handleOutside = (e: MouseEvent) => {
      if (containerRef.current && !containerRef.current.contains(e.target as Node)) {
        setMenuOpen(false);
      }
    };
    const handleEscape = (e: KeyboardEvent) => {
      if (e.key === "Escape") setMenuOpen(false);
    };
    document.addEventListener("mousedown", handleOutside);
    window.addEventListener("keydown", handleEscape);
    return () => {
      document.removeEventListener("mousedown", handleOutside);
      window.removeEventListener("keydown", handleEscape);
    };
  }, [menuOpen]);

  // Guest state
  if (!session) {
    if (variant === "mobile") {
      return (
        <button
          type="button"
          onClick={() => onOpenAuth("signin")}
          className="w-full inline-flex items-center justify-center gap-2 rounded-lg border border-slate-700 bg-surface-0 hover:border-emerald-500/50 text-slate-200 px-3 py-2 text-xs font-medium transition"
        >
          <LogIn className="h-3.5 w-3.5 text-emerald-400" />
          Sign In / Sync Progress
        </button>
      );
    }

    return (
      <button
        type="button"
        onClick={() => onOpenAuth("signin")}
        className="inline-flex items-center gap-1.5 rounded-lg border border-slate-800 bg-surface-1 hover:border-emerald-500/50 hover:text-emerald-300 text-slate-200 px-3 py-1.5 text-xs font-medium transition"
      >
        <LogIn className="h-3.5 w-3.5 text-emerald-400" />
        Sign In
      </button>
    );
  }

  // Signed-in mobile drawer layout
  if (variant === "mobile") {
    return (
      <div className="rounded-lg border border-slate-800 bg-surface-0 p-3 space-y-2.5">
        <div className="flex items-center justify-between gap-2">
          <div className="min-w-0">
            <div className="text-xs font-mono text-slate-200 truncate">{session.user.email}</div>
            <div className="text-[11px] text-slate-500 flex items-center gap-1 mt-0.5">
              {syncStatus === "syncing" ? (
                <>
                  <Loader2 className="h-3 w-3 animate-spin text-emerald-400" />
                  Syncing…
                </>
              ) : syncStatus === "error" ? (
                <>
                  <AlertCircle className="h-3 w-3 text-amber-400" />
                  Sync paused
                </>
              ) : (
                <>
                  <Check className="h-3 w-3 text-emerald-400" />
                  Synced · {formatSyncTime(lastSyncedAt)}
                </>
              )}
            </div>
          </div>
          {onSyncNow && (
            <button
              type="button"
              onClick={onSyncNow}
              disabled={syncStatus === "syncing"}
              className="rounded-md border border-slate-800 p-1.5 text-slate-400 hover:text-slate-100 hover:bg-surface-2 disabled:opacity-50"
              title="Sync progress now"
              aria-label="Sync progress now"
            >
              <RefreshCw className={`h-3.5 w-3.5 ${syncStatus === "syncing" ? "animate-spin" : ""}`} />
            </button>
          )}
        </div>
        <button
          type="button"
          onClick={onSignOut}
          className="w-full inline-flex items-center justify-center gap-1.5 rounded-md border border-slate-800 hover:border-rose-500/40 hover:text-rose-300 text-slate-300 py-1.5 text-xs transition"
        >
          <LogOut className="h-3.5 w-3.5" />
          Sign Out
        </button>
      </div>
    );
  }

  // Signed-in desktop pill + dropdown
  return (
    <div ref={containerRef} className="relative">
      <button
        type="button"
        onClick={() => setMenuOpen((v) => !v)}
        aria-expanded={menuOpen}
        aria-haspopup="menu"
        className="inline-flex items-center gap-2 rounded-lg border border-slate-800 bg-surface-1 hover:border-slate-700 px-2.5 py-1.5 text-xs transition"
      >
        <span className="h-5 w-5 rounded-full bg-emerald-500/15 border border-emerald-500/40 text-emerald-300 flex items-center justify-center font-mono text-[10px] font-semibold uppercase">
          {session.user.email.slice(0, 1)}
        </span>
        <span className="font-mono text-slate-200 max-w-[130px] truncate">
          {formatShortEmail(session.user.email)}
        </span>
        {syncStatus === "syncing" ? (
          <span className="inline-flex items-center gap-1 rounded-full bg-sky-500/15 border border-sky-500/30 px-1.5 py-0.5 text-[10px] font-mono text-sky-300">
            <Loader2 className="h-2.5 w-2.5 animate-spin" />
            Sync
          </span>
        ) : syncStatus === "error" ? (
          <span className="inline-flex items-center gap-1 rounded-full bg-amber-500/15 border border-amber-500/30 px-1.5 py-0.5 text-[10px] font-mono text-amber-300">
            <AlertCircle className="h-2.5 w-2.5" />
            Retry
          </span>
        ) : (
          <span className="inline-flex items-center gap-1 rounded-full bg-emerald-500/15 border border-emerald-500/30 px-1.5 py-0.5 text-[10px] font-mono text-emerald-300">
            <Cloud className="h-2.5 w-2.5" />
            Synced
          </span>
        )}
        <ChevronDown className="h-3 w-3 text-slate-500" />
      </button>

      {menuOpen && (
        <div
          role="menu"
          className="absolute right-0 mt-2 w-60 rounded-xl border border-slate-800 bg-surface-1 shadow-2xl overflow-hidden z-50"
        >
          <div className="px-3.5 py-3 border-b border-slate-800 space-y-1">
            <div className="text-xs font-mono text-slate-100 truncate">{session.user.email}</div>
            <div className="text-[11px] text-slate-400 flex items-center gap-1.5">
              <span
                className={`h-1.5 w-1.5 rounded-full ${
                  syncStatus === "error"
                    ? "bg-amber-400"
                    : syncStatus === "syncing"
                    ? "bg-sky-400 animate-pulse"
                    : "bg-emerald-400"
                }`}
              />
              {syncStatus === "syncing"
                ? "Syncing cloud progress…"
                : syncStatus === "error"
                ? "Cloud sync failed — local safe"
                : `Cloud synced · ${formatSyncTime(lastSyncedAt)}`}
            </div>
          </div>

          <div className="p-1.5 space-y-0.5">
            {onSyncNow && (
              <button
                type="button"
                role="menuitem"
                onClick={() => {
                  setMenuOpen(false);
                  onSyncNow();
                }}
                className="w-full flex items-center gap-2 rounded-lg px-2.5 py-2 text-xs text-slate-300 hover:bg-surface-2 hover:text-slate-100 transition"
              >
                <RefreshCw className="h-3.5 w-3.5 text-emerald-400" />
                Sync progress now
              </button>
            )}

            {onOpenProfile && (
              <button
                type="button"
                role="menuitem"
                onClick={() => {
                  setMenuOpen(false);
                  onOpenProfile();
                }}
                className="w-full flex items-center gap-2 rounded-lg px-2.5 py-2 text-xs text-slate-300 hover:bg-surface-2 hover:text-slate-100 transition"
              >
                <User className="h-3.5 w-3.5 text-slate-400" />
                Researcher Profile
              </button>
            )}

            <button
              type="button"
              role="menuitem"
              onClick={() => {
                setMenuOpen(false);
                onSignOut();
              }}
              className="w-full flex items-center gap-2 rounded-lg px-2.5 py-2 text-xs text-slate-300 hover:bg-rose-500/10 hover:text-rose-300 transition"
            >
              <LogOut className="h-3.5 w-3.5" />
              Sign Out
            </button>
          </div>
        </div>
      )}
    </div>
  );
}
