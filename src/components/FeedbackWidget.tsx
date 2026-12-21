import React, { useState } from "react";
import { CheckCircle2, MessageSquarePlus, Send, X } from "lucide-react";
import { submitFeedback, type FeedbackCategory } from "../lib/supabase";
import { getSessionId, trackEvent } from "../lib/telemetry";

const CATEGORIES: { id: FeedbackCategory; label: string }[] = [
  { id: "bug", label: "Bug" },
  { id: "confusing", label: "Confusing" },
  { id: "feature", label: "Idea" },
  { id: "praise", label: "Love it" },
];

export function FeedbackWidget({
  currentPath,
  problemId,
}: {
  currentPath: string;
  problemId?: string | null;
}) {
  const [open, setOpen] = useState(false);
  const [category, setCategory] = useState<FeedbackCategory>("feature");
  const [message, setMessage] = useState("");
  const [email, setEmail] = useState("");
  const [status, setStatus] = useState<"idle" | "submitting" | "sent" | "error">("idle");
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (status === "submitting") return;
    setStatus("submitting");
    setErrorMsg(null);

    const res = await submitFeedback({
      category,
      message,
      pagePath: currentPath,
      problemId: problemId ?? null,
      email: email.trim() || null,
      sessionId: getSessionId(),
    });

    if (res.ok) {
      trackEvent("feedback_submit", {
        pagePath: currentPath,
        problemId: problemId ?? null,
        metadata: { category, surface: "floating_widget" },
      });
      setStatus("sent");
      setMessage("");
    } else {
      setStatus("error");
      setErrorMsg(res.error);
    }
  };

  return (
    <div className="fixed bottom-3 right-3 sm:bottom-4 sm:right-4 z-40 flex flex-col items-end gap-2">
      {open && (
        <div
          role="dialog"
          aria-label="Send feedback"
          className="w-[calc(100vw-2rem)] max-w-sm rounded-2xl border border-slate-700/80 bg-surface-1 shadow-2xl overflow-hidden"
        >
          <div className="flex items-center justify-between border-b border-slate-800 px-4 py-3">
            <div className="flex items-center gap-2">
              <MessageSquarePlus className="h-4 w-4 text-emerald-400" />
              <span className="text-xs font-semibold text-slate-100">Share Feedback</span>
            </div>
            <button
              type="button"
              onClick={() => setOpen(false)}
              aria-label="Close feedback drawer"
              className="rounded p-1 text-slate-400 hover:text-slate-200 hover:bg-surface-2 transition"
            >
              <X className="h-4 w-4" />
            </button>
          </div>

          <div className="p-4">
            {status === "sent" ? (
              <div className="py-4 text-center space-y-3">
                <div className="mx-auto h-10 w-10 rounded-full border border-emerald-500/40 bg-emerald-500/15 flex items-center justify-center text-emerald-400">
                  <CheckCircle2 className="h-5 w-5" />
                </div>
                <div className="space-y-1">
                  <p className="text-sm font-semibold text-slate-100">Thanks for the feedback!</p>
                  <p className="text-xs text-slate-400">
                    We read every note to improve Glassbox challenges and visualizers.
                  </p>
                </div>
                <div className="flex items-center justify-center gap-2 pt-1">
                  <button
                    type="button"
                    onClick={() => setStatus("idle")}
                    className="rounded-lg border border-slate-700 bg-surface-2 hover:bg-surface-3 px-3 py-1.5 text-xs font-medium text-slate-200 transition"
                  >
                    Send another
                  </button>
                  <button
                    type="button"
                    onClick={() => {
                      setOpen(false);
                      setStatus("idle");
                    }}
                    className="rounded-lg bg-emerald-500 hover:bg-emerald-400 px-3 py-1.5 text-xs font-semibold text-slate-950 transition"
                  >
                    Done
                  </button>
                </div>
              </div>
            ) : (
              <form onSubmit={handleSubmit} className="space-y-3">
                <div className="flex flex-wrap gap-1.5">
                  {CATEGORIES.map((c) => (
                    <button
                      key={c.id}
                      type="button"
                      onClick={() => setCategory(c.id)}
                      className={`rounded-full border px-2.5 py-1 text-xs font-medium transition ${
                        category === c.id
                          ? "border-emerald-500/60 bg-emerald-500/15 text-emerald-300"
                          : "border-slate-700 bg-surface-0 text-slate-400 hover:text-slate-200"
                      }`}
                    >
                      {c.label}
                    </button>
                  ))}
                </div>

                <div>
                  <label htmlFor="glassbox-feedback-msg" className="sr-only">
                    Feedback message
                  </label>
                  <textarea
                    id="glassbox-feedback-msg"
                    required
                    rows={3}
                    maxLength={2000}
                    value={message}
                    onChange={(e) => setMessage(e.target.value)}
                    placeholder="What felt awesome, confusing, or broken?"
                    className="w-full rounded-lg border border-slate-700 bg-surface-0 px-3 py-2 text-xs sm:text-sm text-slate-100 placeholder:text-slate-500 focus:border-emerald-500 focus:outline-none resize-none"
                  />
                </div>

                <div>
                  <label htmlFor="glassbox-feedback-email" className="sr-only">
                    Optional email
                  </label>
                  <input
                    id="glassbox-feedback-email"
                    type="email"
                    value={email}
                    onChange={(e) => setEmail(e.target.value)}
                    placeholder="Email (optional, if you'd like a reply)"
                    className="w-full rounded-lg border border-slate-700 bg-surface-0 px-3 py-2 text-xs text-slate-100 placeholder:text-slate-500 focus:border-emerald-500 focus:outline-none"
                  />
                </div>

                {errorMsg && (
                  <p role="alert" className="text-xs text-rose-400">
                    {errorMsg}
                  </p>
                )}

                <button
                  type="submit"
                  disabled={status === "submitting"}
                  className="w-full inline-flex items-center justify-center gap-1.5 rounded-lg bg-emerald-500 hover:bg-emerald-400 disabled:opacity-60 text-slate-950 font-semibold px-3.5 py-2 text-xs sm:text-sm transition"
                >
                  <Send className="h-3.5 w-3.5" />
                  {status === "submitting" ? "Sending…" : "Send Feedback"}
                </button>
              </form>
            )}
          </div>
        </div>
      )}

      <button
        type="button"
        onClick={() => setOpen((v) => !v)}
        aria-expanded={open}
        aria-label="Open feedback form"
        className="inline-flex items-center gap-2 rounded-full border border-slate-700 bg-surface-1/95 hover:border-emerald-500/50 hover:bg-surface-2 text-slate-200 shadow-lg backdrop-blur px-3.5 py-2 text-xs font-medium transition"
      >
        <MessageSquarePlus className="h-4 w-4 text-emerald-400" />
        <span className="hidden sm:inline">Feedback</span>
      </button>
    </div>
  );
}
