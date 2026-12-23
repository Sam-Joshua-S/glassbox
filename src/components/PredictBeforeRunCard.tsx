import React, { useState } from "react";
import { CheckCircle2, Target, X, XCircle } from "lucide-react";
import type { PredictionQuestion } from "../data/predictions";
import type { PredictionConfidence, PredictionRecord } from "../lib/progress";

export type { PredictionConfidence };

const CONFIDENCE_LEVELS: { id: PredictionConfidence; label: string }[] = [
  { id: "low", label: "Low" },
  { id: "medium", label: "Medium" },
  { id: "high", label: "High" },
];

export function PredictBeforeRunCard({
  question,
  saved,
  observed,
  onAnswer,
  onSkip,
  onDismiss,
}: {
  question: PredictionQuestion;
  saved?: PredictionRecord;
  /** null until the learner has run code at least once */
  observed: { passed: boolean; summary: string } | null;
  onAnswer: (chosenIndex: number, confidence: PredictionConfidence) => void;
  onSkip: () => void;
  onDismiss: () => void;
}) {
  const [choice, setChoice] = useState<number | null>(saved ? saved.chosenIndex : null);
  const [confidence, setConfidence] = useState<PredictionConfidence>(saved?.confidence ?? "medium");
  const answered = Boolean(saved);

  return (
    <div className="border-b border-slate-800 bg-violet-500/[0.04] px-4 py-3 space-y-2.5 text-xs">
      <div className="flex items-center justify-between gap-2">
        <span className="inline-flex items-center gap-1.5 font-mono text-[11px] font-semibold text-violet-300">
          <Target className="h-3.5 w-3.5" />
          Predict Before Running
          <span className="font-normal text-slate-500">· optional</span>
        </span>
        <button
          type="button"
          onClick={answered ? onDismiss : onSkip}
          className="inline-flex items-center gap-1 rounded px-1.5 py-0.5 text-[11px] font-mono text-slate-400 hover:text-slate-200 transition"
          aria-label={answered ? "Dismiss prediction feedback" : "Skip prediction"}
        >
          {answered ? <X className="h-3 w-3" /> : "Skip"}
        </button>
      </div>

      <p className="text-slate-200 leading-relaxed">{question.question}</p>

      <div className="grid grid-cols-1 sm:grid-cols-2 gap-1.5">
        {question.choices.map((c, i) => {
          const selected = choice === i;
          const isCorrect = i === question.correctIndex;
          let cls = "border-slate-800 bg-surface-0 text-slate-300 hover:border-violet-500/40";
          if (answered && isCorrect) cls = "border-emerald-500/50 bg-emerald-500/10 text-emerald-200";
          else if (answered && selected && !isCorrect) cls = "border-rose-500/50 bg-rose-500/10 text-rose-200";
          else if (selected) cls = "border-violet-500/60 bg-violet-500/10 text-violet-100";
          return (
            <button
              key={i}
              type="button"
              disabled={answered}
              onClick={() => setChoice(i)}
              className={`rounded-lg border px-2.5 py-1.5 text-left transition disabled:cursor-default ${cls}`}
            >
              <span className="font-mono text-[10px] text-slate-500 mr-1.5">{String.fromCharCode(65 + i)}.</span>
              {c}
            </button>
          );
        })}
      </div>

      {!answered ? (
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="inline-flex items-center gap-1.5">
            <span className="font-mono text-[11px] text-slate-400">Confidence:</span>
            <div className="inline-flex rounded-md border border-slate-800 bg-surface-0 p-0.5">
              {CONFIDENCE_LEVELS.map((lvl) => (
                <button
                  key={lvl.id}
                  type="button"
                  onClick={() => setConfidence(lvl.id)}
                  className={`px-2 py-0.5 rounded text-[11px] font-mono transition ${
                    confidence === lvl.id ? "bg-violet-500/25 text-violet-200" : "text-slate-400 hover:text-slate-200"
                  }`}
                >
                  {lvl.label}
                </button>
              ))}
            </div>
          </div>
          <button
            type="button"
            disabled={choice === null}
            onClick={() => choice !== null && onAnswer(choice, confidence)}
            className="rounded-md bg-violet-500 hover:bg-violet-400 disabled:opacity-40 text-slate-950 font-semibold px-3 py-1 text-[11px] transition"
          >
            Lock Prediction
          </button>
        </div>
      ) : (
        <div className="space-y-1.5">
          <div
            className={`inline-flex items-center gap-1.5 font-medium ${
              saved?.correct ? "text-emerald-300" : "text-rose-300"
            }`}
          >
            {saved?.correct ? <CheckCircle2 className="h-3.5 w-3.5" /> : <XCircle className="h-3.5 w-3.5" />}
            Predicted {saved?.correct ? "correctly" : "incorrectly"} · {saved?.confidence} confidence
          </div>
          <p className="text-slate-300 leading-relaxed">{question.explanation}</p>
          <p className="font-mono text-[11px] text-slate-400">
            {observed
              ? `Observed: your code ${observed.passed ? "passed" : "did not pass yet"} — ${observed.summary}`
              : "Observed: run your code to compare your prediction with the model's actual behavior."}
          </p>
        </div>
      )}
    </div>
  );
}
