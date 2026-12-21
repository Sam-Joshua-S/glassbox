import React, { useMemo, useState } from "react";
import {
  ArrowRight,
  Check,
  CheckCircle2,
  ChevronDown,
  Copy,
  ExternalLink,
  Rocket,
  Terminal,
} from "lucide-react";
import { AppLink } from "../components/AppLink";
import {
  BRIDGE_ENV_SETUP,
  BRIDGE_LIBRARIES,
  JOB_PLAYBOOKS,
  ROSETTA_STONE,
  type BridgeLibrary,
} from "./productionBridgeData";
import { GUIDE_ADDITIONS } from "./guideAdditions";

const LIBRARY_STYLES: Record<BridgeLibrary, string> = {
  TransformerLens: "text-emerald-300 border-emerald-500/40 bg-emerald-500/10",
  nnsight: "text-sky-300 border-sky-500/40 bg-sky-500/10",
  SAELens: "text-violet-300 border-violet-500/40 bg-violet-500/10",
  "circuit-tracer": "text-amber-300 border-amber-500/40 bg-amber-500/10",
};

function CodeBlock({ code, label }: { code: string; label?: string }) {
  const [copied, setCopied] = useState(false);

  const copy = async () => {
    try {
      await navigator.clipboard.writeText(code);
      setCopied(true);
      window.setTimeout(() => setCopied(false), 1600);
    } catch {
      setCopied(false);
    }
  };

  return (
    <div className="relative rounded-xl border border-slate-800 bg-surface-0">
      <div className="flex items-center justify-between gap-2 px-3.5 pt-2.5">
        <span className="inline-flex items-center gap-1.5 text-[11px] font-mono text-slate-500">
          <Terminal className="h-3 w-3" />
          {label ?? "python"}
        </span>
        <button
          type="button"
          onClick={copy}
          aria-label="Copy code"
          className="inline-flex items-center gap-1 rounded-lg border border-slate-700 bg-surface-2 px-2 py-1 text-[11px] font-mono text-slate-300 hover:border-emerald-500/40 hover:text-emerald-300 transition"
        >
          {copied ? <Check className="h-3 w-3 text-emerald-400" /> : <Copy className="h-3 w-3" />}
          {copied ? "Copied" : "Copy"}
        </button>
      </div>
      <pre className="px-3.5 pb-3 pt-2 font-mono text-xs text-sky-300 overflow-x-auto whitespace-pre leading-relaxed">
        <code>{code}</code>
      </pre>
    </div>
  );
}

function LabLinks({
  ids,
  onNavigate,
}: {
  ids: string[];
  onNavigate: (path: string) => void;
}) {
  return (
    <div className="flex flex-wrap items-center gap-2">
      <span className="text-[11px] font-mono text-slate-500">Glassbox labs:</span>
      {ids.map((pid) => (
        <AppLink
          key={pid}
          href={`/workbench/${pid}`}
          onNavigate={onNavigate}
          className="inline-flex items-center gap-1 rounded-lg border border-slate-700 bg-surface-2 hover:border-emerald-500/40 hover:text-emerald-300 px-2.5 py-1 text-xs font-mono text-slate-200 transition"
        >
          #{pid}
          <ArrowRight className="h-3 w-3" />
        </AppLink>
      ))}
    </div>
  );
}

export function ProductionBridgeSection({
  onNavigate,
}: {
  onNavigate: (path: string) => void;
}) {
  const [library, setLibrary] = useState<BridgeLibrary | "All">("All");
  const [openRows, setOpenRows] = useState<Record<string, boolean>>({ "run-with-cache": true });
  const [openPlaybooks, setOpenPlaybooks] = useState<Record<string, boolean>>({});
  const [openGuide, setOpenGuide] = useState<Record<string, boolean>>({});

  const visibleLibraries = useMemo<BridgeLibrary[]>(
    () => (library === "All" ? BRIDGE_LIBRARIES : [library]),
    [library],
  );

  const toggle = (
    setter: React.Dispatch<React.SetStateAction<Record<string, boolean>>>,
    id: string,
  ) => setter((prev) => ({ ...prev, [id]: !prev[id] }));

  return (
    <section id="production-bridge" className="space-y-8 scroll-mt-20">
      {/* Header */}
      <div className="space-y-2">
        <div className="inline-flex items-center gap-2 rounded-full border border-emerald-500/30 bg-emerald-500/10 px-3 py-1 text-xs font-mono text-emerald-300">
          <Rocket className="h-3.5 w-3.5" />
          REAL-WORLD PRODUCTION BRIDGE
        </div>
        <h2 className="text-2xl sm:text-3xl font-bold tracking-tight text-slate-50">
          From Glassbox to Real Frontier Models
        </h2>
        <p className="text-sm text-slate-400 max-w-3xl">
          Finished the Glassbox labs? Every primitive you practiced maps onto a real call in
          TransformerLens, nnsight, SAELens, or Anthropic's circuit-tracer. Use the Rosetta Stone to
          translate, then run one of the four end-to-end job playbooks on open-weights Gemma 3, Llama 3,
          or Qwen models.
        </p>
      </div>

      <CodeBlock code={BRIDGE_ENV_SETUP} label="environment setup" />

      {/* Library filter tabs */}
      <div className="flex flex-wrap gap-1.5" role="tablist" aria-label="Filter by library">
        {(["All", ...BRIDGE_LIBRARIES] as const).map((lib) => (
          <button
            key={lib}
            type="button"
            role="tab"
            aria-selected={library === lib}
            onClick={() => setLibrary(lib)}
            className={`px-3 py-2 rounded-xl text-xs font-mono border transition ${
              library === lib
                ? "border-emerald-500/50 bg-emerald-500/15 text-emerald-300"
                : "border-slate-800 bg-surface-1 text-slate-400 hover:text-slate-200"
            }`}
          >
            {lib}
          </button>
        ))}
      </div>

      {/* Rosetta Stone */}
      <div className="space-y-3">
        <h3 className="text-lg font-bold text-slate-50">Rosetta Stone: Glassbox → Production Libraries</h3>
        <div className="space-y-3">
          {ROSETTA_STONE.map((row) => {
            const open = !!openRows[row.id];
            const calls = row.calls.filter((c) => visibleLibraries.includes(c.library));
            return (
              <article
                key={row.id}
                className="rounded-2xl border border-slate-800 bg-surface-1 overflow-hidden"
              >
                <button
                  type="button"
                  onClick={() => toggle(setOpenRows, row.id)}
                  aria-expanded={open}
                  className="w-full text-left p-5 flex items-start justify-between gap-4 hover:bg-surface-2/40 transition"
                >
                  <div className="space-y-1.5">
                    <div className="font-mono text-sm text-emerald-300">{row.glassboxPrimitive}</div>
                    <p className="text-xs sm:text-sm text-slate-300">{row.realWorldMeaning}</p>
                    <div className="flex flex-wrap gap-1.5 pt-1">
                      {row.glassboxLabs.map((id) => (
                        <span
                          key={id}
                          className="rounded-full border border-slate-800 bg-surface-0 px-2 py-0.5 text-[11px] font-mono text-slate-400"
                        >
                          Lab #{id}
                        </span>
                      ))}
                    </div>
                  </div>
                  <ChevronDown
                    className={`h-4 w-4 text-slate-400 shrink-0 mt-1 transition-transform ${open ? "rotate-180" : ""}`}
                  />
                </button>
                {open && (
                  <div className={`px-5 pb-5 grid grid-cols-1 ${calls.length > 1 ? "lg:grid-cols-2" : ""} gap-3`}>
                    {calls.map((call) => (
                      <div key={call.library} className="space-y-2">
                        <span
                          className={`inline-flex rounded-full border px-2.5 py-0.5 text-[11px] font-mono ${LIBRARY_STYLES[call.library]}`}
                        >
                          {call.library}
                        </span>
                        <CodeBlock code={call.code} label={call.library} />
                        {call.note && (
                          <p className="text-[11px] sm:text-xs text-slate-400 leading-relaxed">{call.note}</p>
                        )}
                      </div>
                    ))}
                  </div>
                )}
              </article>
            );
          })}
        </div>
      </div>

      {/* Job playbooks */}
      <div className="space-y-3">
        <h3 className="text-lg font-bold text-slate-50">End-to-End Real-World Job Playbooks</h3>
        <div className="space-y-3">
          {JOB_PLAYBOOKS.map((pb) => {
            const open = !!openPlaybooks[pb.id];
            return (
              <article key={pb.id} className="rounded-2xl border border-slate-800 bg-surface-1 overflow-hidden">
                <button
                  type="button"
                  onClick={() => toggle(setOpenPlaybooks, pb.id)}
                  aria-expanded={open}
                  className="w-full text-left p-5 flex items-start justify-between gap-4 hover:bg-surface-2/40 transition"
                >
                  <div className="space-y-1.5">
                    <div className="flex flex-wrap items-center gap-2">
                      <span className="font-mono text-xs text-slate-500">PLAYBOOK 0{pb.number}</span>
                      {pb.libraries.map((lib) => (
                        <span
                          key={lib}
                          className={`rounded-full border px-2 py-0.5 text-[10px] font-mono ${LIBRARY_STYLES[lib]}`}
                        >
                          {lib}
                        </span>
                      ))}
                    </div>
                    <h4 className="text-base sm:text-lg font-bold text-slate-50">{pb.title}</h4>
                    <p className="text-xs font-mono text-emerald-300/90">{pb.role}</p>
                    <p className="text-xs sm:text-sm text-slate-300">{pb.goal}</p>
                  </div>
                  <ChevronDown
                    className={`h-4 w-4 text-slate-400 shrink-0 mt-1 transition-transform ${open ? "rotate-180" : ""}`}
                  />
                </button>
                {open && (
                  <div className="px-5 pb-5 space-y-5">
                    {pb.steps.map((step) => (
                      <div key={step.title} className="space-y-2.5 border-l-2 border-slate-800 pl-4">
                        <h5 className="text-sm font-semibold text-slate-100">{step.title}</h5>
                        <p className="text-xs sm:text-sm text-slate-300 leading-relaxed">{step.detail}</p>
                        <ul className="space-y-1">
                          {step.checklist.map((item) => (
                            <li key={item} className="flex items-start gap-2 text-xs text-slate-400">
                              <CheckCircle2 className="h-3.5 w-3.5 text-emerald-400 shrink-0 mt-0.5" />
                              <span>{item}</span>
                            </li>
                          ))}
                        </ul>
                        {step.code && <CodeBlock code={step.code} />}
                      </div>
                    ))}
                    <div className="rounded-xl border border-amber-500/30 bg-amber-500/[0.05] p-4 space-y-2">
                      <div className="text-xs font-mono text-amber-300">COMMON PITFALLS</div>
                      <ul className="space-y-1">
                        {pb.pitfalls.map((p) => (
                          <li key={p} className="text-xs text-slate-300 leading-relaxed">
                            • {p}
                          </li>
                        ))}
                      </ul>
                    </div>
                    <div className="rounded-xl border border-slate-800 bg-surface-0 p-4 space-y-1">
                      <div className="text-xs font-mono text-sky-300">DELIVERABLE</div>
                      <p className="text-xs sm:text-sm text-slate-300">{pb.deliverable}</p>
                    </div>
                    <LabLinks ids={pb.glassboxLabs} onNavigate={onNavigate} />
                  </div>
                )}
              </article>
            );
          })}
        </div>
      </div>

      {/* Module 6 & 7 deep dives */}
      <div className="space-y-3">
        <h3 className="text-lg font-bold text-slate-50">Module 6 &amp; 7 Deep Dives</h3>
        <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
          {GUIDE_ADDITIONS.map((g) => {
            const open = !!openGuide[g.id];
            return (
              <article
                key={g.id}
                className="rounded-2xl border border-slate-800 bg-surface-1 p-5 flex flex-col gap-4 hover:border-slate-700 transition"
              >
                <div className="space-y-3">
                  <div className="flex items-center justify-between gap-2">
                    <h4 className="text-lg font-bold text-slate-50">{g.title}</h4>
                    <span className="rounded-full border border-slate-800 bg-surface-0 px-2.5 py-0.5 text-[11px] font-mono text-slate-400">
                      Module {g.module} · {g.track}
                    </span>
                  </div>
                  <p className="text-xs sm:text-sm text-emerald-300/90 font-medium">{g.tagline}</p>
                  <div className="rounded-xl border border-slate-800 bg-surface-0 px-3.5 py-2.5 font-mono text-xs text-sky-300 overflow-x-auto">
                    {g.formula}
                  </div>
                  <p className="text-xs sm:text-sm text-slate-300 leading-relaxed">{g.intuition}</p>
                </div>

                <button
                  type="button"
                  onClick={() => toggle(setOpenGuide, g.id)}
                  aria-expanded={open}
                  className="self-start inline-flex items-center gap-1 text-xs font-mono text-slate-400 hover:text-emerald-300 transition"
                >
                  {open ? "Hide" : "Show"} equations, failure modes &amp; sources
                  <ChevronDown className={`h-3 w-3 transition-transform ${open ? "rotate-180" : ""}`} />
                </button>

                {open && (
                  <div className="space-y-3">
                    <dl className="space-y-1.5">
                      {g.equations.map((eq) => (
                        <div key={eq.label} className="text-xs">
                          <dt className="font-mono text-slate-500">{eq.label}</dt>
                          <dd className="font-mono text-sky-300 break-words">{eq.expr}</dd>
                        </div>
                      ))}
                    </dl>
                    <div className="space-y-1">
                      <div className="text-[11px] font-mono text-amber-300">FAILURE MODES</div>
                      <ul className="space-y-1">
                        {g.failureModes.map((f) => (
                          <li key={f} className="text-xs text-slate-300 leading-relaxed">
                            • {f}
                          </li>
                        ))}
                      </ul>
                    </div>
                    <div className="space-y-1">
                      {g.sources.map((s) => (
                        <a
                          key={s.url}
                          href={s.url}
                          target="_blank"
                          rel="noopener noreferrer"
                          className="flex items-start gap-1.5 text-xs text-sky-300 hover:text-sky-200 transition"
                        >
                          <ExternalLink className="h-3 w-3 shrink-0 mt-0.5" />
                          <span>{s.label}</span>
                        </a>
                      ))}
                    </div>
                  </div>
                )}

                <div className="pt-3 border-t border-slate-800/80">
                  <LabLinks ids={g.relatedProblemIds} onNavigate={onNavigate} />
                </div>
              </article>
            );
          })}
        </div>
      </div>
    </section>
  );
}
