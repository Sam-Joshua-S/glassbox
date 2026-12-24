import React from "react";
import { ArrowRight, ExternalLink, Scale } from "lucide-react";
import { AppLink } from "../components/AppLink";

export type CompareTarget = "arena" | "neuronpedia";

interface Row {
  aspect: string;
  other: string;
  glassbox: string;
}

const ARENA_ROWS: Row[] = [
  {
    aspect: "Format",
    other: "Long Colab / Jupyter exercise sets with theory sections, usually hours to days per set.",
    glassbox: "Short, self-contained browser labs (typically 15–25 minutes) with an in-page editor.",
  },
  {
    aspect: "Setup",
    other: "A Google Colab or local environment, plus installing libraries such as TransformerLens.",
    glassbox: "Nothing to install. Python + NumPy runs in the browser through Pyodide.",
  },
  {
    aspect: "Models",
    other: "Real pretrained models (for example GPT-2 small) and real SAE weights, often needing a GPU.",
    glassbox: "Small deterministic NumPy micro-transformers and toy SAEs, so runs are fast and repeatable on any laptop.",
  },
  {
    aspect: "Feedback",
    other: "Built-in tests for many exercises, plus solutions you can reveal.",
    glassbox: "Deterministic numerical grading with visible and hidden tests, returned immediately.",
  },
  {
    aspect: "Breadth",
    other: "A full curriculum: transformers from scratch, interpretability, and other alignment topics, with guided exposition.",
    glassbox: "28 interpretability labs across 7 tracks, from residual stream basics to model auditing and frontier evals.",
  },
  {
    aspect: "Best for",
    other: "Deep, structured study and building research-grade implementations on real models.",
    glassbox: "Quick active recall, warm-ups, and checking that you can implement a technique from memory.",
  },
];

const NEURONPEDIA_ROWS: Row[] = [
  {
    aspect: "What it is",
    other: "An open platform for browsing, searching, and annotating SAE features and interpretability artifacts on real models.",
    glassbox: "A practice platform where you write interpretability code yourself and get it graded.",
  },
  {
    aspect: "Your role",
    other: "Explore existing features, dashboards, graphs, and community annotations.",
    glassbox: "Implement techniques (logit lens, patching, probes, SAEs, auditing) against small models.",
  },
  {
    aspect: "Models",
    other: "Real models with hosted SAEs and feature explanations.",
    glassbox: "Small deterministic NumPy models designed for fast, reproducible grading.",
  },
  {
    aspect: "Output",
    other: "Feature dashboards and research artifacts you can link and share.",
    glassbox: "Accepted / not-accepted grading, XP and progress, and shareable Proof-of-Solve receipts.",
  },
  {
    aspect: "Best for",
    other: "Seeing what real learned features look like and doing feature-level research.",
    glassbox: "Learning how the underlying methods work by building them.",
  },
];

function Ext({ href, children }: { href: string; children: React.ReactNode }) {
  return (
    <a href={href} target="_blank" rel="noopener noreferrer" className="text-emerald-300 hover:text-emerald-200 underline underline-offset-2 inline-flex items-center gap-1">
      {children}
      <ExternalLink className="h-3 w-3" />
    </a>
  );
}

export function ComparePage({ target, onNavigate }: { target: CompareTarget; onNavigate: (path: string) => void }) {
  const isArena = target === "arena";
  const otherName = isArena ? "ARENA 3.0" : "Neuronpedia";
  const otherUrl = isArena ? "https://www.arena.education/" : "https://www.neuronpedia.org/";
  const rows = isArena ? ARENA_ROWS : NEURONPEDIA_ROWS;

  return (
    <div className="py-8 pb-20 max-w-4xl mx-auto space-y-8">
      <div className="space-y-3">
        <div className="inline-flex items-center gap-2 rounded-full border border-sky-500/30 bg-sky-500/10 px-3 py-1 text-[11px] font-mono text-sky-300">
          <Scale className="h-3.5 w-3.5" />
          HONEST COMPARISON
        </div>
        <h1 className="text-2xl sm:text-3xl font-bold text-slate-50">Glassbox Workbench vs. {otherName}</h1>
        <p className="text-sm text-slate-300 leading-relaxed max-w-3xl">
          {isArena
            ? "ARENA 3.0 and Glassbox Workbench solve different parts of learning mechanistic interpretability. ARENA is a deep curriculum built around real models; Glassbox Workbench is a set of short, graded coding drills that run in the browser. Many learners will get the most out of using both."
            : "Neuronpedia and Glassbox Workbench are complementary. Neuronpedia lets you explore real SAE features on real models; Glassbox Workbench has you implement the methods yourself on small models and grades your code. Using them together makes sense."}
        </p>
        <div className="flex flex-wrap gap-2 text-xs">
          <AppLink
            href={isArena ? "/compare/neuronpedia" : "/compare/arena"}
            onNavigate={onNavigate}
            className="rounded-lg border border-slate-700 bg-surface-2 hover:bg-surface-3 px-3 py-1.5 text-slate-200 transition"
          >
            See Glassbox Workbench vs. {isArena ? "Neuronpedia" : "ARENA 3.0"}
          </AppLink>
        </div>
      </div>

      <div className="rounded-xl border border-amber-500/30 bg-amber-500/[0.05] px-4 py-3 text-xs sm:text-sm text-slate-300 leading-relaxed">
        <span className="font-semibold text-amber-300">Name note:</span> <strong className="text-slate-100">Glassbox Workbench</strong>{" "}
        (glassbox-psi.vercel.app) is an open-source, browser-based Pyodide coding lab platform for mechanistic
        interpretability. It is a separate project from other tools that also use the name Glassbox, such as the{" "}
        <code className="font-mono text-slate-200">glassbox-mech</code> circuit discovery toolkit.
      </div>

      <div className="overflow-x-auto rounded-2xl border border-slate-800 bg-surface-1">
        <table className="w-full text-left text-xs sm:text-sm">
          <thead className="bg-surface-0 text-[11px] font-mono uppercase tracking-wider text-slate-400">
            <tr>
              <th className="px-4 py-3 w-[18%]">Aspect</th>
              <th className="px-4 py-3 w-[41%]">
                <Ext href={otherUrl}>{otherName}</Ext>
              </th>
              <th className="px-4 py-3 w-[41%] text-emerald-300">Glassbox Workbench</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-slate-800/80">
            {rows.map((row) => (
              <tr key={row.aspect} className="align-top">
                <td className="px-4 py-3 font-semibold text-slate-200">{row.aspect}</td>
                <td className="px-4 py-3 text-slate-300 leading-relaxed">{row.other}</td>
                <td className="px-4 py-3 text-slate-300 leading-relaxed">{row.glassbox}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
        <section className="rounded-2xl border border-slate-800 bg-surface-1 p-5 space-y-2">
          <h2 className="text-base font-bold text-slate-50">Use {otherName} when…</h2>
          <ul className="list-disc pl-5 space-y-1.5 text-sm text-slate-300 leading-relaxed">
            {isArena ? (
              <>
                <li>You want a structured, in-depth curriculum with theory and long exercises.</li>
                <li>You want to work with real pretrained models and real SAEs, ideally with a GPU.</li>
                <li>You are preparing for research projects and want guided exposition.</li>
              </>
            ) : (
              <>
                <li>You want to browse and search real SAE features and their explanations.</li>
                <li>You are doing feature-level interpretability research on real models.</li>
                <li>You want to inspect attribution graphs or community annotations.</li>
              </>
            )}
          </ul>
        </section>
        <section className="rounded-2xl border border-emerald-500/30 bg-emerald-500/[0.04] p-5 space-y-2">
          <h2 className="text-base font-bold text-slate-50">Use Glassbox Workbench when…</h2>
          <ul className="list-disc pl-5 space-y-1.5 text-sm text-slate-300 leading-relaxed">
            <li>You want to check that you can implement a technique yourself, without setup.</li>
            <li>You have 15–25 minutes and want immediate, deterministic feedback.</li>
            <li>You are on a machine without a GPU or cannot install Python packages.</li>
            <li>You want a warm-up or active-recall drill before or alongside longer study.</li>
          </ul>
        </section>
      </div>

      <section className="rounded-2xl border border-slate-800 bg-surface-1 p-5 space-y-2">
        <h2 className="text-base font-bold text-slate-50">Using them together</h2>
        <p className="text-sm text-slate-300 leading-relaxed">
          {isArena
            ? "A practical loop: read the ARENA material for a topic, do the ARENA exercises on real models, then use the matching Glassbox lab later as a quick recall check. After a Glassbox lab, the Production Bridge in the Field Guide maps each technique to TransformerLens, nnsight, SAELens, and circuit-tracer code for real models."
            : "A practical loop: learn how SAE encoding, reconstruction, and feature clamping work in Glassbox labs #12 and #13, then open Neuronpedia to see what real SAE features look like on real models. Glassbox teaches the mechanics; Neuronpedia shows the real artifacts."}
        </p>
        <p className="text-xs text-slate-500 leading-relaxed">
          Glassbox Workbench is not affiliated with {otherName}. Descriptions of {otherName} are a summary for orientation;
          check <Ext href={otherUrl}>{otherName}</Ext> for current details.
        </p>
      </section>

      <section className="rounded-2xl border border-slate-800 bg-surface-1 p-5 space-y-2">
        <h2 className="text-base font-bold text-slate-50">Honest limitations of Glassbox Workbench</h2>
        <ul className="list-disc pl-5 space-y-1.5 text-sm text-slate-300 leading-relaxed">
          <li>The models are tiny and deterministic. They teach the mechanics of a method, not every behaviour of large LLMs.</li>
          <li>Labs run in the browser with NumPy only, so there is no PyTorch training loop or GPU workload.</li>
          <li>Proof-of-Solve receipts are checked in the browser. They show a receipt was not edited, but they do not identify who solved a lab.</li>
        </ul>
      </section>

      <div className="flex flex-wrap gap-3">
        <AppLink
          href="/workbench/01"
          onNavigate={onNavigate}
          className="inline-flex items-center gap-2 rounded-lg bg-emerald-500 hover:bg-emerald-400 text-slate-950 font-semibold px-5 py-2.5 text-sm transition"
        >
          Try Lab #01 (no signup)
          <ArrowRight className="h-4 w-4" />
        </AppLink>
        <AppLink
          href="/problems"
          onNavigate={onNavigate}
          className="inline-flex items-center gap-2 rounded-lg border border-slate-700 bg-surface-2 hover:bg-surface-3 text-slate-100 font-medium px-4 py-2.5 text-sm transition"
        >
          Browse all 28 labs
        </AppLink>
        <AppLink
          href="/guide#production-bridge"
          onNavigate={onNavigate}
          className="inline-flex items-center gap-2 rounded-lg border border-slate-700 bg-surface-2 hover:bg-surface-3 text-slate-100 font-medium px-4 py-2.5 text-sm transition"
        >
          Production Bridge
        </AppLink>
      </div>
    </div>
  );
}
