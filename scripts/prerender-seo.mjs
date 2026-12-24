#!/usr/bin/env node
import { readFileSync, writeFileSync, mkdirSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const distDir = path.join(root, "dist");
const baseUrl = "https://glassbox-psi.vercel.app";
const ogImage = `${baseUrl}/og-card.png`;

const template = readFileSync(path.join(distDir, "index.html"), "utf8");
const problemIndexSrc = readFileSync(path.join(root, "src/data/problemIndex.ts"), "utf8");

const problems = [...problemIndexSrc.matchAll(
  /\{\s*id:\s*"([^"]+)",\s*title:\s*"([^"]+)",\s*track:\s*"([^"]+)",\s*difficulty:\s*"([^"]+)",\s*tier:\s*"([^"]+)",\s*xpReward:\s*(\d+),\s*concept:\s*"([^"]+)",\s*graderSummary:\s*"([^"]+)",?\s*\}/g
)].map((m) => ({
  id: m[1],
  title: m[2],
  track: m[3],
  difficulty: m[4],
  tier: m[5],
  xpReward: Number(m[6]),
  concept: m[7],
  graderSummary: m[8],
}));

if (problems.length !== 28) {
  console.error(`prerender-seo: expected 28 problems, found ${problems.length}`);
  process.exit(1);
}

const tracks = [
  { name: "Foundations", summary: "Residual stream unembedding, Logit Lens, Previous-Token Heads, and Direct Logit Attribution." },
  { name: "Circuits", summary: "Induction Heads, Zero vs Mean Ablation, IOI Activation Patching, Path Patching, and Minimal Circuit Recovery." },
  { name: "Features", summary: "Linear Probes, Superposition geometry, Sparse Autoencoders (SAEs), and Causal SAE Feature Clamping." },
  { name: "Safety", summary: "Refusal Direction steering, Backdoor Trigger localization, and Prompt-Injection Attention Hijacking." },
  { name: "Tracing", summary: "JumpReLU Cross-Layer Transcoders, Local Replacement Attribution Graphs, Graph Pruning, and Deception Probe Monitors." },
  { name: "Auditing", summary: "Tuned Lens residual drift, Crosscoder Base-vs-Chat Model Diffing, ROME Rank-1 MLP Fact Editing, and LEACE Concept Erasure." },
  { name: "Frontier", summary: "Feature Absorption & Splitting Audits, Delphi-style Auto-Interp Scoring, Unfaithful Chain-of-Thought Auditing, and Sandbagging Detection." },
];

function escHtml(s) {
  return String(s)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function safeJsonLd(obj) {
  return JSON.stringify(obj, null, 2).replace(/</g, "\\u003c");
}

function renderRoute({ routePath, title, description, jsonLd, noscriptHtml }) {
  const canonicalUrl = `${baseUrl}${routePath}`;
  let html = template;

  html = html.replace(/<title>[\s\S]*?<\/title>/, `<title>${escHtml(title)}</title>`);
  html = html.replace(
    /<meta\s+name="description"\s+content="[\s\S]*?"\s*\/>/,
    `<meta name="description" content="${escHtml(description)}" />`
  );
  html = html.replace(
    /<link\s+rel="canonical"\s+href="[^"]*"\s*\/>/,
    `<link rel="canonical" href="${canonicalUrl}" />`
  );

  // OpenGraph
  html = html.replace(
    /<meta\s+property="og:title"\s+content="[\s\S]*?"\s*\/>/,
    `<meta property="og:title" content="${escHtml(title)}" />`
  );
  html = html.replace(
    /<meta\s+property="og:description"\s+content="[\s\S]*?"\s*\/>/,
    `<meta property="og:description" content="${escHtml(description)}" />`
  );
  html = html.replace(
    /<meta\s+property="og:url"\s+content="[^"]*"\s*\/>/,
    `<meta property="og:url" content="${canonicalUrl}" />`
  );
  html = html.replace(
    /<meta\s+property="og:image"\s+content="[^"]*"\s*\/>/,
    `<meta property="og:image" content="${ogImage}" />`
  );

  // Twitter
  html = html.replace(
    /<meta\s+name="twitter:title"\s+content="[\s\S]*?"\s*\/>/,
    `<meta name="twitter:title" content="${escHtml(title)}" />`
  );
  html = html.replace(
    /<meta\s+name="twitter:description"\s+content="[\s\S]*?"\s*\/>/,
    `<meta name="twitter:description" content="${escHtml(description)}" />`
  );
  html = html.replace(
    /<meta\s+name="twitter:image"\s+content="[^"]*"\s*\/>/,
    `<meta name="twitter:image" content="${ogImage}" />`
  );

  // JSON-LD
  html = html.replace(
    /<script\s+type="application\/ld\+json">[\s\S]*?<\/script>/,
    `<script type="application/ld+json">\n${safeJsonLd(jsonLd)}\n    </script>`
  );

  // Noscript semantic summary
  html = html.replace(
    /<noscript>[\s\S]*?<\/noscript>/,
    `<noscript>\n      <div style="max-width:860px;margin:40px auto;padding:24px;font-family:system-ui,sans-serif;color:#f1f5f9;background:#0f131a;border:1px solid #1e293b;border-radius:12px;">\n${noscriptHtml}\n      </div>\n    </noscript>`
  );

  const outDir = path.join(distDir, routePath.replace(/^\//, ""));
  mkdirSync(outDir, { recursive: true });
  writeFileSync(path.join(outDir, "index.html"), html, "utf8");
}

let generated = 0;

// 1. /problems
renderRoute({
  routePath: "/problems",
  title: "28 Mechanistic Interpretability Python Labs — Glassbox Curriculum",
  description:
    "Practice 28 deterministic mechanistic & safety interpretability labs in-browser with Python + NumPy: Logit Lens, Induction Heads, Activation Patching, SAEs, Attribution Graphs, Crosscoders, ROME, LEACE, and Frontier Auditing.",
  jsonLd: {
    "@context": "https://schema.org",
    "@graph": [
      {
        "@type": "Course",
        name: "Glassbox Mechanistic Interpretability Curriculum",
        description: "28 hands-on browser Python hook challenges across 7 mastery tracks, from residual stream decoding to frontier safety auditing.",
        provider: { "@type": "Organization", name: "Glassbox", url: baseUrl },
        url: `${baseUrl}/problems`,
        educationalLevel: "Intermediate to Advanced",
        isAccessibleForFree: true,
      },
      {
        "@type": "ItemList",
        name: "Glassbox 28 Interpretability Labs",
        numberOfItems: problems.length,
        itemListElement: problems.map((p, idx) => ({
          "@type": "ListItem",
          position: idx + 1,
          name: `#${p.id} ${p.title}`,
          url: `${baseUrl}/workbench/${p.id}`,
        })),
      },
    ],
  },
  noscriptHtml: [
    `        <h1>Glassbox — 28 Mechanistic Interpretability Python Labs</h1>`,
    `        <p>Write 15–40 lines of Python hook code against frozen micro-transformers directly in your browser (Pyodide + NumPy, zero GPU required). 15 instant guest labs across all 7 tracks.</p>`,
    `        <ul>`,
    ...problems.map(
      (p) =>
        `          <li><a href="/workbench/${p.id}">#${p.id} ${escHtml(p.title)}</a> (${escHtml(p.track)} · ${escHtml(p.difficulty)}) — ${escHtml(p.concept)}</li>`
    ),
    `        </ul>`,
    `        <p><a href="/paths">Explore 7 Mastery Tracks</a> · <a href="/guide">Read the Field Guide &amp; Production Bridge</a></p>`,
  ].join("\n"),
});
generated++;

// 2. /paths
renderRoute({
  routePath: "/paths",
  title: "7 Mastery Paths in Mechanistic Interpretability — Glassbox",
  description:
    "Follow 7 structured mastery tracks in AI interpretability: Foundations, Circuits, Features, Safety, Tracing, Auditing, and Frontier — 28 in-browser Python labs.",
  jsonLd: {
    "@context": "https://schema.org",
    "@graph": [
      {
        "@type": "Course",
        name: "Glassbox 7 Mastery Tracks",
        description: "Structured mechanistic interpretability learning paths from Foundations through Frontier Auditing.",
        provider: { "@type": "Organization", name: "Glassbox", url: baseUrl },
        url: `${baseUrl}/paths`,
      },
      {
        "@type": "ItemList",
        name: "Glassbox Mastery Tracks",
        numberOfItems: tracks.length,
        itemListElement: tracks.map((t, i) => ({
          "@type": "ListItem",
          position: i + 1,
          name: `Track ${i + 1}: ${t.name}`,
          description: t.summary,
          url: `${baseUrl}/paths`,
        })),
      },
    ],
  },
  noscriptHtml: [
    `        <h1>7 Mastery Paths in Mechanistic Interpretability</h1>`,
    `        <p>Progress from residual stream fundamentals to frontier safety auditing across 28 hands-on Python labs.</p>`,
    `        <ol>`,
    ...tracks.map((t) => {
      const tProbs = problems.filter((p) => p.track === t.name);
      return `          <li><strong>${escHtml(t.name)}</strong> (#${tProbs[0].id}–#${tProbs[tProbs.length - 1].id}): ${escHtml(t.summary)}</li>`;
    }),
    `        </ol>`,
    `        <p><a href="/problems">Browse all 28 labs</a> · <a href="/guide">Field Guide &amp; Production Bridge</a></p>`,
  ].join("\n"),
});
generated++;

// 3. /guide
renderRoute({
  routePath: "/guide",
  title: "Mechanistic Interpretability Field Guide & Production Bridge — Glassbox",
  description:
    "Mathematical deep dives, failure modes, and live-verified Production Bridge recipes mapping Glassbox hooks to TransformerLens, nnsight, SAELens, circuit-tracer, and LEACE on google/gemma-3-270m.",
  jsonLd: {
    "@context": "https://schema.org",
    "@graph": [
      {
        "@type": "TechArticle",
        headline: "Mechanistic Interpretability Field Guide & Real-World Production Bridge",
        description:
          "Reference guide covering residual streams, Logit Lens, Tuned Lens, Induction Heads, Activation Patching, SAEs, Crosscoders, ROME, LEACE, Attribution Graphs, and live-verified Python recipes for TransformerLens, nnsight, SAELens, and circuit-tracer.",
        url: `${baseUrl}/guide`,
        author: { "@type": "Person", name: "Sam Joshua S" },
        publisher: { "@type": "Organization", name: "Glassbox", url: baseUrl },
      },
      {
        "@type": "FAQPage",
        mainEntity: [
          {
            "@type": "Question",
            name: "Do I need a GPU to practice mechanistic interpretability on Glassbox?",
            acceptedAnswer: {
              "@type": "Answer",
              text: "No. All 28 Glassbox labs run 100% in your browser using Pyodide (Python 3.12 + NumPy) against frozen micro-transformers with deterministic causal graders.",
            },
          },
          {
            "@type": "Question",
            name: "How do Glassbox primitives translate to real production LLMs?",
            acceptedAnswer: {
              "@type": "Answer",
              text: "The Production Bridge Rosetta Stone maps all 8 core Glassbox primitives directly to live-verified Python snippets in TransformerLens, nnsight, SAELens, circuit-tracer, and LEACE tested on google/gemma-3-270m.",
            },
          },
          {
            "@type": "Question",
            name: "Which Glassbox labs are free without creating an account?",
            acceptedAnswer: {
              "@type": "Answer",
              text: "15 instant guest labs across all 7 tracks (#01–#07, #10, #14, #17–#21, and #25) run immediately with zero login required.",
            },
          },
        ],
      },
    ],
  },
  noscriptHtml: [
    `        <h1>Mechanistic Interpretability Field Guide &amp; Production Bridge</h1>`,
    `        <p>Reference mathematics, failure modes, 8-primitive Rosetta Stone (TransformerLens, nnsight, SAELens, circuit-tracer, LEACE on google/gemma-3-270m), and 4 real-world interpretability job playbooks.</p>`,
    `        <h2>Featured Topics</h2>`,
    `        <ul>`,
    `          <li>Residual Stream &amp; Logit Lens / Tuned Lens</li>`,
    `          <li>Induction Heads, Ablations &amp; Activation / Path Patching</li>`,
    `          <li>Sparse Autoencoders (SAEs), Feature Absorption &amp; Auto-Interp Scoring</li>`,
    `          <li>Cross-Layer Transcoders (CLTs) &amp; Attribution Graphs</li>`,
    `          <li>Crosscoders, ROME Rank-1 Fact Editing, LEACE Concept Erasure, Unfaithful CoT &amp; Sandbagging Audits</li>`,
    `        </ul>`,
    `        <p><a href="/problems">Practice all 28 labs</a> · <a href="/workbench/01">Start Lab #01</a></p>`,
  ].join("\n"),
});
generated++;

// 4. /pricing
renderRoute({
  routePath: "/pricing",
  title: "Pricing & Access — Glassbox Mechanistic Interpretability",
  description:
    "Start immediately with 15 free instant guest labs across all 7 tracks, unlock 13 advanced labs free with email login, or upgrade to Pro / Team for full team workflows.",
  jsonLd: {
    "@context": "https://schema.org",
    "@type": "SoftwareApplication",
    name: "Glassbox",
    applicationCategory: "EducationalApplication",
    operatingSystem: "Web Browser (Pyodide + NumPy)",
    url: `${baseUrl}/pricing`,
    offers: [
      { "@type": "Offer", name: "Free Starter Tier", price: "0", priceCurrency: "USD" },
      { "@type": "Offer", name: "Founding Member Pass", price: "49", priceCurrency: "USD" },
      { "@type": "Offer", name: "Glassbox Pro Annual", price: "99", priceCurrency: "USD" },
    ],
  },
  noscriptHtml: [
    `        <h1>Glassbox Pricing &amp; Access</h1>`,
    `        <p>15 instant guest labs across all 7 tracks require zero login. 13 advanced labs unlock free with email login. Optional Pro and Team plans available.</p>`,
    `        <p><a href="/problems">Browse all 28 labs</a> · <a href="/workbench/01">Try Lab #01 now</a></p>`,
  ].join("\n"),
});
generated++;

// 5. /workbench/01 through /workbench/28
for (let i = 0; i < problems.length; i++) {
  const p = problems[i];
  const prev = i > 0 ? problems[i - 1] : null;
  const next = i < problems.length - 1 ? problems[i + 1] : null;
  const accessLabel = p.tier === "free" ? "Instant Guest Lab (Zero Login)" : "Advanced Lab";
  const title = `Lab #${p.id}: ${p.title} — Glassbox (${p.track} · ${p.difficulty})`;
  const description = `Solve Glassbox #${p.id} (${p.title}) in-browser with Python + NumPy: ${p.concept}. ${p.graderSummary}. ${accessLabel}.`;

  renderRoute({
    routePath: `/workbench/${p.id}`,
    title,
    description,
    jsonLd: {
      "@context": "https://schema.org",
      "@type": "LearningResource",
      name: `Glassbox Lab #${p.id}: ${p.title}`,
      description,
      url: `${baseUrl}/workbench/${p.id}`,
      learningResourceType: "Interactive Coding Lab",
      educationalLevel: p.difficulty,
      teaches: p.concept,
      isAccessibleForFree: p.tier === "free",
      inLanguage: "en",
      isPartOf: {
        "@type": "Course",
        name: `Glassbox ${p.track} Track`,
        url: `${baseUrl}/paths`,
      },
      provider: {
        "@type": "Organization",
        name: "Glassbox",
        url: baseUrl,
      },
    },
    noscriptHtml: [
      `        <p style="font-family:monospace;color:#34d399;margin:0 0 8px;">GLASSBOX LAB #${p.id} · ${escHtml(p.track.toUpperCase())} · ${escHtml(p.difficulty.toUpperCase())}</p>`,
      `        <h1>${escHtml(p.title)}</h1>`,
      `        <p><strong>Core Concept:</strong> ${escHtml(p.concept)}</p>`,
      `        <p><strong>Deterministic Causal Grader:</strong> ${escHtml(p.graderSummary)}</p>`,
      `        <p><strong>Access:</strong> ${escHtml(accessLabel)} · Runs 100% in-browser with Pyodide (Python 3.12 + NumPy).</p>`,
      `        <nav style="margin-top:16px;">`,
      prev ? `          <a href="/workbench/${prev.id}">← Previous: #${prev.id} ${escHtml(prev.title)}</a> | ` : "",
      `          <a href="/problems">All 28 Labs</a>`,
      next ? ` | <a href="/workbench/${next.id}">Next: #${next.id} ${escHtml(next.title)} →</a>` : "",
      `        </nav>`,
    ]
      .filter(Boolean)
      .join("\n"),
  });
  generated++;
}

// 6. Legal pages: /terms, /privacy, /refund
const legalPages = [
  {
    routePath: "/terms",
    title: "Terms of Service — Glassbox",
    description:
      "Terms of Service for Glassbox, the in-browser mechanistic interpretability practice platform operated by Sam Joshua S.",
    heading: "Glassbox Terms of Service",
    body: "Educational software license, acceptable use, intellectual property, payments via Merchant of Record, and governing law (India).",
  },
  {
    routePath: "/privacy",
    title: "Privacy Policy — Glassbox",
    description:
      "How Glassbox handles optional account data, solve progress, and anonymous product telemetry. No third-party ad trackers and no selling of data.",
    heading: "Glassbox Privacy Policy",
    body: "What Glassbox collects (optional email account via Supabase, solve progress, anonymous product telemetry), what it does not collect (no third-party ad trackers, no selling of data), and how to request deletion.",
  },
  {
    routePath: "/refund",
    title: "Refund &amp; Cancellation Policy — Glassbox",
    description:
      "Glassbox refund policy: 14-day full refunds on Pro and Founding Member purchases, plus subscription cancellation terms.",
    heading: "Glassbox Refund &amp; Cancellation Policy",
    body: "14-day full refund policy for Glassbox Pro and Founding Member Pass purchases, how to request a refund, and subscription cancellation terms.",
  },
];

for (const lp of legalPages) {
  renderRoute({
    routePath: lp.routePath,
    title: lp.title.replace(/&amp;/g, "&"),
    description: lp.description,
    jsonLd: {
      "@context": "https://schema.org",
      "@type": "WebPage",
      name: lp.title.replace(/&amp;/g, "&"),
      description: lp.description,
      url: baseUrl + lp.routePath,
      isPartOf: { "@type": "WebSite", name: "Glassbox", url: baseUrl },
    },
    noscriptHtml: [
      "        <h1>" + lp.heading + "</h1>",
      "        <p>" + lp.body + "</p>",
      '        <p><a href="/pricing">Pricing</a> · <a href="/terms">Terms of Service</a> · <a href="/privacy">Privacy Policy</a> · <a href="/refund">Refund Policy</a></p>',
    ].join("\n"),
  });
  generated++;
}

// 7. Growth pages: /verify, /compare/arena, /compare/neuronpedia
const growthPages = [
  {
    routePath: "/profile",
    title: "Researcher Profile, Streaks & Mastery — Glassbox",
    description:
      "Track your Glassbox researcher rank, XP progression, daily streak, cloud sync status, 28-day activity heatmap, and interpretability achievements.",
    heading: "Glassbox Researcher Profile",
    body: "Your local progress: researcher rank, XP, daily streak, solved labs with shareable Proof-of-Solve receipts, track mastery, and achievements.",
  },
  {
    routePath: "/verify",
    title: "Verify a Proof-of-Solve Receipt — Glassbox Workbench",
    description:
      "Check a Glassbox Workbench Proof-of-Solve receipt. Receipts are sealed with a SHA-256 digest in the browser, so edited links are flagged as invalid. No login required.",
    heading: "Verify a Glassbox Workbench Proof-of-Solve receipt",
    body: "When you solve a Glassbox Workbench lab, the browser creates a compact receipt with the lab, tests passed, runtime, Expert Mode or hints used, solve date, and a SHA-256 fingerprint of your solution code. The receipt is sealed with a verification digest and encoded into a /verify?r=... link, which anyone can open to check it. The digest shows the receipt was issued by Glassbox and not edited; it does not identify the solver.",
  },
  {
    routePath: "/compare/arena",
    title: "Glassbox Workbench vs. ARENA 3.0 — Honest Comparison",
    description:
      "An honest side-by-side comparison of ARENA 3.0 and Glassbox Workbench, the open-source browser Pyodide coding labs for mechanistic interpretability, and when to use each.",
    heading: "Glassbox Workbench vs. ARENA 3.0",
    body: "ARENA 3.0 is a deep curriculum built around real models and longer notebook exercises. Glassbox Workbench offers short, graded, browser-based coding drills on small deterministic NumPy models with no setup. They complement each other: use ARENA for in-depth study and Glassbox Workbench for quick active recall and warm-ups. Glassbox Workbench (glassbox-psi.vercel.app) is separate from other tools named Glassbox, such as the glassbox-mech circuit discovery toolkit.",
  },
  {
    routePath: "/compare/neuronpedia",
    title: "Glassbox Workbench vs. Neuronpedia — Honest Comparison",
    description:
      "An honest side-by-side comparison of Neuronpedia and Glassbox Workbench, the open-source browser Pyodide coding labs for mechanistic interpretability, and how to use both together.",
    heading: "Glassbox Workbench vs. Neuronpedia",
    body: "Neuronpedia is an open platform for browsing, searching, and annotating SAE features on real models. Glassbox Workbench is a practice platform where you implement interpretability methods yourself on small models and get graded. Learn the mechanics in Glassbox labs, then explore real features on Neuronpedia. Glassbox Workbench (glassbox-psi.vercel.app) is separate from other tools named Glassbox, such as the glassbox-mech circuit discovery toolkit.",
  },
];

for (const gp of growthPages) {
  renderRoute({
    routePath: gp.routePath,
    title: gp.title,
    description: gp.description,
    jsonLd: {
      "@context": "https://schema.org",
      "@type": "WebPage",
      name: gp.title,
      description: gp.description,
      url: baseUrl + gp.routePath,
      isPartOf: { "@type": "WebSite", name: "Glassbox Workbench", url: baseUrl },
    },
    noscriptHtml: [
      "        <h1>" + gp.heading + "</h1>",
      "        <p>" + gp.body + "</p>",
      '        <p><a href="/workbench/01">Try Lab #01</a> · <a href="/problems">All problems</a> · <a href="/verify">Verify a receipt</a> · <a href="/compare/arena">vs. ARENA 3.0</a> · <a href="/compare/neuronpedia">vs. Neuronpedia</a></p>',
    ].join("\n"),
  });
  generated++;
}

console.log(`prerender-seo: generated ${generated} static per-route SEO HTML files in dist/`);
