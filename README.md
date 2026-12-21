# Glassbox

**Play it live: [https://glassbox-psi.vercel.app](https://glassbox-psi.vercel.app)**

Glassbox is a LeetCode-style browser workbench for learning mechanistic interpretability. You write real Python/NumPy in an in-browser editor, run it against small deterministic transformer models, and your solution is graded against visible and hidden test cases. Everything runs client-side: there is no backend Python runtime.

## What's inside

- **20 interactive challenges** across **5 tracks**:

  | Track | Challenges | Topics |
  | --- | --- | --- |
  | **Foundations** | #01–#04 | Residual stream decoding, logit lens, previous-token heads, direct logit attribution |
  | **Circuits** | #05–#09 | Induction heads, zero vs. mean ablation, activation patching (IOI), path patching through Q/K/V, minimal circuit recovery |
  | **Features** | #10–#13 | Linear probes, superposition in toy models, SAE reconstruction, clamping SAE features to steer |
  | **Safety** | #14–#16 | Refusal direction extraction, backdoor trigger localization, prompt-injection override detection |
  | **Tracing** | #17–#20 | Module 5: circuit tracing and production monitors (see below) |

- **Module 5: Circuit Tracing & Production Monitors** (#17–#20), based on 2025–2026 industry techniques:
  - **#17 JumpReLU Cross-Layer Transcoder**: JumpReLU encoding, cross-layer MLP decoding, L0 sparsity, fraction of variance explained, and error-node extraction.
  - **#18 Local Replacement & Attribution Edges**: direct linear attribution edges between tokens, features, error nodes and target logits, checked against Euler's decomposition identity.
  - **#19 Attribution Graph Pruning & Faithfulness**: cumulative influence via \((I - A_{norm})^{-1}\), pruning to a minimal influential circuit, and causal verification by feature ablation.
  - **#20 Production Deception Probe Monitor**: a multi-layer ridge probe ensemble calibrated to a 1% false-positive rate on benign traffic, scored on AUROC and TPR @ 1% FPR.

- **Access model**: 13 challenges are playable instantly as a guest. The 7 advanced challenges (#08, #09, #11, #12, #13, #15, #16) unlock for free by signing in with email; progress syncs to the cloud for signed-in users and guest progress is kept in `localStorage`.

## Interactive visualizers

The workbench renders telemetry from each run in tabs below the editor:

- **Attention Heatmaps**: per-layer, per-head attention patterns over the prompt tokens.
- **Logit Lens**: the model's intermediate next-token predictions at each layer.
- **Attribution / Patching**: direct logit attribution bars and layer × head patching matrices.
- **SVG Attribution Graphs**: for the Tracing track, token → cross-layer feature and error nodes → target logit, with signed edge widths, hover path highlighting and pruned-node dimming.

## Architecture

- **Frontend**: React 18, TypeScript, Vite 6, Tailwind CSS, Lucide icons.
- **Python runtime**: [Pyodide](https://pyodide.org/) v0.26.4 with NumPy, loaded from a CDN and run inside a **Web Worker** so long-running code does not freeze the UI.
- **Model library**: `src/python/glassbox.py` defines deterministic micro-transformers, toy superposition models, pretrained SAEs and cross-layer transcoders with hook points and an activation cache.
- **Grader**: `src/python/grader.py` runs each submission against visible tests ("Run") and additional hidden tests ("Submit") and returns telemetry for the visualizers.
- **Accounts & progress**: Supabase Auth (email magic link or password) and a per-user progress table protected by row-level security. The browser only uses Supabase's public publishable key.
- **Hosting**: static build deployed to Vercel (`vercel.json` handles SPA rewrites, caching and security headers).

```
glassbox/
├── docs/                      # research notes
├── public/                    # static assets, robots.txt, sitemap.xml
├── scripts/verify-sitemap.mjs # checks every challenge is listed in the sitemap
├── src/
│   ├── components/            # UI components and visualizers
│   ├── config/                # public client configuration
│   ├── data/                  # challenge index and problem statements
│   ├── lib/                   # auth, progress, cloud sync, telemetry
│   ├── pages/                 # landing, problems, workbench, paths, guide, pricing, profile
│   ├── python/                # glassbox.py (models) and grader.py
│   └── worker/                # Pyodide Web Worker and React hook
└── index.html
```

## Local development

Requires Node.js 18+.

```bash
npm install
npm run dev             # start the Vite dev server
npm run build           # type-check (tsc) and build to dist/
npm run verify:sitemap  # assert every challenge has a /workbench/<id> sitemap entry
```

## Research

The background research behind Module 5 (cross-layer transcoders and attribution graphs, JumpReLU SAEs and Gemma Scope, deception probes and monitorability, and causal evaluation of SAEs) is in [docs/industrial-interpretability-2026-research.md](docs/industrial-interpretability-2026-research.md).

## License

[MIT](LICENSE) © 2026 Sam Joshua S
