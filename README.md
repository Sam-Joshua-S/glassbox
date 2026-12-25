# Glassbox

**Play it live: [https://glassbox-psi.vercel.app](https://glassbox-psi.vercel.app)**

Glassbox is a LeetCode-style browser workbench for learning mechanistic interpretability end to end. You write real Python/NumPy in an in-browser editor, run it against small deterministic models, and your solution is graded against visible and hidden test cases. Everything runs client-side: there is no backend Python runtime.

## What's inside

- **28 interactive challenges** across **7 tracks** (7-stage mastery skill tree):

  | Track | Challenges | Topics |
  | --- | --- | --- |
  | **Foundations** | #01–#04 | Residual stream decoding, logit lens, previous-token heads, direct logit attribution |
  | **Circuits** | #05–#09 | Induction heads, zero vs. mean ablation, activation patching (IOI), path patching through Q/K/V, minimal circuit recovery |
  | **Features** | #10–#13 | Linear probes, superposition in toy models, SAE reconstruction, clamping SAE features to steer |
  | **Safety** | #14–#16 | Refusal direction extraction, backdoor trigger localization, prompt-injection override detection |
  | **Tracing** | #17–#20 | JumpReLU cross-layer transcoders, Euler attribution edges, graph pruning & faithfulness, 1%-FPR deception probe monitors |
  | **Auditing** | #21–#24 | Tuned Lens & residual drift, Crosscoder base-vs-chat model diffing, ROME rank-1 MLP fact editing, LEACE linear concept erasure |
  | **Frontier** | #25–#28 | Feature absorption & splitting audits, Delphi-style auto-interp scoring, unfaithful CoT auditing, noise-injection sandbagging detection |

- **Real-World Production Bridge** (`/guide#production-bridge`):
  - **8-primitive Rosetta Stone** translating every Glassbox primitive into live-verified `TransformerLens`, `nnsight`, `SAELens`, and `circuit-tracer` code (tested on `google/gemma-3-270m`).
  - **4 End-to-End Job Playbooks** covering production model auditing, circuit tracing, concept erasure, and safety evaluation on Gemma 3, Llama 3, and Qwen.
  - **8 Field Guide Deep Dives** covering Modules 6 & 7 with exact equations, failure modes, and primary paper citations.

- **Practice & verification (v2.1)**:
  - **Expert Mode**: minimal starter code, hidden editorial, and collapsed hints.
  - **Predict Before Running**: confidence check before running on 10 flagship labs, with a Calibration Score on your profile.
  - **Weekly Challenge + Benchmarks**: weekly featured lab and runtime/metric comparison against the reference solution.
  - **Proof-of-Solve receipts** (`/verify`): shareable solve receipts for completed labs.

- **Access model**: 15 challenges are playable instantly as a guest (at least 1 in every track: #01–#07, #10, #14, #17–#20, #21, #25). The 13 advanced challenges (#08, #09, #11–#13, #15, #16, #22–#24, #26–#28) unlock for free with 1-click GitHub sign-in or email; progress syncs to the cloud for signed-in users and guest progress is kept in `localStorage`.

## Companion Notebooks

Prefer notebooks? [`notebooks/`](notebooks/) has 5 self-contained, runnable NumPy notebooks for flagship labs. Each opens with a link to its graded browser lab:

| Notebook | Graded browser lab |
| --- | --- |
| [`01_decode_residual_stream.ipynb`](notebooks/01_decode_residual_stream.ipynb) | [Lab #01 · Decode the Residual Stream](https://glassbox-psi.vercel.app/workbench/01) |
| [`05_induction_heads.ipynb`](notebooks/05_induction_heads.ipynb) | [Lab #05 · Find the Induction Head](https://glassbox-psi.vercel.app/workbench/05) |
| [`07_activation_patching_ioi.ipynb`](notebooks/07_activation_patching_ioi.ipynb) | [Lab #07 · Activation Patching (IOI Micro)](https://glassbox-psi.vercel.app/workbench/07) |
| [`19_attribution_graph_pruning.ipynb`](notebooks/19_attribution_graph_pruning.ipynb) | [Lab #19 · Attribution Graph Pruning & Faithfulness](https://glassbox-psi.vercel.app/workbench/19) |
| [`27_unfaithful_cot_audit.ipynb`](notebooks/27_unfaithful_cot_audit.ipynb) | [Lab #27 · Unfaithful Chain-of-Thought Audit](https://glassbox-psi.vercel.app/workbench/27) |

## Interactive visualizers

The workbench renders telemetry from each run in tabs below the editor:

- **Attention Heatmaps**: per-layer, per-head attention patterns over the prompt tokens.
- **Logit Lens**: the model's intermediate next-token predictions at each layer.
- **Attribution / Patching**: direct logit attribution bars and layer × head patching matrices.
- **SVG Attribution Graphs**: for the Tracing track, token → cross-layer feature and error nodes → target logit, with signed edge widths, hover path highlighting and pruned-node dimming.

## Architecture

- **Frontend**: React 18, TypeScript, Vite 6, Tailwind CSS, Lucide icons.
- **Python runtime**: [Pyodide](https://pyodide.org/) v0.26.4 with NumPy, loaded from a CDN and run inside a **Web Worker** so long-running code does not freeze the UI.
- **Model library**: `src/python/glassbox.py` defines deterministic micro-transformers, toy superposition models, pretrained SAEs, cross-layer transcoders, and Module 6/7 auditing suites with hook points and an activation cache.
- **Grader**: `src/python/grader.py` runs each submission against visible tests ("Run") and additional hidden tests ("Submit") and returns telemetry for the visualizers.
- **Accounts & progress**: Supabase Auth (GitHub OAuth, email magic link, or password) and a per-user progress table protected by row-level security. The browser only uses Supabase's public publishable key.
- **Hosting**: static build deployed to Vercel (`vercel.json` handles SPA rewrites, caching and security headers).

```
glassbox/
├── docs/                      # research notes
├── public/                    # static assets, robots.txt, sitemap.xml (34 URLs)
├── scripts/verify-sitemap.mjs # checks every challenge is listed in the sitemap
├── src/
│   ├── bridge/                # Real-World Production Bridge data, deep dives & UI
│   ├── components/            # UI components and visualizers
│   ├── config/                # public client configuration
│   ├── data/                  # challenge index and problem statements (#01–#28)
│   ├── lib/                   # auth, progress, cloud sync, telemetry
│   ├── pages/                 # landing, problems, workbench, paths, guide, pricing, profile
│   ├── python/                # glassbox.py (models) and grader.py (28 graders)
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

- Module 5 background research: [docs/industrial-interpretability-2026-research.md](docs/industrial-interpretability-2026-research.md)
- Modules 6–7 & Production Bridge end-to-end mastery research: [docs/end-to-end-mastery-research.md](docs/end-to-end-mastery-research.md)

## License

[MIT](LICENSE) © 2026 Sam Joshua S
