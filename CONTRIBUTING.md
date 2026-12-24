# Contributing to Glassbox Workbench

Thanks for helping build **Glassbox Workbench**, an open-source (MIT) set of browser-based mechanistic interpretability coding labs: https://glassbox-psi.vercel.app

Anyone can propose a new lab, fix a grader, improve a hint ladder, or sharpen the Field Guide through a GitHub pull request. No permission or account setup is needed beyond a GitHub account.

> Name note: Glassbox Workbench (this repository, `Sam-Joshua-S/glassbox`) is separate from other projects named Glassbox, such as the `glassbox-mech` circuit discovery toolkit.

## Ways to contribute

- **Add a new lab** (a technique, a failure mode, or an auditing task that a learner should be able to implement).
- **Fix or strengthen a grader** (wrong tolerance, a test that passes for the wrong reason, an unclear failure message).
- **Improve explanations**: descriptions, hint ladders, takeaways, examples.
- **Report a bug** with the lab number, your code, and what you expected: https://github.com/Sam-Joshua-S/glassbox/issues

If you plan a large new lab, opening an issue first to describe the technique and the grading idea helps avoid duplicated work.

## Hard constraint: NumPy-only Pyodide

Every lab runs **client-side** in [Pyodide](https://pyodide.org/) v0.26.4 inside a Web Worker.

- Use **Python + NumPy only**. No PyTorch, TransformerLens, nnsight, scipy, or network/file access.
- Models and datasets live in `src/python/glassbox.py` (deterministic micro-transformers, toy superposition models, SAEs, cross-layer transcoders, auditing suites) with a TransformerLens-style `run_with_cache` / hook API.
- Keep labs fast: grading has a ~12 second execution timeout in the browser. Prefer small tensors and fixed seeds.
- Determinism matters: a correct solution must pass every time, on every machine.

## Where things live

```
src/
├── data/
│   ├── problemIndex.ts     # lightweight catalog: id, title, track, difficulty, tier, xpReward, concept, graderSummary
│   └── problemDetails.ts   # description, signature, modelCard, examples, hints, hintLadder, starterCode, referenceSolution
├── python/
│   ├── glassbox.py         # deterministic models and datasets
│   └── grader.py           # per-lab graders (_grade_XX) registered in GRADERS
├── pages/WorkbenchPage.tsx # editor, tests, visualizers
└── lib/                    # progress, telemetry, proof-of-solve receipts
public/sitemap.xml          # add /workbench/<id> when adding a lab (see note below)
```

Lab IDs are two-digit strings (`"01"` … `"28"`). The workbench route and Vercel rewrite currently accept `01`–`28`, so a new lab (`"29"`) also needs `vercel.json` and the sitemap updated; mention this in your PR and a maintainer can help.

## Adding a new lab: checklist

1. **Catalog entry** in `src/data/problemIndex.ts`:
   ```ts
   {
     id: "29",
     title: "Short, specific title",
     track: "Foundations" | "Circuits" | "Features" | "Safety" | "Tracing" | "Auditing" | "Frontier",
     difficulty: "Easy" | "Medium" | "Hard",
     tier: "free" | "pro",   // "free" = playable as a guest; "pro" = unlocks free with an account
     xpReward: 100,
     concept: "One-line concept",
     graderSummary: "What the grader checks, in one line",
   }
   ```
2. **Lab content** in `src/data/problemDetails.ts` under the same id: `description`, `takeaway`, `signature`, `modelCard`, `examples`, `hints`, `hintLadder` (tiers 1–3: Intuition Nudge, Formula & API, Code Skeleton), `starterCode` (raises `NotImplementedError`), and `referenceSolution`.
3. **Model or dataset** in `src/python/glassbox.py` if the lab needs a new one. Make it deterministic.
4. **Grader** in `src/python/grader.py`:
   - Write `_grade_XX(ns, include_hidden)` that pulls the learner's function out of `ns` (raise `NameError` with the expected signature if missing) and returns `(tests, telemetry)`.
   - Build each test with `_make_test(name, scope, passed, message)`, where `scope` is `"visible"` or `"hidden"`.
   - Register it: `GRADERS["XX"] = _grade_XX`.
5. **Sitemap**: add `https://glassbox-psi.vercel.app/workbench/XX` to `public/sitemap.xml`.

### Visible + hidden test spec (anti-cheat)

- **Visible tests** run on **Run**. They show the learner whether the basic behaviour works, with helpful messages.
- **Hidden tests** run on **Submit** (and automatically when every visible test passes). They must catch solutions that hard-code the visible answers:
  - different inputs, prompts, seeds, or model instances;
  - edge cases (numerical stability, empty or degenerate inputs, ties);
  - checks that the computation is actually causal/mechanistic where relevant (for example, comparing against a recomputed reference rather than a constant).
- Compare floats with explicit tolerances (for example `np.allclose(..., atol=1e-4)`) and state the tolerance in the message.
- Failure messages should say what differed, without revealing hidden inputs verbatim.

## Verify locally

Requires Node.js 18+ and Python 3 with NumPy.

```bash
npm install
npx tsc --noEmit
npm run build
npm run verify:sitemap
```

Call the grader on your lab's reference solution and starter code:

```bash
cd src/python
python3 -c '
import json, grader
ref = """
import numpy as np

def decode_residual(model, resid_vec, top_k=5):
    logits = model.unembed(resid_vec)
    shifted = logits - np.max(logits)
    probs = np.exp(shifted) / np.sum(np.exp(shifted))
    top_ids = np.argsort(-probs)[:top_k]
    return [(model.id_to_token[int(i)], float(probs[i])) for i in top_ids]
"""
out = json.loads(grader.run_submission("01", ref, "submit"))
print("passed:", out["passed"], [(t["name"], t["scope"], t["passed"]) for t in out["tests"]])
'
```

Before opening a PR, confirm for your lab:

- the **reference solution passes** every visible and hidden test (`"submit"` mode);
- the **starter code fails** (`"submit"` mode);
- a hard-coded answer to the visible tests **fails** at least one hidden test.

Then run the lab in the browser with `npm run dev` and check the visualizers still render.

## Pull request guidelines

- Keep each PR focused (one lab or one fix).
- Describe the technique, the paper or source it is based on, and what each hidden test is meant to catch.
- Do not include secrets, API keys, or personal data.
- By contributing, you agree that your contribution is licensed under the repository's [MIT License](LICENSE).

## Attribution

Merged lab contributions are credited to their authors in the repository history, and your GitHub handle stays on the commit. If you would like a different credit name, say so in the PR.
