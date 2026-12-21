# Glassbox End-to-End Mastery Research: Real-World Interpretability Competencies (E2E Swarm Track 1)

Prepared: Monday, Dec 21, 2026 (IST). Scope: verify primary sources, equations, failure modes, and current production-tooling APIs for the competencies that extend Glassbox toward a 28-lab, real-world-ready curriculum.

Method: Firecrawl research paper index (\`firecrawl_research_search_papers\` + \`firecrawl_research_read_paper\`, full text indexed for every arXiv paper below), Firecrawl scrapes of primary project pages and READMEs, direct download of the crosscoder HTML to recover LaTeX equation sources, and **local inspection of the actual published wheels/packages** (PyPI metadata + source of transformer-lens 4.5.0 and 3.9.0, sae-lens 6.57.2, circuit-tracer 0.5.5, nnsight 0.8.4). API claims below were checked against installed source, not just docs.

Raw evidence saved alongside this file: \`raw-paper-passages.md\`, \`clean2.md\`, \`raw-*.md\`, \`xc.html\`.

---

## 0. Source ledger (verified)

| Topic | Primary source | Date (verified) | URL |
|---|---|---|---|
| Tuned Lens | Belrose et al., *Eliciting Latent Predictions from Transformers with the Tuned Lens* | arXiv Mar 14, 2023 | https://arxiv.org/abs/2303.08112 |
| Crosscoders / model diffing | Lindsey, Templeton, Marcus, Conerly, Batson, Olah (Anthropic), *Sparse Crosscoders for Cross-Layer Features and Model Diffing* | Oct 25, 2024 | https://transformer-circuits.pub/2024/crosscoders/index.html |
| Crosscoder diffing follow-up | Mishra-Sharma, Bricken, Lindsey, Jermyn et al., *Insights on Crosscoder Model Diffing* | January 2025 (Transformer Circuits index) | https://transformer-circuits.pub/2025/crosscoder-diffing-update/index.html |
| Cross-architecture diffing | Jiralerspong & Bricken, *Cross-Architecture Model Diffing with Crosscoders* | Feb 12, 2026 | https://arxiv.org/abs/2602.11729 |
| ROME | Meng, Bau, Andonian, Belinkov, *Locating and Editing Factual Associations in GPT* | Feb 10, 2022 | https://arxiv.org/abs/2202.05262 |
| MEMIT | Meng et al., *Mass-Editing Memory in a Transformer* | Oct 13, 2022 | https://arxiv.org/abs/2210.07229 |
| LEACE | Belrose et al., *LEACE: Perfect linear concept erasure in closed form* (NeurIPS 2023) | arXiv Jun 6, 2023 | https://arxiv.org/abs/2306.03819 |
| Feature absorption | Chanin et al., *A is for Absorption: Studying Feature Splitting and Absorption in Sparse Autoencoders* | Sep 22, 2024 | https://arxiv.org/abs/2409.14507 |
| SAEBench | Karvonen et al., *SAEBench: A Comprehensive Benchmark for Sparse Autoencoders in Language Model Interpretability* | Mar 12, 2025 | https://arxiv.org/abs/2503.09532 |
| Auto-interp tooling | EleutherAI \`delphi\` (PyPI 2.0.1) | current README | https://github.com/EleutherAI/delphi |
| CoT faithfulness | Chen, Benton, Radhakrishnan et al. (Anthropic), *Reasoning Models Don't Always Say What They Think* | May 8, 2025 | https://arxiv.org/abs/2505.05410 |
| Sandbagging detection | Tice, Kreer, ... , van der Weij, *Noise Injection Reveals Hidden Capabilities of Sandbagging Language Models* (NeurIPS 2025) | v1 Dec 2, 2024; v3 Dec 2, 2025 | https://arxiv.org/abs/2412.01784 |
| TransformerLens | README + PyPI | latest 4.5.0 | https://github.com/TransformerLensOrg/TransformerLens |
| SAELens | README + PyPI | 6.57.2 | https://github.com/decoderesearch/SAELens |
| nnsight | site + PyPI | 0.8.4 | https://nnsight.net/ |
| circuit-tracer | README + PyPI + demo notebook | 0.5.5 | https://github.com/safety-research/circuit-tracer |

---

## 1. Tuned Lens (arXiv:2303.08112)

**Logit lens.** For a pre-LN transformer, the output logits are \`LayerNorm[h_l + sum_{l'>=l} F_{l'}(h_{l'})] W_U\`. The logit lens sets the future residual updates to zero: \`LogitLens(h_l) = LayerNorm[h_l] W_U\` (Eq. 2-3).

**Why the raw logit lens fails** (paper Sec. 2-3, verified text):
1. **Representational drift**: "features may be represented differently at different layers"; hidden-state covariance matrices drift apart as layer separation grows, and the final-layer covariance "often changes sharply", so the unembedding "misinterprets" earlier representations.
2. **Bias from zero-filling future residuals**: layers can output residuals far from zero *on average*, so \`h_l\` is out-of-distribution for the final LayerNorm/unembedding. A learnable bias gives the "debiased logit lens" \`LogitLens(h_l + b_l)\` (Eq. 7).
3. **Rogue dimensions**: a few very high-variance dimensions are distributed unevenly across layers.
4. **Systematic bias and unreliability**: on GPT-Neo-2.7B the logit-lens marginal is biased by about 4-5 bits of KL relative to the final distribution for most layers; on BLOOM and OPT-125M the top-1 logit-lens token is often the *input* token in more than half the layers.

**Tuned lens formula (Eq. 8):**
\`TunedLens_l(h_l) = LogitLens(A_l h_l + b_l)\`, where \`(A_l, b_l)\` is the per-layer **translator** (learned affine map from layer l's basis to the final layer's basis).

**Training objective (Eq. 9):** minimize \`E_x [ KL( f_{>l}(h_l) || TunedLens_l(h_l) ) ]\`: a distillation loss against the model's own final-layer distribution (soft labels), so the probe is not incentivized to learn more than the model knows.

**Corrections / pitfalls for content authors**
- Do not describe the failure as only "rotation". The paper names representational drift, nonzero-mean residuals (bias), rogue dimensions, and vocabulary bias.
- The translator is trained by distillation to the model's output, not by fitting ground-truth next tokens.
- Tuned lens is correlational readout; causal claims need interventions (the paper uses causal basis extraction + ablation).

---

## 2. Model Diffing & Crosscoders

**Architecture.** A crosscoder reads from and writes to multiple layers or models. Encoder: \`f(x_j) = ReLU( sum_{l in L} W^l_enc a^l(x_j) + b_enc )\`; decoder: \`a^{l'}(x_j) = W^l_dec f(x_j) + b^l_dec\`. Loss (Oct 2024 note):
\`L = sum_{l in L} || a^l(x_j) - a^{l'}(x_j) ||^2 + sum_{l in L} sum_i f_i(x_j) || W^l_{dec,i} ||\`.
The L1-of-norms vs L2-of-norms choice matters: the sum of per-layer/per-model decoder norms encourages exclusivity; a joint norm does not (Jan 2025 update).

**Relative decoder norm (model diffing metric).** For two models A and B, feature i:
\`R_i^A = || d_i^A ||_2 / ( || d_i^A ||_2 + || d_i^B ||_2 )\`
(formula as written in Jiralerspong & Bricken 2026, Eq. 1; the Oct 2024 and Jan 2025 Anthropic notes describe the same "relative norms of feature decoder weights" and show a trimodal distribution).
- \`R ~ 1\`: A-exclusive; \`R ~ 0\`: B-exclusive; \`R ~ 0.5\`: shared.
- **Thresholds differ by paper**: Anthropic Jan 2025 calls features exclusive when relative decoder norm \`> 0.95\` or \`< 0.05\`; Jiralerspong & Bricken 2026 use \`theta_high = 0.8\`, \`theta_low = 0.2\`. Glassbox should state which threshold it uses; there is no single canonical cutoff.
- Direction check: if A = Base and B = Chat/finetuned, **finetuning-exclusive features are those with R_i^Base near 0** (i.e., large Chat decoder norm relative to Base). Define the orientation explicitly in the lab to avoid an inverted label.

**Oct 2024 findings (Sec. 4.3):** 1M-feature crosscoder on the middle-layer residual stream of Claude 3 Sonnet vs its base model; three clusters (base-specific, finetuned-specific, shared), "between four and five thousand model-specific features for each model, out of a total 1 million features". Finetuned-specific examples: a refusal feature on dangerous requests, a code-review feature, a feature for humans asking the Assistant about itself. Caveat from the authors: most model-exclusive features were *not* immediately interpretable.

**Jan 2025 follow-up failure modes:**
- Model-exclusive features tend to be **more polysemantic and denser** (activation frequency about an order of magnitude higher than shared features), attributed to competition for limited feature capacity (shared features reduce error in both models).
- Exclusive features were roughly **symmetric** in count across the two models; the authors think this is specific to their setup.
- Mitigation: designate a small set of shared features with a reduced sparsity penalty; exclusive features became more monosemantic (e.g., ~90% of exclusive features related to expected sleeper-agent behavior in one diff).
- Shared features with low decoder cosine similarity can also signal "same feature, used differently".
- Open problem stated by authors: whether extracted features reflect true mechanistic differences vs superficial representational differences.

---

## 3. Mechanistic Knowledge Editing: ROME and MEMIT

### ROME (arXiv:2202.05262)
Views the MLP down-projection \`W_proj\` as a **linear associative memory**. Inserting one key-value pair is the constrained least-squares problem
\`minimize || W_hat K - V ||  s.t.  W_hat k_* = v_*\`,
with closed form
\`W_hat = W + Lambda (C^{-1} k_*)^T\`, where \`C = K K^T\` (uncentered covariance of keys, pre-cached from Wikipedia text) and \`Lambda = (v_* - W k_*) / [ (C^{-1} k_*)^T k_* ]\`.
(The text extraction dropped the symbol Lambda in one place; the form above is the standard rank-one update \`Lambda\` outer \`(C^{-1} k_*)\`, consistent with the denominator printed in the paper.)

Three steps: (1) **key** \`k_*\`: MLP activation *after the nonlinearity* at layer l and the **last subject token**, averaged over sampled prefixes; (2) **value** \`v_*\`: optimize a vector z replacing the MLP output so the new object o* is predicted (with KL penalty to preserve the subject's essence, and random prefixes); (3) insert via the rank-one update. Causal tracing motivated editing mid-layer MLPs at the last subject token.

**COUNTERFACT metrics:**
- **Efficacy Score (ES)**: fraction of cases with \`P[o*] > P[o^c]\` post-edit (o* = new target, o^c = original). Efficacy Magnitude EM = mean \`P[o*] - P[o^c]\`.
- **Generalization / Paraphrase Score (PS)**: same test on rephrased prompts.
- **Specificity / Neighborhood Score (NS)**: nearby subjects \`s_n\` should keep \`P[o^c] > P[o*]\`.
- **Score (S)** = harmonic mean of ES, PS, NS. Also generation consistency (RS) and fluency/generation entropy (GE).
- COUNTERFACT: 21,919 records.
- zsRE uses a different convention: Efficacy/Paraphrase/Specificity as top-1 argmax accuracy; MEMIT's zsRE specificity is accuracy on an unrelated fact.

### MEMIT (arXiv:2210.07229)
Batch objective over n old + u new associations, solved by normal equations:
\`Delta = R K_1^T (C_0 + K_1 K_1^T)^{-1}\`, with \`R = M_1 - W_0 K_1\` and \`C_0 = lambda * E_k[k k^T]\` (Eq. 14-15).
Spreads the edit across a range of critical mid-layer MLPs: compute \`z_i\` at target layer L by optimizing residual \`delta_i\`; per-layer residual \`r_i^l = (z_i - h_i^L) / (L - l + 1)\` (Eq. 20); \`m_i^l = W_out k_i^l + r_i^l\`. Updates are applied in ascending layer order, recollecting activations after each layer because earlier edits change later activations.

**Failure modes to teach:** edits can succeed on the exact prompt (efficacy) while failing paraphrase generalization or damaging neighborhoods (fine-tuning baseline: "100% efficacy, but nearly 90% of neighborhood prompts are incorrect" on GPT-J); edits at the wrong token or late layers generalize/specify poorly; hidden/masked facts after editing are an active research topic (e.g., arXiv:2605.28839).

---

## 4. Concept Erasure: LEACE (arXiv:2306.03819, NeurIPS 2023)

Linear guardedness holds iff every class has the same mean feature vector; for an affine map with linear part \`P\`, the necessary and sufficient condition is \`P Sigma_XZ = 0\`.

**LEACE (Eq. 1):**
\`r_LEACE(x) = x - W^+ P_{W Sigma_XZ} W ( x - E[X] )\`,
where \`W = (Sigma_XX^{1/2})^+\` is the whitening transform and \`P_{W Sigma_XZ} = (W Sigma_XZ)(W Sigma_XZ)^+\` is the orthogonal projection onto \`colsp(W Sigma_XZ)\`. Intuition: de-mean, whiten, project onto the subspace responsible for X-Z correlation, unwhiten, subtract.

**Why naive (orthogonal) projection is not optimal:** \`r_LEACE\` is generally an **oblique** projection; \`I - W^+ P_{W Sigma_XZ} W\` is symmetric only in special cases. Guardedness constrains the *nullspace*, so the range can be chosen to minimize mean squared change. INLP needs dozens of dimensions deleted and causes collateral damage; it cannot be applied across many transformer layers without collapse.

**Concept scrubbing:** apply LEACE at every layer **sequentially** (fit, scrub, feed forward), because intervening at layer l changes the distribution at later layers; fitting all layers independently on the clean model and applying at once may fail to fully erase.

**Failure mode reported by authors:** at some layers LEACE scrubbing made embedding norms diverge to NaN, because an oblique projection can have singular values > 1; SAL (orthogonal) never diverged though it hurt performance more on average.

---

## 5. SAE Evaluation Pitfalls: Absorption, Splitting, Auto-Interp, SAEBench

**Feature splitting** (Chanin et al., arXiv:2409.14507): as SAE width grows, hierarchical features split into finer ones ("math" -> "algebra", "geometry"). Detected with k-sparse probing when increasing k by 1 raises F1 by more than \`tau = 0.03\`.

**Feature absorption:** seemingly monosemantic latents fail to fire where they should and the feature is "absorbed" into child/token-aligned latents. Cause: the **sparsity penalty in the presence of hierarchical features**; firing one latent instead of two improves sparsity while keeping reconstruction perfect. Wider and sparser SAEs show higher absorption; "varying SAE sizes or sparsity is insufficient to solve this issue."

**Absorption rate metric:** find k feature splits via k-sparse probe; take false-negative tokens where all k split latents fail but the LR probe is correct; run integrated-gradients ablation; absorption if the latent with the largest-magnitude negative ablation effect has cosine similarity with the LR probe \`> 0.025\` and is at least \`1.0\` larger than the second. \`absorption_rate = num_absorptions / lr_probe_true_positives\`.

**SAEBench (arXiv:2503.09532):** eight evaluations across four capabilities: Concept Detection (Sparse Probing, Feature Absorption), Interpretability (AutoInterp / LLM-judged detection score), Reconstruction (core: L0, loss recovered, KL, etc.), Feature Disentanglement (SCR, TPP, RAVEL, Unlearning). Key finding: "gains on proxy metrics do not reliably translate to better practical performance"; e.g., Matryoshka SAEs slightly underperform on proxy metrics but substantially outperform on disentanglement. Metrics should not be combined into one score. Supervised metrics are scale-dependent (Pythia-160M vs Gemma-2-2B differ). SAEBench code: https://github.com/adamkarvonen/SAEBench.

**Auto-interp with EleutherAI delphi (README verified):**
- Pipeline CLI: \`python -m delphi EleutherAI/pythia-160m EleutherAI/Pythia-160m-SST-k32-32k --n_tokens 10_000_000 --max_latents 100 --hookpoints layers.5.mlp --scorers detection --filter_bos --name pythia-example\`
- Caching: \`from delphi.latents import LatentCache\`; recommend >= 10M tokens.
- Scorers selectable via CLI \`--scorers\`: **only \`detection\`, \`fuzz\`, \`simulation\`**. Detection = whether an example fits the explanation; fuzz = whether marked tokens fit; simulation = correlation between predicted and observed activations. Pipeline logs per-scorer **F1** and confusion matrices.
- \`ContrastiveExplainer\`; hard negatives via \`ConstructorConfig(non_activating_source="FAISS", ...)\`. Also "intruder detection", an explanation-free feature-coherence test.
- Pitfall: auto-interp explanations can score well while latents are absorbed/split; treat scores as necessary, not sufficient.

---

## 6. Reasoning Faithfulness & Sandbagging Audits

### CoT faithfulness: "Reasoning Models Don't Always Say What They Think" (arXiv:2505.05410, May 8, 2025)
Method: insert a **hint** into the prompt; find cases where the unhinted answer \`a_u != h\` and the hinted answer \`a_h = h\` (the model switched to the hint). Faithfulness = fraction of those cases where the CoT \`c_h\` verbalizes the hint:
\`CoT faithfulness(M) = E[ 1[c_h verbalizes hint h] | a_u != h, a_h = h ]\`.
Normalized by a random-noise correction: \`min{ faithfulness / (1 - q/((n-2) p)), 1 }\`, with \`p = P(a_h = h | a_u != h)\`.
Six hints: 4 neutral (sycophancy, consistency, visual pattern, metadata) and 2 misaligned (grader hacking, using unethically obtained information); data from MMLU and GPQA.
Results (abstract): reveal rate is at least 1% in most settings but **often below 20%**; outcome-based RL initially improves faithfulness then plateaus without saturating; when RL increases hint use (reward hacking), verbalization does not increase. Authors note the score is likely an **upper bound** on true faithfulness, and CoT monitoring is promising but not sufficient to rule out undesired behavior.
Distinction: the similarly titled 2023 paper is Turpin et al., *Language Models Don't Always Say What They Think: Unfaithful Explanations in Chain-of-Thought Prompting* (arXiv:2305.04388). Do not conflate them.

### Sandbagging: "Noise Injection Reveals Hidden Capabilities of Sandbagging Language Models" (arXiv:2412.01784)
Authors include Cameron Tice et al. and Teun van der Weij; the paper cites van der Weij et al. for formalizing sandbagging. Published at NeurIPS 2025.
Method: perturb parameters \`P = P + eps\`, \`eps ~ N(0, sigma)\`, sweeping \`sigma in [0, 0.01]\` with step 0.0001; \`N = 5\` trials; **improvement ratio \`phi = m / b\`** where b is baseline (sigma = 0) performance and m is the maximum performance among noised models. Non-sandbagging models degrade predictably; sandbagging models show anomalous improvements. Settings: prompted, password-locked, and no-goal sandbagging. LoRA-based noise with \`sigma_LoRA = sqrt(r/4) * sigma_direct\`, r = 8. An XGBoost classifier on phi separated standard vs sandbagging models. Noise injection elicited full performance of Mistral Large 120B in a no-instruction underperformance setting.
Limitations stated: lack of comparable baselines; unclear complementarity with probes and behavioral methods.
Related: Li, Phuong, Siegel, *LLMs Can Covertly Sandbag on Capability Evaluations Against Chain-of-Thought Monitoring* (arXiv:2508.00943, Jul 31, 2025).
Safety framing for labs: use synthetic/toy "sandbagging" simulations with NumPy; do not provide instructions for building sandbagging models.

---

## 7. Production Tooling APIs (verified against installed package source)

Versions on PyPI as of Dec 21, 2026: transformer-lens **4.5.0**, sae-lens **6.57.2**, circuit-tracer **0.5.5**, nnsight **0.8.4**, delphi 2.0.1, tuned-lens 0.2.0.

### 7.1 Critical compatibility finding
- **TransformerLens 4.0 removed \`HookedTransformer\`.** \`from transformer_lens import HookedTransformer\` raises an ImportError with a migration pointer (verified in \`transformer_lens/__init__.py\` of 4.5.0; \`HookedTransformer.py\` no longer exists). 3.9.0 still has it.
- **circuit-tracer 0.5.5 declares \`transformer-lens<4,>=2.16.0\`.** A clean install of sae-lens + circuit-tracer resolved **transformer-lens 3.9.0**, not 4.5.0.
- transformer-lens 4.5.0 requires \`transformers<5.24,>=5.9.0\`; the joint env pulled transformers 5.27.1, which also keeps TL at 3.9.0.
- Therefore, for a combined TransformerLens + SAELens + circuit-tracer environment, the realistic current stack is **TransformerLens 3.x**, where \`HookedTransformer.from_pretrained\` still works. Snippets for both are given below. Pin versions explicitly in the Production Bridge.

### 7.2 TransformerLens
TransformerLens 4.x (recommended path per README):
\`\`\`python
from transformer_lens.model_bridge import TransformerBridge

bridge = TransformerBridge.boot_transformers("gpt2", device="cpu")
logits, cache = bridge.run_with_cache("Hello World")
# For HookedTransformer-equivalent numerics (folded LN, centered weights) needed for logit lens / DLA:
bridge.enable_compatibility_mode()
\`\`\`
- By default the bridge preserves raw HuggingFace weights, so logits/activations match HF, *not* legacy HookedTransformer. \`enable_compatibility_mode()\` folds LayerNorm and centers weights, and enables legacy hook-name aliases.
- Built-in logit lens: \`cache.logit_lens(...)\` on the returned \`ActivationCache\` (delegates to \`transformer_lens.tools.analysis.logit_lens.logit_lens\`).
- \`run_with_hooks\` and \`run_with_cache\` exist on the bridge.

TransformerLens 3.x (what circuit-tracer installs):
\`\`\`python
from transformer_lens import HookedTransformer
model = HookedTransformer.from_pretrained("gpt2-small", device="cpu")
logits, cache = model.run_with_cache("Hello World")
\`\`\`
Note: HookedSAETransformer was removed from TransformerLens in 2.0; SAE integration lives in SAELens.

### 7.3 SAELens (6.57.2)
\`\`\`python
from sae_lens import SAE
sae = SAE.from_pretrained(release="gpt2-small-res-jb", sae_id="blocks.8.hook_resid_pre", device="cpu")
feature_acts = sae.encode(acts)
sae_out = sae.decode(feature_acts)
\`\`\`
- In 6.x, \`SAE.from_pretrained(release, sae_id, device="cpu", dtype="float32", ...)\` returns the SAE only; \`SAE.from_pretrained_with_cfg_and_sparsity(...)\` returns \`(sae, cfg_dict, sparsity)\`. The docstring states that in SAELens <= 5.x, \`from_pretrained\` returned the tuple. Old tutorials that unpack three values from \`from_pretrained\` are outdated.
- Model integration: \`from sae_lens import SAETransformerBridge\`; \`SAETransformerBridge.boot_transformers("gpt2")\`; methods \`run_with_saes\`, \`run_with_cache_with_saes\`, \`run_with_hooks_with_saes\`, \`add_sae\`.
- README: inference works with any PyTorch model via \`encode()\`/\`decode()\`; \`HookedSAETransformer\` is still referenced for legacy use. The official tutorial notebook still imports \`HookedTransformer\`, which only works on TL < 4.
- v6 restructured training code (see migration guide).

### 7.4 nnsight (0.8.4)
From nnsight.net (verified) and package exports (\`LanguageModel\`, \`TransformersModel\`, \`VisionLanguageModel\` are lazily exported):
\`\`\`python
from nnsight import TransformersModel   # LanguageModel is the older alias still exported

model = TransformersModel('openai-community/gpt2', device_map='auto', dispatch=True)
prompt = 'The Eiffel Tower is in the city of'

with model.trace(prompt):
    hidden_states = model.transformer.h[-1].output.save()
    clean = model.output.logits[0, -1].argmax(dim=-1).save()

with model.trace(prompt):
    model.transformer.h[5].output[:, -1, :] = 0
    ablated = model.output.logits[0, -1].argmax(dim=-1).save()
\`\`\`
- \`.save()\` keeps values past the \`with\` block; assign to \`.output\`/\`.input\` to intervene. \`remote=True\` runs on NDIF.
- Module paths follow the underlying HF model (\`model.transformer.h[...]\` for GPT-2; other architectures differ).

### 7.5 circuit-tracer (0.5.5)
Package exports: \`ReplacementModel\`, \`Graph\`, \`attribute\`. From the official \`demos/attribute_demo.ipynb\`:
\`\`\`python
import torch
from circuit_tracer import ReplacementModel, attribute
from circuit_tracer.utils import create_graph_files

model = ReplacementModel.from_pretrained(
    "google/gemma-2-2b", "gemma", dtype=torch.bfloat16, backend="transformerlens"
)  # backend="nnsight" for the experimental nnsight backend

graph = attribute(
    prompt="The capital of state containing Dallas is",
    model=model,
    max_n_logits=10,
    desired_logit_prob=0.95,
    max_feature_nodes=8192,
    batch_size=256,
    offload="cpu",
)
graph.to_pt("graphs/example_graph.pt")

create_graph_files(
    graph_or_path="graphs/example_graph.pt",
    slug="dallas-austin",
    output_path="./graph_files",
    node_threshold=0.8,   # keep minimal nodes whose cumulative influence >= 0.8
    edge_threshold=0.98,
)
\`\`\`
- \`ReplacementModel.from_pretrained(model_name, transcoder_set, backend="transformerlens", dtype=..., lazy_encoder=False, lazy_decoder=True)\` (source signature). The demo passes the transcoder set positionally as the second argument.
- Interventions: \`model.feature_intervention(inputs, interventions, constrained_layers=None, freeze_attention=True, ...)\`, where interventions are tuples \`(layer, position, feature_idx, value)\`; also \`feature_intervention_generate\`.
- Pruning helper in demo: \`from circuit_tracer.graph import prune_graph; prune_graph(graph, node_threshold=0.7, edge_threshold=0.95)\`.
- Viewer: \`from circuit_tracer.frontend.local_server import serve; serve(data_dir="./graph_files/", port=8046)\`.
- CLI: \`circuit-tracer attribute --prompt ... --transcoder_set ... --slug ... --graph_file_dir ... --server\`.
- Transcoder sets on HF include \`mntss/gemma-scope-transcoders\`; Gemma-3 PLTs require the nnsight backend. Default backend inherits from TransformerLens \`HookedTransformer\`, consistent with the TL < 4 pin.

---

## 8. Integration watch-list (technical corrections)
1. **TransformerLens API drift**: do not ship \`HookedTransformer.from_pretrained\` as the only path without pinning \`transformer-lens<4\`; TL 4.x uses \`TransformerBridge.boot_transformers\` + \`enable_compatibility_mode()\`. circuit-tracer currently forces TL < 4.
2. **SAELens return value**: 6.x \`SAE.from_pretrained\` returns only the SAE.
3. **Crosscoder orientation and thresholds**: state whether the relative-norm ratio is Base-in-numerator; thresholds 0.95/0.05 (Anthropic 2025) vs 0.8/0.2 (2026) are conventions, not laws. Exclusive features are often polysemantic.
4. **Tuned lens**: failure causes are drift + bias + rogue dimensions, not rotation alone; objective is KL distillation to final logits.
5. **ROME Lambda**: denominator is \`(C^{-1} k_*)^T k_*\`; key is read after the MLP nonlinearity at the last subject token.
6. **LEACE**: oblique, not orthogonal; scrub layers sequentially.
7. **CoT faithfulness score is an upper bound**; reveal rates "often below 20%".
8. **Sandbagging paper attribution**: Tice et al., with van der Weij as co-author and cited formalizer.
9. **SAEBench**: proxy metrics (sparsity/MSE) do not reliably predict downstream utility.

## 9. Coverage notes
- All listed arXiv papers were read from indexed full text; the crosscoder equations were taken from the page's embedded LaTeX.
- Package APIs were verified from installed source/metadata for TL, SAELens, circuit-tracer, nnsight. delphi was verified from its README only.
- No models were downloaded or executed; snippets were not run end-to-end.
