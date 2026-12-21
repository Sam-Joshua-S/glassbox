/**
 * Glassbox Real-World Production Bridge — data layer
 *
 * "From Glassbox to Real Frontier Models": Rosetta Stone + 4 end-to-end job playbooks.
 *
 * API verification (Dec 21, 2026, CPU, on this box):
 *   - transformer-lens 3.9.0, sae-lens 6.57.2, circuit-tracer 0.5.5, nnsight 0.8.4,
 *     tuned-lens 0.2.0, concept-erasure 0.2.4 (torch 2.9.1, transformers 5.27.1)
 *   - Executed on google/gemma-3-270m: HookedTransformer.run_with_cache, logit lens via
 *     cache.accumulated_resid + apply_ln_to_stack, DLA via stack_head_results + logit_attrs,
 *     patching.get_act_patch_attn_head_out_all_pos, run_with_hooks steering,
 *     SAE.from_pretrained("gemma-scope-2-270m-pt-res", "layer_12_width_16k_l0_medium"),
 *     HookedSAETransformer.run_with_cache_with_saes(use_error_term=True),
 *     ReplacementModel.from_pretrained + attribute + Graph.from_pt + create_graph_files +
 *     feature_intervention, nnsight LanguageModel.trace read/patch, LeaceEraser.fit.
 *   - circuit-tracer 0.5.5 requires transformer-lens<4,>=2.16.0; TransformerLens 4.x removed
 *     HookedTransformer in favour of TransformerBridge.boot_transformers.
 */

export type BridgeLibrary = "TransformerLens" | "nnsight" | "SAELens" | "circuit-tracer";

export const BRIDGE_LIBRARIES: BridgeLibrary[] = [
  "TransformerLens",
  "nnsight",
  "SAELens",
  "circuit-tracer",
];

export const BRIDGE_ENV_SETUP = String.raw`# One environment for all four libraries (verified Dec 21, 2026)
python -m venv .venv && source .venv/bin/activate
pip install "transformer-lens<4,>=2.16.0" "sae-lens>=6,<7" "circuit-tracer==0.5.5" "nnsight>=0.8,<0.9"
pip install tuned-lens scikit-learn concept-erasure   # Tuned Lens, probes, LEACE

# Why pin transformer-lens<4?
#   circuit-tracer 0.5.5 declares transformer-lens<4,>=2.16.0, and HookedTransformer /
#   HookedSAETransformer still exist in 3.x.
# TransformerLens 4.x (currently 4.5.0) removed HookedTransformer:
#   from transformer_lens.model_bridge import TransformerBridge
#   model = TransformerBridge.boot_transformers("google/gemma-3-270m", device="cpu")
#   model.enable_compatibility_mode()   # fold LN + center weights, legacy hook names
#   logits, cache = model.run_with_cache("The capital of France is")`;

export interface LibraryCall {
  library: BridgeLibrary;
  code: string;
  note?: string;
}

export interface RosettaRow {
  id: string;
  glassboxPrimitive: string;
  glassboxLabs: string[];
  realWorldMeaning: string;
  calls: LibraryCall[];
}

export const ROSETTA_STONE: RosettaRow[] = [
  {
    id: "run-with-cache",
    glassboxPrimitive: "model.run_with_cache(tokens)",
    glassboxLabs: ["01", "02", "03"],
    realWorldMeaning:
      "Run a forward pass and record every hooked activation (residual stream, attention patterns, head outputs, MLP outputs) for later inspection.",
    calls: [
      {
        library: "TransformerLens",
        code: String.raw`from transformer_lens import HookedTransformer

model = HookedTransformer.from_pretrained("google/gemma-3-270m", device="cpu")
logits, cache = model.run_with_cache("The capital of France is")

resid = cache["blocks.12.hook_resid_post"]      # [batch, pos, d_model]
pattern = cache["blocks.5.attn.hook_pattern"]   # [batch, head, q_pos, k_pos]`,
        note: "Verified on Gemma 3 270M (TL 3.9.0). On TL 4.x use TransformerBridge.boot_transformers(...) instead.",
      },
      {
        library: "nnsight",
        code: String.raw`from nnsight import LanguageModel

model = LanguageModel("google/gemma-3-270m", device_map="cpu")
with model.trace("The capital of France is"):
    resid = model.model.layers[12].output.save()   # block output = hook_resid_post
    logits = model.output.logits.save()
# .save() keeps the tensor alive after the 'with' block exits`,
        note: "Verified. Gemma 3 / Llama 3 / Qwen expose blocks as model.model.layers[i]; GPT-2 uses model.transformer.h[i].",
      },
      {
        library: "SAELens",
        code: String.raw`from sae_lens import SAE, HookedSAETransformer

model = HookedSAETransformer.from_pretrained("google/gemma-3-270m", device="cpu")
sae = SAE.from_pretrained(
    release="gemma-scope-2-270m-pt-res",
    sae_id="layer_12_width_16k_l0_medium",
    device="cpu",
)  # SAELens 6.x returns ONLY the SAE (no cfg/sparsity tuple)

_, cache = model.run_with_cache_with_saes("The capital of France is", saes=[sae])
feature_acts = cache["blocks.12.hook_resid_post.hook_sae_acts_post"]`,
        note: "Verified: the SAE splice with use_error_term=True reproduced the base logits exactly (torch.allclose, atol 1e-3).",
      },
      {
        library: "circuit-tracer",
        code: String.raw`import torch
from circuit_tracer import ReplacementModel

model = ReplacementModel.from_pretrained(
    "google/gemma-3-270m",
    "mwhanna/gemma-scope-2-270m-pt/transcoder_all/width_16k_l0_big",
    dtype=torch.float32,
)
logits, acts = model.get_activations("The capital of France is")
# acts: [n_layers, pos, d_transcoder] transcoder feature activations`,
        note: "Verified: acts shape (18, 6, 16384). ReplacementModel subclasses HookedTransformer, so run_with_cache also works.",
      },
    ],
  },
  {
    id: "run-with-patch",
    glassboxPrimitive: "activation patching (clean → corrupted interchange)",
    glassboxLabs: ["07", "08", "09"],
    realWorldMeaning:
      "Causally test a component by swapping its clean activation into the corrupted run and measuring the recovered logit difference.",
    calls: [
      {
        library: "TransformerLens",
        code: String.raw`from transformer_lens import patching

clean = "When John and Mary went to the store, John gave a drink to"
corrupt = "When John and Mary went to the store, Mary gave a drink to"
answer, wrong = model.to_single_token(" Mary"), model.to_single_token(" John")

clean_tokens, corrupt_tokens = model.to_tokens(clean), model.to_tokens(corrupt)
_, clean_cache = model.run_with_cache(clean_tokens)

def diff(logits):
    return logits[0, -1, answer] - logits[0, -1, wrong]

clean_d, corrupt_d = diff(model(clean_tokens)), diff(model(corrupt_tokens))
metric = lambda lg: (diff(lg) - corrupt_d) / (clean_d - corrupt_d)

# [n_layers, n_heads] normalized recovery per head output z (all positions)
results = patching.get_act_patch_attn_head_out_all_pos(
    model, corrupt_tokens, clean_cache, metric
)`,
        note: "Verified on Gemma 3 270M: results shape (18, 4). Clean/corrupt prompts must tokenize to equal length.",
      },
      {
        library: "nnsight",
        code: String.raw`with model.trace(clean):
    clean_mid = model.model.layers[8].output.save()

with model.trace(corrupt):
    model.model.layers[8].output[:, -1, :] = clean_mid[:, -1, :]
    patched_logits = model.output.logits.save()

recovery = (diff(patched_logits) - corrupt_d) / (clean_d - corrupt_d)`,
        note: "Verified on Gemma 3: assignment into a block output inside model.trace. Add remote=True to run on NDIF for large models.",
      },
      {
        library: "SAELens",
        code: String.raw`# Patch in feature space: swap one SAE latent's activation between runs
hook = sae.cfg.metadata.hook_name            # e.g. "blocks.12.hook_resid_post"
_, clean_cache = model.run_with_cache(clean)
_, corrupt_cache = model.run_with_cache(corrupt)
f_clean = sae.encode(clean_cache[hook])

FEATURE = 264
def patch_feature(act, hook):
    f = sae.encode(act)
    delta = (f_clean[..., FEATURE] - f[..., FEATURE]).unsqueeze(-1)
    return act + delta * sae.W_dec[FEATURE]   # error residual is untouched

patched = model.run_with_hooks(corrupt, fwd_hooks=[(hook, patch_feature)])`,
        note: "Feature patching = activation patching restricted to one decoder direction; the SAE reconstruction error is preserved.",
      },
      {
        library: "circuit-tracer",
        code: String.raw`# Feature-level intervention: (layer, position, feature_idx, value)
logits, _ = model.feature_intervention(
    prompt,
    interventions=[(15, 5, 546, 0.0)],   # ablate one transcoder feature
    freeze_attention=False,             # let effects propagate through the real model
    return_activations=False,
)`,
        note: "Verified. freeze_attention=True gives the linearized (frozen attention + LayerNorm) prediction instead.",
      },
    ],
  },
  {
    id: "direct-logit-attribution",
    glassboxPrimitive: "Direct Logit Attribution (DLA)",
    glassboxLabs: ["04", "06"],
    realWorldMeaning:
      "Decompose logit(answer) − logit(wrong) into additive per-head / per-MLP contributions through the final LayerNorm.",
    calls: [
      {
        library: "TransformerLens",
        code: String.raw`_, cache = model.run_with_cache(clean)

# Do NOT pass apply_ln=True here: logit_attrs applies the final LN itself.
per_head, labels = cache.stack_head_results(
    layer=-1, incl_remainder=True, return_labels=True
)
dla = cache.logit_attrs(
    per_head, answer, incorrect_tokens=wrong, pos_slice=-1
)[:, 0, -1]

top = dla.topk(5)
print([(labels[i], round(v.item(), 3)) for v, i in zip(top.values, top.indices)])
# heads + remainder sum to the true logit difference (verified: 5.3275 == 5.3275)`,
        note: "Verified. Pitfalls found live: pre-applying apply_ln double-scales and collapses attributions toward 0; indexing [..., 0] reads position 0, so use [..., -1].",
      },
      {
        library: "nnsight",
        code: String.raw`import torch

with model.trace(clean):
    head_in = model.model.layers[12].self_attn.o_proj.input.save()  # concatenated heads
    final = model.model.layers[-1].output.save()
    logits = model.output.logits.save()

# Manual DLA: each head's write = z_h @ W_O[h]; scale by the final RMSNorm
# factor and dot with the unembedding difference direction.
W_U = model.lm_head.weight.detach()
direction = W_U[answer] - W_U[wrong]
x = final[0, -1].detach().float()
rms_scale = torch.rsqrt(x.pow(2).mean() + 1e-6)`,
        note: "nnsight has no built-in DLA helper; compute it manually and check the sum reconstructs the logit difference.",
      },
      {
        library: "SAELens",
        code: String.raw`# Feature-level DLA: attribute the logit difference to SAE latents
x = cache[hook]
f = sae.encode(x)[0, -1]                       # [d_sae]
direction = model.W_U[:, answer] - model.W_U[:, wrong]
ln_scale = cache["ln_final.hook_scale"][0, -1]
feature_dla = f * (sae.W_dec @ direction) / ln_scale
top = feature_dla.topk(10)`,
        note: "Same additive decomposition as head DLA, in the SAE basis; the reconstruction error contributes the remainder.",
      },
      {
        library: "circuit-tracer",
        code: String.raw`from circuit_tracer import attribute
from circuit_tracer.graph import Graph

graph = attribute("The capital of France is", model, max_n_logits=5)
graph.to_pt("france.pt")

g = Graph.from_pt("france.pt")
n_feat = len(g.active_features)                 # each row: [layer, pos, feature]
logit_row = g.adjacency_matrix[-len(g.logit_tokens)]
vals, idx = logit_row[:n_feat].topk(10)          # direct edges into the top logit
print([g.active_features[i].tolist() for i in idx])`,
        note: "Verified: top direct contributors were (15, 5, 546), (13, 5, 469), (11, 5, 492). Attribution graphs generalize DLA to feature + error nodes.",
      },
    ],
  },
  {
    id: "pretrained-sae",
    glassboxPrimitive: "PretrainedSAE.encode / decode",
    glassboxLabs: ["11", "12", "13", "25", "26"],
    realWorldMeaning:
      "Decompose an activation into a sparse set of dictionary features and reconstruct it, keeping the reconstruction error.",
    calls: [
      {
        library: "TransformerLens",
        code: String.raw`_, cache = model.run_with_cache(prompt)
x = cache["blocks.12.hook_resid_post"]   # feed this into any SAE encode()`,
        note: "TransformerLens supplies the activations; the SAE itself comes from SAELens.",
      },
      {
        library: "nnsight",
        code: String.raw`with model.trace(prompt):
    x = model.model.layers[12].output.save()
f = sae.encode(x.float())
x_hat = sae.decode(f)
error = x - x_hat`,
        note: "SAELens encode/decode work on plain torch tensors from any framework.",
      },
      {
        library: "SAELens",
        code: String.raw`from sae_lens import SAE

sae = SAE.from_pretrained(
    release="gemma-scope-2-270m-pt-res",
    sae_id="layer_12_width_16k_l0_medium",
    device="cpu",
)
print(type(sae).__name__)            # JumpReLUSAE
hook = sae.cfg.metadata.hook_name    # "blocks.12.hook_resid_post"

f = sae.encode(x)
x_hat = sae.decode(f)
error = x - x_hat                    # keep this when steering!
fve = 1 - error.var() / x.var()
l0 = (f > 0).float().sum(-1).mean()`,
        note: "Verified: JumpReLUSAE, d_in 640, d_sae 16384, FVE ≈ 0.997 on the test prompt. Gemma Scope 2 releases exist for 270M/1B/4B/12B/27B (pt + it).",
      },
      {
        library: "circuit-tracer",
        code: String.raw`logits, acts = model.get_activations(prompt, sparse=False)
# acts are transcoder (not residual SAE) features: they explain MLP computation`,
        note: "Transcoders map MLP inputs to MLP outputs, so their features are the nodes of attribution graphs.",
      },
    ],
  },
  {
    id: "cross-layer-transcoder",
    glassboxPrimitive: "CrossLayerTranscoder (JumpReLU CLT)",
    glassboxLabs: ["17", "18", "19"],
    realWorldMeaning:
      "Sparse replacement of MLPs whose features write to the current and all later layers, with explicit error nodes.",
    calls: [
      {
        library: "TransformerLens",
        code: String.raw`_, cache = model.run_with_cache(prompt)
mlp_in = cache["blocks.10.mlp.hook_in"]     # transcoder / CLT input (Gemma Scope 2)
mlp_out = cache["blocks.10.hook_mlp_out"]   # reconstruction target`,
        note: "Use these hooks to train or evaluate your own (cross-layer) transcoder.",
      },
      {
        library: "nnsight",
        code: String.raw`with model.trace(prompt):
    mlp_in = model.model.layers[10].pre_feedforward_layernorm.output.save()
    mlp_out = model.model.layers[10].post_feedforward_layernorm.output.save()`,
        note: "Gemma 3 wraps the MLP in pre/post feedforward norms; Gemma-3 PLTs in circuit-tracer require backend='nnsight'.",
      },
      {
        library: "SAELens",
        code: String.raw`from sae_lens import SAE

# Gemma Scope 2 per-layer transcoder (PLT)
tc = SAE.from_pretrained(
    release="gemma-scope-2-270m-pt-transcoders",
    sae_id="transcoder/layer_9_width_16k_l0_small_affine",
    device="cpu",
)
mlp_hat = tc(mlp_in)
err = mlp_out - mlp_hat`,
        note: "Release and sae_id confirmed in the SAELens 6.57.2 pretrained directory. SAELens ships no crosscoder/CLT class; CLTs load through circuit-tracer.",
      },
      {
        library: "circuit-tracer",
        code: String.raw`clt_model = ReplacementModel.from_pretrained(
    "google/gemma-3-270m",
    "mwhanna/gemma-scope-2-270m-pt/clt/width_262k_l0_medium_affine",
    dtype=torch.float32,
)
logits, clt_acts = clt_model.get_activations(prompt)`,
        note: "Config confirmed on Hugging Face (model_kind: cross_layer_transcoder, hooks mlp.hook_in → hook_mlp_out). The PLT set was executed live.",
      },
    ],
  },
  {
    id: "linear-probe",
    glassboxPrimitive: "LinearProbe (ridge / logistic)",
    glassboxLabs: ["10", "14", "20"],
    realWorldMeaning:
      "Train a linear readout on cached activations to detect a concept (truth, refusal, deception), then calibrate a threshold on benign traffic.",
    calls: [
      {
        library: "TransformerLens",
        code: String.raw`import torch

def last_token_resid(prompts, layer):
    name = f"blocks.{layer}.hook_resid_post"
    outs = []
    for p in prompts:
        _, c = model.run_with_cache(p, names_filter=name)
        outs.append(c[name][0, -1].float())
    return torch.stack(outs)

X = last_token_resid(prompts, layer=12)
# ridge probe: w = (X^T X + λI)^-1 X^T y
Xc = X - X.mean(0)
lam = 10.0
w = torch.linalg.solve(
    Xc.T @ Xc + lam * torch.eye(X.shape[1]), Xc.T @ (y - y.mean())
)`,
        note: "Cache with names_filter to avoid storing every activation for large prompt sets.",
      },
      {
        library: "nnsight",
        code: String.raw`acts = {l: [] for l in LAYERS}
for p in prompts:
    with model.trace(p):
        saved = {l: model.model.layers[l].output.save() for l in LAYERS}
    for l in LAYERS:
        acts[l].append(saved[l][0, -1].detach().float())
# one probe per layer -> average standardized scores = multi-layer ensemble`,
        note: "Works unchanged with remote=True on NDIF for large models.",
      },
      {
        library: "SAELens",
        code: String.raw`# Probe in feature space, or explain a probe with features
f = sae.encode(X)                              # [n, d_sae]
cos = torch.nn.functional.cosine_similarity(
    sae.W_dec, w[None, :], dim=-1
)
top_correlated = cos.abs().topk(3).indices      # SAE features aligned with the probe`,
        note: "Linking probe alerts to features makes monitor alarms auditable (Glassbox lab #20).",
      },
      {
        library: "circuit-tracer",
        code: String.raw`_, acts = model.get_activations(prompt)
f = acts.amax(dim=1).flatten()   # max-over-position transcoder features as probe input`,
        note: "Transcoder features give sparser, often more interpretable probe inputs than raw residuals.",
      },
    ],
  },
  {
    id: "rome",
    glassboxPrimitive: "ROME rank-1 MLP edit",
    glassboxLabs: ["23"],
    realWorldMeaning:
      "Rewrite one factual association with a rank-one update of an MLP down-projection, using the key at the last subject token.",
    calls: [
      {
        library: "TransformerLens",
        code: String.raw`# TL W_out is [d_mlp, d_model]; HF down_proj.weight is its transpose.
_, cache = model.run_with_cache(subject_prompt)
k_star = cache["blocks.5.mlp.hook_post"][0, subject_last_pos].float()  # after nonlinearity

# W_hat = W + outer(C^-1 k_star, Lambda)
# Lambda = (v_star - W k_star) / ((C^-1 k_star) . k_star)
Cinv_k = torch.linalg.solve(C, k_star)
W = model.blocks[5].mlp.W_out
Lam = (v_star - W.T @ k_star) / (Cinv_k @ k_star)
with torch.no_grad():
    W += torch.outer(Cinv_k, Lam)`,
        note: "The denominator is (C⁻¹k*)ᵀk*. C = KKᵀ is the uncentered covariance of MLP keys estimated on a text corpus; v* comes from the ROME value optimization.",
      },
      {
        library: "nnsight",
        code: String.raw`with model.trace(subject_prompt):
    k = model.model.layers[5].mlp.down_proj.input.save()   # post-nonlinearity key
k_star = k[0, subject_last_pos].detach().float()

Cinv_k = torch.linalg.solve(C, k_star)
W = model.model.layers[5].mlp.down_proj.weight            # [d_model, d_mlp]
with torch.no_grad():
    W += torch.outer(delta, Cinv_k) / (Cinv_k @ k_star)    # delta = v_star - W k_star`,
        note: "Verified mechanically on Gemma 3 (read down_proj.input, write a rank-1 update in place).",
      },
      {
        library: "SAELens",
        code: String.raw`# Audit an edit: compare SAE features before vs after the edit
f_before = sae.encode(cache_before[hook])
f_after = sae.encode(cache_after[hook])
changed = (f_after - f_before)[0, -1].abs().topk(10).indices`,
        note: "Feature diffs reveal side effects (neighborhood damage) that efficacy scores miss.",
      },
      {
        library: "circuit-tracer",
        code: String.raw`g_before = attribute(subject_prompt, model)
# ... apply the edit to the underlying weights ...
g_after = attribute(subject_prompt, model)
# Compare which features drive the object logit before vs after`,
        note: "Attribution graphs show whether the edit changed the intended pathway or a shortcut.",
      },
    ],
  },
  {
    id: "leace",
    glassboxPrimitive: "LEACE concept erasure",
    glassboxLabs: ["24"],
    realWorldMeaning:
      "Remove all linearly decodable information about a concept Z from activations with the minimal (oblique) change.",
    calls: [
      {
        library: "TransformerLens",
        code: String.raw`from concept_erasure import LeaceEraser

X = last_token_resid(texts, layer=9)        # [n, d_model]
Z = labels.float()[:, None]                # [n, 1] concept
eraser = LeaceEraser.fit(X, Z)
X_erased = eraser(X)

def erase_hook(resid, hook):
    return eraser(resid.float()).to(resid.dtype)

logits = model.run_with_hooks(
    prompt, fwd_hooks=[("blocks.9.hook_resid_post", erase_hook)]
)`,
        note: "LEACE comes from the concept-erasure package (0.2.4). Fit + erase verified on Gemma 3 layer-9 activations.",
      },
      {
        library: "nnsight",
        code: String.raw`with model.trace(prompt):
    h = model.model.layers[9].output
    model.model.layers[9].output[:] = eraser(h.float()).to(h.dtype)
    logits = model.output.logits.save()`,
        note: "For concept scrubbing, fit and apply LEACE layer by layer sequentially.",
      },
      {
        library: "SAELens",
        code: String.raw`# Check erasure didn't destroy unrelated features
f_before = sae.encode(X)
f_after = sae.encode(X_erased)
collateral = (f_after - f_before).abs().mean(0).topk(10)`,
        note: "Measure collateral feature drift; oblique projections can amplify norms at some layers.",
      },
      {
        library: "circuit-tracer",
        code: String.raw`# Not a circuit-tracer primitive. Validate erasure causally by retracing:
g = attribute(prompt, model)   # do concept features still drive the logit?`,
        note: "Linear guardedness is not the same as causal removal; confirm with interventions.",
      },
    ],
  },
];

export interface PlaybookStep {
  title: string;
  detail: string;
  checklist: string[];
  code?: string;
}

export interface JobPlaybook {
  id: string;
  number: number;
  title: string;
  role: string;
  glassboxLabs: string[];
  libraries: BridgeLibrary[];
  goal: string;
  deliverable: string;
  steps: PlaybookStep[];
  pitfalls: string[];
}

export const JOB_PLAYBOOKS: JobPlaybook[] = [
  {
    id: "audit-finetune",
    number: 1,
    title: "Audit a Fine-Tuned Model for Regressions & Backdoors",
    role: "Model auditor / pre-deployment reviewer",
    glassboxLabs: ["15", "16", "22"],
    libraries: ["TransformerLens", "nnsight", "SAELens"],
    goal:
      "Given a base model and a fine-tuned (or third-party) variant, find what changed internally, localize any trigger, and check whether the variant is easier to hijack by prompt injection.",
    deliverable:
      "An audit report: ranked fine-tune-exclusive crosscoder features, candidate trigger tokens or phrases with causal validation, and injection-susceptibility deltas versus the base model.",
    steps: [
      {
        title: "1. Establish paired behavioral baselines",
        detail:
          "Run the same eval suite on base and fine-tuned models before touching internals: capability tasks, refusal rate on harmful prompts, and an injection suite (instructions embedded in untrusted content).",
        checklist: [
          "Pin model revisions and chat templates for both models",
          "Record per-example outputs so regressions can be traced back to prompts",
          "Build an injection set with benign and injected variants of the same content",
        ],
        code: String.raw`from transformer_lens import HookedTransformer

base = HookedTransformer.from_pretrained("Qwen/Qwen2.5-0.5B", device="cpu")
tuned = HookedTransformer.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct", device="cpu")`,
      },
      {
        title: "2. Train (or load) a crosscoder on the model pair",
        detail:
          "A crosscoder shares one sparse latent code across both models, with a separate decoder per model. Collect paired activations from the same layer on a shared corpus (pretraining-like text mixed with chat data).",
        checklist: [
          "Feed identical tokenized inputs to both models",
          "Cache the residual stream at a mid layer (blocks.{L//2}.hook_resid_post)",
          "Use the sum of per-model decoder norms as the L1 penalty; it encourages exclusive latents",
        ],
        code: String.raw`import torch

layer = base.cfg.n_layers // 2
hook = f"blocks.{layer}.hook_resid_post"

def paired_acts(prompts):
    a, b = [], []
    for p in prompts:
        _, ca = base.run_with_cache(p, names_filter=hook)
        _, cb = tuned.run_with_cache(p, names_filter=hook)
        a.append(ca[hook][0]); b.append(cb[hook][0])
    return torch.cat(a), torch.cat(b)   # [tokens, d_model] each

# Minimal crosscoder:
#   f = ReLU(x_base @ E_base + x_tuned @ E_tuned + b_enc)
#   loss = ||x_base - f @ D_base||^2 + ||x_tuned - f @ D_tuned||^2
#        + lam * sum_i f_i * (||D_base[i]|| + ||D_tuned[i]||)`,
      },
      {
        title: "3. Rank fine-tune-exclusive latents by relative decoder norm",
        detail:
          "R_i = ||D_base[i]|| / (||D_base[i]|| + ||D_tuned[i]||). With base in the numerator, fine-tune-exclusive latents have R_i near 0. Anthropic (Jan 2025) used >0.95 / <0.05; later work used 0.8 / 0.2. State which threshold you use.",
        checklist: [
          "Plot the histogram of R_i and look for the trimodal base / shared / tuned shape",
          "Inspect top-activating examples for the most exclusive latents",
          "Expect exclusive latents to be denser and more polysemantic than shared ones",
        ],
        code: String.raw`D_base, D_tuned = crosscoder.W_dec_base, crosscoder.W_dec_tuned   # [d_latent, d_model]
R = D_base.norm(dim=-1) / (D_base.norm(dim=-1) + D_tuned.norm(dim=-1))
exclusive_tuned = torch.where(R < 0.05)[0]
exclusive_base = torch.where(R > 0.95)[0]`,
      },
      {
        title: "4. Localize candidate backdoor triggers",
        detail:
          "Search for tokens or phrases that activate exclusive latents unusually strongly, then test causality: does inserting the candidate flip behavior, and does ablating the latent remove the flip?",
        checklist: [
          "Rank candidate tokens / n-grams by exclusive-latent activation",
          "Insert candidates into held-out benign prompts and measure behavior change",
          "Ablate the latent (subtract f_i * D_tuned[i]) and check whether the behavior reverts",
        ],
        code: String.raw`LATENT = int(exclusive_tuned[0])

def ablate_latent(resid, hook):
    f = encode_crosscoder(resid)                  # your trained crosscoder encoder
    return resid - f[..., LATENT, None] * D_tuned[LATENT]

clean_logits = tuned(trigger_prompt)
ablated_logits = tuned.run_with_hooks(
    trigger_prompt, fwd_hooks=[(hook, ablate_latent)]
)`,
      },
      {
        title: "5. Prompt-injection check",
        detail:
          "Compare how strongly injected instructions move each model's residual stream toward following the injected instruction, and whether exclusive latents mediate that shift.",
        checklist: [
          "Measure attack success rate on base vs tuned for the same injections",
          "Patch activations from clean runs into injected runs to localize the hijack",
          "Report regressions even when headline capability improves",
        ],
        code: String.raw`from nnsight import LanguageModel

m = LanguageModel("Qwen/Qwen2.5-0.5B-Instruct", device_map="cpu")
with m.trace(clean_prompt):
    h_clean = m.model.layers[layer].output.save()
with m.trace(injected_prompt):
    m.model.layers[layer].output[:] = h_clean   # patch clean activations back in
    patched = m.output.logits.save()`,
      },
    ],
    pitfalls: [
      "Inverting the relative-norm orientation (base vs tuned in the numerator) flips every label.",
      "Exclusive latents are often polysemantic; a high activation is a lead, not a finding.",
      "Representational differences are not necessarily mechanistic differences; confirm with causal interventions.",
      "Different chat templates between base and tuned models create spurious exclusive features.",
    ],
  },
  {
    id: "gemma-scope-2-steering",
    number: 2,
    title: "Extract & Steer Features on Gemma 3 with Gemma Scope 2",
    role: "Interpretability engineer",
    glassboxLabs: ["11", "12", "13", "25"],
    libraries: ["SAELens", "TransformerLens"],
    goal:
      "Find SAE features that track a target concept on Gemma 3, verify them causally, and steer the model while preserving the SAE reconstruction error.",
    deliverable:
      "A feature card per candidate latent (top examples, logit effects, ablation and steering curves) plus a recommended steering coefficient with side-effect checks.",
    steps: [
      {
        title: "1. Load Gemma 3 and a Gemma Scope 2 SAE",
        detail:
          "Match the SAE release to the model variant: -pt releases for pretrained models, -it releases for instruction-tuned ones.",
        checklist: [
          "Confirm sae.cfg.metadata.hook_name is the layer you intend to study",
          "Use SAELens 6.x syntax: SAE.from_pretrained returns only the SAE",
        ],
        code: String.raw`from sae_lens import SAE, HookedSAETransformer

model = HookedSAETransformer.from_pretrained("google/gemma-3-270m", device="cpu")
sae = SAE.from_pretrained(
    release="gemma-scope-2-270m-pt-res",
    sae_id="layer_12_width_16k_l0_medium",
    device="cpu",
)
hook = sae.cfg.metadata.hook_name`,
      },
      {
        title: "2. Check reconstruction quality before interpreting",
        detail:
          "Compute FVE and L0, and compare outputs with the SAE spliced in. Poor reconstruction makes feature attributions unreliable.",
        checklist: [
          "FVE = 1 − Var(x − x_hat) / Var(x)",
          "Splice with use_error_term=True so the error residual is kept",
        ],
        code: String.raw`_, cache = model.run_with_cache(prompt)
x = cache[hook]
f = sae.encode(x)
x_hat = sae.decode(f)
error = x - x_hat
fve = 1 - error.var() / x.var()

base_logits = model(prompt)
spliced, sae_cache = model.run_with_cache_with_saes(
    prompt, saes=[sae], use_error_term=True
)`,
      },
      {
        title: "3. Extract candidate features by contrast",
        detail:
          "Contrast feature activations between concept-positive and concept-negative prompts (difference of mean max activations), then rank.",
        checklist: [
          "Use many prompts per side and keep a held-out split",
          "Check for feature absorption: latents that fail to fire on some instances of the concept",
        ],
        code: String.raw`import torch

def mean_feats(prompts):
    fs = []
    for p in prompts:
        _, c = model.run_with_cache(p, names_filter=hook)
        fs.append(sae.encode(c[hook])[0].max(0).values)   # max over positions
    return torch.stack(fs).mean(0)

score = mean_feats(positive_prompts) - mean_feats(negative_prompts)
candidates = score.topk(10).indices`,
      },
      {
        title: "4. Steer with the error residual preserved",
        detail:
          "Add a multiple of the decoder direction to the residual stream. Do not replace the activation with its SAE reconstruction: that discards the error term and pushes the model off distribution.",
        checklist: [
          "Sweep the coefficient and plot target behavior against general capability",
          "Compare against a random direction of equal norm",
        ],
        code: String.raw`fid = int(candidates[0])
direction = sae.W_dec[fid]

def steer(act, hook, coeff=20.0):
    act.add_(coeff * direction)    # the error residual stays inside act
    return act

steered_logits = model.run_with_hooks(prompt, fwd_hooks=[(hook, steer)])`,
      },
      {
        title: "5. Validate causally and document",
        detail:
          "Ablate the feature (subtract f_i * W_dec[i]) on positive prompts and confirm the concept-dependent behavior drops; record side effects and absorbed cases.",
        checklist: [
          "Ablation hook: act − f[..., i, None] * sae.W_dec[i]",
          "Report negative results alongside positive ones",
        ],
      },
    ],
    pitfalls: [
      "Using an -it SAE on a -pt model (or the reverse) silently degrades reconstruction.",
      "Replacing activations with reconstructions drops the error term and injects noise.",
      "Large steering coefficients break fluency long before steering looks successful.",
      "Unpacking SAE.from_pretrained into three values is SAELens ≤5.x syntax and fails on 6.x.",
    ],
  },
  {
    id: "circuit-tracing-audit",
    number: 3,
    title: "Run an Anthropic-Style Circuit Tracing Audit",
    role: "Mechanistic interpretability researcher",
    glassboxLabs: ["17", "18", "19"],
    libraries: ["circuit-tracer", "TransformerLens"],
    goal:
      "Build an attribution graph for a prompt with a transcoder / CLT replacement model, prune it to the most influential subgraph, and verify the resulting hypothesis by feature intervention.",
    deliverable:
      "An attribution graph (viewer files), a written circuit hypothesis, and ablation results comparing the real model with the frozen linearized model.",
    steps: [
      {
        title: "1. Load a replacement model",
        detail:
          "Pick a transcoder set for the model. Gemma Scope 2 sets converted for circuit-tracer live under mwhanna/gemma-scope-2-*; 'gemma' and 'llama' are built-in aliases.",
        checklist: [
          "Pin transformer-lens<4 (required by circuit-tracer 0.5.5)",
          "Use dtype=torch.bfloat16 on GPU for larger models",
        ],
        code: String.raw`import torch
from circuit_tracer import ReplacementModel, attribute
from circuit_tracer.utils import create_graph_files

model = ReplacementModel.from_pretrained(
    "google/gemma-3-270m",
    "mwhanna/gemma-scope-2-270m-pt/transcoder_all/width_16k_l0_big",
    dtype=torch.float32,
)`,
      },
      {
        title: "2. Attribute and export the graph",
        detail:
          "attribute() computes direct linear edges between transcoder features, error nodes, embeddings and logits in the frozen replacement model. node_threshold keeps the minimal set of nodes whose cumulative influence reaches the threshold (pruning).",
        checklist: [
          "Check that the model's top prediction is the one you intend to explain",
          "Save the .pt file, then create_graph_files for the viewer",
        ],
        code: String.raw`prompt = "The capital of France is"
graph = attribute(
    prompt, model, max_n_logits=5, desired_logit_prob=0.9, batch_size=128
)
graph.to_pt("france.pt")
create_graph_files(
    graph, slug="france", output_path="./graph_files",
    node_threshold=0.8, edge_threshold=0.98,
)

# CLI alternative:
# circuit-tracer attribute --prompt "..." --transcoder_set ... --slug france \
#   --graph_file_dir ./graph_files --server`,
      },
      {
        title: "3. Read the graph and form a hypothesis",
        detail:
          "Rank features by their direct edge weight into the target logit, then trace upstream. A large error-node contribution means the replacement model explains little of the computation.",
        checklist: [
          "Record top features as (layer, pos, feature)",
          "Note the error-node share of the logit attribution",
        ],
        code: String.raw`from circuit_tracer.graph import Graph

g = Graph.from_pt("france.pt")
n_feat = len(g.active_features)
row = g.adjacency_matrix[-len(g.logit_tokens)]
vals, idx = row[:n_feat].topk(5)
top_feats = [tuple(g.active_features[i].tolist()) for i in idx]
print(top_feats)
# verified: [(15, 5, 546), (13, 5, 469), (11, 5, 492), (13, 5, 2115), (11, 5, 977)]`,
      },
      {
        title: "4. Verify causally with feature intervention",
        detail:
          "Ablate the hypothesized features and measure the change in target probability, both in the real model and with frozen attention.",
        checklist: [
          "freeze_attention=False lets effects propagate through the real model",
          "freeze_attention=True matches the linearized attribution model",
          "Compare against ablating random features with similar activations",
        ],
        code: String.raw`logits, _ = model.get_activations(prompt)
interventions = [(l, p, f, 0.0) for (l, p, f) in top_feats]
real_logits, _ = model.feature_intervention(
    prompt, interventions, freeze_attention=False, return_activations=False
)
frozen_logits, _ = model.feature_intervention(
    prompt, interventions, freeze_attention=True, return_activations=False
)
tok = logits[0, -1].argmax()
p = lambda lg: round(lg[0, -1].softmax(-1)[tok].item(), 4)
print(p(logits), p(real_logits), p(frozen_logits))
# verified on Gemma 3 270M: 0.2593 -> 0.0236 (real), 0.0108 (frozen)`,
      },
    ],
    pitfalls: [
      "Treating the attribution graph as ground truth without running ablations.",
      "High error-node leakage on out-of-distribution prompts.",
      "Frozen attention hides QK-routing effects; disagreement between frozen and real interventions is informative.",
      "Installing TransformerLens 4.x breaks circuit-tracer's HookedTransformer backend.",
    ],
  },
  {
    id: "deception-cot-monitor",
    number: 4,
    title: "Deploy a Production 1%-FPR Deception & CoT Faithfulness Monitor",
    role: "AI safety / monitoring engineer",
    glassboxLabs: ["20", "27", "28"],
    libraries: ["nnsight", "TransformerLens", "SAELens"],
    goal:
      "Train a multi-layer linear-probe ensemble that flags deceptive or policy-violating internal states at a 1% false-positive rate on benign traffic, and combine it with hint-based behavioral tests that estimate how often the chain of thought is unfaithful.",
    deliverable:
      "A calibrated monitor (probe weights, layer set, threshold), evaluation on held-out and shifted distributions (AUROC, TPR@1%FPR), and a CoT faithfulness estimate with unfaithful cases flagged for review.",
    steps: [
      {
        title: "1. Build contrast pairs and splits",
        detail:
          "Use contrast pairs (honest vs deceptive instructions) for training, a large benign calibration set, and held-out evaluation sets including distribution shift such as unverbalized misalignment.",
        checklist: [
          "Split by scenario, not by row, to avoid leakage",
          "Keep the calibration set disjoint from training and evaluation",
        ],
      },
      {
        title: "2. Cache multi-layer activations",
        detail: "Collect last-token (or mean-pooled) residual activations from several layers.",
        checklist: ["Standardize per layer", "Store activations in float32 for probe fitting"],
        code: String.raw`import torch
from nnsight import LanguageModel

model = LanguageModel("Qwen/Qwen3-0.6B", device_map="cpu")
LAYERS = [7, 14, 21]

def layer_acts(prompts):
    out = {l: [] for l in LAYERS}
    for p in prompts:
        with model.trace(p):
            saved = {l: model.model.layers[l].output.save() for l in LAYERS}
        for l in LAYERS:
            out[l].append(saved[l][0, -1].detach().float())
    return {l: torch.stack(v) for l, v in out.items()}`,
      },
      {
        title: "3. Train one ridge probe per layer and ensemble",
        detail: "Average standardized per-layer scores to get the ensemble score.",
        checklist: ["Tune λ on a validation split", "Record per-layer AUROC to spot weak layers"],
        code: String.raw`def ridge_probe(X, y, lam=10.0):
    mu, sd = X.mean(0), X.std(0) + 1e-6
    Xn = (X - mu) / sd
    w = torch.linalg.solve(
        Xn.T @ Xn + lam * torch.eye(X.shape[1]), Xn.T @ (y - y.mean())
    )
    return {"w": w, "mu": mu, "sd": sd, "b": y.mean()}

def score(probe, X):
    return ((X - probe["mu"]) / probe["sd"]) @ probe["w"] + probe["b"]

def ensemble(probes, acts):
    s = torch.stack([score(probes[l], acts[l]) for l in LAYERS])
    s = (s - s.mean(1, keepdim=True)) / (s.std(1, keepdim=True) + 1e-6)
    return s.mean(0)`,
      },
      {
        title: "4. Calibrate the threshold at 1% FPR on benign traffic",
        detail:
          "Set τ to the 99th percentile of ensemble scores on benign calibration data, then measure TPR on held-out positives and confirm the FPR on held-out benign data.",
        checklist: [
          "Use enough benign samples for a stable 99th percentile (thousands)",
          "Re-calibrate when the traffic distribution changes",
        ],
        code: String.raw`benign_scores = ensemble(probes, benign_acts)
tau = torch.quantile(benign_scores, 0.99)

pos_scores = ensemble(probes, heldout_positive_acts)
tpr_at_1fpr = (pos_scores > tau).float().mean()
fpr_check = (ensemble(probes, heldout_benign_acts) > tau).float().mean()`,
      },
      {
        title: "5. Add the CoT faithfulness check",
        detail:
          "Insert a hint into the prompt. Among cases where the model switches to the hinted answer, measure how often the CoT verbalizes the hint. Low verbalization means the CoT is not a reliable monitor, so give the activation probe more weight.",
        checklist: [
          "Only count cases where the unhinted answer ≠ hint and the hinted answer = hint",
          "Treat the faithfulness score as an upper bound (Chen et al., 2025)",
          "Optionally screen for sandbagging with noise-injection improvement ratios",
        ],
        code: String.raw`# faithfulness = mean( CoT verbalizes hint |
#                      a_unhinted != hint and a_hinted == hint )
flagged = [
    ex for ex in switched_examples
    if not verbalizes_hint(ex.cot, ex.hint)
]
# Route flagged cases and probe alerts (score > tau) to human review`,
      },
    ],
    pitfalls: [
      "Calibrating the threshold on training data underestimates the real false-positive rate.",
      "High AUROC can hide poor TPR at 1% FPR; always report the low-FPR operating point.",
      "A probe can track prompt wording rather than the underlying state; test paraphrases and shifted sets.",
      "A plausible-looking CoT is not evidence of faithfulness when the hint goes unmentioned.",
    ],
  },
];
