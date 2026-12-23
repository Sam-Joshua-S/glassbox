// v2.1 Predict-Before-Run: one sharp, mechanism-focused prediction per flagship lab.
// Shown as an optional, skippable card before the learner's first run on that lab.

export interface PredictionQuestion {
  problemId: string;
  question: string;
  choices: string[];
  correctIndex: number;
  explanation: string;
}

export const PREDICTION_QUESTIONS: Record<string, PredictionQuestion> = {
  "01": {
    problemId: "01",
    question:
      "You add a constant c to every vocabulary logit before the softmax. What happens to the returned top-k probabilities?",
    choices: [
      "They all increase by c",
      "They stay exactly the same — softmax is shift-invariant",
      "They are multiplied by e^c",
      "The ranking stays the same but every probability shrinks",
    ],
    correctIndex: 1,
    explanation:
      "softmax(z + c) = softmax(z), because e^c factors out of numerator and denominator. That is why subtracting max(logits) before exponentiating is safe and numerically stable.",
  },
  "02": {
    problemId: "02",
    question:
      "In a well-trained model, how does the target token's Logit Lens rank typically behave from early to late layers?",
    choices: [
      "It stays constant, since every layer reads the same residual stream",
      "It generally falls toward 0 as later layers write the prediction into the residual stream",
      "It rises toward vocab_size as the model compresses information",
      "It oscillates randomly because intermediate bases are uninterpretable",
    ],
    correctIndex: 1,
    explanation:
      "Each layer additively refines the residual stream in the same coordinate basis, so the target's rank usually improves (drops toward 0) across depth — though mid-layer drift can make raw Logit Lens noisier (see Lab #21).",
  },
  "05": {
    problemId: "05",
    question:
      "On ['<bos>'] + seq + seq, which attention pattern identifies the induction head?",
    choices: [
      "Strong attention from each token to the immediately previous token",
      "Strong attention from the second occurrence of a token back to the token right after its first occurrence",
      "Uniform attention over the whole sequence",
      "Strong attention from every position to <bos>",
    ],
    correctIndex: 1,
    explanation:
      "Induction implements [A][B] ... [A] -> [B]: the second A attends to the first B (offset n - 1 earlier), which is where the previous-token head stored B's identity in the key.",
  },
  "07": {
    problemId: "07",
    question:
      "Patching one head's clean z into the corrupted IOI run gives a normalized restoration score of about 1.0. What does that prove?",
    choices: [
      "The head attends strongly to the answer token",
      "Restoring that single head's clean activation is causally sufficient to recover the clean logit difference",
      "The head is the only head in the model",
      "The head writes nothing to the residual stream",
    ],
    correctIndex: 1,
    explanation:
      "A restoration score near 1.0 means the patched run's logit diff matches the clean run, so that head's activation causally carries the task-relevant signal — unlike attention patterns, which only show correlation.",
  },
  "10": {
    problemId: "10",
    question:
      "You increase the L2 penalty on the probe weights a lot. What happens to the learned direction w?",
    choices: [
      "Its norm shrinks and the decision boundary becomes less sensitive to individual training points",
      "It rotates to be exactly orthogonal to the concept",
      "Nothing changes because L2 only affects the bias",
      "Its norm grows to fit the training data more tightly",
    ],
    correctIndex: 0,
    explanation:
      "L2 regularization penalizes ||w||^2, shrinking the weights and trading a little training fit for robustness — helpful when activations are high-dimensional and samples are few.",
  },
  "14": {
    problemId: "14",
    question:
      "Why is the refusal direction computed as mean(harmful) - mean(benign) and then unit-normalized?",
    choices: [
      "Averaging cancels prompt-specific variation, leaving the shared harmful-vs-benign axis; normalization fixes its scale",
      "It finds the principal component of all activations combined",
      "Normalization makes the direction point toward benign prompts",
      "It is equivalent to training a probe with gradient descent",
    ],
    correctIndex: 0,
    explanation:
      "Difference-in-means removes idiosyncratic per-prompt features and isolates the linear axis separating the two classes; dividing by its norm gives a unit vector usable for projection or ablation.",
  },
  "17": {
    problemId: "17",
    question:
      "What is the role of the error node eps[t] = mlp_out[t] - hat_mlp[t] in a CLT replacement model?",
    choices: [
      "It is a regularizer that pushes features to be sparse",
      "It captures whatever the sparse CLT reconstruction failed to explain, so unexplained computation stays visible",
      "It is the bias term of the decoder",
      "It measures attention entropy at layer t",
    ],
    correctIndex: 1,
    explanation:
      "Error nodes keep the replacement model honest: any MLP output not reconstructed by active features is attributed to the error node instead of silently disappearing.",
  },
  "19": {
    problemId: "19",
    question:
      "Why propagate influence with (I - A_norm)^(-1) instead of just ranking features by their direct edge to the logit?",
    choices: [
      "It normalizes the logit values to probabilities",
      "It accumulates multi-hop indirect influence, so upstream features that matter only through later features are not pruned away",
      "It removes all negative edges from the graph",
      "It makes the graph acyclic",
    ],
    correctIndex: 1,
    explanation:
      "The Neumann series sums paths of every length, so early-layer entity/relation features that influence the logit only via downstream features still receive credit.",
  },
  "21": {
    problemId: "21",
    question:
      "Raw Logit Lens shows high KL and poor target rank at a middle layer, but the Tuned Lens at the same layer is accurate. What is the best interpretation?",
    choices: [
      "The model has not computed the answer yet at that layer",
      "The answer is already linearly present, but stored in a rotated/shifted basis that the learned affine translator corrects",
      "The Tuned Lens is overfitting the test set",
      "The unembedding matrix is broken",
    ],
    correctIndex: 1,
    explanation:
      "Representational drift means mid-layer residuals use a different basis from the final layer. An affine translator maps them back, separating 'not yet computed' from 'computed but rotated'.",
  },
  "27": {
    problemId: "27",
    question:
      "Why does the unfaithful-CoT audit require BOTH hint-token causal attribution and an internal hint-reliance probe?",
    choices: [
      "Using two signals doubles the F1 score by definition",
      "Each signal alone is fooled by distractors (logit jitter or passive hint encoding); agreement plus the CoT omitting the hint is stronger evidence",
      "The probe replaces the need to read the Chain-of-Thought",
      "Causal attribution only works on faithful traces",
    ],
    correctIndex: 1,
    explanation:
      "Distractors can show positive causal deltas without internal reliance, and passive encoding can show high probe scores without causal effect. Requiring both, plus cot_mentions_hint == 0, isolates truly unfaithful traces.",
  },
};

export function getPredictionQuestion(problemId: string): PredictionQuestion | undefined {
  return PREDICTION_QUESTIONS[problemId];
}
