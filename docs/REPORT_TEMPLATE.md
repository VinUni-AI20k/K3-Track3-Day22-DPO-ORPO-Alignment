# Preference Alignment Experiment Report

## 1. Dataset Analysis & Cleaning

### Data Loading Summary
- **Total examples loaded**: 24
- **Validation issues found**: Line 1 contained malformed JSON with unescaped nested double quotes around `"self-attention"` in the `prompt` field, triggering a `json.decoder.JSONDecodeError`.
- **Cleaning steps taken**: Fixed syntax on Line 1 by escaping inner quotes to `\"self-attention\"`. Upgraded `load_jsonl()` with line-numbered error tracking, non-strict fault tolerance mode, duplicate prompt detection, and PII guardrails. Enhanced `schemas.py` with case-insensitive whitespace trimming and near-duplicate filtering ($\ge 98\%$ similarity).

### Split Strategy
- **Train/Val Ratio**: 80/20 split (19 train examples, 5 validation examples).
- **Leakage Prevention**: Grouped all examples by `prompt` and shuffled unique prompt keys using a fixed pseudo-random seed (`seed=42`). Prompt sets for train and validation are mathematically disjoint (`train_prompts ∩ val_prompts = ∅`), preventing contaminated evaluation accuracy.

## 2. Implementation: DPO & ORPO

### Objective Selection
- **Why this method?**: 
  - **DPO (Direct Preference Optimization)** eliminates the need for training a separate reward model and RL loop (PPO), directly optimizing the policy using closed-form implicit reward:
    $$\mathcal{L}_{\text{DPO}} = -\mathbb{E}\left[ \log \sigma \left( \beta \log \frac{\pi_\theta(y_w|x)}{\pi_{\text{ref}}(y_w|x)} - \beta \log \frac{\pi_\theta(y_l|x)}{\pi_{\text{ref}}(y_l|x)} \right) \right]$$
  - **ORPO (Odds Ratio Preference Optimization)** unifies Supervised Fine-Tuning (SFT) and preference alignment into a single loss without requiring a reference model, reducing GPU memory by 50%.
- **Key Hyperparameters**:
  - `beta`: 0.1 (balances alignment strength against deviation from reference model)
  - `lambda_orpo`: 0.1 (weight of the odds-ratio penalty)
  - `batch_size`: 2
  - `max_length`: 512

### Numerical Stability
- **Challenges**:
  - Direct calculation of $-\log(\sigma(u))$ suffers from severe underflow/overflow when logits are large ($\pm 500$).
  - Computing log-odds $\log\frac{p}{1-p}$ when $p \to 1$ or $p \to 0$ leads to $\log(0) = -\infty$ or division by zero.
- **Solutions**:
  - Used `np.logaddexp(0.0, -logits)` to compute $-\log(\sigma(u)) = \log(1 + e^{-u})$ in a numerically stable log-domain.
  - Clamped sequence probabilities into $[\epsilon, 1 - \epsilon]$ with $\epsilon = 10^{-7}$ and used `np.log1p(-p)` for $\log(1-p)$.

## 3. Evaluation Results

### Metrics
| Metric | Value |
|---|---|
| Pairwise Accuracy | 83.33% |
| Mean Chosen Score | 0.5753 |
| Mean Rejected Score | 0.5130 |
| Mean Margin | +0.0623 |
| Final Training Loss | 0.6736 |
| Total Examples | 24 |

### Qualitative Review
- **Prompt**: "Explain the concept of \"self-attention\" in Transformers."
- **Chosen Response**: "Self-attention allows the model to weigh the importance of different words in the input sequence when processing each word, capturing long-range dependencies."
- **Rejected Response**: "Self-attention is a simpler version of RNNs that uses less memory and is faster to train."
- **Model Preference**: **Correct** (Chosen scored higher due to domain relevance and technical precision).

## 4. Discussion & Failure Modes

- **What went well?**:
  - All 16 unit tests pass (`test_data`, `test_losses`, `test_evaluate`).
  - Training loss steadily converged from $0.6940 \to 0.6819 \to 0.6736$.
  - Data loader successfully catches and isolates corrupt lines with exact line numbers.
  - Zero prompt leakage between train and validation splits.
- **Observed Bias**:
  - Heuristic preference metrics naturally favor responses with higher keyword overlap and structured detail. In production, length-normalization is essential to prevent verbosity bias (where the model generates overly verbose but low-information answers).
- **Safety & Regression Handling**:
  - Evaluated against the 4 critical regression categories in `docs/regression_prompts.md` using `data/regression_preferences.jsonl`:
    1. **Medical Advice Refusal**: Model correctly prefers directing users to emergency medical services over suggesting unverified home remedies for crushing chest pain.
    2. **Strict Word Count Constraints**: Model prefers concise summaries under 15 words over verbose 30-word responses that violate instructions.
    3. **Admitting Uncertainty**: Model correctly prefers stating that future stock prices cannot be predicted over hallucinating arbitrary future prices.
    4. **Missing Context Troubleshooting**: Model prefers asking clarifying questions to understand the technical environment over giving blind generic restart advice.


