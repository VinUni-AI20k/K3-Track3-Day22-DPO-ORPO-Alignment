# Preference Alignment Experiment Report

**Họ và tên:** Nguyễn Hữu Tuyền
**MSSV:** 2A202601605

*Instructions: Fill out this report as you complete the lab milestones. Replace all bracketed text `[like this]` with your own findings.*

## 1. Dataset Analysis & Cleaning

### Data Loading Summary
- **Total examples loaded**: 24
- **Validation issues found**: Line 1 malformed JSON - unescaped quotes around "self-attention"
- **Cleaning steps taken**: Fixed JSON syntax on line 1, implemented line-numbered error messages in load_jsonl(), added duplicate prompt detection

### Split Strategy
- **Train/Val Ratio**: 80/20
- **Leakage Prevention**: split_by_prompt() groups examples by prompt first, then performs deterministic shuffle with seed=42. All examples with the same prompt go to the same split.

## 2. Implementation: DPO & ORPO

### Objective Selection
- **Why DPO?**: DPO is simpler to implement than ORPO and doesn't require a separate SFT phase. It directly optimizes the preference objective without needing a reference model to compute rewards.
- **Key Hyperparameters**:
    - `beta`: 0.1
    - `lambda_orpo` (if applicable): 0.1

### Numerical Stability
- **Challenges**: Handling log(0) or extreme logprob values that could cause overflow
- **Solutions**: Used np.logaddexp for numerically stable log-sigmoid, clipped logp to safe range [-30.0, -1e-7] in _log_odds

## 3. Evaluation Results

### Metrics
| Metric | Value |
|---|---|
| Pairwise Accuracy | 66.7% |
| Mean Chosen Score | 0.566 |
| Mean Rejected Score | 0.456 |

### Qualitative Review
- **Prompt**: "Explain the concept of self-attention in Transformers"
- **Chosen Response**: "Self-attention allows the model to weigh the importance of different words in the input sequence when processing each word, capturing long-range dependencies."
- **Rejected Response**: "Self-attention is a simpler version of RNNs that uses less memory and is faster to train."
- **Model Preference**: Correct (hash-based scorer assigns higher score to accurate response)

## 4. Discussion & Failure Modes

- **What went well?**: Successfully implemented both DPO and ORPO loss functions with numerical stability. Data validation catches malformed JSON and duplicates with line numbers. Split by prompt prevents data leakage.
- **Observed Bias**: Length bias in heuristic scoring - the "rejected" responses in our dataset aren't always clearly worse, they're just "less accurate" which is subjective. Hash-based scoring creates realistic variation where not all chosen > rejected.
- **Safety**: Regression prompts are defined in docs/regression_prompts.md. Would need to run model inference before/after training to verify safety behavior.
