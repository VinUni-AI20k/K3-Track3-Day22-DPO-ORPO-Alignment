# Data Card

- **Dataset name**: sample_preferences.jsonl
- **Source**: Synthetic ML education preference pairs
- **License/permission**: Educational use only
- **Schema**:
  - `prompt`: str (min_length=1)
  - `chosen`: str (min_length=1, must differ from rejected)
  - `rejected`: str (min_length=1)
  - `metadata`: dict with `domain` and `rubric` keys
- **Labeling rubric**: Chosen responses are accurate ML explanations; rejected responses contain plausible but incorrect statements
- **Known biases**:
  - Responses tend to be formal/academic in tone
  - Rejected responses have clear factual errors (not subtle)
  - Domain limited to ML education
- **Safety/PII checks**: No PII detected; all content is educational synthetic text
- **Train/validation/test split method**: 80/20 split by prompt (no prompt appears in both train and val)
