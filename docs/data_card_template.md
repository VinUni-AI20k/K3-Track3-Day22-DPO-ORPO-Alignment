# Data Card
 
 - **Dataset name**: Machine Learning & Deep Learning Preference Alignment Dataset
 - **Source**: Hand-curated technical educational QA dataset for Transformer & ML alignment.
 - **License/permission**: Educational / Open Research Use.
 - **Schema**: 
   - `prompt` (str, non-empty): User inquiry or instructional query.
   - `chosen` (str, non-empty): Accurate, high-quality, technically sound response.
   - `rejected` (str, non-empty): Suboptimal, inaccurate, or hallucinated response.
   - `metadata` (dict): Optional metadata containing `domain` and `rubric`.
 - **Labeling rubric**: Technical correctness, conceptual clarity, depth, and absence of hallucinations.
 - **Known biases**: Focused heavily on core Machine Learning / NLP topics; potential length bias in chosen responses.
 - **Safety/PII checks**: Filtered for API keys, credentials, emails, and phone numbers.
 - **Train/validation/test split method**: Deterministic prompt-grouped splitting with seed=42 to guarantee zero prompt leakage between train and evaluation sets.

