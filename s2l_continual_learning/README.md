# Continual Learning for Qwen3-8B with Small-to-Large (S2L) Replay

Sequential 4-stage QLoRA fine-tuning of `Qwen/Qwen3-8B` across **GSM8K**, **Spider**, **XSum**, and **MedQA**, comparing S2L proxy trajectory clustering (`Qwen/Qwen3-1.7B`) against uniform random replay at 2% and 5% memory budgets.

## Pipeline
1. `notebooks/1_prepare_data.ipynb` — Freezes 7,000-example train splits and uploads to Hugging Face Dataset Hub.
2. `notebooks/2_s2l_selection.ipynb` — Logs 8-checkpoint proxy loss trajectories and clusters with K-Means (`k=30`).
3. `notebooks/3_train_sequential.ipynb` — Runs 4-stage sequential 4-bit QLoRA training with stage resumption and loss logging.
4. `notebooks/4_evaluate.ipynb` — Computes the 4×4 accuracy matrix, Average Accuracy (ACC), and Backward Transfer (BWT).
