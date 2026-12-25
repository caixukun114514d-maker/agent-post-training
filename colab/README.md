# Running Agent Post-Training (Stage 5B Eval & Optional Stage 5A RLVR) on Google Colab

Move Stage 5B unified 7-benchmark evaluation (and optional stronger Stage 5A RLVR retraining) off local GPU onto Google Colab Linux GPUs (`T4 16GB`, `L4 24GB`, or `A100/H100 40GB+`) with **100% Phase 2 protocol equivalence** (`Qwen/Qwen3-4B-Instruct-2507`, Greedy `T=0.0`, `max_tokens=768`, `max_turns=8`, no prefill, stop=`["<tool_response>"]`).

## 3-Step Run Instructions

### Step 1 — Pack a Clean, Slimmed Bundle Locally
Run `scripts/pack_for_colab.py` from `agent-post-training/` using the project `.venv` Python:

```powershell
# Preview exact file list and sizes without writing an archive
.\.venv\Scripts\python.exe scripts/pack_for_colab.py --mode eval-only --dry-run

# Mode A (default): Stage 5B eval of all 5 locally trained RLVR adapters (~1.50 GB slimmed vs 8.92 GB raw)
.\.venv\Scripts\python.exe scripts/pack_for_colab.py --mode eval-only

# Mode B: Lightweight train+eval bundle with sft_main + full data/ (~388 MB slimmed vs 1.87 GB raw)
.\.venv\Scripts\python.exe scripts/pack_for_colab.py --mode train-and-eval
```

Optional flags:
- `--exclude-adapters`: omit checkpoints for an ultra-light code+data bundle (~90 MB, or ~18 MB with `--exclude-dense-index`), uploading adapters separately.
- `--exclude-dense-index`: skip `data/research/dense_index/dense.faiss` (72 MB); Colab rebuilds it on GPU in ~15–25s.
- `--no-slim-adapters`: keep full 1.75 GB PEFT checkpoints instead of losslessly stripping the unmodified `base_model.model.lm_head.base_layer.weight` (verified `0.0` parameter/logit diff).

Upload the generated `.zip` from `outputs/colab_bundle/` via **either** channel:
- **Fastest (GitHub Release — recommended, zero OAuth popup on Colab)**: all 5 slimmed RLVR adapters (~1.44 GB) fit inside one `< 2 GiB` GitHub Release asset:
  ```powershell
  gh release create v0.2-colab-eval-bundle outputs/colab_bundle/agent_posttrain_colab_eval_only.zip --title "Stage 5B Slimmed Eval Bundle"
  ```
- **Google Drive / Direct Upload**: upload the `.zip` to Google Drive at `/MyDrive/agent-post-training/` and set `USE_DRIVE = True` (Cell 1) + `BUNDLE_SOURCE = "drive"` (Cell 2), or set `BUNDLE_SOURCE = "upload"`.

### Step 2 — Launch Notebook on Google Colab GPU
1. Open [`colab/run_agent_posttrain_colab.ipynb`](run_agent_posttrain_colab.ipynb) in [Google Colab](https://colab.research.google.com) (note: existing `colab/agent_post_training_colab.ipynb` remains untouched for the scratch-retrain flow).
2. Select **Runtime → Change runtime type → GPU** (recommended order: **A100** → **L4** → **T4**).
3. Run cells in order:
   - **Cell 1**: Auto-detects GPU tier (`A100/H100` / `L4` / `T4`), configures batched greedy eval (`EVAL_BATCH_SIZE` = `24` / `12` / `4` / `1`), defines live-streaming `_run_stream()`, sets `HF_HUB_ENABLE_HF_TRANSFER=1`, and optionally mounts Google Drive (`USE_DRIVE = True`) for disconnect-safe syncing.
   - **Cell 2**: Downloads & unpacks the bundle (default `BUNDLE_SOURCE = "url"` via `curl -fL` from GitHub Release; also supports `"drive"`, `"upload"`, `"git"`), overlays latest `origin/main` `src/scripts/configs/tests` via `SYNC_LATEST_CODE_FROM_GIT = True` (so code updates apply without re-uploading the 1.41 GiB adapter zip), installs Colab-safe Linux GPU packages without touching Colab's CUDA PyTorch (Python 3.12 & 3.13 compatible), rebuilds `dense.faiss` on GPU if omitted, and runs `pytest -q`.
   - **Cell 3**: Runs batched Stage 5B unified 7-benchmark evaluation (`--batch-size`, automatic CUDA OOM half-splitting, live streamed chunk progress) across all 5 RLVR models (`grpo`, `dr_grpo`, `dapo`, `gspo`, `gigpo`) with `--resume --skip-if-done` and syncs each finished `outputs/eval/<tag>/` immediately to Drive/persist storage.
   - **Cell 4 *(optional)***: Flip `RUN_STAGE5A_RETRAIN = True` (with `RL_STEPS = 12` or `6`) to retrain all 5 RLVR algorithms on Colab GPU and re-evaluate them.

### Step 3 — Generate 10-Model Report & Sync Results Back Locally
Run **Cell 5** to generate:
- `outputs/eval/EXPERIMENT_MASTER_REPORT.md`
- 300dpi figures in `docs/figures/` (`qwen3_4b_benchmark_comparison.png`, `qwen3_4b_sft_curves.png`, `qwen3_4b_rl_curves.png`)
- `colab_results_stage5b.zip` (auto-saved to Drive + triggered for 1-click browser download)

Extract `colab_results_stage5b.zip` into your local `agent-post-training/` directory to merge all Stage 5B scores, trajectories, curves, and figures cleanly back into the repo.

## GPU Auto-Configuration Matrix

| Colab GPU | VRAM | Eval `torch_dtype` | Eval `--batch-size` | Eval `4-bit` | `--dense-device` | Stage 5A Retrain `4-bit` | Default `RL_STEPS` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **A100 / H100** | 40–80 GB | `bfloat16` | `24` | `False` | `cuda` | `False` | `12` |
| **L4** | 24 GB | `bfloat16` | `12` | `False` | `cuda` | `True` | `12` |
| **T4** (Turing SM 7.5) | 16 GB | `float16` | `4` | `False` *(~9.5 GB merged; set `True` for 4-bit)* | `cpu` | `True` | `6` |
| **CPU** *(fallback)* | — | `float32` | `1` | `False` | `cpu` | `False` | `6` |
