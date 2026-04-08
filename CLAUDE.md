# Moonshine-DE — Custom German ASR Model

## Project
Fine-tuning Moonshine Tiny (27M) for German speech recognition, for use in the Hush Android dictation app.

## Key Files
- `hush-custom-moonshine-research.md` — Full research doc (datasets, architecture, plans, licensing)
- `moonshine-de/notebooks/moonshine_de_poc_kaggle.ipynb` — Iteration 1 notebook (PoC, 15h, 200 steps)
- `moonshine-de/notebooks/moonshine_de_iter2_kaggle.ipynb` — Iteration 2 notebook (100h, 2500 steps, train.py)
- `moonshine-de/configs/mailabs_german_poc.yaml` — Training config (T4 16GB)
- `moonshine-de/scripts/prepare_mailabs.py` — M-AILABS → HuggingFace Dataset converter
- `.env` — Kaggle API token (KGAT format, not used by CLI)

## Kaggle Push Workflow
```bash
# Push notebook (each notebook has its own push dir with kernel-metadata.json):
/Users/leon/Library/Python/3.9/bin/kaggle kernels push -p /private/tmp/claude/kaggle-push-v3    # iter1
/Users/leon/Library/Python/3.9/bin/kaggle kernels push -p /private/tmp/claude/kaggle-push-iter2  # iter2

# Check run status:
/Users/leon/Library/Python/3.9/bin/kaggle kernels status leonbubova/moonshine-de-poc-v3
/Users/leon/Library/Python/3.9/bin/kaggle kernels status leonbubova/moonshine-de-iter2
```
- Auth: `~/.kaggle/kaggle.json` (old-style username/key — the KGAT token in .env does NOT work with CLI v1.7.4.5)
- `kernel-metadata.json` controls GPU/internet/privacy settings
- Kaggle username: `leonbubova`

## Kaggle Gotchas
- **Internet must be ON** in notebook settings, otherwise git clone / pip install / wget all fail
- **GPU must be enabled** (T4 x2), otherwise nvidia-smi fails and training can't use CUDA
- "Save & Run All" commit runs can't be stopped mid-run
- `enable_gpu: true` and `enable_internet: true` in kernel-metadata.json set these for pushed runs

## Toolkit
- Based on: [pierre-cheneau/finetune-moonshine-asr](https://github.com/pierre-cheneau/finetune-moonshine-asr)
- Data loader expects HuggingFace `DatasetDict` saved with `save_to_disk()`, text column = `"sentence"`
- Training uses `Seq2SeqTrainer` with custom data collator
- **IMPORTANT:** Always use train.py from the toolkit — direct Seq2SeqTrainer has too many compatibility issues on Kaggle

## Known Bugs & Fixes
- **`group_by_length`:** Not supported in Kaggle's transformers — patch out of train.py with regex after clone
- **`load_from_disk` audio:** Column loses array/sampling_rate — re-cast with `dataset.cast_column("audio", Audio(sampling_rate=16000))`
- **Checkpoint sorting:** Use numeric sort `key=lambda p: int(p.name.split("-")[-1])`, not alphabetical
- **Direct Seq2SeqTrainer (ABANDONED):** Had cascading issues on Kaggle — `remove_unused_columns`, `pad_token`, `suppress_tokens` / `generation_config` incompatibility. Don't use this approach.

## Progress Log

### 2026-03-03 — Iteration 1 (PoC) COMPLETE
- **Data:** 15h MLS German (3251 train / 362 test), streamed from HuggingFace
- **Training:** 200 steps, lr=5e-5, batch 64, full model unfrozen, T4/P100 GPU
- **Results:** WER 72% (step 50) → **54.8% (step 200)**, loss 40→27
- **Key finding:** Model outputs German words (not English), loss decreases — pipeline works
- M-AILABS mirror (data.solak.de) was down, switched to MLS German
- train.py crashed on `group_by_length` — patched with regex after clone
- Eval cell crashed on `KeyError: 'array'` — need cast_column fix (applied in iter2)
- Kaggle kernel: `leonbubova/moonshine-de-poc-v3`

### 2026-03-03 — Iteration 2 PUSHED (overnight run)
- **Data:** 100h MLS German (streamed), 95/5 train/test split
- **Training:** 2500 steps, lr=5e-5, batch 64, full model unfrozen, single phase
- **Approach:** Back to train.py from toolkit (direct Seq2SeqTrainer abandoned after 3 failed attempts)
  - Failed attempts: `remove_unused_columns`, `pad_token`, `suppress_tokens`/`generation_config` errors
  - Lesson: the toolkit's train.py handles all edge cases internally — don't reinvent it
- **Config:** eval/save every 500 steps, warmup 50, constant_with_warmup schedule
- **Target:** WER < 40% (iter1 baseline: 54.8%)
- **Status:** Version 6 pushed, running on Kaggle (T4 GPU), ~6-7h expected
- **Kaggle kernel:** `leonbubova/moonshine-de-iter2`
- Eval cells include `cast_column` fix and numeric checkpoint sorting

### Kaggle constraints
- 30h GPU/week, 9h max per session, 1 GPU session at a time
- T4 has Tensor Cores (~1.5-2x faster FP16 than P100) — always prefer T4 x2
- Can close browser/laptop after push — runs on Kaggle servers independently

### Future ideas discussed
- Speaker adaptation: train on Leon's own voice as final step (1-3h personal data, AFTER general German training)
- Scale data to 500h+ (needs streaming-to-disk pipeline, not in-memory)
- Curriculum learning, LoRA adapters, two-phase (frozen encoder) — revisit after iter2 results
- 100h is a good sweet spot for now — more data has diminishing returns until architecture/hyperparams are tuned
