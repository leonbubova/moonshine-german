# Moonshine German — Fine-Tuning Moonshine for German ASR

Fine-tuning [Moonshine Tiny](https://github.com/usefulsensors/moonshine) (27M parameters) for German speech recognition, targeting on-device dictation on Android.

## Overview

Moonshine is a lightweight, fast ASR model designed for edge deployment. This project fine-tunes the English model on German speech data to enable accurate German dictation.

## Training

Training was done on Kaggle (T4 GPU) using the [finetune-moonshine-asr](https://github.com/pierre-cheneau/finetune-moonshine-asr) toolkit with HuggingFace's `Seq2SeqTrainer`.

**Iterations:**
| Iteration | Data | Steps | WER | Notes |
|-----------|------|-------|-----|-------|
| PoC (iter1) | 15h MLS German | 200 | 54.8% | Proof of concept — model outputs German |
| iter2 | 100h MLS German | 2,500 | — | Overnight run, full model unfrozen |
| iter3–iter6 | — | — | — | Continued experiments |

## Project Structure

```
moonshine-de/
  notebooks/       # Kaggle training notebooks (iter1–iter6, data prep)
  configs/         # Training config (YAML)
  scripts/         # Data preparation scripts
hush-custom-moonshine-research.md   # Full research document
CLAUDE.md                           # Dev notes & workflow
```

## Dataset Attribution

This project uses the following datasets for training:

- **MLS German** (Multilingual LibriSpeech) — [CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/)
  > Vineel Pratap, Qiantong Xu, Anuroop Sriram, Gabriel Synnaeve, Ronan Collobert. "MLS: A Large-Scale Multilingual Dataset for Speech Research." *Interspeech 2020*.

## License

This project is licensed under the [MIT License](LICENSE).

The training data (MLS German) is licensed under CC-BY-4.0. See attribution above.
