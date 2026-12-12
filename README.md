# HW4 · Ukrainian School Math with Small LLMs (UCU AI 2026)

Report: `report.md`, published with GitHub Pages from the course template
(`index.html`, `assets/`, `.github/` are the unchanged template files).

Kaggle: <https://www.kaggle.com/competitions/ukrainian-school-math-slm-hw4-ucu-ai-2026>

Goal: make `google/gemma-3-4b-it` or `INSAIT-Institute/MamayLM-Gemma-3-4B-IT-v1.0`
solve grade-5 math word problems in Ukrainian.

## Layout

```
src/hw4/
  answers.py    canonical answer format (int / decimal with dot / reduced a/b)
  executor.py   runs the Python code written by the model (time and memory limits)
  prompts.py    prompting strategies
  engine.py     batched generation: vLLM or transformers
  pipeline.py   solve a dataframe, self-consistency voting
  evaluate.py   accuracy per skill, error analysis against typical_errors
  data.py       loading, fixed validation split, few-shot selection
  synth.py      our own generator of synthetic problems (training data only)
  sft.py        keeps teacher solutions whose code gives the reference answer
data/val_ids.txt   fixed validation split (306 rows of train.csv, stratified by skill)
notebooks/
  01_prompting.ipynb               strategies x models on validation + first submission
  02_teacher_data.ipynb            Qwen3-4B writes code solutions for pool + synthetic problems
  03_sft_lora.ipynb                Unsloth QLoRA on MamayLM, push adapter + merged model to HF
  04_finetuned_eval_submit.ipynb   fine-tuned model on validation, final submission
tests/              CPU tests for parsing / formatting / execution
results/            validation predictions of every run (val_<model>_<strategy>.csv)
scripts/            ensemble.py (majority vote), make_report_figures.py (images/ for the report)
```

## Run on Kaggle

1. New notebook → *Accelerator: GPU T4 x2*, *Internet: on*, add the competition data.
2. Add-ons → Secrets → `HF_TOKEN` (Hugging Face token; accept the Gemma 3 licence first).
3. Import a notebook from `notebooks/` and *Run all*. The notebook clones this repository.

Local tests (CPU): `HW4_DATA=<folder with train.csv> PYTHONPATH=src python -m pytest tests`

## Answer format

The model computes the value; `answers.py` only writes it in the canonical form.
For a non-integer value the form follows the problem, as in train.csv: decimals if the
statement contains decimal numbers (`8,586 × 1000`), otherwise a reduced fraction
(`926 : 1000` → `463/500`).
