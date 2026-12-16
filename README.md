# Closed-form learned precision for uCBOpt, tested on LoRA fine-tuning

Post-internship extension of the learned-precision work in [MDV_spread](https://github.com/mariadass-gabriel/MDV_spread). This extension was carried out independently after the internship; it was not supervised and is not part of the internship report. In MDV_spread, the diagonal precision vartheta of the possibilistic optimizer uCBOpt is learned by a damped Picard fixed point with caps. Here a related condition is solved in closed form, and the resulting optimizer (**uCBOpt-SC**, called **D** in the files) is tested on LoRA fine-tuning of Qwen2.5-0.5B, with a protocol and a gain rule written before the runs. **The result is negative and preliminary**: D wins 1 of the 4 gain criteria where the rule asks for 2, and replacing the learned vartheta by a shuffled or per-tensor constant one shows no measurable difference on those criteria. All numbers below come from validation data with 3 seeds. The test split was never used and the confirmation runs were never launched.

## What is tested

For each LoRA coordinate, with `c = h + delta` (h: running mean of squared gradients) and `gamma = sqrt(q) + eps` (q: a second, faster running mean of squared gradients):

```
kappa * (c - vartheta)^2 = gamma^2 * vartheta
vartheta+ = ( gamma / (2 sqrt(kappa)) + sqrt(c + gamma^2 / (4 kappa)) )^2
vartheta  = c^2 / vartheta+                      (so 0 < vartheta < c, no cap needed)
eta      <- eta - rho * sqrt(kappa / vartheta) * g' / gamma,    g' = debiased mean gradient + delta * eta
```

The step also has safety clips (on `g'/gamma`, per tensor, and on the global norm). Model: Qwen2.5-0.5B, LoRA rank 8 on `q_proj` and `v_proj` (540,672 trainable parameters), output restricted to the answer letters. Code: [`src/optim.py`](src/optim.py). Base method: uCBOpt, from Singh, Wongso, Houssineau and Chérief-Abdellatif, [arXiv:2511.21223](https://arxiv.org/abs/2511.21223).

## Protocol

Full protocol and amendments: [`PREREGISTRATION.md`](PREREGISTRATION.md) (in French, like the other notes), design in [`DESIGN.md`](DESIGN.md), choices in [`DECISIONS.md`](DECISIONS.md).

- Training: 240 OpenBookQA (OBQA) examples, 4 epochs, batch 8 (120 steps), seeds 0, 1, 2.
- Evaluation: validation only. Each validation subsample (OBQA 500, ARC-Easy 400, ARC-Challenge 299, MMLU 300) is split into two fixed halves: one for tuning, one for the reported numbers.
- Compared: AdamW with temperature scaling (AdamW+T), IVON-LoRA, post-hoc diagonal Laplace, uCBOpt, uCBOpt-adapt, uCBOpt-diag, D, and two ablations of D where vartheta is shuffled inside each tensor or replaced by the tensor median at every step.
- Hyperparameters: one grid per method, scored by NLL on the tuning half with point predictions.
- Prediction: AdamW+T uses the point estimate. The other methods use a linearised predictive, `logits ~ N(f, s^2 J Sigma J^T)` with 100 draws, `Sigma = 1/(c - vartheta)` for the uCBOpt family and `1/(h + delta)` for IVON. `s^2` and the temperature are tuned on the OBQA tuning half.
- Gain rule: D must beat the best of AdamW+T and IVON-LoRA by at least one standard deviation on at least 2 of 4 criteria (worst-case AURC, out-of-domain AUROC, shifted NLL, NLL after 4-bit quantisation), or on the cost/quality frontier, with in-domain NLL not worse than AdamW+T.
- Amendments: A1 after the pilot, A2 after the first grid pass, **A3 after the first results** (a vector-ordering bug in D and two faulty ablations; affected runs redone, old outputs kept in `results/discarded/`, not to be cited), A4 to A6 exploratory, after version 1.

## Results

### Calibration and robustness (mean ± std over 3 seeds, validation)

Sources: `results/terrain1/f1_<method>_s{0,1,2}.json`, assembled in [`RESULTS_V1.md`](RESULTS_V1.md). NLL: lower is better. AURC (OBQA and ARC-Challenge pooled, score: top-two logit margin minus its standard deviation, margin alone without variance): lower is better. AUROC (OBQA against MMLU): higher is better. Shifted NLL: mean of ARC-Easy, ARC-Challenge, MMLU.

| Method | NLL OBQA | Shifted NLL | Worst-case AURC | AUROC OOD | NLL 4-bit |
|---|---|---|---|---|---|
| AdamW+T | 0.901 ± 0.030 | 1.060 ± 0.022 | 0.231 ± 0.004 | 0.704 ± 0.018 | 0.901 ± 0.030 |
| IVON-LoRA | 0.899 ± 0.010 | 1.002 ± 0.012 | 0.218 ± 0.002 | 0.653 ± 0.007 | 0.899 ± 0.010 |
| Diagonal Laplace (reference) | 0.899 ± 0.035 | 1.061 ± 0.026 | 0.223 ± 0.008 | 0.701 ± 0.017 | 0.899 ± 0.035 |
| uCBOpt (saturated, see below) | 0.875 ± 0.028 | 1.035 ± 0.036 | 0.209 ± 0.003 | 0.685 ± 0.016 | 0.876 ± 0.028 |
| uCBOpt-adapt | 0.873 ± 0.024 | 1.076 ± 0.042 | 0.215 ± 0.011 | 0.695 ± 0.024 | 0.874 ± 0.023 |
| uCBOpt-diag | 0.873 ± 0.023 | 1.045 ± 0.038 | 0.209 ± 0.006 | 0.694 ± 0.014 | 0.873 ± 0.023 |
| uCBOpt-diag, upper cap only | 0.885 ± 0.029 | 1.094 ± 0.042 | 0.218 ± 0.010 | 0.698 ± 0.029 | 0.884 ± 0.030 |
| uCBOpt-diag, lower cap only | 0.909 ± 0.015 | 1.005 ± 0.008 | 0.222 ± 0.004 | 0.661 ± 0.007 | 0.908 ± 0.015 |
| **D (uCBOpt-SC)** | 0.872 ± 0.023 | 1.071 ± 0.043 | 0.214 ± 0.009 | 0.690 ± 0.027 | 0.871 ± 0.024 |
| D, vartheta shuffled | 0.877 ± 0.018 | 1.071 ± 0.043 | 0.215 ± 0.009 | 0.689 ± 0.029 | 0.876 ± 0.019 |
| D, vartheta constant per tensor | 0.877 ± 0.019 | 1.071 ± 0.043 | 0.215 ± 0.009 | 0.689 ± 0.029 | 0.876 ± 0.020 |

uCBOpt was run with vartheta = 0.1 delta: its median vartheta/c is 0.08 and it is declared saturated.

### Gain rule (source: `results/v1_criteria.json`)

| Criterion | D | Best baseline | Met |
|---|---|---|---|
| Worst-case AURC | 0.214 ± 0.009 | IVON-LoRA 0.218 ± 0.002 | no |
| AUROC OOD | 0.690 ± 0.027 | AdamW+T 0.704 ± 0.018 | no |
| Shifted NLL | 1.071 ± 0.043 | IVON-LoRA 1.002 ± 0.012 | no (IVON better) |
| NLL after 4-bit quantisation | 0.871 ± 0.024 | IVON-LoRA 0.899 ± 0.010 | yes |

**1 criterion of 4, rule not met** (in-domain NLL condition satisfied: 0.872 against 0.901 for AdamW+T). The criterion that is met is nearly the in-domain NLL again, since quantisation changes it by at most 0.001. The cost/quality branch of the rule was not defined numerically in advance and was not evaluated. A looser threshold set for deciding whether to launch the final run (at least 1 criterion) was met, but the final run was not launched.

### Is the learned vartheta informative?

- Ablations: none of the four gain criteria moves by one standard deviation. Over all computed metrics, one gap reaches it: MMLU accuracy with the linearised predictive, 0.353 against 0.342 for the per-tensor constant, in favour of the learned vartheta.
- The value of vartheta is largely set by optimizer constants: a coordinate with zero gradient ends at vartheta/c = 0.856, and 72.5% of coordinates are within 1% of that value (`results/diag/theta_constantes.json`).
- Sweep of kappa (0.03, 0.01, 0.003; point-estimate predictions; learned vartheta against shuffled, at the retained learning rate 0.03): largest gap 0.26 standard deviation on NLL, AURC and AUROC; kappa = 0.003 saturates (`results/kappa/`, [`RESULTS_KAPPA.md`](RESULTS_KAPPA.md)).
- vartheta in the predictive variance only, without retraining: largest gap 0.14 standard deviation at kappa = 0.03 and 0.01. This test has very little power (`results/kappa_pred/`, [`RESULTS_KAPPA.md`](RESULTS_KAPPA.md)).

### Merging and sequential learning (mean NLL over tasks, validation)

| Use of vartheta | D, vartheta | D, shuffled | Other references |
|---|---|---|---|
| Merging 3 LoRAs (OBQA, BoolQ, WinoGrande-S) | 0.766 ± 0.004 | 0.770 ± 0.003 | uniform 0.769, curvature c 0.765, TIES 0.757, one LoRA per task 0.747 |
| Sequential OBQA then BoolQ | 0.778 ± 0.010 | 0.778 ± 0.008 | no penalty 0.777, Fisher penalty 0.774 |

Sources: `results/terrain2/fusion_s{0,1,2}.json`, `results/terrain2seq/`.

### Cost

Training takes 28 s for D against 21 s for AdamW and IVON (median over seeds), with the same 960 per-example gradients and a 5.8 GB MPS memory peak (`results/terrain1/*.json`). Prediction: 0.0070 s per example for the point estimate, 0.0341 s for the linearised predictive (`results/timing/predict_time.json`).

## Limitations

- Small model (0.5B), 240 training examples, 120 steps, a single training task. The 1.5B model was never run.
- Validation only, 3 seeds; "one standard deviation" is a weak threshold. These are not confirmation results.
- Ablations were corrected after first results had been seen (amendment A3).
- Unequal tuning, in favour of D: 32 grid configurations for D (plus a round of option selection), 10 for IVON, 8 for each other uCBOpt variant, 6 for AdamW (`results/grid/`).
- The linearised predictive uses 100 draws: changing only the draw seed moves NLL by up to 0.0047, the same order as several gaps in the table.
- 4-bit quantisation is simulated on the LoRA weights only; Laplace is the diagonal post-hoc version.
- This repository starts from a single commit. The protocol was committed before the runs in a local history that is not published, so that ordering cannot be checked from here.
- Not published: the third-party paper sources and the internship report that `DESIGN.md` refers to under `ressources/`, and model weights and checkpoints.

## Structure

```
src/               model and LoRA, optimizers, predictive and metrics, merging, data, runner
scripts/           grids, final runs, sweeps, aggregation and reports
configs/           one JSON per run
results/           one JSON per run, console logs, summaries, discarded outputs
figures/           diagnostic figures
tests/             unit tests
RESULTS_V1.md      version 1 tables and notes
RESULTS_KAPPA.md   exploratory kappa sweep and variance diagnostics
PROGRESS.md        commands run and their output
setup.sh           environment, models and datasets
```

## Setup

Hardware used: Apple M4 Pro with 24 GB of unified memory, macOS 26.4, Python 3.12, PyTorch 2.15 on MPS. The code was not tried on CUDA or CPU.

`setup.sh` expects Homebrew's `python3.12` on Apple Silicon. It creates `.venv`, downloads Qwen2.5-0.5B and 1.5B into `hf_cache/` and the datasets into `data/`. It installs the pinned versions of `requirements.txt`; the full environment used is in `requirements.lock.txt`, which the script overwrites.

```bash
bash setup.sh
```

```bash
source .venv/bin/activate
```

```bash
export PYTORCH_ENABLE_MPS_FALLBACK=1 HF_HOME=$PWD/hf_cache HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
```

```bash
pytest -q tests/
```

## Usage

Rebuild the version 1 tables from the published run files (seconds, no training). `aggregate.py` runs on a fresh clone; `make_results.py` also reads a dataset file from `data/`, so run `setup.sh` first. With both, `RESULTS_V1.md` comes out identical to the committed one.

```bash
python scripts/aggregate.py
```

```bash
python scripts/make_results.py
```

Rerun experiments. A run whose final JSON already exists is skipped, so move the corresponding folder out of `results/` first. The version 1 training runs took 8.0 h of active time in total (`results/clock.json`).

| Step | Command | Outputs |
|---|---|---|
| Hyperparameter grids | `python scripts/grid.py` | `results/grid/` |
| Options of D | `python scripts/select_d.py` | `results/select/` |
| Calibration and robustness | `python scripts/final1.py` | `results/terrain1/` |
| One LoRA per task, merging, sequential | `python scripts/terrain2.py per_task`, then `fusion`, then `seq` | `results/terrain2/`, `results/terrain2seq/` |
| Kappa sweep | `python scripts/kappa_sweep.py`, then `python scripts/kappa_report.py` | `results/kappa/`, `RESULTS_KAPPA.md` |
| vartheta in the variance | `python scripts/kappa_pred.py --all`, `python scripts/kappa_pred_report.py` | `results/kappa_pred/` |
| Variance diagnostic | `python scripts/kappa_cov.py --all`, `python scripts/kappa_cov_report.py` | `results/kappa_pred/cov/` |

The sweep and variance reports read checkpoints (`results/ckpt/`), which are not published: they need the corresponding runs to be redone.

## Related

- Method and earlier experiments: [MDV_spread](https://github.com/mariadass-gabriel/MDV_spread)
- Reproduction of the baseline: [MDV_reprod](https://github.com/mariadass-gabriel/MDV_reprod)
