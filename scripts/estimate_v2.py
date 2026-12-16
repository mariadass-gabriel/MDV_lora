"""Durée estimée de la version 2 à partir des temps mesurés en version 1 (results/). Écrit results/estimate_v2.json.

C'est une extrapolation : les hypothèses de taille sont dans ASSUME, les temps viennent des JSON. Aucun exemple de test n'est lu
(les tailles de test viennent de data/*/test/dataset_info.json).
"""
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
SEEDS = [0, 1, 2]
ASSUME = dict(n_train=2000, epochs=4, bs=8, n_seeds=3, mmlu_test_subset=1000, val_cal_obqa=250)
LABELS = ["adamw", "ivon", "ucbopt", "adapt", "diag", "diag_hi", "diag_lo", "d", "d_shuffle", "d_const"]


def runs(d, pattern):
    return [json.loads((ROOT / d / f"{pattern.format(s=s)}.json").read_text()) for s in SEEDS]


def med(v):
    return float(np.median(v))


def split_size(task, split):
    j = json.loads((ROOT / "data" / task / split / "dataset_info.json").read_text())
    return int(j["splits"][split]["num_examples"])


def steps(n_train):
    return math.ceil(n_train / ASSUME["bs"]) * ASSUME["epochs"]


def main():
    ns = ASSUME["n_seeds"]
    n_eval_v1 = 1000  # val-cal OBQA 250 + val-éval OBQA 250, ARC-E 200, ARC-C 150, MMLU 150 (PREREGISTRATION A1)
    sizes = {t: split_size(t, "test") for t in ("obqa", "arc_easy", "arc_challenge")}
    n_eval_v2 = ASSUME["val_cal_obqa"] + sum(sizes.values()) + ASSUME["mmlu_test_subset"]
    # --- terrain 1
    t1 = {}
    for lab in LABELS:
        rs = runs("results/terrain1", f"f1_{lab}_s{{s}}")
        train = med([r["train"]["step_time_median"] for r in rs]) * steps(ASSUME["n_train"])
        ev = med([r["eval"]["eval_time"] for r in rs]) / n_eval_v1 * n_eval_v2
        extra = med([r["wall_time"] - r["train"]["train_time"] - r["eval"]["eval_time"] - r.get("laplace", {}).get("eval_time", 0) - r.get("laplace", {}).get("fisher_time", 0) for r in rs])
        lap = 0.0
        if lab == "adamw":
            lap = med([r["laplace"]["fisher_time"] for r in rs]) / 240 * ASSUME["n_train"] + med([r["laplace"]["eval_time"] for r in rs]) / n_eval_v1 * n_eval_v2
        t1[lab] = dict(train_s=train, eval_s=ev, other_s=extra, laplace_s=lap, total_s=train + ev + extra + lap)
    t1_total = ns * sum(v["total_s"] for v in t1.values())
    # --- terrain 2
    n_train_task = dict(obqa=ASSUME["n_train"], boolq=ASSUME["n_train"], winogrande_s=min(ASSUME["n_train"], split_size("winogrande_s", "train")))
    # évaluation MAP par tâche : temps V1 (3 tâches, 250+150+200 cal et autant en éval) rapporté au nombre d'exemples
    n_t2_v1 = 500 + 300 + 400
    n_t2_v2 = (250 + sizes["obqa"]) + (150 + 1000) + (200 + split_size("winogrande_s", "test"))
    t2_eval = med([r["eval"]["eval_time"] for r in runs("results/terrain2", "t2_d_obqa_s{s}")]) / n_t2_v1 * n_t2_v2
    per_task = 0.0
    for t, n in n_train_task.items():
        for m in ("adamw", "d"):
            rs = runs("results/terrain2", f"t2_{m}_{t}_s{{s}}")
            per_task += med([r["train"]["step_time_median"] for r in rs]) * steps(n) + med([r["wall_time"] - r["train"]["train_time"] - r["eval"]["eval_time"] for r in rs]) + t2_eval
    per_task *= ns
    seq_rs = runs("results/terrain2seq", "sq_vartheta_lam1_s{s}")
    seq_train = med([r["train"]["step_time_median"] for r in seq_rs]) * steps(ASSUME["n_train"])
    seq_other = med([r["wall_time"] - r["train"]["train_time"] - r["eval"]["eval_time"] for r in seq_rs])
    seq_one = seq_train + seq_other + t2_eval * (n_t2_v2 - 200 - split_size("winogrande_s", "test")) / n_t2_v2
    seq_frozen = 7 * ns * seq_one  # λ figés : 6 pénalités + aucune
    seq_full = 25 * ns * seq_one  # λ re-réglés sur val-cal : 6 x 4 + 1
    fusion = ns * 11 * t2_eval  # 11 modèles fusionnés ou de référence par graine
    # --- 1,5B : extrapolation par la taille des poids, aucune mesure
    w = {k: sum(f.stat().st_size for f in (ROOT / "hf_cache/hub" / f"models--Qwen--Qwen2.5-{k}").rglob("*.safetensors")) for k in ("0.5B", "1.5B")}
    ratio = w["1.5B"] / w["0.5B"]
    big = ns * ratio * sum(t1[lab]["total_s"] - t1[lab]["laplace_s"] for lab in ("adamw", "ivon", "d"))
    # --- sensibilité (validation, graines 0 à 2) : grille κ au ρ retenu
    g = runs("results/grid", "g_d_k1_lr0.01_h0.0003_s{s}")
    sens = 4 * ns * (med([r["train"]["step_time_median"] for r in g]) * steps(ASSUME["n_train"]) + med([r["wall_time"] - r["train"]["train_time"] for r in g]))
    h = lambda s: round(s / 3600, 2)
    res = dict(assume=ASSUME, test_sizes=sizes, n_eval_terrain1=n_eval_v2, weight_ratio_15B=ratio,
               hours=dict(terrain1=h(t1_total), sensibilite_kappa=h(sens), terrain2_par_tache=h(per_task), terrain2_fusion=h(fusion), terrain2_sequentiel_lambda_figes=h(seq_frozen),
                          terrain2_sequentiel_lambda_regles=h(seq_full), total_05B=h(t1_total + sens + per_task + fusion + seq_frozen), modele_15B_extrapole=h(big)),
               terrain1_par_run_s={k: round(v["total_s"]) for k, v in t1.items()})
    (ROOT / "results/estimate_v2.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
