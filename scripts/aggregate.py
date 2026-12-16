"""Agrège results/ en tableaux Markdown (RESULTS_V1.md) et figures. Aucun chiffre n'est écrit à la main : tout vient de results/."""
import glob
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
SEEDS = [0, 1, 2]
LABELS = ["adamw", "ivon", "ucbopt", "adapt", "diag", "diag_hi", "diag_lo", "d", "d_shuffle", "d_const"]
THETA = LABELS[2:]  # méthodes avec ϑ
NAMES = {"adamw": "AdamW+T", "ivon": "IVON-LoRA", "ucbopt": "uCBOpt", "adapt": "uCBOpt-adapt", "diag": "uCBOpt-diag", "diag_hi": "uCBOpt-diag, cap haut seul", "diag_lo": "uCBOpt-diag, cap bas seul",
         "d": "D (uCBOpt-SC)", "d_shuffle": "D, ϑ mélangé", "d_const": "D, ϑ constant/couche", "laplace": "Laplace diag. (réf.)"}
# critère : (clé, sens) ; sens +1 = plus grand est meilleur
CRIT = {"AURC pire cas": ("aurc_worstcase", -1), "AUROC hors domaine": ("auroc_ood", +1), "NLL décalé": ("nll_shift", -1), "NLL quant. 4 bits": ("nll_quant4", -1)}


def saturation(lab):
    """Fraction moyenne hors [0,1 ; 0,9] sur les 50 % derniers points de mesure (graines 0 à 2), None si sans ϑ."""
    v = []
    for s in SEEDS:
        r = load("results/terrain1", f"f1_{lab}_s{s}")
        if r and r["status"] == "ok" and r["train"]["theta_stats"]:
            ts = r["train"]["theta_stats"]
            v.append(np.mean([x["frac_outside"] for x in ts[len(ts) // 2:]]))
    return float(np.mean(v)) if v else None


def name(lab):
    sat = saturation(lab) if lab != "laplace" else None
    return NAMES[lab] + (" † saturée" if sat is not None and sat > 0.5 else "")


def load(d, name):
    f = ROOT / d / f"{name}.json"
    return json.loads(f.read_text()) if f.exists() else None


def pick(r, label):
    """Bloc de métriques à rapporter : linéarisé pour les méthodes à variance, MAP+T pour AdamW."""
    e = r["eval"]
    if label == "laplace":
        return r["laplace"]["lin"]
    return e["lin"] if "lin" in e else e["map"]


def ms(v, f="{:.3f}"):
    v = np.array(v, float)
    if len(v) == 0:
        return "n/a"
    return (f + " ± " + f).format(v.mean(), v.std(ddof=1) if len(v) > 1 else 0.0)


def t1_values(label, key, tag=None):
    out = []
    for s in SEEDS:
        r = load("results/terrain1", f"f1_{label.replace('laplace', 'adamw')}_s{s}")
        if r is None or r["status"] != "ok":
            continue
        if label == "laplace":
            blk = r["laplace"]["lin"]
        elif tag == "map":
            blk = r["eval"]["map"]
        else:
            blk = pick(r, label)
        out.append(blk[key] if key in blk else blk["per_set"]["obqa"][key])
    return out


def better(a, b, sense):
    """a meilleur que b d'au moins 1 écart type (max des deux écarts types, ddof=1)."""
    if len(a) < 2 or len(b) < 2:
        return False
    gap = (np.mean(a) - np.mean(b)) * sense
    sd = max(np.std(a, ddof=1), np.std(b, ddof=1))
    return bool(gap >= sd and gap > 0)


def table_terrain1(md):
    md.append("## Terrain 1 : calibration et robustesse (val-éval, graines 0 à 2, moyenne ± écart type)\n")
    md.append("Prédictif : MAP+T pour AdamW+T ; linéarisé (s² puis T réglés sur val-cal OBQA) pour les autres. Quantification 4 bits simulée (blocs de 64). Laplace = diagonal post-hoc (repli déclaré).\n")
    md.append("| Méthode | NLL OBQA | Acc OBQA | ECE OBQA | Brier OBQA | AURC pire cas ↓ | AURC max-softmax ↓ | AUROC OOD ↑ | NLL décalé ↓ | NLL 4 bits ↓ | s² | n |")
    md.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for lab in LABELS[:2] + ["laplace"] + LABELS[2:]:
        n = len(t1_values(lab, "nll_id"))
        if n == 0:
            continue
        s2 = []
        for s in SEEDS:
            r = load("results/terrain1", f"f1_{lab.replace('laplace', 'adamw')}_s{s}")
            if r and r["status"] == "ok":
                s2.append((r["laplace"] if lab == "laplace" else r["eval"]).get("s2", 0.0))
        md.append(f"| {name(lab)} | " + " | ".join(ms(t1_values(lab, k)) for k in ["nll_id", "acc_id", "ece_id", "brier", "aurc_worstcase", "aurc_maxsoftmax", "auroc_ood", "nll_shift", "nll_quant4"]) + f" | {np.median(s2):.1e} | {n} |")
    md.append("")
    md.append("† saturée : plus de la moitié des coordonnées hors de [0,1 ; 0,9] (SPEC.md) ; variante écartée des conclusions, chiffres gardés pour mémoire.\n")
    md.append("MAP + T de chaque méthode (même solution, sans variance) :\n")
    md.append("| Méthode | NLL OBQA | AURC max-softmax ↓ | AUROC OOD ↑ | NLL décalé ↓ | NLL 4 bits ↓ |")
    md.append("|---|---|---|---|---|---|")
    for lab in LABELS:
        v = t1_values(lab, "nll_id", "map")
        if v:
            md.append(f"| {name(lab)} | " + " | ".join(ms(t1_values(lab, k, "map")) for k in ["nll_id", "aurc_maxsoftmax", "auroc_ood", "nll_shift", "nll_quant4"]) + " |")
    md.append("")


def table_per_set(md):
    sets = [("arc_easy", "ARC-E"), ("arc_challenge", "ARC-C"), ("mmlu", "MMLU")]
    md.append("## Terrain 1 : détail par jeu décalé (val-éval, même prédictif que ci-dessus)\n")
    md.append("| Méthode | " + " | ".join(f"{n} NLL | {n} acc | {n} ECE | {n} Brier" for _, n in sets) + " |")
    md.append("|---|" + "---|" * (4 * len(sets)))
    for lab in LABELS[:2] + ["laplace"] + LABELS[2:]:
        rs = [load("results/terrain1", f"f1_{lab.replace('laplace', 'adamw')}_s{s}") for s in SEEDS]
        blks = [pick(r, lab) for r in rs if r and r["status"] == "ok"]
        if blks:
            md.append(f"| {name(lab)} | " + " | ".join(ms([b["per_set"][k][m] for b in blks]) for k, _ in sets for m in ("nll", "acc", "ece", "brier")) + " |")
    md.append("")


def table_cost(md):
    md.append("## Coût (graines 0 à 2, médiane)\n")
    md.append("| Méthode | gradients par exemple (pas × lot) | temps/pas médian (s) | temps d'entraînement (s) | pic MPS entraînement (Go) | pic MPS après évaluation (Go) | pic RSS (Go) | prédictif linéarisé (s/exemple) |")
    md.append("|---|---|---|---|---|---|---|---|")
    for lab in LABELS:
        rs = [load("results/terrain1", f"f1_{lab}_s{s}") for s in SEEDS]
        rs = [r for r in rs if r and r["status"] == "ok"]
        if not rs:
            continue
        g = lambda f: np.median([f(r) for r in rs])
        lin = [r["eval"].get("lin_time_per_example") for r in rs if r["eval"].get("lin_time_per_example")]
        md.append(f"| {NAMES[lab]} | {int(g(lambda r: r['train']['n_grads']))} | {g(lambda r: r['train']['step_time_median']):.3f} | {g(lambda r: r['train']['train_time']):.0f} | {g(lambda r: r['train']['peak_mem']['mps']):.1f} | {g(lambda r: r['peak_mem_after_eval']['mps']):.1f} | {g(lambda r: r['train']['peak_mem']['rss']):.1f} | " + (f"{np.median(lin):.3f}" if lin else "n/a (MAP)") + " |")
    lp = [load("results/terrain1", f"f1_adamw_s{s}") for s in SEEDS]
    lp = [r for r in lp if r and r["status"] == "ok" and "laplace" in r]
    if lp:
        md.append("")
        md.append(f"Laplace diagonal (post-hoc, en plus du coût d'AdamW) : Fisher exact sur les {lp[0]['cfg']['n_train']} exemples d'entraînement en {np.median([r['laplace']['fisher_time'] for r in lp]):.0f} s (3 gradients par exemple, soit {3 * lp[0]['cfg']['n_train']} gradients individuels ; par lot de 16 : une passe avant et 3 passes arrière) ; évaluation avec réglage de ν en {np.median([r['laplace']['eval_time'] for r in lp]):.0f} s.")
    md.append("")
    f = ROOT / "results/timing/predict_time.json"
    if f.exists():
        t = json.loads(f.read_text())
        md.append(f"Prédiction mesurée à part (`scripts/time_pred.py`, {t['n_examples']} exemples, médiane de {t['repeats']} répétitions) : MAP {t['map_s_per_example']:.4f} s/exemple ; linéarisé {t['lin_s_per_example']:.4f} s/exemple. IVON est évalué avec le même prédictif linéarisé (pas d'échantillons de poids).\n")
    md.append("Mémoire : entraînement = maximum relevé tous les 10 pas ; après évaluation = mémoire réservée par le pilote MPS en fin de run (pour AdamW+T, inclut Laplace). Limite : 16 Go.\n")


def table_cost_t2(md):
    md.append("## Coût du terrain 2 (graines 0 à 2, médiane)\n")
    md.append("| Run | gradients par exemple | temps/pas (s) | temps total du run (s) | pic MPS entraînement (Go) |")
    md.append("|---|---|---|---|---|")
    rows = [(f"{m} sur {t}", "results/terrain2", f"t2_{m}_{t}_s{{s}}") for m in ("adamw", "d") for t in ("obqa", "boolq", "winogrande_s")]
    rows += [("D sur BoolQ, sans pénalité", "results/terrain2seq", "sq_none_s{s}"), ("D sur BoolQ, pénalité ϑ λ=1", "results/terrain2seq", "sq_vartheta_lam1_s{s}"), ("D sur BoolQ, pénalité Fisher λ=1", "results/terrain2seq", "sq_fisher_lam1_s{s}")]
    for label, d, pat in rows:
        rs = [load(d, pat.format(s=s)) for s in SEEDS]
        rs = [r for r in rs if r and r["status"] == "ok"]
        if rs:
            g = lambda f: np.median([f(r) for r in rs])
            md.append(f"| {label} | {int(g(lambda r: r['train']['n_grads']))} | {g(lambda r: r['train']['step_time_median']):.3f} | {g(lambda r: r['wall_time']):.0f} | {g(lambda r: r['train']['peak_mem']['mps']):.1f} |")
    md.append("")
    md.append("Une fusion ne demande aucun gradient en plus des LoRA par tâche (sauf la Fisher post-hoc). Séquentiel : la pénalité ω demande ϑ ou c (gratuits après D) ou une Fisher post-hoc.\n")


def table_layers(md):
    """ϑ/c par couche pendant l'entraînement : CSV complet dans results/theta_par_couche.csv, résumé et figure pour D."""
    names = [f"L{l}.{n}.{f}" for l in range(24) for n in ("q_proj", "v_proj") for f in "AB"]
    lines = ["methode,graine,pas,tenseur,p05,mediane,p95,fraction_hors"]
    hist = {}
    for lab in THETA:
        for s in SEEDS:
            r = load("results/terrain1", f"f1_{lab}_s{s}")
            if not (r and r["status"] == "ok" and r["train"]["theta_stats"] and "per_tensor" in r["train"]["theta_stats"][0]):
                continue
            for x in r["train"]["theta_stats"]:
                lines += [f"{lab},{s},{x['step']},{names[i]}," + ",".join(f"{v:.4f}" for v in t) for i, t in enumerate(x["per_tensor"])]
            hist.setdefault(lab, []).append([[t[:3] for t in x["per_tensor"]] for x in r["train"]["theta_stats"]])
            hist[lab + "_steps"] = [x["step"] for x in r["train"]["theta_stats"]]
    (ROOT / "results/theta_par_couche.csv").write_text("\n".join(lines) + "\n")
    if "d" not in hist:
        return
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    arr = np.array(hist["d"]).mean(0)  # (pas, tenseur, 3)
    steps = hist["d_steps"]
    fig, axes = plt.subplots(2, 2, figsize=(9, 6), sharey=True, sharex=True)
    md.append("D, ϑ/c médiane par type de tenseur pendant l'entraînement (min et max sur les 24 couches, moyenne des graines) :\n")
    md.append("| Tenseur | " + " | ".join(f"pas {x}" for x in steps) + " |")
    md.append("|---|" + "---|" * len(steps))
    for ax, (kind, fac) in zip(axes.ravel(), [("q_proj", "A"), ("q_proj", "B"), ("v_proj", "A"), ("v_proj", "B")]):
        idx = [i for i, n in enumerate(names) if n.split(".")[1] == kind and n.endswith(fac)]
        for j, step in enumerate(steps):
            ax.plot(np.arange(len(idx)), arr[j, idx, 1], label=f"pas {step}")
        ax.set_title(f"{kind} {fac}")
        md.append(f"| {kind} {fac} | " + " | ".join(f"{arr[j, idx, 1].min():.3f} à {arr[j, idx, 1].max():.3f}" for j in range(len(steps))) + " |")
    md.append("")
    axes[1, 0].set_xlabel("couche")
    axes[1, 1].set_xlabel("couche")
    axes[0, 0].set_ylabel("ϑ/c médiane")
    axes[0, 0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(ROOT / "figures/theta_sur_c_pendant_entrainement.png", dpi=150)
    plt.close(fig)
    md.append("Figure : `figures/theta_sur_c_pendant_entrainement.png`. Détail (méthode, graine, pas, tenseur, 5 %, médiane, 95 %) : `results/theta_par_couche.csv`.\n")


def diag_theta(md):
    md.append("## Diagnostic ϑ/c (fin d'entraînement, graines 0 à 2)\n")
    md.append("| Méthode | médiane | 5 % | 95 % | fraction hors [0,1 ; 0,9] | fraction sur le cap | écrêtage g'/γ | plafond tenseur | norme globale |")
    md.append("|---|---|---|---|---|---|---|---|---|")
    sat = {}
    for lab in THETA:
        rows = []
        for s in SEEDS:
            r = load("results/terrain1", f"f1_{lab}_s{s}")
            if r and r["status"] == "ok" and r["train"]["theta_stats"]:
                ts = r["train"]["theta_stats"]
                half = ts[len(ts) // 2:]
                rows.append((ts[-1], np.mean([x["frac_outside"] for x in half])))
        if not rows:
            continue
        g = lambda k: np.mean([a[0].get(k, np.nan) for a in rows])
        sat[lab] = float(np.mean([a[1] for a in rows]))
        md.append(f"| {NAMES[lab]} | {g('p50'):.3f} | {g('p05'):.3f} | {g('p95'):.3f} | {sat[lab]:.3f} | {g('frac_at_cap'):.2f} | {g('frac_clip'):.2g} | {g('frac_tensor_cap'):.2g} | {g('global_cap'):.2g} |")
    md.append("")
    md.append("Pendant l'entraînement (ϑ/c médiane, moyenne des 3 graines, aux pas mesurés) :\n")
    steps, lines = None, []
    for lab in THETA:
        rs = [load("results/terrain1", f"f1_{lab}_s{s}") for s in SEEDS]
        ts = [r["train"]["theta_stats"] for r in rs if r and r["status"] == "ok" and r["train"]["theta_stats"]]
        if ts:
            steps = [x["step"] for x in ts[0]]
            lines.append(f"| {NAMES[lab]} | " + " | ".join(f"{np.mean([t[i]['p50'] for t in ts]):.3f}" for i in range(len(steps))) + " |")
    if steps:
        md.append("| Méthode | " + " | ".join(f"pas {x}" for x in steps) + " |")
        md.append("|---|" + "---|" * len(steps))
        md.extend(lines)
        md.append("")
    md.append("Une méthode est déclarée saturée si la fraction hors [0,1 ; 0,9] (moyenne sur les 50 % derniers points de mesure) dépasse 0,5. « Sur le cap » : fraction de coordonnées posées sur une borne du cap d'uCBOpt-diag.\n")
    return sat


def table_sensitivity(md):
    md.append("## Sensibilité de D à κ et au taux d'apprentissage (val-éval OBQA, MAP + T réglée sur val-cal, 3 graines, h0 retenu)\n")
    sens = json.loads((ROOT / "results/sensitivity/val_eval.json").read_text())
    best = json.loads((ROOT / "results/grid/best.json").read_text()) if (ROOT / "results/grid/best.json").exists() else {}
    h0 = best.get("d", {}).get("hp", {}).get("h0", 1e-3)
    ks, lrs = [0.1, 0.3, 1.0, 3.0], [0.003, 0.01, 0.03, 0.06]
    md.append("| κ \\ lr | " + " | ".join(f"{lr:g}" for lr in lrs) + " | ϑ/c médiane (lr = 0,01) |")
    md.append("|---|" + "---|" * (len(lrs) + 1))
    M = np.full((len(ks), len(lrs)), np.nan)
    for i, k in enumerate(ks):
        cells = []
        for j, lr in enumerate(lrs):
            v = []
            for s in SEEDS:
                x = sens.get(f"g_d_k{k:g}_lr{lr:g}_h{h0:g}_s{s}")
                v.append(x["val_eval_nll"] if x else np.nan)
            M[i, j] = np.mean(v) if v else np.nan
            cells.append(ms(v) if v and not np.isnan(v).any() else ("NaN" if v else "n/a"))
        th = []
        for s in SEEDS:
            r = load("results/grid", f"g_d_k{k:g}_lr0.01_h{h0:g}_s{s}")
            if r and r["status"] == "ok" and r["train"]["theta_stats"]:
                th.append(r["train"]["theta_stats"][-1]["p50"])
        md.append(f"| {k:g} | " + " | ".join(cells) + f" | {np.mean(th):.3f} |" if th else f"| {k:g} | " + " | ".join(cells) + " | n/a |")
    md.append("")
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(4.5, 3.2))
        im = ax.imshow(M, cmap="viridis_r")
        ax.set_xticks(range(len(lrs)), [f"{x:g}" for x in lrs])
        ax.set_yticks(range(len(ks)), [f"{x:g}" for x in ks])
        ax.set_xlabel("lr")
        ax.set_ylabel("κ")
        for i in range(len(ks)):
            for j in range(len(lrs)):
                ax.text(j, i, f"{M[i, j]:.3f}", ha="center", va="center", color="w", fontsize=8)
        fig.colorbar(im, label="NLL val-éval (MAP + T)")
        fig.tight_layout()
        fig.savefig(ROOT / "figures/sensibilite_kappa_rho.png", dpi=150)
        plt.close(fig)
    except Exception as e:  # figure facultative
        md.append(f"(figure non produite : {e})\n")
    md.append("Le lr du tableau est la valeur passée à l'optimiseur ; le pas ρ appliqué à D est lr·(h0+δ) avant le facteur du schedule (PREREGISTRATION.md A1).\n")


def fig_layers(md):
    rs = [load("results/terrain1", f"f1_d_s{s}") for s in SEEDS]
    rs = [r for r in rs if r and r["status"] == "ok" and r["train"].get("layer_stats")]
    if not rs:
        return
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names = list(rs[0]["train"]["layer_stats"].keys())
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2), sharey=True)
    for ax, kind in zip(axes, ["q_proj", "v_proj"]):
        for fac, col in (("A", "tab:blue"), ("B", "tab:red")):
            idx = [i for i, n in enumerate(names) if kind in n and n.endswith("." + fac)]
            arr = np.array([[r["train"]["layer_stats"][names[i]][:3] for i in idx] for r in rs]).mean(0)
            x = np.arange(len(idx))
            ax.plot(x, arr[:, 1], color=col, label=f"{fac} médiane")
            ax.fill_between(x, arr[:, 0], arr[:, 2], color=col, alpha=0.2)
        ax.axhline(0.1, ls=":", c="k")
        ax.axhline(0.9, ls=":", c="k")
        ax.set_title(kind)
        ax.set_xlabel("couche")
    axes[0].set_ylabel("ϑ/c (5 %-95 %)")
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(ROOT / "figures/theta_sur_c_par_couche.png", dpi=150)
    plt.close(fig)
    md.append("Figure : `figures/theta_sur_c_par_couche.png` (ϑ/c par couche, D, moyenne des 3 graines).\n")


def criteria(md, sat):
    md.append("## Tableau des critères pour le lancement final (PREREGISTRATION.md § 10)\n")
    res = {}
    # pipeline stable
    allr = [load("results/terrain1", f"f1_{lab}_s{s}") for lab in LABELS for s in SEEDS]
    present = [r for r in allr if r]
    nan_runs = [r["cfg"]["name"] for r in present if r["status"] != "ok"]
    sat_d = sat.get("d")
    counts = {}
    for d_ in ("grid", "select", "terrain1", "terrain2", "terrain2seq"):
        st_ = [json.loads(Path(f).read_text()).get("status") for f in glob.glob(str(ROOT / "results" / d_ / "*.json"))]
        st_ = [x for x in st_ if x is not None]
        counts[d_] = dict(runs=len(st_), nan=sum(x != "ok" for x in st_))
    nan_final = sum(counts[k]["nan"] for k in ("terrain1", "terrain2", "terrain2seq"))
    tdir = ROOT / "results"
    st = [r["train"]["step_time_median"] for r in present if r["status"] == "ok" and r["cfg"]["name"] in [f"f1_d_s{s}" for s in SEEDS]]
    res["pipeline_stable"] = dict(nan_runs=nan_runs, d_frac_outside=sat_d, d_step_time=float(np.median(st)) if st else None, comptes=counts, ok=bool(not nan_runs and not nan_final and sat_d is not None and sat_d <= 0.5))
    # signal de gain
    d = {k: t1_values("d", v[0]) for k, v in CRIT.items()}
    gain = {}
    for k, (key, sense) in CRIT.items():
        a, i = t1_values("adamw", key), t1_values("ivon", key)
        if not (a and i and d[k]):
            continue
        best = a if np.mean(a) * sense >= np.mean(i) * sense else i
        gain[k] = dict(D=float(np.mean(d[k])), sd_D=float(np.std(d[k], ddof=1)), best_baseline="AdamW+T" if best is a else "IVON-LoRA", baseline=float(np.mean(best)), sd_baseline=float(np.std(best, ddof=1)), ok=better(d[k], best, sense))
    nll_d, nll_a = t1_values("d", "nll_id"), t1_values("adamw", "nll_id")
    nll_ok = bool(nll_d and nll_a and np.mean(nll_d) <= np.mean(nll_a))
    n_ok = sum(g["ok"] for g in gain.values())
    res["signal_gain"] = dict(criteres=gain, nll_id_D=float(np.mean(nll_d)) if nll_d else None, nll_id_adamw=float(np.mean(nll_a)) if nll_a else None, nll_pas_pire=nll_ok, n_criteres_gagnes=n_ok, ok_lancement=bool(n_ok >= 1 and nll_ok), ok_regle_gain_design=bool(n_ok >= 2 and nll_ok))
    # information de theta
    info = {}
    for ab in ("d_shuffle", "d_const"):
        for k, (key, sense) in list(CRIT.items()) + [("NLL OBQA", ("nll_id", -1)), ("ECE OBQA", ("ece_id", -1))]:
            a, b = t1_values("d", key), t1_values(ab, key)
            if a and b:
                info[f"{ab}:{k}"] = dict(D=float(np.mean(a)), ablation=float(np.mean(b)), ok=better(a, b, sense))
    res["info_theta_terrain1"] = dict(detail=info, ok=any(v["ok"] for k, v in info.items() if k.split(":")[1] in CRIT))
    # terrain 2
    res["info_theta_terrain2"] = t2_info
    # tableau
    md.append("| Critère | Résultat | Atteint |")
    md.append("|---|---|---|")
    p = res["pipeline_stable"]
    tj = ROOT / "results/tests.json"
    tests = json.loads(tj.read_text()) if tj.exists() else None
    est = json.loads((ROOT / "results/estimate_v2.json").read_text()) if (ROOT / "results/estimate_v2.json").exists() else None
    p["tests"] = tests
    p["heures_v2_05B"] = est["hours"]["total_05B"] if est else None
    p["ok"] = bool(p["ok"] and tests and tests["returncode"] == 0)
    md.append(f"| Pipeline stable, aucun NaN | {nan_final} sur terrains 1 et 2 ; {counts['grid']['nan']} sur {counts['grid']['runs']} runs de grille | {'oui' if not nan_final else 'non'} |")
    md.append(f"| Pipeline stable, ϑ/c de D non saturé | fraction hors [0,1 ; 0,9] = {p['d_frac_outside']:.3f} (seuil 0,5) | {'oui' if p['d_frac_outside'] <= 0.5 else 'non'} |")
    md.append(f"| Pipeline stable, tests verts | {tests['summary'] if tests else 'non lancés'} | {'oui' if tests and tests['returncode'] == 0 else 'non'} |")
    md.append(f"| Pipeline stable, temps par pas compatible avec la version 2 | D {p['d_step_time']:.3f} s/pas ; version 2 au 0,5B estimée à {p['heures_v2_05B']} h (pas de seuil chiffré préinscrit ; SPEC : une nuit, pouvant déborder) | à juger |")
    for k, g in gain.items():
        md.append(f"| Signal de gain, {k} : D contre {g['best_baseline']} d'au moins 1 écart type | D {g['D']:.3f} (± {g['sd_D']:.3f}) contre {g['baseline']:.3f} (± {g['sd_baseline']:.3f}) | {'oui' if g['ok'] else 'non'} |")
    md.append(f"| Signal de gain, condition : NLL OBQA de D pas pire que celle d'AdamW+T | D {res['signal_gain']['nll_id_D']:.3f} contre {res['signal_gain']['nll_id_adamw']:.3f} | {'oui' if nll_ok else 'non'} |")
    md.append(f"| **Signal de gain (≥ 1 critère + condition NLL)** | {n_ok} critère(s) sur 4 | **{'oui' if res['signal_gain']['ok_lancement'] else 'non'}** |")
    md.append(f"| Règle de gain de DESIGN.md (≥ 2 critères + condition NLL, indicatif en version 1) | {n_ok} critère(s) | {'oui' if res['signal_gain']['ok_regle_gain_design'] else 'non'} |")
    md.append("| Règle de gain, seconde branche « frontière coût / qualité » | non définie quantitativement dans la préinscription : non évaluée, voir tableau de coût | non évalué |")
    ok_info = [k for k, v in info.items() if v["ok"] and k.split(":")[1] in CRIT]
    extra = [k for k, v in info.items() if v["ok"] and k.split(":")[1] not in CRIT]
    md.append(f"| Information de ϑ, terrain 1 : D meilleur que ϑ mélangé ou constant d'au moins 1 écart type sur un critère | {', '.join(ok_info) if ok_info else 'aucun'} (hors critères, pour information : {', '.join(extra) if extra else 'aucun'}) | {'oui' if ok_info else 'non'} |")
    md.append(f"| Information de ϑ, terrain 2 : ϑ ou √ϑ meilleur que ϑ mélangé d'au moins 1 écart type (fusion ou séquentiel) | {t2_info.get('resume', 'non calculé')} | {'oui' if t2_info.get('ok') else 'non'} |")
    md.append("")
    (ROOT / "results/v1_criteria.json").write_text(json.dumps(res, indent=1, default=float))
    return res


t2_info = {}


def table_fusion(md):
    global t2_info
    md.append("## Terrain 2 : fusion de LoRA (OBQA, BoolQ, WG-S ; val-éval, graines 0 à 2)\n")
    fs = [load("results/terrain2", f"fusion_s{s}") for s in SEEDS]
    fs = [f for f in fs if f]
    if not fs:
        md.append("(fusion non exécutée)\n")
        return
    tasks = ["obqa", "boolq", "winogrande_s"]
    keys = [k for k in fs[0] if k != "base"] + ["base"]
    md.append("| Fusion | NLL moyen ↓ | Acc moyenne ↑ | NLL OBQA | NLL BoolQ | NLL WG-S | n |")
    md.append("|---|---|---|---|---|---|---|")
    stats = {}
    for k in keys:
        nl, ac, per = [], [], {t: [] for t in tasks}
        for f in fs:
            r = f[k]
            nl.append(np.mean([r[t]["nll"] for t in tasks]))
            ac.append(np.mean([r[t]["acc"] for t in tasks]))
            for t in tasks:
                per[t].append(r[t]["nll"])
        stats[k] = (nl, ac)
        md.append(f"| {k} | {ms(nl)} | {ms(ac)} | " + " | ".join(ms(per[t]) for t in tasks) + f" | {len(fs)} |")
    md.append("")
    ok, parts = False, []
    for v in ("vartheta", "sqrt"):
        a, b = stats.get(f"d:{v}"), stats.get("d:shuffle")
        if a and b:
            g_nll = better(a[0], b[0], -1)
            g_acc = better(a[1], b[1], +1)
            parts.append(f"{v} contre mélangé : NLL {np.mean(a[0]):.3f} vs {np.mean(b[0]):.3f} ({'oui' if g_nll else 'non'}), acc {np.mean(a[1]):.3f} vs {np.mean(b[1]):.3f} ({'oui' if g_acc else 'non'})")
            ok = ok or g_nll or g_acc
    t2_info = dict(resume="fusion : " + " ; ".join(parts), ok=ok)


def table_seq(md):
    global t2_info
    md.append("## Terrain 2 : apprentissage séquentiel OBQA → BoolQ (D comme optimiseur, val-éval)\n")
    base_A = {s: load("results/terrain2", f"t2_d_obqa_s{s}") for s in SEEDS}
    oms = ["none", "uniform", "vartheta", "sqrt", "c", "fisher", "shuffle"]
    lams = [0.1, 1.0, 10.0, 100.0]
    rows = {}
    for om in oms:
        best = None
        for lam in ([0.0] if om == "none" else lams):
            nm = (lambda s: f"sq_none_s{s}") if om == "none" else (lambda s, om=om, lam=lam: f"sq_{om}_lam{lam:g}_s{s}")
            rs = [load("results/terrain2seq", nm(s)) for s in SEEDS]
            if any(r is None or r["status"] != "ok" for r in rs):
                continue
            cal = np.mean([np.mean([r["eval"]["tasks"][t]["cal_nll"] for t in ("obqa", "boolq")]) for r in rs])
            if best is None or cal < best[0]:
                best = (cal, lam, rs)
        if best:
            rows[om] = best
    if not rows:
        md.append("(séquentiel non exécuté)\n")
        return
    md.append("λ choisi sur la NLL de val-cal moyenne (OBQA, BoolQ). Oubli = NLL OBQA après B moins NLL OBQA après A (D seul, même graine).\n")
    md.append("| ω | λ | NLL moyen (A,B) ↓ | Acc moyenne ↑ | Oubli NLL de A ↓ | Oubli acc de A ↓ | Acc A après B | Acc B | AURC de A après B ↓ |")
    md.append("|---|---|---|---|---|---|---|---|---|")
    stats = {}
    for om, (cal, lam, rs) in rows.items():
        nl = [np.mean([r["eval"]["tasks"][t]["nll"] for t in ("obqa", "boolq")]) for r in rs]
        ac = [np.mean([r["eval"]["tasks"][t]["acc"] for t in ("obqa", "boolq")]) for r in rs]
        fo = [r["eval"]["tasks"]["obqa"]["nll"] - base_A[s]["eval"]["tasks"]["obqa"]["nll"] for s, r in zip(SEEDS, rs)]
        aA = [r["eval"]["tasks"]["obqa"]["acc"] for r in rs]
        aB = [r["eval"]["tasks"]["boolq"]["acc"] for r in rs]
        au = [r["eval"]["tasks"]["obqa"]["aurc"] for r in rs]
        fa = [base_A[s]["eval"]["tasks"]["obqa"]["acc"] - r["eval"]["tasks"]["obqa"]["acc"] for s, r in zip(SEEDS, rs)]
        stats[om] = (nl, ac, fo, au, fa)
        md.append(f"| {om} | {lam:g} | {ms(nl)} | {ms(ac)} | {ms(fo)} | {ms(fa)} | {ms(aA)} | {ms(aB)} | {ms(au)} |")
    md.append("")
    ok, parts = False, []
    for v in ("vartheta", "sqrt"):
        if v in stats and "shuffle" in stats:
            cmp = []
            for i, (lab, sense) in enumerate((("NLL moyen", -1), ("acc", +1), ("oubli NLL", -1), ("AURC A", -1), ("oubli acc", -1))):
                g = better(stats[v][i], stats["shuffle"][i], sense)
                cmp.append(f"{lab} {np.mean(stats[v][i]):.3f} vs {np.mean(stats['shuffle'][i]):.3f} ({'oui' if g else 'non'})")
                ok = ok or g
            parts.append(f"{v} contre mélangé : " + ", ".join(cmp))
    prev = t2_info or {}
    t2_info = dict(resume=(prev.get("resume", "") + " ; séquentiel : " + " ; ".join(parts)).strip(" ;"), ok=bool(prev.get("ok")) or ok)


def table_select(md):
    f = ROOT / "results/select/decision.json"
    if not f.exists():
        return
    d = json.loads(f.read_text())
    md.append("## Sélection des options de D (NLL val-cal après T, 3 graines)\n")
    md.append("| Étape | Alternative | NLL val-cal (moyenne ± sd) | Décision |")
    md.append("|---|---|---|---|")
    dec = {x["step"]: x for x in d["log"] if "decision" in x}
    for x in d["log"]:
        if "decision" in x:
            continue
        if x["step"] == "base":
            md.append(f"| départ | configuration courante | {x['mean']:.4f} ± {x['std']:.4f} | |")
        else:
            dd = dec.get(x["step"], {})
            md.append(f"| {x['step']} | {x['alt']} | {x['mean']:.4f} ± {x['std']:.4f} | {dd.get('decision', '')} (meilleure alternative : {dd.get('best_alt', '')}) |")
    md.append("")
    md.append("Configuration finale : `" + json.dumps(d["final"]) + "`\n")


def table_grid(md):
    f = ROOT / "results/grid/best.json"
    if not f.exists():
        return
    b = json.loads(f.read_text())
    md.append("## Hyperparamètres retenus (grille, NLL de val-cal après T au MAP, 3 graines)\n")
    md.append("| Méthode | Config | NLL val-cal |")
    md.append("|---|---|---|")
    for m, v in b.items():
        md.append(f"| {m} | {v['name']} | {v['mean']:.4f} ± {v['std']:.4f} |")
    md.append("")


def main():
    md = []
    table_grid(md)
    table_select(md)
    table_terrain1(md)
    table_per_set(md)
    table_cost(md)
    table_cost_t2(md)
    sat = diag_theta(md)
    table_layers(md)
    table_sensitivity(md)
    fig_layers(md)
    table_fusion(md)
    table_seq(md)
    res = criteria(md, sat)
    (ROOT / "results/tables_v1.md").write_text("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
