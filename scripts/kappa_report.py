"""Écrit RESULTS_KAPPA.md et results/kappa/verdict.json à partir de results/kappa/ (PREREGISTRATION.md A4).

Les lignes kappa = 1 sont les runs de la version 1 (results/terrain1/f1_d*), rappelées pour repère et hors critère."""
import json
import math
from pathlib import Path

import numpy as np
import torch

import aggregate as A
from kappa_sweep import KAPPAS, LRS, OUT, SEEDS, config, load

ROOT = Path(__file__).resolve().parent.parent
VARIANTS = [("appris", "ϑ appris"), ("melange", "ϑ mélangé"), ("constant", "ϑ constant/tenseur")]
V1 = {"appris": "f1_d", "melange": "f1_d_shuffle", "constant": "f1_d_const"}
METRICS = [("nll_id", "NLL OBQA ↓"), ("nll_shift", "NLL décalée ↓"), ("aurc_maxsoftmax", "AURC max-softmax ↓"), ("auroc_ood", "AUROC OOD ↑"), ("ece_id", "ECE OBQA ↓")]
CRITERIA = [("nll_id", "NLL OBQA", -1), ("aurc_maxsoftmax", "AURC max-softmax", -1), ("auroc_ood", "AUROC OOD", +1)]
R_U1 = 1.0 / (0.5 + math.sqrt(1.25))**2  # theta/c à u = 1


def runs(kappa, lr, variant):
    rs = [load(config(kappa, lr, s, variant)["name"]) for s in SEEDS]
    return [r for r in rs if r and r["status"] == "ok"]


def v1_runs(variant):
    return [json.loads((ROOT / f"results/terrain1/{V1[variant]}_s{s}.json").read_text()) for s in SEEDS]


def saturation(r):
    ts = r["train"]["theta_stats"]
    return float(np.mean([x["frac_outside"] for x in ts[len(ts) // 2:]]))


def instabilities(r):
    """Liste des instabilités d'un run (définitions : A4 point 9)."""
    if r["status"] != "ok":
        return ["NaN"]
    out = []
    p50 = r["train"]["theta_stats"][-1]["p50"]
    if p50 < 0.1:
        out.append(f"effondrement de ϑ (médiane ϑ/c {p50:.3f} en fin)")
    pr = r["protections"]
    if pr["pas_norme_globale"] or pr["pas_plafond_tenseur"]:
        out.append(f"protections de pas actives (norme {pr['pas_norme_globale']}, plafond {pr['pas_plafond_tenseur']} pas sur {pr['pas_mesures']})")
    if r["train"]["final_loss"] > math.log(4):
        out.append(f"perte finale {r['train']['final_loss']:.2f} > ln 4")
    return out


def v1_u_share():
    v = []
    for s in SEEDS:
        st = torch.load(ROOT / f"results/ckpt/f1_d_s{s}.pt", map_location="cpu")
        v.append(float((st["vt"] / st["c"] < R_U1).float().mean()))
    return v


def constants_share():
    """theta/c d'une coordonnée à gradient nul (fixé par h0, beta2, beta3, delta, kappa, nombre de pas) et part des coordonnées qui y sont à 1 % près (theta appris, fin d'entraînement)."""
    sel = json.loads((ROOT / OUT / "selection.json").read_text())
    h0, delta, b2, b3 = 3e-4, 1e-3, 0.99, 0.98  # valeurs de D (PREREGISTRATION.md A1, A4)
    out = {}
    for k in KAPPAS + [1.0]:
        shares, p05, p95, inside, meds = [], [], [], [], []
        for s in SEEDS:
            name = f"f1_d_s{s}" if k == 1.0 else config(k, sel[f"{k:g}"]["lr"], s)["name"]
            r = json.loads((ROOT / ("results/terrain1" if k == 1.0 else OUT) / f"{name}.json").read_text())
            steps = r["train"]["total_steps"]
            u0 = (math.sqrt(h0 * b3**steps) + 1e-8) / math.sqrt(k * (h0 * b2**steps + delta))
            r0 = 1.0 / (u0 / 2 + math.sqrt(1 + u0 * u0 / 4))**2
            st = torch.load(ROOT / f"results/ckpt/{name}.pt", map_location="cpu")
            shares.append(float(((st["vt"] / st["c"]) / r0 - 1).abs().lt(0.01).float().mean()))
            p05.append(r["train"]["theta_stats"][-1]["p05"])
            p95.append(r["train"]["theta_stats"][-1]["p95"])
            ls = r["train"]["layer_stats"].values()  # par tenseur : (p05, médiane, p95, fraction hors)
            inside += [t[2] / t[0] for t in ls]
            meds += [t[1] for t in ls]
        out[k] = dict(ratio_gradient_nul=r0, part_a_1pct=float(np.mean(shares)), p05=float(np.mean(p05)), p95=float(np.mean(p95)),
                      dans_tenseur_p95_sur_p05=float(np.median(inside)), mediane_tenseur_min=float(min(meds)), mediane_tenseur_max=float(max(meds)))
        if k == 1.0:
            out[k]["part_u_gt1_v1"] = float(np.mean(v1_u_share()))
    (ROOT / OUT / "constantes.json").write_text(json.dumps({f"{k:g}": v for k, v in out.items()}, indent=1))
    return out


def row(label, kappa, lr, rs, u_share):
    cells = [A.ms([r["eval"]["map"][m] for r in rs]) for m, _ in METRICS]
    ratio = np.mean([r["train"]["theta_stats"][-1]["p50"] for r in rs])
    sat = np.mean([saturation(r) for r in rs])
    u = f"{np.mean(u_share):.3f}" if u_share else "n.m."
    return f"| {kappa} | {lr} | {label}{' † saturée' if sat > 0.5 else ''} | " + " | ".join(cells) + f" | {ratio:.3f} | {u} | {sat:.2f} | {len(rs)} |"


def main():
    sel = json.loads((ROOT / OUT / "selection.json").read_text())
    timeouts = json.loads((ROOT / OUT / "timeouts.json").read_text())
    verdict = dict(detail={}, passes=[], saturated_kappas=[])
    main_rows = ["| κ | lr | Variante | " + " | ".join(n for _, n in METRICS) + " | ϑ/c médiane | part u > 1 | hors [0,1 ; 0,9] | n |", "|" + "---|" * (len(METRICS) + 7)]
    for k in KAPPAS:
        lr = sel[f"{k:g}"]["lr"]
        if lr is None:
            main_rows.append(f"| {k:g} | aucun lr sans NaN | | " + " | ".join("n/a" for _ in METRICS) + " | n/a | n/a | n/a | 0 |")
            continue
        data = {v: runs(k, lr, v) for v, _ in VARIANTS}
        for v, label in VARIANTS:
            if data[v]:
                main_rows.append(row(label, f"{k:g}", f"{lr:g}", data[v], [r["u_final"]["frac_u_gt1"] for r in data[v]]))
        if data["appris"] and np.mean([saturation(r) for r in data["appris"]]) > 0.5:
            verdict["saturated_kappas"].append(k)
        for ref in ("melange", "constant"):
            for key, label, sense in CRITERIA:
                a, b = [r["eval"]["map"][key] for r in data["appris"]], [r["eval"]["map"][key] for r in data[ref]]
                if len(a) < 2 or len(b) < 2:
                    continue
                sd = max(np.std(a, ddof=1), np.std(b, ddof=1))
                gap = (np.mean(a) - np.mean(b)) * sense
                ok = A.better(a, b, sense)
                verdict["detail"][f"{k:g}|{ref}|{key}"] = dict(appris=float(np.mean(a)), reference=float(np.mean(b)), ecart=float(gap), ecart_en_et=float(gap / sd) if sd > 0 else None, n=[len(a), len(b)], ok=ok)
                if ok and ref == "melange":
                    verdict["passes"].append(dict(kappa=k, critere=label))
    v1u = v1_u_share()
    for v, label in VARIANTS:
        main_rows.append(row(label + " (v1, repère)", "1", "0.01", v1_runs(v), v1u if v == "appris" else None))
    complete = all(f"{k:g}|melange|{key}" in verdict["detail"] and verdict["detail"][f"{k:g}|melange|{key}"]["n"] == [3, 3] for k in KAPPAS for key, _, _ in CRITERIA)
    verdict["complet"] = complete
    verdict["informatif"] = bool(verdict["passes"])
    verdict["informatif_hors_satures"] = any(p["kappa"] not in verdict["saturated_kappas"] for p in verdict["passes"])
    (ROOT / OUT / "verdict.json").write_text(json.dumps(verdict, indent=1))

    md = ["# Balayage exploratoire de κ pour uCBOpt-SC (D)\n"]
    md.append("Exploratoire (PREREGISTRATION.md A4, écrit avant les runs) : validation seulement, graines 0 à 2, MAP + T (T réglée sur val-cal OBQA), val-éval. Hors règle de gain et hors critères de la version 1. h0 = 3e-4, schedule cosinus, tailles de la version 1. u = γ/√(κc), γ = √q + eps, q moyenne mobile de g² partie de h0 (la quantité qui fixe ϑ ; u = 1 ↔ ϑ/c = 0,38).\n")
    md.append("## κ × variante, au lr retenu sur val-cal (moyenne ± écart type)\n")
    md += main_rows
    md.append("\nAblations : permutation ou médiane à l'intérieur de chaque tenseur, avec le plafond de l'amendement A3 point 2.")
    md.append("\n† saturée : plus de la moitié des coordonnées hors de [0,1 ; 0,9] en moyenne sur la seconde moitié des points mesurés (SPEC.md). ϑ/c médiane et part u > 1 : fin d'entraînement ; pour les ablations, ϑ/c est celui après mélange ou médiane et u se calcule avant.\n")
    md.append("## Verdict (critère A4, point 8)\n")
    if verdict["informatif"]:
        md.append("**ϑ informatif** selon le critère écrit : " + " ; ".join(f"κ = {p['kappa']:g}, {p['critere']}" for p in verdict["passes"]) + "." + ("" if verdict["informatif_hors_satures"] else " Ne tient que par un κ saturé."))
    else:
        md.append("**ϑ inerte sur toute la plage testée** : à aucun κ, ϑ appris ne bat ϑ mélangé d'au moins 1 écart type sur NLL OBQA, AURC max-softmax ou AUROC OOD.")
    if verdict["saturated_kappas"]:
        same = verdict["informatif"] == verdict["informatif_hors_satures"]
        md.append("\nSaturation : κ = " + ", ".join(f"{k:g}" for k in verdict["saturated_kappas"]) + " est saturé au sens de SPEC.md (variante normalement écartée) ; le verdict " + ("est le même sans lui." if same else "change sans lui."))
    if not complete:
        md.append("\nAttention : toutes les comparaisons n'ont pas 3 graines de chaque côté (voir les runs sautés ou en NaN).")
    md.append("\nÉcart de ϑ appris à la référence, en écarts types (positif = ϑ appris meilleur ; seuil 1 ; ϑ constant rapporté, pas compté) :\n")
    md.append("| κ | Référence | " + " | ".join(c for _, c, _ in CRITERIA) + " |")
    md.append("|---|---|" + "---|" * len(CRITERIA))
    for k in KAPPAS:
        for ref, label in (("melange", "ϑ mélangé"), ("constant", "ϑ constant")):
            cells = []
            for key, _, _ in CRITERIA:
                d = verdict["detail"].get(f"{k:g}|{ref}|{key}")
                cells.append("n/a" if d is None else (f"{d['ecart_en_et']:+.2f} ({d['ecart']:+.4f})" if d["ecart_en_et"] is not None else f"({d['ecart']:+.4f})"))
            md.append(f"| {k:g} | {label} | " + " | ".join(cells) + " |")
    diffs = [a["eval"]["map"]["nll_shift"] - b["eval"]["map"]["nll_shift"] for k in KAPPAS for a, b in zip(runs(k, sel[f"{k:g}"]["lr"], "appris"), runs(k, sel[f"{k:g}"]["lr"], "melange"))]
    md.append(f"\nHors critère : la NLL décalée de ϑ appris est plus haute (moins bonne) que celle de ϑ mélangé dans {sum(x > 0 for x in diffs)} paires κ × graine sur {len(diffs)} (écarts de {min(diffs):+.4f} à {max(diffs):+.4f}). Les κ partagent les mêmes graines : ces paires ne sont pas indépendantes.")
    const = constants_share()
    md.append("\n## Interprétation\n")
    md += interpretation(const, verdict)
    md.append("\n## Part de ϑ fixée par les constantes (ϑ appris, fin d'entraînement, moyenne des graines)\n")
    md.append("| κ | ϑ/c d'une coordonnée à gradient nul | part des coordonnées à 1 % près | ϑ/c, 5 % | ϑ/c, 95 % | p95/p5 dans un tenseur (médiane) | médianes par tenseur (min à max) |")
    md.append("|---|---|---|---|---|---|---|")
    md += [f"| {k:g}{' (v1)' if k == 1.0 else ''} | {v['ratio_gradient_nul']:.4f} | {v['part_a_1pct']:.3f} | {v['p05']:.4f} | {v['p95']:.4f} | {v['dans_tenseur_p95_sur_p05']:.2f} | {v['mediane_tenseur_min']:.4f} à {v['mediane_tenseur_max']:.4f} |" for k, v in const.items()]
    md.append("\n## Limites\n")
    md.append("- MAP + T seulement (protocole demandé) : ϑ n'agit ici que par le pas d'entraînement. Son rôle dans la variance prédictive (précision c − ϑ) n'est pas testé à ces κ.")
    md.append("- Les ablations gardent les différences de ϑ entre tenseurs (colonne « médianes par tenseur ») : seule l'affectation de ϑ à l'intérieur d'un tenseur est testée.")
    md.append("- q part de h0 sans débiaisage (A3 point 4) puis décroît. À κ ≤ 0,01, une coordonnée à gradient nul finit déjà avec u > 1 : le régime vient surtout des constantes. À κ = 0,03, les coordonnées qui finissent avec u > 1 le doivent à leur gradient.")
    md.append("- Le lr retenu est au bord haut de la grille aux trois κ ; sur val-cal il ne devance le lr 0,01 que de quelques millièmes. La grille n'a pas été étendue (A4 point 5).")
    md.append("- 3 graines, tailles de la version 1, un seul jeu en domaine.")
    md.append("- L'essai de 20 pas a réutilisé la graine pilote 900, contre la règle des graines pilote ; aucun de ses chiffres n'est utilisé ici.")
    md.append("\n## Choix du lr (NLL OBQA val-cal après T, moyenne des 3 graines)\n")
    md.append("| κ \\ lr | " + " | ".join(f"{lr:g}" for lr in LRS) + " | retenu |")
    md.append("|---|" + "---|" * (len(LRS) + 1))
    for k in KAPPAS:
        s = sel[f"{k:g}"]
        md.append(f"| {k:g} | " + " | ".join(f"{s['cal_nll'][f'{lr:g}']:.4f}" if f"{lr:g}" in s["cal_nll"] else "n/a" for lr in LRS) + f" | {s['lr']:g}{' (au bord de la grille)' if s['au_bord'] else ''} |")
    md.append("\n## Part de coordonnées avec u > 1 et ϑ/c médiane pendant l'entraînement (ϑ appris, lr retenu, moyenne des graines)\n")
    steps = [x["step"] for x in runs(KAPPAS[0], sel[f"{KAPPAS[0]:g}"]["lr"], "appris")[0]["train"]["theta_stats"]]
    md.append("| κ | Mesure | " + " | ".join(f"pas {x}" for x in steps) + " |")
    md.append("|---|---|" + "---|" * len(steps))
    for k in KAPPAS:
        rs = runs(k, sel[f"{k:g}"]["lr"], "appris")
        for key, label in (("frac_u_gt1", "part u > 1"), ("p50", "ϑ/c médiane")):
            md.append(f"| {k:g} | {label} | " + " | ".join(f"{np.mean([r['train']['theta_stats'][i][key] for r in rs]):.3f}" for i in range(len(steps))) + " |")
    md.append("\n## Instabilités (tous les runs, définitions A4 point 9)\n")
    md.append("| κ | lr | Variante | NLL OBQA val-éval | ϑ/c médiane | part u > 1 | runs signalés |")
    md.append("|---|---|---|---|---|---|---|")
    n_nan = 0
    for k in KAPPAS:
        for lr in LRS:
            for v, label in VARIANTS:
                rs = [(s, load(config(k, lr, s, v)["name"])) for s in SEEDS]
                rs = [(s, r) for s, r in rs if r]
                if not rs:
                    continue
                n_nan += sum(r["status"] != "ok" for _, r in rs)
                ok = [r for _, r in rs if r["status"] == "ok"]
                flags = [f"graine {s} : " + " ; ".join(instabilities(r)) for s, r in rs if instabilities(r)]
                md.append(f"| {k:g} | {lr:g} | {label} | " + (A.ms([r["eval"]["map"]["nll_id"] for r in ok]) if ok else "n/a") + " | "
                          + (f"{np.mean([r['train']['theta_stats'][-1]['p50'] for r in ok]):.3f} | {np.mean([r['u_final']['frac_u_gt1'] for r in ok]):.3f}" if ok else "n/a | n/a") + " | " + (" / ".join(flags) if flags else "aucun") + " |")
    md.append(f"\nNaN : {n_nan}. Runs sautés pour durée : {', '.join(timeouts) if timeouts else 'aucun'}.\n")
    md.append("## Refaire\n")
    md.append("`python scripts/kappa_sweep.py` (runs absents seulement), puis `python scripts/kappa_report.py`, avec l'environnement de `README.md`. Le rapport lit aussi les poids de `results/ckpt/` (non versionnés) : sur un dépôt cloné, il faut d'abord déplacer les JSON de `results/kappa/` et de la version 1 et relancer les runs.")
    (ROOT / "RESULTS_KAPPA.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


def interpretation(const, verdict):
    """Deux lignes écrites après lecture des résultats et corrigées après relecture ; les chiffres viennent des fichiers."""
    gaps = [abs(v["ecart_en_et"]) for v in verdict["detail"].values() if v["ecart_en_et"] is not None]
    sel = json.loads((ROOT / OUT / "selection.json").read_text())
    end = [np.mean([r["u_final"]["frac_u_gt1"] for r in runs(k, sel[f"{k:g}"]["lr"], "appris")]) for k in KAPPAS]
    f = lambda x, n=2: f"{x:.{n}f}".replace(".", ",")
    return [f"1. u dépasse 1 aux pas mesurés jusqu'au pas 96 aux trois κ (en fin : {' ; '.join(f(100 * x, 0) + ' %' for x in end)} des coordonnées), mais la médiane de ϑ/c reste à la valeur que fixent les constantes ({' ; '.join(f(const[k]['ratio_gradient_nul']) for k in KAPPAS)}) ; seule la dispersion relative augmente (p95/p5 : {' ; '.join(f(const[k]['p95'] / const[k]['p05'], 1) for k in KAPPAS)}, contre {f(const[1.0]['p95'] / const[1.0]['p05'], 1)} à κ = 1).",
            f"2. Permuter ϑ à l'intérieur d'un tenseur, ou le remplacer par sa médiane, déplace les trois critères d'au plus {f(max(gaps))} écart type : rien de mesurable avec 3 graines. Les différences entre tenseurs, conservées par ces ablations, ne sont pas testées."]


if __name__ == "__main__":
    main()
