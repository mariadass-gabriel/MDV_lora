"""Ajoute à la fin de RESULTS_KAPPA.md la section « theta dans la variance prédictive » (PREREGISTRATION.md A5).

Ne touche pas au texte qui précède son repère (relancé, il ne remplace que sa propre section). Écrit aussi results/kappa_pred/verdict.json."""
import json
from pathlib import Path

import numpy as np
import torch

import aggregate as A
from kappa_sweep import KAPPAS, LRS, SEEDS, config

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results/kappa_pred"
MARK = "<!-- A5 : section écrite par scripts/kappa_pred_report.py -->"
LR = 0.03
COUNTED = [0.03, 0.01]  # 0,003 exclu (saturé), A5 point 7
SHUFFLES = [("melange_tenseur", "mélangé dans chaque tenseur"), ("melange_entre", "mélangé entre tenseurs")]
VARIANTS = [("appris", "ϑ appris")] + [(k, "ϑ " + v) for k, v in SHUFFLES]
METRICS = [("nll_id", "NLL OBQA ↓"), ("nll_shift", "NLL décalée ↓"), ("aurc_maxsoftmax", "AURC max-softmax ↓"), ("auroc_ood", "AUROC OOD ↑"), ("ece_id", "ECE OBQA ↓"), ("aurc_worstcase", "AURC pire cas ↓ (info)")]
CRITERIA = [("nll_id", "NLL OBQA", -1), ("aurc_maxsoftmax", "AURC max-softmax", -1), ("auroc_ood", "AUROC OOD", +1)]


def load(name):
    f = OUT / f"{name}.json"
    return json.loads(f.read_text()) if f.exists() else None


def runs(kappa, lr, trained="appris"):
    rs = [load(config(kappa, lr, s, trained)["name"]) for s in SEEDS]
    return [r for r in rs if r]


def u_share(rs):
    return float(np.mean([json.loads((ROOT / "results/kappa" / f"{r['name']}.json").read_text())["u_final"]["frac_u_gt1"] for r in rs]))


def compare(rs, shuffle, key, sense):
    a, b = [r["variants"]["appris"][key] for r in rs], [r["variants"][shuffle][key] for r in rs]
    sd = max(np.std(a, ddof=1), np.std(b, ddof=1))
    diff = (np.array(a) - np.array(b)) * sense  # positif : theta appris meilleur
    return dict(ecart=float(diff.mean()), ecart_en_et=float(diff.mean() / sd) if sd > 0 else 0.0, ok=A.better(a, b, sense),
                paires_meilleur=int((diff > 0).sum()), paires_pire=int((diff < 0).sum()), diff_max_abs=float(np.abs(diff).max()), n=len(a))


def dispersion():
    """p95/p5, sur les 540 672 coordonnées, des deux facteurs de Sigma = (1/c) x 1/(1 - theta/c). Moyenne des graines."""
    f = OUT / "dispersion.json"
    ckpts = {k: [ROOT / f"results/ckpt/{config(k, LR, s)['name']}.pt" for s in SEEDS] for k in KAPPAS}
    if not all(c.exists() for cs in ckpts.values() for c in cs):
        return json.loads(f.read_text())
    ratio = lambda x: float(np.quantile(x, 0.95) / np.quantile(x, 0.05))
    d = {}
    for k, cs in ckpts.items():
        vals = []
        for path in cs:
            st = torch.load(path, map_location="cpu")
            c, v = st["c"].double().numpy(), st["vt"].double().numpy()
            vals.append((ratio(1 / c), ratio(1 / (1 - v / c)), ratio(1 / (c - v))))
        d[f"{k:g}"] = dict(zip(["inv_c", "facteur_theta", "sigma"], np.mean(vals, axis=0).tolist()))
    f.write_text(json.dumps(d, indent=1))
    return d


def versus_map(kappa, key, sense):
    """theta appris moins MAP + T sur les mêmes poids : différence moyenne et écarts types (définition du critère)."""
    rs = runs(kappa, LR)
    a, m = [r["variants"]["appris"][key] for r in rs], [r["map"][key] for r in rs]
    diff = float(np.mean(a) - np.mean(m))
    return diff, abs(diff) / max(np.std(a, ddof=1), np.std(m, ddof=1))


def power():
    out = ["**Ce verdict ne vaut pas preuve d'absence d'effet : le critère avait très peu de capacité à détecter un effet de ϑ.** Retirer toute la variance (MAP + T au lieu de ϑ appris, mêmes poids), "
           "perturbation bien plus forte qu'une permutation de ϑ, ne déplace lui-même aucun des trois critères de 1 écart type :\n",
           "| κ | " + " | ".join(c for _, c, _ in CRITERIA) + " |", "|---|" + "---|" * len(CRITERIA)]
    for k in KAPPAS:
        cells = [versus_map(k, key, sense) for key, _, sense in CRITERIA]
        out.append(f"| {k:g}{'' if k in COUNTED else ' †'} | " + " | ".join(f"{d:+.4f} ({r:.2f} é.t.)" for d, r in cells) + " |")
    out.append("\n(ϑ appris moins MAP + T ; entre parenthèses la valeur absolue en écarts types.) De plus, ϑ ne peut changer la variance d'une coordonnée que d'un facteur 1,72 au plus à κ = 0,03 et 1,31 à κ = 0,01 (A5 point 8).")
    return out


def jumps():
    """Points où les variantes ne retiennent pas le même couple (s², T)."""
    out = []
    for k in KAPPAS:
        for lr in LRS:
            for r in runs(k, lr):
                a = r["variants"]["appris"]
                for sh, label in SHUFFLES:
                    b = r["variants"][sh]
                    if (a["s2"], a["T"]) != (b["s2"], b["T"]):
                        out.append(f"κ {k:g}, lr {lr:g}, graine {r['cfg']['seed']}, {label} : s² {a['s2']:.0e} → {b['s2']:.0e}, T {a['T']:.2f} → {b['T']:.2f}, "
                                   f"NLL OBQA {a['nll_id']:.4f} → {b['nll_id']:.4f}, ECE {a['ece_id']:.4f} → {b['ece_id']:.4f}")
    return out


def interpretation(verdict):
    det = verdict["detail"]
    counted = [det[f"{k:g}|{sh}|{key}"] for k in COUNTED for sh, _ in SHUFFLES for key, _, _ in CRITERIA]
    out = [f"1. Aux κ comptés, le plus grand écart entre ϑ appris et un mélange est de {max(abs(d['ecart_en_et']) for d in counted):.3f} écart type (seuil : 1) ; "
           f"graine par graine, la différence ne dépasse pas {max(d['diff_max_abs'] for d in counted):.4f} en valeur absolue sur les trois critères."]
    signs = []
    for key, crit, _ in CRITERIA:
        ds = [det[f"{k:g}|{sh}|{key}"] for k in COUNTED for sh, _ in SHUFFLES]
        better, worse, n = sum(d["paires_meilleur"] for d in ds), sum(d["paires_pire"] for d in ds), sum(d["n"] for d in ds)
        signs.append(f"{crit} : meilleur dans {better}, moins bon dans {worse}, égal dans {n - better - worse} (sur {n})")
    out.append("2. Sens des différences appariées aux κ comptés, deux mélanges réunis (information) : " + " ; ".join(signs)
               + ". Ces comptes ne sont pas indépendants : il n'y a que 3 permutations de chaque type (une par graine, réutilisée à tous les κ et lr) sur les 3 mêmes graines. Ils ne permettent pas de conclure à un effet apparié.")
    all_rs = {k: runs(k, LR) for k in KAPPAS}
    s2 = sorted({r["variants"][v]["s2"] for rs in all_rs.values() for r in rs for v, _ in VARIANTS})
    same_T = sum(len({r["variants"][v]["T"] for v, _ in VARIANTS}) == 1 for rs in all_rs.values() for r in rs)
    out.append(f"3. Sur les 9 points principaux, s² retenu : {', '.join(f'{x:.0e}' for x in s2)}, toutes variantes ; les trois variantes retiennent la même T sur {same_T} points de reprise sur {sum(len(rs) for rs in all_rs.values())}. Sur les 27 points ϑ appris, les variantes qui changent de couple (s², T) (appris → mélange) : " + " | ".join(jumps())
               + ". Le saut de T à κ = 0,03, graine 2, produit le plus grand écart graine par graine du point 1 et l'essentiel de l'écart des moyennes NLL et ECE du point 4 : c'est un effet de grille autant que de ϑ.")
    gains, between, same_sign = [], [], True
    mean = lambda k, v, key: np.mean([r["variants"][v][key] for r in all_rs[k]])
    for key, name in [("nll_id", "NLL OBQA"), ("ece_id", "ECE OBQA"), ("aurc_maxsoftmax", "AURC max-softmax"), ("auroc_ood", "AUROC OOD"), ("nll_shift", "NLL décalée")]:
        base = [np.mean([r["map"][key] for r in all_rs[k]]) for k in KAPPAS]
        diffs = [mean(k, "appris", key) - m for k, m in zip(KAPPAS, base)]
        same_sign &= all((mean(k, sh, key) - m) * x > 0 for k, m, x in zip(KAPPAS, base, diffs) for sh, _ in SHUFFLES)
        gains.append(f"{name} " + " ; ".join(f"{x:+.4f}" for x in diffs))
        between.append(f"{name} {max(abs(mean(k, 'appris', key) - mean(k, sh, key)) for k in KAPPAS for sh, _ in SHUFFLES):.4f}")
    out.append("4. Avoir une variance, comparé à MAP + T sur les mêmes poids (ϑ appris moins MAP, aux κ " + ", ".join(f"{k:g}" for k in KAPPAS) + ") : " + " / ".join(gains)
               + f". Les deux mélanges donnent {'les mêmes signes' if same_sign else 'des signes en partie différents'} face à MAP. Plus grand écart des moyennes entre ϑ appris et un mélange, à comparer : " + " ; ".join(between) + ".")
    d = dispersion()
    out.append("5. Σ varie peu d'une coordonnée à l'autre : p95/p5 sur les 540 672 coordonnées, de 1/c de " + " ; ".join(f"{d[f'{k:g}']['inv_c']:.2f}" for k in KAPPAS)
               + ", du facteur 1/(1 − ϑ/c) de " + " ; ".join(f"{d[f'{k:g}']['facteur_theta']:.2f}" for k in KAPPAS)
               + ", et de Σ de " + " ; ".join(f"{d[f'{k:g}']['sigma']:.2f}" for k in KAPPAS) + " (mêmes κ). p95/p5 ne dit rien des queues. Une lecture possible, non testée : avec une variation de Σ aussi modérée, et s² et T réglés après coup, il reste peu de place à l'affectation de ϑ.")
    return out


def main():
    verdict = dict(detail={}, passes=[])
    for k in KAPPAS:
        rs = runs(k, LR)
        for sh, label in SHUFFLES:
            for key, crit, sense in CRITERIA:
                if len(rs) < 2:
                    continue
                d = compare(rs, sh, key, sense)
                verdict["detail"][f"{k:g}|{sh}|{key}"] = d
                if d["ok"] and k in COUNTED:
                    verdict["passes"].append(dict(kappa=k, melange=label, critere=crit))
    verdict["complet"] = all(verdict["detail"].get(f"{k:g}|{sh}|{key}", {}).get("n") == 3 for k in COUNTED for sh, _ in SHUFFLES for key, _, _ in CRITERIA)
    verdict["informatif"] = bool(verdict["passes"])
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "verdict.json").write_text(json.dumps(verdict, indent=1))
    timeouts = json.loads((OUT / "timeouts.json").read_text()) if (OUT / "timeouts.json").exists() else []

    md = [MARK, "", "# ϑ dans la variance prédictive (A5, ajouté le 2026-12-04)\n"]
    md.append("Exploratoire, sans réentraînement : poids des 45 runs ci-dessus, prédictif linéarisé N(f(θ), s² J Σ Jᵀ) avec Σ = 1/(c − ϑ), s² puis T réglés sur val-cal OBQA pour chaque point et chaque variante, val-éval. Cette section complète la première limite ci-dessus (rôle de ϑ dans la variance non testé). Les variantes d'une même ligne κ partagent les mêmes poids.\n")
    md.append("## κ × variante de ϑ dans Σ (runs ϑ appris, lr 0,03, moyenne ± écart type)\n")
    md.append("| κ | Variante | " + " | ".join(n for _, n in METRICS) + " | ϑ/c médiane | part u > 1 | s² retenus | n |")
    md.append("|" + "---|" * (len(METRICS) + 6))
    for k in KAPPAS:
        rs = runs(k, LR)
        if not rs:
            continue
        tag = f"{k:g}" + ("" if k in COUNTED else " † hors critère")
        for v, label in VARIANTS:
            md.append(f"| {tag} | {label} | " + " | ".join(A.ms([r["variants"][v][m] for r in rs]) for m, _ in METRICS)
                      + f" | {np.mean([r['variants'][v]['theta_sur_c_mediane'] for r in rs]):.3f} | {u_share(rs):.3f} | " + ", ".join(f"{r['variants'][v]['s2']:.0e}" for r in rs) + f" | {len(rs)} |")
        md.append(f"| {tag} | MAP + T (sans variance) | " + " | ".join(A.ms([r["map"][m] for r in rs]) for m, _ in METRICS) + f" | | | 0 | {len(rs)} |")
    md.append("\n† κ = 0,003 : saturé, rapporté mais non compté. ϑ/c : médiane de la variante utilisée dans Σ ; part u > 1 : propriété des poids.\n")

    md.append("## Verdict (critère A5, point 7)\n")
    if verdict["informatif"]:
        md.append("**ϑ informatif dans la variance** selon le critère écrit : " + " ; ".join(f"κ = {p['kappa']:g}, contre ϑ {p['melange']}, {p['critere']}" for p in verdict["passes"]) + ".")
    else:
        md.append("**ϑ non informatif dans la variance sur la plage testée** : à κ = 0,03 et 0,01, ϑ appris ne bat aucun des deux mélanges d'au moins 1 écart type sur NLL OBQA, AURC max-softmax ou AUROC OOD.")
    md.append("")
    md += power()
    if not verdict["complet"]:
        md.append("\nAttention : comparaisons incomplètes (moins de 3 graines quelque part).")
    md.append("\nÉcart de ϑ appris à chaque mélange (positif = ϑ appris meilleur) : en écarts types du critère, puis différence moyenne, puis graines où ϑ appris est meilleur / moins bon (information, non compté).\n")
    md.append("| κ | Mélange | " + " | ".join(c for _, c, _ in CRITERIA) + " |")
    md.append("|---|---|" + "---|" * len(CRITERIA))
    for k in KAPPAS:
        for sh, label in SHUFFLES:
            cells = []
            for key, _, _ in CRITERIA:
                d = verdict["detail"].get(f"{k:g}|{sh}|{key}")
                cells.append("n/a" if d is None else f"{d['ecart_en_et']:+.3f} é.t. ; {d['ecart']:+.5f} ; {d['paires_meilleur']} / {d['paires_pire']}")
            md.append(f"| {k:g}{'' if k in COUNTED else ' †'} | {label} | " + " | ".join(cells) + " |")

    md.append("\n## Différences appariées graine par graine, points principaux (ϑ appris moins mélange ; information)\n")
    md.append("| κ | Mélange | graine | " + " | ".join(n for _, n in METRICS) + " |")
    md.append("|" + "---|" * (len(METRICS) + 3))
    for k in KAPPAS:
        for sh, label in SHUFFLES:
            for r in runs(k, LR):
                md.append(f"| {k:g}{'' if k in COUNTED else ' †'} | {label} | {r['cfg']['seed']} | " + " | ".join(f"{r['variants']['appris'][m] - r['variants'][sh][m]:+.5f}" for m, _ in METRICS) + " |")

    md.append("\n## Interprétation\n")
    md += interpretation(verdict)

    md.append("\n## Pour information, non compté : les 36 autres points\n")
    md.append("ϑ appris aux autres lr, mêmes trois variantes (moyenne ± écart type ; dernière colonne : plus grand écart absolu à ϑ appris sur les trois critères, en écarts types) :\n")
    md.append("| κ | lr | Variante | " + " | ".join(n for _, n in METRICS) + " | ϑ/c médiane | part u > 1 | écart max | n |")
    md.append("|" + "---|" * (len(METRICS) + 7))
    for k in KAPPAS:
        for lr in LRS:
            rs = runs(k, lr)
            if lr == LR or len(rs) < 2:
                continue
            for v, label in VARIANTS:
                gap = "" if v == "appris" else f"{max(abs(compare(rs, v, key, sense)['ecart_en_et']) for key, _, sense in CRITERIA):.3f}"
                md.append(f"| {k:g} | {lr:g} | {label} | " + " | ".join(A.ms([r["variants"][v][m] for r in rs]) for m, _ in METRICS)
                          + f" | {np.mean([r['variants'][v]['theta_sur_c_mediane'] for r in rs]):.3f} | {u_share(rs):.3f} | {gap} | {len(rs)} |")
    md.append("\nRuns entraînés avec ϑ mélangé ou constant, évalués avec leur propre ϑ (lr 0,03). Leurs poids diffèrent de ceux du premier tableau : un écart avec lui mêle entraînement et variance.\n")
    md.append("| κ | Entraînement | " + " | ".join(n for _, n in METRICS) + " | ϑ/c médiane | part u > 1 | n |")
    md.append("|" + "---|" * (len(METRICS) + 5))
    for k in KAPPAS:
        for t, label in (("melange", "ϑ mélangé"), ("constant", "ϑ constant/tenseur")):
            rs = runs(k, LR, t)
            if rs:
                md.append(f"| {k:g} | {label} | " + " | ".join(A.ms([r["variants"]["propre"][m] for r in rs]) for m, _ in METRICS)
                          + f" | {np.mean([r['variants']['propre']['theta_sur_c_mediane'] for r in rs]):.3f} | {u_share(rs):.3f} | {len(rs)} |")

    allr = [r for k in KAPPAS for lr in LRS for r in runs(k, lr)]
    capped = {sh: [r["variants"][sh]["part_plafonnee"] for r in allr] for sh, _ in SHUFFLES}
    md.append("\n## Limites de cette section\n")
    md.append("- Voir ci-dessus : le critère avait très peu de capacité de détection. L'ampleur du changement de J Σ Jᵀ entre variantes, qui le dirait directement, n'a pas été mesurée.")
    md.append("- Une permutation par point de reprise, et seulement 3 permutations distinctes de chaque type : la graine dépend de la graine du run (A5 point 4), elles sont donc réutilisées à tous les κ et lr.")
    md.append("- Part des coordonnées ramenées au plafond après permutation : " + " ; ".join(f"{label}, au plus {max(capped[sh]) * 100:.3f} %" for sh, label in SHUFFLES) + ".")
    md.append("- Le seuil d'un écart type inclut la variabilité d'entraînement entre graines, alors que les variantes partagent leurs poids (A5 point 8) : le tableau des écarts et le tableau graine par graine donnent la taille de l'effet apparié.")
    md.append("- 3 graines, tailles de la version 1, un seul jeu en domaine ; prédictif linéarisé seulement (pas d'échantillons de poids).")
    md.append("\nContrôle de la chaîne : le même script appliqué au run D `f1_d_s0` de la version 1 (`results/kappa_pred/control/`) redonne son évaluation linéarisée (s², T, NLL OBQA, ECE, NLL décalée, AUROC, les deux AURC). "
              "Il vérifie l'ordre des coordonnées, le réglage et les métriques ; il ne teste ni la permutation de ϑ ni la sensibilité des métriques à ϑ.")
    md.append(f"\nRuns sautés pour durée : {', '.join(timeouts) if timeouts else 'aucun'}.\n")
    md.append("Refaire : `python scripts/kappa_pred.py --run f1_d_s0 --control`, `python scripts/kappa_pred.py --all`, puis `python scripts/kappa_pred_report.py`. Relancer `scripts/kappa_report.py` réécrit le fichier sans cette section : lancer celui-ci ensuite.")

    f = ROOT / "RESULTS_KAPPA.md"
    old = f.read_text()
    head = old.split(MARK)[0] if MARK in old else old + "\n"
    f.write_text(head + "\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
