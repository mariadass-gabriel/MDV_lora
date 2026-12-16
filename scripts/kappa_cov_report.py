"""Ajoute à la fin de RESULTS_KAPPA.md la section du diagnostic A6 (après la section A5).

Ne touche pas au texte qui précède son repère. Relancer kappa_pred_report.py efface cette section : lancer celui-ci ensuite."""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results/kappa_pred/cov"
MARK = "<!-- A6 : section écrite par scripts/kappa_cov_report.py -->"
KAPPAS = ["0.03", "0.01", "0.003"]
SH = [("melange_tenseur", "mélangé dans chaque tenseur"), ("melange_entre", "mélangé entre tenseurs")]
REF = [("sans_variance", "repère a : sans variance"), ("autre_graine", "repère b : autre graine de tirage")]
METRICS = [("nll_id", "NLL OBQA"), ("aurc_maxsoftmax", "AURC max-softmax"), ("auroc_ood", "AUROC OOD")]


def runs(k):
    fs = [OUT / f"k4_k{k}_lr0.03_s{s}.json" for s in (0, 1, 2)]
    return [json.loads(f.read_text()) for f in fs if f.exists()]


def rng(v, f="{:.3f}"):
    return f.format(min(v)) + " à " + f.format(max(v))


def main():
    data = {k: runs(k) for k in KAPPAS}
    allr = [r for rs in data.values() for r in rs]
    ctrl = max(max(r["controle_nll"].values()) for r in allr)
    md = [MARK, "", "# De combien le mélange de ϑ change la variance prédictive (A6, ajouté le 2026-12-04)\n"]
    md.append(f"Diagnostic après coup, descriptif, **sans critère : le verdict A5 ne change pas**. {len(allr)} points principaux d'A5, mêmes permutations, val-éval des quatre jeux, (s², T) de la variante « appris » appliqué à toutes les variantes. "
              f"Contrôle : la NLL OBQA recalculée de chaque variante à son propre couple d'A5 diffère d'au plus {ctrl:.1e} de celle d'A5.\n")

    md.append("## Variance des différences de logits : mélangé / appris (min à max sur les 3 graines)\n")
    md.append("| κ | Mélange | rapport médian (échelle commune) | 5e centile du rapport / médiane | 95e centile | plus grand écart du rapport à 1 | n |")
    md.append("|---|---|---|---|---|---|---|")
    for k, rs in data.items():
        for sh, label in SH:
            v = [r["variance"][sh] for r in rs]
            md.append(f"| {k} | {label} | {rng([x['rapport_median'] for x in v])} | {rng([x['p05'] for x in v])} | {rng([x['p95'] for x in v])} | {rng([x['ecart_max_a_1'] for x in v])} | {len(rs)} |")

    for draws in (100, 2000):
        key = f"tirages_{draws}"
        md.append(f"\n## Probabilités et métriques à (s², T) fixés, {draws} tirages" + (" (protocole d'A5)" if draws == 100 else " (A6 point 8, ajouté après le premier point)") + "\n")
        md.append("Distance en variation totale par exemple à la prédiction « appris » (moyenne des 3 graines ; maximum sur les graines et les exemples), puis différence appris moins comparaison (moyenne ; plus grande valeur absolue sur les graines).\n")
        md.append("| κ | Comparaison à « appris » | TV moyenne | TV max | " + " | ".join(n for _, n in METRICS) + " |")
        md.append("|" + "---|" * (4 + len(METRICS)))
        for k, rs in data.items():
            for c, label in SH + REF:
                cells = []
                for m, _ in METRICS:
                    d = [r[key]["diff_metriques"][c][m] for r in rs]
                    cells.append(f"{np.mean(d):+.4f} ; {max(abs(x) for x in d):.4f}")
                md.append(f"| {k} | {label} | {np.mean([r[key]['tv'][c]['moyenne'] for r in rs]):.5f} | {max(r[key]['tv'][c]['max'] for r in rs):.4f} | " + " | ".join(cells) + " |")

    md.append("\n## Lecture\n")
    md += reading(data, allr)
    md.append("\n## Limites\n")
    md.append("- (s², T) fixés à ceux de la variante « appris » : choisis à 100 tirages, ils ne sont pas réglés de nouveau à 2000.")
    md.append("- Une seule permutation de chaque type par graine (3 en tout), réutilisée aux trois κ ; 3 graines ; val-éval, un seul jeu en domaine ; prédictif linéarisé.")
    md.append("- La variance mesurée est celle des différences de logits avant le facteur s² (commun aux variantes).")
    md.append("\nRefaire : `python scripts/kappa_cov.py --all`, puis `python scripts/kappa_cov_report.py`. Relancer `scripts/kappa_pred_report.py` ou `scripts/kappa_report.py` efface cette section.")

    f = ROOT / "RESULTS_KAPPA.md"
    old = f.read_text()
    head = old.split(MARK)[0] if MARK in old else old + "\n"
    f.write_text(head + "\n".join(md) + "\n")
    print("\n".join(md))


def reading(data, allr):
    var = lambda sh, key: [r["variance"][sh][key] for r in allr]
    shuf = [s for s, _ in SH]
    out = [f"1. Mélanger ϑ multiplie surtout la variance par un facteur commun aux exemples : rapport médian de {min(var(shuf[0], 'rapport_median')):.3f} à {max(var(shuf[0], 'rapport_median')):.3f} (dans les tenseurs) et de "
           f"{min(var(shuf[1], 'rapport_median')):.3f} à {max(var(shuf[1], 'rapport_median')):.3f} (entre tenseurs). Une fois ce facteur retiré, 90 % des rapports tiennent entre {min(x for sh in shuf for x in var(sh, 'p05')):.3f} et {max(x for sh in shuf for x in var(sh, 'p95')):.3f}. "
           "La variance est plus petite avec ϑ appris qu'avec ses mélanges. La grille de s² avance d'un facteur 10 : s² seul ne peut donc pas compenser un facteur de cet ordre."]
    tv = lambda r, c, d: r[f"tirages_{d}"]["tv"][c]["moyenne"]
    mean_tv = {(k, c, d): float(np.mean([tv(r, c, d) for r in rs])) for k, rs in data.items() for c, _ in SH + REF for d in (100, 2000)}
    tvs = [mean_tv[k, sh, 2000] for k in KAPPAS for sh in shuf]
    rel = [mean_tv[k, sh, 2000] / mean_tv[k, "sans_variance", 2000] for k in KAPPAS for sh in shuf]
    noise100, noise2000 = ([mean_tv[k, "autre_graine", d] for k in KAPPAS] for d in (100, 2000))
    effect = [mean_tv[k, "sans_variance", 2000] for k in KAPPAS]
    out.append(f"2. Sur les probabilités (2000 tirages), le mélange déplace la prédiction de {min(tvs):.4f} à {max(tvs):.4f} en variation totale moyenne, soit {min(rel) * 100:.0f} à {max(rel) * 100:.0f} % de ce que déplace la variance elle-même ({min(effect):.3f} à {max(effect):.3f}). "
               f"Le bruit entre deux graines de tirage est de {min(noise100):.3f} à {max(noise100):.3f} à 100 tirages et de {min(noise2000):.4f} à {max(noise2000):.4f} à 2000.")
    parts = []
    for m, name in METRICS:
        best, absmax = 0.0, 0.0
        for k, rs in data.items():
            seed_sd = np.std([r["tirages_2000"]["metriques_appris"][m] for r in rs], ddof=1)
            for sh in shuf:
                d = [r["tirages_2000"]["diff_metriques"][sh][m] for r in rs]
                best, absmax = max(best, abs(np.mean(d)) / seed_sd), max(absmax, max(abs(x) for x in d))
        parts.append(f"{name} : au plus {best:.2f} écart type entre graines (au plus {absmax:.4f} sur une graine)")
    out.append("3. Sur les métriques du critère, à (s², T) fixés et 2000 tirages, l'écart moyen entre ϑ appris et un mélange vaut : " + " ; ".join(parts)
               + ". Mesuré ainsi, l'effet d'une permutation reste très loin du seuil d'1 écart type : avec ces ϑ, le critère d'A5 n'avait pratiquement aucune chance d'être franchi. Son verdict dit que l'effet est petit devant la variabilité entre graines, pas qu'il est nul.")
    refs = lambda c, d, m: [float(np.mean([r[f"tirages_{d}"]["diff_metriques"][c][m] for r in rs])) for rs in data.values()]
    worst = {m: max(abs(r["tirages_100"]["diff_metriques"]["autre_graine"][m]) for r in allr) for m, _ in METRICS}
    out.append("4. À 100 tirages (protocole de la version 1 et d'A5), changer seulement la graine de tirage déplace les métriques jusqu'à " + " ; ".join(f"{n} {worst[m]:.4f}" for m, n in METRICS)
               + ". C'est du même ordre que l'effet attribué à la variance au point 4 de la section A5, ou plus grand. À 2000 tirages et même (s², T), variance moins sans variance (aux κ 0.03, 0.01, 0.003) : "
               + " / ".join(f"{n} " + " ; ".join(f"{x:+.4f}" for x in refs("sans_variance", 2000, m)) for m, n in METRICS)
               + " (NLL et AURC : négatif = mieux ; AUROC : négatif = moins bien). Le prédictif linéarisé de la version 1 utilise le même tirage à 100 échantillons ; l'effet de ce bruit sur ses comparaisons entre méthodes n'a pas été mesuré.")
    return out


if __name__ == "__main__":
    main()
