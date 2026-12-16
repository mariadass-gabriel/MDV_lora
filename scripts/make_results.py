"""Écrit RESULTS_V1.md à partir de results/ : critères, notes factuelles, durée estimée de la version 2, puis les tableaux.

À lancer après aggregate.py. Les chiffres viennent des fichiers de results/ (et des tailles de data/*/dataset_info.json)."""
import glob
import json
from pathlib import Path

import numpy as np

import aggregate as A

ROOT = Path(__file__).resolve().parent.parent
SEEDS = [0, 1, 2]
TASKS = ["obqa", "boolq", "winogrande_s"]
CRIT_HEAD = "## Tableau des critères pour le lancement final"


def read(path):
    return json.loads((ROOT / path).read_text())


def status():
    crit = read("results/v1_criteria.json")
    counts = crit["pipeline_stable"]["comptes"]
    mps, rss = [], []
    for d in ("grid", "select", "terrain1", "terrain2", "terrain2seq"):
        for f in glob.glob(str(ROOT / "results" / d / "*.json")):
            r = json.loads(Path(f).read_text())
            if "train" in r:
                mps.append(r["train"]["peak_mem"]["mps"])
                rss.append(r["train"]["peak_mem"]["rss"])
                if "peak_mem_after_eval" in r:
                    mps.append(r["peak_mem_after_eval"]["mps"])
    cfg = read("results/terrain1/f1_d_s0.json")["cfg"]
    tests = read("results/tests.json")
    clock = read("results/clock.json")
    md = ["## Statut\n", "| Point | Valeur |", "|---|---|"]
    md.append("| Portée | validation seulement ; aucun exemple de test lu ; ni confirmation (graines 100 à 102) ni 1,5B lancés |")
    md.append("| Graines | sélection 0 à 2 (n = 3 : « 1 écart type » est un critère faible) |")
    md.append(f"| Tailles | N_train {cfg['n_train']}, {cfg['epochs']} époques, lot {cfg['bs']}, 0,5B |")
    md.append("| Runs conservés (NaN) | " + ", ".join(f"{k} {v['runs']} ({v['nan']})" for k, v in counts.items()) + " |")
    md.append(f"| Pic mémoire relevé (limite 16 Go) | MPS {max(mps):.1f} Go ; RSS {max(rss):.1f} Go |")
    md.append(f"| Temps actif cumulé des runs d'entraînement (`results/clock.json`, relances comprises) | {clock['active_seconds'] / 3600:.1f} h |")
    md.append(f"| Tests | {tests['summary']} |")
    md.append("")
    return md


def verdict():
    c = read("results/v1_criteria.json")
    p, g = c["pipeline_stable"], c["signal_gain"]
    yes = lambda b: "oui" if b else "non"
    won = [k for k, v in g["criteres"].items() if v["ok"]]
    md = ["## Verdict provisoire (version 1)\n"]
    md.append(f"- Pipeline stable (NaN, saturation de D, tests) : {yes(p['ok'])} ; compatibilité du temps avec la version 2 : à juger, aucun seuil chiffré.")
    md.append(f"- Signal de gain (lancement final) : {yes(g['ok_lancement'])}, {g['n_criteres_gagnes']} critère sur 4 ({', '.join(won) if won else 'aucun'}).")
    md.append(f"- Règle de gain de DESIGN.md (au moins 2 critères) : {yes(g['ok_regle_gain_design'])}.")
    md.append(f"- Information de ϑ : terrain 1 {yes(c['info_theta_terrain1']['ok'])} ; terrain 2 {yes(c['info_theta_terrain2'].get('ok'))}.")
    md.append("")
    return md


def seq_lambdas():
    """λ retenu par pondération (NLL val-cal moyenne), comme dans aggregate.table_seq."""
    out = {}
    for om in ("uniform", "vartheta", "sqrt", "c", "fisher", "shuffle"):
        cal = {}
        for lam in (0.1, 1.0, 10.0, 100.0):
            rs = [read(f"results/terrain2seq/sq_{om}_lam{lam:g}_s{s}.json") for s in SEEDS]
            cal[lam] = np.mean([[r["eval"]["tasks"][t]["cal_nll"] for t in ("obqa", "boolq")] for r in rs])
        out[om] = min(cal, key=cal.get)
    return out


def gaps():
    """Écart D (linéarisé) moins baseline, orienté (positif = D meilleur), en unités du plus grand des deux écarts types."""
    md = ["### Écart de D à chaque baseline, en écarts types (positif = D meilleur ; seuil du critère : 1, contre la meilleure baseline)\n"]
    md += ["| Critère | contre AdamW+T | contre IVON-LoRA |", "|---|---|---|"]
    for label, (key, sense) in list(A.CRIT.items()) + [("NLL OBQA", ("nll_id", -1))]:
        d = A.t1_values("d", key)
        cells = []
        for base in ("adamw", "ivon"):
            b = A.t1_values(base, key)
            gap = (np.mean(d) - np.mean(b)) * sense
            sd = max(np.std(d, ddof=1), np.std(b, ddof=1))
            cells.append(f"{gap:+.3f} ({gap / sd:+.2f} é.t.)" if sd > 0 else f"{gap:+.3f}")
        md.append(f"| {label} | " + " | ".join(cells) + " |")
    md.append("")
    return md


def notes():
    md = ["## Notes factuelles\n"]
    md += gaps()
    dq = {lab: np.mean(A.t1_values(lab, "nll_quant4")) - np.mean(A.t1_values(lab, "nll_id")) for lab in A.LABELS}
    worst = max(dq, key=lambda k: abs(dq[k]))
    md.append(f"- Quantification 4 bits simulée : elle change la NLL OBQA d'au plus {abs(dq[worst]):.4f} en moyenne sur les graines ({A.NAMES[worst]}). Le critère « NLL 4 bits » redit donc presque la NLL sans quantification.")
    s2 = []
    for lab in A.LABELS[1:]:
        for s in SEEDS:
            s2.append(read(f"results/terrain1/f1_{lab}_s{s}.json")["eval"].get("s2", 0.0))
    md.append(f"- Prédictif linéarisé : s² retenu sur val-cal entre {min(s2):.1e} et {max(s2):.1e} (tous runs à variance du terrain 1).")
    parts = []
    for key, label in (("nll_id", "NLL OBQA"), ("aurc_worstcase", "AURC pire cas"), ("auroc_ood", "AUROC hors domaine"), ("nll_shift", "NLL décalé")):
        parts.append(f"{label} {np.mean(A.t1_values('d', key, 'map')):.3f} puis {np.mean(A.t1_values('d', key)):.3f}")
    md.append("- D, MAP + T puis linéarisé (mêmes poids) : " + " ; ".join(parts) + ".")
    md.append("- NLL OBQA du terrain 1, famille uCBOpt : " + " ; ".join(f"{A.name(lab)} {np.mean(A.t1_values(lab, 'nll_id')):.3f}" for lab in ("ucbopt", "adapt", "diag", "d")) + f" ; AdamW+T {np.mean(A.t1_values('adamw', 'nll_id')):.3f}, IVON-LoRA {np.mean(A.t1_values('ivon', 'nll_id')):.3f}.")
    sat = {lab: A.saturation(lab) for lab in A.THETA}
    rows = []
    for lab, v in sat.items():
        if v is None:
            continue
        p50 = np.mean([read(f"results/terrain1/f1_{lab}_s{s}.json")["train"]["theta_stats"][-1]["p50"] for s in SEEDS])
        rows.append(f"{A.NAMES[lab]} {v:.2f} (médiane ϑ/c {p50:.3f})")
    md.append("- Saturation (fraction hors [0,1 ; 0,9], seuil 0,5) : " + " ; ".join(rows) + ".")
    t = read("results/diag/theta_constantes.json")
    md.append(f"- ϑ de D et constantes : une coordonnée à gradient nul aurait ϑ/c = {t['ratio_gradient_nul']:.4f} (fixé par h0, β2, β3, δ, κ) ; {100 * t['fraction_a_1pct']:.1f} % des coordonnées sont à moins de 1 % de cette valeur ; médiane de ϑ/c {t['ratio_median']:.4f} ; part de h dans c, médiane {t['part_h_dans_c_mediane']:.3f}, 95 % {t['part_h_dans_c_p95']:.3f}.")
    imp = read("results/diag/importance_spread.json")
    md.append("- Dispersion des poids de fusion et de pénalité (coefficient de variation, importances normalisées à moyenne 1) : " + " ; ".join(f"{t_} : ϑ {imp[t_]['vartheta']['cv']:.3f}, √ϑ {imp[t_]['sqrt']['cv']:.3f}, c {imp[t_]['c']['cv']:.3f}, Fisher {imp[t_]['fisher']['cv']:.2f}" for t_ in TASKS) + ".")
    fs = [read(f"results/terrain2/fusion_s{s}.json") for s in SEEDS]
    nll = {k: np.mean([np.mean([f[k][t_]["nll"] for t_ in TASKS]) for f in fs]) for k in fs[0]}
    merged = {k: v for k, v in nll.items() if k != "base" and not k.endswith(":individuel")}
    best = min(merged, key=merged.get)
    md.append(f"- Fusion (NLL moyenne des 3 tâches) : meilleure fusion `{best}` {merged[best]:.3f} ; D uniforme {nll['d:uniform']:.3f}, D ϑ {nll['d:vartheta']:.3f}, D √ϑ {nll['d:sqrt']:.3f}, D c {nll['d:c']:.3f}, D ϑ mélangé {nll['d:shuffle']:.3f} ; un LoRA par tâche (sans fusion) : D {nll['d:individuel']:.3f}, AdamW {nll['adamw:individuel']:.3f} ; base sans LoRA {nll['base']:.3f}.")
    fo = [read(f"results/terrain2seq/sq_none_s{s}.json")["eval"]["tasks"]["obqa"]["nll"] - read(f"results/terrain2/t2_d_obqa_s{s}.json")["eval"]["tasks"]["obqa"]["nll"] for s in SEEDS]
    md.append(f"- Séquentiel sans pénalité : oubli en NLL sur OBQA {np.mean(fo):.3f} ± {np.std(fo, ddof=1):.3f}. C'est la marge que les pénalités ont à réduire dans ce montage.")
    lams = seq_lambdas()
    edge = [f"{k} (λ = {v:g})" for k, v in lams.items() if v in (0.1, 100.0)]
    md.append("- Séquentiel, λ retenu au bord de la grille {0,1 ; 1 ; 10 ; 100} : " + (", ".join(edge) if edge else "aucun") + ".")
    crit = read("results/v1_criteria.json")
    sh = crit["info_theta_terrain1"]["detail"]
    for ab in ("d_shuffle", "d_const"):
        md.append(f"- {A.NAMES['d']} contre « {A.NAMES[ab]} » : " + " ; ".join(f"{k.split(':')[1]} {v['D']:.3f} contre {v['ablation']:.3f}" for k, v in sh.items() if k.startswith(ab + ":")) + ".")
    md.append("- Les ablations « cap haut seul » et « cap bas seul » gardent les hyperparamètres de uCBOpt-diag ; le pas effectif diffère avec ϑ, leur comparaison mélange donc ϑ et taille de pas.")
    md.append("- IVON-LoRA et les méthodes à variance sont évaluées avec le même prédictif linéarisé, sans échantillons de poids.")
    md.append("")
    return md


def version2():
    e = read("results/estimate_v2.json")
    h, a = e["hours"], e["assume"]
    labels = [("terrain1", "Terrain 1, 10 méthodes + Laplace, 3 graines"), ("sensibilite_kappa", "Sensibilité à κ"), ("terrain2_par_tache", "Terrain 2, un LoRA par tâche"),
              ("terrain2_fusion", "Terrain 2, fusion"), ("terrain2_sequentiel_lambda_figes", "Terrain 2, séquentiel, λ figés"), ("total_05B", "**Total 0,5B**")]
    md = ["## Durée estimée de la version 2\n"]
    md.append(f"Extrapolation à partir des temps mesurés en version 1 (`scripts/estimate_v2.py`), pour N_train {a['n_train']} (WG-S : {A.load('data/winogrande_s/train', 'dataset_info')['splits']['train']['num_examples']} disponibles), {a['epochs']} époques, lot {a['bs']}, {a['n_seeds']} graines, test OBQA {e['test_sizes']['obqa']}, ARC-E {e['test_sizes']['arc_easy']}, ARC-C {e['test_sizes']['arc_challenge']}, MMLU {a['mmlu_test_subset']} (sous-échantillon). Aucun run à ces tailles n'a été fait.\n")
    md += ["| Bloc | Heures |", "|---|---|"]
    md += [f"| {lab} | {h[k]:.2f} |" for k, lab in labels]
    md.append(f"| Si λ est re-réglé sur val-cal au lieu d'être figé, le séquentiel passe à | {h['terrain2_sequentiel_lambda_regles']:.2f} |")
    md.append(f"| Total 0,5B avec λ re-réglés | {h['total_05B'] - h['terrain2_sequentiel_lambda_figes'] + h['terrain2_sequentiel_lambda_regles']:.2f} |")
    md.append(f"| 1,5B (AdamW+T, IVON, D), extrapolé par la taille des poids (×{e['weight_ratio_15B']:.2f}), non mesuré | {h['modele_15B_extrapole']:.2f} |")
    md.append("")
    md.append("Ces durées supposent une machine non chargée. En version 1, quelques runs ont été plusieurs fois plus lents que la médiane (mémoire partagée avec d'autres applications, échange sur disque).\n")
    return md


def open_points():
    wg = A.load("data/winogrande_s/train", "dataset_info")["splits"]["train"]["num_examples"]
    has_boolq_test = (ROOT / "data/boolq/test").exists()
    md = ["## Points à trancher avant la version 2\n"]
    md.append("1. Règle de gain, branche « frontière coût / qualité » : elle n'est pas définie en nombres dans la préinscription. La définir sans toucher à la règle déjà écrite, avant tout run de confirmation.")
    md.append("2. uCBOpt : la valeur de ϑ retenue (0,1 δ) le met en saturation ; choisir s'il reste tel quel ou si le choix de ϑ est réglé en sélection.")
    md.append(f"3. WinoGrande-S : {wg} exemples d'entraînement, sous le N_train visé.")
    md.append(f"4. BoolQ : {'un split de test existe' if has_boolq_test else 'pas de split de test'} dans data/ ; le terrain 2 reste sur validation pour cette tâche.")
    md.append("5. Séquentiel : λ figés ou re-réglés (voir la durée).")
    md.append("6. Les hyperparamètres ont été réglés à la taille de la version 1 ; leur tenue avec bien plus de pas n'est pas testée.")
    md.append("7. 1,5B : mémoire non mesurée ; mesurer avant de lancer (limite 16 Go).")
    md.append("")
    return md


def main():
    tables = (ROOT / "results/tables_v1.md").read_text()
    body, crit = tables.split(CRIT_HEAD, 1)
    md = ["# Résultats, version 1 (petites tailles, validation seulement)\n"]
    md.append("Tableaux et notes factuelles. Tout est produit par `scripts/make_results.py` à partir de `results/`. Les chiffres de la version 1 ne sont pas des résultats de confirmation.\n")
    md += status()
    md += verdict()
    md.append(CRIT_HEAD + crit.rstrip() + "\n")
    md += notes()
    md += version2()
    md += open_points()
    md.append("## Écarts à la préinscription et incidents\n")
    md.append("- Amendements A1 (après pilote), A2 (après la première passe de grilles) et A3 (après les premiers résultats, revue du relecteur) : `PREREGISTRATION.md`.")
    md.append("- A3 : un bug d'ordre des vecteurs c et ϑ de D a faussé le prédictif linéarisé de D et les poids c / ϑ du terrain 2 ; les runs touchés ont été relancés. Les anciennes sorties sont dans `results/discarded/` (raison : `results/discarded/RAISON_avant_relecture.md`). Les ablations ont été corrigées après avoir vu des résultats.")
    md.append("- Autres choix et replis : `DECISIONS.md` ; points laissés à l'utilisateur : `A_FAIRE.md`.\n")
    md.append("# Tableaux\n")
    md.append(body.rstrip() + "\n")
    (ROOT / "RESULTS_V1.md").write_text("\n".join(md))
    print("RESULTS_V1.md écrit,", len((ROOT / "RESULTS_V1.md").read_text().splitlines()), "lignes")


if __name__ == "__main__":
    main()
