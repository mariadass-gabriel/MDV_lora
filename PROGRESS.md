# PROGRESS

État courant : **version 1 terminée** (phases 1 à 6, `RESULTS_V1.md`). Arrêt. La version 2 (phases 7 et 8) ne commence que sur le prompt final. Ni confirmation ni 1,5B lancés.

## Journal
(une ligne par étape : date, étape, résultat réel, tag git)
- 2026-12-02, phase 1 : `git init` dans pvi_lora_llm (le dépôt englobant est le dossier personnel, non utilisé). `python -c "import torch..."` → torch 2.15.0, arm64, MPS True. data/ : 6 jeux présents ; hf_cache/ : Qwen2.5-0.5B et 1.5B présents (4,0 Go). `pytest -q tests/` → 10 passed. PREREGISTRATION.md écrit et committé avant tout run. Tag etape-1.
- 2026-12-03, phase 2 (pilote, graine 900, 200 exemples, 5 époques, `results/pilot/`, non citable) : `python scripts/sweep.py "configs/pilot/*.json"` → 8 runs complets (AdamW+Laplace, IVON, uCBOpt, uCBOpt-adapt, uCBOpt-diag, D, D ϑ mélangé, D ϑ constant), aucun NaN, chaîne entraînement → MAP+T → linéarisé → quantification 4 bits → JSON de bout en bout. Essai de stabilité (25 pas, 29 + 14 runs) dans `results/pilot/stability*`. Résumé : `results/pilot/summary.txt`. Un premier pilote écarté (réglage s² à T=1) dans `results/discarded/`.
- 2026-12-03, phase 4 (code) : `src/optim.py` (uCBOpt, uCBOpt-adapt, uCBOpt-diag, D avec protections et ablations), `src/predict.py` (Jacobiennes par exemple, prédictif linéarisé, Laplace diagonal, quantification 4 bits, métriques), `src/merge.py`, `src/runner.py`, scripts de grille/sélection/terrain 1/terrain 2/fusion/agrégation. `pytest -q tests/` → 37 passed (D : 0 < ϑ < c, aucun NaN sur κ de 1e-6 à 1e2, protections actives, formes fermée/sécante, tests à la main de uCBOpt et uCBOpt-adapt contre les algorithmes du papier, Jacobiennes par exemple contre autograd et différences finies).

## Rapport de fin de première tranche (phase 3)
**Ce qui tourne** : tout le pipeline sur Qwen2.5-0.5B, LoRA rang 8 sur q et v (540 672 paramètres), sortie par logits des lettres A–D, 6 jeux hors ligne.

**Preuves** (commande → sortie réelle) :
- `python scripts/summ_pilot.py` (extrait, graine 900, non citable) : pilot_d : step=0,250 s, mémoire RSS 1,8 Go / MPS 4,6 Go, MAP NLL 1,026, linéarisé NLL 1,013 (s²=1e-6, T=4,36), ϑ/c médiane 0,778 (5 % 0,708 ; 95 % 0,780), hors [0,1 ; 0,9] = 0 ; frac_clip 0, frac_tensor_cap 0, global_cap 0. pilot_adamw : MAP NLL 0,946, Laplace diag. NLL 0,941. pilot_ucbopt : ϑ/c = 0,078, hors [0,1 ; 0,9] = 1,00 avec ϑ = 0,1 δ (saturé en bas : à garder en tête pour l'interprétation de uCBOpt ; ce n'est pas la variante D).
- `pytest -q tests/` → 37 passed.

**Mesures** (pilote, 5 époques de 25 pas, lot 8) :
- Temps par pas médian : AdamW 0,189 s ; IVON 0,191 ; uCBOpt 0,188 ; uCBOpt-adapt 0,189 ; uCBOpt-diag 0,225 ; D 0,250 (+32 % : normes par tenseur synchronisées).
- Mémoire pic : 1,8 Go RSS, 4,6 à 5,8 Go MPS (limite 16 Go).
- Coût du prédictif : MAP 0,008 s/exemple ; linéarisé (3 passes arrière) 0,046 s/exemple ; 10 échantillons de poids non mesurés (repli non utilisé). Laplace diag. : Fisher exact sur 200 exemples en 7 s.
- Run complet (entraînement + évaluation complète) ≈ 100 à 125 s ; run de grille (évaluation MAP seule) ≈ 60 s.

**Constats utiles** : le modèle surapprend vite (loss d'entraînement ≈ 0,002 à 0,008, T du MAP ≈ 4 à 5), donc la calibration est un vrai enjeu. ϑ/c de D est quasi uniforme dans un tenseur (écart 5 %-95 % de 0,07) mais varie entre couches (0,4 à 0,78) : l'ablation « ϑ constant par couche » sera donc proche de D, à rapporter tel quel. IVON avec β2 = 0,99 n'apprend pas sur 125 pas (bruit qui explose), d'où β2 dans sa grille.

**Tailles fixées pour la suite** (PREREGISTRATION.md amendement A1) : N_train = 240, 4 époques, lot 8 (120 pas) ; sous-échantillons de validation fixes ; grilles : AdamW 6, IVON 6, uCBOpt 6, uCBOpt-adapt 6, uCBOpt-diag 6, D 24 configurations × 3 graines (0 à 2) = 162 runs de grille.

## Phase 5 (version 1, validation seulement, graines 0 à 2)
Commandes (toutes avec `caffeinate -i`, un processus par run) → sorties réelles :
- `python scripts/grid.py` → 216 runs dans `results/grid/` (0 NaN), `results/grid/best.json` (tags etape-4, commit b9e0f9e).
- `python scripts/select_d.py` → 24 runs, `results/select/decision.json` : aucune option adoptée (tag etape-5a).
- `python scripts/final1.py` → `[terrain1] batch 2706s`, 27 runs ok dans `results/terrain1/` (tag etape-5b).
- `python scripts/terrain2.py per_task && python scripts/terrain2.py fusion && python scripts/terrain2.py seq` → 18 runs par tâche, 3 fusions, `[seq] batch 7248s`, 75 runs ok (`results/logs/terrain2.log`). Deux runs au-delà de 2× le temps prévu, relancés à part avec les mêmes métriques (DECISIONS.md).
- `python scripts/time_pred.py` → MAP 0,0070 s/exemple, linéarisé 0,0349 s/exemple.
- `python scripts/aggregate.py` → `results/tables_v1.md`, `results/v1_criteria.json`, `figures/`.
- `python scripts/estimate_v2.py` → `results/estimate_v2.json`.
- `pytest -q tests/` → 37 passed.

La section ci-dessus décrit le premier passage ; une partie de ses résultats a été remplacée après la revue (ci-dessous).

## Phase 6 : revue, corrections, résultats
- Revue du sous-agent `relecteur` (lecture seule) : formule de D et uCBOpt conformes, pas de réglage sur le test, graines et règle de gain respectées ; écarts signalés : ϑ mélangé à précision négative, « cap seul » différent de l'ablation préinscrite, verdict « pipeline stable » sans tests ni temps, ϑ/c par couche pendant l'entraînement absent, sensibilité rapportée sur val-cal, oubli en précision, coût du terrain 2 et de Laplace absents.
- Bug trouvé en vérifiant (non signalé par la revue) : c et ϑ de D exportés dans l'ordre des groupes (A puis B) et non du modèle. Touché : prédictif linéarisé de D et ablations, poids c / ϑ / √ϑ / ϑ mélangé du terrain 2. Non touché : entraînement, grilles, sélection.
- PREREGISTRATION.md amendement A3 committé avant les relances (commit 00455e3). `pytest -q tests/` → 40 passed. Anciens résultats dans `results/discarded/*_avant_relecture/`.
- Relances : `python scripts/final1.py && python scripts/terrain2.py per_task && python scripts/terrain2.py fusion && python scripts/terrain2.py seq` (log `results/logs/rerun_a3.log`) → `[final1] batch 2676s`, `[terrain2] batch 1336s`, `[seq] batch 3917s`, `CHAINE_TERMINEE`, aucun rc non nul. Terrain 1 : 30 runs ok ; terrain 2 : 18 runs ok et 3 fusions ; séquentiel : 75 runs ok. Un run lent (t2_d_boolq_s2, 637 s, DECISIONS.md).
- Contrôles : MAP de D identique à avant ; uCBOpt, adapt, diag identiques ; LoRA D par tâche (poids et Fisher) identiques bit à bit.
- `python scripts/sensitivity_eval.py` → `48 points ; écart maximal avec la NLL de val-cal de la grille : 0.00e+00`.
- `python scripts/time_pred.py` → MAP 0,0070 s/exemple, linéarisé 0,0341 s/exemple.
- `python scripts/diag_theta.py`, `python scripts/diag_merge.py` → `results/diag/`.
- `python scripts/run_tests.py` → `40 passed, 1 warning`.
- `python scripts/estimate_v2.py` → 0,5B 10,9 h (λ figés), 19,15 h avec λ re-réglés, 1,5B 3,54 h extrapolé.
- `python scripts/aggregate.py && python scripts/make_results.py` → `results/tables_v1.md`, `results/v1_criteria.json`, `figures/`, `RESULTS_V1.md`.

Critères (détail dans `RESULTS_V1.md`) : pipeline stable oui (temps à juger) ; signal de gain oui sur 1 critère sur 4 (NLL 4 bits) ; règle de DESIGN.md (≥ 2) non ; information de ϑ non (terrain 1 et terrain 2). Pour comparaison, les chiffres d'avant correction donnaient les mêmes verdicts.


## Balayage exploratoire de κ (PREREGISTRATION.md A4, après la version 1)
- A4 écrit et committé avant les runs (36e890a). Environnement vérifié : torch 2.15.0, MPS True, .venv, hf_cache et data présents.
- `python scripts/kappa_sweep.py` (caffeinate, nohup, `results/logs/kappa.log`) → `KAPPA_TERMINE 2249s, 0 run(s) sauté(s)` : 45 runs ok, aucun NaN.
- `python scripts/kappa_report.py` → `RESULTS_KAPPA.md`, `results/kappa/verdict.json`. Verdict : ϑ inerte sur toute la plage testée. Relu par le sous-agent `relecteur`, écarts corrigés.

## ϑ dans la variance prédictive (PREREGISTRATION.md A5, exploratoire)
- A5 écrit et committé avant les évaluations (610b371).
- `python scripts/kappa_pred.py --run f1_d_s0 --control` → mêmes s², T et métriques que l'évaluation linéarisée de `results/terrain1/f1_d_s0.json`.
- `python scripts/kappa_pred.py --all` (caffeinate, nohup, `results/logs/kappa_pred.log`) → `PRED_TERMINE 2751s, 0 run(s) sauté(s)` : 45 points.
- `python scripts/kappa_pred_report.py` → section ajoutée à `RESULTS_KAPPA.md`, `results/kappa_pred/verdict.json`. Verdict : ϑ non informatif dans la variance sur la plage testée ; capacité de détection du critère très faible. Relu par le sous-agent `relecteur`, écarts corrigés.
- `pytest -q tests/` → `40 passed, 1 warning`.

## Diagnostic de la variance sous mélange de ϑ (PREREGISTRATION.md A6, descriptif)
- A6 committé avant les mesures (b274ecc), point 8 ajouté après le premier point (81cccef).
- `python scripts/kappa_cov.py --all` → `COV_TERMINE 446s, 0 échec(s)` : 9 points, contrôle NLL à 0.0.
- `python scripts/kappa_cov_report.py` → section ajoutée à `RESULTS_KAPPA.md`. Non relu par `relecteur`.
- `pytest -q tests/` → `40 passed, 1 warning`.
