# Résultats, version 1 (petites tailles, validation seulement)

Tableaux et notes factuelles. Tout est produit par `scripts/make_results.py` à partir de `results/`. Les chiffres de la version 1 ne sont pas des résultats de confirmation.

## Statut

| Point | Valeur |
|---|---|
| Portée | validation seulement ; aucun exemple de test lu ; ni confirmation (graines 100 à 102) ni 1,5B lancés |
| Graines | sélection 0 à 2 (n = 3 : « 1 écart type » est un critère faible) |
| Tailles | N_train 240, 4 époques, lot 8, 0,5B |
| Runs conservés (NaN) | grid 216 (0), select 24 (0), terrain1 30 (0), terrain2 18 (0), terrain2seq 75 (0) |
| Pic mémoire relevé (limite 16 Go) | MPS 12.4 Go ; RSS 1.9 Go |
| Temps actif cumulé des runs d'entraînement (`results/clock.json`, relances comprises) | 8.0 h |
| Tests | 40 passed, 1 warning in 5.47s |

## Verdict provisoire (version 1)

- Pipeline stable (NaN, saturation de D, tests) : oui ; compatibilité du temps avec la version 2 : à juger, aucun seuil chiffré.
- Signal de gain (lancement final) : oui, 1 critère sur 4 (NLL quant. 4 bits).
- Règle de gain de DESIGN.md (au moins 2 critères) : non.
- Information de ϑ : terrain 1 non ; terrain 2 non.

## Tableau des critères pour le lancement final (PREREGISTRATION.md § 10)

| Critère | Résultat | Atteint |
|---|---|---|
| Pipeline stable, aucun NaN | 0 sur terrains 1 et 2 ; 0 sur 216 runs de grille | oui |
| Pipeline stable, ϑ/c de D non saturé | fraction hors [0,1 ; 0,9] = 0.000 (seuil 0,5) | oui |
| Pipeline stable, tests verts | 40 passed, 1 warning in 5.47s | oui |
| Pipeline stable, temps par pas compatible avec la version 2 | D 0.221 s/pas ; version 2 au 0,5B estimée à 10.9 h (pas de seuil chiffré préinscrit ; SPEC : une nuit, pouvant déborder) | à juger |
| Signal de gain, AURC pire cas : D contre IVON-LoRA d'au moins 1 écart type | D 0.214 (± 0.009) contre 0.218 (± 0.002) | non |
| Signal de gain, AUROC hors domaine : D contre AdamW+T d'au moins 1 écart type | D 0.690 (± 0.027) contre 0.704 (± 0.018) | non |
| Signal de gain, NLL décalé : D contre IVON-LoRA d'au moins 1 écart type | D 1.071 (± 0.043) contre 1.002 (± 0.012) | non |
| Signal de gain, NLL quant. 4 bits : D contre IVON-LoRA d'au moins 1 écart type | D 0.871 (± 0.024) contre 0.899 (± 0.010) | oui |
| Signal de gain, condition : NLL OBQA de D pas pire que celle d'AdamW+T | D 0.872 contre 0.901 | oui |
| **Signal de gain (≥ 1 critère + condition NLL)** | 1 critère(s) sur 4 | **oui** |
| Règle de gain de DESIGN.md (≥ 2 critères + condition NLL, indicatif en version 1) | 1 critère(s) | non |
| Règle de gain, seconde branche « frontière coût / qualité » | non définie quantitativement dans la préinscription : non évaluée, voir tableau de coût | non évalué |
| Information de ϑ, terrain 1 : D meilleur que ϑ mélangé ou constant d'au moins 1 écart type sur un critère | aucun (hors critères, pour information : aucun) | non |
| Information de ϑ, terrain 2 : ϑ ou √ϑ meilleur que ϑ mélangé d'au moins 1 écart type (fusion ou séquentiel) | fusion : vartheta contre mélangé : NLL 0.766 vs 0.770 (non), acc 0.586 vs 0.585 (non) ; sqrt contre mélangé : NLL 0.769 vs 0.770 (non), acc 0.584 vs 0.585 (non) ; séquentiel : vartheta contre mélangé : NLL moyen 0.778 vs 0.778 (non), acc 0.630 vs 0.631 (non), oubli NLL -0.003 vs -0.003 (non), AURC A 0.172 vs 0.172 (non), oubli acc 0.007 vs 0.004 (non) ; sqrt contre mélangé : NLL moyen 0.779 vs 0.778 (non), acc 0.630 vs 0.631 (non), oubli NLL -0.001 vs -0.003 (non), AURC A 0.172 vs 0.172 (non), oubli acc 0.007 vs 0.004 (non) | non |

## Notes factuelles

### Écart de D à chaque baseline, en écarts types (positif = D meilleur ; seuil du critère : 1, contre la meilleure baseline)

| Critère | contre AdamW+T | contre IVON-LoRA |
|---|---|---|
| AURC pire cas | +0.016 (+1.83 é.t.) | +0.004 (+0.40 é.t.) |
| AUROC hors domaine | -0.014 (-0.52 é.t.) | +0.037 (+1.37 é.t.) |
| NLL décalé | -0.011 (-0.27 é.t.) | -0.070 (-1.63 é.t.) |
| NLL quant. 4 bits | +0.030 (+0.99 é.t.) | +0.028 (+1.14 é.t.) |
| NLL OBQA | +0.029 (+0.98 é.t.) | +0.027 (+1.18 é.t.) |

- Quantification 4 bits simulée : elle change la NLL OBQA d'au plus 0.0009 en moyenne sur les graines (D, ϑ mélangé). Le critère « NLL 4 bits » redit donc presque la NLL sans quantification.
- Prédictif linéarisé : s² retenu sur val-cal entre 1.0e-07 et 1.0e-02 (tous runs à variance du terrain 1).
- D, MAP + T puis linéarisé (mêmes poids) : NLL OBQA 0.877 puis 0.872 ; AURC pire cas 0.215 puis 0.214 ; AUROC hors domaine 0.696 puis 0.690 ; NLL décalé 1.066 puis 1.071.
- NLL OBQA du terrain 1, famille uCBOpt : uCBOpt † saturée 0.875 ; uCBOpt-adapt 0.873 ; uCBOpt-diag 0.873 ; D (uCBOpt-SC) 0.872 ; AdamW+T 0.901, IVON-LoRA 0.899.
- Saturation (fraction hors [0,1 ; 0,9], seuil 0,5) : uCBOpt 1.00 (médiane ϑ/c 0.077) ; uCBOpt-adapt 0.00 (médiane ϑ/c 0.900) ; uCBOpt-diag 0.00 (médiane ϑ/c 0.900) ; uCBOpt-diag, cap haut seul 0.00 (médiane ϑ/c 0.900) ; uCBOpt-diag, cap bas seul 0.00 (médiane ϑ/c 0.100) ; D (uCBOpt-SC) 0.00 (médiane ϑ/c 0.854) ; D, ϑ mélangé 0.00 (médiane ϑ/c 0.853) ; D, ϑ constant/couche 0.00 (médiane ϑ/c 0.853).
- ϑ de D et constantes : une coordonnée à gradient nul aurait ϑ/c = 0.8556 (fixé par h0, β2, β3, δ, κ) ; 72.5 % des coordonnées sont à moins de 1 % de cette valeur ; médiane de ϑ/c 0.8538 ; part de h dans c, médiane 0.083, 95 % 0.147.
- Dispersion des poids de fusion et de pénalité (coefficient de variation, importances normalisées à moyenne 1) : obqa : ϑ 0.097, √ϑ 0.035, c 0.297, Fisher 7.91 ; boolq : ϑ 0.035, √ϑ 0.015, c 0.105, Fisher 8.31 ; winogrande_s : ϑ 0.013, √ϑ 0.006, c 0.020, Fisher 7.83.
- Fusion (NLL moyenne des 3 tâches) : meilleure fusion `d:ties` 0.757 ; D uniforme 0.769, D ϑ 0.766, D √ϑ 0.769, D c 0.765, D ϑ mélangé 0.770 ; un LoRA par tâche (sans fusion) : D 0.747, AdamW 0.749 ; base sans LoRA 0.792.
- Séquentiel sans pénalité : oubli en NLL sur OBQA 0.020 ± 0.026. C'est la marge que les pénalités ont à réduire dans ce montage.
- Séquentiel, λ retenu au bord de la grille {0,1 ; 1 ; 10 ; 100} : c (λ = 100), fisher (λ = 0.1).
- D (uCBOpt-SC) contre « D, ϑ mélangé » : AURC pire cas 0.214 contre 0.215 ; AUROC hors domaine 0.690 contre 0.689 ; NLL décalé 1.071 contre 1.071 ; NLL quant. 4 bits 0.871 contre 0.876 ; NLL OBQA 0.872 contre 0.877 ; ECE OBQA 0.068 contre 0.073.
- D (uCBOpt-SC) contre « D, ϑ constant/couche » : AURC pire cas 0.214 contre 0.215 ; AUROC hors domaine 0.690 contre 0.689 ; NLL décalé 1.071 contre 1.071 ; NLL quant. 4 bits 0.871 contre 0.876 ; NLL OBQA 0.872 contre 0.877 ; ECE OBQA 0.068 contre 0.074.
- Les ablations « cap haut seul » et « cap bas seul » gardent les hyperparamètres de uCBOpt-diag ; le pas effectif diffère avec ϑ, leur comparaison mélange donc ϑ et taille de pas.
- IVON-LoRA et les méthodes à variance sont évaluées avec le même prédictif linéarisé, sans échantillons de poids.

## Durée estimée de la version 2

Extrapolation à partir des temps mesurés en version 1 (`scripts/estimate_v2.py`), pour N_train 2000 (WG-S : 640 disponibles), 4 époques, lot 8, 3 graines, test OBQA 500, ARC-E 2376, ARC-C 1172, MMLU 1000 (sous-échantillon). Aucun run à ces tailles n'a été fait.

| Bloc | Heures |
|---|---|
| Terrain 1, 10 méthodes + Laplace, 3 graines | 4.79 |
| Sensibilité à κ | 0.76 |
| Terrain 2, un LoRA par tâche | 1.66 |
| Terrain 2, fusion | 0.48 |
| Terrain 2, séquentiel, λ figés | 3.21 |
| **Total 0,5B** | 10.90 |
| Si λ est re-réglé sur val-cal au lieu d'être figé, le séquentiel passe à | 11.46 |
| Total 0,5B avec λ re-réglés | 19.15 |
| 1,5B (AdamW+T, IVON, D), extrapolé par la taille des poids (×3.12), non mesuré | 3.54 |

Ces durées supposent une machine non chargée. En version 1, quelques runs ont été plusieurs fois plus lents que la médiane (mémoire partagée avec d'autres applications, échange sur disque).

## Points à trancher avant la version 2

1. Règle de gain, branche « frontière coût / qualité » : elle n'est pas définie en nombres dans la préinscription. La définir sans toucher à la règle déjà écrite, avant tout run de confirmation.
2. uCBOpt : la valeur de ϑ retenue (0,1 δ) le met en saturation ; choisir s'il reste tel quel ou si le choix de ϑ est réglé en sélection.
3. WinoGrande-S : 640 exemples d'entraînement, sous le N_train visé.
4. BoolQ : pas de split de test dans data/ ; le terrain 2 reste sur validation pour cette tâche.
5. Séquentiel : λ figés ou re-réglés (voir la durée).
6. Les hyperparamètres ont été réglés à la taille de la version 1 ; leur tenue avec bien plus de pas n'est pas testée.
7. 1,5B : mémoire non mesurée ; mesurer avant de lancer (limite 16 Go).

## Écarts à la préinscription et incidents

- Amendements A1 (après pilote), A2 (après la première passe de grilles) et A3 (après les premiers résultats, revue du relecteur) : `PREREGISTRATION.md`.
- A3 : un bug d'ordre des vecteurs c et ϑ de D a faussé le prédictif linéarisé de D et les poids c / ϑ du terrain 2 ; les runs touchés ont été relancés. Les anciennes sorties sont dans `results/discarded/` (raison : `results/discarded/RAISON_avant_relecture.md`). Les ablations ont été corrigées après avoir vu des résultats.
- Autres choix et replis : `DECISIONS.md` ; points laissés à l'utilisateur : `A_FAIRE.md`.

# Tableaux

## Hyperparamètres retenus (grille, NLL de val-cal après T au MAP, 3 graines)

| Méthode | Config | NLL val-cal |
|---|---|---|
| adamw | adamw_lr0.0003_wd0.1 | 0.9800 ± 0.0214 |
| ivon | ivon_lr0.003_b20.99999 | 1.0105 ± 0.0035 |
| ucbopt | ucbopt_lr0.01_d0.001 | 0.9813 ± 0.0160 |
| adapt | adapt_lr0.003_d0.001 | 0.9704 ± 0.0196 |
| diag | diag_lr0.003_d0.001 | 0.9745 ± 0.0154 |
| d | d_k1_lr0.01_h0.0003 | 0.9724 ± 0.0203 |

## Sélection des options de D (NLL val-cal après T, 3 graines)

| Étape | Alternative | NLL val-cal (moyenne ± sd) | Décision |
|---|---|---|---|
| départ | configuration courante | 0.9724 ± 0.0203 | |
| courbure | ivon | 1.0481 ± 0.0016 | gardé (meilleure alternative : ivon) |
| precision | secant | 0.9724 ± 0.0203 | gardé (meilleure alternative : secant) |
| kappa_facteur | kA3_kB1 | 0.9740 ± 0.0225 | gardé (meilleure alternative : kA1_kB0.333333) |
| kappa_facteur | kA0.333333_kB1 | 0.9729 ± 0.0192 | gardé (meilleure alternative : kA1_kB0.333333) |
| kappa_facteur | kA1_kB3 | 0.9760 ± 0.0230 | gardé (meilleure alternative : kA1_kB0.333333) |
| kappa_facteur | kA1_kB0.333333 | 0.9725 ± 0.0202 | gardé (meilleure alternative : kA1_kB0.333333) |
| schedule | linear | 0.9734 ± 0.0223 | gardé (meilleure alternative : linear) |

Configuration finale : `{"hp": {"kappa": 1.0, "lr": 0.01, "h0": 0.0003}, "schedule": "cosine"}`

## Terrain 1 : calibration et robustesse (val-éval, graines 0 à 2, moyenne ± écart type)

Prédictif : MAP+T pour AdamW+T ; linéarisé (s² puis T réglés sur val-cal OBQA) pour les autres. Quantification 4 bits simulée (blocs de 64). Laplace = diagonal post-hoc (repli déclaré).

| Méthode | NLL OBQA | Acc OBQA | ECE OBQA | Brier OBQA | AURC pire cas ↓ | AURC max-softmax ↓ | AUROC OOD ↑ | NLL décalé ↓ | NLL 4 bits ↓ | s² | n |
|---|---|---|---|---|---|---|---|---|---|---|---|
| AdamW+T | 0.901 ± 0.030 | 0.655 ± 0.028 | 0.072 ± 0.014 | 0.476 ± 0.017 | 0.231 ± 0.004 | 0.228 ± 0.006 | 0.704 ± 0.018 | 1.060 ± 0.022 | 0.901 ± 0.030 | 0.0e+00 | 3 |
| IVON-LoRA | 0.899 ± 0.010 | 0.628 ± 0.004 | 0.075 ± 0.012 | 0.484 ± 0.005 | 0.218 ± 0.002 | 0.212 ± 0.003 | 0.653 ± 0.007 | 1.002 ± 0.012 | 0.899 ± 0.010 | 1.0e-03 | 3 |
| Laplace diag. (réf.) | 0.899 ± 0.035 | 0.653 ± 0.030 | 0.064 ± 0.015 | 0.477 ± 0.019 | 0.223 ± 0.008 | 0.226 ± 0.004 | 0.701 ± 0.017 | 1.061 ± 0.026 | 0.899 ± 0.035 | 1.0e-04 | 3 |
| uCBOpt † saturée | 0.875 ± 0.028 | 0.652 ± 0.017 | 0.067 ± 0.017 | 0.468 ± 0.014 | 0.209 ± 0.003 | 0.206 ± 0.004 | 0.685 ± 0.016 | 1.035 ± 0.036 | 0.876 ± 0.028 | 1.0e-06 | 3 |
| uCBOpt-adapt | 0.873 ± 0.024 | 0.660 ± 0.012 | 0.067 ± 0.015 | 0.463 ± 0.014 | 0.215 ± 0.011 | 0.214 ± 0.011 | 0.695 ± 0.024 | 1.076 ± 0.042 | 0.874 ± 0.023 | 1.0e-07 | 3 |
| uCBOpt-diag | 0.873 ± 0.023 | 0.660 ± 0.017 | 0.074 ± 0.021 | 0.464 ± 0.013 | 0.209 ± 0.006 | 0.208 ± 0.005 | 0.694 ± 0.014 | 1.045 ± 0.038 | 0.873 ± 0.023 | 1.0e-07 | 3 |
| uCBOpt-diag, cap haut seul | 0.885 ± 0.029 | 0.649 ± 0.026 | 0.078 ± 0.020 | 0.470 ± 0.020 | 0.218 ± 0.010 | 0.215 ± 0.001 | 0.698 ± 0.029 | 1.094 ± 0.042 | 0.884 ± 0.030 | 1.0e-07 | 3 |
| uCBOpt-diag, cap bas seul | 0.909 ± 0.015 | 0.628 ± 0.011 | 0.065 ± 0.003 | 0.489 ± 0.008 | 0.222 ± 0.004 | 0.217 ± 0.005 | 0.661 ± 0.007 | 1.005 ± 0.008 | 0.908 ± 0.015 | 1.0e-06 | 3 |
| D (uCBOpt-SC) | 0.872 ± 0.023 | 0.657 ± 0.016 | 0.068 ± 0.005 | 0.463 ± 0.014 | 0.214 ± 0.009 | 0.212 ± 0.008 | 0.690 ± 0.027 | 1.071 ± 0.043 | 0.871 ± 0.024 | 1.0e-07 | 3 |
| D, ϑ mélangé | 0.877 ± 0.018 | 0.656 ± 0.017 | 0.073 ± 0.011 | 0.466 ± 0.012 | 0.215 ± 0.009 | 0.212 ± 0.009 | 0.689 ± 0.029 | 1.071 ± 0.043 | 0.876 ± 0.019 | 1.0e-07 | 3 |
| D, ϑ constant/couche | 0.877 ± 0.019 | 0.655 ± 0.019 | 0.074 ± 0.017 | 0.466 ± 0.012 | 0.215 ± 0.009 | 0.212 ± 0.008 | 0.689 ± 0.029 | 1.071 ± 0.043 | 0.876 ± 0.020 | 1.0e-07 | 3 |

† saturée : plus de la moitié des coordonnées hors de [0,1 ; 0,9] (SPEC.md) ; variante écartée des conclusions, chiffres gardés pour mémoire.

MAP + T de chaque méthode (même solution, sans variance) :

| Méthode | NLL OBQA | AURC max-softmax ↓ | AUROC OOD ↑ | NLL décalé ↓ | NLL 4 bits ↓ |
|---|---|---|---|---|---|
| AdamW+T | 0.901 ± 0.030 | 0.228 ± 0.006 | 0.704 ± 0.018 | 1.060 ± 0.022 | 0.901 ± 0.030 |
| IVON-LoRA | 0.900 ± 0.010 | 0.211 ± 0.004 | 0.652 ± 0.006 | 0.998 ± 0.010 | 0.900 ± 0.010 |
| uCBOpt † saturée | 0.879 ± 0.028 | 0.205 ± 0.004 | 0.687 ± 0.016 | 1.030 ± 0.035 | 0.879 ± 0.028 |
| uCBOpt-adapt | 0.875 ± 0.018 | 0.215 ± 0.011 | 0.698 ± 0.026 | 1.073 ± 0.038 | 0.876 ± 0.018 |
| uCBOpt-diag | 0.878 ± 0.021 | 0.209 ± 0.004 | 0.696 ± 0.014 | 1.041 ± 0.036 | 0.877 ± 0.021 |
| uCBOpt-diag, cap haut seul | 0.885 ± 0.034 | 0.217 ± 0.001 | 0.702 ± 0.030 | 1.091 ± 0.040 | 0.885 ± 0.036 |
| uCBOpt-diag, cap bas seul | 0.910 ± 0.015 | 0.217 ± 0.006 | 0.659 ± 0.007 | 1.000 ± 0.008 | 0.910 ± 0.015 |
| D (uCBOpt-SC) | 0.877 ± 0.022 | 0.212 ± 0.007 | 0.696 ± 0.025 | 1.066 ± 0.041 | 0.877 ± 0.023 |
| D, ϑ mélangé | 0.879 ± 0.022 | 0.212 ± 0.007 | 0.695 ± 0.026 | 1.067 ± 0.041 | 0.878 ± 0.023 |
| D, ϑ constant/couche | 0.879 ± 0.022 | 0.213 ± 0.007 | 0.695 ± 0.027 | 1.067 ± 0.041 | 0.878 ± 0.024 |

## Terrain 1 : détail par jeu décalé (val-éval, même prédictif que ci-dessus)

| Méthode | ARC-E NLL | ARC-E acc | ARC-E ECE | ARC-E Brier | ARC-C NLL | ARC-C acc | ARC-C ECE | ARC-C Brier | MMLU NLL | MMLU acc | MMLU ECE | MMLU Brier |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| AdamW+T | 0.745 ± 0.037 | 0.687 ± 0.016 | 0.089 ± 0.014 | 0.402 ± 0.021 | 1.102 ± 0.041 | 0.548 ± 0.027 | 0.120 ± 0.017 | 0.587 ± 0.024 | 1.333 ± 0.028 | 0.382 ± 0.020 | 0.119 ± 0.020 | 0.717 ± 0.016 |
| IVON-LoRA | 0.644 ± 0.015 | 0.737 ± 0.006 | 0.085 ± 0.032 | 0.351 ± 0.010 | 1.026 ± 0.008 | 0.555 ± 0.014 | 0.099 ± 0.032 | 0.561 ± 0.006 | 1.335 ± 0.016 | 0.364 ± 0.027 | 0.162 ± 0.019 | 0.716 ± 0.007 |
| Laplace diag. (réf.) | 0.745 ± 0.036 | 0.687 ± 0.025 | 0.094 ± 0.008 | 0.403 ± 0.020 | 1.097 ± 0.041 | 0.548 ± 0.027 | 0.115 ± 0.017 | 0.587 ± 0.025 | 1.342 ± 0.041 | 0.376 ± 0.014 | 0.126 ± 0.032 | 0.722 ± 0.021 |
| uCBOpt † saturée | 0.697 ± 0.050 | 0.715 ± 0.033 | 0.083 ± 0.019 | 0.378 ± 0.027 | 1.053 ± 0.028 | 0.546 ± 0.017 | 0.109 ± 0.016 | 0.569 ± 0.019 | 1.355 ± 0.032 | 0.349 ± 0.014 | 0.157 ± 0.023 | 0.729 ± 0.017 |
| uCBOpt-adapt | 0.756 ± 0.056 | 0.672 ± 0.019 | 0.083 ± 0.007 | 0.410 ± 0.032 | 1.100 ± 0.045 | 0.546 ± 0.050 | 0.102 ± 0.010 | 0.589 ± 0.028 | 1.373 ± 0.042 | 0.356 ± 0.014 | 0.155 ± 0.027 | 0.741 ± 0.021 |
| uCBOpt-diag | 0.713 ± 0.047 | 0.708 ± 0.016 | 0.076 ± 0.013 | 0.387 ± 0.025 | 1.070 ± 0.038 | 0.541 ± 0.027 | 0.121 ± 0.017 | 0.576 ± 0.025 | 1.353 ± 0.035 | 0.358 ± 0.021 | 0.144 ± 0.033 | 0.729 ± 0.018 |
| uCBOpt-diag, cap haut seul | 0.788 ± 0.052 | 0.677 ± 0.019 | 0.072 ± 0.006 | 0.425 ± 0.031 | 1.111 ± 0.035 | 0.537 ± 0.044 | 0.094 ± 0.021 | 0.593 ± 0.024 | 1.383 ± 0.055 | 0.336 ± 0.017 | 0.167 ± 0.028 | 0.748 ± 0.029 |
| uCBOpt-diag, cap bas seul | 0.648 ± 0.018 | 0.735 ± 0.005 | 0.075 ± 0.009 | 0.353 ± 0.009 | 1.029 ± 0.005 | 0.550 ± 0.013 | 0.115 ± 0.035 | 0.564 ± 0.005 | 1.338 ± 0.003 | 0.373 ± 0.007 | 0.146 ± 0.006 | 0.718 ± 0.003 |
| D (uCBOpt-SC) | 0.746 ± 0.061 | 0.687 ± 0.015 | 0.075 ± 0.009 | 0.405 ± 0.034 | 1.090 ± 0.039 | 0.553 ± 0.047 | 0.119 ± 0.027 | 0.584 ± 0.024 | 1.378 ± 0.051 | 0.353 ± 0.007 | 0.162 ± 0.014 | 0.743 ± 0.025 |
| D, ϑ mélangé | 0.751 ± 0.059 | 0.693 ± 0.015 | 0.082 ± 0.007 | 0.407 ± 0.034 | 1.087 ± 0.035 | 0.553 ± 0.047 | 0.096 ± 0.013 | 0.582 ± 0.022 | 1.374 ± 0.056 | 0.349 ± 0.010 | 0.161 ± 0.018 | 0.741 ± 0.028 |
| D, ϑ constant/couche | 0.751 ± 0.059 | 0.692 ± 0.018 | 0.087 ± 0.016 | 0.407 ± 0.034 | 1.088 ± 0.035 | 0.553 ± 0.047 | 0.093 ± 0.013 | 0.582 ± 0.022 | 1.375 ± 0.056 | 0.342 ± 0.010 | 0.168 ± 0.015 | 0.742 ± 0.028 |

## Coût (graines 0 à 2, médiane)

| Méthode | gradients par exemple (pas × lot) | temps/pas médian (s) | temps d'entraînement (s) | pic MPS entraînement (Go) | pic MPS après évaluation (Go) | pic RSS (Go) | prédictif linéarisé (s/exemple) |
|---|---|---|---|---|---|---|---|
| AdamW+T | 960 | 0.160 | 21 | 5.8 | 11.3 | 1.8 | n/a (MAP) |
| IVON-LoRA | 960 | 0.162 | 21 | 5.8 | 11.3 | 1.8 | 0.045 |
| uCBOpt | 960 | 0.161 | 21 | 5.8 | 11.4 | 1.8 | 0.046 |
| uCBOpt-adapt | 960 | 0.161 | 21 | 5.8 | 12.0 | 1.9 | 0.047 |
| uCBOpt-diag | 960 | 0.194 | 25 | 5.8 | 11.3 | 1.9 | 0.046 |
| uCBOpt-diag, cap haut seul | 960 | 0.180 | 23 | 5.8 | 12.0 | 1.9 | 0.048 |
| uCBOpt-diag, cap bas seul | 960 | 0.180 | 23 | 5.8 | 11.4 | 1.9 | 0.048 |
| D (uCBOpt-SC) | 960 | 0.221 | 28 | 5.8 | 11.3 | 1.9 | 0.049 |
| D, ϑ mélangé | 960 | 0.233 | 30 | 5.8 | 11.3 | 1.9 | 0.047 |
| D, ϑ constant/couche | 960 | 0.239 | 30 | 5.8 | 11.3 | 1.9 | 0.047 |

Laplace diagonal (post-hoc, en plus du coût d'AdamW) : Fisher exact sur les 240 exemples d'entraînement en 8 s (3 gradients par exemple, soit 720 gradients individuels ; par lot de 16 : une passe avant et 3 passes arrière) ; évaluation avec réglage de ν en 67 s.

Prédiction mesurée à part (`scripts/time_pred.py`, 250 exemples, médiane de 3 répétitions) : MAP 0.0070 s/exemple ; linéarisé 0.0341 s/exemple. IVON est évalué avec le même prédictif linéarisé (pas d'échantillons de poids).

Mémoire : entraînement = maximum relevé tous les 10 pas ; après évaluation = mémoire réservée par le pilote MPS en fin de run (pour AdamW+T, inclut Laplace). Limite : 16 Go.

## Coût du terrain 2 (graines 0 à 2, médiane)

| Run | gradients par exemple | temps/pas (s) | temps total du run (s) | pic MPS entraînement (Go) |
|---|---|---|---|---|
| adamw sur obqa | 960 | 0.165 | 47 | 5.8 |
| adamw sur boolq | 960 | 0.460 | 89 | 6.0 |
| adamw sur winogrande_s | 960 | 0.135 | 36 | 3.5 |
| d sur obqa | 960 | 0.237 | 73 | 5.3 |
| d sur boolq | 960 | 0.538 | 224 | 6.0 |
| d sur winogrande_s | 960 | 0.193 | 43 | 3.6 |
| D sur BoolQ, sans pénalité | 960 | 0.515 | 79 | 6.0 |
| D sur BoolQ, pénalité ϑ λ=1 | 960 | 0.519 | 79 | 6.0 |
| D sur BoolQ, pénalité Fisher λ=1 | 960 | 0.519 | 79 | 6.0 |

Une fusion ne demande aucun gradient en plus des LoRA par tâche (sauf la Fisher post-hoc). Séquentiel : la pénalité ω demande ϑ ou c (gratuits après D) ou une Fisher post-hoc.

## Diagnostic ϑ/c (fin d'entraînement, graines 0 à 2)

| Méthode | médiane | 5 % | 95 % | fraction hors [0,1 ; 0,9] | fraction sur le cap | écrêtage g'/γ | plafond tenseur | norme globale |
|---|---|---|---|---|---|---|---|---|
| uCBOpt | 0.077 | 0.072 | 0.077 | 1.000 | nan | nan | nan | nan |
| uCBOpt-adapt | 0.900 | 0.900 | 0.900 | 0.000 | nan | nan | nan | nan |
| uCBOpt-diag | 0.900 | 0.900 | 0.900 | 0.000 | 0.97 | nan | nan | nan |
| uCBOpt-diag, cap haut seul | 0.900 | 0.900 | 0.900 | 0.000 | 1.00 | nan | nan | nan |
| uCBOpt-diag, cap bas seul | 0.100 | 0.100 | 0.100 | 0.000 | 1.00 | nan | nan | nan |
| D (uCBOpt-SC) | 0.854 | 0.718 | 0.856 | 0.000 | nan | 0 | 0 | 0 |
| D, ϑ mélangé | 0.853 | 0.745 | 0.856 | 0.000 | nan | 0 | 0 | 0 |
| D, ϑ constant/couche | 0.853 | 0.773 | 0.856 | 0.000 | nan | 0 | 0 | 0 |

Pendant l'entraînement (ϑ/c médiane, moyenne des 3 graines, aux pas mesurés) :

| Méthode | pas 0 | pas 24 | pas 48 | pas 72 | pas 96 | pas 119 |
|---|---|---|---|---|---|---|
| uCBOpt | 0.050 | 0.056 | 0.062 | 0.068 | 0.073 | 0.077 |
| uCBOpt-adapt | 0.900 | 0.900 | 0.900 | 0.900 | 0.900 | 0.900 |
| uCBOpt-diag | 0.900 | 0.900 | 0.900 | 0.900 | 0.900 | 0.900 |
| uCBOpt-diag, cap haut seul | 0.900 | 0.900 | 0.900 | 0.900 | 0.900 | 0.900 |
| uCBOpt-diag, cap bas seul | 0.100 | 0.100 | 0.100 | 0.100 | 0.100 | 0.100 |
| D (uCBOpt-SC) | 0.624 | 0.683 | 0.736 | 0.782 | 0.822 | 0.854 |
| D, ϑ mélangé | 0.624 | 0.683 | 0.736 | 0.782 | 0.821 | 0.853 |
| D, ϑ constant/couche | 0.624 | 0.683 | 0.736 | 0.782 | 0.821 | 0.853 |

Une méthode est déclarée saturée si la fraction hors [0,1 ; 0,9] (moyenne sur les 50 % derniers points de mesure) dépasse 0,5. « Sur le cap » : fraction de coordonnées posées sur une borne du cap d'uCBOpt-diag.

D, ϑ/c médiane par type de tenseur pendant l'entraînement (min et max sur les 24 couches, moyenne des graines) :

| Tenseur | pas 0 | pas 24 | pas 48 | pas 72 | pas 96 | pas 119 |
|---|---|---|---|---|---|---|
| q_proj A | 0.624 à 0.624 | 0.683 à 0.683 | 0.731 à 0.737 | 0.769 à 0.783 | 0.797 à 0.823 | 0.826 à 0.856 |
| q_proj B | 0.624 à 0.624 | 0.677 à 0.683 | 0.723 à 0.737 | 0.756 à 0.783 | 0.783 à 0.823 | 0.810 à 0.856 |
| v_proj A | 0.624 à 0.624 | 0.682 à 0.683 | 0.726 à 0.737 | 0.755 à 0.783 | 0.776 à 0.823 | 0.801 à 0.856 |
| v_proj B | 0.619 à 0.624 | 0.473 à 0.683 | 0.434 à 0.736 | 0.409 à 0.782 | 0.392 à 0.822 | 0.413 à 0.854 |

Figure : `figures/theta_sur_c_pendant_entrainement.png`. Détail (méthode, graine, pas, tenseur, 5 %, médiane, 95 %) : `results/theta_par_couche.csv`.

## Sensibilité de D à κ et au taux d'apprentissage (val-éval OBQA, MAP + T réglée sur val-cal, 3 graines, h0 retenu)

| κ \ lr | 0.003 | 0.01 | 0.03 | 0.06 | ϑ/c médiane (lr = 0,01) |
|---|---|---|---|---|---|
| 0.1 | 0.915 ± 0.013 | 0.877 ± 0.028 | 0.881 ± 0.031 | 0.927 ± 0.044 | 0.611 |
| 0.3 | 0.906 ± 0.019 | 0.870 ± 0.026 | 0.885 ± 0.029 | 1.107 ± 0.241 | 0.750 |
| 1 | 0.892 ± 0.022 | 0.877 ± 0.022 | 0.900 ± 0.039 | 1.079 ± 0.069 | 0.854 |
| 3 | 0.877 ± 0.027 | 0.883 ± 0.034 | 0.992 ± 0.044 | 1.391 ± 0.005 | 0.913 |

Le lr du tableau est la valeur passée à l'optimiseur ; le pas ρ appliqué à D est lr·(h0+δ) avant le facteur du schedule (PREREGISTRATION.md A1).

Figure : `figures/theta_sur_c_par_couche.png` (ϑ/c par couche, D, moyenne des 3 graines).

## Terrain 2 : fusion de LoRA (OBQA, BoolQ, WG-S ; val-éval, graines 0 à 2)

| Fusion | NLL moyen ↓ | Acc moyenne ↑ | NLL OBQA | NLL BoolQ | NLL WG-S | n |
|---|---|---|---|---|---|---|
| adamw:individuel | 0.749 ± 0.013 | 0.603 ± 0.008 | 0.901 ± 0.030 | 0.658 ± 0.020 | 0.689 ± 0.002 | 3 |
| adamw:uniform | 0.773 ± 0.003 | 0.586 ± 0.011 | 0.911 ± 0.002 | 0.717 ± 0.008 | 0.689 ± 0.001 | 3 |
| adamw:fisher | 0.770 ± 0.006 | 0.588 ± 0.008 | 0.907 ± 0.012 | 0.716 ± 0.007 | 0.688 ± 0.002 | 3 |
| adamw:ties | 0.761 ± 0.007 | 0.589 ± 0.008 | 0.892 ± 0.021 | 0.702 ± 0.007 | 0.688 ± 0.002 | 3 |
| d:individuel | 0.747 ± 0.009 | 0.602 ± 0.005 | 0.877 ± 0.022 | 0.674 ± 0.020 | 0.691 ± 0.001 | 3 |
| d:uniform | 0.769 ± 0.002 | 0.583 ± 0.004 | 0.899 ± 0.006 | 0.718 ± 0.003 | 0.689 ± 0.001 | 3 |
| d:c | 0.765 ± 0.006 | 0.589 ± 0.013 | 0.887 ± 0.009 | 0.720 ± 0.011 | 0.689 ± 0.001 | 3 |
| d:vartheta | 0.766 ± 0.004 | 0.586 ± 0.007 | 0.893 ± 0.010 | 0.717 ± 0.013 | 0.689 ± 0.001 | 3 |
| d:sqrt | 0.769 ± 0.003 | 0.584 ± 0.003 | 0.897 ± 0.009 | 0.720 ± 0.003 | 0.689 ± 0.001 | 3 |
| d:shuffle | 0.770 ± 0.003 | 0.585 ± 0.005 | 0.898 ± 0.008 | 0.722 ± 0.004 | 0.689 ± 0.001 | 3 |
| d:ties | 0.757 ± 0.004 | 0.599 ± 0.013 | 0.871 ± 0.009 | 0.713 ± 0.005 | 0.689 ± 0.001 | 3 |
| base | 0.792 ± 0.000 | 0.592 ± 0.000 | 0.947 ± 0.000 | 0.740 ± 0.000 | 0.689 ± 0.000 | 3 |

## Terrain 2 : apprentissage séquentiel OBQA → BoolQ (D comme optimiseur, val-éval)

λ choisi sur la NLL de val-cal moyenne (OBQA, BoolQ). Oubli = NLL OBQA après B moins NLL OBQA après A (D seul, même graine).

| ω | λ | NLL moyen (A,B) ↓ | Acc moyenne ↑ | Oubli NLL de A ↓ | Oubli acc de A ↓ | Acc A après B | Acc B | AURC de A après B ↓ |
|---|---|---|---|---|---|---|---|---|
| none | 0 | 0.777 ± 0.001 | 0.628 ± 0.009 | 0.020 ± 0.026 | 0.017 ± 0.026 | 0.647 ± 0.008 | 0.609 ± 0.025 | 0.185 ± 0.002 |
| uniform | 1 | 0.777 ± 0.008 | 0.626 ± 0.004 | -0.002 ± 0.010 | 0.012 ± 0.011 | 0.652 ± 0.008 | 0.600 ± 0.007 | 0.173 ± 0.010 |
| vartheta | 1 | 0.778 ± 0.010 | 0.630 ± 0.006 | -0.003 ± 0.007 | 0.007 ± 0.017 | 0.657 ± 0.006 | 0.602 ± 0.017 | 0.172 ± 0.009 |
| sqrt | 1 | 0.779 ± 0.010 | 0.630 ± 0.007 | -0.001 ± 0.006 | 0.007 ± 0.010 | 0.657 ± 0.010 | 0.602 ± 0.017 | 0.172 ± 0.010 |
| c | 100 | 0.812 ± 0.015 | 0.620 ± 0.014 | -0.002 ± 0.005 | -0.003 ± 0.002 | 0.667 ± 0.016 | 0.573 ± 0.013 | 0.170 ± 0.012 |
| fisher | 0.1 | 0.774 ± 0.007 | 0.635 ± 0.009 | -0.007 ± 0.007 | -0.001 ± 0.009 | 0.665 ± 0.008 | 0.604 ± 0.010 | 0.168 ± 0.010 |
| shuffle | 1 | 0.778 ± 0.008 | 0.631 ± 0.006 | -0.003 ± 0.010 | 0.004 ± 0.014 | 0.660 ± 0.007 | 0.602 ± 0.017 | 0.172 ± 0.009 |
