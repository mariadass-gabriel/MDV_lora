# Balayage exploratoire de κ pour uCBOpt-SC (D)

Exploratoire (PREREGISTRATION.md A4, écrit avant les runs) : validation seulement, graines 0 à 2, MAP + T (T réglée sur val-cal OBQA), val-éval. Hors règle de gain et hors critères de la version 1. h0 = 3e-4, schedule cosinus, tailles de la version 1. u = γ/√(κc), γ = √q + eps, q moyenne mobile de g² partie de h0 (la quantité qui fixe ϑ ; u = 1 ↔ ϑ/c = 0,38).

## κ × variante, au lr retenu sur val-cal (moyenne ± écart type)

| κ | lr | Variante | NLL OBQA ↓ | NLL décalée ↓ | AURC max-softmax ↓ | AUROC OOD ↑ | ECE OBQA ↓ | ϑ/c médiane | part u > 1 | hors [0,1 ; 0,9] | n |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.03 | 0.03 | ϑ appris | 0.883 ± 0.030 | 1.087 ± 0.041 | 0.215 ± 0.004 | 0.703 ± 0.028 | 0.089 ± 0.008 | 0.414 | 0.188 | 0.03 | 3 |
| 0.03 | 0.03 | ϑ mélangé | 0.876 ± 0.021 | 1.086 ± 0.043 | 0.214 ± 0.006 | 0.698 ± 0.027 | 0.074 ± 0.013 | 0.413 | 0.190 | 0.03 | 3 |
| 0.03 | 0.03 | ϑ constant/tenseur | 0.876 ± 0.021 | 1.085 ± 0.043 | 0.214 ± 0.007 | 0.697 ± 0.027 | 0.077 ± 0.016 | 0.412 | 0.190 | 0.03 | 3 |
| 0.01 | 0.03 | ϑ appris | 0.880 ± 0.025 | 1.089 ± 0.045 | 0.214 ± 0.005 | 0.701 ± 0.028 | 0.085 ± 0.018 | 0.235 | 1.000 | 0.07 | 3 |
| 0.01 | 0.03 | ϑ mélangé | 0.876 ± 0.021 | 1.079 ± 0.043 | 0.213 ± 0.008 | 0.696 ± 0.026 | 0.082 ± 0.004 | 0.234 | 1.000 | 0.07 | 3 |
| 0.01 | 0.03 | ϑ constant/tenseur | 0.876 ± 0.021 | 1.078 ± 0.043 | 0.213 ± 0.008 | 0.696 ± 0.027 | 0.086 ± 0.006 | 0.233 | 1.000 | 0.04 | 3 |
| 0.003 | 0.03 | ϑ appris † saturée | 0.880 ± 0.025 | 1.087 ± 0.045 | 0.214 ± 0.005 | 0.701 ± 0.028 | 0.083 ± 0.020 | 0.098 | 1.000 | 1.00 | 3 |
| 0.003 | 0.03 | ϑ mélangé † saturée | 0.876 ± 0.021 | 1.076 ± 0.042 | 0.213 ± 0.008 | 0.696 ± 0.026 | 0.090 ± 0.006 | 0.098 | 1.000 | 1.00 | 3 |
| 0.003 | 0.03 | ϑ constant/tenseur † saturée | 0.877 ± 0.021 | 1.075 ± 0.042 | 0.213 ± 0.008 | 0.695 ± 0.026 | 0.090 ± 0.009 | 0.097 | 1.000 | 1.00 | 3 |
| 1 | 0.01 | ϑ appris (v1, repère) | 0.877 ± 0.022 | 1.066 ± 0.041 | 0.212 ± 0.007 | 0.696 ± 0.025 | 0.070 ± 0.012 | 0.854 | 0.001 | 0.00 | 3 |
| 1 | 0.01 | ϑ mélangé (v1, repère) | 0.879 ± 0.022 | 1.067 ± 0.041 | 0.212 ± 0.007 | 0.695 ± 0.026 | 0.065 ± 0.011 | 0.853 | n.m. | 0.00 | 3 |
| 1 | 0.01 | ϑ constant/tenseur (v1, repère) | 0.879 ± 0.022 | 1.067 ± 0.041 | 0.213 ± 0.007 | 0.695 ± 0.027 | 0.067 ± 0.011 | 0.853 | n.m. | 0.00 | 3 |

Ablations : permutation ou médiane à l'intérieur de chaque tenseur, avec le plafond de l'amendement A3 point 2.

† saturée : plus de la moitié des coordonnées hors de [0,1 ; 0,9] en moyenne sur la seconde moitié des points mesurés (SPEC.md). ϑ/c médiane et part u > 1 : fin d'entraînement ; pour les ablations, ϑ/c est celui après mélange ou médiane et u se calcule avant.

## Verdict (critère A4, point 8)

**ϑ inerte sur toute la plage testée** : à aucun κ, ϑ appris ne bat ϑ mélangé d'au moins 1 écart type sur NLL OBQA, AURC max-softmax ou AUROC OOD.

Saturation : κ = 0.003 est saturé au sens de SPEC.md (variante normalement écartée) ; le verdict est le même sans lui.

Écart de ϑ appris à la référence, en écarts types (positif = ϑ appris meilleur ; seuil 1 ; ϑ constant rapporté, pas compté) :

| κ | Référence | NLL OBQA | AURC max-softmax | AUROC OOD |
|---|---|---|---|---|
| 0.03 | ϑ mélangé | -0.26 (-0.0078) | -0.15 (-0.0009) | +0.16 (+0.0046) |
| 0.03 | ϑ constant | -0.25 (-0.0076) | -0.15 (-0.0010) | +0.19 (+0.0054) |
| 0.01 | ϑ mélangé | -0.15 (-0.0039) | -0.17 (-0.0014) | +0.18 (+0.0049) |
| 0.01 | ϑ constant | -0.13 (-0.0033) | -0.11 (-0.0009) | +0.19 (+0.0052) |
| 0.003 | ϑ mélangé | -0.15 (-0.0036) | -0.19 (-0.0015) | +0.19 (+0.0052) |
| 0.003 | ϑ constant | -0.12 (-0.0029) | -0.20 (-0.0016) | +0.19 (+0.0053) |

Hors critère : la NLL décalée de ϑ appris est plus haute (moins bonne) que celle de ϑ mélangé dans 9 paires κ × graine sur 9 (écarts de +0.0002 à +0.0172). Les κ partagent les mêmes graines : ces paires ne sont pas indépendantes.

## Interprétation

1. u dépasse 1 aux pas mesurés jusqu'au pas 96 aux trois κ (en fin : 19 % ; 100 % ; 100 % des coordonnées), mais la médiane de ϑ/c reste à la valeur que fixent les constantes (0,42 ; 0,24 ; 0,10) ; seule la dispersion relative augmente (p95/p5 : 1,9 ; 2,6 ; 3,2, contre 1,2 à κ = 1).
2. Permuter ϑ à l'intérieur d'un tenseur, ou le remplacer par sa médiane, déplace les trois critères d'au plus 0,26 écart type : rien de mesurable avec 3 graines. Les différences entre tenseurs, conservées par ces ablations, ne sont pas testées.

## Part de ϑ fixée par les constantes (ϑ appris, fin d'entraînement, moyenne des graines)

| κ | ϑ/c d'une coordonnée à gradient nul | part des coordonnées à 1 % près | ϑ/c, 5 % | ϑ/c, 95 % | p95/p5 dans un tenseur (médiane) | médianes par tenseur (min à max) |
|---|---|---|---|---|---|---|
| 0.03 | 0.4176 | 0.509 | 0.2149 | 0.4176 | 1.23 | 0.0408 à 0.4176 |
| 0.01 | 0.2381 | 0.465 | 0.0931 | 0.2381 | 1.36 | 0.0139 à 0.2381 |
| 0.003 | 0.0998 | 0.439 | 0.0315 | 0.0998 | 1.48 | 0.0042 à 0.0998 |
| 1 (v1) | 0.8556 | 0.725 | 0.7183 | 0.8556 | 1.04 | 0.3963 à 0.8556 |

## Limites

- MAP + T seulement (protocole demandé) : ϑ n'agit ici que par le pas d'entraînement. Son rôle dans la variance prédictive (précision c − ϑ) n'est pas testé à ces κ.
- Les ablations gardent les différences de ϑ entre tenseurs (colonne « médianes par tenseur ») : seule l'affectation de ϑ à l'intérieur d'un tenseur est testée.
- q part de h0 sans débiaisage (A3 point 4) puis décroît. À κ ≤ 0,01, une coordonnée à gradient nul finit déjà avec u > 1 : le régime vient surtout des constantes. À κ = 0,03, les coordonnées qui finissent avec u > 1 le doivent à leur gradient.
- Le lr retenu est au bord haut de la grille aux trois κ ; sur val-cal il ne devance le lr 0,01 que de quelques millièmes. La grille n'a pas été étendue (A4 point 5).
- 3 graines, tailles de la version 1, un seul jeu en domaine.
- L'essai de 20 pas a réutilisé la graine pilote 900, contre la règle des graines pilote ; aucun de ses chiffres n'est utilisé ici.

## Choix du lr (NLL OBQA val-cal après T, moyenne des 3 graines)

| κ \ lr | 0.003 | 0.01 | 0.03 | retenu |
|---|---|---|---|---|
| 0.03 | 1.0178 | 0.9815 | 0.9795 | 0.03 (au bord de la grille) |
| 0.01 | 1.0190 | 0.9829 | 0.9798 | 0.03 (au bord de la grille) |
| 0.003 | 1.0195 | 0.9834 | 0.9798 | 0.03 (au bord de la grille) |

## Part de coordonnées avec u > 1 et ϑ/c médiane pendant l'entraînement (ϑ appris, lr retenu, moyenne des graines)

| κ | Mesure | pas 0 | pas 24 | pas 48 | pas 72 | pas 96 | pas 119 |
|---|---|---|---|---|---|---|---|
| 0.03 | part u > 1 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.188 |
| 0.03 | ϑ/c médiane | 0.106 | 0.148 | 0.202 | 0.266 | 0.339 | 0.414 |
| 0.01 | part u > 1 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| 0.01 | ϑ/c médiane | 0.041 | 0.060 | 0.088 | 0.126 | 0.176 | 0.235 |
| 0.003 | part u > 1 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| 0.003 | ϑ/c médiane | 0.013 | 0.020 | 0.030 | 0.045 | 0.067 | 0.098 |

## Instabilités (tous les runs, définitions A4 point 9)

| κ | lr | Variante | NLL OBQA val-éval | ϑ/c médiane | part u > 1 | runs signalés |
|---|---|---|---|---|---|---|
| 0.03 | 0.003 | ϑ appris | 0.916 ± 0.015 | 0.417 | 0.161 | aucun |
| 0.03 | 0.01 | ϑ appris | 0.878 ± 0.028 | 0.415 | 0.202 | aucun |
| 0.03 | 0.03 | ϑ appris | 0.883 ± 0.030 | 0.414 | 0.188 | aucun |
| 0.03 | 0.03 | ϑ mélangé | 0.876 ± 0.021 | 0.413 | 0.190 | aucun |
| 0.03 | 0.03 | ϑ constant/tenseur | 0.876 ± 0.021 | 0.412 | 0.190 | aucun |
| 0.01 | 0.003 | ϑ appris | 0.918 ± 0.015 | 0.238 | 1.000 | aucun |
| 0.01 | 0.01 | ϑ appris | 0.878 ± 0.029 | 0.236 | 1.000 | aucun |
| 0.01 | 0.03 | ϑ appris | 0.880 ± 0.025 | 0.235 | 1.000 | aucun |
| 0.01 | 0.03 | ϑ mélangé | 0.876 ± 0.021 | 0.234 | 1.000 | aucun |
| 0.01 | 0.03 | ϑ constant/tenseur | 0.876 ± 0.021 | 0.233 | 1.000 | aucun |
| 0.003 | 0.003 | ϑ appris | 0.919 ± 0.015 | 0.100 | 1.000 | graine 0 : effondrement de ϑ (médiane ϑ/c 0.100 en fin) / graine 1 : effondrement de ϑ (médiane ϑ/c 0.100 en fin) / graine 2 : effondrement de ϑ (médiane ϑ/c 0.100 en fin) |
| 0.003 | 0.01 | ϑ appris | 0.879 ± 0.029 | 0.099 | 1.000 | graine 0 : effondrement de ϑ (médiane ϑ/c 0.099 en fin) / graine 1 : effondrement de ϑ (médiane ϑ/c 0.098 en fin) / graine 2 : effondrement de ϑ (médiane ϑ/c 0.099 en fin) |
| 0.003 | 0.03 | ϑ appris | 0.880 ± 0.025 | 0.098 | 1.000 | graine 0 : effondrement de ϑ (médiane ϑ/c 0.098 en fin) / graine 1 : effondrement de ϑ (médiane ϑ/c 0.098 en fin) / graine 2 : effondrement de ϑ (médiane ϑ/c 0.097 en fin) |
| 0.003 | 0.03 | ϑ mélangé | 0.876 ± 0.021 | 0.098 | 1.000 | graine 0 : effondrement de ϑ (médiane ϑ/c 0.098 en fin) / graine 1 : effondrement de ϑ (médiane ϑ/c 0.098 en fin) / graine 2 : effondrement de ϑ (médiane ϑ/c 0.097 en fin) |
| 0.003 | 0.03 | ϑ constant/tenseur | 0.877 ± 0.021 | 0.097 | 1.000 | graine 0 : effondrement de ϑ (médiane ϑ/c 0.097 en fin) / graine 1 : effondrement de ϑ (médiane ϑ/c 0.098 en fin) / graine 2 : effondrement de ϑ (médiane ϑ/c 0.096 en fin) |

NaN : 0. Runs sautés pour durée : aucun.

## Refaire

`python scripts/kappa_sweep.py` (runs absents seulement), puis `python scripts/kappa_report.py`, avec l'environnement de `README.md`. Le rapport lit aussi les poids de `results/ckpt/` (non versionnés) : sur un dépôt cloné, il faut d'abord déplacer les JSON de `results/kappa/` et de la version 1 et relancer les runs.

<!-- A5 : section écrite par scripts/kappa_pred_report.py -->

# ϑ dans la variance prédictive (A5, ajouté le 2026-12-04)

Exploratoire, sans réentraînement : poids des 45 runs ci-dessus, prédictif linéarisé N(f(θ), s² J Σ Jᵀ) avec Σ = 1/(c − ϑ), s² puis T réglés sur val-cal OBQA pour chaque point et chaque variante, val-éval. Cette section complète la première limite ci-dessus (rôle de ϑ dans la variance non testé). Les variantes d'une même ligne κ partagent les mêmes poids.

## κ × variante de ϑ dans Σ (runs ϑ appris, lr 0,03, moyenne ± écart type)

| κ | Variante | NLL OBQA ↓ | NLL décalée ↓ | AURC max-softmax ↓ | AUROC OOD ↑ | ECE OBQA ↓ | AURC pire cas ↓ (info) | ϑ/c médiane | part u > 1 | s² retenus | n |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.03 | ϑ appris | 0.879 ± 0.031 | 1.094 ± 0.047 | 0.214 ± 0.004 | 0.696 ± 0.026 | 0.079 ± 0.034 | 0.217 ± 0.012 | 0.414 | 0.188 | 1e-06, 1e-06, 1e-06 | 3 |
| 0.03 | ϑ mélangé dans chaque tenseur | 0.879 ± 0.031 | 1.094 ± 0.047 | 0.214 ± 0.004 | 0.696 ± 0.026 | 0.080 ± 0.031 | 0.217 ± 0.012 | 0.413 | 0.188 | 1e-06, 1e-06, 1e-06 | 3 |
| 0.03 | ϑ mélangé entre tenseurs | 0.877 ± 0.028 | 1.094 ± 0.045 | 0.213 ± 0.004 | 0.695 ± 0.026 | 0.075 ± 0.031 | 0.217 ± 0.012 | 0.411 | 0.188 | 1e-06, 1e-06, 1e-06 | 3 |
| 0.03 | MAP + T (sans variance) | 0.883 ± 0.030 | 1.087 ± 0.041 | 0.215 ± 0.004 | 0.703 ± 0.028 | 0.089 ± 0.008 | 0.218 ± 0.004 | | | 0 | 3 |
| 0.01 | ϑ appris | 0.876 ± 0.027 | 1.092 ± 0.046 | 0.213 ± 0.005 | 0.695 ± 0.027 | 0.075 ± 0.026 | 0.215 ± 0.011 | 0.235 | 1.000 | 1e-06, 1e-06, 1e-06 | 3 |
| 0.01 | ϑ mélangé dans chaque tenseur | 0.876 ± 0.027 | 1.092 ± 0.046 | 0.213 ± 0.006 | 0.695 ± 0.027 | 0.073 ± 0.022 | 0.216 ± 0.012 | 0.234 | 1.000 | 1e-06, 1e-06, 1e-06 | 3 |
| 0.01 | ϑ mélangé entre tenseurs | 0.876 ± 0.027 | 1.092 ± 0.046 | 0.213 ± 0.005 | 0.695 ± 0.027 | 0.078 ± 0.028 | 0.216 ± 0.012 | 0.233 | 1.000 | 1e-06, 1e-06, 1e-06 | 3 |
| 0.01 | MAP + T (sans variance) | 0.880 ± 0.025 | 1.089 ± 0.045 | 0.214 ± 0.005 | 0.701 ± 0.028 | 0.085 ± 0.018 | 0.217 ± 0.005 | | | 0 | 3 |
| 0.003 † hors critère | ϑ appris | 0.876 ± 0.027 | 1.091 ± 0.046 | 0.212 ± 0.006 | 0.695 ± 0.027 | 0.080 ± 0.027 | 0.215 ± 0.011 | 0.098 | 1.000 | 1e-06, 1e-06, 1e-06 | 3 |
| 0.003 † hors critère | ϑ mélangé dans chaque tenseur | 0.876 ± 0.027 | 1.091 ± 0.046 | 0.213 ± 0.006 | 0.695 ± 0.027 | 0.081 ± 0.027 | 0.215 ± 0.011 | 0.098 | 1.000 | 1e-06, 1e-06, 1e-06 | 3 |
| 0.003 † hors critère | ϑ mélangé entre tenseurs | 0.876 ± 0.027 | 1.091 ± 0.046 | 0.212 ± 0.006 | 0.695 ± 0.027 | 0.081 ± 0.028 | 0.215 ± 0.012 | 0.097 | 1.000 | 1e-06, 1e-06, 1e-06 | 3 |
| 0.003 † hors critère | MAP + T (sans variance) | 0.880 ± 0.025 | 1.087 ± 0.045 | 0.214 ± 0.005 | 0.701 ± 0.028 | 0.083 ± 0.020 | 0.217 ± 0.005 | | | 0 | 3 |

† κ = 0,003 : saturé, rapporté mais non compté. ϑ/c : médiane de la variante utilisée dans Σ ; part u > 1 : propriété des poids.

## Verdict (critère A5, point 7)

**ϑ non informatif dans la variance sur la plage testée** : à κ = 0,03 et 0,01, ϑ appris ne bat aucun des deux mélanges d'au moins 1 écart type sur NLL OBQA, AURC max-softmax ou AUROC OOD.

**Ce verdict ne vaut pas preuve d'absence d'effet : le critère avait très peu de capacité à détecter un effet de ϑ.** Retirer toute la variance (MAP + T au lieu de ϑ appris, mêmes poids), perturbation bien plus forte qu'une permutation de ϑ, ne déplace lui-même aucun des trois critères de 1 écart type :

| κ | NLL OBQA | AURC max-softmax | AUROC OOD |
|---|---|---|---|
| 0.03 | -0.0049 (0.16 é.t.) | -0.0007 (0.16 é.t.) | -0.0066 (0.23 é.t.) |
| 0.01 | -0.0037 (0.14 é.t.) | -0.0011 (0.22 é.t.) | -0.0058 (0.21 é.t.) |
| 0.003 † | -0.0040 (0.15 é.t.) | -0.0018 (0.31 é.t.) | -0.0053 (0.19 é.t.) |

(ϑ appris moins MAP + T ; entre parenthèses la valeur absolue en écarts types.) De plus, ϑ ne peut changer la variance d'une coordonnée que d'un facteur 1,72 au plus à κ = 0,03 et 1,31 à κ = 0,01 (A5 point 8).

Écart de ϑ appris à chaque mélange (positif = ϑ appris meilleur) : en écarts types du critère, puis différence moyenne, puis graines où ϑ appris est meilleur / moins bon (information, non compté).

| κ | Mélange | NLL OBQA | AURC max-softmax | AUROC OOD |
|---|---|---|---|---|
| 0.03 | mélangé dans chaque tenseur | +0.008 é.t. ; +0.00024 ; 2 / 1 | -0.021 é.t. ; -0.00008 ; 0 / 3 | +0.009 é.t. ; +0.00025 ; 3 / 0 |
| 0.03 | mélangé entre tenseurs | -0.040 é.t. ; -0.00122 ; 1 / 2 | -0.136 é.t. ; -0.00061 ; 1 / 2 | +0.049 é.t. ; +0.00130 ; 3 / 0 |
| 0.01 | mélangé dans chaque tenseur | +0.004 é.t. ; +0.00011 ; 3 / 0 | -0.033 é.t. ; -0.00019 ; 2 / 1 | +0.006 é.t. ; +0.00015 ; 2 / 0 |
| 0.01 | mélangé entre tenseurs | +0.014 é.t. ; +0.00038 ; 2 / 1 | -0.018 é.t. ; -0.00010 ; 1 / 2 | +0.014 é.t. ; +0.00036 ; 3 / 0 |
| 0.003 † | mélangé dans chaque tenseur | +0.001 é.t. ; +0.00004 ; 3 / 0 | +0.006 é.t. ; +0.00004 ; 3 / 0 | +0.001 é.t. ; +0.00003 ; 2 / 1 |
| 0.003 † | mélangé entre tenseurs | +0.005 é.t. ; +0.00014 ; 2 / 1 | -0.018 é.t. ; -0.00011 ; 1 / 2 | +0.009 é.t. ; +0.00024 ; 3 / 0 |

## Différences appariées graine par graine, points principaux (ϑ appris moins mélange ; information)

| κ | Mélange | graine | NLL OBQA ↓ | NLL décalée ↓ | AURC max-softmax ↓ | AUROC OOD ↑ | ECE OBQA ↓ | AURC pire cas ↓ (info) |
|---|---|---|---|---|---|---|---|---|
| 0.03 | mélangé dans chaque tenseur | 0 | +0.00001 | +0.00051 | +0.00006 | +0.00035 | -0.00702 | -0.00021 |
| 0.03 | mélangé dans chaque tenseur | 1 | -0.00043 | +0.00018 | +0.00008 | +0.00024 | -0.00126 | -0.00019 |
| 0.03 | mélangé dans chaque tenseur | 2 | -0.00031 | +0.00007 | +0.00011 | +0.00016 | +0.00537 | -0.00014 |
| 0.03 | mélangé entre tenseurs | 0 | +0.00005 | +0.00170 | -0.00004 | +0.00067 | -0.00411 | -0.00089 |
| 0.03 | mélangé entre tenseurs | 1 | -0.00147 | +0.00055 | +0.00045 | +0.00131 | +0.00123 | +0.00021 |
| 0.03 | mélangé entre tenseurs | 2 | +0.00509 | -0.00377 | +0.00143 | +0.00192 | +0.01474 | +0.00022 |
| 0.01 | mélangé dans chaque tenseur | 0 | -0.00000 | +0.00023 | -0.00026 | +0.00013 | -0.00366 | -0.00098 |
| 0.01 | mélangé dans chaque tenseur | 1 | -0.00019 | +0.00009 | -0.00000 | +0.00032 | -0.00037 | +0.00014 |
| 0.01 | mélangé dans chaque tenseur | 2 | -0.00012 | +0.00010 | +0.00083 | +0.00000 | +0.01028 | +0.00001 |
| 0.01 | mélangé entre tenseurs | 0 | +0.00001 | +0.00082 | -0.00040 | +0.00032 | -0.00278 | -0.00107 |
| 0.01 | mélangé entre tenseurs | 1 | -0.00070 | +0.00030 | +0.00028 | +0.00056 | -0.01095 | +0.00004 |
| 0.01 | mélangé entre tenseurs | 2 | -0.00047 | +0.00036 | +0.00042 | +0.00021 | +0.00385 | -0.00021 |
| 0.003 † | mélangé dans chaque tenseur | 0 | -0.00000 | +0.00008 | -0.00006 | +0.00008 | -0.00004 | -0.00008 |
| 0.003 † | mélangé dans chaque tenseur | 1 | -0.00007 | +0.00003 | -0.00004 | -0.00005 | -0.00013 | +0.00003 |
| 0.003 † | mélangé dans chaque tenseur | 2 | -0.00004 | +0.00003 | -0.00001 | +0.00005 | -0.00324 | -0.00008 |
| 0.003 † | mélangé entre tenseurs | 0 | +0.00000 | +0.00031 | -0.00007 | +0.00043 | +0.00090 | -0.00033 |
| 0.003 † | mélangé entre tenseurs | 1 | -0.00026 | +0.00012 | +0.00011 | +0.00011 | -0.00051 | +0.00004 |
| 0.003 † | mélangé entre tenseurs | 2 | -0.00018 | +0.00013 | +0.00029 | +0.00019 | -0.00336 | -0.00022 |

## Interprétation

1. Aux κ comptés, le plus grand écart entre ϑ appris et un mélange est de 0.136 écart type (seuil : 1) ; graine par graine, la différence ne dépasse pas 0.0051 en valeur absolue sur les trois critères.
2. Sens des différences appariées aux κ comptés, deux mélanges réunis (information) : NLL OBQA : meilleur dans 8, moins bon dans 4, égal dans 0 (sur 12) ; AURC max-softmax : meilleur dans 4, moins bon dans 8, égal dans 0 (sur 12) ; AUROC OOD : meilleur dans 11, moins bon dans 0, égal dans 1 (sur 12). Ces comptes ne sont pas indépendants : il n'y a que 3 permutations de chaque type (une par graine, réutilisée à tous les κ et lr) sur les 3 mêmes graines. Ils ne permettent pas de conclure à un effet apparié.
3. Sur les 9 points principaux, s² retenu : 1e-06, toutes variantes ; les trois variantes retiennent la même T sur 8 points de reprise sur 9. Sur les 27 points ϑ appris, les variantes qui changent de couple (s², T) (appris → mélange) : κ 0.03, lr 0.003, graine 2, mélangé entre tenseurs : s² 1e-06 → 1e-07, T 1.19 → 1.30, NLL OBQA 0.9318 → 0.9348, ECE 0.0818 → 0.0775 | κ 0.03, lr 0.03, graine 2, mélangé entre tenseurs : s² 1e-06 → 1e-06, T 2.83 → 2.59, NLL OBQA 0.9077 → 0.9026, ECE 0.0847 → 0.0700 | κ 0.01, lr 0.003, graine 2, mélangé entre tenseurs : s² 1e-06 → 1e-07, T 1.19 → 1.30, NLL OBQA 0.9328 → 0.9360, ECE 0.0925 → 0.0890 | κ 0.003, lr 0.003, graine 2, mélangé entre tenseurs : s² 1e-06 → 1e-07, T 1.19 → 1.30, NLL OBQA 0.9332 → 0.9365, ECE 0.0777 → 0.0824. Le saut de T à κ = 0,03, graine 2, produit le plus grand écart graine par graine du point 1 et l'essentiel de l'écart des moyennes NLL et ECE du point 4 : c'est un effet de grille autant que de ϑ.
4. Avoir une variance, comparé à MAP + T sur les mêmes poids (ϑ appris moins MAP, aux κ 0.03, 0.01, 0.003) : NLL OBQA -0.0049 ; -0.0037 ; -0.0040 / ECE OBQA -0.0097 ; -0.0099 ; -0.0029 / AURC max-softmax -0.0007 ; -0.0011 ; -0.0018 / AUROC OOD -0.0066 ; -0.0058 ; -0.0053 / NLL décalée +0.0064 ; +0.0034 ; +0.0037. Les deux mélanges donnent les mêmes signes face à MAP. Plus grand écart des moyennes entre ϑ appris et un mélange, à comparer : NLL OBQA 0.0012 ; ECE OBQA 0.0040 ; AURC max-softmax 0.0006 ; AUROC OOD 0.0013 ; NLL décalée 0.0005.
5. Σ varie peu d'une coordonnée à l'autre : p95/p5 sur les 540 672 coordonnées, de 1/c de 1.06 ; 1.06 ; 1.06, du facteur 1/(1 − ϑ/c) de 1.35 ; 1.19 ; 1.08, et de Σ de 1.43 ; 1.26 ; 1.14 (mêmes κ). p95/p5 ne dit rien des queues. Une lecture possible, non testée : avec une variation de Σ aussi modérée, et s² et T réglés après coup, il reste peu de place à l'affectation de ϑ.

## Pour information, non compté : les 36 autres points

ϑ appris aux autres lr, mêmes trois variantes (moyenne ± écart type ; dernière colonne : plus grand écart absolu à ϑ appris sur les trois critères, en écarts types) :

| κ | lr | Variante | NLL OBQA ↓ | NLL décalée ↓ | AURC max-softmax ↓ | AUROC OOD ↑ | ECE OBQA ↓ | AURC pire cas ↓ (info) | ϑ/c médiane | part u > 1 | écart max | n |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.03 | 0.003 | ϑ appris | 0.917 ± 0.013 | 1.004 ± 0.009 | 0.220 ± 0.005 | 0.656 ± 0.007 | 0.069 ± 0.017 | 0.226 ± 0.004 | 0.417 | 0.161 |  | 3 |
| 0.03 | 0.003 | ϑ mélangé dans chaque tenseur | 0.917 ± 0.013 | 1.004 ± 0.009 | 0.219 ± 0.004 | 0.656 ± 0.007 | 0.073 ± 0.015 | 0.226 ± 0.004 | 0.417 | 0.161 | 0.029 | 3 |
| 0.03 | 0.003 | ϑ mélangé entre tenseurs | 0.919 ± 0.014 | 1.003 ± 0.010 | 0.220 ± 0.005 | 0.656 ± 0.007 | 0.069 ± 0.012 | 0.226 ± 0.003 | 0.416 | 0.161 | 0.111 | 3 |
| 0.03 | 0.01 | ϑ appris | 0.875 ± 0.028 | 1.027 ± 0.029 | 0.205 ± 0.004 | 0.683 ± 0.011 | 0.069 ± 0.009 | 0.209 ± 0.003 | 0.415 | 0.202 |  | 3 |
| 0.03 | 0.01 | ϑ mélangé dans chaque tenseur | 0.875 ± 0.028 | 1.027 ± 0.029 | 0.205 ± 0.004 | 0.683 ± 0.012 | 0.068 ± 0.009 | 0.209 ± 0.003 | 0.414 | 0.202 | 0.012 | 3 |
| 0.03 | 0.01 | ϑ mélangé entre tenseurs | 0.876 ± 0.027 | 1.027 ± 0.029 | 0.205 ± 0.003 | 0.683 ± 0.012 | 0.074 ± 0.002 | 0.209 ± 0.003 | 0.412 | 0.202 | 0.026 | 3 |
| 0.01 | 0.003 | ϑ appris | 0.919 ± 0.012 | 1.004 ± 0.009 | 0.220 ± 0.004 | 0.655 ± 0.007 | 0.079 ± 0.013 | 0.226 ± 0.004 | 0.238 | 1.000 |  | 3 |
| 0.01 | 0.003 | ϑ mélangé dans chaque tenseur | 0.919 ± 0.012 | 1.004 ± 0.009 | 0.220 ± 0.004 | 0.655 ± 0.007 | 0.075 ± 0.012 | 0.226 ± 0.004 | 0.238 | 1.000 | 0.062 | 3 |
| 0.01 | 0.003 | ϑ mélangé entre tenseurs | 0.920 ± 0.014 | 1.002 ± 0.010 | 0.220 ± 0.005 | 0.654 ± 0.007 | 0.076 ± 0.013 | 0.226 ± 0.004 | 0.237 | 1.000 | 0.097 | 3 |
| 0.01 | 0.01 | ϑ appris | 0.878 ± 0.027 | 1.024 ± 0.027 | 0.205 ± 0.004 | 0.683 ± 0.010 | 0.069 ± 0.014 | 0.209 ± 0.003 | 0.236 | 1.000 |  | 3 |
| 0.01 | 0.01 | ϑ mélangé dans chaque tenseur | 0.878 ± 0.027 | 1.024 ± 0.027 | 0.205 ± 0.004 | 0.683 ± 0.010 | 0.069 ± 0.016 | 0.209 ± 0.003 | 0.236 | 1.000 | 0.012 | 3 |
| 0.01 | 0.01 | ϑ mélangé entre tenseurs | 0.879 ± 0.027 | 1.024 ± 0.027 | 0.205 ± 0.004 | 0.683 ± 0.010 | 0.071 ± 0.018 | 0.209 ± 0.003 | 0.234 | 1.000 | 0.021 | 3 |
| 0.003 | 0.003 | ϑ appris | 0.919 ± 0.012 | 1.003 ± 0.009 | 0.220 ± 0.004 | 0.655 ± 0.007 | 0.074 ± 0.007 | 0.227 ± 0.004 | 0.100 | 1.000 |  | 3 |
| 0.003 | 0.003 | ϑ mélangé dans chaque tenseur | 0.919 ± 0.012 | 1.003 ± 0.009 | 0.220 ± 0.004 | 0.655 ± 0.007 | 0.074 ± 0.007 | 0.227 ± 0.004 | 0.100 | 1.000 | 0.011 | 3 |
| 0.003 | 0.003 | ϑ mélangé entre tenseurs | 0.920 ± 0.014 | 1.002 ± 0.010 | 0.220 ± 0.005 | 0.654 ± 0.007 | 0.075 ± 0.010 | 0.226 ± 0.004 | 0.099 | 1.000 | 0.100 | 3 |
| 0.003 | 0.01 | ϑ appris | 0.879 ± 0.027 | 1.023 ± 0.027 | 0.205 ± 0.005 | 0.683 ± 0.010 | 0.072 ± 0.016 | 0.209 ± 0.003 | 0.099 | 1.000 |  | 3 |
| 0.003 | 0.01 | ϑ mélangé dans chaque tenseur | 0.879 ± 0.027 | 1.023 ± 0.027 | 0.205 ± 0.005 | 0.683 ± 0.010 | 0.072 ± 0.015 | 0.209 ± 0.003 | 0.098 | 1.000 | 0.010 | 3 |
| 0.003 | 0.01 | ϑ mélangé entre tenseurs | 0.880 ± 0.027 | 1.023 ± 0.027 | 0.205 ± 0.005 | 0.682 ± 0.010 | 0.073 ± 0.015 | 0.209 ± 0.003 | 0.098 | 1.000 | 0.011 | 3 |

Runs entraînés avec ϑ mélangé ou constant, évalués avec leur propre ϑ (lr 0,03). Leurs poids diffèrent de ceux du premier tableau : un écart avec lui mêle entraînement et variance.

| κ | Entraînement | NLL OBQA ↓ | NLL décalée ↓ | AURC max-softmax ↓ | AUROC OOD ↑ | ECE OBQA ↓ | AURC pire cas ↓ (info) | ϑ/c médiane | part u > 1 | n |
|---|---|---|---|---|---|---|---|---|---|---|
| 0.03 | ϑ mélangé | 0.872 ± 0.024 | 1.089 ± 0.044 | 0.212 ± 0.007 | 0.692 ± 0.026 | 0.088 ± 0.014 | 0.214 ± 0.010 | 0.413 | 0.190 | 3 |
| 0.03 | ϑ constant/tenseur | 0.872 ± 0.024 | 1.088 ± 0.044 | 0.212 ± 0.007 | 0.691 ± 0.026 | 0.083 ± 0.008 | 0.215 ± 0.010 | 0.412 | 0.190 | 3 |
| 0.01 | ϑ mélangé | 0.871 ± 0.023 | 1.083 ± 0.044 | 0.212 ± 0.009 | 0.691 ± 0.024 | 0.083 ± 0.002 | 0.213 ± 0.008 | 0.234 | 1.000 | 3 |
| 0.01 | ϑ constant/tenseur | 0.872 ± 0.023 | 1.082 ± 0.044 | 0.212 ± 0.009 | 0.691 ± 0.025 | 0.083 ± 0.006 | 0.213 ± 0.008 | 0.233 | 1.000 | 3 |
| 0.003 | ϑ mélangé | 0.871 ± 0.023 | 1.080 ± 0.044 | 0.211 ± 0.009 | 0.691 ± 0.024 | 0.083 ± 0.013 | 0.212 ± 0.008 | 0.098 | 1.000 | 3 |
| 0.003 | ϑ constant/tenseur | 0.872 ± 0.023 | 1.079 ± 0.044 | 0.211 ± 0.008 | 0.690 ± 0.025 | 0.079 ± 0.009 | 0.212 ± 0.008 | 0.097 | 1.000 | 3 |

## Limites de cette section

- Voir ci-dessus : le critère avait très peu de capacité de détection. L'ampleur du changement de J Σ Jᵀ entre variantes, qui le dirait directement, n'a pas été mesurée.
- Une permutation par point de reprise, et seulement 3 permutations distinctes de chaque type : la graine dépend de la graine du run (A5 point 4), elles sont donc réutilisées à tous les κ et lr.
- Part des coordonnées ramenées au plafond après permutation : mélangé dans chaque tenseur, au plus 0.037 % ; mélangé entre tenseurs, au plus 0.004 %.
- Le seuil d'un écart type inclut la variabilité d'entraînement entre graines, alors que les variantes partagent leurs poids (A5 point 8) : le tableau des écarts et le tableau graine par graine donnent la taille de l'effet apparié.
- 3 graines, tailles de la version 1, un seul jeu en domaine ; prédictif linéarisé seulement (pas d'échantillons de poids).

Contrôle de la chaîne : le même script appliqué au run D `f1_d_s0` de la version 1 (`results/kappa_pred/control/`) redonne son évaluation linéarisée (s², T, NLL OBQA, ECE, NLL décalée, AUROC, les deux AURC). Il vérifie l'ordre des coordonnées, le réglage et les métriques ; il ne teste ni la permutation de ϑ ni la sensibilité des métriques à ϑ.

Runs sautés pour durée : aucun.

Refaire : `python scripts/kappa_pred.py --run f1_d_s0 --control`, `python scripts/kappa_pred.py --all`, puis `python scripts/kappa_pred_report.py`. Relancer `scripts/kappa_report.py` réécrit le fichier sans cette section : lancer celui-ci ensuite.

<!-- A6 : section écrite par scripts/kappa_cov_report.py -->

# De combien le mélange de ϑ change la variance prédictive (A6, ajouté le 2026-12-04)

Diagnostic après coup, descriptif, **sans critère : le verdict A5 ne change pas**. 9 points principaux d'A5, mêmes permutations, val-éval des quatre jeux, (s², T) de la variante « appris » appliqué à toutes les variantes. Contrôle : la NLL OBQA recalculée de chaque variante à son propre couple d'A5 diffère d'au plus 0.0e+00 de celle d'A5.

## Variance des différences de logits : mélangé / appris (min à max sur les 3 graines)

| κ | Mélange | rapport médian (échelle commune) | 5e centile du rapport / médiane | 95e centile | plus grand écart du rapport à 1 | n |
|---|---|---|---|---|---|---|
| 0.03 | mélangé dans chaque tenseur | 1.055 à 1.056 | 0.991 à 0.992 | 1.009 à 1.011 | 0.080 à 0.087 | 3 |
| 0.03 | mélangé entre tenseurs | 1.195 à 1.201 | 0.993 à 0.995 | 1.004 à 1.005 | 0.206 à 0.213 | 3 |
| 0.01 | mélangé dans chaque tenseur | 1.029 à 1.030 | 0.995 à 0.996 | 1.005 à 1.006 | 0.044 à 0.046 | 3 |
| 0.01 | mélangé entre tenseurs | 1.109 à 1.112 | 0.997 à 0.997 | 1.002 à 1.003 | 0.114 à 0.119 | 3 |
| 0.003 | mélangé dans chaque tenseur | 1.011 à 1.012 | 0.998 à 0.998 | 1.002 à 1.002 | 0.017 à 0.018 | 3 |
| 0.003 | mélangé entre tenseurs | 1.043 à 1.045 | 0.999 à 0.999 | 1.001 à 1.001 | 0.046 à 0.047 | 3 |

## Probabilités et métriques à (s², T) fixés, 100 tirages (protocole d'A5)

Distance en variation totale par exemple à la prédiction « appris » (moyenne des 3 graines ; maximum sur les graines et les exemples), puis différence appris moins comparaison (moyenne ; plus grande valeur absolue sur les graines).

| κ | Comparaison à « appris » | TV moyenne | TV max | NLL OBQA | AURC max-softmax | AUROC OOD |
|---|---|---|---|---|---|---|
| 0.03 | mélangé dans chaque tenseur | 0.00133 | 0.0055 | -0.0002 ; 0.0004 | +0.0001 ; 0.0001 | +0.0002 ; 0.0003 |
| 0.03 | mélangé entre tenseurs | 0.00447 | 0.0172 | -0.0008 ; 0.0015 | +0.0003 ; 0.0005 | +0.0008 ; 0.0013 |
| 0.03 | repère a : sans variance | 0.03241 | 0.1823 | +0.0024 ; 0.0068 | -0.0007 ; 0.0031 | -0.0053 ; 0.0076 |
| 0.03 | repère b : autre graine de tirage | 0.02121 | 0.1642 | +0.0043 ; 0.0047 | +0.0038 ; 0.0069 | +0.0022 ; 0.0045 |
| 0.01 | mélangé dans chaque tenseur | 0.00067 | 0.0029 | -0.0001 ; 0.0002 | +0.0002 ; 0.0008 | +0.0002 ; 0.0003 |
| 0.01 | mélangé entre tenseurs | 0.00241 | 0.0096 | -0.0004 ; 0.0007 | +0.0001 ; 0.0004 | +0.0004 ; 0.0006 |
| 0.01 | repère a : sans variance | 0.03047 | 0.1704 | +0.0019 ; 0.0058 | -0.0009 ; 0.0017 | -0.0052 ; 0.0085 |
| 0.01 | repère b : autre graine de tirage | 0.02035 | 0.1589 | +0.0043 ; 0.0047 | +0.0032 ; 0.0057 | +0.0018 ; 0.0047 |
| 0.003 | mélangé dans chaque tenseur | 0.00025 | 0.0011 | -0.0000 ; 0.0001 | -0.0000 ; 0.0001 | +0.0000 ; 0.0001 |
| 0.003 | mélangé entre tenseurs | 0.00094 | 0.0039 | -0.0001 ; 0.0003 | +0.0001 ; 0.0003 | +0.0002 ; 0.0004 |
| 0.003 | repère a : sans variance | 0.02910 | 0.1654 | +0.0020 ; 0.0054 | -0.0014 ; 0.0023 | -0.0048 ; 0.0077 |
| 0.003 | repère b : autre graine de tirage | 0.01984 | 0.1563 | +0.0043 ; 0.0046 | +0.0029 ; 0.0062 | +0.0019 ; 0.0045 |

## Probabilités et métriques à (s², T) fixés, 2000 tirages (A6 point 8, ajouté après le premier point)

Distance en variation totale par exemple à la prédiction « appris » (moyenne des 3 graines ; maximum sur les graines et les exemples), puis différence appris moins comparaison (moyenne ; plus grande valeur absolue sur les graines).

| κ | Comparaison à « appris » | TV moyenne | TV max | NLL OBQA | AURC max-softmax | AUROC OOD |
|---|---|---|---|---|---|---|
| 0.03 | mélangé dans chaque tenseur | 0.00127 | 0.0051 | -0.0001 ; 0.0003 | +0.0001 ; 0.0002 | +0.0003 ; 0.0004 |
| 0.03 | mélangé entre tenseurs | 0.00427 | 0.0160 | -0.0005 ; 0.0011 | +0.0004 ; 0.0006 | +0.0008 ; 0.0013 |
| 0.03 | repère a : sans variance | 0.02889 | 0.1924 | -0.0017 ; 0.0082 | -0.0054 ; 0.0065 | -0.0064 ; 0.0097 |
| 0.03 | repère b : autre graine de tirage | 0.00479 | 0.0301 | -0.0006 ; 0.0008 | -0.0000 ; 0.0005 | -0.0006 ; 0.0022 |
| 0.01 | mélangé dans chaque tenseur | 0.00064 | 0.0025 | -0.0001 ; 0.0001 | +0.0001 ; 0.0002 | +0.0001 ; 0.0002 |
| 0.01 | mélangé entre tenseurs | 0.00230 | 0.0087 | -0.0002 ; 0.0005 | +0.0004 ; 0.0004 | +0.0006 ; 0.0007 |
| 0.01 | repère a : sans variance | 0.02699 | 0.1762 | -0.0021 ; 0.0062 | -0.0046 ; 0.0064 | -0.0058 ; 0.0095 |
| 0.01 | repère b : autre graine de tirage | 0.00459 | 0.0304 | -0.0005 ; 0.0008 | +0.0003 ; 0.0009 | -0.0005 ; 0.0022 |
| 0.003 | mélangé dans chaque tenseur | 0.00024 | 0.0009 | -0.0000 ; 0.0000 | +0.0001 ; 0.0001 | +0.0000 ; 0.0001 |
| 0.003 | mélangé entre tenseurs | 0.00090 | 0.0035 | -0.0001 ; 0.0002 | +0.0002 ; 0.0003 | +0.0003 ; 0.0004 |
| 0.003 | repère a : sans variance | 0.02564 | 0.1688 | -0.0019 ; 0.0054 | -0.0047 ; 0.0062 | -0.0054 ; 0.0087 |
| 0.003 | repère b : autre graine de tirage | 0.00448 | 0.0304 | -0.0005 ; 0.0008 | +0.0003 ; 0.0011 | -0.0004 ; 0.0023 |

## Lecture

1. Mélanger ϑ multiplie surtout la variance par un facteur commun aux exemples : rapport médian de 1.011 à 1.056 (dans les tenseurs) et de 1.043 à 1.201 (entre tenseurs). Une fois ce facteur retiré, 90 % des rapports tiennent entre 0.991 et 1.011. La variance est plus petite avec ϑ appris qu'avec ses mélanges. La grille de s² avance d'un facteur 10 : s² seul ne peut donc pas compenser un facteur de cet ordre.
2. Sur les probabilités (2000 tirages), le mélange déplace la prédiction de 0.0002 à 0.0043 en variation totale moyenne, soit 1 à 15 % de ce que déplace la variance elle-même (0.026 à 0.029). Le bruit entre deux graines de tirage est de 0.020 à 0.021 à 100 tirages et de 0.0045 à 0.0048 à 2000.
3. Sur les métriques du critère, à (s², T) fixés et 2000 tirages, l'écart moyen entre ϑ appris et un mélange vaut : NLL OBQA : au plus 0.02 écart type entre graines (au plus 0.0011 sur une graine) ; AURC max-softmax : au plus 0.11 écart type entre graines (au plus 0.0006 sur une graine) ; AUROC OOD : au plus 0.03 écart type entre graines (au plus 0.0013 sur une graine). Mesuré ainsi, l'effet d'une permutation reste très loin du seuil d'1 écart type : avec ces ϑ, le critère d'A5 n'avait pratiquement aucune chance d'être franchi. Son verdict dit que l'effet est petit devant la variabilité entre graines, pas qu'il est nul.
4. À 100 tirages (protocole de la version 1 et d'A5), changer seulement la graine de tirage déplace les métriques jusqu'à NLL OBQA 0.0047 ; AURC max-softmax 0.0069 ; AUROC OOD 0.0047. C'est du même ordre que l'effet attribué à la variance au point 4 de la section A5, ou plus grand. À 2000 tirages et même (s², T), variance moins sans variance (aux κ 0.03, 0.01, 0.003) : NLL OBQA -0.0017 ; -0.0021 ; -0.0019 / AURC max-softmax -0.0054 ; -0.0046 ; -0.0047 / AUROC OOD -0.0064 ; -0.0058 ; -0.0054 (NLL et AURC : négatif = mieux ; AUROC : négatif = moins bien). Le prédictif linéarisé de la version 1 utilise le même tirage à 100 échantillons ; l'effet de ce bruit sur ses comparaisons entre méthodes n'a pas été mesuré.

## Limites

- (s², T) fixés à ceux de la variante « appris » : choisis à 100 tirages, ils ne sont pas réglés de nouveau à 2000.
- Une seule permutation de chaque type par graine (3 en tout), réutilisée aux trois κ ; 3 graines ; val-éval, un seul jeu en domaine ; prédictif linéarisé.
- La variance mesurée est celle des différences de logits avant le facteur s² (commun aux variantes).

Refaire : `python scripts/kappa_cov.py --all`, puis `python scripts/kappa_cov_report.py`. Relancer `scripts/kappa_pred_report.py` ou `scripts/kappa_report.py` efface cette section.
