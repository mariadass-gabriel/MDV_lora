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
| uCBOpt-diag (cap seul) | 0.885 ± 0.024 | 0.639 ± 0.021 | 0.074 ± 0.019 | 0.474 ± 0.011 | 0.213 ± 0.002 | 0.209 ± 0.002 | 0.681 ± 0.007 | 1.017 ± 0.020 | 0.884 ± 0.024 | 1.0e-07 | 3 |
| D (uCBOpt-SC) | 0.872 ± 0.021 | 0.660 ± 0.012 | 0.070 ± 0.008 | 0.463 ± 0.013 | 0.213 ± 0.007 | 0.210 ± 0.009 | 0.690 ± 0.025 | 1.070 ± 0.041 | 0.872 ± 0.022 | 1.0e-07 | 3 |
| D, ϑ mélangé | 0.878 ± 0.022 | 0.660 ± 0.018 | 0.066 ± 0.013 | 0.465 ± 0.014 | 0.215 ± 0.006 | 0.212 ± 0.007 | 0.695 ± 0.026 | 1.067 ± 0.041 | 0.878 ± 0.023 | 0.0e+00 | 3 |
| D, ϑ constant/couche | 0.876 ± 0.025 | 0.656 ± 0.018 | 0.083 ± 0.014 | 0.465 ± 0.015 | 0.212 ± 0.008 | 0.212 ± 0.007 | 0.690 ± 0.025 | 1.070 ± 0.043 | 0.875 ± 0.027 | 1.0e-07 | 3 |

† saturée : plus de la moitié des coordonnées hors de [0,1 ; 0,9] (SPEC.md) ; variante écartée des conclusions, chiffres gardés pour mémoire.

MAP + T de chaque méthode (même solution, sans variance) :

| Méthode | NLL OBQA | AURC max-softmax ↓ | AUROC OOD ↑ | NLL décalé ↓ | NLL 4 bits ↓ |
|---|---|---|---|---|---|
| AdamW+T | 0.901 ± 0.030 | 0.228 ± 0.006 | 0.704 ± 0.018 | 1.060 ± 0.022 | 0.901 ± 0.030 |
| IVON-LoRA | 0.900 ± 0.010 | 0.211 ± 0.004 | 0.652 ± 0.006 | 0.998 ± 0.010 | 0.900 ± 0.010 |
| uCBOpt † saturée | 0.879 ± 0.028 | 0.205 ± 0.004 | 0.687 ± 0.016 | 1.030 ± 0.035 | 0.879 ± 0.028 |
| uCBOpt-adapt | 0.875 ± 0.018 | 0.215 ± 0.011 | 0.698 ± 0.026 | 1.073 ± 0.038 | 0.876 ± 0.018 |
| uCBOpt-diag | 0.878 ± 0.021 | 0.209 ± 0.004 | 0.696 ± 0.014 | 1.041 ± 0.036 | 0.877 ± 0.021 |
| uCBOpt-diag (cap seul) | 0.889 ± 0.024 | 0.208 ± 0.004 | 0.681 ± 0.007 | 1.012 ± 0.018 | 0.889 ± 0.023 |
| D (uCBOpt-SC) | 0.877 ± 0.022 | 0.212 ± 0.007 | 0.696 ± 0.025 | 1.066 ± 0.041 | 0.877 ± 0.023 |
| D, ϑ mélangé | 0.878 ± 0.022 | 0.212 ± 0.007 | 0.695 ± 0.026 | 1.067 ± 0.041 | 0.878 ± 0.023 |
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
| uCBOpt-diag (cap seul) | 0.670 ± 0.026 | 0.712 ± 0.018 | 0.067 ± 0.015 | 0.364 ± 0.013 | 1.045 ± 0.021 | 0.548 ± 0.010 | 0.103 ± 0.042 | 0.566 ± 0.015 | 1.337 ± 0.018 | 0.384 ± 0.004 | 0.137 ± 0.024 | 0.717 ± 0.011 |
| D (uCBOpt-SC) | 0.745 ± 0.059 | 0.692 ± 0.014 | 0.084 ± 0.016 | 0.405 ± 0.032 | 1.086 ± 0.036 | 0.553 ± 0.040 | 0.114 ± 0.011 | 0.582 ± 0.023 | 1.378 ± 0.042 | 0.342 ± 0.010 | 0.170 ± 0.015 | 0.743 ± 0.021 |
| D, ϑ mélangé | 0.752 ± 0.052 | 0.685 ± 0.028 | 0.080 ± 0.021 | 0.404 ± 0.030 | 1.090 ± 0.041 | 0.557 ± 0.040 | 0.088 ± 0.020 | 0.584 ± 0.026 | 1.358 ± 0.045 | 0.340 ± 0.018 | 0.163 ± 0.026 | 0.734 ± 0.023 |
| D, ϑ constant/couche | 0.750 ± 0.055 | 0.693 ± 0.021 | 0.108 ± 0.001 | 0.406 ± 0.032 | 1.086 ± 0.038 | 0.557 ± 0.040 | 0.084 ± 0.017 | 0.582 ± 0.024 | 1.372 ± 0.051 | 0.342 ± 0.008 | 0.175 ± 0.028 | 0.741 ± 0.026 |

## Coût (graines 0 à 2, médiane)

| Méthode | gradients par exemple (pas × lot) | temps/pas médian (s) | temps d'entraînement (s) | pic MPS entraînement (Go) | pic MPS après évaluation (Go) | pic RSS (Go) | prédictif linéarisé (s/exemple) |
|---|---|---|---|---|---|---|---|
| AdamW+T | 960 | 0.160 | 21 | 5.8 | 11.3 | 1.8 | n/a (MAP) |
| IVON-LoRA | 960 | 0.162 | 21 | 5.8 | 11.3 | 1.8 | 0.045 |
| uCBOpt | 960 | 0.161 | 21 | 5.8 | 11.4 | 1.9 | 0.045 |
| uCBOpt-adapt | 960 | 0.161 | 21 | 5.8 | 11.3 | 1.9 | 0.045 |
| uCBOpt-diag | 960 | 0.194 | 25 | 5.8 | 11.3 | 1.9 | 0.045 |
| uCBOpt-diag (cap seul) | 960 | 0.183 | 24 | 5.8 | 11.3 | 1.9 | 0.045 |
| D (uCBOpt-SC) | 960 | 0.221 | 28 | 5.8 | 11.4 | 1.9 | 0.045 |
| D, ϑ mélangé | 960 | 0.234 | 30 | 5.8 | 11.3 | 1.9 | 0.045 |
| D, ϑ constant/couche | 960 | 0.236 | 30 | 5.8 | 11.4 | 1.9 | 0.045 |

Prédiction mesurée à part (`scripts/time_pred.py`, 250 exemples, médiane de 3 répétitions) : MAP 0.0070 s/exemple ; linéarisé 0.0349 s/exemple. IVON est évalué avec le même prédictif linéarisé (pas d'échantillons de poids).

Mémoire : entraînement = maximum relevé tous les 10 pas ; après évaluation = mémoire réservée par le pilote MPS en fin de run (pour AdamW+T, inclut Laplace). Limite : 16 Go.

## Diagnostic ϑ/c (fin d'entraînement, graines 0 à 2)

| Méthode | médiane | 5 % | 95 % | fraction hors [0,1 ; 0,9] | fraction sur le cap | écrêtage g'/γ | plafond tenseur | norme globale |
|---|---|---|---|---|---|---|---|---|
| uCBOpt | 0.077 | 0.072 | 0.077 | 1.000 | nan | nan | nan | nan |
| uCBOpt-adapt | 0.900 | 0.900 | 0.900 | 0.000 | nan | nan | nan | nan |
| uCBOpt-diag | 0.900 | 0.900 | 0.900 | 0.000 | 0.97 | nan | nan | nan |
| uCBOpt-diag (cap seul) | 0.900 | 0.900 | 0.900 | 0.000 | 0.97 | nan | nan | nan |
| D (uCBOpt-SC) | 0.854 | 0.718 | 0.856 | 0.000 | nan | 0 | 0 | 0 |
| D, ϑ mélangé | 0.853 | 0.749 | 0.856 | 0.002 | nan | 0 | 0 | 0 |
| D, ϑ constant/couche | 0.853 | 0.774 | 0.856 | 0.000 | nan | 0 | 0 | 0 |

Pendant l'entraînement (ϑ/c médiane, moyenne des 3 graines, aux pas mesurés) :

| Méthode | pas 0 | pas 24 | pas 48 | pas 72 | pas 96 | pas 119 |
|---|---|---|---|---|---|---|
| uCBOpt | 0.050 | 0.056 | 0.062 | 0.068 | 0.073 | 0.077 |
| uCBOpt-adapt | 0.900 | 0.900 | 0.900 | 0.900 | 0.900 | 0.900 |
| uCBOpt-diag | 0.900 | 0.900 | 0.900 | 0.900 | 0.900 | 0.900 |
| uCBOpt-diag (cap seul) | 0.900 | 0.900 | 0.900 | 0.900 | 0.900 | 0.900 |
| D (uCBOpt-SC) | 0.624 | 0.683 | 0.736 | 0.782 | 0.822 | 0.854 |
| D, ϑ mélangé | 0.624 | 0.683 | 0.736 | 0.782 | 0.821 | 0.853 |
| D, ϑ constant/couche | 0.624 | 0.683 | 0.736 | 0.782 | 0.821 | 0.853 |

Une méthode est déclarée saturée si la fraction hors [0,1 ; 0,9] (moyenne sur les 50 % derniers points de mesure) dépasse 0,5. « Sur le cap » : fraction de coordonnées posées sur une borne du cap d'uCBOpt-diag.

## Sensibilité de D à κ et ρ (grille, NLL de val-cal après T au MAP, moyenne sur 3 graines, h0 retenu)

| κ \ ρ | 0.003 | 0.01 | 0.03 | 0.06 | ϑ/c médiane (ρ=0,01) |
|---|---|---|---|---|---|
| 0.1 | 1.014 ± 0.005 | 0.978 ± 0.017 | 0.979 ± 0.027 | 1.014 ± 0.030 | 0.611 |
| 0.3 | 1.008 ± 0.007 | 0.974 ± 0.019 | 0.979 ± 0.028 | 1.148 ± 0.208 | 0.750 |
| 1 | 0.995 ± 0.010 | 0.972 ± 0.020 | 0.991 ± 0.015 | 1.137 ± 0.039 | 0.854 |
| 3 | 0.981 ± 0.015 | 0.976 ± 0.027 | 1.059 ± 0.003 | 1.384 ± 0.003 | 0.913 |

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
| d:c | 0.771 ± 0.006 | 0.583 ± 0.004 | 0.900 ± 0.006 | 0.724 ± 0.013 | 0.689 ± 0.001 | 3 |
| d:vartheta | 0.769 ± 0.002 | 0.583 ± 0.004 | 0.899 ± 0.006 | 0.718 ± 0.003 | 0.689 ± 0.001 | 3 |
| d:sqrt | 0.769 ± 0.002 | 0.583 ± 0.004 | 0.899 ± 0.006 | 0.718 ± 0.003 | 0.689 ± 0.001 | 3 |
| d:shuffle | 0.769 ± 0.002 | 0.583 ± 0.005 | 0.899 ± 0.006 | 0.718 ± 0.003 | 0.689 ± 0.001 | 3 |
| d:ties | 0.757 ± 0.004 | 0.599 ± 0.013 | 0.871 ± 0.009 | 0.713 ± 0.005 | 0.689 ± 0.001 | 3 |
| base | 0.792 ± 0.000 | 0.592 ± 0.000 | 0.947 ± 0.000 | 0.740 ± 0.000 | 0.689 ± 0.000 | 3 |

## Terrain 2 : apprentissage séquentiel OBQA → BoolQ (D comme optimiseur, val-éval)

λ choisi sur la NLL de val-cal moyenne (OBQA, BoolQ). Oubli = NLL OBQA après B moins NLL OBQA après A (D seul, même graine).

| ω | λ | NLL moyen (A,B) ↓ | Acc moyenne ↑ | Oubli NLL de A ↓ | Acc A après B | Acc B | AURC de A après B ↓ |
|---|---|---|---|---|---|---|---|
| none | 0 | 0.777 ± 0.001 | 0.628 ± 0.009 | 0.020 ± 0.026 | 0.647 ± 0.008 | 0.609 ± 0.025 | 0.185 ± 0.002 |
| uniform | 1 | 0.777 ± 0.008 | 0.626 ± 0.004 | -0.002 ± 0.010 | 0.652 ± 0.008 | 0.600 ± 0.007 | 0.173 ± 0.010 |
| vartheta | 1 | 0.777 ± 0.008 | 0.626 ± 0.004 | -0.002 ± 0.010 | 0.652 ± 0.008 | 0.600 ± 0.007 | 0.173 ± 0.010 |
| sqrt | 1 | 0.777 ± 0.008 | 0.626 ± 0.004 | -0.002 ± 0.010 | 0.652 ± 0.008 | 0.600 ± 0.007 | 0.173 ± 0.010 |
| c | 1 | 0.777 ± 0.008 | 0.626 ± 0.006 | -0.002 ± 0.010 | 0.649 ± 0.005 | 0.602 ± 0.010 | 0.173 ± 0.010 |
| fisher | 0.1 | 0.774 ± 0.007 | 0.635 ± 0.009 | -0.007 ± 0.007 | 0.665 ± 0.008 | 0.604 ± 0.010 | 0.168 ± 0.010 |
| shuffle | 1 | 0.777 ± 0.008 | 0.625 ± 0.004 | -0.002 ± 0.010 | 0.651 ± 0.006 | 0.600 ± 0.007 | 0.173 ± 0.010 |

## Tableau des critères pour le lancement final (PREREGISTRATION.md § 10)

| Critère | Résultat | Atteint |
|---|---|---|
| Pipeline stable : aucun NaN ; ϑ/c non saturé (D : fraction hors [0,1 ; 0,9] ≤ 0,5) ; tests verts ; temps par pas | NaN : 0 sur terrains 1 et 2 (0 sur 216 runs de grille) ; fraction hors = 0.0 ; temps/pas D = 0.221 s ; tests : voir PROGRESS.md | oui |
| Signal de gain, AURC pire cas : D contre IVON-LoRA d'au moins 1 écart type | D 0.213 (± 0.007) contre 0.218 (± 0.002) | non |
| Signal de gain, AUROC hors domaine : D contre AdamW+T d'au moins 1 écart type | D 0.690 (± 0.025) contre 0.704 (± 0.018) | non |
| Signal de gain, NLL décalé : D contre IVON-LoRA d'au moins 1 écart type | D 1.070 (± 0.041) contre 1.002 (± 0.012) | non |
| Signal de gain, NLL quant. 4 bits : D contre IVON-LoRA d'au moins 1 écart type | D 0.872 (± 0.022) contre 0.899 (± 0.010) | oui |
| Signal de gain, condition : NLL OBQA de D pas pire que celle d'AdamW+T | D 0.872 contre 0.901 | oui |
| **Signal de gain (≥ 1 critère + condition NLL)** | 1 critère(s) sur 4 | **oui** |
| Règle de gain de DESIGN.md (≥ 2 critères + condition NLL, indicatif en version 1) | 1 critère(s) | non |
| Règle de gain, seconde branche « frontière coût / qualité » | non définie quantitativement dans la préinscription : non évaluée, voir tableau de coût | non évalué |
| Information de ϑ, terrain 1 : D meilleur que ϑ mélangé ou constant d'au moins 1 écart type sur un critère | aucun (hors critères, pour information : aucun) | non |
| Information de ϑ, terrain 2 : ϑ ou √ϑ meilleur que ϑ mélangé d'au moins 1 écart type (fusion ou séquentiel) | fusion : vartheta contre mélangé : NLL 0.769 vs 0.769 (non), acc 0.583 vs 0.583 (non) ; sqrt contre mélangé : NLL 0.769 vs 0.769 (non), acc 0.583 vs 0.583 (non) ; séquentiel : vartheta contre mélangé : NLL moyen 0.777 vs 0.777 (non), acc 0.626 vs 0.625 (non), oubli NLL -0.002 vs -0.002 (non), AURC A 0.173 vs 0.173 (non) ; sqrt contre mélangé : NLL moyen 0.777 vs 0.777 (non), acc 0.626 vs 0.625 (non), oubli NLL -0.002 vs -0.002 (non), AURC A 0.173 vs 0.173 (non) | non |
