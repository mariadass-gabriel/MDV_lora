# PREREGISTRATION

Écrit et committé avant tout run de pilote, de sélection ou de confirmation (phase 1). Toute modification ultérieure est ajoutée en fin de fichier sous « Amendements » avec date et raison, et committée avant les runs qu'elle concerne. Les règles de gain et les critères ci-dessous ne changent pas après les premiers résultats.

## 1. Cadre
- Modèle : Qwen2.5-0.5B (local, `hf_cache/`), LoRA rang 8, alpha 16, sur `q_proj` et `v_proj` de toutes les couches (implémentation maison, A kaiming, B nul). 1,5B : hors version 1.
- Sortie : logits aux jetons de lettres « A », « B », « C », « D » (après le prompt), masqués au nombre de choix K de la tâche. Toutes les tâches sont mises au format QCM à lettres (BoolQ : A = Oui, B = Non ; WinoGrande : A = option 1, B = option 2). Perte = entropie croisée sur ces K logits.
- Séquences tronquées à 160 jetons (passage BoolQ tronqué à gauche du passage, question conservée).
- Précision : LoRA et optimiseur en float32 ; base en bfloat16 si stable à l'essai de 20 pas, sinon float32 (consigné dans DECISIONS.md).
- Quantification 4 bits : simulée (pas de bitsandbytes sur MPS), poids LoRA par blocs de 64, absmax, 16 niveaux uniformes (-8..7), puis déquantification. À déclarer dans tout tableau.
- Laplace-LoRA complet (KFAC) trop lourd sur MPS : repli **Laplace diagonal post-hoc** sur la solution AdamW (Fisher empirique diagonal, N exemples d'entraînement), à déclarer.

## 2. Données et découpes (version 1 : validation seulement, test jamais lu)
- Fine-tuning : OBQA `train` (sous-échantillon de N_train exemples, graine de la découpe = graine du run).
- Découpe de chaque jeu de validation en deux moitiés fixes (graine 12345, indépendante des graines de run) : **val-cal** (réglage de T, de l'échelle de variance, sélection des hyperparamètres) et **val-éval** (tous les chiffres rapportés). Aucun chiffre rapporté n'est calculé sur val-cal.
- En domaine : OBQA validation (500), WG-S validation, BoolQ validation (sous-échantillon fixe de 300). Décalage faible : ARC-E validation, ARC-C validation. Décalage fort : MMLU validation (sous-échantillon fixe de 300 exemples tirés avec graine 12345 sur l'ensemble des sujets).
- AUROC hors domaine : score = max-softmax calibré ; positifs = OBQA val-éval (en domaine), négatifs = MMLU val-éval.
- Jeu test : non utilisé en version 1.

## 3. Méthodes
1. **AdamW+T** : AdamW, wd 0,01, warmup linéaire 10 % puis cosinus ; T réglé sur val-cal.
2. **IVON-LoRA** : paquet `ivon-opt` (`ivon.IVON`), 1 échantillon MC par pas à l'entraînement ; prédictif de la section 4.
3. **Laplace diagonal** (repli déclaré) sur AdamW : précision = N·F_diag + δ ; prédictif section 4.
4. **uCBOpt** (Singh et al., Alg. 1) : dénominateur h + δ − ϑ, ϑ fixe ∈ (0, δ].
5. **uCBOpt-adapt** (Alg. de l'annexe) : c ← min(β3 c, h+δ), dénominateur (h+δ) − γ c, γ = 0,9, β3 = 1,001, c0 = +∞. Implémenté depuis l'algorithme du papier (MDV_reprod ne contient que uCBOpt et IVON).
6. **uCBOpt-diag** (rapport, MDV_spread `CBOptDiag`, s = +1) : point fixe de Picard coordonnée par coordonnée, cap bilatéral [eps_rel·(h+δ), (1−eps_rel)(h+δ)] avec eps_rel = 0,1 ; ablation « cap seul » (ϑ au cap sans Picard : ϑ = (1−eps_rel)(h+δ) puis ϑ = eps_rel·(h+δ)).
7. **D = uCBOpt-SC** : DESIGN.md, formules et protections inchangées (eps sur γ, écrêtage g'/γ à ±5, norme globale du pas 1, plafond de pas par tenseur). États m (β1 = 0,9), h, q (EMA de g², β3 = 0,999, débiaisée). Sa variance prédictive utilise la précision c − ϑ.
   - Ablations de ϑ : **ϑ mélangé** (permutation aléatoire de ϑ entre coordonnées d'un même tenseur, à chaque pas), **ϑ constant par couche** (ϑ_couche = médiane de ϑ sur la couche, recalculée à chaque pas).
   - Les protections ne sont pas ablées en version 1 (mais leur taux d'activation est consigné).

## 4. Prédictif (communs aux méthodes à variance)
- Pour AdamW+T : softmax(logits / T).
- Pour IVON, uCBOpt, uCBOpt-adapt, uCBOpt-diag, D, Laplace diag : **prédictif linéarisé** : logits ~ N(f(θ), s²·J Σ Jᵀ), Σ = diag(1/(c_i)) ou diag(1/(c_i − ϑ_i)) selon la méthode (IVON : 1/(h+δ) ; Laplace : 1/(N F + δ)), 100 tirages gaussiens des logits, moyenne des softmax. s² réglé sur val-cal par grille log {0, 1e-2, 1e-1, 1, 10, 100, 1000}×, puis T sur val-cal. Repli : 10 échantillons de poids (déclaré si utilisé).
- Score de pire cas pour l'AURC : marge moyenne moins l'écart type de la marge (sous le linéarisé) ; pour les méthodes sans variance : marge seule. Second score : max-softmax.

## 5. Métriques
NLL, ECE (15 bins), Brier, AUROC hors domaine, AURC (deux scores), NLL après quantification 4 bits (calibré avec les T et s² du modèle non quantifié), coût (nombre de gradients, mémoire pic du processus, temps par pas, temps de prédiction). Sensibilité à κ et ρ. Sur : OBQA val-éval (en domaine), ARC-E, ARC-C (décalage faible), MMLU (décalage fort). « NLL décalé » = moyenne des NLL ARC-E, ARC-C, MMLU. « AURC pire cas » = AURC du score de pire cas sur OBQA val-éval ∪ ARC-C val-éval mélangés.

## 6. Graines et tailles
- Pilote : graines 900 à 902 (une seule utilisée, jamais réutilisées, résultats non citables dans `results/pilot/`).
- Sélection : graines 0, 1, 2 (ou 0, 1 si le temps l'impose, consigné), validation seulement.
- Confirmation : graines 100, 101, 102 au moins, une seule fois, lancement final.
- Tailles de la version 1 : 0,5B, N_train entre 200 et 500, séquences ≤ 160 jetons. Valeurs exactes fixées après mesure du pilote, consignées dans DECISIONS.md et dans un amendement ci-dessous **avant tout run de sélection**.

## 7. Sélection des options de D (terrain 1)
Départ : courbure h = moyenne de g², précision en forme fermée, κ global, warmup + cosinus. Options testées une à une depuis la configuration courante, dans l'ordre :
1. Courbure : moyenne de g² contre type IVON (Price, échantillonnage de poids).
2. Précision : forme fermée contre sécante (deux itérations ; même équation, résout numériquement ϑ₊ ; attendu : égalité, on garde la forme fermée sauf gain).
3. κ : global contre par facteur (A et B de LoRA ont chacun leur κ, réglés séparément).
4. Schedule : warmup + cosinus contre linéaire.
Règle : une option remplace la configuration courante si sa **NLL de val-cal après T** (moyenne sur les graines) est plus basse d'au moins 1 écart type (ddof = 1, sur les graines, de la configuration courante), sinon on garde la courante. Pas de choix sur val-éval. Écartées d'avance : pas de Picard du rapport et plafond ε du rapport.
Grilles d'hyperparamètres de D : κ ∈ {1e-4, 1e-3, 1e-2, 1e-1} (grille basse, le jouet sature dès κ ≥ 1), h0 ∈ {3e-4, 1e-3}, ρ ∈ {valeurs mesurées par l'essai de stabilité, 3 niveaux}. Les grilles des baselines sont de même taille (3 valeurs de lr × 2 de wd ou ess), choisies sur NLL val-cal après T, graines 0 à 2.

## 8. Saturation et arrêts (SPEC.md)
- Ratio ϑ/c par coordonnée (c = h + δ ; pour uCBOpt et uCBOpt-adapt : ϑ/(h+δ) avec leur ϑ). Une variante est **saturée** si, en moyenne sur les 50 % derniers pas, plus de la moitié des coordonnées ont ϑ/c hors de [0,1 ; 0,9] (tolérance 1e-6 relative). On consigne aussi la fraction posée sur le cap (pour uCBOpt-diag).
- Run dépassant 2 fois son temps prévu, ou mémoire pic > 16 Go : arrêt, réduction de taille, DECISIONS.md.
- NaN persistant après 2 corrections : variante écartée, A_FAIRE.md.

## 9. Règle de gain (DESIGN.md, inchangée)
D est meilleur que la meilleure de AdamW+T et IVON-LoRA d'au moins 1 écart type sur au moins 2 critères parmi AURC (pire cas), AUROC hors domaine, NLL décalé, NLL après quantification 4 bits ; ou sur la frontière coût / qualité. Condition : NLL (en domaine, test dans la version finale) pas pire qu'AdamW+T. Laplace diagonal est rapporté comme référence même s'il reste devant. Publication : comparaison complète, ablations et coût rapportés quel que soit le résultat.
**« 1 écart type »** : écart entre moyennes sur les graines ≥ max(écart type de D, écart type de la meilleure baseline sur ce critère), ddof = 1.

## 10. Critères pour le lancement final (calculés sur val-éval, graines 0 à 2, version 1)
- **Pipeline stable** : aucun NaN, ϑ/c non saturé (D), tests verts, temps par pas compatible avec la durée estimée de la version 2.
- **Signal de gain** : D meilleur que max(AdamW+T, IVON-LoRA) d'au moins 1 écart type (définition § 9) sur au moins **un** critère (AURC pire cas, AUROC hors domaine, NLL décalé, quantification 4 bits), avec NLL de val-éval en domaine pas pire qu'AdamW+T.
- **Information de ϑ** : D meilleur que ϑ mélangé ou ϑ constant d'au moins 1 écart type sur un critère ; en fusion ou séquentiel, ϑ ou √ϑ meilleur que ϑ mélangé d'au moins 1 écart type.
- Si le signal de gain manque : lancement final possible pour une étude empirique à résultat négatif, budget réduit, le tableau le dit. La décision reste à l'utilisateur.

## 11. Terrain 2 (aux petites tailles)
Tâches : OBQA, BoolQ, WG-S (un LoRA par tâche depuis la même base, mêmes tailles réduites).
- Fusion : moyenne uniforme, Fisher post-hoc (256 exemples), second moment c (type OTA), ϑ, √ϑ, TIES (trim 20 %, élection de signe, moyenne disjointe), ϑ mélangé. Pondération par coordonnée : θ = Σ_t w_t θ_t / Σ_t w_t avec w_t l'importance de la tâche t (c, ϑ, √ϑ, Fisher) ; on fusionne les LoRA de D pour c, ϑ, √ϑ, ϑ mélangé, uniforme et TIES, et ceux d'AdamW pour Fisher post-hoc (consigné dans les tableaux).
- Séquentiel : après A = OBQA puis B = BoolQ (et A = OBQA, B = WG-S si le temps le permet), pénalité λ Σ ω_i (θ_i − θ_A,i)², ω ∈ {aucune, uniforme, ϑ, √ϑ, c, Fisher, ϑ mélangé}, ω normalisé à moyenne 1, λ ∈ {1e-1, 1, 10, 100} réglé sur val-cal.
- Métriques : NLL et exactitude moyennes sur les tâches, oubli de A (NLL et exactitude), AURC sur A après B, coût.

## Amendements
### A1 — 2026-12-03, après le pilote (graine 900, non citable), avant tout run de sélection
Raisons : mesures de temps et de stabilité du pilote (aucun choix fondé sur une métrique de performance du pilote, seulement sur la stabilité numérique et l'échelle de ϑ/c).
1. **Tailles de la version 1** : N_train = 240, 4 époques, batch 8 (120 pas), warmup 10 % puis cosinus. Jeux de validation sous-échantillonnés fixes : OBQA 500 (250 cal / 250 éval), ARC-E 400 (200/200), ARC-C 299 (149/150), MMLU 300 (150/150), WG-S 400 (200/200), BoolQ 300 (150/150).
2. **Base en float32** (bf16 : gain de 10 % seulement, mémoire 2,6 Go contre 5,8 Go, bruit numérique inutile pour les Jacobiennes). Pic mesuré 5,8 Go (MPS) < 16 Go.
3. **Constantes de la famille uCBOpt** : δ ∈ {1e-3, 1e-2} (grille avec le lr), β1 = 0,9, β2 = 0,99 (le β2 = 0,99999 du papier figerait h à h0 sur 120 pas), β3 de D = 0,98, q initialisé à h0 (sans quoi g'/γ = δθ/ε sature l'écrêtage sur A quand B = 0), lr effectif = lr·(h0 + δ) comme IVON. uCBOpt : ϑ = 0,1 δ. uCBOpt-adapt : γ = 0,9, β3 = 1,001.
4. **IVON-LoRA** : hess_init h0 = 10, ess = N_train, β2 = 0,99 (avec h0 = 1e-3 le bruit d'échantillonnage 1/√(ess(h0+δ)) ≈ 1,6 diverge dans 4 essais sur 5). Pour l'option « courbure type IVON » de D : ess = 1e7.
5. **Grilles** (3 graines, NLL de val-cal après T au **MAP** pour tous, critère de choix) : AdamW lr {1e-4, 3e-4, 1e-3} × wd {0,01 ; 0,1} ; IVON lr {0,01 ; 0,03 ; 0,1} × β2 {0,99 ; 0,99999} (h0 = 10, δ = 1e-3 ; le pilote a montré qu'avec β2 = 0,99 la courbure h décroît, le bruit 1/√(ess(h+δ)) explose et l'entraînement échoue : le β2 par défaut d'IVON est donc dans la grille) ; uCBOpt lr {0,01 ; 0,03 ; 0,1} × δ ; uCBOpt-adapt lr {0,003 ; 0,006 ; 0,01} × δ ; uCBOpt-diag lr {0,003 ; 0,01 ; 0,02} × δ ; D : **κ {0,1 ; 0,3 ; 1 ; 3}** (remplace {1e-4..1e-1} : le diagnostic ϑ/c de l'essai de stabilité donne médiane 0,027 à κ = 0,01 et 0,19 à κ = 0,1, 0,56 à κ = 1, donc la grille initiale saturait en bas) × lr {0,01 ; 0,03 ; 0,06} × h0 {3e-4 ; 1e-3}.
6. **Réglage du prédictif** : s² sur sa grille {0} ∪ {1e-10..1e3 par décades} à T = T_MAP (température du MAP sur val-cal), puis T sur sa grille (41 valeurs géométriques de 0,25 à 8). Remplace « s² à T = 1 puis T » (le pilote a montré que ce réglage pouvait donner une NLL de val-cal pire que MAP + T).
7. **Laplace diagonal** : précision F + ν·moyenne(F) (F = GGN diagonal exact sur les N exemples d'entraînement), ν ∈ {1e-3 ; 1e-1 ; 10} choisi sur val-cal avec s² et T.
8. **Saturation** : la fraction de coordonnées exactement posées sur le cap (uCBOpt-diag) est rapportée à part ; « hors [0,1 ; 0,9] » se mesure strictement (tolérance 1e-6), donc le cap lui-même ne compte pas comme hors intervalle.
9. **Terrain 2** : λ ∈ {0,1 ; 1 ; 10 ; 100}, séquentiel OBQA → BoolQ seulement (OBQA → WG-S seulement s'il reste du temps), optimiseur de la tâche B = D retenu, ω issu du run D de la tâche A ; Fisher post-hoc sur 256 exemples.

### A2 — 2026-12-03, après la première passe de grilles (aucune sélection de D, aucun run final lancés)
Le meilleur point de la grille de chaque méthode (sauf AdamW) était sur le bord bas du lr (IVON : meilleur à lr 0,01 avec NLL 1,11 ± 0,24, les lr plus hauts à 1,39 = hasard). Règle ajoutée, appliquée à toutes les méthodes : si le meilleur lr est au bord de la grille, on ajoute des lr plus bas jusqu'à ce que l'optimum soit intérieur ou que le lr atteigne 0,001. Grilles étendues : IVON lr {0,001 ; 0,003} en plus ; uCBOpt lr 0,003 ; uCBOpt-adapt lr 0,001 ; uCBOpt-diag lr 0,001 ; D lr 0,003 (toutes les κ et h0). Même critère (NLL de val-cal après T au MAP, 3 graines). Les runs de la première passe sont conservés et réutilisés.

### A3 — 2026-12-03, APRÈS les résultats de la version 1 (revue du relecteur), avant les relances concernées
Aucune règle de gain, aucun critère, aucun hyperparamètre ne change. Les résultats remplacés sont gardés dans `results/discarded/`.
1. **Bug : ordre des vecteurs exportés par D.** D a un groupe de paramètres pour les A et un pour les B ; les vecteurs c, ϑ exportés suivaient cet ordre alors que les poids et les Jacobiennes suivent A0, B0, A1, B1... Touché : prédictif linéarisé de D et de ses ablations (terrain 1), poids c / ϑ / √ϑ / ϑ mélangé de la fusion et du séquentiel. Non touché : entraînement, grilles et sélection (MAP). Correction : ordre imposé par le modèle, avec test ; relance des runs touchés.
2. **Ablations ϑ mélangé et ϑ constant (§ 3).** La permutation (ou la médiane) pouvait donner ϑ > c, donc une précision prédictive c − ϑ négative (ramenée à 1e-12) : le prédictif linéarisé de l'ablation retombait au MAP. Règle ajoutée : après permutation ou médiane, ϑ_i = min(ϑ_i, c_i · max_j(ϑ_j / c_j)) sur le tenseur (valeurs réelles du pas), ce qui garde 0 < ϑ < c. Choix fait après avoir vu les résultats.
3. **Cap seul (§ 3, point 6).** L'implémentation faisait un pas de Picard depuis le cap haut, pas l'ablation préinscrite. Remplacée par les deux variantes prévues : ϑ = 0,9 (h+δ) et ϑ = 0,1 (h+δ), mêmes hyperparamètres qu'uCBOpt-diag (non re-réglés : au cap bas le dénominateur est 9 fois plus grand qu'au cap haut, donc le pas bien plus petit ; confusion à garder en tête).
4. **Écarts constatés après coup et laissés tels quels** : q de D n'est pas débiaisé (il est initialisé à h0, § 3 disait « débiaisée ») ; la sécante fait 12 itérations (§ 7 : deux) ; le Fisher post-hoc du terrain 2 utilise les 240 exemples d'entraînement (§ 11 : 256) ; la saturation est mesurée sur les 3 derniers points relevés sur 6 (§ 8 : 50 % derniers pas) ; « ϑ constant par couche » est pris par tenseur.
5. **Sensibilité à κ et ρ** : rapportée sur val-éval (§ 2), recalculée depuis les poids sauvegardés de la grille. Les tableaux de grille et de sélection restent sur val-cal parce que c'est le critère de choix (§ 7) ; ce ne sont pas des chiffres de performance.

### A4 — 2026-12-03, exploratoire, écrit et committé avant les runs concernés : balayage de κ vers le régime informatif de D
Demandé après les résultats de la version 1. Rien de la version 1 ne change (règles, critères, résultats, tags) ; ces runs ne comptent ni dans la règle de gain ni dans les critères du lancement final.
1. **Question** : quand κ est assez petit pour que u ≥ 1, la précision apprise ϑ devient-elle informative ?
2. **Définition de u** : u = γ/√(κc), avec γ = √q + eps et c = h + δ, c'est-à-dire la quantité qui fixe ϑ dans D : ϑ/c = 1/(u/2 + √(1 + u²/4))², donc ϑ/c ≈ 0,38 à u = 1. La demande écrivait |g| ; D n'utilise pas le gradient instantané mais γ, d'où ce choix.
3. **Attendu d'après les seules constantes** (h0 = 3e-4, δ = 1e-3, β2 = 0,99, β3 = 0,98, 120 pas, coordonnée à gradient nul en fin d'entraînement) : κ = 0,03 : u = 0,90, ϑ/c = 0,42 ; κ = 0,01 : u = 1,56, ϑ/c = 0,24 ; κ = 0,003 : u = 2,85, ϑ/c = 0,10 (bord de la saturation).
4. **Grille** : κ ∈ {0,03 ; 0,01 ; 0,003} × lr ∈ {0,003 ; 0,01 ; 0,03}, h0 = 3e-4, schedule cosinus, autres options de D inchangées, tailles de la version 1, graines 0 à 2, ϑ appris (27 runs).
5. **Choix du lr par κ** : plus petite NLL OBQA de val-cal après T (MAP), moyenne des 3 graines, parmi les lr sans NaN. La grille n'est pas étendue ; un lr retenu au bord est signalé.
6. **Variantes au lr retenu** : ϑ appris (les runs du point 4), ϑ mélangé, ϑ constant par couche (implémentations de la version 1, A3 point 2, constant pris par tenseur), 3 graines (18 runs de plus).
7. **Évaluation** : MAP + T (T réglée sur val-cal OBQA), val-éval, comme la table de sensibilité : NLL OBQA, NLL décalée, AURC max-softmax, AUROC hors domaine, ECE OBQA ; médiane de ϑ/c et part de coordonnées avec u > 1 (fin d'entraînement et aux pas mesurés). Pas de prédictif linéarisé.
8. **Critère** : ϑ est « informatif » si, à au moins un κ, D avec ϑ appris bat D avec ϑ mélangé d'au moins 1 écart type (écart ≥ max des deux écarts types, ddof = 1, § 9) sur NLL OBQA, AURC max-softmax ou AUROC hors domaine. Sinon : « inerte sur toute la plage testée ». ϑ constant par couche est rapporté, pas compté. Limite connue d'avance : 9 comparaisons avec 3 graines, un franchissement isolé peut venir du hasard.
9. **Saturation et instabilités** : saturation selon § 8, signalée à côté du verdict ; le verdict du point 8 porte sur les trois κ, et il est précisé s'il ne tient que par un κ saturé. Instabilités signalées : NaN ; effondrement de ϑ (médiane ϑ/c < 0,1) ; pas qui diverge (protections de norme ou de plafond par tenseur actives, ou perte finale d'entraînement > ln 4).
10. **Durée** : environ 75 s par run attendu ; un run au-delà de 3 fois cette durée est arrêté, journalisé et sauté. Sorties dans `results/kappa/` et `RESULTS_KAPPA.md`.

### A5 — 2026-12-04, exploratoire, écrit et committé avant les évaluations concernées : ϑ dans la variance prédictive aux petits κ
Demandé après les résultats d'A4. Aucun réentraînement ; rien de la version 1 ni d'A4 ne change ; hors règle de gain et critères du lancement final.
1. **Question** : à poids fixés, l'affectation de ϑ dans la précision prédictive c − ϑ change-t-elle les métriques ?
2. **Poids** : points sauvegardés `results/ckpt/k4_*.pt` des 45 runs d'A4.
3. **Prédictif** : linéarisé comme en version 1 (§ 4, A1 point 6) : logits ~ N(f(θ), s² J Σ Jᵀ), Σ = 1/(c − ϑ), 100 tirages, s² puis T réglés sur val-cal OBQA, séparément pour chaque point et chaque variante.
4. **Variantes de ϑ dans Σ** (poids inchangés) : **appris** ; **mélangé dans chaque tenseur** (permutation des ϑ à l'intérieur de chaque tenseur) ; **mélangé entre tenseurs** (permutation des ϑ sur les 540 672 coordonnées : défait à la fois les différences entre tenseurs et à l'intérieur). Après permutation, ϑ_i = min(ϑ_i, c_i · max_j(ϑ_j / c_j)), le maximum étant pris sur l'ensemble permuté (règle d'A3 point 2). Une permutation par point, graine 5000 + graine du run (dans les tenseurs) et 6000 + graine du run (entre tenseurs).
5. **Ensemble principal** : les 9 runs ϑ appris au lr 0,03 (lr retenu par val-cal en A4). Les 36 autres sont rapportés sans compter : ϑ appris aux lr 0,003 et 0,01 (mêmes trois variantes) ; runs entraînés avec ϑ mélangé ou constant (leur propre ϑ sauvegardé seulement).
6. **Métriques** : NLL OBQA, NLL décalée, AURC max-softmax, AUROC hors domaine, ECE OBQA (val-éval), médiane de ϑ/c de la variante, part de coordonnées avec u > 1 (propriété des poids, reprise d'A4). Pour information, non comptés : AURC du score de pire cas, MAP + T des mêmes poids, différences appariées graine par graine.
7. **Critère** : ϑ est « informatif dans la variance » si, à κ = 0,03 ou κ = 0,01, ϑ appris bat ϑ mélangé (dans un tenseur ou entre tenseurs) d'au moins 1 écart type (écart ≥ max des deux écarts types sur les 3 graines, ddof = 1, § 9) sur NLL OBQA, AURC max-softmax ou AUROC hors domaine. κ = 0,003 exclu (saturé). Sinon : « non informatif sur la plage testée ». 12 comparaisons avec 3 graines : un franchissement isolé peut venir du hasard.
8. **Connu avant de lancer** : (a) les variantes partagent les mêmes poids, mais l'écart type du seuil contient la variabilité d'entraînement entre graines : le seuil est exigeant pour un effet apparié ; (b) ϑ/c ne dépasse pas la valeur à gradient nul (0,42 à κ = 0,03 ; 0,24 à κ = 0,01) : ϑ ne peut changer la variance d'une coordonnée que d'un facteur 1,72 au plus (1,31 à κ = 0,01).
9. **Durée** : environ 60 s par point attendu ; au-delà de 3 fois, arrêt, journalisation et passage au suivant. Un seul processus lourd à la fois. Sorties dans `results/kappa_pred/` ; section ajoutée à la fin de `RESULTS_KAPPA.md`.

### A6 — 2026-12-04, diagnostic après coup d'A5, descriptif, écrit avant les mesures
Demandé après les résultats d'A5. **Aucun critère ; le verdict d'A5 ne change pas.** Aucun réentraînement.
1. **Question** : de combien le mélange de ϑ change-t-il la variance prédictive, et les probabilités qui en sortent ?
2. **Points** : les 9 points principaux d'A5 (ϑ appris, lr 0,03, κ = 0,03, 0,01, 0,003), mêmes trois variantes et mêmes permutations ; val-éval des quatre jeux.
3. **Couple (s², T)** : celui retenu en A5 par la variante « appris » du point, appliqué à toutes les variantes (ni sauts de grille, ni nouveau réglage).
4. **Variance** : pour chaque exemple et chaque différence de logits, rapport diag(J Σ_mélangé Jᵀ) / diag(J Σ_appris Jᵀ) : médiane (changement d'échelle commun, que s² pourrait absorber), 5e et 95e centiles du rapport divisé par sa médiane, plus grand écart à 1.
5. **Probabilités** : distance en variation totale par exemple (moyenne, maximum) entre mélangé et appris, avec les mêmes tirages. Deux repères : (a) appris contre les mêmes logits sans variance (s² = 0, même T) ; (b) appris contre appris avec une autre graine de tirage (bruit de Monte-Carlo des 100 tirages).
6. **Métriques à (s², T) fixés** : NLL OBQA, AURC max-softmax, AUROC hors domaine : différence appris moins mélangé, et les mêmes repères (a) et (b).
7. **Contrôle** : la NLL OBQA recalculée de chaque variante à son propre couple (s², T) d'A5 doit redonner celle d'A5. Sorties dans `results/kappa_pred/cov/` ; section ajoutée à la fin de `RESULTS_KAPPA.md`.
8. **Ajout après le premier point mesuré** (`k4_k0.03_lr0.03_s2`, contrôle exact) : le bruit de Monte-Carlo des 100 tirages (repère b) y est du même ordre que l'effet de la variance (repère a). Les points 5 et 6 sont donc aussi calculés avec **2000 tirages** pour les deux côtés de chaque comparaison, au même (s², T). La première sortie, à 100 tirages seulement, est gardée dans `results/discarded/a6_sans_2000_tirages/` et le point est relancé.
