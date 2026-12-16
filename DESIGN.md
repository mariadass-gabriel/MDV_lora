# DESIGN : protocole et méthode

## Ressources (lecture seule)
- `ressources/singh_paper/main.tex` : source LaTeX de Singh et al. (Algorithme 1 de uCBOpt et uCBOpt-adapt).
- `ressources/rapport/report.tex` : rapport de stage (formules de D, forme fermée de ϑ, point fixe de Picard, cap bilatéral, résultats LeNet-5). Chercher avec grep, ne pas lire en entier.
- `ressources/MDV_reprod/` : code de uCBOpt, uCBOpt-adapt, IVON, AdamW sur LeNet-5 (`src/optimizers.py`).
- `ressources/MDV_spread/` : code de CBOptIso, CBOptDiag (uCBOpt-diag), CBOptLRD, CBOptBlock, SAM (`src/optimizers.py`), résultats `results/spread_*.csv`.
- `ressources/paper_old/refs.bib` : bibliographie de l'ancien brouillon, à réutiliser pour les références. Le texte de l'ancien brouillon n'est pas fourni et est obsolète.
Le code officiel des auteurs n'est pas dans ce dossier : `MDV_reprod` est une réimplémentation à vérifier contre l'Algorithme 1.

## Cadre expérimental
- Modèle : Qwen2.5 0,5B, LoRA rang 8 sur q et v, sortie = logits des réponses possibles.
- Données (déjà téléchargées en local dans `data/` par `setup.sh`, chargement hors ligne avec `datasets.load_from_disk`) : fine-tuning sur OBQA ; décalage faible ARC-E, ARC-C ; décalage fort sujets MMLU ; en domaine WG-S, BoolQ. Régime à peu de données : 500 à 2 000 exemples.
- Concurrents : AdamW+T, IVON-LoRA (dépôt team-approx-bayes/ivon-lora, `ivon-opt`), Laplace-LoRA (si trop lourd sur MPS, Laplace diagonal post-hoc, à déclarer).
- Famille uCBOpt, pour montrer ce que D change : uCBOpt et uCBOpt-adapt (implémentation dans `ressources/MDV_reprod/src/optimizers.py`, à vérifier contre l'Algorithme 1 dans `ressources/singh_paper/main.tex`) et uCBOpt-diag du rapport (`ressources/MDV_spread/src/optimizers.py` : point fixe de Picard avec cap bilatéral). Lire ce code avant d'écrire le sien, le tester sur un petit modèle, ne pas le copier sans test. Limite connue : le cas s = −1 n'a jamais été exercé et CBOptIso n'a pas de garde de faisabilité.
- Température T réglée sur la validation pour toutes les méthodes, mêmes graines.

## Méthode D (uCBOpt-SC)
États m, h, q. g' = m̂ + δθ ; c = h + δ ; γ = √q + eps.
ϑ₊ = (γ/(2√κ) + √(c + γ²/(4κ)))², ϑ = c²/ϑ₊, r = √(κ ϑ₊)/c, θ ← θ − ρ (g'/γ) r.
Protections : eps sur γ, écrêtage g'/γ à ±5, norme globale 1, plafond de pas par tenseur. Tests unitaires : 0 < ϑ < c, aucun NaN.
Réglages : κ sur grille basse (le jouet sature dès κ ≥ 1), h0 entre 3e-4 et 1e-3, warmup puis cosinus.
Prédiction : prédictif linéarisé avec échelle globale de variance réglée sur la validation, puis T. Repli : 10 échantillons.

## Options à départager sur LoRA (ordre de départ)
Courbure : h = moyenne de g² puis type IVON. Précision : forme fermée puis sécante. κ : global puis par facteur A/B. Schedule : warmup + cosinus puis linéaire. Écartées : pas de Picard du rapport et plafond ε du rapport (ϑ colle au plafond).

## Terrain 1 : calibration et robustesse
Métriques : NLL, ECE, Brier, AUROC hors domaine, AURC (score de pire cas : marge moins un écart type de marge, et max-softmax), NLL après quantification à 4 bits des poids LoRA, coût (gradients, mémoire, temps), sensibilité à κ et ρ.
Diagnostics : distribution de ϑ/c par couche (médiane, 5 %, 95 %) pendant l'entraînement ; ablation ϑ mélangé et ϑ constant par couche. Une méthode dont plus de la moitié des coordonnées sortent de [0,1 ; 0,9] est déclarée saturée. Pour uCBOpt-diag, ablation cap seul contre point fixe : le rapport a montré sur LeNet-5 que le cap porte l'effet (actif sur 87 à 91 % des coordonnées), à vérifier sur LoRA.

## Terrain 2 : fusion et apprentissage séquentiel
Trois tâches (par exemple OBQA, BoolQ, WG), un LoRA par tâche depuis la même base.
- Fusion : moyenne uniforme, Fisher post-hoc (256 exemples), second moment c (type OTA), ϑ, √ϑ (fusion min possibiliste), TIES, ϑ mélangé.
- Séquentiel : après la tâche A, entraîner sur B avec pénalité λ Σ ω_i (θ_i − θ_A,i)², ω ∈ {aucune, uniforme, ϑ, √ϑ, c, EWC/Fisher, ϑ mélangé}, λ réglé sur la validation.
- Métriques : NLL et exactitude moyennes sur toutes les tâches, oubli de A, AURC sur A après B, coût.

## Règle de gain (secondaire au critère de publication)
Gain : meilleur que la meilleure de AdamW+T et IVON-LoRA d'au moins 1 écart type sur au moins 2 critères parmi AURC, AUROC hors domaine, NLL en décalage, quantification 4 bits ; ou sur la frontière coût / qualité. Condition : NLL de test pas pire qu'AdamW+T. Laplace-LoRA est rapportée comme référence même si elle reste devant. Publication : comparaison complète, ablations et coût rapportés quel que soit le gain.
