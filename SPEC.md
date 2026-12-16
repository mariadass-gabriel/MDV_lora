# SPEC : uCBOpt-SC pour LoRA sur LLM

## Objectif
Produire les résultats d'un papier de workshop pour ingénieurs IA LLM : fine-tuning LoRA avec incertitude, à coût d'un seul entraînement, méthode uCBOpt-SC (famille uCBOpt de Singh et al., arXiv 2511.21223, transposée aux LLM). Le papier doit tenir quel que soit le résultat (étude empirique avec ablations), et un gain net renforce la version longue.

Le protocole, la méthode D et la règle de gain sont dans `DESIGN.md`.

## Critères de réussite
- Une comparaison complète, préinscrite et reproductible : AdamW+T, IVON-LoRA, Laplace (ou Laplace diagonal), uCBOpt et uCBOpt-adapt, uCBOpt-diag, D, avec NLL, ECE, AURC, AUROC hors domaine, NLL après quantification 4 bits, coût, et ablations de ϑ (mélangé, constant).
- Version 1 : `RESULTS_V1.md` complet. Lancement final : confirmation sur au moins 3 graines (100 à 102), hyperparamètres figés avant.
- Tests unitaires de D verts : 0 < ϑ < c, aucun NaN, protections actives.
- Chaque chiffre de `RESULTS.md` vient d'un fichier de `results/` et se refait avec une commande de `README.md`.
- La règle de gain de `DESIGN.md` est appliquée telle qu'écrite, y compris si le résultat est négatif.

## Hors périmètre
Texte du papier, SAM, autres modèles que Qwen2.5 0,5B et 1,5B, autres jeux de données que ceux de `DESIGN.md`, modèles plus gros, toute modification de la règle de gain après les premiers résultats.

## Critères d'arrêt chiffrés
- Run dépassant 2 fois son temps prévu, ou mémoire pic au-dessus de 16 Go : l'arrêter, réduire la taille, noter dans `DECISIONS.md`.
- Plus de la moitié des coordonnées de ϑ/c hors de [0,1 ; 0,9] : la variante est déclarée saturée et écartée.
- NaN persistant après 2 corrections : écarter la variante, noter dans `A_FAIRE.md`.
- 1,5B : seulement en fin de version 2, s'il reste du temps. Les ajouts de la version 3 : seulement sur demande.

## Trois lancements
Les versions 1 et 2 ont le même contenu (DESIGN.md en entier : terrain 1, terrain 2, famille uCBOpt, ablations). Elles ne diffèrent que par les tailles et le statut des données.
- Version 1 (réduite, recherche) : petites tailles, validation seulement, test non utilisé. Phases 1 à 6, arrêt à `RESULTS_V1.md`.
- Version 2 (finale, publiable) : tailles finales, confirmation une seule fois, test et décalage. Phases 7 et 8, seulement avec le prompt final.
- Version 3 (extension optionnelle) : ajouts hors du cœur du papier, seulement avec le prompt d'extension : baseline SAM-LoRA, Laplace-LoRA complet (KFAC), abstention par génération (« je ne sais pas »), famille uCBOpt au 1,5B. Phase 9.
Sans le prompt correspondant, ne pas commencer la version suivante.

## Tailles
- Version 1 : Qwen2.5 0,5B, environ 200 à 500 exemples, séquences courtes, graines 0 à 2 (ou 0 à 1), grilles courtes d'hyperparamètres.
- Version 2 : Qwen2.5 0,5B, 2 000 exemples, graines 100 à 102 minimum (jusqu'à 104), hyperparamètres figés par la version 1. Puis Qwen2.5 1,5B pour AdamW+T, IVON-LoRA et D seulement, 3 graines, en dernière priorité de la version 2.
Claude Code ajuste ces tailles d'après les mesures de temps et de mémoire, et le consigne dans `DECISIONS.md`.

## Phases
Dans l'ordre. Si le temps manque, abandonner les dernières de la version en cours, jamais les premières. Aucune durée n'est imposée : le budget d'une version est une nuit, pouvant déborder sur la matinée.
1. Squelette, git, `PREREGISTRATION.md` (DESIGN, seuils, graines, tailles, critères de la version 1 et du lancement final), vérification de l'environnement et des données locales.
2. Pilote : 0,5B, environ 200 exemples, 1 graine, graines 900 à 902 jamais réutilisées, chaîne complète de bout en bout. Résultats dans `results/pilot/`, non citables, aucun choix d'hyperparamètre dessus.
3. Rapport de fin de première tranche dans `PROGRESS.md` : ce qui tourne, preuves (commandes et sorties), temps par pas mesuré, mémoire pic, tailles fixées pour la suite.
4. Implémentation de D et tests unitaires, baselines (AdamW+T, IVON-LoRA, Laplace ou Laplace diagonal), famille uCBOpt (uCBOpt, uCBOpt-adapt, uCBOpt-diag).
5. Version 1 : terrain 1 (sélection des options, ablations de ϑ, diagnostic ϑ/c, sensibilité à κ et ρ) puis terrain 2 (fusion, apprentissage séquentiel, 2 tâches), aux petites tailles, validation seulement.
6. `RESULTS_V1.md` : tableaux de validation, tableau des critères pour le lancement final (ci-dessous), durée réelle estimée de la version 2 avec les tailles proposées. Revue du sous-agent `relecteur`, écarts corrigés. Arrêt de la version 1.
7. Version 2 : terrain 1 puis terrain 2 aux tailles finales, confirmation une seule fois, hyperparamètres de la version 1 figés ; puis le 1,5B (trois méthodes) s'il reste du temps.
8. Ablations finales, diagnostics, tableaux, figures, revue du sous-agent `relecteur` contre `SPEC.md`, `DESIGN.md` et `PREREGISTRATION.md`, écarts corrigés, puis `RESULTS.md` et `README.md`. Arrêt de la version 2.
9. Version 3 : les ajouts listés plus haut, avec les mêmes graines de confirmation et les hyperparamètres figés. Résultats ajoutés à `RESULTS.md` dans une section « Extension ».

## Critères pour lancer le final (tableau dans RESULTS_V1.md)
Calculés sur la validation, graines 0 à 2, fixés dans `PREREGISTRATION.md` avant tout run. La décision reste à l'utilisateur.
- Pipeline stable : aucun NaN, ϑ/c non saturé, tests verts, temps par pas compatible avec la durée estimée.
- Signal de gain : D meilleur que le maximum de AdamW+T et IVON-LoRA d'au moins 1 écart type sur au moins un critère (AURC pire cas, AUROC hors domaine, NLL décalé, quantification 4 bits), avec un NLL de validation pas pire qu'AdamW+T.
- Information de ϑ : D meilleur que ϑ mélangé ou constant d'au moins 1 écart type sur un critère ; en fusion ou en apprentissage séquentiel, ϑ ou √ϑ meilleur que ϑ mélangé d'au moins 1 écart type.
Si le signal de gain manque, le lancement final reste possible pour une étude empirique avec résultat négatif, mais avec un budget réduit : le tableau le dit.

## Livrables
`RESULTS_V1.md` (version 1), `RESULTS.md` (lancement final : tableaux, ce qui est fini, ce qui manque), `README.md` (relancer chaque tableau), `figures/`, `results/`, code et configs conservés, `DECISIONS.md` et `A_FAIRE.md` à jour.
