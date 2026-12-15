# Pistes d'amélioration de la recherche, chiffrées sur Stockfish (08–15/12/2026)

## Méthode

Pour chaque mécanisme de Stockfish (build `sf-abl`, évaluation et réseau v7 identiques à Alcyon),
on le **coupe** par un interrupteur et on joue des matchs **à nœuds fixes** (1 000 parties,
fastchess `nodes=N`, 1 thread, 16 Mo de hash) : Stockfish ablaté contre Stockfish complet.
Le chiffre est la **perte en Elo** quand on retire le mécanisme (négatif = le mécanisme aide).
Les effets se recouvrent : les chiffres ne s'additionnent pas. Marge d'erreur environ ±13 Elo à
30 000 nœuds, ±12 à 100 000 : en dessous de 15 Elo en valeur absolue, c'est du bruit.

Résultats bruts : `abl_results.txt` (30 000 nœuds, puis 100 000 pour les plus gros effets).

## Classement des mécanismes (Elo perdu quand on les retire)

| Mécanisme (interrupteur) | 30 000 nœuds | 100 000 nœuds | État dans Alcyon |
|---|---|---|---|
| Qsearch Stockfish (`qsimple`) | −57,5 | −59,6 | **Fait** : `qs_soft` + `qs_ttval`, SPRT +9,8 Elo en temps réel |
| Fail-soft du RFP (`rfpsoft`) | −45,8 | −40,8 | Essayé : `rfp_soft=1` −63, `=2` −33 (incomplet) ; à reprendre avec mélange réglable |
| Termes ttPv du LMR (`lmr_ttpv`) | −51,5 | −32,4 | **En cours** : options `lmr_ttpv_*`, branche `sf14-lmrttpv` |
| Bonus du coup précédent après fail-low (`priorbonus`) | −22,3 | −39,4 | À faire |
| Historiques de correction supplémentaires (`corrhist_extra`) | −27,2 | −33,5 | À faire |
| Extensions double / triple (`doubleext`) | −31,7 | −23,7 | À faire |
| Écart d'évaluation (`evaldiff`) | −25,1 | −25,8 | À faire |
| SEE sur les captures (`seecapt`) | −22,3 | −13,2 | À faire |

## Mécanismes mesurés sans effet net (dans le bruit)

À 30 000 nœuds : historique des pions −4,2 ; `lowply` +3,1 ; historique du coup TT +7,6 ;
historique de suite profond +8,3 ; historique simplifié −15,3 ; historique « cut only » +1,0 ;
`posthist` +6,3 ; `lmr_cutoffcnt` −11,1 ; `lmr_rootdelta` +17,4 ; `lmr_movecount` +8,0 ;
`lmr_allnode` −4,5 ; `lmr_ttmove` −9,0 ; petit ProbCut −1,0 ; `futcapt` −0,7 ; `hindsight` −5,6 ;
`alpharaise` +9,4 ; `failhighblend` −2,1 ; `mpcheck` +1,7 ; `mpthreat` −12,2.
Deux lignes à interpréter avec prudence (d'après leur nom) : `PRUNE_noimp` −139,4 et
`ALC27_vs_full` −311,1 (tous les mécanismes coupés, contre Stockfish complet) /
`ALC27_vs_alc` −74,8 (contre Alcyon, tune 4).

## Sous-ablation de la qsearch (30 000 nœuds / 100 000 nœuds)

`qs_ttcut` −16,0 / +0,7 ; `qs_fut` −8,3 / −1,0 ; `qs_see` −10,8 / −8,3 ; `qs_failhard`
+0,7 / −7,6 ; `qs_ttval` −6,3 / −10,1 ; version « à la Alcyon » (`alcyonlike`) −84,3 / −66,1.
Aucun sous-composant ne ressort seul : c'est l'ensemble de la qsearch Stockfish qui compte.

## Ports déjà mesurés dans Alcyon (Alcyon contre Alcyon, nœuds fixes)

30 000 nœuds, 1 000 parties sauf mention : `qs_fut` −9,4 ; `qs_fut`+`qs_see` −5,6 ; `qs_soft`
+5,6 ; `qs_ttval` +17,7 ; les quatre +23,3. Deux options seules (2 000 parties) :
`qs_soft`+`qs_ttval` +30,1 ± 9 à 30 000 nœuds, +21,2 ± 8 à 100 000 ; les quatre à 100 000 : +16,2.
**SPRT 16 en temps réel** (OpenBench, 10 s + 0,1 s, tune 4 des deux côtés) : `qs_soft`+`qs_ttval`
passent, environ +9,8 Elo sur 7 340 parties. Les gains à nœuds fixes ne se transposent donc pas
tels quels en temps réel (coût par nœud, nœuds par seconde).
RFP (30 000 nœuds, base avec qsearch) : `rfp_soft=1` −63,2 ± 8,8 ; `rfp_soft=2` −33 ± 22 (412
parties seulement) ; `rfp_nottpv` −2,6 ± 9 (2 000 parties).

## Prochain chantier : termes ttPv du LMR

Stockfish 19 (en 1/1024 ply, nœud ttPv) : `+929` à la réduction avant l'élagage ; puis
`−3023 −1004·PV −885·(valeurTT > alpha) −(816 + 940·cut)·(profondeurTT ≥ depth)`. La profondeur
finale est plafonnée à `newDepth + 2` (`+1` pour un nœud PV). Alcyon n'avait que
`−TtPvLmr` (826). Options ajoutées (défaut 0 = inchangé) : `lmr_ttpv_pv`, `lmr_ttpv_above`,
`lmr_ttpv_deep`, `lmr_ttpv_deepcut`, `lmr_ttpv_add`. Il reste à mesurer chaque terme, puis à
les régler par SPSA : les échelles de Stockfish ne sont pas celles d'Alcyon.

## Autre chantier hors liste : gestion du temps avec incrément

Analyse d'une partie 60+1 sur Lichess : l'horloge reste figée vers 44 s, le moteur dépense
l'incrément à chaque coup et garde environ les trois quarts de la pendule jamais utilisée
(budget ≈ 0,5 × facteur × ((horloge − 2,1 s)/28 + 0,5 × incrément)). Le SPSA actuel à
10 s + 0,1 s ne voit pas ce palier. Le défaut du pondering (limite souple appliquée pendant
le ponder) est corrigé sur la branche `sf14-ponder`.
