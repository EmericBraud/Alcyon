#pragma once

#ifdef SPSA_TUNING
#define PARAM_SPECIFIER inline
#else
#define PARAM_SPECIFIER constexpr
#endif

namespace engine_constants
{
    namespace eval
    {
        constexpr int MateScore = 10000;
        constexpr int TacticalScore = 8500; // Move scoring
        constexpr int Inf = 10000;
        constexpr int SyzygyScore = 9000;
        constexpr int SyzygyMaxPieces = 5;
    }
#ifdef NNUE_EVAL
    // Search parameters tuned for the NNUE evaluation
    namespace search
    {
        constexpr int MaxDepth = 64;

        // Extension d'echec (+1 ply) : 1 = active, 0 = aucune (Stockfish s'en
        // passe et s'appuie sur l'extension singuliere). Plafonnee a
        // ply < 2 * root_depth dans tous les cas (negamax.cpp).
        PARAM_SPECIFIER int CheckExtension = 0;
        // Affinage de l'eval d'elagage par la TT (docs/signal-entier.md) : 1 =
        // le score d'une entree TT (meme trop peu profonde) remplace l'eval
        // statique dans razoring / RFP / futility quand sa borne est
        // compatible (borne basse et score > eval, borne haute et score <
        // eval, exacte). 0 = comportement d'origine.
        // Masque : 1 razoring, 2 RFP, 4 futility. Valide : razoring seul
        // (+10.2 +- 10.6, 1 500 parties, docs/signal-entier.md) ; RFP (-9) et
        // futility (-1) restent eteints.
        PARAM_SPECIFIER int TtEvalRefine = 1;
        // N'utiliser l'entree TT que si sa profondeur >= depth - gap.
        PARAM_SPECIFIER int TtEvalDepthGap = 99;
        // 1 = pas de NMP quand la TT (profondeur >= depth - 3) donne une borne
        // haute < beta : le null move ne peut pas passer.
        // Valide avec gap 99 (toute profondeur) : +24.4 +- 17.1 sur 500 parties
        // (5+0.05, UHO). Gap 3 : +24.2 +- 24.4 sur 216.
        PARAM_SPECIFIER int TtNmpSkip = 1;
        // 1 = eval statique brute memorisee en TT et relue au lieu de
        // recalculer le reseau.
        PARAM_SPECIFIER int TtEvalCache = 1;
        // 1 = on stocke le meilleur coup en TT meme sur fail-low (comportement historique), 0 = non (comme Stockfish).
        PARAM_SPECIFIER int TtFailLowMove = 1;
        // 1 = `improving` calcule comme Stockfish : eval forcee a chaque noeud hors echec, repli sur ply-4, faux en echec. 0 = ancien comportement (vrai par defaut quand l'eval manque). Defaut : 1.
        PARAM_SPECIFIER int ImprovingFull = 1;
        // Qsearch facon Stockfish (tous a 0 = ancien comportement) : qs_fut = pruning par futilite + moveCount>2 + SEE(alpha-base),
        // qs_see = SEE >= seuil sur toutes les captures, qs_soft = retours fail-soft (melange avec beta), qs_ttval = valeur TT comme stand-pat.
        PARAM_SPECIFIER int QsFut = 0;
        PARAM_SPECIFIER int QsFutMargin = 115;
        PARAM_SPECIFIER int QsSee = 0;
        PARAM_SPECIFIER int QsSeeThr = -28;
        PARAM_SPECIFIER int QsSoft = 1;
        PARAM_SPECIFIER int QsTtVal = 1;
        // RFP : 0 = fail-hard (beta), 1 = rend static_eval, 2 = (static_eval+beta)/2. RfpNoTtPv=1 : pas de RFP si le noeud est ttPv.
        PARAM_SPECIFIER int RfpSoft = 0;
        PARAM_SPECIFIER int RfpNoTtPv = 0;
        // 1 = mise a jour de l'accumulateur fusionnee (un seul passage par coup).
        PARAM_SPECIFIER int FusedAccUpdate = 1;
        // 1 = premiere couche dense creuse (entrees nulles sautees).
        PARAM_SPECIFIER int SparseL1 = 1;
        PARAM_SPECIFIER int RefreshCache = 1;
        // Echelle de l'eval NNUE en pourcents (reseau complet et tete PSQT).
        // v7 evalue ~18 % plus bas que v5, pour qui les marges ont ete reglees.
        PARAM_SPECIFIER int EvalScale = 100;
        PARAM_SPECIFIER int TtNmpGap = 99;
        // Ajustement LMR par borne TT (masque) : 1 +1 si borne haute <= alpha,
        // 2 +1 si borne basse >= beta, 4 -1 si borne basse >= beta.
        PARAM_SPECIFIER int TtLmrBound = 0;
        // Historiques conserves d'un coup a l'autre : chaque "go" recree ses
        // workers, dont le constructeur vide les historiques. Recharges divises
        // par 2^PersistHistoryShift (vieillissement) ; effaces par ucinewgame.
        PARAM_SPECIFIER int PersistHistory = 1;
        PARAM_SPECIFIER int PersistHistoryShift = 1;
        // Correction history : table par structure de pions de l'ecart moyen
        // (score de recherche - eval statique), ajoutee a l'eval statique des
        // noeuds et du stand pat. Poids de mise a jour min(depth + 1, 16) / 256 ;
        // correction bornee a +-CorrHistMax cp. Conservee avec PersistHistory.
        PARAM_SPECIFIER int CorrHist = 1;
        PARAM_SPECIFIER int CorrHistMax = 100;
        // Mecanismes de Stockfish 14 (search.cpp du tag sf_14), valeurs de
        // depart reprises de SF14 et ramenees a nos echelles ; a regler par SPSA.
        namespace sf14
        {
            // ttPv : la position est ou a ete sur la PV (bit dans la TT).
            // LMR : -TtPvLmr/1024 ply si ttPv ; NMP : marge + TtPvNmp si ttPv.
            PARAM_SPECIFIER int TtPv = 1;
            PARAM_SPECIFIER int TtPvLmr = 826;
            // Termes ttPv du LMR de Stockfish (1/1024 ply, 0 = inactif) : en plus de
            // TtPvLmr, -LmrTtPvPv si noeud PV, -LmrTtPvAbove si la valeur TT > alpha,
            // -(LmrTtPvDeep + cut * LmrTtPvDeepCut) si la profondeur TT >= depth ;
            // +LmrTtPvAdd si ttPv (le terme de reduction de SF). SF : 1004/885/816/940/929.
            PARAM_SPECIFIER int LmrTtPvPv = 0;
            PARAM_SPECIFIER int LmrTtPvAbove = 0;
            PARAM_SPECIFIER int LmrTtPvDeep = 0;
            PARAM_SPECIFIER int LmrTtPvDeepCut = 0;
            PARAM_SPECIFIER int LmrTtPvAdd = 0;
            PARAM_SPECIFIER int TtPvNmp = 138;
            // Historiques de suite aux plies 4 et 6 (meme table que le ply 2).
            PARAM_SPECIFIER int ContHist46 = 1;
            // ProbCut : captures dont la SEE passe probCutBeta - eval, quiescence
            // puis recherche a depth - ProbCutReduce contre
            // probCutBeta = beta + ProbCutMargin - ProbCutImproving * improving.
            PARAM_SPECIFIER int ProbCut = 1;
            PARAM_SPECIFIER int ProbCutMinDepth = 5;
            PARAM_SPECIFIER int ProbCutReduce = 4;
            PARAM_SPECIFIER int ProbCutMargin = 138;
            PARAM_SPECIFIER int ProbCutImproving = 52;
            // LMR : +TtCaptureLmr/1024 ply pour un coup calme si le coup TT est une capture.
            PARAM_SPECIFIER int TtCaptureLmr = 830;
            // NMP seulement si le statScore du coup parent est < NmpStatMax
            // (SF14 : 23767 a son echelle, HistMax 4096 ici contre ~14000).
            PARAM_SPECIFIER int NmpStat = 1;
            PARAM_SPECIFIER int NmpStatMax = 9607;
            // Racine : apres un fail-high, re-recherche a depth - failedHighCnt ;
            // fenetre de depart AspBase + score^2 / AspDiv, elargie de
            // delta / 4 + AspGrowAdd, beta ramene au milieu sur un fail-low.
            PARAM_SPECIFIER int FailedHighCnt = 1;
            PARAM_SPECIFIER int AspSf = 1;
            PARAM_SPECIFIER int AspBase = 32;
            PARAM_SPECIFIER int AspDiv = 5641;
            PARAM_SPECIFIER int AspGrowAdd = 6;
        }
        namespace aspiration
        {
            PARAM_SPECIFIER int EnableDepth = 5;
            PARAM_SPECIFIER int MidDepth = 8;
            PARAM_SPECIFIER int HighDepth = 12;

            PARAM_SPECIFIER int SmallDelta = 16;
            PARAM_SPECIFIER int MidDelta = 41;
            PARAM_SPECIFIER int HighDelta = 20;

            PARAM_SPECIFIER int WidenMinDelta = 50;
            PARAM_SPECIFIER int WidenMaxDelta = 2000;
            PARAM_SPECIFIER int MaxIterations = 4;
            PARAM_SPECIFIER int MateWindowMargin = 256;
        }

        namespace razoring
        {
            // Valeurs SPSA (tune 15, 128 000 parties a 10+0.10, elagage sur
            // le reseau complet). Le tuner a rouvert le razoring que la
            // calibration avait neutralise, mais peu profond (1.73 -> 2),
            // comme Stockfish.
            PARAM_SPECIFIER int MaxDepth = 2;
            PARAM_SPECIFIER int MarginDepthFactor = 106;
            PARAM_SPECIFIER int MarginConst = 134;
        }
        namespace reverse_futility_pruning
        {
            // Valeurs SPSA (tune 15). Le +250 que la calibration avait
            // ajoute a MarginConst pour compenser le biais de la tete PSQT
            // est rejete : le tuner l'a pousse jusqu'a son plancher (0) et a
            // repris la pente a la place (73 -> 85). La marge du RFP est donc
            // purement proportionnelle a la profondeur.
            PARAM_SPECIFIER int MaxDepth = 6;
            PARAM_SPECIFIER int MarginDepthFactor = 47;
            PARAM_SPECIFIER int MarginConst = -20;
            // Nombre de plys de marge retires quand la position s'ameliore
            // (Stockfish : "depth - improving"). 0 restaure exactement le
            // comportement d'avant improving, donc le SPSA peut l'eteindre.
            PARAM_SPECIFIER int ImprovingDepthBonus = 0;
        }
        namespace internal_iterative_reduction
        {
            // De combien de plys on retire. Stockfish code 1 en dur ; on le
            // rend tunable parce que notre IIR n'a pas sa condition
            // !followPV, donc son optimum n'est pas forcement le sien. C'est
            // l'un des trois leviers qui expriment "pas de coup TT => cherche
            // moins" : ce seuil, cette reduction, et NoTTMoveBonus cote LMR.
            PARAM_SPECIFIER int Reduction = 2;
            // Profondeur minimale a partir de laquelle un noeud sans coup TT
            // perd un ply. Stockfish utilise 6, mais en restreignant aux
            // noeuds PV et cut ; on applique partout, donc l'optimum est
            // probablement plus haut. Au SPSA de le dire.
            PARAM_SPECIFIER int MinDepth = 5;
        }
        namespace null_move_pruning
        {
            PARAM_SPECIFIER int MinDepth = 3;
            PARAM_SPECIFIER int RConst = 4;
            PARAM_SPECIFIER int RDiv = 3;
            // Condition d'eval de Stockfish (search.cpp, etape 9) : null move
            // seulement si eval >= beta - EvalDepthFactor*depth
            // - EvalImproving*improving + EvalMargin, et (CutNodeOnly) dans un
            // noeud cut. EvalGate = 0 : pas de condition (comportement d'avant).
            // Constantes de Stockfish reprises telles quelles : l'eval NNUE
            // d'Alcyon est a la meme echelle (meme reseau, meme sortie brute).
            PARAM_SPECIFIER int EvalGate = 1;
            PARAM_SPECIFIER int CutNodeOnly = 1;
            PARAM_SPECIFIER int EvalMargin = 146;
            PARAM_SPECIFIER int EvalDepthFactor = 16;
            PARAM_SPECIFIER int EvalImproving = 60;
        }
        namespace futility_pruning
        {
            // Valeurs SPSA (tune 15). MarginConst passe sous zero : la marge
            // de la futility est elle aussi purement proportionnelle.
            PARAM_SPECIFIER int MaxDepth = 9;
            PARAM_SPECIFIER int MarginConst = -45;
            PARAM_SPECIFIER int MarginDepthFactor = 79;
            // Plys de marge AJOUTES quand la position s'ameliore -- la
            // futility echoue bas, donc improving la freine au lieu de
            // l'accelerer (voir should_futility_pruning). 0 = eteint.
            PARAM_SPECIFIER int ImprovingDepthBonus = 0;
        }
        namespace singular
        {
            PARAM_SPECIFIER int MinDepth = 8;
        }
        namespace null_move_reduction
        {
            PARAM_SPECIFIER int MaxDepth = 4;
            PARAM_SPECIFIER int MaxMovesConst = 11;
            PARAM_SPECIFIER int MaxMovesDepthSqFactor = 2;
            // Diviseur du nombre de coups tolere quand la position ne
            // s'ameliore pas (Stockfish divise par 2). 1 = eteint.
            PARAM_SPECIFIER int NotImprovingDiv = 3;
        }
        namespace late_move_reduction
        {
            // Reduction LMR supplementaire quand le noeud n'a pas de coup TT
            // (Stockfish, "Increase reduction if ttMove is not present",
            // r += 1127 soit ~1.1 ply). Defaut 0 : le mecanisme est ajoute
            // ETEINT, c'est au SPSA de decider s'il vaut mieux que l'IIR --
            // la LMR re-cherche en cas de doute, l'IIR non.
            PARAM_SPECIFIER int NoTTMoveBonus = 0;
            // Un noeud cut est CENSE couper vite : on attend l'echec des
            // coups tardifs, donc on les sonde moins profond. Stockfish en
            // fait un des termes les plus lourds de r (r += 2 * cutNode).
            PARAM_SPECIFIER int CutNodeBonus = 2;
            // Reduction supplementaire quand la position ne s'ameliore pas
            // (Stockfish : r += !improving). 0 = eteint.
            PARAM_SPECIFIER int NotImprovingBonus = 0;
            PARAM_SPECIFIER int MinDepth = 3;
            PARAM_SPECIFIER int MinMovesSearched = 5;
            PARAM_SPECIFIER int MaxDepthReduction = 1;

            PARAM_SPECIFIER double TableInitConst = 0.49;
            PARAM_SPECIFIER double TableInitDiv = 2.55;
        }

        // Echelle de l'ordonnancement des coups calmes. HistMax est a la fois
        // la borne des tables d'history et leur taux d'apprentissage (le pas
        // vaut bonus / HistMax) ; KillerScore et CounterScore se comparent
        // directement a une valeur d'history, donc les trois doivent etre
        // tunes ensemble -- borner l'history sans bouger les seuils change le
        // poids relatif des killers.
        namespace move_ordering
        {
            PARAM_SPECIFIER int HistMax = 4096;
            PARAM_SPECIFIER int KillerScore = 8000;
            PARAM_SPECIFIER int CounterScore = 7500;
        }

        namespace time
        {
            // Gestion du temps. Le moteur n'avait qu'UNE limite, donc il
            // demarrait des iterations qu'il ne pouvait pas finir, les
            // avortait et jetait leur travail.
            //
            // BaseDivisor : part de l'horloge restante allouee a ce coup.
            // IncrementFraction : part de l'increment ajoutee (en %).
            // HardFactor : la limite dure vaut ce multiple de la souple --
            //   elle n'autorise que de FINIR une iteration deja commencee.
            // HardClampPercent : et jamais plus que ce % de l'horloge, pour
            //   ne pas jouer toute sa pendule sur un coup.
            // StabilityFactor0..4 : la limite souple est etiree ou raccourcie
            //   selon la DUREE de stabilite du meilleur coup racine (voir
            //   plus bas, chiffres a l'appui).
            PARAM_SPECIFIER int BaseDivisor = 28;
            PARAM_SPECIFIER int IncrementFraction = 50;
            PARAM_SPECIFIER int HardFactor = 3;
            PARAM_SPECIFIER int HardClampPercent = 40;
            // Facteur applique a la limite souple selon la DUREE de stabilite
            // du meilleur coup racine, indexe par le nombre d'iterations
            // consecutives sans changement (>=4 -> derniere case).
            //
            // Mesure sur 300 positions / 2398 iterations, probabilite que le
            // coup change a l'iteration SUIVANTE :
            //   stable depuis 0 iter : 31,1 %   (n=469)
            //   stable depuis 1 iter : 28,4 %   (n=394)
            //   stable depuis 2 iter : 19,5 %   (n=302)
            //   stable depuis 3 iter : 16,3 %   (n=313)
            //   stable depuis 4+ iter:  9,8 %   (n=245)
            // Taux de base : 18,1 %. Soit un ecart de 3x, monotone -- la
            // DUREE de stabilite predit bien mieux que le simple booleen
            // "ca vient de changer", qui melangeait les cases 0 et 1 avec
            // tout le reste. Les facteurs suivent approximativement le
            // rapport de chaque case au taux de base.
            PARAM_SPECIFIER double StabilityFactor0 = 1.50;
            PARAM_SPECIFIER double StabilityFactor1 = 1.35;
            PARAM_SPECIFIER double StabilityFactor2 = 1.05;
            PARAM_SPECIFIER double StabilityFactor3 = 0.95;
            PARAM_SPECIFIER double StabilityFactor4 = 0.75;
            // On ne teste la limite souple qu'APRES une iteration terminee,
            // donc demarrer l'iteration suivante double a peu pres le temps
            // total (EBF mesure ~2,2). Il faut donc renoncer bien avant la
            // limite : a EBF 2, une iteration coute autant que toutes les
            // precedentes cumulees, donc si on a deja depense plus de la
            // moitie du budget elle ne rentrera pas.
            // Mesure sans ce garde-fou : 0,8-1,1 s consommees pour une
            // limite souple de 403 ms.
            PARAM_SPECIFIER int SoftStartPercent = 50;
            // Part des noeuds (cumulee sur les iterations) passee sous le
            // meilleur coup racine : facteur = (NodeBase - NodeSlope * part) / 100.
            // NodeSlope = 0 desactive le signal.
            PARAM_SPECIFIER int NodeBase = 150;
            PARAM_SPECIFIER int NodeSlope = 0;
            // Chute du score depuis l'iteration precedente (cp, > 0 = baisse) :
            // facteur = 1 + ScoreSlope * chute / 10000, borne [ScoreMin, ScoreMax] %.
            // ScoreSlope = 0 desactive le signal.
            // SF14 fallingEval : active (50 = +0,5 % du temps par cp de chute).
            PARAM_SPECIFIER int ScoreSlope = 50;
            PARAM_SPECIFIER int ScoreMin = 85;
            PARAM_SPECIFIER int ScoreMax = 150;
            // Facteur appris : (P(changement a l'iteration suivante) /
            // TmMlpRef pour mille)^(TmMlpGamma %), borne [TmMlpMin, TmMlpMax] %,
            // a la place de la table de stabilite. 0 = table.
            PARAM_SPECIFIER int TmMlp = 1;
            PARAM_SPECIFIER int TmMlpRef = 68;
            PARAM_SPECIFIER int TmMlpGamma = 140;
            PARAM_SPECIFIER int TmMlpMin = 50;
            PARAM_SPECIFIER int TmMlpMax = 200;
        }
        namespace see_pruning
        {
            PARAM_SPECIFIER int MaxDepth = 6;
            PARAM_SPECIFIER int ThresholdDepthFactor = 17;
        }
    }
#else
    // Search parameters tuned for the HCE evaluation
    namespace search
    {
        constexpr int MaxDepth = 64;

        // Extension d'echec (+1 ply) : 1 = active, 0 = aucune (Stockfish s'en
        // passe et s'appuie sur l'extension singuliere). Plafonnee a
        // ply < 2 * root_depth dans tous les cas (negamax.cpp).
        PARAM_SPECIFIER int CheckExtension = 0;
        // Historiques conserves d'un coup a l'autre : chaque "go" recree ses
        // workers, dont le constructeur vide les historiques. Recharges divises
        // par 2^PersistHistoryShift (vieillissement) ; effaces par ucinewgame.
        PARAM_SPECIFIER int PersistHistory = 1;
        PARAM_SPECIFIER int PersistHistoryShift = 1;
        // Correction history : table par structure de pions de l'ecart moyen
        // (score de recherche - eval statique), ajoutee a l'eval statique des
        // noeuds et du stand pat. Poids de mise a jour min(depth + 1, 16) / 256 ;
        // correction bornee a +-CorrHistMax cp. Conservee avec PersistHistory.
        PARAM_SPECIFIER int CorrHist = 1;
        PARAM_SPECIFIER int CorrHistMax = 100;
        // Mecanismes de Stockfish 14 (search.cpp du tag sf_14), valeurs de
        // depart reprises de SF14 et ramenees a nos echelles ; a regler par SPSA.
        namespace sf14
        {
            // ttPv : la position est ou a ete sur la PV (bit dans la TT).
            // LMR : -TtPvLmr/1024 ply si ttPv ; NMP : marge + TtPvNmp si ttPv.
            PARAM_SPECIFIER int TtPv = 1;
            PARAM_SPECIFIER int TtPvLmr = 1024;
            PARAM_SPECIFIER int TtPvNmp = 168;
            // Historiques de suite aux plies 4 et 6 (meme table que le ply 2).
            PARAM_SPECIFIER int ContHist46 = 1;
            // ProbCut : captures dont la SEE passe probCutBeta - eval, quiescence
            // puis recherche a depth - ProbCutReduce contre
            // probCutBeta = beta + ProbCutMargin - ProbCutImproving * improving.
            PARAM_SPECIFIER int ProbCut = 1;
            PARAM_SPECIFIER int ProbCutMinDepth = 5;
            PARAM_SPECIFIER int ProbCutReduce = 4;
            PARAM_SPECIFIER int ProbCutMargin = 209;
            PARAM_SPECIFIER int ProbCutImproving = 44;
            // LMR : +TtCaptureLmr/1024 ply pour un coup calme si le coup TT est une capture.
            PARAM_SPECIFIER int TtCaptureLmr = 1024;
            // NMP seulement si le statScore du coup parent est < NmpStatMax
            // (SF14 : 23767 a son echelle, HistMax 4096 ici contre ~14000).
            PARAM_SPECIFIER int NmpStat = 1;
            PARAM_SPECIFIER int NmpStatMax = 7000;
            // Racine : apres un fail-high, re-recherche a depth - failedHighCnt ;
            // fenetre de depart AspBase + score^2 / AspDiv, elargie de
            // delta / 4 + AspGrowAdd, beta ramene au milieu sur un fail-low.
            PARAM_SPECIFIER int FailedHighCnt = 1;
            PARAM_SPECIFIER int AspSf = 1;
            PARAM_SPECIFIER int AspBase = 17;
            PARAM_SPECIFIER int AspDiv = 16384;
            PARAM_SPECIFIER int AspGrowAdd = 5;
        }
        namespace aspiration
        {
            PARAM_SPECIFIER int EnableDepth = 5;
            PARAM_SPECIFIER int MidDepth = 8;
            PARAM_SPECIFIER int HighDepth = 12;

            PARAM_SPECIFIER int SmallDelta = 15;
            PARAM_SPECIFIER int MidDelta = 32;
            PARAM_SPECIFIER int HighDelta = 25;

            PARAM_SPECIFIER int WidenMinDelta = 50;
            PARAM_SPECIFIER int WidenMaxDelta = 2000;
            PARAM_SPECIFIER int MaxIterations = 5;
            PARAM_SPECIFIER int MateWindowMargin = 256;
        }

        namespace razoring
        {
            PARAM_SPECIFIER int MaxDepth = 3;
            PARAM_SPECIFIER int MarginDepthFactor = 100;
            PARAM_SPECIFIER int MarginConst = 0;
        }
        namespace reverse_futility_pruning
        {
            PARAM_SPECIFIER int MaxDepth = 7;
            PARAM_SPECIFIER int MarginDepthFactor = 57;
            PARAM_SPECIFIER int MarginConst = 55;
            // Nombre de plys de marge retires quand la position s'ameliore
            // (Stockfish : "depth - improving"). 0 restaure exactement le
            // comportement d'avant improving, donc le SPSA peut l'eteindre.
            PARAM_SPECIFIER int ImprovingDepthBonus = 1;
        }
        namespace internal_iterative_reduction
        {
            // De combien de plys on retire. Stockfish code 1 en dur ; on le
            // rend tunable parce que notre IIR n'a pas sa condition
            // !followPV, donc son optimum n'est pas forcement le sien. C'est
            // l'un des trois leviers qui expriment "pas de coup TT => cherche
            // moins" : ce seuil, cette reduction, et NoTTMoveBonus cote LMR.
            PARAM_SPECIFIER int Reduction = 1;
            // Profondeur minimale a partir de laquelle un noeud sans coup TT
            // perd un ply. Stockfish utilise 6, mais en restreignant aux
            // noeuds PV et cut ; on applique partout, donc l'optimum est
            // probablement plus haut. Au SPSA de le dire.
            PARAM_SPECIFIER int MinDepth = 6;
        }
        namespace null_move_pruning
        {
            PARAM_SPECIFIER int MinDepth = 2;
            PARAM_SPECIFIER int RConst = 3;
            PARAM_SPECIFIER int RDiv = 5;
            // Voir le bloc NNUE ; desactive pour l'eval HCE (echelle differente).
            PARAM_SPECIFIER int EvalGate = 0;
            PARAM_SPECIFIER int CutNodeOnly = 0;
            PARAM_SPECIFIER int EvalMargin = 365;
            PARAM_SPECIFIER int EvalDepthFactor = 13;
            PARAM_SPECIFIER int EvalImproving = 47;
        }
        namespace futility_pruning
        {
            PARAM_SPECIFIER int MaxDepth = 8;
            PARAM_SPECIFIER int MarginConst = 82;
            PARAM_SPECIFIER int MarginDepthFactor = 105;
            // Plys de marge AJOUTES quand la position s'ameliore -- la
            // futility echoue bas, donc improving la freine au lieu de
            // l'accelerer (voir should_futility_pruning). 0 = eteint.
            PARAM_SPECIFIER int ImprovingDepthBonus = 1;
        }
        namespace singular
        {
            PARAM_SPECIFIER int MinDepth = 8;
        }
        namespace null_move_reduction
        {
            PARAM_SPECIFIER int MaxDepth = 4;
            PARAM_SPECIFIER int MaxMovesConst = 8;
            PARAM_SPECIFIER int MaxMovesDepthSqFactor = 2;
            // Diviseur du nombre de coups tolere quand la position ne
            // s'ameliore pas (Stockfish divise par 2). 1 = eteint.
            PARAM_SPECIFIER int NotImprovingDiv = 2;
        }
        namespace late_move_reduction
        {
            // Reduction LMR supplementaire quand le noeud n'a pas de coup TT
            // (Stockfish, "Increase reduction if ttMove is not present",
            // r += 1127 soit ~1.1 ply). Defaut 0 : le mecanisme est ajoute
            // ETEINT, c'est au SPSA de decider s'il vaut mieux que l'IIR --
            // la LMR re-cherche en cas de doute, l'IIR non.
            PARAM_SPECIFIER int NoTTMoveBonus = 0;
            // Un noeud cut est CENSE couper vite : on attend l'echec des
            // coups tardifs, donc on les sonde moins profond. Stockfish en
            // fait un des termes les plus lourds de r (r += 2 * cutNode).
            PARAM_SPECIFIER int CutNodeBonus = 2;
            // Reduction supplementaire quand la position ne s'ameliore pas
            // (Stockfish : r += !improving). 0 = eteint.
            PARAM_SPECIFIER int NotImprovingBonus = 1;
            PARAM_SPECIFIER int MinDepth = 3;
            PARAM_SPECIFIER int MinMovesSearched = 5;
            PARAM_SPECIFIER int MaxDepthReduction = 2;

            PARAM_SPECIFIER double TableInitConst = 0.6295;
            PARAM_SPECIFIER double TableInitDiv = 2.3783;
        }

        // Echelle de l'ordonnancement des coups calmes. HistMax est a la fois
        // la borne des tables d'history et leur taux d'apprentissage (le pas
        // vaut bonus / HistMax) ; KillerScore et CounterScore se comparent
        // directement a une valeur d'history, donc les trois doivent etre
        // tunes ensemble -- borner l'history sans bouger les seuils change le
        // poids relatif des killers.
        namespace move_ordering
        {
            PARAM_SPECIFIER int HistMax = 4096;
            PARAM_SPECIFIER int KillerScore = 8000;
            PARAM_SPECIFIER int CounterScore = 7500;
        }

        namespace time
        {
            // Gestion du temps. Le moteur n'avait qu'UNE limite, donc il
            // demarrait des iterations qu'il ne pouvait pas finir, les
            // avortait et jetait leur travail.
            //
            // BaseDivisor : part de l'horloge restante allouee a ce coup.
            // IncrementFraction : part de l'increment ajoutee (en %).
            // HardFactor : la limite dure vaut ce multiple de la souple --
            //   elle n'autorise que de FINIR une iteration deja commencee.
            // HardClampPercent : et jamais plus que ce % de l'horloge, pour
            //   ne pas jouer toute sa pendule sur un coup.
            // StabilityFactor0..4 : la limite souple est etiree ou raccourcie
            //   selon la DUREE de stabilite du meilleur coup racine (voir
            //   plus bas, chiffres a l'appui).
            PARAM_SPECIFIER int BaseDivisor = 28;
            PARAM_SPECIFIER int IncrementFraction = 50;
            PARAM_SPECIFIER int HardFactor = 3;
            PARAM_SPECIFIER int HardClampPercent = 40;
            // Facteur applique a la limite souple selon la DUREE de stabilite
            // du meilleur coup racine, indexe par le nombre d'iterations
            // consecutives sans changement (>=4 -> derniere case).
            //
            // Mesure sur 300 positions / 2398 iterations, probabilite que le
            // coup change a l'iteration SUIVANTE :
            //   stable depuis 0 iter : 31,1 %   (n=469)
            //   stable depuis 1 iter : 28,4 %   (n=394)
            //   stable depuis 2 iter : 19,5 %   (n=302)
            //   stable depuis 3 iter : 16,3 %   (n=313)
            //   stable depuis 4+ iter:  9,8 %   (n=245)
            // Taux de base : 18,1 %. Soit un ecart de 3x, monotone -- la
            // DUREE de stabilite predit bien mieux que le simple booleen
            // "ca vient de changer", qui melangeait les cases 0 et 1 avec
            // tout le reste. Les facteurs suivent approximativement le
            // rapport de chaque case au taux de base.
            PARAM_SPECIFIER double StabilityFactor0 = 1.50;
            PARAM_SPECIFIER double StabilityFactor1 = 1.35;
            PARAM_SPECIFIER double StabilityFactor2 = 1.05;
            PARAM_SPECIFIER double StabilityFactor3 = 0.95;
            PARAM_SPECIFIER double StabilityFactor4 = 0.75;
            // On ne teste la limite souple qu'APRES une iteration terminee,
            // donc demarrer l'iteration suivante double a peu pres le temps
            // total (EBF mesure ~2,2). Il faut donc renoncer bien avant la
            // limite : a EBF 2, une iteration coute autant que toutes les
            // precedentes cumulees, donc si on a deja depense plus de la
            // moitie du budget elle ne rentrera pas.
            // Mesure sans ce garde-fou : 0,8-1,1 s consommees pour une
            // limite souple de 403 ms.
            PARAM_SPECIFIER int SoftStartPercent = 50;
            // Part des noeuds (cumulee sur les iterations) passee sous le
            // meilleur coup racine : facteur = (NodeBase - NodeSlope * part) / 100.
            // NodeSlope = 0 desactive le signal.
            PARAM_SPECIFIER int NodeBase = 150;
            PARAM_SPECIFIER int NodeSlope = 0;
            // Chute du score depuis l'iteration precedente (cp, > 0 = baisse) :
            // facteur = 1 + ScoreSlope * chute / 10000, borne [ScoreMin, ScoreMax] %.
            // ScoreSlope = 0 desactive le signal.
            PARAM_SPECIFIER int ScoreSlope = 0;
            PARAM_SPECIFIER int ScoreMin = 85;
            PARAM_SPECIFIER int ScoreMax = 150;
            // Facteur appris : (P(changement a l'iteration suivante) /
            // TmMlpRef pour mille)^(TmMlpGamma %), borne [TmMlpMin, TmMlpMax] %,
            // a la place de la table de stabilite. 0 = table.
            PARAM_SPECIFIER int TmMlp = 1;
            PARAM_SPECIFIER int TmMlpRef = 68;
            PARAM_SPECIFIER int TmMlpGamma = 140;
            PARAM_SPECIFIER int TmMlpMin = 50;
            PARAM_SPECIFIER int TmMlpMax = 200;
        }
        namespace see_pruning
        {
            PARAM_SPECIFIER int MaxDepth = 6;
            PARAM_SPECIFIER int ThresholdDepthFactor = 15;
        }
    }
#endif

    // =====================================================================
    // Mecanismes de recherche repris de Stockfish (branche sf-search), communs
    // aux deux evals. Chaque mecanisme a un interrupteur (Enable), fixe, et des
    // constantes reglables par SPSA. Valeurs de depart : celles de Stockfish
    // ramenees a nos echelles (historiques plafonnes a HistMax = 4096 au lieu
    // d'environ 7000 ; reductions en 1/1024 de ply ; eval a la meme echelle).
    // =====================================================================
    namespace search
    {
        namespace history
        {
            // Bonus d'historique = clamp(BonusMul * depth - BonusSub, 0, BonusMax),
            // le meme en malus pour les coups essayes avant la coupure.
            PARAM_SPECIFIER int BonusMul = 160;
            PARAM_SPECIFIER int BonusSub = 23;
            PARAM_SPECIFIER int BonusMax = 639;
            // Ordre des captures : score += capture_hist / CaptHistDiv.
            PARAM_SPECIFIER int CaptHistDiv = 19;
        }
        namespace lmr2
        {
            // LMR facon Stockfish, en 1/1024 de ply. Enable = 0 : ancienne LMR.
            PARAM_SPECIFIER int Enable = 1;
            PARAM_SPECIFIER int MinMoves = 2;   // reduit a partir du 2e coup (fixe)
            PARAM_SPECIFIER int Pv = 646;
            PARAM_SPECIFIER int Cut = 2025;
            PARAM_SPECIFIER int NotImproving = 431;
            PARAM_SPECIFIER int NoTT = 386;
            PARAM_SPECIFIER int Capture = 1141;
            PARAM_SPECIFIER int HistDiv = 3948;
            PARAM_SPECIFIER int DeeperMargin = 30;
            PARAM_SPECIFIER int ShallowerMargin = 0;
        }
        namespace move_pruning
        {
            // Elagage coup par coup (remplace la futility par noeud). Enable = 0 :
            // ancienne futility.
            PARAM_SPECIFIER int Enable = 1;
            PARAM_SPECIFIER int FutBase = -8;
            PARAM_SPECIFIER int FutMul = 89;
            PARAM_SPECIFIER int FutHistDiv = 26;
            PARAM_SPECIFIER int FutMaxLmrDepth = 10; // fixe
            PARAM_SPECIFIER int HistPruneMul = 2477;
            PARAM_SPECIFIER int HistPruneMaxDepth = 4; // fixe
            PARAM_SPECIFIER int SeeQuietMul = 15;
        }
        namespace singular2
        {
            // Extension double, extension negative et multi-cut. Enable = 0 :
            // ancienne extension singuliere (+1 seulement).
            PARAM_SPECIFIER int Enable = 1;
            PARAM_SPECIFIER int BetaMul = 26;
            PARAM_SPECIFIER int DoubleMargin = 14;
            PARAM_SPECIFIER int TtDepthGap = 3;     // entree TT d'au moins depth - 3 (fixe)
        }
        namespace razoring2
        {
            // Razoring verifie par la quiescence (Stockfish). 0 = ancien
            // razoring, qui renvoyait la quiescence sans verifier.
            PARAM_SPECIFIER int Verify = 1;
        }
        namespace null_move_pruning
        {
            // Reduction en 1/256 de ply : R = (RBase + depth * RDepth) / 256.
            // RUse256 = 0 : ancienne formule RConst + depth / RDiv.
            PARAM_SPECIFIER int RUse256 = 1;
            PARAM_SPECIFIER int RBase = 1042;
            PARAM_SPECIFIER int RDepth = 90;
        }
    }
}