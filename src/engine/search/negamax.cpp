#include "worker.hpp"
#include <atomic>

#include "engine/utils/random.hpp"
#include "engine/engine_manager.hpp"
#include "engine/search/move_picker.hpp"

#include "common/fatal.hpp"

#include <cstdlib>

namespace search
{
    // Evaluation statique du noeud, calculee AU PLUS UNE FOIS par noeud et
    // memorisee dans la pile de recherche (voir SearchWorker).
    //
    // La fenetre passee a prune_eval_relative est ignoree par les deux
    // builds (NNUE : eval() ne la lit pas ; HCE : lazy_eval_relative ne la
    // prend meme pas), donc la valeur ne depend que de la position et le
    // cache est exact. Si une eval paresseuse fenetree revenait un jour, ce
    // cache deviendrait faux -- d'ou la fenetre infinie explicite ici, qui
    // documente l'hypothese au lieu de la cacher.
    template <Color Us>
    inline int node_static_eval(SearchWorker &worker, int ply)
    {
        int &slot = worker.static_eval_stack[ply];
        if (slot == SearchWorker::kEvalNone)
        {
            // Eval brute relue en TT si la position y est (TtEvalCache) :
            // evite de recalculer le reseau sur un noeud deja vu.
            int raw;
            if (!(engine_constants::search::TtEvalCache && worker.get_tt().probe_eval(worker.get_board().get_hash(), raw)))
                raw = Eval::prune_eval_relative<Us>(worker.get_board(),
                                                    -engine_constants::eval::Inf,
                                                    engine_constants::eval::Inf);
            worker.raw_eval_stack[ply] = raw;
            slot = raw;
            if (std::abs(slot) < engine_constants::eval::SyzygyScore - 1000)
                slot += worker.correction<Us>();
        }
        return slot;
    }

    // Eval utilisee par les decisions d'elagage : l'eval statique, ou le score
    // d'une entree TT de borne compatible (TtEvalRefine). static_eval_stack
    // (improving, correction history) reste l'eval statique.
    template <Color Us>
    inline int node_prune_eval(SearchWorker &worker, int ply, int depth, int bit)
    {
        const int se = node_static_eval<Us>(worker, ply);
        if (!(engine_constants::search::TtEvalRefine & bit))
            return se;
        TTFlag flag = TT_EXACT;
        int s = 0, d = 0;
        if (worker.get_tt().peek(worker.get_board().get_hash(), ply, s, d, flag) &&
            std::abs(s) < engine_constants::eval::MateScore - engine_constants::search::MaxDepth &&
            d >= depth - engine_constants::search::TtEvalDepthGap &&
            (flag == TT_EXACT || (flag == TT_BETA && s > se) || (flag == TT_ALPHA && s < se)))
            return s;
        return se;
    }

    // "Notre position s'ameliore-t-elle ?" -- l'eval de ce noeud comparee a
    // celle de l'ancetre ply-2, qui est le dernier noeud ou c'etait deja
    // notre trait.
    //
    // Renvoie true quand l'information manque (racine, ancetre en echec, ou
    // ancetre qui n'a jamais eu besoin d'evaluer : le remplissage est
    // paresseux). C'est la convention de Stockfish, et elle est deliberee --
    // "improving" est la valeur qui elague le MOINS du cote alpha, donc
    // l'inconnu ne se paie pas en coups jetes.
    inline bool is_improving(const SearchWorker &worker, int ply)
    {
        if (ply < 2)
            return true;
        const int cur = worker.static_eval_stack[ply];
        int prev = worker.static_eval_stack[ply - 2];
        if (engine_constants::search::ImprovingFull)
        {
            // Comme Stockfish : en echec -> faux (l'eval du noeud n'existe pas),
            // ancetre en echec -> on remonte a ply-4.
            if (cur == SearchWorker::kEvalNone)
                return false;
            if (prev == SearchWorker::kEvalNone && ply >= 4)
                prev = worker.static_eval_stack[ply - 4];
            if (prev == SearchWorker::kEvalNone)
                return true;
            return cur > prev;
        }
        if (cur == SearchWorker::kEvalNone || prev == SearchWorker::kEvalNone)
            return true;
        return cur > prev;
    }

    inline bool is_null(const VBoard &board, int ply)
    {
        if (ply == 0)
            return false;
        return board.is_repetition() || board.get_halfmove_clock() >= 100;
    }

    template <Color Us>
    inline bool razoring(SearchWorker &worker, int depth, int alpha, bool is_pv, bool in_check, int ply)
    {
        if (in_check || is_pv || depth > engine_constants::search::razoring::MaxDepth || ply == 0)
            return false;

        const int static_eval = node_prune_eval<Us>(worker, ply, depth, 1);
        int margin = engine_constants::search::razoring::MarginDepthFactor * depth + engine_constants::search::razoring::MarginConst;
        return static_eval + margin <= alpha;
    }

    inline bool should_qsearch(int &depth, int ply, bool in_check)
    {
        if (depth > 0)
            return false;
        if (in_check && ply < engine_constants::search::MaxDepth - 5)
        {
            depth = 1;
            return false;
        }
        return true;
    }

    template <Color Us>
    inline bool reverse_futility_pruning(SearchWorker &worker, int depth, int ply, bool in_check, bool is_pv, int beta, int &return_score)
    {
        namespace rfp = engine_constants::search::reverse_futility_pruning;
        if (depth <= rfp::MaxDepth && !in_check && ply > 0 && !is_pv && !(engine_constants::search::RfpNoTtPv && worker.tt_pv_stack[ply]))
        {
            // Un seul test, sur le reseau complet (voir
            // Eval::prune_eval_relative). La seconde passe qui existait ici
            // n'avait d'objet que pour rattraper la tete PSQT ; elle
            // disparait avec elle.
            const int static_eval = node_prune_eval<Us>(worker, ply, depth, 2);

            // improving RETIRE de la marge ici. Le RFP echoue haut : il
            // parie que la position est deja si bonne qu'aucun coup ne la
            // fera passer sous beta. Si en plus elle s'ameliore depuis deux
            // plys, le pari est plus sur, donc on exige moins de marge et on
            // coupe plus souvent. C'est le "depth - improving" de Stockfish.
            const int improving = is_improving(worker, ply) ? engine_constants::search::reverse_futility_pruning::ImprovingDepthBonus : 0;
            const int margin = rfp::MarginDepthFactor * (depth - improving) + rfp::MarginConst;
            if (static_eval - margin >= beta)
            {
                // Fail-HARD, comme avant : on rend beta, pas static_eval.
                // Le fail-soft est une amelioration separee (bornes TT plus
                // informatives) qui deplace l'arbre a elle seule -- mesure a
                // +20 % de noeuds a profondeur fixe -- donc elle merite son
                // propre SPRT et n'a rien a faire dans le lot improving.
                return_score = engine_constants::search::RfpSoft == 0 ? beta : (engine_constants::search::RfpSoft == 1 ? static_eval : (static_eval + beta) / 2);
                return true;
            }
        }
        return false;
    }

    inline bool should_use_tt(bool tt_hit, int ply, bool is_pv, TTFlag flag, int tt_score, int beta)
    {
        if (tt_hit && ply > 0)
        {
            if (!is_pv)
            {
                return true;
            }
            else
            {

                if (flag == TT_EXACT ||
                    (flag == TT_BETA && tt_score >= beta))
                {
                    return true;
                }
            }
        }
        return false;
    }

    // Internal Iterative Reductions, en remplacement de l'IID.
    //
    // Les deux partent du meme constat -- pas de coup TT ici -- et en tirent
    // la conclusion inverse. L'IID DEPENSAIT une recherche a depth - 4 pour
    // se fabriquer un coup d'ordonnancement. L'IIR ECONOMISE un ply : un
    // noeud sans coup TT n'a jamais ete recherche a profondeur suffisante
    // pour en laisser un, il est donc statistiquement moins important, et le
    // temps rendu profite au reste de l'arbre.
    //
    // Restreint aux noeuds PV et cut (`!all_node`), comme Stockfish. Il lui
    // reste une condition que nous n'avons pas, `!followPV`, qui protege la
    // ligne principale de l'iteration precedente d'une perte cumulee : elle
    // demande de memoriser cette PV indexee par ply, ce qu'on ne fait pas
    // encore. Notre IIR reste donc un peu plus agressif que la reference, dont
    // le commentaire porte la note (*Scaler) "Making IIR more aggressive
    // scales poorly".
    inline void internal_iterative_reduction(Move tt_move, bool all_node, int &depth)
    {
        if (!all_node && tt_move == 0 && depth >= engine_constants::search::internal_iterative_reduction::MinDepth)
            depth -= engine_constants::search::internal_iterative_reduction::Reduction;
    }

    // Condition d'eval du null move (Stockfish, etape 9) : passer son tour ne
    // peut prouver une coupure que si la position est deja au-dessus de beta ;
    // sinon le null move echoue presque toujours et ses noeuds sont perdus.
    template <Color Us>
    inline bool nmp_eval_ok(SearchWorker &worker, int depth, int ply, bool cut_node, int beta, bool tt_pv);

    template <Color Us>
    inline bool nmp(SearchWorker &worker, int depth, int ply, bool allow_null, bool in_check, bool is_mate_node, int alpha, int beta, int &return_score, bool cut_node, bool tt_pv)
    {
        namespace sf14 = engine_constants::search::sf14;
        // SF14 : pas de null move si le coup qui a mene ici avait un bon
        // historique (statScore du parent eleve) : il a probablement ete joue
        // pour une raison, et passer son tour ne le refute pas.
        if (sf14::NmpStat && ply > 0 && worker.stat_score_stack[ply - 1] >= sf14::NmpStatMax)
            return false;
        namespace nmpc = engine_constants::search::null_move_pruning;
        // Garde zugzwang : sans piece autre que les pions, "passer son tour"
        // n'est pas une borne inferieure du vrai coup -- en finale de pions
        // le trait est souvent un desavantage, et le null move prouve alors
        // des coupures fausses. Correctness, pas vitesse.
        const U64 non_pawn = worker.get_board().get_occupancy<Us>() &
                             ~worker.get_board().template get_piece_bitboard<Us, PAWN>() &
                             ~worker.get_board().template get_piece_bitboard<Us, KING>();
        if (depth >= engine_constants::search::null_move_pruning::MinDepth && ply > 0 && allow_null && !in_check && !is_mate_node && beta < 9000 && alpha > -9000 && non_pawn != 0 &&
            (!nmpc::EvalGate || nmp_eval_ok<Us>(worker, depth, ply, cut_node, beta, tt_pv)))
        {
            int stored_ep;
            worker.get_tt().prefetch(worker.get_board().get_hash());
            worker.get_board().play_null_move(stored_ep);
            int R = nmpc::RUse256 ? (nmpc::RBase + depth * nmpc::RDepth) / 256
                                  : nmpc::RConst + depth / nmpc::RDiv;
            R = std::min(R, depth - 1);
            int score = -worker.negamax<!Us>(depth - 1 - R, -beta, -beta + 1, ply + 1, false, false);
            worker.get_board().unplay_null_move(stored_ep);

            if (score >= beta)
            {
                return_score = (score >= engine_constants::eval::MateScore - engine_constants::search::MaxDepth) ? beta : score;
                return true;
            }
        }
        return false;
    }

    template <Color Us>
    inline bool nmp_eval_ok(SearchWorker &worker, int depth, int ply, bool cut_node, int beta, bool tt_pv)
    {
        namespace nmpc = engine_constants::search::null_move_pruning;
        if (nmpc::CutNodeOnly && !cut_node)
            return false;
        // Eval statique (corrigee), memorisee : improving la relit ensuite.
        const int se = node_static_eval<Us>(worker, ply);
        const int improving = is_improving(worker, ply) ? 1 : 0;
        return se >= beta - nmpc::EvalDepthFactor * depth - nmpc::EvalImproving * improving + nmpc::EvalMargin +
                        engine_constants::search::sf14::TtPvNmp * tt_pv;
    }

    template <Color Us>
    bool should_futility_pruning(SearchWorker &worker, int depth, int ply, bool in_check, bool is_pv, bool is_mate_node, int alpha)
    {
        if (depth <= engine_constants::search::futility_pruning::MaxDepth && !in_check && !is_pv && ply > 0 && !is_mate_node)
        {
            // improving AJOUTE a la marge ici -- signe oppose au RFP, et ce
            // n'est pas une incoherence. La futility echoue BAS : elle jette
            // des coups calmes en pariant qu'aucun ne remontera jusqu'a
            // alpha. Une position qui s'ameliore rend ce pari moins sur,
            // donc on exige une marge plus grande et on jette moins.
            const int improving = is_improving(worker, ply) ? engine_constants::search::futility_pruning::ImprovingDepthBonus : 0;
            const int futil_margin = engine_constants::search::futility_pruning::MarginConst + engine_constants::search::futility_pruning::MarginDepthFactor * (depth + improving);
            const int static_eval = node_prune_eval<Us>(worker, ply, depth, 4);

            if (static_eval + futil_margin <= alpha)
            {
                return true;
            }
        }
        return false;
    }

    // Extension singuliere. Renvoie l'extension du coup TT (-1, 0, 1 ou 2) ;
    // multicut_score recoit un score >= beta quand la recherche d'exclusion
    // montre que plusieurs coups battent beta (multi-cut : on coupe le noeud).
    constexpr int kNoMulticut = -(1 << 30);
    template <Color Us>
    inline int singular_extension(SearchWorker &worker, Move tt_move, int depth, int ply, bool in_check, bool cut_node, bool is_pv,
                                  Move excluded_move, Move m, int beta, int &multicut_score)
    {
        namespace s2 = engine_constants::search::singular2;
        multicut_score = kNoMulticut;
        if (in_check || depth < engine_constants::search::singular::MinDepth || ply == 0 || m != tt_move || excluded_move != 0)
            return 0;
        int tts = 0, ttd = 0;
        TTFlag ttf = TT_EXACT;
        if (s2::Enable)
        {
            // Borne basse ou exacte, d'au moins depth - TtDepthGap (Stockfish).
            if (!worker.get_tt().peek(worker.board.get_hash(), ply, tts, ttd, ttf) || ttd < depth - s2::TtDepthGap ||
                !(ttf == TT_EXACT || ttf == TT_BETA) ||
                std::abs(tts) >= engine_constants::eval::MateScore - engine_constants::search::MaxDepth)
                return 0;
        }
        else
        {
            Move ttm;
            if (!worker.get_tt().probe(worker.board.get_hash(), depth, ply, -engine_constants::eval::Inf, engine_constants::eval::Inf, tts, ttm, ttf) ||
                !(ttf == TT_EXACT || ttf == TT_ALPHA))
                return 0;
        }
        const int singular_beta = tts - (s2::Enable ? s2::BetaMul * depth / 16 : depth * 2);
        const int singular_depth = (depth - 1) / 2;
        const int score = worker.negamax<Us>(singular_depth, singular_beta - 1, singular_beta, ply, false, cut_node, m);
        if (score < singular_beta)
            return (s2::Enable && !is_pv && score < singular_beta - s2::DoubleMargin) ? 2 : 1;
        if (!s2::Enable)
            return 0;
        if (score >= beta && std::abs(score) < engine_constants::eval::MateScore - engine_constants::search::MaxDepth)
        {
            multicut_score = score;
            return 0;
        }
        if (tts >= beta || cut_node)
            return -1;
        return 0;
    }

    bool should_lmp(bool in_check, int depth, bool is_tactical, int moves_searched, bool improving)
    {
        if (!in_check && depth <= engine_constants::search::null_move_reduction::MaxDepth && !is_tactical)
        {
            int max_moves = engine_constants::search::null_move_reduction::MaxMovesConst + (depth * depth * engine_constants::search::null_move_reduction::MaxMovesDepthSqFactor);
            // Position qui ne s'ameliore pas : on s'autorise a regarder
            // moins de coups avant de couper la liste. Stockfish divise par
            // deux ; le diviseur est tunable, et 1 rend le comportement
            // d'avant improving.
            if (!improving)
                max_moves /= engine_constants::search::null_move_reduction::NotImprovingDiv;
            if (moves_searched >= max_moves)
            {
                return true;
            }
        }
        return false;
    }

    template <Color Us>
    inline bool should_see_pruning(SearchWorker &worker, bool in_check, bool is_pv, int depth, int moves_searched, Move tt_move, Move m)
    {

        if (!in_check && !is_pv &&
            depth <= engine_constants::search::see_pruning::MaxDepth &&
            moves_searched > 1 &&
            m != tt_move &&
            m.is_capture())
        {
            if (Eval::get_piece_score(m.get_from_piece()) > Eval::get_piece_score(m.get_to_piece()))
            {
                int see_score = worker.see<Us>(
                    m.get_to_sq(),
                    m.get_to_piece(),
                    m.get_from_piece(),
                    m.get_from_sq());

                int threshold = -engine_constants::search::see_pruning::ThresholdDepthFactor * depth - Eval::get_piece_score(m.get_to_piece()) / 2;

                if (see_score < threshold)
                    return true;
            }
        }
        return false;
    }

    template <Color Us>
    inline bool late_move_reduction_search(SearchWorker &worker, int depth, int ply, bool in_check, bool is_tactical, int moves_searched, int extension, bool cut_node, bool improving, Move tt_move, int alpha, int &score, int r_adj = 0)
    {
        if (depth >= engine_constants::search::late_move_reduction::MinDepth && moves_searched >= engine_constants::search::late_move_reduction::MinMovesSearched && !is_tactical && !in_check && extension == 0)
        {
            int r = static_cast<int>(worker.lmr_table[std::min(depth, 63)][std::min(moves_searched, 63)]);
            if (tt_move == 0)
                r += engine_constants::search::late_move_reduction::NoTTMoveBonus;
            r += engine_constants::search::late_move_reduction::CutNodeBonus * cut_node;
            // Position qui ne s'ameliore pas : rien n'indique que ces coups
            // tardifs meritent leur profondeur, on reduit plus fort.
            r += engine_constants::search::late_move_reduction::NotImprovingBonus * !improving;
            r += r_adj;
            r = std::clamp(r, 0, depth - engine_constants::search::late_move_reduction::MaxDepthReduction);

            // Sonde speculative : on ATTEND son echec, donc on declare
            // l'enfant noeud cut quel que soit le parent, pour qu'il elague
            // plus dur. La re-recherche ci-dessous rattrape si on se trompe.
            score = -worker.negamax<!Us>(depth - 1 - r, -alpha - 1, -alpha, ply + 1, true, true);

            // Re-search si le coup réduit semble bon
            if (score > alpha)
                score = -worker.negamax<!Us>(depth - 1, -alpha - 1, -alpha, ply + 1, true, !cut_node);
            return true;
        }
        return false;
    }
}

inline TableBase::WDL_Result should_tb_probe(const Board &board, TableBase &shared_tb)
{
    return shared_tb.probe_wdl(board);
}

inline int wdl_score(TableBase::WDL_Result r, int ply)
{
    switch (r)
    {
    case TableBase::WDL_Result::LOSS:
        return -(engine_constants::eval::SyzygyScore - ply);
    case TableBase::WDL_Result::CURSED_WIN:
    case TableBase::WDL_Result::DRAW:
    case TableBase::WDL_Result::BLESSED_LOSS:
        return 0;
    case TableBase::WDL_Result::WIN:
        return engine_constants::eval::SyzygyScore - ply;
    default:
        FATAL("Incoherent WDL value returned");
    }
}

template <Color Us>
int SearchWorker::negamax(int depth, int alpha, int beta, int ply, bool allow_null, bool cut_node, Move excluded_move)
{

    // =============================== Quick return cases ===============================
    if (check_stop())
        return alpha;

    if (max_extended_depth < ply)
        max_extended_depth = ply;

    // Profondeur de l'iteration en cours, lue avant toute modification de
    // depth (IIR, extensions) : borne des extensions, voir plus bas.
    if (ply == 0)
        root_depth = depth;

    if (search::is_null(board, ply))
        return (board.get_history_size() < 20) ? -25 : 0;

    if (ply > 0 &&
        board.get_halfmove_clock() == 0 &&
        board.get_castling_rights() == 0 &&
        std::popcount(board.get_occupancy<NO_COLOR>()) <= engine_constants::eval::SyzygyMaxPieces)
    {
        TableBase::WDL_Result r_tb = should_tb_probe(board, shared_tb);
        if (r_tb != TableBase::WDL_Result::FAIL)
            return wdl_score(r_tb, ply);
    }

    if (ply >= engine_constants::search::MaxDepth)
        return Eval::lazy_eval_relative<Us>(board);

    // Mate distance pruning. Au pire on est mate ici (-MateScore + ply), au
    // mieux on mate au coup suivant (MateScore - ply - 1) : si la fenetre est
    // hors de ces bornes, aucun sous-arbre ne peut la changer. Sans lui, une
    // fois un mat trouve, chaque iteration re-explore tout l'arbre des
    // positions matees : x3 a x10 par ply sur
    // 8/5p2/q6k/2r5/5p2/2N5/1K6/7q w - - 8 68 (mat en 6 des la profondeur 6,
    // 33M noeuds a la profondeur 11).
    if (ply > 0)
    {
        alpha = std::max(alpha, -engine_constants::eval::MateScore + ply);
        beta = std::min(beta, engine_constants::eval::MateScore - ply - 1);
        if (alpha >= beta)
            return alpha;
    }

    // Ce ply est reutilise par toutes les branches deja explorees a cette
    // profondeur : l'eval memorisee appartient a une AUTRE position. On
    // invalide avant le premier mecanisme qui pourrait la lire.
    static_eval_stack[ply] = kEvalNone;
    tt_pv_stack[ply + 1] = false;

    const bool is_pv = (beta - alpha > 1);
    // Classification de Knuth-Moore. Un noeud all doit epuiser tous ses coups
    // pour PROUVER qu'aucun ne passe : lui retirer de la profondeur affaiblit
    // une preuve qu'on devra croire. Et les noeuds all sont le gros de l'arbre,
    // donc c'est la que la composition de l'IIR le long des chaines de noeuds
    // sans coup TT frappe le plus fort. Stockfish les exclut, nous aussi.
    const bool all_node = !(is_pv || cut_node);
    const bool in_check = board.is_king_attacked<Us>();
    const bool is_mate_node = (alpha < engine_constants::eval::MateScore && beta > -engine_constants::eval::MateScore && in_check);

    if (search::razoring<Us>(*this, depth, alpha, is_pv, in_check, ply))
    {
        if (!engine_constants::search::razoring2::Verify)
            return qsearch<Us>(alpha, beta, ply);
        // Stockfish : on ne coupe que si la quiescence confirme l'echec bas.
        const int v = qsearch<Us>(alpha - 1, alpha, ply);
        if (v < alpha)
            return v;
    }

    Move tt_move = 0;
    {
        TTFlag flag;
        int tt_score;
        bool tt_hit = shared_tt.probe(board.get_hash(), depth, ply, alpha, beta, tt_score, tt_move, flag);
        if (search::tt_cutoffs_enabled() && tt_move != excluded_move &&
            search::should_use_tt(tt_hit, ply, is_pv, flag, tt_score, beta))
            return tt_score;
    }
    namespace sf14 = engine_constants::search::sf14;
    // ttPv (Stockfish) : noeud PV, ou position deja passee par la PV. Garde sa
    // valeur pendant la recherche d'exclusion de l'extension singuliere.
    bool tt_pv = excluded_move != 0 ? tt_pv_stack[ply]
                                    : (is_pv || (sf14::TtPv && shared_tt.probe_pv(board.get_hash())));
    tt_pv_stack[ply] = tt_pv;
    const bool tt_capture = tt_move != 0 && tt_move.is_capture();
    // Termes ttPv du LMR de Stockfish : valeur et profondeur de l'entree TT,
    // lues seulement si une des options est active (sinon aucun cout).
    int ttpv_above = 0, ttpv_deep = 0;
    if (tt_pv && (sf14::LmrTtPvAbove || sf14::LmrTtPvDeep || sf14::LmrTtPvDeepCut))
    {
        TTFlag pf = TT_EXACT;
        int ps = 0, pd = 0;
        if (shared_tt.peek(board.get_hash(), ply, ps, pd, pf))
        {
            ttpv_above = ps > alpha;
            ttpv_deep = pd >= depth;
        }
    }

    if (search::should_qsearch(depth, ply, in_check))
        return qsearch<Us>(alpha, beta, ply);

    {
        // Fail-hard conserve : le helper rend beta (voir son commentaire).
        // Le score passe par une sortie pour laisser la place au fail-soft,
        // qui fera l'objet d'un SPRT separe.
        int rfp_score;
        if (search::reverse_futility_pruning<Us>(*this, depth, ply, in_check, is_pv, beta, rfp_score))
            return rfp_score;
    }

    // =============================== Search ===============================

    int lmr_adj = 0;
    {
        int return_score;
        bool nmp_skip = false;
        if ((engine_constants::search::TtNmpSkip || engine_constants::search::TtLmrBound) && !in_check && !is_pv)
        {
            TTFlag f = TT_EXACT;
            int s = 0, d = 0;
            if (shared_tt.peek(board.get_hash(), ply, s, d, f))
            {
                // Entree meme trop peu profonde : sa borne predit fortement
                // l'issue (borne haute < beta : P(FH) ~ 0.14 ; basse >= beta : ~0.92).
                if (engine_constants::search::TtNmpSkip && f == TT_ALPHA && s < beta &&
                    d >= depth - engine_constants::search::TtNmpGap)
                    nmp_skip = true;
                if ((engine_constants::search::TtLmrBound & 1) && f == TT_ALPHA && s <= alpha)
                    lmr_adj = 1;
                if ((engine_constants::search::TtLmrBound & 2) && f == TT_BETA && s >= beta)
                    lmr_adj = 1;
                if ((engine_constants::search::TtLmrBound & 4) && f == TT_BETA && s >= beta)
                    lmr_adj = -1;
            }
        }
        if (!nmp_skip && search::nmp<Us>(*this, depth, ply, allow_null, in_check, is_mate_node, alpha, beta, return_score, cut_node, tt_pv))
            return return_score;
    }

    const auto *history = board.get_history();
    const Move prev_m = ply > 0 ? history->back().move : 0;

    // ProbCut (Stockfish 14, etape 9) : si une bonne capture, deja au-dessus
    // de beta en quiescence, le reste a profondeur reduite contre une borne
    // relevee, le noeud coupe presque surement a pleine profondeur.
    if (sf14::ProbCut && !is_pv && !in_check && ply > 0 && excluded_move == 0 && depth >= sf14::ProbCutMinDepth &&
        std::abs(beta) < engine_constants::eval::MateScore - engine_constants::search::MaxDepth)
    {
        const int se = search::node_static_eval<Us>(*this, ply);
        const int pc_beta = beta + sf14::ProbCutMargin - sf14::ProbCutImproving * search::is_improving(*this, ply);
        // Une entree TT assez profonde qui reste sous pc_beta dit d'avance que ca echouera.
        TTFlag tf = TT_EXACT;
        int ts = 0, td = 0;
        const bool tt_says_no = shared_tt.peek(board.get_hash(), ply, ts, td, tf) && td >= depth - 3 && ts < pc_beta;
        if (!tt_says_no)
        {
            MovePicker pc(board, tt_capture ? tt_move : Move(0), ply, prev_m, thread_id);
            int tried = 0;
            while (tried < 2 + 2 * cut_node)
            {
                Move m = pc.pick_next<Us>(*this);
                if (m == 0 || !pc.current_is_tactical)
                    break;
                if (!m.is_capture() ||
                    see<Us>(m.get_to_sq(), static_cast<Piece>(m.get_to_piece()), static_cast<Piece>(m.get_from_piece()), m.get_from_sq()) < pc_beta - se ||
                    !board.is_move_legal<Us>(m))
                    continue;
                ++tried;
                stat_score_stack[ply] = 0;
                board.play<Us>(m);
                int v = -qsearch<!Us>(-pc_beta, -pc_beta + 1, ply + 1);
                if (v >= pc_beta)
                    v = -negamax<!Us>(depth - sf14::ProbCutReduce, -pc_beta, -pc_beta + 1, ply + 1, true, !cut_node);
                board.unplay<Us>(m);
                if (v >= pc_beta)
                {
                    if (!shared_stop.load(std::memory_order_relaxed))
                        shared_tt.store(board.get_hash(), depth - 3, ply, v, TT_BETA | (tt_pv ? kTTPvBit : 0), m,
                                        (engine_constants::search::TtEvalCache ? int16_t(raw_eval_stack[ply]) : TTEntry::kNoEval));
                    return v;
                }
            }
        }
    }

    // Place APRES le null move, comme Stockfish (son etape 11 suit l'etape
    // 10) : le NMP calcule sa reduction sur la profondeur pleine, l'IIR
    // reduit ensuite ce qui reste a explorer.
    search::internal_iterative_reduction(tt_move, all_node, depth);

    const bool futil_pruning = !engine_constants::search::move_pruning::Enable &&
                               search::should_futility_pruning<Us>(*this, depth, ply, in_check, is_pv, is_mate_node, alpha);
    // Materiel hors pions du camp au trait (elagage par coup : pas en finale de pions).
    const bool has_non_pawn = (board.get_occupancy<Us>() & ~board.template get_piece_bitboard<Us, PAWN>() &
                               ~board.template get_piece_bitboard<Us, KING>()) != 0;
    // Coups deja essayes a ce noeud (malus d'historique a la coupure).
    Move quiets_tried[64];
    int n_quiets = 0;
    Move caps_tried[32];
    int n_caps = 0;

    // Calcule APRES razoring/RFP/futility, qui sont les mecanismes capables
    // de remplir static_eval_stack[ply] : le lire avant reviendrait a lire
    // kEvalNone et a retomber systematiquement sur le defaut "true".
    if (engine_constants::search::ImprovingFull && !in_check)
        search::node_static_eval<Us>(*this, ply);
    const bool improving = search::is_improving(*this, ply);

    const Move prev_prev_m = (history->size() >= 2) ? (*history)[history->size() - 2].move : 0;
    const Move prev4_m = nth_prev_move(4);
    const Move prev6_m = nth_prev_move(6);
    MovePicker list(board, tt_move, ply, prev_m, thread_id);

    // 7. PVS Loop (Principal Variation Search)
    int alpha_orig = alpha;

    int best_score = -engine_constants::eval::Inf;
    Move best_move_this_node = 0;
    int moves_searched = 0;

    while (true)
    {
        Move m = list.pick_next<Us>(*this);

        if (m == 0) // No moves left
            break;

        if (!board.is_move_legal<Us>(m))
            continue;

        if (m == excluded_move)
            continue;

        shared_tt.prefetch(board.get_hash_after(m));
        int multicut_score;
        const int se_ext = search::singular_extension<Us>(*this, tt_move, depth, ply, in_check, cut_node, is_pv, excluded_move, m, beta, multicut_score);
        if (multicut_score != search::kNoMulticut)
            return multicut_score;

        int score;
        const bool is_tactical = list.current_is_tactical;
        if (search::should_lmp(in_check, depth, is_tactical, moves_searched, improving))
            continue;

        if (futil_pruning && moves_searched >= 1 && !is_tactical)
        {
            if (!board.template gives_check<Us>(m))
                continue;
        }
        if (search::should_see_pruning<Us>(*this, in_check, is_pv, depth, moves_searched, tt_move, m))
            continue;

        // Elagage coup par coup des coups calmes (Stockfish, etape 14), sur une
        // profondeur estimee apres reduction (lmr_depth).
        if (engine_constants::search::move_pruning::Enable && ply > 0 && moves_searched >= 1 && has_non_pawn &&
            best_score > -engine_constants::eval::MateScore + engine_constants::search::MaxDepth &&
            !is_tactical && !board.template gives_check<Us>(m))
        {
            namespace mp = engine_constants::search::move_pruning;
            const int cont = cont_stat(Us, m, prev_m, prev_prev_m);
            if (depth <= mp::HistPruneMaxDepth && cont < -mp::HistPruneMul * depth)
                continue;
            const int r_est = static_cast<int>(lmr_table[std::min(depth, 63)][std::min(moves_searched + 1, 63)]);
            const int lmr_depth = std::max(depth - 1 - r_est, 0);
            if (!in_check && lmr_depth < mp::FutMaxLmrDepth)
            {
                const int se = search::node_static_eval<Us>(*this, ply);
                const int stat = quiet_stat(Us, m, prev_m, prev_prev_m);
                if (se + mp::FutBase + mp::FutMul * lmr_depth + stat / mp::FutHistDiv <= alpha)
                    continue;
            }
            if (see<Us>(m.get_to_sq(), NO_PIECE, m.get_from_piece(), m.get_from_sq()) < -mp::SeeQuietMul * lmr_depth * lmr_depth)
                continue;
        }

        ++moves_searched;
        const long long root_nodes_before = nodes_total;
        // statScore du coup (Stockfish ss->statScore), relu par l'enfant pour son null move.
        const int move_stat = is_tactical ? 0 : quiet_stat(Us, m, prev_m, prev_prev_m) + cont46(Us, m, prev4_m, Move(0));
        stat_score_stack[ply] = move_stat;

        board.play<Us>(m);

        bool gives_check = board.is_king_attacked<!Us>();

        // Extensions plafonnees a ply < 2 * root_depth (comme Stockfish). Sans
        // borne, dans une finale de dames ou presque chaque coup donne echec,
        // la profondeur ne diminuait plus : seldepth 33 pour une profondeur 15
        // et 131M noeuds sur 8/2Q5/8/8/3kqP2/8/7K/8 w - - 5 69.
        int extension = 0;
        const bool can_extend = ply < 2 * root_depth;
        if (engine_constants::search::CheckExtension && gives_check && depth >= 2 && can_extend)
            extension = 1;
        if (se_ext > 0 && can_extend)
            extension = se_ext;
        else if (se_ext < 0)
            extension = se_ext;
        int new_depth = depth - 1 + extension;

        if (ply + new_depth >= engine_constants::search::MaxDepth)
            new_depth = engine_constants::search::MaxDepth - ply;

        if (is_tactical ? n_caps < 32 : n_quiets < 64)
        {
            if (!is_tactical)
                quiets_tried[n_quiets++] = m;
            else if (m.is_capture())
                caps_tried[n_caps++] = m;
        }

        bool did_lmr;
        if (engine_constants::search::lmr2::Enable)
        {
            namespace l2 = engine_constants::search::lmr2;
            did_lmr = depth >= engine_constants::search::late_move_reduction::MinDepth && moves_searched >= l2::MinMoves;
            if (did_lmr)
            {
                // Reduction en 1/1024 de ply (Stockfish, etape 17).
                int r = static_cast<int>(lmr_table[std::min(depth, 63)][std::min(moves_searched, 63)] * 1024);
                r += cut_node * l2::Cut + !improving * l2::NotImproving + (tt_move == 0) * l2::NoTT;
                r -= is_pv * l2::Pv + is_tactical * l2::Capture;
                const int stat = is_tactical ? (m.is_capture() ? 2 * capt_hist(Us, m) : 0) : move_stat;
                r -= stat * 1024 / l2::HistDiv;
                // SF14 : moins de reduction si la position est passee par la PV,
                // plus pour un coup calme quand le coup TT est une capture.
                r -= tt_pv * sf14::TtPvLmr;
                if (tt_pv)
                    r += sf14::LmrTtPvAdd - is_pv * sf14::LmrTtPvPv - ttpv_above * sf14::LmrTtPvAbove -
                         ttpv_deep * (sf14::LmrTtPvDeep + cut_node * sf14::LmrTtPvDeepCut);
                r += (!is_tactical && tt_capture) * sf14::TtCaptureLmr;
                r += lmr_adj * 1024;
                const int d = std::clamp(new_depth - r / 1024, 1, new_depth + 1);
                score = -negamax<!Us>(d, -alpha - 1, -alpha, ply + 1, true, true);
                if (score > alpha && d < new_depth)
                {
                    // Re-recherche plus ou moins profonde selon l'ecart au meilleur score.
                    new_depth += (score > best_score + l2::DeeperMargin + 2 * new_depth) - (score < best_score + l2::ShallowerMargin);
                    if (new_depth > d)
                        score = -negamax<!Us>(new_depth, -alpha - 1, -alpha, ply + 1, true, !cut_node);
                }
            }
        }
        else
            did_lmr = search::late_move_reduction_search<Us>(*this, depth, ply, in_check, is_tactical, moves_searched, extension, cut_node, improving, tt_move, alpha, score, lmr_adj);

        if (!did_lmr)
        {
            if (moves_searched > 1) // Null Window Search pour PVS
            {
                score = -negamax<!Us>(new_depth, -alpha - 1, -alpha, ply + 1, true, !cut_node);
            }
            else // Full Window Search (seulement si moves_searched == 1 (donc pas de TT move))
            {
                score = -negamax<!Us>(new_depth, -beta, -alpha, ply + 1, true, false);
            }
        }

        // Si le score est dans la fenêtre mais pas une coupure, on re-cherche normalement
        if (score > alpha && score < beta && moves_searched > 1)
        {
            score = -negamax<!Us>(new_depth, -beta, -alpha, ply + 1, true, false);
        }

        board.unplay<Us>(m);
        if (ply == 0)
            root_move_nodes[m.get_from_sq()][m.get_to_sq()] += nodes_total - root_nodes_before;

        // --- MISE À JOUR DES SCORES ET DES TABLES ---
        if (score >= beta)
        {
            if (search::order_stats_enabled())
                search::record_cutoff(moves_searched, is_tactical);
            // Coupure trouvee : si l'enfant n'etait pas ttPv, la position quitte l'arbre PV (SF14).
            if (depth > 3)
                tt_pv = tt_pv && tt_pv_stack[ply + 1];
            shared_tt.store(board.get_hash(), depth, ply, score, TT_BETA | (tt_pv ? kTTPvBit : 0), m, (engine_constants::search::TtEvalCache && static_eval_stack[ply] != kEvalNone ? int16_t(raw_eval_stack[ply]) : TTEntry::kNoEval));
            // Correction history : borne basse informative si elle depasse l'eval.
            if (engine_constants::search::CorrHist && !in_check && !is_tactical && excluded_move == 0 &&
                static_eval_stack[ply] != kEvalNone && score > static_eval_stack[ply] &&
                std::abs(score) < engine_constants::eval::SyzygyScore - 1000)
                update_correction<Us>(score - static_eval_stack[ply], depth);

            const int bonus = hist_bonus(depth);
            if (!is_tactical)
            {
                // Contre-coup : la mise a jour avait disparu dans 60eb372 (V 4.0.1),
                // l'etape COUNTERS du MovePicker ne rendait plus jamais rien.
                if (prev_m != 0)
                    counter_moves[Us][prev_m.get_from_piece()][prev_m.get_to_sq()] = m;

                // Bonus au coup qui coupe, malus a tous les coups calmes essayes
                // avant lui (toutes etapes : killers et contre-coup compris).
                auto upd = [&](const Move &q, int b)
                {
                    update_hist(history_moves[Us][q.get_from_sq()][q.get_to_sq()], b);
                    if (prev_m != 0)
                        update_hist(ch1(Us, prev_m, q), b);
                    if (prev_prev_m != 0)
                        update_hist(ch2(Us, prev_prev_m, q), b);
                    if (sf14::ContHist46)
                    {
                        if (prev4_m != 0)
                            update_hist(ch2(Us, prev4_m, q), b);
                        if (prev6_m != 0)
                            update_hist(ch2(Us, prev6_m, q), b);
                    }
                };
                upd(m, bonus);
                for (int j = 0; j < n_quiets; ++j)
                    if (quiets_tried[j] != m)
                        upd(quiets_tried[j], -bonus);

                if (m.get_value() != killer_moves[ply][0].get_value())
                {
                    killer_moves[ply][1] = killer_moves[ply][0];
                    killer_moves[ply][0] = m;
                }
            }
            else if (m.is_capture())
                update_hist(capt_hist(Us, m), bonus);
            // Malus aux captures essayees avant la coupure, quel que soit le coup qui coupe.
            for (int j = 0; j < n_caps; ++j)
                if (caps_tried[j] != m)
                    update_hist(capt_hist(Us, caps_tried[j]), -bonus);
            return score;
        }

        if (score > best_score)
        {
            best_score = score;
            best_move_this_node = m;
            if (score > alpha)
            {
                alpha = score;
            }
        }
    }
    if (ply == 0)
    {
        this->out_move = best_move_this_node;
    }

    // 8. Gestion des Mats et Pats
    if (moves_searched == 0)
    {
        int score = in_check ? -engine_constants::eval::MateScore + ply : 0;
        shared_tt.store(board.get_hash(), depth, ply, score, TT_EXACT, 0);
        return score;
    }

    if (shared_stop.load(std::memory_order_relaxed)) // We don't write in TT if shared_stop
        return best_score;

    // 9. Sauvegarde TT Finale
    TTFlag flag = (best_score <= alpha_orig) ? TT_ALPHA : TT_EXACT;
    // SF14 : aucun coup ne passe alpha et le parent etait ttPv -> le coup du
    // parent est sans doute bon, la position entre dans l'arbre PV ; sinon,
    // une feuille dont l'enfant n'est pas ttPv en sort.
    if (flag == TT_ALPHA)
        tt_pv = tt_pv || (ply > 0 && tt_pv_stack[ply - 1] && depth > 3);
    else if (depth > 3)
        tt_pv = tt_pv && tt_pv_stack[ply + 1];
    // Correction history : borne haute informative si elle est sous l'eval, exacte toujours.
    if (engine_constants::search::CorrHist && !in_check && excluded_move == 0 && static_eval_stack[ply] != kEvalNone &&
        (best_move_this_node == 0 || !(best_move_this_node.is_capture() || best_move_this_node.is_promotion())) &&
        (flag == TT_EXACT || best_score < static_eval_stack[ply]) &&
        std::abs(best_score) < engine_constants::eval::SyzygyScore - 1000)
        update_correction<Us>(best_score - static_eval_stack[ply], depth);
    shared_tt.store(board.get_hash(), depth, ply, best_score, flag | (tt_pv ? kTTPvBit : 0), (flag == TT_ALPHA && !engine_constants::search::TtFailLowMove ? Move(0) : best_move_this_node), (engine_constants::search::TtEvalCache && static_eval_stack[ply] != kEvalNone ? int16_t(raw_eval_stack[ply]) : TTEntry::kNoEval));

    return best_score;
}

template int SearchWorker::negamax<WHITE>(int depth, int alpha, int beta, int ply, bool allow_null, bool cut_node, Move excluded_move);
template int SearchWorker::negamax<BLACK>(int depth, int alpha, int beta, int ply, bool allow_null, bool cut_node, Move excluded_move);