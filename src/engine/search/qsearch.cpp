#include "worker.hpp"
#include "engine/engine_manager.hpp"

template <Color Us>
int SearchWorker::qsearch(int alpha, int beta, int ply)
{
    if (check_stop())
        return alpha;

    if (ply >= engine_constants::search::MaxDepth)
        return Eval::lazy_eval_relative<Us>(board);

    int tt_score;
    TTFlag flag;
    Move tt_move = 0;

    if (shared_tt.probe(board.get_hash(), 0, ply, alpha, beta, tt_score, tt_move, flag) &&
        search::tt_cutoffs_enabled())
        return tt_score;

    bool in_check = board.is_king_attacked<Us>();
    int stand_pat = -engine_constants::eval::Inf;

    if (!in_check)
    {
        int raw;
        if (!(engine_constants::search::TtEvalCache && shared_tt.probe_eval(board.get_hash(), raw)))
            raw = Eval::eval_relative<Us>(board, alpha, beta);
        raw_eval_stack[ply] = raw;
        stand_pat = raw;
        if (std::abs(stand_pat) < engine_constants::eval::SyzygyScore - 1000)
            stand_pat += correction<Us>();
        if (engine_constants::search::QsTtVal)
        {
            // Valeur TT comme meilleure estimation du noeud si la borne est compatible (Stockfish).
            TTFlag pf = TT_EXACT;
            int ps = 0, pd = 0;
            if (shared_tt.peek(board.get_hash(), ply, ps, pd, pf) &&
                std::abs(ps) < engine_constants::eval::MateScore - engine_constants::search::MaxDepth &&
                (pf == TT_EXACT || (pf == TT_BETA && ps > stand_pat) || (pf == TT_ALPHA && ps < stand_pat)))
                stand_pat = ps;
        }
        if (stand_pat >= beta)
        {
            if (engine_constants::search::QsSoft && std::abs(stand_pat) < engine_constants::eval::MateScore - engine_constants::search::MaxDepth)
                return (441 * stand_pat + 583 * beta) / 1024;
            return beta;
        }
        if (stand_pat > alpha)
            alpha = stand_pat;
    }

    // 4. Génération des coups
    MoveList list;
    if (in_check)
    {
        // Si on est en échec, on doit générer TOUTES les évasions (pas seulement les captures)
        // pour éviter d'être aveugle aux mats forcés.
        MoveGen::generate_pseudo_legal_moves<Us>(board, list);
    }
    else
    {
        MoveGen::generate_pseudo_legal_captures<Us>(board, list);
    }

    // 5. Tri des coups (SEE + MVV-LVA)
    for (int i = 0; i < list.count; ++i)
    {
        Move &m = list[i];
        if (m == tt_move) // On priorise le coup TT s'il existe
            list.scores[i] = 2000000;
        else if (in_check)
            list.scores[i] = score_move<Us>(m, tt_move, ply, 0);
        else
            list.scores[i] = score_capture(m); // Juste MVV/LVA, pas de SEE !
    }

    int best_score = in_check ? -engine_constants::eval::Inf : stand_pat;
    int moves_searched = 0;
    int alpha_orig = alpha;
    Move best_move = 0;
    int qs_count = 0;
    bool qs_legal_done = false;
    const auto *qs_hist = board.get_history();
    const int qs_prev_to = (ply > 0 && !qs_hist->empty() && qs_hist->back().move != 0) ? static_cast<int>(qs_hist->back().move.get_to_sq()) : -1;

    // 6. Boucle de recherche
    for (int i = 0; i < list.count; ++i)
    {
        Move &m = list.pick_best_move(i);

        // --- Pruning facon Stockfish (qs_fut) : futilite + moveCount + SEE ---
        if (!in_check && engine_constants::search::QsFut)
        {
            if (!board.template is_move_legal<Us>(m))
                continue;
            ++qs_count;
            if (best_score > -engine_constants::eval::MateScore + engine_constants::search::MaxDepth)
            {
                const Piece target = (m.get_flags() == Move::EN_PASSANT_CAP) ? PAWN : m.get_to_piece();
                if (!m.is_promotion() && m.get_to_sq() != qs_prev_to && !board.gives_check(m))
                {
                    if (qs_count > 2)
                        continue;
                    const int fut_base = stand_pat + engine_constants::search::QsFutMargin;
                    const int fut_val = fut_base + Eval::get_piece_score(target);
                    if (fut_val <= alpha)
                    {
                        best_score = std::max(best_score, fut_val);
                        continue;
                    }
                    const int sv = see<Us>(m.get_to_sq(), target, m.get_from_piece(), m.get_from_sq());
                    if (sv < alpha - fut_base)
                    {
                        best_score = std::max(best_score, std::min(alpha, fut_base));
                        continue;
                    }
                }
                if (engine_constants::search::QsSee &&
                    see<Us>(m.get_to_sq(), target, m.get_from_piece(), m.get_from_sq()) < engine_constants::search::QsSeeThr)
                    continue;
            }
            qs_legal_done = true;
        }
        // --- DELTA PRUNING (Seulement hors échec) ---
        else if (!in_check)
        {
            Piece target = (m.get_flags() == Move::EN_PASSANT_CAP) ? PAWN : m.get_to_piece();
            int victim_val = Eval::get_piece_score(target);
            int promo_bonus = (m.get_flags() & Move::PROMOTION_MASK) ? 800 : 0;
            if (stand_pat + victim_val + promo_bonus + 200 < alpha)
                continue;
            int attacker = m.get_from_piece();

            if (Eval::get_piece_score(attacker) > victim_val)
            {
                if (see<Us>(m.get_to_sq(), static_cast<Piece>(target), static_cast<Piece>(attacker), m.get_from_sq()) < 0)
                    continue;
            }
        }

        if (!qs_legal_done && !board.template is_move_legal<Us>(m))
            continue;
        qs_legal_done = false;

        board.play<Us>(m);

        moves_searched++;
        // Appel récursif avec ply+1 pour la détection précise des mats
        int score = -qsearch<!Us>(-beta, -alpha, ply + 1);
        board.unplay<Us>(m);

        if (score >= beta)
        {
            int ret = beta;
            if (engine_constants::search::QsSoft && std::abs(score) < engine_constants::eval::MateScore - engine_constants::search::MaxDepth)
                ret = (462 * score + 562 * beta) / 1024;
            // Stockage avec normalisation du score de mat (via ply interne à store)
            shared_tt.store(board.get_hash(), 0, ply, ret, TT_BETA | qs_pv(), m, (engine_constants::search::TtEvalCache && !in_check ? int16_t(raw_eval_stack[ply]) : TTEntry::kNoEval));
            return ret;
        }

        if (score > best_score)
        {
            best_score = score;
            if (score > alpha)
            {
                alpha = score;
                best_move = m;
            }
        }
    }

    if (moves_searched == 0)
    {
        if (in_check)
        {
            int score = -engine_constants::eval::MateScore + ply;
            shared_tt.store(board.get_hash(), 0, ply, score, TT_EXACT, 0);
            return score;
        }
    }

    // 8. Sauvegarde TT finale
    flag = (best_score <= alpha_orig) ? TT_ALPHA : TT_EXACT;
    shared_tt.store(board.get_hash(), 0, ply, best_score, flag | qs_pv(), best_move, (engine_constants::search::TtEvalCache && !in_check ? int16_t(raw_eval_stack[ply]) : TTEntry::kNoEval));

    return best_score;
}
// Dans SearchWorker (ou inline)
inline int SearchWorker::score_capture(const Move &move) const
{

    int score = 0;

    if (move.get_flags() == Move::EN_PASSANT_CAP)
    {
        score = engine_constants::eval::MvvLvaTable[PAWN][PAWN];
    }
    else
    {
        score = engine_constants::eval::MvvLvaTable[move.get_to_piece()][move.get_from_piece()];
    }

    // Offset pour que les captures soient triées AVANT les coups calmes (killers, etc)
    score += 1000000;

    if (move.is_promotion())
    {
        // Bonus simple pour promotion (souvent Dame)
        score += 10000;
    }

    return score;
}

int SearchWorker::score_quiet_history(int raw_score, const Move &move, const Move &prev_move, const Move &prev_prev_move, Color us,
                                      const Move &p4, const Move &p6) const
{
    int score = raw_score + cont46(us, move, p4, p6) / 4;

    // Suites de coups : [coup precedent][coup courant], piece comprise.
    if (prev_move != 0)
        score += ch1(us, prev_move, move) / 2;
    if (prev_prev_move != 0)
        score += ch2(us, prev_prev_move, move) / 4;

    return score;
}

template int SearchWorker::qsearch<WHITE>(int alpha, int beta, int ply);
template int SearchWorker::qsearch<BLACK>(int alpha, int beta, int ply);