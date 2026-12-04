#pragma once

#include <algorithm>
#include <cstdlib>
#include <chrono>

#include <atomic>
#include <memory>
#include <cstring>

#include "engine/eval/tablebase.hpp"
#include "engine/config/config.hpp"
#include "engine/eval/pos_eval.hpp"
#include "engine/tt/transp_table.hpp"
#include "engine/eval/virtual_board.hpp"
#include "engine/utils/random.hpp"

class EngineManager;

// Diagnostic (ALCYON_TT_NO_CUTOFF=1) : la TT ne fournit plus que des COUPS,
// plus aucune coupure de score -- ni dans negamax ni dans qsearch. Sert a
// borner le gain maximal qu'un ordonnancement parfait pourrait rapporter : on
// compare le nombre de noeuds d'une recherche a TT vide a celui d'une
// re-recherche sur une TT deja remplie par une recherche de meme profondeur.
// Sans ce drapeau la seconde recherche gagnerait surtout par ses coupures, ce
// qui surestimerait massivement l'apport de l'ordonnancement.
namespace search
{
    // Diagnostic (ALCYON_ORDER_STATS=1, affiche par la commande UCI
    // "orderstats") : a quel RANG se trouve le coup qui provoque un
    // fail-high, et est-il tactique ou calme ?
    //
    // C'est la mesure qui dimensionne l'idee de reordonner la QUEUE de liste
    // (quiets et mauvaises captures) avec une tete policy : si la quasi-
    // totalite des coupures tombe sur les deux premiers coups, cette queue
    // est rarement atteinte et la reordonner ne peut rien rapporter. Si une
    // part notable tombe au rang 5 ou plus, il y a de la place.
    //
    // Buckets : rang 1, 2, 3, 4, 5-8, 9-16, 17+.
    constexpr int kCutoffBuckets = 7;
    inline std::atomic<long long> cutoff_tactical[kCutoffBuckets] = {};
    inline std::atomic<long long> cutoff_quiet[kCutoffBuckets] = {};

    // ALCYON_SEARCH_EXPERIMENTS (option CMake, off par defaut) : ces deux
    // interrupteurs n'existent que pour les mesures ci-dessus et pour
    // l'experience d'oracle d'ordonnancement. Ils etaient lus par
    // getenv une fois, mais la fonction restait un appel avec son garde
    // d'initialisation de static local -- teste a CHAQUE noeud pour
    // tt_cutoffs_enabled(). Hors build d'experimentation ils deviennent des
    // constantes, donc les conditions qui les portent disparaissent.
#ifdef ALCYON_SEARCH_EXPERIMENTS
    inline bool order_stats_enabled()
    {
        static const bool on = std::getenv("ALCYON_ORDER_STATS") != nullptr;
        return on;
    }
#else
    constexpr bool order_stats_enabled() { return false; }
#endif

    inline int cutoff_bucket(int rank)
    {
        if (rank <= 4) return rank - 1;
        if (rank <= 8) return 4;
        if (rank <= 16) return 5;
        return 6;
    }

    inline void record_cutoff(int rank, bool is_tactical)
    {
        const int b = cutoff_bucket(rank);
        (is_tactical ? cutoff_tactical : cutoff_quiet)[b].fetch_add(1, std::memory_order_relaxed);
    }

#ifdef ALCYON_SEARCH_EXPERIMENTS
    inline bool tt_cutoffs_enabled()
    {
        static const bool on = std::getenv("ALCYON_TT_NO_CUTOFF") == nullptr;
        return on;
    }
#else
    constexpr bool tt_cutoffs_enabled() { return true; }
#endif
}

// Historiques conserves d'une recherche a l'autre (PersistHistory) : une copie
// dans EngineManager, allouee une fois, rechargee dans chaque worker au depart
// d'une recherche et sauvee depuis le thread principal a la fin.
// Historique de suite de coups : [coup precedent : piece][case d'arrivee]
// [coup courant : piece][case d'arrivee], comme Stockfish (l'ancienne table
// ignorait la piece du coup courant). 1,6 Mo par camp : alloue sur le tas.
using ContHistTable = int[7][64][7][64];
// Historique des captures : [piece qui capture][case][piece capturee].
using CaptHistTable = int[7][64][7];

struct SavedHeuristics
{
    bool valid = false;
    int history_moves[2][64][64];
    Move counter_moves[2][7][64];
    ContHistTable continuation_hist_1[2];
    ContHistTable continuation_hist_2[2];
    CaptHistTable capture_hist[2];
    int corr_hist[2][16384];
};

struct SearchWorker
{
    const EngineManager &manager;
    // Ressources locales (Copie pour éviter les Data Races)
    VBoard board;

    // Ressources partagées (Références vers l'Orchestrateur)
    TranspositionTable &shared_tt;
    TableBase &shared_tb;
    std::atomic<bool> &shared_stop;
    std::atomic<long long> &global_nodes;
    const std::chrono::steady_clock::time_point start_time_ref;
    const int time_limit_ms_ref;
    const double (&lmr_table)[64][64];

    // Heuristiques locales (Thread-local)
    int history_moves[2][64][64];
    Move killer_moves[engine_constants::search::MaxDepth][2];
    Move counter_moves[2][7][64];
    // Tables lourdes (1,6 Mo par camp) : allouees une seule fois par
    // EngineManager (hist_pool) et pretees au worker, qui est reconstruit a
    // chaque recherche. Pas d'allocation par coup.
    ContHistTable *cont_hist_1;
    ContHistTable *cont_hist_2;
    CaptHistTable capture_hist[2];

    // Acces : coup precedent (piece, case d'arrivee), coup courant (piece, case).
    int &ch1(Color us, const Move &prev, const Move &m) { return cont_hist_1[us][prev.get_from_piece()][prev.get_to_sq()][m.get_from_piece()][m.get_to_sq()]; }
    int &ch2(Color us, const Move &prev, const Move &m) { return cont_hist_2[us][prev.get_from_piece()][prev.get_to_sq()][m.get_from_piece()][m.get_to_sq()]; }
    int ch1(Color us, const Move &prev, const Move &m) const { return cont_hist_1[us][prev.get_from_piece()][prev.get_to_sq()][m.get_from_piece()][m.get_to_sq()]; }
    int ch2(Color us, const Move &prev, const Move &m) const { return cont_hist_2[us][prev.get_from_piece()][prev.get_to_sq()][m.get_from_piece()][m.get_to_sq()]; }
    // Piece capturee (en passant : pion).
    static int captured_piece(const Move &m) { return m.get_flags() == Move::EN_PASSANT_CAP ? PAWN : m.get_to_piece(); }
    int &capt_hist(Color us, const Move &m) { return capture_hist[us][m.get_from_piece()][m.get_to_sq()][captured_piece(m)]; }
    int capt_hist(Color us, const Move &m) const { return capture_hist[us][m.get_from_piece()][m.get_to_sq()][captured_piece(m)]; }

    // Somme des historiques d'un coup calme (LMR, elagage) : 2 x principal
    // + les deux suites de coups, comme le statScore de Stockfish.
    int quiet_stat(Color us, const Move &m, const Move &prev, const Move &prev_prev) const
    {
        int s = 2 * history_moves[us][m.get_from_sq()][m.get_to_sq()];
        if (prev != 0)
            s += ch1(us, prev, m);
        if (prev_prev != 0)
            s += ch2(us, prev_prev, m);
        return s;
    }
    int cont_stat(Color us, const Move &m, const Move &prev, const Move &prev_prev) const
    {
        return (prev != 0 ? ch1(us, prev, m) : 0) + (prev_prev != 0 ? ch2(us, prev_prev, m) : 0);
    }
    // Historiques de suite aux plies 4 et 6 (nos propres coups, comme au ply 2,
    // d'ou la meme table ch2 -- Stockfish n'a qu'une table pour toutes les
    // distances). Zero si ContHist46 est coupe.
    int cont46(Color us, const Move &m, const Move &p4, const Move &p6) const
    {
        if (!engine_constants::search::sf14::ContHist46)
            return 0;
        return (p4 != 0 ? ch2(us, p4, m) : 0) + (p6 != 0 ? ch2(us, p6, m) : 0);
    }
    // Coup joue n plies avant le noeud courant (0 si l'historique est trop court).
    Move nth_prev_move(int n) const
    {
        const auto *h = board.get_history();
        return (h && static_cast<int>(h->size()) >= n) ? (*h)[h->size() - n].move : Move(0);
    }
    // Bonus d'historique : lineaire en profondeur, plafonne (Stockfish).
    static int hist_bonus(int depth)
    {
        namespace h = engine_constants::search::history;
        return std::clamp(h::BonusMul * depth - h::BonusSub, 0, h::BonusMax);
    }
    // Correction history (CorrHist) : [camp au trait][structure de pions], en 1/16 cp.
    int corr_hist[2][16384];
    int pawn_index() const
    {
        const Board &b = board;
        const std::uint64_t wp = b.get_piece_bitboard(WHITE, PAWN), bp = b.get_piece_bitboard(BLACK, PAWN);
        return static_cast<int>(engine::random::splitmix64(wp ^ (bp * 0x9E3779B97F4A7C15ULL)) & 16383);
    }
    template <Color Us>
    int correction() const
    {
        return engine_constants::search::CorrHist ? corr_hist[Us][pawn_index()] / 16 : 0;
    }
    template <Color Us>
    void update_correction(int diff, int depth)
    {
        const int max = 16 * engine_constants::search::CorrHistMax;
        int &e = corr_hist[Us][pawn_index()];
        const int w = std::min(depth + 1, 16);
        const int d = std::clamp(diff, -2 * engine_constants::search::CorrHistMax, 2 * engine_constants::search::CorrHistMax);
        e = std::clamp((e * (256 - w) + d * 16 * w) / 256, -max, max);
    }
    std::array<Move, engine_constants::search::MaxDepth> move_stack;

    // Pile de recherche : une evaluation statique par ply.
    //
    // Deux roles, et le second est celui qui justifie la structure :
    //  1. CACHE. Razoring, RFP et futility appelaient chacun
    //     Eval::prune_eval_relative sur la MEME position -- soit jusqu'a
    //     trois passes reseau identiques par noeud, puisque eval() ignore
    //     la fenetre alpha/beta qu'on lui passe (voir
    //     nnue/pos_eval.cpp : elle ne sert plus depuis la suppression de
    //     l'eval paresseuse). Le remplissage est PARESSEUX : un noeud qui
    //     n'evaluait pas n'evalue toujours pas, donc l'operation ne peut
    //     qu'enlever des evals, jamais en ajouter.
    //  2. improving. Comparer l'eval de ce noeud a celle de l'ancetre
    //     ply-2 (meme camp au trait) dit si notre position s'ameliore.
    //     Impossible sans garder les evals des ancetres.
    //
    // kEvalNone marque "pas encore calculee" : hors de portee d'un score
    // reel, tous bornes par eval::Inf.
    static constexpr int kEvalNone = 1 << 30;
    int static_eval_stack[engine_constants::search::MaxDepth + 8];
    // Eval brute (avant correction) du meme noeud, pour la memoriser en TT.
    int raw_eval_stack[engine_constants::search::MaxDepth + 8];
    // ttPv par ply (Stockfish ss->ttPv) et statScore du coup en cours de
    // recherche a ce ply (ss->statScore), lu par l'enfant pour son null move.
    bool tt_pv_stack[engine_constants::search::MaxDepth + 8];
    int stat_score_stack[engine_constants::search::MaxDepth + 8];

    // Métriques locales
    long long local_nodes = 0;
    // Compteur monotone (jamais remis a zero pendant la recherche) et effort
    // cumule par coup racine [from][to], pour la gestion du temps.
    long long nodes_total = 0;
    long long root_move_nodes[64][64] = {};
    int thread_id;

    Move best_root_move = 0;
    Move out_move = 0;

    int max_extended_depth;
    // Profondeur de l'iteration en cours (fixee a ply 0) : borne des extensions.
    int root_depth = 0;

    // CONSTRUCTEUR PRINCIPAL
    // Appelé par l'orchestrateur pour chaque thread
    SearchWorker(
        const EngineManager &e,
        const VBoard &b,
        TranspositionTable &tt,
        TableBase &tb,
        std::atomic<bool> &stop,
        std::atomic<long long> &nodes,
        const std::chrono::steady_clock::time_point &start_time,
        const int &time_limit,
        const double (&lmr)[64][64],
        int id,
        ContHistTable *c1,
        ContHistTable *c2)
        : manager(e),
          board(b), // Copie physique du plateau
          shared_tt(tt),
          shared_tb(tb),
          shared_stop(stop),
          global_nodes(nodes),
          start_time_ref(start_time),
          time_limit_ms_ref(time_limit),
          lmr_table(lmr),
          cont_hist_1(c1),
          cont_hist_2(c2),
          thread_id(id)
    {
        clear_heuristics();
    }

    // --- Méthodes de recherche ---
    template <Color Us>
    // cut_node : PREDICTION du type de noeud au sens de Knuth-Moore, portee
    // par la recursion PVS (voir les sites d'appel dans negamax.cpp). Elle a
    // le droit de se tromper : elle ne pilote que des heuristiques, jamais un
    // score ni une borne. Un noeud a fenetre nulle est cut ou all, et ce
    // booleen est exactement le bit qui les distingue.
    int negamax(int depth, int alpha, int beta, int ply, bool allow_null, bool cut_node, Move excluded_move = 0);
    inline int negamax(int depth, int alpha, int beta, int ply)
    {
        if (board.get_side_to_move() == WHITE)
        {
            return negamax<WHITE>(depth, alpha, beta, ply, true, false);
        }
        return negamax<BLACK>(depth, alpha, beta, ply, true, false);
    }

    template <Color Us>
    int qsearch(int alpha, int beta, int ply);

    // --- Heuristiques ---
    void load_heuristics(const SavedHeuristics &h, int shift)
    {
        const int d = 1 << shift;
        for (int c = 0; c < 2; ++c)
            for (int i = 0; i < 64; ++i)
                for (int j = 0; j < 64; ++j)
                    history_moves[c][i][j] = h.history_moves[c][i][j] / d;
        std::memcpy(counter_moves, h.counter_moves, sizeof(counter_moves));
        std::memcpy(corr_hist, h.corr_hist, sizeof(corr_hist)); // pas de vieillissement : c'est une moyenne
        constexpr std::size_t kCont = 2 * sizeof(ContHistTable) / sizeof(int);
        int *dst1 = &cont_hist_1[0][0][0][0][0], *dst2 = &cont_hist_2[0][0][0][0][0];
        const int *src1 = &h.continuation_hist_1[0][0][0][0][0], *src2 = &h.continuation_hist_2[0][0][0][0][0];
        for (std::size_t k = 0; k < kCont; ++k)
            dst1[k] = src1[k] / d, dst2[k] = src2[k] / d;
        int *dc = &capture_hist[0][0][0][0];
        const int *sc = &h.capture_hist[0][0][0][0];
        for (std::size_t k = 0; k < sizeof(capture_hist) / sizeof(int); ++k)
            dc[k] = sc[k] / d;
    }
    void save_heuristics(SavedHeuristics &h) const
    {
        std::memcpy(h.history_moves, history_moves, sizeof(history_moves));
        std::memcpy(h.counter_moves, counter_moves, sizeof(counter_moves));
        std::memcpy(h.continuation_hist_1, cont_hist_1, 2 * sizeof(ContHistTable));
        std::memcpy(h.continuation_hist_2, cont_hist_2, 2 * sizeof(ContHistTable));
        std::memcpy(h.capture_hist, capture_hist, sizeof(capture_hist));
        std::memcpy(h.corr_hist, corr_hist, sizeof(corr_hist));
        h.valid = true;
    }
    void clear_heuristics()
    {
        std::memset(history_moves, 0, sizeof(history_moves));
        std::memset(killer_moves, 0, sizeof(killer_moves));
        std::memset(counter_moves, 0, sizeof(counter_moves));
        std::memset(cont_hist_1, 0, 2 * sizeof(ContHistTable));
        std::memset(cont_hist_2, 0, 2 * sizeof(ContHistTable));
        std::memset(capture_hist, 0, sizeof(capture_hist));
        std::memset(corr_hist, 0, sizeof(corr_hist));
        for (int i = 0; i < engine_constants::search::MaxDepth + 8; ++i)
        {
            static_eval_stack[i] = kEvalNone;
            tt_pv_stack[i] = false;
            stat_score_stack[i] = 0;
        }
    }

    // Gravite : l'entree est attiree vers 0 proportionnellement a sa valeur,
    // donc bornee dans +/-HistMax sans clamp et auto-decroissante. Remplace
    // l'ancien couple (bonus non borne, malus clampe) qui saturait les tables
    // vers le haut et figeait l'ordonnancement en milieu de partie -- et du
    // meme coup age_history() et son /= 8.
    static void update_hist(int &entry, int bonus)
    {
        const int max = engine_constants::search::move_ordering::HistMax;
        bonus = std::clamp(bonus, -max, max);
        entry += bonus - entry * std::abs(bonus) / max;
    }

    // --- utilitaires ---
    template <Color Us>
    int score_move(const Move &move, const Move &tt_move, int ply, const Move &prev_move) const;
    int score_capture(const Move &move) const;
    int score_quiet_history(int raw_score, const Move &move, const Move &prev_move, const Move &prev_prev_move, Color us,
                            const Move &p4 = Move(0), const Move &p6 = Move(0)) const;
    // Bit ttPv a reporter dans une entree de quiescence : celui de l'entree deja
    // presente (Stockfish : pvHit), pour ne pas l'effacer en la remplacant.
    std::uint8_t qs_pv() const
    {
        return (engine_constants::search::sf14::TtPv && shared_tt.probe_pv(board.get_hash())) ? kTTPvBit : 0;
    }
    template <Color Side>
    int see(int sq, Piece target, Piece attacker, int from_sq) const;
    std::string get_pv_line(int depth);
    std::string get_pv_line_with_root(Move root_move, int depth);
    int negamax_with_aspiration(int depth, int last_score);
    int failed_high_cnt = 0;

    inline VBoard &get_board()
    {
        return board;
    }

    void iterative_deepening();

    TranspositionTable &get_tt()
    {
        return shared_tt;
    }
    bool check_stop();
};