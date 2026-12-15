#pragma once

#include <array>
#include <fstream>
#include <chrono>
#include <expected>
#include <iostream>
#include <limits>
#include <vector>
#include <charconv>
#include <cctype>

#include "common/file.hpp"
#include "common/logger.hpp"
#include "core/board/board.hpp"
#include "core/move/generator/move_generator.hpp"

#include "core/board/zobrist.hpp"
#include "engine/eval/book.hpp"
#include "engine/engine_manager.hpp"
#include "engine/config/config.hpp"

#ifdef ALCYON_HAS_GUI
#include "interface/gui.hpp"
#endif
#ifdef SPSA_TUNING
#include "interface/uci_option.hpp"
#endif

#ifdef TEXEL_TUNING
#include "engine/eval/tuning/texel_tuning.hpp"
#endif
class UCI
{
    VBoard b;
    EngineManager e;
#ifdef SPSA_TUNING
    std::vector<UCIOption<int>> int_options;
    std::vector<UCIOption<double>> double_options;
#endif
    bool ponder_enabled = true;
    // "setoption name OwnBook value false" : indispensable pour generer des
    // donnees d'entrainement, sinon l'ouverture de chaque partie est
    // etiquetee par data/komodo.bin au lieu de la recherche (voir parse_go).
    bool own_book = true;
    // "Move Overhead" etait annonce comme option UCI et JAMAIS lu (marque
    // //@TODO). Le manager de tournoi le reglait, le moteur l'ignorait, donc
    // il depassait systematiquement son budget reel de la latence de
    // process/pipe -- un risque de perte au temps en partie reelle.
    int move_overhead = 100;

    static bool parse_int(const std::string &s, int &out)
    {
        const char *begin = s.data();
        const char *end = s.data() + s.size();

        while (begin < end && std::isspace(static_cast<unsigned char>(*begin)))
            ++begin;

        while (end > begin && std::isspace(static_cast<unsigned char>(*(end - 1))))
            --end;

        auto [ptr, ec] = std::from_chars(begin, end, out);
        return ec == std::errc() && ptr == end;
    }

    std::expected<int, Move::MoveError> parse_position(VBoard &board, std::istringstream &is)
    {
        std::string token;
        is >> token;

        if (token == "startpos")
        {
            board.load_fen(constants::FenInitPos);
        }
        else if (token == "fen")
        {
            std::string fen;
            // Lire les 6 parties du FEN
            for (int i = 0; i < 6; ++i)
            {
                is >> token;
                fen += token + " ";
            }
            board.load_fen(fen);
        }

        // Lire les coups optionnels
        if (is >> token && token == "moves")
        {
            while (is >> token)
            {
                auto expected_move = Board::parse_move_uci(token, board);
                if (expected_move.has_value())
                {
                    board.play(expected_move.value());
                }
                else
                {
                    std::println(std::cerr, "info string Error parsing move {}: error code {}",
                                 token, (int)expected_move.error());
                    std::cerr << std::flush;
                    return std::unexpected(expected_move.error());
                }
            }
        }
        return 0;
    }

    void parse_go(VBoard &board, EngineManager &engine, std::istringstream &is)
    {
        std::string token;
        bool is_ponder = false;
        bool is_infinite = false;
        int wtime = -1, btime = -1, winc = 0, binc = 0, movetime = -1, depth = -1, movestogo = -1;

        // Lecture des options UCI
        while (is >> token)
        {
            if (token == "ponder")
                is_ponder = true;
            else if (token == "wtime")
                is >> wtime;
            else if (token == "btime")
                is >> btime;
            else if (token == "winc")
                is >> winc;
            else if (token == "binc")
                is >> binc;
            else if (token == "movetime")
                is >> movetime;
            else if (token == "movestogo")
                is >> movestogo;
            else if (token == "depth")
                is >> depth;
            else if (token == "infinite")
                is_infinite = true;
        }

        logs::debug << "info string DEBUG: Checking Book..." << std::endl;
        logs::debug << "info string DEBUG: My Hash is " << std::hex << board.polyglot_key() << std::dec << std::endl;
        if (!is_infinite && !is_ponder && own_book)
        {
            Move book_move = Book::probe(board);

            if (book_move.get_value() != 0)
            {
                logs::debug << "info string DEBUG: Book Move Found!" << std::endl;
                if (board.is_move_pseudo_legal(book_move) && board.is_move_legal(book_move))
                {
                    logs::uci << "bestmove " << book_move.to_uci() << std::endl;
                    return;
                }
            }
            else
            {
                logs::debug << "info string DEBUG: No move found in book." << std::endl;
            }
        }
        if (!is_infinite && !is_ponder && std::popcount(board.get_occupancy<NO_COLOR>()) <= engine_constants::eval::SyzygyMaxPieces)
        {
            logs::debug << "info string DEBUG: Checking TB..." << std::endl;
            TableBase::RootResult r = e.get_tb().probe_root(board);
            if (r.move != 0)
            {
                logs::uci << "bestmove " << r.move.to_uci() << std::endl;
                return;
            }
        }

        // Time Management
        //
        // Deux limites desormais (voir engine_constants::search::time) :
        //  - SOUPLE : on ne demarre pas une nouvelle iteration au-dela.
        //  - DURE   : on avorte une iteration en cours.
        // Une seule limite faisait demarrer des iterations infinissables,
        // avortees a mi-chemin, dont le travail etait perdu.
        //
        // La limite souple n'est posee que pour un vrai controle de temps
        // (wtime/btime). Avec movetime ou "go depth", l'appelant demande une
        // duree ou une profondeur precise : on la respecte telle quelle.
        namespace tc = engine_constants::search::time;
        int time_to_think = 5000;
        int soft_ms = 0;

        if (depth != -1 && movetime == -1 && wtime == -1)
        {
            // "go depth N" : la profondeur mord, pas le temps. Le champ depth
            // etait parse puis jamais relu -- toute recherche sans
            // movetime/wtime tournait 5 s quelle que soit la profondeur.
            time_to_think = std::numeric_limits<int>::max() / 2;
        }
        else if (movetime != -1)
        {
            time_to_think = movetime - move_overhead;
        }
        else if (wtime != -1)
        {
            const int my_time = (board.get_side_to_move() == WHITE) ? wtime : btime;
            const int my_inc = (board.get_side_to_move() == WHITE) ? winc : binc;
            // Budget reellement disponible : l'horloge moins la latence que
            // l'arbitre nous compte en plus.
            const int usable = std::max(1, my_time - move_overhead);
            // movestogo n'etait pas parse du tout : en cadence par periodes
            // le moteur etait aveugle. Avec, on repartit sur les coups
            // restants ; sans, on retombe sur le diviseur fixe.
            const int share = (movestogo > 0) ? std::max(1, usable / std::max(1, movestogo))
                                              : usable / tc::BaseDivisor;
            soft_ms = share + (my_inc * tc::IncrementFraction) / 100;
            time_to_think = std::min(soft_ms * tc::HardFactor, (usable * tc::HardClampPercent) / 100);
            time_to_think = std::max(time_to_think, soft_ms);
        }

        if (time_to_think < 20)
            time_to_think = 20;

        if (is_infinite)
        {
            engine.start_search(0, false, true);
            return;
        }
        engine.start_search(time_to_think, is_ponder && ponder_enabled, is_infinite, ponder_enabled,
                            depth > 0 ? depth : 0, soft_ms);
    }

    void set_option(std::istringstream &is)
    {
        // La recherche tourne sur un thread de fond (engine_manager.hpp) et la
        // boucle UCI continue de lire l'entree pendant ce temps. Or plusieurs
        // options REALLOUENT de l'etat partage -- "Hash" remplace la table de
        // transposition par un make_unique, liberant celle que le thread de
        // recherche est en train de lire et d'ecrire. Usage apres liberation,
        // dont le resultat observe est soit un coup corrompu (34 parties
        // perdues sur "illegal move"), soit un abandon du processus (15
        // parties), les deux uniquement sous forte charge -- plus le moteur
        // met de temps a finir, plus la fenetre est large.
        //
        // Le gestionnaire de "position" appelait deja e.stop() ; celui de
        // "setoption" ne le faisait pas. On attend ici la FIN reelle de la
        // recherche, une fois pour toutes les options : en regler une en plein
        // calcul n'a de toute facon aucun sens.
        e.stop_and_join();

        std::string word, name, value, option;
        std::string content = is.str();
        bool handled = false;

#ifdef SPSA_TUNING
        for (UCIOption<int> &int_option : int_options)
        {
            std::istringstream content_copy(content);
            if (int_option.parse_input(content_copy))
            {
                logs::debug << "Input parsed : " << int_option.get_name() << std::endl;
                handled = true;
                return;
            }
        }
        for (UCIOption<double> &double_option : double_options)
        {
            std::istringstream content_copy(content);
            if (double_option.parse_input(content_copy))
            {
                logs::debug << "Input parsed : " << double_option.get_name() << std::endl;
                handled = true;
                return;
            }
        }
#endif

        while (is >> word)
        {
            if (word == "name")
            {
                name.clear();
                while (is >> word && word != "value")
                    name += word + " ";
            }
            if (word == "value")
            {
                value.clear();
                while (is >> word)
                    value += word + " ";
            }
        }

        if (name == "Threads ")
        {
            int threads = 0;
            if (parse_int(value, threads))
            {
                e.set_threads(threads);
            }
            else
            {
                logs::uci << "info string error: cannot set option Threads to value " << value << std::endl;
            }
            handled = true;
        }
        else if (name == "Ponder ")
        {
            ponder_enabled = (value == "true ");
            handled = true;
        }
        else if (name == "Hash ")
        {
            int size = 0;
            if (parse_int(value, size))
            {
                e.get_tt().resize(size);
                logs::debug << "info string Hash table resized" << std::endl;
            }
            else
            {
                logs::uci << "info string error: cannot set option Hash to value " << value << std::endl;
            }
            handled = true;
        }
        else if (name == "Clear Hash ")
        {
            e.get_tt().clear();
            logs::debug << "info string Hash table cleared" << std::endl;
            handled = true;
        }
        else if (name == "Move Overhead ")
        {
            int overhead = 0;
            if (parse_int(value, overhead) && overhead >= 0 && overhead <= 1000)
                move_overhead = overhead;
            else
                logs::uci << "info string error: Move Overhead must be 0..1000" << std::endl;
            handled = true;
        }
        else if (name == "OwnBook ")
        {
            own_book = (value == "true ");
            handled = true;
        }

        if (!handled && !name.empty())
        {
            logs::uci << "info string error: unknown option " << name << std::endl;
        }
    }

    void run_bench(std::istringstream &is)
    {
        static constexpr std::array<const char *, 16> bench_fens = {
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
            "r3k2r/p1ppqpb1/bn2pnp1/2pP4/1p2P3/2N2N2/PPQBBPPP/R3K2R w KQkq - 0 1",
            "4rrk1/2p2ppp/p1np1q2/1p2p3/4P3/1NN1BP2/PPP2QPP/3RR1K1 w - - 0 1",
            "r3q1k1/1b1n1ppp/p2pr3/1pp1p3/4P3/1PN1BN1P/PBP1QPP1/2KR3R w - - 0 1",
            "2r2rk1/pp1n1pp1/2pb1q1p/3p4/3P4/2PBPN2/PPQ2PPP/2R2RK1 w - - 0 1",
            "r2q1rk1/pp2bppp/2n2n2/2bp4/2P5/1PN1PN2/PB1QBPPP/2R2RK1 w - - 0 1",
            "r4rk1/pp1n1ppp/2pb1q2/3p4/3P4/2PBPN2/PPQ2PPP/R4RK1 w - - 0 1",
            "2r2rk1/1bq1bpp1/p2ppn1p/1p6/3NP3/1BN1BP2/PPQ2P1P/2RR2K1 w - - 0 1",
            "r1bq1rk1/pp2ppbp/2np1np1/8/2PNP3/2N1B3/PP2BPPP/R2Q1RK1 w - - 0 1",
            "r2q1rk1/pp1n1ppp/2pbpn2/8/2PP4/2N1PN2/PP2BPPP/R1BQ1RK1 w - - 0 1",
            "r1bq1rk1/1p2bppp/p1np1n2/2p1p3/2P1P3/1PN1BN1P/PB1QBPP1/2RR2K1 w - - 0 1",
            "r4rk1/1pp1qppp/p1np1n2/4p3/2P1P3/1PN1BN1P/PB1Q1PP1/2KR3R w - - 0 1",
            "2r2rk1/pp1n1ppp/2pb1q2/3p4/3P4/2PBPN2/PPQ2PPP/2R1R1K1 w - - 0 1",
            "r1bq1rk1/pp2ppbp/2np1np1/8/2PNP3/2N1B3/PP2BPPP/2RQ1RK1 w - - 0 1",
            "r2q1rk1/pp2bppp/2n2n2/2bp4/2P5/1PN1PN2/PB1QBPPP/2R2RK1 b - - 0 1",
            "8/5pk1/1p1p2p1/2pP1p1p/2P2P1P/1P4P1/5K2/8 w - - 0 1",
        };

        int bench_depth = 4;
        std::string arg;
        if (is >> arg)
        {
            if (!parse_int(arg, bench_depth))
            {
                bench_depth = 4;
                logs::debug << "info string bench: invalid depth, using default 4" << std::endl;
            }
        }

        // Second argument optionnel : un fichier de positions (une par ligne,
        // FEN ou EPD). Les 16 FEN ci-dessus sont trop peu nombreuses pour
        // qu'un compte de noeuds soit stable -- l'ordonnancement se propage
        // en cascade et le total saute de 13 % d'une valeur de parametre a
        // l'autre sans ordre stable. Quelques centaines de positions moyennent
        // cette cascade.
        std::vector<std::string> file_fens;
        std::string fen_path;
        if (is >> fen_path)
        {
            std::ifstream f(fen_path);
            std::string line;
            while (std::getline(f, line))
            {
                if (line.empty() || line[0] == '#')
                    continue;
                // EPD : on garde les 4 premiers champs et on force les
                // compteurs, les opcodes suivants ne nous interessent pas.
                std::istringstream ls(line);
                std::string board, stm, castle, ep;
                if (!(ls >> board >> stm >> castle >> ep))
                    continue;
                file_fens.push_back(board + " " + stm + " " + castle + " " + ep + " 0 1");
            }
            if (file_fens.empty())
                logs::uci << "info string bench: no position read from " << fen_path << std::endl;
        }

        if (bench_depth < 1)
            bench_depth = 1;
        if (bench_depth >= engine_constants::search::MaxDepth)
            bench_depth = engine_constants::search::MaxDepth - 1;

        e.stop();
        e.wait();

        long long total_nodes = 0;
        long long total_time_ms = 0;

        const size_t n_pos = file_fens.empty() ? bench_fens.size() : file_fens.size();

        logs::uci << "info string bench start depth " << bench_depth << " positions " << n_pos << std::endl;

        for (size_t i = 0; i < n_pos; ++i)
        {
            VBoard bench_board;
            bench_board.load_fen(file_fens.empty() ? bench_fens[i] : file_fens[i].c_str());
            e.clear();

            auto result = e.run_benchmark_fixed_depth(bench_board, bench_depth);
            total_nodes += result.nodes;
            total_time_ms += result.elapsed_ms;

            logs::uci << "info string bench " << (i + 1) << "/" << n_pos
                      << " nodes " << result.nodes
                      << " nps " << result.nps
                      << " time " << result.elapsed_ms << "ms"
                      << " bestmove " << (result.best_move.get_value() == 0 ? "(none)" : result.best_move.to_uci())
                      << std::endl;
        }

        const long long safe_total_time = std::max<long long>(1, total_time_ms);
        const long long total_nps = total_nodes * 1000 / safe_total_time;

        logs::uci << "info string bench done time " << total_time_ms << "ms nps " << total_nps << std::endl;
        logs::uci << total_nodes << " nodes " << total_nps << " nps" << std::endl;
    }

    void run_eval(std::istream &is)
    {
        int n{0};
        std::string token;
        while (is >> token)
        {
            ++n;
        }
        if (n > 0)
        {
            logs::error << "[ERROR] invalid arguments. Usage : 'eval'";
            return;
        }
        int score;
        if (b.get_side_to_move() == WHITE)
        {
            score = Eval::eval_relative<WHITE>(b, -engine_constants::eval::Inf, engine_constants::eval::Inf);
        }
        else
        {
            score = Eval::eval_relative<BLACK>(b, -engine_constants::eval::Inf, engine_constants::eval::Inf);
        }
        logs::uci << "score: " << score << std::endl;
    }

public:
    UCI() : b(), e(b)
    {
        MoveGen::initialize_bitboard_tables();
        init_zobrist();
        b.load_fen(constants::FenInitPos);
        Book::init(file::get_data_path("komodo.bin"));
#ifdef SPSA_TUNING
        int_options = {
            UCIOption<int>(&engine_constants::search::aspiration::EnableDepth, "aspiration_enable_depth", 1, 63),
            UCIOption<int>(&engine_constants::search::aspiration::MidDepth, "aspiration_mid_depth", 1, 63),
            UCIOption<int>(&engine_constants::search::aspiration::HighDepth, "aspiration_high_depth", 1, 63),
            UCIOption<int>(&engine_constants::search::aspiration::SmallDelta, "aspiration_small_delta", 1, 1000),
            UCIOption<int>(&engine_constants::search::aspiration::MidDelta, "aspiration_mid_delta", 1, 1000),
            UCIOption<int>(&engine_constants::search::aspiration::HighDelta, "aspiration_high_delta", 1, 2000),
            UCIOption<int>(&engine_constants::search::aspiration::WidenMinDelta, "aspiration_widen_min_delta", 1, 1000),
            UCIOption<int>(&engine_constants::search::aspiration::WidenMaxDelta, "aspiration_widen_max_delta", 50, 10000),
            UCIOption<int>(&engine_constants::search::aspiration::MaxIterations, "aspiration_max_iterations", 1, 20),
            UCIOption<int>(&engine_constants::search::aspiration::MateWindowMargin, "aspiration_mate_window_margin", 1, 1000),

            UCIOption<int>(&engine_constants::search::razoring::MaxDepth, "razoring_max_depth"),
            UCIOption<int>(&engine_constants::search::razoring::MarginDepthFactor, "razoring_depth_factor"),
            UCIOption<int>(&engine_constants::search::razoring::MarginConst, "razoring_margin_const"),

            UCIOption<int>(&engine_constants::search::reverse_futility_pruning::MaxDepth, "rfp_max_depth"),
            UCIOption<int>(&engine_constants::search::reverse_futility_pruning::MarginDepthFactor, "rfp_marg_d_fact"),
            UCIOption<int>(&engine_constants::search::reverse_futility_pruning::MarginConst, "rfp_marg_const"),

            UCIOption<int>(&engine_constants::search::internal_iterative_reduction::MinDepth, "iir_min_depth"),
            UCIOption<int>(&engine_constants::search::internal_iterative_reduction::Reduction, "iir_reduction"),

            UCIOption<int>(&engine_constants::search::CheckExtension, "check_extension", 0, 1),
            UCIOption<int>(&engine_constants::search::PersistHistory, "persist_history", 0, 1),
            UCIOption<int>(&engine_constants::search::PersistHistoryShift, "persist_history_shift", 0, 8),
            UCIOption<int>(&engine_constants::search::CorrHist, "corr_hist", 0, 1),
            UCIOption<int>(&engine_constants::search::CorrHistMax, "corr_hist_max", 0, 1000),
            UCIOption<int>(&engine_constants::search::sf14::TtPv, "sf14_tt_pv", 0, 1),
            UCIOption<int>(&engine_constants::search::sf14::TtPvLmr, "tt_pv_lmr", 0, 3072),
            UCIOption<int>(&engine_constants::search::sf14::TtPvNmp, "tt_pv_nmp", 0, 500),
            UCIOption<int>(&engine_constants::search::sf14::ContHist46, "cont_hist_46", 0, 1),
            UCIOption<int>(&engine_constants::search::sf14::ProbCut, "probcut", 0, 1),
            UCIOption<int>(&engine_constants::search::sf14::ProbCutMinDepth, "probcut_min_depth", 3, 10),
            UCIOption<int>(&engine_constants::search::sf14::ProbCutReduce, "probcut_reduce", 2, 6),
            UCIOption<int>(&engine_constants::search::sf14::ProbCutMargin, "probcut_margin", 50, 500),
            UCIOption<int>(&engine_constants::search::sf14::ProbCutImproving, "probcut_improving", 0, 150),
            UCIOption<int>(&engine_constants::search::sf14::TtCaptureLmr, "tt_capture_lmr", 0, 3072),
            UCIOption<int>(&engine_constants::search::sf14::NmpStat, "nmp_stat", 0, 1),
            UCIOption<int>(&engine_constants::search::sf14::NmpStatMax, "nmp_stat_max", 1000, 20000),
            UCIOption<int>(&engine_constants::search::sf14::FailedHighCnt, "failed_high_cnt", 0, 1),
            UCIOption<int>(&engine_constants::search::sf14::AspSf, "asp_sf", 0, 1),
            UCIOption<int>(&engine_constants::search::sf14::AspBase, "asp_base", 5, 60),
            UCIOption<int>(&engine_constants::search::sf14::AspDiv, "asp_div", 2048, 65536),
            UCIOption<int>(&engine_constants::search::sf14::AspGrowAdd, "asp_grow_add", 0, 30),
            UCIOption<int>(&engine_constants::search::null_move_pruning::MinDepth, "nmp_min_depth"),
            UCIOption<int>(&engine_constants::search::null_move_pruning::RConst, "nmp_r_const"),
            UCIOption<int>(&engine_constants::search::null_move_pruning::RDiv, "nmp_r_div"),
            UCIOption<int>(&engine_constants::search::null_move_pruning::EvalGate, "nmp_eval_gate", 0, 1),
            UCIOption<int>(&engine_constants::search::null_move_pruning::CutNodeOnly, "nmp_cut_only", 0, 1),
            UCIOption<int>(&engine_constants::search::null_move_pruning::EvalMargin, "nmp_eval_margin", 0, 800),
            UCIOption<int>(&engine_constants::search::null_move_pruning::EvalDepthFactor, "nmp_eval_depth", 0, 60),
            UCIOption<int>(&engine_constants::search::null_move_pruning::EvalImproving, "nmp_eval_improving", 0, 200),

            UCIOption<int>(&engine_constants::search::futility_pruning::MaxDepth, "fp_max_depth"),
            UCIOption<int>(&engine_constants::search::futility_pruning::MarginConst, "fp_margin_const"),
            UCIOption<int>(&engine_constants::search::futility_pruning::MarginDepthFactor, "fp_margin_d_fact"),

            UCIOption<int>(&engine_constants::search::singular::MinDepth, "singular_min_depth"),

            UCIOption<int>(&engine_constants::search::null_move_reduction::MaxDepth, "nmr_max_depth"),
            UCIOption<int>(&engine_constants::search::null_move_reduction::MaxMovesConst, "nmr_max_moves_const"),

            UCIOption<int>(&engine_constants::search::late_move_reduction::MinDepth, "lmr_min_depth"),
            UCIOption<int>(&engine_constants::search::late_move_reduction::MinMovesSearched, "lmr_min_moves_searched"),
            UCIOption<int>(&engine_constants::search::late_move_reduction::MaxDepthReduction, "lmr_max_depth_reduction"),
            UCIOption<int>(&engine_constants::search::late_move_reduction::NoTTMoveBonus, "lmr_no_tt_move_bonus"),
            UCIOption<int>(&engine_constants::search::late_move_reduction::CutNodeBonus, "lmr_cut_node_bonus", 0, 6),
            UCIOption<int>(&engine_constants::search::late_move_reduction::NotImprovingBonus, "lmr_not_improving_bonus", 0, 3),

            UCIOption<int>(&engine_constants::search::TtEvalRefine, "tt_eval_refine", 0, 7),
            UCIOption<int>(&engine_constants::search::TtEvalDepthGap, "tt_eval_gap", 0, 99),
            UCIOption<int>(&engine_constants::search::TtNmpSkip, "tt_nmp_skip", 0, 1),
            UCIOption<int>(&engine_constants::search::TtEvalCache, "tt_eval_cache", 0, 1),
            UCIOption<int>(&engine_constants::search::TtFailLowMove, "tt_faillow_move", 0, 1),
            UCIOption<int>(&engine_constants::search::ImprovingFull, "improving_full", 0, 1),
            UCIOption<int>(&engine_constants::search::QsFut, "qs_fut", 0, 1),
            UCIOption<int>(&engine_constants::search::QsFutMargin, "qs_fut_margin", 0, 1000),
            UCIOption<int>(&engine_constants::search::QsSee, "qs_see", 0, 1),
            UCIOption<int>(&engine_constants::search::QsSeeThr, "qs_see_thr", -1000, 0),
            UCIOption<int>(&engine_constants::search::QsSoft, "qs_soft", 0, 1),
            UCIOption<int>(&engine_constants::search::QsTtVal, "qs_ttval", 0, 1),
            UCIOption<int>(&engine_constants::search::RfpSoft, "rfp_soft", 0, 2),
            UCIOption<int>(&engine_constants::search::RfpNoTtPv, "rfp_nottpv", 0, 1),
            UCIOption<int>(&engine_constants::search::sf14::LmrTtPvPv, "lmr_ttpv_pv", 0, 4096),
            UCIOption<int>(&engine_constants::search::sf14::LmrTtPvAbove, "lmr_ttpv_above", 0, 4096),
            UCIOption<int>(&engine_constants::search::sf14::LmrTtPvDeep, "lmr_ttpv_deep", 0, 4096),
            UCIOption<int>(&engine_constants::search::sf14::LmrTtPvDeepCut, "lmr_ttpv_deepcut", 0, 4096),
            UCIOption<int>(&engine_constants::search::sf14::LmrTtPvAdd, "lmr_ttpv_add", 0, 4096),
            UCIOption<int>(&engine_constants::search::FusedAccUpdate, "fused_acc", 0, 1),
            UCIOption<int>(&engine_constants::search::SparseL1, "sparse_l1", 0, 1),
            UCIOption<int>(&engine_constants::search::RefreshCache, "refresh_cache", 0, 1),
            UCIOption<int>(&engine_constants::search::EvalScale, "eval_scale", 50, 200),
            UCIOption<int>(&engine_constants::search::TtNmpGap, "tt_nmp_gap", 0, 99),
            UCIOption<int>(&engine_constants::search::TtLmrBound, "tt_lmr_bound", 0, 7),
            UCIOption<int>(&engine_constants::search::time::NodeBase, "tm_node_base", 0, 400),
            UCIOption<int>(&engine_constants::search::time::NodeSlope, "tm_node_slope", 0, 400),
            UCIOption<int>(&engine_constants::search::time::ScoreSlope, "tm_score_slope", 0, 400),
            UCIOption<int>(&engine_constants::search::time::ScoreMin, "tm_score_min", 10, 100),
            UCIOption<int>(&engine_constants::search::time::ScoreMax, "tm_score_max", 100, 400),
            UCIOption<int>(&engine_constants::search::time::TmMlp, "tm_mlp", 0, 1),
            UCIOption<int>(&engine_constants::search::time::TmMlpRef, "tm_mlp_ref", 0, 500),
            UCIOption<int>(&engine_constants::search::time::TmMlpGamma, "tm_mlp_gamma", 0, 200),
            UCIOption<int>(&engine_constants::search::time::TmMlpMin, "tm_mlp_min", 10, 100),
            UCIOption<int>(&engine_constants::search::time::TmMlpMax, "tm_mlp_max", 100, 500),
            UCIOption<int>(&engine_constants::search::reverse_futility_pruning::ImprovingDepthBonus, "rfp_improving_d_bonus", 0, 3),
            UCIOption<int>(&engine_constants::search::futility_pruning::ImprovingDepthBonus, "fp_improving_d_bonus", 0, 3),
            UCIOption<int>(&engine_constants::search::null_move_reduction::NotImprovingDiv, "nmr_not_improving_div", 1, 4),

            UCIOption<int>(&engine_constants::search::move_ordering::HistMax, "hist_max", 256, 65536),
            UCIOption<int>(&engine_constants::search::move_ordering::KillerScore, "killer_score", 0, 65536),
            UCIOption<int>(&engine_constants::search::move_ordering::CounterScore, "counter_score", 0, 65536),

            UCIOption<int>(&engine_constants::search::see_pruning::MaxDepth, "see_pruning_max_depth"),
            UCIOption<int>(&engine_constants::search::see_pruning::ThresholdDepthFactor, "threshold_depth_factor"),

            // Mecanismes Stockfish (branche sf-search)
            UCIOption<int>(&engine_constants::search::history::BonusMul, "hist_bonus_mul", 0, 1000),
            UCIOption<int>(&engine_constants::search::history::BonusSub, "hist_bonus_sub", 0, 2000),
            UCIOption<int>(&engine_constants::search::history::BonusMax, "hist_bonus_max", 0, 4096),
            UCIOption<int>(&engine_constants::search::history::CaptHistDiv, "capt_hist_div", 1, 256),
            UCIOption<int>(&engine_constants::search::lmr2::Enable, "lmr2_enable", 0, 1),
            UCIOption<int>(&engine_constants::search::lmr2::MinMoves, "lmr2_min_moves", 1, 10),
            UCIOption<int>(&engine_constants::search::lmr2::Pv, "lmr2_pv", 0, 8192),
            UCIOption<int>(&engine_constants::search::lmr2::Cut, "lmr2_cut", 0, 8192),
            UCIOption<int>(&engine_constants::search::lmr2::NotImproving, "lmr2_not_improving", 0, 8192),
            UCIOption<int>(&engine_constants::search::lmr2::NoTT, "lmr2_no_tt", 0, 8192),
            UCIOption<int>(&engine_constants::search::lmr2::Capture, "lmr2_capture", 0, 8192),
            UCIOption<int>(&engine_constants::search::lmr2::HistDiv, "lmr2_hist_div", 256, 131072),
            UCIOption<int>(&engine_constants::search::lmr2::DeeperMargin, "lmr2_deeper_margin", 0, 1000),
            UCIOption<int>(&engine_constants::search::lmr2::ShallowerMargin, "lmr2_shallower_margin", 0, 1000),
            UCIOption<int>(&engine_constants::search::move_pruning::Enable, "mp_enable", 0, 1),
            UCIOption<int>(&engine_constants::search::move_pruning::FutBase, "mp_fut_base", -500, 1000),
            UCIOption<int>(&engine_constants::search::move_pruning::FutMul, "mp_fut_mul", 0, 1000),
            UCIOption<int>(&engine_constants::search::move_pruning::FutHistDiv, "mp_fut_hist_div", 1, 4096),
            UCIOption<int>(&engine_constants::search::move_pruning::FutMaxLmrDepth, "mp_fut_max_lmr_depth", 0, 64),
            UCIOption<int>(&engine_constants::search::move_pruning::HistPruneMul, "mp_hist_prune_mul", 0, 32768),
            UCIOption<int>(&engine_constants::search::move_pruning::HistPruneMaxDepth, "mp_hist_prune_max_depth", 0, 64),
            UCIOption<int>(&engine_constants::search::move_pruning::SeeQuietMul, "mp_see_quiet_mul", 0, 200),
            UCIOption<int>(&engine_constants::search::singular2::Enable, "se2_enable", 0, 1),
            UCIOption<int>(&engine_constants::search::singular2::BetaMul, "se2_beta_mul", 0, 256),
            UCIOption<int>(&engine_constants::search::singular2::DoubleMargin, "se2_double_margin", 0, 1000),
            UCIOption<int>(&engine_constants::search::singular2::TtDepthGap, "se2_tt_depth_gap", 0, 64),
            UCIOption<int>(&engine_constants::search::razoring2::Verify, "razor_verify", 0, 1),
            UCIOption<int>(&engine_constants::search::null_move_pruning::RUse256, "nmp_r_use256", 0, 1),
            UCIOption<int>(&engine_constants::search::null_move_pruning::RBase, "nmp_r_base", 0, 4096),
            UCIOption<int>(&engine_constants::search::null_move_pruning::RDepth, "nmp_r_depth", 0, 512),

        };

        double_options = {
            UCIOption<double>(&engine_constants::search::late_move_reduction::TableInitConst, "lmr_table_init_const"),
            UCIOption<double>(&engine_constants::search::late_move_reduction::TableInitDiv, "lmr_table_init_div"),
        };
#endif
    }
    void loop()
    {
        std::string line, token;

        while (std::getline(std::cin, line))
        {
            logs::debug << "info string << " << line << std::endl;

            std::istringstream is(line);
            token.clear();
            is >> token;

            if (token == "uci")
            {
                int default_threads = std::thread::hardware_concurrency();

                logs::uci << "id name Alcyon" << std::endl;
                logs::uci << "id author Emeric" << std::endl;
                logs::uci << "option name Threads type spin default " << default_threads << " min 1 max " << std::thread::hardware_concurrency() << std::endl;
                logs::uci << "option name Hash type spin default 512 min 1 max 2048" << std::endl;
                logs::uci << "option name Move Overhead type spin default 100 min 0 max 1000" << std::endl;
                logs::uci << "option name Ponder type check default " << (ponder_enabled ? "true" : "false") << std::endl;
                logs::uci << "option name OwnBook type check default true" << std::endl;

#ifdef SPSA_TUNING
                for (auto int_option : int_options)
                {
                    int_option.init_print();
                }
                for (auto double_option : double_options)
                {
                    double_option.init_print();
                }
#endif
                logs::uci << "uciok" << std::endl;
            }
            else if (token == "setoption")
            {
                set_option(is);
            }
            else if (token == "ponderhit")
            {
                e.convert_ponder_to_real();
            }
            else if (token == "stop")
            {
                e.stop();
            }
            else if (token == "isready")
            {
                logs::uci << "readyok" << std::endl;
            }
            else if (token == "ucinewgame")
            {
                // Joindre avant de toucher a l'etat partage (voir EngineManager::wait).
                e.stop();
                e.wait();
                e.clear();
                b.load_fen(constants::FenInitPos);
            }
            else if (token == "position")
            {
                // `b` est aussi le plateau du thread de recherche
                // (EngineManager::main_board) : stop() ne fait que lever des
                // drapeaux, il faut attendre que ce thread ait fini de s'en
                // servir avant de le reecrire.
                e.stop();
                e.wait();
                parse_position(b, is);
            }
            else if (token == "go")
            {
                parse_go(b, e, is);
            }
            else if (token == "bench")
            {
                run_bench(is);
            }
            else if (token == "eval")
            {
                run_eval(is);
            }
            else if (token == "orderstats")
            {
                // Histogramme des rangs de coupure -- voir search::record_cutoff.
                // Les compteurs ne sont alimentes que dans un build
                // -DENABLE_SEARCH_EXPERIMENTS=ON : sinon ils resteraient a
                // zero sans qu'on sache si c'est la mesure ou la recherche
                // qui ne dit rien.
                if (!search::order_stats_enabled())
                {
                    logs::uci << "info string orderstats unavailable: rebuild with "
                                 "-DENABLE_SEARCH_EXPERIMENTS=ON and set ALCYON_ORDER_STATS=1"
                              << std::endl;
                    continue;
                }
                static const char *labels[] = {"1", "2", "3", "4", "5-8", "9-16", "17+"};
                long long total = 0, tail_quiet = 0;
                for (int i = 0; i < search::kCutoffBuckets; ++i)
                    total += search::cutoff_tactical[i].load() + search::cutoff_quiet[i].load();
                for (int i = 4; i < search::kCutoffBuckets; ++i)
                    tail_quiet += search::cutoff_quiet[i].load();
                logs::uci << "info string orderstats total=" << total;
                for (int i = 0; i < search::kCutoffBuckets; ++i)
                {
                    const long long t = search::cutoff_tactical[i].load();
                    const long long q = search::cutoff_quiet[i].load();
                    logs::uci << " rang" << labels[i] << "=" << (t + q)
                              << "(" << (total ? 100.0 * (t + q) / total : 0.0) << "%,tact=" << t << ",calme=" << q << ")";
                }
                logs::uci << " queue_calme_rang5+=" << (total ? 100.0 * tail_quiet / total : 0.0) << "%" << std::endl;
            }
            else if (token == "quit")
            {
                break;
            }
#ifdef ALCYON_HAS_GUI
            else if (token == "gui")
            {
                GUI g{b};
                g.run();
            }
#endif
#ifdef TEXEL_TUNING
            else if (token == "texel")
            {
                TexelTuner t = TexelTuner();
                t.start_tuning();
            }
            else if (token == "mean_eval")
            {
                TexelTuner t;
                logs::uci << "[INFO] Mean Abs : " << t.compute_mean_abs_eval() << std::endl;
            }
#endif
        }
    }

    void run_bench_cli(int movetime_ms = 250)
    {
        std::istringstream is(std::to_string(movetime_ms));
        run_bench(is);
    }
};