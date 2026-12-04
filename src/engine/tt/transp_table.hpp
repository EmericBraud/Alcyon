#pragma once
#include <cstdint>
#include <cstdlib>
#include <memory>

#include "common/cpu.hpp"
#include "core/move/move.hpp"
#include "engine/config/config.hpp"

// NOTE: probe() used to consult an asynchronous GPU-eval score cache and
// override its own score with it. That whole subsystem was removed after
// measurement (no positive Elo in any of its three integrations) -- its
// results live on in docs/gpu-async-eval/, and the code at the
// gpu-eval-experiment tag.

enum TTFlag : std::uint8_t
{
    TT_EXACT = 0,
    TT_ALPHA = 1,
    TT_BETA = 2
};

// Octet de drapeau d'une entree : bits 0-1 borne, bit 2 ttPv (la position est
// ou a ete sur la PV, Stockfish), bits 3-7 age (pas de 8, 32 generations).
constexpr std::uint8_t kTTPvBit = 0x04;
constexpr std::uint8_t kTTAgeMask = 0xF8;

struct TTEntry
{
    // key : 48 bits de cle (verification) | 16 bits hauts = eval statique
    // brute du camp au trait (kNoEval si inconnue). L'index du paquet vient
    // des bits bas, donc 48 bits suffisent largement a la verification.
    static constexpr uint64_t kKeyMask = 0x0000FFFFFFFFFFFFULL;
    static constexpr int16_t kNoEval = INT16_MIN;
    uint64_t key;
    uint64_t data;
    void save(uint64_t k, Move m, int16_t s, std::uint8_t d, std::uint8_t f, int16_t e = kNoEval)
    {
        uint64_t d_pack = (uint64_t)m.get_value() |
                          ((uint64_t)(uint16_t)s << 32) |
                          ((uint64_t)d << 48) |
                          ((uint64_t)f << 56);

        data = d_pack ^ (k & kKeyMask); // XOR Trick
        key = (k & kKeyMask) | ((uint64_t)(uint16_t)e << 48);
    }

    bool matches(uint64_t k_target) const { return key != 0 && ((key ^ k_target) & kKeyMask) == 0; }
    int16_t eval() const { return (int16_t)(uint16_t)(key >> 48); }
    void set_eval(int16_t e) { key = (key & kKeyMask) | ((uint64_t)(uint16_t)e << 48); }

    bool load(uint64_t k_target, Move &m, int16_t &s, std::uint8_t &d, std::uint8_t &f) const
    {
        const uint64_t k = key;

        if (k != 0 && ((k ^ k_target) & kKeyMask) == 0)
        {
            const uint64_t d_xor = data;
            const uint64_t d_pack = d_xor ^ (k & kKeyMask);
            m = Move(static_cast<uint32_t>(d_pack & 0xFFFFFFFF));
            s = static_cast<int16_t>((d_pack >> 32) & 0xFFFF);
            d = static_cast<std::uint8_t>((d_pack >> 48) & 0xFF);
            f = static_cast<std::uint8_t>((d_pack >> 56) & 0xFF);
            return true;
        }
        return false;
    }

    TTEntry() : key(0), data(0) {}
};

struct alignas(64) TTBucket
{
    TTEntry entries[4];
};

class TranspositionTable
{
private:
    std::unique_ptr<TTBucket[]> table;
    size_t bucket_count = 0;
    size_t index_mask = 0;
    std::uint8_t current_age = 0;

    int score_to_tt(int score, int ply)
    {
        if (score > engine_constants::eval::MateScore - 256)
            return score + ply;
        if (score < -engine_constants::eval::MateScore + 256)
            return score - ply;
        return score;
    }

    int score_from_tt(int score, int ply)
    {
        if (score > engine_constants::eval::MateScore - 256)
            return score - ply;
        if (score < -engine_constants::eval::MateScore + 256)
            return score + ply;
        return score;
    }

public:
    TranspositionTable() : table(nullptr) {}

    void resize(size_t mb_size)
    {
        size_t bytes = mb_size * 1024 * 1024;
        size_t n = 1;
        while (n * sizeof(TTBucket) <= bytes)
            n <<= 1;
        n >>= 1;

        table = std::make_unique<TTBucket[]>(n);
        index_mask = n - 1;
        bucket_count = n;
    }

    void clear()
    {
        if (!table)
            return;
        for (size_t i = 0; i < bucket_count; ++i)
        {
            for (int j = 0; j < 4; ++j)
            {
                table[i].entries[j].key = 0;
                table[i].entries[j].data = 0;
            }
        }
    }

    void next_generation() { current_age = (current_age + 8) & kTTAgeMask; }

    void store(uint64_t key, int depth, int ply, int score, std::uint8_t flag, Move move, int16_t eval = TTEntry::kNoEval)
    {
        TTBucket &bucket = table[key & index_mask];
        int replace_idx = -1;
        int min_priority = 1000000;

        for (int i = 0; i < 4; ++i)
        {
            // Lecture directe non-atomique
            uint64_t k_old = bucket.entries[i].key;

            if (bucket.entries[i].matches(key))
            {
                Move m_prev;
                int16_t s_prev;
                std::uint8_t d_prev;
                std::uint8_t f_prev;
                if (bucket.entries[i].load(key, m_prev, s_prev, d_prev, f_prev))
                {
                    bool old_gen = ((f_prev ^ current_age) & kTTAgeMask) != 0;
                    bool new_is_mate = abs(score) > engine_constants::eval::MateScore - 256;
                    bool old_is_mate = abs(s_prev) > engine_constants::eval::MateScore - 256;

                    bool replace;

                    if (new_is_mate && old_is_mate)
                        replace = abs(score) < abs(s_prev); // PLUS COURT = MEILLEUR
                    else
                        replace = depth >= d_prev || old_gen;
                    const int16_t e_keep = (eval != TTEntry::kNoEval) ? eval : bucket.entries[i].eval();
                    if (replace)
                    {
                        bucket.entries[i].save(key, (move != 0) ? move : m_prev,
                                               (int16_t)score_to_tt(score, ply), (std::uint8_t)depth, flag | current_age, e_keep);
                    }
                    else if (eval != TTEntry::kNoEval)
                        bucket.entries[i].set_eval(eval);
                }
                return;
            }

            if (k_old == 0)
            {
                replace_idx = i;
                break;
            }

            uint64_t d_pack = bucket.entries[i].data ^ (k_old & TTEntry::kKeyMask);
            std::uint8_t d_old = (std::uint8_t)((d_pack >> 48) & 0xFF);
            std::uint8_t f_old = (std::uint8_t)((d_pack >> 56) & 0xFF);

            int priority = d_old + (((f_old ^ current_age) & kTTAgeMask) ? 0 : 100);
            if (priority < min_priority)
            {
                min_priority = priority;
                replace_idx = i;
            }
        }

        if (replace_idx != -1)
            bucket.entries[replace_idx].save(key, move, (int16_t)score_to_tt(score, ply), (std::uint8_t)depth, flag | current_age, eval);
    }

    // Lecture seule de l'entree la plus profonde pour cette cle, sans les
    // regles de coupure de probe(). Sert au dump de docs/learned-pruning.md :
    // au point de decision probe() a deja echoue, mais une entree trop
    // courte ou dont la borne ne coupait pas reste une information.
    bool peek(uint64_t key, int ply, int &score, int &depth, TTFlag &flag)
    {
        TTBucket &bucket = table[key & index_mask];
        bool found = false;
        for (int i = 0; i < 4; ++i)
        {
            Move m;
            int16_t s;
            std::uint8_t d;
            std::uint8_t f;
            if (!bucket.entries[i].load(key, m, s, d, f) || (found && d <= depth))
                continue;
            score = score_from_tt(s, ply);
            depth = d;
            flag = static_cast<TTFlag>(f & 0x03);
            found = true;
        }
        return found;
    }

    bool probe(uint64_t key, int depth, int ply, int alpha, int beta, int &return_score, Move &best_move, TTFlag &flag)
    {
        TTBucket &bucket = table[key & index_mask];
        bool found_move = false;

        for (int i = 0; i < 4; ++i)
        {
            Move m;
            int16_t s;
            std::uint8_t d;
            std::uint8_t f;
            if (!bucket.entries[i].load(key, m, s, d, f))
                continue;

            if (!found_move)
            {
                best_move = m;
                found_move = true;
            }

            if (d < depth)
                continue;

            int score = score_from_tt(s, ply);
            flag = static_cast<TTFlag>(f & 0x03);

            // NOTE: a GPU-eval score used to override `score` here, for a
            // position the main TT ALSO had an entry for. Removed, for two
            // independent reasons:
            //  - Unsound: the bound checks below (TT_ALPHA/TT_BETA) apply
            //    THIS entry's bound flag, which only ever certified the
            //    entry's OWN search score ("true value <= s"). That
            //    guarantee does not transfer to a substituted static CNN
            //    score, so the cutoffs it produced were unjustified.
            //  - Pointless: to even reach here the entry must have passed
            //    `d < depth`, i.e. it holds a real search result at least
            //    as deep as what this node is being asked for -- strictly
            //    better information than a static eval.
            // The GPU score is consulted where it actually helps instead:
            // the frontier-node case in negamax.cpp's should_qsearch
            // branch, where there is no search result at all yet.

            if (flag == TT_EXACT)
            {
                return_score = score;
                return true;
            }
            if (flag == TT_ALPHA && score <= alpha)
            {
                return_score = score;
                return true;
            }
            if (flag == TT_BETA && score >= beta)
            {
                return_score = score;
                return true;
            }
        }

        // NOTE: the brand-new-node case (no main-TT entry at all, e.g. a
        // PV-leaf child freshly precomputed by the GPU queue) is handled
        // in negamax.cpp's should_qsearch branch, not here -- that's the
        // only place where the absence of any search result makes a
        // static GPU score the best available answer. See
        // docs/gpu-async-eval/consultative-eval-measurements.md.
        return false;
    }

    // Bit ttPv de l'entree pour cette cle (false si absente).
    bool probe_pv(uint64_t key) const
    {
        const TTBucket &bucket = table[key & index_mask];
        for (int i = 0; i < 4; ++i)
        {
            Move m;
            int16_t s;
            std::uint8_t d;
            std::uint8_t f;
            if (bucket.entries[i].load(key, m, s, d, f))
                return (f & kTTPvBit) != 0;
        }
        return false;
    }

    // Eval statique brute memorisee pour cette cle (camp au trait).
    bool probe_eval(uint64_t key, int &eval) const
    {
        const TTBucket &bucket = table[key & index_mask];
        for (int i = 0; i < 4; ++i)
            if (bucket.entries[i].matches(key) && bucket.entries[i].eval() != TTEntry::kNoEval)
            {
                eval = bucket.entries[i].eval();
                return true;
            }
        return false;
    }

    Move get_move(uint64_t key) const
    {
        TTBucket &bucket = table[key & index_mask];
        for (int i = 0; i < 4; ++i)
        {
            Move m;
            int16_t s;
            std::uint8_t d;
            std::uint8_t f;
            if (bucket.entries[i].load(key, m, s, d, f))
                return m;
        }
        return Move(0);
    }

    int get_hashfull() const
    {
        size_t count = 0;
        size_t sample = std::min(bucket_count, (size_t)1000);
        for (size_t i = 0; i < sample; ++i)
        {
            for (int j = 0; j < 4; ++j)
            {
                if (table[i].entries[j].key != 0)
                    count++;
            }
        }
        return (int)(count * 1000 / (sample * 4));
    }

    inline void prefetch(uint64_t hash) const
    {
        cpu::prefetch<TTBucket, true, 1>(&table[hash & index_mask]);
    }
};