#pragma once

// Small reads of the depth buffer that nobody waits for.
//
// A game that asks whether something hides the sun reads a few pixels of
// depth back every picture. Answering at once means finishing all the drawing
// first, which a renderer on another thread, or on a GPU, pays dearly. One that
// offers to serve them (serving) gets the read in its place among the draws and
// answers when it can; the game gets the latest answer there is.
//
// Apart from gs_backend.h so that the recompiled game, which includes that one,
// does not have to be built again.

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <deque>
#include <mutex>
#include <vector>

class GSDepthProbes
{
public:
    static constexpr uint32_t kMostPixels = 64u;

    struct Place
    {
        uint32_t base = 0u; // 256-byte blocks
        uint32_t bufferWidth = 0u;
        uint32_t psm = 0u;
        uint32_t x = 0u, y = 0u, width = 0u, height = 0u;
        bool operator==(const Place &) const = default;
    };

    // Set by the renderer; see also PS2X_DEPTH_PROBES=0.
    void serve(bool on) { m_serving.store(on, std::memory_order_relaxed); }

    // Only 32-bit words of depth, and few of them.
    [[nodiscard]] bool takes(const Place &place) const
    {
        static const bool off = []
        {
            const char *value = std::getenv("PS2X_DEPTH_PROBES");
            return value && value[0] == '0';
        }();
        return !off && m_serving.load(std::memory_order_relaxed) && place.psm == 0x30u &&
               place.width != 0u && place.height != 0u && place.width * place.height <= kMostPixels;
    }

    // The game is about to send this read to the GS. Writes the answer it gets
    // now: the latest to a read of the same size, of the nearest place, or the
    // far end of the depth range when there is none.
    void ask(const Place &place, uint32_t *words)
    {
        std::lock_guard<std::mutex> lock(m_mutex);
        if (m_asked.size() >= kMostAsked)
            m_asked.pop_front();
        m_asked.push_back(place);
        const Answer *best = nullptr;
        uint64_t bestDistance = 0u;
        for (const Answer &answer : m_answers)
        {
            const Place &at = answer.place;
            if (at.base != place.base || at.width != place.width || at.height != place.height)
                continue;
            const int64_t dx = int64_t(at.x) - place.x, dy = int64_t(at.y) - place.y;
            const uint64_t distance = uint64_t(dx * dx + dy * dy);
            if (!best || distance < bestDistance)
            {
                best = &answer;
                bestDistance = distance;
            }
        }
        const uint32_t count = place.width * place.height;
        if (best)
            std::copy_n(best->words.begin(), count, words);
        else
            std::fill_n(words, count, 0u);
    }

    // The renderer has come to a read of this place: whether it is one of
    // those, for which nobody waits.
    bool take(const Place &place)
    {
        std::lock_guard<std::mutex> lock(m_mutex);
        const auto found = std::find(m_asked.begin(), m_asked.end(), place);
        if (found == m_asked.end())
            return false;
        m_asked.erase(m_asked.begin(), found + 1);
        return true;
    }

    // `picture`: which presentation the read came before. Answers older than
    // the one before it are forgotten.
    void answer(const Place &place, const std::array<uint32_t, kMostPixels> &words, uint64_t picture)
    {
        std::lock_guard<std::mutex> lock(m_mutex);
        std::erase_if(m_answers, [&](const Answer &a)
                      { return a.place == place || a.picture + kKeptPictures < picture; });
        m_answers.push_back({place, words, picture});
    }

    void forget()
    {
        std::lock_guard<std::mutex> lock(m_mutex);
        m_asked.clear();
        m_answers.clear();
    }

private:
    static constexpr size_t kMostAsked = 32u;
    static constexpr uint64_t kKeptPictures = 4u; // the last two or so of the game's

    struct Answer
    {
        Place place;
        std::array<uint32_t, kMostPixels> words{};
        uint64_t picture = 0u;
    };

    std::atomic<bool> m_serving{false};
    std::mutex m_mutex;
    std::deque<Place> m_asked;
    std::vector<Answer> m_answers;
};

inline GSDepthProbes &gsDepthProbes()
{
    static GSDepthProbes probes;
    return probes;
}
