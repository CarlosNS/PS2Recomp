#include "ps2_vu1_still.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <utility>
#include <vector>

namespace ps2_vu_static
{
constinit thread_local Touched t_touched;

namespace
{
constexpr uint32_t kNoMatrix = ~0u;
std::atomic<uint32_t> g_matrixAt{kNoMatrix};
std::atomic<uint64_t> g_repeated{0u};
thread_local uint32_t t_picture = 1u;
}

void nextPicture()
{
    ++t_picture;
}

uint64_t stillRuns()
{
    return g_repeated.load(std::memory_order_relaxed);
}

void setStillMatrix(uint32_t quadword)
{
    const char *const text = std::getenv("PS2_VU_STILL");
    g_matrixAt.store(text && std::strcmp(text, "0") == 0 ? kNoMatrix : quadword, std::memory_order_relaxed);
}

#if PS2_VU_STATIC_SUPPORTED
namespace
{
constexpr uint32_t kQuadwords = 1024u;
constexpr uint32_t kDataBytes = kQuadwords * 16u;

// VF, VI, ACC and Q, P and I as quadwords; `pc` and CLIP go apart.
constexpr uint32_t kRegisters = 38u;
constexpr size_t kRegisterBytes = kRegisters * 16u;
static_assert(offsetof(VU1State, vf) == 0u && offsetof(VU1State, vi) == 32u * 16u && offsetof(VU1State, acc) == 36u * 16u &&
              offsetof(VU1State, q) == 37u * 16u && offsetof(VU1State, p) == offsetof(VU1State, q) + 4u &&
              offsetof(VU1State, i) == offsetof(VU1State, q) + 8u && sizeof(VU1State) >= kRegisterBytes);

// By which of its four lanes count.
alignas(16) constexpr uint32_t kLanes[16][4] = {
#define PS2_VU_LANES(n) {(n & 1) ? ~0u : 0u, (n & 2) ? ~0u : 0u, (n & 4) ? ~0u : 0u, (n & 8) ? ~0u : 0u}
    PS2_VU_LANES(0), PS2_VU_LANES(1), PS2_VU_LANES(2), PS2_VU_LANES(3), PS2_VU_LANES(4), PS2_VU_LANES(5),
    PS2_VU_LANES(6), PS2_VU_LANES(7), PS2_VU_LANES(8), PS2_VU_LANES(9), PS2_VU_LANES(10), PS2_VU_LANES(11),
    PS2_VU_LANES(12), PS2_VU_LANES(13), PS2_VU_LANES(14), PS2_VU_LANES(15)
#undef PS2_VU_LANES
};

struct Quadword
{
    uint64_t halves[2];
};

Quadword quadwordAt(const void *from)
{
    Quadword value;
    std::memcpy(&value, from, sizeof(value));
    return value;
}

uint64_t mixed(uint64_t key, uint64_t word)
{
    key = (key ^ word) * 0x9E3779B97F4A7C15ull;
    return key ^ key >> 29u;
}

// Only says where to look; what is found there is compared in full.
uint64_t keyOf(uint64_t key, const uint8_t *bytes, size_t words)
{
    for (size_t i = 0u; i < words; ++i)
    {
        uint64_t word;
        std::memcpy(&word, bytes + i * sizeof(word), sizeof(word));
        key = mixed(key, word);
    }
    return key;
}

// Quadwords.
bool same(const uint8_t *a, const uint8_t *b, size_t count)
{
#if defined(__aarch64__)
    while (count >= 4u)
    {
        __builtin_prefetch(b + 256);
        const uint8x16x4_t one = vld1q_u8_x4(a), other = vld1q_u8_x4(b);
        const uint8x16_t low = vorrq_u8(veorq_u8(one.val[0], other.val[0]), veorq_u8(one.val[1], other.val[1]));
        const uint8x16_t high = vorrq_u8(veorq_u8(one.val[2], other.val[2]), veorq_u8(one.val[3], other.val[3]));
        const uint64x2_t all = vreinterpretq_u64_u8(vorrq_u8(low, high));
        if ((vgetq_lane_u64(all, 0) | vgetq_lane_u64(all, 1)) != 0u)
            return false;
        a += 64;
        b += 64;
        count -= 4u;
    }
#endif
    return std::memcmp(a, b, count * 16u) == 0;
}

struct Range
{
    uint16_t first;
    uint16_t count;
};

// What a run read and what it left. After it come the registers read and those
// written (each its quadword of VU1State times 16 and the lanes), the ranges
// read, those written and the quadwords kicked; then the values, in that order.
struct alignas(16) Kept
{
    uint64_t key;
    Program run;
    RegionSet regions;
    uint32_t entry, top, itop;
    uint32_t clip, workingClip;
    uint32_t pcAfter, clipAfter, workingClipAfter;
    uint32_t bytes; // of all
    uint16_t readRegisters, writtenRegisters, readRanges, writtenRanges, kicks, readQuadwords;

    const uint16_t *lists() const { return reinterpret_cast<const uint16_t *>(this + 1); }
    const uint16_t *ranges() const { return lists() + readRegisters + writtenRegisters; }
    const uint16_t *kicked() const { return ranges() + (readRanges + writtenRanges) * 2u; }
    size_t listBytes() const { return (readRegisters + writtenRegisters + (readRanges + writtenRanges) * 2u + kicks) * sizeof(uint16_t); }
    const uint8_t *values() const { return reinterpret_cast<const uint8_t *>(this + 1) + (listBytes() + 15u) / 16u * 16u; }
};

class StillRuns
{
public:
    bool run(const Lookup &lookup, Context &context, uint32_t matrixAt, bool &ended)
    {
        const uint8_t *const matrix = context.data + matrixAt * 16u;
        if (t_picture != m_picture || std::memcmp(matrix, m_matrix, sizeof(m_matrix)) != 0)
        {
            if (t_picture != m_picture)
            {
                m_picture = t_picture;
                m_kept = 0u;
                g_repeated.fetch_add(std::exchange(m_repeated, 0u), std::memory_order_relaxed);
                sweep();
            }
            std::memcpy(m_matrix, matrix, sizeof(m_matrix));
            m_matrixKey = keyOf(1u, matrix, sizeof(m_matrix) / 8u);
            m_still = seenBefore(m_matrixKey);
        }
        if (!m_still)
            return false;

        const uint32_t top = context.state->top % kQuadwords;
        if (top > kQuadwords - 4u)
            return false;
        const uint64_t program = reinterpret_cast<uintptr_t>(lookup.run) ^ uint64_t(lookup.entry) << 48u ^ uint64_t(top) << 32u;
        const uint64_t key = mixed(mixed(keyOf(m_matrixKey, context.data + top * 16u, 8u), program),
                                   lookup.regions.bits[0] ^ lookup.regions.bits[1] << 1u);
        Slot &slot = slotOf(key);
        if (slot.key != key)
        {
            // Most come once. They do not push out what goes on coming.
            if (slot.streak != 0u && m_picture - slot.picture <= kRecent)
                return false;
            forget(slot);
            slot.key = key;
            slot.picture = m_picture;
            slot.rests = slot.misses = slot.streak = 0u;
            return false;
        }
        if (slot.picture != m_picture)
        {
            slot.streak = m_picture - slot.picture <= kRecent ? slot.streak + 1u : 0u;
            slot.picture = m_picture;
        }
        if (slot.kept)
        {
            const Kept &kept = *reinterpret_cast<const Kept *>(slot.kept.get());
            if (matches(kept, key, lookup, context))
            {
                ++m_repeated;
                ++slot.repeats;
                if (verifies())
                    return check(kept, lookup, context, ended);
                give(kept, context);
                ended = true;
                return true;
            }
            forget(slot);
            // Something else about it changes. If that was soon it does each
            // time, more likely than not: longer and longer until the next try.
            slot.misses = slot.repeats < kPays ? std::min(slot.misses + 1u, 4u) : 0u;
            slot.rests = m_picture + (8u << 3u * slot.misses);
            return false;
        }
        if (slot.streak < kStreak || m_kept >= kMostKept || m_bytes >= kMostBytes || int32_t(slot.rests - m_picture) > 0)
            return false;
        slot.streak = 0u;
        ++m_kept;
        ended = keep(slot, lookup, context);
        return true;
    }

private:
    // The runs of a crowded picture take some 5 MB, 6 KB each.
    static constexpr size_t kMostBytes = 9u << 20u;
    static constexpr uint32_t kSlotBits = 13u;
    // Keeping one costs as much as running it several times: only those that
    // came back in this many pictures one after the other, and only a few in a
    // picture. After so many repeats it has paid.
    static constexpr uint32_t kStreak = 8u;
    static constexpr uint32_t kMostKept = 48u;
    static constexpr uint32_t kPays = 10u;
    // Not what the picture before had, but one of those.
    static constexpr uint32_t kRecent = 3u;

    struct Slot
    {
        uint64_t key = 0u;
        std::unique_ptr<uint8_t[]> kept; // a Kept
        uint32_t picture = 0u;
        uint32_t rests = 0u; // until that picture
        uint32_t misses = 0u;
        uint32_t streak = 0u;  // of pictures it came in
        uint32_t repeats = 0u; // of what is kept
    };

    struct Seen
    {
        uint64_t key = 0u;
        uint32_t picture = 0u, before = 0u;
    };

    bool seenBefore(uint64_t key)
    {
        Seen *const pair = &m_seen[(key >> 40u) % (m_seen.size() / 2u) * 2u];
        Seen &seen = pair[0].key == key ? pair[0]
                   : pair[1].key == key || int32_t(pair[1].picture - pair[0].picture) < 0 ? pair[1] : pair[0];
        if (seen.key != key)
        {
            seen = {key, m_picture, m_picture - kRecent - 1u};
            return false;
        }
        if (seen.picture != m_picture)
            seen.before = std::exchange(seen.picture, m_picture);
        return m_picture - seen.before <= kRecent;
    }

    void forget(Slot &slot)
    {
        if (slot.kept)
            m_bytes -= reinterpret_cast<const Kept *>(slot.kept.get())->bytes;
        slot.kept.reset();
        slot.repeats = 0u;
    }

    // Lets go of what has not come for a while, some slots in each picture.
    void sweep()
    {
        for (uint32_t i = 0u; i < 256u; ++i)
        {
            Slot &slot = m_slots[m_swept++ % m_slots.size()];
            if (slot.kept && m_picture - slot.picture > 25u)
                forget(slot);
        }
    }

    Slot &slotOf(uint64_t key)
    {
        Slot *const row = &m_slots[key >> (64u - kSlotBits + 2u) << 2u];
        Slot *oldest = row;
        for (uint32_t i = 0u; i < 4u; ++i)
        {
            if (row[i].key == key)
                return row[i];
            if (int32_t(row[i].picture - oldest->picture) < 0)
                oldest = row + i;
        }
        return *oldest;
    }

    static bool matches(const Kept &kept, uint64_t key, const Lookup &lookup, const Context &context)
    {
        const VU1State &state = *context.state;
        if (kept.key != key || kept.run != lookup.run || kept.entry != lookup.entry || kept.top != state.top ||
            kept.itop != state.itop || kept.clip != state.clip || kept.workingClip != context.workingClip ||
            std::memcmp(&kept.regions, &lookup.regions, sizeof(kept.regions)) != 0)
            return false;
        const uint8_t *value = kept.values();
        const uint16_t *list = kept.lists();
        uint64_t differs = 0u;
        for (uint32_t i = 0u; i < kept.readRegisters; ++i, value += 16u)
        {
            const Quadword now = quadwordAt(reinterpret_cast<const uint8_t *>(&state) + (list[i] & ~15u));
            const Quadword before = quadwordAt(value), lanes = quadwordAt(kLanes[list[i] & 15u]);
            differs |= (now.halves[0] ^ before.halves[0]) & lanes.halves[0];
            differs |= (now.halves[1] ^ before.halves[1]) & lanes.halves[1];
        }
        if (differs != 0u)
            return false;
        list = kept.ranges();
        for (uint32_t range = 0u; range < kept.readRanges; ++range, list += 2)
        {
            if (!same(context.data + list[0] * 16u, value, list[1]))
                return false;
            value += list[1] * 16u;
        }
        return true;
    }

    // All but the kicks.
    static void leave(const Kept &kept, VU1State &state, uint32_t &workingClip, uint8_t *data)
    {
        const uint8_t *value = kept.values() + (kept.readRegisters + kept.readQuadwords) * 16u;
        const uint16_t *list = kept.lists() + kept.readRegisters;
        for (uint32_t i = 0u; i < kept.writtenRegisters; ++i, value += 16u)
        {
            __builtin_prefetch(value + 256);
            uint8_t *const to = reinterpret_cast<uint8_t *>(&state) + (list[i] & ~15u);
            const Quadword before = quadwordAt(to), after = quadwordAt(value), lanes = quadwordAt(kLanes[list[i] & 15u]);
            const Quadword now{{(before.halves[0] & ~lanes.halves[0]) | (after.halves[0] & lanes.halves[0]),
                                (before.halves[1] & ~lanes.halves[1]) | (after.halves[1] & lanes.halves[1])}};
            std::memcpy(to, &now, sizeof(now));
        }
        state.pc = kept.pcAfter;
        state.clip = kept.clipAfter;
        workingClip = kept.workingClipAfter;
        list = kept.ranges() + kept.readRanges * 2u;
        for (uint32_t range = 0u; range < kept.writtenRanges; ++range, list += 2)
        {
            __builtin_prefetch(value + 256);
            std::memcpy(data + list[0] * 16u, value, list[1] * 16u);
            value += list[1] * 16u;
        }
    }

    static void give(const Kept &kept, Context &context)
    {
        leave(kept, *context.state, context.workingClip, context.data);
        const uint16_t *const kicks = kept.kicked();
        for (uint32_t i = 0u; i < kept.kicks; ++i)
            context.kick(context, kicks[i]);
    }

    // The kicks of the run under way, which go on to the packet's real way.
    static thread_local std::vector<uint16_t> t_kicks;
    static thread_local void (*t_kick)(Context &, uint32_t);

    static void noteKick(Context &context, uint32_t quadword)
    {
        t_kicks.push_back(static_cast<uint16_t>(quadword));
        t_kick(context, quadword);
    }

    static void noteTouchedKick(Context &context, uint32_t quadword)
    {
        const uint32_t count = packetSize(context.data, quadword * 16u) / 16u;
        t_touched.rewritten |= count == 0u;
        for (uint32_t i = 0u; i < count; ++i)
        {
            uint8_t &touched = t_touched.quadwords[(quadword + i) % kQuadwords];
            touched |= Touched::kKicked | ((touched & Touched::kWritten) == 0u ? Touched::kRead : 0u);
        }
        noteKick(context, quadword);
    }

    static bool ranTo(const Lookup &lookup, Context &context, Program program, void (*kick)(Context &, uint32_t))
    {
        t_kicks.clear();
        t_kick = context.kick;
        context.kick = kick;
        const bool ended = program(context, lookup.entry);
        context.kick = t_kick;
        return ended;
    }

    // Runs the tracked program, and keeps what it did. As the program returns.
    bool keep(Slot &slot, const Lookup &lookup, Context &context)
    {
        VU1State &state = *context.state;
        std::memcpy(m_dataBefore, context.data, kDataBytes);
        std::memcpy(static_cast<void *>(m_registersBefore), &state, kRegisterBytes);
        const uint32_t clip = state.clip, workingClip = context.workingClip;
        t_touched.data = context.data;
        t_touched.rewritten = false;
        std::memset(t_touched.quadwords, 0, sizeof(t_touched.quadwords));
        for (uint64_t *const bits : {t_touched.registersRead, t_touched.registersWritten, t_touched.registersLeft})
            std::fill_n(bits, 3u, uint64_t(0u));
        const bool ended = ranTo(lookup, context, lookup.tracked, &noteTouchedKick);
        t_touched.data = nullptr;
        if (!ended)
        {
            // It got to code that is not here, which nothing has in store.
            m_still = false;
            slot.rests = m_picture + 1000u;
            return false;
        }
        if (t_touched.rewritten || t_kicks.size() > 64u)
        {
            slot.rests = m_picture + 1000u;
            return true;
        }

        m_read.clear();
        m_written.clear();
        const auto ranges = [&](std::vector<Range> &list, uint8_t bit) {
            uint32_t total = 0u;
            for (uint32_t i = 0u; i < kQuadwords; ++i)
            {
                if ((t_touched.quadwords[i] & bit) == 0u)
                    continue;
                if (!list.empty() && list.back().first + list.back().count == i)
                    ++list.back().count;
                else
                    list.push_back({static_cast<uint16_t>(i), 1u});
                ++total;
            }
            return total;
        };
        const uint32_t readQuadwords = ranges(m_read, Touched::kRead);
        const uint32_t writtenQuadwords = ranges(m_written, Touched::kWritten);

        const auto registers = [](std::vector<uint16_t> &list, const uint64_t (&bits)[3]) {
            list.clear();
            for (uint32_t i = 0u; i < kRegisters; ++i)
                if (const uint32_t lanes = bits[i / 16u] >> (i % 16u * 4u) & 15u)
                    list.push_back(static_cast<uint16_t>(i * 16u | lanes));
        };
        registers(m_registersRead, t_touched.registersRead);
        registers(m_registersLeft, t_touched.registersLeft);

        Kept kept{};
        kept.readRegisters = static_cast<uint16_t>(m_registersRead.size());
        kept.writtenRegisters = static_cast<uint16_t>(m_registersLeft.size());
        kept.key = slot.key;
        kept.run = lookup.run;
        kept.regions = lookup.regions;
        kept.entry = lookup.entry;
        kept.top = state.top;
        kept.itop = state.itop;
        kept.clip = clip;
        kept.workingClip = workingClip;
        kept.pcAfter = state.pc;
        kept.clipAfter = state.clip;
        kept.workingClipAfter = context.workingClip;
        kept.readRanges = static_cast<uint16_t>(m_read.size());
        kept.writtenRanges = static_cast<uint16_t>(m_written.size());
        kept.kicks = static_cast<uint16_t>(t_kicks.size());
        kept.readQuadwords = static_cast<uint16_t>(readQuadwords);
        kept.bytes = static_cast<uint32_t>(sizeof(Kept) + (kept.listBytes() + 15u) / 16u * 16u +
                                           (m_registersRead.size() + m_registersLeft.size() + readQuadwords + writtenQuadwords) * 16u);
        slot.kept = std::make_unique_for_overwrite<uint8_t[]>(kept.bytes);
        m_bytes += kept.bytes;
        uint8_t *to = slot.kept.get();
        const auto add = [&to](const void *from, size_t bytes) {
            std::memcpy(to, from, bytes);
            to += bytes;
        };
        add(&kept, sizeof(kept));
        uint8_t *const values = to + (kept.listBytes() + 15u) / 16u * 16u;
        for (const std::vector<uint16_t> *list : {&m_registersRead, &m_registersLeft})
            add(list->data(), list->size() * sizeof(uint16_t));
        for (const std::vector<Range> *list : {&m_read, &m_written})
            add(list->data(), list->size() * sizeof(Range));
        add(t_kicks.data(), t_kicks.size() * sizeof(uint16_t));
        to = values;
        for (const uint16_t item : m_registersRead)
            add(m_registersBefore + (item & ~15u), 16u);
        for (const Range &range : m_read)
            add(m_dataBefore + range.first * 16u, range.count * 16u);
        for (const uint16_t item : m_registersLeft)
            add(reinterpret_cast<const uint8_t *>(&state) + (item & ~15u), 16u);
        for (const Range &range : m_written)
            add(context.data + range.first * 16u, range.count * 16u);
        return true;
    }

    static bool verifies()
    {
        static const bool on = [] {
            const char *const text = std::getenv("PS2_VU_STILL");
            return text && std::strcmp(text, "verify") == 0;
        }();
        return on;
    }

    // Runs the program all the same, and compares.
    static bool check(const Kept &kept, const Lookup &lookup, Context &context, bool &ended)
    {
        static thread_local uint64_t runs = 0u, different = 0u;
        static thread_local uint8_t data[kDataBytes];
        VU1State state = *context.state;
        uint32_t workingClip = context.workingClip;
        std::memcpy(data, context.data, kDataBytes);
        leave(kept, state, workingClip, data);
        ended = ranTo(lookup, context, lookup.run, &noteKick);
        const uint16_t *const kicks = kept.kicked();
        const bool alike = ended && workingClip == context.workingClip && state.pc == context.state->pc &&
                           state.clip == context.state->clip &&
                           std::memcmp(&state, context.state, kRegisterBytes) == 0 &&
                           std::memcmp(data, context.data, kDataBytes) == 0 && t_kicks.size() == kept.kicks &&
                           std::equal(t_kicks.begin(), t_kicks.end(), kicks);
        different += alike ? 0u : 1u;
        if (++runs % 20000u == 0u || (!alike && different <= 10u))
            std::fprintf(stderr, "[VU1 still] %llu runs that repeat: %llu different\n",
                         static_cast<unsigned long long>(runs), static_cast<unsigned long long>(different));
        return true;
    }

    uint32_t m_picture = 0u;
    uint8_t m_matrix[64] = {};
    uint64_t m_matrixKey = 0u;
    bool m_still = false;
    uint32_t m_kept = 0u, m_repeated = 0u; // in this picture
    size_t m_bytes = 0u; // of all that is kept
    uint32_t m_swept = 0u;
    std::array<Seen, 2048> m_seen{};
    std::vector<Slot> m_slots = std::vector<Slot>(size_t(1) << kSlotBits);
    std::vector<Range> m_read, m_written;
    alignas(16) uint8_t m_dataBefore[kDataBytes];
    std::vector<uint16_t> m_registersRead, m_registersLeft;
    alignas(16) uint8_t m_registersBefore[kRegisterBytes];
};

thread_local std::vector<uint16_t> StillRuns::t_kicks;
thread_local void (*StillRuns::t_kick)(Context &, uint32_t) = nullptr;
}

bool runStill(const Lookup &lookup, Context &context, bool &ended)
{
    const uint32_t matrixAt = g_matrixAt.load(std::memory_order_relaxed);
    if (matrixAt > kQuadwords - 4u)
        return false;
    static thread_local std::unique_ptr<StillRuns> runs;
    if (!runs)
        runs = std::make_unique<StillRuns>();
    return runs->run(lookup, context, matrixAt, ended);
}
#endif
}
