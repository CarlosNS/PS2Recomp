#include "ps2_vu1_static.h"
#include "ps2_vu1_still.h"

#include "runtime/gs/gs_frontend.h"
#include "runtime/gs/gs_submission_hold.h"
#include "runtime/gs/ps2_gif_arbiter.h"
#include "runtime/ps2_memory.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cstdio>
#include <cstdlib>
#include <iterator>
#include <utility>

#if defined(PS2X_VU_STATIC_INCLUDE) && PS2_VU_STATIC_SUPPORTED
#include PS2X_VU_STATIC_TABLES_INCLUDE
#define PS2_VU_STATIC_PROGRAMS 1
#else
#define PS2_VU_STATIC_PROGRAMS 0
#endif

namespace ps2_vu_static
{
#if PS2_VU_STATIC_SUPPORTED && !defined(__aarch64__)
Vec overflowed(Vec acc, Vec a, Vec b, Vec sum, bool subtract)
{
    alignas(16) float accLanes[4], aLanes[4], bLanes[4], lanes[4];
    _mm_store_ps(accLanes, acc);
    _mm_store_ps(aLanes, a);
    _mm_store_ps(bLanes, b);
    _mm_store_ps(lanes, sum);
    for (int lane = 0; lane < 4; ++lane)
    {
        const double product = static_cast<double>(aLanes[lane]) * static_cast<double>(bLanes[lane]);
        const double exact = static_cast<double>(accLanes[lane]) + (subtract ? -product : product);
        if (std::fabs(exact) > static_cast<double>(std::numeric_limits<float>::max()))
            lanes[lane] = std::copysign(std::numeric_limits<float>::max(), static_cast<float>(exact));
    }
    return _mm_load_ps(lanes);
}
#endif

namespace
{
std::atomic<uint64_t> g_epoch{0u};

#if PS2_VU_STATIC_PROGRAMS
const Region kRegions[] = {
#include PS2X_VU_STATIC_REGIONS_INCLUDE
};
const Image kImages[] = {
#include PS2X_VU_STATIC_INCLUDE
};

bool matches(const Region &region, const uint8_t *code, uint32_t codeSize)
{
    for (uint32_t index = 0; index < region.pairCount; ++index)
    {
        const uint32_t offset = region.pairs[index] * 8u;
        uint64_t word;
        if (offset + 8u > codeSize)
            return false;
        std::memcpy(&word, code + offset, sizeof(word));
        if (word != region.words[index])
            return false;
    }
    return region.pairCount != 0u;
}

constexpr uint32_t kChunkBytes = 512u;
constexpr uint32_t kChunks = PS2_VU1_CODE_SIZE / kChunkBytes;
static_assert(kChunks <= 32u);

// What was uploaded into VU1's code since find() last read it: a bit for each
// chunk, good for as long as the generation is the one noted.
struct Uploads
{
    const uint8_t *code = nullptr;
    uint64_t generation = 0u;
    uint32_t chunks = ~0u;
};
thread_local Uploads t_uploads;

// Which regions the loaded microcode holds. A game swaps a few sets of programs
// in and out many times a frame, so answers are kept by the code's content.
class Finder
{
public:
    Lookup find(const uint8_t *code, uint32_t codeSize, uint32_t pc, uint64_t generation)
    {
        const uint64_t epoch = g_epoch.load(std::memory_order_relaxed);
        if (!m_current || code != m_code || generation != m_generation || epoch != m_epoch)
        {
            m_current = &recall(code, codeSize, codeSize == PS2_VU1_CODE_SIZE
                                                    ? vu1Key(code, generation, code == m_code && epoch == m_epoch)
                                                    : contentKey(code, codeSize));
            m_code = code;
            m_generation = generation;
            m_epoch = epoch;
        }
        for (const auto &[start, lookup] : m_current->picked)
            if (start == pc)
                return lookup;
        const Lookup lookup = pick(*m_current, pc);
        m_current->picked.emplace_back(pc, lookup);
        return lookup;
    }

private:
    using Key = std::array<uint32_t, 8>;

    struct Loaded
    {
        Key key{};
        bool valid = false;
        bool vu0 = false;
        std::vector<uint8_t> held;                       // by region
        std::vector<std::pair<uint32_t, Lookup>> picked; // by start PC
    };

    // Eight independent sums, so that compilers vectorize it.
    static Key contentKey(const uint8_t *code, uint32_t codeSize)
    {
        Key key{1u, 2u, 3u, 4u, 5u, 6u, 7u, codeSize};
        for (uint32_t offset = 0; offset + sizeof(Key) <= codeSize; offset += sizeof(Key))
        {
            Key words;
            std::memcpy(words.data(), code + offset, sizeof(words));
            for (size_t lane = 0; lane < key.size(); ++lane)
                key[lane] = key[lane] * 0x9E3779B1u + words[lane];
        }
        return key;
    }

    // The key of all of VU1's code out of one for each chunk. Uploads come a
    // hundred times a frame and change one or two of them.
    Key vu1Key(const uint8_t *code, uint64_t generation, bool sameCode)
    {
        const bool noted = sameCode && t_uploads.code == code && t_uploads.generation == generation;
        const uint32_t changed = noted ? t_uploads.chunks : ~0u;
        t_uploads = {code, generation, 0u};
        for (uint32_t chunk = 0; chunk < kChunks; ++chunk)
            if ((changed >> chunk & 1u) != 0u)
                m_chunkKeys[chunk] = contentKey(code + chunk * kChunkBytes, kChunkBytes);
        const Key key = combined(m_chunkKeys);
        if (noted && mode() == Mode::Verify)
        {
            std::array<Key, kChunks> all;
            for (uint32_t chunk = 0; chunk < kChunks; ++chunk)
                all[chunk] = contentKey(code + chunk * kChunkBytes, kChunkBytes);
            if (combined(all) != key)
                std::fprintf(stderr, "[vu1-static] an upload into the code was missed\n");
        }
        return key;
    }

    // Not contentKey()'s factor: a word moved by a chunk one way and by a key's
    // length the other would leave the same key.
    static Key combined(const std::array<Key, kChunks> &chunks)
    {
        Key key{};
        for (const Key &chunk : chunks)
            for (size_t lane = 0; lane < key.size(); ++lane)
                key[lane] = key[lane] * 0x85EBCA6Bu + chunk[lane];
        return key;
    }

    Loaded &recall(const uint8_t *code, uint32_t codeSize, const Key &key)
    {
        // Each content has one place. A picture of DQ8 goes through about a
        // hundred contents, always the same.
        uint32_t mix = 0u;
        for (const uint32_t part : key)
            mix = (mix ^ part) * 0x9E3779B1u;
        Loaded &loaded = m_loaded[mix >> (32u - kLoadedBits)];
        if (loaded.valid && loaded.key == key)
            return loaded;
        loaded.key = key;
        loaded.valid = true;
        loaded.vu0 = codeSize == PS2_VU0_CODE_SIZE;
        loaded.picked.clear();
        loaded.held.resize(std::size(kRegions));
        for (size_t index = 0; index < loaded.held.size(); ++index)
            loaded.held[index] = matches(kRegions[index], code, codeSize);
        return loaded;
    }

    static bool usesMemory(const Image &image, const RegionSet &regions)
    {
        for (uint32_t index = 0; index < image.regionCount; ++index)
            if (regions.has(index) && kRegions[image.regions[index]].usesMemory)
                return true;
        return false;
    }

    // Several functions can hold a program; take the one that shares the most
    // code with what is loaded.
    static Lookup pick(const Loaded &loaded, uint32_t pc)
    {
        Lookup best;
        int most = 0;
        for (const Image &image : kImages)
        {
            RegionSet regions;
            int count = 0;
            uint32_t entry = image.entryCount;
            for (uint32_t index = 0; index < image.regionCount; ++index)
            {
                if (!loaded.held[image.regions[index]])
                    continue;
                regions.add(index);
                ++count;
                if (index < image.entryCount && kRegions[image.regions[index]].pc == pc)
                    entry = index;
            }
            if (count != 0 && loaded.vu0 && usesMemory(image, regions))
                continue;
            if (entry != image.entryCount && count > most)
            {
                best = {image.run, image.tracked, entry, regions};
                most = count;
            }
        }
        return best;
    }

    static constexpr uint32_t kLoadedBits = 10u;
    std::vector<Loaded> m_loaded = std::vector<Loaded>(1u << kLoadedBits);
    std::array<Key, kChunks> m_chunkKeys{};
    Loaded *m_current = nullptr;
    const uint8_t *m_code = nullptr;
    uint64_t m_generation = 0u;
    uint64_t m_epoch = 0u;
};
#endif
}

void noteUpload(const uint8_t *code, uint32_t offset, uint32_t bytes, uint64_t generationBefore)
{
#if PS2_VU_STATIC_PROGRAMS
    if (bytes == 0u)
        return;
    if (t_uploads.code != code || t_uploads.generation != generationBefore)
        t_uploads.chunks = ~0u;
    const uint32_t first = offset / kChunkBytes, last = (offset + bytes - 1u) / kChunkBytes;
    for (uint32_t chunk = first; chunk <= last && chunk < kChunks; ++chunk)
        t_uploads.chunks |= 1u << chunk;
    t_uploads.code = code;
    t_uploads.generation = generationBefore + 1u;
#else
    (void)code;
    (void)offset;
    (void)bytes;
    (void)generationBefore;
#endif
}

void forgetPrograms()
{
    g_epoch.fetch_add(1u, std::memory_order_relaxed);
}

bool available()
{
    return PS2_VU_STATIC_PROGRAMS != 0;
}

Lookup find(const uint8_t *code, uint32_t codeSize, uint32_t pc, uint64_t generation)
{
#if PS2_VU_STATIC_PROGRAMS
    // One for each unit, or they would take each other's place as the current code.
    thread_local Finder finders[2];
    return finders[codeSize == PS2_VU0_CODE_SIZE ? 0u : 1u].find(code, codeSize, pc, generation);
#else
    (void)code;
    (void)codeSize;
    (void)pc;
    (void)generation;
    return {};
#endif
}

namespace
{
std::atomic<Mode> &modeSetting()
{
    static std::atomic<Mode> setting = [] {
        const char *value = std::getenv("PS2_VU_STATIC");
        if (value && std::strcmp(value, "0") == 0)
            return Mode::Off;
        return value && std::strcmp(value, "verify") == 0 ? Mode::Verify : Mode::On;
    }();
    return setting;
}

#if PS2_VU_STATIC_SUPPORTED
constexpr uint32_t kDataSize = 16384u;
constexpr uint32_t kMaxPacket = 65536u;
#endif
}

#if PS2_VU_STATIC_SUPPORTED
uint32_t packetSize(const uint8_t *data, uint32_t address)
{
    uint32_t size = 0u;
    for (;;)
    {
        uint64_t tag;
        std::memcpy(&tag, data + (address + size) % kDataSize, sizeof(tag));
        const uint32_t loops = static_cast<uint32_t>(tag & 0x7FFFu);
        const uint32_t format = static_cast<uint32_t>(tag >> 58u) & 3u;
        const uint32_t registers = static_cast<uint32_t>(tag >> 60u) != 0u ? static_cast<uint32_t>(tag >> 60u) : 16u;
        if (format == 3u)
            return 0u;
        const uint32_t quadwords = format == 0u ? loops * registers
                                   : format == 1u ? (loops * registers + 1u) / 2u : loops;
        if (quadwords >= (kMaxPacket - size) / 16u)
            return 0u;
        size += 16u + quadwords * 16u;
        if ((tag & 0x8000u) != 0u)
            return size;
    }
}

#endif

namespace
{
#if PS2_VU_STATIC_SUPPORTED
void kickPacket(Context &context, uint32_t quadword)
{
    const HostFloatMode hostFloats;
    const uint32_t address = quadword * 16u;
    const uint32_t size = packetSize(context.data, address);
    if (size == 0u)
    {
        static std::atomic<bool> reported{false};
        if (!reported.exchange(true))
            std::fprintf(stderr, "[VU1] XGKICK of something that is not a GIF packet, from quadword %u\n", quadword);
        return;
    }
    const uint8_t *packet = context.data + address;
    if (address + size > kDataSize)
    {
        // Wraps around the end of VU memory.
        thread_local std::vector<uint8_t> whole;
        whole.clear();
        for (uint32_t copied = 0u; copied < size;)
        {
            const uint32_t from = (address + copied) % kDataSize;
            const uint32_t piece = std::min(size - copied, kDataSize - from);
            whole.insert(whole.end(), context.data + from, context.data + from + piece);
            copied += piece;
        }
        packet = whole.data();
    }
    if (context.capture)
    {
        const auto *const bytes = reinterpret_cast<const uint8_t *>(&size);
        context.capture->insert(context.capture->end(), bytes, bytes + sizeof(size));
        context.capture->insert(context.capture->end(), packet, packet + size);
    }
    else if (context.memory)
    {
        // Thousands of a few vertices for each picture.
        const GifArbiter *const arbiter = context.memory->gifArbiter();
        if (GS *const gs = arbiter ? arbiter->directGs() : nullptr)
            gs->processGIFPacket(packet, size);
        else
            context.memory->submitGifPacket(GifPathId::Path1, packet, size);
    }
}
#endif

void reportCounts()
{
    const CheckCounts counts = checkCounts();
    std::fprintf(stderr, "[VU1 check] %llu runs: %llu different, %llu left, %llu without a program\n",
                 static_cast<unsigned long long>(counts.runs), static_cast<unsigned long long>(counts.different),
                 static_cast<unsigned long long>(counts.left), static_cast<unsigned long long>(counts.missing));
}

thread_local Check *t_check = nullptr;
std::atomic<uint64_t> g_checked{0u}, g_different{0u}, g_left{0u}, g_missing{0u};
}

Mode mode()
{
    return modeSetting().load(std::memory_order_relaxed);
}

void setMode(Mode mode)
{
    modeSetting().store(mode, std::memory_order_relaxed);
}

bool run(const Lookup &lookup, VU1State &state, uint32_t &workingClip, uint8_t *data,
         PS2Memory *memory, std::vector<uint8_t> *capture)
{
#if PS2_VU_STATIC_SUPPORTED
    Context context{&state, data, workingClip, lookup.regions, &kickPacket, memory, capture};
    // Its packets one after the other, without letting go of the GS in between.
    const GSStateHold stateHold;
    const GSSubmissionHold submissionHold;
    const FloatMode vuFloats;
    bool ended = true;
    if (!lookup.tracked || capture || !runStill(lookup, context, ended))
        ended = lookup.run(context, lookup.entry);
    workingClip = context.workingClip;
    return ended;
#else
    (void)lookup;
    (void)state;
    (void)workingClip;
    (void)data;
    (void)memory;
    (void)capture;
    return false;
#endif
}

Check::Check(const Lookup &lookup, const VU1State &state, uint32_t workingClip, const uint8_t *data)
    : m_start(state.pc), m_state(state), m_data(data, data + PS2_VU1_DATA_SIZE)
{
    m_ended = run(lookup, m_state, workingClip, m_data.data(), nullptr, &m_packets);
    t_check = this;
}

Check::~Check()
{
    t_check = nullptr;
}

std::vector<uint8_t> *Check::capture()
{
    return t_check ? &t_check->m_timedPackets : nullptr;
}

void Check::compare(const VU1State &state, const uint8_t *data)
{
    t_check = nullptr;
    if (!m_ended)
    {
        g_left.fetch_add(1u, std::memory_order_relaxed);
        return;
    }
    const auto differs = [](const auto &a, const auto &b) { return std::memcmp(&a, &b, sizeof(a)) != 0; };
    const bool packets = m_packets != m_timedPackets;
    const bool memory = std::memcmp(m_data.data(), data, m_data.size()) != 0;
    const bool vf = differs(m_state.vf, state.vf), vi = differs(m_state.vi, state.vi);
    const bool acc = differs(m_state.acc, state.acc), q = differs(m_state.q, state.q), p = differs(m_state.p, state.p);
    const bool other = differs(m_state.i, state.i) || m_state.clip != state.clip || m_state.pc != state.pc;
    const uint64_t count = g_checked.fetch_add(1u, std::memory_order_relaxed) + 1u;
    if (packets || memory || vf || vi || acc || q || p || other)
    {
        const uint64_t number = g_different.fetch_add(1u, std::memory_order_relaxed);
        if (number < 32u)
        {
            std::fprintf(stderr, "[VU1 check] program at pc 0x%04X differs:%s%s%s%s%s%s%s%s\n", m_start,
                         packets ? " packets" : "", memory ? " memory" : "", vf ? " VF" : "", vi ? " VI" : "",
                         acc ? " ACC" : "", q ? " Q" : "", p ? " P" : "", other ? " I, CLIP or PC" : "");
            uint32_t shown = 0u;
            for (uint32_t offset = 0u; offset < m_data.size() && shown < 4u; offset += 4u)
            {
                uint32_t mine, timed;
                std::memcpy(&mine, m_data.data() + offset, sizeof(mine));
                std::memcpy(&timed, data + offset, sizeof(timed));
                if (mine == timed)
                    continue;
                std::fprintf(stderr, "    quadword %u, word %u: %08X, timed code %08X\n", offset / 16u,
                             offset / 4u % 4u, mine, timed);
                ++shown;
            }
        }
    }
    if (count % 20000u == 0u)
        reportCounts();
}

void Check::compareRegisters(const VU1State &mine, const VU1State &timed)
{
    const auto same = [](const auto &a, const auto &b) { return std::memcmp(&a, &b, sizeof(a)) == 0; };
    const uint64_t count = g_checked.fetch_add(1u, std::memory_order_relaxed) + 1u;
    if (!same(mine.vf, timed.vf) || !same(mine.vi, timed.vi) || !same(mine.acc, timed.acc) || !same(mine.q, timed.q) ||
        !same(mine.p, timed.p) || !same(mine.i, timed.i) || mine.r != timed.r || mine.clip != timed.clip ||
        mine.pc != timed.pc)
    {
        if (g_different.fetch_add(1u, std::memory_order_relaxed) < 32u)
        {
            std::fprintf(stderr, "[VU0 check] a program that ends at pc 0x%03X differs\n", timed.pc);
            for (int reg = 0; reg < 32; ++reg)
                for (int lane = 0; lane < 4; ++lane)
                    if (!same(mine.vf[reg][lane], timed.vf[reg][lane]))
                        std::fprintf(stderr, "    VF%d.%c: %08X, timed code %08X\n", reg, "xyzw"[lane],
                                     std::bit_cast<uint32_t>(mine.vf[reg][lane]),
                                     std::bit_cast<uint32_t>(timed.vf[reg][lane]));
        }
    }
    if (count % 20000u == 0u)
        reportCounts();
}

CheckCounts checkCounts()
{
    return {g_checked.load(std::memory_order_relaxed), g_different.load(std::memory_order_relaxed),
            g_left.load(std::memory_order_relaxed), g_missing.load(std::memory_order_relaxed)};
}

void countMissing()
{
    g_missing.fetch_add(1u, std::memory_order_relaxed);
}
}
