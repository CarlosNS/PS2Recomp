#include "runtime/ps2_memory.h"
#include "runtime/ps2_address.h"
#include "runtime/ps2_guest_memory.h"
#include "runtime/gs/gs_frontend.h"
#include "ps2_log.h"
#include <array>
#include <atomic>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <utility>
#include <algorithm>
#include <string>
#include <vector>

namespace
{
    inline void inRange(uint32_t offset, size_t bytes, size_t regionSize, const char *op, uint32_t address)
    {
        if (static_cast<uint64_t>(offset) + static_cast<uint64_t>(bytes) > static_cast<uint64_t>(regionSize))
        {
            throw std::runtime_error(std::string(op) + " out-of-bounds at address: 0x" + std::to_string(address));
        }
    }

    template <typename T>
    inline T loadScalar(const uint8_t *base, uint32_t offset, size_t regionSize, const char *op, uint32_t address)
    {
        inRange(offset, sizeof(T), regionSize, op, address);
        T value{};
        std::memcpy(&value, base + offset, sizeof(T));
        return value;
    }

    template <typename T>
    inline void storeScalar(uint8_t *base, uint32_t offset, size_t regionSize, T value, const char *op, uint32_t address)
    {
        inRange(offset, sizeof(T), regionSize, op, address);
        std::memcpy(base + offset, &value, sizeof(T));
    }

    // An empty buffer with room for `bytes`. With a geometry thread, the one of
    // those it has finished with that fits best: a list of a megabyte put in a
    // buffer that served a small one would grow it, copy by copy, on pages the
    // kernel has to map again.
    std::vector<uint8_t> acquireBufferFor(PS2GeometryThread *geometry, size_t bytes)
    {
        std::vector<uint8_t> chosen;
        if (geometry)
        {
            constexpr size_t kMaxSpare = 32u;
            static thread_local std::vector<std::vector<uint8_t>> spares;
            for (std::vector<uint8_t> spare = geometry->acquireBuffer(); spare.capacity() != 0u;
                 spare = geometry->acquireBuffer())
                spares.push_back(std::move(spare));
            const auto better = [bytes](const auto &a, const auto &b)
            {
                const bool aFits = a.capacity() >= bytes, bFits = b.capacity() >= bytes;
                return aFits != bFits ? aFits : aFits ? a.capacity() < b.capacity() : a.capacity() > b.capacity();
            };
            if (const auto best = std::min_element(spares.begin(), spares.end(), better); best != spares.end())
            {
                std::swap(*best, spares.back());
                chosen = std::move(spares.back());
                spares.pop_back();
            }
            // Room for a few of the longest lists, not for one in every buffer.
            constexpr size_t kMaxSpareBytes = 8u * 1024u * 1024u;
            size_t held = 0u, kept = 0u;
            while (kept < spares.size() && kept < kMaxSpare && (held += spares[kept].capacity()) <= kMaxSpareBytes)
                ++kept;
            spares.resize(kept);
        }
        chosen.reserve(bytes);
        return chosen;
    }

    // Puts a DMA chain together, piece by piece as its tags are read: their
    // data often lies beside them, and nothing has to be fetched from memory
    // twice. DQ8's list for a frame is 6,500 pieces, most of 16 bytes.
    //
    // What a DIRECT command sends can be left out: `sources` keeps a copy of
    // guest pages that do not change, which is where textures are.
    class ChainCopy
    {
    public:
        // `start`: address of its first tag.
        ChainCopy(PS2GeometryThread *geometry, bool vif1, uint32_t start)
            : m_lately(s_lately[(start >> 4) % s_lately.size()]), m_start(start),
              m_sources(vif1 && geometry ? geometry->sources().get() : nullptr),
              m_scanning(vif1 && geometry != nullptr), m_geometry(geometry)
        {
            if (m_scanning)
                scan = geometry->interruptScan();
        }

        void append(const uint8_t *from, uint32_t size)
        {
            if (m_count != 0u)
            {
                GifSegment &last = m_ahead[(m_first + m_count - 1u) % kAhead];
                if (last.data + last.size == from)
                {
                    last.size += size;
                    return;
                }
            }
            if (m_count == kAhead)
                settleFirst();
            m_ahead[(m_first + m_count++) % kAhead] = {from, size};
            // On its way while the pieces before it are copied. The large
            // ones may be left out, and the processor sees those coming.
            if (size < kSmallestKept)
                for (uint32_t offset = 0u; offset < size; offset += kLine)
                    __builtin_prefetch(from + offset);
        }

        void finish()
        {
            while (m_count != 0u)
                settleFirst();
            if (m_scanning)
                scan.advance(data.data(), data.size(), &kept, place);
            if (!kept.empty())
                lease = std::move(m_held);
            if (data.size() > kShort)
            {
                s_long = std::max(data.size(), s_long - s_long / 16u);
                m_lately = {m_start, data.size()};
            }
        }

        std::vector<uint8_t> data;
        std::vector<PS2KeptPiece> kept;
        std::shared_ptr<const void> lease;
        PS2GeometryThread::InterruptScan scan; // where it is after the chain
        PS2GeometryThread::InterruptScan::Place place;

    private:
        void settleFirst()
        {
            const GifSegment piece = m_ahead[m_first];
            m_first = (m_first + 1u) % kAhead;
            --m_count;
            const size_t before = data.size();
            if (piece.size >= kSmallestKept && m_sources && m_lastCopied && keep(piece))
            {
                m_lastCopied = false;
            }
            else
            {
                makeRoom(data.size() + piece.size);
                data.insert(data.end(), piece.data, piece.data + piece.size);
                m_lastCopied = piece.size >= 4u;
            }
            // While it is still in the cache. Not the last piece: whether what
            // its command takes is left out is known with the next one.
            if (m_scanning && before >= place.position + kScanned)
                scan.advance(data.data(), before, &kept, place);
        }

        // Most chains are short. The others take a buffer that held one like
        // them, for growing means copying.
        void makeRoom(size_t bytes)
        {
            if (bytes <= data.capacity())
                return;
            // As long as the last one that began there, and some more. With the
            // longest of all for each, a queue of 16 MB took 45.
            const size_t expected = m_lately.start == m_start ? m_lately.bytes + m_lately.bytes / 8u : s_long;
            std::vector<uint8_t> wider = acquireBufferFor(
                m_geometry, bytes <= kShort ? kShort : std::max({bytes, expected, data.capacity() * 2u}));
            wider.insert(wider.end(), data.begin(), data.end());
            data = std::move(wider);
        }

        bool keep(const GifSegment &piece)
        {
            uint32_t command = 0u;
            std::memcpy(&command, data.data() + data.size() - 4u, sizeof(command));
            const uint32_t quadwords = (command & 0xFFFFu) == 0u ? 65536u : command & 0xFFFFu;
            if (((command >> 24) & 0x7Eu) != 0x50u || quadwords * 16u != piece.size)
                return false;
            if (!m_held)
                m_held = m_sources->lease();
            uint64_t version = 0u;
            const uint8_t *copy = m_held ? m_sources->find(piece.data, piece.size, version, *m_held) : nullptr;
            if (!copy)
                return false;
            kept.push_back({static_cast<uint32_t>(data.size()), piece.size, copy, version});
            return true;
        }

        static constexpr uint32_t kSmallestKept = 512u, kLine = 64u;
        static constexpr size_t kAhead = 8u, kScanned = 8192u, kShort = 4096u;
        static inline thread_local size_t s_long = 0u; // bytes of the longest chain lately
        struct Lately
        {
            uint32_t start; // of the chain
            size_t bytes;   // it had
        };
        static inline thread_local std::array<Lately, 64> s_lately{};
        Lately &m_lately;
        const uint32_t m_start;
        std::array<GifSegment, kAhead> m_ahead{};
        size_t m_first = 0u, m_count = 0u;
        bool m_lastCopied = false;
        PS2GuestSources *m_sources;
        std::shared_ptr<PS2GuestSources::Lease> m_held;
        const bool m_scanning;
        PS2GeometryThread *m_geometry;
    };

    // What the search for interrupts found in the chain just put together.
    struct ChainScan
    {
        const uint8_t *data = nullptr;
        PS2GeometryThread::InterruptScan after;
        bool found = false, keptFits = false;
    };
    thread_local ChainScan g_chainScan;

    size_t wholeSize(const PS2GeometryThread::Transfer &transfer)
    {
        size_t bytes = transfer.data.size();
        for (const PS2KeptPiece &piece : transfer.kept)
            bytes += piece.size;
        return bytes;
    }

    // The transfer as if nothing had been left out.
    void putBack(PS2GeometryThread::Transfer &transfer)
    {
        std::vector<uint8_t> whole;
        uint32_t from = 0u;
        for (const PS2KeptPiece &piece : transfer.kept)
        {
            whole.insert(whole.end(), transfer.data.begin() + from, transfer.data.begin() + piece.position);
            whole.insert(whole.end(), piece.data, piece.data + piece.size);
            from = piece.position;
        }
        whole.insert(whole.end(), transfer.data.begin() + from, transfer.data.end());
        transfer.data = std::move(whole);
        transfer.kept.clear();
        transfer.lease.reset();
    }

    inline bool isGsPrivReg(uint32_t addr)
    {
        return Ps2AddressInRange(addr, PS2_GS_PRIV_REG_BASE, PS2_GS_PRIV_REG_SIZE);
    }

    inline bool isIoRegister(uint32_t addr)
    {
        return Ps2AddressInRange(addr, PS2_IO_BASE, PS2_IO_SIZE);
    }

    inline uint64_t *gsRegPtr(GSRegisters &gs, uint32_t addr)
    {
        // Support both 64-bit base offsets and +4 dword aliases.
        uint32_t off = (addr - PS2_GS_PRIV_REG_BASE) & ~0x7u;
        switch (off)
        {
        case 0x0000:
            return &gs.pmode;
        case 0x0010:
            return &gs.smode1;
        case 0x0020:
            return &gs.smode2;
        case 0x0030:
            return &gs.srfsh;
        case 0x0040:
            return &gs.synch1;
        case 0x0050:
            return &gs.synch2;
        case 0x0060:
            return &gs.syncv;
        case 0x0070:
            return &gs.dispfb1;
        case 0x0080:
            return &gs.display1;
        case 0x0090:
            return &gs.dispfb2;
        case 0x00A0:
            return &gs.display2;
        case 0x00B0:
            return &gs.extbuf;
        case 0x00C0:
            return &gs.extdata;
        case 0x00D0:
            return &gs.extwrite;
        case 0x00E0:
            return &gs.bgcolor;
        // CSR (offset 0x1000) is intentionally not handled here: it is
        // std::atomic<uint64_t> and no longer converts to uint64_t*. Callers must
        // check for offset 0x1000 themselves and go through writeCsrHalf/
        // writeCsrFull/gs.csr.load() instead of gsRegPtr().
        case 0x1010:
            return &gs.imr;
        case 0x1040:
            return &gs.busdir;
        case 0x1080:
            return &gs.siglblid;
        default:
            return nullptr;
        }
    }

    constexpr uint32_t kGsCsrRegOffset = 0x1000u;
    constexpr uint32_t kGsSigLblIdRegOffset = 0x1080u;

    // CSR and SIGLBLID hold what SIGNAL, FINISH and LABEL left there, which
    // come through the GIF. Most reads of CSR are for the FIELD bit; they
    // only wait in a game that has used one of the three.
    inline void syncGsEvents(const PS2Memory &memory, uint32_t regOff)
    {
        if ((regOff == kGsCsrRegOffset && GS::eventsUsed()) || regOff == kGsSigLblIdRegOffset)
            memory.syncGeometry();
    }

    // Atomically apply a 32-bit write to one half (off=0 low dword, off=4 high
    // dword) of the GS CSR register. Bits 0..1 of the low dword (SIGNAL/FINISH) are
    // write-one-to-clear; everything else is a plain merge. Uses compare_exchange
    // so the whole read-modify-write is a single atomic step -- this register is
    // also touched by the vsync worker (FIELD bit) and the GIF (SIGNAL/FINISH) on
    // other threads, so a load-then-store here would race with them.
    inline void writeCsrHalf(std::atomic<uint64_t> &csr, uint32_t off, uint32_t value)
    {
        constexpr uint32_t kW1cMask = 0x3u;
        uint64_t expected = csr.load();
        uint64_t desired;
        do
        {
            if (off == 0u)
            {
                uint32_t oldLow = static_cast<uint32_t>(expected & 0xFFFFFFFFull);
                uint32_t mergedLow = (oldLow & kW1cMask) | (value & ~kW1cMask);
                desired = (expected & 0xFFFFFFFF00000000ull) | static_cast<uint64_t>(mergedLow);
                desired &= ~static_cast<uint64_t>(value & kW1cMask);
            }
            else
            {
                uint64_t mask = 0xFFFFFFFFull << (off * 8u);
                desired = (expected & ~mask) | (static_cast<uint64_t>(value) << (off * 8u));
            }
        } while (!csr.compare_exchange_weak(expected, desired));
    }

    // Same as writeCsrHalf but for a full 64-bit CSR write (bits 0..1 are still
    // write-one-to-clear against the current value).
    inline void writeCsrFull(std::atomic<uint64_t> &csr, uint64_t value)
    {
        constexpr uint64_t kW1cMask = 0x3ull;
        uint64_t expected = csr.load();
        uint64_t desired;
        do
        {
            desired = (expected & kW1cMask) | (value & ~kW1cMask);
            desired &= ~(value & kW1cMask);
        } while (!csr.compare_exchange_weak(expected, desired));
    }

    constexpr std::array<uint32_t, 4> kEeTimerBases = {
        0x10000000u,
        0x10000800u,
        0x10001000u,
        0x10001800u,
    };
    constexpr uint32_t kEeTimerCountOffset = 0x00u;
    constexpr uint32_t kEeTimerModeOffset = 0x10u;
    constexpr uint32_t kEeTimerCompareOffset = 0x20u;
    constexpr uint32_t kEeTimerHoldOffset = 0x30u;
    constexpr uint32_t kEeTimerModeClksMask = 0x3u;
    constexpr uint32_t kEeTimerModeConfigMask = 0x3FFu;
    constexpr uint32_t kEeTimerModeStatusMask = 0xC00u;
    constexpr uint32_t kEeTimerModeZret = 1u << 6;
    constexpr uint32_t kEeTimerModeCue = 1u << 7;
    constexpr uint32_t kEeTimerModeCmpe = 1u << 8;
    constexpr uint32_t kEeTimerModeOvfe = 1u << 9;
    constexpr uint32_t kEeTimerModeEquf = 1u << 10;
    constexpr uint32_t kEeTimerModeOvff = 1u << 11;
    constexpr uint64_t kEeClockHz = 294912000ull;
    constexpr std::array<uint64_t, 4> kEeTimerClockHz = {
        147456000ull,
        9216000ull,
        576000ull,
        15734ull,
    };

    inline bool decodeEeTimerRegister(uint32_t address, size_t &timerIndex, uint32_t &offset)
    {
        for (size_t index = 0; index < kEeTimerBases.size(); ++index)
        {
            const uint32_t candidateOffset = address - kEeTimerBases[index];
            if (candidateOffset == kEeTimerCountOffset ||
                candidateOffset == kEeTimerModeOffset ||
                candidateOffset == kEeTimerCompareOffset ||
                (index < 2u && candidateOffset == kEeTimerHoldOffset))
            {
                timerIndex = index;
                offset = candidateOffset;
                return true;
            }
        }
        return false;
    }

    constexpr uint64_t ticksUntilMatch(uint32_t count, uint32_t target)
    {
        const uint32_t distance = (target - count) & 0xFFFFu;
        return distance == 0u ? 0x10000ull : static_cast<uint64_t>(distance);
    }

    struct DmaTagView
    {
        uint16_t qwc = 0;
        uint8_t id = 0;
        bool irq = false;
        uint32_t addr = 0;
        uint32_t upper = 0;
    };

    inline DmaTagView decodeDmaTag(uint64_t tag)
    {
        DmaTagView out{};
        out.qwc = static_cast<uint16_t>(tag & 0xFFFFu);
        out.id = static_cast<uint8_t>((tag >> 28u) & 0x7u);
        out.irq = ((tag >> 31u) & 0x1ull) != 0ull;
        out.addr = static_cast<uint32_t>((tag >> 32u) & 0x7FFFFFFFu);
        out.upper = static_cast<uint32_t>((tag >> 16u) & 0xFFFFu);
        return out;
    }

    inline uint32_t gifTagNloop(uint64_t tagLo)
    {
        return static_cast<uint32_t>(tagLo & 0x7FFFu);
    }

    inline uint8_t gifTagFlg(uint64_t tagLo)
    {
        return static_cast<uint8_t>((tagLo >> 58u) & 0x3u);
    }

    inline uint32_t gifTagNreg(uint64_t tagLo)
    {
        uint32_t nreg = static_cast<uint32_t>((tagLo >> 60u) & 0xFu);
        return nreg == 0u ? 16u : nreg;
    }

}

// Helpers for GS VRAM addressing (PSMCT32 path).
static inline uint32_t gs_vram_offset(uint32_t basePage, uint32_t x, uint32_t y, uint32_t fbw)
{
    // basePage is in 2048-byte units; fbw is in blocks of 64 pixels.
    uint32_t strideBytes = fbw * 64 * 4;
    return basePage * 2048 + y * strideBytes + x * 4;
}

PS2Memory::PS2Memory()
    : m_rdram(nullptr), m_scratchpad(nullptr), iop_ram(nullptr), m_seenGifCopy(false), m_gsVRAM(nullptr)
{
    ps2SetScratchpadHostPtr(nullptr);
}

PS2Memory::~PS2Memory()
{
    stopGeometryThread();
    if (m_rdram)
    {
        ps2SetScratchpadHostPtr(nullptr);
        PS2GuestMemory memory{m_rdram, m_scratchpad};
        ps2FreeGuestMemory(memory);
        m_rdram = nullptr;
        m_scratchpad = nullptr;
    }

    if (m_gsVRAM)
    {
        delete[] m_gsVRAM;
        m_gsVRAM = nullptr;
    }

    if (m_vu1Code)
    {
        delete[] m_vu1Code;
        m_vu1Code = nullptr;
    }
    if (m_vu1Data)
    {
        delete[] m_vu1Data;
        m_vu1Data = nullptr;
    }
    if (m_vu0Code)
    {
        delete[] m_vu0Code;
        m_vu0Code = nullptr;
    }
    if (m_vu0Data)
    {
        delete[] m_vu0Data;
        m_vu0Data = nullptr;
    }

    if (iop_ram)
    {
        delete[] iop_ram;
        iop_ram = nullptr;
    }
}

bool PS2Memory::initialize(size_t ramSize)
{
    auto cleanup = [this]()
    {
        PS2GuestMemory memory{m_rdram, m_scratchpad};
        ps2FreeGuestMemory(memory);
        delete[] iop_ram;
        delete[] m_gsVRAM;
        delete[] m_vu0Code;
        delete[] m_vu0Data;
        delete[] m_vu1Code;
        delete[] m_vu1Data;
        m_rdram = nullptr;
        m_scratchpad = nullptr;
        ps2SetScratchpadHostPtr(nullptr);
        iop_ram = nullptr;
        m_gsVRAM = nullptr;
        m_vu0Code = nullptr;
        m_vu0Data = nullptr;
        m_vu1Code = nullptr;
        m_vu1Data = nullptr;
    };

    cleanup();
    m_seenGifCopy = false;
    m_dmaStartCount.store(0, std::memory_order_relaxed);
    m_gifCopyCount.store(0, std::memory_order_relaxed);
    m_gsWriteCount.store(0, std::memory_order_relaxed);
    m_vifWriteCount.store(0, std::memory_order_relaxed);
    {
        std::lock_guard<std::mutex> lock(m_completedDmacMutex);
        m_completedDmacCauses.clear();
    }
    m_codeRegions.clear();
    m_path3Masked = false;
    m_path3MaskedFifo.clear();
    m_vif1PendingPath2ImageQwc = 0u;
    m_vif1PendingPath2DirectHl = false;
    resetEeTimers();

    try
    {
        // Main RAM and the scratchpad, cleared.
        const PS2GuestMemory memory = ps2AllocateGuestMemory(ramSize);
        if (!memory.ram)
            throw std::bad_alloc();
        m_rdram = memory.ram;
        m_scratchpad = memory.scratchpad;
        ps2SetScratchpadHostPtr(m_scratchpad);

        // Initialize EE TLB entries (R5900 has 48 entries).
        m_tlbEntries.assign(48, TLBEntry{0, 0, 0, false});

        // Allocate IOP RAM
        iop_ram = new uint8_t[2 * 1024 * 1024]; // 2MB

        // Initialize IOP RAM with zeros
        std::memset(iop_ram, 0, 2 * 1024 * 1024);

        // Initialize I/O registers
        m_ioRegisters.clear();

        // Initialize GS registers
        memset(&gs_regs, 0, sizeof(gs_regs));
        // memset zero-fills std::atomic<uint64_t>::csr's bytes, which is not itself
        // a guaranteed-valid atomic store; make the zero-initialization explicit.
        gs_regs.csr.store(0);
        gs_regs.dispfb1 = (0ULL << 0) | (10ULL << 9) | (0ULL << 15) | (0ULL << 32) | (0ULL << 43);
        gs_regs.display1 = (0ULL << 0) | (0ULL << 12) | (0ULL << 23) | (0ULL << 27) | (639ULL << 32) | (447ULL << 44);
        gs_regs.dispfb2 = gs_regs.dispfb1;
        gs_regs.display2 = gs_regs.display1;

        // Allocate GS VRAM (4MB)
        m_gsVRAM = new uint8_t[PS2_GS_VRAM_SIZE];
        std::memset(m_gsVRAM, 0, PS2_GS_VRAM_SIZE);

        m_vu0Code = new uint8_t[PS2_VU0_CODE_SIZE];
        m_vu0Data = new uint8_t[PS2_VU0_DATA_SIZE];
        std::memset(m_vu0Code, 0, PS2_VU0_CODE_SIZE);
        std::memset(m_vu0Data, 0, PS2_VU0_DATA_SIZE);

        m_vu1Code = new uint8_t[PS2_VU1_CODE_SIZE];
        m_vu1Data = new uint8_t[PS2_VU1_DATA_SIZE];
        std::memset(m_vu1Code, 0, PS2_VU1_CODE_SIZE);
        std::memset(m_vu1Data, 0, PS2_VU1_DATA_SIZE);
        markVU0CodeModified();
        markVU1CodeModified();

        // Initialize VIF registers
        memset(&vif0_regs, 0, sizeof(vif0_regs));
        memset(&vif1_regs, 0, sizeof(vif1_regs));

        // Initialize DMA registers
        memset(dma_regs, 0, sizeof(dma_regs));

        return true;
    }
    catch (const std::exception &e)
    {
        std::cerr << "Error initializing PS2 memory: " << e.what() << std::endl;
        cleanup();
        return false;
    }
}

void PS2Memory::resetEeTimers() noexcept
{
    settleEeTimers();
    m_eeTimers = {};
    m_anyEeTimerCued = false;
    m_eeTimerPendingCycles = 0u;
    m_eeTimerFoldCycles = 0u;
    m_eeTimerHeldInterrupts = 0u;
}

void PS2Memory::refreshEeTimersCued() noexcept
{
    // Write path only: advanceEeTimers is the hot side and just reads the
    // flag.
    m_anyEeTimerCued = false;
    for (const EeTimer &timer : m_eeTimers)
    {
        if ((timer.mode & kEeTimerModeCue) != 0u)
        {
            m_anyEeTimerCued = true;
            return;
        }
    }
}

uint32_t PS2Memory::takePendingVifInterrupts() noexcept
{
    // Runs after every guest dispatch. The exchange is a locked RMW; the
    // pending set is almost always empty, so the plain load answers first.
    if (m_pendingVifInterrupts.load(std::memory_order_acquire) == 0u)
    {
        return 0u;
    }
    return m_pendingVifInterrupts.exchange(0u, std::memory_order_acq_rel);
}

uint32_t PS2Memory::advanceEeTimers(uint64_t eeCycles) noexcept
{
    // Runs on every guest safe point. Cycles pile up until one could carry a
    // cued timer to its compare value or past 0xFFFF; folding them in then is
    // the same integer arithmetic as folding each charge as it comes, and
    // nothing visible changes before that point.
    settleEeTimers();
    if (!m_anyEeTimerCued || (eeCycles == 0u && m_eeTimerPendingCycles == 0u))
    {
        return 0u;
    }
    m_eeTimerPendingCycles += eeCycles;
    if (m_eeTimerPendingCycles < m_eeTimerFoldCycles)
    {
        return 0u;
    }
    return foldEeTimers();
}

uint32_t PS2Memory::foldEeTimers() noexcept
{
    const uint64_t cycles = m_eeTimerPendingCycles;
    m_eeTimerPendingCycles = 0u;
    const uint32_t interruptMask = cycles != 0u ? stepEeTimers(cycles) : 0u;
    m_eeTimerFoldCycles = cyclesUntilEeTimerCrossing();
    return interruptMask;
}

uint64_t PS2Memory::cyclesUntilEeTimerCrossing() const noexcept
{
    uint64_t nearest = std::numeric_limits<uint64_t>::max();
    for (const EeTimer &timer : m_eeTimers)
    {
        if ((timer.mode & kEeTimerModeCue) == 0u)
        {
            continue;
        }
        const uint32_t count = timer.count & 0xFFFFu;
        const uint64_t ticks = std::min<uint64_t>(ticksUntilMatch(count, timer.compare & 0xFFFFu),
                                                  0x10000ull - count);
        const uint64_t clockHz = kEeTimerClockHz[timer.mode & kEeTimerModeClksMask];
        const uint64_t numerator = ticks * kEeClockHz - timer.clockRemainder;
        nearest = std::min(nearest, (numerator + clockHz - 1u) / clockHz);
    }
    return nearest;
}

void PS2Memory::flushEeTimers() noexcept
{
    settleEeTimers();
    if (m_eeClockQuietUntil != nullptr)
    {
        m_eeClockQuietUntil->store(0u, std::memory_order_relaxed);
    }
    if (m_eeTimerPendingCycles != 0u)
    {
        m_eeTimerHeldInterrupts |= foldEeTimers();
    }
    m_eeTimerFoldCycles = 0u;
}

uint32_t PS2Memory::stepEeTimers(uint64_t eeCycles) noexcept
{
    uint32_t interruptMask = std::exchange(m_eeTimerHeldInterrupts, 0u);
    for (size_t index = 0; index < m_eeTimers.size(); ++index)
    {
        EeTimer &timer = m_eeTimers[index];
        if ((timer.mode & kEeTimerModeCue) == 0u)
        {
            continue;
        }

        const uint64_t clockHz = kEeTimerClockHz[timer.mode & kEeTimerModeClksMask];
        uint64_t ticks = 0u;
        if (eeCycles < kEeClockHz)
        {
            // The hot case by far: this runs on every guest safe point with a
            // handful of cycles, so the two 64-bit divisions the general form
            // needs are pure overhead. Below one EE second wholeSeconds is
            // zero, and a sub-tick accumulation needs no division at all.
            const uint64_t scaled = eeCycles * clockHz + timer.clockRemainder;
            if (scaled < kEeClockHz)
            {
                timer.clockRemainder = scaled;
                continue;
            }
            ticks = scaled / kEeClockHz;
            timer.clockRemainder = scaled % kEeClockHz;
        }
        else
        {
            const uint64_t wholeSeconds = eeCycles / kEeClockHz;
            const uint64_t remainingCycles = eeCycles % kEeClockHz;
            const uint64_t scaled = remainingCycles * clockHz + timer.clockRemainder;
            ticks = wholeSeconds * clockHz + scaled / kEeClockHz;
            timer.clockRemainder = scaled % kEeClockHz;
        }
        if (ticks == 0u)
        {
            continue;
        }

        const uint32_t oldCount = timer.count & 0xFFFFu;
        const uint32_t compare = timer.compare & 0xFFFFu;
        const uint64_t compareDistance = ticksUntilMatch(oldCount, compare);
        const uint64_t overflowDistance = 0x10000ull - oldCount;
        const bool zeroReturn = (timer.mode & kEeTimerModeZret) != 0u;
        const bool compareReached = ticks >= compareDistance;
        bool overflowReached = false;

        if (zeroReturn)
        {
            overflowReached = ticks >= overflowDistance && overflowDistance <= compareDistance;
            if (compareReached)
            {
                const uint64_t remaining = ticks - compareDistance;
                timer.count = compare == 0u
                                  ? static_cast<uint32_t>(remaining & 0xFFFFu)
                                  : static_cast<uint32_t>(remaining % compare);
            }
            else
            {
                timer.count = static_cast<uint32_t>((oldCount + ticks) & 0xFFFFu);
            }
        }
        else
        {
            overflowReached = ticks >= overflowDistance;
            timer.count = static_cast<uint32_t>((oldCount + ticks) & 0xFFFFu);
        }

        if (compareReached && (timer.mode & kEeTimerModeCmpe) != 0u && (timer.mode & kEeTimerModeEquf) == 0u)
        {
            timer.mode |= kEeTimerModeEquf;
            interruptMask |= 1u << index;
        }
        if (overflowReached && (timer.mode & kEeTimerModeOvfe) != 0u && (timer.mode & kEeTimerModeOvff) == 0u)
        {
            timer.mode |= kEeTimerModeOvff;
            interruptMask |= 1u << index;
        }
    }
    return interruptMask;
}

uint64_t PS2Memory::cyclesUntilNextEeTimerInterrupt() noexcept
{
    settleEeTimers();
    if (!m_anyEeTimerCued)
    {
        return std::numeric_limits<uint64_t>::max();
    }
    if (m_eeTimerHeldInterrupts != 0u)
    {
        return 1u;
    }
    uint64_t nearest = std::numeric_limits<uint64_t>::max();
    for (const EeTimer &timer : m_eeTimers)
    {
        if ((timer.mode & kEeTimerModeCue) == 0u)
        {
            continue;
        }

        const uint32_t count = timer.count & 0xFFFFu;
        const uint32_t compare = timer.compare & 0xFFFFu;
        const uint64_t compareDistance = ticksUntilMatch(count, compare);
        const uint64_t overflowDistance = 0x10000ull - count;
        uint64_t eventTicks = std::numeric_limits<uint64_t>::max();

        if ((timer.mode & kEeTimerModeCmpe) != 0u &&
            (timer.mode & kEeTimerModeEquf) == 0u)
        {
            eventTicks = compareDistance;
        }
        const bool overflowCanOccur = (timer.mode & kEeTimerModeZret) == 0u ||
                                      overflowDistance <= compareDistance;
        if (overflowCanOccur &&
            (timer.mode & kEeTimerModeOvfe) != 0u &&
            (timer.mode & kEeTimerModeOvff) == 0u)
        {
            eventTicks = std::min(eventTicks, overflowDistance);
        }
        if (eventTicks == std::numeric_limits<uint64_t>::max())
        {
            continue;
        }

        const uint64_t clockHz = kEeTimerClockHz[timer.mode & kEeTimerModeClksMask];
        const uint64_t numerator = eventTicks * kEeClockHz - timer.clockRemainder;
        const uint64_t cycles = (numerator + clockHz - 1u) / clockHz;
        // Cycles still waiting to be folded in have already run.
        const uint64_t left = cycles > m_eeTimerPendingCycles ? cycles - m_eeTimerPendingCycles : 1u;
        nearest = std::min(nearest, std::max<uint64_t>(1u, left));
    }
    return nearest;
}

bool PS2Memory::isScratchpad(uint32_t address) const
{
    return ps2IsScratchpadAddress(address);
}

uint8_t *PS2Memory::mapVuMemory(uint32_t physAddr, uint32_t size, uint32_t &offset, uint32_t &limit)
{
    return const_cast<uint8_t *>(static_cast<const PS2Memory *>(this)->mapVuMemory(physAddr, size, offset, limit));
}

const uint8_t *PS2Memory::mapVuMemory(uint32_t physAddr, uint32_t size, uint32_t &offset, uint32_t &limit) const
{
    auto mapRange = [&](uint32_t base, uint32_t rangeSize, const uint8_t *ptr) -> const uint8_t *
    {
        if (!ptr || physAddr < base)
        {
            return nullptr;
        }
        const uint32_t local = physAddr - base;
        if (local >= rangeSize || size > (rangeSize - local))
        {
            return nullptr;
        }
        offset = local;
        limit = rangeSize;
        return ptr;
    };

    if (const uint8_t *ptr = mapRange(PS2_VU0_CODE_BASE, PS2_VU0_CODE_SIZE, m_vu0Code))
    {
        return ptr;
    }
    if (const uint8_t *ptr = mapRange(PS2_VU0_DATA_BASE, PS2_VU0_DATA_SIZE, m_vu0Data))
    {
        return ptr;
    }
    const uint8_t *ptr = mapRange(PS2_VU1_CODE_BASE, PS2_VU1_CODE_SIZE, m_vu1Code);
    if (!ptr)
    {
        ptr = mapRange(PS2_VU1_DATA_BASE, PS2_VU1_DATA_SIZE, m_vu1Data);
    }
    if (ptr)
    {
        syncGeometry();
    }
    return ptr;
}

uint32_t PS2Memory::translateAddress(uint32_t virtualAddress)
{
    if (isScratchpad(virtualAddress))
    {
        return ps2ScratchpadOffset(virtualAddress);
    }

    // EE uncached aliases of main RAM (per PS2 memory map):
    //   0x20000000-0x3FFFFFFF -> 32MB mirror of RDRAM
    // This includes the accelerated window rooted at 0x30100000.
    if (Ps2IsUncachedRamMirrorAddress(virtualAddress))
    {
        return virtualAddress & PS2_RAM_MASK;
    }

    // KSEG0/KSEG1 direct-mapped window.
    if (Ps2IsKseg01Address(virtualAddress))
    {
        return Ps2DirectMappedPhysicalAddress(virtualAddress);
    }

    // In this runtime, low segments are treated as physical-style addresses already.
    if (virtualAddress < 0x80000000)
    {
        return virtualAddress;
    }

    // KSEG2/KSEG3 are TLB mapped.
    if (Ps2IsKseg23Address(virtualAddress))
    {
        for (const auto &entry : m_tlbEntries)
        {
            if (entry.valid)
            {
                // PageMask uses bits [24:13]. Build an address-level mask (plus 4KB base page bits).
                const uint32_t mask = entry.mask & 0x01FFE000u;
                const uint32_t compareMask = ~(mask | 0xFFFu);
                if ((virtualAddress & compareMask) == (entry.vpn & compareMask))
                {
                    // TLB hit
                    const uint32_t pageOffsetMask = mask | 0xFFFu;
                    const uint32_t physBase = entry.pfn << 12;
                    return physBase | (virtualAddress & pageOffsetMask);
                }
            }
        }
        throw std::runtime_error("TLB miss for address: 0x" + std::to_string(virtualAddress));
    }

    return virtualAddress;
}

bool PS2Memory::tlbRead(uint32_t index, uint32_t &vpn, uint32_t &pfn, uint32_t &mask, bool &valid) const
{
    if (index >= m_tlbEntries.size())
    {
        return false;
    }

    const TLBEntry &entry = m_tlbEntries[index];
    vpn = entry.vpn;
    pfn = entry.pfn;
    mask = entry.mask;
    valid = entry.valid;
    return true;
}

bool PS2Memory::tlbWrite(uint32_t index, uint32_t vpn, uint32_t pfn, uint32_t mask, bool valid)
{
    if (index >= m_tlbEntries.size())
    {
        return false;
    }

    TLBEntry &entry = m_tlbEntries[index];
    entry.vpn = vpn & 0xFFFFF000u;
    entry.pfn = pfn & 0x000FFFFFu;
    entry.mask = mask & 0x01FFE000u;
    entry.valid = valid;
    return true;
}

int32_t PS2Memory::tlbProbe(uint32_t vpn) const
{
    const uint32_t normalizedVpn = vpn & 0xFFFFF000u;
    for (uint32_t i = 0; i < static_cast<uint32_t>(m_tlbEntries.size()); ++i)
    {
        const TLBEntry &entry = m_tlbEntries[i];
        if (!entry.valid)
        {
            continue;
        }

        const uint32_t mask = entry.mask & 0x01FFE000u;
        const uint32_t compareMask = ~(mask | 0xFFFu);
        if ((normalizedVpn & compareMask) == (entry.vpn & compareMask))
        {
            return static_cast<int32_t>(i);
        }
    }

    return -1;
}

uint8_t PS2Memory::read8(uint32_t address)
{
    const bool scratch = isScratchpad(address);
    uint32_t physAddr = translateAddress(address);

    if (scratch)
    {
        return m_scratchpad[physAddr];
    }
    if (physAddr < PS2_RAM_SIZE)
    {
        return m_rdram[physAddr];
    }
    uint32_t vuOffset = 0;
    uint32_t vuLimit = 0;
    if (const uint8_t *vuMem = mapVuMemory(physAddr, sizeof(uint8_t), vuOffset, vuLimit))
    {
        (void)vuLimit;
        return vuMem[vuOffset];
    }
    else if (isIoRegister(physAddr))
    {
        uint32_t regAddr = physAddr & ~0x3;
        uint32_t value = readIORegister(regAddr);
        uint32_t shift = (physAddr & 3) * 8;
        return static_cast<uint8_t>((value >> shift) & 0xFF);
    }

    return 0;
}

uint16_t PS2Memory::read16(uint32_t address)
{
    if (address & 1)
    {
        throw std::runtime_error("Unaligned 16-bit read at address: 0x" + std::to_string(address));
    }

    const bool scratch = isScratchpad(address);
    uint32_t physAddr = translateAddress(address);

    if (scratch)
    {
        return loadScalar<uint16_t>(m_scratchpad, physAddr, PS2_SCRATCHPAD_SIZE, "read16 scratchpad", address);
    }
    if (physAddr < PS2_RAM_SIZE)
    {
        return loadScalar<uint16_t>(m_rdram, physAddr, PS2_RAM_SIZE, "read16 rdram", address);
    }
    uint32_t vuOffset = 0;
    uint32_t vuLimit = 0;
    if (const uint8_t *vuMem = mapVuMemory(physAddr, sizeof(uint16_t), vuOffset, vuLimit))
    {
        return loadScalar<uint16_t>(vuMem, vuOffset, vuLimit, "read16 vu", address);
    }
    else if (isIoRegister(physAddr))
    {
        uint32_t regAddr = physAddr & ~0x3;
        uint32_t value = readIORegister(regAddr);
        uint32_t shift = (physAddr & 2) * 8;
        return static_cast<uint16_t>((value >> shift) & 0xFFFF);
    }

    return 0;
}

uint32_t PS2Memory::read32(uint32_t address)
{
    if (address & 3)
    {
        throw std::runtime_error("Unaligned 32-bit read at address: 0x" + std::to_string(address));
    }

    if (isGsPrivReg(address))
    {
        uint32_t off = address & 7;
        const uint32_t regOff = (address - PS2_GS_PRIV_REG_BASE) & ~0x7u;
        syncGsEvents(*this, regOff);
        if (regOff == kGsCsrRegOffset)
        {
            uint64_t val = gs_regs.csr.load();
            return (uint32_t)(val >> (off * 8));
        }
        uint64_t *reg = gsRegPtr(gs_regs, address);
        if (!reg)
            return 0;
        uint64_t val = *reg;
        return (uint32_t)(val >> (off * 8));
    }

    const bool scratch = isScratchpad(address);
    uint32_t physAddr = translateAddress(address);

    if (scratch)
    {
        return loadScalar<uint32_t>(m_scratchpad, physAddr, PS2_SCRATCHPAD_SIZE, "read32 scratchpad", address);
    }
    if (physAddr < PS2_RAM_SIZE)
    {
        return loadScalar<uint32_t>(m_rdram, physAddr, PS2_RAM_SIZE, "read32 rdram", address);
    }
    uint32_t vuOffset = 0;
    uint32_t vuLimit = 0;
    if (const uint8_t *vuMem = mapVuMemory(physAddr, sizeof(uint32_t), vuOffset, vuLimit))
    {
        return loadScalar<uint32_t>(vuMem, vuOffset, vuLimit, "read32 vu", address);
    }
    else if (isIoRegister(physAddr))
    {
        return readIORegister(physAddr);
    }

    return 0;
}

uint64_t PS2Memory::read64(uint32_t address)
{
    if (address & 7)
    {
        throw std::runtime_error("Unaligned 64-bit read at address: 0x" + std::to_string(address));
    }

    if (isGsPrivReg(address))
    {
        const uint32_t regOff = (address - PS2_GS_PRIV_REG_BASE) & ~0x7u;
        syncGsEvents(*this, regOff);
        if (regOff == kGsCsrRegOffset)
        {
            return gs_regs.csr.load();
        }
        uint64_t *reg = gsRegPtr(gs_regs, address);
        return reg ? *reg : 0;
    }

    const bool scratch = isScratchpad(address);
    uint32_t physAddr = translateAddress(address);

    if (scratch)
    {
        return loadScalar<uint64_t>(m_scratchpad, physAddr, PS2_SCRATCHPAD_SIZE, "read64 scratchpad", address);
    }
    if (physAddr < PS2_RAM_SIZE)
    {
        return loadScalar<uint64_t>(m_rdram, physAddr, PS2_RAM_SIZE, "read64 rdram", address);
    }
    uint32_t vuOffset = 0;
    uint32_t vuLimit = 0;
    if (const uint8_t *vuMem = mapVuMemory(physAddr, sizeof(uint64_t), vuOffset, vuLimit))
    {
        return loadScalar<uint64_t>(vuMem, vuOffset, vuLimit, "read64 vu", address);
    }

    // 64-bit IO read: compose from the two adjacent 32-bit IO register slots
    // to avoid any side-effects from read32 handlers.
    if (isIoRegister(address))
    {
        uint32_t lo = m_ioRegisters.count(address) ? m_ioRegisters[address] : 0u;
        uint32_t hi = m_ioRegisters.count(address + 4) ? m_ioRegisters[address + 4] : 0u;
        return static_cast<uint64_t>(lo) | (static_cast<uint64_t>(hi) << 32);
    }
    return (uint64_t)read32(address) | ((uint64_t)read32(address + 4) << 32);
}

__m128i PS2Memory::read128(uint32_t address)
{
    if (address & 15)
    {
        throw std::runtime_error("Unaligned 128-bit read at address: 0x" + std::to_string(address));
    }

    const bool scratch = isScratchpad(address);
    uint32_t physAddr = translateAddress(address);

    if (scratch)
    {
        inRange(physAddr, sizeof(__m128i), PS2_SCRATCHPAD_SIZE, "read128 scratchpad", address);
        return _mm_loadu_si128(reinterpret_cast<__m128i *>(&m_scratchpad[physAddr]));
    }
    if (physAddr < PS2_RAM_SIZE)
    {
        inRange(physAddr, sizeof(__m128i), PS2_RAM_SIZE, "read128 rdram", address);
        return _mm_loadu_si128(reinterpret_cast<__m128i *>(&m_rdram[physAddr]));
    }
    uint32_t vuOffset = 0;
    uint32_t vuLimit = 0;
    if (const uint8_t *vuMem = mapVuMemory(physAddr, sizeof(__m128i), vuOffset, vuLimit))
    {
        inRange(vuOffset, sizeof(__m128i), vuLimit, "read128 vu", address);
        return _mm_loadu_si128(reinterpret_cast<const __m128i *>(vuMem + vuOffset));
    }

    // 128-bit reads are primarily for quad-word loads in the EE, which are only valid for RAM areas
    // Return zeroes for unsupported areas
    return _mm_setzero_si128();
}

void PS2Memory::write8(uint32_t address, uint8_t value)
{
    const bool scratch = isScratchpad(address);
    uint32_t physAddr = translateAddress(address);

    if (scratch)
    {
        m_scratchpad[physAddr] = value;
    }
    else if (physAddr < PS2_RAM_SIZE)
    {
        m_rdram[physAddr] = value;
    }
    else
    {
        uint32_t vuOffset = 0;
        uint32_t vuLimit = 0;
        if (uint8_t *vuMem = mapVuMemory(physAddr, sizeof(uint8_t), vuOffset, vuLimit))
        {
            (void)vuLimit;
            vuMem[vuOffset] = value;
            if (vuMem == m_vu0Code)
                markVU0CodeModified();
            else if (vuMem == m_vu1Code)
                markVU1CodeModified();
            return;
        }
    }
    if (isIoRegister(physAddr))
    {
        // IO registers - handle byte writes by modifying the appropriate byte in the word
        uint32_t regAddr = physAddr & ~0x3;
        uint32_t shift = (physAddr & 3) * 8;
        uint32_t mask = ~(0xFF << shift);
        uint32_t newValue = (m_ioRegisters[regAddr] & mask) | ((uint32_t)value << shift);
        writeIORegister(regAddr, newValue);
    }
}

void PS2Memory::write16(uint32_t address, uint16_t value)
{
    if (address & 1)
    {
        throw std::runtime_error("Unaligned 16-bit write at address: 0x" + std::to_string(address));
    }

    const bool scratch = isScratchpad(address);
    uint32_t physAddr = translateAddress(address);

    if (scratch)
    {
        storeScalar<uint16_t>(m_scratchpad, physAddr, PS2_SCRATCHPAD_SIZE, value, "write16 scratchpad", address);
    }
    else if (physAddr < PS2_RAM_SIZE)
    {
        storeScalar<uint16_t>(m_rdram, physAddr, PS2_RAM_SIZE, value, "write16 rdram", address);
    }
    else
    {
        uint32_t vuOffset = 0;
        uint32_t vuLimit = 0;
        if (uint8_t *vuMem = mapVuMemory(physAddr, sizeof(uint16_t), vuOffset, vuLimit))
        {
            storeScalar<uint16_t>(vuMem, vuOffset, vuLimit, value, "write16 vu", address);
            if (vuMem == m_vu0Code)
                markVU0CodeModified();
            else if (vuMem == m_vu1Code)
                markVU1CodeModified();
            return;
        }
    }
    if (isIoRegister(physAddr))
    {
        uint32_t regAddr = physAddr & ~0x3;
        uint32_t shift = (physAddr & 2) * 8;
        uint32_t mask = ~(0xFFFF << shift);
        uint32_t newValue = (m_ioRegisters[regAddr] & mask) | ((uint32_t)value << shift);
        writeIORegister(regAddr, newValue);
    }
}

void PS2Memory::write32(uint32_t address, uint32_t value)
{
    if (address & 3)
    {
        throw std::runtime_error("Unaligned 32-bit write at address: 0x" + std::to_string(address));
    }

    if (isGsPrivReg(address))
    {
        uint32_t off = address & 7;
        const uint32_t regOff = (address - PS2_GS_PRIV_REG_BASE) & ~0x7u;
        if (regOff == kGsCsrRegOffset)
        {
            // CSR: bits 0..1 of the low dword are write-one-to-clear status bits.
            // Done as a single atomic RMW -- see writeCsrHalf's comment.
            syncGsEvents(*this, regOff);
            writeCsrHalf(gs_regs.csr, off, value);
        }
        else if (uint64_t *reg = gsRegPtr(gs_regs, address))
        {
            uint64_t mask = 0xFFFFFFFFULL << (off * 8);
            uint64_t newVal = (*reg & ~mask) | ((uint64_t)value << (off * 8));
            *reg = newVal;
        }
        return;
    }

    const bool scratch = isScratchpad(address);
    uint32_t physAddr = translateAddress(address);

    if (scratch)
    {
        storeScalar<uint32_t>(m_scratchpad, physAddr, PS2_SCRATCHPAD_SIZE, value, "write32 scratchpad", address);
    }
    else if (physAddr < PS2_RAM_SIZE)
    {
        // Check if this might be code modification
        markModified(address, 4);

        storeScalar<uint32_t>(m_rdram, physAddr, PS2_RAM_SIZE, value, "write32 rdram", address);
    }
    else
    {
        uint32_t vuOffset = 0;
        uint32_t vuLimit = 0;
        if (uint8_t *vuMem = mapVuMemory(physAddr, sizeof(uint32_t), vuOffset, vuLimit))
        {
            storeScalar<uint32_t>(vuMem, vuOffset, vuLimit, value, "write32 vu", address);
            if (vuMem == m_vu0Code)
                markVU0CodeModified();
            else if (vuMem == m_vu1Code)
                markVU1CodeModified();
            return;
        }
    }
    if (isIoRegister(physAddr))
    {
        writeIORegister(physAddr, value);
    }
}

void PS2Memory::write64(uint32_t address, uint64_t value)
{
    if (address & 7)
    {
        throw std::runtime_error("Unaligned 64-bit write at address: 0x" + std::to_string(address));
    }

    if (isGsPrivReg(address))
    {
        const uint32_t regOff = (address - PS2_GS_PRIV_REG_BASE) & ~0x7u;
        if (regOff == kGsCsrRegOffset)
        {
            // CSR: bits 0..1 are write-one-to-clear status bits. Done as a single
            // atomic RMW -- see writeCsrFull's comment.
            syncGsEvents(*this, regOff);
            writeCsrFull(gs_regs.csr, value);
        }
        else if (uint64_t *reg = gsRegPtr(gs_regs, address))
        {
            *reg = value;
        }
        return;
    }

    const bool scratch = isScratchpad(address);
    uint32_t physAddr = translateAddress(address);

    if (scratch)
    {
        storeScalar<uint64_t>(m_scratchpad, physAddr, PS2_SCRATCHPAD_SIZE, value, "write64 scratchpad", address);
    }
    else if (physAddr < PS2_RAM_SIZE)
    {
        markModified(address, 8);
        storeScalar<uint64_t>(m_rdram, physAddr, PS2_RAM_SIZE, value, "write64 rdram", address);
    }
    else
    {
        uint32_t vuOffset = 0;
        uint32_t vuLimit = 0;
        if (uint8_t *vuMem = mapVuMemory(physAddr, sizeof(uint64_t), vuOffset, vuLimit))
        {
            storeScalar<uint64_t>(vuMem, vuOffset, vuLimit, value, "write64 vu", address);
            if (vuMem == m_vu0Code)
                markVU0CodeModified();
            else if (vuMem == m_vu1Code)
                markVU1CodeModified();
            return;
        }
    }
    if (isIoRegister(physAddr))
    {
        write32(address, (uint32_t)value);
        write32(address + 4, (uint32_t)(value >> 32));
    }
}

void PS2Memory::write128(uint32_t address, __m128i value)
{
    if (address & 15)
    {
        throw std::runtime_error("Unaligned 128-bit write at address: 0x" + std::to_string(address));
    }

    const bool scratch = isScratchpad(address);
    uint32_t physAddr = translateAddress(address);

    if (scratch)
    {
        inRange(physAddr, sizeof(__m128i), PS2_SCRATCHPAD_SIZE, "write128 scratchpad", address);
        _mm_storeu_si128(reinterpret_cast<__m128i *>(&m_scratchpad[physAddr]), value);
    }
    else if (physAddr < PS2_RAM_SIZE)
    {
        markModified(address, 16);
        inRange(physAddr, sizeof(__m128i), PS2_RAM_SIZE, "write128 rdram", address);
        _mm_storeu_si128(reinterpret_cast<__m128i *>(&m_rdram[physAddr]), value);
    }
    else
    {
        uint32_t vuOffset = 0;
        uint32_t vuLimit = 0;
        if (uint8_t *vuMem = mapVuMemory(physAddr, sizeof(__m128i), vuOffset, vuLimit))
        {
            inRange(vuOffset, sizeof(__m128i), vuLimit, "write128 vu", address);
            _mm_storeu_si128(reinterpret_cast<__m128i *>(vuMem + vuOffset), value);
            if (vuMem == m_vu0Code)
                markVU0CodeModified();
            else if (vuMem == m_vu1Code)
                markVU1CodeModified();
            return;
        }
    }
    if (isIoRegister(physAddr))
    {
        // Non-RAM 128-bit stores are modeled as two 64-bit stores.
        uint64_t lo = _mm_extract_epi64(value, 0);
        uint64_t hi = _mm_extract_epi64(value, 1);

        write64(address, lo);
        write64(address + 8, hi);
    }
}

template <typename Registers, typename Append>
void PS2Memory::walkChain(uint32_t channelBase, Registers &regs, Append &&append)
{
    uint32_t &chcr = regs.chcr;
    uint32_t &tagAddr = regs.tadr;
    uint32_t &asr0 = regs.asr0;
    uint32_t &asr1 = regs.asr1;
    uint32_t asp = (chcr >> 4) & 0x3u;
    const bool tieEnabled = (chcr & (1u << 7)) != 0u;
    const bool transferVifTagData = (chcr & (1u << 6)) != 0u &&
        (channelBase == 0x10009000u || channelBase == 0x10008000u);
    // Brent's cycle check includes the return stack, so finite CALL
    // chains can reuse a subchain without an arbitrary tag limit.
    std::array<uint32_t, 4> cycleCheckpoint{tagAddr, asr0, asr1, asp};
    uint64_t cyclePower = 1u;
    uint64_t cycleDistance = 0u;
    auto appendData = [&](uint32_t srcAddr, uint32_t qwCount)
    {
        const uint64_t bytes64 = static_cast<uint64_t>(qwCount) * 16ull;
        uint32_t bytes = (bytes64 > 0xFFFFFFFFull) ? 0xFFFFFFFFu : static_cast<uint32_t>(bytes64);
        const bool scratch = isScratchpad(srcAddr);
        uint32_t src = 0;
        src = translateAddress(srcAddr);
        const uint8_t *base2;
        uint32_t maxSz2;
        if (scratch)
        {
            base2 = m_scratchpad;
            maxSz2 = PS2_SCRATCHPAD_SIZE;
        }
        else
        {
            base2 = m_rdram;
            maxSz2 = PS2_RAM_SIZE;
        }

        while (bytes > 0)
        {
            if (src >= maxSz2)
                src = 0;
            uint32_t chunk = bytes;
            if (src + chunk > maxSz2)
                chunk = maxSz2 - src;
            if (chunk == 0)
                break;
            append(base2 + src, chunk);
            bytes -= chunk;
            src += chunk;
        }
    };

    auto appendVifTagData = [&](uint32_t localTagAddr)
    {
        uint32_t tagPhys = 0u;
        const bool tagScratch = isScratchpad(localTagAddr);
        tagPhys = translateAddress(localTagAddr);

        const uint8_t *localBase = tagScratch ? m_scratchpad : m_rdram;
        const uint32_t localMax = tagScratch ? PS2_SCRATCHPAD_SIZE : PS2_RAM_SIZE;
        if (tagPhys + 16u > localMax)
            return;

        // With TTE, every tag supplies two VIFcodes before its payload.
        append(localBase + tagPhys + 8u, 8u);
    };

    uint32_t lastTagUpper = (chcr >> 16) & 0xFFFFu;

    while (true)
    {
        const uint32_t currentTagAddr = tagAddr;
        const bool tagInSPR = isScratchpad(tagAddr);
        uint32_t physTag = 0;
        try
        {
            physTag = translateAddress(tagAddr);
        }
        catch (...)
        {
            break;
        }
        const uint8_t *tagBase;
        uint32_t tagMax;
        if (tagInSPR)
        {
            tagBase = m_scratchpad;
            tagMax = PS2_SCRATCHPAD_SIZE;
        }
        else
        {
            tagBase = m_rdram;
            tagMax = PS2_RAM_SIZE;
        }
        if (physTag + 16 > tagMax)
            break;

        const uint8_t *tp = tagBase + physTag;
        uint64_t tag = loadScalar<uint64_t>(tp, 0, 16, "dma chain tag", tagAddr);
        uint16_t tagQwc = static_cast<uint16_t>(tag & 0xFFFF);
        uint32_t id = static_cast<uint32_t>((tag >> 28) & 0x7);
        const bool irq = ((tag >> 31) & 0x1ull) != 0ull;
        uint32_t addr = static_cast<uint32_t>((tag >> 32) & 0x7FFFFFFF);
        lastTagUpper = static_cast<uint32_t>((tag >> 16) & 0xFFFFu);

        // The game writes its packets one after another, and by now they have
        // left the caches: ask for what follows this one while copying it. A
        // tag alone took a fifth of the time spent here to arrive.
        if (id == 1u || id == 5u || id == 6u)
        {
            const uint32_t after = physTag + 16u + static_cast<uint32_t>(tagQwc) * 16u;
            if (after + 256u <= tagMax)
                for (uint32_t line = 0u; line < 256u; line += 64u)
                    _mm_prefetch(reinterpret_cast<const char *>(tagBase + after + line), _MM_HINT_T0);
        }

        uint32_t dataAddr = 0;
        bool hasPayload = (tagQwc > 0);
        bool endChain = false;

        switch (id)
        {
        case 0:
            dataAddr = addr;
            tagAddr = tagAddr + 16;
            endChain = true;
            break;
        case 1:
            dataAddr = tagAddr + 16;
            tagAddr = dataAddr + static_cast<uint32_t>(tagQwc) * 16u;
            break;
        case 2:
            dataAddr = tagAddr + 16;
            tagAddr = addr;
            break;
        case 3:
        case 4:
            dataAddr = addr;
            tagAddr = tagAddr + 16;
            break;
        case 5:
            dataAddr = tagAddr + 16;
            {
                const uint32_t retAddr = dataAddr + static_cast<uint32_t>(tagQwc) * 16u;
                if (asp == 0u)
                {
                    asr0 = retAddr;
                    asp = 1u;
                }
                else if (asp == 1u)
                {
                    asr1 = retAddr;
                    asp = 2u;
                }
            }
            tagAddr = addr;
            break;
        case 6:
            dataAddr = tagAddr + 16;
            if (asp == 2u)
            {
                tagAddr = asr1;
                asp = 1u;
            }
            else if (asp == 1u)
            {
                tagAddr = asr0;
                asp = 0u;
            }
            else
            {
                endChain = true;
            }
            break;
        case 7:
            dataAddr = tagAddr + 16;
            endChain = true;
            break;
        default:
            hasPayload = false;
            endChain = true;
            break;
        }

        if (transferVifTagData)
            appendVifTagData(currentTagAddr);

        if (hasPayload)
        {
            appendData(dataAddr, tagQwc);
        }
        if (irq && tieEnabled)
            endChain = true;
        if (endChain)
            break;
        const std::array<uint32_t, 4> nextState{tagAddr, asr0, asr1, asp};
        if (nextState == cycleCheckpoint)
        {
            RUNTIME_ERROR("[DMA] cyclic source chain at 0x" << std::hex
                          << tagAddr << " on channel 0x" << channelBase << std::dec << '\n');
            break;
        }
        if (++cycleDistance == cyclePower)
        {
            cycleCheckpoint = nextState;
            cyclePower *= 2u;
            cycleDistance = 0u;
        }
    }

    chcr = (chcr & ~(0x3u << 4)) | ((asp & 0x3u) << 4);
    chcr = (chcr & 0x0000FFFFu) | (lastTagUpper << 16);
}

bool PS2Memory::writeIORegister(uint32_t address, uint32_t value)
{
    if (m_geometry && m_geometry->list().underWay && !PS2GeometryThread::isCurrent())
    {
        if ((address & 0xFFFFFF00u) == 0x10009000u)
            finishList(); // the channel is taken
        else if (address == 0x10003C10u || address == 0x10003C40u)
            m_geometry->waitGathered(); // their part in the search for interrupts
    }
    size_t timerIndex = 0u;
    uint32_t timerOffset = 0u;
    if (decodeEeTimerRegister(address, timerIndex, timerOffset))
    {
        flushEeTimers();
        EeTimer &timer = m_eeTimers[timerIndex];
        switch (timerOffset)
        {
        case kEeTimerCountOffset:
            timer.count = value & 0xFFFFu;
            timer.clockRemainder = 0u;
            break;
        case kEeTimerModeOffset:
        {
            const uint32_t previousMode = timer.mode;
            const uint32_t status = (previousMode & kEeTimerModeStatusMask) &~(value & kEeTimerModeStatusMask);
            timer.mode = (value & kEeTimerModeConfigMask) | status;
            if (((previousMode ^ timer.mode) & (kEeTimerModeClksMask | kEeTimerModeCue)) != 0u)
            {
                timer.clockRemainder = 0u;
            }
            refreshEeTimersCued();
            break;
        }
        case kEeTimerCompareOffset:
            timer.compare = value & 0xFFFFu;
            break;
        case kEeTimerHoldOffset:
            timer.hold = value & 0xFFFFu;
            break;
        default:
            return false;
        }
        return true;
    }

    if (isGsPrivReg(address))
    {
        // NB: unreachable from write8/16/32/64 today since those all funnel IO
        // register writes through addresses in PS2_IO_BASE's range, which is
        // disjoint from PS2_GS_PRIV_REG_BASE; kept correct for direct callers.
        m_ioRegisters[address] = value;
        const uint32_t off = address & 7u;
        const uint32_t regOff = (address - PS2_GS_PRIV_REG_BASE) & ~0x7u;
        if (regOff == kGsCsrRegOffset)
        {
            syncGsEvents(*this, regOff);
            writeCsrHalf(gs_regs.csr, off, value);
        }
        else if (uint64_t *reg = gsRegPtr(gs_regs, address))
        {
            const uint64_t mask = 0xFFFFFFFFull << (off * 8u);
            *reg = (*reg & ~mask) | (static_cast<uint64_t>(value) << (off * 8u));
        }
        m_gsWriteCount.fetch_add(1, std::memory_order_relaxed);
        return true;
    }

    if (address >= 0x10002000 && address <= 0x10002030)
    {
        if (address == 0x10002010)
        {
            m_ioRegisters[address] = value & ~(1u << 31);
            if (value & (1u << 30))
            {
                m_ioRegisters[0x10002000] = 0;
                m_ioRegisters[0x10002020] = 0;
                m_ioRegisters[0x10002030] = 0;
            }
        }
        else
        {
            m_ioRegisters[address] = value;
        }
        return true;
    }

    if (address == 0x1000E010u)
    {
        const uint32_t current = m_ioRegisters.count(address) ? m_ioRegisters[address] : 0u;
        uint32_t status = current & 0x3FFu;
        uint32_t mask = (current >> 16) & 0x3FFu;

        // D_STAT low bits are W1C status, high bits [16..25] toggle masks on write-one.
        status &= ~(value & 0x3FFu);
        mask ^= ((value >> 16) & 0x3FFu);

        uint32_t next = (current & ~((0x3FFu) | (0x3FFu << 16) | (1u << 31)));
        next |= status | (mask << 16);
        if ((status & mask) != 0u)
            next |= (1u << 31);
        m_ioRegisters[address] = next;
        return true;
    }

    m_ioRegisters[address] = value;

    if (address >= 0x10003C00u && address < 0x10003E00u)
    {
        m_vifWriteCount.fetch_add(1, std::memory_order_relaxed);
        // After the lists already sent, and without waiting for them: DQ8's
        // interrupt handler clears STAT after every one.
        const auto apply = [this, address, value]
        {
            switch (address)
            {
            case 0x10003C10u:     // VIF1_FBRST
                if (value & 0x1u) // RST
                {
                    std::memset(&vif1_regs, 0, sizeof(vif1_regs));
                    m_vif1PendingPath2ImageQwc = 0u;
                    m_vif1PendingPath2DirectHl = false;
                }
                if (value & 0x8u) // STC
                {
                    vif1_regs.stat &= ~((1u << 8) | (1u << 9) | (1u << 10) | (1u << 11) | (1u << 12) | (1u << 13));
                }
                break;
            case 0x10003C30u:
                vif1_regs.mark = value & 0xFFFFu;
                vif1_regs.stat &= ~(1u << 6); // clear MRK flag on CPU write
                break;
            case 0x10003C40u:
                vif1_regs.cycle = value & 0xFFFFu;
                break;
            case 0x10003C50u:
                vif1_regs.mode = value & 0x3u;
                break;
            case 0x10003C60u:
                vif1_regs.num = value & 0xFFu;
                break;
            case 0x10003C70u:
                vif1_regs.mask = value;
                break;
            case 0x10003C80u:
                vif1_regs.code = value;
                break;
            case 0x10003C90u:
                vif1_regs.itops = value & 0x3FFu;
                break;
            case 0x10003CA0u:
                vif1_regs.base = value & 0x3FFu;
                break;
            case 0x10003CB0u:
                vif1_regs.ofst = value & 0x3FFu;
                break;
            case 0x10003CC0u:
                vif1_regs.tops = value & 0x3FFu;
                break;
            case 0x10003CD0u:
                vif1_regs.itop = value & 0x3FFu;
                break;
            case 0x10003CE0u:
                vif1_regs.top = value & 0x3FFu;
                break;
            default:
                break;
            }
        };
        if (m_geometry && !PS2GeometryThread::isCurrent())
        {
            if (address == 0x10003C10u && (value & 0x1u))
                m_geometry->interruptScan().setCycle(0u);
            else if (address == 0x10003C40u)
                m_geometry->interruptScan().setCycle(value & 0xFFFFu);
            m_geometry->post(apply);
        }
        else
        {
            apply();
        }

        return true;
    }

    if (address >= 0x10003800u && address < 0x10003A00u)
    {
        m_vifWriteCount.fetch_add(1, std::memory_order_relaxed);
        return true;
    }

    if (address >= 0x10008000 && address < 0x1000F000)
    {
        if ((address & 0xFF) == 0x00 && (value & 0x100))
        {
            const auto dctrlIt = m_ioRegisters.find(0x1000E000u);
            const bool dmacEnabled = (dctrlIt == m_ioRegisters.end()) || ((dctrlIt->second & 0x1u) != 0u);
            if (!dmacEnabled)
            {
                return true;
            }

            const uint32_t channelBase = address & 0xFFFFFF00;
            const uint32_t madr = m_ioRegisters[channelBase + 0x10];
            const uint32_t qwc = m_ioRegisters[channelBase + 0x20];
            m_dmaStartCount.fetch_add(1, std::memory_order_relaxed);

            if ((channelBase == 0x1000A000u || channelBase == 0x10009000u || channelBase == 0x10008000u) &&
                (m_gsVRAM || channelBase == 0x10008000u))
            {
                auto enqueueTransfer = [&](uint32_t srcAddr, uint32_t qwCount)
                {
                    if (qwCount == 0)
                        return;
                    const bool scratch = isScratchpad(srcAddr);
                    PendingTransfer pt;
                    pt.fromScratchpad = scratch;
                    pt.srcAddr = srcAddr;
                    pt.qwc = qwCount;
                    if (channelBase == 0x1000A000u)
                        m_pendingGifTransfers.push_back(pt);
                    else if (channelBase == 0x10009000u)
                        m_pendingVif1Transfers.push_back(pt);
                    else if (channelBase == 0x10008000u)
                        m_pendingVif0Transfers.push_back(pt);
                };

                uint32_t chcr = value;
                uint32_t mode = (chcr >> 2) & 0x3;

                if (mode == 0 && qwc > 0)
                {
                    enqueueTransfer(madr, qwc);
                }
                else if (mode == 1)
                {
                    PS2GeometryThread::List::Registers regs{chcr, m_ioRegisters[channelBase + 0x30],
                                                            m_ioRegisters[channelBase + 0x40], m_ioRegisters[channelBase + 0x50]};
                    // A GIF chain is parsed where it lies: the arbiter is
                    // drained before this write returns to the game, so the
                    // memory cannot change underneath it. DQ8 sends ~1 MB a
                    // frame this way (its full-screen image), which was
                    // copied into chainBuf first.
                    const bool gifSegments = channelBase == 0x1000A000u && m_gifArbiter && !m_geometry;
                    std::vector<GifSegment> chainSegments;
                    if (gifSegments)
                        chainSegments = m_gifArbiter->acquireSegmentList();
                    ChainCopy chain(m_geometry.get(), channelBase == 0x10009000u, regs.tadr);
                    const auto appendSegment = [&](const uint8_t *data, uint32_t size)
                    {
                        if (!gifSegments)
                            chain.append(data, size);
                        else if (!chainSegments.empty() && chainSegments.back().data + chainSegments.back().size == data)
                            chainSegments.back().size += size;
                        else
                            chainSegments.push_back(GifSegment{data, size});
                    };

                    walkChain(channelBase, regs, appendSegment);
                    chcr = regs.chcr;
                    m_ioRegisters[channelBase + 0x30] = regs.tadr;
                    m_ioRegisters[channelBase + 0x40] = regs.asr0;
                    m_ioRegisters[channelBase + 0x50] = regs.asr1;
                    m_ioRegisters[channelBase + 0x00] = chcr;

                    if (!chainSegments.empty())
                    {
                        PendingTransfer pt;
                        pt.chainSegments = std::move(chainSegments);
                        m_pendingGifTransfers.push_back(std::move(pt));
                    }
                    chain.finish();
                    if (!chain.data.empty())
                    {
                        PendingTransfer pt;
                        pt.fromScratchpad = false;
                        pt.srcAddr = 0;
                        pt.qwc = 0;
                        pt.chainData = std::move(chain.data);
                        pt.kept = std::move(chain.kept);
                        pt.lease = std::move(chain.lease);
                        if (channelBase == 0x1000A000)
                        {
                            m_pendingGifTransfers.push_back(std::move(pt));
                        }
                        else if (channelBase == 0x10009000u)
                        {
                            if (m_geometry && m_pendingVif1Transfers.empty())
                                g_chainScan = {pt.chainData.data(), chain.scan, chain.place.found,
                                               chain.place.kept == pt.kept.size()};
                            m_pendingVif1Transfers.push_back(std::move(pt));
                        }
                        else if (channelBase == 0x10008000u)
                        {
                            m_pendingVif0Transfers.push_back(std::move(pt));
                        }
                    }
                    // else if (channelBase == 0x10009000u)
                    // {

                    // }
                }
                else if (qwc > 0)
                {
                    enqueueTransfer(madr, qwc);
                }

                const bool autoProcessTransfers =
                    (channelBase == 0x1000A000u) ? (m_gifPacketCallback || m_gifArbiter != nullptr) : true;
                if (autoProcessTransfers)
                {
                    processPendingTransfers();
                }
            }
        }
        return true;
    }

    if (address >= 0x10000000 && address < 0x10010000)
    {
        if (address >= 0x10000200 && address < 0x10000300)
        {
            return true;
        }
        if (address >= 0x10000000 && address < 0x10000100)
        {
            return true;
        }
    }

    return false;
}

void PS2Memory::startGeometryThread(std::function<bool()> vu1StopBits)
{
    if (m_geometry || !m_gifArbiter)
        return;
    m_vu1StopBits = std::move(vu1StopBits);
    m_geometry = std::make_unique<PS2GeometryThread>(
        [this](std::vector<PS2GeometryThread::Transfer> &transfers) { runGeometry(transfers); });
    const char *keep = std::getenv("PS2X_KEEP_SOURCES");
    if (!keep || std::strcmp(keep, "0") != 0)
        m_geometry->sources() = std::make_unique<PS2GuestSources>(m_rdram, PS2_RAM_SIZE);
}

void PS2Memory::stopGeometryThread()
{
    m_geometry.reset();
}

// A transfer's data on its own, out of the game's reach.
bool PS2Memory::gatherTransfer(PendingTransfer &pending, std::vector<uint8_t> &data)
{
    if (!pending.chainData.empty())
    {
        data = std::move(pending.chainData);
        return true;
    }
    if (pending.qwc == 0u)
        return false;
    uint32_t source = 0u;
    try
    {
        source = translateAddress(pending.srcAddr);
    }
    catch (const std::exception &)
    {
        return false;
    }
    const uint8_t *base = pending.fromScratchpad ? m_scratchpad : m_rdram;
    const uint32_t limit = pending.fromScratchpad ? PS2_SCRATCHPAD_SIZE : PS2_RAM_SIZE;
    data = acquireBufferFor(m_geometry.get(), static_cast<size_t>(pending.qwc) * 16u);
    for (uint64_t left = static_cast<uint64_t>(pending.qwc) * 16u; left != 0u;)
    {
        if (source >= limit)
            source = 0u;
        const uint32_t chunk = static_cast<uint32_t>(std::min<uint64_t>(left, limit - source));
        data.insert(data.end(), base + source, base + source + chunk);
        left -= chunk;
        source += chunk;
    }
    return true;
}

void PS2Memory::queueGeometry()
{
    std::vector<PS2GeometryThread::Transfer> transfers;
    for (auto *pending : {&m_pendingGifTransfers, &m_pendingVif1Transfers})
    {
        for (PendingTransfer &p : *pending)
        {
            PS2GeometryThread::Transfer transfer;
            transfer.vif1 = pending == &m_pendingVif1Transfers;
            if (!gatherTransfer(p, transfer.data))
                continue;
            if (transfer.vif1)
            {
                transfer.kept = std::move(p.kept);
                transfer.lease = std::move(p.lease);
                auto &scan = m_geometry->interruptScan();
                const auto before = scan;
                bool fits = true, interrupt = false;
                if (g_chainScan.data == transfer.data.data())
                {
                    scan = g_chainScan.after;
                    fits = g_chainScan.keptFits;
                    interrupt = g_chainScan.found;
                }
                else
                {
                    interrupt = scan.find(transfer.data.data(), static_cast<uint32_t>(transfer.data.size()),
                                          &transfer.kept, &fits);
                }
                g_chainScan.data = nullptr;
                if (!fits)
                {
                    putBack(transfer);
                    scan = before;
                    interrupt = scan.find(transfer.data.data(), static_cast<uint32_t>(transfer.data.size()));
                }
                if (interrupt)
                    m_pendingVifInterrupts.fetch_or(0x2u, std::memory_order_relaxed);
                m_geometry->list().bytes = wholeSize(transfer);
            }
            else
            {
                m_seenGifCopy = true;
                m_gifCopyCount.fetch_add(1, std::memory_order_relaxed);
            }
            transfers.push_back(std::move(transfer));
        }
    }
    if (transfers.empty())
        return;
    if (m_vu1StopBits && m_vu1StopBits())
    {
        syncGeometry();
        runGeometry(transfers);
        return;
    }
    m_geometry->submit(std::move(transfers));
}

uint64_t PS2Memory::startList(uint32_t tadr, uint32_t chcr)
{
    // Only long lists are worth it, and what the last one was like says it.
    constexpr size_t kLong = 256u * 1024u;
    static const bool off = [] {
        const char *value = std::getenv("PS2X_LIST_THREAD");
        return value && std::strcmp(value, "0") == 0;
    }();
    if (off || !m_geometry || PS2GeometryThread::isCurrent())
        return 0u;
    finishList();
    PS2GeometryThread::List &list = m_geometry->list();
    const auto enabled = m_ioRegisters.find(0x1000E000u);
    if (list.bytes < kLong || (enabled != m_ioRegisters.end() && (enabled->second & 1u) == 0u) ||
        !m_pendingVif1Transfers.empty() || !m_pendingGifTransfers.empty() || (m_vu1StopBits && m_vu1StopBits()))
        return 0u;

    constexpr uint32_t kChannel = 0x10009000u;
    m_dmaStartCount.fetch_add(1, std::memory_order_relaxed);
    m_ioRegisters[kChannel + 0x10] = 0u;
    m_ioRegisters[kChannel + 0x20] = 0u;
    m_ioRegisters[kChannel + 0x30] = tadr;
    m_ioRegisters[kChannel + 0x00] = chcr | 0x100u;
    const PS2GeometryThread::List::Registers from{chcr, tadr, m_ioRegisters[kChannel + 0x40], m_ioRegisters[kChannel + 0x50]};
    // Two quadwords a cycle of the bus, half of that for what VU1 does.
    // Decided by the list before, so that it is the same in every run.
    const uint64_t cycles = list.bytes / 4u;
    list.underWay = true;
    m_geometry->submitLater(list.bytes, [this, from](std::vector<PS2GeometryThread::Transfer> &transfers)
    {
        PS2GeometryThread::List &made = m_geometry->list();
        auto &search = m_geometry->interruptScan();
        ChainCopy chain(m_geometry.get(), true, from.tadr);
        made.end = from;
        walkChain(kChannel, made.end, [&chain](const uint8_t *data, uint32_t size) { chain.append(data, size); });
        chain.finish();
        PS2GeometryThread::Transfer transfer;
        transfer.vif1 = true;
        transfer.data = std::move(chain.data);
        transfer.kept = std::move(chain.kept);
        transfer.lease = std::move(chain.lease);
        made.bytes = wholeSize(transfer);
        made.interrupt = chain.place.found;
        if (chain.place.kept == transfer.kept.size())
        {
            search = chain.scan;
        }
        else
        {
            putBack(transfer);
            made.interrupt = search.find(transfer.data.data(), static_cast<uint32_t>(transfer.data.size()));
        }
        if (!transfer.data.empty())
            transfers.push_back(std::move(transfer));
    });
    return cycles;
}

void PS2Memory::finishList()
{
    if (!m_geometry || PS2GeometryThread::isCurrent() || !m_geometry->list().underWay)
        return;
    m_geometry->waitGathered();
    PS2GeometryThread::List &list = m_geometry->list();
    list.underWay = false;
    constexpr uint32_t kChannel = 0x10009000u;
    m_ioRegisters[kChannel + 0x00] = list.end.chcr;
    m_ioRegisters[kChannel + 0x30] = list.end.tadr;
    m_ioRegisters[kChannel + 0x40] = list.end.asr0;
    m_ioRegisters[kChannel + 0x50] = list.end.asr1;
    if (list.interrupt)
        m_pendingVifInterrupts.fetch_or(0x2u, std::memory_order_relaxed);
    endTransfer(kChannel, 1u);
}

// What the game sees of the end of a transfer.
void PS2Memory::endTransfer(uint32_t channelBase, uint32_t cause)
{
    constexpr uint32_t D_STAT = 0x1000E010u;
    uint32_t dstat = m_ioRegisters.count(D_STAT) ? m_ioRegisters[D_STAT] : 0u;
    dstat |= (1u << cause);
    const uint32_t status = dstat & 0x3FFu;
    const uint32_t mask = (dstat >> 16) & 0x3FFu;
    if ((status & mask) != 0u)
        dstat |= (1u << 31);
    else
        dstat &= ~(1u << 31);
    m_ioRegisters[D_STAT] = dstat;
    queueCompletedDmacCause(cause);
    m_ioRegisters[channelBase + 0x00] &= ~0x100u;
    m_ioRegisters[channelBase + 0x20] = 0;
}

// In the order processPendingTransfers goes through them: PATH3 is queued
// first and leaves with the first PATH2 or PATH1 packet that drains the queue.
void PS2Memory::runGeometry(std::vector<PS2GeometryThread::Transfer> &transfers)
{
    for (auto &transfer : transfers)
    {
        if (transfer.vif1)
        {
            if (m_geometry)
                m_geometry->current = &transfer;
            processVIF1Data(transfer.data.data(), static_cast<uint32_t>(transfer.data.size()));
            if (m_geometry)
                m_geometry->current = nullptr;
        }
        else
            submitGifChain(std::move(transfer.data));
    }
    m_gifArbiter->drain();
}

void PS2Memory::processPendingTransfers()
{
    const bool hadGif = !m_pendingGifTransfers.empty();
    const bool hadVif1 = !m_pendingVif1Transfers.empty();
    if (m_geometry && (hadGif || hadVif1))
    {
        queueGeometry();
        m_pendingGifTransfers.clear();
        m_pendingVif1Transfers.clear();
    }
    for (size_t idx = 0; idx < m_pendingGifTransfers.size(); ++idx)
    {
        auto &p = m_pendingGifTransfers[idx];
        if (!p.chainSegments.empty())
        {
            m_seenGifCopy = true;
            m_gifCopyCount.fetch_add(1, std::memory_order_relaxed);
            submitGifChainSegments(std::move(p.chainSegments));
        }
        else if (!p.chainData.empty())
        {
            m_seenGifCopy = true;
            m_gifCopyCount.fetch_add(1, std::memory_order_relaxed);
            submitGifChain(std::move(p.chainData));
        }
        else if (p.qwc > 0)
        {
            const uint64_t bytes64 = static_cast<uint64_t>(p.qwc) * 16ull;
            uint32_t sizeBytes = (bytes64 > 0xFFFFFFFFull) ? 0xFFFFFFFFu : static_cast<uint32_t>(bytes64);
            uint32_t srcPhys = 0;
            try
            {
                srcPhys = translateAddress(p.srcAddr);
            }
            catch (const std::exception &)
            {
                continue;
            }
            if (p.fromScratchpad)
            {
                uint32_t bytesLeft = sizeBytes;
                while (bytesLeft >= 16)
                {
                    if (srcPhys >= PS2_SCRATCHPAD_SIZE)
                        srcPhys = 0;
                    uint32_t chunk = bytesLeft;
                    if (srcPhys + chunk > PS2_SCRATCHPAD_SIZE)
                        chunk = PS2_SCRATCHPAD_SIZE - srcPhys;
                    if (chunk == 0)
                        break;
                    m_seenGifCopy = true;
                    m_gifCopyCount.fetch_add(1, std::memory_order_relaxed);
                    submitGifPacket(GifPathId::Path3, m_scratchpad + srcPhys, chunk, false);
                    bytesLeft -= chunk;
                    srcPhys += chunk;
                }
            }
            else
            {
                uint32_t bytesLeft = sizeBytes;
                while (bytesLeft >= 16)
                {
                    if (srcPhys >= PS2_RAM_SIZE)
                        srcPhys = 0;
                    uint32_t chunk = bytesLeft;
                    if (srcPhys + chunk > PS2_RAM_SIZE)
                        chunk = PS2_RAM_SIZE - srcPhys;
                    if (chunk == 0)
                        break;
                    m_seenGifCopy = true;
                    m_gifCopyCount.fetch_add(1, std::memory_order_relaxed);
                    submitGifPacket(GifPathId::Path3, m_rdram + srcPhys, chunk, false);
                    bytesLeft -= chunk;
                    srcPhys += chunk;
                }
            }
        }
    }
    m_pendingGifTransfers.clear();

    const bool hadVif0 = !m_pendingVif0Transfers.empty();
    for (auto &p : m_pendingVif0Transfers)
    {
        if (!p.chainData.empty())
        {
            processVIF0Data(p.chainData.data(), static_cast<uint32_t>(p.chainData.size()));
        }
        else if (p.qwc > 0)
        {
            uint32_t srcPhys = 0;
            const uint64_t bytes64 = static_cast<uint64_t>(p.qwc) * 16ull;
            uint32_t sizeBytes = (bytes64 > 0xFFFFFFFFull) ? 0xFFFFFFFFu : static_cast<uint32_t>(bytes64);
            try
            {
                srcPhys = translateAddress(p.srcAddr);
            }
            catch (const std::exception &)
            {
                continue;
            }
            if (p.fromScratchpad)
            {
                uint32_t bytesLeft = sizeBytes;
                while (bytesLeft > 0)
                {
                    if (srcPhys >= PS2_SCRATCHPAD_SIZE)
                        srcPhys = 0;
                    uint32_t chunk = bytesLeft;
                    if (srcPhys + chunk > PS2_SCRATCHPAD_SIZE)
                        chunk = PS2_SCRATCHPAD_SIZE - srcPhys;
                    if (chunk == 0)
                        break;
                    processVIF0Data(m_scratchpad + srcPhys, chunk);
                    bytesLeft -= chunk;
                    srcPhys += chunk;
                }
            }
            else
            {
                uint32_t bytesLeft = sizeBytes;
                while (bytesLeft > 0)
                {
                    if (srcPhys >= PS2_RAM_SIZE)
                        srcPhys = 0;
                    uint32_t chunk = bytesLeft;
                    if (srcPhys + chunk > PS2_RAM_SIZE)
                        chunk = PS2_RAM_SIZE - srcPhys;
                    if (chunk == 0)
                        break;
                    processVIF0Data(srcPhys, chunk);
                    bytesLeft -= chunk;
                    srcPhys += chunk;
                }
            }
        }
    }
    m_pendingVif0Transfers.clear();

    for (auto &p : m_pendingVif1Transfers)
    {
        if (!p.chainData.empty())
        {
            processVIF1Data(p.chainData.data(), static_cast<uint32_t>(p.chainData.size()));
        }
        else if (p.qwc > 0)
        {
            uint32_t srcPhys = 0;
            const uint64_t bytes64 = static_cast<uint64_t>(p.qwc) * 16ull;
            uint32_t sizeBytes = (bytes64 > 0xFFFFFFFFull) ? 0xFFFFFFFFu : static_cast<uint32_t>(bytes64);
            try
            {
                srcPhys = translateAddress(p.srcAddr);
            }
            catch (const std::exception &)
            {
                continue;
            }
            if (p.fromScratchpad)
            {
                uint32_t bytesLeft = sizeBytes;
                while (bytesLeft > 0)
                {
                    if (srcPhys >= PS2_SCRATCHPAD_SIZE)
                        srcPhys = 0;
                    uint32_t chunk = bytesLeft;
                    if (srcPhys + chunk > PS2_SCRATCHPAD_SIZE)
                        chunk = PS2_SCRATCHPAD_SIZE - srcPhys;
                    if (chunk == 0)
                        break;
                    processVIF1Data(m_scratchpad + srcPhys, chunk);
                    bytesLeft -= chunk;
                    srcPhys += chunk;
                }
            }
            else
            {
                uint32_t bytesLeft = sizeBytes;
                while (bytesLeft > 0)
                {
                    if (srcPhys >= PS2_RAM_SIZE)
                        srcPhys = 0;
                    uint32_t chunk = bytesLeft;
                    if (srcPhys + chunk > PS2_RAM_SIZE)
                        chunk = PS2_RAM_SIZE - srcPhys;
                    if (chunk == 0)
                        break;
                    processVIF1Data(srcPhys, chunk);
                    bytesLeft -= chunk;
                    srcPhys += chunk;
                }
            }
        }
    }
    m_pendingVif1Transfers.clear();

    if (m_gifArbiter && !m_geometry)
        m_gifArbiter->drain();

    if (hadGif)
        endTransfer(0x1000A000u, 2u);
    if (hadVif0)
        endTransfer(0x10008000u, 0u);
    if (hadVif1)
        endTransfer(0x10009000u, 1u);
}

void PS2Memory::queueCompletedDmacCause(uint32_t cause)
{
    std::lock_guard<std::mutex> lock(m_completedDmacMutex);
    m_completedDmacCauses.push_back(cause);
}

std::vector<uint32_t> PS2Memory::consumeCompletedDmacCauses()
{
    std::lock_guard<std::mutex> lock(m_completedDmacMutex);
    std::vector<uint32_t> causes;
    causes.swap(m_completedDmacCauses);
    return causes;
}

void PS2Memory::flushMaskedPath3Packets(bool drainImmediately)
{
    if (m_path3Masked || m_path3MaskedFifo.empty())
        return;

    auto emit = [&](const uint8_t *packetData, uint32_t packetSize)
    {
        if (m_gifArbiter)
            m_gifArbiter->submit(GifPathId::Path3, packetData, packetSize, false);
        else if (m_gifPacketCallback)
            m_gifPacketCallback(packetData, packetSize);
    };

    for (const auto &packet : m_path3MaskedFifo)
    {
        if (packet.size() >= 16u)
            emit(packet.data(), static_cast<uint32_t>(packet.size()));
    }
    m_path3MaskedFifo.clear();

    if (m_gifArbiter && drainImmediately)
        m_gifArbiter->drain();
}

void PS2Memory::submitGifPacket(GifPathId pathId, const uint8_t *data, uint32_t sizeBytes, bool drainImmediately, bool path2DirectHl)
{
    if (!data || sizeBytes < 16)
        return;

    if (pathId == GifPathId::Path3)
    {
        if (m_path3Masked)
        {
            m_path3MaskedFifo.emplace_back(data, data + sizeBytes);
            return;
        }
        flushMaskedPath3Packets(false);
    }

    if (m_gifArbiter && drainImmediately)
        m_gifArbiter->submitAndDrain(pathId, data, sizeBytes, path2DirectHl);
    else if (m_gifArbiter)
        m_gifArbiter->submit(pathId, data, sizeBytes, path2DirectHl);
    else if (m_gifPacketCallback)
        m_gifPacketCallback(data, sizeBytes);
}

void PS2Memory::submitGifChainSegments(std::vector<GifSegment> &&segments)
{
    if (m_path3Masked)
    {
        // Held back until PATH3 is unmasked, by which time the guest may
        // have reused the memory: keep a copy.
        std::vector<uint8_t> data;
        for (const GifSegment &segment : segments)
            data.insert(data.end(), segment.data, segment.data + segment.size);
        submitGifPacket(GifPathId::Path3, data.data(), static_cast<uint32_t>(data.size()), false);
        return;
    }
    flushMaskedPath3Packets(false);
    m_gifArbiter->submitSegments(GifPathId::Path3, std::move(segments));
}

void PS2Memory::submitGifChain(std::vector<uint8_t> &&data)
{
    if (!m_gifArbiter || m_path3Masked)
    {
        submitGifPacket(GifPathId::Path3, data.data(), static_cast<uint32_t>(data.size()), false);
        return;
    }
    if (data.size() < 16)
        return;
    flushMaskedPath3Packets(false);
    m_gifArbiter->submit(GifPathId::Path3, std::move(data));
}

void PS2Memory::processGIFPacket(uint32_t srcPhysAddr, uint32_t qwCount)
{
    if (!m_rdram || qwCount == 0)
        return;
    const uint64_t bytes64 = static_cast<uint64_t>(qwCount) * 16ull;
    uint32_t sizeBytes = (bytes64 > 0xFFFFFFFFull) ? 0xFFFFFFFFu : static_cast<uint32_t>(bytes64);
    uint32_t bytesLeft = sizeBytes;
    while (bytesLeft >= 16)
    {
        if (srcPhysAddr >= PS2_RAM_SIZE)
            srcPhysAddr = 0;
        uint32_t chunk = bytesLeft;
        if (srcPhysAddr + chunk > PS2_RAM_SIZE)
            chunk = PS2_RAM_SIZE - srcPhysAddr;
        if (chunk == 0)
            break;

        m_seenGifCopy = true;
        m_gifCopyCount.fetch_add(1, std::memory_order_relaxed);
        submitGifPacket(GifPathId::Path3, m_rdram + srcPhysAddr, chunk);

        bytesLeft -= chunk;
        srcPhysAddr += chunk;
    }
}

void PS2Memory::processGIFPacket(const uint8_t *data, uint32_t sizeBytes)
{
    if (m_gifArbiter)
        submitGifPacket(GifPathId::Path3, data, sizeBytes);
    else if (m_gifPacketCallback && data && sizeBytes >= 16)
        m_gifPacketCallback(data, sizeBytes);
}

bool PS2Memory::tryProcessNativeGifImageUploadChain(GS &gs, uint32_t tadr, uint32_t chcr)
{
    static constexpr uint32_t GIF_CHANNEL = 0x1000A000u;
    static constexpr uint32_t D_STAT = 0x1000E010u;
    static constexpr uint32_t D_CTRL = 0x1000E000u;

    if (!m_rdram || !m_gsVRAM || m_geometry || m_path3Masked)
        return false;
    if (m_gifArbiter && !m_gifArbiter->empty())
        return false;
    if ((chcr & 0x100u) == 0u || ((chcr >> 2u) & 0x3u) != 1u)
        return false;
    if ((chcr & (1u << 7u)) != 0u || ((chcr >> 4u) & 0x3u) != 0u)
        return false;

    const auto dctrlIt = m_ioRegisters.find(D_CTRL);
    if (dctrlIt != m_ioRegisters.end() && ((dctrlIt->second & 0x1u) == 0u))
        return false;

    auto resolveContiguous = [&](uint32_t guestAddr, uint32_t bytes, const uint8_t *&out) -> bool
    {
        try
        {
            const bool scratch = isScratchpad(guestAddr);
            const uint32_t phys = translateAddress(guestAddr);
            const uint8_t *base = scratch ? m_scratchpad : m_rdram;
            const uint32_t limit = scratch ? PS2_SCRATCHPAD_SIZE : PS2_RAM_SIZE;
            if (!base || phys > limit || bytes > limit - phys)
                return false;
            out = base + phys;
            return true;
        }
        catch (const std::exception &)
        {
            return false;
        }
    };

    auto loadDmaTagAt = [&](uint32_t guestAddr, DmaTagView &out) -> bool
    {
        const uint8_t *ptr = nullptr;
        if (!resolveContiguous(guestAddr, 16u, ptr))
            return false;
        out = decodeDmaTag(loadScalar<uint64_t>(ptr, 0u, 16u, "native gif dma tag", guestAddr));
        return true;
    };

    auto decodeSetupPayload = [&](const uint8_t *payload, uint64_t (&regs)[4]) -> bool
    {
        const uint64_t tagLo = loadScalar<uint64_t>(payload, 0u, 80u, "native gif setup tag", 0u);
        const uint64_t tagHi = loadScalar<uint64_t>(payload, 8u, 80u, "native gif setup regs", 0u);
        if (gifTagNloop(tagLo) != 4u ||
            gifTagFlg(tagLo) != GIF_FMT_PACKED ||
            gifTagNreg(tagLo) != 1u ||
            (tagHi & 0xFull) != 0x0Eull)
        {
            return false;
        }

        static constexpr uint8_t kExpectedRegs[4] = {
            GS_REG_BITBLTBUF,
            GS_REG_TRXPOS,
            GS_REG_TRXREG,
            GS_REG_TRXDIR,
        };

        uint32_t offset = 16u;
        for (uint32_t i = 0; i < 4u; ++i)
        {
            regs[i] = loadScalar<uint64_t>(payload, offset, 80u, "native gif setup value", 0u);
            const uint64_t reg = loadScalar<uint64_t>(payload, offset + 8u, 80u, "native gif setup register", 0u);
            if ((reg & 0xFFu) != kExpectedRegs[i])
                return false;
            offset += 16u;
        }

        const uint32_t trxdirMode = static_cast<uint32_t>(regs[3] & 0x3ull);
        const uint32_t rrw = static_cast<uint32_t>(regs[2] & 0xFFFull);
        const uint32_t rrh = static_cast<uint32_t>((regs[2] >> 32u) & 0xFFFull);
        return trxdirMode == 0u && rrw != 0u && rrh != 0u;
    };

    DmaTagView setupTag{};
    if (!loadDmaTagAt(tadr, setupTag) ||
        setupTag.id != 1u ||
        setupTag.qwc != 5u ||
        setupTag.irq)
    {
        return false;
    }

    const uint8_t *setupPayload = nullptr;
    const uint32_t setupPayloadAddr = tadr + 16u;
    if (!resolveContiguous(setupPayloadAddr, 5u * 16u, setupPayload))
        return false;

    uint64_t setupRegs[4] = {};
    if (!decodeSetupPayload(setupPayload, setupRegs))
        return false;

    uint32_t imageTagDmaAddr = setupPayloadAddr + 5u * 16u;
    DmaTagView imageTagDma{};
    if (!loadDmaTagAt(imageTagDmaAddr, imageTagDma) ||
        imageTagDma.id != 1u ||
        imageTagDma.qwc != 1u ||
        imageTagDma.irq)
    {
        return false;
    }

    const uint8_t *imageGifTag = nullptr;
    if (!resolveContiguous(imageTagDmaAddr + 16u, 16u, imageGifTag))
        return false;

    const uint64_t imageTagLo = loadScalar<uint64_t>(imageGifTag, 0u, 16u, "native gif image tag", imageTagDmaAddr + 16u);
    if (gifTagFlg(imageTagLo) != GIF_FMT_IMAGE)
        return false;

    const uint32_t imageQwc = gifTagNloop(imageTagLo);
    if (imageQwc == 0u)
        return false;

    const uint64_t imageBytes64 = static_cast<uint64_t>(imageQwc) * 16ull;
    if (imageBytes64 > 0xFFFFFFFFull)
        return false;
    const uint32_t imageBytes = static_cast<uint32_t>(imageBytes64);

    const uint32_t payloadTagAddr = imageTagDmaAddr + 32u;
    DmaTagView payloadTag{};
    if (!loadDmaTagAt(payloadTagAddr, payloadTag) ||
        payloadTag.qwc != imageQwc ||
        payloadTag.irq)
    {
        return false;
    }

    uint32_t imageDataAddr = 0u;
    uint32_t finalTadr = payloadTagAddr;
    uint32_t lastTagUpper = payloadTag.upper;
    if (payloadTag.id == 3u || payloadTag.id == 4u)
    {
        imageDataAddr = payloadTag.addr;
        const uint32_t terminalTagAddr = payloadTagAddr + 16u;
        DmaTagView terminalTag{};
        if (!loadDmaTagAt(terminalTagAddr, terminalTag) ||
            terminalTag.qwc != 0u ||
            terminalTag.irq ||
            (terminalTag.id != 0u && terminalTag.id != 7u))
        {
            return false;
        }
        finalTadr = (terminalTag.id == 0u) ? (terminalTagAddr + 16u) : terminalTagAddr;
        lastTagUpper = terminalTag.upper;
    }
    else if (payloadTag.id == 7u)
    {
        imageDataAddr = payloadTagAddr + 16u;
        finalTadr = payloadTagAddr;
    }
    else
    {
        return false;
    }

    const uint8_t *imageData = nullptr;
    if (!resolveContiguous(imageDataAddr, imageBytes, imageData))
        return false;

    m_dmaStartCount.fetch_add(1, std::memory_order_relaxed);
    m_seenGifCopy = true;
    m_gifCopyCount.fetch_add(1, std::memory_order_relaxed);
    gs.uploadImageNative(setupRegs[0], setupRegs[1], setupRegs[2], setupRegs[3], imageData, imageBytes);

    m_ioRegisters[GIF_CHANNEL + 0x30u] = finalTadr;
    m_ioRegisters[GIF_CHANNEL + 0x40u] = 0u;
    m_ioRegisters[GIF_CHANNEL + 0x50u] = 0u;
    m_ioRegisters[GIF_CHANNEL + 0x00u] = ((chcr & 0x0000FFFFu) | (lastTagUpper << 16u)) & ~0x100u;
    m_ioRegisters[GIF_CHANNEL + 0x20u] = 0u;

    uint32_t dstat = m_ioRegisters.count(D_STAT) ? m_ioRegisters[D_STAT] : 0u;
    dstat |= (1u << 2u);
    const uint32_t status = dstat & 0x3FFu;
    const uint32_t mask = (dstat >> 16u) & 0x3FFu;
    if ((status & mask) != 0u)
        dstat |= (1u << 31u);
    else
        dstat &= ~(1u << 31u);
    m_ioRegisters[D_STAT] = dstat;
    queueCompletedDmacCause(2u);
    return true;
}

bool PS2Memory::tryProcessNativeGifPackedChain(GS &gs, uint32_t tadr, uint32_t chcr)
{
    static constexpr uint32_t GIF_CHANNEL = 0x1000A000u;
    static constexpr uint32_t D_STAT = 0x1000E010u;
    static constexpr uint32_t D_CTRL = 0x1000E000u;

    if (!m_rdram || !m_gsVRAM || m_geometry || m_path3Masked)
        return false;
    if (m_gifArbiter && !m_gifArbiter->empty())
        return false;
    if ((chcr & 0x100u) == 0u || ((chcr >> 2u) & 0x3u) != 1u)
        return false;
    if ((chcr & (1u << 7u)) != 0u || ((chcr >> 4u) & 0x3u) != 0u)
        return false;

    const auto dctrlIt = m_ioRegisters.find(D_CTRL);
    if (dctrlIt != m_ioRegisters.end() && ((dctrlIt->second & 0x1u) == 0u))
        return false;

    auto resolveContiguous = [&](uint32_t guestAddr, uint32_t bytes, const uint8_t *&out) -> bool
    {
        try
        {
            const bool scratch = isScratchpad(guestAddr);
            const uint32_t phys = translateAddress(guestAddr);
            const uint8_t *base = scratch ? m_scratchpad : m_rdram;
            const uint32_t limit = scratch ? PS2_SCRATCHPAD_SIZE : PS2_RAM_SIZE;
            if (!base || phys > limit || bytes > limit - phys)
                return false;
            out = base + phys;
            return true;
        }
        catch (const std::exception &)
        {
            return false;
        }
    };

    const uint8_t *tagPtr = nullptr;
    if (!resolveContiguous(tadr, 16u, tagPtr))
        return false;

    const DmaTagView tag = decodeDmaTag(loadScalar<uint64_t>(tagPtr, 0u, 16u, "native packed gif dma tag", tadr));
    if (tag.id != 7u || tag.qwc == 0u || tag.irq)
        return false;

    const uint64_t payloadBytes64 = static_cast<uint64_t>(tag.qwc) * 16ull;
    if (payloadBytes64 > 0xFFFFFFFFull)
        return false;
    const uint32_t payloadBytes = static_cast<uint32_t>(payloadBytes64);

    const uint8_t *payload = nullptr;
    if (!resolveContiguous(tadr + 16u, payloadBytes, payload))
        return false;
    if (!gs.processNativePackedGIFPacket(payload, payloadBytes))
        return false;

    m_dmaStartCount.fetch_add(1, std::memory_order_relaxed);
    m_seenGifCopy = true;
    m_gifCopyCount.fetch_add(1, std::memory_order_relaxed);

    m_ioRegisters[GIF_CHANNEL + 0x30u] = tadr;
    m_ioRegisters[GIF_CHANNEL + 0x40u] = 0u;
    m_ioRegisters[GIF_CHANNEL + 0x50u] = 0u;
    m_ioRegisters[GIF_CHANNEL + 0x00u] = ((chcr & 0x0000FFFFu) | (tag.upper << 16u)) & ~0x100u;
    m_ioRegisters[GIF_CHANNEL + 0x20u] = 0u;

    uint32_t dstat = m_ioRegisters.count(D_STAT) ? m_ioRegisters[D_STAT] : 0u;
    dstat |= (1u << 2u);
    const uint32_t status = dstat & 0x3FFu;
    const uint32_t mask = (dstat >> 16u) & 0x3FFu;
    if ((status & mask) != 0u)
        dstat |= (1u << 31u);
    else
        dstat &= ~(1u << 31u);
    m_ioRegisters[D_STAT] = dstat;
    queueCompletedDmacCause(2u);
    return true;
}

int PS2Memory::pollDmaRegisters()
{
    return 0;
}

uint32_t PS2Memory::readIORegister(uint32_t address)
{
    size_t timerIndex = 0u;
    uint32_t timerOffset = 0u;
    if (decodeEeTimerRegister(address, timerIndex, timerOffset))
    {
        flushEeTimers();
        const EeTimer &timer = m_eeTimers[timerIndex];
        switch (timerOffset)
        {
        case kEeTimerCountOffset:
            return timer.count & 0xFFFFu;
        case kEeTimerModeOffset:
            return timer.mode & (kEeTimerModeConfigMask | kEeTimerModeStatusMask);
        case kEeTimerCompareOffset:
            return timer.compare & 0xFFFFu;
        case kEeTimerHoldOffset:
            return timer.hold & 0xFFFFu;
        default:
            return 0u;
        }
    }

    if (isGsPrivReg(address))
    {
        // NB: unreachable from read8/16/32/64 today, same reasoning as the write
        // path above; kept correct for direct callers.
        const uint32_t off = address & 7u;
        const uint32_t regOff = (address - PS2_GS_PRIV_REG_BASE) & ~0x7u;
        syncGsEvents(*this, regOff);
        if (regOff == kGsCsrRegOffset)
        {
            return static_cast<uint32_t>((gs_regs.csr.load() >> (off * 8u)) & 0xFFFFFFFFull);
        }
        if (uint64_t *reg = gsRegPtr(gs_regs, address))
        {
            return static_cast<uint32_t>((*reg >> (off * 8u)) & 0xFFFFFFFFull);
        }
        return 0u;
    }

    if (address >= 0x10002000 && address <= 0x10002030)
    {
        uint32_t val = 0;
        switch (address)
        {
        case 0x10002000:
            val = m_ioRegisters[address];
            break;
        case 0x10002010:
            val = m_ioRegisters[address] & ~(1u << 31);
            break;
        case 0x10002020:
        case 0x10002030:
            val = m_ioRegisters[address];
            break;
        default:
            val = 0;
            break;
        }
        return val;
    }
    if (address >= 0x10000000 && address < 0x10010000)
    {
        if (address >= 0x10008000 && address < 0x1000F000)
        {
            if ((address & 0xFF) == 0x00)
            {
                uint32_t channelStatus = m_ioRegisters[address] & ~0x100u;
                m_ioRegisters[address] = channelStatus;
                return channelStatus;
            }
        }

        if (address >= 0x10000200 && address < 0x10000300)
        {
            return 0;
        }

        if (address >= 0x1000F200 && address <= 0x1000F260)
        {
            if (address == 0x1000F230)
            {
                return 0x60000;
            }
            if (address == 0x1000F240)
            {
                return 0xF0000002;
            }
            return 0;
        }
    }

    auto it = m_ioRegisters.find(address);
    if (it != m_ioRegisters.end())
    {
        return it->second;
    }

    return 0;
}

void PS2Memory::registerCodeRegion(uint32_t start, uint32_t end)
{
    if (end <= start)
    {
        std::cerr << "Ignoring invalid code region: start=0x" << std::hex << start
                  << " end=0x" << end << std::dec << std::endl;
        return;
    }

    if ((end - start) > PS2_RAM_SIZE)
    {
        std::cerr << "Ignoring oversized code region: start=0x" << std::hex << start
                  << " end=0x" << end << std::dec << std::endl;
        return;
    }

    for (const auto &existing : m_codeRegions)
    {
        if (existing.start == start && existing.end == end)
        {
            return;
        }
    }

    CodeRegion region;
    region.start = start;
    region.end = end;

    size_t sizeInWords = (end - start + 3u) / 4u;
    region.modified.resize(sizeInWords, false);

    m_codeRegions.push_back(region);
    RUNTIME_LOG("Registered code region: " << std::hex << start << " - " << end << std::dec);
}

bool PS2Memory::isAddressInRegion(uint32_t address, const CodeRegion &region)
{
    return (address >= region.start && address < region.end);
}

bool PS2Memory::isCodeAddress(uint32_t address) const
{
    for (const auto &region : m_codeRegions)
    {
        if (address >= region.start && address < region.end)
        {
            return true;
        }
    }
    return false;
}

void PS2Memory::markModified(uint32_t address, uint32_t size)
{
    if (size == 0)
    {
        return;
    }

    const uint64_t writeEnd = static_cast<uint64_t>(address) + static_cast<uint64_t>(size);
    for (auto &region : m_codeRegions)
    {
        const uint64_t regionStart = region.start;
        const uint64_t regionEnd = region.end;
        if (writeEnd <= regionStart || static_cast<uint64_t>(address) >= regionEnd)
        {
            continue;
        }

        uint32_t overlapStart = static_cast<uint32_t>(std::max<uint64_t>(address, regionStart));
        uint32_t overlapEnd = static_cast<uint32_t>(std::min<uint64_t>(writeEnd, regionEnd));

        for (uint32_t addr = overlapStart; addr < overlapEnd; addr += 4)
        {
            size_t bitIndex = (addr - region.start) / 4;
            if (bitIndex < region.modified.size())
            {
                region.modified[bitIndex] = true;
                RUNTIME_LOG("Marked code at " << std::hex << addr << std::dec << " as modified");
            }
        }
    }
}

bool PS2Memory::isCodeModified(uint32_t address, uint32_t size)
{
    if (size == 0)
    {
        return false;
    }

    const uint64_t writeEnd = static_cast<uint64_t>(address) + static_cast<uint64_t>(size);
    for (const auto &region : m_codeRegions)
    {
        const uint64_t regionStart = region.start;
        const uint64_t regionEnd = region.end;
        if (writeEnd <= regionStart || static_cast<uint64_t>(address) >= regionEnd)
        {
            continue;
        }

        uint32_t overlapStart = static_cast<uint32_t>(std::max<uint64_t>(address, regionStart));
        uint32_t overlapEnd = static_cast<uint32_t>(std::min<uint64_t>(writeEnd, regionEnd));

        for (uint32_t addr = overlapStart; addr < overlapEnd; addr += 4)
        {
            size_t bitIndex = (addr - region.start) / 4;
            if (bitIndex < region.modified.size() && region.modified[bitIndex])
            {
                return true; // Found modified code
            }
        }
    }

    return false; // No modifications found
}

void PS2Memory::clearModifiedFlag(uint32_t address, uint32_t size)
{
    if (size == 0)
    {
        return;
    }

    const uint64_t writeEnd = static_cast<uint64_t>(address) + static_cast<uint64_t>(size);
    for (auto &region : m_codeRegions)
    {
        const uint64_t regionStart = region.start;
        const uint64_t regionEnd = region.end;
        if (writeEnd <= regionStart || static_cast<uint64_t>(address) >= regionEnd)
        {
            continue;
        }

        uint32_t overlapStart = static_cast<uint32_t>(std::max<uint64_t>(address, regionStart));
        uint32_t overlapEnd = static_cast<uint32_t>(std::min<uint64_t>(writeEnd, regionEnd));

        for (uint32_t addr = overlapStart; addr < overlapEnd; addr += 4)
        {
            size_t bitIndex = (addr - region.start) / 4;
            if (bitIndex < region.modified.size())
            {
                region.modified[bitIndex] = false;
            }
        }
    }
}
