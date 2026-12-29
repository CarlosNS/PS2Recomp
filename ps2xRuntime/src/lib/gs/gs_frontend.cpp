#include "runtime/gs/gs_frontend.h"
#include "runtime/gs/gs_cpu_backend.h"
#include "runtime/gs/gs_frame_stats.h"
#include "runtime/gs/gs_submission_hold.h"
#include "runtime/gs/gs_vertex_space.h"
#include "runtime/gs/frame_skip.h"
#include "runtime/host_options.h"
#include "ps2_log.h"
#include "runtime/ps2_memory.h"
#include "runtime/ps2_pad_host.h"

#include <deque>
#include <atomic>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include "runtime/video_mode.h"

#include <chrono>
#include <cstring>
#include <fstream>
#include <initializer_list>
#include <iostream>
#include <iterator>
#include <limits>
#include <sstream>
#include <string>
#include <type_traits>

#if defined(__ARM_NEON) && defined(__aarch64__)
#include <arm_neon.h>
#endif

namespace
{
    std::atomic<uint64_t> g_displayFrames{0u};
    // GS producer thread only.
    uint64_t g_lastDisplayDrawTick = std::numeric_limits<uint64_t>::max();
    // Where the vblanks pass through that thread too, in order with the draws:
    // the guest's own count runs ahead of the draws it sent, and a frame that
    // spans two of its ticks would count twice.
    bool g_vblanksInOrder = false, g_drawnSinceVBlank = false;

    // Counts the first draw into a displayed buffer in each vsync interval.
    void noteDisplayedBufferDraw(const GSRegisters &regs, uint32_t fbp)
    {
        const uint64_t pmode = regs.pmode;
        const bool shown = (((pmode & 1u) != 0u) && fbp == static_cast<uint32_t>(regs.dispfb1 & 0x1FFu)) ||
                           (((pmode & 2u) != 0u) && fbp == static_cast<uint32_t>(regs.dispfb2 & 0x1FFu));
        if (!shown)
            return;
        const uint64_t tick = regs.vsyncTick.load(std::memory_order_relaxed);
        if (g_vblanksInOrder ? g_drawnSinceVBlank : tick == g_lastDisplayDrawTick)
            return;
        g_drawnSinceVBlank = true;
        g_lastDisplayDrawTick = tick;
        g_displayFrames.fetch_add(1u, std::memory_order_relaxed);
    }

    // DQ8_GS_DRAW_FROM_VSYNC=N drops every draw before guest vsync N: a
    // benchmark that only measures a later scene boots through the menus
    // several times faster, since rasterising is nearly all of the cost.
    // Transfers still run, so textures uploaded early are there when drawing
    // starts.
    const uint64_t g_drawFromVsync = [] {
        const char *value = std::getenv("DQ8_GS_DRAW_FROM_VSYNC");
        return value ? std::strtoull(value, nullptr, 10) : 0ull;
    }();
    bool drawsSuppressed(const GSRegisters &regs)
    {
        return g_drawFromVsync != 0u && regs.vsyncTick.load(std::memory_order_relaxed) < g_drawFromVsync;
    }

    // Those that say something of the next vertices only.
    bool isVertexRegister(uint8_t regAddr)
    {
        switch (regAddr)
        {
        case GS_REG_RGBAQ:
        case GS_REG_ST:
        case GS_REG_UV:
        case GS_REG_XYZF2:
        case GS_REG_XYZ2:
        case GS_REG_FOG:
        case GS_REG_XYZF3:
        case GS_REG_XYZ3:
            return true;
        default:
            return false;
        }
    }

    // Of each triangle or line; 0 for the others.
    // Registers that only hold state of the draws, which writeRegisterUnlocked()
    // compares with what is there: DQ8 writes most of them again with each strip.
    constexpr std::array<bool, 256> kStateRegisters = [] {
        std::array<bool, 256> state{};
        for (const uint8_t regAddr : std::initializer_list<uint8_t>{
            GS_REG_TEX0_1, GS_REG_TEX0_2, GS_REG_CLAMP_1, GS_REG_CLAMP_2, GS_REG_TEX1_1, GS_REG_TEX1_2,
            GS_REG_TEX2_1, GS_REG_TEX2_2, GS_REG_XYOFFSET_1, GS_REG_XYOFFSET_2, GS_REG_PRMODECONT,
            GS_REG_PRMODE, GS_REG_TEXCLUT, GS_REG_SCANMSK, GS_REG_MIPTBP1_1, GS_REG_MIPTBP1_2, GS_REG_MIPTBP2_1,
            GS_REG_MIPTBP2_2, GS_REG_TEXA, GS_REG_FOGCOL, GS_REG_SCISSOR_1, GS_REG_SCISSOR_2, GS_REG_ALPHA_1,
            GS_REG_ALPHA_2, GS_REG_DIMX, GS_REG_DTHE, GS_REG_COLCLAMP, GS_REG_TEST_1, GS_REG_TEST_2,
            GS_REG_PABE, GS_REG_FBA_1, GS_REG_FBA_2, GS_REG_FRAME_1, GS_REG_FRAME_2, GS_REG_ZBUF_1,
            GS_REG_ZBUF_2})
            state[regAddr] = true;
        return state;
    }();

    bool isStateRegister(uint8_t regAddr)
    {
        return kStateRegisters[regAddr];
    }

    // PS2X_GS_SAME_STATE=0: any write to those counts as a change, to compare.
    const bool g_compareState = [] {
        const char *value = std::getenv("PS2X_GS_SAME_STATE");
        return !value || std::strcmp(value, "0") != 0;
    }();

    // The value each register was last written with, for the ones above and
    // PRIM: the usual write brings the one that is there. Not in GS, whose layout
    // the recompiled game knows; whoever holds its lock may use it.
    struct LastWrites
    {
        const GS *of = nullptr;
        uint64_t values[0x60];
        bool known[0x60] = {};

        void forget() { of = nullptr; }
        // Whether it is there. Those that are not kept here never are.
        bool has(const GS *gs, uint8_t regAddr, uint64_t value) const
        {
            return regAddr < std::size(known) && of == gs && known[regAddr] && values[regAddr] == value;
        }
        // Whether it was there; it is now.
        bool again(const GS *gs, uint8_t regAddr, uint64_t value)
        {
            if (of != gs)
            {
                of = gs;
                std::fill(std::begin(known), std::end(known), false);
            }
            if (known[regAddr] && values[regAddr] == value)
                return true;
            values[regAddr] = value;
            known[regAddr] = true;
            // Two that write to one place.
            constexpr uint8_t kTex0And2 = GS_REG_TEX0_1 ^ GS_REG_TEX2_1;
            static_assert((GS_REG_TEX0_2 ^ GS_REG_TEX2_2) == kTex0And2);
            if (regAddr == GS_REG_TEX0_1 || regAddr == GS_REG_TEX0_2 || regAddr == GS_REG_TEX2_1 || regAddr == GS_REG_TEX2_2)
                known[regAddr ^ kTex0And2] = false;
            return false;
        }
    } g_lastWrites;

    uint32_t cornersOf(GSPrimType type)
    {
        switch (type)
        {
        case GS_PRIM_LINE:
        case GS_PRIM_LINESTRIP:
            return 2u;
        case GS_PRIM_TRIANGLE:
        case GS_PRIM_TRISTRIP:
        case GS_PRIM_TRIFAN:
            return 3u;
        default:
            return 0u;
        }
    }

    GSPrimReg decodePrimRegister(uint64_t value)
    {
        GSPrimReg prim{};
        prim.type = static_cast<GSPrimType>(value & 0x7u);
        prim.iip = ((value >> 3) & 1u) != 0u;
        prim.tme = ((value >> 4) & 1u) != 0u;
        prim.fge = ((value >> 5) & 1u) != 0u;
        prim.abe = ((value >> 6) & 1u) != 0u;
        prim.aa1 = ((value >> 7) & 1u) != 0u;
        prim.fst = ((value >> 8) & 1u) != 0u;
        prim.ctxt = ((value >> 9) & 1u) != 0u;
        prim.fix = ((value >> 10) & 1u) != 0u;
        return prim;
    }

    static inline uint64_t loadLE64(const uint8_t *p)
    {
        uint64_t v;
        std::memcpy(&v, p, 8);
        return v;
    }

    struct PackedGifPacketTag
    {
        uint64_t lo = 0u;
        uint64_t hi = 0u;
        uint32_t payloadOffset = 0u;
        uint32_t nloop = 0u;
        uint32_t nreg = 0u;
        uint8_t regs[16]{};
    };

    template <typename Visitor>
    bool visitPackedGifPacket(const uint8_t *data, uint32_t sizeBytes, Visitor &&visitor)
    {
        uint32_t offset = 0u;
        while (offset + 16u <= sizeBytes)
        {
            PackedGifPacketTag tag{};
            tag.lo = loadLE64(data + offset);
            tag.hi = loadLE64(data + offset + 8u);

            const uint8_t flg = static_cast<uint8_t>((tag.lo >> 58u) & 0x3u);
            if (flg != GIF_FMT_PACKED)
                return false;

            tag.nloop = static_cast<uint32_t>(tag.lo & 0x7FFFu);
            tag.nreg = static_cast<uint32_t>((tag.lo >> 60u) & 0xFu);
            if (tag.nreg == 0u)
                tag.nreg = 16u;

            const uint64_t payloadBytes64 =
                static_cast<uint64_t>(tag.nloop) * static_cast<uint64_t>(tag.nreg) * 16ull;
            if (payloadBytes64 > 0xFFFFFFFFull)
                return false;

            offset += 16u;
            const uint32_t payloadBytes = static_cast<uint32_t>(payloadBytes64);
            if (payloadBytes > sizeBytes - offset)
                return false;

            tag.payloadOffset = offset;
            for (uint32_t i = 0u; i < tag.nreg; ++i)
                tag.regs[i] = static_cast<uint8_t>((tag.hi >> (i * 4u)) & 0xFu);

            if (!visitor(tag))
                return false;

            offset += payloadBytes;
        }

        return offset == sizeBytes;
    }

    bool validatePackedGifPacket(const uint8_t *data, uint32_t sizeBytes)
    {
        return visitPackedGifPacket(data, sizeBytes, [](const PackedGifPacketTag &)
                                    { return true; });
    }

    std::atomic<uint32_t> s_debugGifPacketCount{0};
    std::atomic<uint32_t> s_debugGsRegisterCount{0};
    std::atomic<uint32_t> s_debugGsPackedVertexCount{0};
    std::atomic<uint32_t> s_debugGsVertexKickCount{0};
    std::atomic<uint32_t> s_debugCopyRegCount{0};
    std::atomic<uint32_t> s_debugTexaWriteCount{0};
    std::atomic<uint32_t> s_debugCvFontUploadCount{0};
    std::atomic<uint32_t> s_debugLocalCopyCount{0};
}


GS::GS()
    : m_backend(std::make_unique<GSCpuBackend>())
{
    reset();
}

void GS::init(uint8_t *vram, uint32_t vramSize, GSRegisters *privRegs)
{
    m_localMemoryStorage = vram;
    m_localMemorySize = vramSize;
    m_privRegs = privRegs;
    if (!m_backend)
        m_backend = std::make_unique<GSCpuBackend>();
    m_backend->Initialize(vram, vramSize);
    reset();
}

void GS::reset()
{
    std::lock_guard<std::recursive_mutex> lock(m_stateMutex);
    std::lock_guard<std::mutex> backendLock(m_backendLifetimeMutex);
    std::memset(m_ctx, 0, sizeof(m_ctx));
    m_sent = Sent::Nothing;
    g_lastWrites.forget();
    m_prim = {};
    m_primRegister = {};
    m_prmodeRegister = {};
    m_curR = 0x80;
    m_curG = 0x80;
    m_curB = 0x80;
    m_curA = 0x80;
    m_curQ = 1.0f;
    m_curS = 0.0f;
    m_curT = 0.0f;
    m_curU = 0;
    m_curV = 0;
    m_curFog = 0;
    m_fogR = 0;
    m_fogG = 0;
    m_fogB = 0;
    m_prmodecont = true;
    m_pabe = false;
    m_scanmsk = 0u;
    m_dimx = 0u;
    m_dthe = 0u;
    m_colclamp = 0u;
    m_texa = {0u, false, 0u};
    m_texclut = {0u, 0u, 0u};
    m_bitbltbuf = {};
    m_trxpos = {};
    m_trxreg = {};
    m_trxdir = 3;
    m_vtxCount = 0;
    m_vtxIndex = 0;
    m_preferredDisplaySourceFrame = {};
    m_preferredDisplayDestFbp = 0;
    m_hasPreferredDisplaySource = false;
    if (m_backend)
    {
        m_backend->Flush();
        m_backend->Sync(GSSyncReason::Reset);
        m_backend->Reset();
    }
    {
        std::lock_guard<std::mutex> presentationLock(m_presentationMutex);
        m_hostPresentationFrame.clear();
        m_hostPresentationWidth = 0u;
        m_hostPresentationHeight = 0u;
        m_hostPresentationRowPitchBytes = 0u;
        m_hostPresentationDisplayFbp = 0u;
        m_hostPresentationSourceFbp = 0u;
        m_hostPresentationUsedPreferred = false;
        m_hasHostPresentationFrame = false;
    }

    m_debugHistoryWrite = 0;
    m_debugHistoryCount = 0;
    m_debugNextSeq = 1;
    m_debugFrameIndex = 0;
    m_debugLastVsyncTick = UINT64_MAX;

    for (int i = 0; i < 2; ++i)
    {
        m_ctx[i].frame.fbw = 10;
        m_ctx[i].scissor = {0, 639, 0, 447};
        m_ctx[i].xyoffset = {0, 0};
    }
}

GSContext &GS::activeContext()
{
    return m_ctx[m_prim.ctxt ? 1 : 0];
}

void GS::snapshotVRAM()
{
    // Presentation/debug snapshots run outside m_stateMutex so the EE can keep
    // feeding the GS while a backend performs host-side conversion. Keep the
    // selected backend alive and unswappable for the duration of the call.
    std::lock_guard<std::mutex> backendLock(m_backendLifetimeMutex);
    if (!m_backend)
        return;
    std::vector<uint8_t> snapshot;
    m_backend->Sync(GSSyncReason::DebugReadback);
    m_backend->SnapshotVram(snapshot);
    std::lock_guard<std::mutex> lock(m_snapshotMutex);
    m_displaySnapshot.swap(snapshot);
}

const uint8_t *GS::lockDisplaySnapshot(uint32_t &outSize)
{
    m_snapshotMutex.lock();
    if (m_displaySnapshot.empty())
    {
        outSize = 0;
        return nullptr;
    }

    outSize = static_cast<uint32_t>(m_displaySnapshot.size());
    return m_displaySnapshot.data();
}

GSDebugSnapshot GS::getDebugSnapshot() const
{
    std::lock_guard<std::recursive_mutex> lock(m_stateMutex);

    GSDebugSnapshot snapshot{};
    snapshot.ctx[0] = m_ctx[0];
    snapshot.ctx[1] = m_ctx[1];
    snapshot.prim = m_prim;
    snapshot.texa = m_texa;
    snapshot.texclut = m_texclut;
    snapshot.scanmsk = m_scanmsk;
    snapshot.dimx = m_dimx;
    snapshot.dthe = m_dthe;
    snapshot.colclamp = m_colclamp;
    snapshot.bitbltbuf = m_bitbltbuf;
    snapshot.trxpos = m_trxpos;
    snapshot.trxreg = m_trxreg;
    const GSTransferSnapshot transfer = m_backend ? m_backend->GetTransferSnapshot() : GSTransferSnapshot{};
    snapshot.trxdir = transfer.direction;
    snapshot.transferX = transfer.x;
    snapshot.transferY = transfer.y;
    snapshot.transferTotalPixels = transfer.totalPixels;
    snapshot.transferCopiedPixels = transfer.copiedPixels;
    snapshot.lastDisplayBaseBytes = m_lastDisplayBaseBytes;
    snapshot.preferredDisplaySourceFrame = m_preferredDisplaySourceFrame;
    snapshot.preferredDisplayDestFbp = m_preferredDisplayDestFbp;
    snapshot.hasPreferredDisplaySource = m_hasPreferredDisplaySource;
    {
        std::lock_guard<std::mutex> presentationLock(m_presentationMutex);
        snapshot.hostPresentationWidth = m_hostPresentationWidth;
        snapshot.hostPresentationHeight = m_hostPresentationHeight;
        snapshot.hostPresentationDisplayFbp = m_hostPresentationDisplayFbp;
        snapshot.hostPresentationSourceFbp = m_hostPresentationSourceFbp;
        snapshot.hostPresentationUsedPreferred = m_hostPresentationUsedPreferred;
        snapshot.hasHostPresentationFrame = m_hasHostPresentationFrame;
    }
    snapshot.localToHostPendingBytes = transfer.localToHostPendingBytes;
    return snapshot;
}

std::vector<GSDebugHistoryEntry> GS::getDebugHistory() const
{
    std::lock_guard<std::recursive_mutex> lock(m_stateMutex);

    std::vector<GSDebugHistoryEntry> out;
    out.reserve(m_debugHistoryCount);
    const size_t first = (m_debugHistoryWrite + kDebugHistoryCapacity - m_debugHistoryCount) % kDebugHistoryCapacity;
    for (size_t i = 0; i < m_debugHistoryCount; ++i)
    {
        out.push_back(m_debugHistory[(first + i) % kDebugHistoryCapacity]);
    }
    return out;
}

void GS::clearDebugHistory()
{
    std::lock_guard<std::recursive_mutex> lock(m_stateMutex);
    m_debugHistoryWrite = 0;
    m_debugHistoryCount = 0;
    m_debugNextSeq = 1;
    m_debugFrameIndex = 0;
    m_debugLastVsyncTick = UINT64_MAX;
}

bool GS::isDebugHistoryPaused() const
{
    std::lock_guard<std::recursive_mutex> lock(m_stateMutex);
    return m_debugHistoryPaused;
}

void GS::setDebugHistoryPaused(bool paused)
{
    std::lock_guard<std::recursive_mutex> lock(m_stateMutex);
    m_debugHistoryPaused = paused;
}

GSDebugHistoryEntry GS::makeDebugEventUnlocked(GSDebugEventKind kind) const
{
    GSDebugHistoryEntry entry{};
    entry.kind = kind;
    entry.prim = m_prim;
    const uint32_t ci = m_prim.ctxt ? 1u : 0u;
    entry.frame = m_ctx[ci].frame;
    entry.zbuf = m_ctx[ci].zbuf;
    entry.tex0 = m_ctx[ci].tex0;
    entry.scissor = m_ctx[ci].scissor;
    entry.test = m_ctx[ci].test;
    entry.alpha = m_ctx[ci].alpha;
    entry.bitbltbuf = m_bitbltbuf;
    entry.trxpos = m_trxpos;
    entry.trxreg = m_trxreg;
    const GSTransferSnapshot transfer = m_backend ? m_backend->GetTransferSnapshot() : GSTransferSnapshot{};
    entry.trxdir = transfer.direction;
    entry.transferPixels = transfer.totalPixels;
    return entry;
}

void GS::recordDebugEventUnlocked(GSDebugHistoryEntry entry)
{
    if (m_debugHistoryPaused)
    {
        return;
    }

    const uint64_t tick = m_privRegs ? m_privRegs->vsyncTick.load(std::memory_order_acquire) : 0u;
    if (m_debugLastVsyncTick == UINT64_MAX)
    {
        m_debugLastVsyncTick = tick;
    }
    else if (tick != m_debugLastVsyncTick)
    {
        ++m_debugFrameIndex;
        m_debugLastVsyncTick = tick;
    }

    entry.seq = m_debugNextSeq++;
    entry.vsyncTick = tick;
    entry.frameIndex = m_debugFrameIndex;

    m_debugHistory[m_debugHistoryWrite] = entry;
    m_debugHistoryWrite = (m_debugHistoryWrite + 1u) % kDebugHistoryCapacity;
    if (m_debugHistoryCount < kDebugHistoryCapacity)
    {
        ++m_debugHistoryCount;
    }
}

void GS::recordGifTagDebugEventUnlocked(uint32_t sizeBytes, uint32_t nloop, uint8_t flg, uint32_t nreg)
{
    if (m_debugHistoryPaused)
    {
        return;
    }

    GSDebugHistoryEntry entry = makeDebugEventUnlocked(GSDebugEventKind::GifTag);
    entry.gifSizeBytes = sizeBytes;
    entry.gifNloop = nloop;
    entry.gifFlg = flg;
    entry.gifNreg = static_cast<uint8_t>(std::min<uint32_t>(nreg, 16u));
    recordDebugEventUnlocked(entry);
}

void GS::recordRegisterDebugEventUnlocked(uint8_t regAddr, uint64_t value)
{
    if (m_debugHistoryPaused)
    {
        return;
    }

    switch (regAddr)
    {
    case GS_REG_PRIM:
    case GS_REG_TEX0_1:
    case GS_REG_TEX0_2:
    case GS_REG_TEX2_1:
    case GS_REG_TEX2_2:
    case GS_REG_TEXA:
    case GS_REG_TEXCLUT:
    case GS_REG_FRAME_1:
    case GS_REG_FRAME_2:
    case GS_REG_ZBUF_1:
    case GS_REG_ZBUF_2:
    case GS_REG_ALPHA_1:
    case GS_REG_ALPHA_2:
    case GS_REG_TEST_1:
    case GS_REG_TEST_2:
    case GS_REG_SCISSOR_1:
    case GS_REG_SCISSOR_2:
    case GS_REG_XYOFFSET_1:
    case GS_REG_XYOFFSET_2:
    case GS_REG_BITBLTBUF:
    case GS_REG_TRXPOS:
    case GS_REG_TRXREG:
    case GS_REG_TRXDIR:
        break;
    default:
        return;
    }

    GSDebugHistoryEntry entry = makeDebugEventUnlocked(GSDebugEventKind::Register);
    entry.reg = regAddr;
    entry.regValue = value;
    recordDebugEventUnlocked(entry);
}

void GS::recordDrawDebugEventUnlocked(int vertexCount)
{
    if (m_debugHistoryPaused)
    {
        return;
    }

    if (vertexCount <= 0)
    {
        return;
    }

    GSDebugHistoryEntry entry = makeDebugEventUnlocked(GSDebugEventKind::Draw);
    entry.vertexCount = static_cast<uint32_t>(vertexCount);

    const int count = std::min(vertexCount, kMaxVerts);
    entry.xMin = entry.xMax = m_vtxQueue[0].x;
    entry.yMin = entry.yMax = m_vtxQueue[0].y;
    entry.zMin = entry.zMax = m_vtxQueue[0].z;
    entry.aMin = entry.aMax = m_vtxQueue[0].a;

    for (int i = 1; i < count; ++i)
    {
        const GSVertex &v = m_vtxQueue[i];
        entry.xMin = std::min(entry.xMin, v.x);
        entry.xMax = std::max(entry.xMax, v.x);
        entry.yMin = std::min(entry.yMin, v.y);
        entry.yMax = std::max(entry.yMax, v.y);
        entry.zMin = std::min(entry.zMin, v.z);
        entry.zMax = std::max(entry.zMax, v.z);
        entry.aMin = std::min(entry.aMin, v.a);
        entry.aMax = std::max(entry.aMax, v.a);
    }

    recordDebugEventUnlocked(entry);
}

void GS::recordTransferDebugEventUnlocked()
{
    if (m_debugHistoryPaused)
    {
        return;
    }

    GSDebugHistoryEntry entry = makeDebugEventUnlocked(GSDebugEventKind::Transfer);
    entry.transferPixels = m_backend ? m_backend->GetTransferSnapshot().totalPixels : 0u;
    recordDebugEventUnlocked(entry);
}

void GS::recordPresentDebugEventUnlocked(uint32_t displayFbp, uint32_t sourceFbp, uint32_t width, uint32_t height, bool usedPreferred)
{
    if (m_debugHistoryPaused)
    {
        return;
    }

    GSDebugHistoryEntry entry = makeDebugEventUnlocked(GSDebugEventKind::Present);
    entry.displayFbp = displayFbp;
    entry.sourceFbp = sourceFbp;
    entry.width = width;
    entry.height = height;
    entry.usedPreferred = usedPreferred;
    recordDebugEventUnlocked(entry);
}

bool GS::getPreferredDisplaySource(GSFrameReg &outSource, uint32_t &outDestFbp) const
{
    std::lock_guard<std::recursive_mutex> lock(m_stateMutex);
    if (!m_hasPreferredDisplaySource)
    {
        outSource = {};
        outDestFbp = 0u;
        return false;
    }

    outSource = m_preferredDisplaySourceFrame;
    outDestFbp = m_preferredDisplayDestFbp;
    return true;
}

void GS::unlockDisplaySnapshot()
{
    m_snapshotMutex.unlock();
}

uint32_t GS::getLastDisplayBaseBytes() const
{
    return m_lastDisplayBaseBytes;
}

void GS::refreshDisplaySnapshot()
{
    snapshotVRAM();
}

namespace
{
    void fillDisplayRegisters(const GSRegisters *registers, GSPresentationRequest &request)
    {
        if (!registers)
            return;
        request.pmode = registers->pmode;
        request.smode2 = registers->smode2;
        request.dispfb1 = registers->dispfb1;
        request.display1 = registers->display1;
        request.dispfb2 = registers->dispfb2;
        request.display2 = registers->display2;
        request.bgcolor = registers->bgcolor;
        request.vsyncTick = registers->vsyncTick.load(std::memory_order_acquire);
    }

    std::atomic<bool> g_gsEventsUsed{false};
}

void GS::fillDisplaySourceUnlocked(GSPresentationRequest &request) const
{
    request.contextFrames[0] = m_ctx[0].frame;
    request.contextFrames[1] = m_ctx[1].frame;
    request.preferredSource = m_preferredDisplaySourceFrame;
    request.preferredDestFbp = m_preferredDisplayDestFbp;
    request.hasPreferredSource = m_hasPreferredDisplaySource;
}

static void maybeWriteScreenshot(GS &gs);

bool GS::eventsUsed()
{
    return g_gsEventsUsed.load(std::memory_order_relaxed);
}

// Pictures on their way to the window. Preparing the next one only once the last
// one was shown makes each wait for everything the threads and the GPU still
// have to do before it: a TrimUI Smart Pro showed 3 to 10 pictures a second of
// the 17 to 22 it drew.
namespace
{
    struct QueuedPresentation
    {
        GSPresentationTicket ticket;
        std::exception_ptr error;
        std::chrono::steady_clock::time_point asked{}; // its vblank

        ~QueuedPresentation();
        bool ready() const { return !ticket || ticket->Ready(); }
    };
    struct PresentationQueue
    {
        std::mutex mutex; // over the pictures, their backend and the last tick
        uint64_t backend = 0u;
        std::atomic<bool> queued{false};
        std::deque<std::shared_ptr<QueuedPresentation>> pictures; // only the window thread takes one out
        uint64_t tick = std::numeric_limits<uint64_t>::max();
    };
    PresentationQueue g_presentations;
    // Those that hold a snapshot of the backend.
    std::atomic<size_t> g_heldSnapshots{0u};
    QueuedPresentation::~QueuedPresentation()
    {
        if (ticket)
            g_heldSnapshots.fetch_sub(1u, std::memory_order_relaxed);
    }
    std::atomic<uint64_t> g_merged{0u}, g_refused{0u}, g_shown{0u}, g_delayNanos{0u};
    // Without a guest that has vblanks (a replay, the tests) the window
    // thread goes on asking for its pictures.
    std::atomic<bool> g_vblanksAsk{false};
    // Counts the backends there have been: a new one may get the address of the
    // last, and has shown nothing.
    std::atomic<uint64_t> g_backendSerial{1u};
    // Fewer than the snapshots a backend keeps, so that preparing one does not
    // wait for the window.
    constexpr size_t kMostPresentations = 7u;

    // DQ8_GFX_PICTURES_AHEAD: fewer, to compare.
    size_t mostPresentations()
    {
        static const size_t most = [] {
            const char *value = std::getenv("DQ8_GFX_PICTURES_AHEAD");
            const int parsed = value ? std::atoi(value) : 0;
            return parsed > 0 ? std::min(size_t(parsed), kMostPresentations) : kMostPresentations;
        }();
        return most;
    }

    // For the thread the draws go through: whether the display holds a picture
    // not prepared yet. One that is not drawn but uploaded (a movie) does not
    // count as a frame; it is noticed by no frame having come for a while.
    bool displayChanged(uint64_t tick)
    {
        constexpr uint64_t kStillTicks = 8u;
        static uint64_t s_backend = 0u;
        const uint64_t backend = g_backendSerial.load(std::memory_order_relaxed);
        static uint64_t s_frames = std::numeric_limits<uint64_t>::max();
        static uint64_t s_changedAt = 0u;
        const uint64_t frames = gsDisplayFrameCount();
        if (backend == s_backend && frames == s_frames && tick >= s_changedAt && tick - s_changedAt < kStillTicks)
            return false;
        if (backend != s_backend || frames != s_frames)
            s_changedAt = tick;
        if (backend == s_backend && frames > s_frames + 1u)
            g_merged.fetch_add(frames - s_frames - 1u, std::memory_order_relaxed);
        s_backend = backend;
        s_frames = frames;
        return true;
    }
}

bool gsPresentationsQueued()
{
    return g_presentations.queued.load(std::memory_order_relaxed);
}

bool gsPresentationReady()
{
    std::lock_guard lock(g_presentations.mutex);
    return !g_presentations.pictures.empty() && g_presentations.pictures.front()->ready();
}

GSPictureStats gsPictureStats()
{
    return {g_merged.load(std::memory_order_relaxed), g_refused.load(std::memory_order_relaxed),
            g_shown.load(std::memory_order_relaxed), g_delayNanos.load(std::memory_order_relaxed)};
}

void GS::latchHostPresentationFrame()
{
    latchHostPresentationFrame([](const std::function<void()> &call) { call(); });
}

void GS::askForPicture(const InOrder &inOrder)
{
    // What the display shows now, not what it shows by the time the draws
    // before this frame are through.
    GSPresentationRequest request{};
    fillDisplayRegisters(m_privRegs, request);
    // Without the mutex over the backend: the window thread keeps it for tens
    // of milliseconds while it shows a picture, and the guest would wait.
    const uint64_t serial = g_backendSerial.load(std::memory_order_acquire);
    {
        std::lock_guard lock(g_presentations.mutex);
        if (g_presentations.backend == serial && request.vsyncTick == g_presentations.tick)
            return;
        if (g_presentations.backend != serial)
            g_presentations.pictures.clear();
        g_presentations.backend = serial;
        g_presentations.tick = request.vsyncTick;
    }
    inOrder([this, serial, request, asked = std::chrono::steady_clock::now()]() mutable {
        auto picture = std::make_shared<QueuedPresentation>();
        picture->asked = asked;
        try
        {
            // Like a draw: the window thread keeps the other mutex
            // while it shows a picture.
            std::lock_guard<std::recursive_mutex> lock(m_stateMutex);
            if (m_backend && g_backendSerial.load(std::memory_order_relaxed) == serial)
            {
                if (g_heldSnapshots.load(std::memory_order_relaxed) >= mostPresentations())
                    g_refused.fetch_add(1u, std::memory_order_relaxed);
                else if (displayChanged(request.vsyncTick))
                {
                    fillDisplaySourceUnlocked(request);
                    picture->ticket = m_backend->PreparePresentation(request);
                    if (picture->ticket)
                        g_heldSnapshots.fetch_add(1u, std::memory_order_relaxed);
                }
            }
        }
        catch (...)
        {
            picture->error = std::current_exception();
        }
        if (picture->ticket || picture->error)
        {
            std::lock_guard lock(g_presentations.mutex);
            if (g_presentations.backend == serial)
                g_presentations.pictures.push_back(std::move(picture));
        }
        g_vblanksInOrder = g_vblanksAsk.load(std::memory_order_relaxed);
        g_drawnSinceVBlank = false;
    });
}

namespace
{
    // PS2X_PICTURES_AT_VBLANK=0: the window thread asks for them, whenever it
    // looks; to compare.
    bool askedAtVBlank()
    {
        static const bool asked = [] {
            const char *value = std::getenv("PS2X_PICTURES_AT_VBLANK");
            return !value || std::strcmp(value, "0") != 0;
        }();
        return asked;
    }
}

void gsVBlank(GS &gs, const std::function<void(const std::function<void()> &)> &inOrder)
{
    if (!askedAtVBlank() || !gsPresentationsQueued())
        return;
    g_vblanksAsk.store(true, std::memory_order_relaxed);
    gs.askForPicture(inOrder);
}

void GS::latchHostPresentationFrame(const InOrder &inOrder)
{
    GSPresentationRequest request{};
    fillDisplayRegisters(m_privRegs, request);
    GSPresentationTicket ticket;
    std::chrono::steady_clock::time_point asked{};
    GSRasterBackend *backend = nullptr;
    {
        std::lock_guard<std::mutex> backendLock(m_backendLifetimeMutex);
        backend = m_privRegs ? m_backend.get() : nullptr;
        g_presentations.queued.store(backend && backend->QueuesPreparedPresentation(), std::memory_order_relaxed);
    }
    if (gsPresentationsQueued())
    {
        if (!g_vblanksAsk.load(std::memory_order_relaxed))
            askForPicture(inOrder);
        std::lock_guard lock(g_presentations.mutex);
        auto &pictures = g_presentations.pictures;
        if (g_presentations.backend != g_backendSerial.load(std::memory_order_relaxed))
            pictures.clear(); // of a backend that is gone
        // Three that wait only add delay, which the player feels.
        while (pictures.size() > 2u && !pictures.front()->error && pictures[2]->ready())
        {
            pictures.pop_front();
            g_refused.fetch_add(1u, std::memory_order_relaxed);
        }
        while (!pictures.empty() && pictures.front()->ready() && !ticket)
        {
            if (pictures.front()->error)
                std::rethrow_exception(pictures.front()->error);
            if (pictures.front()->ticket)
            {
                ticket = std::move(pictures.front()->ticket);
                pictures.front()->ticket = nullptr;
                asked = pictures.front()->asked;
                g_heldSnapshots.fetch_sub(1u, std::memory_order_relaxed);
            }
            pictures.pop_front();
        }
        if (!ticket)
            return;
    }
    else if (backend)
    {
        inOrder([&] {
            std::lock_guard<std::recursive_mutex> lock(m_stateMutex);
            fillDisplaySourceUnlocked(request);
        });
    }
    if (!backend)
    {
        std::lock_guard<std::mutex> presentationLock(m_presentationMutex);
        m_hostPresentationFrame.clear();
        m_hasHostPresentationFrame = false;
        m_hostPresentationWidth = m_hostPresentationHeight = 0u;
        m_hostPresentationRowPitchBytes = 0u;
        return;
    }
    std::unique_lock<std::mutex> backendLock(m_backendLifetimeMutex);
    // Replaced meanwhile: the next frame is the new one's.
    if (m_backend.get() != backend)
        return;

    PresentationFrame frame{};
    if (ticket)
    {
        frame = m_backend->DisplayPreparedPresentation(ticket);
        const auto delay = std::chrono::steady_clock::now() - asked;
        g_delayNanos.fetch_add(static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(delay).count()),
                               std::memory_order_relaxed);
        g_shown.fetch_add(1u, std::memory_order_relaxed);
    }
    else
    {
        m_backend->Flush();
        m_backend->Sync(GSSyncReason::Presentation);
        bool haveFrame = false;
        {
            std::lock_guard<std::mutex> presentationLock(m_presentationMutex);
            haveFrame = m_hasHostPresentationFrame;
        }
        frame = haveFrame ? m_backend->PresentIfChanged(request) : m_backend->Present(request);
    }

    if (frame.unchanged)
    {
        // Same picture as the frame already latched: keep it.
        ticket.reset();
        backendLock.unlock();
        maybeWriteScreenshot(*this);
        return;
    }

    const bool presented = static_cast<bool>(frame);
    const bool hasHostFrame = presented && frame.mode == GSPresentationMode::HostPixels;
    const uint32_t displayFbp = frame.displayFbp;
    const uint32_t sourceFbp = frame.sourceFbp;
    const uint32_t width = frame.width;
    const uint32_t height = frame.height;
    uint32_t rowPitchBytes = frame.rowPitchBytes;
    if (rowPitchBytes == 0u && width <= std::numeric_limits<uint32_t>::max() / 4u)
        rowPitchBytes = width * 4u;
    const bool usedPreferred = frame.usedPreferred;
    {
        std::lock_guard<std::mutex> presentationLock(m_presentationMutex);
        std::vector<uint8_t> shown = std::move(m_hostPresentationFrame);
        if (hasHostFrame)
            m_hostPresentationFrame = std::move(frame.pixels);
        else
            m_hostPresentationFrame.clear();
        GSCpuBackend::RecycleHostFrame(std::move(shown));
        m_hostPresentationWidth = hasHostFrame ? width : 0u;
        m_hostPresentationHeight = hasHostFrame ? height : 0u;
        m_hostPresentationRowPitchBytes = hasHostFrame ? rowPitchBytes : 0u;
        m_hostPresentationDisplayFbp = displayFbp;
        m_hostPresentationSourceFbp = sourceFbp;
        m_hostPresentationUsedPreferred = usedPreferred;
        m_hasHostPresentationFrame = hasHostFrame;
        ++m_hostPresentationGeneration;
    }
    ticket.reset();
    backendLock.unlock();

    if (hasHostFrame)
    {
        maybeWriteScreenshot(*this);
    }

    if (presented)
    {
        std::lock_guard<std::recursive_mutex> lock(m_stateMutex);
        recordPresentDebugEventUnlocked(displayFbp, sourceFbp, width, height, usedPreferred);
    }
}

// DQ8_GFX_SCREENSHOT_DIR + DQ8_GFX_SCREENSHOT_EVERY=N dump the presented frame
// as a binary PPM every N frames. PPM keeps this dependency-free; convert with
// `ffmpeg -i shot.ppm shot.png` when a viewer is wanted. A backend that presents
// natively skips the CPU compose, so it disables that fast path while this is on.
//
// A free function on purpose: gs_frontend.h reaches the whole recompiled corpus
// through ps2_runtime.h, so declaring this on GS would cost a full rebuild.
static void maybeWriteScreenshot(GS &gs)
{
    struct Config
    {
        std::string directory;
        uint64_t every = 0u;
    };
    static const Config config = [] {
        Config parsed{};
        const char *dir = std::getenv("DQ8_GFX_SCREENSHOT_DIR");
        if (dir == nullptr || *dir == '\0')
        {
            return parsed;
        }
        parsed.directory = dir;
        const char *every = std::getenv("DQ8_GFX_SCREENSHOT_EVERY");
        const long long value = every ? std::atoll(every) : 0;
        parsed.every = value > 0 ? static_cast<uint64_t>(value) : 60ull;
        return parsed;
    }();
    if (config.every == 0u)
    {
        return;
    }

    // Named by guest vsync tick, the same clock DQ8_PAD_SCRIPT uses, so a
    // screenshot tells you directly which frame to script an input at.
    const uint64_t frame = ps2PadCurrentGuestFrame();
    static uint64_t s_lastWritten = std::numeric_limits<uint64_t>::max();
    if (s_lastWritten != std::numeric_limits<uint64_t>::max() &&
        frame < s_lastWritten + config.every)
    {
        return;
    }
    s_lastWritten = frame;

    std::vector<uint8_t> pixels;
    uint32_t width = 0u;
    uint32_t height = 0u;
    if (!gs.copyLatchedHostPresentationFrame(pixels, width, height, nullptr, nullptr, nullptr) ||
        width == 0u || height == 0u)
    {
        return;
    }

    char path[512];
    std::snprintf(path, sizeof(path), "%s/frame_%06llu.ppm", config.directory.c_str(),
                  static_cast<unsigned long long>(frame));
    std::ofstream out(path, std::ios::binary);
    if (!out)
    {
        return;
    }
    out << "P6\n" << width << " " << height << "\n255\n";
    // copyLatchedHostPresentationFrame hands back tightly packed RGBA.
    std::vector<uint8_t> rgb(static_cast<size_t>(width) * height * 3u);
    for (size_t i = 0u, n = static_cast<size_t>(width) * height; i < n; ++i)
    {
        rgb[i * 3u + 0u] = pixels[i * 4u + 0u];
        rgb[i * 3u + 1u] = pixels[i * 4u + 1u];
        rgb[i * 3u + 2u] = pixels[i * 4u + 2u];
    }
    out.write(reinterpret_cast<const char *>(rgb.data()), static_cast<std::streamsize>(rgb.size()));
}

uint64_t GS::latchedHostPresentationGeneration() const
{
    std::lock_guard<std::mutex> lock(m_presentationMutex);
    return m_hostPresentationGeneration;
}

bool GS::copyLatchedHostPresentationFrame(std::vector<uint8_t> &outPixels,
                                          uint32_t &outWidth,
                                          uint32_t &outHeight,
                                          uint32_t *outDisplayFbp,
                                          uint32_t *outSourceFbp,
                                          bool *outUsedPreferred) const
{
    std::lock_guard<std::mutex> lock(m_presentationMutex);
    if (!m_hasHostPresentationFrame || m_hostPresentationFrame.empty())
    {
        outPixels.clear();
        outWidth = 0u;
        outHeight = 0u;
        if (outDisplayFbp)
            *outDisplayFbp = 0u;
        if (outSourceFbp)
            *outSourceFbp = 0u;
        if (outUsedPreferred)
            *outUsedPreferred = false;
        return false;
    }

    outWidth = m_hostPresentationWidth;
    outHeight = m_hostPresentationHeight;
    if (outDisplayFbp)
        *outDisplayFbp = m_hostPresentationDisplayFbp;
    if (outSourceFbp)
        *outSourceFbp = m_hostPresentationSourceFbp;
    if (outUsedPreferred)
        *outUsedPreferred = m_hostPresentationUsedPreferred;

    const size_t packedRowBytes = static_cast<size_t>(outWidth) * 4u;
    outPixels.resize(packedRowBytes * static_cast<size_t>(outHeight));
    if (outWidth != 0u && outHeight != 0u)
    {
        const size_t sourceRowBytes = m_hostPresentationRowPitchBytes;
        if (sourceRowBytes < packedRowBytes)
        {
            outPixels.clear();
            outWidth = 0u;
            outHeight = 0u;
            if (outDisplayFbp)
                *outDisplayFbp = 0u;
            if (outSourceFbp)
                *outSourceFbp = 0u;
            if (outUsedPreferred)
                *outUsedPreferred = false;
            return false;
        }
        for (uint32_t y = 0; y < outHeight; ++y)
        {
            const size_t srcOffset = static_cast<size_t>(y) * sourceRowBytes;
            const size_t dstOffset = static_cast<size_t>(y) * packedRowBytes;
            if (srcOffset + packedRowBytes > m_hostPresentationFrame.size() ||
                dstOffset + packedRowBytes > outPixels.size())
            {
                outPixels.clear();
                outWidth = 0u;
                outHeight = 0u;
                if (outDisplayFbp)
                    *outDisplayFbp = 0u;
                if (outSourceFbp)
                    *outSourceFbp = 0u;
                if (outUsedPreferred)
                    *outUsedPreferred = false;
                return false;
            }

            std::memcpy(outPixels.data() + dstOffset,
                        m_hostPresentationFrame.data() + srcOffset,
                        packedRowBytes);
        }
    }
    return true;
}

// Debug accounting: total time decoding GIF packets, and how many arrived.
// A backend can subtract its own time from this to see what packet decoding
// costs on its own, which is the difference between "the renderer is slow" and
// "the game is sending an enormous number of tiny packets".
std::atomic<uint64_t> g_gsFrontendPacketNanos{0};
std::atomic<uint64_t> g_gsFrontendPacketCount{0};
// Off unless a backend reports the numbers: the field sends over ten thousand
// packets a frame, and two clock reads each add up.
std::atomic<bool> g_gsFrontendTiming{false};
// The same for the native image-upload fast path, which bypasses
// processGIFPacket entirely -- DQ8's movie tiles arrive this way, one DMA
// chain per 16x16 tile, so without a separate counter they are invisible.
std::atomic<uint64_t> g_gsUploadNativeNanos{0};
std::atomic<uint64_t> g_gsUploadNativeCount{0};

namespace
{
    // The tag that tryProcessNativeImageUploadPacket() wants first.
    bool startsImageUpload(const uint8_t *data)
    {
        return (loadLE64(data) & (0x7FFFu | 3ull << 58u | 15ull << 60u)) == (4u | 1ull << 60u);
    }
}

// VU1 sends thousands of small packets for each picture, hence the care: what
// they are made of is here, the rest in processGIFTag().
void GS::processGIFPacket(const uint8_t *data, uint32_t sizeBytes)
{
    if (g_gsFrontendTiming.load(std::memory_order_relaxed)) [[unlikely]]
    {
        const auto start = std::chrono::steady_clock::now();
        processGIFTags(data, sizeBytes);
        g_gsFrontendPacketNanos.fetch_add(
            static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                      std::chrono::steady_clock::now() - start)
                                      .count()),
            std::memory_order_relaxed);
        g_gsFrontendPacketCount.fetch_add(1, std::memory_order_relaxed);
        return;
    }
    processGIFTags(data, sizeBytes);
}

inline void GS::processGIFTags(const uint8_t *data, uint32_t sizeBytes)
{
    const GSStateHold stateHold;
    const GSStateHold::Lock lock(m_stateMutex);
    if (!data || sizeBytes < 16 || !m_backend)
        return;
    const bool plain = m_debugHistoryPaused;
    // One in four of a town: a strip that VU1 clipped whole, a tag without data.
    if (sizeBytes == 16u && plain && (loadLE64(data) & (0x7FFFu | 1ull << 46u)) == 0u)
    {
        m_curQ = 1.0f;
        return;
    }
    const GSSubmissionHold hold;

    if (sizeBytes >= 96u && startsImageUpload(data) && tryProcessNativeImageUploadPacket(data, sizeBytes)) [[unlikely]]
        return;

    uint32_t offset = 0;
    while (offset + 16 <= sizeBytes)
    {
        const uint64_t tagLo = loadLE64(data + offset);
        const uint64_t tagHi = loadLE64(data + offset + 8);
        const uint32_t nloop = static_cast<uint32_t>(tagLo & 0x7FFFu);
        // PACKED, without PRE.
        if (plain && (tagLo & (3ull << 58u | 1ull << 46u)) == 0u) [[likely]]
        {
            const uint32_t nreg = static_cast<uint32_t>(tagLo >> 60u);
            if (nloop == 0u)
            {
                m_curQ = 1.0f;
                offset += 16u;
                continue;
            }
            // Texture, colour and position, whole.
            const uint32_t registers = static_cast<uint32_t>(tagHi) & 0xFFFu;
            if (nreg == 3u && (registers == 0x412u || registers == 0x512u) && nloop * 48u <= sizeBytes - offset - 16u)
            {
                const uint8_t regs[3] = {2u, 1u, static_cast<uint8_t>(registers >> 8u)};
                if (takesPackedVertices(regs, 3u))
                {
                    m_curQ = 1.0f;
                    packedVertices(data + offset + 16u, nloop * 3u, regs, 3u);
                    offset += 16u + nloop * 48u;
                    continue;
                }
            }
            // A register or two before most strips, nearly always as they were.
            if ((nreg == 1u && (tagHi & 0xFu) == 0xEu) || (nreg == 2u && (tagHi & 0xFFu) == 0xE0u))
            {
                m_curQ = 1.0f;
                offset += 16u;
                for (uint32_t loop = 0u; loop < nloop; ++loop)
                {
                    if (nreg == 2u)
                    {
                        if (offset + 16u > sizeBytes)
                            return;
                        writeRegisterQuick(GS_REG_PRIM, loadLE64(data + offset) & 0x7FFu);
                        offset += 16u;
                    }
                    if (offset + 16u > sizeBytes)
                        return;
                    writeRegisterQuick(data[offset + 8u], loadLE64(data + offset));
                    offset += 16u;
                }
                continue;
            }
        }
        if (!processGIFTag(data, offset, sizeBytes))
            return;
    }
}

// writeRegisterUnlocked(), with what brings nothing new here.
inline void GS::writeRegisterQuick(uint8_t regAddr, uint64_t value)
{
    if (m_debugHistoryPaused && g_lastWrites.has(this, regAddr, value))
    {
        if (regAddr == GS_REG_PRIM)
            samePrimAgain();
        return;
    }
    writeRegisterUnlocked(regAddr, value);
}

inline void GS::samePrimAgain()
{
    m_vtxCount = 0;
    m_vtxIndex = 0;
    if (m_sent != Sent::Nothing)
        m_sent = cornersOf(m_prim.type) != 0u ? Sent::Primitive : Sent::Nothing;
}

// The tag at `offset` and its data, whatever they are; false when they end
// before they should.
[[gnu::noinline]] bool GS::processGIFTag(const uint8_t *data, uint32_t &offset, uint32_t sizeBytes)
{
    uint64_t tagLo = loadLE64(data + offset);
    uint64_t tagHi = loadLE64(data + offset + 8);
    offset += 16;

    m_curQ = 1.0f;

    uint32_t nloop = static_cast<uint32_t>(tagLo & 0x7FFF);
    uint8_t flg = static_cast<uint8_t>((tagLo >> 58) & 0x3);
    uint32_t nreg = static_cast<uint32_t>((tagLo >> 60) & 0xF);
    if (nreg == 0)
        nreg = 16;

    if (!m_debugHistoryPaused)
        recordGifTagDebugEventUnlocked(sizeBytes, nloop, flg, nreg);

    bool pre = ((tagLo >> 46) & 1) != 0;
    if (pre)
    {
        writeRegisterUnlocked(GS_REG_PRIM, (tagLo >> 47) & 0x7FF);
    }

    // The clipped strips of VU1 leave a tag without data; a register or two
    // come before most strips.
    if (nloop == 0u)
        return true;
    if (flg == GIF_FMT_PACKED && nreg <= 2u && ((tagHi & 0xFu) == 0xEu || (nreg == 2u && (tagHi & 0xFFu) == 0xE0u)))
    {
        for (uint32_t loop = 0u; loop < nloop; ++loop)
            for (uint32_t r = 0u; r < nreg; ++r, offset += 16u)
            {
                if (offset + 16u > sizeBytes)
                    return false;
                const uint32_t reg = static_cast<uint32_t>(tagHi >> (r * 4u)) & 0xFu;
                if (reg == 0xEu) // A+D
                    writeRegisterUnlocked(data[offset + 8u], loadLE64(data + offset));
                else if (reg == 0u)
                    writeRegisterUnlocked(GS_REG_PRIM, loadLE64(data + offset) & 0x7FFu);
                else
                    writeRegisterPacked(static_cast<uint8_t>(reg), loadLE64(data + offset), loadLE64(data + offset + 8u));
            }
        return true;
    }

    uint8_t regs[16];
#if defined(__clang__)
#pragma clang loop vectorize(disable) unroll(disable)
#endif
    for (uint32_t i = 0; i < nreg; ++i)
        regs[i] = static_cast<uint8_t>((tagHi >> (i * 4)) & 0xF);

    if (flg == GIF_FMT_PACKED)
    {
        const uint32_t whole = std::min(nloop * nreg, (sizeBytes - offset) / 16u);
        if (whole > 1u && takesPackedVertices(regs, nreg))
        {
            packedVertices(data + offset, whole, regs, nreg);
            offset += whole * 16u;
            if (whole != nloop * nreg)
                return false;
            return true;
        }
        for (uint32_t loop = 0; loop < nloop; ++loop)
        {
            for (uint32_t r = 0; r < nreg; ++r)
            {
                if (offset + 16 > sizeBytes)
                    return false;
                uint64_t lo = loadLE64(data + offset);
                uint64_t hi = loadLE64(data + offset + 8);
                offset += 16;
                writeRegisterPacked(regs[r], lo, hi);
            }
        }
    }
    else if (flg == GIF_FMT_REGLIST)
    {
        for (uint32_t loop = 0; loop < nloop; ++loop)
        {
            for (uint32_t r = 0; r < nreg; ++r)
            {
                if (offset + 8 > sizeBytes)
                    return false;
                writeRegisterUnlocked(regs[r], loadLE64(data + offset));
                offset += 8;
            }
        }
        if ((nloop * nreg) & 1)
            offset += 8;
    }
    else if (flg == GIF_FMT_IMAGE)
    {
        uint32_t imageBytes = nloop * 16;
        if (offset + imageBytes > sizeBytes)
            imageBytes = sizeBytes - offset;
        processImageData(data + offset, imageBytes);
        offset += imageBytes;
    }
    return true;
}

namespace
{
    // Reads a segmented GIF packet front to back. Segments hold whole
    // quadwords, so neither a tag nor a register ever straddles two.
    class GifSegmentCursor
    {
    public:
        GifSegmentCursor(const GifSegment *segments, size_t count)
            : m_segments(segments), m_count(count)
        {
            skipEmpty();
        }

        uint64_t remaining() const { return m_remaining; }

        void setRemaining(uint64_t total) { m_remaining = total; }

        bool read64(uint64_t &value)
        {
            if (m_remaining < 8u || m_index >= m_count)
                return false;
            value = loadLE64(m_segments[m_index].data + m_offset);
            advance(8u);
            return true;
        }

        void skip(uint64_t bytes)
        {
            while (bytes != 0u && m_index < m_count)
            {
                const uint32_t step = static_cast<uint32_t>(
                    std::min<uint64_t>(bytes, m_segments[m_index].size - m_offset));
                advance(step);
                bytes -= step;
            }
        }

        // Hands the next bytes to fn piece by piece, without copying.
        template <typename Fn>
        void forEachPiece(uint64_t bytes, Fn &&fn)
        {
            while (bytes != 0u && m_index < m_count)
            {
                const uint32_t step = static_cast<uint32_t>(
                    std::min<uint64_t>(bytes, m_segments[m_index].size - m_offset));
                fn(m_segments[m_index].data + m_offset, step);
                advance(step);
                bytes -= step;
            }
        }

    private:
        void advance(uint32_t bytes)
        {
            m_offset += bytes;
            m_remaining -= std::min<uint64_t>(m_remaining, bytes);
            skipEmpty();
        }

        void skipEmpty()
        {
            while (m_index < m_count && m_offset >= m_segments[m_index].size)
            {
                ++m_index;
                m_offset = 0u;
            }
        }

        const GifSegment *m_segments;
        size_t m_count;
        size_t m_index = 0u;
        uint32_t m_offset = 0u;
        uint64_t m_remaining = 0u;
    };
}

void GS::processGIFPacketSegments(const GifSegment *segments, size_t count)
{
    if (count == 1u)
    {
        processGIFPacket(segments[0].data, segments[0].size);
        return;
    }

    uint64_t total = 0u;
    for (size_t i = 0; i < count; ++i)
        total += segments[i].size;
    if (total > 0xFFFFFFFFull)
        total = 0xFFFFFFFFull;
    const uint32_t sizeBytes = static_cast<uint32_t>(total);

    const GSStateHold stateHold;
    const GSStateHold::Lock lock(m_stateMutex);
    if (!segments || sizeBytes < 16 || !m_backend)
        return;
    const GSSubmissionHold hold;

    // The packet that tryProcessNativeImageUploadPacket takes as one native
    // upload: an A+D setup tag with the four transfer registers, then one
    // IMAGE tag whose data fills the rest of the packet.
    {
        constexpr uint32_t kHeadBytes = 16u + 4u * 16u + 16u;
        if (sizeBytes >= kHeadBytes + 16u)
        {
            uint64_t head[kHeadBytes / 8u];
            GifSegmentCursor peek(segments, count);
            peek.setRemaining(total);
            for (uint64_t &word : head)
                peek.read64(word);
            uint8_t headBytes[kHeadBytes];
            std::memcpy(headBytes, head, kHeadBytes);
            const uint64_t imageNloop = loadLE64(headBytes + 80u) & 0x7FFFull;
            if (static_cast<uint64_t>(kHeadBytes) + imageNloop * 16ull == total)
            {
                // The same checks as the contiguous path.
                const uint64_t setupTagLo = loadLE64(headBytes);
                const uint64_t setupTagHi = loadLE64(headBytes + 8u);
                uint32_t setupNreg = static_cast<uint32_t>((setupTagLo >> 60u) & 0xFu);
                if (setupNreg == 0u)
                    setupNreg = 16u;
                bool native = (setupTagLo & 0x7FFFu) == 4u &&
                              ((setupTagLo >> 58u) & 0x3u) == GIF_FMT_PACKED &&
                              setupNreg == 1u && (setupTagHi & 0xFull) == 0x0Eull;
                constexpr uint8_t expectedRegs[4] = {GS_REG_BITBLTBUF, GS_REG_TRXPOS, GS_REG_TRXREG, GS_REG_TRXDIR};
                uint64_t regs[4] = {};
                for (uint32_t i = 0; native && i < 4u; ++i)
                {
                    regs[i] = loadLE64(headBytes + 16u + i * 16u);
                    native = (loadLE64(headBytes + 24u + i * 16u) & 0xFFu) == expectedRegs[i];
                }
                const uint32_t rrw = static_cast<uint32_t>(regs[2] & 0xFFFull);
                const uint32_t rrh = static_cast<uint32_t>((regs[2] >> 32u) & 0xFFFull);
                native = native && (regs[3] & 0x3ull) == 0u && rrw != 0u && rrh != 0u &&
                         ((loadLE64(headBytes + 80u) >> 58u) & 0x3u) == GIF_FMT_IMAGE && imageNloop != 0u;
                if (native)
                {
                    writeRegisterUnlocked(GS_REG_BITBLTBUF, regs[0]);
                    writeRegisterUnlocked(GS_REG_TRXPOS, regs[1]);
                    writeRegisterUnlocked(GS_REG_TRXREG, regs[2]);
                    writeRegisterUnlocked(GS_REG_TRXDIR, regs[3]);
                    peek.forEachPiece(imageNloop * 16ull, [&](const uint8_t *data, uint32_t bytes)
                                      { processImageData(data, bytes); });
                    ++m_nativeImageUploadCount;
                    return;
                }
            }
        }
    }

    GifSegmentCursor cursor(segments, count);
    cursor.setRemaining(total);
    while (cursor.remaining() >= 16u)
    {
        uint64_t tagLo = 0, tagHi = 0;
        cursor.read64(tagLo);
        cursor.read64(tagHi);

        m_curQ = 1.0f;

        uint32_t nloop = static_cast<uint32_t>(tagLo & 0x7FFF);
        uint8_t flg = static_cast<uint8_t>((tagLo >> 58) & 0x3);
        uint32_t nreg = static_cast<uint32_t>((tagLo >> 60) & 0xF);
        if (nreg == 0)
            nreg = 16;

        recordGifTagDebugEventUnlocked(sizeBytes, nloop, flg, nreg);

        bool pre = ((tagLo >> 46) & 1) != 0;
        if (pre)
            writeRegisterUnlocked(GS_REG_PRIM, (tagLo >> 47) & 0x7FF);

        uint8_t regs[16];
        for (uint32_t i = 0; i < nreg; ++i)
            regs[i] = static_cast<uint8_t>((tagHi >> (i * 4)) & 0xF);

        if (flg == GIF_FMT_PACKED)
        {
            for (uint32_t loop = 0; loop < nloop; ++loop)
            {
                for (uint32_t r = 0; r < nreg; ++r)
                {
                    if (cursor.remaining() < 16u)
                        return;
                    uint64_t lo = 0, hi = 0;
                    cursor.read64(lo);
                    cursor.read64(hi);
                    writeRegisterPacked(regs[r], lo, hi);
                }
            }
        }
        else if (flg == GIF_FMT_REGLIST)
        {
            for (uint32_t loop = 0; loop < nloop; ++loop)
            {
                for (uint32_t r = 0; r < nreg; ++r)
                {
                    uint64_t value = 0;
                    if (!cursor.read64(value))
                        return;
                    writeRegisterUnlocked(regs[r], value);
                }
            }
            if ((nloop * nreg) & 1)
                cursor.skip(8u);
        }
        else if (flg == GIF_FMT_IMAGE)
        {
            const uint64_t imageBytes = std::min<uint64_t>(static_cast<uint64_t>(nloop) * 16u, cursor.remaining());
            cursor.forEachPiece(imageBytes, [&](const uint8_t *data, uint32_t bytes)
                                { processImageData(data, bytes); });
        }
    }
}

bool GS::processNativePackedGIFPacket(const uint8_t *data, uint32_t sizeBytes)
{
    std::lock_guard<std::recursive_mutex> lock(m_stateMutex);
    if (!data || sizeBytes < 16u || !m_backend)
        return false;

    if (!validatePackedGifPacket(data, sizeBytes))
        return false;

    const bool processed = visitPackedGifPacket(data, sizeBytes, [&](const PackedGifPacketTag &tag)
                                                {
        m_curQ = 1.0f;

        recordGifTagDebugEventUnlocked(sizeBytes, tag.nloop, GIF_FMT_PACKED, tag.nreg);

        const bool pre = ((tag.lo >> 46u) & 1u) != 0u;
        if (pre)
            writeRegisterUnlocked(GS_REG_PRIM, (tag.lo >> 47u) & 0x7FFu);

        uint32_t offset = tag.payloadOffset;
        for (uint32_t loop = 0u; loop < tag.nloop; ++loop)
        {
            for (uint32_t r = 0u; r < tag.nreg; ++r)
            {
                const uint64_t lo = loadLE64(data + offset);
                const uint64_t hi = loadLE64(data + offset + 8u);
                offset += 16u;
                writeRegisterPacked(tag.regs[r], lo, hi);
            }
        }

        return true; });

    if (!processed)
        return false;

    ++m_nativePackedGIFPacketCount;
    return true;
}

void GS::uploadImageNative(uint64_t bitbltbuf,
                           uint64_t trxpos,
                           uint64_t trxreg,
                           uint64_t trxdir,
                           const uint8_t *data,
                           uint32_t sizeBytes)
{
    const auto start = std::chrono::steady_clock::now();
    {
        std::lock_guard<std::recursive_mutex> lock(m_stateMutex);
        uploadImageNativeUnlocked(bitbltbuf, trxpos, trxreg, trxdir, data, sizeBytes);
    }
    g_gsUploadNativeNanos.fetch_add(
        static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                  std::chrono::steady_clock::now() - start)
                                  .count()),
        std::memory_order_relaxed);
    g_gsUploadNativeCount.fetch_add(1, std::memory_order_relaxed);
}

void GS::uploadImageNativeUnlocked(uint64_t bitbltbuf,
                                   uint64_t trxpos,
                                   uint64_t trxreg,
                                   uint64_t trxdir,
                                   const uint8_t *data,
                                   uint32_t sizeBytes)
{
    if (!data || sizeBytes == 0 || !m_backend)
        return;

    writeRegisterUnlocked(GS_REG_BITBLTBUF, bitbltbuf);
    writeRegisterUnlocked(GS_REG_TRXPOS, trxpos);
    writeRegisterUnlocked(GS_REG_TRXREG, trxreg);
    writeRegisterUnlocked(GS_REG_TRXDIR, trxdir);
    processImageData(data, sizeBytes);
    ++m_nativeImageUploadCount;
}

bool GS::tryProcessNativeImageUploadPacket(const uint8_t *data, uint32_t sizeBytes)
{
    constexpr uint32_t kSetupRegisters = 4u;
    constexpr uint32_t kPackedAdPayloadBytes = kSetupRegisters * 16u;
    constexpr uint64_t kPackedAdDescriptor = 0x0Eull;

    if (!data || sizeBytes < 16u + kPackedAdPayloadBytes + 16u)
        return false;

    const uint64_t setupTagLo = loadLE64(data);
    const uint64_t setupTagHi = loadLE64(data + 8u);
    const uint32_t setupNloop = static_cast<uint32_t>(setupTagLo & 0x7FFFu);
    const uint8_t setupFlg = static_cast<uint8_t>((setupTagLo >> 58u) & 0x3u);
    uint32_t setupNreg = static_cast<uint32_t>((setupTagLo >> 60u) & 0xFu);
    if (setupNreg == 0u)
        setupNreg = 16u;

    if (setupNloop != kSetupRegisters ||
        setupFlg != GIF_FMT_PACKED ||
        setupNreg != 1u ||
        (setupTagHi & 0xFull) != kPackedAdDescriptor)
    {
        return false;
    }

    uint64_t regs[kSetupRegisters] = {};
    uint32_t offset = 16u;
    constexpr uint8_t expectedRegs[kSetupRegisters] = {
        GS_REG_BITBLTBUF,
        GS_REG_TRXPOS,
        GS_REG_TRXREG,
        GS_REG_TRXDIR,
    };

    for (uint32_t i = 0; i < kSetupRegisters; ++i)
    {
        regs[i] = loadLE64(data + offset);
        const uint64_t reg = loadLE64(data + offset + 8u);
        if ((reg & 0xFFu) != expectedRegs[i])
            return false;
        offset += 16u;
    }

    const uint32_t trxdirMode = static_cast<uint32_t>(regs[3] & 0x3ull);
    const uint32_t rrw = static_cast<uint32_t>(regs[2] & 0xFFFull);
    const uint32_t rrh = static_cast<uint32_t>((regs[2] >> 32u) & 0xFFFull);
    if (trxdirMode != 0u || rrw == 0u || rrh == 0u)
        return false;

    if (offset + 16u > sizeBytes)
        return false;

    const uint64_t imageTagLo = loadLE64(data + offset);
    const uint8_t imageFlg = static_cast<uint8_t>((imageTagLo >> 58u) & 0x3u);
    const uint32_t imageNloop = static_cast<uint32_t>(imageTagLo & 0x7FFFu);
    if (imageFlg != GIF_FMT_IMAGE || imageNloop == 0u)
        return false;

    offset += 16u;
    const uint64_t imageBytes64 = static_cast<uint64_t>(imageNloop) * 16ull;
    if (imageBytes64 > 0xFFFFFFFFull)
        return false;
    const uint32_t imageBytes = static_cast<uint32_t>(imageBytes64);
    if (offset + imageBytes != sizeBytes)
        return false;

    uploadImageNativeUnlocked(regs[0], regs[1], regs[2], regs[3], data + offset, imageBytes);
    return true;
}

void GS::writeRegisterPacked(uint8_t regDesc, uint64_t lo, uint64_t hi)
{
    switch (regDesc)
    {
    case 0x00:
        writeRegisterUnlocked(GS_REG_PRIM, lo & 0x7FF);
        break;
    case 0x01:
        m_curR = static_cast<uint8_t>(lo & 0xFF);
        m_curG = static_cast<uint8_t>((lo >> 32) & 0xFF);
        m_curB = static_cast<uint8_t>(hi & 0xFF);
        m_curA = static_cast<uint8_t>((hi >> 32) & 0xFF);
        break;
    case 0x02:
    {
        uint32_t sBits = static_cast<uint32_t>(lo & 0xFFFFFFFF);
        uint32_t tBits = static_cast<uint32_t>((lo >> 32) & 0xFFFFFFFF);
        uint32_t qBits = static_cast<uint32_t>(hi & 0xFFFFFFFF);
        std::memcpy(&m_curS, &sBits, 4);
        std::memcpy(&m_curT, &tBits, 4);
        std::memcpy(&m_curQ, &qBits, 4);
        if (m_curQ == 0.0f)
            m_curQ = 1.0f;
        break;
    }
    case 0x03:
        m_curU = static_cast<uint16_t>(lo & 0x3FFFu);
        m_curV = static_cast<uint16_t>((lo >> 32) & 0x3FFFu);
        break;
    case 0x04:
    {
        uint16_t x = static_cast<uint16_t>(lo & 0xFFFF);
        uint16_t y = static_cast<uint16_t>((lo >> 32) & 0xFFFF);
        uint32_t z = static_cast<uint32_t>((hi >> 4) & 0xFFFFFF);
        uint8_t f = static_cast<uint8_t>((hi >> 36) & 0xFF);
        bool adk = ((hi >> 47) & 1) != 0;
        PS2_IF_AGRESSIVE_LOGS({
            const uint32_t debugIndex = s_debugGsPackedVertexCount.fetch_add(1, std::memory_order_relaxed);
            if (debugIndex < 64u)
            {
                RUNTIME_LOG("[gs:packed-xyzf] idx=" << debugIndex
                                                    << " x=" << x
                                                    << " y=" << y
                                                    << " z=0x" << std::hex << z
                                                    << std::dec
                                                    << " fog=" << static_cast<uint32_t>(f)
                                                    << " kick=" << static_cast<uint32_t>(!adk ? 1u : 0u)
                                                    << " prim=" << static_cast<uint32_t>(m_prim.type)
                                                    << std::endl);
            }
        });
        GSVertex &vtx = m_vtxQueue[m_vtxCount % kMaxVerts];
        vtx.x = static_cast<float>(x) / 16.0f;
        vtx.y = static_cast<float>(y) / 16.0f;
        vtx.z = static_cast<float>(z);
        vtx.r = m_curR;
        vtx.g = m_curG;
        vtx.b = m_curB;
        vtx.a = m_curA;
        vtx.q = m_curQ;
        vtx.s = m_curS;
        vtx.t = m_curT;
        vtx.u = m_curU;
        vtx.v = m_curV;
        vtx.fog = f;
        vertexKick(!adk);
        break;
    }
    case 0x05:
    {
        uint16_t x = static_cast<uint16_t>(lo & 0xFFFF);
        uint16_t y = static_cast<uint16_t>((lo >> 32) & 0xFFFF);
        uint32_t z = static_cast<uint32_t>(hi & 0xFFFFFFFF);
        bool adk = ((hi >> 47) & 1) != 0;
        PS2_IF_AGRESSIVE_LOGS({
            const uint32_t debugIndex = s_debugGsPackedVertexCount.fetch_add(1, std::memory_order_relaxed);
            if (debugIndex < 64u)
            {
                RUNTIME_LOG("[gs:packed-xyz] idx=" << debugIndex
                                                   << " x=" << x
                                                   << " y=" << y
                                                   << " z=0x" << std::hex << z
                                                   << std::dec
                                                   << " kick=" << static_cast<uint32_t>(!adk ? 1u : 0u)
                                                   << " prim=" << static_cast<uint32_t>(m_prim.type)
                                                   << std::endl);
            }
        });
        GSVertex &vtx = m_vtxQueue[m_vtxCount % kMaxVerts];
        vtx.x = static_cast<float>(x) / 16.0f;
        vtx.y = static_cast<float>(y) / 16.0f;
        vtx.z = static_cast<float>(z);
        vtx.r = m_curR;
        vtx.g = m_curG;
        vtx.b = m_curB;
        vtx.a = m_curA;
        vtx.q = m_curQ;
        vtx.s = m_curS;
        vtx.t = m_curT;
        vtx.u = m_curU;
        vtx.v = m_curV;
        vtx.fog = m_curFog;
        vertexKick(!adk);
        break;
    }
    case 0x0A:
        m_curFog = static_cast<uint8_t>((hi >> 36) & 0xFF);
        break;
    case 0x0C:
    {
        PS2_IF_AGRESSIVE_LOGS({
            const uint32_t debugIndex = s_debugGsPackedVertexCount.fetch_add(1, std::memory_order_relaxed);
            if (debugIndex < 64u)
            {
                RUNTIME_LOG("[gs:packed-xyzf3] idx=" << debugIndex
                                                     << " x=" << static_cast<uint32_t>(lo & 0xFFFFu)
                                                     << " y=" << static_cast<uint32_t>((lo >> 32) & 0xFFFFu)
                                                     << " kick=0"
                                                     << " prim=" << static_cast<uint32_t>(m_prim.type)
                                                     << std::endl);
            }
        });
        GSVertex &vtx = m_vtxQueue[m_vtxCount % kMaxVerts];
        vtx.x = static_cast<float>(lo & 0xFFFF) / 16.0f;
        vtx.y = static_cast<float>((lo >> 32) & 0xFFFF) / 16.0f;
        vtx.z = static_cast<float>((hi >> 4) & 0xFFFFFF);
        vtx.r = m_curR;
        vtx.g = m_curG;
        vtx.b = m_curB;
        vtx.a = m_curA;
        vtx.q = m_curQ;
        vtx.s = m_curS;
        vtx.t = m_curT;
        vtx.u = m_curU;
        vtx.v = m_curV;
        vtx.fog = static_cast<uint8_t>((hi >> 36) & 0xFF);
        vertexKick(false);
        break;
    }
    case 0x0D:
    {
        PS2_IF_AGRESSIVE_LOGS({
            const uint32_t debugIndex = s_debugGsPackedVertexCount.fetch_add(1, std::memory_order_relaxed);
            if (debugIndex < 64u)
            {
                RUNTIME_LOG("[gs:packed-xyz3] idx=" << debugIndex
                                                    << " x=" << static_cast<uint32_t>(lo & 0xFFFFu)
                                                    << " y=" << static_cast<uint32_t>((lo >> 32) & 0xFFFFu)
                                                    << " kick=0"
                                                    << " prim=" << static_cast<uint32_t>(m_prim.type)
                                                    << std::endl);
            }
        });
        GSVertex &vtx = m_vtxQueue[m_vtxCount % kMaxVerts];
        vtx.x = static_cast<float>(lo & 0xFFFF) / 16.0f;
        vtx.y = static_cast<float>((lo >> 32) & 0xFFFF) / 16.0f;
        vtx.z = static_cast<float>(hi & 0xFFFFFFFF);
        vtx.r = m_curR;
        vtx.g = m_curG;
        vtx.b = m_curB;
        vtx.a = m_curA;
        vtx.q = m_curQ;
        vtx.s = m_curS;
        vtx.t = m_curT;
        vtx.u = m_curU;
        vtx.v = m_curV;
        vtx.fog = m_curFog;
        vertexKick(false);
        break;
    }
    case 0x0E:
    {
        uint8_t addr = static_cast<uint8_t>(hi & 0xFF);
        writeRegisterUnlocked(addr, lo);
        break;
    }
    case 0x0F:
        break;
    default:
        writeRegisterUnlocked(regDesc, lo);
        break;
    }
}

void GS::writeRegister(uint8_t regAddr, uint64_t value)
{
    std::lock_guard<std::recursive_mutex> lock(m_stateMutex);
    writeRegisterUnlocked(regAddr, value);
}

void GS::writeRegisterUnlocked(uint8_t regAddr, uint64_t value)
{
    const bool stateRegister = isStateRegister(regAddr);
    if (g_compareState && m_debugHistoryPaused && (stateRegister || regAddr == GS_REG_PRIM) &&
        g_lastWrites.again(this, regAddr, value))
    {
        if (regAddr == GS_REG_PRIM)
            samePrimAgain();
        return;
    }

    const bool interestingReg =
        regAddr == GS_REG_PRIM ||
        regAddr == GS_REG_RGBAQ ||
        regAddr == GS_REG_ST ||
        regAddr == GS_REG_UV ||
        regAddr == GS_REG_XYZ2 ||
        regAddr == GS_REG_XYZ3 ||
        regAddr == GS_REG_XYZF2 ||
        regAddr == GS_REG_XYZF3 ||
        regAddr == GS_REG_TEX0_1 ||
        regAddr == GS_REG_TEX0_2 ||
        regAddr == GS_REG_TEX2_1 ||
        regAddr == GS_REG_TEX2_2 ||
        regAddr == GS_REG_TEXCLUT ||
        regAddr == GS_REG_TEXA ||
        regAddr == GS_REG_XYOFFSET_1 ||
        regAddr == GS_REG_XYOFFSET_2 ||
        regAddr == GS_REG_SCISSOR_1 ||
        regAddr == GS_REG_SCISSOR_2 ||
        regAddr == GS_REG_FRAME_1 ||
        regAddr == GS_REG_FRAME_2 ||
        regAddr == GS_REG_ALPHA_1 ||
        regAddr == GS_REG_ALPHA_2 ||
        regAddr == GS_REG_TEST_1 ||
        regAddr == GS_REG_TEST_2 ||
        regAddr == GS_REG_BITBLTBUF ||
        regAddr == GS_REG_TRXPOS ||
        regAddr == GS_REG_TRXREG ||
        regAddr == GS_REG_TRXDIR;

    PS2_IF_AGRESSIVE_LOGS({
        if (interestingReg)
        {
            const uint32_t debugIndex = s_debugGsRegisterCount.fetch_add(1, std::memory_order_relaxed);
            if (debugIndex < 128u)
            {
                RUNTIME_LOG("[gs:reg] idx=" << debugIndex
                                            << " reg=0x" << std::hex << static_cast<uint32_t>(regAddr)
                                            << " value=0x" << value
                                            << std::dec
                                            << std::endl);
            }
        }
    });

    const bool isCopyRelevantReg =
        regAddr == GS_REG_PRIM ||
        regAddr == GS_REG_TEX0_2 ||
        regAddr == GS_REG_TEX1_2 ||
        regAddr == GS_REG_ALPHA_2 ||
        regAddr == GS_REG_TEST_2 ||
        regAddr == GS_REG_PABE ||
        regAddr == GS_REG_FRAME_2 ||
        regAddr == GS_REG_XYOFFSET_2 ||
        regAddr == GS_REG_SCISSOR_2;
    PS2_IF_AGRESSIVE_LOGS({
        if (isCopyRelevantReg &&
            s_debugCopyRegCount.fetch_add(1u, std::memory_order_relaxed) < 64u)
        {
            RUNTIME_LOG("[gs:copy-reg] reg=0x"
                        << std::hex << static_cast<uint32_t>(regAddr)
                        << " value=0x" << value
                        << std::dec
                        << " primCtxt=" << static_cast<uint32_t>(m_prim.ctxt)
                        << " ctx0fbp=" << m_ctx[0].frame.fbp
                        << " ctx1fbp=" << m_ctx[1].frame.fbp
                        << std::endl);
        }
    });

    const Sent sentBefore = m_sent;
    if (!isVertexRegister(regAddr) && !(g_compareState && stateRegister))
        m_sent = Sent::Nothing;
    // Writes a part of the state. What was sent has it still if it was there.
    const auto change = [this](auto &field, auto &&write) {
        std::remove_reference_t<decltype(field)> before;
        std::memcpy(&before, &field, sizeof(before));
        write(field);
        if (std::memcmp(&before, &field, sizeof(before)) != 0)
            m_sent = Sent::Nothing;
    };
    const auto set = [this](auto &field, auto now) {
        if (field == now)
            return;
        field = now;
        m_sent = Sent::Nothing;
    };

    switch (regAddr)
    {
    case GS_REG_PRIM:
    {
        GSPrimReg before = m_prim;
        m_primRegister = decodePrimRegister(value);
        if (m_prmodecont)
        {
            m_prim = m_primRegister;
        }
        else
        {
            // PRIM always selects the primitive topology. With AC=0, all
            // rendering attributes remain sourced from PRMODE.
            m_prim.type = m_primRegister.type;
        }
        // The programs of VU1 write it before each strip, and a fan for each
        // triangle they clip. A strip's triangles and a fan's are drawn alike.
        if (sentBefore != Sent::Nothing && cornersOf(before.type) == cornersOf(m_prim.type))
        {
            before.type = m_prim.type;
            if (cornersOf(before.type) != 0u && std::memcmp(&before, &m_prim, sizeof(before)) == 0)
                m_sent = Sent::Primitive;
        }
        m_vtxCount = 0;
        m_vtxIndex = 0;
        break;
    }
    case GS_REG_RGBAQ:
    {
        m_curR = static_cast<uint8_t>(value & 0xFF);
        m_curG = static_cast<uint8_t>((value >> 8) & 0xFF);
        m_curB = static_cast<uint8_t>((value >> 16) & 0xFF);
        m_curA = static_cast<uint8_t>((value >> 24) & 0xFF);
        uint32_t qBits = static_cast<uint32_t>((value >> 32) & 0xFFFFFFFF);
        std::memcpy(&m_curQ, &qBits, 4);
        if (m_curQ == 0.0f)
            m_curQ = 1.0f;
        break;
    }
    case GS_REG_ST:
    {
        uint32_t sBits = static_cast<uint32_t>(value & 0xFFFFFFFF);
        uint32_t tBits = static_cast<uint32_t>((value >> 32) & 0xFFFFFFFF);
        std::memcpy(&m_curS, &sBits, 4);
        std::memcpy(&m_curT, &tBits, 4);
        break;
    }
    case GS_REG_UV:
    {
        m_curU = static_cast<uint16_t>(value & 0x3FFFu);
        m_curV = static_cast<uint16_t>((value >> 16) & 0x3FFFu);
        break;
    }
    case GS_REG_XYZF2:
    case GS_REG_XYZF3:
    {
        GSVertex &vtx = m_vtxQueue[m_vtxCount % kMaxVerts];
        vtx.x = static_cast<float>(value & 0xFFFF) / 16.0f;
        vtx.y = static_cast<float>((value >> 16) & 0xFFFF) / 16.0f;
        vtx.z = static_cast<double>((value >> 32) & 0xFFFFFF);
        vtx.fog = static_cast<uint8_t>((value >> 56) & 0xFF);
        vtx.r = m_curR;
        vtx.g = m_curG;
        vtx.b = m_curB;
        vtx.a = m_curA;
        vtx.q = m_curQ;
        vtx.s = m_curS;
        vtx.t = m_curT;
        vtx.u = m_curU;
        vtx.v = m_curV;
        vertexKick(regAddr == GS_REG_XYZF2);
        break;
    }
    case GS_REG_XYZ2:
    case GS_REG_XYZ3:
    {
        GSVertex &vtx = m_vtxQueue[m_vtxCount % kMaxVerts];
        vtx.x = static_cast<float>(value & 0xFFFF) / 16.0f;
        vtx.y = static_cast<float>((value >> 16) & 0xFFFF) / 16.0f;
        vtx.z = static_cast<double>((value >> 32) & 0xFFFFFFFF);
        vtx.r = m_curR;
        vtx.g = m_curG;
        vtx.b = m_curB;
        vtx.a = m_curA;
        vtx.q = m_curQ;
        vtx.s = m_curS;
        vtx.t = m_curT;
        vtx.u = m_curU;
        vtx.v = m_curV;
        vtx.fog = m_curFog;
        vertexKick(regAddr == GS_REG_XYZ2);
        break;
    }
    case GS_REG_TEX0_1:
    case GS_REG_TEX0_2:
    {
        int ci = (regAddr == GS_REG_TEX0_2) ? 1 : 0;
        change(m_ctx[ci].tex0, [&](GSTex0Reg &t) {
            t.tbp0 = static_cast<uint32_t>(value & 0x3FFF);
            t.tbw = static_cast<uint8_t>((value >> 14) & 0x3F);
            t.psm = static_cast<uint8_t>((value >> 20) & 0x3F);
            t.tw = static_cast<uint8_t>((value >> 26) & 0xF);
            t.th = static_cast<uint8_t>((value >> 30) & 0xF);
            t.tcc = static_cast<uint8_t>((value >> 34) & 0x1);
            t.tfx = static_cast<uint8_t>((value >> 35) & 0x3);
            t.cbp = static_cast<uint32_t>((value >> 37) & 0x3FFF);
            t.cpsm = static_cast<uint8_t>((value >> 51) & 0xF);
            t.csm = static_cast<uint8_t>((value >> 55) & 0x1);
            t.csa = static_cast<uint8_t>((value >> 56) & 0x1F);
            t.cld = static_cast<uint8_t>((value >> 61) & 0x7);
        });
        break;
    }
    case GS_REG_CLAMP_1:
    case GS_REG_CLAMP_2:
    {
        int ci = (regAddr == GS_REG_CLAMP_2) ? 1 : 0;
        set(m_ctx[ci].clamp, value);
        break;
    }
    case GS_REG_FOG:
        m_curFog = static_cast<uint8_t>((value >> 56) & 0xFF);
        break;
    case GS_REG_TEX1_1:
    case GS_REG_TEX1_2:
    {
        int ci = (regAddr == GS_REG_TEX1_2) ? 1 : 0;
        set(m_ctx[ci].tex1, value);
        break;
    }
    case GS_REG_TEX2_1:
    case GS_REG_TEX2_2:
    {
        int ci = (regAddr == GS_REG_TEX2_2) ? 1 : 0;
        change(m_ctx[ci].tex0, [&](GSTex0Reg &t) {
            t.psm = static_cast<uint8_t>((value >> 20) & 0x3F);
            t.cbp = static_cast<uint32_t>((value >> 37) & 0x3FFF);
            t.cpsm = static_cast<uint8_t>((value >> 51) & 0xF);
            t.csm = static_cast<uint8_t>((value >> 55) & 0x1);
            t.csa = static_cast<uint8_t>((value >> 56) & 0x1F);
            t.cld = static_cast<uint8_t>((value >> 61) & 0x7);
        });
        break;
    }
    case GS_REG_XYOFFSET_1:
    case GS_REG_XYOFFSET_2:
    {
        int ci = (regAddr == GS_REG_XYOFFSET_2) ? 1 : 0;
        change(m_ctx[ci].xyoffset, [&](GSXYOffsetReg &offset) {
            offset.ofx = static_cast<uint16_t>(value & 0xFFFF);
            offset.ofy = static_cast<uint16_t>((value >> 32) & 0xFFFF);
        });
        break;
    }
    case GS_REG_PRMODECONT:
    {
        m_prmodecont = (value & 1) != 0;
        const GSPrimType type = m_primRegister.type;
        change(m_prim, [&](GSPrimReg &prim) {
            prim = m_prmodecont ? m_primRegister : m_prmodeRegister;
            prim.type = type;
        });
        break;
    }
    case GS_REG_PRMODE:
    {
        m_prmodeRegister = decodePrimRegister(value);
        if (!m_prmodecont)
        {
            const GSPrimType type = m_primRegister.type;
            change(m_prim, [&](GSPrimReg &prim) {
                prim = m_prmodeRegister;
                prim.type = type;
            });
        }
        break;
    }
    case GS_REG_TEXCLUT:
        change(m_texclut, [&](GSTexClutReg &texclut) {
            texclut.cbw = static_cast<uint8_t>(value & 0x3Fu);
            texclut.cou = static_cast<uint8_t>((value >> 6) & 0x3Fu);
            texclut.cov = static_cast<uint16_t>((value >> 12) & 0x3FFu);
        });
        break;
    case GS_REG_SCISSOR_1:
    case GS_REG_SCISSOR_2:
    {
        int ci = (regAddr == GS_REG_SCISSOR_2) ? 1 : 0;
        change(m_ctx[ci].scissor, [&](GSScissorReg &scissor) {
            scissor.x0 = static_cast<uint16_t>(value & 0x7FF);
            scissor.x1 = static_cast<uint16_t>((value >> 16) & 0x7FF);
            scissor.y0 = static_cast<uint16_t>((value >> 32) & 0x7FF);
            scissor.y1 = static_cast<uint16_t>((value >> 48) & 0x7FF);
        });
        break;
    }
    case GS_REG_ALPHA_1:
    case GS_REG_ALPHA_2:
    {
        int ci = (regAddr == GS_REG_ALPHA_2) ? 1 : 0;
        set(m_ctx[ci].alpha, value);
        break;
    }
    case GS_REG_TEST_1:
    case GS_REG_TEST_2:
    {
        int ci = (regAddr == GS_REG_TEST_2) ? 1 : 0;
        set(m_ctx[ci].test, value);
        break;
    }
    case GS_REG_FRAME_1:
    case GS_REG_FRAME_2:
    {
        int ci = (regAddr == GS_REG_FRAME_2) ? 1 : 0;
        change(m_ctx[ci].frame, [&](GSFrameReg &frame) {
            frame.fbp = static_cast<uint32_t>(value & 0x1FF);
            frame.fbw = static_cast<uint32_t>((value >> 16) & 0x3F);
            frame.psm = static_cast<uint8_t>((value >> 24) & 0x3F);
            frame.fbmsk = static_cast<uint32_t>((value >> 32) & 0xFFFFFFFF);
        });
        break;
    }
    case GS_REG_ZBUF_1:
    case GS_REG_ZBUF_2:
    {
        int ci = (regAddr == GS_REG_ZBUF_2) ? 1 : 0;
        change(m_ctx[ci].zbuf, [&](GSZbufReg &zbuf) {
            zbuf.zbp = value & 0x1FF;
            zbuf.psm = ((value >> 24) & 0xF) | 0x30;
            zbuf.zmask = (value >> 32) & 1;
        });
        break;
    }
    case GS_REG_FBA_1:
    case GS_REG_FBA_2:
    {
        int ci = (regAddr == GS_REG_FBA_2) ? 1 : 0;
        set(m_ctx[ci].fba, value);
        break;
    }
    case GS_REG_BITBLTBUF:
    {
        m_bitbltbuf.sbp = static_cast<uint32_t>(value & 0x3FFF);
        m_bitbltbuf.sbw = static_cast<uint8_t>((value >> 16) & 0x3F);
        m_bitbltbuf.spsm = static_cast<uint8_t>((value >> 24) & 0x3F);
        m_bitbltbuf.dbp = static_cast<uint32_t>((value >> 32) & 0x3FFF);
        m_bitbltbuf.dbw = static_cast<uint8_t>((value >> 48) & 0x3F);
        m_bitbltbuf.dpsm = static_cast<uint8_t>((value >> 56) & 0x3F);
        break;
    }
    case GS_REG_TRXPOS:
    {
        m_trxpos.ssax = static_cast<uint16_t>(value & 0x7FF);
        m_trxpos.ssay = static_cast<uint16_t>((value >> 16) & 0x7FF);
        m_trxpos.dsax = static_cast<uint16_t>((value >> 32) & 0x7FF);
        m_trxpos.dsay = static_cast<uint16_t>((value >> 48) & 0x7FF);
        m_trxpos.dir = static_cast<uint8_t>((value >> 59) & 0x3);
        break;
    }
    case GS_REG_TRXREG:
    {
        m_trxreg.rrw = static_cast<uint16_t>(value & 0xFFF);
        m_trxreg.rrh = static_cast<uint16_t>((value >> 32) & 0xFFF);
        break;
    }
    case GS_REG_TRXDIR:
    {
        m_trxdir = static_cast<uint32_t>(value & 0x3);

        if (m_backend)
        {
            GSTransferCommand command{};
            command.bitbltbuf = m_bitbltbuf;
            command.trxpos = m_trxpos;
            command.trxreg = m_trxreg;
            command.direction = m_trxdir;
            m_backend->BeginTransfer(command);
        }
        recordTransferDebugEventUnlocked();
        break;
    }
    case GS_REG_HWREG:
    {
        uint8_t buf[8];
        std::memcpy(buf, &value, 8);
        processImageData(buf, 8);
        break;
    }
    case GS_REG_PABE:
        set(m_pabe, (value & 1u) != 0u);
        break;
    case GS_REG_FOGCOL:
        set(m_fogR, static_cast<uint8_t>(value & 0xFFu));
        set(m_fogG, static_cast<uint8_t>((value >> 8) & 0xFFu));
        set(m_fogB, static_cast<uint8_t>((value >> 16) & 0xFFu));
        break;
    case GS_REG_TEXFLUSH:
        if (m_backend)
            m_backend->TextureFlush();
        break;
    case GS_REG_SCANMSK:
        set(m_scanmsk, value);
        break;
    case GS_REG_DIMX:
        set(m_dimx, value);
        break;
    case GS_REG_DTHE:
        set(m_dthe, value);
        break;
    case GS_REG_COLCLAMP:
        set(m_colclamp, value);
        break;
    case GS_REG_MIPTBP1_1:
    case GS_REG_MIPTBP1_2:
    {
        const int ci = (regAddr == GS_REG_MIPTBP1_2) ? 1 : 0;
        set(m_ctx[ci].miptbp1, value);
        break;
    }
    case GS_REG_MIPTBP2_1:
    case GS_REG_MIPTBP2_2:
    {
        const int ci = (regAddr == GS_REG_MIPTBP2_2) ? 1 : 0;
        set(m_ctx[ci].miptbp2, value);
        break;
    }
    case GS_REG_TEXA:
    {
        change(m_texa, [&](GSTexaReg &texa) {
            texa.ta0 = static_cast<uint8_t>(value & 0xFFu);
            texa.aem = ((value >> 15) & 0x1u) != 0u;
            texa.ta1 = static_cast<uint8_t>((value >> 32) & 0xFFu);
        });
        PS2_IF_AGRESSIVE_LOGS({
            const uint32_t texaIndex = s_debugTexaWriteCount.fetch_add(1u, std::memory_order_relaxed);
            if (texaIndex < 24u)
            {
                RUNTIME_LOG("[gs:texa] idx=" << texaIndex
                                             << " value=0x" << std::hex << value
                                             << " ta0=0x" << ((value >> 0) & 0xFFu)
                                             << " aem=" << ((value >> 15) & 0x1u)
                                             << " ta1=0x" << ((value >> 32) & 0xFFu)
                                             << std::dec
                                             << std::endl);
            }
        });
        break;
    }
    case GS_REG_SIGNAL:
    {
        g_gsEventsUsed.store(true, std::memory_order_relaxed);
        if (m_privRegs)
        {
            uint32_t id = static_cast<uint32_t>(value & 0xFFFFFFFF);
            uint32_t mask = static_cast<uint32_t>(value >> 32);
            uint32_t lo = static_cast<uint32_t>(m_privRegs->siglblid & 0xFFFFFFFF);
            lo = (lo & ~mask) | (id & mask);
            m_privRegs->siglblid = (m_privRegs->siglblid & 0xFFFFFFFF00000000ULL) | lo;
            m_privRegs->csr.fetch_or(0x1);
        }
        break;
    }
    case GS_REG_FINISH:
    {
        g_gsEventsUsed.store(true, std::memory_order_relaxed);
        if (m_backend)
        {
            m_backend->Flush();
            m_backend->Sync(GSSyncReason::Finish);
        }
        if (m_privRegs)
            m_privRegs->csr.fetch_or(0x2);
        break;
    }
    case GS_REG_LABEL:
    {
        g_gsEventsUsed.store(true, std::memory_order_relaxed);
        if (m_privRegs)
        {
            uint32_t id = static_cast<uint32_t>(value & 0xFFFFFFFF);
            uint32_t mask = static_cast<uint32_t>(value >> 32);
            uint32_t hi = static_cast<uint32_t>(m_privRegs->siglblid >> 32);
            hi = (hi & ~mask) | (id & mask);
            m_privRegs->siglblid = (static_cast<uint64_t>(hi) << 32) | (m_privRegs->siglblid & 0xFFFFFFFF);
        }
        break;
    }
    case 0x59:
        if (m_privRegs)
            m_privRegs->dispfb1 = value;
        break;
    case 0x5a:
        if (m_privRegs)
            m_privRegs->display1 = value;
        break;
    case 0x5b:
        if (m_privRegs)
            m_privRegs->dispfb2 = value;
        break;
    case 0x5c:
        if (m_privRegs)
            m_privRegs->display2 = value;
        break;
    case 0x5f:
        if (m_privRegs)
            m_privRegs->bgcolor = value;
        break;
    default:
        break;
    }

    if (!m_debugHistoryPaused)
        recordRegisterDebugEventUnlocked(regAddr, value);
}

namespace
{
    // The drawing area is 2048 pixels wide and high. A sprite that starts
    // past its end and finishes inside it is taken to start on the other
    // side: DQ8 divides zero by zero for a texture that scrolls only up and
    // down, and the top bit of that X lands in Y. Without this the water's
    // textures are not drawn, and it shows what was in their memory before.
    void wrapSpriteCorner(GSPrimitiveBatch &batch)
    {
        constexpr float kWindow = 2048.0f;
        const GSXYOffsetReg &offset = batch.state.context.xyoffset;
        const float left = static_cast<float>(offset.ofx) / 16.0f;
        const float top = static_cast<float>(offset.ofy) / 16.0f;
        GSVertex &first = batch.vertices[0];
        const GSVertex &last = batch.vertices[1];
        if (first.x - left >= kWindow && last.x - left < kWindow)
            first.x -= kWindow;
        if (first.y - top >= kWindow && last.y - top < kWindow)
            first.y -= kWindow;
    }
}

void GS::vertexKick(bool drawing)
{
    ++m_vtxCount;
    ++m_vtxIndex;

    PS2_IF_AGRESSIVE_LOGS({
        const uint32_t debugIndex = s_debugGsVertexKickCount.fetch_add(1, std::memory_order_relaxed);
        if (debugIndex < 96u)
        {
            RUNTIME_LOG("[gs:kick] idx=" << debugIndex
                                         << " drawing=" << static_cast<uint32_t>(drawing ? 1u : 0u)
                                         << " prim=" << static_cast<uint32_t>(m_prim.type)
                                         << " vtxCount=" << m_vtxCount
                                         << std::endl);
        }
    });

    int needed = 0;
    switch (m_prim.type)
    {
    case GS_PRIM_POINT:
        needed = 1;
        break;
    case GS_PRIM_LINE:
        needed = 2;
        break;
    case GS_PRIM_LINESTRIP:
        needed = 2;
        break;
    case GS_PRIM_TRIANGLE:
        needed = 3;
        break;
    case GS_PRIM_TRISTRIP:
        needed = 3;
        break;
    case GS_PRIM_TRIFAN:
        needed = 3;
        break;
    case GS_PRIM_SPRITE:
        needed = 2;
        break;
    default:
        return;
    }

    if (m_vtxCount < needed)
        return;

    // Most triangles and lines: the state is that of the one before.
    const bool goesOn = m_sent == Sent::LastKick && m_prim.type == GS_PRIM_TRISTRIP;
    const bool sameState = m_sent != Sent::Nothing &&
                           (needed == 3 || m_prim.type == GS_PRIM_LINE || m_prim.type == GS_PRIM_LINESTRIP);
    if (m_sent == Sent::LastKick)
        m_sent = Sent::Primitive;
    if (drawing && m_backend && !(m_privRegs && drawsSuppressed(*m_privRegs)) && !skipDrawForFrameSkip())
    {
        if (sameState && m_backend->SubmitMore(m_vtxQueue, static_cast<uint32_t>(needed), goesOn))
        {
            if (m_privRegs)
                noteDisplayedBufferDraw(*m_privRegs, activeContext().frame.fbp);
        }
        else
        {
            GSPrimitiveBatch batch = buildDrawBatch(needed);
            if (m_prim.type == GS_PRIM_SPRITE)
                wrapSpriteCorner(batch);
            updatePreferredDisplaySourceForDraw(batch);
            if (m_privRegs)
                noteDisplayedBufferDraw(*m_privRegs, batch.state.context.frame.fbp);
            m_backend->Submit(batch);
        }
        m_sent = Sent::LastKick;
        recordDrawDebugEventUnlocked(needed);
    }

    switch (m_prim.type)
    {
    case GS_PRIM_LINE:
    case GS_PRIM_TRIANGLE:
    case GS_PRIM_SPRITE:
    case GS_PRIM_POINT:
        m_vtxCount = 0;
        break;
    case GS_PRIM_LINESTRIP:
        m_vtxQueue[0] = m_vtxQueue[1];
        m_vtxCount = 1;
        break;
    case GS_PRIM_TRISTRIP:
        m_vtxQueue[0] = m_vtxQueue[1];
        m_vtxQueue[1] = m_vtxQueue[2];
        m_vtxCount = 2;
        break;
    case GS_PRIM_TRIFAN:
        m_vtxQueue[1] = m_vtxQueue[2];
        m_vtxCount = 2;
        break;
    default:
        m_vtxCount = 0;
        break;
    }
}

namespace
{
    // The backend's vertex space, if it has any. Not a member: the recompiled
    // game knows the layout of GS.
    GSVertexSpaceBackend *vertexSpace(GSRasterBackend *backend)
    {
        // PS2X_VERTEX_SPACE=0: gathered here first, to compare.
        static const bool off = [] {
            const char *value = std::getenv("PS2X_VERTEX_SPACE");
            return value && std::strcmp(value, "0") == 0;
        }();
        static thread_local uint64_t serial = 0u;
        static thread_local GSRasterBackend *of = nullptr;
        static thread_local GSVertexSpaceBackend *space = nullptr;
        const uint64_t now = g_backendSerial.load(std::memory_order_acquire);
        if (serial != now || of != backend)
        {
            space = off ? nullptr : dynamic_cast<GSVertexSpaceBackend *>(backend);
            of = backend;
            serial = now;
        }
        return space;
    }

    // PS2X_PACKED_VERTICES=0: one register at a time, to compare.
    const bool g_verticesOneByOne = [] {
        const char *value = std::getenv("PS2X_PACKED_VERTICES");
        return value && std::strcmp(value, "0") == 0;
    }();

    inline float texturedQ(float q)
    {
        return q == 0.0f ? 1.0f : q;
    }

    // A vertex that came as texture, colour and position (with fog or not).
    template <bool Fogged>
    inline void writeVertex(GSVertex &vertex, const uint8_t *data, uint32_t uv, uint8_t fog)
    {
#if defined(__ARM_NEON) && defined(__aarch64__)
        static_assert(offsetof(GSVertex, y) == offsetof(GSVertex, x) + 4u && offsetof(GSVertex, a) == offsetof(GSVertex, r) + 3u &&
                      offsetof(GSVertex, t) == offsetof(GSVertex, s) + 4u && offsetof(GSVertex, v) == offsetof(GSVertex, u) + 2u);
        const float32x4_t texture = vld1q_f32(reinterpret_cast<const float *>(data));
        const uint32x4_t colour = vreinterpretq_u32_u8(vld1q_u8(data + 16u));
        const uint32x2_t position = vreinterpret_u32_u8(vld1_u8(data + 32u));
        const uint64_t hi = loadLE64(data + 40u);
        const uint8x8_t rgba = vmovn_u16(vcombine_u16(vmovn_u32(colour), vdup_n_u16(0u)));
        vst1_f32(&vertex.x, vcvt_n_f32_u32(vand_u32(position, vdup_n_u32(0xFFFFu)), 4));
        vst1_f32(&vertex.s, vget_low_f32(texture));
        vst1_lane_u32(reinterpret_cast<uint32_t *>(&vertex.r), vreinterpret_u32_u8(rgba), 0);
        vertex.q = texturedQ(vgetq_lane_f32(texture, 2));
#else
        const uint64_t lo = loadLE64(data + 32u), hi = loadLE64(data + 40u);
        float stq[3];
        std::memcpy(stq, data, sizeof(stq));
        vertex.x = static_cast<float>(static_cast<uint32_t>(lo & 0xFFFFu)) * (1.0f / 16.0f);
        vertex.y = static_cast<float>(static_cast<uint32_t>((lo >> 32u) & 0xFFFFu)) * (1.0f / 16.0f);
        vertex.r = data[16];
        vertex.g = data[20];
        vertex.b = data[24];
        vertex.a = data[28];
        vertex.s = stq[0];
        vertex.t = stq[1];
        vertex.q = texturedQ(stq[2]);
#endif
        vertex.z = static_cast<float>(static_cast<uint32_t>(Fogged ? (hi >> 4u) & 0xFFFFFFu : hi & 0xFFFFFFFFu));
        std::memcpy(&vertex.u, &uv, sizeof(uv));
        vertex.fog = Fogged ? static_cast<uint8_t>(hi >> 36u) : fog;
    }

    // Vertices one after the other, and which of them make primitives.
    enum class Shape
    {
        Strip, // of triangles or lines
        List,
        Fan,
    };
    template <Shape shape>
    struct VertexWriter
    {
        GSVertex *vertices;
        uint32_t *firsts;
        uint32_t base, corners;
        uint32_t held;       // written
        uint32_t start = 0u; // of the primitive under way
        uint32_t primitives = 0u;
        bool lastDrawn;

        // Where the next one goes. A triangle of a fan has the fan's first
        // vertex and the last one again.
        GSVertex &next()
        {
            if constexpr (shape == Shape::Fan)
            {
                if (held - start == 3u)
                {
                    vertices[held] = vertices[start];
                    vertices[held + 1u] = vertices[held - 1u];
                    start = held;
                    held += 2u;
                }
            }
            return vertices[held];
        }
        void done(bool drawn)
        {
            ++held;
            if (held - start < corners)
                return;
            lastDrawn = drawn;
            firsts[primitives] = base + start;
            primitives += drawn ? 1u : 0u;
            if constexpr (shape == Shape::Strip)
                ++start;
            else if constexpr (shape == Shape::List)
                start = held;
            else if (!drawn)
            {
                vertices[start + 1u] = vertices[start + 2u];
                --held;
            }
        }
        // Those the next vertex goes on from.
        uint32_t left(GSVertex *to) const
        {
            if (shape == Shape::Fan && held - start == 3u)
            {
                to[0] = vertices[start];
                to[1] = vertices[held - 1u];
                return 2u;
            }
            for (uint32_t i = start; i < held; ++i)
                to[i - start] = vertices[i];
            return held - start;
        }
        // `count` vertices of three quadwords. On a copy that no one else sees,
        // which stays in registers.
        template <bool Fogged>
        void write(const uint8_t *from, uint32_t count, uint32_t uv, uint8_t fog)
        {
            VertexWriter mine = *this;
            const uint8_t *const end = from + count * 48u;
            // Each vertex of a strip ends a primitive, but for the first ones.
            for (; from != end && (shape != Shape::Strip || mine.held - mine.start + 1u < mine.corners); from += 48u)
            {
#if defined(__GNUC__)
                __builtin_prefetch(from + 192u);
#endif
                writeVertex<Fogged>(mine.next(), from, uv, fog);
                mine.done((from[45] & 0x80u) == 0u);
            }
            if (shape == Shape::Strip && from != end)
            {
                GSVertex *to = mine.vertices + mine.held;
                uint32_t *first = mine.firsts + mine.primitives;
                uint32_t index = mine.base + mine.start;
                const uint32_t more = static_cast<uint32_t>(end - from) / 48u;
                uint32_t drawn;
                do
                {
#if defined(__GNUC__)
                    __builtin_prefetch(from + 192u);
                    __builtin_prefetch(to + 4, 1);
#endif
                    writeVertex<Fogged>(*to++, from, uv, fog);
                    drawn = (from[45] >> 7u) ^ 1u;
                    *first = index++;
                    first += drawn;
                    from += 48u;
                } while (from != end);
                mine.held += more;
                mine.start += more;
                mine.primitives = static_cast<uint32_t>(first - mine.firsts);
                mine.lastDrawn = drawn != 0u;
            }
            *this = mine;
        }
        // One after the last vertex of a primitive.
        uint32_t used() const { return primitives == 0u ? 0u : firsts[primitives - 1u] - base + corners; }
    };

}

// Whether packedVertices() can take a tag with these registers: vertices of
// triangles or lines, and nothing that has a say beyond them.
bool GS::takesPackedVertices(const uint8_t *regs, uint32_t nreg) const
{
    if (g_verticesOneByOne || !m_debugHistoryPaused || cornersOf(m_prim.type) == 0u)
        return false;
    for (uint32_t r = 0u; r < nreg; ++r)
        if (regs[r] == 0u || regs[r] > 5u)
            return false;
    return true;
}

// `count` quadwords of a PACKED tag, the first for regs[0]: the same as
// writeRegisterPacked() for each, but the primitives go to the backend together.
void GS::packedVertices(const uint8_t *data, uint32_t count, const uint8_t *regs, uint32_t nreg)
{
    if (GSVertexSpaceBackend *const space = vertexSpace(m_backend.get());
        space && !(m_privRegs && drawsSuppressed(*m_privRegs)) && !skipDrawForFrameSkip())
    {
        const uint32_t corners = cornersOf(m_prim.type);
        const uint32_t before = static_cast<uint32_t>(m_vtxCount);
        const bool fan = m_prim.type == GS_PRIM_TRIFAN;
        const bool usual = nreg == 3u && regs[0] == 2u && regs[1] == 1u && regs[2] >= 4u && count % 3u == 0u;
        const uint32_t most = usual ? count / 3u : count;
        const uint32_t room = before + most * (fan ? 3u : 1u);
        // Since the last primitive sent, a strip only goes on with new vertices.
        bool goesOn = m_sent == Sent::LastKick && m_prim.type == GS_PRIM_TRISTRIP && before == 2u;
        GSVertexSpace place;
        bool sameState = m_sent != Sent::Nothing && space->AskForSpace(nullptr, corners, room, most, place);
        bool found = sameState;
        if (!found)
        {
            goesOn = false;
            const GSPrimitiveBatch batch = buildDrawBatch(0);
            found = space->AskForSpace(&batch.state, corners, room, most, place);
        }
        if (found)
        {
            const auto write = [&]<Shape shape>() {
                VertexWriter<shape> out{place.vertices - (goesOn ? 2 : 0), place.firsts, place.base - (goesOn ? 2u : 0u),
                                        corners, before, 0u, 0u, m_sent == Sent::LastKick};
                if (!goesOn)
                    for (uint32_t i = 0u; i < before; ++i)
                        out.vertices[i] = m_vtxQueue[i];
                if (usual)
                {
                    const uint32_t uv = static_cast<uint32_t>(m_curU) | static_cast<uint32_t>(m_curV) << 16u;
                    const uint8_t fog = m_curFog;
                    if (regs[2] == 4u)
                        out.template write<true>(data, most, uv, fog);
                    else
                        out.template write<false>(data, most, uv, fog);
                    data += most * 48u;
                    // The last one leaves its texture and colour behind.
                    data -= 48u;
                    float stq[3];
                    std::memcpy(stq, data, sizeof(stq));
                    m_curS = stq[0];
                    m_curT = stq[1];
                    m_curQ = texturedQ(stq[2]);
                    m_curR = data[16];
                    m_curG = data[20];
                    m_curB = data[24];
                    m_curA = data[28];
                    m_vtxIndex += most;
                }
                else
                {
                    for (uint32_t i = 0u, r = 0u; i < count; ++i, data += 16u, r = r + 1u == nreg ? 0u : r + 1u)
                    {
                        const uint64_t lo = loadLE64(data), hi = loadLE64(data + 8u);
                        if (regs[r] < 4u)
                        {
                            writeRegisterPacked(regs[r], lo, hi);
                            continue;
                        }
                        const bool fogged = regs[r] == 4u;
                        GSVertex &vertex = out.next();
                        vertex.x = static_cast<float>(static_cast<uint32_t>(lo & 0xFFFFu)) * (1.0f / 16.0f);
                        vertex.y = static_cast<float>(static_cast<uint32_t>((lo >> 32u) & 0xFFFFu)) * (1.0f / 16.0f);
                        vertex.z = static_cast<float>(
                            static_cast<uint32_t>(fogged ? (hi >> 4u) & 0xFFFFFFu : hi & 0xFFFFFFFFu));
                        vertex.r = m_curR;
                        vertex.g = m_curG;
                        vertex.b = m_curB;
                        vertex.a = m_curA;
                        vertex.q = m_curQ;
                        vertex.s = m_curS;
                        vertex.t = m_curT;
                        vertex.u = m_curU;
                        vertex.v = m_curV;
                        vertex.fog = fogged ? static_cast<uint8_t>(hi >> 36u) : m_curFog;
                        ++m_vtxIndex;
                        out.done(((hi >> 47u) & 1u) == 0u);
                    }
                }
                m_vtxCount = static_cast<int>(out.left(m_vtxQueue));
                if (out.primitives != 0u)
                {
                    const uint32_t fbp = activeContext().frame.fbp;
                    if (!sameState && m_hasPreferredDisplaySource && fbp == m_preferredDisplayDestFbp)
                        m_hasPreferredDisplaySource = false;
                    if (m_privRegs)
                        noteDisplayedBufferDraw(*m_privRegs, fbp);
                    space->TakeSpace(out.used() - (goesOn ? 2u : 0u), out.primitives);
                    m_sent = out.lastDrawn ? Sent::LastKick : Sent::Primitive;
                }
                else if (m_sent == Sent::LastKick && !out.lastDrawn)
                    m_sent = Sent::Primitive;
            };
            if (fan)
                write.template operator()<Shape::Fan>();
            else if (m_prim.type == GS_PRIM_TRISTRIP || m_prim.type == GS_PRIM_LINESTRIP)
                write.template operator()<Shape::Strip>();
            else
                write.template operator()<Shape::List>();
            return;
        }
    }

    packedVerticesApart(data, count, regs, nreg);
}

// Gathered here before they go to the backend.
[[gnu::noinline]] void GS::packedVerticesApart(const uint8_t *data, uint32_t count, const uint8_t *regs, uint32_t nreg)
{
    constexpr uint32_t kMost = 96u;
    // Not set to anything first: that took longer than most packets, which
    // hold five vertices.
    static_assert(std::is_trivially_copyable_v<GSVertex>);
    alignas(GSVertex) std::byte storage[(kMost + 2u) * sizeof(GSVertex)];
    GSVertex *const vertices = reinterpret_cast<GSVertex *>(storage);
    uint32_t firsts[kMost];
    const uint32_t corners = cornersOf(m_prim.type);
    const bool strip = m_prim.type == GS_PRIM_TRISTRIP || m_prim.type == GS_PRIM_LINESTRIP;
    const bool fan = m_prim.type == GS_PRIM_TRIFAN;

    // Those of the primitive under way.
    uint32_t held = static_cast<uint32_t>(m_vtxCount);
    for (uint32_t i = 0u; i < held; ++i)
        vertices[i] = m_vtxQueue[i];
    uint32_t start = 0u; // of the primitive under way
    uint32_t primitives = 0u;
    bool lastDrawn = m_sent == Sent::LastKick;
    bool goesOn = lastDrawn && m_prim.type == GS_PRIM_TRISTRIP && held == 2u;

    const auto send = [&] {
        if (primitives != 0u)
            sendPrimitives(vertices, firsts[primitives - 1u] + corners, firsts, primitives, corners,
                           goesOn && firsts[0] == 0u);
        const uint32_t left = held - start;
        for (uint32_t i = 0u; i < left; ++i)
            vertices[i] = vertices[start + i];
        // What was sent last is where the next one goes on.
        goesOn = lastDrawn && m_sent == Sent::LastKick && m_prim.type == GS_PRIM_TRISTRIP;
        held = left;
        start = primitives = 0u;
    };

    const auto place = [](GSVertex &vertex, uint64_t lo, uint64_t hi, bool fogged) {
        vertex.x = static_cast<float>(static_cast<uint32_t>(lo & 0xFFFFu)) * (1.0f / 16.0f);
        vertex.y = static_cast<float>(static_cast<uint32_t>((lo >> 32u) & 0xFFFFu)) * (1.0f / 16.0f);
        vertex.z = static_cast<float>(static_cast<uint32_t>(fogged ? (hi >> 4u) & 0xFFFFFFu : hi & 0xFFFFFFFFu));
    };
    // The vertex vertices[held] is whole.
    const auto finish = [&](uint64_t hi) {
        ++held;
        if (held - start < corners)
            return;
        lastDrawn = ((hi >> 47u) & 1u) == 0u;
        if (lastDrawn)
            firsts[primitives++] = start;
        if (fan)
        {
            // The next one has the first vertex and the last one again.
            if (lastDrawn)
            {
                vertices[held] = vertices[start];
                vertices[held + 1u] = vertices[held - 1u];
                start = held;
                held += 2u;
            }
            else
            {
                vertices[start + 1u] = vertices[start + 2u];
                --held;
            }
        }
        else
        {
            start += strip ? 1u : corners;
        }
        if (held >= kMost)
            send();
    };
    const auto kick = [&](uint64_t lo, uint64_t hi, bool fogged) {
        GSVertex &vertex = vertices[held];
        place(vertex, lo, hi, fogged);
        vertex.r = m_curR;
        vertex.g = m_curG;
        vertex.b = m_curB;
        vertex.a = m_curA;
        vertex.q = m_curQ;
        vertex.s = m_curS;
        vertex.t = m_curT;
        vertex.u = m_curU;
        vertex.v = m_curV;
        vertex.fog = fogged ? static_cast<uint8_t>(hi >> 36u) : m_curFog;
        ++m_vtxIndex;
        finish(hi);
    };

    const auto colour = [&](uint64_t lo, uint64_t hi) {
        m_curR = static_cast<uint8_t>(lo);
        m_curG = static_cast<uint8_t>(lo >> 32u);
        m_curB = static_cast<uint8_t>(hi);
        m_curA = static_cast<uint8_t>(hi >> 32u);
    };
    const auto texture = [&](const uint8_t *from) {
        float stq[3];
        std::memcpy(stq, from, sizeof(stq));
        m_curS = stq[0];
        m_curT = stq[1];
        m_curQ = stq[2] == 0.0f ? 1.0f : stq[2];
    };

    // Nearly all of the 3D comes as texture, colour and position.
    if (nreg == 3u && regs[0] == 2u && regs[1] == 1u && (regs[2] == 4u || regs[2] == 5u))
    {
        const bool fogged = regs[2] == 4u;
        const uint16_t u = m_curU, v = m_curV;
        const uint8_t fog = m_curFog;
        m_vtxIndex += count / 3u;
        // The last one leaves its texture and colour behind for what comes next.
        for (; count >= 6u; count -= 3u, data += 48u)
        {
            GSVertex &vertex = vertices[held];
            float stq[3];
            std::memcpy(stq, data, sizeof(stq));
            const uint64_t redGreen = loadLE64(data + 16u), blueAlpha = loadLE64(data + 24u);
            const uint64_t lo = loadLE64(data + 32u), hi = loadLE64(data + 40u);
            place(vertex, lo, hi, fogged);
            vertex.r = static_cast<uint8_t>(redGreen);
            vertex.g = static_cast<uint8_t>(redGreen >> 32u);
            vertex.b = static_cast<uint8_t>(blueAlpha);
            vertex.a = static_cast<uint8_t>(blueAlpha >> 32u);
            vertex.q = stq[2] == 0.0f ? 1.0f : stq[2];
            vertex.s = stq[0];
            vertex.t = stq[1];
            vertex.u = u;
            vertex.v = v;
            vertex.fog = fogged ? static_cast<uint8_t>(hi >> 36u) : fog;
            finish(hi);
        }
        for (; count >= 3u; count -= 3u, data += 48u)
        {
            texture(data);
            colour(loadLE64(data + 16u), loadLE64(data + 24u));
            --m_vtxIndex; // counted above
            kick(loadLE64(data + 32u), loadLE64(data + 40u), fogged);
        }
    }
    for (uint32_t i = 0u, r = 0u; i < count; ++i, data += 16u, r = r + 1u == nreg ? 0u : r + 1u)
    {
        const uint64_t lo = loadLE64(data), hi = loadLE64(data + 8u);
        switch (regs[r])
        {
        case 1u:
            colour(lo, hi);
            break;
        case 2u:
            texture(data);
            break;
        case 3u:
            m_curU = static_cast<uint16_t>(lo & 0x3FFFu);
            m_curV = static_cast<uint16_t>((lo >> 32u) & 0x3FFFu);
            break;
        default:
            kick(lo, hi, regs[r] == 4u);
            break;
        }
    }

    send();
    for (uint32_t i = 0u; i < held; ++i)
        m_vtxQueue[i] = vertices[i];
    m_vtxCount = static_cast<int>(held);
    if (m_sent == Sent::LastKick && !lastDrawn)
        m_sent = Sent::Primitive;
}

// Primitives of the current state, in order: the ones vertexKick() would send.
void GS::sendPrimitives(const GSVertex *vertices, uint32_t vertexCount, const uint32_t *firsts, uint32_t count,
                        uint32_t corners, bool goesOn)
{
    if ((m_privRegs && drawsSuppressed(*m_privRegs)) || skipDrawForFrameSkip())
    {
        if (m_sent == Sent::LastKick)
            m_sent = Sent::Primitive;
        return;
    }
    if (m_privRegs)
        noteDisplayedBufferDraw(*m_privRegs, activeContext().frame.fbp);
    if (m_sent != Sent::Nothing &&
        m_backend->SubmitMore(GSVertexGroup{vertices, vertexCount, firsts, count, corners, goesOn}))
    {
        m_sent = Sent::LastKick;
        return;
    }
    // The first with its state, and the rest go after it.
    uint32_t next = 0u, refused = 0u;
    while (next < count)
    {
        for (uint32_t i = 0u; i < corners; ++i)
            m_vtxQueue[i] = vertices[firsts[next] + i];
        const GSPrimitiveBatch batch = buildDrawBatch(static_cast<int>(corners));
        updatePreferredDisplaySourceForDraw(batch);
        m_backend->Submit(batch);
        ++next;
        // Once can be that the queue handed that one over; twice, that the
        // backend takes them one by one.
        if (next == count || refused == 2u)
            continue;
        const uint32_t from = firsts[next];
        const bool follows = m_prim.type == GS_PRIM_TRISTRIP && from == firsts[next - 1u] + 1u;
        uint32_t rest[96];
        for (uint32_t i = next; i < count; ++i)
            rest[i - next] = firsts[i] - from;
        if (m_backend->SubmitMore(GSVertexGroup{vertices + from, vertexCount - from, rest, count - next, corners, follows}))
            break;
        ++refused;
    }
    m_sent = Sent::LastKick;
}

void GS::processImageData(const uint8_t *data, uint32_t sizeBytes)
{
    if (m_backend)
        m_backend->UploadImage(data, sizeBytes);
}


bool GS::clearFramebufferContext(uint32_t contextIndex, uint32_t rgba)
{
    std::lock_guard<std::recursive_mutex> lock(m_stateMutex);
    return m_backend && m_backend->ClearFramebuffer(m_ctx[(contextIndex != 0u) ? 1 : 0], rgba);
}

bool GS::clearActiveFramebuffer(uint32_t rgba)
{
    std::lock_guard<std::recursive_mutex> lock(m_stateMutex);
    return m_backend && m_backend->ClearFramebuffer(activeContext(), rgba);
}

uint32_t GS::consumeLocalToHostBytes(uint8_t *dst, uint32_t maxBytes)
{
    std::lock_guard<std::recursive_mutex> lock(m_stateMutex);
    return m_backend ? m_backend->ConsumeLocalToHostBytes(dst, maxBytes) : 0u;
}

void GS::setRasterBackend(std::unique_ptr<GSRasterBackend> backend)
{
    if (!backend)
        backend = std::make_unique<GSCpuBackend>();

    std::lock_guard<std::recursive_mutex> lock(m_stateMutex);
    std::lock_guard<std::mutex> backendLock(m_backendLifetimeMutex);
    m_sent = Sent::Nothing;
    if (m_backend)
    {
        m_backend->Flush();
        m_backend->Sync(GSSyncReason::Reset);

        // The external 4 MiB GS allocation is the backend hand-off format.
        // This keeps hot backend replacement deterministic even when a future
        // GPU backend keeps a private/mirrored local-memory representation.
        if (m_localMemoryStorage && m_localMemorySize != 0u)
        {
            std::vector<uint8_t> localMemory;
            m_backend->SnapshotVram(localMemory);
            const size_t bytes = std::min<size_t>(localMemory.size(), m_localMemorySize);
            if (bytes != 0u)
                std::memcpy(m_localMemoryStorage, localMemory.data(), bytes);
        }
    }

    m_backend = std::move(backend);
    g_backendSerial.fetch_add(1u, std::memory_order_relaxed);
    m_backend->Initialize(m_localMemoryStorage, m_localMemorySize);
}

uint32_t GS::ReadVram(uint32_t psm, uint32_t base, uint32_t bw, uint32_t x, uint32_t y) const
{
    std::lock_guard<std::recursive_mutex> lock(m_stateMutex);
    return m_backend ? m_backend->ReadVram(psm, base, bw, x, y) : 0u;
}

void GS::WriteVram(uint32_t psm, uint32_t base, uint32_t bw, uint32_t x, uint32_t y, uint32_t value)
{
    std::lock_guard<std::recursive_mutex> lock(m_stateMutex);
    if (m_backend)
        m_backend->WriteVram(psm, base, bw, x, y, value);
}

GSPrimitiveBatch GS::buildDrawBatch(int vertexCount) const
{
    GSPrimitiveBatch batch{};
    batch.vertexCount = static_cast<uint8_t>(std::min(vertexCount, 3));
    for (int i = 0; i < batch.vertexCount; ++i)
        batch.vertices[static_cast<size_t>(i)] = m_vtxQueue[i];
    batch.state.context = m_ctx[m_prim.ctxt ? 1 : 0];
    batch.state.prim = m_prim;
    batch.state.texa = m_texa;
    batch.state.texclut = m_texclut;
    batch.state.pabe = m_pabe;
    batch.state.scanmsk = m_scanmsk;
    batch.state.dimx = m_dimx;
    batch.state.dthe = m_dthe;
    batch.state.colclamp = m_colclamp;
    batch.state.fogR = m_fogR;
    batch.state.fogG = m_fogG;
    batch.state.fogB = m_fogB;
    batch.state.textureWidth = static_cast<uint16_t>(1u << std::min<uint32_t>(batch.state.context.tex0.tw, 10u));
    batch.state.textureHeight = static_cast<uint16_t>(1u << std::min<uint32_t>(batch.state.context.tex0.th, 10u));
    const uint64_t tex1 = batch.state.context.tex1;
    const uint8_t mmag = static_cast<uint8_t>((tex1 >> 5u) & 0x1u);
    const uint8_t mmin = static_cast<uint8_t>((tex1 >> 6u) & 0x7u);
    batch.state.linearFilter = mmag != 0u || mmin == 1u || (mmin & 0x4u) != 0u;
    return batch;
}

void GS::updatePreferredDisplaySourceForDraw(const GSPrimitiveBatch &batch)
{
    const GSDrawState &state = batch.state;
    const GSContext &ctx = state.context;
    if (m_hasPreferredDisplaySource && ctx.frame.fbp == m_preferredDisplayDestFbp)
        m_hasPreferredDisplaySource = false;
    if (state.prim.type != GS_PRIM_SPRITE || batch.vertexCount < 2u)
        return;

    const GSVertex &v0 = batch.vertices[0];
    const GSVertex &v1 = batch.vertices[1];
    int x0 = static_cast<int>(v0.x) - (ctx.xyoffset.ofx >> 4);
    int y0 = static_cast<int>(v0.y) - (ctx.xyoffset.ofy >> 4);
    int x1 = static_cast<int>(v1.x) - (ctx.xyoffset.ofx >> 4);
    int y1 = static_cast<int>(v1.y) - (ctx.xyoffset.ofy >> 4);
    if (x0 > x1) std::swap(x0, x1);
    if (y0 > y1) std::swap(y0, y1);
    const int xEnd = x0 + std::max(1, x1 - x0) - 1;
    const int yEnd = y0 + std::max(1, y1 - y0) - 1;
    const uint8_t alphaMode = static_cast<uint8_t>(ctx.alpha & 0xFFu);
    const uint8_t alphaFix = static_cast<uint8_t>((ctx.alpha >> 32u) & 0xFFu);
    const bool displayCopy = state.prim.tme && state.prim.abe && state.prim.fst && state.prim.ctxt &&
                             ctx.frame.fbp != ctx.tex0.tbp0 && alphaMode == 0x64u &&
                             (alphaFix == 0x60u || alphaFix == 0x80u) &&
                             x0 <= 0 && y0 <= 0 && xEnd >= 639 && yEnd >= 447;
    if (displayCopy)
    {
        m_preferredDisplaySourceFrame = {ctx.tex0.tbp0, ctx.tex0.tbw, ctx.tex0.psm, 0u};
        m_preferredDisplayDestFbp = ctx.frame.fbp;
        m_hasPreferredDisplaySource = true;
    }
}

bool GS::skipDrawForFrameSkip()
{
    ps2x::FrameSkipper &skipper = ps2x::frameSkipper();
    const int wanted = ps2x::hostOptions().frameSkip.load(std::memory_order_relaxed);
    if (!skipper.enabled(wanted) || !m_privRegs)
        return false;
    const GSRegisters &regs = *m_privRegs;
    const uint32_t fbp = activeContext().frame.fbp;
    const uint64_t pmode = regs.pmode;
    const bool toDisplay = (((pmode & 1u) != 0u) && fbp == static_cast<uint32_t>(regs.dispfb1 & 0x1FFu)) ||
                           (((pmode & 2u) != 0u) && fbp == static_cast<uint32_t>(regs.dispfb2 & 0x1FFu));
    return skipper.draw(toDisplay, wanted, regs.vsyncTick.load(std::memory_order_relaxed),
                        ps2x::videoFieldRate().periodMicroseconds, &std::chrono::steady_clock::now);
}

uint64_t gsDisplayFrameCount()
{
    return g_displayFrames.load(std::memory_order_relaxed);
}
