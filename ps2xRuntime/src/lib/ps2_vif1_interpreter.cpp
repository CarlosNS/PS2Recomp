// Based on Blackline Interactive implementation
#include "runtime/gs/gs_kept_upload.h"
#include "runtime/ps2_memory.h"
#include "vu/ps2_vu1_static.h"
#include <algorithm>
#include <cstring>
#if defined(__aarch64__)
#include <arm_neon.h>
#endif

enum VIFCmd : uint8_t
{
    VIF_NOP = 0x00,
    VIF_STCYCL = 0x01,
    VIF_OFFSET = 0x02,
    VIF_BASE = 0x03,
    VIF_ITOP = 0x04,
    VIF_STMOD = 0x05,
    VIF_MSKPATH3 = 0x06,
    VIF_MARK = 0x07,
    VIF_FLUSHE = 0x10,
    VIF_FLUSH = 0x11,
    VIF_FLUSHA = 0x13,
    VIF_MSCAL = 0x14,
    VIF_MSCALF = 0x15,
    VIF_MSCNT = 0x17,
    VIF_STMASK = 0x20,
    VIF_STROW = 0x30,
    VIF_STCOL = 0x31,
    VIF_MPG = 0x4A,
    VIF_DIRECT = 0x50,
    VIF_DIRECTHL = 0x51,
};

namespace
{
    constexpr uint8_t kGifFmtImage = 2u;

    // Asks for the data that comes next while there is something else to do: it
    // was written by another core, in memory not touched since the last picture.
    // Past the end of the data it is harmless.
    template <uint32_t Lines>
    inline void prefetchAhead(const uint8_t *from)
    {
        for (uint32_t line = 0; line < Lines; ++line)
            __builtin_prefetch(from + line * 64u);
    }

    uint32_t gifImageQwcFromTag(const uint8_t *data, uint32_t sizeBytes)
    {
        if (!data || sizeBytes < 16u)
            return 0u;

        uint64_t tagLo = 0u;
        std::memcpy(&tagLo, data, sizeof(tagLo));
        const uint8_t flg = static_cast<uint8_t>((tagLo >> 58) & 0x3u);
        if (flg != kGifFmtImage)
            return 0u;

        return static_cast<uint32_t>(tagLo & 0x7FFFu);
    }

    // One UNPACK vector of format (VL, components) from src into the four
    // lanes at dst: what the generic loop writes with no mask, no row
    // addition and every source vector read. Lanes past the components keep
    // their old value; a single component fills all four.
    template <uint32_t VL, uint32_t Components>
    inline void unpackVector(uint8_t *dst, const uint8_t *src, bool zeroExtend)
    {
        uint32_t lanes[4];
        if constexpr (VL == 3u)
        {
            // V4-5: packed colour in one 16-bit value.
            uint16_t packed;
            std::memcpy(&packed, src, sizeof(packed));
            lanes[0] = packed & 0x1Fu;
            lanes[1] = (packed >> 5) & 0x1Fu;
            lanes[2] = (packed >> 10) & 0x1Fu;
            lanes[3] = (packed >> 15) & 0x01u;
            std::memcpy(dst, lanes, sizeof(lanes));
            return;
        }
        else if constexpr (VL == 0u && Components > 1u)
        {
            std::memcpy(dst, src, Components * 4u);
            return;
        }
        else
        {
            const auto component = [&](uint32_t c) -> uint32_t {
                if constexpr (VL == 0u)
                {
                    uint32_t v;
                    std::memcpy(&v, src + c * 4u, 4u);
                    return v;
                }
                else if constexpr (VL == 1u)
                {
                    uint16_t raw;
                    std::memcpy(&raw, src + c * 2u, 2u);
                    return zeroExtend ? raw : static_cast<uint32_t>(static_cast<int32_t>(static_cast<int16_t>(raw)));
                }
                else
                {
                    const uint8_t raw = src[c];
                    return zeroExtend ? raw : static_cast<uint32_t>(static_cast<int32_t>(static_cast<int8_t>(raw)));
                }
            };
            if constexpr (Components == 1u)
            {
                const uint32_t v = component(0u);
                lanes[0] = lanes[1] = lanes[2] = lanes[3] = v;
                std::memcpy(dst, lanes, sizeof(lanes));
            }
            else
            {
                for (uint32_t c = 0; c < Components; ++c)
                    lanes[c] = component(c);
                std::memcpy(dst, lanes, Components * 4u);
            }
        }
    }

#if defined(__aarch64__)
    // unpackVector() for the 8 and 16 bit formats. Reads eight bytes, whatever
    // the vector's size.
    template <uint32_t VL, uint32_t Components, bool ZeroExtend>
    inline void unpackWide(uint8_t *dst, const uint8_t *src)
    {
        static_assert(VL == 1u || VL == 2u);
        uint16x8_t halves;
        if constexpr (VL == 1u)
            halves = vcombine_u16(vreinterpret_u16_u8(vld1_u8(src)), vdup_n_u16(0u));
        else if constexpr (ZeroExtend)
            halves = vmovl_u8(vld1_u8(src));
        else
            halves = vreinterpretq_u16_s16(vmovl_s8(vreinterpret_s8_u8(vld1_u8(src))));
        uint32x4_t lanes;
        if constexpr (ZeroExtend)
            lanes = vmovl_u16(vget_low_u16(halves));
        else
            lanes = vreinterpretq_u32_s32(vmovl_s16(vreinterpret_s16_u16(vget_low_u16(halves))));
        if constexpr (Components == 1u)
            lanes = vdupq_laneq_u32(lanes, 0);
        if constexpr (Components == 2u || Components == 3u)
            vst1_u8(dst, vreinterpret_u8_u32(vget_low_u32(lanes)));
        else
            vst1q_u8(dst, vreinterpretq_u8_u32(lanes));
        if constexpr (Components == 3u)
            vst1q_lane_u32(reinterpret_cast<uint32_t *>(dst + 8u), lanes, 2);
    }
#endif

    // A whole plain UNPACK (cl >= wl: every write reads a source vector).
    template <uint32_t VL, uint32_t Components, bool ZeroExtend>
    void unpackRun(uint8_t *vu1Data, const uint8_t *src, uint32_t bytesPerVector, uint32_t count,
                   uint32_t vuAddr, uint32_t cl, uint32_t wl)
    {
        constexpr bool zeroExtend = ZeroExtend;
        if (wl == 1u && vuAddr + (count - 1u) * cl <= 0x3FFu)
        {
            // One write a cycle and no way round the end of the memory: all of
            // DQ8's.
            constexpr uint32_t kBytes = VL == 3u ? 2u : Components * (4u >> VL);
            uint8_t *dst = vu1Data + vuAddr * 16u;
            const uint32_t step = cl * 16u;
#if defined(__aarch64__)
            if constexpr (VL == 1u || VL == 2u)
            {
                // The last vectors have fewer than eight bytes from them on.
                constexpr uint32_t kLast = (8u - 1u) / kBytes;
                for (; count > kLast; --count, src += kBytes, dst += step)
                    unpackWide<VL, Components, ZeroExtend>(dst, src);
            }
#endif
            for (; count != 0u; --count, src += kBytes, dst += step)
                unpackVector<VL, Components>(dst, src, zeroExtend);
            return;
        }
        uint32_t cyclePos = 0u, blockBase = vuAddr;
        for (uint32_t i = 0; i < count; ++i, src += bytesPerVector)
        {
            const uint32_t destVec = (blockBase + cyclePos) & 0x3FFu;
            unpackVector<VL, Components>(vu1Data + destVec * 16u, src, zeroExtend);
            if (++cyclePos == wl)
            {
                cyclePos = 0u;
                blockBase += cl;
            }
        }
    }

    using UnpackRunFn = void (*)(uint8_t *, const uint8_t *, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t);

    // Indexed by the UNPACK's zero extension, vn and vl; null where the generic
    // loop has to run (V2-5, V3-5 and V1-5 are not decoded there either).
    constexpr UnpackRunFn kUnpackRuns[2][16] = {
        {
            unpackRun<0u, 1u, false>, unpackRun<1u, 1u, false>, unpackRun<2u, 1u, false>, nullptr,
            unpackRun<0u, 2u, false>, unpackRun<1u, 2u, false>, unpackRun<2u, 2u, false>, nullptr,
            unpackRun<0u, 3u, false>, unpackRun<1u, 3u, false>, unpackRun<2u, 3u, false>, nullptr,
            unpackRun<0u, 4u, false>, unpackRun<1u, 4u, false>, unpackRun<2u, 4u, false>, unpackRun<3u, 4u, false>,
        },
        {
            unpackRun<0u, 1u, true>, unpackRun<1u, 1u, true>, unpackRun<2u, 1u, true>, nullptr,
            unpackRun<0u, 2u, true>, unpackRun<1u, 2u, true>, unpackRun<2u, 2u, true>, nullptr,
            unpackRun<0u, 3u, true>, unpackRun<1u, 3u, true>, unpackRun<2u, 3u, true>, nullptr,
            unpackRun<0u, 4u, true>, unpackRun<1u, 4u, true>, unpackRun<2u, 4u, true>, unpackRun<3u, 4u, true>,
        },
    };
    constexpr uint8_t kUnpackBytes[16] = {4u, 2u, 1u, 0u, 8u, 4u, 2u, 0u, 12u, 6u, 3u, 0u, 16u, 8u, 4u, 2u};
}

void PS2Memory::processVIF0Data(uint32_t srcPhys, uint32_t sizeBytes)
{
    if (sizeBytes == 0u || srcPhys >= PS2_RAM_SIZE)
        return;

    const uint64_t requestedEnd = static_cast<uint64_t>(srcPhys) + static_cast<uint64_t>(sizeBytes);
    if (requestedEnd > static_cast<uint64_t>(PS2_RAM_SIZE))
        sizeBytes = PS2_RAM_SIZE - srcPhys;

    processVIF0Data(m_rdram + srcPhys, sizeBytes);
}

void PS2Memory::processVIF0Data(const uint8_t *data, uint32_t sizeBytes)
{
    if (sizeBytes == 0u)
        return;

    uint32_t pos = 0;
    while (pos + 4 <= sizeBytes)
    {
        uint32_t cmd = 0u;
        std::memcpy(&cmd, data + pos, sizeof(cmd));
        pos += 4u;

        const uint8_t opcode = static_cast<uint8_t>((cmd >> 24) & 0x7Fu);
        const uint16_t imm = static_cast<uint16_t>(cmd & 0xFFFFu);
        const uint8_t num = static_cast<uint8_t>((cmd >> 16) & 0xFFu);
        const bool irq = (cmd & 0x80000000u) != 0u;

        vif0_regs.code = cmd;
        vif0_regs.num = num;
        if (irq)
        {
            vif0_regs.stat |= (1u << 11);
            m_pendingVifInterrupts.fetch_or(0x1u, std::memory_order_relaxed);
        }

        if (opcode == VIF_NOP)
        {
            continue;
        }
        else if (opcode == VIF_STCYCL)
        {
            vif0_regs.cycle = imm;
            continue;
        }
        else if (opcode == VIF_ITOP)
        {
            vif0_regs.itops = imm & 0x3FFu;
            continue;
        }
        else if (opcode == VIF_STMOD)
        {
            vif0_regs.mode = imm & 3u;
            continue;
        }
        else if (opcode == VIF_MARK)
        {
            vif0_regs.mark = imm;
            vif0_regs.stat |= (1u << 6);
            continue;
        }
        else if (opcode == VIF_FLUSHE || opcode == VIF_FLUSH || opcode == VIF_FLUSHA)
        {
            continue;
        }
        else if (opcode == VIF_STMASK)
        {
            if (pos + 4u > sizeBytes)
                break;
            std::memcpy(&vif0_regs.mask, data + pos, sizeof(vif0_regs.mask));
            pos += 4u;
            continue;
        }
        else if (opcode == VIF_STROW)
        {
            if (pos + 16u > sizeBytes)
                break;
            std::memcpy(vif0_regs.row, data + pos, 16u);
            pos += 16u;
            continue;
        }
        else if (opcode == VIF_STCOL)
        {
            if (pos + 16u > sizeBytes)
                break;
            std::memcpy(vif0_regs.col, data + pos, 16u);
            pos += 16u;
            continue;
        }
        else if (opcode == VIF_MPG)
        {
            const uint32_t destAddr = static_cast<uint32_t>(imm & 0x1FFu) * 8u;
            const uint32_t instructionCount = (num == 0u) ? 256u : static_cast<uint32_t>(num);
            const uint32_t mpgBytes = instructionCount * 8u;
            uint32_t copyBytes = 0u;
            if (m_vu0Code && destAddr < PS2_VU0_CODE_SIZE && mpgBytes > 0u)
            {
                copyBytes = mpgBytes;
                if (destAddr + copyBytes > PS2_VU0_CODE_SIZE)
                    copyBytes = PS2_VU0_CODE_SIZE - destAddr;
                if (pos + copyBytes <= sizeBytes)
                {
                    std::memcpy(m_vu0Code + destAddr, data + pos, copyBytes);
                    markVU0CodeModified();
                }
            }

            pos += mpgBytes;
            if (pos > sizeBytes)
                break;
            continue;
        }
        else if ((opcode & 0x60u) == 0x60u)
        {
            const uint8_t vn = static_cast<uint8_t>((opcode >> 2) & 0x3u);
            const uint8_t vl = static_cast<uint8_t>(opcode & 0x3u);
            const int components = static_cast<int>(vn) + 1;
            int bitsPerComponent = 32;
            switch (vl)
            {
            case 0:
                bitsPerComponent = 32;
                break;
            case 1:
                bitsPerComponent = 16;
                break;
            case 2:
                bitsPerComponent = 8;
                break;
            case 3:
                bitsPerComponent = (vn == 3u) ? 4 : 16;
                break;
            default:
                break;
            }
            const int bitsPerVector = (vl == 3u && vn == 3u) ? 16 : (components * bitsPerComponent);
            uint32_t bytesPerVector = static_cast<uint32_t>((bitsPerVector + 7) / 8);
            const uint32_t writeVectorCount = (num == 0u) ? 256u : static_cast<uint32_t>(num);
            uint32_t cl = vif0_regs.cycle & 0xFFu;
            uint32_t wl = (vif0_regs.cycle >> 8) & 0xFFu;
            if (cl == 0u)
                cl = 1u;
            if (wl == 0u)
                wl = 1u;
            uint32_t sourceVectorCount = writeVectorCount;
            if (cl < wl)
            {
                const uint32_t fullBlocks = writeVectorCount / wl;
                uint32_t remainder = writeVectorCount % wl;
                if (remainder > cl)
                    remainder = cl;
                sourceVectorCount = fullBlocks * cl + remainder;
            }
            uint32_t totalBytes = sourceVectorCount * bytesPerVector;
            totalBytes = (totalBytes + 3u) & ~3u;

            if (m_vu0Data && pos + totalBytes <= sizeBytes && vl == 0u)
            {
                uint32_t vuAddr = static_cast<uint32_t>(imm & 0x3FFu);
                if ((imm & 0x8000u) != 0u)
                    vuAddr = (vuAddr + (vif0_regs.tops & 0x3FFu)) & 0x3FFu;
                const uint8_t *srcBase = data + pos;
                uint32_t srcIndex = 0u;
                for (uint32_t writeIndex = 0; writeIndex < writeVectorCount; ++writeIndex)
                {
                    const uint32_t cyclePos = writeIndex % wl;
                    const bool sourceAvailable = (cl >= wl) || (cyclePos < cl);
                    uint32_t destVec = (cl >= wl) ? ((vuAddr + (writeIndex / wl) * cl + cyclePos) & 0x3FFu)
                                                  : ((vuAddr + writeIndex) & 0x3FFu);
                    const uint32_t destOff = destVec * 16u;
                    if (destOff + 16u > PS2_VU0_DATA_SIZE)
                    {
                        if (sourceAvailable && srcIndex < sourceVectorCount)
                            ++srcIndex;
                        continue;
                    }
                    if (!sourceAvailable || srcIndex >= sourceVectorCount)
                        continue;
                    const uint8_t *srcVec = srcBase + srcIndex * bytesPerVector;
                    ++srcIndex;
                    uint32_t lanes[4] = {0u, 0u, 0u, 0u};
                    std::memcpy(lanes, m_vu0Data + destOff, sizeof(lanes));
                    const uint32_t limit = (components > 4) ? 4u : static_cast<uint32_t>(components);
                    for (uint32_t c = 0; c < limit; ++c)
                    {
                        uint32_t scalar = 0u;
                        std::memcpy(&scalar, srcVec + c * 4u, sizeof(scalar));
                        lanes[c] = scalar;
                    }
                    _mm_storeu_si128(reinterpret_cast<__m128i *>(m_vu0Data + destOff), _mm_loadu_si128(reinterpret_cast<const __m128i *>(lanes)));
                }
            }
            pos += totalBytes;
            if (pos > sizeBytes)
                break;
            continue;
        }
        else
        {
            break;
        }
    }
}

// Steps over the same bytes as processVIF1Data.
bool PS2GeometryThread::InterruptScan::find(const uint8_t *data, uint32_t sizeBytes,
                                            const std::vector<PS2KeptPiece> *kept, bool *keptFits)
{
    Place place;
    advance(data, sizeBytes, kept, place);
    if (keptFits)
        *keptFits = !kept || place.kept == kept->size();
    return place.found;
}

void PS2GeometryThread::InterruptScan::advance(const uint8_t *data, uint64_t end,
                                               const std::vector<PS2KeptPiece> *kept, Place &place)
{
    bool found = place.found;
    size_t nextKept = place.kept;
    uint64_t pos = place.position;
    while (pos + 4u <= end)
    {
        uint32_t cmd;
        std::memcpy(&cmd, data + pos, sizeof(cmd));
        pos += 4u;
        found = found || (cmd & 0x80000000u) != 0u;
        const uint32_t opcode = (cmd >> 24) & 0x7Fu;
        const uint32_t imm = cmd & 0xFFFFu;
        const uint32_t num = (cmd >> 16) & 0xFFu;
        const uint32_t count = num == 0u ? 256u : num;
        if ((opcode & 0x60u) == 0x60u)
        {
            const uint32_t vn = (opcode >> 2) & 3u;
            const uint32_t vl = opcode & 3u;
            // V4-5 packs its four components in 16 bits.
            const uint32_t bytesPerVector = vl == 3u ? (vn == 3u ? 2u : (vn + 1u) * 2u) : ((vn + 1u) * (32u >> vl)) / 8u;
            const uint32_t cl = std::max(1u, m_cycle & 0xFFu);
            const uint32_t wl = std::max(1u, (m_cycle >> 8) & 0xFFu);
            const uint32_t vectors = cl < wl ? count / wl * cl + std::min(count % wl, cl) : count;
            pos += (vectors * bytesPerVector + 3u) & ~3u;
            continue;
        }
        switch (opcode)
        {
        case VIF_STCYCL: m_cycle = imm; break;
        case VIF_STMASK: pos += 4u; break;
        case VIF_STROW:
        case VIF_STCOL: pos += 16u; break;
        case VIF_MPG: pos += count * 8u; break;
        case VIF_DIRECT:
        case VIF_DIRECTHL:
        {
            const uint32_t payload = (imm == 0u ? 65536u : imm) * 16u;
            if (kept && nextKept < kept->size() && (*kept)[nextKept].position == pos && (*kept)[nextKept].size == payload)
                ++nextKept;
            else
                pos += payload;
            break;
        }
        default: break;
        }
    }
    place = {pos, nextKept, found};
}

void PS2Memory::processVIF1Data(uint32_t srcPhys, uint32_t sizeBytes)
{
    if (sizeBytes == 0u || srcPhys >= PS2_RAM_SIZE)
        return;

    const uint64_t requestedEnd = static_cast<uint64_t>(srcPhys) + static_cast<uint64_t>(sizeBytes);
    if (requestedEnd > static_cast<uint64_t>(PS2_RAM_SIZE))
        sizeBytes = PS2_RAM_SIZE - srcPhys;

    processVIF1Data(m_rdram + srcPhys, sizeBytes);
}

void PS2Memory::processVIF1Data(const uint8_t *data, uint32_t sizeBytes)
{
    // The small ones come beside a picture's geometry.
    if (sizeBytes >= 32768u)
        ps2_vu_static::nextPicture();
    if (sizeBytes == 0u)
        return;

    uint32_t pos = 0;
    // What the EE thread left out of the data, in order.
    const PS2GeometryThread::Transfer *transfer = m_geometry ? m_geometry->current : nullptr;
    const PS2KeptPiece *kept = transfer && transfer->data.data() == data ? transfer->kept.data() : nullptr;
    const PS2KeptPiece *const keptEnd = kept ? kept + transfer->kept.size() : nullptr;

    while (pos + 4 <= sizeBytes)
    {
        uint32_t cmd;
        memcpy(&cmd, data + pos, 4);
        pos += 4;

        // Most codes are the NOPs that DMA tags bring and UNPACKs without a mask.
        if (cmd == 0u)
        {
            vif1_regs.code = 0u;
            vif1_regs.num = 0u;
            continue;
        }
        if ((cmd & 0xF0000000u) == 0x60000000u && (vif1_regs.cycle & 0xFF00u) == 0x0100u)
        {
            const uint32_t format = (cmd >> 24) & 15u;
            const uint32_t count = (((cmd >> 16) - 1u) & 0xFFu) + 1u; // 0 stands for 256
            const uint32_t bytes = (count * kUnpackBytes[format] + 3u) & ~3u;
            const uint32_t mode = vif1_regs.mode & 3u;
            if (bytes != 0u && m_vu1Data && pos + bytes <= sizeBytes && (mode == 0u || mode == 3u))
            {
                vif1_regs.code = cmd;
                vif1_regs.num = (cmd >> 16) & 0xFFu;
                prefetchAhead<2u>(data + pos + std::max(bytes, 128u));
                const uint32_t address = (cmd & 0x8000u) != 0u ? cmd + vif1_regs.tops : cmd;
                kUnpackRuns[(cmd >> 14) & 1u][format](m_vu1Data, data + pos, kUnpackBytes[format], count, address & 0x3FFu,
                                                      std::max(1u, vif1_regs.cycle & 0xFFu), 1u);
                pos += bytes;
                continue;
            }
        }

        uint8_t opcode = (cmd >> 24) & 0x7F;
        uint16_t imm = cmd & 0xFFFF;
        uint8_t num = (cmd >> 16) & 0xFF;
        const bool irq = (cmd & 0x80000000u) != 0u;

        // Track most-recent command for VIFn_CODE emulation.
        vif1_regs.code = cmd;
        vif1_regs.num = num;
        if (irq)
        {
            vif1_regs.stat |= (1u << 11); // INT
            // On the geometry thread the EE found it already (InterruptScan).
            if (!PS2GeometryThread::isCurrent())
                m_pendingVifInterrupts.fetch_or(0x2u, std::memory_order_relaxed);
        }

        if (opcode == VIF_NOP)
        {
            continue;
        }
        else if (opcode == VIF_STCYCL)
        {
            vif1_regs.cycle = imm;
            continue;
        }
        else if (opcode == VIF_OFFSET)
        {
            // VIF double-buffer setup. OFFSET clears DBF and resets TOPS to BASE.
            // Do not rewrite BASE from the previous TOPS value.
            vif1_regs.ofst = imm & 0x3FFu;
            vif1_regs.tops = vif1_regs.base & 0x3FFu;
            vif1_regs.stat &= ~(1u << 7); // clear DBF
            continue;
        }
        else if (opcode == VIF_BASE)
        {
            // BASE only updates the base register. TOPS changes on OFFSET/MSCAL.
            vif1_regs.base = imm & 0x3FFu;
            continue;
        }
        else if (opcode == VIF_ITOP)
        {
            // ITOP VIFcode writes pending ITOPS; VU XITOP observes it after MSCAL/MSCNT.
            vif1_regs.itops = imm & 0x3FFu;
            continue;
        }
        else if (opcode == VIF_STMOD)
        {
            vif1_regs.mode = imm & 3u;
            continue;
        }
        else if (opcode == VIF_MSKPATH3)
        {
            // VIF command docs: MSKPATH3 uses IMMEDIATE bit 15.
            const bool wasMasked = m_path3Masked;
            m_path3Masked = (imm & 0x8000u) != 0u;
            if (wasMasked && !m_path3Masked)
                flushMaskedPath3Packets();
            continue;
        }
        else if (opcode == VIF_MARK)
        {
            vif1_regs.mark = imm;
            vif1_regs.stat |= (1u << 6); // MRK
            continue;
        }
        else if (opcode == VIF_FLUSHE || opcode == VIF_FLUSH || opcode == VIF_FLUSHA)
        {
            continue;
        }
        else if (opcode == VIF_MSCAL || opcode == VIF_MSCALF)
        {
            uint32_t startPC = (uint32_t)imm * 8u;

            // Values visible to the VU program for this MSCAL.
            // DobieStation semantics: ITOP = ITOPS; TOP = current TOPS;
            // then TOPS/DBF are prepared for the next buffer.
            const uint32_t runTop = vif1_regs.tops & 0x3FFu;
            const uint32_t runItop = vif1_regs.itops & 0x3FFu;
            vif1_regs.top = runTop;
            vif1_regs.itop = runItop;

            const bool dbf = (vif1_regs.stat & (1u << 7)) != 0u;
            if (dbf)
                vif1_regs.tops = vif1_regs.base & 0x3FFu;
            else
                vif1_regs.tops = (vif1_regs.base + vif1_regs.ofst) & 0x3FFu;
            vif1_regs.stat ^= (1u << 7); // toggle DBF

            prefetchAhead<6u>(data + pos);
            if (m_vu1MscalCallback)
                m_vu1MscalCallback(startPC, runTop, runItop);
            continue;
        }
        else if (opcode == VIF_MSCNT)
        {
            const uint32_t runTop = vif1_regs.tops & 0x3FFu;
            const uint32_t runItop = vif1_regs.itops & 0x3FFu;
            vif1_regs.top = runTop;
            vif1_regs.itop = runItop;

            const bool dbf = (vif1_regs.stat & (1u << 7)) != 0u;
            if (dbf)
                vif1_regs.tops = vif1_regs.base & 0x3FFu;
            else
                vif1_regs.tops = (vif1_regs.base + vif1_regs.ofst) & 0x3FFu;
            vif1_regs.stat ^= (1u << 7); // toggle DBF

            prefetchAhead<6u>(data + pos);
            if (m_vu1MscntCallback)
                m_vu1MscntCallback(runTop, runItop);
            continue;
        }
        else if (opcode == VIF_STMASK)
        {
            if (pos + 4 > sizeBytes)
                break;
            uint32_t maskValue = 0;
            std::memcpy(&maskValue, data + pos, sizeof(maskValue));
            vif1_regs.mask = maskValue;
            pos += 4;
            continue;
        }
        else if (opcode == VIF_STROW)
        {
            if (pos + 16 > sizeBytes)
                break;
            std::memcpy(vif1_regs.row, data + pos, 16);
            pos += 16;
            continue;
        }
        else if (opcode == VIF_STCOL)
        {
            if (pos + 16 > sizeBytes)
                break;
            std::memcpy(vif1_regs.col, data + pos, 16);
            pos += 16;
            continue;
        }
        else if (opcode == VIF_MPG)
        {
            uint32_t destAddr = (uint32_t)imm * 8u;
            // VIF MPG semantics: NUM==0 means 256 instructions (2048 bytes).
            // MPG payload is instruction-packed and should not be QW-aligned.
            const uint32_t instructionCount = (num == 0u) ? 256u : static_cast<uint32_t>(num);
            const uint32_t mpgBytes = instructionCount * 8u;
            if (m_vu1Code && destAddr < PS2_VU1_CODE_SIZE && mpgBytes > 0)
            {
                uint32_t copyBytes = mpgBytes;
                if (destAddr + copyBytes > PS2_VU1_CODE_SIZE)
                    copyBytes = PS2_VU1_CODE_SIZE - destAddr;
                prefetchAhead<4u>(data + pos + 64u);
                // More than half of DQ8's uploads bring what is there already.
                if (pos + copyBytes <= sizeBytes &&
                    std::memcmp(m_vu1Code + destAddr, data + pos, copyBytes) != 0)
                {
                    std::memcpy(m_vu1Code + destAddr, data + pos, copyBytes);
                    ps2_vu_static::noteUpload(m_vu1Code, destAddr, copyBytes, getVU1CodeGeneration());
                    markVU1CodeModified();
                }
            }
            pos += mpgBytes;
            if (pos > sizeBytes)
                break;
            continue;
        }
        else if (opcode == VIF_DIRECT || opcode == VIF_DIRECTHL)
        {
            uint32_t qwCount = imm;
            if (qwCount == 0)
                qwCount = 65536;
            const PS2KeptPiece *const piece =
                kept != keptEnd && kept->position == pos && kept->size == qwCount * 16u ? kept++ : nullptr;
            const uint8_t *const payload = piece ? piece->data : data + pos;
            GSKeptBytes keptBytes;
            struct KeptScope
            {
                ~KeptScope() { g_gsKeptBytes = nullptr; }
            } keptScope;
            if (piece)
            {
                keptBytes = {piece->data, piece->size, piece->version, transfer->lease};
                g_gsKeptBytes = &keptBytes;
            }
            const uint32_t availableQw = piece ? qwCount : (sizeBytes - pos) / 16u;
            const bool truncated = qwCount > availableQw;
            if (qwCount > availableQw)
                qwCount = availableQw;

            if (qwCount > 0)
            {
                const bool directHl = (opcode == VIF_DIRECTHL);
                uint32_t consumedQw = 0u;
                if (m_vif1PendingPath2ImageQwc != 0u)
                {
                    // GIF image continuation consumes DIRECT payload, never VIFcodes.
                    consumedQw = std::min(m_vif1PendingPath2ImageQwc, qwCount);
                    const uint64_t imageTag = static_cast<uint64_t>(consumedQw) |
                        ((consumedQw == m_vif1PendingPath2ImageQwc) ? (1ull << 15) : 0ull) |
                        (static_cast<uint64_t>(kGifFmtImage) << 58);
                    uint8_t tag[16] = {};
                    std::memcpy(tag, &imageTag, sizeof(imageTag));
                    // Textures are most of what goes through here: straight
                    // to the GS where they lie, unless something is queued.
                    const GifSegment pieces[2] = {{tag, sizeof(tag)}, {payload, consumedQw * 16u}};
                    if (!m_gifArbiter || !m_gifArbiter->processNow(pieces, 2u))
                    {
                        std::vector<uint8_t> imagePacket = m_gifArbiter ? m_gifArbiter->acquireBuffer() : std::vector<uint8_t>{};
                        imagePacket.reserve(16u + consumedQw * 16u);
                        imagePacket.assign(tag, tag + sizeof(tag));
                        imagePacket.insert(imagePacket.end(), payload, payload + consumedQw * 16u);
                        if (m_gifArbiter)
                        {
                            m_gifArbiter->submit(GifPathId::Path2, std::move(imagePacket), directHl);
                            m_gifArbiter->drain();
                        }
                        else
                        {
                            submitGifPacket(GifPathId::Path2, imagePacket.data(),
                                            static_cast<uint32_t>(imagePacket.size()), true, directHl);
                        }
                    }
                    m_vif1PendingPath2ImageQwc -= consumedQw;
                }

                const uint32_t remainingQw = qwCount - consumedQw;
                const uint8_t *remainingData = payload + consumedQw * 16u;
                if (remainingQw != 0u)
                    submitGifPacket(GifPathId::Path2, remainingData, remainingQw * 16u, true, directHl);
                const uint32_t imageQw = gifImageQwcFromTag(remainingData, remainingQw * 16u);
                if (imageQw != 0u)
                {
                    const uint32_t inlineImageQw = remainingQw - 1u;
                    if (imageQw > inlineImageQw)
                    {
                        m_vif1PendingPath2ImageQwc = imageQw - inlineImageQw;
                        m_vif1PendingPath2DirectHl = directHl;
                    }
                }
            }

            if (!piece)
                pos += qwCount * 16;
            if (truncated)
            {
                pos = sizeBytes;
                break;
            }
            continue;
        }
        else if ((opcode & 0x60) == 0x60)
        {
            uint8_t vn = (opcode >> 2) & 0x3;
            uint8_t vl = opcode & 0x3;
            const bool maskEnable = (opcode & 0x10u) != 0u;
            int components = vn + 1;
            int bitsPerComponent = 32;
            switch (vl)
            {
            case 0:
                bitsPerComponent = 32;
                break;
            case 1:
                bitsPerComponent = 16;
                break;
            case 2:
                bitsPerComponent = 8;
                break;
            case 3:
                bitsPerComponent = (vn == 3) ? 4 : 16;
                break;
            default:
                break;
            }
            int bitsPerVector = (vl == 3 && vn == 3) ? 16 : (components * bitsPerComponent);
            uint32_t bytesPerVector = (bitsPerVector + 7) / 8;
            // UNPACK semantics: NUM is 8-bit and NUM==0 means 256 vectors (writes).
            const uint32_t writeVectorCount = (num == 0u) ? 256u : static_cast<uint32_t>(num);

            // STCYCL controls write cycles for UNPACK.
            uint32_t cl = vif1_regs.cycle & 0xFFu;
            uint32_t wl = (vif1_regs.cycle >> 8) & 0xFFu;
            if (cl == 0u)
                cl = 1u;
            if (wl == 0u)
                wl = 1u;

            uint32_t sourceVectorCount = writeVectorCount;
            if (cl < wl)
            {
                const uint32_t fullBlocks = writeVectorCount / wl;
                uint32_t remainder = writeVectorCount % wl;
                if (remainder > cl)
                    remainder = cl;
                sourceVectorCount = fullBlocks * cl + remainder;
            }

            uint32_t totalBytes = sourceVectorCount * bytesPerVector;
            totalBytes = (totalBytes + 3) & ~3u;

            uint32_t vuAddr = (uint32_t)imm & 0x3FFu;
            if ((imm & 0x8000u) != 0u)
                vuAddr = (vuAddr + (vif1_regs.tops & 0x3FFu)) & 0x3FFu;

            const bool zeroExtend = (imm & 0x4000u) != 0u;

            const uint32_t unpackMode = vif1_regs.mode & 3u;
            const UnpackRunFn fastRun = kUnpackRuns[zeroExtend][vn * 4u + vl];
            if (m_vu1Data && totalBytes > 0 && pos + totalBytes <= sizeBytes && fastRun && !maskEnable &&
                cl >= wl && (unpackMode == 0u || unpackMode == 3u))
            {
                // The usual case: no mask, no row addition, every write reads
                // a source vector. Same writes as the loop below.
                fastRun(m_vu1Data, data + pos, bytesPerVector, writeVectorCount, vuAddr, cl, wl);
            }
            else if (m_vu1Data && totalBytes > 0 && pos + totalBytes <= sizeBytes)
            {
                const uint8_t *srcBase = data + pos;
                uint32_t srcIndex = 0u;
                for (uint32_t writeIndex = 0; writeIndex < writeVectorCount; ++writeIndex)
                {
                    const uint32_t cyclePos = writeIndex % wl;
                    const bool sourceAvailable = (cl >= wl) || (cyclePos < cl);

                    uint32_t destVec = 0;
                    if (cl >= wl)
                    {
                        destVec = (vuAddr + (writeIndex / wl) * cl + cyclePos) & 0x3FFu;
                    }
                    else
                    {
                        destVec = (vuAddr + writeIndex) & 0x3FFu;
                    }

                    uint32_t destOff = destVec * 16u;
                    if (destOff + 16u > PS2_VU1_DATA_SIZE)
                    {
                        if (sourceAvailable && srcIndex < sourceVectorCount)
                            ++srcIndex;
                        continue;
                    }

                    uint32_t lanes[4] = {0u, 0u, 0u, 0u};
                    std::memcpy(lanes, m_vu1Data + destOff, sizeof(lanes));
                    uint32_t decompressed[4] = {lanes[0], lanes[1], lanes[2], lanes[3]};
                    bool decoded = false;

                    const uint8_t *srcVec = nullptr;
                    if (sourceAvailable && srcIndex < sourceVectorCount)
                    {
                        srcVec = srcBase + srcIndex * bytesPerVector;
                        ++srcIndex;
                        decoded = true;
                    }

                    auto extend16 = [&](uint16_t raw) -> uint32_t
                    {
                        if (zeroExtend)
                            return static_cast<uint32_t>(raw);
                        return static_cast<uint32_t>(static_cast<int32_t>(static_cast<int16_t>(raw)));
                    };

                    auto extend8 = [&](uint8_t raw) -> uint32_t
                    {
                        if (zeroExtend)
                            return static_cast<uint32_t>(raw);
                        return static_cast<uint32_t>(static_cast<int32_t>(static_cast<int8_t>(raw)));
                    };

                    bool handledFormat = true;
                    if (!decoded)
                    {
                        handledFormat = false;
                    }
                    else if (vl == 0u)
                    {
                        if (components == 1)
                        {
                            uint32_t scalar = 0;
                            std::memcpy(&scalar, srcVec, sizeof(scalar));
                            decompressed[0] = scalar;
                            decompressed[1] = scalar;
                            decompressed[2] = scalar;
                            decompressed[3] = scalar;
                        }
                        else
                        {
                            const uint32_t limit = (components > 4) ? 4u : static_cast<uint32_t>(components);
                            for (uint32_t c = 0; c < limit; ++c)
                            {
                                uint32_t scalar = 0;
                                std::memcpy(&scalar, srcVec + c * 4u, sizeof(scalar));
                                decompressed[c] = scalar;
                            }
                        }
                    }
                    else if (vl == 1u)
                    {
                        if (components == 1)
                        {
                            uint16_t raw = 0;
                            std::memcpy(&raw, srcVec, sizeof(raw));
                            const uint32_t scalar = extend16(raw);
                            decompressed[0] = scalar;
                            decompressed[1] = scalar;
                            decompressed[2] = scalar;
                            decompressed[3] = scalar;
                        }
                        else
                        {
                            const uint32_t limit = (components > 4) ? 4u : static_cast<uint32_t>(components);
                            for (uint32_t c = 0; c < limit; ++c)
                            {
                                uint16_t raw = 0;
                                std::memcpy(&raw, srcVec + c * 2u, sizeof(raw));
                                decompressed[c] = extend16(raw);
                            }
                        }
                    }
                    else if (vl == 2u)
                    {
                        if (components == 1)
                        {
                            const uint32_t scalar = extend8(srcVec[0]);
                            decompressed[0] = scalar;
                            decompressed[1] = scalar;
                            decompressed[2] = scalar;
                            decompressed[3] = scalar;
                        }
                        else
                        {
                            const uint32_t limit = (components > 4) ? 4u : static_cast<uint32_t>(components);
                            for (uint32_t c = 0; c < limit; ++c)
                            {
                                decompressed[c] = extend8(srcVec[c]);
                            }
                        }
                    }
                    else if (vl == 3u && vn == 3u)
                    {
                        // V4-5: packed color-like format in a single 16-bit value.
                        uint16_t packed = 0;
                        std::memcpy(&packed, srcVec, sizeof(packed));
                        decompressed[0] = packed & 0x1Fu;
                        decompressed[1] = (packed >> 5) & 0x1Fu;
                        decompressed[2] = (packed >> 10) & 0x1Fu;
                        decompressed[3] = (packed >> 15) & 0x01u;
                    }
                    else
                    {
                        handledFormat = false;
                    }

                    // Unknown compressed format fallback: preserve legacy raw-copy behavior.
                    if (!handledFormat && decoded && !maskEnable && (vif1_regs.mode == 0u || vif1_regs.mode == 3u))
                    {
                        uint32_t copyBytes = (bytesPerVector < 16u) ? bytesPerVector : 16u;
                        std::memcpy(m_vu1Data + destOff, srcVec, copyBytes);
                        continue;
                    }

                    const bool canAdd = (vl != 3u || vn != 3u);
                    const uint32_t mode = vif1_regs.mode & 3u;
                    const uint32_t colIdx = (cyclePos > 3u) ? 3u : cyclePos;
                    const uint32_t maskCycle = (cyclePos > 3u) ? 3u : cyclePos;

                    for (uint32_t field = 0u; field < 4u; ++field)
                    {
                        uint32_t maskSpec = 0u;
                        if (maskEnable)
                        {
                            const uint32_t shift = ((maskCycle * 4u) + field) * 2u;
                            maskSpec = (vif1_regs.mask >> shift) & 0x3u;
                        }

                        // In fill-write cycles with suspended source reads, treat raw-data selections as row-fill.
                        if (!decoded && maskSpec == 0u)
                            maskSpec = 1u;

                        uint32_t writeVal = lanes[field];
                        if (maskSpec == 0u)
                        {
                            if (handledFormat)
                            {
                                writeVal = decompressed[field];
                                if (canAdd && (mode == 1u || mode == 2u))
                                {
                                    writeVal = writeVal + vif1_regs.row[field];
                                    if (mode == 2u)
                                        vif1_regs.row[field] = writeVal;
                                }
                            }
                        }
                        else if (maskSpec == 1u)
                        {
                            writeVal = vif1_regs.row[field];
                        }
                        else if (maskSpec == 2u)
                        {
                            writeVal = vif1_regs.col[colIdx];
                        }
                        else
                        {
                            continue; // write-protect
                        }

                        lanes[field] = writeVal;
                    }

                    std::memcpy(m_vu1Data + destOff, lanes, sizeof(lanes));
                }
            }
            pos += totalBytes;

            if (pos > sizeBytes)
                break;
            continue;
        }
        else
        {
            continue;
        }
    }
}
