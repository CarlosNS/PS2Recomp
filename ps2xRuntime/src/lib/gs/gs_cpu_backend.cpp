#include "runtime/gs/gs_cpu_backend.h"
#include "runtime/gs/gs_upload.h"
#include "runtime/gs/ps2_gs_common.h"
#include "runtime/gs/ps2_gs_psmct16.h"
#include "runtime/gs/ps2_gs_psmct32.h"
#include "runtime/gs/ps2_gs_psmt4.h"
#include "runtime/gs/ps2_gs_psmt8.h"
#include "runtime/gs/ps2_gs_memory.h"
#include "ps2_log.h"
#include <array>
#include <atomic>
#include <chrono>
#include <climits>
#include <bitset>
#include <condition_variable>
#include "ThreadPlacement.h"
#include <cstdlib>
#include <thread>
#if defined(__aarch64__)
#include <arm_neon.h>
#elif defined(__SSE2__)
#include <emmintrin.h>
#endif
#if defined(__linux__)
#include <pthread.h>
#endif
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>

using namespace GSInternal;

namespace
{
    float fabsQ(float q)
    {
        return (std::fabs(q) > 1.0e-8f) ? q : 1.0f;
    }

    u16 Rgba8888ToRgba5551(u32 c)
    {
        uint32_t r = ((c >> 0) & 0xFF) >> 3;
        uint32_t g = ((c >> 8) & 0xFF) >> 3;
        uint32_t b = ((c >> 16) & 0xFF) >> 3;
        uint32_t a = ((c >> 24) & 0xFF) >> 7;

        return (r | (g << 5) | (b << 10) | (a << 15));
    }

    u32 Rgba5551ToRgba8888(u16 c)
    {
        u32 r = ((c >> 0) & 0x1F) << 3;
        u32 g = ((c >> 5) & 0x1F) << 3;
        u32 b = ((c >> 10) & 0x1F) << 3;
        u32 a = ((c >> 15) & 0x01) << 7;

        return (r | (g << 8) | (b << 16) | (a << 24));
    }

    u32 pack32(u8 r, u8 g, u8 b, u8 a)
    {
        return static_cast<u32>(r) | (g << 8) | (b << 16) | (a << 24);
    }

    uint32_t applyTexa(const GSTexaReg &texa, uint8_t psm, uint32_t texel)
    {
        if (psm == GS_PSM_CT32)
            return texel;

        const uint8_t r = static_cast<uint8_t>(texel & 0xFFu);
        const uint8_t g = static_cast<uint8_t>((texel >> 8) & 0xFFu);
        const uint8_t b = static_cast<uint8_t>((texel >> 16) & 0xFFu);
        const bool rgbZero = r == 0u && g == 0u && b == 0u;
        uint8_t a = static_cast<uint8_t>((texel >> 24) & 0xFFu);

        switch (psm)
        {
        case GS_PSM_CT24:
            a = (texa.aem && rgbZero) ? 0u : texa.ta0;
            break;
        case GS_PSM_CT16:
        case GS_PSM_CT16S:
            if ((a & 0x80u) != 0u)
                a = texa.ta1;
            else
                a = (texa.aem && rgbZero) ? 0u : texa.ta0;
            break;
        default:
            break;
        }

        return (texel & 0x00FFFFFFu) | (static_cast<uint32_t>(a) << 24);
    }

    uint32_t addrPSMCT16Family(uint32_t basePtr, uint32_t width, uint8_t psm, uint32_t x, uint32_t y)
    {
        switch (psm)
        {
        case GS_PSM_CT16:
            return GSPSMCT16::addrPSMCT16(basePtr, width, x, y);
        case GS_PSM_CT16S:
            return GSPSMCT16::addrPSMCT16S(basePtr, width, x, y);
        case GS_PSM_Z16:
            return GSPSMCT16::addrPSMZ16(basePtr, width, x, y);
        case GS_PSM_Z16S:
            return GSPSMCT16::addrPSMZ16S(basePtr, width, x, y);
        default:
            return 0u;
        }
    }

    std::atomic<uint32_t> s_debugPrimitiveCount{0};
    std::atomic<uint32_t> s_debugPixelCount{0};
    std::atomic<uint32_t> s_debugContext1PrimitiveCount{0};
    std::atomic<uint32_t> s_debugFbp150PixelCount{0};

    int wrapTextureCoordinate(int coordinate,
                              int textureSize,
                              uint8_t mode,
                              uint16_t regionMin,
                              uint16_t regionMax)
    {
        switch (mode & 0x3u)
        {
        case 0: // REPEAT
            return static_cast<int>(static_cast<uint32_t>(coordinate) & static_cast<uint32_t>(textureSize - 1));
        case 1: // CLAMP
            return clampInt(coordinate, 0, textureSize - 1);
        case 2: // REGION_CLAMP
            return std::min(std::max(coordinate, static_cast<int>(regionMin)), static_cast<int>(regionMax));
        case 3: // REGION_REPEAT
            return static_cast<int>((static_cast<uint32_t>(coordinate) & static_cast<uint32_t>(regionMin)) | static_cast<uint32_t>(regionMax));
        default:
            return coordinate;
        }
    }

    bool passesAlphaTest(uint64_t testReg, uint8_t alpha)
    {
        if ((testReg & 0x1u) == 0u)
            return true;

        const uint8_t atst = static_cast<uint8_t>((testReg >> 1) & 0x7u);
        const uint8_t aref = static_cast<uint8_t>((testReg >> 4) & 0xFFu);

        switch (atst)
        {
        case 0:
            return false;
        case 1:
            return true;
        case 2:
            return alpha < aref;
        case 3:
            return alpha <= aref;
        case 4:
            return alpha == aref;
        case 5:
            return alpha >= aref;
        case 6:
            return alpha > aref;
        case 7:
            return alpha != aref;
        default:
            return true;
        }
    }

    struct PixelWriteMask
    {
        bool writeRgb = true;
        bool writeAlpha = true;
        bool writeDepth = true;

        bool writesFramebuffer() const
        {
            return writeRgb || writeAlpha;
        }

        bool writesAnything() const
        {
            return writesFramebuffer() || writeDepth;
        }
    };

    PixelWriteMask classifyAlphaTest(uint64_t testReg, uint8_t alpha, uint8_t framePsm)
    {
        const bool pass = passesAlphaTest(testReg, alpha);
        if (pass)
            return {};

        // TEST.AFAIL controls what happens when the alpha comparison fails.
        switch (static_cast<uint8_t>((testReg >> 12) & 0x3u))
        {
        case 1: // FB_ONLY
            return {true, true, false};
        case 2: // ZB_ONLY
            return {false, false, true};
        case 3: // RGB_ONLY
            // RGB_ONLY is only distinct for RGBA32. The GS treats it as
            // FB_ONLY for RGB24 and RGBA16 framebuffers.
            if (framePsm == GS_PSM_CT32)
                return {true, false, false};
            return {true, true, false};
        case 0: // KEEP
        default:
            return {false, false, false};
        }
    }

    bool passesDestinationAlphaTest(uint64_t testReg, uint8_t framePsm, uint32_t rawFramebufferPixel)
    {
        const bool date = ((testReg >> 14) & 0x1u) != 0u;
        if (!date)
            return true;

        const bool datm = ((testReg >> 15) & 0x1u) != 0u;
        switch (framePsm)
        {
        case GS_PSM_CT32:
            return (((rawFramebufferPixel >> 31) & 0x1u) != 0u) == datm;
        case GS_PSM_CT16:
        case GS_PSM_CT16S:
            return (((rawFramebufferPixel >> 15) & 0x1u) != 0u) == datm;
        case GS_PSM_CT24:
            // RGB24 has no destination alpha, so DATE always passes.
            return true;
        default:
            return true;
        }
    }

    struct TextureCombineResult
    {
        uint8_t r;
        uint8_t g;
        uint8_t b;
        uint8_t a;
    };

    TextureCombineResult combineTexture(const GSTex0Reg &tex,
                                        uint8_t vr,
                                        uint8_t vg,
                                        uint8_t vb,
                                        uint8_t va,
                                        uint8_t tr,
                                        uint8_t tg,
                                        uint8_t tb,
                                        uint8_t ta)
    {
        const bool textureHasAlpha = tex.tcc != 0u;
        TextureCombineResult out{tr, tg, tb, textureHasAlpha ? ta : va};

        switch (tex.tfx)
        {
        case 0: // MODULATE
            out.r = clampU8((tr * vr) >> 7);
            out.g = clampU8((tg * vg) >> 7);
            out.b = clampU8((tb * vb) >> 7);
            out.a = textureHasAlpha ? clampU8((ta * va) >> 7) : va;
            break;
        case 1: // DECAL
            out.r = tr;
            out.g = tg;
            out.b = tb;
            out.a = textureHasAlpha ? ta : va;
            break;
        case 2: // HIGHLIGHT
            out.r = clampU8(((tr * vr) >> 7) + va);
            out.g = clampU8(((tg * vg) >> 7) + va);
            out.b = clampU8(((tb * vb) >> 7) + va);
            out.a = textureHasAlpha ? clampU8(ta + va) : va;
            break;
        case 3: // HIGHLIGHT2
            out.r = clampU8(((tr * vr) >> 7) + va);
            out.g = clampU8(((tg * vg) >> 7) + va);
            out.b = clampU8(((tb * vb) >> 7) + va);
            out.a = textureHasAlpha ? ta : va;
            break;
        default:
            out.r = tr;
            out.g = tg;
            out.b = tb;
            out.a = textureHasAlpha ? ta : va;
            break;
        }

        return out;
    }

    uint32_t swizzleClutIndexCSM1(uint32_t index)
    {
        // CSM1 swaps address bits 3 and 4. Preserve the remaining bits:
        // 16-bit CLUTs expose a ninth address bit through CSA[4].
        return (index & ~0x18u) | ((index & 0x08u) << 1u) | ((index & 0x10u) >> 1u);
    }

    // TODO: clut cache
    uint32_t resolveClutIndex(uint8_t index, uint8_t cpsm, uint8_t csm, uint8_t csa, uint8_t sourcePsm)
    {
        uint32_t clutIndex = static_cast<uint32_t>(index);

        // CSM2 addresses the source directly through TEXCLUT. CSA is required
        // to be zero there, so it must not offset the source coordinates.
        if (csm != 0u)
            return (sourcePsm == GS_PSM_T4 ||
                    sourcePsm == GS_PSM_T4HH ||
                    sourcePsm == GS_PSM_T4HL)
                       ? (clutIndex & 0x0Fu)
                       : clutIndex;

        const bool is16BitClut = cpsm == GS_PSM_CT16 || cpsm == GS_PSM_CT16S;
        const uint32_t csaMask = is16BitClut ? 0x1Fu : 0x0Fu;
        const uint32_t clutIndexMask = is16BitClut ? 0x1FFu : 0x0FFu;
        const uint32_t clutBase = (static_cast<uint32_t>(csa) & csaMask) << 4u;

        switch (sourcePsm)
        {
        case GS_PSM_T4:
        case GS_PSM_T4HH:
        case GS_PSM_T4HL:
            clutIndex = clutBase + (clutIndex & 0x0Fu);
            break;
        case GS_PSM_T8:
        case GS_PSM_T8H:
            clutIndex = clutBase + clutIndex;
            break;
        default:
            return clutIndex;
        }

        return swizzleClutIndexCSM1(clutIndex & clutIndexMask);
    }

    uint8_t lerpChannel(uint8_t c00, uint8_t c10, uint8_t c01, uint8_t c11, float fx, float fy)
    {
        const float top = static_cast<float>(c00) + (static_cast<float>(c10) - static_cast<float>(c00)) * fx;
        const float bottom = static_cast<float>(c01) + (static_cast<float>(c11) - static_cast<float>(c01)) * fx;
        return clampU8(static_cast<int>(std::lround(top + (bottom - top) * fy)));
    }
}

namespace
{
    static constexpr uint32_t kDefaultDisplayWidth = 640u;
    static constexpr uint32_t kDefaultDisplayHeight = 448u;
    static constexpr uint32_t kHostFrameWidth = 640u;
    static constexpr uint32_t kHostFrameHeight = 512u;

    uint16_t encodeFramePixelPSMCT16(uint8_t r, uint8_t g, uint8_t b, uint8_t a)
    {
        return static_cast<uint16_t>(((r >> 3) & 0x1Fu) |
                                     (((g >> 3) & 0x1Fu) << 5) |
                                     (((b >> 3) & 0x1Fu) << 10) |
                                     ((a >= 0x40u) ? 0x8000u : 0u));
    }

    void decodeDisplaySize(uint64_t display64, uint32_t &outWidth, uint32_t &outHeight)
    {
        const uint32_t dw = static_cast<uint32_t>((display64 >> 32) & 0x0FFFu);
        const uint32_t dh = static_cast<uint32_t>((display64 >> 44) & 0x07FFu);
        const uint32_t magh = static_cast<uint32_t>((display64 >> 23) & 0x0Fu);

        outWidth = (dw + 1u) / (magh + 1u);
        outHeight = dh + 1u;
        if (outWidth < 64u || outHeight < 64u)
        {
            outWidth = kDefaultDisplayWidth;
            outHeight = kDefaultDisplayHeight;
        }
        outWidth = std::min<uint32_t>(outWidth, kHostFrameWidth);
        outHeight = std::min<uint32_t>(outHeight, kHostFrameHeight);
    }

    GSFrameReg decodeDisplayFrame(uint64_t dispfb64)
    {
        GSFrameReg frame{};
        frame.fbp = static_cast<uint32_t>(dispfb64 & 0x1FFu);
        frame.fbw = static_cast<uint32_t>((dispfb64 >> 9) & 0x3Fu);
        frame.psm = static_cast<uint8_t>((dispfb64 >> 15) & 0x1Fu);
        return frame;
    }

    struct GSDisplayReadOrigin
    {
        uint32_t x = 0u;
        uint32_t y = 0u;
    };

    GSDisplayReadOrigin decodeDisplayReadOrigin(uint64_t dispfb64)
    {
        return {
            static_cast<uint32_t>((dispfb64 >> 32) & 0x7FFu),
            static_cast<uint32_t>((dispfb64 >> 43) & 0x7FFu)};
    }

    bool hasDisplaySetup(uint64_t display64, const GSFrameReg &frame)
    {
        const uint32_t dw = static_cast<uint32_t>((display64 >> 32) & 0x0FFFu);
        const uint32_t dh = static_cast<uint32_t>((display64 >> 44) & 0x07FFu);
        const uint32_t magh = static_cast<uint32_t>((display64 >> 23) & 0x0Fu);
        return frame.fbw != 0u || dw != 0u || dh != 0u || magh != 0u;
    }

    struct GSPmodeState
    {
        bool enableCrt1 = false;
        bool enableCrt2 = false;
        bool mmod = false;
        bool amod = false;
        bool slbg = false;
        uint8_t alp = 0u;
    };

    GSPmodeState decodePmode(uint64_t pmode64)
    {
        return {
            (pmode64 & 0x1ull) != 0ull,
            (pmode64 & 0x2ull) != 0ull,
            ((pmode64 >> 5) & 0x1ull) != 0ull,
            ((pmode64 >> 6) & 0x1ull) != 0ull,
            ((pmode64 >> 7) & 0x1ull) != 0ull,
            static_cast<uint8_t>((pmode64 >> 8) & 0xFFu)};
    }

    struct GSSmode2State
    {
        bool interlaced = false;
        bool frameMode = true;
    };

    GSSmode2State decodeSMode2(uint64_t smode2)
    {
        return {(smode2 & 0x1ull) != 0ull, ((smode2 >> 1) & 0x1ull) != 0ull};
    }

    void normalizePresentationAlpha(std::vector<uint8_t> &pixels, uint32_t width, uint32_t height)
    {
        // Byte 3 of each RGBA word, set word-wise (vectorises).
        for (uint32_t y = 0; y < height; ++y)
        {
            uint8_t *row = pixels.data() + y * kHostFrameWidth * 4u;
            for (uint32_t x = 0; x < width; ++x)
            {
                uint32_t v;
                std::memcpy(&v, row + x * 4u, 4u);
                v |= 0xFF000000u;
                std::memcpy(row + x * 4u, &v, 4u);
            }
        }
    }

    thread_local std::vector<uint8_t> t_spareHostFrame;

    // outPixels as assign(kHostFrameWidth * kHostFrameHeight * 4, 0) would
    // leave it, except that the rows [0, height) up to width are left for
    // the caller to write: a recycled buffer when there is one, and only the
    // parts no pixel is written to cleared.
    void prepareHostFrame(std::vector<uint8_t> &outPixels, uint32_t width, uint32_t height)
    {
        constexpr size_t kBytes = static_cast<size_t>(kHostFrameWidth) * kHostFrameHeight * 4u;
        if (width > kHostFrameWidth || height > kHostFrameHeight)
        {
            outPixels.assign(kBytes, 0u);
            return;
        }
        if (outPixels.size() != kBytes)
        {
            if (t_spareHostFrame.size() == kBytes)
                outPixels.swap(t_spareHostFrame);
            else
            {
                outPixels.assign(kBytes, 0u);
                return;
            }
        }
        const size_t pitch = static_cast<size_t>(kHostFrameWidth) * 4u;
        if (width < kHostFrameWidth)
            for (uint32_t y = 0; y < height; ++y)
                std::memset(outPixels.data() + y * pitch + width * 4u, 0, pitch - width * 4u);
        std::memset(outPixels.data() + height * pitch, 0, kBytes - height * pitch);
    }

    uint8_t blendPresentationChannel(uint8_t src, uint8_t dst, uint32_t factor)
    {
        const int delta = static_cast<int>(src) - static_cast<int>(dst);
        return GSInternal::clampU8(static_cast<int>(dst) + ((delta * static_cast<int>(factor)) / 255));
    }

    uint32_t countNonBlackPixels(const std::vector<uint8_t> &pixels, uint32_t width, uint32_t height)
    {
        uint32_t count = 0u;
        for (uint32_t y = 0; y < height; ++y)
        {
            const uint8_t *row = pixels.data() + y * kHostFrameWidth * 4u;
            for (uint32_t x = 0; x < width; ++x)
            {
                if (row[x * 4u] != 0u || row[x * 4u + 1u] != 0u || row[x * 4u + 2u] != 0u)
                    ++count;
            }
        }
        return count;
    }
}

namespace
{
    using VramReadFn = uint32_t (*)(uint8_t *, uint32_t, uint32_t, uint32_t, uint32_t);
    using VramWriteFn = void (*)(uint8_t *, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t);

    // lroundf for the values the texture filter produces, without the libm
    // call: halves round away from zero.
    inline int roundHalfAway(float v)
    {
        int i = static_cast<int>(v);
        const float f = v - static_cast<float>(i);
        if (f >= 0.5f)
            ++i;
        else if (f <= -0.5f)
            --i;
        return i;
    }

    inline int floorToInt(float v)
    {
        int i = static_cast<int>(v);
        if (static_cast<float>(i) > v)
            --i;
        return i;
    }

    inline uint8_t lerpTexel(uint32_t c00, uint32_t c10, uint32_t c01, uint32_t c11, float fx, float fy)
    {
        const float top = static_cast<float>(c00) + (static_cast<float>(c10) - static_cast<float>(c00)) * fx;
        const float bottom = static_cast<float>(c01) + (static_cast<float>(c11) - static_cast<float>(c01)) * fx;
        return clampU8(roundHalfAway(top + (bottom - top) * fy));
    }

    // lerpTexel for all four channels when fx and fy are multiples of 1/16
    // (fst coordinates are 1/16 texel fixed point): wx = fx * 16, wy = fy * 16.
    // Then every float step of lerpTexel is exact (each result needs at most
    // 16 significant bits), with or without FMA, so its value is the
    // rational (c00 (16-wx) + c10 wx) (16-wy) + (c01 (16-wx) + c11 wx) wy,
    // over 256, rounded half up (it is never negative). Two channels per
    // 32-bit word, 16 bits each: nothing exceeds 65535.
    inline uint32_t lerpTexels16(uint32_t c00, uint32_t c10, uint32_t c01, uint32_t c11, uint32_t wx, uint32_t wy)
    {
        const uint32_t ix = 16u - wx, iy = 16u - wy;
        auto lanes = [&](uint32_t shift) -> uint32_t
        {
            const uint32_t a = (c00 >> shift) & 0x00FF00FFu, b = (c10 >> shift) & 0x00FF00FFu;
            const uint32_t c = (c01 >> shift) & 0x00FF00FFu, d = (c11 >> shift) & 0x00FF00FFu;
            const uint32_t top = a * ix + b * wx;
            const uint32_t bottom = c * ix + d * wx;
            return (((top * iy + bottom * wy) + 0x00800080u) >> 8) & 0x00FF00FFu;
        };
        return lanes(0u) | (lanes(8u) << 8);
    }

    enum class PixelKind : uint8_t { P32, P24, P16, P8, P4, P8H, P4HL, P4HH, Other };

    PixelKind pixelKindOf(uint32_t psm)
    {
        switch (psm)
        {
        case GS_PSM_CT32: case GS_PSM_Z32: return PixelKind::P32;
        case GS_PSM_CT24: case GS_PSM_Z24: return PixelKind::P24;
        case GS_PSM_CT16: case GS_PSM_CT16S: case GS_PSM_Z16: case GS_PSM_Z16S: return PixelKind::P16;
        case GS_PSM_T8: return PixelKind::P8;
        case GS_PSM_T4: return PixelKind::P4;
        case GS_PSM_T8H: return PixelKind::P8H;
        case GS_PSM_T4HL: return PixelKind::P4HL;
        case GS_PSM_T4HH: return PixelKind::P4HH;
        default: return PixelKind::Other;
        }
    }

    inline uint32_t log2PowerOfTwo(uint32_t v)
    {
        uint32_t shift = 0u;
        while ((1u << shift) < v)
            ++shift;
        return shift;
    }

    // One buffer in local memory: GSMem's Read()/Write() addressing with the
    // per-buffer part done once. pixel() is their pixel_addr.
    struct Surface
    {
        const u16 *table = nullptr;
        uint32_t pageWShift = 0, pageHShift = 0;
        uint32_t basePage = 0, pagesPerRow = 0;
        PixelKind kind = PixelKind::Other;

        bool setup(uint32_t psm, uint32_t bp, uint32_t bw)
        {
            kind = pixelKindOf(psm);
            const GSMem::SwizzleTable swizzle = GSMem::GetSwizzleTable(psm);
            if (kind == PixelKind::Other || !swizzle.table)
            {
                table = nullptr;
                kind = PixelKind::Other;
                return false;
            }
            pageWShift = log2PowerOfTwo(swizzle.pageWidth);
            pageHShift = log2PowerOfTwo(swizzle.pageHeight);
            table = swizzle.table + (bp % 32u) * swizzle.pageWidth * swizzle.pageHeight;
            basePage = bp / 32u;
            pagesPerRow = (bw * 64u) / swizzle.pageWidth;
            return true;
        }

        inline uint32_t pixel(uint32_t x, uint32_t y) const
        {
            const uint32_t page = basePage + (y >> pageHShift) * pagesPerRow + (x >> pageWShift);
            const uint32_t inPage = ((y & ((1u << pageHShift) - 1u)) << pageWShift) + (x & ((1u << pageWShift) - 1u));
            return (page << (pageWShift + pageHShift)) + table[inPage];
        }

        inline uint32_t read(const uint8_t *vram, uint32_t pix) const
        {
            constexpr uint32_t kMem = static_cast<uint32_t>(GSMem::MEMORY_SIZE);
            switch (kind)
            {
            case PixelKind::P32:
            {
                uint32_t v;
                std::memcpy(&v, vram + ((pix * 4u) & (kMem - 4u)), 4u);
                return v;
            }
            case PixelKind::P24:
            {
                uint32_t v;
                std::memcpy(&v, vram + ((pix * 4u) & (kMem - 4u)), 4u);
                return v & 0x00FFFFFFu;
            }
            case PixelKind::P16:
            {
                uint16_t v;
                std::memcpy(&v, vram + ((pix * 2u) & (kMem - 2u)), 2u);
                return v;
            }
            case PixelKind::P8:
                return vram[pix & (kMem - 1u)];
            case PixelKind::P4:
                return (vram[(pix >> 1) & (kMem - 1u)] >> ((pix & 1u) * 4u)) & 0x0Fu;
            case PixelKind::P8H:
                return vram[(pix * 4u + 3u) & (kMem - 1u)];
            case PixelKind::P4HL:
                return vram[(pix * 4u + 3u) & (kMem - 1u)] & 0x0Fu;
            case PixelKind::P4HH:
                return (vram[(pix * 4u + 3u) & (kMem - 1u)] >> 4) & 0x0Fu;
            default:
                return 0u;
            }
        }

        // Only the frame and depth kinds: P32, P24 and P16.
        inline void write(uint8_t *vram, uint32_t pix, uint32_t value) const
        {
            constexpr uint32_t kMem = static_cast<uint32_t>(GSMem::MEMORY_SIZE);
            switch (kind)
            {
            case PixelKind::P32:
                std::memcpy(vram + ((pix * 4u) & (kMem - 4u)), &value, 4u);
                break;
            case PixelKind::P24:
            {
                uint8_t *ptr = vram + ((pix * 4u) & (kMem - 4u));
                uint32_t old;
                std::memcpy(&old, ptr, 4u);
                value = (old & 0xFF000000u) | (value & 0x00FFFFFFu);
                std::memcpy(ptr, &value, 4u);
                break;
            }
            case PixelKind::P16:
            {
                const uint16_t v = static_cast<uint16_t>(value);
                std::memcpy(vram + ((pix * 2u) & (kMem - 2u)), &v, 2u);
                break;
            }
            default:
                break;
            }
        }
    };

    // Surface::pixel() for one row: the y part is done once per row.
    struct SurfaceRow
    {
        const u16 *table = nullptr;
        uint32_t pageBase = 0, wShift = 0, pageShift = 0, wMask = 0;

        SurfaceRow() = default;
        SurfaceRow(const Surface &surface, uint32_t y)
            : table(surface.table + ((y & ((1u << surface.pageHShift) - 1u)) << surface.pageWShift)),
              pageBase(surface.basePage + (y >> surface.pageHShift) * surface.pagesPerRow),
              wShift(surface.pageWShift), pageShift(surface.pageWShift + surface.pageHShift),
              wMask((1u << surface.pageWShift) - 1u)
        {
        }

        inline uint32_t pixel(uint32_t x) const
        {
            return ((pageBase + (x >> wShift)) << pageShift) + table[x & wMask];
        }

        // pixel(x) from x's column part, the same for every row.
        struct Column
        {
            uint32_t pageOffset;
            uint32_t index;
        };

        static Column column(const Surface &surface, uint32_t x)
        {
            return {(x >> surface.pageWShift) << (surface.pageWShift + surface.pageHShift),
                    x & ((1u << surface.pageWShift) - 1u)};
        }

        inline uint32_t pixel(const Column &c) const
        {
            return (pageBase << pageShift) + c.pageOffset + table[c.index];
        }
    };

    inline bool writableKind(PixelKind kind)
    {
        return kind == PixelKind::P32 || kind == PixelKind::P24 || kind == PixelKind::P16;
    }

    // Everything WritePixel used to decode from the GS registers for every
    // pixel, decoded once per primitive. Same tests, same order, same values.
    struct PixelPipe
    {
        uint8_t *vram = nullptr;
        int sx0 = 0, sx1 = 0, sy0 = 0, sy1 = 0;
        bool fge = false;
        uint8_t fogR = 0, fogG = 0, fogB = 0;
        uint32_t fbp = 0, fbw = 1, fpsm = 0, zbp = 0, zpsm = 0;
        bool fb16 = false, fbCt24 = false;
        VramReadFn readFrame = nullptr, readZ = nullptr;
        VramWriteFn writeFrame = nullptr, writeZ = nullptr;
        uint64_t test = 0;
        bool alphaTest = false;
        uint8_t atst = 0, aref = 0;
        PixelWriteMask failMask{};
        bool dateRead = false;
        uint32_t ztst = 0;
        bool abe = false, pabe = false, fba = false, zmask = false;
        uint8_t asel = 0, bsel = 0, csel = 0, dsel = 0, fix = 0;
        uint32_t fbmsk = 0;
        Surface frameSurface, zSurface;
        bool fastFrame = false, fastZ = false;
        // The sprite fast path (drawSpriteFast) applies: every pixel passes
        // the alpha, destination alpha and depth tests and writes all of
        // RGBA, blending (if at all) as Cs*As + Cd*(1-As).
        bool simple = false;
        // How the fast path writes depth: none (ZMASK), through zSurface, or
        // like WriteZ24 (the low 24 bits, whole columns at once).
        enum ZWrite : uint8_t { ZNone, ZSurface, ZWriteZ24 } zWrite = ZNone;

        inline uint32_t readFrameAt(int x, int y, uint32_t pix) const
        {
            return fastFrame ? frameSurface.read(vram, pix)
                             : readFrame(vram, fbp, fbw, static_cast<uint32_t>(x), static_cast<uint32_t>(y));
        }

        bool alphaPasses(uint8_t alpha) const
        {
            if (!alphaTest)
                return true;
            switch (atst)
            {
            case 0: return false;
            case 1: return true;
            case 2: return alpha < aref;
            case 3: return alpha <= aref;
            case 4: return alpha == aref;
            case 5: return alpha >= aref;
            case 6: return alpha > aref;
            case 7: return alpha != aref;
            default: return true;
            }
        }

        inline void write(int x, int y, int z, uint8_t r, uint8_t g, uint8_t b, uint8_t a, uint8_t fog) const
        {
            if (x < sx0 || x > sx1 || y < sy0 || y > sy1)
                return;

            if (fge)
            {
                const uint32_t inverseFog = 255u - fog;
                r = static_cast<uint8_t>(((static_cast<uint32_t>(fog) * r) >> 8) + ((inverseFog * fogR) >> 8));
                g = static_cast<uint8_t>(((static_cast<uint32_t>(fog) * g) >> 8) + ((inverseFog * fogG) >> 8));
                b = static_cast<uint8_t>(((static_cast<uint32_t>(fog) * b) >> 8) + ((inverseFog * fogB) >> 8));
            }

            const PixelWriteMask writeMask = alphaPasses(a) ? PixelWriteMask{} : failMask;
            if (!writeMask.writesAnything())
                return;

            const bool preserveDestinationAlpha = writeMask.writeRgb && !writeMask.writeAlpha && fpsm == GS_PSM_CT32;
            const bool frmw = dateRead || (writeMask.writesFramebuffer() && (fbmsk != 0u || abe || preserveDestinationAlpha));

            const uint32_t fpix = fastFrame ? frameSurface.pixel(static_cast<uint32_t>(x), static_cast<uint32_t>(y)) : 0u;
            u32 rawFramebufferPixel = 0;
            u32 fbrgba = 0;
            if (frmw)
            {
                rawFramebufferPixel = readFrameAt(x, y, fpix);
                fbrgba = rawFramebufferPixel;
                if (fb16)
                    fbrgba = Rgba5551ToRgba8888(static_cast<u16>(fbrgba));
                else if (fbCt24)
                    fbrgba |= 0x80000000u;
            }

            if (!passesDestinationAlphaTest(test, static_cast<uint8_t>(fpsm), rawFramebufferPixel))
                return;

            if (ztst == 0u)
                return;
            const uint32_t zpix = fastZ ? zSurface.pixel(static_cast<uint32_t>(x), static_cast<uint32_t>(y)) : 0u;
            if (ztst != 1u)
            {
                const uint32_t storedZ = fastZ ? zSurface.read(vram, zpix)
                                               : readZ(vram, zbp, fbw, static_cast<uint32_t>(x), static_cast<uint32_t>(y));
                if (ztst == 2u ? !(static_cast<uint32_t>(z) >= storedZ) : !(static_cast<uint32_t>(z) > storedZ))
                    return;
            }

            if (writeMask.writesFramebuffer())
            {
                if (abe && !(pabe && (a & 0x80u) == 0u))
                {
                    const int dr = static_cast<int>(fbrgba & 0xFFu);
                    const int dg = static_cast<int>((fbrgba >> 8) & 0xFFu);
                    const int db = static_cast<int>((fbrgba >> 16) & 0xFFu);
                    const int da = static_cast<int>((fbrgba >> 24) & 0xFFu);
                    const int cAlpha = (csel == 0) ? a : (csel == 1) ? da : fix;
                    auto pick = [](uint8_t sel, int cs, int cd) -> int
                    { return sel == 0 ? cs : sel == 1 ? cd : 0; };
                    r = clampU8(((pick(asel, r, dr) - pick(bsel, r, dr)) * cAlpha >> 7) + pick(dsel, r, dr));
                    g = clampU8(((pick(asel, g, dg) - pick(bsel, g, dg)) * cAlpha >> 7) + pick(dsel, g, dg));
                    b = clampU8(((pick(asel, b, db) - pick(bsel, b, db)) * cAlpha >> 7) + pick(dsel, b, db));
                }

                if (writeMask.writeAlpha && fba)
                    a = static_cast<uint8_t>(a | 0x80u);

                u32 pixel = pack32(r, g, b, a);
                if (fbmsk != 0u)
                    pixel = (pixel & ~fbmsk) | (fbrgba & fbmsk);
                if (preserveDestinationAlpha)
                    pixel = (pixel & 0x00FFFFFFu) | (fbrgba & 0xFF000000u);
                if (fb16)
                    pixel = Rgba8888ToRgba5551(pixel);

                if (fastFrame)
                    frameSurface.write(vram, fpix, pixel);
                else
                    writeFrame(vram, fbp, fbw, static_cast<uint32_t>(x), static_cast<uint32_t>(y), pixel);
            }

            if (writeMask.writeDepth && !zmask)
            {
                if (fastZ)
                    zSurface.write(vram, zpix, static_cast<uint32_t>(z));
                else
                    writeZ(vram, zbp, fbw, static_cast<uint32_t>(x), static_cast<uint32_t>(y), static_cast<uint32_t>(z));
            }
        }
    };

    // CLUT entry for one index, read from local memory at draw time.
    uint32_t lookupClutEntry(const GSDrawState &state, uint8_t *vram, uint8_t index)
    {
        const auto &tex = state.context.tex0;
        const uint32_t clutIndex = resolveClutIndex(index, tex.cpsm, tex.csm, tex.csa, tex.psm);
        const uint32_t clutWidth = (state.texclut.cbw != 0u) ? static_cast<uint32_t>(state.texclut.cbw) : 1u;
        const uint32_t clutX = static_cast<uint32_t>(state.texclut.cou) + (clutIndex & 0x0Fu);
        const uint32_t clutY = static_cast<uint32_t>(state.texclut.cov) + (clutIndex >> 4);
        const uint32_t cbp = tex.cbp;

        switch (tex.cpsm)
        {
        case GS_PSM_CT32:
            return applyTexa(state.texa, tex.cpsm, GSMem::ReadCT32(vram, cbp, clutWidth, clutX, clutY));
        case GS_PSM_CT24:
            return applyTexa(state.texa, tex.cpsm, GSMem::ReadCT24(vram, cbp, clutWidth, clutX, clutY));
        case GS_PSM_CT16:
            return applyTexa(state.texa, tex.cpsm, Rgba5551ToRgba8888(GSMem::ReadCT16(vram, cbp, clutWidth, clutX, clutY)));
        case GS_PSM_CT16S:
            return applyTexa(state.texa, tex.cpsm, Rgba5551ToRgba8888(GSMem::ReadCT16S(vram, cbp, clutWidth, clutX, clutY)));
        default:
            break;
        }
        return 0xFFFF00FFu;
    }

    // Texture lookup state for one primitive. The CLUT is read once per
    // primitive instead of once per texel: a primitive's own pixels never
    // land in the CLUT it samples from (DQ8 keeps them in separate pages).
    struct TexSampler
    {
        enum Kind : uint8_t { Direct32, Direct16, Indexed, Invalid };

        uint8_t *vram = nullptr;
        int texW = 1, texH = 1;
        uint8_t wrapU = 0, wrapV = 0;
        uint16_t minU = 0, maxU = 0, minV = 0, maxV = 0;
        bool fst = false, linear = false;
        uint8_t psm = 0;
        uint32_t tbp0 = 0, tbw = 0;
        VramReadFn read = nullptr;
        Kind kind = Invalid;
        GSTexaReg texa{};
        Surface surface;
        bool fast = false;
        uint32_t clut[256];
        uint64_t clutId = 0u; // the same only for the same clut; 0: unknown
        uint64_t id = 0u;     // of this setup

        // The texel at already wrapped coordinates.
        inline uint32_t fetch(int u, int v) const
        {
            const u32 out = fast ? surface.read(vram, surface.pixel(static_cast<uint32_t>(u), static_cast<uint32_t>(v)))
                                 : read(vram, tbp0, tbw, static_cast<uint32_t>(u), static_cast<uint32_t>(v));
            return expand(out);
        }

        // Four texels: (uA, vA), (uB, vA), (uA, vB), (uB, vB), wrapped.
        inline void fetch4(int uA, int uB, int vA, int vB, uint32_t &c00, uint32_t &c10, uint32_t &c01, uint32_t &c11) const
        {
            if (fast)
            {
                const SurfaceRow rowA(surface, static_cast<uint32_t>(vA)), rowB(surface, static_cast<uint32_t>(vB));
                c00 = expand(surface.read(vram, rowA.pixel(static_cast<uint32_t>(uA))));
                c10 = expand(surface.read(vram, rowA.pixel(static_cast<uint32_t>(uB))));
                c01 = expand(surface.read(vram, rowB.pixel(static_cast<uint32_t>(uA))));
                c11 = expand(surface.read(vram, rowB.pixel(static_cast<uint32_t>(uB))));
            }
            else
            {
                c00 = fetch(uA, vA);
                c10 = fetch(uB, vA);
                c01 = fetch(uA, vB);
                c11 = fetch(uB, vB);
            }
        }

        inline uint32_t point(int sampleU, int sampleV) const
        {
            sampleU = wrapTextureCoordinate(sampleU, texW, wrapU, minU, maxU);
            sampleV = wrapTextureCoordinate(sampleV, texH, wrapV, minV, maxV);
            return fetch(sampleU, sampleV);
        }

        inline uint32_t expand(u32 out) const
        {
            switch (kind)
            {
            case Direct32:
                return applyTexa(texa, psm, out);
            case Direct16:
                return applyTexa(texa, psm, Rgba5551ToRgba8888(static_cast<u16>(out)));
            case Indexed:
                return clut[static_cast<u8>(out)];
            default:
                return 0xFFFF00FFu;
            }
        }

        inline uint32_t sample(float s, float t, float q, uint16_t u, uint16_t v) const
        {
            float texUf, texVf;
            if (fst)
            {
                texUf = static_cast<float>(u) / 16.0f;
                texVf = static_cast<float>(v) / 16.0f;
            }
            else
            {
                const float invQ = 1.0f / fabsQ(q);
                texUf = s * invQ * static_cast<float>(texW);
                texVf = t * invQ * static_cast<float>(texH);
            }

            if (!linear)
                return point(static_cast<int>(texUf), static_cast<int>(texVf));

            const float sampleU = texUf - 0.5f;
            const float sampleV = texVf - 0.5f;
            const int u0 = floorToInt(sampleU);
            const int v0 = floorToInt(sampleV);
            const float fx = sampleU - static_cast<float>(u0);
            const float fy = sampleV - static_cast<float>(v0);

            uint32_t c00, c10, c01, c11;
            fetch4(wrapTextureCoordinate(u0, texW, wrapU, minU, maxU), wrapTextureCoordinate(u0 + 1, texW, wrapU, minU, maxU),
                   wrapTextureCoordinate(v0, texH, wrapV, minV, maxV), wrapTextureCoordinate(v0 + 1, texH, wrapV, minV, maxV),
                   c00, c10, c01, c11);

            uint32_t result = 0u;
            for (uint32_t shift = 0u; shift < 32u; shift += 8u)
            {
                result |= static_cast<uint32_t>(lerpTexel((c00 >> shift) & 0xFFu, (c10 >> shift) & 0xFFu,
                                                          (c01 >> shift) & 0xFFu, (c11 >> shift) & 0xFFu, fx, fy))
                          << shift;
            }
            return result;
        }
    };

    void setupPixelPipe(PixelPipe &pipe, const GSDrawState &state, uint8_t *vram,
                        const VramReadFn *readFns, const VramWriteFn *writeFns)
    {
        const auto &ctx = state.context;
        pipe.vram = vram;
        pipe.sx0 = ctx.scissor.x0;
        pipe.sx1 = ctx.scissor.x1;
        pipe.sy0 = ctx.scissor.y0;
        pipe.sy1 = ctx.scissor.y1;
        pipe.fge = state.prim.fge;
        pipe.fogR = state.fogR;
        pipe.fogG = state.fogG;
        pipe.fogB = state.fogB;
        pipe.fbp = GSInternal::framePageBaseToBlock(ctx.frame.fbp);
        pipe.fbw = std::max<u32>(ctx.frame.fbw, 1u);
        pipe.fpsm = ctx.frame.psm;
        pipe.zbp = GSInternal::framePageBaseToBlock(ctx.zbuf.zbp);
        pipe.zpsm = ctx.zbuf.psm;
        pipe.fb16 = bitsPerPixel(static_cast<uint8_t>(pipe.fpsm)) == 16;
        pipe.fbCt24 = pipe.fpsm == GS_PSM_CT24;
        pipe.readFrame = readFns[pipe.fpsm & 0x3Fu];
        pipe.writeFrame = writeFns[pipe.fpsm & 0x3Fu];
        pipe.readZ = readFns[pipe.zpsm & 0x3Fu];
        pipe.writeZ = writeFns[pipe.zpsm & 0x3Fu];
        pipe.test = ctx.test;
        pipe.alphaTest = (ctx.test & 0x1u) != 0u;
        pipe.atst = static_cast<uint8_t>((ctx.test >> 1) & 0x7u);
        pipe.aref = static_cast<uint8_t>((ctx.test >> 4) & 0xFFu);
        // classifyAlphaTest's answer for a failing pixel. atst 1 (ALWAYS)
        // never fails, so any value that fails gives the same mask.
        pipe.failMask = classifyAlphaTest(ctx.test | 0x1u, 0u, static_cast<uint8_t>(pipe.fpsm));
        if (pipe.atst != 1u && passesAlphaTest(ctx.test | 0x1u, 0u))
        {
            // Value 0 passes this comparison; find one that fails.
            for (int v = 1; v < 256; ++v)
                if (!passesAlphaTest(ctx.test | 0x1u, static_cast<uint8_t>(v)))
                {
                    pipe.failMask = classifyAlphaTest(ctx.test | 0x1u, static_cast<uint8_t>(v), static_cast<uint8_t>(pipe.fpsm));
                    break;
                }
        }
        pipe.dateRead = ((ctx.test >> 14) & 0x1u) != 0u &&
                        (pipe.fpsm == GS_PSM_CT32 || pipe.fpsm == GS_PSM_CT16 || pipe.fpsm == GS_PSM_CT16S);
        pipe.ztst = static_cast<uint32_t>((ctx.test >> 17) & 3u);
        pipe.abe = state.prim.abe;
        pipe.pabe = state.pabe;
        pipe.asel = static_cast<uint8_t>(ctx.alpha & 3u);
        pipe.bsel = static_cast<uint8_t>((ctx.alpha >> 2) & 3u);
        pipe.csel = static_cast<uint8_t>((ctx.alpha >> 4) & 3u);
        pipe.dsel = static_cast<uint8_t>((ctx.alpha >> 6) & 3u);
        // (A - A) * C + Cs is no blending at all.
        if (pipe.asel == pipe.bsel && pipe.dsel == 0u)
            pipe.abe = false;
        pipe.fix = static_cast<uint8_t>((ctx.alpha >> 32) & 0xFFu);
        pipe.fba = (ctx.fba & 0x1ull) != 0ull && ctx.frame.psm != GS_PSM_CT24;
        pipe.fbmsk = ctx.frame.fbmsk;
        pipe.zmask = ctx.zbuf.zmask;
        // Direct addressing where it does exactly what the GSMem functions
        // do. Z24 has its own way (ZWriteZ24).
        pipe.fastFrame = writableKind(pixelKindOf(pipe.fpsm)) && pipe.frameSurface.setup(pipe.fpsm, pipe.fbp, pipe.fbw);
        const bool zSurface = writableKind(pixelKindOf(pipe.zpsm)) && pipe.zSurface.setup(pipe.zpsm, pipe.zbp, pipe.fbw);
        pipe.fastZ = pipe.zpsm != GS_PSM_Z24 && zSurface;
        const bool z24 = pipe.zpsm == GS_PSM_Z24 && zSurface;

        pipe.zWrite = pipe.zmask ? PixelPipe::ZNone : pipe.fastZ ? PixelPipe::ZSurface : PixelPipe::ZWriteZ24;
        const bool standardBlend = !pipe.pabe && pipe.asel == 0 && pipe.bsel == 1 && pipe.csel == 0 && pipe.dsel == 1;
        pipe.simple = !pipe.fge && (!pipe.alphaTest || pipe.atst == 1) && ((ctx.test >> 14) & 0x1u) == 0u &&
                      pipe.ztst == 1u && pipe.fbmsk == 0u && !pipe.fba && pipe.fastFrame &&
                      (pipe.fpsm == GS_PSM_CT32 || pipe.fpsm == GS_PSM_CT24) && (!pipe.abe || standardBlend) &&
                      (pipe.zmask || pipe.fastZ || z24);
    }

    inline bool isFourBitIndexed(uint8_t psm)
    {
        return psm == GS_PSM_T4 || psm == GS_PSM_T4HL || psm == GS_PSM_T4HH;
    }

    // The CLUT for a primitive, as lookupClutEntry would read it entry by
    // entry, from a per-thread cache: the entries' addresses are worked out
    // once per CLUT layout, and the expanded table is reused while the raw
    // words in local memory are still the same. False when the CLUT format
    // has no direct addressing (then the caller reads it the slow way).
    bool loadClutCached(TexSampler &sampler, const GSDrawState &state, uint8_t *vram, uint32_t entries)
    {
        const auto &tex = state.context.tex0;
        if (tex.cpsm != GS_PSM_CT32 && tex.cpsm != GS_PSM_CT24 && tex.cpsm != GS_PSM_CT16 && tex.cpsm != GS_PSM_CT16S)
            return false;
        struct Entry
        {
            uint64_t key = ~0ull;
            uint64_t texa = ~0ull;
            uint32_t count = 0u;
            Surface surface;
            uint32_t pix[256];
            uint32_t raw[256];
            uint32_t clut[256];
            uint64_t id = 0u;
        };
        static std::atomic<uint64_t> ids{0u};
        thread_local Entry cache[8];
        thread_local unsigned next = 0u;
        const uint32_t clutWidth = (state.texclut.cbw != 0u) ? static_cast<uint32_t>(state.texclut.cbw) : 1u;
        const uint64_t key = static_cast<uint64_t>(tex.cbp) | (static_cast<uint64_t>(tex.cpsm) << 14) |
                             (static_cast<uint64_t>(tex.csm) << 20) | (static_cast<uint64_t>(tex.csa) << 21) |
                             (static_cast<uint64_t>(tex.psm) << 26) | (static_cast<uint64_t>(clutWidth) << 32) |
                             (static_cast<uint64_t>(state.texclut.cou) << 40) | (static_cast<uint64_t>(state.texclut.cov) << 48);
        uint64_t texa;
        static_assert(sizeof(GSTexaReg) <= sizeof(uint64_t));
        texa = 0u;
        std::memcpy(&texa, &state.texa, sizeof(GSTexaReg));
        Entry *entry = nullptr;
        for (Entry &e : cache)
            if (e.key == key && e.count == entries)
            {
                entry = &e;
                break;
            }
        if (!entry)
        {
            entry = &cache[next++ % 8u];
            entry->key = ~0ull;
            if (!entry->surface.setup(tex.cpsm, tex.cbp, clutWidth))
                return false;
            for (uint32_t i = 0; i < entries; ++i)
            {
                const uint32_t clutIndex = resolveClutIndex(static_cast<uint8_t>(i), tex.cpsm, tex.csm, tex.csa, tex.psm);
                const uint32_t clutX = static_cast<uint32_t>(state.texclut.cou) + (clutIndex & 0x0Fu);
                const uint32_t clutY = static_cast<uint32_t>(state.texclut.cov) + (clutIndex >> 4);
                entry->pix[i] = entry->surface.pixel(clutX, clutY);
            }
            entry->key = key;
            entry->count = entries;
            entry->texa = ~0ull;
        }
        bool same = entry->texa == texa;
        for (uint32_t i = 0; i < entries; ++i)
        {
            const uint32_t raw = entry->surface.read(vram, entry->pix[i]);
            if (raw != entry->raw[i])
            {
                same = false;
                entry->raw[i] = raw;
            }
        }
        if (!same)
        {
            for (uint32_t i = 0; i < entries; ++i)
            {
                const uint32_t raw = entry->raw[i];
                entry->clut[i] = (tex.cpsm == GS_PSM_CT32 || tex.cpsm == GS_PSM_CT24)
                                     ? applyTexa(state.texa, tex.cpsm, raw)
                                     : applyTexa(state.texa, tex.cpsm, Rgba5551ToRgba8888(static_cast<u16>(raw)));
            }
            entry->texa = texa;
            entry->id = ids.fetch_add(1u, std::memory_order_relaxed) + 1u;
        }
        std::memcpy(sampler.clut, entry->clut, entries * sizeof(uint32_t));
        sampler.clutId = entry->id;
        return true;
    }

    // The palette of an indexed texture as it is in local memory now.
    void loadClut(TexSampler &sampler, const GSDrawState &state, uint8_t *vram)
    {
        const uint32_t entries = isFourBitIndexed(state.context.tex0.psm) ? 16u : 256u;
        sampler.clutId = 0u;
        if (!loadClutCached(sampler, state, vram, entries))
            for (uint32_t i = 0; i < entries; ++i)
                sampler.clut[i] = lookupClutEntry(state, vram, static_cast<uint8_t>(i));
    }

    // Without `clut` the palette is left for loadClut.
    void setupTexSampler(TexSampler &sampler, const GSDrawState &state, uint8_t *vram, const VramReadFn *readFns, bool clut = true)
    {
        const auto &ctx = state.context;
        const auto &tex = ctx.tex0;
        static std::atomic<uint64_t> ids{0u};
        sampler.id = ids.fetch_add(1u, std::memory_order_relaxed) + 1u;
        sampler.vram = vram;
        sampler.texW = state.textureWidth;
        sampler.texH = state.textureHeight;
        const uint64_t clamp = ctx.clamp;
        sampler.wrapU = static_cast<uint8_t>(clamp & 0x3u);
        sampler.wrapV = static_cast<uint8_t>((clamp >> 2) & 0x3u);
        sampler.minU = static_cast<uint16_t>((clamp >> 4) & 0x3FFu);
        sampler.maxU = static_cast<uint16_t>((clamp >> 14) & 0x3FFu);
        sampler.minV = static_cast<uint16_t>((clamp >> 24) & 0x3FFu);
        sampler.maxV = static_cast<uint16_t>((clamp >> 34) & 0x3FFu);
        sampler.fst = state.prim.fst;
        sampler.linear = state.linearFilter;
        sampler.psm = tex.psm;
        sampler.tbp0 = tex.tbp0;
        sampler.tbw = tex.tbw;
        sampler.read = readFns[tex.psm & 0x3Fu];
        sampler.fast = sampler.surface.setup(tex.psm, tex.tbp0, tex.tbw);
        sampler.texa = state.texa;
        switch (tex.psm)
        {
        case GS_PSM_CT32:
        case GS_PSM_Z32:
        case GS_PSM_CT24:
        case GS_PSM_Z24:
            sampler.kind = TexSampler::Direct32;
            break;
        case GS_PSM_CT16:
        case GS_PSM_CT16S:
        case GS_PSM_Z16:
        case GS_PSM_Z16S:
            sampler.kind = TexSampler::Direct16;
            break;
        case GS_PSM_T8:
        case GS_PSM_T8H:
        case GS_PSM_T4:
        case GS_PSM_T4HL:
        case GS_PSM_T4HH:
            sampler.kind = TexSampler::Indexed;
            if (clut)
                loadClut(sampler, state, vram);
            break;
        default:
            sampler.kind = TexSampler::Invalid;
            break;
        }
    }

    // Rows are dealt to raster threads in bands of 8, which keeps each GS
    // block (8 rows of a 32-bit page, 8 of a 16-bit one) on one thread.
    inline bool ownsRow(int y, int band, int bands)
    {
        return bands <= 1 || (static_cast<uint32_t>(y) >> 3) % static_cast<uint32_t>(bands) == static_cast<uint32_t>(band);
    }

    // The common DQ8 sprites (clears, screen copies, the bilinear upscale,
    // FMV frames) without the per-pixel decoding of PixelPipe::write and
    // TexSampler::sample: same arithmetic, in the same order, so the same
    // pixels. Only for pipe.simple and, when textured, fst coordinates and a
    // Surface-addressed 32-bit or indexed texture.
    struct SpriteSpan
    {
        int drawX0, drawY0, drawX1, drawY1;
        int unclippedX0, unclippedY0;
        float spriteW, spriteH;
        float u0f, v0f, u1f, v1f;
        uint32_t z;
        uint8_t r, g, b, a;
        // Bilinear texels may be reused across a row (clamped texture, no
        // depth written) where that row writes none of the texture's pages:
        // texture columns [texColLo, texColHi] of whole pages.
        bool cacheTexels;
        uint32_t texColLo, texColHi;
    };

    // GS pages (8 KB each, 512 in local memory) [base + lo, base + hi] and
    // [base2 + lo2, base2 + hi2] may share one. Ranges that wrap around the
    // end of memory count as overlapping.
    inline bool pageRangesOverlap(uint32_t lo1, uint32_t hi1, uint32_t lo2, uint32_t hi2)
    {
        constexpr uint32_t kPages = static_cast<uint32_t>(GSMem::MEMORY_SIZE) / 8192u;
        if ((lo1 / kPages) != (hi1 / kPages) || (lo2 / kPages) != (hi2 / kPages))
            return true;
        lo1 %= kPages;
        hi1 %= kPages;
        lo2 %= kPages;
        hi2 %= kPages;
        return lo1 <= hi2 && lo2 <= hi1;
    }

    // What the columns of a sprite depend on. The same big sprites come back
    // every frame, and a slice of the frame at a time (drawTogether).
    struct ColumnsKey
    {
        std::array<uint8_t, 8> pages{}; // the page sizes of the surfaces
        int x0 = 0, x1 = -1, unclippedX0 = 0;
        float spriteW = 0.0f, u0f = 0.0f, u1f = 0.0f;
        int texW = 0;
        uint32_t wrapU = 0u, minU = 0u, maxU = 0u;
        bool linear = false;

        bool operator==(const ColumnsKey &) const = default;
    };

    // The last few column tables of a thread. `made` tells whether the one
    // returned has to be filled in.
    template <class Columns>
    Columns &recentColumns(const ColumnsKey &key, bool &made)
    {
        constexpr unsigned kRecent = 32u;
        thread_local std::array<Columns, kRecent> recent;
        thread_local std::array<ColumnsKey, kRecent> keys;
        thread_local unsigned oldest = 0u;
        made = false;
        for (unsigned i = 0u; i < kRecent; ++i)
            if (keys[i] == key)
                return recent[i];
        made = true;
        const unsigned i = oldest++ % kRecent;
        keys[i] = key;
        return recent[i];
    }

    // Per-sprite column tables for drawSpriteFast: everything that depends on
    // x alone is worked out once instead of once per row.
    struct SpriteColumns
    {
        std::vector<SurfaceRow::Column> frame, z, tex0, tex1;
        std::vector<int> u0;
        std::vector<uint32_t> wx;
        // pair[i]: pixels i and i+1 are adjacent 32-bit words in the frame
        // (and in the texture), so they can be read and written as one.
        std::vector<uint8_t> pair;
        // run[i]: an 8-pixel run starts at i (surfaceRuns8 frame): 1 with
        // the texels a run too, 2 with them one pixel on (the last one the
        // first of the next texel run).
        std::vector<uint8_t> run;
        // No wx but 0; whether `pair` and `run` are filled in.
        bool level = true, pairs = false, runs = false;
    };

    // What a look at a whole page of a surface's table found, kept: each kind
    // has a table for each of the 32 blocks of a page a surface can start at,
    // and an upload asks for a different one every time.
    class PageAnswers
    {
    public:
        template <typename Look>
        bool of(const u16 *table, uint32_t w, uint32_t h, Look &&look)
        {
            const uintptr_t place = reinterpret_cast<uintptr_t>(table) / (size_t(w) * h * sizeof(u16));
            Entry &entry = m_entries[(place ^ (place >> 6)) % m_entries.size()];
            if (entry.table != table || entry.w != w || entry.h != h)
                entry = {table, w, h, look()};
            return entry.ok;
        }

    private:
        struct Entry
        {
            const u16 *table;
            uint32_t w, h;
            bool ok;
        };
        std::array<Entry, 256> m_entries{};
    };

    // Whether every even pixel x of every row of a 32-bit surface's page is
    // followed by its neighbour x+1 in the next word (true for PSMCT32/24).
    bool surfacePairsAdjacent(const Surface &surface)
    {
        if (!surface.table || (surface.kind != PixelKind::P32 && surface.kind != PixelKind::P24))
            return false;
        thread_local PageAnswers answers;
        const uint32_t w = 1u << surface.pageWShift, h = 1u << surface.pageHShift;
        return answers.of(surface.table, w, h, [&] {
            bool ok = (w % 2u) == 0u;
            for (uint32_t y = 0; ok && y < h; ++y)
                for (uint32_t x = 0; ok && x < w; x += 2u)
                {
                    const uint32_t a = surface.table[y * w + x], b = surface.table[y * w + x + 1u];
                    ok = (a % 2u) == 0u && b == a + 1u;
                }
            return ok;
        });
    }

    // Whether, in every row of a page of a 32-bit surface, the 8 pixels at
    // x a multiple of 8 are four word pairs 16 bytes apart: pixel x+2k(+1)
    // at word w+4k(+1), w = the word of x, and all eight inside one aligned
    // 16-word block (true for PSMCT32/24: a row of an 8x2 column).
    // alphaKinds: also T8H/T4HL/T4HH, which live in the alpha byte of the
    // CT32 layout (only the upload writer handles those as runs).
    bool surfaceRuns8(const Surface &surface, bool alphaKinds = false)
    {
        const bool alpha = surface.kind == PixelKind::P8H || surface.kind == PixelKind::P4HL ||
                           surface.kind == PixelKind::P4HH;
        if (!surface.table || (surface.kind != PixelKind::P32 && surface.kind != PixelKind::P24 && !(alphaKinds && alpha)))
            return false;
        thread_local PageAnswers answers;
        const uint32_t w = 1u << surface.pageWShift, h = 1u << surface.pageHShift;
        return answers.of(surface.table, w, h, [&] {
            bool ok = (w % 8u) == 0u;
            for (uint32_t y = 0; ok && y < h; ++y)
                for (uint32_t x = 0; ok && x < w; x += 8u)
                {
                    const uint32_t base = surface.table[y * w + x];
                    ok = (base % 16u) <= 2u;
                    for (uint32_t k = 0; ok && k < 4u; ++k)
                        ok = surface.table[y * w + x + 2u * k] == base + 4u * k &&
                             surface.table[y * w + x + 2u * k + 1u] == base + 4u * k + 1u;
                }
            return ok;
        });
    }

    // Columns i..i+7 of a sprite start an 8-pixel run (surfaceRuns8): x a
    // multiple of 8 and the next seven in order in the same page.
    inline bool columnsRun8(const std::vector<SurfaceRow::Column> &c, size_t i)
    {
        const SurfaceRow::Column &a = c[i];
        if ((a.index % 8u) != 0u)
            return false;
        for (uint32_t k = 1; k < 8u; ++k)
            if (c[i + k].pageOffset != a.pageOffset || c[i + k].index != a.index + k)
                return false;
        return true;
    }

    // Whether, in every page of a 32-bit surface, the 8x2 pixels at x a
    // multiple of 8 and y even are 16 consecutive words starting (16-word
    // aligned) at the word of (x, y): the PSMCT32/Z32 column.
    bool surfaceColumns16(const Surface &surface)
    {
        // The H formats address 32-bit words too (their pixel is a byte or
        // nibble of the word).
        const bool wordPixels = surface.kind == PixelKind::P32 || surface.kind == PixelKind::P24 ||
                                surface.kind == PixelKind::P8H || surface.kind == PixelKind::P4HL || surface.kind == PixelKind::P4HH;
        if (!surface.table || !wordPixels)
            return false;
        thread_local PageAnswers answers;
        const uint32_t w = 1u << surface.pageWShift, h = 1u << surface.pageHShift;
        return answers.of(surface.table, w, h, [&] {
            bool ok = (w % 8u) == 0u && (h % 2u) == 0u;
            for (uint32_t y = 0; ok && y < h; y += 2u)
                for (uint32_t x = 0; ok && x < w; x += 8u)
                {
                    const uint32_t first = surface.table[y * w + x];
                    uint32_t seen = 0u;
                    ok = (first % 16u) == 0u;
                    for (uint32_t j = 0; ok && j < 2u; ++j)
                        for (uint32_t i = 0; ok && i < 8u; ++i)
                        {
                            const uint32_t v = surface.table[(y + j) * w + x + i];
                            ok = v >= first && v < first + 16u && !(seen & (1u << (v - first)));
                            seen |= 1u << (v - first);
                        }
                }
            return ok;
        });
    }

    // Linear page span [lo, hi] holding rectangle (x0..x1, y0..y1) of a surface.
    inline void surfacePageSpan(const Surface &s, int x0, int y0, int x1, int y1, uint32_t &lo, uint32_t &hi)
    {
        lo = s.basePage + (static_cast<uint32_t>(y0) >> s.pageHShift) * s.pagesPerRow + (static_cast<uint32_t>(x0) >> s.pageWShift);
        hi = s.basePage + (static_cast<uint32_t>(y1) >> s.pageHShift) * s.pagesPerRow + (static_cast<uint32_t>(x1) >> s.pageWShift);
    }

    inline bool columnsPair(const SurfaceRow::Column &a, const SurfaceRow::Column &b)
    {
        return a.pageOffset == b.pageOffset && (a.index % 2u) == 0u && b.index == a.index + 1u;
    }

    // Vertical-only bilinear (wx = 0) for two pixels at once: lerpTexels16
    // with c10 = c00 and c11 = c01 is ((c00 (16-wy) + c01 wy) * 16 + 128) >> 8
    // per channel, i.e. (c00 (16-wy) + c01 wy + 8) >> 4 (at most 4088, so
    // 16-bit lanes hold it).
    inline uint64_t lerpRows2(uint64_t t0, uint64_t t1, uint32_t wy)
    {
#if defined(__aarch64__)
        // umull/umlal per byte, then vrshrn #4 is (x + 8) >> 4.
        uint16x8_t acc = vmull_u8(vcreate_u8(t0), vdup_n_u8(static_cast<uint8_t>(16u - wy)));
        acc = vmlal_u8(acc, vcreate_u8(t1), vdup_n_u8(static_cast<uint8_t>(wy)));
        return vget_lane_u64(vreinterpret_u64_u8(vrshrn_n_u16(acc, 4)), 0);
#endif
        constexpr uint64_t kM = 0x00FF00FF00FF00FFull, kR = 0x0008000800080008ull;
        const uint64_t iy = 16u - wy;
        const uint64_t lo = (((t0 & kM) * iy + (t1 & kM) * wy + kR) >> 4) & kM;
        const uint64_t hi = ((((t0 >> 8) & kM) * iy + ((t1 >> 8) & kM) * wy + kR) >> 4) & kM;
        return lo | (hi << 8);
    }

    // One 8-pixel run (surfaceRuns8) of an identity-textured sprite: four
    // word pairs 16 bytes apart in the frame, from four 16 bytes apart in
    // the texel row(s). t1 is the second texel row for a vertical-only
    // bilinear step (weight wy), or null. Same bytes as four pair steps when
    // the frame block is none of the texel blocks.
    inline void runPairs4(uint8_t *dst, const uint8_t *t0, const uint8_t *t1, uint32_t wy, bool p24)
    {
#if defined(__aarch64__)
        uint8x16_t lo = vcombine_u8(vld1_u8(t0), vld1_u8(t0 + 16u)), hi = vcombine_u8(vld1_u8(t0 + 32u), vld1_u8(t0 + 48u));
        if (t1)
        {
            const uint8x16_t iy8 = vdupq_n_u8(static_cast<uint8_t>(16u - wy)), wy8 = vdupq_n_u8(static_cast<uint8_t>(wy));
            const uint8x16_t b0 = vcombine_u8(vld1_u8(t1), vld1_u8(t1 + 16u)), b1 = vcombine_u8(vld1_u8(t1 + 32u), vld1_u8(t1 + 48u));
            const uint16x8_t s0 = vmlal_u8(vmull_u8(vget_low_u8(lo), vget_low_u8(iy8)), vget_low_u8(b0), vget_low_u8(wy8));
            const uint16x8_t s1 = vmlal_high_u8(vmull_high_u8(lo, iy8), b0, wy8);
            const uint16x8_t s2 = vmlal_u8(vmull_u8(vget_low_u8(hi), vget_low_u8(iy8)), vget_low_u8(b1), vget_low_u8(wy8));
            const uint16x8_t s3 = vmlal_high_u8(vmull_high_u8(hi, iy8), b1, wy8);
            lo = vrshrn_high_n_u16(vrshrn_n_u16(s0, 4), s1, 4);
            hi = vrshrn_high_n_u16(vrshrn_n_u16(s2, 4), s3, 4);
        }
        if (p24)
        {
            const uint8x16_t keep = vreinterpretq_u8_u32(vdupq_n_u32(0xFF000000u));
            lo = vbslq_u8(keep, vcombine_u8(vld1_u8(dst), vld1_u8(dst + 16u)), lo);
            hi = vbslq_u8(keep, vcombine_u8(vld1_u8(dst + 32u), vld1_u8(dst + 48u)), hi);
        }
        vst1_u8(dst, vget_low_u8(lo));
        vst1_u8(dst + 16u, vget_high_u8(lo));
        vst1_u8(dst + 32u, vget_low_u8(hi));
        vst1_u8(dst + 48u, vget_high_u8(hi));
#else
        for (uint32_t k = 0; k < 4u; ++k)
        {
            uint64_t t;
            std::memcpy(&t, t0 + k * 16u, 8u);
            if (t1)
            {
                uint64_t b;
                std::memcpy(&b, t1 + k * 16u, 8u);
                t = lerpRows2(t, b, wy);
            }
            if (p24)
            {
                uint64_t old;
                std::memcpy(&old, dst + k * 16u, 8u);
                t = (old & 0xFF000000FF000000ull) | (t & 0x00FFFFFF00FFFFFFull);
            }
            std::memcpy(dst + k * 16u, &t, 8u);
        }
#endif
    }

    // Byte offset of a run's first word (surfaceRuns8 keeps all eight in
    // the 64-byte block of that word, so the block never wraps).
    inline uint32_t runOffset(uint32_t pix)
    {
        constexpr uint32_t kMem = static_cast<uint32_t>(GSMem::MEMORY_SIZE);
        return ((pix * 4u) & (kMem - 64u)) + (pix % 16u) * 4u;
    }

    template <bool Tex, bool Linear, bool Indexed, bool Blend, PixelPipe::ZWrite ZW>
    void drawSpriteFast(const SpriteSpan &span, const GSTex0Reg &tex, const PixelPipe &pipe, const TexSampler &sampler,
                        int band, int bands, int yMin, int yMax)
    {
        constexpr uint32_t kMem = static_cast<uint32_t>(GSMem::MEMORY_SIZE);
        uint8_t *const vram = pipe.vram;
        const bool fbCt24 = pipe.fbCt24;
        const bool frameP24 = pipe.frameSurface.kind == PixelKind::P24;
        const bool texP24 = sampler.surface.kind == PixelKind::P24;

        // Rows this thread draws; nothing to set up without any.
        int firstRow = std::max(span.drawY0, yMin);
        while (firstRow <= std::min(span.drawY1, yMax) && !ownsRow(firstRow, band, bands))
            ++firstRow;
        if (firstRow > std::min(span.drawY1, yMax))
            return;

        const size_t n = static_cast<size_t>(span.drawX1 - span.drawX0 + 1);
        ColumnsKey key;
        key.x0 = span.drawX0;
        key.x1 = span.drawX1;
        const auto pagesOf = [&key](size_t at, const Surface &surface)
        {
            key.pages[at] = static_cast<uint8_t>(surface.pageWShift);
            key.pages[at + 1u] = static_cast<uint8_t>(surface.pageHShift);
        };
        pagesOf(0u, pipe.frameSurface);
        if constexpr (ZW != PixelPipe::ZNone)
            pagesOf(2u, pipe.zSurface);
        if constexpr (Tex)
        {
            pagesOf(6u, sampler.surface);
            key.unclippedX0 = span.unclippedX0;
            key.spriteW = span.spriteW;
            key.u0f = span.u0f;
            key.u1f = span.u1f;
            key.texW = sampler.texW;
            key.wrapU = sampler.wrapU;
            key.minU = sampler.minU;
            key.maxU = sampler.maxU;
            key.linear = Linear;
        }
        bool made;
        SpriteColumns &cols = recentColumns<SpriteColumns>(key, made);
        if (made)
        {
            cols.level = true;
            cols.pairs = cols.runs = false;
            cols.frame.resize(n);
            if constexpr (ZW != PixelPipe::ZNone)
                cols.z.resize(n);
            if constexpr (Tex)
            {
                cols.tex0.resize(n);
                if constexpr (Linear)
                {
                    cols.tex1.resize(n);
                    cols.u0.resize(n);
                    cols.wx.resize(n);
                }
            }
            auto wrapU = [&](int u) -> uint32_t
            {
                return static_cast<uint32_t>(wrapTextureCoordinate(u, sampler.texW, sampler.wrapU, sampler.minU, sampler.maxU));
            };
            for (size_t i = 0; i < n; ++i)
            {
                const int x = span.drawX0 + static_cast<int>(i);
                cols.frame[i] = SurfaceRow::column(pipe.frameSurface, static_cast<uint32_t>(x));
                if constexpr (ZW != PixelPipe::ZNone)
                    cols.z[i] = SurfaceRow::column(pipe.zSurface, static_cast<uint32_t>(x));
                if constexpr (Tex)
                {
                    const float tx = (static_cast<float>(x - span.unclippedX0) + 0.5f) / span.spriteW;
                    const float texUf = span.u0f + (span.u1f - span.u0f) * tx;
                    const int fixedU = clampInt(static_cast<int>((texUf * 16.0f) + 0.5f), 0, 0xFFFF);
                    const float sampleUf = static_cast<float>(static_cast<uint16_t>(fixedU)) / 16.0f;
                    if constexpr (Linear)
                    {
                        const float sampleU = sampleUf - 0.5f;
                        const int u0 = floorToInt(sampleU);
                        const float fx = sampleU - static_cast<float>(u0);
                        cols.u0[i] = u0;
                        cols.wx[i] = static_cast<uint32_t>(fx * 16.0f);
                        cols.level = cols.level && cols.wx[i] == 0u;
                        cols.tex0[i] = SurfaceRow::column(sampler.surface, wrapU(u0));
                        cols.tex1[i] = SurfaceRow::column(sampler.surface, wrapU(u0 + 1));
                    }
                    else
                    {
                        cols.tex0[i] = SurfaceRow::column(sampler.surface, wrapU(static_cast<int>(sampleUf)));
                    }
                }
            }
        }

        // Two pixels per step where nothing per pixel needs more than the
        // 32-bit word: no blending, no depth, texels used as they are.
        bool pairMode = false;
        // The texel is the pixel: CT32 texture, alpha from the texture, and
        // DECAL or MODULATE by 128 (both give back t exactly).
        bool identity = false;
        if constexpr (Tex && !Indexed)
            identity = sampler.psm == GS_PSM_CT32 && !texP24 && tex.tcc != 0u &&
                       (tex.tfx == 1u ||
                        (tex.tfx == 0u && span.r == 128u && span.g == 128u && span.b == 128u && span.a == 128u));
        bool zPairs = false;
        if constexpr (ZW == PixelPipe::ZWriteZ24)
            zPairs = surfacePairsAdjacent(pipe.zSurface);
        if constexpr (!Blend && !Indexed)
        {
            pairMode = n >= 2u && surfacePairsAdjacent(pipe.frameSurface);
            if constexpr (Tex)
            {
                pairMode = pairMode && identity && surfacePairsAdjacent(sampler.surface);
                if constexpr (Linear)
                    pairMode = pairMode && cols.level;
            }
            if (pairMode && !cols.pairs)
            {
                cols.pairs = true;
                cols.pair.assign(n, 0u);
                for (size_t i = 0; i + 1u < n; ++i)
                {
                    // 1: frame and texel pairs both adjacent; 2: frame only
                    // (the two texels are read one by one).
                    uint8_t kind = columnsPair(cols.frame[i], cols.frame[i + 1u]) ? 1u : 0u;
                    if constexpr (Tex)
                        if (kind && !columnsPair(cols.tex0[i], cols.tex0[i + 1u]))
                            kind = 2u;
                    cols.pair[i] = kind;
                }
            }
        }

        // Whole 8-pixel runs where frame and texture rows are both PSMCT32
        // style (four word pairs per run).
        bool runMode = false;
        if constexpr (Tex && !Blend && !Indexed && ZW == PixelPipe::ZNone)
            runMode = pairMode && n >= 8u && surfaceRuns8(pipe.frameSurface) && surfaceRuns8(sampler.surface);
        if (runMode && !cols.runs)
        {
            cols.runs = true;
            cols.run.assign(n, 0u);
            for (size_t i = 0; i + 8u <= n; ++i)
            {
                if ((cols.frame[i].index % 8u) != 0u || !columnsRun8(cols.frame, i))
                    continue;
                const SurfaceRow::Column &t = cols.tex0[i];
                bool consecutive = true;
                for (uint32_t k = 1; consecutive && k < 8u; ++k)
                    consecutive = cols.tex0[i + k].pageOffset == t.pageOffset && cols.tex0[i + k].index == t.index + k;
                if (consecutive && (t.index % 8u) == 0u)
                    cols.run[i] = 1u;
                else if (consecutive && (t.index % 8u) == 1u)
                    cols.run[i] = 2u;
            }
        }

        auto texel = [&](const SurfaceRow &row, const SurfaceRow::Column &c) -> uint32_t
        {
            const uint32_t pix = row.pixel(c);
            if constexpr (Indexed)
                return sampler.clut[static_cast<u8>(sampler.surface.read(vram, pix))];
            else
            {
                uint32_t v;
                std::memcpy(&v, vram + ((pix * 4u) & (kMem - 4u)), 4u);
                if (texP24)
                    v &= 0x00FFFFFFu;
                return applyTexa(sampler.texa, sampler.psm, v);
            }
        };
        auto texRow = [&](int v) -> SurfaceRow
        {
            v = wrapTextureCoordinate(v, sampler.texH, sampler.wrapV, sampler.minV, sampler.maxV);
            return SurfaceRow(sampler.surface, static_cast<uint32_t>(v));
        };

        // Untextured, unblended fills (clears): whole 8x2 columns of a row
        // pair at once. Pixels may then be written in another order, which
        // is the same only where colour and depth never share a page.
        bool colFill = false;
        if constexpr (!Tex && !Blend)
        {
            colFill = n >= 8u && surfaceColumns16(pipe.frameSurface);
            if constexpr (ZW == PixelPipe::ZSurface)
                colFill = false;
            if constexpr (ZW == PixelPipe::ZWriteZ24)
            {
                colFill = colFill && surfaceColumns16(pipe.zSurface);
                if (colFill)
                {
                    uint32_t flo, fhi, zlo, zhi;
                    surfacePageSpan(pipe.frameSurface, span.drawX0, span.drawY0, span.drawX1, span.drawY1, flo, fhi);
                    surfacePageSpan(pipe.zSurface, span.drawX0, span.drawY0, span.drawX1, span.drawY1, zlo, zhi);
                    colFill = !pageRangesOverlap(flo, fhi, zlo, zhi);
                }
            }
        }
        const int lastRow = std::min(span.drawY1, yMax);

        for (int y = firstRow; y <= span.drawY1; ++y)
        {
            if (y < yMin || y > yMax || !ownsRow(y, band, bands))
                continue;
            if constexpr (!Tex && !Blend)
            {
                if (colFill && (y % 2) == 0 && y + 1 <= lastRow && ownsRow(y + 1, band, bands))
                {
                    const uint32_t color = pack32(span.r, span.g, span.b, span.a);
                    const uint32_t zval = span.z & 0x00FFFFFFu;
                    SurfaceRow fr[2], zr[2];
                    for (int j = 0; j < 2; ++j)
                    {
                        fr[j] = SurfaceRow(pipe.frameSurface, static_cast<uint32_t>(y + j));
                        if constexpr (ZW == PixelPipe::ZWriteZ24)
                            zr[j] = SurfaceRow(pipe.zSurface, static_cast<uint32_t>(y + j));
                    }
                    auto putFrame = [&](uint32_t pix)
                    {
                        uint8_t *const p = vram + ((pix * 4u) & (kMem - 4u));
                        uint32_t v = color;
                        if (frameP24)
                        {
                            uint32_t old;
                            std::memcpy(&old, p, 4u);
                            v = (old & 0xFF000000u) | (v & 0x00FFFFFFu);
                        }
                        std::memcpy(p, &v, 4u);
                    };
                    auto putZ = [&](uint32_t zpix)
                    {
                        uint8_t *const zp = vram + ((zpix * 4u) & (kMem - 4u));
                        uint32_t zold;
                        std::memcpy(&zold, zp, 4u);
                        const uint32_t zv = (zold & 0xFF000000u) | zval;
                        std::memcpy(zp, &zv, 4u);
                    };
                    size_t i = 0;
                    while (i < n)
                    {
                        const int x = span.drawX0 + static_cast<int>(i);
                        if ((x % 8) == 0 && i + 8u <= n)
                        {
                            // The column is one aligned 64-byte block
                            // (surfaceColumns16): fill it as 16 words.
                            const uint32_t fbase = fr[0].pixel(cols.frame[i]);
                            uint8_t *const fp = vram + ((fbase * 4u) & (kMem - 4u));
                            uint32_t words[16];
                            if (frameP24)
                            {
                                std::memcpy(words, fp, sizeof(words));
                                for (uint32_t k = 0; k < 16u; ++k)
                                    words[k] = (words[k] & 0xFF000000u) | (color & 0x00FFFFFFu);
                            }
                            else
                            {
                                for (uint32_t k = 0; k < 16u; ++k)
                                    words[k] = color;
                            }
                            std::memcpy(fp, words, sizeof(words));
                            if constexpr (ZW == PixelPipe::ZWriteZ24)
                            {
                                const uint32_t zbase = zr[0].pixel(cols.z[i]);
                                uint8_t *const zp = vram + ((zbase * 4u) & (kMem - 4u));
                                std::memcpy(words, zp, sizeof(words));
                                for (uint32_t k = 0; k < 16u; ++k)
                                    words[k] = (words[k] & 0xFF000000u) | zval;
                                std::memcpy(zp, words, sizeof(words));
                            }
                            i += 8u;
                        }
                        else
                        {
                            for (int j = 0; j < 2; ++j)
                            {
                                putFrame(fr[j].pixel(cols.frame[i]));
                                if constexpr (ZW == PixelPipe::ZWriteZ24)
                                    putZ(zr[j].pixel(cols.z[i]));
                            }
                            ++i;
                        }
                    }
                    ++y;
                    continue;
                }
            }
            const SurfaceRow frameRow(pipe.frameSurface, static_cast<uint32_t>(y));
            SurfaceRow zRow;
            if constexpr (ZW != PixelPipe::ZNone)
                zRow = SurfaceRow(pipe.zSurface, static_cast<uint32_t>(y));

            SurfaceRow row0, row1;
            uint32_t wy = 0u;
            bool cacheRow = false;
            if constexpr (Tex)
            {
                const float ty = (static_cast<float>(y - span.unclippedY0) + 0.5f) / span.spriteH;
                const float texVf = span.v0f + (span.v1f - span.v0f) * ty;
                const int fixedV = clampInt(static_cast<int>((texVf * 16.0f) + 0.5f), 0, 0xFFFF);
                const float sampleVf = static_cast<float>(static_cast<uint16_t>(fixedV)) / 16.0f;
                if constexpr (Linear)
                {
                    const float sampleV = sampleVf - 0.5f;
                    const int v0 = floorToInt(sampleV);
                    const float fy = sampleV - static_cast<float>(v0);
                    wy = static_cast<uint32_t>(fy * 16.0f);
                    row0 = texRow(v0);
                    row1 = texRow(v0 + 1);
                    if (span.cacheTexels)
                    {
                        const uint32_t frameLo = frameRow.pageBase + (static_cast<uint32_t>(span.drawX0) >> frameRow.wShift);
                        const uint32_t frameHi = frameRow.pageBase + (static_cast<uint32_t>(span.drawX1) >> frameRow.wShift);
                        cacheRow = !pageRangesOverlap(frameLo, frameHi, row0.pageBase + span.texColLo, row0.pageBase + span.texColHi) &&
                                   !pageRangesOverlap(frameLo, frameHi, row1.pageBase + span.texColLo, row1.pageBase + span.texColHi);
                    }
                }
                else
                {
                    row0 = texRow(static_cast<int>(sampleVf));
                }
            }

            auto writeZ = [&](size_t i)
            {
                if constexpr (ZW == PixelPipe::ZSurface)
                {
                    pipe.zSurface.write(vram, zRow.pixel(cols.z[i]), span.z);
                }
                else if constexpr (ZW == PixelPipe::ZWriteZ24)
                {
                    uint8_t *const zptr = vram + ((zRow.pixel(cols.z[i]) * 4u) & (kMem - 4u));
                    uint32_t zold;
                    std::memcpy(&zold, zptr, 4u);
                    const uint32_t zvalue = (zold & 0xFF000000u) | (span.z & 0x00FFFFFFu);
                    std::memcpy(zptr, &zvalue, 4u);
                }
                else
                {
                    (void)i;
                }
            };
            // Byte offset of the 32-bit word pixel i's depth write touches.
            auto zWord = [&](size_t i) -> uint32_t
            {
                if constexpr (ZW != PixelPipe::ZNone)
                {
                    const uint32_t pix = zRow.pixel(cols.z[i]);
                    return pipe.zSurface.kind == PixelKind::P16 ? ((pix * 2u) & (kMem - 4u)) : ((pix * 4u) & (kMem - 4u));
                }
                (void)i;
                return 0u;
            };

            int cachedU0 = INT_MIN;
            uint32_t c00 = 0u, c10 = 0u, c01 = 0u, c11 = 0u;
            for (size_t i = 0; i < n; ++i)
            {
                if constexpr (Tex && !Blend && !Indexed && ZW == PixelPipe::ZNone)
                {
                    const uint8_t runKind = runMode ? cols.run[i] : 0u;
                    if (runKind == 1u)
                    {
                        const uint32_t f = runOffset(frameRow.pixel(cols.frame[i]));
                        const uint32_t a = runOffset(row0.pixel(cols.tex0[i]));
                        uint32_t b = a;
                        bool two = false;
                        if constexpr (Linear)
                        {
                            two = wy != 0u;
                            if (two)
                                b = runOffset(row1.pixel(cols.tex0[i]));
                        }
                        if ((f & ~63u) != (a & ~63u) && (f & ~63u) != (b & ~63u))
                        {
                            runPairs4(vram + f, vram + a, two ? vram + b : nullptr, wy, frameP24);
                            cachedU0 = INT_MIN;
                            i += 7u;
                            continue;
                        }
                    }
                    else if (runKind == 2u)
                    {
                        // Texels x+1..x+7 of one run, then the first of the
                        // next: words 1, 4, 5, 8, 9, 12, 13 of the first
                        // run's pattern, then word 0 of the next.
                        const uint32_t f = runOffset(frameRow.pixel(cols.frame[i]));
                        auto gather = [&](const SurfaceRow &row, uint64_t (&p)[4], uint32_t &blockA, uint32_t &blockB)
                        {
                            const uint32_t a = runOffset(row.pixel(cols.tex0[i])) - 4u;
                            const uint32_t b = runOffset(row.pixel(cols.tex0[i + 7u]));
                            blockA = a & ~63u;
                            blockB = b & ~63u;
                            auto w = [&](uint32_t off) -> uint64_t
                            {
                                uint32_t v;
                                std::memcpy(&v, vram + off, 4u);
                                return v;
                            };
                            p[0] = w(a + 4u) | (w(a + 16u) << 32);
                            p[1] = w(a + 20u) | (w(a + 32u) << 32);
                            p[2] = w(a + 36u) | (w(a + 48u) << 32);
                            p[3] = w(a + 52u) | (w(b) << 32);
                        };
                        uint64_t p0[4], p1[4];
                        uint32_t a0, b0, a1 = 0u, b1 = 0u;
                        gather(row0, p0, a0, b0);
                        bool two = false;
                        if constexpr (Linear)
                        {
                            two = wy != 0u;
                            if (two)
                                gather(row1, p1, a1, b1);
                        }
                        const uint32_t fb = f & ~63u;
                        if (fb != a0 && fb != b0 && (!two || (fb != a1 && fb != b1)))
                        {
                            for (uint32_t k = 0; k < 4u; ++k)
                            {
                                uint64_t t = p0[k];
                                if (two)
                                    t = lerpRows2(t, p1[k], wy);
                                uint8_t *const d = vram + f + k * 16u;
                                if (frameP24)
                                {
                                    uint64_t old;
                                    std::memcpy(&old, d, 8u);
                                    t = (old & 0xFF000000FF000000ull) | (t & 0x00FFFFFF00FFFFFFull);
                                }
                                std::memcpy(d, &t, 8u);
                            }
                            cachedU0 = INT_MIN;
                            i += 7u;
                            continue;
                        }
                    }
                }
                bool pairHere = pairMode && cols.pair[i];
                uint32_t pairOffset = 0u;
                if (pairHere)
                {
                    pairOffset = (frameRow.pixel(cols.frame[i]) * 4u) & (kMem - 8u);
                    if constexpr (ZW != PixelPipe::ZNone)
                    {
                        // Writing pixel i+1's colour before pixel i's depth
                        // is only the same where they touch different words.
                        pairHere = (zWord(i) & ~7u) != pairOffset;
                    }
                }
#if defined(__aarch64__)
                // Two pairs (four pixels) per step for the vertical-only
                // bilinear stretch: same bytes as two single pair steps, as
                // long as the first pair's frame words are not texels or the
                // frame words of the second.
                if constexpr (Tex && Linear && ZW == PixelPipe::ZNone)
                {
                    if (pairHere && wy != 0u && cols.pair[i] == 1u && i + 3u < n && cols.pair[i + 2u] == 1u)
                    {
                        const uint32_t pairOffset2 = (frameRow.pixel(cols.frame[i + 2u]) * 4u) & (kMem - 8u);
                        const uint32_t a0 = (row0.pixel(cols.tex0[i]) * 4u) & (kMem - 8u);
                        const uint32_t a1 = (row0.pixel(cols.tex0[i + 2u]) * 4u) & (kMem - 8u);
                        const uint32_t b0 = (row1.pixel(cols.tex0[i]) * 4u) & (kMem - 8u);
                        const uint32_t b1 = (row1.pixel(cols.tex0[i + 2u]) * 4u) & (kMem - 8u);
                        if (pairOffset2 != pairOffset && a1 != pairOffset && b1 != pairOffset)
                        {
                            const uint8x16_t ta = vcombine_u8(vld1_u8(vram + a0), vld1_u8(vram + a1));
                            const uint8x16_t tb = vcombine_u8(vld1_u8(vram + b0), vld1_u8(vram + b1));
                            const uint8x8_t iy8 = vdup_n_u8(static_cast<uint8_t>(16u - wy));
                            const uint8x8_t wy8 = vdup_n_u8(static_cast<uint8_t>(wy));
                            const uint8x16_t iy16 = vdupq_n_u8(static_cast<uint8_t>(16u - wy));
                            const uint8x16_t wy16 = vdupq_n_u8(static_cast<uint8_t>(wy));
                            uint16x8_t lo = vmull_u8(vget_low_u8(ta), iy8);
                            lo = vmlal_u8(lo, vget_low_u8(tb), wy8);
                            uint16x8_t hi = vmull_high_u8(ta, iy16);
                            hi = vmlal_high_u8(hi, tb, wy16);
                            uint8x16_t out = vrshrn_high_n_u16(vrshrn_n_u16(lo, 4), hi, 4);
                            uint8_t *const p0 = vram + pairOffset;
                            uint8_t *const p1 = vram + pairOffset2;
                            if (frameP24)
                            {
                                const uint8x16_t old = vcombine_u8(vld1_u8(p0), vld1_u8(p1));
                                const uint8x16_t keep = vreinterpretq_u8_u32(vdupq_n_u32(0xFF000000u));
                                out = vbslq_u8(keep, old, out);
                            }
                            vst1_u8(p0, vget_low_u8(out));
                            vst1_u8(p1, vget_high_u8(out));
                            cachedU0 = INT_MIN;
                            i += 3u;
                            continue;
                        }
                    }
                }
#endif
                if (pairHere)
                {
                    uint64_t pair;
                    if constexpr (Tex)
                    {
                        uint64_t t0;
                        auto texels2 = [&](const SurfaceRow &row) -> uint64_t
                        {
                            uint64_t v;
                            if (cols.pair[i] == 1u)
                                std::memcpy(&v, vram + ((row.pixel(cols.tex0[i]) * 4u) & (kMem - 8u)), 8u);
                            else
                            {
                                uint32_t lo, hi;
                                std::memcpy(&lo, vram + ((row.pixel(cols.tex0[i]) * 4u) & (kMem - 4u)), 4u);
                                std::memcpy(&hi, vram + ((row.pixel(cols.tex0[i + 1u]) * 4u) & (kMem - 4u)), 4u);
                                v = lo | (uint64_t(hi) << 32);
                            }
                            return v;
                        };
                        t0 = texels2(row0);
                        if constexpr (Linear)
                        {
                            if (wy != 0u)
                            {
                                uint64_t t1;
                                t1 = texels2(row1);
                                t0 = lerpRows2(t0, t1, wy);
                            }
                        }
                        pair = t0;
                    }
                    else
                    {
                        const uint64_t c = pack32(span.r, span.g, span.b, span.a);
                        pair = c | (c << 32);
                    }
                    uint8_t *const pptr = vram + pairOffset;
                    if (frameP24)
                    {
                        uint64_t old;
                        std::memcpy(&old, pptr, 8u);
                        pair = (old & 0xFF000000FF000000ull) | (pair & 0x00FFFFFF00FFFFFFull);
                    }
                    std::memcpy(pptr, &pair, 8u);
                    if constexpr (ZW == PixelPipe::ZWriteZ24)
                    {
                        if (zPairs && columnsPair(cols.z[i], cols.z[i + 1u]))
                        {
                            uint8_t *const zptr = vram + ((zRow.pixel(cols.z[i]) * 4u) & (kMem - 8u));
                            uint64_t zold;
                            std::memcpy(&zold, zptr, 8u);
                            const uint64_t z = span.z & 0x00FFFFFFu;
                            const uint64_t zvalue = (zold & 0xFF000000FF000000ull) | z | (z << 32);
                            std::memcpy(zptr, &zvalue, 8u);
                        }
                        else
                        {
                            writeZ(i);
                            writeZ(i + 1u);
                        }
                    }
                    else
                    {
                        writeZ(i);
                        writeZ(i + 1u);
                    }
                    cachedU0 = INT_MIN;
                    ++i;
                    continue;
                }

                uint8_t r = span.r, g = span.g, b = span.b, a = span.a;
                if constexpr (Tex)
                {
                    uint32_t t;
                    if constexpr (Linear)
                    {
                        // Upscaling reuses the same texels for neighbouring
                        // pixels; a 1:1 copy shifts them by one.
                        const int u0 = cols.u0[i];
                        if (!cacheRow || u0 != cachedU0)
                        {
                            if (cacheRow && u0 == cachedU0 + 1)
                            {
                                c00 = c10;
                                c01 = c11;
                            }
                            else
                            {
                                c00 = texel(row0, cols.tex0[i]);
                                c01 = texel(row1, cols.tex0[i]);
                            }
                            c10 = texel(row0, cols.tex1[i]);
                            c11 = texel(row1, cols.tex1[i]);
                            cachedU0 = u0;
                        }
                        t = lerpTexels16(c00, c10, c01, c11, cols.wx[i], wy);
                    }
                    else
                    {
                        t = texel(row0, cols.tex0[i]);
                    }
                    if (identity)
                    {
                        r = static_cast<uint8_t>(t & 0xFF);
                        g = static_cast<uint8_t>((t >> 8) & 0xFF);
                        b = static_cast<uint8_t>((t >> 16) & 0xFF);
                        a = static_cast<uint8_t>((t >> 24) & 0xFF);
                    }
                    else
                    {
                    const TextureCombineResult color = combineTexture(tex, span.r, span.g, span.b, span.a,
                                                                      static_cast<uint8_t>(t & 0xFF),
                                                                      static_cast<uint8_t>((t >> 8) & 0xFF),
                                                                      static_cast<uint8_t>((t >> 16) & 0xFF),
                                                                      static_cast<uint8_t>((t >> 24) & 0xFF));
                    r = color.r;
                    g = color.g;
                    b = color.b;
                    a = color.a;
                    }
                }

                const uint32_t fpix = frameRow.pixel(cols.frame[i]);
                uint8_t *const fptr = vram + ((fpix * 4u) & (kMem - 4u));
                uint32_t old = 0u;
                if (Blend || frameP24)
                    std::memcpy(&old, fptr, 4u);
                if constexpr (Blend)
                {
                    uint32_t fbrgba = frameP24 ? (old & 0x00FFFFFFu) : old;
                    if (fbCt24)
                        fbrgba |= 0x80000000u;
                    const int dr = static_cast<int>(fbrgba & 0xFFu);
                    const int dg = static_cast<int>((fbrgba >> 8) & 0xFFu);
                    const int db = static_cast<int>((fbrgba >> 16) & 0xFFu);
                    r = clampU8(((r - dr) * a >> 7) + dr);
                    g = clampU8(((g - dg) * a >> 7) + dg);
                    b = clampU8(((b - db) * a >> 7) + db);
                }
                uint32_t pixel = pack32(r, g, b, a);
                if (frameP24)
                    pixel = (old & 0xFF000000u) | (pixel & 0x00FFFFFFu);
                std::memcpy(fptr, &pixel, 4u);

                writeZ(i);
            }
        }
    }

    template <bool Tex, bool Linear, bool Indexed, bool Blend>
    void drawSpriteFastZ(const SpriteSpan &span, const GSTex0Reg &tex, const PixelPipe &pipe, const TexSampler &sampler,
                         int band, int bands, int yMin, int yMax)
    {
        switch (pipe.zWrite)
        {
        case PixelPipe::ZNone:
            return drawSpriteFast<Tex, Linear, Indexed, Blend, PixelPipe::ZNone>(span, tex, pipe, sampler, band, bands, yMin, yMax);
        case PixelPipe::ZSurface:
            return drawSpriteFast<Tex, Linear, Indexed, Blend, PixelPipe::ZSurface>(span, tex, pipe, sampler, band, bands, yMin, yMax);
        case PixelPipe::ZWriteZ24:
            return drawSpriteFast<Tex, Linear, Indexed, Blend, PixelPipe::ZWriteZ24>(span, tex, pipe, sampler, band, bands, yMin, yMax);
        }
    }

    template <bool Tex, bool Linear, bool Indexed>
    void drawSpriteFastBlend(const SpriteSpan &span, const GSTex0Reg &tex, const PixelPipe &pipe, const TexSampler &sampler,
                             int band, int bands, int yMin, int yMax)
    {
        if (pipe.abe)
            drawSpriteFastZ<Tex, Linear, Indexed, true>(span, tex, pipe, sampler, band, bands, yMin, yMax);
        else
            drawSpriteFastZ<Tex, Linear, Indexed, false>(span, tex, pipe, sampler, band, bands, yMin, yMax);
    }

#include "gs_pixel_rows.inl"

    // yMin/yMax limit the rows drawn, so a sprite can be drawn in row chunks;
    // every row is computed from y alone, so the pixels do not change.
    // A textured sprite the fast sprite kernels don't take.
    struct SpriteTexJob
    {
        int drawX0, drawY0, drawX1, drawY1, unclippedX0, unclippedY0;
        float spriteW, spriteH, u0f, v0f, u1f, v1f;
        int texW, texH, z;
        uint8_t r, g, b, a, fog;
        bool fst;
        int yMin, yMax, band, bands;
    };
    void drawSpriteTextured(const SpriteTexJob &job, const GSTex0Reg &tex, const PixelPipe &pipe, const TexSampler &sampler);

    // The pixels a sprite covers, before and after the scissor.
    struct SpriteRect
    {
        int unclippedX0, unclippedY0, spanX, spanY;
        int x0, y0, x1, y1;

        // False when the scissor leaves nothing.
        bool setup(const GSPrimitiveBatch &batch)
        {
            const auto &ctx = batch.state.context;
            const int ofx = ctx.xyoffset.ofx >> 4;
            const int ofy = ctx.xyoffset.ofy >> 4;
            const int ax = static_cast<int>(batch.vertices[0].x) - ofx, bx = static_cast<int>(batch.vertices[1].x) - ofx;
            const int ay = static_cast<int>(batch.vertices[0].y) - ofy, by = static_cast<int>(batch.vertices[1].y) - ofy;
            unclippedX0 = std::min(ax, bx);
            unclippedY0 = std::min(ay, by);
            spanX = std::max(1, std::max(ax, bx) - unclippedX0);
            spanY = std::max(1, std::max(ay, by) - unclippedY0);
            const int unclippedX1 = unclippedX0 + spanX - 1;
            const int unclippedY1 = unclippedY0 + spanY - 1;
            if (unclippedX1 < ctx.scissor.x0 || unclippedX0 > ctx.scissor.x1 ||
                unclippedY1 < ctx.scissor.y0 || unclippedY0 > ctx.scissor.y1)
                return false;
            x0 = clampInt(unclippedX0, ctx.scissor.x0, ctx.scissor.x1);
            y0 = clampInt(unclippedY0, ctx.scissor.y0, ctx.scissor.y1);
            x1 = clampInt(unclippedX1, ctx.scissor.x0, ctx.scissor.x1);
            y1 = clampInt(unclippedY1, ctx.scissor.y0, ctx.scissor.y1);
            return true;
        }
    };

    // Whether a sprite leaves nothing of the frame where it is drawn, and
    // no trace anywhere else.
    bool replacesFrame(const GSPrimitiveBatch &batch, const PixelPipe &pipe)
    {
        const bool alphaIsSprites = !batch.state.prim.tme || batch.state.context.tex0.tcc == 0u;
        return pipe.simple && pipe.zWrite == PixelPipe::ZNone && (!pipe.abe || (alphaIsSprites && batch.vertices[1].a == 128u));
    }

    void drawSprite(const GSPrimitiveBatch &batch, const PixelPipe &pipe, const TexSampler &sampler,
                    int band = 0, int bands = 1, int yMin = INT_MIN, int yMax = INT_MAX)
    {
        const GSDrawState &state = batch.state;
        const GSVertex &v0 = batch.vertices[0];
        const GSVertex &v1 = batch.vertices[1];
        const auto &ctx = state.context;

        SpriteRect rect;
        if (!rect.setup(batch))
            return;
        const auto [unclippedX0, unclippedY0, spanX, spanY, drawX0, drawY0, drawX1, drawY1] = rect;
        const u32 z1 = static_cast<u32>(v1.z);

        const uint8_t r = v1.r, g = v1.g, b = v1.b, a = v1.a;

        SpriteSpan span{drawX0, drawY0, drawX1, drawY1, unclippedX0, unclippedY0, 0.0f, 0.0f,
                        0.0f, 0.0f, 0.0f, 0.0f, z1, r, g, b, a, false, 0u, 0u};
        if (!state.prim.tme && pipe.simple)
        {
#if defined(PS2_GS_PIXEL_ROWS)
            // An alpha of 128 (1.0) leaves nothing of the frame.
            if (pipe.abe && a == 128u)
            {
                drawSpriteFastZ<false, false, false, false>(span, ctx.tex0, pipe, sampler, band, bands, yMin, yMax);
                return;
            }
            if (pipe.abe && drawSpriteRows(span, false, ctx.tex0, pipe, sampler, band, bands, yMin, yMax))
                return;
#endif
            drawSpriteFastBlend<false, false, false>(span, ctx.tex0, pipe, sampler, band, bands, yMin, yMax);
            return;
        }

        if (!state.prim.tme)
        {
            for (int y = drawY0; y <= drawY1; ++y)
            {
                if (y < yMin || y > yMax || !ownsRow(y, band, bands))
                    continue;
                for (int x = drawX0; x <= drawX1; ++x)
                    pipe.write(x, y, static_cast<int>(z1), r, g, b, a, v1.fog);
            }
            return;
        }

        const auto &tex = ctx.tex0;
        const int texW = state.textureWidth;
        const int texH = state.textureHeight;

        float u0f, v0f, u1f, v1f;
        if (state.prim.fst)
        {
            u0f = static_cast<float>(v0.u >> 4);
            v0f = static_cast<float>(v0.v >> 4);
            u1f = static_cast<float>(v1.u >> 4);
            v1f = static_cast<float>(v1.v >> 4);
        }
        else
        {
            const float q0 = fabsQ(v0.q);
            const float q1 = fabsQ(v1.q);
            u0f = (v0.s / q0) * static_cast<float>(texW);
            v0f = (v0.t / q0) * static_cast<float>(texH);
            u1f = (v1.s / q1) * static_cast<float>(texW);
            v1f = (v1.t / q1) * static_cast<float>(texH);
        }

        float spriteW = static_cast<float>(spanX);
        float spriteH = static_cast<float>(spanY);
        if (spriteW < 1.0f)
            spriteW = 1.0f;
        if (spriteH < 1.0f)
            spriteH = 1.0f;

        const bool fastTexture = state.prim.fst && sampler.fast &&
                                 (sampler.kind == TexSampler::Indexed ||
                                  (sampler.kind == TexSampler::Direct32 && sampler.surface.kind != PixelKind::P16));
        if (pipe.simple && fastTexture)
        {
            span.spriteW = spriteW;
            span.spriteH = spriteH;
            span.u0f = u0f;
            span.v0f = v0f;
            span.u1f = u1f;
            span.v1f = v1f;
            const bool indexed = sampler.kind == TexSampler::Indexed;
#if defined(PS2_GS_PIXEL_ROWS)
            // drawSpriteFast has its own runs for plain copies; DQ8 copies
            // the screen in strips 32 pixels wide, mostly off the runs.
            const bool narrowCopy = drawX1 - drawX0 < 64 && ((drawX0 | (drawX1 + 1)) & 7) != 0;
            if (indexed && drawSpriteSmall(span, tex, pipe, sampler, band, bands, yMin, yMax))
                return;
            SpriteIndices::last().sampler = 0u;
            if ((pipe.abe || indexed || narrowCopy) && drawSpriteRows(span, true, tex, pipe, sampler, band, bands, yMin, yMax))
                return;
#endif
            if (sampler.linear)
            {
                span.cacheTexels = pipe.zWrite == PixelPipe::ZNone && sampler.wrapU == 1u && sampler.wrapV == 1u;
                const int texLo = clampInt(static_cast<int>(std::floor(std::min(u0f, u1f))) - 2, 0, sampler.texW - 1);
                const int texHi = clampInt(static_cast<int>(std::ceil(std::max(u0f, u1f))) + 2, 0, sampler.texW - 1);
                span.texColLo = static_cast<uint32_t>(texLo) >> sampler.surface.pageWShift;
                span.texColHi = static_cast<uint32_t>(texHi) >> sampler.surface.pageWShift;
                if (indexed)
                    drawSpriteFastBlend<true, true, true>(span, tex, pipe, sampler, band, bands, yMin, yMax);
                else
                    drawSpriteFastBlend<true, true, false>(span, tex, pipe, sampler, band, bands, yMin, yMax);
            }
            else
            {
                if (indexed)
                    drawSpriteFastBlend<true, false, true>(span, tex, pipe, sampler, band, bands, yMin, yMax);
                else
                    drawSpriteFastBlend<true, false, false>(span, tex, pipe, sampler, band, bands, yMin, yMax);
            }
            return;
        }

        const SpriteTexJob job{drawX0, drawY0, drawX1, drawY1, unclippedX0, unclippedY0, spriteW, spriteH,
                               u0f, v0f, u1f, v1f, texW, texH, static_cast<int>(z1), r, g, b, a, v1.fog,
                               state.prim.fst != 0u, yMin, yMax, band, bands};
        drawSpriteTextured(job, tex, pipe, sampler);
    }

    // A triangle's edges relative to the frame, and the pixels they bound.
    struct TriangleSetup
    {
        static constexpr float kEdgeEpsilon = 1.0e-4f;

        float fx0, fy0, fx1, fy1, fx2, fy2;
        int minX, maxX, minY, maxY;
        float winding, invAbsDenom;

        // Inside when a*(px - fx2) + b0 + by*(py - fy2) >= limit (or <= for upper).
        struct EdgeBound { double a, b0, by, limit; bool upper; };
        double absDenom, spanW;
        EdgeBound edges[3];

        // False for a triangle with no area.
        bool setup(const GSPrimitiveBatch &batch)
        {
            const GSVertex &v0 = batch.vertices[0];
            const GSVertex &v1 = batch.vertices[1];
            const GSVertex &v2 = batch.vertices[2];
            const auto &ctx = batch.state.context;

            int ofx = ctx.xyoffset.ofx >> 4;
            int ofy = ctx.xyoffset.ofy >> 4;

            fx0 = v0.x - static_cast<float>(ofx);
            fy0 = v0.y - static_cast<float>(ofy);
            fx1 = v1.x - static_cast<float>(ofx);
            fy1 = v1.y - static_cast<float>(ofy);
            fx2 = v2.x - static_cast<float>(ofx);
            fy2 = v2.y - static_cast<float>(ofy);

            minX = static_cast<int>(std::floor(std::min({fx0, fx1, fx2})));
            maxX = static_cast<int>(std::ceil(std::max({fx0, fx1, fx2})));
            minY = static_cast<int>(std::floor(std::min({fy0, fy1, fy2})));
            maxY = static_cast<int>(std::ceil(std::max({fy0, fy1, fy2})));

            minX = clampInt(minX, ctx.scissor.x0, ctx.scissor.x1);
            maxX = clampInt(maxX, ctx.scissor.x0, ctx.scissor.x1);
            minY = clampInt(minY, ctx.scissor.y0, ctx.scissor.y1);
            maxY = clampInt(maxY, ctx.scissor.y0, ctx.scissor.y1);

            float denom = (fy1 - fy2) * (fx0 - fx2) + (fx2 - fx1) * (fy0 - fy2);
            if (std::fabs(denom) < 0.001f)
                return false;

            winding = (denom < 0.0f) ? -1.0f : 1.0f;
            invAbsDenom = 1.0f / std::fabs(denom);

            absDenom = std::fabs(static_cast<double>(denom));
            const double wnd = winding;
            edges[0] = {(double(fy1) - fy2) * wnd, 0.0, (double(fx2) - fx1) * wnd, -kEdgeEpsilon * absDenom, false};
            edges[1] = {(double(fy2) - fy0) * wnd, 0.0, (double(fx0) - fx2) * wnd, -kEdgeEpsilon * absDenom, false};
            edges[2] = {(double(fy1) - fy0) * wnd, 0.0, (double(fx0) - fx1) * wnd, (1.0 + kEdgeEpsilon) * absDenom, true};
            spanW = std::max(std::fabs(double(minX) - fx2), std::fabs(double(maxX) + 1.0 - fx2)) + 1.0;
            return true;
        }

        // The pixels a row can cover, worked out in double from the three
        // edges and widened by more than float rounding can move them; the
        // exact float test still decides every pixel, so only pixels that
        // test outside anyway are skipped. Long thin triangles (fans)
        // otherwise scan a bounding box ten times their size.
        void rowBounds(float py, int &rowMinX, int &rowMaxX) const
        {
            rowMinX = minX;
            rowMaxX = maxX;
            for (const EdgeBound &edge : edges)
            {
                const double rowTerm = edge.by * (double(py) - fy2);
                const double slope = std::fabs(edge.a);
                const double err = 1e-5 * (slope * spanW + std::fabs(rowTerm) + absDenom) + 1e-3;
                if (slope * 4.0 < err)
                    continue; // too flat to bound in x; the exact test handles it
                const double margin = err / slope + 2.0;
                // Boundary in px: a*(px - fx2) + rowTerm = limit.
                const double boundary = double(fx2) + (edge.limit - rowTerm) / edge.a - 0.5;
                const bool lowerBound = (edge.a > 0.0) != edge.upper;
                if (lowerBound)
                {
                    const double lo = std::floor(boundary - margin);
                    if (lo > rowMinX) rowMinX = lo > double(maxX) + 1.0 ? maxX + 1 : static_cast<int>(lo);
                }
                else
                {
                    const double hi = std::ceil(boundary + margin);
                    if (hi < rowMaxX) rowMaxX = hi < double(minX) - 1.0 ? minX - 1 : static_cast<int>(hi);
                }
            }
        }
    };

    // Scan converts a triangle and hands each covered pixel, with its depth,
    // colour and fog, to put (the pixel pipeline).
    template <class Put>
    void rasterTriangle(const GSPrimitiveBatch &batch, const TexSampler &sampler, int band, int bands, int yMin, int yMax, Put &put)
    {
        const GSDrawState &state = batch.state;
        const GSVertex &v0 = batch.vertices[0];
        const GSVertex &v1 = batch.vertices[1];
        const GSVertex &v2 = batch.vertices[2];
        const auto &tex = state.context.tex0;
        TriangleSetup triangle;
        if (!triangle.setup(batch))
            return;
        const float fx0 = triangle.fx0, fy0 = triangle.fy0, fx1 = triangle.fx1, fy1 = triangle.fy1;
        const float fx2 = triangle.fx2, fy2 = triangle.fy2;
        const float winding = triangle.winding, invAbsDenom = triangle.invAbsDenom;
        constexpr float kEdgeEpsilon = TriangleSetup::kEdgeEpsilon;

        for (int y = std::max(triangle.minY, yMin); y <= std::min(triangle.maxY, yMax); ++y)
        {
            if (!ownsRow(y, band, bands))
                continue;
            float py = static_cast<float>(y) + 0.5f;
            int rowMinX, rowMaxX;
            triangle.rowBounds(py, rowMinX, rowMaxX);
            for (int x = rowMinX; x <= rowMaxX; ++x)
            {
                float px = static_cast<float>(x) + 0.5f;

                float w0 = (((fy1 - fy2) * (px - fx2) + (fx2 - fx1) * (py - fy2)) * winding) * invAbsDenom;
                float w1 = (((fy2 - fy0) * (px - fx2) + (fx0 - fx2) * (py - fy2)) * winding) * invAbsDenom;
                float w2 = 1.0f - w0 - w1;

                if (w0 < -kEdgeEpsilon || w1 < -kEdgeEpsilon || w2 < -kEdgeEpsilon)
                    continue;

                double z = v0.z * w0 + v1.z * w1 + v2.z * w2;
                if (!put.depthPasses(x, y, static_cast<int>(static_cast<u32>(z + 0.5))))
                    continue;

                uint8_t r, g, b, a;
                if (state.prim.iip)
                {
                    r = clampU8(static_cast<int>(v0.r * w0 + v1.r * w1 + v2.r * w2));
                    g = clampU8(static_cast<int>(v0.g * w0 + v1.g * w1 + v2.g * w2));
                    b = clampU8(static_cast<int>(v0.b * w0 + v1.b * w1 + v2.b * w2));
                    a = clampU8(static_cast<int>(v0.a * w0 + v1.a * w1 + v2.a * w2));
                }
                else
                {
                    r = v2.r;
                    g = v2.g;
                    b = v2.b;
                    a = v2.a;
                }

                if (state.prim.tme)
                {
                    uint32_t texel;
                    if (state.prim.fst)
                    {
                        const uint16_t iu = static_cast<uint16_t>(v0.u * w0 + v1.u * w1 + v2.u * w2);
                        const uint16_t iv = static_cast<uint16_t>(v0.v * w0 + v1.v * w1 + v2.v * w2);
                        texel = sampler.sample(0.0f, 0.0f, 1.0f, iu, iv);
                    }
                    else
                    {
                        // The GS DDA interpolates the homogeneous S, T and Q
                        // values. Texel coordinates are calculated from S/Q and
                        // T/Q only after interpolation.
                        const float is = v0.s * w0 + v1.s * w1 + v2.s * w2;
                        const float it = v0.t * w0 + v1.t * w1 + v2.t * w2;
                        const float iq = v0.q * w0 + v1.q * w1 + v2.q * w2;
                        texel = sampler.sample(is, it, iq, 0u, 0u);
                    }

                    const TextureCombineResult color = combineTexture(tex, r, g, b, a,
                                                                      static_cast<uint8_t>(texel & 0xFF),
                                                                      static_cast<uint8_t>((texel >> 8) & 0xFF),
                                                                      static_cast<uint8_t>((texel >> 16) & 0xFF),
                                                                      static_cast<uint8_t>((texel >> 24) & 0xFF));
                    r = color.r;
                    g = color.g;
                    b = color.b;
                    a = color.a;
                }

                const uint8_t fog = clampU8(static_cast<int>(v0.fog * w0 + v1.fog * w1 + v2.fog * w2));
                put(x, y, static_cast<int>(static_cast<u32>(z + 0.5)), r, g, b, a, fog);
            }
        }
    }


    // PixelPipe::write for the common in-game case, decided once per
    // primitive: CT32 frame by direct addressing, no FBMSK or destination
    // alpha test, an alpha test that keeps nothing on failure, depth through
    // surfaces. Every step is the one write() takes for such a pipe.
    // PixelPipe::write as a writer for rasterTriangle / rasterSpriteTextured.
    struct GeneralPixelWriter
    {
        const PixelPipe &p;
        static constexpr bool depthPasses(int, int, int) { return true; }
        inline void operator()(int x, int y, int z, uint8_t r, uint8_t g, uint8_t b, uint8_t a, uint8_t fog) const
        {
            p.write(x, y, z, r, g, b, a, fog);
        }
    };

    template <bool Fog, bool Blend, uint8_t ZW, bool ZTest, bool ATest>
    struct FastPixelWriter
    {
        const PixelPipe &p;
        int rowY = INT_MIN;
        SurfaceRow fr, zr;

        inline void setRow(int y)
        {
            if (y != rowY)
            {
                rowY = y;
                fr = SurfaceRow(p.frameSurface, static_cast<uint32_t>(y));
                if constexpr (ZTest || ZW != PixelPipe::ZNone)
                    zr = SurfaceRow(p.zSurface, static_cast<uint32_t>(y));
            }
        }

        // The depth test, asked before the pixel's colour and texel are
        // worked out. A pixel that fails it or the alpha test (which keeps
        // nothing here) writes nothing, so the order of the two doesn't
        // matter.
        inline bool depthPasses(int x, int y, int z)
        {
            if constexpr (!ZTest)
                return true;
            setRow(y);
            const uint32_t storedZ = p.zSurface.read(p.vram, zr.pixel(static_cast<uint32_t>(x)));
            return p.ztst == 2u ? static_cast<uint32_t>(z) >= storedZ : static_cast<uint32_t>(z) > storedZ;
        }

        inline void operator()(int x, int y, int z, uint8_t r, uint8_t g, uint8_t b, uint8_t a, uint8_t fog)
        {
            if constexpr (Fog)
            {
                const uint32_t inverseFog = 255u - fog;
                r = static_cast<uint8_t>(((static_cast<uint32_t>(fog) * r) >> 8) + ((inverseFog * p.fogR) >> 8));
                g = static_cast<uint8_t>(((static_cast<uint32_t>(fog) * g) >> 8) + ((inverseFog * p.fogG) >> 8));
                b = static_cast<uint8_t>(((static_cast<uint32_t>(fog) * b) >> 8) + ((inverseFog * p.fogB) >> 8));
            }
            if constexpr (ATest)
                if (!p.alphaPasses(a))
                    return;
            setRow(y);
            constexpr uint32_t kMem = static_cast<uint32_t>(GSMem::MEMORY_SIZE);
            uint8_t *const vram = p.vram;
            uint8_t *const fp = vram + ((fr.pixel(static_cast<uint32_t>(x)) * 4u) & (kMem - 4u));
            uint32_t zpix = 0u;
            if constexpr (ZW != PixelPipe::ZNone)
                zpix = zr.pixel(static_cast<uint32_t>(x));
            // The depth test was done by depthPasses, before the colour.
            if constexpr (Blend)
            {
                if (!(p.pabe && (a & 0x80u) == 0u))
                {
                    uint32_t fbrgba;
                    std::memcpy(&fbrgba, fp, 4u);
                    const int dr = static_cast<int>(fbrgba & 0xFFu);
                    const int dg = static_cast<int>((fbrgba >> 8) & 0xFFu);
                    const int db = static_cast<int>((fbrgba >> 16) & 0xFFu);
                    const int da = static_cast<int>((fbrgba >> 24) & 0xFFu);
                    const int cAlpha = (p.csel == 0) ? a : (p.csel == 1) ? da : p.fix;
                    auto pick = [](uint8_t sel, int cs, int cd) -> int
                    { return sel == 0 ? cs : sel == 1 ? cd : 0; };
                    r = clampU8(((pick(p.asel, r, dr) - pick(p.bsel, r, dr)) * cAlpha >> 7) + pick(p.dsel, r, dr));
                    g = clampU8(((pick(p.asel, g, dg) - pick(p.bsel, g, dg)) * cAlpha >> 7) + pick(p.dsel, g, dg));
                    b = clampU8(((pick(p.asel, b, db) - pick(p.bsel, b, db)) * cAlpha >> 7) + pick(p.dsel, b, db));
                }
            }
            if (p.fba)
                a = static_cast<uint8_t>(a | 0x80u);
            uint32_t pixel = pack32(r, g, b, a);
            if (p.fbmsk != 0u)
            {
                uint32_t old;
                std::memcpy(&old, fp, 4u);
                pixel = (pixel & ~p.fbmsk) | (old & p.fbmsk);
            }
            std::memcpy(fp, &pixel, 4u);
            if constexpr (ZW == PixelPipe::ZSurface)
                p.zSurface.write(vram, zpix, static_cast<uint32_t>(z));
        }
    };

    template <bool Fog, bool Blend, uint8_t ZW, bool ZTest, class Body>
    void withWriter(const PixelPipe &pipe, Body &body)
    {
        if (pipe.alphaTest && pipe.atst != 1u)
        {
            FastPixelWriter<Fog, Blend, ZW, ZTest, true> put{pipe};
            body(put);
        }
        else
        {
            FastPixelWriter<Fog, Blend, ZW, ZTest, false> put{pipe};
            body(put);
        }
    }

    template <bool Fog, bool Blend, class Body>
    bool withWriterZ(const PixelPipe &pipe, Body &body)
    {
        const bool zTest = pipe.ztst >= 2u;
        if (zTest && !pipe.zSurface.table)
            return false;
        if (pipe.zmask)
        {
            if (zTest) withWriter<Fog, Blend, PixelPipe::ZNone, true>(pipe, body);
            else withWriter<Fog, Blend, PixelPipe::ZNone, false>(pipe, body);
        }
        else if (pipe.fastZ || (pipe.zpsm == GS_PSM_Z24 && pipe.zSurface.table))
        {
            // WriteZ24 is a read-modify-write of the low 24 bits at the Z32
            // address, which is what zSurface (P24 kind) does too.
            if (zTest) withWriter<Fog, Blend, PixelPipe::ZSurface, true>(pipe, body);
            else withWriter<Fog, Blend, PixelPipe::ZSurface, false>(pipe, body);
        }
        else
            return false;
        return true;
    }

    // Runs body with a FastPixelWriter that matches pipe, when one does
    // (body(put) then draws through put); false, without calling body, when
    // the pipe needs the general PixelPipe::write.
    template <class Body>
    bool withFastWriter(const PixelPipe &pipe, Body &&body)
    {
        const bool fastPipe = pipe.fastFrame && pipe.fpsm == GS_PSM_CT32 &&
                              ((pipe.test >> 14) & 0x1u) == 0u &&
                              (!pipe.alphaTest || pipe.atst == 1u || !pipe.failMask.writesAnything());
        if (!fastPipe)
            return false;
        if (pipe.ztst == 0u)
            return true; // every pixel fails the depth test
        if (pipe.fge)
            return pipe.abe ? withWriterZ<true, true>(pipe, body) : withWriterZ<true, false>(pipe, body);
        return pipe.abe ? withWriterZ<false, true>(pipe, body) : withWriterZ<false, false>(pipe, body);
    }

#if defined(PS2_GS_PIXEL_ROWS)
    // An untextured pipe.simple triangle that writes no depth (the menus'
    // shading), four pixels at a time: rasterTriangle's float steps, so the
    // same pixels. False, with nothing drawn, for any other.
    bool drawTriangleRows(const GSPrimitiveBatch &batch, const PixelPipe &pipe, int band, int bands, int yMin, int yMax)
    {
        using Float4 = float __attribute__((vector_size(16)));
        using Int4 = int32_t __attribute__((vector_size(16)));
        if (batch.state.prim.tme || !pipe.simple || pipe.zWrite != PixelPipe::ZNone || !surfaceRuns8(pipe.frameSurface))
            return false;
        TriangleSetup t;
        if (!t.setup(batch))
            return true;
        const GSVertex &v0 = batch.vertices[0], &v1 = batch.vertices[1], &v2 = batch.vertices[2];
        const float fx0 = t.fx0, fy0 = t.fy0, fx1 = t.fx1, fy1 = t.fy1, fx2 = t.fx2, fy2 = t.fy2;
        const bool gradient = batch.state.prim.iip;
        const bool frame24 = pipe.frameSurface.kind == PixelKind::P24;
        const RowMode mode = !pipe.abe ? RowMode::Copy
                             : (gradient ? std::max({v0.a, v1.a, v2.a}) : v2.a) <= 128u ? RowMode::BlendTo128
                                                                                        : RowMode::Blend;
        const float channels[4][3] = {{float(v0.r), float(v1.r), float(v2.r)},
                                      {float(v0.g), float(v1.g), float(v2.g)},
                                      {float(v0.b), float(v1.b), float(v2.b)},
                                      {float(v0.a), float(v1.a), float(v2.a)}};
        const uint32_t flat = pack32(v2.r, v2.g, v2.b, v2.a);

        const int runX0 = t.minX & ~7;
        const size_t runCount = static_cast<size_t>(t.maxX - runX0) / 8u + 1u;
        thread_local SpriteRowBuffers buffers;
        buffers.runs.resize(runCount);
        for (size_t i = 0u; i < runCount; ++i)
            buffers.runs[i] = SurfaceRow::column(pipe.frameSurface, static_cast<uint32_t>(runX0) + static_cast<uint32_t>(i) * 8u);
        buffers.source.resize(runCount * 8u);
        buffers.cover.resize(runCount * 8u);

        for (int y = std::max(t.minY, yMin); y <= std::min(t.maxY, yMax); ++y)
        {
            if (!ownsRow(y, band, bands))
                continue;
            const float py = static_cast<float>(y) + 0.5f;
            int rowMinX, rowMaxX;
            t.rowBounds(py, rowMinX, rowMaxX);
            if (rowMinX > rowMaxX)
                continue;
            const size_t firstRun = static_cast<size_t>(rowMinX - runX0) / 8u, lastRun = static_cast<size_t>(rowMaxX - runX0) / 8u;
            uint32_t *const source = buffers.source.data() + firstRun * 8u, *const cover = buffers.cover.data() + firstRun * 8u;
            const size_t count = (lastRun - firstRun + 1u) * 8u;
            Int4 any{};
            for (size_t i = 0u; i < count; i += 4u)
            {
                const int x0 = runX0 + static_cast<int>(firstRun * 8u + i);
                const Int4 x = {x0, x0 + 1, x0 + 2, x0 + 3};
                const Float4 px = __builtin_convertvector(x, Float4) + 0.5f;
                const Float4 w0 = (((fy1 - fy2) * (px - fx2) + (fx2 - fx1) * (py - fy2)) * t.winding) * t.invAbsDenom;
                const Float4 w1 = (((fy2 - fy0) * (px - fx2) + (fx0 - fx2) * (py - fy2)) * t.winding) * t.invAbsDenom;
                const Float4 w2 = 1.0f - w0 - w1;
                constexpr float kEpsilon = TriangleSetup::kEdgeEpsilon;
                const Int4 covered = ~((w0 < -kEpsilon) | (w1 < -kEpsilon) | (w2 < -kEpsilon)) & (x >= rowMinX) & (x <= rowMaxX);
                Int4 pixel{};
                if (gradient)
                {
                    for (int c = 0; c < 4; ++c)
                    {
                        const float *const v = channels[c];
                        if (v[0] == 0.0f && v[1] == 0.0f && v[2] == 0.0f)
                            continue;
                        Int4 value = __builtin_convertvector(v[0] * w0 + v[1] * w1 + v[2] * w2, Int4);
                        value &= value > 0;
                        value = (value & (value < 255)) | (255 & (value >= 255));
                        pixel |= value << (c * 8);
                    }
                }
                else
                {
                    pixel = pixel + static_cast<int32_t>(flat);
                }
                any |= covered;
                std::memcpy(source + i, &pixel, sizeof(pixel));
                std::memcpy(cover + i, &covered, sizeof(covered));
            }
            if ((any[0] | any[1] | any[2] | any[3]) == 0)
                continue;
            size_t first = 0u, last = count - 1u;
            while (cover[first] == 0u)
                ++first;
            while (cover[last] == 0u)
                --last;
            // Rounding could in principle leave a gap: then every run goes
            // by its cover.
            bool gap = false;
            for (size_t i = first; i <= last; ++i)
                gap = gap || cover[i] == 0u;
            if (gap)
                first = count;
            putRowAs(mode, frame24, pipe.vram, SurfaceRow(pipe.frameSurface, static_cast<uint32_t>(y)),
                     buffers.runs.data() + firstRun, source, cover, first, last);
        }
        return true;
    }
#endif

    void drawTriangle(const GSPrimitiveBatch &batch, const PixelPipe &pipe, const TexSampler &sampler,
                      int band = 0, int bands = 1, int yMin = INT_MIN, int yMax = INT_MAX)
    {
#if defined(PS2_GS_PIXEL_ROWS)
        if (drawTriangleRows(batch, pipe, band, bands, yMin, yMax))
            return;
#endif
        if (withFastWriter(pipe, [&](auto &put) { rasterTriangle(batch, sampler, band, bands, yMin, yMax, put); }))
            return;
        GeneralPixelWriter put{pipe};
        rasterTriangle(batch, sampler, band, bands, yMin, yMax, put);
    }


    // The general textured sprite loop, through put. With fst bilinear
    // filtering the texel weights are multiples of 1/16, so lerpTexels16
    // gives exactly what TexSampler::sample's float filter gives; the
    // column coordinates are the same for every row and are worked out once.
    template <class Put>
    void rasterSpriteTextured(const SpriteTexJob &job, const GSTex0Reg &tex, const TexSampler &sampler, Put &put)
    {
        const bool fixedLinear = job.fst && sampler.linear && sampler.kind != TexSampler::Invalid;
        struct Column { int uA, uB; uint32_t wx; };
        thread_local std::vector<Column> columns;
        if (fixedLinear)
        {
            columns.resize(static_cast<size_t>(job.drawX1 - job.drawX0 + 1));
            for (int x = job.drawX0; x <= job.drawX1; ++x)
            {
                const float tx = (static_cast<float>(x - job.unclippedX0) + 0.5f) / job.spriteW;
                const float texUf = job.u0f + (job.u1f - job.u0f) * tx;
                const int fixedU = clampInt(static_cast<int>((texUf * 16.0f) + 0.5f), 0, 0xFFFF);
                const float sampleU = static_cast<float>(static_cast<uint16_t>(fixedU)) / 16.0f - 0.5f;
                const int u0 = floorToInt(sampleU);
                Column &column = columns[static_cast<size_t>(x - job.drawX0)];
                column.uA = wrapTextureCoordinate(u0, sampler.texW, sampler.wrapU, sampler.minU, sampler.maxU);
                column.uB = wrapTextureCoordinate(u0 + 1, sampler.texW, sampler.wrapU, sampler.minU, sampler.maxU);
                column.wx = static_cast<uint32_t>((sampleU - static_cast<float>(u0)) * 16.0f);
            }
        }
        for (int y = job.drawY0; y <= job.drawY1; ++y)
        {
            if (y < job.yMin || y > job.yMax || !ownsRow(y, job.band, job.bands))
                continue;
            const float ty = (static_cast<float>(y - job.unclippedY0) + 0.5f) / job.spriteH;
            const float texVf = job.v0f + (job.v1f - job.v0f) * ty;
            int fixedV = 0;
            if (job.fst)
                fixedV = clampInt(static_cast<int>((texVf * 16.0f) + 0.5f), 0, 0xFFFF);

            if (fixedLinear)
            {
                const float sampleV = static_cast<float>(static_cast<uint16_t>(fixedV)) / 16.0f - 0.5f;
                const int v0 = floorToInt(sampleV);
                const uint32_t wy = static_cast<uint32_t>((sampleV - static_cast<float>(v0)) * 16.0f);
                const int vA = wrapTextureCoordinate(v0, sampler.texH, sampler.wrapV, sampler.minV, sampler.maxV);
                const int vB = wrapTextureCoordinate(v0 + 1, sampler.texH, sampler.wrapV, sampler.minV, sampler.maxV);
                for (int x = job.drawX0; x <= job.drawX1; ++x)
                {
                    if (!put.depthPasses(x, y, job.z))
                        continue;
                    const Column &column = columns[static_cast<size_t>(x - job.drawX0)];
                    uint32_t c00, c10, c01, c11;
                    sampler.fetch4(column.uA, column.uB, vA, vB, c00, c10, c01, c11);
                    const uint32_t texel = lerpTexels16(c00, c10, c01, c11, column.wx, wy);
                    const TextureCombineResult color = combineTexture(tex, job.r, job.g, job.b, job.a,
                                                                      static_cast<uint8_t>(texel & 0xFF),
                                                                      static_cast<uint8_t>((texel >> 8) & 0xFF),
                                                                      static_cast<uint8_t>((texel >> 16) & 0xFF),
                                                                      static_cast<uint8_t>((texel >> 24) & 0xFF));
                    put(x, y, job.z, color.r, color.g, color.b, color.a, job.fog);
                }
                continue;
            }

            for (int x = job.drawX0; x <= job.drawX1; ++x)
            {
                if (!put.depthPasses(x, y, job.z))
                    continue;
                const float tx = (static_cast<float>(x - job.unclippedX0) + 0.5f) / job.spriteW;
                const float texUf = job.u0f + (job.u1f - job.u0f) * tx;
                uint32_t texel;
                if (job.fst)
                {
                    const int fixedU = clampInt(static_cast<int>((texUf * 16.0f) + 0.5f), 0, 0xFFFF);
                    texel = sampler.sample(0.0f, 0.0f, 1.0f, static_cast<uint16_t>(fixedU), static_cast<uint16_t>(fixedV));
                }
                else
                {
                    texel = sampler.sample(texUf / static_cast<float>(job.texW), texVf / static_cast<float>(job.texH), 1.0f, 0u, 0u);
                }

                const TextureCombineResult color = combineTexture(tex, job.r, job.g, job.b, job.a,
                                                                  static_cast<uint8_t>(texel & 0xFF),
                                                                  static_cast<uint8_t>((texel >> 8) & 0xFF),
                                                                  static_cast<uint8_t>((texel >> 16) & 0xFF),
                                                                  static_cast<uint8_t>((texel >> 24) & 0xFF));
                put(x, y, job.z, color.r, color.g, color.b, color.a, job.fog);
            }
        }
    }

    void drawSpriteTextured(const SpriteTexJob &job, const GSTex0Reg &tex, const PixelPipe &pipe, const TexSampler &sampler)
    {
        if (withFastWriter(pipe, [&](auto &put) { rasterSpriteTextured(job, tex, sampler, put); }))
            return;
        GeneralPixelWriter put{pipe};
        rasterSpriteTextured(job, tex, sampler, put);
    }

    void drawLine(const GSPrimitiveBatch &batch, const PixelPipe &pipe, int band = 0, int bands = 1)
    {
        const GSDrawState &state = batch.state;
        const GSVertex &v0 = batch.vertices[0];
        const GSVertex &v1 = batch.vertices[1];
        const auto &ctx = state.context;

        int ofx = ctx.xyoffset.ofx >> 4;
        int ofy = ctx.xyoffset.ofy >> 4;

        int x0 = static_cast<int>(v0.x) - ofx;
        int y0 = static_cast<int>(v0.y) - ofy;
        int x1 = static_cast<int>(v1.x) - ofx;
        int y1 = static_cast<int>(v1.y) - ofy;

        int dx = std::abs(x1 - x0);
        int dy = -std::abs(y1 - y0);
        int sx = (x0 < x1) ? 1 : -1;
        int sy = (y0 < y1) ? 1 : -1;
        int err = dx + dy;

        int totalSteps = std::max(std::abs(x1 - x0), std::abs(y1 - y0));
        if (totalSteps == 0)
            totalSteps = 1;
        int step = 0;

        for (;;)
        {
            float t = static_cast<float>(step) / static_cast<float>(totalSteps);
            uint8_t r, g, b, a;
            if (state.prim.iip)
            {
                r = clampU8(static_cast<int>(v0.r + (v1.r - v0.r) * t));
                g = clampU8(static_cast<int>(v0.g + (v1.g - v0.g) * t));
                b = clampU8(static_cast<int>(v0.b + (v1.b - v0.b) * t));
                a = clampU8(static_cast<int>(v0.a + (v1.a - v0.a) * t));
            }
            else
            {
                r = v1.r;
                g = v1.g;
                b = v1.b;
                a = v1.a;
            }

            double z = (v0.z + (v1.z - v0.z) * t);
            const uint8_t fog = clampU8(static_cast<int>(v0.fog + (v1.fog - v0.fog) * t));
            if (ownsRow(y0, band, bands))
                pipe.write(x0, y0, static_cast<int>(static_cast<u32>(z)), r, g, b, a, fog);

            if (x0 == x1 && y0 == y1)
                break;

            int e2 = 2 * err;
            if (e2 >= dy)
            {
                err += dy;
                x0 += sx;
            }
            if (e2 <= dx)
            {
                err += dx;
                y0 += sy;
            }
            ++step;
        }
    }

    using PageSet = std::bitset<512>;

    // The 8 KiB pages (mod 4 MiB, as GSMem wraps addresses) a rectangle of a
    // buffer can touch. Each page's successor is included: a base pointer
    // part-way into a page spills the swizzle into the next one.
    void addRectPages(PageSet &set, uint32_t psm, uint32_t bp, uint32_t bw, int x0, int y0, int x1, int y1)
    {
        if (x1 < x0 || y1 < y0)
            return;
        const GSMem::SwizzleTable swizzle = GSMem::GetSwizzleTable(psm);
        if (!swizzle.table)
        {
            set.set();
            return;
        }
        x0 = std::max(x0, 0);
        y0 = std::max(y0, 0);
        if (x1 < x0 || y1 < y0)
            return;
        const uint32_t pagesPerRow = (bw * 64u) / swizzle.pageWidth;
        const uint32_t base = bp / 32u;
        for (uint32_t py = static_cast<uint32_t>(y0) / swizzle.pageHeight; py <= static_cast<uint32_t>(y1) / swizzle.pageHeight; ++py)
        {
            for (uint32_t px = static_cast<uint32_t>(x0) / swizzle.pageWidth; px <= static_cast<uint32_t>(x1) / swizzle.pageWidth; ++px)
            {
                const uint32_t page = base + py * pagesPerRow + px;
                set.set(page & 511u);
                // A base that is not page aligned spills into the next page.
                if ((bp & 31u) != 0u)
                    set.set((page + 1u) & 511u);
            }
        }
    }

    // The pixels a primitive may write, inside the scissor, one more on each
    // side; false when that is empty.
    bool targetRect(const GSPrimitiveBatch &batch, int &x0, int &y0, int &x1, int &y1)
    {
        const auto &ctx = batch.state.context;
        const float ofx = static_cast<float>(ctx.xyoffset.ofx >> 4);
        const float ofy = static_cast<float>(ctx.xyoffset.ofy >> 4);
        const uint32_t count = std::min<uint32_t>(batch.vertexCount, 3u);
        float minX = 1e30f, minY = 1e30f, maxX = -1e30f, maxY = -1e30f;
        for (uint32_t i = 0; i < count; ++i)
        {
            minX = std::min(minX, batch.vertices[i].x - ofx);
            maxX = std::max(maxX, batch.vertices[i].x - ofx);
            minY = std::min(minY, batch.vertices[i].y - ofy);
            maxY = std::max(maxY, batch.vertices[i].y - ofy);
        }
        x0 = std::max<int>(static_cast<int>(std::floor(minX)) - 1, ctx.scissor.x0);
        x1 = std::min<int>(static_cast<int>(std::ceil(maxX)) + 1, ctx.scissor.x1);
        y0 = std::max<int>(static_cast<int>(std::floor(minY)) - 1, ctx.scissor.y0);
        y1 = std::min<int>(static_cast<int>(std::ceil(maxY)) + 1, ctx.scissor.y1);
        return x0 <= x1 && y0 <= y1;
    }

    // The pages of the pixels [x0, x1] x [y0, y1] in the frame and (when
    // depth is tested) the Z buffer.
    PageSet rectPages(const GSDrawState &state, int x0, int y0, int x1, int y1, bool frame = true, bool depth = true)
    {
        PageSet pages;
        const auto &ctx = state.context;
        const uint32_t fbw = std::max<u32>(ctx.frame.fbw, 1u);
        if (frame)
            addRectPages(pages, ctx.frame.psm, GSInternal::framePageBaseToBlock(ctx.frame.fbp), fbw, x0, y0, x1, y1);
        if (depth && ((ctx.test >> 17) & 3u) != 0u)
            addRectPages(pages, ctx.zbuf.psm, GSInternal::framePageBaseToBlock(ctx.zbuf.zbp), fbw, x0, y0, x1, y1);
        return pages;
    }

    // For each page, which thread writes what of it, as a number that is the
    // same only when it is the same (see ownsRow). The threads keep their
    // order on a page without waiting for each other as long as it doesn't
    // change: the same rows of the same format.
    using PageOwners = std::array<uint16_t, 512>;

    void addRectOwners(PageOwners &owners, uint32_t psm, uint32_t bp, uint32_t bw, int y0, int y1, const PageSet &pages, int bands)
    {
        const GSMem::SwizzleTable swizzle = GSMem::GetSwizzleTable(psm);
        const uint32_t pagesPerRow = swizzle.table ? (bw * 64u) / swizzle.pageWidth : 0u;
        if (pagesPerRow == 0u)
            return;
        // The 24-bit formats lie as the 32-bit ones.
        const uint32_t format = psm == GS_PSM_CT24 ? GS_PSM_CT32 : psm == GS_PSM_Z24 ? GS_PSM_Z32 : psm;
        const uint32_t pageRows = swizzle.pageHeight / 8u;
        for (uint32_t py = static_cast<uint32_t>(std::max(y0, 0)) / swizzle.pageHeight; py <= static_cast<uint32_t>(std::max(y1, 0)) / swizzle.pageHeight; ++py)
        {
            const uint16_t owner = static_cast<uint16_t>(1u + (format & 63u) + (((py * pageRows) % static_cast<uint32_t>(bands)) << 7u));
            for (uint32_t px = 0u; px < pagesPerRow; ++px)
            {
                const uint32_t page = (bp / 32u + py * pagesPerRow + px) & 511u;
                if (pages[page])
                    owners[page] = owner;
            }
        }
    }

    // What rectPages gives, with the owners of each page in `owners`.
    PageSet rectPages(const GSDrawState &state, int x0, int y0, int x1, int y1, PageOwners &owners, int bands)
    {
        const auto &ctx = state.context;
        const uint32_t fbw = std::max<u32>(ctx.frame.fbw, 1u);
        const PageSet depth = rectPages(state, x0, y0, x1, y1, false, true);
        const PageSet frame = rectPages(state, x0, y0, x1, y1, true, false);
        addRectOwners(owners, ctx.zbuf.psm, GSInternal::framePageBaseToBlock(ctx.zbuf.zbp), fbw, y0, y1, depth, bands);
        addRectOwners(owners, ctx.frame.psm, GSInternal::framePageBaseToBlock(ctx.frame.fbp), fbw, y0, y1, frame, bands);
        return frame | depth;
    }

    // Pages a primitive may write: its bounding box, inside the scissor.
    PageSet targetPages(const GSPrimitiveBatch &batch, bool frame = true, bool depth = true)
    {
        int x0, y0, x1, y1;
        if (!targetRect(batch, x0, y0, x1, y1))
            return {};
        return rectPages(batch.state, x0, y0, x1, y1, frame, depth);
    }

    // Texture formats that live in the top byte of 32-bit words (often the
    // free byte of a 24-bit frame or depth buffer).
    bool topByteTexture(uint8_t psm)
    {
        return psm == GS_PSM_T8H || psm == GS_PSM_T4HL || psm == GS_PSM_T4HH;
    }

    // Whether a textured primitive can change texels it samples. Pages are
    // shared only byte-disjointly when the texture sits in the top byte and
    // the frame (CT24) and depth (Z24) writes keep that byte; depth is only
    // written without ZMSK, and the CLUT is copied before drawing starts.
    bool usedTexelPages(const GSPrimitiveBatch &batch, PageSet &pages, int &u0, int &v0, int &u1, int &v1);

    // A bilinear fst sprite whose every row reads texels of that same row
    // only (texture and frame in the same buffer): the v coordinate of each
    // row, worked out as rasterSpriteTextured does, lands on the row itself
    // with no weight on the next one.
    bool spriteRowsSampleThemselves(const GSPrimitiveBatch &batch)
    {
        const GSDrawState &state = batch.state;
        const auto &ctx = state.context;
        if (state.prim.type != GS_PRIM_SPRITE || !state.prim.fst || !state.linearFilter)
            return false;
        const GSVertex &a = batch.vertices[0];
        const GSVertex &b = batch.vertices[1];
        const int ofy = ctx.xyoffset.ofy >> 4;
        int y0 = static_cast<int>(a.y) - ofy, y1 = static_cast<int>(b.y) - ofy;
        if (y0 > y1)
            std::swap(y0, y1);
        const int spanY = std::max(1, y1 - y0);
        const float spriteH = static_cast<float>(spanY);
        const float v0f = static_cast<float>(a.v >> 4), v1f = static_cast<float>(b.v >> 4);
        const int top = clampInt(y0, ctx.scissor.y0, ctx.scissor.y1);
        const int bottom = clampInt(y0 + spanY - 1, ctx.scissor.y0, ctx.scissor.y1);
        const int texH = std::max<int>(state.textureHeight, 1);
        const uint8_t wrapV = static_cast<uint8_t>((ctx.clamp >> 2) & 3u);
        const uint16_t minV = static_cast<uint16_t>((ctx.clamp >> 24) & 0x3FFu), maxV = static_cast<uint16_t>((ctx.clamp >> 34) & 0x3FFu);
        for (int y = top; y <= bottom; ++y)
        {
            const float ty = (static_cast<float>(y - y0) + 0.5f) / spriteH;
            const float texVf = v0f + (v1f - v0f) * ty;
            const int fixedV = clampInt(static_cast<int>((texVf * 16.0f) + 0.5f), 0, 0xFFFF);
            const float sampleV = static_cast<float>(static_cast<uint16_t>(fixedV)) / 16.0f - 0.5f;
            const int v = floorToInt(sampleV);
            if (sampleV != static_cast<float>(v) || wrapTextureCoordinate(v, texH, wrapV, minV, maxV) != y)
                return false;
        }
        return true;
    }

    bool samplesWhatItDraws(const GSPrimitiveBatch &batch, const PageSet &texels)
    {
        const auto &ctx = batch.state.context;
        const bool top = topByteTexture(ctx.tex0.psm);
        const bool frameWrites = !(top && ctx.frame.psm == GS_PSM_CT24);
        const bool depthWrites = !ctx.zbuf.zmask && !(top && ctx.zbuf.psm == GS_PSM_Z24);
        if (!frameWrites && !depthWrites)
            return false;
        const PageSet target = targetPages(batch, frameWrites, depthWrites);
        if (!(texels & target).any())
            return false;
        PageSet used;
        int u0, v0, u1, v1;
        if (!usedTexelPages(batch, used, u0, v0, u1, v1))
            return true;
        if (depthWrites && (used & targetPages(batch, false, true)).any())
            return true;
        if (!frameWrites)
            return false;
        // A texture read from another part of the buffer being drawn (blur
        // passes): with the same layout, compare the rectangles themselves.
        const uint32_t fbw = std::max<u32>(ctx.frame.fbw, 1u);
        if (ctx.tex0.tbp0 == GSInternal::framePageBaseToBlock(ctx.frame.fbp) && ctx.tex0.psm == ctx.frame.psm &&
            ctx.tex0.tbw == fbw)
        {
            int x0, y0, x1, y1;
            if (!targetRect(batch, x0, y0, x1, y1))
                return false;
            if (u1 < x0 || x1 < u0 || v1 < y0 || y1 < v0)
                return false;
            // In-place filters: when every row samples only itself, rows
            // don't depend on each other, and each is still drawn left to
            // right by one thread.
            return !spriteRowsSampleThemselves(batch);
        }
        return (used & targetPages(batch, true, false)).any();
    }

    // The texture's pages a primitive can sample, from its vertices' texel
    // coordinates (fst only: every pixel's coordinates lie between them),
    // one texel more on each side for the bilinear neighbour. False when
    // that can't be bounded (then the whole texture counts).
    bool usedTexelPages(const GSPrimitiveBatch &batch, PageSet &pages, int &u0, int &v0, int &u1, int &v1)
    {
        const GSDrawState &state = batch.state;
        if (!state.prim.fst)
            return false;
        const auto &ctx = state.context;
        const uint32_t count = state.prim.type == GS_PRIM_SPRITE ? 2u : std::min<uint32_t>(batch.vertexCount, 3u);
        if (count < 2u)
            return false;
        u0 = INT_MAX; u1 = INT_MIN; v0 = INT_MAX; v1 = INT_MIN;
        for (uint32_t i = 0; i < count; ++i)
        {
            u0 = std::min<int>(u0, batch.vertices[i].u >> 4);
            u1 = std::max<int>(u1, (batch.vertices[i].u + 15) >> 4);
            v0 = std::min<int>(v0, batch.vertices[i].v >> 4);
            v1 = std::max<int>(v1, (batch.vertices[i].v + 15) >> 4);
        }
        u0 -= 1; v0 -= 1; u1 += 1; v1 += 1;
        auto bound = [](uint8_t mode, int size, int &lo, int &hi) -> bool
        {
            if (mode == 1u) // CLAMP
            {
                lo = clampInt(lo, 0, size - 1);
                hi = clampInt(hi, 0, size - 1);
                return true;
            }
            if (mode == 0u) // REPEAT: fine while nothing wraps
                return lo >= 0 && hi < size;
            return false;
        };
        const uint64_t clamp = ctx.clamp;
        if (!bound(static_cast<uint8_t>(clamp & 3u), std::max<int>(state.textureWidth, 1), u0, u1) ||
            !bound(static_cast<uint8_t>((clamp >> 2) & 3u), std::max<int>(state.textureHeight, 1), v0, v1))
            return false;
        addRectPages(pages, ctx.tex0.psm, ctx.tex0.tbp0, ctx.tex0.tbw, u0, v0, u1, v1);
        return true;
    }

    int wrapExtent(uint8_t mode, int size, uint16_t regionMin, uint16_t regionMax)
    {
        switch (mode & 3u)
        {
        case 2:
            return std::max<int>(regionMin, regionMax);
        case 3:
            return static_cast<int>(regionMin | regionMax);
        default:
            return size - 1;
        }
    }

    void addClutPages(PageSet &pages, const GSDrawState &state);

    // Pages a textured primitive reads: the texels its wrap modes can reach
    // and its CLUT.
    PageSet sourcePages(const GSDrawState &state, bool clut = true)
    {
        PageSet pages;
        const auto &ctx = state.context;
        const auto &tex = ctx.tex0;
        const uint64_t clamp = ctx.clamp;
        const int maxU = wrapExtent(static_cast<uint8_t>(clamp & 3u), std::max<int>(state.textureWidth, 1),
                                    static_cast<uint16_t>((clamp >> 4) & 0x3FFu), static_cast<uint16_t>((clamp >> 14) & 0x3FFu));
        const int maxV = wrapExtent(static_cast<uint8_t>((clamp >> 2) & 3u), std::max<int>(state.textureHeight, 1),
                                    static_cast<uint16_t>((clamp >> 24) & 0x3FFu), static_cast<uint16_t>((clamp >> 34) & 0x3FFu));
        addRectPages(pages, tex.psm, tex.tbp0, tex.tbw, 0, 0, maxU, maxV);
        if (clut)
            addClutPages(pages, state);
        return pages;
    }

    // The pages of an indexed texture's CLUT.
    void addClutPages(PageSet &pages, const GSDrawState &state)
    {
        const auto &tex = state.context.tex0;
        switch (tex.psm)
        {
        case GS_PSM_T8:
        case GS_PSM_T8H:
        case GS_PSM_T4:
        case GS_PSM_T4HL:
        case GS_PSM_T4HH:
        {
            const uint32_t clutWidth = state.texclut.cbw != 0u ? state.texclut.cbw : 1u;
            addRectPages(pages, tex.cpsm, tex.cbp, clutWidth, state.texclut.cou, state.texclut.cov,
                         state.texclut.cou + 15, state.texclut.cov + 31);
            break;
        }
        default:
            break;
        }
    }

    // A textured sprite that samples the buffer it draws can still be drawn
    // by several threads, in row chunks one after another, when no chunk
    // samples a page it writes itself: a texel an earlier chunk writes is
    // then written before it is read, and one a later chunk writes is read
    // before it is written, just as when drawing in pixel order.
    struct SpriteRows
    {
        int y0 = 0, y1 = -1, x0 = 0, x1 = -1;
        int unclippedY0 = 0;
        float spanY = 1.0f;
        float u0f = 0.0f, u1f = 0.0f, v0f = 0.0f, v1f = 0.0f;
    };

    bool spriteRows(const GSPrimitiveBatch &batch, SpriteRows &rows)
    {
        const GSDrawState &state = batch.state;
        const GSVertex &v0 = batch.vertices[0];
        const GSVertex &v1 = batch.vertices[1];
        const auto &ctx = state.context;
        const int ofx = ctx.xyoffset.ofx >> 4;
        const int ofy = ctx.xyoffset.ofy >> 4;
        int x0 = static_cast<int>(v0.x) - ofx, y0 = static_cast<int>(v0.y) - ofy;
        int x1 = static_cast<int>(v1.x) - ofx, y1 = static_cast<int>(v1.y) - ofy;
        if (x0 > x1)
            std::swap(x0, x1);
        if (y0 > y1)
            std::swap(y0, y1);
        const int spanX = std::max(1, x1 - x0), spanY = std::max(1, y1 - y0);
        const int ux1 = x0 + spanX - 1, uy1 = y0 + spanY - 1;
        if (ux1 < ctx.scissor.x0 || x0 > ctx.scissor.x1 || uy1 < ctx.scissor.y0 || y0 > ctx.scissor.y1)
            return false;
        rows.x0 = clampInt(x0, ctx.scissor.x0, ctx.scissor.x1);
        rows.x1 = clampInt(ux1, ctx.scissor.x0, ctx.scissor.x1);
        rows.y0 = clampInt(y0, ctx.scissor.y0, ctx.scissor.y1);
        rows.y1 = clampInt(uy1, ctx.scissor.y0, ctx.scissor.y1);
        rows.unclippedY0 = y0;
        rows.spanY = static_cast<float>(spanY);
        if (state.prim.fst)
        {
            rows.u0f = static_cast<float>(v0.u >> 4);
            rows.v0f = static_cast<float>(v0.v >> 4);
            rows.u1f = static_cast<float>(v1.u >> 4);
            rows.v1f = static_cast<float>(v1.v >> 4);
        }
        else
        {
            const float q0 = std::fabs(v0.q), q1 = std::fabs(v1.q);
            if (!(q0 > 0.0f) || !(q1 > 0.0f))
                return false;
            rows.u0f = (v0.s / q0) * static_cast<float>(state.textureWidth);
            rows.v0f = (v0.t / q0) * static_cast<float>(state.textureHeight);
            rows.u1f = (v1.s / q1) * static_cast<float>(state.textureWidth);
            rows.v1f = (v1.t / q1) * static_cast<float>(state.textureHeight);
        }
        return std::isfinite(rows.u0f) && std::isfinite(rows.u1f) && std::isfinite(rows.v0f) && std::isfinite(rows.v1f);
    }

    // Texel range [lo, hi] of one axis after the wrap mode, widened for
    // rounding and the bilinear neighbour.
    void wrapRange(uint8_t mode, int size, uint16_t regionMin, uint16_t regionMax, float a, float b, int &lo, int &hi)
    {
        lo = static_cast<int>(std::floor(std::min(a, b))) - 2;
        hi = static_cast<int>(std::ceil(std::max(a, b))) + 2;
        switch (mode & 3u)
        {
        case 1:
            lo = clampInt(lo, 0, size - 1);
            hi = clampInt(hi, 0, size - 1);
            break;
        case 0:
            if (lo < 0 || hi > size - 1)
            {
                lo = 0;
                hi = size - 1;
            }
            break;
        default:
            lo = 0;
            hi = wrapExtent(mode, size, regionMin, regionMax);
            break;
        }
    }

    // Pages rows [c0, c1] of a sprite read and write.
    void spriteChunkPages(const GSPrimitiveBatch &batch, const SpriteRows &rows, int c0, int c1,
                          PageSet &source, PageSet &target)
    {
        const GSDrawState &state = batch.state;
        const auto &ctx = state.context;
        const uint32_t fbw = std::max<u32>(ctx.frame.fbw, 1u);
        addRectPages(target, ctx.frame.psm, GSInternal::framePageBaseToBlock(ctx.frame.fbp), fbw, rows.x0, c0, rows.x1, c1);
        if (((ctx.test >> 17) & 3u) != 0u)
            addRectPages(target, ctx.zbuf.psm, GSInternal::framePageBaseToBlock(ctx.zbuf.zbp), fbw, rows.x0, c0, rows.x1, c1);

        const auto texV = [&](int y) {
            return rows.v0f + (rows.v1f - rows.v0f) * ((static_cast<float>(y - rows.unclippedY0) + 0.5f) / rows.spanY);
        };
        const uint64_t clamp = ctx.clamp;
        const int texW = std::max<int>(state.textureWidth, 1), texH = std::max<int>(state.textureHeight, 1);
        int u0, u1, v0, v1;
        wrapRange(static_cast<uint8_t>(clamp & 3u), texW, static_cast<uint16_t>((clamp >> 4) & 0x3FFu),
                  static_cast<uint16_t>((clamp >> 14) & 0x3FFu), rows.u0f, rows.u1f, u0, u1);
        wrapRange(static_cast<uint8_t>((clamp >> 2) & 3u), texH, static_cast<uint16_t>((clamp >> 24) & 0x3FFu),
                  static_cast<uint16_t>((clamp >> 34) & 0x3FFu), texV(c0), texV(c1), v0, v1);
        PageSet texels;
        addRectPages(texels, ctx.tex0.psm, ctx.tex0.tbp0, ctx.tex0.tbw, u0, v0, u1, v1);
        source |= texels;
        addClutPages(source, state);
    }

    void drawQueued(const GSPrimitiveBatch &batch, const PixelPipe &pipe, const TexSampler &sampler, int band, int bands,
                    int yMin, int yMax)
    {
        switch (batch.state.prim.type)
        {
        case GS_PRIM_SPRITE:
            drawSprite(batch, pipe, sampler, band, bands, yMin, yMax);
            break;
        case GS_PRIM_LINE:
        case GS_PRIM_LINESTRIP:
            drawLine(batch, pipe, band, bands);
            break;
        case GS_PRIM_POINT:
        {
            const GSVertex &v = batch.vertices[0];
            const auto &ctx = batch.state.context;
            const int px = static_cast<int>(v.x) - (ctx.xyoffset.ofx >> 4);
            const int py = static_cast<int>(v.y) - (ctx.xyoffset.ofy >> 4);
            if (ownsRow(py, band, bands))
                pipe.write(px, py, static_cast<int>(static_cast<u32>(v.z)), v.r, v.g, v.b, v.a, v.fog);
            break;
        }
        default:
            drawTriangle(batch, pipe, sampler, band, bands, yMin, yMax);
            break;
        }
    }
}

namespace
{
    // GSMem's write function for a pixel format.
    void (*writeVramFunction(size_t psm))(uint8_t *, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t)
    {
        switch (psm)
        {
        case GS_PSM_CT32:
            return GSMem::WriteCT32;
        case GS_PSM_CT24:
            return GSMem::WriteCT24;
        case GS_PSM_CT16:
            return GSMem::WriteCT16;
        case GS_PSM_CT16S:
            return GSMem::WriteCT16S;
        case GS_PSM_T8:
            return GSMem::WriteP8;
        case GS_PSM_T8H:
            return GSMem::WriteP8H;
        case GS_PSM_T4:
            return GSMem::WriteP4;
        case GS_PSM_T4HH:
            return GSMem::WriteP4HH;
        case GS_PSM_T4HL:
            return GSMem::WriteP4HL;
        case GS_PSM_Z32:
            return GSMem::WriteZ32;
        case GS_PSM_Z24:
            return GSMem::WriteZ24;
        case GS_PSM_Z16:
            return GSMem::WriteZ16;
        case GS_PSM_Z16S:
            return GSMem::WriteZ16S;
        default:
            return GSMem::WriteNull;
        }
    }
}

GSCpuBackend::GSCpuBackend()
{
    using namespace GSMem;
    static std::once_flag lookupTablesOnce;
    std::call_once(lookupTablesOnce, []()
                   { InitLookupTables(); });
    for (size_t i = 0; i < kPsmHandlerCount; ++i)
    {
        m_writeVramFuncs[i] = writeVramFunction(i);
        switch (i)
        {
        case GS_PSM_CT32:
            m_readVramFuncs[i] = ReadCT32;
            break;
        case GS_PSM_CT24:
            m_readVramFuncs[i] = ReadCT24;
            break;
        case GS_PSM_CT16:
            m_readVramFuncs[i] = ReadCT16;
            break;
        case GS_PSM_CT16S:
            m_readVramFuncs[i] = ReadCT16S;
            break;
        case GS_PSM_T8:
            m_readVramFuncs[i] = ReadP8;
            break;
        case GS_PSM_T8H:
            m_readVramFuncs[i] = ReadP8H;
            break;
        case GS_PSM_T4:
            m_readVramFuncs[i] = ReadP4;
            break;
        case GS_PSM_T4HH:
            m_readVramFuncs[i] = ReadP4HH;
            break;
        case GS_PSM_T4HL:
            m_readVramFuncs[i] = ReadP4HL;
            break;
        case GS_PSM_Z32:
            m_readVramFuncs[i] = ReadZ32;
            break;
        case GS_PSM_Z24:
            m_readVramFuncs[i] = ReadZ24;
            break;
        case GS_PSM_Z16:
            m_readVramFuncs[i] = ReadZ16;
            break;
        case GS_PSM_Z16S:
            m_readVramFuncs[i] = ReadZ16S;
            break;
        default:
            m_readVramFuncs[i] = ReadNull;
            break;
        }
    }
    if (const char *threads = std::getenv("DQ8_GS_THREADS"))
    {
        const long count = std::strtol(threads, nullptr, 10);
        if (count > 1 && count <= 16)
            m_threadCount = static_cast<unsigned>(count);
    }
    Reset();
}

void GSCpuBackend::Initialize(uint8_t *vram, uint32_t vramSize)
{
    std::lock_guard<std::mutex> lock(m_mutex);
    FlushPendingUploadUnlocked();
    DrainUnlocked();
    m_vram = vram;
    m_vramSize = vramSize;
    ResetUnlocked();
}

void GSCpuBackend::Reset()
{
    std::lock_guard<std::mutex> lock(m_mutex);
    FlushPendingUploadUnlocked();
    DrainUnlocked();
    ResetUnlocked();
}

void GSCpuBackend::ResetUnlocked()
{
    m_transfer = {};
    m_transfer.direction = 3u;
    m_transferState = {};
    m_transferState.direction = 3u;
    m_localToHostBuffer.clear();
    m_localToHostReadPos = 0u;
}

namespace
{
    void gsThreadStatsTick(uint64_t lockWaitNs);
}

void GSCpuBackend::Submit(const GSPrimitiveBatch &batch)
{
    std::unique_lock<std::mutex> lock(m_mutex, std::try_to_lock);
    uint64_t lockWaitNs = 0u;
    if (!lock.owns_lock())
    {
        const auto t0 = std::chrono::steady_clock::now();
        lock.lock();
        lockWaitNs = static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count());
    }
    FlushPendingUploadUnlocked();
    if (m_threadCount > 1u)
        gsThreadStatsTick(lockWaitNs);
    if (!m_vram || batch.vertexCount == 0u)
        return;
    if (m_threadCount > 1u)
    {
        if (!m_threads)
            m_threads = std::make_unique<RasterThreads>(m_threadCount);
        EnqueuePrimitive(batch);
        return;
    }
    DrawPrimitive(batch);
}

void GSCpuBackend::TextureFlush()
{
    // CPU texture reads are coherent with local memory. Future cached/GPU
    // backends use this boundary to invalidate texture views.
}

void GSCpuBackend::Sync(GSSyncReason reason)
{
    // FINISH and presentation need no finished pixels here: everything that
    // reads local memory (transfers, Present, readback) waits for the jobs
    // writing what it reads.
    if (reason == GSSyncReason::Finish || reason == GSSyncReason::Presentation)
        return;
    std::lock_guard<std::mutex> lock(m_mutex);
    FlushPendingUploadUnlocked();
    DrainUnlocked();
    // CPU backend is immediate. GPU backends may wait on fences/readbacks here.
}

uint32_t GSCpuBackend::ReadVram(uint32_t psm, uint32_t base, uint32_t bw, uint32_t x, uint32_t y) const
{
    std::lock_guard<std::mutex> lock(m_mutex);
    FlushPendingUploadUnlocked();
    DrainUnlocked();
    return ReadVramUnlocked(psm, base, bw, x, y);
}

uint32_t GSCpuBackend::ReadVramUnlocked(uint32_t psm, uint32_t base, uint32_t bw, uint32_t x, uint32_t y) const
{
    if (!m_vram)
        return 0u;
    return m_readVramFuncs[psm & 0x3Fu](m_vram, base, bw, x, y);
}

void GSCpuBackend::WriteVram(uint32_t psm, uint32_t base, uint32_t bw, uint32_t x, uint32_t y, uint32_t value)
{
    std::lock_guard<std::mutex> lock(m_mutex);
    FlushPendingUploadUnlocked();
    DrainUnlocked();
    WriteVramUnlocked(psm, base, bw, x, y, value);
}

void GSCpuBackend::WriteVramUnlocked(uint32_t psm, uint32_t base, uint32_t bw, uint32_t x, uint32_t y, uint32_t value)
{
    if (!m_vram)
        return;
    m_writeVramFuncs[psm & 0x3Fu](m_vram, base, bw, x, y, value);
}

void GSCpuBackend::SnapshotVram(std::vector<uint8_t> &out) const
{
    std::lock_guard<std::mutex> lock(m_mutex);
    FlushPendingUploadUnlocked();
    DrainUnlocked();
    if (!m_vram || m_vramSize == 0u)
    {
        out.clear();
        return;
    }
    out.resize(m_vramSize);
    std::memcpy(out.data(), m_vram, m_vramSize);
}

GSTransferSnapshot GSCpuBackend::GetTransferSnapshot() const
{
    std::lock_guard<std::mutex> lock(m_mutex);
    FlushPendingUploadUnlocked();
    DrainUnlocked();
    GSTransferSnapshot result = m_transferState;
    result.localToHostPendingBytes = m_localToHostReadPos < m_localToHostBuffer.size()
                                         ? m_localToHostBuffer.size() - m_localToHostReadPos
                                         : 0u;
    return result;
}

void GSCpuBackend::DrawPrimitive(const GSPrimitiveBatch &batch)
{
    const GSDrawState &state = batch.state;
    const auto &ctx = state.context;
    PS2_IF_AGRESSIVE_LOGS({
        const uint32_t primitiveIndex = s_debugPrimitiveCount.fetch_add(1u, std::memory_order_relaxed);
        if (primitiveIndex < 64u)
        {
            std::cout << "[gs:prim] idx=" << primitiveIndex
                      << " type=" << static_cast<uint32_t>(state.prim.type)
                      << " tme=" << static_cast<uint32_t>(state.prim.tme)
                      << " abe=" << static_cast<uint32_t>(state.prim.abe)
                      << " fst=" << static_cast<uint32_t>(state.prim.fst)
                      << " ctxt=" << static_cast<uint32_t>(state.prim.ctxt)
                      << " fbp=" << ctx.frame.fbp
                      << " fbw=" << ctx.frame.fbw
                      << " psm=0x" << std::hex << static_cast<uint32_t>(ctx.frame.psm) << std::dec
                      << " tex0=("
                      << "tbp0=" << ctx.tex0.tbp0
                      << " tbw=" << static_cast<uint32_t>(ctx.tex0.tbw)
                      << " psm=0x" << std::hex << static_cast<uint32_t>(ctx.tex0.psm) << std::dec
                      << " tw=" << static_cast<uint32_t>(ctx.tex0.tw)
                      << " th=" << static_cast<uint32_t>(ctx.tex0.th)
                      << " tcc=" << static_cast<uint32_t>(ctx.tex0.tcc)
                      << " tfx=" << static_cast<uint32_t>(ctx.tex0.tfx)
                      << " cbp=" << ctx.tex0.cbp
                      << " cpsm=0x" << std::hex << static_cast<uint32_t>(ctx.tex0.cpsm) << std::dec
                      << " csm=" << static_cast<uint32_t>(ctx.tex0.csm)
                      << " csa=" << static_cast<uint32_t>(ctx.tex0.csa)
                      << ")"
                      << " texclut=("
                      << "cbw=" << static_cast<uint32_t>(state.texclut.cbw)
                      << " cou=" << static_cast<uint32_t>(state.texclut.cou)
                      << " cov=" << state.texclut.cov
                      << ")"
                      << " ofx=" << (ctx.xyoffset.ofx >> 4)
                      << " ofy=" << (ctx.xyoffset.ofy >> 4)
                      << " scissor=(" << ctx.scissor.x0
                      << "," << ctx.scissor.y0
                      << ")-(" << ctx.scissor.x1
                      << "," << ctx.scissor.y1 << ")"
                      << " test=0x" << std::hex << ctx.test
                      << " alpha=0x" << ctx.alpha
                      << std::dec
                      << " v0=(" << batch.vertices[0].x << "," << batch.vertices[0].y << ")"
                      << " uv0=(" << (batch.vertices[0].u >> 4) << "," << (batch.vertices[0].v >> 4) << ")"
                      << " stq0=(" << batch.vertices[0].s << "," << batch.vertices[0].t << "," << batch.vertices[0].q << ")"
                      << " v1=(" << batch.vertices[1].x << "," << batch.vertices[1].y << ")"
                      << " uv1=(" << (batch.vertices[1].u >> 4) << "," << (batch.vertices[1].v >> 4) << ")"
                      << " stq1=(" << batch.vertices[1].s << "," << batch.vertices[1].t << "," << batch.vertices[1].q << ")"
                      << " v2=(" << batch.vertices[2].x << "," << batch.vertices[2].y << ")"
                      << " uv2=(" << (batch.vertices[2].u >> 4) << "," << (batch.vertices[2].v >> 4) << ")"
                      << " stq2=(" << batch.vertices[2].s << "," << batch.vertices[2].t << "," << batch.vertices[2].q << ")"
                      << " rgba0=(" << static_cast<uint32_t>(batch.vertices[0].r) << ","
                      << static_cast<uint32_t>(batch.vertices[0].g) << ","
                      << static_cast<uint32_t>(batch.vertices[0].b) << ","
                      << static_cast<uint32_t>(batch.vertices[0].a) << ")"
                      << " rgba1=(" << static_cast<uint32_t>(batch.vertices[1].r) << ","
                      << static_cast<uint32_t>(batch.vertices[1].g) << ","
                      << static_cast<uint32_t>(batch.vertices[1].b) << ","
                      << static_cast<uint32_t>(batch.vertices[1].a) << ")"
                      << " rgba2=(" << static_cast<uint32_t>(batch.vertices[2].r) << ","
                      << static_cast<uint32_t>(batch.vertices[2].g) << ","
                      << static_cast<uint32_t>(batch.vertices[2].b) << ","
                      << static_cast<uint32_t>(batch.vertices[2].a) << ")"
                      << std::endl;
        }
    });

    PS2_IF_AGRESSIVE_LOGS({
        if ((state.prim.ctxt != 0u || ctx.frame.fbp == 150u) &&
            s_debugContext1PrimitiveCount.fetch_add(1u, std::memory_order_relaxed) < 32u)
        {
            std::cout << "[gs:copy-prim]"
                      << " type=" << static_cast<uint32_t>(state.prim.type)
                      << " tme=" << static_cast<uint32_t>(state.prim.tme)
                      << " abe=" << static_cast<uint32_t>(state.prim.abe)
                      << " fst=" << static_cast<uint32_t>(state.prim.fst)
                      << " ctxt=" << static_cast<uint32_t>(state.prim.ctxt)
                      << " fbp=" << ctx.frame.fbp
                      << " fbw=" << ctx.frame.fbw
                      << " psm=0x" << std::hex << static_cast<uint32_t>(ctx.frame.psm) << std::dec
                      << " tex0=("
                      << "tbp0=" << ctx.tex0.tbp0
                      << " tbw=" << static_cast<uint32_t>(ctx.tex0.tbw)
                      << " psm=0x" << std::hex << static_cast<uint32_t>(ctx.tex0.psm) << std::dec
                      << " tcc=" << static_cast<uint32_t>(ctx.tex0.tcc)
                      << " tfx=" << static_cast<uint32_t>(ctx.tex0.tfx)
                      << " cbp=" << ctx.tex0.cbp
                      << " cpsm=0x" << std::hex << static_cast<uint32_t>(ctx.tex0.cpsm) << std::dec
                      << " csm=" << static_cast<uint32_t>(ctx.tex0.csm)
                      << " csa=" << static_cast<uint32_t>(ctx.tex0.csa)
                      << ")"
                      << " texclut=("
                      << "cbw=" << static_cast<uint32_t>(state.texclut.cbw)
                      << " cou=" << static_cast<uint32_t>(state.texclut.cou)
                      << " cov=" << state.texclut.cov
                      << ")"
                      << " ofx=" << (ctx.xyoffset.ofx >> 4)
                      << " ofy=" << (ctx.xyoffset.ofy >> 4)
                      << " scissor=(" << ctx.scissor.x0
                      << "," << ctx.scissor.y0
                      << ")-(" << ctx.scissor.x1
                      << "," << ctx.scissor.y1 << ")"
                      << " test=0x" << std::hex << ctx.test
                      << " alpha=0x" << ctx.alpha
                      << std::dec << std::endl;
        }
    });

    PixelPipe pipe;
    setupPixelPipe(pipe, state, m_vram, m_readVramFuncs.data(), m_writeVramFuncs.data());
    switch (state.prim.type)
    {
    case GS_PRIM_SPRITE:
    case GS_PRIM_TRIANGLE:
    case GS_PRIM_TRISTRIP:
    case GS_PRIM_TRIFAN:
    {
        TexSampler sampler;
        if (state.prim.tme)
            setupTexSampler(sampler, state, m_vram, m_readVramFuncs.data());
        if (state.prim.type == GS_PRIM_SPRITE)
            drawSprite(batch, pipe, sampler);
        else
            drawTriangle(batch, pipe, sampler);
        break;
    }
    case GS_PRIM_LINE:
    case GS_PRIM_LINESTRIP:
        drawLine(batch, pipe);
        break;
    case GS_PRIM_POINT:
    {
        const GSVertex &v = batch.vertices[0];
        int px = static_cast<int>(v.x) - (ctx.xyoffset.ofx >> 4);
        int py = static_cast<int>(v.y) - (ctx.xyoffset.ofy >> 4);
        pipe.write(px, py, static_cast<int>(static_cast<u32>(v.z)), v.r, v.g, v.b, v.a, v.fog);
        break;
    }
    default:
        break;
    }
}

void GSCpuBackend::BeginTransfer(const GSTransferCommand &command)
{
    std::lock_guard<std::mutex> lock(m_mutex);
    // Host-to-local uploads wait in UploadImage for the pages they write, or
    // join the pending upload job.
    if (command.direction != 0u)
        DrainUnlocked();
    m_transfer = command;
    m_transferState.x = command.trxpos.dsax;
    m_transferState.y = command.trxpos.dsay;
    m_transferState.totalPixels = static_cast<uint32_t>(command.trxreg.rrw) * static_cast<uint32_t>(command.trxreg.rrh);
    m_transferState.copiedPixels = 0u;
    m_transferState.direction = command.direction;
    m_transferState.localToHostPendingBytes = 0u;

    if (command.direction == 2u)
        PerformLocalToLocalTransfer();
    else if (command.direction == 1u)
        PerformLocalToHostTransfer();
}

namespace
{
    // write(x, y, value) for one transfer's destination: the GSMem write
    // function, or direct addressing where Surface does exactly the same
    // (not Z24).
    struct UploadWriter
    {
        using Fn = void (*)(uint8_t *, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t);
        uint8_t *vram;
        Fn fn;
        uint32_t dbp, dbw;
        Surface surface;
        bool fast = false;
        // surfacePairsAdjacent / surfaceRuns8 of a fast P32 surface, looked
        // up once per writer instead of once per row.
        bool pairs = false, runs = false;
        // The 8- and 4-bit kinds (T8, T4, T8H, T4HL, T4HH) addressed through
        // surface by rowSmall; operator() keeps the GSMem function for them.
        bool small = false;
        uint8_t pixelKindPsm = 0u;

        UploadWriter(uint8_t *vram_, const GSTransferCommand &transfer, uint32_t vramSize)
            : vram(vram_), fn(writeVramFunction(transfer.bitbltbuf.dpsm & 0x3Fu)), dbp(transfer.bitbltbuf.dbp),
              dbw(std::max<uint32_t>(transfer.bitbltbuf.dbw, 1u))
        {
            const uint8_t psm = transfer.bitbltbuf.dpsm;
            pixelKindPsm = psm;
            fast = psm != GS_PSM_Z24 && vramSize == GSMem::MEMORY_SIZE && writableKind(pixelKindOf(psm)) &&
                   surface.setup(psm, dbp, dbw);
            if (fast && surface.kind == PixelKind::P32)
            {
                pairs = surfacePairsAdjacent(surface);
                runs = surfaceRuns8(surface);
            }
            else if (!fast && vramSize == GSMem::MEMORY_SIZE && smallKind(pixelKindOf(psm)))
            {
                small = surface.setup(psm, dbp, dbw);
                runs = small && surface.kind == PixelKind::P8H && surfaceRuns8(surface, true);
            }
        }

        // A 64-byte block holds two rows of eight 32-bit pixels, and a small
        // device's cache has none of them when an upload comes to write there.
        // Asking for the blocks of the next two rows while writing this one
        // lets the memory fetch several at once.
        static constexpr uint32_t kRowsAhead = 2u;
        static void prefetchForWriting(const uint8_t *address)
        {
#if defined(__GNUC__) || defined(__clang__)
            __builtin_prefetch(address, 1);
#else
            (void)address;
#endif
        }

        static bool smallKind(PixelKind kind)
        {
            return kind == PixelKind::P8 || kind == PixelKind::P4 || kind == PixelKind::P8H ||
                   kind == PixelKind::P4HL || kind == PixelKind::P4HH;
        }

        // count 8- or 4-bit pixels to (x.., y): the same writes as operator()
        // one by one (GSMem's byte address and nibble shift per kind). Pixel
        // i is src[i] for T8/T8H, else nibble first + i of src, low first.
        void rowSmall(uint32_t x, uint32_t y, const uint8_t *src, uint32_t first, uint32_t count) const
        {
            const auto nibble = [&](uint32_t i) { return (src[(first + i) >> 1] >> (((first + i) & 1u) * 4u)) & 0x0Fu; };
            if (!small)
            {
                const uint8_t psm = pixelKindPsm;
                const bool eight = psm == GS_PSM_T8 || psm == GS_PSM_T8H;
                for (uint32_t i = 0; i < count; ++i)
                    (*this)(x + i, y, eight ? src[i] : nibble(i));
                return;
            }
            constexpr uint32_t kMem = static_cast<uint32_t>(GSMem::MEMORY_SIZE);
            const SurfaceRow row(surface, y), ahead(surface, y + kRowsAhead);
            switch (surface.kind)
            {
            case PixelKind::P8:
                for (uint32_t i = 0; i < count; ++i)
                    vram[row.pixel(x + i) & (kMem - 1u)] = src[i];
                break;
            case PixelKind::P8H:
                for (uint32_t i = 0; i < count;)
                {
                    const uint32_t pix = row.pixel(x + i);
                    if (runs && ((x + i) % 8u) == 0u && i + 8u <= count)
                    {
                        // 8 pixels = 4 word pairs 16 bytes apart in one
                        // 64-byte block (surfaceRuns8); alpha byte of each.
                        uint8_t *const dst = vram + ((pix * 4u) & (kMem - 64u)) + (pix % 16u) * 4u + 3u;
                        prefetchForWriting(vram + ((ahead.pixel(x + i) * 4u) & (kMem - 64u)));
                        for (uint32_t k = 0; k < 4u; ++k)
                        {
                            dst[k * 16u] = src[i + 2u * k];
                            dst[k * 16u + 4u] = src[i + 2u * k + 1u];
                        }
                        i += 8u;
                        continue;
                    }
                    vram[(pix * 4u + 3u) & (kMem - 1u)] = src[i];
                    ++i;
                }
                break;
            case PixelKind::P4:
                for (uint32_t i = 0; i < count; ++i)
                {
#if defined(PS2_GS_PIXEL_ROWS)
                    if (((x + i) % 32u) == 0u && i + 32u <= count && ((first + i) & 1u) == 0u && IndexLayout::get().t4)
                    {
                        writeIndices4(vram, row, x + i, y, src + ((first + i) >> 1), IndexLayout::get());
                        i += 31u;
                        continue;
                    }
#endif
                    const uint32_t pix = row.pixel(x + i);
                    uint8_t &b = vram[(pix >> 1) & (kMem - 1u)];
                    const uint32_t shift = (pix & 1u) * 4u;
                    b = static_cast<uint8_t>((b & ~(0x0Fu << shift)) | (nibble(i) << shift));
                }
                break;
            case PixelKind::P4HL:
                for (uint32_t i = 0; i < count; ++i)
                {
                    uint8_t &b = vram[(row.pixel(x + i) * 4u + 3u) & (kMem - 1u)];
                    b = static_cast<uint8_t>((b & 0xF0u) | nibble(i));
                }
                break;
            case PixelKind::P4HH:
                for (uint32_t i = 0; i < count; ++i)
                {
                    uint8_t &b = vram[(row.pixel(x + i) * 4u + 3u) & (kMem - 1u)];
                    b = static_cast<uint8_t>((b & 0x0Fu) | (nibble(i) << 4u));
                }
                break;
            default:
                break;
            }
        }

        inline void operator()(uint32_t x, uint32_t y, uint32_t value) const
        {
            if (fast)
                surface.write(vram, surface.pixel(x, y), value);
            else
                fn(vram, dbp, dbw, x, y, value);
        }

        // count 32-bit pixels from src to (x.., y): the same writes as
        // operator() one by one, with the row part worked out once and
        // adjacent word pairs copied together.
        void row32(uint32_t x, uint32_t y, const uint8_t *src, uint32_t count) const
        {
            if (!fast || surface.kind != PixelKind::P32)
            {
                for (uint32_t i = 0; i < count; ++i)
                {
                    uint32_t value;
                    std::memcpy(&value, src + i * 4u, 4u);
                    (*this)(x + i, y, value);
                }
                return;
            }
            constexpr uint32_t kMem = static_cast<uint32_t>(GSMem::MEMORY_SIZE);
            const SurfaceRow row(surface, y), ahead(surface, y + kRowsAhead);
            const bool runs = count >= 8u && this->runs;
            uint32_t i = 0;
            while (i < count)
            {
                const uint32_t pix = row.pixel(x + i);
                if (runs && ((x + i) % 8u) == 0u && i + 8u <= count)
                {
                    uint8_t *const dst = vram + ((pix * 4u) & (kMem - 64u)) + (pix % 16u) * 4u;
                    prefetchForWriting(vram + ((ahead.pixel(x + i) * 4u) & (kMem - 64u)));
                    for (uint32_t k = 0; k < 4u; ++k)
                        std::memcpy(dst + k * 16u, src + (i + 2u * k) * 4u, 8u);
                    i += 8u;
                    continue;
                }
                if (pairs && ((x + i) % 2u) == 0u && i + 1u < count)
                {
                    std::memcpy(vram + ((pix * 4u) & (kMem - 8u)), src + i * 4u, 8u);
                    i += 2u;
                }
                else
                {
                    std::memcpy(vram + ((pix * 4u) & (kMem - 4u)), src + i * 4u, 4u);
                    ++i;
                }
            }
        }
    };

    struct AllRows
    {
        bool operator()(uint32_t) const { return true; }
    };

    // Optional unpackUpload hook for 32-bit row runs.
    struct NoRow32
    {
        static constexpr bool enabled = false;
        void operator()(uint32_t, uint32_t, const uint8_t *, uint32_t) const {}
        void small(uint32_t, uint32_t, const uint8_t *, uint32_t, uint32_t) const {}
    };

    // UploadWriter::row32 as unpackUpload's 32-bit row hook (rows already
    // passed keepRow).
    struct Row32Writer
    {
        static constexpr bool enabled = true;
        const UploadWriter &writer;
        void operator()(uint32_t x, uint32_t y, const uint8_t *src, uint32_t count) const { writer.row32(x, y, src, count); }
        void small(uint32_t x, uint32_t y, const uint8_t *src, uint32_t first, uint32_t count) const
        {
            writer.rowSmall(x, y, src, first, count);
        }
    };

    // Unpacks one chunk of a host-to-local transfer, calling write(x, y, value)
    // for each pixel and advancing state. Pure on the transfer, so the
    // producer can advance its state while a raster job does the writing.
    // keepRow(y) false lets 32-bit row runs be skipped whole (a raster thread
    // writes only the rows it owns); write must still reject those rows, as
    // the other formats go pixel by pixel.
    template <typename Write, typename KeepRow = AllRows, typename Row32 = NoRow32>
    void unpackUpload(const GSTransferCommand &transfer, GSTransferSnapshot &state,
                      const uint8_t *data, uint32_t sizeBytes, Write &&write, KeepRow keepRow = {}, Row32 row32 = {})
    {
        const uint8_t dpsm = transfer.bitbltbuf.dpsm;
        const uint32_t rrw = transfer.trxreg.rrw;
        const uint32_t dsax = transfer.trxpos.dsax;
        uint32_t offset = 0u;
        uint32_t nibble = 0u; // 4-bit formats: the half byte at offset already written

        auto advancePixel = [&](uint32_t count)
        {
            const uint32_t totalPixels = state.totalPixels;
            state.copiedPixels = std::min<uint32_t>(totalPixels, state.copiedPixels + count);

            if (state.copiedPixels >= totalPixels)
            {
                state.direction = 3u;
                state.totalPixels = 0u;
                return;
            }

            state.x = dsax + (state.copiedPixels % rrw);
            state.y = transfer.trxpos.dsay + (state.copiedPixels / rrw);
        };

        while (offset < sizeBytes && state.direction == 0u)
        {
            switch (dpsm)
            {
            case GS_PSM_CT32:
            case GS_PSM_Z32:
            {
                if (sizeBytes - offset < 4u)
                    return;
                // The rest of the current row in one go: x steps by one
                // until the row (or the transfer) ends.
                const uint32_t rowLeft = rrw - (state.copiedPixels % rrw);
                const uint32_t count = std::min({(sizeBytes - offset) / 4u, rowLeft, state.totalPixels - state.copiedPixels});
                if constexpr (Row32::enabled)
                {
                    if (keepRow(state.y))
                        row32(state.x, state.y, data + offset, count);
                }
                else if (keepRow(state.y))
                {
                    for (uint32_t i = 0; i < count; ++i)
                    {
                        uint32_t value = 0u;
                        std::memcpy(&value, data + offset + i * 4u, sizeof(value));
                        write(state.x + i, state.y, value);
                    }
                }
                offset += count * 4u;
                advancePixel(count);
                break;
            }
            case GS_PSM_CT24:
            case GS_PSM_Z24:
            {
                if (sizeBytes - offset < 3u)
                    return;
                const uint32_t value = static_cast<uint32_t>(data[offset]) |
                                       (static_cast<uint32_t>(data[offset + 1u]) << 8u) |
                                       (static_cast<uint32_t>(data[offset + 2u]) << 16u);
                write(state.x, state.y, value);
                offset += 3u;
                advancePixel(1u);
                break;
            }
            case GS_PSM_CT16:
            case GS_PSM_CT16S:
            case GS_PSM_Z16:
            case GS_PSM_Z16S:
            {
                if (sizeBytes - offset < 2u)
                    return;
                uint16_t value = 0u;
                std::memcpy(&value, data + offset, sizeof(value));
                write(state.x, state.y, value);
                offset += 2u;
                advancePixel(1u);
                break;
            }
            case GS_PSM_T8:
            case GS_PSM_T8H:
            case GS_PSM_T4:
            case GS_PSM_T4HL:
            case GS_PSM_T4HH:
            {
                // The rest of the current row in one go, like CT32. A 4-bit
                // byte holds two pixels, low nibble first; with an odd row
                // width its high nibble starts the next row (nibble carries
                // the half byte over). Chunks start on a byte: copiedPixels
                // only goes odd when the transfer ends.
                const bool four = dpsm != GS_PSM_T8 && dpsm != GS_PSM_T8H;
                const uint32_t avail = four ? (sizeBytes - offset) * 2u - nibble : sizeBytes - offset;
                const uint32_t rowLeft = rrw - (state.copiedPixels % rrw);
                const uint32_t count = std::min({avail, rowLeft, state.totalPixels - state.copiedPixels});
                if (keepRow(state.y))
                {
                    if constexpr (Row32::enabled)
                        row32.small(state.x, state.y, data + offset, four ? nibble : 0u, count);
                    else
                        for (uint32_t i = 0; i < count; ++i)
                        {
                            const uint32_t n = nibble + i;
                            write(state.x + i, state.y,
                                  four ? (data[offset + (n >> 1)] >> ((n & 1u) * 4u)) & 0x0Fu : data[offset + i]);
                        }
                }
                if (four)
                {
                    nibble += count;
                    offset += nibble >> 1;
                    nibble &= 1u;
                }
                else
                    offset += count;
                advancePixel(count);
                break;
            }
            default:
                return;
            }
        }
    }
}

uint32_t gsUploadToMemory(uint8_t *vram, uint32_t vramSize, const GSTransferCommand &transfer,
                          GSTransferSnapshot &state, const uint8_t *data, uint32_t sizeBytes)
{
    const uint32_t before = state.copiedPixels;
    const UploadWriter write(vram, transfer, vramSize);
    unpackUpload(transfer, state, data, sizeBytes, write, AllRows{}, Row32Writer{write});
    const uint64_t bits = GSMem::BitsPerPixel(static_cast<GSMem::PixelStorageMode>(transfer.bitbltbuf.dpsm & 0x3Fu));
    return static_cast<uint32_t>((uint64_t(state.copiedPixels - before) * bits + 7u) / 8u);
}

void GSCpuBackend::UploadImage(const uint8_t *data, uint32_t sizeBytes)
{
    std::lock_guard<std::mutex> lock(m_mutex);
    if (!data || sizeBytes == 0u || !m_vram || m_transferState.direction != 0u)
        return;
    if (m_transfer.trxreg.rrw == 0u || m_transfer.trxreg.rrh == 0u || m_transferState.totalPixels == 0u)
        return;
    if (m_threads && QueueUploadIfBusy(data, sizeBytes))
        return;

    const UploadWriter write(m_vram, m_transfer, m_vramSize);
    unpackUpload(m_transfer, m_transferState, data, sizeBytes, write, AllRows{}, Row32Writer{write});
}

void GSCpuBackend::PerformLocalToLocalTransfer()
{
    if (!m_vram)
        return;

    const uint32_t rrw = m_transfer.trxreg.rrw;
    const uint32_t rrh = m_transfer.trxreg.rrh;
    const uint32_t total = rrw * rrh;
    if (total == 0u)
    {
        m_transferState.direction = 3u;
        return;
    }

    for (uint32_t pixel = 0; pixel < total; ++pixel)
    {
        uint32_t x = pixel % rrw;
        uint32_t y = pixel / rrw;
        if ((m_transfer.trxpos.dir & 0x2u) != 0u)
            x = rrw - x - 1u;
        if ((m_transfer.trxpos.dir & 0x1u) != 0u)
            y = rrh - y - 1u;

        const uint32_t value = ReadVramUnlocked(m_transfer.bitbltbuf.spsm,
                                                m_transfer.bitbltbuf.sbp,
                                                std::max<uint32_t>(m_transfer.bitbltbuf.sbw, 1u),
                                                x + m_transfer.trxpos.ssax,
                                                y + m_transfer.trxpos.ssay);
        WriteVramUnlocked(m_transfer.bitbltbuf.dpsm,
                          m_transfer.bitbltbuf.dbp,
                          std::max<uint32_t>(m_transfer.bitbltbuf.dbw, 1u),
                          x + m_transfer.trxpos.dsax,
                          y + m_transfer.trxpos.dsay,
                          value);
    }

    m_transferState.copiedPixels = total;
    m_transferState.direction = 3u;
}

void GSCpuBackend::PerformLocalToHostTransfer()
{
    m_localToHostBuffer.clear();
    m_localToHostReadPos = 0u;
    if (!m_vram)
        return;

    const uint32_t rrw = m_transfer.trxreg.rrw;
    const uint32_t rrh = m_transfer.trxreg.rrh;
    const uint32_t sbw = std::max<uint32_t>(m_transfer.bitbltbuf.sbw, 1u);
    const uint8_t spsm = m_transfer.bitbltbuf.spsm;
    const uint32_t bpp = static_cast<uint32_t>(GSMem::BitsPerPixel(static_cast<GSMem::PixelStorageMode>(spsm)));
    const uint32_t total = rrw * rrh;
    m_localToHostBuffer.reserve((static_cast<size_t>(total) * bpp + 7u) / 8u);

    for (uint32_t pixel = 0u; pixel < total; ++pixel)
    {
        const uint32_t x = pixel % rrw;
        const uint32_t y = pixel / rrw;
        const uint32_t value = ReadVramUnlocked(spsm,
                                                m_transfer.bitbltbuf.sbp,
                                                sbw,
                                                x + m_transfer.trxpos.ssax,
                                                y + m_transfer.trxpos.ssay);
        switch (bpp)
        {
        case 32:
            m_localToHostBuffer.push_back(static_cast<uint8_t>(value));
            m_localToHostBuffer.push_back(static_cast<uint8_t>(value >> 8u));
            m_localToHostBuffer.push_back(static_cast<uint8_t>(value >> 16u));
            m_localToHostBuffer.push_back(static_cast<uint8_t>(value >> 24u));
            break;
        case 24:
            m_localToHostBuffer.push_back(static_cast<uint8_t>(value));
            m_localToHostBuffer.push_back(static_cast<uint8_t>(value >> 8u));
            m_localToHostBuffer.push_back(static_cast<uint8_t>(value >> 16u));
            break;
        case 16:
            m_localToHostBuffer.push_back(static_cast<uint8_t>(value));
            m_localToHostBuffer.push_back(static_cast<uint8_t>(value >> 8u));
            break;
        case 8:
            m_localToHostBuffer.push_back(static_cast<uint8_t>(value));
            break;
        case 4:
        {
            if ((pixel & 1u) != 0u)
                break;
            uint32_t next = 0u;
            if (pixel + 1u < total)
            {
                const uint32_t nextPixel = pixel + 1u;
                const uint32_t nextX = nextPixel % rrw;
                const uint32_t nextY = nextPixel / rrw;
                next = ReadVramUnlocked(spsm, m_transfer.bitbltbuf.sbp, sbw,
                                        nextX + m_transfer.trxpos.ssax,
                                        nextY + m_transfer.trxpos.ssay);
            }
            m_localToHostBuffer.push_back(static_cast<uint8_t>((value & 0x0Fu) | ((next & 0x0Fu) << 4u)));
            break;
        }
        default:
            break;
        }
    }

    m_transferState.copiedPixels = total;
    m_transferState.localToHostPendingBytes = m_localToHostBuffer.size();
}

uint32_t GSCpuBackend::ConsumeLocalToHostBytes(uint8_t *dst, uint32_t maxBytes)
{
    std::lock_guard<std::mutex> lock(m_mutex);
    FlushPendingUploadUnlocked();
    DrainUnlocked();
    if (!dst || maxBytes == 0u || m_localToHostReadPos >= m_localToHostBuffer.size())
        return 0u;
    const size_t count = std::min<size_t>(maxBytes, m_localToHostBuffer.size() - m_localToHostReadPos);
    std::memcpy(dst, m_localToHostBuffer.data() + m_localToHostReadPos, count);
    m_localToHostReadPos += count;
    m_transferState.localToHostPendingBytes = m_localToHostBuffer.size() - m_localToHostReadPos;
    return static_cast<uint32_t>(count);
}

bool GSCpuBackend::ClearFramebuffer(const GSContext &context, uint32_t rgba)
{
    std::lock_guard<std::mutex> lock(m_mutex);
    FlushPendingUploadUnlocked();
    DrainUnlocked();
    if (!m_vram || context.frame.fbw == 0u)
        return false;

    const uint32_t x0 = context.scissor.x0;
    const uint32_t x1 = std::max<uint32_t>(x0, context.scissor.x1);
    const uint32_t y0 = context.scissor.y0;
    const uint32_t y1 = std::max<uint32_t>(y0, context.scissor.y1);
    uint8_t r = static_cast<uint8_t>(rgba);
    uint8_t g = static_cast<uint8_t>(rgba >> 8u);
    uint8_t b = static_cast<uint8_t>(rgba >> 16u);
    uint8_t a = static_cast<uint8_t>(rgba >> 24u);
    if ((context.fba & 1ull) != 0ull && context.frame.psm != GS_PSM_CT24)
        a |= 0x80u;

    const uint32_t fbp = GSInternal::framePageBaseToBlock(context.frame.fbp);
    const uint32_t fbw = std::max<uint32_t>(context.frame.fbw, 1u);
    if (context.frame.psm == GS_PSM_CT32 || context.frame.psm == GS_PSM_CT24)
    {
        const uint32_t source = static_cast<uint32_t>(r) |
                                (static_cast<uint32_t>(g) << 8u) |
                                (static_cast<uint32_t>(b) << 16u) |
                                (static_cast<uint32_t>(a) << 24u);
        for (uint32_t y = y0; y <= y1; ++y)
            for (uint32_t x = x0; x <= x1; ++x)
            {
                uint32_t pixel = source;
                if (context.frame.fbmsk != 0u)
                {
                    const uint32_t old = ReadVramUnlocked(context.frame.psm, fbp, fbw, x, y);
                    pixel = (pixel & ~context.frame.fbmsk) | (old & context.frame.fbmsk);
                }
                WriteVramUnlocked(context.frame.psm, fbp, fbw, x, y, pixel);
            }
        return true;
    }

    if (context.frame.psm == GS_PSM_CT16 || context.frame.psm == GS_PSM_CT16S)
    {
        const uint16_t source = encodeFramePixelPSMCT16(r, g, b, a);
        const uint16_t mask = static_cast<uint16_t>(context.frame.fbmsk);
        for (uint32_t y = y0; y <= y1; ++y)
            for (uint32_t x = x0; x <= x1; ++x)
            {
                uint16_t pixel = source;
                if (mask != 0u)
                {
                    const uint16_t old = static_cast<uint16_t>(ReadVramUnlocked(context.frame.psm, fbp, fbw, x, y));
                    pixel = static_cast<uint16_t>((pixel & ~mask) | (old & mask));
                }
                WriteVramUnlocked(context.frame.psm, fbp, fbw, x, y, pixel);
            }
        return true;
    }
    return false;
}

bool GSCpuBackend::CopyFrameToHostRgba(const GSFrameReg &frame,
                                       uint32_t width,
                                       uint32_t height,
                                       std::vector<uint8_t> &outPixels,
                                       bool preserveAlpha,
                                       bool useLocalMemoryLayout,
                                       bool frameBaseIsPages,
                                       uint32_t sourceOriginX,
                                       uint32_t sourceOriginY,
                                       bool doubleSourceRows) const
{
    if (!m_vram || m_vramSize == 0u)
        return false;

    // Every path below writes all of rows [0, height) up to width.
    prepareHostFrame(outPixels, width, height);
    const uint32_t baseBytes = frameBaseIsPages ? frame.fbp * 8192u : frame.fbp * 256u;
    const uint32_t basePtr = frameBaseIsPages ? GSInternal::framePageBaseToBlock(frame.fbp) : frame.fbp;
    const uint32_t fbw = frame.fbw ? frame.fbw : kHostFrameWidth / 64u;
    const uint32_t bytesPerPixel = (frame.psm == GS_PSM_CT16 || frame.psm == GS_PSM_CT16S) ? 2u : 4u;
    const uint32_t stride = fbw * 64u * bytesPerPixel;

    // Swizzled reads with the row part of the address done once per row:
    // what ReadVramUnlocked does, without a call per pixel.
    Surface surface;
    if (useLocalMemoryLayout && writableKind(pixelKindOf(frame.psm)) && m_vramSize == GSMem::MEMORY_SIZE &&
        surface.setup(frame.psm, basePtr, fbw))
    {
        const bool p16 = surface.kind == PixelKind::P16;
        const bool opaque = !preserveAlpha || frame.psm == GS_PSM_CT24;
        if (!p16 && surfacePairsAdjacent(surface))
        {
            // 32-bit words: what surface.read gives (P24 drops the top
            // byte, which opaque then sets), two at a time where x is even.
            constexpr uint32_t kMem = static_cast<uint32_t>(GSMem::MEMORY_SIZE);
            const uint32_t keep = surface.kind == PixelKind::P24 ? 0x00FFFFFFu : 0xFFFFFFFFu;
            const uint32_t set = opaque ? 0xFF000000u : 0u;
            const uint64_t keep2 = keep | (uint64_t(keep) << 32), set2 = set | (uint64_t(set) << 32);
            for (uint32_t y = 0; y < height; ++y)
            {
                uint8_t *dst = outPixels.data() + y * kHostFrameWidth * 4u;
                const SurfaceRow row(surface, sourceOriginY + (doubleSourceRows ? (y >> 1u) : y));
                uint32_t x = 0;
                while (x < width)
                {
                    const uint32_t sx = sourceOriginX + x;
                    const uint32_t pix = row.pixel(sx);
                    if ((sx % 2u) == 0u && x + 1u < width)
                    {
                        uint64_t v;
                        std::memcpy(&v, m_vram + ((pix * 4u) & (kMem - 8u)), 8u);
                        v = (v & keep2) | set2;
                        std::memcpy(dst + x * 4u, &v, 8u);
                        x += 2u;
                    }
                    else
                    {
                        uint32_t v;
                        std::memcpy(&v, m_vram + ((pix * 4u) & (kMem - 4u)), 4u);
                        v = (v & keep) | set;
                        std::memcpy(dst + x * 4u, &v, 4u);
                        ++x;
                    }
                }
            }
            return true;
        }
        for (uint32_t y = 0; y < height; ++y)
        {
            uint8_t *dst = outPixels.data() + y * kHostFrameWidth * 4u;
            const SurfaceRow row(surface, sourceOriginY + (doubleSourceRows ? (y >> 1u) : y));
            for (uint32_t x = 0; x < width; ++x)
            {
                const uint32_t color = surface.read(m_vram, row.pixel(sourceOriginX + x));
                if (p16)
                {
                    const uint32_t r = color & 31u;
                    const uint32_t g = (color >> 5u) & 31u;
                    const uint32_t b = (color >> 10u) & 31u;
                    dst[x * 4u] = static_cast<uint8_t>((r << 3u) | (r >> 2u));
                    dst[x * 4u + 1u] = static_cast<uint8_t>((g << 3u) | (g >> 2u));
                    dst[x * 4u + 2u] = static_cast<uint8_t>((b << 3u) | (b >> 2u));
                    dst[x * 4u + 3u] = preserveAlpha ? ((color & 0x8000u) ? 0x80u : 0u) : 255u;
                }
                else
                {
                    const uint32_t rgba = opaque ? (color | 0xFF000000u) : color;
                    std::memcpy(dst + x * 4u, &rgba, 4u);
                }
            }
        }
        return true;
    }

    for (uint32_t y = 0; y < height; ++y)
    {
        uint8_t *dst = outPixels.data() + y * kHostFrameWidth * 4u;
        for (uint32_t x = 0; x < width; ++x)
        {
            const uint32_t sx = sourceOriginX + x;
            const uint32_t sy = sourceOriginY + (doubleSourceRows ? (y >> 1u) : y);
            if (frame.psm == GS_PSM_CT32 || frame.psm == GS_PSM_CT24)
            {
                uint32_t color = 0u;
                if (useLocalMemoryLayout)
                    color = ReadVramUnlocked(frame.psm, basePtr, fbw, sx, sy);
                else
                {
                    const uint32_t pixelBytes = frame.psm == GS_PSM_CT24 ? 3u : 4u;
                    const uint64_t offset = static_cast<uint64_t>(baseBytes) + static_cast<uint64_t>(sy) * stride + static_cast<uint64_t>(sx) * pixelBytes;
                    if (offset + pixelBytes > m_vramSize)
                        return false;
                    color = m_vram[offset] | (static_cast<uint32_t>(m_vram[offset + 1u]) << 8u) |
                            (static_cast<uint32_t>(m_vram[offset + 2u]) << 16u);
                    if (pixelBytes == 4u)
                        color |= static_cast<uint32_t>(m_vram[offset + 3u]) << 24u;
                }
                dst[x * 4u] = static_cast<uint8_t>(color);
                dst[x * 4u + 1u] = static_cast<uint8_t>(color >> 8u);
                dst[x * 4u + 2u] = static_cast<uint8_t>(color >> 16u);
                dst[x * 4u + 3u] = preserveAlpha && frame.psm != GS_PSM_CT24 ? static_cast<uint8_t>(color >> 24u) : 255u;
            }
            else if (frame.psm == GS_PSM_CT16 || frame.psm == GS_PSM_CT16S)
            {
                uint16_t color = 0u;
                if (useLocalMemoryLayout)
                    color = static_cast<uint16_t>(ReadVramUnlocked(frame.psm, basePtr, fbw, sx, sy));
                else
                {
                    const uint64_t offset = static_cast<uint64_t>(baseBytes) + static_cast<uint64_t>(sy) * stride + static_cast<uint64_t>(sx) * 2u;
                    if (offset + 2u > m_vramSize)
                        return false;
                    std::memcpy(&color, m_vram + offset, sizeof(color));
                }
                const uint32_t r = color & 31u;
                const uint32_t g = (color >> 5u) & 31u;
                const uint32_t b = (color >> 10u) & 31u;
                dst[x * 4u] = static_cast<uint8_t>((r << 3u) | (r >> 2u));
                dst[x * 4u + 1u] = static_cast<uint8_t>((g << 3u) | (g >> 2u));
                dst[x * 4u + 2u] = static_cast<uint8_t>((b << 3u) | (b >> 2u));
                dst[x * 4u + 3u] = preserveAlpha ? ((color & 0x8000u) ? 0x80u : 0u) : 255u;
            }
            else
            {
                outPixels.clear();
                return false;
            }
        }
    }
    return true;
}

void GSCpuBackend::RecycleHostFrame(std::vector<uint8_t> &&pixels)
{
    if (pixels.size() == static_cast<size_t>(kHostFrameWidth) * kHostFrameHeight * 4u)
        t_spareHostFrame = std::move(pixels);
}

PresentationFrame GSCpuBackend::Present(const GSPresentationRequest &request)
{
    return PresentSnapshot(request, false);
}

PresentationFrame GSCpuBackend::PresentIfChanged(const GSPresentationRequest &request)
{
    return PresentSnapshot(request, true);
}

namespace
{
    // Everything PresentFromLocalMemory reads from a request (not vsyncTick).
    bool samePresentationInputs(const GSPresentationRequest &a, const GSPresentationRequest &b)
    {
        const auto sameFrame = [](const GSFrameReg &x, const GSFrameReg &y)
        { return x.fbp == y.fbp && x.fbw == y.fbw && x.psm == y.psm && x.fbmsk == y.fbmsk; };
        return a.pmode == b.pmode && a.smode2 == b.smode2 && a.dispfb1 == b.dispfb1 && a.display1 == b.display1 &&
               a.dispfb2 == b.dispfb2 && a.display2 == b.display2 && a.bgcolor == b.bgcolor &&
               sameFrame(a.contextFrames[0], b.contextFrames[0]) && sameFrame(a.contextFrames[1], b.contextFrames[1]) &&
               sameFrame(a.preferredSource, b.preferredSource) && a.preferredDestFbp == b.preferredDestFbp &&
               a.hasPreferredSource == b.hasPreferredSource;
    }
}

PresentationFrame GSCpuBackend::PresentSnapshot(const GSPresentationRequest &request, bool reuse)
{
    // Snapshot local memory under the backend lock, then perform the expensive
    // display conversion without holding the producer-side raster lock.
    thread_local std::vector<uint8_t> snapshot;
    // The last frame PresentIfChanged returned on this thread: which backend,
    // for what request. Present() makes no promise and forgets it.
    thread_local const GSCpuBackend *lastOwner = nullptr;
    thread_local GSPresentationRequest lastRequest{};
    const bool sameMemory = SnapshotForPresentation(request, snapshot);
    if (snapshot.empty())
    {
        lastOwner = nullptr;
        return {};
    }
    if (reuse && sameMemory && lastOwner == this && samePresentationInputs(lastRequest, request))
    {
        // The game shows a frame for two or more vsyncs: same pixels in,
        // same picture out.
        PresentationFrame frame{};
        frame.unchanged = true;
        return frame;
    }

    thread_local GSCpuBackend snapshotBackend;
    snapshotBackend.Initialize(snapshot.data(), static_cast<uint32_t>(snapshot.size()));
    PresentationFrame frame = snapshotBackend.PresentFromLocalMemory(request);
    lastOwner = (reuse && frame) ? this : nullptr;
    lastRequest = request;
    return frame;
}

PresentationFrame GSCpuBackend::PresentFromLocalMemory(const GSPresentationRequest &request)
{
    PresentationFrame result{};
    result.rowPitchBytes = kHostFrameWidth * 4u;
    const GSPmodeState pmode = decodePmode(request.pmode);
    const GSSmode2State smode2 = decodeSMode2(request.smode2);
    // SMODE2 FFMD=1 (FRAME) reads a half-height buffer whole once per field, so the
    // woven host frame line-doubles it. FFMD=0 (FIELD) buffers a full frame whose
    // two fields are alternate buffer rows: weaving is just reading every row.
    const bool halfHeightSource = smode2.interlaced && smode2.frameMode;
    const GSFrameReg displayFrame1 = decodeDisplayFrame(request.dispfb1);
    const GSFrameReg displayFrame2 = decodeDisplayFrame(request.dispfb2);
    GSDisplayReadOrigin origin1 = decodeDisplayReadOrigin(request.dispfb1);
    GSDisplayReadOrigin origin2 = decodeDisplayReadOrigin(request.dispfb2);
    uint32_t width1 = 0u, height1 = 0u, width2 = 0u, height2 = 0u;
    decodeDisplaySize(request.display1, width1, height1);
    decodeDisplaySize(request.display2, width2, height2);
    const bool valid1 = pmode.enableCrt1 && hasDisplaySetup(request.display1, displayFrame1);
    const bool valid2 = pmode.enableCrt2 && hasDisplaySetup(request.display2, displayFrame2);
    if (!valid1 && !valid2)
        return result;

    // Both circuits on one buffer a single row apart is a deliberate flicker filter;
    // snapping them together drops the half-row blur, as PCSX2 does by default.
    const uint32_t originGap = origin1.y > origin2.y ? origin1.y - origin2.y : origin2.y - origin1.y;
    const bool sameReadSource = displayFrame1.fbp == displayFrame2.fbp && displayFrame1.fbw == displayFrame2.fbw &&
                                displayFrame1.psm == displayFrame2.psm && origin1.x == origin2.x;
    if (valid1 && valid2 && sameReadSource && originGap == 1u)
        origin1.y = origin2.y = std::min(origin1.y, origin2.y);

    auto copySource = [&](const GSFrameReg &displayFrame,
                          const GSDisplayReadOrigin &origin,
                          uint32_t width,
                          uint32_t height,
                          bool allowPreferred,
                          bool preserveAlpha,
                          GSFrameReg &selected,
                          std::vector<uint8_t> &pixels,
                          bool &usedPreferred) -> bool
    {
        selected = displayFrame;
        pixels.clear();
        usedPreferred = false;
        if (allowPreferred && request.hasPreferredSource && request.preferredDestFbp == displayFrame.fbp &&
            (request.preferredSource.fbw != 0u || request.preferredSource.fbp != displayFrame.fbp) &&
            CopyFrameToHostRgba(request.preferredSource, width, height, pixels, preserveAlpha, true, false, 0u, 0u, halfHeightSource))
        {
            selected = request.preferredSource;
            usedPreferred = true;
        }
        if (pixels.empty() && !CopyFrameToHostRgba(displayFrame, width, height, pixels, preserveAlpha, true, true, origin.x, origin.y, halfHeightSource))
            return false;

        if (!usedPreferred && displayFrame.fbp == 0u && countNonBlackPixels(pixels, width, height) == 0u)
        {
            for (const GSFrameReg &candidate : request.contextFrames)
            {
                if (candidate.fbp == selected.fbp && candidate.fbw == selected.fbw && candidate.psm == selected.psm)
                    continue;
                std::vector<uint8_t> candidatePixels;
                if (!CopyFrameToHostRgba(candidate, width, height, candidatePixels, preserveAlpha, true, true, 0u, 0u, halfHeightSource))
                    continue;
                if (countNonBlackPixels(candidatePixels, width, height) == 0u)
                    continue;
                selected = candidate;
                pixels.swap(candidatePixels);
                break;
            }
        }
        return true;
    };

    if (valid1 && valid2)
    {
        GSFrameReg selected1{}, selected2{};
        std::vector<uint8_t> crt1, crt2;
        bool preferred1 = false, preferred2 = false;
        // The flicker filter case reads the same rows twice (DQ8: 512 and
        // 511 rows of one buffer): convert once, and blank the rows the
        // shorter circuit does not show. Not for buffer 0, whose black-frame
        // fallback looks at the rows it got.
        const bool sameRead = sameReadSource && origin1.y == origin2.y && width1 == width2 &&
                              (height1 == height2 || (height2 < height1 && displayFrame1.fbp != 0u));
        // Same rows of one buffer (not buffer 0, whose black-frame fallback
        // may pick a different source per circuit).
        const bool oneSource = sameReadSource && origin1.y == origin2.y && width1 == width2 && displayFrame1.fbp != 0u;
        if (oneSource && !pmode.slbg && height2 >= height1)
        {
            // Circuit 2 is copied as is and circuit 1 blends equal colours
            // over it, so the picture is circuit 2's rows (DQ8: 511 and 512).
            if (copySource(displayFrame2, origin2, width2, height2, false, true, selected2, result.pixels, preferred2))
            {
                result.width = width2;
                result.height = height2;
                normalizePresentationAlpha(result.pixels, result.width, result.height);
                result.displayFbp = displayFrame1.fbp;
                result.sourceFbp = selected2.fbp;
                return result;
            }
            result.pixels.clear();
        }
        if (sameRead && !pmode.slbg)
        {
            // Rows both circuits show come out as circuit 1's pixels (equal
            // colours, and either alpha is the same one); rows only circuit
            // 1 shows are it blended over the background. Straight into the
            // result, as the merge below would make them.
            if (copySource(displayFrame1, origin1, width1, height1, false, true, selected1, result.pixels, preferred1))
            {
                result.width = width1;
                result.height = height1;
                const uint8_t bgR = static_cast<uint8_t>(request.bgcolor);
                const uint8_t bgG = static_cast<uint8_t>(request.bgcolor >> 8u);
                const uint8_t bgB = static_cast<uint8_t>(request.bgcolor >> 16u);
                for (uint32_t y = height2; y < height1; ++y)
                    for (uint32_t x = 0; x < width1; ++x)
                    {
                        uint8_t *dst = result.pixels.data() + (y * kHostFrameWidth + x) * 4u;
                        const uint8_t src[4] = {dst[0], dst[1], dst[2], dst[3]};
                        dst[0] = bgR;
                        dst[1] = bgG;
                        dst[2] = bgB;
                        dst[3] = pmode.alp;
                        if (src[0] != dst[0] || src[1] != dst[1] || src[2] != dst[2])
                        {
                            const uint32_t factor = pmode.mmod ? pmode.alp : std::min<uint32_t>(255u, static_cast<uint32_t>(src[3]) * 2u);
                            dst[0] = blendPresentationChannel(src[0], dst[0], factor);
                            dst[1] = blendPresentationChannel(src[1], dst[1], factor);
                            dst[2] = blendPresentationChannel(src[2], dst[2], factor);
                        }
                        dst[3] = pmode.amod ? dst[3] : src[3];
                    }
                normalizePresentationAlpha(result.pixels, result.width, result.height);
                result.displayFbp = displayFrame1.fbp;
                result.sourceFbp = selected1.fbp;
                return result;
            }
            result.pixels.clear();
        }
        bool copied = copySource(displayFrame1, origin1, width1, height1, false, true, selected1, crt1, preferred1);
        if (copied && sameRead)
        {
            selected2 = selected1;
            crt2 = crt1;
            preferred2 = preferred1;
            std::fill(crt2.begin() + static_cast<size_t>(height2) * kHostFrameWidth * 4u,
                      crt2.begin() + static_cast<size_t>(height1) * kHostFrameWidth * 4u, uint8_t{0});
        }
        else if (copied)
            copied = copySource(displayFrame2, origin2, width2, height2, false, true, selected2, crt2, preferred2);
        if (copied)
        {
            result.width = std::max(width1, width2);
            result.height = std::max(height1, height2);
            result.pixels.assign(kHostFrameWidth * kHostFrameHeight * 4u, 0u);
            const uint8_t bgR = static_cast<uint8_t>(request.bgcolor);
            const uint8_t bgG = static_cast<uint8_t>(request.bgcolor >> 8u);
            const uint8_t bgB = static_cast<uint8_t>(request.bgcolor >> 16u);
            for (uint32_t y = 0; y < result.height; ++y)
                for (uint32_t x = 0; x < result.width; ++x)
                {
                    uint8_t *dst = result.pixels.data() + (y * kHostFrameWidth + x) * 4u;
                    dst[0] = bgR;
                    dst[1] = bgG;
                    dst[2] = bgB;
                    dst[3] = pmode.alp;
                }
            if (!pmode.slbg)
                for (uint32_t y = 0; y < height2; ++y)
                    std::memcpy(result.pixels.data() + y * kHostFrameWidth * 4u, crt2.data() + y * kHostFrameWidth * 4u, width2 * 4u);
            for (uint32_t y = 0; y < height1; ++y)
                for (uint32_t x = 0; x < width1; ++x)
                {
                    const uint8_t *src = crt1.data() + (y * kHostFrameWidth + x) * 4u;
                    uint8_t *dst = result.pixels.data() + (y * kHostFrameWidth + x) * 4u;
                    // Equal colours blend to themselves (the flicker
                    // filter's two circuits mostly show the same pixels).
                    if (src[0] != dst[0] || src[1] != dst[1] || src[2] != dst[2])
                    {
                        const uint32_t factor = pmode.mmod ? pmode.alp : std::min<uint32_t>(255u, static_cast<uint32_t>(src[3]) * 2u);
                        dst[0] = blendPresentationChannel(src[0], dst[0], factor);
                        dst[1] = blendPresentationChannel(src[1], dst[1], factor);
                        dst[2] = blendPresentationChannel(src[2], dst[2], factor);
                    }
                    dst[3] = pmode.amod ? dst[3] : src[3];
                }
            normalizePresentationAlpha(result.pixels, result.width, result.height);
            result.displayFbp = displayFrame1.fbp;
            result.sourceFbp = selected1.fbp;
            return result;
        }
    }

    const GSFrameReg &displayFrame = valid1 ? displayFrame1 : displayFrame2;
    const GSDisplayReadOrigin &origin = valid1 ? origin1 : origin2;
    result.width = valid1 ? width1 : width2;
    result.height = valid1 ? height1 : height2;
    GSFrameReg selected = displayFrame;
    if (!copySource(displayFrame, origin, result.width, result.height, true, false, selected, result.pixels, result.usedPreferred))
        return {};
    normalizePresentationAlpha(result.pixels, result.width, result.height);
    result.displayFbp = displayFrame.fbp;
    result.sourceFbp = selected.fbp;
    return result;
}

// ---------------------------------------------------------------------------
// Raster threads. With DQ8_GS_THREADS=N (N > 1) sprites and triangles are
// queued and N threads draw them, each the rows of its own 8-row bands, in
// submission order, so every pixel is drawn by one thread in the same order
// as on a single thread. What crosses rows is local memory read as texture,
// CLUT, transfer or display: each 8 KiB page remembers the last queued job
// that writes it and the last that reads it, and whoever is about to read a
// page waits for the jobs writing it, and whoever is about to write it for
// the jobs reading it too. Only those jobs, not the whole queue.
// ---------------------------------------------------------------------------

namespace
{
    struct ThreadStats
    {
        std::atomic<uint64_t> busyNs[4]{}, waitNs{0}, waits{0}, chunked{0}, selfAlone{0}, nonQueueable{0}, queued{0}, runs{0}, drains{0};
        std::atomic<uint64_t> afterWaitNs[4]{}, soloNs{0}, ringWaitNs{0};
        std::atomic<uint64_t> lockWaitNs{0}, presentWaits{0}, presentWaitNs{0}, sourceWaits{0}, uploadsQueued{0};
        const bool enabled = std::getenv("DQ8_GS_THREAD_STATS") != nullptr;
        std::chrono::steady_clock::time_point since = std::chrono::steady_clock::now();

        // DQ8_GS_THREAD_STATS: every 10 s, from the submitting thread.
        void tick(uint64_t lockWait)
        {
            if (!enabled)
                return;
            lockWaitNs += lockWait;
            const auto now = std::chrono::steady_clock::now();
            if (now - since < std::chrono::seconds(10))
                return;
            std::fprintf(stderr, "[gs:threads] last %.1f s: game waited %.0f ms for raster (%llu waits, %llu drains), %.0f ms for the GS lock;"
                                 " CLUT waits %llu; uploads queued %llu; presentation waited %.0f ms (%llu); busy ms %.0f %.0f %.0f; queued %llu in %llu runs, chunked %llu, alone %llu, not queued %llu\n",
                         std::chrono::duration<double>(now - since).count(), waitNs / 1e6, (unsigned long long)waits,
                         (unsigned long long)drains, lockWaitNs / 1e6, (unsigned long long)sourceWaits, (unsigned long long)uploadsQueued, presentWaitNs / 1e6, (unsigned long long)presentWaits,
                         busyNs[0] / 1e6, busyNs[1] / 1e6, busyNs[2] / 1e6, (unsigned long long)queued, (unsigned long long)runs,
                         (unsigned long long)chunked, (unsigned long long)selfAlone, (unsigned long long)nonQueueable);
            std::fprintf(stderr, "[gs:threads] raster threads waited for earlier jobs ms %.0f %.0f %.0f; drawing alone ms %.0f; game waited for a ring slot ms %.0f\n",
                         afterWaitNs[0] / 1e6, afterWaitNs[1] / 1e6, afterWaitNs[2] / 1e6, soloNs / 1e6, ringWaitNs / 1e6);
            for (auto &b : afterWaitNs)
                b = 0u;
            soloNs = ringWaitNs = 0u;
            since = now;
            for (auto &b : busyNs)
                b = 0u;
            waitNs = waits = chunked = selfAlone = nonQueueable = queued = runs = drains = 0u;
            lockWaitNs = presentWaits = presentWaitNs = sourceWaits = uploadsQueued = 0u;
        }

        ~ThreadStats()
        {
            if (!enabled)
                return;
            std::fprintf(stderr, "[gs:threads] queued=%llu runs=%llu uploads=%llu nonqueueable=%llu chunked=%llu selfalone=%llu waits=%llu drains=%llu\n",
                         (unsigned long long)queued, (unsigned long long)runs, (unsigned long long)uploadsQueued, (unsigned long long)nonQueueable, (unsigned long long)chunked,
                         (unsigned long long)selfAlone, (unsigned long long)waits, (unsigned long long)drains);
            std::fprintf(stderr, "[gs:threads] busy ms %.0f %.0f %.0f %.0f, producer waited ms %.0f\n",
                         busyNs[0] / 1e6, busyNs[1] / 1e6, busyNs[2] / 1e6, busyNs[3] / 1e6, waitNs / 1e6);
            std::fprintf(stderr, "[gs:threads] raster threads waited for earlier jobs ms %.0f %.0f %.0f; drawing alone ms %.0f; ring slot waits ms %.0f\n",
                         afterWaitNs[0] / 1e6, afterWaitNs[1] / 1e6, afterWaitNs[2] / 1e6, soloNs / 1e6, ringWaitNs / 1e6);
        }
    };
    ThreadStats s_threadStats;

    void gsThreadStatsTick(uint64_t lockWaitNs)
    {
        s_threadStats.tick(lockWaitNs);
    }

    uint64_t elapsedNs(std::chrono::steady_clock::time_point since)
    {
        return static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - since).count());
    }

    // Pages a transfer rectangle covers.
    PageSet transferPages(uint32_t bp, uint32_t bw, uint8_t psm, uint32_t x, uint32_t y, uint32_t w, uint32_t h)
    {
        PageSet pages;
        if (w == 0u || h == 0u)
            return pages;
        addRectPages(pages, psm, bp, std::max<uint32_t>(bw, 1u), static_cast<int>(x), static_cast<int>(y),
                     static_cast<int>(x + w - 1u), static_cast<int>(y + h - 1u));
        return pages;
    }

    // Pages PresentFromLocalMemory can read for this request.
    PageSet presentationPages(const GSPresentationRequest &request)
    {
        PageSet pages;
        const auto addFrame = [&](const GSFrameReg &frame, uint32_t x, uint32_t y, uint32_t width, uint32_t height) {
            addRectPages(pages, frame.psm, GSInternal::framePageBaseToBlock(frame.fbp), std::max<uint32_t>(frame.fbw, 1u),
                         static_cast<int>(x), static_cast<int>(y),
                         static_cast<int>(x + width - 1u), static_cast<int>(y + height - 1u));
        };
        const uint64_t dispfb[2] = {request.dispfb1, request.dispfb2};
        const uint64_t display[2] = {request.display1, request.display2};
        for (int i = 0; i < 2; ++i)
        {
            const GSFrameReg frame = decodeDisplayFrame(dispfb[i]);
            const GSDisplayReadOrigin origin = decodeDisplayReadOrigin(dispfb[i]);
            uint32_t width = 0u, height = 0u;
            decodeDisplaySize(display[i], width, height);
            addFrame(frame, origin.x, origin.y, width, height);
            if (request.hasPreferredSource)
                addFrame(request.preferredSource, 0u, 0u, width, height);
            // A black display buffer at page 0 falls back to the context frames.
            if (frame.fbp == 0u)
                for (const GSFrameReg &candidate : request.contextFrames)
                    addFrame(candidate, 0u, 0u, width, height);
        }
        return pages;
    }
}

struct GSCpuBackend::RasterThreads
{
    struct Job
    {
        struct Primitive
        {
            std::array<GSVertex, 3> vertices;
            // The pixels it can cover, for a sliceable job.
            int x0, y0, x1, y1;
        };
        // The primitives of a run with the same state, vertexCount vertices
        // each (see append).
        std::vector<Primitive> primitives;
        uint8_t vertexCount = 0u;
        GSDrawState state;
        PixelPipe pipe;
        TexSampler sampler;
        int yMin = INT_MIN, yMax = INT_MAX;
        // Starts only once every thread has finished jobs [0, after).
        uint64_t after = 0u;
        // A host-to-local transfer chunk instead of a primitive (see
        // QueueUploadIfBusy): each thread writes the rows it owns.
        bool upload = false;
        // The palette was still being written when this was queued: the
        // raster threads read it (jobs [0, after) write it).
        bool clutLater = false;
        // Drawn whole by the first thread alone, in pixel order (a primitive
        // that samples what it draws); the others skip it.
        bool solo = false;
        // Sprites or triangles that may be drawn some rows at a time, with
        // the jobs around them in between (see drawTogether), and the rows
        // and the number of pixels they can cover.
        bool sliceable = false;
        int y0 = 0, y1 = -1;
        uint32_t area = 0u;
        bool depth = false;
        // One sprite that replaces what was there (replacesFrame), all of it.
        bool replaces = false;
        std::vector<uint8_t> uploadData;
        std::vector<GSUploadSegment> uploadSegments;
        uint8_t *vram = nullptr;
        uint32_t vramSize = 0u;

        void setState(const GSPrimitiveBatch &batch)
        {
            // Bytes, padding included: append compares them.
            std::memcpy(static_cast<void *>(&state), &batch.state, sizeof(state));
            vertexCount = batch.vertexCount;
        }

        void setSingle(const GSPrimitiveBatch &batch)
        {
            setState(batch);
            primitives.push_back({batch.vertices, 0, 0, 0, 0});
        }
    };

    explicit RasterThreads(unsigned count) : ring(kRingSize), done(count, 0u)
    {
        lastWrite.fill(0u);
        lastRead.fill(0u);
        for (unsigned i = 0; i < count; ++i)
            threads.emplace_back([this, i, count] { run(static_cast<int>(i), static_cast<int>(count)); });
    }

    ~RasterThreads()
    {
        {
            std::lock_guard<std::mutex> lock(mutex);
            stop = true;
        }
        workCv.notify_all();
        for (auto &thread : threads)
            thread.join();
    }

    void run(int band, int bands)
    {
#if defined(__linux__)
        char name[16];
        std::snprintf(name, sizeof(name), "GSRaster%d", band);
        pthread_setname_np(pthread_self(), name);
#endif
        ThreadPlacement::apply(ThreadPlacement::Role::Other);
        uint64_t next = 0u;
        uint64_t allDone = 0u; // jobs every thread is known to have finished
        uint64_t told = 0u;    // the last count the game waited for that was answered
        for (;;)
        {
            uint64_t end;
            {
                std::unique_lock<std::mutex> lock(mutex);
                done[static_cast<size_t>(band)] = next;
                doneCv.notify_all();
                workCv.wait(lock, [&] { return stop || head > next; });
                if (head == next)
                    return;
                end = head;
            }
            const auto t0 = std::chrono::steady_clock::now();
            while (next < end)
            {
                const Job &job = ring[next % kRingSize];
                if (job.after > allDone || answers(next, told))
                {
                    // Tell the game what is ready before drawing any more.
                    std::unique_lock<std::mutex> lock(mutex);
                    told = wanted.load(std::memory_order_relaxed);
                    done[static_cast<size_t>(band)] = next;
                    doneCv.notify_all();
                    if (slowestLocked() < job.after)
                    {
                        const auto w0 = std::chrono::steady_clock::now();
                        doneCv.wait(lock, [&] { return slowestLocked() >= job.after; });
                        s_threadStats.afterWaitNs[band & 3] += elapsedNs(w0);
                    }
                    allDone = slowestLocked();
                }
                if (job.upload)
                    runUpload(job, band, bands);
                else if (job.solo)
                {
                    if (band == 0)
                    {
                        const auto s0 = std::chrono::steady_clock::now();
                        drawJob(job, 0, 1);
                        s_threadStats.soloNs += elapsedNs(s0);
                    }
                }
                else if (const uint64_t together = drawTogether(next, end, allDone, band, bands))
                {
                    next += together;
                    continue;
                }
                else
                    drawJob(job, band, bands);
                ++next;
            }
            s_threadStats.busyNs[band & 3] += elapsedNs(t0);
        }
    }

    // job.sampler, or a copy of it in `own` with the palette.
    static const TexSampler &samplerOf(const Job &job, TexSampler &own)
    {
        if (!job.clutLater)
            return job.sampler;
        own = job.sampler;
        loadClut(own, job.state, own.vram);
        return own;
    }

    static void drawJob(const Job &job, int band, int bands)
    {
        TexSampler own;
        const TexSampler &sampler = samplerOf(job, own);
        GSPrimitiveBatch batch;
        batch.state = job.state;
        batch.vertexCount = job.vertexCount;
        for (const Job::Primitive &primitive : job.primitives)
        {
            batch.vertices = primitive.vertices;
            drawQueued(batch, job.pipe, sampler, band, bands, job.yMin, job.yMax);
        }
    }

    // The part of a sliceable job in rows [y0, y1], but for what is all under
    // `cover`, a sprite drawn later.
    static void drawJobRows(const Job &job, int band, int bands, int y0, int y1, const Job::Primitive *cover)
    {
        // A depth written shows even where the colour doesn't.
        if (!job.pipe.zmask)
            cover = nullptr;
        TexSampler own;
        const TexSampler &sampler = samplerOf(job, own);
        GSPrimitiveBatch batch;
        batch.state = job.state;
        batch.vertexCount = job.vertexCount;
        for (const Job::Primitive &primitive : job.primitives)
        {
            if (primitive.y1 < y0 || primitive.y0 > y1)
                continue;
            if (cover && primitive.x0 >= cover->x0 && primitive.x1 <= cover->x1 && std::max(primitive.y0, y0) >= cover->y0 &&
                std::min(primitive.y1, y1) <= cover->y1)
                continue;
            batch.vertices = primitive.vertices;
            drawQueued(batch, job.pipe, sampler, band, bands, std::max(job.yMin, y0), std::min(job.yMax, y1));
        }
    }

    // Whether the game waits for jobs that this thread is past, and hasn't
    // been told so.
    bool answers(uint64_t next, uint64_t told) const
    {
        const uint64_t count = wanted.load(std::memory_order_relaxed);
        return next >= count && told != count;
    }

    // Draws the jobs from `next` on that need nothing of each other but
    // their order, a slice of the frame at a time: all of them in the first
    // rows, then all of them in the next. Full-screen layers drawn over each
    // other (DQ8's menus have ten) then find the frame in the cache instead
    // of fetching all of it again for every layer. Each pixel still gets the
    // jobs in order, from the thread that owns its row. Returns how many jobs
    // that was, 0 if it isn't worth it.
    uint64_t drawTogether(uint64_t next, uint64_t end, uint64_t allDone, int band, int bands) const
    {
        constexpr int kSliceRows = 64;
        constexpr uint64_t kWorthwhile = 100000u; // pixels
        constexpr uint32_t kCovering = 100000u;   // likewise
        struct Rows
        {
            int y0, y1;
        };
        std::array<Rows, kRingSize> rows;
        const Job &first = ring[next % kRingSize];
        if (!first.sliceable)
            return 0u;
        uint64_t pixels = 0u;
        size_t count = 0u, primitives = 0u;
        int y0 = INT_MAX, y1 = INT_MIN;
        bool depth = false;
        for (uint64_t i = next; i < end; ++i, ++count)
        {
            const Job &job = ring[i % kRingSize];
            // A later `after` means it reads or replaces something that one
            // of these jobs writes or reads.
            if (!job.sliceable || job.after > allDone)
                break;
            if (job.pipe.fbp != first.pipe.fbp || job.pipe.fbw != first.pipe.fbw || job.pipe.fpsm != first.pipe.fpsm ||
                job.pipe.zbp != first.pipe.zbp || job.pipe.zpsm != first.pipe.zpsm)
                break;
            rows[count] = {job.y0, job.y1};
            y0 = std::min(y0, job.y0);
            y1 = std::max(y1, job.y1);
            pixels += job.area;
            primitives += job.primitives.size();
            depth = depth || job.depth;
        }
        if (primitives < 2u || pixels < kWorthwhile)
            return 0u;
        if (depth)
        {
            // Where colour and depth share memory the order of the rows
            // matters too. A page holds 32 rows, or more.
            const uint32_t pages = (static_cast<uint32_t>(y1) / 32u + 1u) * first.pipe.fbw;
            const uint32_t frame = first.pipe.fbp / 32u, z = first.pipe.zbp / 32u;
            if (pageRangesOverlap(frame, frame + pages, z, z + pages))
                return 0u;
        }
        for (int slice = y0 & ~(kSliceRows - 1); slice <= y1; slice += kSliceRows)
        {
            const int last = slice + kSliceRows - 1;
            // The last sprite that replaces the frame in most of the slice:
            // DQ8 clears the screen twice, copies a picture over it and
            // fills it again before its menus.
            size_t covering = count;
            for (size_t i = count; i-- > 1u && covering == count;)
            {
                const Job &job = ring[(next + i) % kRingSize];
                if (job.replaces && job.area >= kCovering && job.y0 <= std::max(slice, y0) && job.y1 >= slice)
                    covering = i;
            }
            const Job::Primitive *const cover =
                covering != count ? &ring[(next + covering) % kRingSize].primitives.front() : nullptr;
            for (size_t i = 0u; i < count; ++i)
            {
                if (rows[i].y1 < slice || rows[i].y0 > last)
                    continue;
                drawJobRows(ring[(next + i) % kRingSize], band, bands, slice, last, i < covering ? cover : nullptr);
            }
        }
        return count;
    }

    static void runUpload(const Job &job, int band, int bands)
    {
        for (const GSUploadSegment &segment : job.uploadSegments)
        {
            GSTransferSnapshot state = segment.start;
            const UploadWriter write(job.vram, segment.transfer, job.vramSize);
            unpackUpload(segment.transfer, state, job.uploadData.data() + segment.offset, static_cast<uint32_t>(segment.size),
                         [&](uint32_t x, uint32_t y, uint32_t value)
                         {
                             if (ownsRow(static_cast<int>(y), band, bands))
                                 write(x, y, value);
                         },
                         [&](uint32_t y) { return ownsRow(static_cast<int>(y), band, bands); },
                         Row32Writer{write});
        }
    }

    // Whether every thread has finished jobs [0, count).
    bool isDone(uint64_t count)
    {
        if (count > knownDone)
        {
            std::lock_guard<std::mutex> lock(mutex);
            knownDone = slowestLocked();
        }
        return count <= knownDone;
    }

    // Lets the raster threads at the published jobs. They sleep when they
    // have none, and waking them for every primitive cost more than drawing
    // a letter; a few at a time also gives drawTogether something to work
    // with. Whoever waits for a job announces it, so none is forgotten.
    void announce()
    {
        closeRun();
        if (announced == published)
            return;
        {
            std::lock_guard<std::mutex> lock(mutex);
            head = published;
        }
        announced = published;
        quietPrimitives = 0u;
        workCv.notify_all();
    }

    uint64_t slowestLocked() const
    {
        uint64_t value = head;
        for (uint64_t d : done)
            value = std::min(value, d);
        return value;
    }

    // Waits until jobs [0, count) are finished by every thread.
    void waitFor(uint64_t count, bool presenting = false)
    {
        if (isDone(count))
            return;
        if (count > announced)
            announce();
        std::unique_lock<std::mutex> lock(mutex);
        const auto t0 = std::chrono::steady_clock::now();
        waitLocked(lock, count);
        (presenting ? s_threadStats.presentWaitNs : s_threadStats.waitNs) += elapsedNs(t0);
        ++(presenting ? s_threadStats.presentWaits : s_threadStats.waits);
    }

    void waitLocked(std::unique_lock<std::mutex> &lock, uint64_t count)
    {
        if (slowestLocked() >= count)
            return;
        // The threads otherwise tell what they finished only at the end of
        // what they were given.
        wanted.store(count, std::memory_order_relaxed);
        doneCv.wait(lock, [&] { return slowestLocked() >= count; });
        wanted.store(~0ull, std::memory_order_relaxed);
    }

    void drain()
    {
        closeRun();
        ++s_threadStats.drains;
        waitFor(published);
        // Writes outside the jobs (synchronous draws, transfers, resets)
        // only happen after a drain: page counters no longer tell what a
        // presentation snapshot may have missed.
        ++drainEpoch;
    }

    // The jobs to wait for before reading / writing these pages.
    uint64_t writersOf(const PageSet &pages)
    {
        closeRun();
        if (pages.all())
            return published;
        uint64_t need = 0u;
        for (size_t p = pages._Find_first(); p < pages.size(); p = pages._Find_next(p))
            need = std::max(need, lastWrite[p]);
        return need;
    }

    uint64_t readersOf(const PageSet &pages)
    {
        closeRun();
        return publishedReadersOf(pages);
    }

    // Without those in the open run.
    uint64_t publishedReadersOf(const PageSet &pages) const
    {
        if (pages.all())
            return published;
        uint64_t need = 0u;
        for (size_t p = pages._Find_first(); p < pages.size(); p = pages._Find_next(p))
            need = std::max(need, lastRead[p]);
        return need;
    }

    // The jobs that wrote these pages with the rows dealt otherwise: their
    // threads aren't the ones that write them next.
    uint64_t otherWritersOf(const PageSet &pages, const PageOwners &owners) const
    {
        uint64_t need = 0u;
        for (size_t p = pages._Find_first(); p < pages.size(); p = pages._Find_next(p))
            if (lastOwners[p] != owners[p])
                need = std::max(need, lastWrite[p]);
        return need;
    }

    // Once a job that writes them is filled in.
    void setOwners(const PageSet &pages, const PageOwners &owners)
    {
        for (size_t p = pages._Find_first(); p < pages.size(); p = pages._Find_next(p))
            lastOwners[p] = owners[p];
    }

    uint64_t usersOf(const PageSet &pages)
    {
        closeRun();
        if (pages.all())
            return published;
        uint64_t need = 0u;
        for (size_t p = pages._Find_first(); p < pages.size(); p = pages._Find_next(p))
            need = std::max({need, lastWrite[p], lastRead[p]});
        return need;
    }

    // Whether another thread would write some block of this transfer than the
    // one that writes it for an earlier transfer of the same pending job:
    // nothing orders the two then. DQ8 uploads a texture and, over its unused
    // end, the palettes of its characters.
    bool uploadClashes(const GSTransferCommand &transfer) const
    {
        return !forUploadBlocks(transfer, [&](uint32_t block, uint32_t owner) {
            return uploadOwners[block] >> 8u != uploadSerial || (uploadOwners[block] & 0xffu) == owner;
        });
    }

    void addUpload(const GSTransferCommand &transfer)
    {
        forUploadBlocks(transfer, [&](uint32_t block, uint32_t owner) {
            uploadOwners[block] = uploadSerial << 8u | owner;
            return true;
        });
    }

    // Calls check(block, owner) for each 256-byte block of a transfer until
    // that is false. `owner` tells which threads write which of its rows.
    template <class Check>
    bool forUploadBlocks(const GSTransferCommand &transfer, Check &&check) const
    {
        const auto &bitblt = transfer.bitbltbuf;
        const GSMem::SwizzleTable swizzle = GSMem::GetSwizzleTable(bitblt.dpsm);
        if (!swizzle.table)
            return false;
        if (transfer.trxreg.rrw == 0u || transfer.trxreg.rrh == 0u)
            return true;
        const uint32_t pagePixels = swizzle.pageWidth * swizzle.pageHeight;
        const uint32_t blockPixels = pagePixels / 32u;
        const uint32_t blockHeight = blockPixels <= 128u ? 8u : 16u;
        const uint32_t blockWidth = blockPixels / blockHeight;
        const u16 *const table = swizzle.table + (bitblt.dbp % 32u) * pagePixels;
        const uint32_t pagesPerRow = std::max<uint32_t>(bitblt.dbw, 1u) * 64u / swizzle.pageWidth;
        const uint32_t x0 = transfer.trxpos.dsax, x1 = x0 + transfer.trxreg.rrw - 1u;
        const uint32_t y0 = transfer.trxpos.dsay, y1 = y0 + transfer.trxreg.rrh - 1u;
        for (uint32_t by = y0 / blockHeight; by <= y1 / blockHeight; ++by)
        {
            const uint32_t y = by * blockHeight;
            const uint32_t owner = (blockHeight == 8u ? 0u : 64u) + (y / 8u) % static_cast<uint32_t>(threads.size());
            for (uint32_t bx = x0 / blockWidth; bx <= x1 / blockWidth; ++bx)
            {
                const uint32_t x = bx * blockWidth;
                const uint32_t page = bitblt.dbp / 32u + (y / swizzle.pageHeight) * pagesPerRow + x / swizzle.pageWidth;
                const uint32_t pixel = page * pagePixels + table[(y % swizzle.pageHeight) * swizzle.pageWidth + x % swizzle.pageWidth];
                if (!check((pixel / blockPixels) % kBlocks, owner))
                    return false;
            }
        }
        return true;
    }

    // The slot for the next job, once every thread is past its last use.
    // Producer side only, like reserve().
    std::vector<uint8_t> takeSpareUpload()
    {
        if (spareUploads.empty())
            return {};
        std::vector<uint8_t> buffer = std::move(spareUploads.back());
        spareUploads.pop_back();
        return buffer;
    }

    Job &reserve()
    {
        closeRun();
        if (published >= kRingSize && !isDone(published - kRingSize + 1u))
        {
            announce();
            const auto t0 = std::chrono::steady_clock::now();
            std::unique_lock<std::mutex> lock(mutex);
            // Not just the one slot: that would be a wait for every job.
            waitLocked(lock, published - kRingSize + kRingSize / 8u);
            s_threadStats.waitNs += elapsedNs(t0);
            s_threadStats.ringWaitNs += elapsedNs(t0);
        }
        Job &job = ring[published % kRingSize];
        job.solo = false;
        job.clutLater = false;
        job.sliceable = false;
        job.primitives.clear();
        if (job.upload)
        {
            // Every thread is past this slot: free its pixels, uploads can
            // be megabytes and the ring would otherwise keep 512 of them.
            // Two are kept for the next uploads (DQ8 queues one CLUT atlas
            // a frame), so their storage is not allocated afresh each time.
            job.upload = false;
            if (spareUploads.size() < 2)
            {
                job.uploadData.clear();
                spareUploads.push_back(std::move(job.uploadData));
            }
            std::vector<uint8_t>().swap(job.uploadData);
            std::vector<GSUploadSegment>().swap(job.uploadSegments);
        }
        return job;
    }

    // Leaves the job just filled in open for more primitives with the same
    // state. Almost everything DQ8 draws comes in such runs (the letters of
    // a text, the 18x18 tiles of a window, the triangles of a model), and
    // working out the state and its pages costs more than most of them.
    void openRun(const PageSet &reads, const PageSet &writes)
    {
        ++s_threadStats.runs;
        runOpen = true;
        runReads = reads;
        runWrites = writes;
    }

    // Publishes the open run, if any. Everything that asks about the jobs
    // comes through here first.
    void closeRun()
    {
        if (!runOpen)
            return;
        runOpen = false;
        publish(runReads, runWrites);
    }

    // Adds a primitive to the open run. False when it can't be part of it.
    bool append(const GSPrimitiveBatch &batch)
    {
        if (!runOpen)
            return false;
        Job &job = ring[published % kRingSize];
        // Bytes that differ only in the padding just start another run.
        if (job.primitives.size() >= kAnnounceEvery || job.vertexCount != batch.vertexCount ||
            std::memcmp(static_cast<const void *>(&job.state), &batch.state, sizeof(GSDrawState)) != 0)
            return false;
        int x0, y0, x1, y1;
        const bool visible = targetRect(batch, x0, y0, x1, y1);
        PageOwners owners;
        const PageSet writes = visible ? rectPages(batch.state, x0, y0, x1, y1, owners, static_cast<int>(threads.size())) : PageSet{};
        const PageSet more = writes & ~runWrites;
        if (more.any())
        {
            if ((more & runReads).any())
                return false; // may sample what it draws
            const uint64_t before = std::max(publishedReadersOf(more), otherWritersOf(more, owners));
            if (before > job.after && !isDone(before))
                job.after = before;
            setOwners(more, owners);
            runWrites |= more;
        }
        addPrimitive(job, batch, visible, x0, y0, x1, y1);
        return true;
    }

    // Puts a primitive in a job, with the pixels targetRect gives (a sprite
    // knows its own exactly).
    static void addPrimitive(Job &job, const GSPrimitiveBatch &batch, bool visible, int x0, int y0, int x1, int y1)
    {
        job.replaces = false;
        SpriteRect rect;
        if (batch.state.prim.type == GS_PRIM_SPRITE && visible && rect.setup(batch))
        {
            x0 = rect.x0;
            y0 = rect.y0;
            x1 = rect.x1;
            y1 = rect.y1;
            job.replaces = job.primitives.empty() && replacesFrame(batch, job.pipe);
        }
        job.primitives.push_back({batch.vertices, x0, y0, x1, y1});
        // Pixels past the buffer's width are those of a lower row.
        if (!visible || static_cast<uint32_t>(x1) >= job.pipe.fbw * 64u)
        {
            job.sliceable = false;
            return;
        }
        job.y0 = std::min(job.y0, y0);
        job.y1 = std::max(job.y1, y1);
        job.area += static_cast<uint32_t>(x1 - x0 + 1) * static_cast<uint32_t>(y1 - y0 + 1);
    }

    void publish(const PageSet &reads, const PageSet &writes)
    {
        const uint64_t count = published + 1u;
        for (size_t p = reads._Find_first(); p < reads.size(); p = reads._Find_next(p))
            lastRead[p] = count;
        for (size_t p = writes._Find_first(); p < writes.size(); p = writes._Find_next(p))
            lastWrite[p] = count;
        // The pieces of a cleared screen wait for what comes after them:
        // often a picture that covers it all (see drawTogether).
        const Job &job = ring[published % kRingSize];
        const bool clears = job.state.prim.type == GS_PRIM_SPRITE && !job.state.prim.tme && !job.state.prim.abe && !job.upload;
        quietPrimitives += clears ? 0u : job.primitives.size();
        published = count;
        if (published - announced >= kAnnounceEvery || quietPrimitives >= kAnnounceEvery)
            announce();
    }

    static constexpr size_t kRingSize = 512u;
    static constexpr uint32_t kBlocks = 16384u;
    // Per block, the pending upload that writes it last and how.
    std::vector<uint32_t> uploadOwners = std::vector<uint32_t>(kBlocks);
    uint32_t uploadSerial = 1u;
    static constexpr uint64_t kAnnounceEvery = 64u;
    std::vector<std::vector<uint8_t>> spareUploads;
    std::vector<Job> ring;
    std::vector<uint64_t> done;
    std::vector<std::thread> threads;
    std::mutex mutex;
    std::condition_variable workCv, doneCv;
    uint64_t head = 0u;
    bool stop = false;
    // What the producer waits for, all ones when it doesn't.
    std::atomic<uint64_t> wanted{~0ull};
    // Producer side, under the backend mutex: jobs published, and per page
    // the job count after the last job that writes / reads it.
    uint64_t published = 0u, announced = 0u, knownDone = 0u;
    // Primitives in the jobs published but not announced.
    size_t quietPrimitives = 0u;
    // The run being added to (its job is the next one to publish) and the
    // pages it reads and writes so far.
    bool runOpen = false;
    PageSet runReads, runWrites;
    std::array<uint64_t, 512> lastWrite{}, lastRead{};
    PageOwners lastOwners{}; // of the last job that writes it
    uint64_t drainEpoch = 0u;
    // Tells a presentation snapshot taken from another RasterThreads apart.
    const uint64_t instance = nextInstance();
    static uint64_t nextInstance()
    {
        static std::atomic<uint64_t> counter{0u};
        return counter.fetch_add(1u, std::memory_order_relaxed) + 1u;
    }
};

GSCpuBackend::~GSCpuBackend() = default;

void GSCpuBackend::Flush()
{
    std::lock_guard<std::mutex> lock(m_mutex);
    if (m_threads)
        m_threads->announce();
}

void GSCpuBackend::DrainUnlocked() const
{
    FlushPendingUploadUnlocked();
    if (m_threads)
        m_threads->drain();
}

void GSCpuBackend::EnqueuePrimitive(const GSPrimitiveBatch &batch)
{
    const GSDrawState &state = batch.state;
    const GSPrimType type = state.prim.type;
    const bool queueable = type == GS_PRIM_SPRITE || type == GS_PRIM_TRIANGLE ||
                           type == GS_PRIM_TRISTRIP || type == GS_PRIM_TRIFAN ||
                           type == GS_PRIM_LINE || type == GS_PRIM_LINESTRIP || type == GS_PRIM_POINT;
    if (!queueable)
    {
        ++s_threadStats.nonQueueable;
        m_threads->drain();
        DrawPrimitive(batch);
        return;
    }

    if (m_threads->append(batch))
    {
        ++s_threadStats.queued;
        return;
    }

    int x0, y0, x1, y1;
    const bool visible = targetRect(batch, x0, y0, x1, y1);
    PageOwners owners;
    const PageSet target = visible ? rectPages(state, x0, y0, x1, y1, owners, static_cast<int>(m_threadCount)) : PageSet{};
    PageSet source;
    if (state.prim.tme)
        source = sourcePages(state);
    // The texels are read by the raster threads, and so is the CLUT when a
    // queued job still writes it; what this draws may still be read by queued
    // jobs (typically the next frame clearing the buffer the last one is
    // still being copied from): the raster threads wait for those jobs
    // themselves, so the game can go on with the next frame. Jobs writing the
    // same pixels draw each row before this one anyway, unless another thread
    // has it now.
    uint64_t after = std::max(m_threads->readersOf(target), m_threads->otherWritersOf(target, owners));
    m_threads->setOwners(target, owners);
    bool clutLater = false;
    if (state.prim.tme)
    {
        PageSet clut;
        addClutPages(clut, state);
        const uint64_t clutNeed = m_threads->writersOf(clut);
        clutLater = !m_threads->isDone(clutNeed);
        // A draw onto pages it reads needs its CLUT before it starts.
        if (clutLater && (source & target).any())
        {
            ++s_threadStats.sourceWaits;
            m_threads->waitFor(clutNeed);
            clutLater = false;
        }
        after = std::max(after, m_threads->writersOf(source));
    }
    if (m_threads->isDone(after))
        after = 0u;

    if ((source & target).any() && samplesWhatItDraws(batch, sourcePages(state, false)))
    {
        if (type == GS_PRIM_SPRITE && EnqueueSpriteChunks(batch))
            return;
        // Samples what it draws: only one thread, in pixel order, gives the
        // same answer. The first raster thread draws it once every job before
        // it is finished, so the game goes on meanwhile. Its target pages are
        // also published as read: later jobs drawing them (which otherwise
        // only order themselves row by row, per thread) wait for it too.
        ++s_threadStats.selfAlone;
        RasterThreads::Job &job = m_threads->reserve();
        job.setSingle(batch);
        job.yMin = INT_MIN;
        job.yMax = INT_MAX;
        job.after = m_threads->published;
        job.solo = true;
        setupPixelPipe(job.pipe, state, m_vram, m_readVramFuncs.data(), m_writeVramFuncs.data());
        setupTexSampler(job.sampler, state, m_vram, m_readVramFuncs.data());
        m_threads->publish(source | target, target);
        return;
    }

    ++s_threadStats.queued;
    RasterThreads::Job &job = m_threads->reserve();
    job.setState(batch);
    job.yMin = INT_MIN;
    job.yMax = INT_MAX;
    job.after = after;
    setupPixelPipe(job.pipe, state, m_vram, m_readVramFuncs.data(), m_writeVramFuncs.data());
    job.clutLater = clutLater;
    if (state.prim.tme)
        setupTexSampler(job.sampler, state, m_vram, m_readVramFuncs.data(), !clutLater);
    job.sliceable = type != GS_PRIM_LINE && type != GS_PRIM_LINESTRIP && type != GS_PRIM_POINT &&
                    (source & target).none();
    job.depth = ((state.context.test >> 17) & 3u) > 1u || !state.context.zbuf.zmask;
    job.y0 = INT_MAX;
    job.y1 = INT_MIN;
    job.area = 0u;
    RasterThreads::addPrimitive(job, batch, visible, x0, y0, x1, y1);
    if ((source & target).none())
        m_threads->openRun(source, target);
    else
        m_threads->publish(source, target);
}

// A sprite that samples pages it draws: queued in row chunks, each started
// only when every thread has finished the one before, when no chunk samples
// pages it writes itself (see spriteChunkPages). False: draw it in one go.
bool GSCpuBackend::EnqueueSpriteChunks(const GSPrimitiveBatch &batch)
{
    const PageSet target = targetPages(batch);
    const PageSet source = sourcePages(batch.state);
    SpriteRows rows;
    if (!spriteRows(batch, rows))
        return false;
    const int chunkRows = 16 * static_cast<int>(m_threadCount);
    const int first = rows.y0 & ~7;
    for (int c0 = first; c0 <= rows.y1; c0 += chunkRows)
    {
        const int c1 = std::min(c0 + chunkRows - 1, rows.y1);
        PageSet chunkSource, chunkTarget;
        spriteChunkPages(batch, rows, std::max(c0, rows.y0), c1, chunkSource, chunkTarget);
        if ((chunkSource & chunkTarget).any())
            return false;
    }

    PixelPipe pipe;
    TexSampler sampler;
    setupPixelPipe(pipe, batch.state, m_vram, m_readVramFuncs.data(), m_writeVramFuncs.data());
    setupTexSampler(sampler, batch.state, m_vram, m_readVramFuncs.data());
    for (int c0 = first; c0 <= rows.y1; c0 += chunkRows)
    {
        RasterThreads::Job &job = m_threads->reserve();
        job.setSingle(batch);
        job.pipe = pipe;
        job.sampler = sampler;
        job.yMin = c0;
        job.yMax = c0 + chunkRows - 1;
        job.after = m_threads->published;
        m_threads->publish(source, target);
    }
    ++s_threadStats.chunked;
    return true;
}

// An upload into pages queued jobs still read or write: rather than waiting
// for them (DQ8 rewrites a 16x16 texture each frame that the previous frame
// is still sampling, which held the game a whole frame), queue it behind
// them. Every upload that follows, busy or not, joins the same job so that
// uploads stay in order; the job is published as soon as anything else
// reaches the backend (a draw, another kind of transfer, a readback). DQ8
// sends its CLUT atlas as ~300 16x16 uploads in a row, which become one job.
bool GSCpuBackend::QueueUploadIfBusy(const uint8_t *data, uint32_t sizeBytes)
{
    const bool continuing = m_pendingUpload.active && !m_pendingUpload.segments.empty() &&
                            m_transferState.copiedPixels != 0u;
    if (!continuing)
    {
        if (m_pendingUpload.active && m_threads->uploadClashes(m_transfer))
            FlushPendingUploadUnlocked();
        const PageSet pages = transferPages(m_transfer.bitbltbuf.dbp, m_transfer.bitbltbuf.dbw, m_transfer.bitbltbuf.dpsm,
                                            m_transfer.trxpos.dsax, m_transfer.trxpos.dsay,
                                            m_transfer.trxreg.rrw, m_transfer.trxreg.rrh);
        const uint64_t users = m_threads->usersOf(pages);
        if (!m_pendingUpload.active)
        {
            if (m_threads->isDone(users))
                return false;
            m_pendingUpload.active = true;
            m_pendingUpload.data.clear();
            if (m_pendingUpload.data.capacity() == 0)
                m_pendingUpload.data = m_threads->takeSpareUpload();
            m_pendingUpload.segments.clear();
            m_pendingUpload.after = 0u;
            m_threads->uploadSerial = m_threads->uploadSerial % 0xffffffu + 1u;
        }
        m_threads->addUpload(m_transfer);
        m_pendingUpload.after = std::max(m_pendingUpload.after, users);
        GSUploadSegment segment;
        segment.transfer = m_transfer;
        segment.start = m_transferState;
        segment.offset = m_pendingUpload.data.size();
        m_pendingUpload.segments.push_back(segment);
    }
    m_pendingUpload.data.insert(m_pendingUpload.data.end(), data, data + sizeBytes);
    m_pendingUpload.segments.back().size += sizeBytes;
    unpackUpload(m_transfer, m_transferState, data, sizeBytes, [](uint32_t, uint32_t, uint32_t) {});
    return true;
}

void GSCpuBackend::FlushPendingUploadUnlocked() const
{
    if (!m_pendingUpload.active)
        return;
    m_pendingUpload.active = false;
    PageSet pages;
    for (const GSUploadSegment &segment : m_pendingUpload.segments)
    {
        const GSTransferCommand &transfer = segment.transfer;
        pages |= transferPages(transfer.bitbltbuf.dbp, transfer.bitbltbuf.dbw, transfer.bitbltbuf.dpsm,
                               transfer.trxpos.dsax, transfer.trxpos.dsay,
                               transfer.trxreg.rrw, transfer.trxreg.rrh);
    }
    ++s_threadStats.uploadsQueued;
    RasterThreads::Job &job = m_threads->reserve();
    job.upload = true;
    job.uploadData.swap(m_pendingUpload.data);
    job.uploadSegments.swap(m_pendingUpload.segments);
    m_pendingUpload.data.clear();
    m_pendingUpload.segments.clear();
    job.vram = m_vram;
    job.vramSize = m_vramSize;
    job.yMin = INT_MIN;
    job.yMax = INT_MAX;
    job.after = m_pendingUpload.after;
    // Read and written: later draws into these pages, in whatever format,
    // wait for every thread to finish it.
    m_threads->publish(pages, pages);
}

// True when every page the display reads holds the same bytes as in the last
// snapshot taken into out (for the same set of pages).
bool GSCpuBackend::SnapshotForPresentation(const GSPresentationRequest &request, std::vector<uint8_t> &out) const
{
    std::lock_guard<std::mutex> lock(m_mutex);
    FlushPendingUploadUnlocked();
    thread_local PageSet lastPages;
    if (!m_vram || m_vramSize == 0u)
    {
        out.clear();
        lastPages.reset();
        return false;
    }
    if (!m_threads)
    {
        out.resize(m_vramSize);
        std::memcpy(out.data(), m_vram, m_vramSize);
        lastPages.reset();
        return false;
    }
    // Only the pages the display reads have to be finished and copied; the
    // rest of the snapshot is never looked at.
    const PageSet pages = presentationPages(request);
    m_threads->waitFor(m_threads->writersOf(pages), true);
    constexpr size_t kPageBytes = 8192u;
    if (out.size() != m_vramSize || pages.all() || m_vramSize != pages.size() * kPageBytes)
    {
        out.resize(m_vramSize);
        m_threads->drain();
        std::memcpy(out.data(), m_vram, m_vramSize);
        lastPages.reset();
        return false;
    }
    // A page no job has written since the last snapshot into out (and no
    // drain since, after which anything may have written it) still holds
    // what out holds: skip it instead of comparing 8 KB.
    thread_local const GSCpuBackend *lastBackend = nullptr;
    thread_local uint64_t lastInstance = 0u, lastPublished = 0u, lastEpoch = 0u;
    static const bool verify = [] {
        const char *value = std::getenv("PS2X_PRESENT_VERIFY");
        return value && value[0] == '1';
    }();
    const bool tracked = lastBackend == this && lastInstance == m_threads->instance &&
                         lastEpoch == m_threads->drainEpoch;
    bool same = pages == lastPages;
    for (size_t p = pages._Find_first(); p < pages.size(); p = pages._Find_next(p))
    {
        uint8_t *const dst = out.data() + p * kPageBytes;
        const uint8_t *const src = m_vram + p * kPageBytes;
        if (tracked && lastPages[p] && m_threads->lastWrite[p] <= lastPublished)
        {
            if (verify && std::memcmp(dst, src, kPageBytes) != 0)
            {
                static std::atomic<uint64_t> mismatches{0u};
                std::fprintf(stderr, "[gs] present verify: page %zu changed without a writer (%llu)\n", p,
                             static_cast<unsigned long long>(mismatches.fetch_add(1u) + 1u));
                std::memcpy(dst, src, kPageBytes);
                same = false;
            }
            continue;
        }
        if (std::memcmp(dst, src, kPageBytes) != 0)
        {
            std::memcpy(dst, src, kPageBytes);
            same = false;
        }
    }
    lastPages = pages;
    lastBackend = this;
    lastInstance = m_threads->instance;
    lastPublished = m_threads->published;
    lastEpoch = m_threads->drainEpoch;
    return same;
}
