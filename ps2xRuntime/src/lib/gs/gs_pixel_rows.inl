    // Blended and palette sprites, and shaded triangles, a row at a time: the row's source colours
    // first, in a plain array, then the blend with the frame eight pixels at
    // a time. Same arithmetic as drawSpriteFast, so the same pixels. Included
    // by gs_cpu_backend.cpp inside its anonymous namespace.

#if defined(__aarch64__) || defined(__SSE2__)
#define PS2_GS_PIXEL_ROWS 1

#if defined(__aarch64__)
    using Bytes16 = uint8x16_t;
    struct Wide16
    {
        uint16x8_t lo, hi;
    };
    inline Bytes16 loadBytes(const void *p) { return vld1q_u8(static_cast<const uint8_t *>(p)); }
    inline void storeBytes(void *p, Bytes16 v) { vst1q_u8(static_cast<uint8_t *>(p), v); }
    // Two 8-byte halves, a pair of pixels each.
    inline Bytes16 loadHalves(const uint8_t *lo, const uint8_t *hi) { return vcombine_u8(vld1_u8(lo), vld1_u8(hi)); }
    inline void storeHalves(uint8_t *lo, uint8_t *hi, Bytes16 v)
    {
        vst1_u8(lo, vget_low_u8(v));
        vst1_u8(hi, vget_high_u8(v));
    }
    inline Bytes16 splatWord(uint32_t v) { return vreinterpretq_u8_u32(vdupq_n_u32(v)); }
    inline Bytes16 splatByte(uint8_t v) { return vdupq_n_u8(v); }
    // Bits of a where mask is set, of b elsewhere.
    inline Bytes16 select(Bytes16 mask, Bytes16 a, Bytes16 b) { return vbslq_u8(mask, a, b); }
    inline Bytes16 andBytes(Bytes16 a, Bytes16 b) { return vandq_u8(a, b); }
    inline Bytes16 subSaturate(Bytes16 a, Bytes16 b) { return vqsubq_u8(a, b); }
    inline Bytes16 alphaOfPixels(Bytes16 v)
    {
        static const uint8_t kAlpha[16] = {3, 3, 3, 3, 7, 7, 7, 7, 11, 11, 11, 11, 15, 15, 15, 15};
        return vqtbl1q_u8(v, vld1q_u8(kAlpha));
    }
    inline Wide16 mulWide(Bytes16 a, Bytes16 b) { return {vmull_u8(vget_low_u8(a), vget_low_u8(b)), vmull_high_u8(a, b)}; }
    inline Wide16 mulAddWide(Wide16 w, Bytes16 a, Bytes16 b)
    {
        return {vmlal_u8(w.lo, vget_low_u8(a), vget_low_u8(b)), vmlal_high_u8(w.hi, a, b)};
    }
    inline Wide16 subSaturate(Wide16 a, Wide16 b) { return {vqsubq_u16(a.lo, b.lo), vqsubq_u16(a.hi, b.hi)}; }
    // Shifted right by 7, at most 255.
    inline Bytes16 narrow7(Wide16 w) { return vqshrn_high_n_u16(vqshrn_n_u16(w.lo, 7), w.hi, 7); }
    inline Bytes16 narrowRounded4(Wide16 w) { return vrshrn_high_n_u16(vrshrn_n_u16(w.lo, 4), w.hi, 4); }
    // (a * wa + b * wb + 128) >> 8 for two pairs of pixels in 16-bit channels.
    inline Bytes16 lerpWide(Wide16 a, Wide16 wa, Wide16 b, Wide16 wb)
    {
        const uint16x8_t lo = vmlaq_u16(vmulq_u16(a.lo, wa.lo), b.lo, wb.lo);
        const uint16x8_t hi = vmlaq_u16(vmulq_u16(a.hi, wa.hi), b.hi, wb.hi);
        return vrshrn_high_n_u16(vrshrn_n_u16(lo, 8), hi, 8);
    }
    inline Wide16 loadWide(const uint16_t *p) { return {vld1q_u16(p), vld1q_u16(p + 8)}; }
    inline Wide16 loadWidePixels(const uint16_t *a, const uint16_t *b, const uint16_t *c, const uint16_t *d)
    {
        return {vcombine_u16(vld1_u16(a), vld1_u16(b)), vcombine_u16(vld1_u16(c), vld1_u16(d))};
    }
    inline void storeWide(uint16_t *p, Wide16 w)
    {
        vst1q_u16(p, w.lo);
        vst1q_u16(p + 8, w.hi);
    }
    inline Wide16 splatWide(uint16_t v) { return {vdupq_n_u16(v), vdupq_n_u16(v)}; }
#else
    using Bytes16 = __m128i;
    struct Wide16
    {
        __m128i lo, hi;
    };
    inline Bytes16 loadBytes(const void *p) { return _mm_loadu_si128(static_cast<const __m128i *>(p)); }
    inline void storeBytes(void *p, Bytes16 v) { _mm_storeu_si128(static_cast<__m128i *>(p), v); }
    // Two 8-byte halves, a pair of pixels each.
    inline Bytes16 loadHalves(const uint8_t *lo, const uint8_t *hi)
    {
        return _mm_unpacklo_epi64(_mm_loadl_epi64(reinterpret_cast<const __m128i *>(lo)),
                                  _mm_loadl_epi64(reinterpret_cast<const __m128i *>(hi)));
    }
    inline void storeHalves(uint8_t *lo, uint8_t *hi, Bytes16 v)
    {
        _mm_storel_epi64(reinterpret_cast<__m128i *>(lo), v);
        _mm_storel_epi64(reinterpret_cast<__m128i *>(hi), _mm_unpackhi_epi64(v, v));
    }
    inline Bytes16 splatWord(uint32_t v) { return _mm_set1_epi32(static_cast<int>(v)); }
    inline Bytes16 splatByte(uint8_t v) { return _mm_set1_epi8(static_cast<char>(v)); }
    // Bits of a where mask is set, of b elsewhere.
    inline Bytes16 select(Bytes16 mask, Bytes16 a, Bytes16 b) { return _mm_or_si128(_mm_and_si128(mask, a), _mm_andnot_si128(mask, b)); }
    inline Bytes16 andBytes(Bytes16 a, Bytes16 b) { return _mm_and_si128(a, b); }
    inline Bytes16 subSaturate(Bytes16 a, Bytes16 b) { return _mm_subs_epu8(a, b); }
    inline Bytes16 alphaOfPixels(Bytes16 v)
    {
        v = _mm_srli_epi32(v, 24);
        v = _mm_or_si128(v, _mm_slli_epi32(v, 8));
        return _mm_or_si128(v, _mm_slli_epi32(v, 16));
    }
    inline Wide16 mulWide(Bytes16 a, Bytes16 b)
    {
        const __m128i zero = _mm_setzero_si128();
        return {_mm_mullo_epi16(_mm_unpacklo_epi8(a, zero), _mm_unpacklo_epi8(b, zero)),
                _mm_mullo_epi16(_mm_unpackhi_epi8(a, zero), _mm_unpackhi_epi8(b, zero))};
    }
    inline Wide16 mulAddWide(Wide16 w, Bytes16 a, Bytes16 b)
    {
        const Wide16 m = mulWide(a, b);
        return {_mm_add_epi16(w.lo, m.lo), _mm_add_epi16(w.hi, m.hi)};
    }
    inline Wide16 subSaturate(Wide16 a, Wide16 b) { return {_mm_subs_epu16(a.lo, b.lo), _mm_subs_epu16(a.hi, b.hi)}; }
    // Shifted right by 7, at most 255.
    inline Bytes16 narrow7(Wide16 w) { return _mm_packus_epi16(_mm_srli_epi16(w.lo, 7), _mm_srli_epi16(w.hi, 7)); }
    inline Bytes16 narrowRounded4(Wide16 w)
    {
        const __m128i half = _mm_set1_epi16(8);
        return _mm_packus_epi16(_mm_srli_epi16(_mm_add_epi16(w.lo, half), 4), _mm_srli_epi16(_mm_add_epi16(w.hi, half), 4));
    }
    // (a * wa + b * wb + 128) >> 8 for two pairs of pixels in 16-bit channels.
    inline Bytes16 lerpWide(Wide16 a, Wide16 wa, Wide16 b, Wide16 wb)
    {
        const __m128i half = _mm_set1_epi16(128);
        const __m128i lo = _mm_add_epi16(_mm_add_epi16(_mm_mullo_epi16(a.lo, wa.lo), _mm_mullo_epi16(b.lo, wb.lo)), half);
        const __m128i hi = _mm_add_epi16(_mm_add_epi16(_mm_mullo_epi16(a.hi, wa.hi), _mm_mullo_epi16(b.hi, wb.hi)), half);
        return _mm_packus_epi16(_mm_srli_epi16(lo, 8), _mm_srli_epi16(hi, 8));
    }
    inline Wide16 loadWide(const uint16_t *p) { return {loadBytes(p), loadBytes(p + 8)}; }
    inline Wide16 loadWidePixels(const uint16_t *a, const uint16_t *b, const uint16_t *c, const uint16_t *d)
    {
        return {loadHalves(reinterpret_cast<const uint8_t *>(a), reinterpret_cast<const uint8_t *>(b)),
                loadHalves(reinterpret_cast<const uint8_t *>(c), reinterpret_cast<const uint8_t *>(d))};
    }
    inline void storeWide(uint16_t *p, Wide16 w)
    {
        storeBytes(p, w.lo);
        storeBytes(p + 8, w.hi);
    }
    inline Wide16 splatWide(uint16_t v)
    {
        const __m128i s = _mm_set1_epi16(static_cast<short>(v));
        return {s, s};
    }
#endif

    // ((cs - cd) * as >> 7) + cd clamped to a byte, for the colours of four
    // pixels: cs*as + cd*(128-as) is not negative while as is at most 128,
    // and fits 16 bits; past 128 a negative sum would clamp to 0 as well.
    template <bool AlphaTo128>
    inline Bytes16 blendPixels(Bytes16 cs, Bytes16 cd)
    {
        const Bytes16 as = alphaOfPixels(cs);
        const Bytes16 one = splatByte(128u);
        Wide16 sum = mulAddWide(mulWide(cs, as), cd, subSaturate(one, as));
        if constexpr (!AlphaTo128)
            sum = subSaturate(sum, mulWide(cd, subSaturate(as, one)));
        return narrow7(sum);
    }

    // What one sprite row does to the frame.
    enum class RowMode : uint8_t { Copy, Blend, BlendTo128 };

    // Eight pixels at a time (surfaceRuns8). `source` holds the row's colours
    // from the first run on; [first, last] are the row's pixels in it, all
    // ones in `cover`.
    template <RowMode Mode, bool Frame24>
    void putRow(uint8_t *vram, const SurfaceRow &frameRow, const SurfaceRow::Column *runs, const uint32_t *source, const uint32_t *cover,
                size_t first, size_t last)
    {
        constexpr uint64_t kAlphas = 0xFF000000FF000000ull;
        const Bytes16 alphaBytes = splatWord(0xFF000000u);
        const SurfaceRow row = frameRow; // where writes to vram can't change it
        for (size_t at = 0u; at <= last; at += 8u, ++runs)
        {
            uint8_t *const d = vram + runOffset(row.pixel(*runs));
            const uint32_t *const s = source + at;
            const bool whole = at >= first && at + 7u <= last;
            if constexpr (Mode != RowMode::Copy)
            {
                // Clear texels are common (letters, the edges of a picture).
                uint64_t p[4];
                std::memcpy(p, s, sizeof(p));
                uint64_t alphas[4] = {kAlphas, kAlphas, kAlphas, kAlphas};
                if (!whole)
                {
                    std::memcpy(alphas, cover + at, sizeof(alphas));
                    for (uint64_t &mask : alphas)
                        mask &= kAlphas;
                }
                if (((p[0] & alphas[0]) | (p[1] & alphas[1]) | (p[2] & alphas[2]) | (p[3] & alphas[3])) == 0u)
                {
                    if constexpr (!Frame24)
                        for (uint32_t k = 0u; k < 4u; ++k)
                        {
                            uint64_t v;
                            std::memcpy(&v, d + k * 16u, 8u);
                            v &= ~alphas[k];
                            std::memcpy(d + k * 16u, &v, 8u);
                        }
                    continue;
                }
            }
            if constexpr (Mode != RowMode::Copy && !Frame24)
                if (whole)
                {
                    // Both halves side by side: neither waits for itself.
                    const Bytes16 cs0 = loadBytes(s), cs1 = loadBytes(s + 4u);
                    const Bytes16 cd0 = loadHalves(d, d + 16u), cd1 = loadHalves(d + 32u, d + 48u);
                    const Bytes16 out0 = blendPixels<Mode == RowMode::BlendTo128>(cs0, cd0);
                    const Bytes16 out1 = blendPixels<Mode == RowMode::BlendTo128>(cs1, cd1);
                    storeHalves(d, d + 16u, select(alphaBytes, cs0, out0));
                    storeHalves(d + 32u, d + 48u, select(alphaBytes, cs1, out1));
                    continue;
                }
            for (uint32_t h = 0u; h < 2u; ++h)
            {
                uint8_t *const lo = d + h * 32u, *const hi = lo + 16u;
                const Bytes16 cs = loadBytes(s + h * 4u);
                Bytes16 out = cs;
                if (Mode != RowMode::Copy || Frame24 || !whole)
                {
                    const Bytes16 cd = loadHalves(lo, hi);
                    if constexpr (Mode != RowMode::Copy)
                        out = select(alphaBytes, cs, blendPixels<Mode == RowMode::BlendTo128>(cs, cd));
                    if constexpr (Frame24)
                        out = select(alphaBytes, cd, out);
                    if (!whole)
                        out = select(loadBytes(cover + at + h * 4u), out, cd);
                }
                storeHalves(lo, hi, out);
            }
        }
    }

    inline void putRowAs(RowMode mode, bool frame24, uint8_t *vram, const SurfaceRow &row, const SurfaceRow::Column *runs,
                         const uint32_t *source, const uint32_t *cover, size_t first, size_t last)
    {
        if (mode == RowMode::Copy)
            frame24 ? putRow<RowMode::Copy, true>(vram, row, runs, source, cover, first, last)
                    : putRow<RowMode::Copy, false>(vram, row, runs, source, cover, first, last);
        else if (mode == RowMode::BlendTo128)
            frame24 ? putRow<RowMode::BlendTo128, true>(vram, row, runs, source, cover, first, last)
                    : putRow<RowMode::BlendTo128, false>(vram, row, runs, source, cover, first, last);
        else
            frame24 ? putRow<RowMode::Blend, true>(vram, row, runs, source, cover, first, last)
                    : putRow<RowMode::Blend, false>(vram, row, runs, source, cover, first, last);
    }

    // Pixels whose source alpha is 0: the colour stays and the alpha byte
    // becomes 0. Rows y and y+1 at once if `two` (surfaceColumns16).
    void clearAlpha(uint8_t *vram, const Surface &frame, const SurfaceRow::Column *runs, int y, bool two, const uint32_t *cover,
                    size_t first, size_t last)
    {
        const uint32_t none[8] = {};
        const Bytes16 colourBytes = splatWord(0x00FFFFFFu);
        const SurfaceRow row(frame, static_cast<uint32_t>(y)), next(frame, static_cast<uint32_t>(y) + (two ? 1u : 0u));
        for (size_t at = 0u; at <= last; at += 8u, ++runs)
        {
            const size_t from = first > at ? first - at : 0u, to = std::min<size_t>(last - at, 7u);
            if (two && from == 0u && to == 7u)
            {
                uint8_t *const block = vram + (runOffset(row.pixel(*runs)) & ~63u);
                for (uint32_t k = 0u; k < 64u; k += 16u)
                    storeBytes(block + k, andBytes(loadBytes(block + k), colourBytes));
                continue;
            }
            putRow<RowMode::BlendTo128, false>(vram, row, runs, none, cover + at, from, to);
            if (two)
                putRow<RowMode::BlendTo128, false>(vram, next, runs, none, cover + at, from, to);
        }
    }

    // Where the pixels of a row of a PSMT8 or PSMT4 block are: a row of 16
    // (32) pixels lies within one 64-byte column, at places that depend only
    // on y mod 16. Checked against the swizzle tables, not assumed.
    struct IndexLayout
    {
        bool t8 = false, t4 = false;
        alignas(16) uint8_t byte8[16][16] = {};
        alignas(16) uint8_t byte4[16][32] = {};
        alignas(16) uint8_t high4[16][32] = {}; // all ones for the byte's high nibble
        // Which pixel of the row each byte's nibbles are, or 0xFF.
        alignas(16) uint8_t low4From[16][64], high4From[16][64];

        IndexLayout()
        {
            t8 = learn(GS_PSM_T8, 16u, 1u, [&](uint32_t y, uint32_t i) -> uint8_t & { return byte8[y][i]; });
            t4 = learn(GS_PSM_T4, 32u, 2u, [&](uint32_t y, uint32_t i) -> uint8_t & { return byte4[y][i]; });
            std::memset(low4From, 0xFF, sizeof(low4From));
            std::memset(high4From, 0xFF, sizeof(high4From));
            // byte4 holds nibbles so far.
            for (uint32_t y = 0u; y < 16u; ++y)
                for (uint32_t i = 0u; i < 32u; ++i)
                {
                    high4[y][i] = (byte4[y][i] & 1u) != 0u ? 0xFFu : 0u;
                    byte4[y][i] >>= 1;
                    (high4[y][i] != 0u ? high4From : low4From)[y][byte4[y][i] & 63u] = static_cast<uint8_t>(i);
                }
        }

        template <class At>
        static bool learn(uint32_t psm, uint32_t width, uint32_t perByte, At at)
        {
            const uint32_t column = 64u * perByte;
            for (uint32_t bp = 0u; bp < 32u; ++bp)
            {
                Surface s;
                if (!s.setup(psm, bp, 2u))
                    return false;
                for (uint32_t y = 0u; y < (1u << s.pageHShift); ++y)
                    for (uint32_t x = 0u; x < (1u << s.pageWShift); ++x)
                    {
                        const uint32_t inPage = s.table[(y << s.pageWShift) + x];
                        const uint32_t start = s.table[(y << s.pageWShift) + (x & ~(width - 1u))] & ~(column - 1u);
                        if (bp == 0u && y < 16u && x < width)
                            at(y, x) = static_cast<uint8_t>(inPage - start);
                        if (inPage - start != at(y % 16u, x % width))
                            return false;
                    }
            }
            return true;
        }

        static const IndexLayout &get()
        {
            static const IndexLayout layout;
            return layout;
        }
    };

    // The 16 colours of a PSMT4 palette, a channel at a time.
#if defined(__aarch64__)
    using PaletteBytes = uint8x16x4_t;
    inline PaletteBytes splitPalette(const uint32_t *palette) { return vld4q_u8(reinterpret_cast<const uint8_t *>(palette)); }
#else
    using PaletteBytes = const uint32_t *;
    inline PaletteBytes splitPalette(const uint32_t *palette) { return palette; }
#endif

    // The palette indices of 16 texels of a row, from column u (a multiple
    // of 16) on; `place` (and `high`) is the row's layout.
    inline Bytes16 indices8(const uint8_t *vram, const SurfaceRow &row, uint32_t u, const uint8_t *place)
    {
        constexpr uint32_t kMem = static_cast<uint32_t>(GSMem::MEMORY_SIZE);
        const uint8_t *const column = vram + (row.pixel(u) & (kMem - 64u));
#if defined(__aarch64__)
        return vqtbl4q_u8(vld1q_u8_x4(column), vld1q_u8(place));
#else
        alignas(16) uint8_t index[16];
        for (uint32_t i = 0u; i < 16u; ++i)
            index[i] = column[place[i]];
        return loadBytes(index);
#endif
    }

    inline Bytes16 indices4(const uint8_t *vram, const SurfaceRow &row, uint32_t u, const uint8_t *place, const uint8_t *high)
    {
        constexpr uint32_t kMem = static_cast<uint32_t>(GSMem::MEMORY_SIZE);
        const uint8_t *const column = vram + ((row.pixel(u & ~31u) >> 1) & (kMem - 64u));
        place += u & 16u;
        high += u & 16u;
#if defined(__aarch64__)
        const uint8x16_t both = vqtbl4q_u8(vld1q_u8_x4(column), vld1q_u8(place));
        return vbslq_u8(vld1q_u8(high), vshrq_n_u8(both, 4), vandq_u8(both, vdupq_n_u8(0x0Fu)));
#else
        alignas(16) uint8_t index[16];
        for (uint32_t i = 0u; i < 16u; ++i)
            index[i] = (column[place[i]] >> (high[i] & 4u)) & 0x0Fu;
        return loadBytes(index);
#endif
    }

    // Writes a whole 32-pixel row of a PSMT4 column: `src` is its 16 bytes.
    inline void writeIndices4(uint8_t *vram, const SurfaceRow &row, uint32_t x, uint32_t y, const uint8_t *src, const IndexLayout &layout)
    {
        constexpr uint32_t kMem = static_cast<uint32_t>(GSMem::MEMORY_SIZE);
        uint8_t *const column = vram + ((row.pixel(x) >> 1) & (kMem - 64u));
#if defined(__aarch64__)
        const uint8x16_t bytes = vld1q_u8(src);
        const uint8x16_t low = vandq_u8(bytes, vdupq_n_u8(0x0Fu)), high = vshrq_n_u8(bytes, 4);
        const uint8x16x2_t pixels = {{vzip1q_u8(low, high), vzip2q_u8(low, high)}};
        const uint8x16x4_t lows = vld1q_u8_x4(layout.low4From[y & 15u]), highs = vld1q_u8_x4(layout.high4From[y & 15u]);
        for (int k = 0; k < 4; ++k)
        {
            // A pixel past the 32nd (0xFF) is none of the row's.
            const uint8x16_t old = vld1q_u8(column + k * 16);
            const uint8x16_t mine = vsriq_n_u8(vcgtq_u8(vdupq_n_u8(32u), highs.val[k]), vcgtq_u8(vdupq_n_u8(32u), lows.val[k]), 4);
            const uint8x16_t now = vsliq_n_u8(vqtbl2q_u8(pixels, lows.val[k]), vqtbl2q_u8(pixels, highs.val[k]), 4);
            vst1q_u8(column + k * 16, vbslq_u8(mine, now, old));
        }
#else
        const uint8_t *const place = layout.byte4[y & 15u], *const high = layout.high4[y & 15u];
        for (uint32_t i = 0u; i < 32u; ++i)
        {
            uint8_t &b = column[place[i]];
            const uint32_t value = (src[i >> 1] >> ((i & 1u) * 4u)) & 0x0Fu;
            b = static_cast<uint8_t>(high[i] != 0u ? (b & 0x0Fu) | (value << 4) : (b & 0xF0u) | value);
        }
#endif
    }

    // The colours of 16 indices.
    inline void coloursOf8(Bytes16 indices, const uint32_t *palette, uint32_t *out)
    {
        // The indices eight to a register, so the table reads don't wait for
        // sixteen loads.
        uint64_t index[2];
        storeBytes(index, indices);
        for (uint32_t h = 0u; h < 2u; ++h, out += 8u)
        {
            const uint64_t v = index[h];
            const uint32_t a = palette[v & 0xFFu], b = palette[(v >> 8) & 0xFFu], c = palette[(v >> 16) & 0xFFu],
                           d = palette[(v >> 24) & 0xFFu], e = palette[(v >> 32) & 0xFFu], f = palette[(v >> 40) & 0xFFu],
                           g = palette[(v >> 48) & 0xFFu], i = palette[v >> 56];
            out[0] = a;
            out[1] = b;
            out[2] = c;
            out[3] = d;
            out[4] = e;
            out[5] = f;
            out[6] = g;
            out[7] = i;
        }
    }

    inline void coloursOf4(Bytes16 indices, const PaletteBytes &palette, uint32_t *out)
    {
#if defined(__aarch64__)
        uint8x16x4_t colours;
        for (int k = 0; k < 4; ++k)
            colours.val[k] = vqtbl1q_u8(palette.val[k], indices);
        vst4q_u8(reinterpret_cast<uint8_t *>(out), colours);
#else
        coloursOf8(indices, palette, out);
#endif
    }

    // out[i] = bytes[at[i]] for n of them, at most 64 from as many bytes;
    // written 16 at a time.
    inline void pickBytes(uint8_t *out, const uint8_t *bytes, const uint8_t *at, int n)
    {
#if defined(__aarch64__)
        const uint8x16x4_t all = vld1q_u8_x4(bytes);
        for (int i = 0; i < n; i += 16)
            vst1q_u8(out + i, vqtbl4q_u8(all, vld1q_u8(at + i)));
#else
        for (int i = 0; i < n; ++i)
            out[i] = bytes[at[i]];
#endif
    }

    // The texels of a sprite's columns, in whole groups of eight pixels; the
    // ones past the last repeat it.
    struct SpriteTexels
    {
        std::vector<uint32_t> index0, index1; // each pixel's texels, from the first one the sprite uses
        std::vector<uint32_t> weight;
        std::vector<uint16_t> weights0, weights1; // of the two texels, per channel
        std::vector<uint8_t> inOrder;             // four pixels with successive texels
        int uMin, uMax;
        bool weighted, allInOrder;
        bool usable; // no texel before the texture's first, nor many more than pixels

        // Each pixel's texel columns and weight, as in drawSpriteFast.
        void set(const SpriteSpan &span, const TexSampler &sampler)
        {
            const size_t n = static_cast<size_t>(span.drawX1 - span.drawX0 + 1);
            const bool linear = sampler.linear;
            auto wrapU = [&](int u) { return wrapTextureCoordinate(u, sampler.texW, sampler.wrapU, sampler.minU, sampler.maxU); };
            const size_t padded = (n + 7u) & ~static_cast<size_t>(7u);
            index0.resize(padded);
            index1.resize(padded);
            weight.resize(padded);
            uMin = INT_MAX;
            uMax = INT_MIN;
            weighted = false;
            for (size_t i = 0u; i < n; ++i)
            {
                const int x = span.drawX0 + static_cast<int>(i);
                const float tx = (static_cast<float>(x - span.unclippedX0) + 0.5f) / span.spriteW;
                const float texUf = span.u0f + (span.u1f - span.u0f) * tx;
                const int fixedU = clampInt(static_cast<int>((texUf * 16.0f) + 0.5f), 0, 0xFFFF);
                // (fixedU - 8) / 16 rounded down, and the sixteenths left over.
                const int u = linear ? (fixedU - 8) >> 4 : fixedU >> 4;
                const uint32_t wx = linear ? static_cast<uint32_t>(fixedU - 8) & 15u : 0u;
                const int a = wrapU(u), b = wx != 0u ? wrapU(u + 1) : a;
                uMin = std::min({uMin, a, b});
                uMax = std::max({uMax, a, b});
                index0[i] = static_cast<uint32_t>(a);
                index1[i] = static_cast<uint32_t>(b);
                weight[i] = wx;
                weighted = weighted || wx != 0u;
            }
            usable = uMin >= 0 && static_cast<size_t>(uMax - uMin + 1) <= n * 2u + 16u;
            if (!usable)
                return;
            inOrder.resize(padded / 4u);
            allInOrder = true;
            for (size_t i = 0u; i < padded; i += 4u)
            {
                for (size_t k = i; k < i + 4u; ++k)
                {
                    const size_t from = std::min(k, n - 1u);
                    index0[k] = index0[from] - (k < n ? static_cast<uint32_t>(uMin) : 0u);
                    index1[k] = index1[from] - (k < n ? static_cast<uint32_t>(uMin) : 0u);
                    weight[k] = weight[from];
                }
                const uint32_t *const u = index0.data() + i;
                const uint32_t *const next = index1.data() + i;
                const uint32_t *const w = weight.data() + i;
                bool order = true;
                for (size_t k = 0u; i + k < std::min(i + 4u, n); ++k)
                    order = order && u[k] == u[0] + k && (w[k] == 0u || next[k] == u[k] + 1u);
                // A group past the last pixel may take any texels.
                inOrder[i / 4u] = order ? 1u : 0u;
                allInOrder = allInOrder && order && (i >= n || u[0] == index0[0] + i);
            }
            if (weighted)
            {
                weights0.resize(padded * 4u);
                weights1.resize(padded * 4u);
                for (size_t i = 0u; i < padded * 4u; ++i)
                {
                    weights1[i] = static_cast<uint16_t>(weight[i / 4u]);
                    weights0[i] = static_cast<uint16_t>(16u - weight[i / 4u]);
                }
            }
        }
    };

    struct SpriteRowBuffers
    {
        std::vector<SurfaceRow::Column> runs, texels;
        std::vector<uint32_t> cover, source, texelRow[2];
        std::vector<uint16_t> mixed;
        struct Row
        {
            int y, v0, v1;
            uint32_t wy;
        };
        std::vector<Row> rows;
    };

    // The colours of `count` pixels through TFX/TCC with the sprite's own.
    void combineRow(uint32_t *colours, size_t count, const GSTex0Reg &tex, const SpriteSpan &span)
    {
        size_t i = 0u;
        if (tex.tfx == 0u)
        {
            const Bytes16 factor = splatWord(pack32(span.r, span.g, span.b, span.a));
            const Bytes16 alphaBytes = splatWord(0xFF000000u);
            const Bytes16 fixed = tex.tcc == 0u ? alphaBytes : splatByte(0u); // not from the texel
            // The arrays are a whole number of runs long.
            for (; i < count; i += 8u)
            {
                const Bytes16 a = narrow7(mulWide(loadBytes(colours + i), factor));
                const Bytes16 b = narrow7(mulWide(loadBytes(colours + i + 4u), factor));
                storeBytes(colours + i, select(fixed, factor, a));
                storeBytes(colours + i + 4u, select(fixed, factor, b));
            }
            return;
        }
        for (; i < count; ++i)
        {
            const uint32_t t = colours[i];
            const TextureCombineResult c = combineTexture(tex, span.r, span.g, span.b, span.a, static_cast<uint8_t>(t),
                                                          static_cast<uint8_t>(t >> 8), static_cast<uint8_t>(t >> 16),
                                                          static_cast<uint8_t>(t >> 24));
            colours[i] = pack32(c.r, c.g, c.b, c.a);
        }
    }

    // Whether TFX/TCC gives a texel back as it is.
    inline bool combinesToTexel(const GSTex0Reg &tex, const SpriteSpan &span)
    {
        return tex.tcc != 0u && (tex.tfx == 1u || (tex.tfx == 0u && span.r == 128u && span.g == 128u && span.b == 128u && span.a == 128u));
    }

    // A palette through TFX/TCC with a sprite's colour, and how it blends.
    struct SpritePalette
    {
        uint64_t clut = 0u; // TexSampler::clutId
        uint32_t colour = 0u;
        uint8_t tfx = 0u, tcc = 0u;
        RowMode mode = RowMode::Blend;
        alignas(16) uint32_t colours[256];
        PaletteBytes planes;

        void set(const TexSampler &sampler, const GSTex0Reg &tex, const SpriteSpan &span, size_t entries)
        {
            std::memcpy(colours, sampler.clut, entries * sizeof(uint32_t));
            if (!combinesToTexel(tex, span))
                combineRow(colours, entries, tex, span);
            uint32_t lowest = 255u, highest = 0u;
            for (size_t i = 0u; i < entries; ++i)
            {
                lowest = std::min(lowest, colours[i] >> 24);
                highest = std::max(highest, colours[i] >> 24);
            }
            mode = lowest == 128u && highest == 128u ? RowMode::Copy : highest <= 128u ? RowMode::BlendTo128 : RowMode::Blend;
            planes = splitPalette(colours);
        }

        // The sprites of a text or a window's tiles share it.
        static const SpritePalette &of(const TexSampler &sampler, const GSTex0Reg &tex, const SpriteSpan &span, size_t entries)
        {
            thread_local SpritePalette recent[4];
            thread_local unsigned oldest = 0u;
            const uint32_t colour = pack32(span.r, span.g, span.b, span.a);
            if (sampler.clutId != 0u)
                for (const SpritePalette &p : recent)
                    if (p.clut == sampler.clutId && p.colour == colour && p.tfx == tex.tfx && p.tcc == tex.tcc)
                        return p;
            SpritePalette &p = recent[oldest++ % 4u];
            p.clut = sampler.clutId;
            p.colour = colour;
            p.tfx = static_cast<uint8_t>(tex.tfx);
            p.tcc = static_cast<uint8_t>(tex.tcc);
            p.set(sampler, tex, span, entries);
            return p;
        }
    };

    // Which texel each pixel of a sprite takes along one axis, unfiltered. A
    // letter's four outlines share it, and so do all the tiles of a window.
    struct SpriteAxis
    {
        static constexpr int kMax = 64;
        float t0 = 0.0f, t1 = 0.0f, size = 0.0f;
        int from = 0, count = 0;
        uint32_t id = 0u;
        int lo = 0, hi = -1;    // the first and the last texel
        bool small = false;     // the texels from `base` on fit in kMax
        int base = 0;           // lo, rounded down to a multiple of 16
        alignas(16) uint8_t at[kMax]; // each pixel's texel, from `base`

        void set(float first, float last, float pixels, int skipped, int n)
        {
            t0 = first;
            t1 = last;
            size = pixels;
            from = skipped;
            count = n;
            lo = INT_MAX;
            hi = INT_MIN;
            int texels[kMax];
            for (int i = 0; i < n; ++i)
            {
                // As in drawSpriteRows.
                const float t = (static_cast<float>(from + i) + 0.5f) / size;
                texels[i] = clampInt(static_cast<int>(((t0 + (t1 - t0) * t) * 16.0f) + 0.5f), 0, 0xFFFF) >> 4;
                lo = std::min(lo, texels[i]);
                hi = std::max(hi, texels[i]);
            }
            base = lo & ~15;
            small = hi - base < kMax;
            std::memset(at, 0, sizeof(at));
            for (int i = 0; small && i < n; ++i)
                at[i] = static_cast<uint8_t>(texels[i] - base);
        }

        // For n pixels, at most kMax, `skipped` pixels into a sprite of
        // `pixels` that goes from t0 to t1.
        static const SpriteAxis &of(float t0, float t1, float pixels, int skipped, int n)
        {
            thread_local SpriteAxis axes[128];
            thread_local uint32_t ids = 0u;
            uint32_t bits[3];
            std::memcpy(&bits[0], &t0, 4u);
            std::memcpy(&bits[1], &t1, 4u);
            std::memcpy(&bits[2], &pixels, 4u);
            const uint32_t mix = (bits[0] ^ (bits[1] * 31u) ^ (bits[2] * 7u) ^ static_cast<uint32_t>(skipped * 64 + n)) * 0x9E3779B1u;
            SpriteAxis &a = axes[mix >> 25];
            if (a.count != n || a.from != skipped || a.t0 != t0 || a.t1 != t1 || a.size != pixels)
            {
                a.set(t0, t1, pixels, skipped, n);
                a.id = ++ids;
            }
            return a;
        }
    };

#if defined(__aarch64__)
    // Letters, blended, in two steps: most of a letter is clear, and all a
    // clear pixel does is set the frame's alpha to 0. The blend only reads
    // the frame's colours, so first every pixel's alpha becomes 0, a block
    // of 8x2 pixels at a time (surfaceColumns16), then the pixels that show
    // are drawn.
    struct LetterFrame
    {
        const Surface &frame;
        const SurfaceRow::Column *runs;
        size_t runCount;
        // The alpha bytes to clear in a run's block, for both of its rows.
        uint8x16_t masks[SpriteAxis::kMax / 8 + 1][4];

        LetterFrame(const Surface &surface, const SurfaceRow::Column *columns, const uint32_t *cover, size_t last)
            : frame(surface), runs(columns), runCount(last / 8u + 1u)
        {
            for (size_t r = 0u; r < runCount; ++r)
                for (size_t k = 0u; k < 4u; ++k)
                {
                    const uint32x2_t pair = vshl_n_u32(vld1_u32(cover + r * 8u + k * 2u), 24);
                    masks[r][k] = vreinterpretq_u8_u32(vcombine_u32(pair, pair));
                }
        }

        // The rows y, or y and y + 1 for an even y.
        void clear(uint8_t *vram, int y, bool two) const
        {
            const SurfaceRow row(frame, static_cast<uint32_t>(y));
            const uint8x16_t rows = vreinterpretq_u8_u64(vcombine_u64(vdup_n_u64(two || (y & 1) == 0 ? ~0ull : 0ull),
                                                                      vdup_n_u64(two || (y & 1) != 0 ? ~0ull : 0ull)));
            for (size_t r = 0u; r < runCount; ++r)
            {
                uint8_t *const block = vram + (runOffset(row.pixel(runs[r])) & ~63u);
                const uint8x16_t a = vld1q_u8(block), b = vld1q_u8(block + 16u), c = vld1q_u8(block + 32u), d = vld1q_u8(block + 48u);
                vst1q_u8(block, vbicq_u8(a, vandq_u8(masks[r][0], rows)));
                vst1q_u8(block + 16u, vbicq_u8(b, vandq_u8(masks[r][1], rows)));
                vst1q_u8(block + 32u, vbicq_u8(c, vandq_u8(masks[r][2], rows)));
                vst1q_u8(block + 48u, vbicq_u8(d, vandq_u8(masks[r][3], rows)));
            }
        }
    };

    // The pixels of a letter's row that show, over cleared alpha. The row is
    // given by its indices to 16 colours, 0xFF around it; index[0] is pixel
    // `first` of the runs.
    template <bool AlphaTo128>
    void putLetterRow(uint8_t *vram, const SurfaceRow &frameRow, const SurfaceRow::Column *runs, const uint8_t *index,
                      const PaletteBytes &palette, size_t first, size_t last)
    {
        const SurfaceRow row = frameRow;
        const uint8x16x4_t planes = palette;
        const uint8x16_t alphaBytes = splatWord(0xFF000000u);
        index -= first;
        auto drawRun = [&](size_t at, uint8x8_t i, uint8x8_t alpha)
        {
            uint8_t *const d = vram + runOffset(row.pixel(runs[at / 8u]));
            const uint8x8_t r = vqtbl1_u8(planes.val[0], i), g = vqtbl1_u8(planes.val[1], i), b = vqtbl1_u8(planes.val[2], i);
            const uint16x8_t rg = vreinterpretq_u16_u8(vzip1q_u8(vcombine_u8(r, r), vcombine_u8(g, g)));
            const uint16x8_t ba = vreinterpretq_u16_u8(vzip1q_u8(vcombine_u8(b, b), vcombine_u8(alpha, alpha)));
            const uint8x16_t cs0 = vreinterpretq_u8_u16(vzip1q_u16(rg, ba)), cs1 = vreinterpretq_u8_u16(vzip2q_u16(rg, ba));
            const uint8x16_t cd0 = loadHalves(d, d + 16u), cd1 = loadHalves(d + 32u, d + 48u);
            // Around the letter the source is 0 with alpha 0, which leaves
            // the frame's colour, and its alpha was not cleared.
            const Bytes16 out0 = blendPixels<AlphaTo128>(cs0, cd0), out1 = blendPixels<AlphaTo128>(cs1, cd1);
            storeHalves(d, d + 16u, vbslq_u8(alphaBytes, vorrq_u8(cs0, cd0), out0));
            storeHalves(d + 32u, d + 48u, vbslq_u8(alphaBytes, vorrq_u8(cs1, cd1), out1));
        };
        for (size_t at = 0u; at <= last; at += 16u)
        {
            const uint8x16_t i = vld1q_u8(index + at);
            const uint8x16_t alpha = vqtbl1q_u8(planes.val[3], i);
            if (vgetq_lane_u64(vreinterpretq_u64_u8(alpha), 0) != 0u)
                drawRun(at, vget_low_u8(i), vget_low_u8(alpha));
            if (vgetq_lane_u64(vreinterpretq_u64_u8(alpha), 1) != 0u)
                drawRun(at + 8u, vget_high_u8(i), vget_high_u8(alpha));
        }
    }
#endif

    // The palette indices of the last small sprite drawn: letters are drawn
    // several times in a row, for their outline. Good for one sampler, as
    // long as nothing else is drawn with it in between.
    struct SpriteIndices
    {
        uint64_t sampler = 0u;
        uint32_t u = 0u, v = 0u; // SpriteAxis::id
        uint64_t read = 0u;      // the rows there are
        // Each after 8 bytes 0xFF and before 24.
        alignas(16) uint8_t rows[SpriteAxis::kMax][SpriteAxis::kMax + 32];

        static SpriteIndices &last()
        {
            thread_local SpriteIndices indices;
            return indices;
        }
    };

    // drawSpriteRows for small unfiltered sprites with a palette: letters
    // and tiles, where the work is in setting up, not in the pixels.
    bool drawSpriteSmall(const SpriteSpan &span, const GSTex0Reg &tex, const PixelPipe &pipe, const TexSampler &sampler,
                         int band, int bands, int yMin, int yMax)
    {
        const bool four = sampler.surface.kind == PixelKind::P4, eight = sampler.surface.kind == PixelKind::P8;
        const int n = span.drawX1 - span.drawX0 + 1, height = span.drawY1 - span.drawY0 + 1;
        if (n > SpriteAxis::kMax || height > SpriteAxis::kMax || pipe.zWrite != PixelPipe::ZNone || !(four || eight) ||
            sampler.linear || sampler.wrapU > 1u || sampler.wrapV > 1u || !surfaceRuns8(pipe.frameSurface) ||
            (pipe.abe && span.a == 0u)) // see drawSpriteRows
            return false;
        const IndexLayout &layout = IndexLayout::get();
        if (!(four ? layout.t4 : layout.t8))
            return false;
        const SpriteAxis &u = SpriteAxis::of(span.u0f, span.u1f, span.spriteW, span.drawX0 - span.unclippedX0, n);
        if (!u.small || u.hi >= sampler.texW)
            return false;
        // The rows' axis may take the place of the columns' in the table.
        const SpriteAxis columns = u;
        const SpriteAxis &rows = SpriteAxis::of(span.v0f, span.v1f, span.spriteH, span.drawY0 - span.unclippedY0, height);
        if (!rows.small || rows.hi >= sampler.texH)
            return false;
        uint32_t frameLo, frameHi, texLo, texHi;
        surfacePageSpan(pipe.frameSurface, span.drawX0, span.drawY0, span.drawX1, span.drawY1, frameLo, frameHi);
        surfacePageSpan(sampler.surface, columns.lo, rows.lo, columns.hi, rows.hi, texLo, texHi);
        if (pageRangesOverlap(frameLo, frameHi, texLo, texHi))
            return false;

        const SpritePalette &palette = SpritePalette::of(sampler, tex, span, four ? 16u : 256u);
        const RowMode mode = !pipe.abe || (tex.tcc == 0u && span.a == 128u) ? RowMode::Copy : palette.mode;
        SpriteIndices &indices = SpriteIndices::last();
        if (indices.sampler != sampler.id || indices.u != columns.id || indices.v != rows.id)
        {
            indices.sampler = sampler.id;
            indices.u = columns.id;
            indices.v = rows.id;
            indices.read = 0u;
        }

        const int runX0 = span.drawX0 & ~7;
        const size_t first = static_cast<size_t>(span.drawX0 - runX0), last = static_cast<size_t>(span.drawX1 - runX0);
        SurfaceRow::Column runs[SpriteAxis::kMax / 8 + 1];
        for (size_t i = 0u; i <= last / 8u; ++i)
            runs[i] = SurfaceRow::column(pipe.frameSurface, static_cast<uint32_t>(runX0) + static_cast<uint32_t>(i) * 8u);
        alignas(16) uint32_t cover[SpriteAxis::kMax + 16];
        std::memset(cover, 0, (last / 8u + 1u) * 8u * sizeof(uint32_t));
        std::memset(cover + first, 0xFF, static_cast<size_t>(n) * sizeof(uint32_t));
        alignas(16) uint32_t source[SpriteAxis::kMax + 32];
        const bool frame24 = pipe.frameSurface.kind == PixelKind::P24;
        const int yFirst = std::max(span.drawY0, yMin), yLast = std::min(span.drawY1, yMax);
#if defined(__aarch64__)
        const bool letter = four && mode != RowMode::Copy && !frame24 && surfaceColumns16(pipe.frameSurface);
        if (letter)
        {
            const LetterFrame frame(pipe.frameSurface, runs, cover, last);
            for (int y = yFirst; y <= yLast; ++y)
            {
                // A band is 8 rows: both rows of a block are the thread's.
                const bool two = (y & 1) == 0 && y < yLast;
                if (ownsRow(y, band, bands))
                    frame.clear(pipe.vram, y, two);
                y += two ? 1 : 0;
            }
        }
#endif
        for (int y = yFirst; y <= yLast; ++y)
        {
            if (!ownsRow(y, band, bands))
                continue;
            const int line = y - span.drawY0;
            uint8_t *const index = indices.rows[line] + 8;
            if (((indices.read >> line) & 1u) == 0u)
            {
                indices.read |= 1ull << line;
                const uint32_t v = static_cast<uint32_t>(rows.base + rows.at[line]);
                const SurfaceRow row(sampler.surface, v);
                alignas(16) uint8_t texels[SpriteAxis::kMax];
                for (int t = columns.base; t <= columns.hi; t += 16)
                    storeBytes(texels + (t - columns.base),
                               four ? indices4(pipe.vram, row, static_cast<uint32_t>(t), layout.byte4[v & 15u], layout.high4[v & 15u])
                                    : indices8(pipe.vram, row, static_cast<uint32_t>(t), layout.byte8[v & 15u]));
                pickBytes(index, texels, columns.at, n);
                std::memset(index - 8, 0xFF, 8u);
                std::memset(index + n, 0xFF, 24u);
            }
            const SurfaceRow frameRow(pipe.frameSurface, static_cast<uint32_t>(y));
#if defined(__aarch64__)
            if (letter)
            {
                if (mode == RowMode::BlendTo128)
                    putLetterRow<true>(pipe.vram, frameRow, runs, index, palette.planes, first, last);
                else
                    putLetterRow<false>(pipe.vram, frameRow, runs, index, palette.planes, first, last);
                continue;
            }
#endif
            for (int i = 0; i < n; i += 16)
                if (four)
                    coloursOf4(loadBytes(index + i), palette.planes, source + first + i);
                else
                    coloursOf8(loadBytes(index + i), palette.colours, source + first + i);
            putRowAs(mode, frame24, pipe.vram, frameRow, runs, source, cover, first, last);
        }
        return true;
    }

    // Draws a pipe.simple sprite that writes no depth. False, with nothing
    // drawn, where the frame or the texture isn't laid out for it or the
    // sprite may sample its own pixels.
    bool drawSpriteRows(const SpriteSpan &span, bool textured, const GSTex0Reg &tex, const PixelPipe &pipe,
                        const TexSampler &sampler, int band, int bands, int yMin, int yMax)
    {
        if (pipe.zWrite != PixelPipe::ZNone || !surfaceRuns8(pipe.frameSurface))
            return false;
        const int yFirst = std::max(span.drawY0, yMin), yLast = std::min(span.drawY1, yMax);
        const bool frame24 = pipe.frameSurface.kind == PixelKind::P24;
        thread_local SpriteRowBuffers buffers;

        // The row's pixels are [first, last] of the runs' pixels.
        const int runX0 = span.drawX0 & ~7;
        const size_t first = static_cast<size_t>(span.drawX0 - runX0), last = static_cast<size_t>(span.drawX1 - runX0);
        const size_t runCount = last / 8u + 1u;
        buffers.runs.resize(runCount);
        for (size_t i = 0u; i < runCount; ++i)
            buffers.runs[i] = SurfaceRow::column(pipe.frameSurface, static_cast<uint32_t>(runX0) + static_cast<uint32_t>(i) * 8u);

        buffers.cover.assign(runCount * 8u, 0u);
        std::fill(buffers.cover.begin() + static_cast<ptrdiff_t>(first), buffers.cover.begin() + static_cast<ptrdiff_t>(last) + 1, ~0u);
        const uint32_t *const cover = buffers.cover.data();

        // Whatever the texture holds, a sprite whose alpha is 0 leaves the
        // colours alone: fades DQ8 keeps drawing once they are done.
        const bool alphaIsSprites = !textured || tex.tcc == 0u;
        if (pipe.abe && span.a == 0u && (alphaIsSprites || tex.tfx == 0u))
        {
            if (frame24)
                return true;
            const bool columns = surfaceColumns16(pipe.frameSurface);
            for (int y = yFirst; y <= yLast; ++y)
            {
                if (!ownsRow(y, band, bands))
                    continue;
                const bool two = columns && (y & 1) == 0 && y < yLast;
                clearAlpha(pipe.vram, pipe.frameSurface, buffers.runs.data(), y, two, cover, first, last);
                y += two ? 1 : 0;
            }
            return true;
        }

        const bool opaque = !pipe.abe || (alphaIsSprites && span.a == 128u);
        auto putRows = [&](const SurfaceRow &row, RowMode mode)
        {
            putRowAs(mode, frame24, pipe.vram, row, buffers.runs.data(), buffers.source.data(), cover, first, last);
        };
        if (!textured)
        {
            buffers.source.assign(runCount * 8u, pack32(span.r, span.g, span.b, span.a));
            const RowMode mode = opaque ? RowMode::Copy : span.a <= 128u ? RowMode::BlendTo128 : RowMode::Blend;
            for (int y = yFirst; y <= yLast; ++y)
                if (ownsRow(y, band, bands))
                    putRows(SurfaceRow(pipe.frameSurface, static_cast<uint32_t>(y)), mode);
            return true;
        }

        const size_t n = last - first + 1u;
        const bool linear = sampler.linear;
        ColumnsKey key;
        key.x0 = span.drawX0;
        key.x1 = span.drawX1;
        key.unclippedX0 = span.unclippedX0;
        key.spriteW = span.spriteW;
        key.u0f = span.u0f;
        key.u1f = span.u1f;
        key.texW = sampler.texW;
        key.wrapU = sampler.wrapU;
        key.minU = sampler.minU;
        key.maxU = sampler.maxU;
        key.linear = linear;
        bool made;
        SpriteTexels &columns = recentColumns<SpriteTexels>(key, made);
        if (made)
            columns.set(span, sampler);
        if (!columns.usable)
            return false;
        const int uMin = columns.uMin, uMax = columns.uMax;
        const bool weighted = columns.weighted, allInOrder = columns.allInOrder;
        const size_t texelCount = static_cast<size_t>(uMax - uMin + 1);
        auto wrapV = [&](int v) { return wrapTextureCoordinate(v, sampler.texH, sampler.wrapV, sampler.minV, sampler.maxV); };

        buffers.rows.clear();
        int vMin = INT_MAX, vMax = INT_MIN;
        for (int y = yFirst; y <= yLast; ++y)
        {
            if (!ownsRow(y, band, bands))
                continue;
            const float ty = (static_cast<float>(y - span.unclippedY0) + 0.5f) / span.spriteH;
            const float texVf = span.v0f + (span.v1f - span.v0f) * ty;
            const int fixedV = clampInt(static_cast<int>((texVf * 16.0f) + 0.5f), 0, 0xFFFF);
            const int v = linear ? (fixedV - 8) >> 4 : fixedV >> 4;
            const uint32_t wy = linear ? static_cast<uint32_t>(fixedV - 8) & 15u : 0u;
            const int a = wrapV(v), b = wy != 0u ? wrapV(v + 1) : a;
            vMin = std::min({vMin, a, b});
            vMax = std::max({vMax, a, b});
            buffers.rows.push_back({y, a, b, wy});
        }
        if (buffers.rows.empty())
            return true;
        if (vMin < 0)
            return false;

        // Texel rows are kept from one row to the next, so none may be drawn.
        uint32_t frameLo, frameHi, texLo, texHi;
        surfacePageSpan(pipe.frameSurface, span.drawX0, yFirst, span.drawX1, yLast, frameLo, frameHi);
        surfacePageSpan(sampler.surface, uMin, vMin, uMax, vMax, texLo, texHi);
        if (pageRangesOverlap(frameLo, frameHi, texLo, texHi))
            return false;

        // The palette, combined with the sprite's colour once where the
        // texels are used as they are.
        const bool indexed = sampler.kind == TexSampler::Indexed;
        const bool identity = combinesToTexel(tex, span);
        bool combine = !identity;
        const bool rowsWeighted = std::any_of(buffers.rows.begin(), buffers.rows.end(),
                                              [](const SpriteRowBuffers::Row &row) { return row.wy != 0u; });
        const uint32_t *palette = sampler.clut;
        uint32_t combined[256];
        RowMode mode = opaque ? RowMode::Copy : RowMode::Blend;
        if (indexed)
        {
            const bool fourBit = sampler.surface.kind == PixelKind::P4 || sampler.surface.kind == PixelKind::P4HL ||
                                 sampler.surface.kind == PixelKind::P4HH;
            const size_t entries = fourBit ? 16u : 256u;
            if (combine && !weighted && !rowsWeighted)
            {
                std::memcpy(combined, sampler.clut, entries * sizeof(uint32_t));
                combineRow(combined, entries, tex, span);
                palette = combined;
                combine = false;
            }
            if (!opaque && !combine)
            {
                // Bilinear alphas stay between the palette's.
                uint32_t lowest = 255u, highest = 0u;
                for (size_t i = 0u; i < entries; ++i)
                {
                    lowest = std::min(lowest, palette[i] >> 24);
                    highest = std::max(highest, palette[i] >> 24);
                }
                if (lowest == 128u && highest == 128u)
                    mode = RowMode::Copy;
                else if (highest <= 128u)
                    mode = RowMode::BlendTo128;
            }
        }

        // Rows are read with some texels to spare on both sides.
        constexpr size_t kSpare = 32u;
        buffers.source.resize(runCount * 8u + 8u);
        uint32_t *const pixels = buffers.source.data() + first;
        const uint8_t *const vram = pipe.vram;
        const IndexLayout &layout = IndexLayout::get();
        const bool rows8 = sampler.surface.kind == PixelKind::P8 && layout.t8;
        const bool rows4 = sampler.surface.kind == PixelKind::P4 && layout.t4;
        const bool rows32 = sampler.surface.kind == PixelKind::P32 && sampler.psm == GS_PSM_CT32 && surfaceRuns8(sampler.surface);
        if (!rows8 && !rows4 && !rows32)
        {
            buffers.texels.resize(texelCount);
            for (size_t i = 0u; i < texelCount; ++i)
                buffers.texels[i] = SurfaceRow::column(sampler.surface, static_cast<uint32_t>(uMin) + static_cast<uint32_t>(i));
        }
        for (auto &row : buffers.texelRow)
            row.resize(texelCount + kSpare * 2u);
        PaletteBytes planes;
        if (rows4)
            planes = splitPalette(palette);
        // The texels uMin..uMax of a row; the result may lie anywhere in `room`.
        auto readRow = [&](int v, uint32_t *room) -> const uint32_t *
        {
            const SurfaceRow row(sampler.surface, static_cast<uint32_t>(v));
            const uint32_t from = static_cast<uint32_t>(uMin), to = static_cast<uint32_t>(uMax);
            if (rows8)
            {
                uint32_t *out = room;
                for (uint32_t u = from & ~15u; u <= to; u += 16u, out += 16u)
                    coloursOf8(indices8(vram, row, u, layout.byte8[v & 15]), palette, out);
                return room + (from & 15u);
            }
            if (rows4)
            {
                uint32_t *out = room;
                for (uint32_t u = from & ~15u; u <= to; u += 16u, out += 16u)
                    coloursOf4(indices4(vram, row, u, layout.byte4[v & 15], layout.high4[v & 15]), planes, out);
                return room + (from & 15u);
            }
            if (rows32)
            {
                uint32_t *out = room;
                for (uint32_t u = from & ~7u; u <= to; u += 8u, out += 8u)
                {
                    const uint8_t *const run = vram + runOffset(row.pixel(u));
                    storeBytes(out, loadHalves(run, run + 16u));
                    storeBytes(out + 4u, loadHalves(run + 32u, run + 48u));
                }
                return room + (from & 7u);
            }
            for (size_t i = 0u; i < texelCount; ++i)
            {
                const uint32_t raw = sampler.surface.read(vram, row.pixel(buffers.texels[i]));
                room[i] = indexed ? palette[static_cast<uint8_t>(raw)] : applyTexa(sampler.texa, sampler.psm, raw);
            }
            return room;
        };

        // The last two rows read, for the rows that share them.
        int held[2] = {-1, -1};
        const uint32_t *heldTexels[2] = {};
        unsigned oldest = 0u;
        auto texelsOf = [&](int v, int other) -> const uint32_t *
        {
            for (unsigned k = 0u; k < 2u; ++k)
                if (held[k] == v)
                    return heldTexels[k];
            if (held[oldest] == other)
                oldest ^= 1u;
            const unsigned k = oldest;
            oldest ^= 1u;
            held[k] = v;
            heldTexels[k] = readRow(v, buffers.texelRow[k].data());
            return heldTexels[k];
        };
        if (weighted)
            buffers.mixed.resize((texelCount + 8u) * 4u);
        const uint32_t *const index = columns.index0.data(), *const next = columns.index1.data();
        const uint8_t *const inOrder = columns.inOrder.data();

        int sameV0 = -1, sameV1 = -1;
        uint32_t sameWy = 0u;
        for (const SpriteRowBuffers::Row &row : buffers.rows)
        {
            // Magnified rows repeat.
            if (row.v0 != sameV0 || row.v1 != sameV1 || row.wy != sameWy)
            {
                sameV0 = row.v0;
                sameV1 = row.v1;
                sameWy = row.wy;
                const uint32_t *const t0 = texelsOf(row.v0, row.v1);
                const uint32_t *const t1 = row.wy != 0u ? texelsOf(row.v1, row.v0) : t0;
                const Bytes16 w0 = splatByte(static_cast<uint8_t>(16u - row.wy)), w1 = splatByte(static_cast<uint8_t>(row.wy));
                if (weighted)
                {
                    uint16_t *const mixed = buffers.mixed.data();
                    // Eight per step, here and below: four at a time each
                    // step would wait for its own multiplications.
                    for (size_t i = 0u; i < texelCount; i += 8u)
                    {
                        const Wide16 a = mulAddWide(mulWide(loadBytes(t0 + i), w0), loadBytes(t1 + i), w1);
                        const Wide16 b = mulAddWide(mulWide(loadBytes(t0 + i + 4u), w0), loadBytes(t1 + i + 4u), w1);
                        storeWide(mixed + i * 4u, a);
                        storeWide(mixed + i * 4u + 16u, b);
                    }
                    const uint16_t *const wa = columns.weights0.data(), *const wb = columns.weights1.data();
                    auto lerped = [&](size_t i) -> Bytes16
                    {
                        const Wide16 a = loadWidePixels(mixed + index[i] * 4u, mixed + index[i + 1u] * 4u, mixed + index[i + 2u] * 4u,
                                                        mixed + index[i + 3u] * 4u);
                        const Wide16 b = loadWidePixels(mixed + next[i] * 4u, mixed + next[i + 1u] * 4u, mixed + next[i + 2u] * 4u,
                                                        mixed + next[i + 3u] * 4u);
                        return lerpWide(a, loadWide(wa + i * 4u), b, loadWide(wb + i * 4u));
                    };
                    for (size_t i = 0u; i < n; i += 8u)
                    {
                        Bytes16 lo, hi;
                        if (inOrder[i / 4u] && inOrder[i / 4u + 1u])
                        {
                            const uint16_t *const a = mixed + index[i] * 4u, *const b = mixed + index[i + 4u] * 4u;
                            lo = lerpWide(loadWide(a), loadWide(wa + i * 4u), loadWide(a + 4u), loadWide(wb + i * 4u));
                            hi = lerpWide(loadWide(b), loadWide(wa + i * 4u + 16u), loadWide(b + 4u), loadWide(wb + i * 4u + 16u));
                        }
                        else
                        {
                            lo = lerped(i);
                            hi = lerped(i + 4u);
                        }
                        storeBytes(pixels + i, lo);
                        storeBytes(pixels + i + 4u, hi);
                    }
                }
                else if (row.wy != 0u && allInOrder)
                {
                    for (size_t i = 0u; i < n; i += 4u)
                        storeBytes(pixels + i, narrowRounded4(mulAddWide(mulWide(loadBytes(t0 + index[0] + i), w0),
                                                                         loadBytes(t1 + index[0] + i), w1)));
                }
                else
                {
                    auto gather = [&](const uint32_t *t, size_t i) -> Bytes16
                    {
                        if (inOrder[i / 4u])
                            return loadBytes(t + index[i]);
                        const uint32_t four[4] = {t[index[i]], t[index[i + 1u]], t[index[i + 2u]], t[index[i + 3u]]};
                        return loadBytes(four);
                    };
                    for (size_t i = 0u; i < n; i += 4u)
                        storeBytes(pixels + i, row.wy != 0u
                                                   ? narrowRounded4(mulAddWide(mulWide(gather(t0, i), w0), gather(t1, i), w1))
                                                   : gather(t0, i));
                }
                if (combine)
                    combineRow(pixels, n, tex, span);
            }
            putRows(SurfaceRow(pipe.frameSurface, static_cast<uint32_t>(row.y)), mode);
        }
        return true;
    }
#endif
