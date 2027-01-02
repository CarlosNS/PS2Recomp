#ifndef PS2_VU1_STATIC_H
#define PS2_VU1_STATIC_H

// VU1 programs compiled with their timing resolved ahead of time.
//
// tools/compile_vu_static.py walks a program from each of its entries with the
// pipelines' state as part of the walk, so stalls and the pairs at which Q, P,
// MAC and CLIP change are known when the code is generated. What is left at run
// time is the arithmetic: no cycle counter, scoreboard or flag queue.
//
// Arithmetic follows the interpreter bit for bit: round toward zero, denormals
// read and written as signed zeros, exponent 255 read as the largest number,
// and fused multiply-add only where the interpreter fuses (AArch64). Four
// things differ, none of which a program can rely on in practice:
//  - PATH1 reads a packet when it is kicked, not two cycles a quadword after.
//  - MAC overflow and underflow bits read as zero.
//  - MAC and STATUS are not handed on when a program ends. The generator leaves
//    out programs that would read either before setting it.
//  - Where a program goes on in code it does not hold, a Q or P still on its
//    way has landed.

#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

#include "ps2_vu1_efu.h"
#include "runtime/ps2_vu1.h"

#if defined(__aarch64__)
#define PS2_VU_STATIC_SUPPORTED 1
#include <arm_neon.h>
#elif defined(__SSE4_1__)
#define PS2_VU_STATIC_SUPPORTED 1
#include <smmintrin.h>
#else
#define PS2_VU_STATIC_SUPPORTED 0
#endif

#if defined(_MSC_VER) && !defined(__clang__)
#define PS2_VU_STATIC_INLINE __forceinline
#else
#define PS2_VU_STATIC_INLINE inline __attribute__((always_inline))
#endif

namespace ps2_vu_static
{
// Some of a program's regions.
struct RegionSet
{
    static constexpr uint32_t kSize = 128u;
    uint64_t bits[kSize / 64u] = {};

    bool has(uint32_t region) const { return (bits[region / 64u] >> (region % 64u) & 1u) != 0u; }
    void add(uint32_t region) { bits[region / 64u] |= 1ull << (region % 64u); }
};

struct Context
{
    VU1State *state;
    uint8_t *data;        // 16 KiB of VU1 memory
    uint32_t workingClip; // CLIP including results still in the pipeline
    RegionSet regions;    // those of this program that the current microcode holds
    void (*kick)(Context &, uint32_t quadword);
    PS2Memory *memory;
    std::vector<uint8_t> *capture;
};

// Runs from region `entry`. Returns true at the E bit; false when it reached
// code it does not hold, with the state in place to go on at state->pc.
using Program = bool (*)(Context &, uint32_t entry);

// The code reachable from one entry without following register jumps.
struct Region
{
    uint32_t pc;
    uint32_t pairCount;
    const uint16_t *pairs; // pair indices
    const uint64_t *words; // their instruction words, in the same order
    bool usesMemory;       // reads or writes VU memory, or kicks a packet from it
};

struct Image
{
    Program run;
    Program tracked;      // the same, noting what it touches; see Touched. May be null.
    uint32_t entryCount;  // regions it can be started at; the rest are subroutines
    uint32_t regionCount;
    const uint16_t *regions; // indices into the table of regions
};

struct Lookup
{
    Program run = nullptr;
    Program tracked = nullptr;
    uint32_t entry = 0u;
    RegionSet regions;
};

// The program that starts at pc in this microcode, if one was compiled. In the
// 4 KiB of VU0 only one that leaves VU memory alone: addresses wrap for VU1's.
Lookup find(const uint8_t *code, uint32_t codeSize, uint32_t pc, uint64_t generation);

// What a tracked program does to each quadword of VU1 memory, and to the
// registers: those are four bits for each quadword of VU1State, up to I.
struct Touched
{
    static constexpr uint8_t kRead = 1u;    // before writing all of it
    static constexpr uint8_t kWritten = 2u;
    static constexpr uint8_t kKicked = 4u;  // part of a packet

    const uint8_t *data = nullptr;
    bool rewritten = false; // a packet, after it was kicked
    uint8_t quadwords[1024] = {};
    uint64_t registersRead[3] = {}; // before writing them
    uint64_t registersWritten[3] = {};
    uint64_t registersLeft[3] = {}; // written in the end
};
extern constinit thread_local Touched t_touched;

// A new picture's geometry starts: see ps2_vu1_still.h.
void nextPicture();

// Whether any program was compiled into this build.
bool available();

// To be told of each upload into VU1's code by the thread that runs it, with the
// generation from before it: find() then reads again only what changed. It
// notices by itself when somebody else changed the code.
void noteUpload(const uint8_t *code, uint32_t offset, uint32_t bytes, uint64_t generationBefore);

// find() remembers the last code it saw by address and generation, which a new
// interpreter or memory can repeat; a VU1 reset starts it over.
void forgetPrograms();

// Environment variable PS2_VU_STATIC: 0 turns these programs off, and "verify" runs each one beside
// the timed code, whose results count, and reports any difference.
enum class Mode : uint8_t { Off, On, Verify };
Mode mode();
void setMode(Mode mode);

// Runs a program on the interpreter's state, which must be drained. Packets go
// to `capture` if there is one, each after its size, and otherwise to PATH1.
bool run(const Lookup &lookup, VU1State &state, uint32_t &workingClip, uint8_t *data,
         PS2Memory *memory, std::vector<uint8_t> *capture = nullptr);

// One verified run: a program's results, then the timed code's from the same start.
class Check
{
public:
    Check(const Lookup &lookup, const VU1State &state, uint32_t workingClip, const uint8_t *data);
    ~Check();
    Check(const Check &) = delete;
    Check &operator=(const Check &) = delete;

    // Called with the timed code's results once its program ended.
    void compare(const VU1State &state, const uint8_t *data);

    // The packets of the timed code, while a check is under way on this thread.
    static std::vector<uint8_t> *capture();
    // Counts and reports a verified run of VU0, which has registers only.
    static void compareRegisters(const VU1State &mine, const VU1State &timed);

private:
    uint32_t m_start;
    bool m_ended;
    VU1State m_state;
    std::vector<uint8_t> m_data;
    std::vector<uint8_t> m_packets;
    std::vector<uint8_t> m_timedPackets;
};

struct CheckCounts
{
    uint64_t runs = 0u;       // checked against the timed code
    uint64_t different = 0u;
    uint64_t left = 0u;       // reached code the program does not hold
    uint64_t missing = 0u;    // no program for the microcode and PC
};
CheckCounts checkCounts();
void countMissing();

#if PS2_VU_STATIC_SUPPORTED

#if !defined(__aarch64__)
// A product too large for a float has lost how far it was over. The exact sum
// decides whether the result is, as in the interpreter.
__m128 overflowed(__m128 acc, __m128 a, __m128 b, __m128 sum, bool subtract);
#endif

#if defined(PS2_VU_STATIC_TRACKED)
// Programs that note what they touch have functions of their own.
inline namespace tracked
{
inline void touchRead(const void *from)
{
    const size_t offset = static_cast<size_t>(static_cast<const uint8_t *>(from) - t_touched.data);
    if (offset >= sizeof(Touched::quadwords) * 16u)
        return; // a register
    uint8_t &quadword = t_touched.quadwords[offset / 16u];
    if ((quadword & Touched::kWritten) == 0u)
        quadword |= Touched::kRead;
}

inline void touchWrite(const void *to)
{
    const size_t offset = static_cast<size_t>(static_cast<const uint8_t *>(to) - t_touched.data);
    if (offset >= sizeof(Touched::quadwords) * 16u)
        return;
    uint8_t &quadword = t_touched.quadwords[offset / 16u];
    t_touched.rewritten |= (quadword & Touched::kKicked) != 0u;
    quadword |= Touched::kWritten;
}

// By a block of a program.
inline void touchRegisters(uint64_t read0, uint64_t read1, uint64_t read2, uint64_t written0, uint64_t written1,
                           uint64_t written2, uint64_t left0, uint64_t left1, uint64_t left2)
{
    const uint64_t read[3] = {read0, read1, read2}, written[3] = {written0, written1, written2};
    const uint64_t left[3] = {left0, left1, left2};
    for (int i = 0; i < 3; ++i)
    {
        t_touched.registersRead[i] |= read[i] & ~t_touched.registersWritten[i];
        t_touched.registersWritten[i] |= written[i];
        t_touched.registersLeft[i] |= left[i];
    }
}

// The rest of the quadword stays as it was.
inline void touchPart(const void *to)
{
    touchRead(to);
    touchWrite(to);
}
#else
PS2_VU_STATIC_INLINE void touchRead(const void *) {}
PS2_VU_STATIC_INLINE void touchWrite(const void *) {}
PS2_VU_STATIC_INLINE void touchPart(const void *) {}
#endif

PS2_VU_STATIC_INLINE float fromBits(uint32_t bits)
{
    float value;
    std::memcpy(&value, &bits, sizeof(value));
    return value;
}

PS2_VU_STATIC_INLINE uint32_t toBits(float value)
{
    uint32_t bits;
    std::memcpy(&bits, &value, sizeof(bits));
    return bits;
}

#if defined(__aarch64__)

using Vec = float32x4_t;

// FPCR.FZ reads and writes denormals as signed zeros, as the VU does. Rounding
// is already toward zero while microcode runs.
class FloatMode
{
public:
    FloatMode()
    {
        __asm__ volatile("mrs %0, fpcr" : "=r"(m_saved));
        __asm__ volatile("msr fpcr, %0" : : "r"(m_saved | (1ull << 24u)));
    }
    ~FloatMode() { __asm__ volatile("msr fpcr, %0" : : "r"(m_saved)); }
    FloatMode(const FloatMode &) = delete;
    FloatMode &operator=(const FloatMode &) = delete;

private:
    uint64_t m_saved;
};

// For code called out of a program, which expects ordinary denormals.
class HostFloatMode
{
public:
    HostFloatMode()
    {
        __asm__ volatile("mrs %0, fpcr" : "=r"(m_saved));
        __asm__ volatile("msr fpcr, %0" : : "r"(m_saved & ~(1ull << 24u)));
    }
    ~HostFloatMode() { __asm__ volatile("msr fpcr, %0" : : "r"(m_saved)); }
    HostFloatMode(const HostFloatMode &) = delete;
    HostFloatMode &operator=(const HostFloatMode &) = delete;

private:
    uint64_t m_saved;
};

PS2_VU_STATIC_INLINE int32x4_t asInt(Vec v) { return vreinterpretq_s32_f32(v); }
PS2_VU_STATIC_INLINE uint32x4_t asBits(Vec v) { return vreinterpretq_u32_f32(v); }
PS2_VU_STATIC_INLINE Vec fromInt(int32x4_t v) { return vreinterpretq_f32_s32(v); }
PS2_VU_STATIC_INLINE Vec fromBits(uint32x4_t v) { return vreinterpretq_f32_u32(v); }

PS2_VU_STATIC_INLINE Vec load(const void *from) { touchRead(from); return vreinterpretq_f32_u8(vld1q_u8(static_cast<const uint8_t *>(from))); }
PS2_VU_STATIC_INLINE void store(void *to, Vec v) { touchWrite(to); vst1q_u8(static_cast<uint8_t *>(to), vreinterpretq_u8_f32(v)); }
PS2_VU_STATIC_INLINE Vec make(float x, float y, float z, float w) { return Vec{x, y, z, w}; }
PS2_VU_STATIC_INLINE Vec splat(float v) { return vdupq_n_f32(v); }
PS2_VU_STATIC_INLINE Vec splatInt(int32_t v) { return fromInt(vdupq_n_s32(v)); }
template <int Lane> PS2_VU_STATIC_INLINE Vec splatLane(Vec v) { return vdupq_laneq_f32(v, Lane); }
template <int Lane> PS2_VU_STATIC_INLINE float lane(Vec v) { return vgetq_lane_f32(v, Lane); }
template <int Lane> PS2_VU_STATIC_INLINE uint32_t laneBits(Vec v) { return vgetq_lane_u32(asBits(v), Lane); }

// Lanes in `Mask` (x is bit 3) come from `from`, the rest from `to`.
template <int Mask> PS2_VU_STATIC_INLINE Vec merge(Vec to, Vec from)
{
    if constexpr (Mask == 15) return from;
    else if constexpr (Mask == 8) return vcopyq_laneq_f32(to, 0, from, 0);
    else if constexpr (Mask == 4) return vcopyq_laneq_f32(to, 1, from, 1);
    else if constexpr (Mask == 2) return vcopyq_laneq_f32(to, 2, from, 2);
    else if constexpr (Mask == 1) return vcopyq_laneq_f32(to, 3, from, 3);
    else if constexpr (Mask == 14) return vcopyq_laneq_f32(from, 3, to, 3);
    else if constexpr (Mask == 13) return vcopyq_laneq_f32(from, 2, to, 2);
    else if constexpr (Mask == 11) return vcopyq_laneq_f32(from, 1, to, 1);
    else if constexpr (Mask == 7) return vcopyq_laneq_f32(from, 0, to, 0);
    else if constexpr (Mask == 12) return vcombine_f32(vget_low_f32(from), vget_high_f32(to));
    else if constexpr (Mask == 3) return vcombine_f32(vget_low_f32(to), vget_high_f32(from));
    else
    {
        const uint32x4_t lanes = {(Mask & 8) ? ~0u : 0u, (Mask & 4) ? ~0u : 0u, (Mask & 2) ? ~0u : 0u, (Mask & 1) ? ~0u : 0u};
        return vbslq_f32(lanes, from, to);
    }
}

template <int Mask> PS2_VU_STATIC_INLINE void storeLanes(void *to, Vec v)
{
    touchPart(to);
    float *const lanes = static_cast<float *>(to);
    if constexpr ((Mask & 12) == 12) vst1_f32(lanes, vget_low_f32(v));
    else
    {
        if constexpr ((Mask & 8) != 0) vst1q_lane_f32(lanes, v, 0);
        if constexpr ((Mask & 4) != 0) vst1q_lane_f32(lanes + 1, v, 1);
    }
    if constexpr ((Mask & 3) == 3) vst1_f32(lanes + 2, vget_high_f32(v));
    else
    {
        if constexpr ((Mask & 2) != 0) vst1q_lane_f32(lanes + 2, v, 2);
        if constexpr ((Mask & 1) != 0) vst1q_lane_f32(lanes + 3, v, 3);
    }
}

// An operand that may hold any bits: exponent 255 becomes the largest number.
// Denormals are left to FPCR.FZ.
PS2_VU_STATIC_INLINE Vec operand(Vec v)
{
    const auto positive = vminq_s32(asInt(v), vdupq_n_s32(0x7F7FFFFF));
    return fromBits(vminq_u32(vreinterpretq_u32_s32(positive), vdupq_n_u32(0xFF7FFFFFu)));
}

// The same for instructions that pass their operand on, where a denormal has
// to become zero as well.
PS2_VU_STATIC_INLINE Vec exactOperand(Vec v)
{
    const auto zero = vceqq_u32(vandq_u32(asBits(v), vdupq_n_u32(0x7F800000u)), vdupq_n_u32(0u));
    return fromBits(vbslq_u32(zero, vandq_u32(asBits(v), vdupq_n_u32(0x80000000u)), asBits(operand(v))));
}

PS2_VU_STATIC_INLINE float result(float v) { return v; }
PS2_VU_STATIC_INLINE Vec add(Vec a, Vec b) { return vaddq_f32(a, b); }
PS2_VU_STATIC_INLINE Vec sub(Vec a, Vec b) { return vsubq_f32(a, b); }
PS2_VU_STATIC_INLINE Vec mul(Vec a, Vec b) { return vmulq_f32(a, b); }
PS2_VU_STATIC_INLINE Vec madd(Vec acc, Vec a, Vec b) { return vfmaq_f32(acc, a, b); }
PS2_VU_STATIC_INLINE Vec msub(Vec acc, Vec a, Vec b) { return vfmsq_f32(acc, a, b); }
template <int Lane> PS2_VU_STATIC_INLINE Vec mulLane(Vec a, Vec b) { return vmulq_laneq_f32(a, b, Lane); }
template <int Lane> PS2_VU_STATIC_INLINE Vec maddLane(Vec acc, Vec a, Vec b) { return vfmaq_laneq_f32(acc, a, b, Lane); }
template <int Lane> PS2_VU_STATIC_INLINE Vec msubLane(Vec acc, Vec a, Vec b) { return vfmsq_laneq_f32(acc, a, b, Lane); }
// Where nothing may be folded to nearest, Clang compares lane by lane, which
// took a tenth of the programs' time.
PS2_VU_STATIC_INLINE uint32x4_t above(Vec a, Vec b)
{
    uint32x4_t lanes;
    __asm__("fcmgt %0.4s, %1.4s, %2.4s" : "=w"(lanes) : "w"(a), "w"(b));
    return lanes;
}
PS2_VU_STATIC_INLINE Vec maximum(Vec a, Vec b) { return vbslq_f32(above(a, b), a, b); }
PS2_VU_STATIC_INLINE Vec minimum(Vec a, Vec b) { return vbslq_f32(above(b, a), a, b); }
PS2_VU_STATIC_INLINE Vec absolute(Vec v) { return vabsq_f32(v); }

PS2_VU_STATIC_INLINE Vec rotateRight(Vec v) { return vextq_f32(v, v, 1); } // yzwx
PS2_VU_STATIC_INLINE Vec yzx(Vec v) { return vcopyq_laneq_f32(vextq_f32(v, v, 1), 2, v, 0); }
PS2_VU_STATIC_INLINE Vec zxy(Vec v) { return vcopyq_laneq_f32(vextq_f32(v, v, 3), 0, v, 2); }

template <int Bits> PS2_VU_STATIC_INLINE Vec toFloat(Vec v)
{
    if constexpr (Bits == 0) return vcvtq_f32_s32(asInt(v));
    else return vcvtq_n_f32_s32(asInt(v), Bits);
}
template <int Bits> PS2_VU_STATIC_INLINE Vec toInt(Vec v)
{
    if constexpr (Bits == 0) return fromInt(vcvtq_s32_f32(v));
    else return fromInt(vcvtq_n_s32_f32(v, Bits));
}

PS2_VU_STATIC_INLINE uint32_t clipFlags(Vec v, Vec w)
{
    static constexpr uint32_t aboveBits[4] = {1u, 4u, 16u, 0u}, belowBits[4] = {2u, 8u, 32u, 0u};
    const auto magnitude = vandq_u32(vdupq_laneq_u32(asBits(w), 3), vdupq_n_u32(0x7FFFFFFFu));
    const auto limit = vreinterpretq_s32_u32(vmaxq_u32(magnitude, vdupq_n_u32(0x007FFFFFu)));
    const auto negated = vreinterpretq_s32_u32(veorq_u32(asBits(v), vdupq_n_u32(0x80000000u)));
    const auto above = vandq_u32(vcgtq_s32(asInt(v), limit), vld1q_u32(aboveBits));
    const auto below = vandq_u32(vcgtq_s32(negated, limit), vld1q_u32(belowBits));
    return vaddvq_u32(vorrq_u32(above, below));
}

PS2_VU_STATIC_INLINE uint32_t macFlags(Vec v, uint32_t lanes)
{
    static constexpr uint32_t zeroBits[4] = {8u, 4u, 2u, 1u}, signBits[4] = {128u, 64u, 32u, 16u};
    const auto zero = vandq_u32(vceqzq_f32(v), vld1q_u32(zeroBits));
    const auto sign = vandq_u32(vreinterpretq_u32_s32(vshrq_n_s32(asInt(v), 31)), vld1q_u32(signBits));
    return vaddvq_u32(vorrq_u32(zero, sign)) & (lanes * 0x11u);
}

#else

using Vec = __m128;

class FloatMode
{
public:
    FloatMode() {}
    ~FloatMode() {}
};
using HostFloatMode = FloatMode;

PS2_VU_STATIC_INLINE __m128i asBits(Vec v) { return _mm_castps_si128(v); }
PS2_VU_STATIC_INLINE Vec fromBits(__m128i v) { return _mm_castsi128_ps(v); }

PS2_VU_STATIC_INLINE Vec load(const void *from) { touchRead(from); return fromBits(_mm_loadu_si128(static_cast<const __m128i *>(from))); }
PS2_VU_STATIC_INLINE void store(void *to, Vec v) { touchWrite(to); _mm_storeu_si128(static_cast<__m128i *>(to), asBits(v)); }
PS2_VU_STATIC_INLINE Vec make(float x, float y, float z, float w) { return _mm_setr_ps(x, y, z, w); }
PS2_VU_STATIC_INLINE Vec splat(float v) { return _mm_set1_ps(v); }
PS2_VU_STATIC_INLINE Vec splatInt(int32_t v) { return fromBits(_mm_set1_epi32(v)); }
template <int Lane> PS2_VU_STATIC_INLINE Vec splatLane(Vec v) { return _mm_shuffle_ps(v, v, Lane * 0x55); }
template <int Lane> PS2_VU_STATIC_INLINE float lane(Vec v) { return _mm_cvtss_f32(splatLane<Lane>(v)); }
template <int Lane> PS2_VU_STATIC_INLINE uint32_t laneBits(Vec v) { return static_cast<uint32_t>(_mm_extract_epi32(asBits(v), Lane)); }

template <int Mask> PS2_VU_STATIC_INLINE Vec merge(Vec to, Vec from)
{
    constexpr int kReversed = ((Mask & 8) >> 3) | ((Mask & 4) >> 1) | ((Mask & 2) << 1) | ((Mask & 1) << 3);
    return _mm_blend_ps(to, from, kReversed);
}

template <int Mask> PS2_VU_STATIC_INLINE void storeLanes(void *to, Vec v) { store(to, merge<Mask>(load(to), v)); }

PS2_VU_STATIC_INLINE Vec absoluteValue(Vec v) { return _mm_andnot_ps(_mm_set1_ps(-0.0f), v); }

// The interpreter keeps denormal products inside a multiply-add, so MXCSR's
// denormal modes would round differently; results are flushed here instead.
PS2_VU_STATIC_INLINE Vec flush(Vec v)
{
    const __m128 sign = _mm_set1_ps(-0.0f);
    const __m128 normal = _mm_cmpge_ps(_mm_andnot_ps(sign, v), _mm_set1_ps(std::numeric_limits<float>::min()));
    return _mm_and_ps(v, _mm_or_ps(normal, sign));
}

PS2_VU_STATIC_INLINE Vec operand(Vec v)
{
    const __m128i exponent = _mm_and_si128(asBits(v), _mm_set1_epi32(0x7F800000));
    const __m128i sign = _mm_and_si128(asBits(v), _mm_set1_epi32(static_cast<int>(0x80000000u)));
    const __m128i zero = _mm_cmpeq_epi32(exponent, _mm_setzero_si128());
    const __m128i special = _mm_cmpeq_epi32(exponent, _mm_set1_epi32(0x7F800000));
    const __m128i finite = _mm_blendv_epi8(asBits(v), _mm_or_si128(sign, _mm_set1_epi32(0x7F7FFFFF)), special);
    return fromBits(_mm_blendv_epi8(finite, sign, zero));
}
PS2_VU_STATIC_INLINE Vec exactOperand(Vec v) { return operand(v); }

PS2_VU_STATIC_INLINE float result(float v)
{
    return std::fabs(v) < std::numeric_limits<float>::min() ? std::copysign(0.0f, v) : v;
}
PS2_VU_STATIC_INLINE Vec add(Vec a, Vec b) { return flush(_mm_add_ps(a, b)); }
PS2_VU_STATIC_INLINE Vec sub(Vec a, Vec b) { return flush(_mm_sub_ps(a, b)); }
PS2_VU_STATIC_INLINE Vec mul(Vec a, Vec b) { return flush(_mm_mul_ps(a, b)); }

template <bool Subtract> PS2_VU_STATIC_INLINE Vec accumulate(Vec acc, Vec a, Vec b)
{
    const __m128 product = _mm_mul_ps(a, b);
    const __m128 sum = flush(Subtract ? _mm_sub_ps(acc, product) : _mm_add_ps(acc, product));
    const __m128 large = _mm_cmpge_ps(absoluteValue(product), _mm_set1_ps(std::numeric_limits<float>::max()));
    if (_mm_movemask_ps(large) != 0) [[unlikely]]
        return overflowed(acc, a, b, sum, Subtract);
    return sum;
}
PS2_VU_STATIC_INLINE Vec madd(Vec acc, Vec a, Vec b) { return accumulate<false>(acc, a, b); }
PS2_VU_STATIC_INLINE Vec msub(Vec acc, Vec a, Vec b) { return accumulate<true>(acc, a, b); }
template <int Lane> PS2_VU_STATIC_INLINE Vec mulLane(Vec a, Vec b) { return mul(a, splatLane<Lane>(b)); }
template <int Lane> PS2_VU_STATIC_INLINE Vec maddLane(Vec acc, Vec a, Vec b) { return madd(acc, a, splatLane<Lane>(b)); }
template <int Lane> PS2_VU_STATIC_INLINE Vec msubLane(Vec acc, Vec a, Vec b) { return msub(acc, a, splatLane<Lane>(b)); }
// MAXPS and MINPS return the second operand when neither is larger, as the interpreter does.
PS2_VU_STATIC_INLINE Vec maximum(Vec a, Vec b) { return _mm_max_ps(a, b); }
PS2_VU_STATIC_INLINE Vec minimum(Vec a, Vec b) { return _mm_min_ps(a, b); }
PS2_VU_STATIC_INLINE Vec absolute(Vec v) { return absoluteValue(v); }

PS2_VU_STATIC_INLINE Vec rotateRight(Vec v) { return _mm_shuffle_ps(v, v, _MM_SHUFFLE(0, 3, 2, 1)); }
PS2_VU_STATIC_INLINE Vec yzx(Vec v) { return _mm_shuffle_ps(v, v, _MM_SHUFFLE(3, 0, 2, 1)); }
PS2_VU_STATIC_INLINE Vec zxy(Vec v) { return _mm_shuffle_ps(v, v, _MM_SHUFFLE(3, 1, 0, 2)); }

template <int Bits> PS2_VU_STATIC_INLINE Vec toFloat(Vec v)
{
    return _mm_mul_ps(_mm_cvtepi32_ps(asBits(v)), _mm_set1_ps(1.0f / static_cast<float>(1 << Bits)));
}
template <int Bits> PS2_VU_STATIC_INLINE Vec toInt(Vec v)
{
    // Scaling can only overflow to the largest number, which saturates anyway.
    const __m128 scaled = _mm_mul_ps(v, _mm_set1_ps(static_cast<float>(1 << Bits)));
    const __m128i saturated = _mm_castps_si128(_mm_cmpge_ps(scaled, _mm_set1_ps(2147483648.0f)));
    return fromBits(_mm_xor_si128(_mm_cvttps_epi32(scaled), saturated));
}

PS2_VU_STATIC_INLINE uint32_t clipFlags(Vec v, Vec w)
{
    const __m128i magnitude = _mm_and_si128(asBits(splatLane<3>(w)), _mm_set1_epi32(0x7FFFFFFF));
    const __m128i limit = _mm_max_epi32(magnitude, _mm_set1_epi32(0x007FFFFF));
    const __m128i negated = _mm_xor_si128(asBits(v), _mm_set1_epi32(static_cast<int>(0x80000000u)));
    const uint32_t above = static_cast<uint32_t>(_mm_movemask_ps(fromBits(_mm_cmpgt_epi32(asBits(v), limit))));
    const uint32_t below = static_cast<uint32_t>(_mm_movemask_ps(fromBits(_mm_cmpgt_epi32(negated, limit))));
    return (above & 1u) | (below & 1u) << 1u | (above & 2u) << 1u | (below & 2u) << 2u | (above & 4u) << 2u | (below & 4u) << 3u;
}

PS2_VU_STATIC_INLINE uint32_t macFlags(Vec v, uint32_t lanes)
{
    static constexpr uint8_t kReversed[16] = {0, 8, 4, 12, 2, 10, 6, 14, 1, 9, 5, 13, 3, 11, 7, 15};
    const uint32_t zero = kReversed[_mm_movemask_ps(_mm_cmpeq_ps(v, _mm_setzero_ps()))];
    const uint32_t sign = kReversed[_mm_movemask_ps(v)];
    return (zero | sign << 4u) & (lanes * 0x11u);
}

#endif

PS2_VU_STATIC_INLINE int32_t loadInt(const uint8_t *from)
{
    touchRead(from);
    int16_t value;
    std::memcpy(&value, from, sizeof(value));
    return value;
}

PS2_VU_STATIC_INLINE void storeInt(uint8_t *to, int32_t value)
{
    touchPart(to);
    const uint32_t word = static_cast<uint16_t>(value);
    std::memcpy(to, &word, sizeof(word));
}

PS2_VU_STATIC_INLINE float divide(float numerator, float denominator)
{
    if (denominator == 0.0f)
        return std::signbit(numerator) != std::signbit(denominator) ? -std::numeric_limits<float>::max()
                                                                    : std::numeric_limits<float>::max();
    return result(numerator / denominator);
}

PS2_VU_STATIC_INLINE float squareRoot(float value) { return std::sqrt(std::fabs(value)); }
PS2_VU_STATIC_INLINE float reciprocal(float value) { return value != 0.0f ? result(1.0f / value) : value; }
// The EFU's square roots hand negative operands on unchanged.
PS2_VU_STATIC_INLINE float efuSquareRoot(float value) { return value >= 0.0f ? std::sqrt(value) : value; }
PS2_VU_STATIC_INLINE float efuReciprocalRoot(float value) { return value >= 0.0f ? reciprocal(std::sqrt(value)) : value; }

PS2_VU_STATIC_INLINE float squaredLength(Vec v)
{
    const float x = lane<0>(v), y = lane<1>(v), z = lane<2>(v);
    return x * x + y * y + z * z;
}

PS2_VU_STATIC_INLINE float sumLanes(Vec v)
{
    float sum = 0.0f;
    sum += lane<0>(v);
    sum += lane<1>(v);
    sum += lane<2>(v);
    sum += lane<3>(v);
    return sum;
}

#if defined(PS2_VU_STATIC_TRACKED)
} // namespace tracked
#endif

#endif
}

#endif
