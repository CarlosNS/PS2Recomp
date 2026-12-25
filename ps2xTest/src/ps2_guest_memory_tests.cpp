// The guest's memory as translated code sees it (runtime/ps2_guest_memory.h).
#include "MiniTest.h"
#include "ps2_runtime.h"
#include "ps2_runtime_macros.h"
#include "runtime/ps2_guest_memory.h"
#include "runtime/ps2_guest_sources.h"

#include <cstdint>
#include <cstring>
#include <memory>
#include <vector>

#if PS2X_DIRECT_MEMORY && defined(__aarch64__)
namespace
{
    struct Registers
    {
        uint64_t x0, x1, base;
        uint8_t vectors[4][16];
    };

    uint8_t pattern(size_t at) { return static_cast<uint8_t>(at * 7u + (at >> 8u) * 3u + 0x85u); }
}

// One instruction at a place of plain memory and at the VU1's data memory,
// which has no place in the views: registers and bytes must come out the same.
#define SAME(INS)                                                                                      \
    {                                                                                                  \
        Registers seen[2] = {};                                                                        \
        for (int elsewhere = 0; elsewhere < 2; ++elsewhere)                                            \
        {                                                                                              \
            for (size_t i = 0; i < kBytes; ++i)                                                        \
                (elsewhere ? vu1 : plain.data())[i] = pattern(i);                                      \
            uint8_t *const at = (elsewhere ? ram + PS2_VU1_DATA_BASE : plain.data()) + kBytes / 2;     \
            Registers &out = seen[elsewhere];                                                          \
            uint8_t in[64];                                                                            \
            for (int i = 0; i < 64; ++i)                                                               \
                in[i] = static_cast<uint8_t>(200 - i * 3);                                             \
            __asm__ volatile("ld1 {v0.16b-v3.16b}, [%[in]]\n mov x0, #0x8182\n"                        \
                             "movk x0, #0xF3F4, lsl #48\n mov x1, #-77\n mov x3, #40\n mov w4, #-24\n" \
                             "mov x2, %[at]\n" INS "\n"                                                \
                             "stp x0, x1, [%[out]]\n sub x2, x2, %[at]\n str x2, [%[out], #16]\n"     \
                             "add x5, %[out], #24\n st1 {v0.16b-v3.16b}, [x5]\n"                      \
                             : : [in] "r"(in), [at] "r"(at), [out] "r"(&out)                           \
                             : "x0", "x1", "x2", "x3", "x4", "x5", "v0", "v1", "v2", "v3", "memory");  \
        }                                                                                              \
        t.IsTrue(std::memcmp(&seen[0], &seen[1], sizeof(Registers)) == 0 &&                            \
                     std::memcmp(plain.data(), vu1, kBytes) == 0,                                      \
                 INS);                                                                                 \
    }
#endif

void register_ps2_guest_memory_tests()
{
    MiniTest::Case("PS2GuestMemory", [](TestCase &tc) {
#if defined(__linux__)
        tc.Run("RAM is the same bytes in each of its views", [](TestCase &t) {
            PS2GuestMemory memory = ps2AllocateGuestMemory(PS2_RAM_SIZE);
            t.IsTrue(ps2GuestMemoryHasViews(memory.ram), "the views are there");
            volatile uint8_t *const ram = memory.ram;
            t.Equals(static_cast<int>(ram[0x1234u] | memory.scratchpad[0x3FFFu]), 0, "and cleared");
            for (const uint32_t view : kPs2RamViews)
            {
                ram[0x1234u] = static_cast<uint8_t>(view >> 28u | 1u);
                t.Equals(static_cast<int>(ram[view + 0x1234u]), static_cast<int>(ram[0x1234u]), "a write shows in the view");
                ram[view + PS2_RAM_SIZE - 1u] = static_cast<uint8_t>(view >> 28u | 2u);
                t.Equals(static_cast<int>(ram[PS2_RAM_SIZE - 1u]), static_cast<int>(view >> 28u | 2u), "and one there, in RAM");
            }
            t.IsTrue(memory.scratchpad == memory.ram + PS2_SCRATCHPAD_BASE, "the scratchpad is in its place");
            ps2FreeGuestMemory(memory);
        });

        tc.Run("a write through any view ends the copy of a page", [](TestCase &t) {
            PS2GuestMemory memory = ps2AllocateGuestMemory(PS2_RAM_SIZE);
            {
                PS2GuestSources sources(memory.ram, PS2_RAM_SIZE);
                for (const uint32_t view : kPs2RamViews)
                {
                    volatile uint8_t *const ram = memory.ram;
                    const uint32_t at = 0x100000u + (view >> 12u);
                    ram[at] = 1u;
                    uint64_t version = 0u;
                    const uint8_t *copy = nullptr;
                    for (int i = 0; i < 8 && !copy; ++i)
                        copy = sources.find(memory.ram + at, 64u, version, *sources.lease());
                    t.IsTrue(copy != nullptr && copy[0] == 1u, "sent often enough, a page is copied");
                    ram[view + at] = 2u;
                    t.IsTrue(sources.find(memory.ram + at, 64u, version, *sources.lease()) == nullptr,
                             "the copy no longer stands for it");
                    t.Equals(static_cast<int>(ram[at]), 2, "and the write was made");
                }
            }
            ps2FreeGuestMemory(memory);
        });
#endif
#if PS2X_DIRECT_MEMORY && defined(__aarch64__)
        tc.Run("an access outside of the views is made, whatever the instruction", [](TestCase &t) {
            auto runtime = std::make_unique<PS2Runtime>();
            t.IsTrue(runtime->memory().initialize(), "memory");
            ps2SetGuestMemoryRuntime(runtime.get());
            uint8_t *const ram = runtime->memory().getRDRAM();
            uint8_t *const vu1 = runtime->memory().getVU1Data();
            constexpr size_t kBytes = 1024u;
            std::vector<uint8_t> plain(kBytes);
#define G(OP) SAME(#OP " w0, [x2, #4]") SAME(#OP " w0, [x2, x3]") SAME(#OP " w0, [x2, w4, sxtw]") SAME(#OP " w0, [x2], #-8") SAME(#OP " w0, [x2, #-8]!") SAME(#OP " w0, [x2, #-7]")
  G(ldrb) G(ldrh) G(ldr) G(strb) G(strh) G(str) G(ldrsb) G(ldrsh)
#define X(OP) SAME(#OP " x0, [x2, #8]") SAME(#OP " x0, [x2, x3]") SAME(#OP " x0, [x2], #16") SAME(#OP " x0, [x2, #16]!") SAME(#OP " x0, [x2, #-3]")
  X(ldr) X(str) X(ldrsb) X(ldrsh) X(ldrsw)
  SAME("ldr w0, [x2, x3, lsl #2]") SAME("str x1, [x2, w4, sxtw #3]") SAME("str xzr, [x2, #8]") SAME("str wzr, [x2, x3, lsl #2]") SAME("ldr x2, [x2, #8]\n sub x2, x2, x2\n add x2, x2, %[b]")
#define V(R) SAME("ldr " R "0, [x2, #16]") SAME("str " R "1, [x2, #32]") SAME("ldr " R "0, [x2, x3]") SAME("str " R "3, [x2], #16") SAME("ldr " R "2, [x2, #-16]!") SAME("ldur " R "2, [x2, #-5]") SAME("stur " R "2, [x2, #-5]")
  V("b") V("h") V("s") V("d") V("q")
#define P(A,B,I) SAME("ldp " A ", " B ", [x2, #" I "]") SAME("stp " A ", " B ", [x2, #-" I "]") SAME("ldp " A ", " B ", [x2], #" I) SAME("stp " A ", " B ", [x2, #" I "]!") SAME("ldnp " A ", " B ", [x2, #" I "]")
  P("w0","w1","16") P("x0","x1","32") P("s0","s1","16") P("d2","d3","32") P("q0","q3","64") SAME("ldpsw x0, x1, [x2, #8]") SAME("stp xzr, x1, [x2]") SAME("stp xzr, xzr, [x2], #16")
#define L(A,I) SAME("ld1 {v0." A "}[" I "], [x2]") SAME("st1 {v1." A "}[" I "], [x2]") SAME("ld1 {v0." A "}[" I "], [x2], x3") SAME("st1 {v2." A "}[" I "], [x2], x3")
  L("b","0") L("b","5") L("b","15") L("h","1") L("h","6") L("s","0") L("s","1") L("s","3") L("d","0") L("d","1") SAME("st1 {v0.s}[2], [x2], #4") SAME("ld1 {v0.d}[1], [x2], #8") SAME("ld1 {v0.h}[3], [x2], #2")
  SAME("ld1r {v0.16b}, [x2]") SAME("ld1r {v0.8b}, [x2]") SAME("ld1r {v0.4h}, [x2]") SAME("ld1r {v0.8h}, [x2], #2") SAME("ld1r {v0.4s}, [x2]") SAME("ld1r {v0.2s}, [x2], x3") SAME("ld1r {v0.2d}, [x2]")
  SAME("ld1 {v0.16b}, [x2]") SAME("ld1 {v0.8b}, [x2], #8") SAME("st1 {v0.16b, v1.16b}, [x2], #32") SAME("ld1 {v1.4s, v2.4s, v3.4s}, [x2]") SAME("st1 {v0.2d-v3.2d}, [x2], x3")
            ps2SetGuestMemoryRuntime(nullptr);
        });
#endif
    });
}
