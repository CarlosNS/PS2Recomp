#include "MiniTest.h"
#include "runtime/gs/gs_frontend.h"
#include "runtime/gs/gs_types.h"
#include "ps2_runtime.h"
#include "runtime/ps2_memory.h"
#include "runtime/ps2_vu1.h"
#include "../../ps2xRuntime/src/lib/vu/ps2_vu1_program.h"
#include "../../ps2xRuntime/src/lib/vu/ps2_vu1_static.h"

#include <algorithm>
#include <cfenv>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <tuple>
#include <vector>

// Compiled VU1 routines against the interpreter, on the vu_programs.py programs
// the runtime was built with, named by PS2_VU_PROGRAM_FIXTURES. With
// PS2_VU_REQUIRE_PROGRAMS, an entry without a routine fails.

namespace
{
    constexpr uint32_t kWideBudget = 65536u;
    constexpr uint32_t kKickQword = 0x3F0u;

    struct ProgramEntry
    {
        std::string name;
        uint32_t pc = 0u;
        std::vector<uint8_t> code;
    };

    std::vector<ProgramEntry> loadEntries(std::string &error)
    {
        std::vector<ProgramEntry> entries;
        const char *list = std::getenv("PS2_VU_PROGRAM_FIXTURES");
        std::stringstream directories(list ? list : "");
        std::string directory;
        while (std::getline(directories, directory, ';'))
        {
            if (directory.empty())
                continue;
            std::ifstream listing(directory + "/entries.txt");
            if (!listing)
            {
                error = "cannot read " + directory + "/entries.txt";
                return {};
            }
            ProgramEntry entry;
            while (listing >> entry.name >> std::hex >> entry.pc)
            {
                std::ifstream image(directory + "/vu1-" + entry.name + ".code", std::ios::binary);
                entry.code.assign(PS2_VU1_CODE_SIZE, 0u);
                if (!image.read(reinterpret_cast<char *>(entry.code.data()), PS2_VU1_CODE_SIZE))
                {
                    error = "cannot read the code image " + entry.name;
                    return {};
                }
                entries.push_back(entry);
            }
        }
        return entries;
    }

    // Ordinary values, with zeros, a host denormal and a huge value mixed in.
    float pattern(uint32_t n)
    {
        switch (n % 16u)
        {
        case 3u:
            return 0.0f;
        case 7u:
            return -0.0f;
        case 10u:
            return 1e-39f;
        case 13u:
            return 3.0e38f;
        default:
            return (static_cast<float>(n % 29u) - 14.0f) * 0.625f + static_cast<float>(n / 16u);
        }
    }

    VU1State initialState()
    {
        VU1State state{};
        for (uint32_t reg = 1u; reg < 32u; ++reg)
            for (uint32_t lane = 0u; lane < 4u; ++lane)
                state.vf[reg][lane] = pattern(reg * 4u + lane);
        state.vf[0][3] = 1.0f;
        // Only FMAC results reach ACC, so it never holds a denormal, an
        // infinity or a NaN, and the compiled product sums rely on that.
        const float acc[4] = {-7.25f, 0.0f, 3.0e38f, -0.0f};
        std::memcpy(state.acc, acc, sizeof(acc));
        state.q = 1.5f;
        state.p = 0.75f;
        state.i = 2.0f;
        state.r = 0x3F812345u;
        return state;
    }

    // Floats everywhere but the GIF packet the programs kick.
    std::vector<uint8_t> initialData()
    {
        std::vector<uint8_t> data(PS2_VU1_DATA_SIZE, 0u);
        for (uint32_t qword = 0u; qword < kKickQword; ++qword)
            for (uint32_t lane = 0u; lane < 4u; ++lane)
            {
                const float value = pattern(1000u + qword * 4u + lane);
                std::memcpy(&data[qword * 16u + lane * 4u], &value, sizeof(value));
            }
        const uint64_t tag = 2u | (1ull << 15) | (static_cast<uint64_t>(GIF_FMT_IMAGE) << 58);
        std::memcpy(&data[kKickQword * 16u], &tag, sizeof(tag));
        for (uint32_t byte = 0u; byte < 32u; ++byte)
            data[(kKickQword + 1u) * 16u + byte] = static_cast<uint8_t>(0xA0u + byte);
        return data;
    }

    struct Side
    {
        PS2Memory mem;
        GS gs;
        VU1Interpreter vu;
        std::vector<std::vector<uint8_t>> packets;

        bool initialize(const std::vector<uint8_t> &code, bool compiled)
        {
            if (!mem.initialize())
                return false;
            gs.init(mem.getGSVRAM(), static_cast<uint32_t>(PS2_GS_VRAM_SIZE), &mem.gs());
            std::memcpy(mem.getVU1Code(), code.data(), PS2_VU1_CODE_SIZE);
            mem.markVU1CodeModified();
            mem.setGifPacketCallback([this](const uint8_t *data, uint32_t size)
                                     { packets.emplace_back(data, data + size); });
            vu.setCompiledExecutionEnabled(compiled);
            return true;
        }

        void reset(const VU1State &initial, const std::vector<uint8_t> &data)
        {
            vu.reset();
            vu.state() = initial;
            std::memcpy(mem.getVU1Data(), data.data(), PS2_VU1_DATA_SIZE);
            packets.clear();
        }

        void start(uint32_t pc, uint32_t cycles)
        {
            vu.execute(mem.getVU1Code(), PS2_VU1_CODE_SIZE, mem.getVU1Data(), PS2_VU1_DATA_SIZE, gs, &mem,
                       pc, 0u, 0u, cycles);
        }

        void resume(uint32_t cycles)
        {
            vu.resume(mem.getVU1Code(), PS2_VU1_CODE_SIZE, mem.getVU1Data(), PS2_VU1_DATA_SIZE, gs, &mem,
                      0u, 0u, cycles);
        }

        uint64_t cycles() const { return vu.state().cycles; }
    };

    bool same(Side &native, Side &oracle)
    {
        return std::memcmp(&native.vu.state(), &oracle.vu.state(), sizeof(VU1State)) == 0 &&
               std::memcmp(native.mem.getVU1Data(), oracle.mem.getVU1Data(), PS2_VU1_DATA_SIZE) == 0 &&
               native.packets == oracle.packets;
    }

    std::string describe(const ProgramEntry &entry, uint64_t budget, const Side &oracle)
    {
        std::ostringstream text;
        text << entry.name << " entry 0x" << std::hex << entry.pc << std::dec << ", budget " << budget
             << ", cycle " << oracle.cycles();
        return text.str();
    }

    // What differs, compiled first, so that a failure says where to look.
    std::string difference(Side &native, Side &oracle)
    {
        const VU1State &a = native.vu.state(), &b = oracle.vu.state();
        std::ostringstream text;
        const auto differs = [](const void *x, const void *y, size_t size) { return std::memcmp(x, y, size) != 0; };
        const auto both = [&](const char *name, uint64_t x, uint64_t y) {
            if (x != y)
                text << ' ' << name << " 0x" << std::hex << x << "/0x" << y << std::dec;
        };
        both("pc", a.pc, b.pc);
        both("cycles", a.cycles, b.cycles);
        both("mac", a.mac, b.mac);
        both("status", a.status, b.status);
        both("clip", a.clip, b.clip);
        both("ebit", a.ebit, b.ebit);
        both("branch", a.branchPending, b.branchPending);
        both("target", a.branchTarget, b.branchTarget);
        both("delay", a.branchDelay, b.branchDelay);
        bool shown = false;
        for (uint32_t reg = 0u; reg < 32u; ++reg)
            if (differs(a.vf[reg], b.vf[reg], sizeof(a.vf[reg])))
            {
                text << " vf" << reg;
                // The first one in full, as bit patterns.
                for (const VU1State *state : {shown ? nullptr : &a, shown ? nullptr : &b})
                    if (state)
                    {
                        uint32_t bits[4];
                        std::memcpy(bits, state->vf[reg], sizeof(bits));
                        text << (state == &a ? " (" : " / ") << std::hex << bits[0] << ' ' << bits[1] << ' '
                             << bits[2] << ' ' << bits[3] << std::dec << (state == &a ? "" : ")");
                    }
                shown = true;
            }
        for (uint32_t reg = 0u; reg < 16u; ++reg)
            both(("vi" + std::to_string(reg)).c_str(), static_cast<uint32_t>(a.vi[reg]), static_cast<uint32_t>(b.vi[reg]));
        if (differs(a.acc, b.acc, sizeof(a.acc)))
            text << " acc";
        for (const auto &[name, x, y] : {std::tuple{"q", &a.q, &b.q}, {"p", &a.p, &b.p}, {"i", &a.i, &b.i}})
            if (differs(x, y, sizeof(float)))
                text << ' ' << name;
        for (uint32_t qword = 0u; qword < PS2_VU1_DATA_SIZE / 16u; ++qword)
            if (differs(native.mem.getVU1Data() + qword * 16u, oracle.mem.getVU1Data() + qword * 16u, 16u))
            {
                text << " data qword 0x" << std::hex << qword << std::dec;
                break;
            }
        both("packets", native.packets.size(), oracle.packets.size());
        return text.str();
    }

    // Record a failure like IsTrue, and say whether to go on: after the first
    // difference the rest of an entry only repeats it.
    bool check(TestCase &t, bool condition, const std::string &message)
    {
        t.IsTrue(condition, message);
        return condition;
    }

    bool matches(TestCase &t, Side &native, Side &oracle, const std::string &message)
    {
        if (same(native, oracle))
            return true;
        t.Fail(message + " (compiled/interpreted:" + difference(native, oracle) + ")");
        return false;
    }

    void checkEntry(TestCase &t, const ProgramEntry &entry, bool require)
    {
        Side native, oracle;
        if (!native.initialize(entry.code, true) || !oracle.initialize(entry.code, false))
        {
            t.Fail("VU1 fixtures should initialize");
            return;
        }
        if (require)
            t.IsTrue(ps2_vu_program::find(native.mem.getVU1Code(), PS2_VU1_CODE_SIZE, entry.pc,
                                          native.mem.getVU1CodeGeneration()) != nullptr,
                     describe(entry, 0u, oracle) + ": the entry has a compiled routine");
        const VU1State initial = initialState();
        const std::vector<uint8_t> data = initialData();

        // One uninterrupted run gives the cycle the program ends on.
        oracle.reset(initial, data);
        native.reset(initial, data);
        oracle.start(entry.pc, kWideBudget);
        native.start(entry.pc, kWideBudget);
        const uint64_t end = oracle.cycles();
        if (!check(t, end < kWideBudget, describe(entry, kWideBudget, oracle) + ": the program ends") ||
            !matches(t, native, oracle, describe(entry, kWideBudget, oracle) + ": uninterrupted run"))
            return;
        if (require)
            t.IsTrue(native.vu.compiledPairsExecuted() != 0u, describe(entry, kWideBudget, oracle) + ": ran compiled");
        const VU1State finalState = oracle.vu.state();
        const std::vector<uint8_t> finalData(oracle.mem.getVU1Data(), oracle.mem.getVU1Data() + PS2_VU1_DATA_SIZE);
        const auto finalPackets = oracle.packets;

        // A budget the program outlasts stops it at a block boundary and the
        // interpreter takes over; then the rest in uneven slices.
        std::vector<uint64_t> budgets;
        if (end > ps2_vu_program::kMinimumBudget)
        {
            const uint64_t span = end - ps2_vu_program::kMinimumBudget;
            budgets = {ps2_vu_program::kMinimumBudget, ps2_vu_program::kMinimumBudget + span / 3u,
                       ps2_vu_program::kMinimumBudget + span * 2u / 3u, end - 1u};
            budgets.erase(std::unique(budgets.begin(), budgets.end()), budgets.end());
        }
        for (const uint64_t budget : budgets)
        {
            oracle.reset(initial, data);
            native.reset(initial, data);
            oracle.start(entry.pc, static_cast<uint32_t>(budget));
            native.start(entry.pc, static_cast<uint32_t>(budget));
            if (!matches(t, native, oracle, describe(entry, budget, oracle) + ": stopped by the budget"))
                return;
            for (uint32_t slice : {1u, 2u, 3u, 5u, 8u, 13u, kWideBudget})
            {
                while (oracle.cycles() < end)
                {
                    const uint32_t cycles = static_cast<uint32_t>(std::min<uint64_t>(slice, end - oracle.cycles()));
                    oracle.resume(cycles);
                    native.resume(cycles);
                    if (!matches(t, native, oracle, describe(entry, budget, oracle) + ": resumed"))
                        return;
                    if (slice != kWideBudget)
                        break;
                }
            }
            t.IsTrue(std::memcmp(&oracle.vu.state(), &finalState, sizeof(VU1State)) == 0 &&
                         std::memcmp(oracle.mem.getVU1Data(), finalData.data(), PS2_VU1_DATA_SIZE) == 0 &&
                         oracle.packets == finalPackets,
                     describe(entry, budget, oracle) + ": sliced run ends like the uninterrupted one");
        }
    }

    // Programs whose timing was resolved at compile time leave MAC, STATUS and
    // the clock alone. One that reaches a register jump to code it doesn't
    // hold stops there and the interpreter goes on, as in the game.
    bool checkStaticEntry(TestCase &t, const ProgramEntry &entry)
    {
        Side oracle;
        if (!oracle.initialize(entry.code, false))
        {
            t.Fail("VU1 fixtures should initialize");
            return false;
        }
        const auto program = ps2_vu_static::find(oracle.mem.getVU1Code(), PS2_VU1_CODE_SIZE, entry.pc,
                                                 oracle.mem.getVU1CodeGeneration());
        if (!program.run)
            return false;
        Side native;
        if (!native.initialize(entry.code, true))
        {
            t.Fail("VU1 fixtures should initialize");
            return false;
        }
        const std::vector<uint8_t> data = initialData();
        VU1State state = initialState();
        state.pc = entry.pc;
        uint32_t workingClip = state.clip;
        native.reset(state, data);
        const int rounding = std::fegetround();
        std::fesetround(FE_TOWARDZERO);
        const bool ended = ps2_vu_static::run(program, state, workingClip, native.mem.getVU1Data(), &native.mem);
        std::fesetround(rounding);
        if (!ended)
        {
            // This one stops with a division under way and then reads Q
            // before it would be ready: see ps2_vu1_static.h.
            if (entry.name == "a2e897f9b008c931" && entry.pc == 0x658u)
                return false;
            const uint32_t from = state.pc;
            state.clip = workingClip;
            native.vu.state() = state;
            native.vu.setCompiledExecutionEnabled(false);
            native.start(from, kWideBudget);
            state = native.vu.state();
        }
        oracle.reset(initialState(), data);
        oracle.start(entry.pc, kWideBudget);

        const VU1State &expected = oracle.vu.state();
        native.vu.state() = expected;
        VU1State &result = native.vu.state();
        std::memcpy(result.vf, state.vf, sizeof(state.vf));
        std::memcpy(result.vi, state.vi, sizeof(state.vi));
        std::memcpy(result.acc, state.acc, sizeof(state.acc));
        result.q = state.q;
        result.p = state.p;
        result.i = state.i;
        result.clip = state.clip;
        result.pc = state.pc;
        matches(t, native, oracle, describe(entry, kWideBudget, oracle) + ": with static timing");
        return true;
    }
}

void register_ps2_vu1_program_tests()
{
    MiniTest::Case("PS2VU1Programs", [](TestCase &tc)
    {
        tc.Run("compiled routines match the interpreter on authored programs", [](TestCase &t)
        {
            std::string error;
            const auto entries = loadEntries(error);
            t.IsTrue(error.empty(), error);
            const bool require = std::getenv("PS2_VU_REQUIRE_PROGRAMS") != nullptr;
            if (require)
                t.IsTrue(!entries.empty(), "PS2_VU_PROGRAM_FIXTURES names the compiled programs");
            const auto mode = ps2_vu_static::mode();
            ps2_vu_static::setMode(ps2_vu_static::Mode::Off);
            for (const auto &entry : entries)
                checkEntry(t, entry, require);
            ps2_vu_static::setMode(mode);
        });

        tc.Run("programs with static timing match the interpreter", [](TestCase &t)
        {
            std::string error;
            const auto entries = loadEntries(error);
            t.IsTrue(error.empty(), error);
            uint32_t checked = 0u;
            for (const auto &entry : entries)
                checked += checkStaticEntry(t, entry) ? 1u : 0u;
            if (std::getenv("PS2_VU_REQUIRE_PROGRAMS") && ps2_vu_static::available())
            {
                std::printf("    %u of %zu entries ran with static timing\n", checked, entries.size());
                t.IsTrue(checked != 0u, "some entries run with static timing");
            }
        });

        tc.Run("programs that repeat those of the picture before leave the same", [](TestCase &t)
        {
            std::string error;
            const auto entries = loadEntries(error);
            t.IsTrue(error.empty(), error);
            constexpr uint32_t kMatrix = 0u;
            ps2_vu_static::setStillMatrix(kMatrix);
            uint32_t tried = 0u;
            const uint64_t repeatedBefore = ps2_vu_static::stillRuns();
            for (const auto &entry : entries)
            {
                Side side;
                if (!side.initialize(entry.code, true))
                {
                    t.Fail("VU1 fixtures should initialize");
                    return;
                }
                const auto program = ps2_vu_static::find(side.mem.getVU1Code(), PS2_VU1_CODE_SIZE, entry.pc,
                                                         side.mem.getVU1CodeGeneration());
                if (!program.run || !program.tracked)
                    continue;
                ++tried;
                auto plain = program;
                plain.tracked = nullptr;
                // Three matrices, each for enough pictures that the runs are kept.
                // In the last ones of each, a register or a word of memory changes.
                for (uint32_t picture = 0u; picture < 3u * 20u; ++picture)
                {
                    const uint32_t round = picture / 20u, late = picture % 20u >= 16u ? picture % 20u - 15u : 0u;
                    std::vector<uint8_t> data = initialData();
                    data[kMatrix * 16u] ^= round;
                    if (round == 1u && late != 0u)
                        data[((late + entry.pc) * 1237u * 16u + 64u) % PS2_VU1_DATA_SIZE] ^= 1u;
                    VU1State states[2] = {initialState(), initialState()};
                    // One that few programs read.
                    states[0].vf[29][3] = states[1].vf[29][3] = static_cast<float>(round == 0u ? late / 2u : 0u);
                    uint32_t clips[2] = {states[0].clip, states[1].clip};
                    std::vector<uint8_t> left[2];
                    decltype(side.packets) packets[2];
                    bool ended[2];
                    ps2_vu_static::nextPicture();
                    for (int which = 0; which < 2; ++which)
                    {
                        states[which].pc = entry.pc;
                        side.reset(states[which], data);
                        const int rounding = std::fegetround();
                        std::fesetround(FE_TOWARDZERO);
                        ended[which] = ps2_vu_static::run(which == 0 ? plain : program, states[which], clips[which],
                                                          side.mem.getVU1Data(), &side.mem);
                        std::fesetround(rounding);
                        left[which].assign(side.mem.getVU1Data(), side.mem.getVU1Data() + PS2_VU1_DATA_SIZE);
                        packets[which] = side.packets;
                    }
                    t.IsTrue(ended[0] == ended[1] && std::memcmp(&states[0], &states[1], sizeof(VU1State)) == 0 &&
                                 clips[0] == clips[1] && left[0] == left[1] && packets[0] == packets[1],
                             entry.name + " from " + std::to_string(entry.pc) + ", picture " + std::to_string(picture));
                }
            }
            ps2_vu_static::nextPicture();
            ps2_vu_static::setStillMatrix(~0u);
            if (tried != 0u)
                t.IsTrue(ps2_vu_static::stillRuns() != repeatedBefore, "some were not run again");
            if (std::getenv("PS2_VU_REQUIRE_PROGRAMS"))
                std::printf("    %u entries, %llu runs repeated\n", tried,
                            static_cast<unsigned long long>(ps2_vu_static::stillRuns() - repeatedBefore));
        });

        tc.Run("VU0 runs programs with static timing that leave its memory alone", [](TestCase &t)
        {
            std::string error;
            const auto entries = loadEntries(error);
            t.IsTrue(error.empty(), error);
            const auto mode = ps2_vu_static::mode();
            uint32_t checked = 0u, generation = 0u;
            for (const auto &entry : entries)
            {
                // Memory accesses are compiled for the 16 KiB of VU1.
                if (entry.pc >= PS2_VU0_CODE_SIZE ||
                    !ps2_vu_static::find(entry.code.data(), PS2_VU0_CODE_SIZE, entry.pc, ++generation).run)
                    continue;
                ++checked;
                R5900Context results[2]{};
                for (const bool compiled : {false, true})
                {
                    PS2Runtime runtime;
                    t.IsTrue(runtime.memory().initialize() && runtime.syncCoreSubsystems(), "the runtime initializes");
                    std::memcpy(runtime.memory().getVU0Code(), entry.code.data(), PS2_VU0_CODE_SIZE);
                    R5900Context &ctx = results[compiled ? 1 : 0];
                    const VU1State initial = initialState();
                    for (int reg = 0; reg < 32; ++reg)
                        ctx.vu0_vf[reg] = _mm_loadu_ps(initial.vf[reg]);
                    ps2_vu_static::setMode(compiled ? ps2_vu_static::Mode::On : ps2_vu_static::Mode::Off);
                    const int rounding = std::fegetround();
                    runtime.executeVU0Microprogram(runtime.memory().getRDRAM(), &ctx, entry.pc);
                    t.Equals(std::fegetround(), rounding, "the caller keeps its rounding mode");
                }
                const auto same = [](const auto &a, const auto &b) { return std::memcmp(&a, &b, sizeof(a)) == 0; };
                t.IsTrue(same(results[0].vu0_vf, results[1].vu0_vf), entry.name + ": VF registers match");
                t.IsTrue(same(results[0].vi, results[1].vi), entry.name + ": VI registers match");
                t.IsTrue(same(results[0].vu0_acc, results[1].vu0_acc) && same(results[0].vu0_q, results[1].vu0_q) &&
                             same(results[0].vu0_i, results[1].vu0_i) &&
                             results[0].vu0_clip_flags == results[1].vu0_clip_flags &&
                             results[0].vu0_pc == results[1].vu0_pc,
                         entry.name + ": ACC, Q, I, CLIP and the PC match");
            }
            ps2_vu_static::setMode(mode);
            if (std::getenv("PS2_VU_REQUIRE_PROGRAMS") && ps2_vu_static::available())
                t.Equals(checked, 1u, "only the program without memory accesses runs compiled");
        });

        tc.Run("a recording notes where register jumps land", [](TestCase &t)
        {
            // The target comes from VU memory, so only running the code finds it.
            constexpr uint32_t kLowerNop = 0x8000033Cu;
            constexpr uint32_t kUpperNop = 0x000002FFu;
            constexpr uint32_t kEBit = 0x40000000u;
            std::vector<uint8_t> code(PS2_VU1_CODE_SIZE, 0u);
            const auto pair = [&code](uint32_t pc, uint32_t lower, uint32_t upper)
            {
                std::memcpy(&code[pc], &lower, sizeof(lower));
                std::memcpy(&code[pc + 4u], &upper, sizeof(upper));
            };
            for (uint32_t pc = 0u; pc < 0x210u; pc += 8u)
                pair(pc, kLowerNop, kUpperNop);
            pair(0x000u, 0x09010010u, kUpperNop); // ILW.x vi1, 0x10(vi0)
            pair(0x028u, 0x48000800u, kUpperNop); // JR vi1
            pair(0x200u, kLowerNop, kUpperNop | kEBit);
            std::vector<uint8_t> data = initialData();
            const uint32_t target = 0x200u / 8u;
            std::memcpy(&data[0x10u * 16u], &target, sizeof(target));

            const std::filesystem::path directory =
                std::filesystem::temp_directory_path() / "ps2x-vu-jump-recording";
            std::filesystem::remove_all(directory);
            ps2_vu_program::setProfileDirectory(directory.string());
            Side side;
            t.IsTrue(side.initialize(code, true), "memory initializes");
            side.reset(initialState(), data);
            side.start(0u, kWideBudget);
            ps2_vu_program::setProfileDirectory({});

            std::ifstream entries(directory / "entries.txt");
            std::string hash;
            std::string pc;
            bool recorded = false;
            while (entries >> hash >> pc)
                recorded = recorded || pc == "200";
            t.IsTrue(recorded, "the jump target 0x200 is saved as an entry");
            entries.close(); // Windows will not delete a file that is still open
            std::filesystem::remove_all(directory);
        });
    });
}
