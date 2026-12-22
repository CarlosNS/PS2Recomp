#include "MiniTest.h"
#include "ps2_runtime.h"
#include "runtime/ee_scheduler.h"
#include "runtime/ps2_save_state.h"
#include "Kernel/Stubs/CD.h"
#include "../../ps2xIOP/src/lle/spu2.h"

#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <random>
#include <string>
#include <vector>

namespace
{
    namespace save = ps2x::save;

    template <typename Function>
    std::string errorOf(Function &&function)
    {
        try
        {
            function();
        }
        catch (const save::Error &error)
        {
            return error.what();
        }
        return {};
    }

    std::vector<uint8_t> randomBytes(size_t size, uint32_t seed)
    {
        std::mt19937 random(seed);
        std::vector<uint8_t> bytes(size);
        for (uint8_t &byte : bytes)
            byte = static_cast<uint8_t>(random());
        return bytes;
    }

    std::vector<uint8_t> readFile(const std::filesystem::path &path)
    {
        std::ifstream file(path, std::ios::binary);
        return {std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>()};
    }

    void writeFile(const std::filesystem::path &path, const std::vector<uint8_t> &bytes)
    {
        std::ofstream file(path, std::ios::binary | std::ios::trunc);
        file.write(reinterpret_cast<const char *>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    }

    // A guest program of two threads that keeps everything it knows in its
    // registers and in guest memory, as a game does. The main one wakes the
    // other at every vblank, from inside a function it called; each writes
    // down what it does and when.
    constexpr uint32_t kMain = 0x00170000u, kMainLoop = 0x00170010u, kMainReturn = 0x00170020u, kTick = 0x00170100u,
                       kTickEnd = 0x00170110u, kWorker = 0x00170200u, kWorkerWoken = 0x00170210u,
                       kHandler = 0x00170300u;
    constexpr uint32_t kLog = 0x00200000u; // count, then the entries
    constexpr uint32_t kScratchpad = 0x70000000u;
    constexpr uint32_t kTicks = 12u;
    constexpr int kS0 = 16, kS1 = 17, kS2 = 18, kRa = 31;

    void set(R5900Context *ctx, int reg, uint32_t value) { ctx->r[reg] = _mm_set_epi64x(0, static_cast<int64_t>(value)); }

    void note(uint8_t *rdram, uint32_t what, uint32_t value, PS2Runtime *runtime)
    {
        uint32_t count = 0u;
        std::memcpy(&count, rdram + kLog, 4u);
        const uint32_t entry[4] = {what, value, static_cast<uint32_t>(runtime->eeScheduler().currentVSyncTick()), count};
        std::memcpy(rdram + kLog + 16u + count * 16u, entry, 16u);
        std::memcpy(rdram + kLog, &++count, 4u);
    }

    void guestMain(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime)
    {
        EeScheduler &ee = runtime->eeScheduler();
        const int semaphore = ee.createSemaphore(0, 8, 0u, 0u);
        const int worker = ee.createThread(EeThreadCreateParams{0, kWorker, 0x20000u, 0x800u, 0, 40, 0});
        ee.startThread(worker, static_cast<uint32_t>(semaphore), *ctx, false);
        ee.addIrqHandler(false, 2u, kHandler, true, 0x55u, 0u, 0u);
        note(rdram, 1u, static_cast<uint32_t>(semaphore), runtime);
        set(ctx, kS0, 0u);
        set(ctx, kS1, static_cast<uint32_t>(semaphore));
        ctx->pc = kMainLoop;
    }

    void guestTick(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime)
    {
        EeScheduler &ee = runtime->eeScheduler();
        ctx->pc = kTickEnd;
        ee.waitVSync(ee.currentVSyncTick());
    }

    void guestTickEnd(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime)
    {
        note(rdram, 2u, getRegU32(ctx, kS0), runtime);
        ctx->pc = getRegU32(ctx, kRa);
    }

    void guestMainLoop(uint8_t *, R5900Context *ctx, PS2Runtime *runtime)
    {
        if (getRegU32(ctx, kS0) == kTicks)
        {
            ctx->pc = 0u;
            runtime->requestStop();
            return;
        }
        set(ctx, kRa, kMainReturn);
        ctx->pc = kTick;
    }

    void guestMainReturn(uint8_t *, R5900Context *ctx, PS2Runtime *runtime)
    {
        set(ctx, kS0, getRegU32(ctx, kS0) + 1u);
        ctx->pc = kMainLoop;
        runtime->eeScheduler().signalSemaphore(static_cast<int>(getRegU32(ctx, kS1)), false);
    }

    void guestWorker(uint8_t *, R5900Context *ctx, PS2Runtime *runtime)
    {
        set(ctx, kS2, getRegU32(ctx, 4));
        ctx->pc = kWorkerWoken;
        runtime->eeScheduler().waitSemaphore(static_cast<int>(getRegU32(ctx, 4)));
    }

    void guestWorkerWoken(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime)
    {
        PS2Memory &memory = runtime->memory();
        const uint32_t times = memory.read32(kScratchpad) + 1u;
        memory.write32(kScratchpad, times);
        note(rdram, 3u, times, runtime);
        set(ctx, 4, getRegU32(ctx, kS2));
        ctx->pc = kWorker;
    }

    void guestHandler(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime)
    {
        note(rdram, 4u, getRegU32(ctx, 5), runtime);
        ctx->pc = 0u;
    }

    struct Console
    {
        std::unique_ptr<PS2Runtime> runtime = std::make_unique<PS2Runtime>();
        bool ready = false;

        Console()
        {
            ps2_stubs::resetCdStubState(); // other tests leave files of theirs
            PS2Memory &memory = runtime->memory();
            ready = memory.initialize();
            runtime->gs().init(memory.getGSVRAM(), PS2_GS_VRAM_SIZE, &memory.gs());
            runtime->registerFunction(kMain, guestMain);
            runtime->registerFunction(kMainLoop, guestMainLoop);
            runtime->registerFunction(kMainReturn, guestMainReturn);
            runtime->registerFunction(kTick, guestTick);
            runtime->registerFunction(kTickEnd, guestTickEnd);
            runtime->registerFunction(kWorker, guestWorker);
            runtime->registerFunction(kWorkerWoken, guestWorkerWoken);
            runtime->registerFunction(kHandler, guestHandler);
            runtime->cpu().pc = kMain;
        }

        void run()
        {
            runtime->eeScheduler().setHostSpeed(0.0);
            runtime->eeScheduler().reset(runtime->memory().getRDRAM(), runtime->cpu());
            runtime->eeScheduler().run();
        }

        std::vector<uint8_t> vram() const
        {
            const uint8_t *data = runtime->memory().getGSVRAM();
            return {data, data + PS2_GS_VRAM_SIZE};
        }

        std::vector<uint32_t> log() const
        {
            const uint8_t *data = runtime->memory().getRDRAM() + kLog;
            uint32_t count = 0u;
            std::memcpy(&count, data, 4u);
            std::vector<uint32_t> entries(size_t{count} * 4u);
            std::memcpy(entries.data(), data + 16u, entries.size() * 4u);
            return entries;
        }

        // A picture over all of the graphics memory, through the GIF, the
        // last thing before it a drawing environment to find again.
        void draw(const std::vector<uint8_t> &picture)
        {
            const auto registers = [&](std::initializer_list<std::pair<uint64_t, uint64_t>> writes) {
                std::vector<uint64_t> packet = {writes.size() | 0x8000u | (uint64_t{1u} << 60), 0xEu};
                for (const auto &[reg, value] : writes)
                    packet.insert(packet.end(), {value, reg});
                runtime->gs().processGIFPacket(reinterpret_cast<const uint8_t *>(packet.data()),
                                               static_cast<uint32_t>(packet.size() * 8u));
            };
            registers({{0x50u, uint64_t{16u} << 48}, {0x51u, 0u}, {0x52u, 1024u | (uint64_t{1024u} << 32)}, {0x53u, 0u}});
            constexpr size_t kPart = 0x4000u * 16u;
            for (size_t offset = 0; offset < picture.size(); offset += kPart)
            {
                std::vector<uint8_t> packet(16u + kPart);
                const uint64_t tag = (kPart / 16u) | 0x8000u | (uint64_t{2u} << 58);
                std::memcpy(packet.data(), &tag, 8u);
                std::memcpy(packet.data() + 16u, picture.data() + offset, kPart);
                runtime->gs().processGIFPacket(packet.data(), static_cast<uint32_t>(packet.size()));
            }
            registers({{0x4Cu, 0x000A0046u}, {0x40u, 0x01BF0000027F0000ull}, {0x18u, 0x0000700000006C00ull}});
        }
    };

    struct TemporaryFile
    {
        std::filesystem::path path;
        explicit TemporaryFile(const char *name) : path(std::filesystem::temp_directory_path() / name) { remove(); }
        ~TemporaryFile() { remove(); }
        void remove() const
        {
            std::error_code ignored;
            std::filesystem::remove(path, ignored);
        }
    };

    struct NoDma final : ps2x::iop::lle::Spu2Host
    {
        bool fetchAutoDma(int, uint16_t *) override { return false; }
        void raiseSpuInterrupt() override {}
    };
}

void register_ps2_save_state_tests()
{
    MiniTest::Case("PS2SaveState", [](TestCase &tc)
    {
        tc.Run("the archive gives back what it was given", [](TestCase &t)
        {
            struct Plain
            {
                int a = 0;
                double b = 0.0;
            };
            enum class Kind : uint8_t { One = 1, Two };
            std::vector<uint8_t> bytes;
            bool flag = true;
            Kind kind = Kind::Two;
            std::string text = "héroe";
            std::vector<uint32_t> numbers = {1u, 2u, 0xFFFFFFFFu};
            std::deque<int> queue = {-1, 7};
            std::map<int, std::string> names = {{3, "tres"}, {1, "uno"}};
            std::unordered_map<uint32_t, Plain> plain = {{9u, {4, 0.5}}};
            std::atomic<uint64_t> atomic{0x123456789ABCull};
            save::Archive writer(bytes);
            writer(flag, kind, text, numbers, queue, names, plain, atomic);

            bool flag2 = false;
            Kind kind2 = Kind::One;
            std::string text2;
            std::vector<uint32_t> numbers2 = {5u};
            std::deque<int> queue2 = {5, 5, 5};
            std::map<int, std::string> names2 = {{8, "ocho"}};
            std::unordered_map<uint32_t, Plain> plain2 = {{1u, {}}};
            std::atomic<uint64_t> atomic2{0u};
            save::Archive reader(bytes.data(), bytes.size());
            reader(flag2, kind2, text2, numbers2, queue2, names2, plain2, atomic2);
            t.IsTrue(flag2 && kind2 == kind && text2 == text && numbers2 == numbers, "scalars, text and vectors");
            t.IsTrue(queue2 == queue && names2 == names, "containers are replaced, not added to");
            t.IsTrue(plain2.size() == 1u && plain2[9u].a == 4 && plain2[9u].b == 0.5, "structures");
            t.IsTrue(atomic2.load() == atomic.load() && reader.remaining() == 0u, "nothing is left over");
            for (size_t size = 0; size < bytes.size(); ++size)
            {
                save::Archive cut(bytes.data(), size);
                if (errorOf([&] { cut(flag2, kind2, text2, numbers2, queue2, names2, plain2, atomic2); }).empty())
                    t.Fail("data cut short is refused");
            }
        });

        tc.Run("compression gives back every byte and refuses damaged data", [](TestCase &t)
        {
            std::vector<std::vector<uint8_t>> inputs = {{}, {1u}, std::vector<uint8_t>(12u, 7u), std::vector<uint8_t>(13u, 7u),
                                                        std::vector<uint8_t>(300000u, 0u), randomBytes(100000u, 1u)};
            for (uint32_t size = 1u; size < 40u; ++size)
                inputs.push_back(randomBytes(size, size));
            // Runs, repeats at a distance and noise, as memory has them.
            std::vector<uint8_t> mixed;
            std::mt19937 random(5u);
            while (mixed.size() < 400000u)
            {
                const uint32_t length = 1u + random() % 700u;
                switch (random() % 3u)
                {
                case 0u: mixed.insert(mixed.end(), length, static_cast<uint8_t>(random())); break;
                case 1u:
                {
                    const auto noise = randomBytes(length, random());
                    mixed.insert(mixed.end(), noise.begin(), noise.end());
                    break;
                }
                default:
                    if (const size_t distance = 1u + random() % 70000u; distance <= mixed.size())
                        for (uint32_t i = 0; i < length; ++i)
                            mixed.push_back(mixed[mixed.size() - distance]);
                }
            }
            inputs.push_back(mixed);
            for (const auto &input : inputs)
            {
                const std::vector<uint8_t> packed = save::compress(input.data(), input.size());
                std::vector<uint8_t> output(input.size());
                t.IsTrue(errorOf([&] { save::decompress(packed.data(), packed.size(), output.data(), output.size()); }).empty(),
                         "what was compressed can be read");
                t.IsTrue(output == input, "the bytes are the same");
            }
            std::vector<uint8_t> packed = save::compress(mixed.data(), mixed.size());
            t.IsTrue(packed.size() < mixed.size() * 3u / 4u, "repeated data takes less");

            // Any damage either shows or gives wrong bytes in place: it must
            // never reach outside (the sanitizer builds check that).
            std::vector<uint8_t> output(mixed.size());
            for (uint32_t round = 0; round < 300u; ++round)
            {
                std::vector<uint8_t> damaged = packed;
                damaged[random() % damaged.size()] = static_cast<uint8_t>(random());
                errorOf([&] { save::decompress(damaged.data(), damaged.size(), output.data(), output.size()); });
                const size_t cut = random() % packed.size();
                t.IsTrue(!errorOf([&] { save::decompress(packed.data(), cut, output.data(), output.size()); }).empty(),
                         "data cut short is refused");
            }
        });

        tc.Run("a damaged, cut or foreign file is refused", [](TestCase &t)
        {
            save::Contents contents{0x1234u, true, 77u, 88u, {{"one", 3u, std::vector<uint8_t>(5000u, 9u)}, {"two", 1u, randomBytes(3000u, 2u)}, {"empty", 1u, {}}}};
            const std::vector<uint8_t> file = save::pack(contents);
            const save::Contents back = save::unpack(file);
            t.IsTrue(back.gameCrc == 0x1234u && back.pal && back.vsync == 77u && back.unixTime == 88u, "the header comes back");
            t.IsTrue(back.blocks.size() == 3u && back.blocks[0].name == "one" && back.blocks[0].version == 3u, "with its list");
            t.IsTrue(back.blocks[0].data == contents.blocks[0].data && back.blocks[1].data == contents.blocks[1].data, "and the data");
            for (size_t position = 0; position < file.size(); ++position)
            {
                std::vector<uint8_t> damaged = file;
                damaged[position] ^= 0x10u;
                if (errorOf([&] { save::unpack(damaged); }).empty())
                    t.Fail("one changed bit is noticed (" + std::to_string(position) + ")");
            }
            for (size_t size = 0; size < file.size(); size += 7u)
                if (errorOf([&] { save::unpack({file.begin(), file.begin() + static_cast<std::ptrdiff_t>(size)}); }).empty())
                    t.Fail("a file cut short is refused (" + std::to_string(size) + ")");
        });

        tc.Run("a loaded game goes on exactly as if it had never stopped", [](TestCase &t)
        {
            const std::vector<uint8_t> picture = randomBytes(PS2_GS_VRAM_SIZE, 3u);
            TemporaryFile file("ps2x_save_state_test.sav"), second("ps2x_save_state_test2.sav");
            std::vector<uint8_t> memory, vram;
            std::vector<uint32_t> log;
            GSDebugSnapshot gs{};
            {
                Console console;
                t.IsTrue(console.ready, "the console starts");
                console.draw(picture);
                console.runtime->memory().vif1_regs.row[2] = 0xABCDu;
                console.runtime->memory().getVU1Data()[100] = 0x5Au;
                save::requestAtVSync(5u, file.path.string());
                console.run();
                save::finish();
                log = console.log();
                const uint8_t *ram = console.runtime->memory().getRDRAM();
                memory.assign(ram, ram + PS2_RAM_SIZE);
                vram = console.vram();
                gs = console.runtime->gs().getDebugSnapshot();
            }
            t.IsTrue(std::filesystem::exists(file.path), "the state is written");
            t.IsTrue(std::filesystem::file_size(file.path) < 8u << 20, "and small for a mostly empty memory");
            save::Summary summary;
            t.IsTrue(save::readSummary(file.path.string(), summary) && summary.vsync == 5u && summary.unixTime != 0u,
                     "its start says when it was saved");
            t.IsTrue(!save::readSummary("/nonexistent/never.sav", summary), "a missing file has no summary");
            size_t ticks = 0u, wakes = 0u;
            for (size_t i = 0; i < log.size(); i += 4u)
            {
                ticks += log[i] == 2u;
                wakes += log[i] == 3u;
            }
            t.IsTrue(ticks == kTicks && wakes >= kTicks - 1u, "both threads ran at every vblank");
            t.IsTrue(vram != std::vector<uint8_t>(vram.size(), 0u), "the picture is in the graphics memory");

            Console console;
            std::string error;
            t.IsTrue(save::canLoad(*console.runtime, file.path.string(), error), "the state can be loaded: " + error);
            t.IsTrue(save::loadAtStart(*console.runtime, file.path.string(), error), "the state is accepted: " + error);
            t.IsTrue(save::loadedVSync() == 5u, "and its time is known");
            save::requestAtVSync(8u, second.path.string());
            console.run();
            save::finish();
            t.IsTrue(console.log() == log, "every thread did the same at the same time");
            t.IsTrue(std::memcmp(console.runtime->memory().getRDRAM(), memory.data(), memory.size()) == 0, "the memory ends the same");
            t.IsTrue(console.vram() == vram, "the graphics memory is the same");
            t.Equals(console.runtime->memory().vif1_regs.row[2], 0xABCDu, "so are the hardware registers");
            t.Equals(static_cast<uint32_t>(console.runtime->memory().getVU1Data()[100]), 0x5Au, "and the vector unit's memory");
            const GSDebugSnapshot loaded = console.runtime->gs().getDebugSnapshot();
            t.IsTrue(std::memcmp(&loaded.ctx[0].frame, &gs.ctx[0].frame, sizeof(GSFrameReg)) == 0 &&
                         std::memcmp(&loaded.ctx[0].scissor, &gs.ctx[0].scissor, sizeof(GSScissorReg)) == 0 && gs.ctx[0].frame.fbp == 0x46u,
                     "and the drawing environment");
            t.IsTrue(std::filesystem::exists(second.path), "a loaded game can be saved again");
        });

        tc.Run("a state of another game or version is refused before starting", [](TestCase &t)
        {
            TemporaryFile file("ps2x_save_state_refused.sav");
            {
                Console console;
                save::requestAtVSync(2u, file.path.string());
                console.run();
                save::finish();
            }
            const save::Contents good = save::unpack(readFile(file.path));
            Console console;
            const auto refused = [&](const save::Contents &contents) {
                writeFile(file.path, save::pack(contents));
                std::string error;
                return !save::loadAtStart(*console.runtime, file.path.string(), error) && !error.empty();
            };
            save::Contents contents = good;
            contents.gameCrc ^= 1u;
            t.IsTrue(refused(contents), "another game");
            contents = good;
            contents.pal = !contents.pal;
            t.IsTrue(refused(contents), "another video mode");
            contents = good;
            ++contents.blocks.front().version;
            t.IsTrue(refused(contents), "a block of another version");
            contents = good;
            contents.blocks.pop_back();
            t.IsTrue(refused(contents), "a missing block");
            contents = good;
            contents.blocks.push_back({"unknown", 1u, {}});
            t.IsTrue(refused(contents), "an unknown block");
            std::string error;
            t.IsTrue(!save::loadAtStart(*console.runtime, "/nonexistent/file.sav", error) && !error.empty(), "no file at all");
        });

        tc.Run("a request the game ends before is answered", [](TestCase &t)
        {
            save::Result result;
            result.ok = true;
            save::request("/nonexistent/never.sav", [&](const save::Result &value) { result = value; });
            save::finish();
            t.IsTrue(!result.ok && !result.error.empty(), "with an error");
        });

        tc.Run("the sound chip goes on with the same samples", [](TestCase &t)
        {
            using ps2x::iop::lle::Spu2;
            NoDma host;
            Spu2 spu(host);
            // A looping voice of noise at an odd pitch, with an envelope.
            uint8_t blocks[16u * 8u];
            for (uint32_t i = 0; i < sizeof(blocks); ++i)
                blocks[i] = static_cast<uint8_t>(i * 37u + 11u);
            for (uint32_t block = 0; block < 8u; ++block)
            {
                blocks[block * 16u] = 0x14u;
                blocks[block * 16u + 1u] = block == 0u ? 4u : block == 7u ? 3u : 0u;
            }
            std::vector<uint8_t> bytes;
            {
                spu.write(0x1A8u, 0u);
                spu.write(0x1AAu, 0x2800u);
                for (uint32_t i = 0; i < sizeof(blocks); i += 2u)
                    spu.write(0x1ACu, static_cast<uint16_t>(blocks[i] | (blocks[i + 1u] << 8)));
                spu.write(0x000u, 0x3FFFu);
                spu.write(0x002u, 0x3FFFu);
                spu.write(0x004u, 0x0B21u);
                spu.write(0x006u, 0x20FFu);
                spu.write(0x008u, 0x1FC0u);
                spu.write(0x1C0u, 0u);
                spu.write(0x1C2u, 0x2800u);
                spu.write(0x188u, 1u);
                spu.write(0x18Au, 0u);
                spu.write(0x198u, 0xC00u);
                spu.write(0x760u, 0x3FFFu);
                spu.write(0x762u, 0x3FFFu);
                spu.write(0x400u + 0x198u, 0x00Cu);
                spu.write(0x788u, 0x3FFFu);
                spu.write(0x78Au, 0x3FFFu);
                spu.write(0x790u, 0x7FFFu);
                spu.write(0x792u, 0x7FFFu);
                spu.write(0x19Au, 0xC000u);
                spu.write(0x400u + 0x19Au, 0xC000u);
                spu.write(0x1A0u, 1u);
            }
            int16_t left = 0, right = 0;
            for (int i = 0; i < 1000; ++i)
                spu.tick(left, right);
            save::Archive writer(bytes);
            writer(spu);
            Spu2 loaded(host);
            save::Archive reader(bytes.data(), bytes.size());
            reader(loaded);
            t.Equals(reader.remaining(), size_t{0}, "the whole chip is read");
            bool same = true, sound = false;
            for (int i = 0; i < 20000; ++i)
            {
                int16_t left2 = 0, right2 = 0;
                spu.tick(left, right);
                loaded.tick(left2, right2);
                same = same && left == left2 && right == right2;
                sound = sound || left != 0;
            }
            t.IsTrue(sound, "the voice sounds");
            t.IsTrue(same, "both chips play the same");
        });
    });
}
