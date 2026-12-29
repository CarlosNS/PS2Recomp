#include "runtime/ps2_save_state.h"

#include "ps2_iop_host.h"
#include "ps2_iop_transport.h"
#include "ps2_runtime.h"
#include "ps2x/iop/iop_subsystem.h"
#include "runtime/ee_scheduler.h"
#include "runtime/gs/gs_frontend.h"
#include "runtime/gs/ps2_gs_psmct32.h"
#include "runtime/ps2_memory.h"
#include "runtime/ps2_native_iop.h"
#include "runtime/video_mode.h"

#include <chrono>
#include <cstdio>
#include <deque>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <optional>
#include <thread>
#include <utility>

static void serialize(ps2x::save::Archive &ar, EeSemaphore &item)
{
    ar(item.id, item.count, item.maxCount, item.initCount, item.attr, item.option, item.waiters);
}

static void serialize(ps2x::save::Archive &ar, EeEventFlag &item)
{
    ar(item.id, item.attr, item.option, item.initBits, item.bits, item.waiters);
}

namespace ps2x::save
{
    std::atomic<uint64_t> g_dueVSync{std::numeric_limits<uint64_t>::max()};

    namespace
    {
        using Clock = std::chrono::steady_clock;
        constexpr uint64_t kNever = std::numeric_limits<uint64_t>::max();
        // How long a request waits for a moment the state can be saved at.
        constexpr uint64_t kPatienceVBlanks = 250u;

        struct SectionEntry
        {
            const char *name;
            uint32_t version;
            Section::Serialize serialize;
            Section::Busy busy;
        };

        std::vector<SectionEntry> &sections()
        {
            static std::vector<SectionEntry> list;
            return list;
        }

        struct Request
        {
            std::string path;
            std::function<void(const Result &)> done;
            uint64_t atVSync = 0u;
            Clock::time_point since = Clock::now(); // when it became due
            bool seen = false;
            uint64_t giveUpAt = kNever;
            std::string busy; // the last reason it could not be served
        };

        std::mutex g_mutex; // the three below
        std::vector<Request> g_requests;
        std::vector<std::thread> g_writers;
        std::optional<Contents> g_pendingLoad;
        std::vector<uint8_t> g_spare; // room for the main memory, already mapped
        std::atomic<uint64_t> g_loadedVSync{0u};

        // Mapping this much new memory takes a handheld about as long as
        // copying the game's into it, so it is done before the game stops.
        void prepareSpare()
        {
            {
                std::lock_guard lock(g_mutex);
                if (g_spare.capacity() != 0u)
                    return;
            }
            std::vector<uint8_t> room(PS2_RAM_SIZE + (4u << 20));
            room.clear();
            std::lock_guard lock(g_mutex);
            g_spare = std::move(room);
        }

        std::vector<uint8_t> takeSpare()
        {
            std::lock_guard lock(g_mutex);
            return std::exchange(g_spare, {});
        }

        double milliseconds(Clock::time_point from, Clock::time_point to)
        {
            return std::chrono::duration<double, std::milli>(to - from).count();
        }

        void updateDue() // under g_mutex
        {
            uint64_t due = kNever;
            for (const Request &request : g_requests)
                due = std::min(due, request.atVSync);
            g_dueVSync.store(due, std::memory_order_relaxed);
        }

        void answer(Request &request, const Result &result)
        {
            if (result.ok)
                std::fprintf(stderr,
                             "[save] vblank %llu -> %s: %.1f MB, game stopped %.0f ms, %.0f ms in all, waited %.0f ms for a moment to save\n",
                             static_cast<unsigned long long>(result.vsync), result.path.c_str(), result.bytes / 1e6,
                             result.gameStoppedMs, result.totalMs, result.waitedMs);
            else
                std::fprintf(stderr, "[save] could not save %s: %s\n", result.path.c_str(), result.error.c_str());
            if (request.done)
                request.done(result);
        }

        uint32_t gameChecksum()
        {
            std::ifstream file(PS2Runtime::getIoPaths().elfPath, std::ios::binary);
            const std::vector<uint8_t> bytes{std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>()};
            return bytes.empty() ? 0u : checksum(bytes.data(), bytes.size());
        }

        // Beside the old file first, so that a crash or a full disk while
        // writing leaves the old one whole.
        void writeFile(const std::string &path, const std::vector<uint8_t> &bytes)
        {
            const std::filesystem::path target(path);
            if (target.has_parent_path())
            {
                std::error_code ignored;
                std::filesystem::create_directories(target.parent_path(), ignored);
            }
            const std::filesystem::path temporary(path + ".tmp");
            {
                std::ofstream file(temporary, std::ios::binary | std::ios::trunc);
                file.write(reinterpret_cast<const char *>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
                file.close();
                if (!file)
                {
                    std::error_code ignored;
                    std::filesystem::remove(temporary, ignored);
                    throw Error("could not write the file");
                }
            }
            std::error_code error;
            std::filesystem::rename(temporary, target, error);
            if (error)
                throw Error("could not write the file: " + error.message());
        }
    }

    Section::Section(const char *name, uint32_t version, Serialize serialize, Busy busy)
    {
        sections().push_back({name, version, serialize, busy});
    }

    // The private state of the runtime's classes.
    struct Access
    {
        // ------------------------------------------------------------ busy?

        // Why the state cannot be saved now, or nullptr.
        static const char *busy(PS2Runtime &runtime, EeScheduler &ee)
        {
            for (const auto &[id, thread] : ee.m_threads)
            {
                if (thread.wait.completion || thread.resumeCompletion)
                    return "a thread is waiting for the disc or a movie";
                for (const GuestInvocation &invocation : thread.invocations)
                    if (invocation.onComplete)
                        return "a callback of the game is running";
            }
            for (const GuestInvocation &invocation : ee.m_pendingInvocations)
                if (invocation.onComplete)
                    return "a callback of the game is about to run";
            if (!ee.m_exitedThread.empty())
                return "a thread is ending";

            // The geometry thread owns what follows while it has work.
            PS2Memory &memory = runtime.m_memory;
            memory.syncGeometry();
            if (!memory.m_pendingGifTransfers.empty() || !memory.m_pendingVif0Transfers.empty() ||
                !memory.m_pendingVif1Transfers.empty() || !runtime.m_gifArbiter.empty())
                return "a transfer to the graphics chips is under way";
            {
                GS &gs = runtime.gs();
                std::lock_guard state(gs.m_stateMutex);
                std::lock_guard lifetime(gs.m_backendLifetimeMutex);
                if (gs.m_backend)
                {
                    const GSTransferSnapshot transfer = gs.m_backend->GetTransferSnapshot();
                    if ((transfer.direction == 0u && transfer.copiedPixels != 0u &&
                         transfer.copiedPixels < transfer.totalPixels) ||
                        transfer.localToHostPendingBytes != 0u)
                        return "a picture is half way to or from the graphics chip";
                }
            }
            {
                std::lock_guard lock(runtime.m_iopHost->m_hostFileMutex);
                if (!runtime.m_iopHost->m_hostFiles.empty())
                    return "the sound processor has a file open";
            }
            for (const SectionEntry &section : sections())
                if (const char *reason = section.busy ? section.busy(ee.m_vsyncTick) : nullptr)
                    return reason;
            return nullptr;
        }

        // -------------------------------------------------------- scheduler

        static void wait(Archive &ar, EeWaitState &wait)
        {
            ar(wait.reason);
            uint32_t kind = static_cast<uint32_t>(wait.payload.index());
            ar(kind);
            const auto as = [&]<typename T>(T value) {
                if (!ar.loading())
                    value = std::get<T>(wait.payload);
                ar(value);
                wait.payload = value;
            };
            switch (kind)
            {
            case 0u: wait.payload = std::monostate{}; break;
            case 1u: as(EeSemaphoreWait{}); break;
            case 2u: as(EeEventFlagWait{}); break;
            case 3u: as(EeVSyncWait{}); break;
            case 4u: as(EeExternalWait{}); break;
            default: throw Error("a thread waits for something unknown");
            }
            static_assert(std::variant_size_v<EeWaitPayload> == 5u);
        }

        static void invocation(Archive &ar, GuestInvocation &item)
        {
            ar(item.kind, item.sequence, item.tag, item.context);
        }

        template <typename List>
        static void invocations(Archive &ar, List &list)
        {
            uint32_t count = static_cast<uint32_t>(list.size());
            ar(count);
            if (ar.loading())
                list.clear();
            for (uint32_t index = 0; index < count; ++index)
            {
                if (ar.loading())
                    list.emplace_back();
                invocation(ar, list[index]);
            }
        }

        static void thread(Archive &ar, GuestThread &item)
        {
            ar(item.id, item.context, item.entry, item.stack, item.stackSize, item.gp, item.attr, item.option, item.arg,
               item.initialPriority, item.currentPriority, item.status, item.suspendCount, item.wakeupCount,
               item.ownsStack, item.tlsBase);
            wait(ar, item.wait);
            invocations(ar, item.invocations);
            ar(item.runStartCycle, item.syscallsSinceRun, item.idleRotations);
            if (ar.loading() &&
                (item.currentPriority < 0 || item.currentPriority >= EeScheduler::kPriorityCount ||
                 item.id > EeScheduler::kLastThreadId))
                throw Error("a thread has an impossible priority or number");
        }

        static void scheduler(Archive &ar, EeScheduler &ee)
        {
            std::vector<int> ids;
            for (const auto &[id, item] : ee.m_threads)
                ids.push_back(id);
            std::sort(ids.begin(), ids.end());
            ar(ids);
            if (ar.loading())
            {
                ee.m_threads.clear();
                ee.m_exitedThread = {};
                ee.m_threadIndex.fill(nullptr);
            }
            for (const int id : ids)
            {
                GuestThread &item = ee.m_threads[id];
                thread(ar, item);
                if (ar.loading() && id > 0)
                    ee.m_threadIndex[id] = &item;
            }

            ar(ee.m_semaphores, ee.m_eventFlags, ee.m_alarms, ee.m_intcHandlers, ee.m_dmacHandlers, ee.m_readyQueues);
            ar(ee.m_nextThreadId, ee.m_nextInvocationThreadId, ee.m_nextSemaphoreId, ee.m_nextEventFlagId,
               ee.m_nextAlarmId, ee.m_nextIntcHandlerId, ee.m_nextDmacHandlerId, ee.m_intcHeadOrder, ee.m_intcTailOrder,
               ee.m_dmacHeadOrder, ee.m_dmacTailOrder, ee.m_enabledIntcMask, ee.m_enabledDmacMask, ee.m_pendingIntcMask,
               ee.m_pendingDmacMask, ee.m_currentThreadId, ee.m_lastRunThreadId, ee.m_rescheduleRequested,
               ee.m_timeSliceExpired, ee.m_iopDelaySequence);
            ee.m_runtime.memory().settleEeTimers();
            ar(ee.m_eeCycle, ee.m_sliceEndCycle, ee.m_pendingEeTimerInterrupts);
            if (ar.loading())
                ee.m_runtime.memory().followEeClock(&ee.m_eeCycle, &ee.m_runtime.m_eeClock.quietUntil);
            ar(ee.m_invocationSequence, ee.m_vsyncTick, ee.m_vsyncFlagAddress, ee.m_vsyncTickAddress,
               ee.m_gsVSyncCallback, ee.m_gsVSyncCallbackGp, ee.m_gsVSyncCallbackSp, ee.m_invocationStackTops,
               ee.m_freeInvocationStacks);
            invocations(ar, ee.m_pendingInvocations);

            std::lock_guard lock(ee.m_eventMutex);
            uint32_t events = static_cast<uint32_t>(ee.m_events.size());
            ar(events, ee.m_events);
            // Host times go as what is left until them. The earliest one there
            // is stands for "on the EE's clock alone" and stays as it is.
            constexpr Clock::time_point kEeClockOnly{Clock::duration{1}};
            const Clock::time_point now = ee.pacingNow();
            uint32_t deadlines = static_cast<uint32_t>(ee.m_deadlines.size());
            ar(deadlines);
            if (ar.loading())
                ee.m_deadlines.assign(deadlines, {});
            for (EeScheduler::ScheduledEvent &item : ee.m_deadlines)
            {
                bool eeClockOnly = item.hostDeadline == kEeClockOnly;
                int64_t left = std::chrono::duration_cast<std::chrono::nanoseconds>(item.hostDeadline - now).count();
                ar(item.deadlineCycle, item.event, item.sequence, eeClockOnly, left);
                if (ar.loading())
                    item.hostDeadline = eeClockOnly ? kEeClockOnly
                                                    : now + std::chrono::duration_cast<Clock::duration>(std::chrono::nanoseconds(left));
            }
            ar(ee.m_eventSequence);

            if (!ar.loading())
                return;
            for (int priority = 0; priority < EeScheduler::kPriorityCount; ++priority)
            {
                for (const int id : ee.m_readyQueues[priority])
                    if (!ee.thread(id))
                        throw Error("a thread that does not exist is ready to run");
                ee.refreshReadyMask(priority);
            }
            if (ee.m_currentThreadId != 0 && !ee.thread(ee.m_currentThreadId))
                throw Error("a thread that does not exist is running");
            ee.m_pendingEventCount.store(static_cast<uint32_t>(ee.m_events.size()), std::memory_order_release);
            ee.updateNextDeadline();
            ee.leaveCheckpoint();
            ee.m_insideInterrupt = false;
            ee.m_dispatchedThreadId = 0;
            ee.m_debugPublishCountdown = 0u;
        }

        // ----------------------------------------------------------- memory

        static void ram(Archive &ar, PS2Memory &memory)
        {
            ar.bytes(memory.m_rdram, PS2_RAM_SIZE);
            ar.bytes(memory.m_scratchpad, PS2_SCRATCHPAD_SIZE);
            ar.bytes(memory.iop_ram, 2u * 1024u * 1024u);
        }

        static void hardware(Archive &ar, PS2Memory &memory)
        {
            memory.flushEeTimers();
            GSRegisters &gs = memory.gs_regs;
            ar(gs.pmode, gs.smode1, gs.smode2, gs.srfsh, gs.synch1, gs.synch2, gs.syncv, gs.dispfb1, gs.display1,
               gs.dispfb2, gs.display2, gs.extbuf, gs.extdata, gs.extwrite, gs.bgcolor, gs.csr, gs.vsyncTick, gs.imr,
               gs.busdir, gs.siglblid);
            ar(memory.m_ioRegisters, memory.vif0_regs, memory.vif1_regs, memory.dma_regs, memory.m_tlbEntries);
            ar(memory.m_seenGifCopy, memory.m_dmaStartCount, memory.m_gifCopyCount, memory.m_gsWriteCount,
               memory.m_vifWriteCount, memory.m_pendingVifInterrupts);
            ar(memory.m_path3Masked, memory.m_vif1PendingPath2ImageQwc, memory.m_vif1PendingPath2DirectHl,
               memory.m_path3MaskedFifo);
            {
                std::lock_guard lock(memory.m_completedDmacMutex);
                ar(memory.m_completedDmacCauses);
            }
            ar(memory.m_eeTimers, memory.m_anyEeTimerCued, memory.m_eeTimerPendingCycles, memory.m_eeTimerFoldCycles,
               memory.m_eeTimerHeldInterrupts);
            ar.bytes(memory.m_vu0Code, PS2_VU0_CODE_SIZE);
            ar.bytes(memory.m_vu0Data, PS2_VU0_DATA_SIZE);
            ar.bytes(memory.m_vu1Code, PS2_VU1_CODE_SIZE);
            ar.bytes(memory.m_vu1Data, PS2_VU1_DATA_SIZE);
            if (ar.loading())
            {
                memory.markVU0CodeModified();
                memory.markVU1CodeModified();
                if (memory.m_geometry)
                    memory.m_geometry->interruptScan().setCycle(memory.vif1_regs.cycle & 0xFFFFu);
            }
        }

        static void vu(Archive &ar, VU1Interpreter &vu)
        {
            ar(vu.m_state, vu.m_flagPipeline, vu.m_fdiv, vu.m_efu, vu.m_storePipeline, vu.m_vfWritePipeline,
               vu.m_viWritePipeline, vu.m_accWritePipeline, vu.m_activeFlags, vu.m_activeStores, vu.m_activeVfWrites,
               vu.m_activeViWrites, vu.m_activeAccWrites, vu.m_xgkick, vu.m_vfReady, vu.m_viReady, vu.m_accReady,
               vu.m_vfLatestWrite, vu.m_viLatestWrite, vu.m_accLatestWrite, vu.m_cycle, vu.m_nextWriteSequence,
               vu.m_efuResourceReady, vu.m_workingClip, vu.m_currentUpperInstruction, vu.m_viBranchBackupValue,
               vu.m_viBranchBackupReg, vu.m_viBranchBackupValid, vu.m_stopRequested, vu.m_pendingHaltD,
               vu.m_pendingHaltT);
            if (ar.loading())
                vu.m_decodedCodeCacheValid = false;
        }

        // --------------------------------------------------------- graphics

        static void graphics(Archive &ar, GS &gs)
        {
            std::lock_guard state(gs.m_stateMutex);
            ar(gs.m_ctx, gs.m_prim, gs.m_primRegister, gs.m_prmodeRegister, gs.m_curR, gs.m_curG, gs.m_curB, gs.m_curA,
               gs.m_curQ, gs.m_curS, gs.m_curT, gs.m_curU, gs.m_curV, gs.m_curFog, gs.m_fogR, gs.m_fogG, gs.m_fogB,
               gs.m_prmodecont, gs.m_pabe, gs.m_scanmsk, gs.m_dimx, gs.m_dthe, gs.m_colclamp, gs.m_texa, gs.m_texclut,
               gs.m_bitbltbuf, gs.m_trxpos, gs.m_trxreg, gs.m_trxdir, gs.m_vtxQueue, gs.m_vtxCount, gs.m_vtxIndex,
               gs.m_lastDisplayBaseBytes, gs.m_preferredDisplaySourceFrame, gs.m_preferredDisplayDestFbp,
               gs.m_hasPreferredDisplaySource);
            gs.m_sent = GS::Sent::Nothing;
            if (gs.m_vtxCount < 0 || gs.m_vtxCount > GS::kMaxVerts)
                throw Error("the graphics chip has an impossible vertex queue");

            std::lock_guard lifetime(gs.m_backendLifetimeMutex);
            if (!gs.m_backend)
                throw Error("there is no renderer");
            GSRasterBackend &backend = *gs.m_backend;
            backend.Flush();
            std::vector<uint8_t> vram;
            bool transferOpen = false; // begun, and no data came yet
            if (!ar.loading())
            {
                backend.Sync(GSSyncReason::DebugReadback);
                backend.SnapshotVram(vram);
                const GSTransferSnapshot transfer = backend.GetTransferSnapshot();
                transferOpen = transfer.direction == 0u && transfer.totalPixels != 0u && transfer.copiedPixels == 0u;
            }
            ar(vram, transferOpen);
            if (!ar.loading())
                return;

            // As one upload, which every renderer takes: the memory's words in
            // the order of a 1024x1024 picture of 32-bit pixels over it all.
            constexpr uint32_t kSide = 1024u, kWidth = kSide / 64u;
            if (vram.size() != size_t{kSide} * kSide * 4u)
                throw Error("the graphics memory has another size");
            std::vector<uint8_t> picture(vram.size());
            for (uint32_t y = 0; y < kSide; ++y)
                for (uint32_t x = 0; x < kSide; ++x)
                    std::memcpy(picture.data() + (size_t{y} * kSide + x) * 4u,
                                vram.data() + GSPSMCT32::addrPSMCT32(0u, kWidth, x, y), 4u);
            GSTransferCommand upload{};
            upload.bitbltbuf.dbw = kWidth;
            upload.trxreg.rrw = kSide;
            upload.trxreg.rrh = kSide;
            upload.direction = 0u;
            backend.BeginTransfer(upload);
            backend.UploadImage(picture.data(), static_cast<uint32_t>(picture.size()));
            if (transferOpen)
                backend.BeginTransfer({gs.m_bitbltbuf, gs.m_trxpos, gs.m_trxreg, gs.m_trxdir});
            else
                backend.BeginTransfer({});
            backend.TextureFlush();
            backend.Flush();
        }

        // ---------------------------------------------------------- runtime

        static void kernel(Archive &ar, PS2Runtime &runtime)
        {
            ar(runtime.m_cpuContext);
            {
                std::lock_guard lock(runtime.m_eeKernelStateMutex);
                ar(runtime.m_eeExitHandlers, runtime.m_eeSyscallOverrides);
                std::vector<uint32_t> mirrors(runtime.m_eeSyscallMirrorAddresses.begin(),
                                              runtime.m_eeSyscallMirrorAddresses.end());
                std::sort(mirrors.begin(), mirrors.end());
                ar(mirrors);
                if (ar.loading())
                    runtime.m_eeSyscallMirrorAddresses = {mirrors.begin(), mirrors.end()};
            }
            {
                std::lock_guard lock(runtime.m_guestHeapMutex);
                ar(runtime.m_guestHeapBlocks, runtime.m_guestHeapBase, runtime.m_guestHeapEnd, runtime.m_guestHeapLimit,
                   runtime.m_guestHeapCeiling, runtime.m_guestHeapSuggestedBase, runtime.m_guestHeapConfigured);
            }
            {
                std::lock_guard lock(runtime.m_asyncCallbackStackMutex);
                ar(runtime.m_asyncCallbackStackFloor, runtime.m_asyncCallbackStackTop);
            }
        }

        // One list for both directions.
        template <typename Visit>
        static void everything(PS2Runtime &runtime, EeScheduler &ee, Visit &&visit)
        {
            runtime.m_memory.finishList();
            visit("ee.kernel", 1u, [&](Archive &ar) { kernel(ar, runtime); });
            visit("ee.threads", 1u, [&](Archive &ar) { scheduler(ar, ee); });
            visit("memory", 1u, [&](Archive &ar) { ram(ar, runtime.m_memory); });
            visit("hardware", 1u, [&](Archive &ar) { hardware(ar, runtime.m_memory); });
            visit("vu", 1u, [&](Archive &ar) {
                vu(ar, runtime.m_vu0);
                vu(ar, runtime.m_vu1);
            });
            visit("graphics", 1u, [&](Archive &ar) { graphics(ar, runtime.m_gs); });
            visit("iop", 1u, [&](Archive &ar) { runtime.m_iopSubsystem->native().serialize(ar); });
            for (const SectionEntry &section : sections())
                visit(section.name, section.version, [&](Archive &ar) { section.serialize(ar); });
        }

        static Contents take(PS2Runtime &runtime, EeScheduler &ee)
        {
            std::vector<uint8_t> spare = takeSpare();
            Contents contents;
            contents.pal = videoFieldRate().pal;
            contents.vsync = ee.m_vsyncTick;
            contents.unixTime = static_cast<uint64_t>(
                std::chrono::duration_cast<std::chrono::seconds>(std::chrono::system_clock::now().time_since_epoch()).count());
            everything(runtime, ee, [&](const char *name, uint32_t version, auto &&serialize) {
                Block block{name, version, {}};
                if (block.name == "memory")
                {
                    block.data = std::move(spare);
                    block.data.reserve(PS2_RAM_SIZE + (4u << 20));
                }
                else if (block.name == "graphics" || block.name == "iop")
                    block.data.reserve(5u << 20);
                Archive ar(block.data);
                serialize(ar);
                contents.blocks.push_back(std::move(block));
            });
            return contents;
        }

        // Every block this version knows must be there, and nothing else.
        static void check(PS2Runtime &runtime, const Contents &contents)
        {
            size_t known = 0u;
            everything(runtime, *runtime.m_eeScheduler, [&](const char *name, uint32_t version, auto &&) {
                const Block *block = find(contents, name);
                if (!block)
                    throw Error(std::string("the state was saved by an incompatible version (it has no \"") + name + "\")");
                if (block->version != version)
                    throw Error(std::string("the state was saved by an incompatible version (\"") + name + "\")");
                ++known;
            });
            if (known != contents.blocks.size())
                throw Error("the state was saved by an incompatible version");
        }

        static const Block *find(const Contents &contents, const std::string &name)
        {
            for (const Block &block : contents.blocks)
                if (block.name == name)
                    return &block;
            return nullptr;
        }

        static void put(PS2Runtime &runtime, EeScheduler &ee, const Contents &contents)
        {
            runtime.m_memory.syncGeometry();
            everything(runtime, ee, [&](const char *name, uint32_t, auto &&serialize) {
                const Block *block = find(contents, name);
                Archive ar(block->data.data(), block->data.size());
                try
                {
                    serialize(ar);
                    if (ar.remaining() != 0u)
                        throw Error("some of the data is left over");
                }
                catch (const Error &error)
                {
                    throw Error(std::string(error.what()) + " (\"" + name + "\")");
                }
            });
            ee.copyMainContextToRuntime();
            ee.publishSnapshotNow();
            if (runtime.m_iopSubsystem->native().active())
                ps2_native_iop::startAudio(runtime);
        }
    };

    void request(std::string path, std::function<void(const Result &)> done)
    {
        prepareSpare();
        std::lock_guard lock(g_mutex);
        g_requests.push_back({std::move(path), std::move(done)});
        updateDue();
    }

    void requestAtVSync(uint64_t vsync, std::string path)
    {
        prepareSpare();
        std::lock_guard lock(g_mutex);
        g_requests.push_back({std::move(path), {}, vsync});
        updateDue();
    }

    void saveIfPossible(PS2Runtime &runtime, EeScheduler &scheduler)
    {
        const uint64_t vsync = scheduler.currentVSyncTick();
        const char *busy = Access::busy(runtime, scheduler);
        std::vector<Request> now, givenUp;
        {
            std::lock_guard lock(g_mutex);
            for (auto it = g_requests.begin(); it != g_requests.end();)
            {
                if (it->atVSync > vsync)
                {
                    ++it;
                    continue;
                }
                if (!it->seen)
                {
                    it->seen = true;
                    if (it->atVSync != 0u)
                        it->since = Clock::now();
                    it->giveUpAt = vsync + kPatienceVBlanks;
                }
                if (busy && vsync < it->giveUpAt)
                {
                    ++it;
                    continue;
                }
                (busy ? givenUp : now).push_back(std::move(*it));
                it = g_requests.erase(it);
            }
            updateDue();
        }
        for (Request &request : givenUp)
        {
            Result result;
            result.path = request.path;
            result.vsync = vsync;
            result.error = std::string("the game gave no moment to save: ") + busy;
            answer(request, result);
        }
        if (now.empty())
            return;

        const auto start = Clock::now();
        auto contents = std::make_shared<Contents>();
        std::string error;
        try
        {
            *contents = Access::take(runtime, scheduler);
        }
        catch (const std::exception &failure)
        {
            error = failure.what();
        }
        const auto taken = Clock::now();
        std::thread writer([requests = std::move(now), contents, error, vsync, start, taken]() mutable {
            std::vector<uint8_t> file;
            if (error.empty())
            {
                contents->gameCrc = gameChecksum();
                file = pack(*contents);
                contents.reset();
            }
            for (Request &request : requests)
            {
                Result result;
                result.path = request.path;
                result.vsync = vsync;
                result.waitedMs = milliseconds(request.since, start);
                result.gameStoppedMs = milliseconds(start, taken);
                try
                {
                    if (!error.empty())
                        throw Error(error);
                    writeFile(request.path, file);
                    result.ok = true;
                    result.bytes = file.size();
                }
                catch (const std::exception &failure)
                {
                    result.error = failure.what();
                }
                result.totalMs = milliseconds(start, Clock::now());
                answer(request, result);
            }
        });
        std::lock_guard lock(g_mutex);
        g_writers.push_back(std::move(writer));
    }

    namespace
    {
        Contents readFor(PS2Runtime &runtime, const std::string &path)
        {
            std::ifstream file(path, std::ios::binary);
            if (!file)
                throw Error("could not open the file");
            const std::vector<uint8_t> bytes{std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>()};
            Contents contents = unpack(bytes);
            if (contents.gameCrc != gameChecksum())
                throw Error("the state is of another game");
            if (contents.pal != videoFieldRate().pal)
                throw Error("the state was saved in the other video mode (PAL or NTSC)");
            Access::check(runtime, contents);
            return contents;
        }
    }

    bool canLoad(PS2Runtime &runtime, const std::string &path, std::string &error)
    {
        try
        {
            readFor(runtime, path);
            return true;
        }
        catch (const std::exception &failure)
        {
            error = failure.what();
            return false;
        }
    }

    uint64_t loadedVSync() { return g_loadedVSync.load(); }

    bool readSummary(const std::string &path, Summary &summary)
    {
        std::ifstream file(path, std::ios::binary);
        std::vector<uint8_t> start(4096u);
        file.read(reinterpret_cast<char *>(start.data()), static_cast<std::streamsize>(start.size()));
        start.resize(static_cast<size_t>(std::max<std::streamsize>(file.gcount(), 0)));
        try
        {
            summary = summarize(start);
            return true;
        }
        catch (const Error &)
        {
            return false;
        }
    }

    bool loadAtStart(PS2Runtime &runtime, const std::string &path, std::string &error)
    {
        try
        {
            Contents contents = readFor(runtime, path);
            g_loadedVSync = contents.vsync;
            std::lock_guard lock(g_mutex);
            g_pendingLoad = std::move(contents);
            return true;
        }
        catch (const std::exception &failure)
        {
            error = failure.what();
            return false;
        }
    }

    void loadPending(PS2Runtime &runtime, EeScheduler &scheduler)
    {
        std::optional<Contents> contents;
        {
            std::lock_guard lock(g_mutex);
            contents.swap(g_pendingLoad);
        }
        if (!contents)
            return;
        const auto start = Clock::now();
        Access::put(runtime, scheduler, *contents);
        std::fprintf(stderr, "[save] state loaded in %.0f ms: the game goes on at vblank %llu\n",
                     milliseconds(start, Clock::now()), static_cast<unsigned long long>(contents->vsync));
    }

    void finish()
    {
        std::vector<Request> unserved;
        std::vector<std::thread> writers;
        {
            std::lock_guard lock(g_mutex);
            unserved.swap(g_requests);
            writers.swap(g_writers);
            updateDue();
        }
        for (std::thread &writer : writers)
            writer.join();
        for (Request &request : unserved)
        {
            Result result;
            result.path = request.path;
            result.error = "the game ended first";
            answer(request, result);
        }
    }
}
