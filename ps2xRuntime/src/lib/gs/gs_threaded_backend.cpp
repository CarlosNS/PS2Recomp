#include "runtime/gs/gs_threaded_backend.h"
#include "runtime/gs/gs_kept_upload.h"
#include "runtime/gs/gs_run_backend.h"
#include "runtime/gs/gs_submission_hold.h"
#include "runtime/gs/ps2_gs_memory.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cfenv>
#include <condition_variable>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <iterator>
#include <mutex>
#include <new>
#include <optional>
#include <stdexcept>
#include <thread>
#include <type_traits>
#include <utility>
#include <variant>

#include "ThreadNaming.h"
#include "runtime/ps2_geometry_stats.h"

namespace
{
    std::atomic<uint64_t> g_fullNanos{0u}, g_idleNanos{0u};

    // Adds the time it exists to one of those.
    class Waiting
    {
    public:
        explicit Waiting(std::atomic<uint64_t> &total) : m_total(total) {}
        ~Waiting()
        {
            m_total.fetch_add(static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                                        std::chrono::steady_clock::now() - m_start).count()),
                              std::memory_order_relaxed);
        }
        Waiting(const Waiting &) = delete;
        Waiting &operator=(const Waiting &) = delete;

    private:
        std::atomic<uint64_t> &m_total;
        const std::chrono::steady_clock::time_point m_start = std::chrono::steady_clock::now();
    };
}

Ps2GsQueueStats ps2GsQueueStats()
{
    return {g_fullNanos.load(std::memory_order_relaxed), g_idleNanos.load(std::memory_order_relaxed)};
}

struct GSThreadedBackend::Impl
{
    struct PresentationResult
    {
        std::mutex mutex;
        std::condition_variable ready;
        bool completed = false;
        GSPresentationTicket frame;
        std::exception_ptr error;
        void fail(std::exception_ptr failure)
        {
            std::lock_guard lock(mutex);
            if (completed) return;
            error = failure;
            completed = true;
            ready.notify_all();
        }
    };
    struct PresentationTicket final : GSPreparedPresentation
    {
        std::shared_ptr<const int> owner;
        std::shared_ptr<PresentationResult> result;
        PresentationTicket(std::shared_ptr<const int> owner, std::shared_ptr<PresentationResult> result)
            : owner(std::move(owner)), result(std::move(result)) {}
        bool Ready() const override
        {
            std::lock_guard lock(result->mutex);
            return result->completed && (result->error || !result->frame || result->frame->Ready());
        }
    };
    struct Prepare
    {
        GSPresentationRequest request;
        std::shared_ptr<PresentationResult> result;
    };
    enum class Op { Submit, Run, Transfer, Upload, Flush, TextureFlush, Write, Prepare };
    using Pixel = std::array<uint32_t, 6>;
    // Primitives in a row with the same state, for a backend that takes them so.
    struct Run
    {
        Run(const GSDrawState &state, uint32_t corners, size_t first) : state(state), corners(corners), first(first) {}

        GSDrawState state;
        uint32_t corners = 3u; // of each
        size_t first = 0u, count = 0u; // in the lot
        size_t bytes = 0u;
    };
    struct Command
    {
        Op op;
        std::variant<std::monostate, GSPrimitiveBatch, Run, GSTransferCommand,
                     std::vector<uint8_t>, GSKeptBytes, Pixel, Prepare> data;
        int rounding = std::fegetround();
        size_t bytes() const
        {
            return sizeof(Command) +
                   (op == Op::Upload ? uploadBytes()
                    : op == Op::Run  ? std::get<Run>(data).bytes
                                     : 0u);
        }
        size_t uploadBytes() const
        {
            if (const auto *kept = std::get_if<GSKeptBytes>(&data))
                return kept->size;
            return std::get<std::vector<uint8_t>>(data).size();
        }
    };

    // A list whose new places are written later, by whoever asked for them.
    template <class T>
    class Places
    {
        static_assert(std::is_trivially_copyable_v<T> && std::is_trivially_destructible_v<T>);

    public:
        T *data() const { return m_items.get(); }
        size_t size() const { return m_size; }
        void clear() { m_size = 0u; }
        // The end of the list, with room for so many more.
        T *room(size_t more)
        {
            if (m_capacity - m_size < more)
                grow(m_size + more);
            return data() + m_size;
        }
        void take(size_t more) { m_size += more; }
        void push(const T &item)
        {
            *room(1u) = item;
            take(1u);
        }

    private:
        struct Free
        {
            void operator()(T *items) const { std::free(items); }
        };
        void grow(size_t least)
        {
            const size_t capacity = std::max(least, m_capacity * 2u);
            T *const items = static_cast<T *>(std::realloc(static_cast<void *>(m_items.get()), capacity * sizeof(T)));
            if (!items)
                throw std::bad_alloc();
            (void)m_items.release();
            m_items.reset(items);
            m_capacity = capacity;
        }

        std::unique_ptr<T, Free> m_items;
        size_t m_size = 0u, m_capacity = 0u;
    };

    // Commands on their way from thread to thread, handed over whole: nothing
    // in it moves, and its lists are filled again once the worker is done.
    // The vertices of its runs lie together, those of a strip there once.
    struct Lot
    {
        std::vector<Command> commands;
        Places<GSVertex> vertices;
        Places<uint32_t> firsts;
        size_t bytes = 0u;
        void clear()
        {
            commands.clear();
            vertices.clear();
            firsts.clear();
            bytes = 0u;
        }
    };

    explicit Impl(std::unique_ptr<GSRasterBackend> target, size_t queueBytes)
        : backend(std::move(target)), capacity(std::max(queueBytes, sizeof(Command)))
    {
        if (!backend)
            throw std::invalid_argument("GS worker requires a backend");
        runBackend = dynamic_cast<GSRunBackend *>(backend.get());
        keptBackend = dynamic_cast<GSKeptUploadBackend *>(backend.get());
        worker = std::thread([this] { run(); });
    }

    ~Impl()
    {
        backend->CancelPreparedPresentations();
        {
            // Whatever is still staged runs before the worker stops.
            const GSSubmissionHold::Lock submitLock(submission);
            try
            {
                publishStaged(false);
            }
            catch (...)
            {
            }
        }
        {
            std::lock_guard lock(mutex);
            stopping = true;
        }
        work.notify_one();
        worker.join();
    }

    void enqueue(Command command, bool flush = false)
    {
        // A presenter may also submit. Holding this lock across a drain keeps
        // newer commands behind the synchronous operation, not merely its fence.
        const GSSubmissionHold::Lock submitLock(submission);
        // A failed worker takes nothing more: report it now, as an unbatched
        // submit would, instead of at the next flush.
        if (failed.load(std::memory_order_acquire))
        {
            std::lock_guard lock(mutex);
            rethrow();
        }
        const size_t size = command.bytes();
        staged.commands.push_back(std::move(command));
        staged.bytes += size;
        // Handed over in groups: per-command locking and wakeups cost more
        // than the copies. An idle worker gets them at once.
        if (flush || staged.commands.size() >= kStageCommands ||
            staged.bytes >= std::min(kStageBytes, capacity) || takeIdle())
            publishStaged(flush);
    }

    // The run for primitives with a state: the last command, or a new one.
    // Caller holds `submission`.
    Run &runOf(const GSDrawState &drawn, uint32_t corners)
    {
        const int mode = std::fegetround();
        // A strip's triangles, a fan's and those on their own are one run.
        GSPrimType type = drawn.prim.type;
        if (type == GS_PRIM_TRISTRIP || type == GS_PRIM_TRIFAN)
            type = GS_PRIM_TRIANGLE;
        else if (type == GS_PRIM_LINESTRIP)
            type = GS_PRIM_LINE;
        if (!staged.commands.empty() && staged.commands.back().op == Op::Run && staged.commands.back().rounding == mode)
        {
            Run &run = std::get<Run>(staged.commands.back().data);
            if (run.corners == corners && run.state.prim.type == type && sameButType(run.state, drawn))
                return run;
        }
        Run &run = staged.commands.emplace_back(Op::Run).data.emplace<Run>(drawn, corners, staged.firsts.size());
        run.state.prim.type = type;
        staged.bytes += sizeof(Command);
        return run;
    }

    // Padding too, which is copied with the rest: at worst a run ends early.
    static bool sameButType(const GSDrawState &a, const GSDrawState &b)
    {
        static_assert(std::is_trivially_copyable_v<GSDrawState> && std::is_standard_layout_v<GSDrawState>);
        constexpr size_t before = offsetof(GSDrawState, prim) + offsetof(GSPrimReg, type);
        constexpr size_t after = before + sizeof(GSPrimType);
        const auto *const x = reinterpret_cast<const char *>(&a), *const y = reinterpret_cast<const char *>(&b);
        return std::memcmp(x, y, before) == 0 && std::memcmp(x + after, y + after, sizeof(GSDrawState) - after) == 0;
    }

    void submit(const GSPrimitiveBatch &batch)
    {
        if (!runBackend)
        {
            enqueue({Op::Submit, batch});
            return;
        }
        const GSSubmissionHold::Lock submitLock(submission);
        if (failed.load(std::memory_order_acquire))
        {
            std::lock_guard lock(mutex);
            rethrow();
        }
        add(runOf(batch.state, batch.vertexCount), batch.vertices.data(), false);
    }

    // The last command is the run of the submit before, unless it went to the
    // worker or something else came in between.
    bool submitMore(const GSVertex *vertices, uint32_t corners, bool goesOn)
    {
        const GSSubmissionHold::Lock submitLock(submission);
        if (staged.commands.empty() || staged.commands.back().op != Op::Run ||
            staged.commands.back().rounding != std::fegetround() || failed.load(std::memory_order_acquire))
            return false;
        Run &run = std::get<Run>(staged.commands.back().data);
        if (run.corners != corners)
            return false;
        add(run, vertices, goesOn);
        return true;
    }

    // The same for several.
    bool submitMore(const GSVertexGroup &group)
    {
        const GSSubmissionHold::Lock submitLock(submission);
        if (staged.commands.empty() || staged.commands.back().op != Op::Run ||
            staged.commands.back().rounding != std::fegetround() || failed.load(std::memory_order_acquire))
            return false;
        Run &run = std::get<Run>(staged.commands.back().data);
        if (run.corners != group.corners)
            return false;
        const uint32_t shared = group.goesOn ? 2u : 0u;
        const uint32_t first = static_cast<uint32_t>(staged.vertices.size()) - shared;
        std::copy(group.vertices + shared, group.vertices + group.vertexCount,
                  staged.vertices.room(group.vertexCount - shared));
        staged.vertices.take(group.vertexCount - shared);
        uint32_t *const firsts = staged.firsts.room(group.primitiveCount);
        staged.firsts.take(group.primitiveCount);
        for (uint32_t i = 0u; i < group.primitiveCount; ++i)
            firsts[i] = first + group.firsts[i];
        run.count += group.primitiveCount;
        const size_t size = (group.vertexCount - shared) * sizeof(GSVertex) + group.primitiveCount * sizeof(uint32_t);
        run.bytes += size;
        staged.bytes += size;
        if (staged.bytes >= std::min(kStageRunBytes, capacity) || takeIdle())
            publishStaged(false);
        return true;
    }

    bool askForSpace(const GSDrawState *state, uint32_t corners, uint32_t vertices, uint32_t primitives,
                     GSVertexSpace &space)
    {
        if (!runBackend || failed.load(std::memory_order_acquire))
            return false;
        const GSSubmissionHold::Lock submitLock(submission);
        if (state)
        {
            (void)runOf(*state, corners);
        }
        else if (staged.commands.empty() || staged.commands.back().op != Op::Run ||
                 staged.commands.back().rounding != std::fegetround() ||
                 std::get<Run>(staged.commands.back().data).corners != corners)
        {
            return false;
        }
        space = {staged.vertices.room(vertices), staged.firsts.room(primitives),
                 static_cast<uint32_t>(staged.vertices.size())};
        return true;
    }

    void takeSpace(uint32_t vertices, uint32_t primitives)
    {
        const GSSubmissionHold::Lock submitLock(submission);
        Run &run = std::get<Run>(staged.commands.back().data);
        staged.vertices.take(vertices);
        staged.firsts.take(primitives);
        run.count += primitives;
        const size_t size = vertices * sizeof(GSVertex) + primitives * sizeof(uint32_t);
        run.bytes += size;
        staged.bytes += size;
        if (staged.bytes >= std::min(kStageRunBytes, capacity) || takeIdle())
            publishStaged(false);
    }

    // One more for the run at the end. Caller holds `submission`.
    void add(Run &run, const GSVertex *vertices, bool goesOn)
    {
        const uint32_t end = static_cast<uint32_t>(staged.vertices.size());
        const uint32_t shared = goesOn ? 2u : 0u;
        staged.firsts.push(end - shared);
        for (uint32_t i = shared; i < run.corners; ++i)
            staged.vertices.push(vertices[i]);
        ++run.count;
        const size_t size = (run.corners - shared) * sizeof(GSVertex) + sizeof(uint32_t);
        run.bytes += size;
        staged.bytes += size;
        if (staged.bytes >= std::min(kStageRunBytes, capacity) || takeIdle())
            publishStaged(false);
    }

    // An upload comes in pieces: DQ8 sends most textures as a few quadwords
    // and then the rest. While nothing else came in between they join into one,
    // so the backend names, checks and keeps each texture at once.
    void upload(const uint8_t *data, uint32_t size)
    {
        if (size == 0u)
            return;
        const GSKeptBytes *kept = keptBackend ? g_gsKeptBytes : nullptr;
        if (kept && (data < kept->data || data + size > kept->data + kept->size))
            kept = nullptr;
        {
            const GSSubmissionHold::Lock submitLock(submission);
            Command *last = joining != 0u && !staged.commands.empty() && staged.commands.back().op == Op::Upload &&
                            staged.commands.back().uploadBytes() < joining ? &staged.commands.back() : nullptr;
            if (last)
            {
                if (kept ? !joinKept(*last, *kept, data, size) : !std::holds_alternative<std::vector<uint8_t>>(last->data))
                    copyKept(*last);
                if (auto *bytes = std::get_if<std::vector<uint8_t>>(&last->data))
                    bytes->insert(bytes->end(), data, data + size);
                staged.bytes += size;
                if (last->uploadBytes() >= joining &&
                    (staged.bytes >= std::min(kStageBytes, capacity) || takeIdle()))
                    publishStaged(false);
                return;
            }
            if (size < joining && !failed.load(std::memory_order_acquire))
            {
                // The rest comes next; an idle worker fetches it if not.
                if (kept)
                {
                    staged.commands.push_back({Op::Upload, GSKeptBytes{data, size, kept->version, kept->lease}});
                }
                else
                {
                    std::vector<uint8_t> bytes;
                    // Room for the rest, unless it may come without a copy.
                    if (!keptBackend)
                        bytes.reserve(joining);
                    bytes.assign(data, data + size);
                    staged.commands.push_back({Op::Upload, std::move(bytes)});
                }
                staged.bytes += staged.commands.back().bytes();
                return;
            }
        }
        if (kept)
            enqueue({Op::Upload, GSKeptBytes{data, size, kept->version, kept->lease}});
        else
            enqueue({Op::Upload, std::vector<uint8_t>(data, data + size)});
    }

    // Makes one upload of a staged one and a kept piece that comes right after
    // it in the same place. The staged one can be a copy: the kept page holds
    // what lies before the piece as well, so it is enough to look.
    static bool joinKept(Command &staged, const GSKeptBytes &kept, const uint8_t *data, uint32_t size)
    {
        constexpr uintptr_t kPage = 4096u; // or more
        if (auto *before = std::get_if<GSKeptBytes>(&staged.data))
        {
            if (before->data + before->size != data || before->lease != kept.lease)
                return false;
            before->size += size;
            before->version = std::max(before->version, kept.version);
            return true;
        }
        const auto &bytes = std::get<std::vector<uint8_t>>(staged.data);
        if (reinterpret_cast<uintptr_t>(data) % kPage < bytes.size() ||
            std::memcmp(data - bytes.size(), bytes.data(), bytes.size()) != 0)
            return false;
        const uint32_t before = static_cast<uint32_t>(bytes.size());
        staged.data = GSKeptBytes{data - before, before + size, kept.version, kept.lease};
        return true;
    }

    static void copyKept(Command &staged)
    {
        if (const auto *kept = std::get_if<GSKeptBytes>(&staged.data))
            staged.data = std::vector<uint8_t>(kept->data, kept->data + kept->size);
    }

    void transfer(const GSTransferCommand &command)
    {
        enqueue({Op::Transfer, command});
        const GSSubmissionHold::Lock submitLock(submission);
        joining = joinedBytes(command);
    }

    // What a host write takes when complete, if its pieces may join: where a
    // pixel can lie across two quadwords they stay as they came.
    static size_t joinedBytes(const GSTransferCommand &command)
    {
        constexpr size_t kMostJoined = 512u * 1024u;
        if (command.direction != 0u || (command.bitbltbuf.dpsm & 0xFu) == (GS_PSM_CT24 & 0xFu))
            return 0u;
        const uint64_t bits = GSMem::BitsPerPixel(static_cast<GSMem::PixelStorageMode>(command.bitbltbuf.dpsm & 0x3Fu));
        const size_t bytes = static_cast<size_t>((uint64_t(command.trxreg.rrw) * command.trxreg.rrh * bits + 7u) / 8u);
        return bytes <= kMostJoined ? bytes : 0u;
    }

    // The worker waits for commands: hand over what there is. Only once for each
    // time it waits. It takes a while to wake up, and the thousands of commands
    // in between went one by one, each in a lot of its own with room for many.
    bool takeIdle()
    {
        return idle.load(std::memory_order_relaxed) && idle.exchange(false, std::memory_order_acquire);
    }

    // Caller holds `submission` and `mutex`.
    void handOver()
    {
        outstandingBytes += staged.bytes;
        pendingCommands += staged.commands.size();
        pending.push_back(std::move(staged));
        staged = Lot{};
        if (!spares.empty())
        {
            // The last one the worker finished: some of it is still in the cache.
            staged = std::move(spares.back());
            spares.pop_back();
        }
        else
        {
            staged.commands.reserve(kStageCommands);
            if (runBackend)
                (void)staged.vertices.room(kStageRunBytes / sizeof(GSVertex));
        }
    }

    // The worker's side of publishStaged, when it is idle: nothing outstanding,
    // so no capacity to wait for. Caller holds `submission`, not `mutex`.
    void takeStaged()
    {
        if (staged.commands.empty())
            return;
        std::lock_guard lock(mutex);
        handOver();
    }

    // Caller holds `submission`.
    void publishStaged(bool flush)
    {
        if (staged.commands.empty() && !flush)
            return;
        std::unique_lock lock(mutex);
        if (outstandingBytes != 0u && staged.bytes > capacity - std::min(capacity, outstandingBytes))
        {
            urgent = true;
            work.notify_one();
            const Waiting waiting(g_fullNanos);
            progress.wait(lock, [&] {
                return error || outstandingBytes == 0u ||
                       staged.bytes <= capacity - std::min(capacity, outstandingBytes);
            });
        }
        rethrow();
        if (!staged.commands.empty())
            handOver();
        urgent = urgent || flush;
        work.notify_one();
    }

    template <class F>
    auto observe(F &&fn)
    {
        const GSSubmissionHold::Lock submitLock(submission);
        publishStaged(true);
        {
            std::unique_lock lock(mutex);
            urgent = true;
            work.notify_one();
            progress.wait(lock, [&] { return outstandingBytes == 0u || error; });
            rethrow();
        }
        return fn(*backend);
    }

    void rethrow() const
    {
        if (error)
            std::rethrow_exception(error);
    }

    void execute(Command &command, const Lot &lot)
    {
        // XGKICK submits while the VU has selected rounding toward zero.
        if (rounding != command.rounding)
        {
            std::fesetround(command.rounding);
            rounding = command.rounding;
        }
        switch (command.op)
        {
        case Op::Submit: backend->Submit(std::get<GSPrimitiveBatch>(command.data)); break;
        case Op::Run:
        {
            const auto &run = std::get<Run>(command.data);
            // Room was asked for and not used.
            if (run.count == 0u)
                break;
            runBackend->SubmitRun(run.state, {lot.vertices.data(), lot.firsts.data() + run.first, run.count, run.corners});
            break;
        }
        case Op::Transfer: backend->BeginTransfer(std::get<GSTransferCommand>(command.data)); break;
        case Op::Upload:
        {
            if (const auto *kept = std::get_if<GSKeptBytes>(&command.data))
                keptBackend->UploadImageKept(*kept);
            else
                backend->UploadImageOwned(std::get<std::vector<uint8_t>>(command.data));
            break;
        }
        case Op::Flush: backend->Flush(); break;
        case Op::TextureFlush: backend->TextureFlush(); break;
        case Op::Write:
        {
            const auto &p = std::get<Pixel>(command.data);
            backend->WriteVram(p[0], p[1], p[2], p[3], p[4], p[5]);
            break;
        }
        case Op::Prepare:
        {
            const auto &prepare = std::get<Prepare>(command.data);
            backend->Flush();
            backend->Sync(GSSyncReason::Presentation);
            auto frame = backend->PreparePresentation(prepare.request);
            if (!frame)
                throw std::runtime_error("GS presentation preparation returned no ticket");
            std::lock_guard lock(prepare.result->mutex);
            prepare.result->frame = std::move(frame);
            prepare.result->completed = true;
            prepare.result->ready.notify_all();
            break;
        }
        }
    }

    // The commands lie cold in memory when their turn comes, and a small core
    // waits for each line of them: ask for the next ones beforehand.
    static void fetchAhead(const std::vector<Command> &batch, size_t index)
    {
#if defined(__GNUC__)
        if (index + 2u < batch.size())
        {
            const Command &later = batch[index + 2u];
            __builtin_prefetch(&later.op);
            __builtin_prefetch(&later.rounding);
        }
        if (index + 1u < batch.size() && batch[index + 1u].op == Op::Run)
        {
            const char *const state = reinterpret_cast<const char *>(&batch[index + 1u]);
            for (size_t line = 64u; line < sizeof(Run); line += 64u)
                __builtin_prefetch(state + line);
        }
#else
        (void)batch, (void)index;
#endif
    }

    void run()
    {
        rounding = std::fegetround();
        ThreadNaming::SetCurrentThreadName("GSWorker");
        std::vector<Lot> lots;
        std::vector<const GSPrimitiveBatch *> run;
        for (;;)
        {
            size_t bytes = 0u;
            {
                std::unique_lock lock(mutex);
                std::optional<Waiting> waiting;
                if (pending.empty())
                    waiting.emplace(g_idleNanos);
                while (!stopping && pending.empty())
                {
                    idle.store(true, std::memory_order_release);
                    if (work.wait_for(lock, std::chrono::milliseconds(2),
                                      [&] { return stopping || !pending.empty(); }))
                        break;
                    // A producer that saw this thread busy may have staged
                    // commands just before it went idle. Only try the lock: a
                    // drain holds it while it waits for this thread.
                    lock.unlock();
                    if (submission.try_lock())
                    {
                        takeStaged();
                        submission.unlock();
                    }
                    lock.lock();
                }
                idle.store(false, std::memory_order_release);
                if (pending.empty() && stopping)
                    return;
                // Batch small primitives without stranding a short final packet.
                work.wait_for(lock, std::chrono::milliseconds(1), [&] {
                    return stopping || urgent || pendingCommands >= 64u || outstandingBytes >= kStageRunBytes;
                });
                waiting.reset();
                lots.swap(pending);
                pendingCommands = 0u;
                urgent = false;
            }
            try
            {
                for (Lot &lot : lots)
                {
                    std::vector<Command> &batch = lot.commands;
                    for (size_t index = 0u; index < batch.size(); ++index)
                    {
                        const auto &command = batch[index];
                        fetchAhead(batch, index);
                        // Consecutive primitives under one rounding mode go to the
                        // backend as a run: DQ8 sends over a million a second.
                        if (command.op == Op::Submit)
                        {
                            size_t end = index + 1u;
                            while (end < batch.size() && batch[end].op == Op::Submit &&
                                   batch[end].rounding == command.rounding &&
                                   bytes + (end - index) * sizeof(Command) < kReleaseBytes)
                                ++end;
                            if (end - index > 1u)
                            {
                                if (rounding != command.rounding)
                                {
                                    std::fesetround(command.rounding);
                                    rounding = command.rounding;
                                }
                                run.clear();
                                for (size_t i = index; i < end; ++i)
                                    run.push_back(&std::get<GSPrimitiveBatch>(batch[i].data));
                                backend->SubmitMany(run.data(), run.size());
                                for (size_t i = index; i < end; ++i)
                                    bytes += batch[i].bytes();
                                index = end - 1u;
                                if (bytes >= kReleaseBytes)
                                {
                                    {
                                        std::lock_guard lock(mutex);
                                        outstandingBytes -= bytes;
                                    }
                                    bytes = 0u;
                                    progress.notify_all();
                                }
                                continue;
                            }
                        }
                        // Before it runs: the backend may take an upload's bytes.
                        bytes += command.bytes();
                        execute(batch[index], lot);
                        // A batch can hold most of a frame. Returning its space as
                        // it drains keeps the producer going instead of stopping
                        // it for the whole batch and then leaving this thread idle.
                        if (bytes >= kReleaseBytes)
                        {
                            {
                                std::lock_guard lock(mutex);
                                outstandingBytes -= bytes;
                            }
                            bytes = 0u;
                            progress.notify_all();
                        }
                    }
                    lot.clear();
                    {
                        std::lock_guard lock(mutex);
                        outstandingBytes -= std::exchange(bytes, 0u);
                        if (spares.size() < kSpareLots)
                            spares.push_back(std::move(lot));
                    }
                    progress.notify_all();
                }
            }
            catch (...)
            {
                std::lock_guard lock(mutex);
                error = std::current_exception();
                failed.store(true, std::memory_order_release);
                for (const auto *waiting : {&lots, &pending})
                    for (const Lot &lot : *waiting)
                        for (const Command &command : lot.commands)
                            if (command.op == Op::Prepare)
                                std::get<Prepare>(command.data).result->fail(error);
                pending.clear();
                outstandingBytes = 0u;
                progress.notify_all();
                return;
            }
            lots.clear();
        }
    }

    static constexpr size_t kReleaseBytes = 64u * 1024u;

    std::unique_ptr<GSRasterBackend> backend;
    GSRunBackend *runBackend = nullptr; // the same one, if it takes runs
    GSKeptUploadBackend *keptBackend = nullptr; // and if it takes uploads without a copy
    const std::shared_ptr<const int> identity = std::make_shared<const int>(0);
    const size_t capacity;
    static constexpr size_t kSpareLots = 128u;
    static constexpr size_t kStageCommands = 128u;
    static constexpr size_t kStageBytes = 256u * 1024u;
    static constexpr size_t kStageRunBytes = 32u * 1024u;
    // What the producer writes at every primitive, what the worker writes and
    // what both only look at do not share a cache line: each write would take
    // it from the other core.
    alignas(64) std::mutex submission;
    Lot staged; // guarded by `submission`
    size_t joining = 0u; // size of the upload under way, guarded by `submission`
    alignas(64) std::atomic<bool> idle{false}; // the worker waits for commands, and nobody has sent any yet
    std::atomic<bool> failed{false}; // set with `error`, read without `mutex`
    alignas(64) std::mutex mutex;
    std::condition_variable work, progress;
    std::vector<Lot> pending, spares; // the spare ones are empty
    size_t pendingCommands = 0u;
    size_t outstandingBytes = 0u;
    bool urgent = false, stopping = false;
    std::exception_ptr error;
    int rounding = FE_TONEAREST;
    std::thread worker;
};

GSThreadedBackend::GSThreadedBackend(std::unique_ptr<GSRasterBackend> backend, size_t queueBytes)
    : m_impl(std::make_unique<Impl>(std::move(backend), queueBytes)) {}
GSThreadedBackend::~GSThreadedBackend() = default;

void GSThreadedBackend::Initialize(uint8_t *vram, uint32_t size)
{
    m_impl->observe([&](auto &b) { b.Initialize(vram, size); });
}
void GSThreadedBackend::Reset() { m_impl->observe([](auto &b) { b.Reset(); }); }
void GSThreadedBackend::Submit(const GSPrimitiveBatch &batch)
{
    m_impl->submit(batch);
}
bool GSThreadedBackend::SubmitMore(const GSVertex *vertices, uint32_t corners, bool goesOn)
{
    return m_impl->submitMore(vertices, corners, goesOn);
}
bool GSThreadedBackend::SubmitMore(const GSVertexGroup &group)
{
    return m_impl->submitMore(group);
}
bool GSThreadedBackend::AskForSpace(const GSDrawState *state, uint32_t corners, uint32_t vertices, uint32_t primitives,
                                    GSVertexSpace &space)
{
    return m_impl->askForSpace(state, corners, vertices, primitives, space);
}
void GSThreadedBackend::TakeSpace(uint32_t vertices, uint32_t primitives)
{
    m_impl->takeSpace(vertices, primitives);
}
void GSThreadedBackend::BeginTransfer(const GSTransferCommand &command)
{
    m_impl->transfer(command);
}
void GSThreadedBackend::UploadImage(const uint8_t *data, uint32_t size)
{
    if (size != 0u && !data)
        throw std::invalid_argument("GS upload data is null");
    m_impl->upload(data, size);
}
void GSThreadedBackend::Flush() { m_impl->enqueue({Impl::Op::Flush, {}}, true); }
void GSThreadedBackend::TextureFlush() { m_impl->enqueue({Impl::Op::TextureFlush, {}}); }
void GSThreadedBackend::Sync(GSSyncReason reason)
{
    m_impl->observe([&](auto &b) { b.Sync(reason); });
}
PresentationFrame GSThreadedBackend::Present(const GSPresentationRequest &request)
{
    if (SupportsPreparedPresentation())
        return DisplayPreparedPresentation(PreparePresentation(request));
    return m_impl->observe([&](auto &b) { return b.Present(request); });
}
PresentationFrame GSThreadedBackend::PresentIfChanged(const GSPresentationRequest &request)
{
    if (SupportsPreparedPresentation())
        return Present(request);
    return m_impl->observe([&](auto &b) { return b.PresentIfChanged(request); });
}
bool GSThreadedBackend::SupportsPreparedPresentation() const
{
    return m_impl->backend->SupportsPreparedPresentation();
}
GSPresentationTicket GSThreadedBackend::PreparePresentation(const GSPresentationRequest &request)
{
    if (!SupportsPreparedPresentation()) return {};
    auto result = std::make_shared<Impl::PresentationResult>();
    auto ticket = std::make_shared<Impl::PresentationTicket>(m_impl->identity, result);
    ticket->sourceVsyncTick = request.vsyncTick;
    m_impl->enqueue({Impl::Op::Prepare, Impl::Prepare{request, std::move(result)}}, true);
    return ticket;
}
PresentationFrame GSThreadedBackend::DisplayPreparedPresentation(const GSPresentationTicket &ticket)
{
    const auto *prepared = dynamic_cast<const Impl::PresentationTicket *>(ticket.get());
    if (!prepared || prepared->owner != m_impl->identity)
        throw std::invalid_argument("GS presentation ticket belongs to another backend");
    GSPresentationTicket frame;
    {
        std::unique_lock lock(prepared->result->mutex);
        prepared->result->ready.wait(lock, [&] { return prepared->result->completed; });
        if (prepared->result->error) std::rethrow_exception(prepared->result->error);
        frame = prepared->result->frame;
    }
    return m_impl->backend->DisplayPreparedPresentation(frame);
}
void GSThreadedBackend::CancelPreparedPresentations() noexcept
{
    m_impl->backend->CancelPreparedPresentations();
}
bool GSThreadedBackend::ClearFramebuffer(const GSContext &context, uint32_t rgba)
{
    return m_impl->observe([&](auto &b) { return b.ClearFramebuffer(context, rgba); });
}
uint32_t GSThreadedBackend::ConsumeLocalToHostBytes(uint8_t *dst, uint32_t size)
{
    return m_impl->observe([&](auto &b) { return b.ConsumeLocalToHostBytes(dst, size); });
}
uint32_t GSThreadedBackend::ReadVram(uint32_t psm, uint32_t base, uint32_t bw, uint32_t x, uint32_t y) const
{
    return m_impl->observe([&](auto &b) { return b.ReadVram(psm, base, bw, x, y); });
}
void GSThreadedBackend::WriteVram(uint32_t psm, uint32_t base, uint32_t bw, uint32_t x, uint32_t y, uint32_t value)
{
    m_impl->enqueue({Impl::Op::Write, Impl::Pixel{psm, base, bw, x, y, value}});
}
void GSThreadedBackend::SnapshotVram(std::vector<uint8_t> &out) const
{
    m_impl->observe([&](auto &b) { b.SnapshotVram(out); });
}
GSTransferSnapshot GSThreadedBackend::GetTransferSnapshot() const
{
    return m_impl->observe([](auto &b) { return b.GetTransferSnapshot(); });
}
