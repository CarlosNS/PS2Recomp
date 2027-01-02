#include "runtime/ps2_geometry_thread.h"
#include "runtime/ps2_geometry_stats.h"

#include "ThreadNaming.h"

#include <chrono>
#include <cstdlib>

namespace
{
    thread_local bool t_isGeometryThread = false;

    // For ps2GeometryStats(), which has no runtime at hand.
    std::mutex g_currentMutex;
    const PS2GeometryThread *g_current = nullptr;

    uint64_t nanosSince(std::chrono::steady_clock::time_point start)
    {
        return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                         std::chrono::steady_clock::now() - start)
                                         .count());
    }

    // Room for about two heavy frames: enough to keep both threads busy, and
    // little enough that the picture does not trail the game.
    size_t queueCapacity()
    {
        const char *value = std::getenv("PS2X_GEOMETRY_QUEUE_KB");
        const long parsed = value ? std::atol(value) : 0;
        return static_cast<size_t>(parsed > 0 ? parsed : 3072) * 1024u;
    }
}

PS2GeometryThread::PS2GeometryThread(Process process)
    : m_process(std::move(process)), m_capacity(queueCapacity())
{
    m_thread = std::thread([this] { run(); });
    std::lock_guard<std::mutex> lock(g_currentMutex);
    g_current = this;
}

PS2GeometryThread::~PS2GeometryThread()
{
    {
        std::lock_guard<std::mutex> lock(g_currentMutex);
        if (g_current == this)
            g_current = nullptr;
    }
    {
        std::lock_guard<std::mutex> lock(m_mutex);
        m_stopping = true;
    }
    m_work.notify_one();
    m_thread.join();
    if (m_gatherer.joinable())
    {
        {
            std::lock_guard<std::mutex> lock(m_gatherMutex);
            m_gatherStopping = true;
        }
        m_gatherWork.notify_one();
        m_gatherer.join();
    }
}

void PS2GeometryThread::submitLater(size_t bytes, std::function<void(std::vector<Transfer> &)> gather)
{
    waitGathered();
    Job job;
    job.bytes = bytes;
    job.gathering = std::make_shared<Gathering>();
    job.gathering->gather = std::move(gather);
    {
        std::lock_guard<std::mutex> lock(m_gatherMutex);
        m_gathering = job.gathering;
    }
    if (!m_gatherer.joinable())
        m_gatherer = std::thread([this] { gatherLists(); });
    else
        m_gatherWork.notify_one();
    push(std::move(job), true);
}

void PS2GeometryThread::waitGathered()
{
    std::unique_lock<std::mutex> lock(m_gatherMutex);
    if (!m_gathering)
        return;
    m_gathered.wait(lock, [&] { return m_gathering->done; });
    if (m_gathering->error)
        std::rethrow_exception(m_gathering->error);
}

void PS2GeometryThread::gatherLists()
{
    ThreadNaming::SetCurrentThreadName("ListCopy");
    std::unique_lock<std::mutex> lock(m_gatherMutex);
    for (;;)
    {
        m_gatherWork.wait(lock, [&] { return m_gatherStopping || (m_gathering && !m_gathering->done); });
        if (!m_gathering || m_gathering->done)
            return;
        const std::shared_ptr<Gathering> gathering = m_gathering;
        lock.unlock();
        try
        {
            gathering->gather(gathering->transfers);
        }
        catch (...)
        {
            gathering->error = std::current_exception();
        }
        lock.lock();
        gathering->done = true;
        m_gathered.notify_all();
    }
}

bool PS2GeometryThread::isCurrent()
{
    return t_isGeometryThread;
}

std::vector<uint8_t> PS2GeometryThread::acquireBuffer()
{
    std::lock_guard<std::mutex> lock(m_mutex);
    if (m_spare.empty())
        return {};
    std::vector<uint8_t> buffer = std::move(m_spare.back());
    m_spare.pop_back();
    return buffer;
}

void PS2GeometryThread::rethrow()
{
    if (m_error)
        std::rethrow_exception(m_error);
}

uint64_t PS2GeometryThread::push(Job &&job, bool limited)
{
    // The guest's rounding and flush-to-zero modes reach the GS frontend.
    std::fegetenv(&job.environment);
    std::unique_lock<std::mutex> lock(m_mutex);
    if (limited && m_queuedBytes != 0u && m_queuedBytes + job.bytes > m_capacity)
    {
        const auto start = std::chrono::steady_clock::now();
        ++m_waiting;
        m_progress.wait(lock, [&] {
            return m_error || m_queuedBytes == 0u || m_queuedBytes + job.bytes <= m_capacity;
        });
        --m_waiting;
        m_stats.fullNanos += nanosSince(start);
    }
    rethrow();
    ++m_stats.jobs;
    m_stats.bytes += job.bytes;
    m_queuedBytes += job.bytes;
    m_pending.push_back(std::move(job));
    const uint64_t ticket = ++m_submitted;
    const bool wake = m_sleeping;
    m_sleeping = false;
    lock.unlock();
    if (wake)
        m_work.notify_one();
    return ticket;
}

void PS2GeometryThread::submit(std::vector<Transfer> &&transfers)
{
    Job job;
    for (const Transfer &transfer : transfers)
    {
        job.bytes += transfer.data.size();
        for (const PS2KeptPiece &piece : transfer.kept)
            job.bytes += piece.size;
    }
    job.transfers = std::move(transfers);
    push(std::move(job), true);
}

void PS2GeometryThread::post(std::function<void()> call)
{
    Job job;
    job.posted = std::move(call);
    push(std::move(job), false);
}

void PS2GeometryThread::waitFor(uint64_t ticket, bool counted)
{
    if (m_done.load(std::memory_order_acquire) >= ticket)
        return;
    const auto start = std::chrono::steady_clock::now();
    std::unique_lock<std::mutex> lock(m_mutex);
    ++m_waiting;
    m_progress.wait(lock, [&] { return m_error || m_done.load(std::memory_order_relaxed) >= ticket; });
    --m_waiting;
    if (counted)
    {
        ++m_stats.drains;
        m_stats.drainNanos += nanosSince(start);
    }
    rethrow();
}

void PS2GeometryThread::runInOrder(const std::function<void()> &call)
{
    std::exception_ptr error;
    Job job;
    job.call = &call;
    job.error = &error;
    waitFor(push(std::move(job), false), false);
    if (error)
        std::rethrow_exception(error);
}

void PS2GeometryThread::drain()
{
    uint64_t ticket;
    {
        std::lock_guard<std::mutex> lock(m_mutex);
        rethrow();
        ticket = m_submitted;
    }
    waitFor(ticket, true);
}

PS2GeometryThread::Stats PS2GeometryThread::stats() const
{
    std::lock_guard<std::mutex> lock(m_mutex);
    return m_stats;
}

Ps2GeometryStats ps2GeometryStats()
{
    std::lock_guard<std::mutex> lock(g_currentMutex);
    if (!g_current)
        return {};
    const PS2GeometryThread::Stats stats = g_current->stats();
    return {stats.jobs, stats.bytes, stats.drains, stats.busyNanos, stats.fullNanos, stats.drainNanos};
}

void PS2GeometryThread::run()
{
    ThreadNaming::SetCurrentThreadName("GeometryThread");
    t_isGeometryThread = true;
    std::vector<Job> batch;
    for (;;)
    {
        {
            std::unique_lock<std::mutex> lock(m_mutex);
            while (m_pending.empty() && !m_stopping)
            {
                m_sleeping = true;
                m_work.wait(lock);
            }
            m_sleeping = false;
            if (m_pending.empty())
                return;
            batch.swap(m_pending);
        }
        for (Job &job : batch)
        {
            const auto start = std::chrono::steady_clock::now();
            std::exception_ptr failure;
            std::fesetenv(&job.environment);
            if (job.call)
            {
                // The caller's own: it reports it, and the queue goes on.
                try
                {
                    (*job.call)();
                }
                catch (...)
                {
                    *job.error = std::current_exception();
                }
            }
            else
            {
                try
                {
                    if (job.gathering)
                    {
                        std::unique_lock<std::mutex> lock(m_gatherMutex);
                        m_gathered.wait(lock, [&] { return job.gathering->done; });
                        if (job.gathering->error)
                            std::rethrow_exception(job.gathering->error);
                        job.transfers = std::move(job.gathering->transfers);
                    }
                    if (job.posted)
                        job.posted();
                    else
                        m_process(job.transfers);
                }
                catch (...)
                {
                    failure = std::current_exception();
                }
            }
            const uint64_t nanos = nanosSince(start);
            bool notify;
            {
                std::lock_guard<std::mutex> lock(m_mutex);
                m_stats.busyNanos += nanos;
                m_queuedBytes -= job.bytes;
                constexpr size_t kMaxSpare = 32u;
                for (Transfer &transfer : job.transfers)
                {
                    if (transfer.data.capacity() == 0u || m_spare.size() >= kMaxSpare)
                        continue;
                    transfer.data.clear();
                    m_spare.push_back(std::move(transfer.data));
                }
                if (failure && !m_error)
                    m_error = failure;
                m_done.fetch_add(1u, std::memory_order_release);
                notify = m_waiting != 0u;
            }
            if (notify)
                m_progress.notify_all();
            if (failure)
            {
                // Like a failed GS worker: reported to the next caller. The
                // rest is dropped; whoever waits on a call sees m_error.
                std::unique_lock<std::mutex> lock(m_mutex);
                m_work.wait(lock, [&] { return m_stopping; });
                return;
            }
        }
        batch.clear();
    }
}
