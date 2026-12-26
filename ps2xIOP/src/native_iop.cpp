#include <atomic>
#include "ps2x/iop/native_iop.h"

#include "lle/iop.h"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <vector>
#include <mutex>

namespace ps2x::iop
{
    namespace
    {
        // DQ8_IOP_STATS: every 10 s, how many RPCs reached the native IOP, how
        // long the EE side spent in them and on the IOP lock, and how much IOP
        // time they ran off the sample clock.
        struct IopCallStats
        {
            bool enabled = std::getenv("DQ8_IOP_STATS") != nullptr;
            uint64_t calls = 0, waited = 0, cached = 0, mismatched = 0;
            double totalNs = 0, lockNs = 0, waitNs = 0;
            uint64_t settleCycles = 0, settleBase = 0;
            std::map<uint64_t, uint64_t> bySidFn;
            std::chrono::steady_clock::time_point since = std::chrono::steady_clock::now();

            void report(std::chrono::steady_clock::time_point now)
            {
                if (now - since < std::chrono::seconds(10))
                    return;
                const double secs = std::chrono::duration<double>(now - since).count();
                std::fprintf(stderr, "[iop:stats] last %.1f s: %llu RPCs (%llu answered from the query cache, %llu verify mismatches), %.0f ms inside (lock %.0f ms, waiting for IOP time %.0f ms in %llu), settle %llu IOP cycles; top:",
                             secs, (unsigned long long)calls, (unsigned long long)cached, (unsigned long long)mismatched,
                             totalNs / 1e6, lockNs / 1e6, waitNs / 1e6,
                             (unsigned long long)waited, (unsigned long long)settleCycles);
                std::vector<std::pair<uint64_t, uint64_t>> top(bySidFn.begin(), bySidFn.end());
                std::sort(top.begin(), top.end(), [](auto &a, auto &b) { return a.second > b.second; });
                for (size_t i = 0; i < top.size() && i < 6; ++i)
                    std::fprintf(stderr, " %08x/%u=%llu", (unsigned)(top[i].first >> 32), (unsigned)(top[i].first & 0xFFFFFFFFu),
                                 (unsigned long long)top[i].second);
                std::fprintf(stderr, "\n");
                const uint64_t base = settleBase + settleCycles;
                *this = IopCallStats{};
                settleBase = base;
                since = now;
            }
        };
        IopCallStats s_iopCallStats;
        thread_local bool t_takeLastCallCached = false;

        // PS2X_IOP_QUERY_RPC="sid:function,...": RPCs that only read IOP
        // state (a status poll, say). Between two of them with the same
        // arguments, if the IOP neither advanced time nor saw any other
        // request, DMA or heap call, it is in the same state and answers the
        // same; the cached reply is written instead of running the server
        // again. PS2X_IOP_QUERY_VERIFY=1 runs every call and counts replies
        // that differ from the cache.
        std::vector<uint64_t> parseQueryRpcs()
        {
            std::vector<uint64_t> keys;
            const char *text = std::getenv("PS2X_IOP_QUERY_RPC");
            if (text == nullptr)
                return keys;
            std::string list(text);
            size_t start = 0;
            while (start < list.size())
            {
                size_t end = list.find(',', start);
                if (end == std::string::npos)
                    end = list.size();
                const std::string item = list.substr(start, end - start);
                const size_t colon = item.find(':');
                if (colon != std::string::npos)
                {
                    const uint64_t sid = std::strtoull(item.substr(0, colon).c_str(), nullptr, 16);
                    const uint64_t function = std::strtoull(item.substr(colon + 1).c_str(), nullptr, 16);
                    keys.push_back((sid << 32) | (function & 0xFFFFFFFFu));
                }
                start = end + 1;
            }
            return keys;
        }

        std::string moduleName(std::string_view guestPath)
        {
            const size_t slash = guestPath.find_last_of("\\/:");
            std::string_view name = slash == std::string_view::npos ? guestPath : guestPath.substr(slash + 1);
            name = name.substr(0, name.find(';'));
            std::string upper(name);
            for (char &ch : upper)
                ch = static_cast<char>(std::toupper(static_cast<unsigned char>(ch)));
            return upper;
        }
    }

    class NativeIop::Impl final : public lle::EeLink
    {
    public:
        explicit Impl(IopHost &hostRef) : host(hostRef), iop(*this) {}

        bool readEe(uint32_t address, void *destination, uint32_t size) override
        {
            return host.readGuest(address, destination, size);
        }
        bool writeEe(uint32_t address, const void *source, uint32_t size) override
        {
            return host.writeGuest(address, source, size);
        }
        bool eeServer(uint32_t sid) override { return host.hasGuestRpcServer(sid); }
        void log(const std::string &message) override { host.log(LogLevel::Info, message); }

        // Advance the IOP without an audio device, discarding the samples.
        void stepSilently(uint32_t frames)
        {
            int16_t left, right;
            ++generation;
            for (uint32_t index = 0; index < frames; ++index)
                iop.step(left, right);
        }

        bool audioRunning() const
        {
            return rendered && std::chrono::steady_clock::now() - lastRender < std::chrono::milliseconds(250);
        }

        struct CachedQuery
        {
            uint64_t key = 0;
            uint64_t generation = 0;
            std::vector<uint8_t> send;
            uint32_t receiveAddress = 0;
            std::vector<uint8_t> reply;
            bool valid = false;
        };

        bool isQuery(uint64_t key) const
        {
            return std::find(queryKeys.begin(), queryKeys.end(), key) != queryKeys.end();
        }

        IopHost &host;
        lle::Iop iop;
        // Bumped by anything that can change IOP state: time passing (samples
        // rendered), EE DMA, heap calls and every RPC that is not a cached query.
        uint64_t generation = 1;
        std::vector<uint64_t> queryKeys = parseQueryRpcs();
        bool queryVerify = std::getenv("PS2X_IOP_QUERY_VERIFY") != nullptr;
        std::vector<CachedQuery> queryCache;
        mutable std::mutex mutex;
        std::condition_variable progressed;
        std::condition_variable workToDo; // see waitForWork
        std::vector<std::string> modules;
        std::chrono::steady_clock::time_point lastRender{};
        bool rendered = false;
        // Game clock (setGuestClock): samples rendered so far and the EE's
        // time at its last vblank, both in 48 kHz samples. Zero guest time
        // means the EE never reported one; render then runs free. RPCs
        // waiting for IOP time hold the EE still, so they lift the limit.
        uint64_t renderedSamples = 0;
        uint64_t guestSamples = 0;
        uint32_t rpcWaiting = 0;
        bool guestAligned = false;

        // The EE reports at vblanks. Sound may run one PAL frame plus one audio
        // callback past the last one, no further: a game's sound thread that
        // feeds the IOP once per frame (DQ8's music mixer holds two 43 ms
        // halves) must never find it drained.
        static constexpr uint64_t kLeadSamples = 960u + 512u;
        // The same when the IOP falls behind (the device stopped, no processor
        // free, a state saved while that lasted): making up for more than this
        // would play a whole half between two frames of the game.
        static constexpr uint64_t kMostBehind = 480u;
        // And how far ahead calls that wait for the IOP can leave it.
        static constexpr uint64_t kMostAhead = kLeadSamples + 2400u;

        // Samples render() may make now.
        uint64_t room()
        {
            if (guestSamples == 0u || rpcWaiting != 0u)
                return UINT64_MAX;
            if (!guestAligned)
            {
                // Sound starts after the EE has been running for a while.
                renderedSamples = guestSamples;
                guestAligned = true;
            }
            renderedSamples = std::max(renderedSamples, guestSamples - std::min(guestSamples, kMostBehind));
            renderedSamples = std::min(renderedSamples, guestSamples + kMostAhead);
            const uint64_t limit = guestSamples + kLeadSamples;
            return limit > renderedSamples ? limit - renderedSamples : 0u;
        }
        std::atomic<uint64_t> producedTotal{0};
        bool loaded = false;
    };

    NativeIop::NativeIop(IopHost &host) : m_impl(std::make_unique<Impl>(host)) {}
    NativeIop::~NativeIop() = default;

    void NativeIop::setModules(std::vector<std::string> names)
    {
        std::lock_guard lock(m_impl->mutex);
        m_impl->modules.clear();
        for (const auto &name : names)
            m_impl->modules.push_back(moduleName(name));
    }

    bool NativeIop::enabled() const
    {
        std::lock_guard lock(m_impl->mutex);
        return !m_impl->modules.empty();
    }

    bool NativeIop::claims(std::string_view guestPath) const
    {
        std::lock_guard lock(m_impl->mutex);
        const std::string name = moduleName(guestPath);
        return std::find(m_impl->modules.begin(), m_impl->modules.end(), name) != m_impl->modules.end();
    }

    int32_t NativeIop::load(std::string_view guestPath, std::string_view arguments)
    {
        IopHost &host = m_impl->host;
        const uint64_t handle = host.openHostFile(host.translateGuestPath(guestPath));
        uint64_t size = 0;
        if (handle == 0u || !host.hostFileSize(handle, size) || size == 0u || size > (4u << 20))
        {
            if (handle != 0u)
                host.closeHostFile(handle);
            host.log(LogLevel::Warning, "[iop] cannot read " + std::string(guestPath));
            return -1;
        }
        std::vector<uint8_t> file(static_cast<size_t>(size));
        size_t got = 0;
        const bool read = host.readHostFile(handle, 0u, file.data(), file.size(), got);
        host.closeHostFile(handle);
        if (!read || got != file.size())
            return -1;

        std::vector<std::string> argv;
        for (size_t start = 0; start < arguments.size();)
        {
            const size_t end = std::min(arguments.find('\0', start), arguments.size());
            if (end > start)
                argv.emplace_back(arguments.substr(start, end - start));
            start = end + 1;
        }

        std::lock_guard lock(m_impl->mutex);
        ++m_impl->generation;
        const int32_t id = m_impl->iop.loadModule(file, std::string(guestPath), argv);
        if (id > 0)
            m_impl->loaded = true;
        m_impl->iop.settle();
        return id;
    }

    bool NativeIop::server(uint32_t sid, uint32_t &record, uint32_t &buffer) const
    {
        std::lock_guard lock(m_impl->mutex);
        return m_impl->iop.server(sid, record, buffer);
    }

    bool NativeIop::call(uint32_t sid, uint32_t function, uint32_t sendAddress, uint32_t sendSize,
                         uint32_t receiveAddress, uint32_t receiveSize)
    {
        auto request = std::make_shared<lle::Iop::Request>();
        request->sid = sid;
        request->function = function;
        request->send.resize(sendSize);
        if (sendSize != 0u && !m_impl->host.readGuest(sendAddress, request->send.data(), sendSize))
            return false;
        request->receiveAddress = receiveAddress;
        request->receiveSize = receiveSize;

        IopCallStats &stats = s_iopCallStats;
        t_takeLastCallCached = false;
        const auto t0 = stats.enabled ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        std::unique_lock lock(m_impl->mutex);
        const auto t1 = stats.enabled ? std::chrono::steady_clock::now() : t0;
        const uint64_t key = (static_cast<uint64_t>(sid) << 32) | function;

        Impl::CachedQuery *query = nullptr;
        bool hit = false;
        if (!m_impl->queryKeys.empty() && m_impl->isQuery(key))
        {
            for (Impl::CachedQuery &entry : m_impl->queryCache)
            {
                if (entry.key == key && entry.send == request->send && entry.receiveAddress == receiveAddress &&
                    entry.reply.size() == receiveSize)
                {
                    query = &entry;
                    break;
                }
            }
            hit = query != nullptr && query->valid && query->generation == m_impl->generation;
            if (hit && !m_impl->queryVerify)
            {
                t_takeLastCallCached = true;
                if (receiveSize != 0u && receiveAddress != 0u)
                    m_impl->host.writeGuest(receiveAddress, query->reply.data(), receiveSize);
                if (stats.enabled)
                {
                    const auto t3 = std::chrono::steady_clock::now();
                    ++stats.calls;
                    ++stats.cached;
                    stats.totalNs += std::chrono::duration<double, std::nano>(t3 - t0).count();
                    stats.lockNs += std::chrono::duration<double, std::nano>(t1 - t0).count();
                    ++stats.bySidFn[key];
                    stats.report(t3);
                }
                return true;
            }
        }

        if (!m_impl->iop.hasServer(sid))
            return false;
        m_impl->iop.submit(request);
        m_impl->iop.settle();
        std::chrono::steady_clock::time_point t2{};
        bool waited = false;
        if (!request->done)
        {
            // Most commands finish at once; the rest wait for IOP time to pass.
            const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
            while (!request->done && std::chrono::steady_clock::now() < deadline)
            {
                if (!waited && stats.enabled)
                    t2 = std::chrono::steady_clock::now();
                if (!waited)
                {
                    ++m_impl->rpcWaiting;
                    m_impl->workToDo.notify_one();
                }
                waited = true;
                if (m_impl->audioRunning())
                    m_impl->progressed.wait_for(lock, std::chrono::milliseconds(20));
                else
                    m_impl->stepSilently(480u);
                m_impl->iop.settle();
            }
        }
        if (waited)
            --m_impl->rpcWaiting;
        if (!request->done)
            m_impl->host.log(LogLevel::Warning, "[iop] RPC to " + std::to_string(sid) + " timed out");

        if (!m_impl->queryKeys.empty() && m_impl->isQuery(key))
        {
            std::vector<uint8_t> reply(receiveSize);
            if (receiveSize != 0u && receiveAddress != 0u)
                m_impl->host.readGuest(receiveAddress, reply.data(), receiveSize);
            if (hit && query->reply != reply)
                ++stats.mismatched;
            if (query == nullptr)
            {
                if (m_impl->queryCache.size() >= 16u)
                    m_impl->queryCache.clear();
                m_impl->queryCache.emplace_back();
                query = &m_impl->queryCache.back();
                query->key = key;
                query->send = request->send;
                query->receiveAddress = receiveAddress;
            }
            query->reply = std::move(reply);
            query->valid = request->done;
            // A query that had to wait saw time pass; the answer is still
            // the state as of now.
            query->generation = m_impl->generation;
            if (hit)
                ++stats.cached;
        }
        else
        {
            ++m_impl->generation;
        }

        if (stats.enabled)
        {
            const auto t3 = std::chrono::steady_clock::now();
            ++stats.calls;
            stats.totalNs += std::chrono::duration<double, std::nano>(t3 - t0).count();
            stats.lockNs += std::chrono::duration<double, std::nano>(t1 - t0).count();
            if (waited)
            {
                ++stats.waited;
                stats.waitNs += std::chrono::duration<double, std::nano>(t3 - t2).count();
            }
            stats.settleCycles = m_impl->iop.offClockCycles() - stats.settleBase;
            ++stats.bySidFn[key];
            stats.report(t3);
        }
        return request->done;
    }

    bool NativeIop::takeLastCallCached() noexcept
    {
        return t_takeLastCallCached;
    }

    bool NativeIop::write(uint32_t address, const void *data, uint32_t size)
    {
        std::lock_guard lock(m_impl->mutex);
        ++m_impl->generation;
        m_impl->iop.writeMemory(address, data, size);
        return true;
    }

    bool NativeIop::read(uint32_t address, void *data, uint32_t size)
    {
        std::lock_guard lock(m_impl->mutex);
        m_impl->iop.readMemory(address, data, size);
        return true;
    }

    uint32_t NativeIop::allocate(uint32_t size)
    {
        std::lock_guard lock(m_impl->mutex);
        ++m_impl->generation;
        return m_impl->iop.allocate(size);
    }

    void NativeIop::release(uint32_t address)
    {
        std::lock_guard lock(m_impl->mutex);
        ++m_impl->generation;
        m_impl->iop.release(address);
    }

    namespace
    {
        thread_local uint64_t t_renderLockWaitNs = 0u;
    }

    uint64_t NativeIop::lastRenderLockWaitNs() noexcept
    {
        return t_renderLockWaitNs;
    }

    uint64_t NativeIop::samplesProduced() const noexcept
    {
        return m_impl->producedTotal.load(std::memory_order_relaxed);
    }

    void NativeIop::setGuestClock(uint64_t samples)
    {
        {
            std::lock_guard lock(m_impl->mutex);
            m_impl->guestSamples = std::max(m_impl->guestSamples, samples);
        }
        m_impl->workToDo.notify_one();
    }

    bool NativeIop::waitForWork(std::chrono::milliseconds limit)
    {
        std::unique_lock lock(m_impl->mutex);
        return m_impl->workToDo.wait_for(lock, limit, [&] { return m_impl->room() != 0u; });
    }

    uint32_t NativeIop::render(int16_t *frames, uint32_t count)
    {
        uint32_t made = count;
        {
            std::unique_lock lock(m_impl->mutex, std::try_to_lock);
            t_renderLockWaitNs = 0u;
            if (!lock.owns_lock())
            {
                const auto waitStart = std::chrono::steady_clock::now();
                lock.lock();
                t_renderLockWaitNs = static_cast<uint64_t>(
                    std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - waitStart).count());
            }
            const auto now = std::chrono::steady_clock::now();
            Impl &impl = *m_impl;
            made = static_cast<uint32_t>(std::min<uint64_t>(count, impl.room()));
            if (made != 0u)
                ++impl.generation;
            for (uint32_t index = 0; index < made; ++index)
                impl.iop.step(frames[index * 2u], frames[index * 2u + 1u]);
            impl.renderedSamples += made;
            impl.producedTotal.fetch_add(made, std::memory_order_relaxed);
            impl.rendered = true;
            impl.lastRender = now;
        }
        m_impl->progressed.notify_all();
        return made;
    }

    bool NativeIop::active() const
    {
        std::lock_guard lock(m_impl->mutex);
        return m_impl->loaded;
    }

    void NativeIop::serialize(save::Archive &ar)
    {
        std::lock_guard lock(m_impl->mutex);
        uint64_t produced = m_impl->producedTotal.load(std::memory_order_relaxed);
        ar(m_impl->loaded, m_impl->iop, m_impl->renderedSamples, m_impl->guestSamples, m_impl->guestAligned, produced);
        if (ar.loading())
        {
            m_impl->producedTotal.store(produced, std::memory_order_relaxed);
            m_impl->queryCache.clear();
            ++m_impl->generation;
        }
    }
}
