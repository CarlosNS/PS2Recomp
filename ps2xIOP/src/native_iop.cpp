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
            uint64_t calls = 0, waited = 0;
            double totalNs = 0, lockNs = 0, waitNs = 0;
            uint64_t settleCycles = 0, settleBase = 0;
            std::map<uint64_t, uint64_t> bySidFn;
            std::chrono::steady_clock::time_point since = std::chrono::steady_clock::now();

            void report(std::chrono::steady_clock::time_point now)
            {
                if (now - since < std::chrono::seconds(10))
                    return;
                const double secs = std::chrono::duration<double>(now - since).count();
                std::fprintf(stderr, "[iop:stats] last %.1f s: %llu RPCs, %.0f ms inside (lock %.0f ms, waiting for IOP time %.0f ms in %llu), settle %llu IOP cycles; top:",
                             secs, (unsigned long long)calls, totalNs / 1e6, lockNs / 1e6, waitNs / 1e6,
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
            for (uint32_t index = 0; index < frames; ++index)
                iop.step(left, right);
        }

        bool audioRunning() const
        {
            return rendered && std::chrono::steady_clock::now() - lastRender < std::chrono::milliseconds(250);
        }

        IopHost &host;
        lle::Iop iop;
        mutable std::mutex mutex;
        std::condition_variable progressed;
        std::vector<std::string> modules;
        std::chrono::steady_clock::time_point lastRender{};
        bool rendered = false;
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
        const auto t0 = stats.enabled ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        std::unique_lock lock(m_impl->mutex);
        const auto t1 = stats.enabled ? std::chrono::steady_clock::now() : t0;
        if (!m_impl->iop.hasServer(sid))
            return false;
        m_impl->iop.submit(request);
        m_impl->iop.settle();
        std::chrono::steady_clock::time_point t2{};
        bool waited = false;
        // Most commands finish at once; the rest wait for IOP time to pass.
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
        while (!request->done && std::chrono::steady_clock::now() < deadline)
        {
            if (!waited && stats.enabled)
                t2 = std::chrono::steady_clock::now();
            waited = true;
            if (m_impl->audioRunning())
                m_impl->progressed.wait_for(lock, std::chrono::milliseconds(20));
            else
                m_impl->stepSilently(480u);
            m_impl->iop.settle();
        }
        if (!request->done)
            m_impl->host.log(LogLevel::Warning, "[iop] RPC to " + std::to_string(sid) + " timed out");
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
            ++stats.bySidFn[(static_cast<uint64_t>(sid) << 32) | function];
            stats.report(t3);
        }
        return request->done;
    }

    bool NativeIop::write(uint32_t address, const void *data, uint32_t size)
    {
        std::lock_guard lock(m_impl->mutex);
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
        return m_impl->iop.allocate(size);
    }

    void NativeIop::release(uint32_t address)
    {
        std::lock_guard lock(m_impl->mutex);
        m_impl->iop.release(address);
    }

    void NativeIop::render(int16_t *frames, uint32_t count)
    {
        {
            std::lock_guard lock(m_impl->mutex);
            for (uint32_t index = 0; index < count; ++index)
                m_impl->iop.step(frames[index * 2u], frames[index * 2u + 1u]);
            m_impl->rendered = true;
            m_impl->lastRender = std::chrono::steady_clock::now();
        }
        m_impl->progressed.notify_all();
    }

    bool NativeIop::active() const
    {
        std::lock_guard lock(m_impl->mutex);
        return m_impl->loaded;
    }
}
