#include "runtime/ps2_guest_sources.h"

#include "runtime/ps2_guest_memory.h"

#include <algorithm>
#include <atomic>
#include <cstring>
#include <mutex>
#include <vector>

#if defined(__linux__)
#include <csignal>
#include <sys/mman.h>
#include <unistd.h>
#endif

namespace
{
    // Sent this often before its pages are copied; twice as often after each
    // write that came before the copy had served a while.
    constexpr uint32_t kSightings = 3u;
    constexpr uint32_t kMostDoublings = 12u;
    constexpr uint32_t kServedWell = 64u;

    std::atomic<uint64_t> g_bytes{0u}, g_copiedPages{0u}, g_writtenPages{0u};
}

struct PS2GuestSources::State
{
    struct Page
    {
        std::atomic<bool> current{false}; // the copy is good; the original is read only
        std::atomic<uint8_t> writes{0u};
        std::atomic<uint32_t> leases{0u};
        std::atomic<uint32_t> sightings{0u}; // since the last write
        std::atomic<uint32_t> uses{0u};      // of the copy
        uint64_t version = 0u;
    };

    uint8_t *memory = nullptr; // of whole pages
    uint8_t *copy = nullptr;
    size_t size = 0u, pageBytes = 4096u;
    std::vector<Page> pages;
    uint64_t versions = 0u;
    bool views = false; // the same pages lie in more than one place

#if defined(__linux__)
    bool protect(size_t first, size_t count, int access)
    {
        if (!views)
            return mprotect(memory + first * pageBytes, count * pageBytes, access) == 0;
        bool done = true;
        for (const uint32_t view : kPs2RamViews)
            done = mprotect(memory + view + first * pageBytes, count * pageBytes, access) == 0 && done;
        return done;
    }
#endif

    // The page was written to, or is about to be. Runs in a signal handler.
    void release(size_t index)
    {
#if defined(__linux__)
        Page &page = pages[index];
        // Writable before the mark goes: from then on the page may be copied,
        // and protected, again.
        protect(index, 1u, PROT_READ | PROT_WRITE);
        if (page.current.exchange(false, std::memory_order_acq_rel))
        {
            const uint8_t writes = page.uses.load(std::memory_order_relaxed) >= kServedWell
                                       ? 0u : page.writes.load(std::memory_order_relaxed);
            page.writes.store(static_cast<uint8_t>(std::min(writes + 1u, kMostDoublings)), std::memory_order_relaxed);
            g_writtenPages.fetch_add(1u, std::memory_order_relaxed);
        }
        page.sightings.store(0u, std::memory_order_relaxed);
#else
        (void)index;
#endif
    }

    void copyPages(size_t first, size_t end)
    {
#if defined(__linux__)
        for (size_t index = first; index < end; ++index)
            pages[index].current.store(true, std::memory_order_release);
        // From here on a write takes the mark away again.
        if (!protect(first, end - first, PROT_READ))
        {
            protect(first, end - first, PROT_READ | PROT_WRITE);
            for (size_t index = first; index < end; ++index)
                pages[index].current.store(false, std::memory_order_release);
            return;
        }
        std::memcpy(copy + first * pageBytes, memory + first * pageBytes, (end - first) * pageBytes);
        for (size_t index = first; index < end; ++index)
            pages[index].version = ++versions;
        g_copiedPages.fetch_add(end - first, std::memory_order_relaxed);
#else
        (void)first, (void)end;
#endif
    }

    ~State()
    {
#if defined(__linux__)
        if (copy)
            munmap(copy, size);
#endif
    }
};

class PS2GuestSources::Lease
{
public:
    explicit Lease(std::shared_ptr<State> state) : m_state(std::move(state)) {}
    ~Lease()
    {
        for (const auto &[first, end] : m_ranges)
            for (size_t index = first; index < end; ++index)
                m_state->pages[index].leases.fetch_sub(1u, std::memory_order_acq_rel);
    }
    void add(size_t first, size_t end)
    {
        for (size_t index = first; index < end; ++index)
            m_state->pages[index].leases.fetch_add(1u, std::memory_order_acq_rel);
        m_ranges.emplace_back(first, end);
    }

private:
    std::shared_ptr<State> m_state;
    std::vector<std::pair<size_t, size_t>> m_ranges;
};

#if defined(__linux__)
namespace
{
    // What the signal handler looks at. One guest at a time.
    std::atomic<void *> g_state{nullptr};
    std::atomic<uintptr_t> g_begin{0u}, g_end{0u};
    std::atomic<size_t> g_pageBytes{4096u};
    std::atomic<bool> g_views{false};
    void (*g_release)(void *state, size_t page) = nullptr;
    struct sigaction g_before{};

    void onWrite(int signal, siginfo_t *info, void *context)
    {
        const auto address = reinterpret_cast<uintptr_t>(info->si_addr);
        const uintptr_t begin = g_begin.load(std::memory_order_acquire);
        const uintptr_t size = g_end.load(std::memory_order_acquire) - begin;
        const size_t views = info->si_code != SEGV_ACCERR ? 0u : g_views.load(std::memory_order_relaxed) ? kPs2RamViews.size() : 1u;
        for (size_t i = 0u; i < views; ++i)
        {
            const uintptr_t offset = address - begin - kPs2RamViews[i];
            if (offset >= size)
                continue;
            g_release(g_state.load(std::memory_order_acquire), offset / g_pageBytes.load(std::memory_order_relaxed));
            return;
        }
        // Somebody else's: as it would have gone without this handler.
        if ((g_before.sa_flags & SA_SIGINFO) != 0 && g_before.sa_sigaction)
            g_before.sa_sigaction(signal, info, context);
        else if (g_before.sa_handler != SIG_DFL && g_before.sa_handler != SIG_IGN)
            g_before.sa_handler(signal);
        else
            sigaction(signal, &g_before, nullptr); // the instruction runs again and ends the process
    }
}
#endif

PS2GuestSources::PS2GuestSources(uint8_t *memory, size_t size)
{
#if defined(__linux__)
    if (g_state.load() != nullptr)
        return;
    auto state = std::make_shared<State>();
    state->pageBytes = static_cast<size_t>(sysconf(_SC_PAGESIZE));
    const auto begin = (reinterpret_cast<uintptr_t>(memory) + state->pageBytes - 1u) / state->pageBytes * state->pageBytes;
    const auto end = (reinterpret_cast<uintptr_t>(memory) + size) / state->pageBytes * state->pageBytes;
    if (end <= begin)
        return;
    state->memory = reinterpret_cast<uint8_t *>(begin);
    state->size = end - begin;
    state->views = ps2GuestMemoryHasViews(memory);
    void *copy = mmap(nullptr, state->size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    if (copy == MAP_FAILED)
        return;
    state->copy = static_cast<uint8_t *>(copy);
    state->pages = std::vector<State::Page>(state->size / state->pageBytes);

    g_release = [](void *of, size_t page) { static_cast<State *>(of)->release(page); };
    g_pageBytes.store(state->pageBytes);
    g_state.store(state.get());
    g_views.store(state->views);
    g_end.store(end);
    g_begin.store(begin);
    static std::once_flag once;
    std::call_once(once, [] {
        struct sigaction action{};
        action.sa_sigaction = &onWrite;
        action.sa_flags = SA_SIGINFO | SA_RESTART;
        sigemptyset(&action.sa_mask);
        sigaction(SIGSEGV, &action, &g_before);
    });
    m_state = std::move(state);
#else
    (void)memory, (void)size;
#endif
}

PS2GuestSources::~PS2GuestSources()
{
#if defined(__linux__)
    if (!m_state)
        return;
    m_state->protect(0u, m_state->pages.size(), PROT_READ | PROT_WRITE);
    g_begin.store(0u);
    g_end.store(0u);
    g_state.store(nullptr);
#endif
}

std::shared_ptr<PS2GuestSources::Lease> PS2GuestSources::lease()
{
    return m_state ? std::make_shared<Lease>(m_state) : nullptr;
}

const uint8_t *PS2GuestSources::find(const uint8_t *data, uint32_t size, uint64_t &version, Lease &lease)
{
    State &state = *m_state;
    if (size == 0u || data < state.memory || data + size > state.memory + state.size)
        return nullptr;
    const size_t offset = static_cast<size_t>(data - state.memory);
    const size_t first = offset / state.pageBytes, end = (offset + size - 1u) / state.pageBytes + 1u;
    bool ready = true;
    version = 0u;
    for (size_t index = first; index < end; ++index)
    {
        State::Page &page = state.pages[index];
        if (page.current.load(std::memory_order_acquire))
        {
            version = std::max(version, page.version);
            page.uses.fetch_add(1u, std::memory_order_relaxed);
            continue;
        }
        ready = false;
        page.sightings.fetch_add(1u, std::memory_order_relaxed);
    }
    if (!ready)
    {
        const auto due = [&state](size_t index)
        {
            const State::Page &page = state.pages[index];
            return !page.current.load(std::memory_order_acquire) &&
                   page.sightings.load(std::memory_order_relaxed) >= (kSightings << page.writes.load(std::memory_order_relaxed)) &&
                   page.leases.load(std::memory_order_acquire) == 0u;
        };
        for (size_t index = first; index < end;)
        {
            size_t last = index;
            for (; last < end && due(last); ++last)
                state.pages[last].uses.store(0u, std::memory_order_relaxed);
            if (last != index)
                state.copyPages(index, last);
            index = std::max(last, index + 1u);
        }
        return nullptr; // from the next time on
    }
    lease.add(first, end);
    g_bytes.fetch_add(size, std::memory_order_relaxed);
    return state.copy + offset;
}

PS2GuestSourceStats ps2GuestSourceStats()
{
    return {g_bytes.load(std::memory_order_relaxed), g_copiedPages.load(std::memory_order_relaxed),
            g_writtenPages.load(std::memory_order_relaxed)};
}

void ps2GuestMemoryAboutToChange(void *data, size_t size)
{
#if defined(__linux__)
    const auto from = reinterpret_cast<uintptr_t>(data);
    const uintptr_t begin = g_begin.load(std::memory_order_acquire), end = g_end.load(std::memory_order_acquire);
    if (size == 0u || from >= end || from + size <= begin)
        return;
    const size_t pageBytes = g_pageBytes.load(std::memory_order_relaxed);
    const size_t first = (std::max(from, begin) - begin) / pageBytes;
    const size_t last = (std::min(from + size, end) - 1u - begin) / pageBytes;
    for (size_t page = first; page <= last; ++page)
        g_release(g_state.load(std::memory_order_acquire), page);
#else
    (void)data, (void)size;
#endif
}
