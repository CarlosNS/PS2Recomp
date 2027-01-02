#ifndef PS2_GEOMETRY_THREAD_H
#define PS2_GEOMETRY_THREAD_H

#include <atomic>
#include <cfenv>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <functional>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

#include "runtime/ps2_guest_sources.h"

// Runs everything the game sends to VIF1 and the GIF -- UNPACKs, VU1 programs
// and the GS frontend -- on a thread of its own, in the order it was sent.
//
// It does not change what the game observes: a DMA transfer already completed
// the moment it was started, so the EE thread only has to keep a copy of the
// data. What does flow back (GS SIGNAL/FINISH/LABEL, VU1 memory, GS local
// memory) waits for the queue to run dry first, see PS2Memory::syncGeometry.
// The one exception is the VIF1 interrupt, which a game waits for before it
// goes on (DQ8 does, for every list): the EE thread finds it in the list and
// takes it when it would have without the thread.
class PS2GeometryThread
{
public:
    // Walks VIF1 lists without running them, for the i bit of their commands.
    class InterruptScan
    {
    public:
        // `kept`: what was left out of the data. False in `keptFits` if a
        // piece is not all that a DIRECT command takes; the search is no good
        // then.
        bool find(const uint8_t *data, uint32_t sizeBytes, const std::vector<PS2KeptPiece> *kept = nullptr,
                  bool *keptFits = nullptr);
        void setCycle(uint32_t cycle) { m_cycle = cycle; }

        // The same bit by bit, while the data is being put together.
        struct Place
        {
            uint64_t position = 0u; // of the next command
            size_t kept = 0u;       // pieces gone by
            bool found = false;
        };
        // Through the commands that start before `end`, all there by now.
        void advance(const uint8_t *data, uint64_t end, const std::vector<PS2KeptPiece> *kept, Place &place);

    private:
        uint32_t m_cycle = 0u; // STCYCL, which sizes an UNPACK's data
    };

    struct Transfer
    {
        bool vif1 = false; // otherwise GIF PATH3
        std::vector<uint8_t> data;
        std::vector<PS2KeptPiece> kept; // left out of the data
        std::shared_ptr<const void> lease; // on those
    };
    // The transfers one DMA start hands over, processed as one.
    using Process = std::function<void(std::vector<Transfer> &)>;

    explicit PS2GeometryThread(Process process);
    ~PS2GeometryThread();

    // An empty buffer, reused so that its memory stays mapped.
    std::vector<uint8_t> acquireBuffer();

    // Called from the EE thread. Waits while the queue holds more than it may.
    void submit(std::vector<Transfer> &&transfers);
    // The same with transfers that are not there yet: `gather` puts them
    // together on one more thread, from now on, and their place in the queue
    // is taken at once. `bytes`: about how many they will be. Only one at a
    // time, see waitGathered.
    void submitLater(size_t bytes, std::function<void(std::vector<Transfer> &)> gather);
    // Returns once `gather` has run, with what it threw. Any thread but these two.
    void waitGathered();
    // Runs `call` after everything submitted so far, without waiting for it.
    void post(std::function<void()> call);
    // Runs `call` after everything submitted so far and returns when it has
    // run. Any thread but this one.
    void runInOrder(const std::function<void()> &call);
    // Returns once everything submitted so far has run.
    void drain();

    // True on the geometry thread itself.
    static bool isCurrent();

    // The EE thread's.
    InterruptScan &interruptScan() { return m_interruptScan; }
    std::unique_ptr<PS2GuestSources> &sources() { return m_sources; }

    // The list on its way since PS2Memory::startList. The EE thread's, but for
    // `end` and `interrupt`, which are there after waitGathered.
    struct List
    {
        bool underWay = false;
        size_t bytes = 0u; // of the last one, with what was left out
        struct Registers
        {
            uint32_t chcr = 0u, tadr = 0u, asr0 = 0u, asr1 = 0u;
        } end;
        bool interrupt = false;
    };
    List &list() { return m_list; }

    // The transfer under way, on the thread that processes it.
    const Transfer *current = nullptr;

    struct Stats
    {
        uint64_t jobs = 0u, bytes = 0u, drains = 0u;
        uint64_t busyNanos = 0u;    // the thread working
        uint64_t fullNanos = 0u;    // the EE thread waiting for room
        uint64_t drainNanos = 0u;   // the EE thread waiting for it to run dry
    };
    Stats stats() const;

private:
    struct Gathering
    {
        std::function<void(std::vector<Transfer> &)> gather;
        std::vector<Transfer> transfers;
        std::exception_ptr error;
        bool done = false;
    };
    void gatherLists();
    struct Job
    {
        std::vector<Transfer> transfers;
        std::function<void()> posted;
        const std::function<void()> *call = nullptr;
        std::exception_ptr *error = nullptr; // of `call`
        size_t bytes = 0u;
        std::fenv_t environment;
        std::shared_ptr<Gathering> gathering; // of `transfers`
    };
    void run();
    uint64_t push(Job &&job, bool limited);
    void waitFor(uint64_t ticket, bool counted);
    void rethrow();

    Process m_process;
    mutable std::mutex m_mutex;
    std::condition_variable m_work, m_progress;
    std::vector<Job> m_pending;
    std::vector<std::vector<uint8_t>> m_spare;
    size_t m_capacity;
    size_t m_queuedBytes = 0u;
    uint64_t m_submitted = 0u;
    std::atomic<uint64_t> m_done{0u};
    uint32_t m_waiting = 0u;
    bool m_sleeping = false;
    bool m_stopping = false;
    std::exception_ptr m_error;
    InterruptScan m_interruptScan;
    std::unique_ptr<PS2GuestSources> m_sources;
    Stats m_stats;
    List m_list;
    std::mutex m_gatherMutex;
    std::condition_variable m_gatherWork, m_gathered;
    std::shared_ptr<Gathering> m_gathering; // the last one
    bool m_gatherStopping = false;
    std::thread m_gatherer; // from the first submitLater on
    std::thread m_thread;
};

#endif // PS2_GEOMETRY_THREAD_H
