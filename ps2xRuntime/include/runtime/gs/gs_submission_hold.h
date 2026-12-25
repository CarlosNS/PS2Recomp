#pragma once

#include <cstdint>
#include <mutex>
#include <utility>

// While one exists, the thread that made it keeps a lock from the first time it
// takes it on, instead of locking for each thing.
template <class Mutex>
class GSHold
{
public:
    GSHold() { ++t_holds; }
    ~GSHold()
    {
        if (--t_holds == 0u && t_held)
            std::exchange(t_held, nullptr)->unlock();
    }
    GSHold(const GSHold &) = delete;
    GSHold &operator=(const GSHold &) = delete;

    // Locks it, unless a hold of this thread has it already.
    class Lock
    {
    public:
        explicit Lock(Mutex &mutex)
        {
            if (t_held == &mutex)
                return;
            mutex.lock();
            if (t_holds != 0u && !t_held)
                t_held = &mutex;
            else
                m_mutex = &mutex;
        }
        ~Lock()
        {
            if (m_mutex)
                m_mutex->unlock();
        }
        Lock(const Lock &) = delete;
        Lock &operator=(const Lock &) = delete;

    private:
        Mutex *m_mutex = nullptr; // to unlock
    };

private:
    inline static constinit thread_local uint32_t t_holds = 0u;
    inline static constinit thread_local Mutex *t_held = nullptr;
};

// The queue of a GSThreadedBackend: a GIF packet is dozens of commands, and a
// program of VU1 sends several packets. Not across a lock that someone may hold
// while sending commands: make it after taking those.
using GSSubmissionHold = GSHold<std::mutex>;
// The state of GS, which is taken before the queue.
using GSStateHold = GSHold<std::recursive_mutex>;
