#pragma once

#include <cstdint>
#include <mutex>
#include <utility>

// While one exists, the thread that made it keeps the queue of a
// GSThreadedBackend for itself from its first command on, instead of locking it
// for each: a GIF packet is dozens of them. Not across a lock that someone may
// hold while sending commands: make it after taking those.
class GSSubmissionHold
{
public:
    GSSubmissionHold() { ++t_holds; }
    ~GSSubmissionHold()
    {
        if (--t_holds == 0u && t_held)
            std::exchange(t_held, nullptr)->unlock();
    }
    GSSubmissionHold(const GSSubmissionHold &) = delete;
    GSSubmissionHold &operator=(const GSSubmissionHold &) = delete;

    // The queue's side: locks it, unless a hold of this thread has it already.
    class Lock
    {
    public:
        explicit Lock(std::mutex &mutex)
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
        std::mutex *m_mutex = nullptr; // to unlock
    };

private:
    inline static constinit thread_local uint32_t t_holds = 0u;
    inline static constinit thread_local std::mutex *t_held = nullptr;
};
