#pragma once

// Optional CPU placement for small boards where the game thread is the
// critical path and the other threads (raster workers, presentation, audio)
// fill the remaining cores: with every core busy, the game thread is
// preempted all the time.
//
//   PS2X_GAME_CPU=N   the game thread runs on CPU N only, and every other
//                     thread of the process is kept off CPU N.
//   PS2X_GAME_NICE=n  nice value for the game thread (for example -5); needs
//                     the privilege to raise priority.
//
// Linux only; elsewhere, or with the variables unset, nothing changes.

#include <cstdlib>

#if defined(__linux__)
#include <sched.h>
#include <sys/resource.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif

namespace ThreadPlacement
{
    enum class Role
    {
        Game,
        Other,
    };

    inline int gameCpu()
    {
        static const int cpu = []
        {
            const char *value = std::getenv("PS2X_GAME_CPU");
            if (value == nullptr || *value == '\0')
                return -1;
            return std::atoi(value);
        }();
        return cpu;
    }

    inline void apply(Role role)
    {
#if defined(__linux__)
        const int cpu = gameCpu();
        const long online = sysconf(_SC_NPROCESSORS_ONLN);
        if (cpu < 0 || online < 2 || cpu >= online || cpu >= CPU_SETSIZE)
            return;
        cpu_set_t set;
        CPU_ZERO(&set);
        if (role == Role::Game)
        {
            CPU_SET(cpu, &set);
        }
        else
        {
            for (long i = 0; i < online && i < CPU_SETSIZE; ++i)
                if (i != cpu)
                    CPU_SET(static_cast<int>(i), &set);
        }
        sched_setaffinity(0, sizeof(set), &set);
        if (role == Role::Game)
        {
            if (const char *nice = std::getenv("PS2X_GAME_NICE"))
                setpriority(PRIO_PROCESS, static_cast<id_t>(syscall(SYS_gettid)), std::atoi(nice));
        }
#else
        (void)role;
#endif
    }
}
