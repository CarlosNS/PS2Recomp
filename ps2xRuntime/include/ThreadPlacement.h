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
//   PS2X_THREADS=...  any thread by its name, as in GSWorker=2/-10,GpuSubmit=/-5:
//                     its CPU and its nice value, either of which may be left
//                     out. Threads it creates later start with the same.
//
// Linux only; elsewhere, or with the variables unset, nothing changes.

#include <algorithm>
#include <cstdlib>
#include <string>
#include <string_view>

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

    // Called by a thread that has just been given its name.
    inline void applyNamed(std::string_view name)
    {
#if defined(__linux__)
        static const std::string places = []
        {
            const char *value = std::getenv("PS2X_THREADS");
            return std::string(value != nullptr ? value : "");
        }();
        for (size_t at = 0; at < places.size();)
        {
            const size_t end = std::min(places.find(',', at), places.size());
            const std::string place = places.substr(at, end - at);
            at = end + 1;
            const size_t equals = place.find('=');
            if (equals == std::string::npos || std::string_view(place).substr(0, equals) != name)
                continue;
            const size_t slash = place.find('/', equals);
            const int cpu = std::atoi(place.c_str() + equals + 1);
            if (place.size() > equals + 1 && place[equals + 1] != '/' && cpu >= 0 && cpu < CPU_SETSIZE)
            {
                cpu_set_t set;
                CPU_ZERO(&set);
                CPU_SET(cpu, &set);
                sched_setaffinity(0, sizeof(set), &set);
            }
            if (slash != std::string::npos)
                setpriority(PRIO_PROCESS, static_cast<id_t>(syscall(SYS_gettid)), std::atoi(place.c_str() + slash + 1));
        }
#else
        (void)name;
#endif
    }
}
