#pragma once

#include <cstdint>

// What the geometry thread (ps2_geometry_thread.h) has done since start, all
// zero when it is off. Apart from the class for the same reason as
// gs_frame_stats.h: its header reaches the whole recompiled corpus.
struct Ps2GeometryStats
{
    uint64_t jobs = 0u;
    uint64_t bytes = 0u;
    uint64_t drains = 0u;     // times the EE thread waited for it to finish
    uint64_t busyNanos = 0u;  // working
    uint64_t fullNanos = 0u;  // the EE thread waiting for room in the queue
    uint64_t drainNanos = 0u; // the EE thread waiting for it to finish
};

Ps2GeometryStats ps2GeometryStats();

// The queue between it and the thread that runs the GS backend, likewise.
struct Ps2GsQueueStats
{
    uint64_t fullNanos = 0u; // whoever sends waiting for room
    uint64_t idleNanos = 0u; // the worker waiting for something to do
};

Ps2GsQueueStats ps2GsQueueStats();
