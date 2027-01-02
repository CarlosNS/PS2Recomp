#ifndef PS2_GUEST_MEMORY_H
#define PS2_GUEST_MEMORY_H

#include <array>
#include <cstddef>
#include <cstdint>

#include "runtime/ps2_memory.h"

// Main RAM and the scratchpad in the host's memory as the EE sees them: four
// gigabytes of addresses from rdram on, with RAM at each of its places and the
// scratchpad at its own, and nothing anywhere else. Translated code can add a
// guest address to rdram and be done.
//
// An access to nothing (a hardware register, a pointer gone wrong) raises
// SIGSEGV. The handler has it made by Ps2SlowRead/Ps2SlowWrite, outside of the
// signal, and the code goes on after it. That costs microseconds: the
// recompiler has the addresses it can tell call the runtime instead, and its
// [mmio] table is for those it cannot.
#ifndef PS2X_DIRECT_MEMORY
#if defined(__linux__) && defined(__aarch64__)
#define PS2X_DIRECT_MEMORY 1
#else
#define PS2X_DIRECT_MEMORY 0
#endif
#endif

class PS2Runtime;

// Where main RAM is seen: as it is, uncached, uncached accelerated, and
// through the kernel's two segments.
inline constexpr std::array<uint32_t, 5> kPs2RamViews = {0x00000000u, 0x20000000u, 0x30000000u, 0x80000000u, 0xA0000000u};

struct PS2GuestMemory
{
    uint8_t *ram = nullptr;
    uint8_t *scratchpad = nullptr;
};

// Cleared to zero. Without the views where the host has no way to make them,
// or for another size than the console's; ram is null if there is no memory.
PS2GuestMemory ps2AllocateGuestMemory(size_t ramSize);
void ps2FreeGuestMemory(PS2GuestMemory &memory);

// Whether ram has its views (above).
bool ps2GuestMemoryHasViews(const uint8_t *ram);

// Who makes the accesses that fault.
void ps2SetGuestMemoryRuntime(PS2Runtime *runtime);

// Accesses that had to be made that way, since the start.
uint64_t ps2GuestMemoryFaults();

#endif // PS2_GUEST_MEMORY_H
