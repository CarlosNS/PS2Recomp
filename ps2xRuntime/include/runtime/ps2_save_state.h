#pragma once

#include "ps2x/archive.h"

#include <atomic>
#include <cstdint>
#include <functional>
#include <limits>
#include <string>
#include <vector>

class PS2Runtime;
class EeScheduler;

// Save states: the whole console in one file, taken between two guest turns
// of the EE scheduler and put back when a process starts.
//
// A guest thread is its registers and its stack in guest memory. The host
// stack its recompiled code was running on is not saved: a recompiled function
// can be entered at any point the scheduler hands over at (after a call, at
// the head of a loop, after a system call), so a loaded thread goes on from
// its saved pc, as threads that gave up their host stack always have.
//
// What cannot be written down is a wait or a callback that ends in host code
// (a read from a disc stream, a movie picture, a reply that calls back into
// the game). Those last some milliseconds; a save waits for them to be over.
//
// The files hold game memory. They are the player's own, like a memory card.
namespace ps2x::save
{
    struct Result
    {
        bool ok = false;
        std::string error;
        std::string path;
        uint64_t vsync = 0u;       // the game's time, in vblanks
        uint64_t bytes = 0u;       // of the file
        double waitedMs = 0.0;     // from the request to the save point
        double gameStoppedMs = 0.0;
        double totalMs = 0.0;      // with compressing and writing
    };

    // Saves as soon as the game allows it and calls `done`, on another thread,
    // when the file is there. The game stops only while its memory is copied.
    // Fails when no moment to save comes within a few seconds (during a
    // movie). Any thread.
    void request(std::string path, std::function<void(const Result &)> done = {});
    // The same once the game has reached this vblank. Before the game starts.
    void requestAtVSync(uint64_t vsync, std::string path);
    // Starts the game from this file instead of from its entry point. Before
    // PS2Runtime::run(), with the runtime set up as for a normal start. False,
    // with the reason, when the file is damaged, from another game or from an
    // incompatible version.
    bool loadAtStart(PS2Runtime &runtime, const std::string &path, std::string &error);
    // Whether loadAtStart() would accept the file, asked while a game runs:
    // before leaving it for the saved one. Any thread.
    bool canLoad(PS2Runtime &runtime, const std::string &path, std::string &error);
    // The vblank of the state loadAtStart() accepted, 0 for a normal start.
    uint64_t loadedVSync();

    // What the start of a file says about it, without reading the rest.
    struct Summary
    {
        uint64_t vsync = 0u;
        uint64_t unixTime = 0u;
    };
    // False when the file is missing, damaged or of an incompatible version.
    bool readSummary(const std::string &path, Summary &summary);

    // One piece of state outside the console's own classes: whoever keeps it
    // in file-local variables declares a Section next to them.
    class Section
    {
    public:
        using Serialize = void (*)(Archive &);
        // Why the state cannot be saved right now, at this vblank, or nullptr.
        using Busy = const char *(*)(uint64_t vsync);
        // Bump `version` when what `serialize` reads changes.
        Section(const char *name, uint32_t version, Serialize serialize, Busy busy = nullptr);
    };

    // For the runtime. The scheduler calls these on its own thread.
    extern std::atomic<uint64_t> g_dueVSync; // of the next request, max for none
    inline bool due(uint64_t vsync) noexcept { return vsync >= g_dueVSync.load(std::memory_order_relaxed); }
    void saveIfPossible(PS2Runtime &runtime, EeScheduler &scheduler);
    void loadPending(PS2Runtime &runtime, EeScheduler &scheduler);
    // Waits for files still being written, and answers requests never served.
    void finish();

    // The container the sections travel in, apart for the tests.
    struct Block
    {
        std::string name;
        uint32_t version = 1u;
        std::vector<uint8_t> data;
    };
    struct Contents
    {
        uint32_t gameCrc = 0u;
        bool pal = false;
        uint64_t vsync = 0u;
        uint64_t unixTime = 0u;
        std::vector<Block> blocks;
    };
    std::vector<uint8_t> pack(const Contents &contents);
    Contents unpack(const std::vector<uint8_t> &file); // throws Error
    // From the first 4 KB of a file, which hold its header.
    Summary summarize(const std::vector<uint8_t> &start); // throws Error
    // CRC-32.
    uint32_t checksum(const uint8_t *data, size_t size);
    // LZ4 block format.
    std::vector<uint8_t> compress(const uint8_t *data, size_t size);
    void decompress(const uint8_t *data, size_t size, uint8_t *out, size_t outSize); // throws Error
}
