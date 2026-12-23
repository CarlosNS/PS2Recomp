#ifndef PS2_GUEST_SOURCES_H
#define PS2_GUEST_SOURCES_H

#include <cstddef>
#include <cstdint>
#include <memory>

// Copies of the guest memory a game sends to the GS over and over.
//
// DQ8 sends its textures again for every picture: 3 MB in a battle, nine
// tenths of all it sends, from the same places and with the same bytes. Each
// of them went from thread to thread as a new copy. Here every page of memory
// they lie in is copied once, and made read only: until the game writes to
// it, the copy stands for it and nobody has to move the bytes.
//
// The copy lies at the same distance from its neighbours as the original, so
// pieces that follow each other in guest memory do so here too. Those who use
// one hold a lease; a page that changed is copied again only when nobody has
// a lease on it, and one that changes often is left alone for longer and
// longer.
class PS2GuestSources
{
public:
    PS2GuestSources(uint8_t *memory, size_t size);
    ~PS2GuestSources(); // everything can be written to again
    PS2GuestSources(const PS2GuestSources &) = delete;
    PS2GuestSources &operator=(const PS2GuestSources &) = delete;

    class Lease;
    std::shared_ptr<Lease> lease();

    // The copy that stands for these bytes, or null while there is none. It
    // does not change as long as the lease exists. A place whose version is
    // the same has the same bytes. One thread at a time.
    const uint8_t *find(const uint8_t *data, uint32_t size, uint64_t &version, Lease &lease);

private:
    struct State;
    std::shared_ptr<State> m_state;
};

// Since the start: bytes that needed no copy, pages copied, and pages the game
// wrote to after that.
struct PS2GuestSourceStats
{
    uint64_t bytes = 0u, copiedPages = 0u, writtenPages = 0u;
};
PS2GuestSourceStats ps2GuestSourceStats();

// Before the kernel writes into guest memory (a read() straight into it): it
// would fail there, where the game's own writes are noticed. Any pointer.
void ps2GuestMemoryAboutToChange(void *data, size_t size);

// Data of a transfer that did not go into its buffer: a VIF1 DIRECT command
// at the end of what precedes `position` there takes all of it.
struct PS2KeptPiece
{
    uint32_t position = 0u;
    uint32_t size = 0u;
    const uint8_t *data = nullptr;
    uint64_t version = 0u;
};

#endif // PS2_GUEST_SOURCES_H
