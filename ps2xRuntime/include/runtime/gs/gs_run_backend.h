#pragma once

// A backend that takes runs of primitives which share their state. DQ8 sends
// tens of thousands of triangles per frame, nearly all with the state of the
// one before; copying that state from thread to thread and comparing it again
// for each of them cost more than the triangles.
//
// Apart from gs_backend.h so that the recompiled game, which includes that one,
// does not have to be built again.

#include "runtime/gs/gs_types.h"

#include <cstddef>
#include <cstdint>

// The primitives of a run. Each is `corners` vertices from its place in
// `firsts`; one that goes on a strip starts at the second vertex of the one
// before, so what they share is there once.
struct GSRunPrimitives
{
    const GSVertex *vertices;
    const uint32_t *firsts;
    size_t count;
    uint32_t corners;
};

class GSRunBackend
{
public:
    virtual ~GSRunBackend() = default;

    // The same as a Submit() for each primitive, in order.
    virtual void SubmitRun(const GSDrawState &state, const GSRunPrimitives &primitives) = 0;
};
