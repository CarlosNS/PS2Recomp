#pragma once

// A backend that takes runs of primitives which share their state. DQ8 sends
// tens of thousands of triangles per frame, nearly all with the state of the
// one before; copying that state from thread to thread and comparing it again
// for each of them cost more than the triangles.
//
// Apart from gs_backend.h so that the recompiled game, which includes that one,
// does not have to be built again.

#include "runtime/gs/gs_types.h"

#include <array>
#include <cstddef>
#include <cstdint>

struct GSRunPrimitive
{
    std::array<GSVertex, 3> vertices;
    uint8_t vertexCount;
};

class GSRunBackend
{
public:
    virtual ~GSRunBackend() = default;

    // The same as a Submit() for each primitive, in order.
    virtual void SubmitRun(const GSDrawState &state, const GSRunPrimitive *primitives, size_t count) = 0;
};
