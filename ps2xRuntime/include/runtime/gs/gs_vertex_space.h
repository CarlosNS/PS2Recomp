#pragma once

// A queue that lets the vertices be written where they stay: the programs of
// VU1 send fifteen thousand packets a picture of a few vertices each, and
// gathering those of each packet first took as long as decoding them.
//
// Apart from gs_backend.h so that the recompiled game, which includes that one,
// does not have to be built again.

#include "runtime/gs/gs_types.h"

#include <cstdint>

// Room for primitives of a run (see GSRunPrimitives).
struct GSVertexSpace
{
    GSVertex *vertices;
    uint32_t *firsts;
    uint32_t base; // what vertices[0] is called in `firsts`
};

class GSVertexSpaceBackend
{
public:
    virtual ~GSVertexSpaceBackend() = default;

    // Room for primitives of `corners` vertices with the state of the last ones,
    // or with `state` if there is one. vertices[-2] and [-1] are the last two
    // sent. False: there is none, and nothing was done. The caller has a
    // GSSubmissionHold, and takes the room or leaves it before anything else.
    virtual bool AskForSpace(const GSDrawState *state, uint32_t corners, uint32_t vertices, uint32_t primitives,
                             GSVertexSpace &space) = 0;
    // The first of them are primitives now.
    virtual void TakeSpace(uint32_t vertices, uint32_t primitives) = 0;
};
