#ifndef PS2_VU1_STILL_H
#define PS2_VU1_STILL_H

// Runs of VU1 programs that repeat those of the picture before.
//
// While the camera and an object stand still, a program gets the same matrix,
// the same vertices and the same registers as a picture ago, and so writes the
// same packets. The second time that a run looks like one of an earlier picture
// it is done by the tracked program, which notes the quadwords of VU memory it
// reads and writes. All it read is kept, with what it left. From then on, where
// every bit it would read is the same, what it left is copied and its packets
// are kicked, and the program does not run.
//
// Where the camera moves no matrix comes back, and looking costs a comparison
// for each run.

#include "ps2_vu1_static.h"

namespace ps2_vu_static
{
#if PS2_VU_STATIC_SUPPORTED
// The size of the GIF packet at an address of VU memory, through its last
// GIFtag's data; 0 when it is not one PATH1 can take.
uint32_t packetSize(const uint8_t *data, uint32_t address);

// False, with nothing done, if the program has to run. `ended` is what it
// returned otherwise.
bool runStill(const Lookup &lookup, Context &context, bool &ended);
#endif
}

#endif
