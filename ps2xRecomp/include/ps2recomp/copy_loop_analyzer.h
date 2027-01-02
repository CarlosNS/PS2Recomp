#ifndef PS2RECOMP_COPY_LOOP_ANALYZER_H
#define PS2RECOMP_COPY_LOOP_ANALYZER_H

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace ps2recomp
{
    struct Instruction;

    // The loop ee-gcc writes for a struct assignment that is too long to
    // unroll: a few loads through one pointer, the matching stores through
    // another, both pointers stepped by the bytes copied and a counter that
    // goes down to zero in a BGTZ.
    struct CopyLoop
    {
        uint32_t source = 0;  // GPR holding the address read
        uint32_t dest = 0;    // GPR holding the address written
        uint32_t counter = 0; // GPR holding the iterations left
        uint32_t step = 0;    // bytes copied per iteration
        uint32_t width = 0;   // bytes per access
    };

    // The copy loop whose first instruction is instructions[head], if there is
    // one. Everything in the loop, delay slot included, belongs to the copy.
    std::optional<CopyLoop> matchCopyLoop(const std::vector<Instruction> &instructions, size_t head);

    // The runtime call that does all the iterations but the last in one go.
    std::string copyLoopCall(const CopyLoop &loop);
}

#endif // PS2RECOMP_COPY_LOOP_ANALYZER_H
