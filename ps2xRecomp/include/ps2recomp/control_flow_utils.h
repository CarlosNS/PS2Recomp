#ifndef PS2RECOMP_CONTROL_FLOW_UTILS_H
#define PS2RECOMP_CONTROL_FLOW_UTILS_H

#include "ps2recomp/instructions.h"
#include "ps2recomp/types.h"

#include <cstdint>
#include <string_view>

namespace ps2recomp
{
    // Whether translated code can report or change the current PC: the runtime's
    // calls, a call of another function and the throws of what has no
    // translation. Plain instructions and guest memory accesses do not, so the
    // PC is not stored for each of them.
    inline bool needsCurrentPc(std::string_view code)
    {
        return code.find("runtime->") != std::string_view::npos ||
               code.find("runtime)") != std::string_view::npos ||
               code.find("throw ") != std::string_view::npos ||
               code.find("ctx->pc") != std::string_view::npos;
    }

    inline uint32_t buildAbsoluteJumpTarget(uint32_t address, uint32_t target) noexcept
    {
        return ((address + 4u) & 0xF0000000u) | (target << 2);
    }

    inline bool isGuestNop(const Instruction &inst) noexcept
    {
        const bool sllZero =
            inst.opcode == OPCODE_SPECIAL &&
            inst.function == SPECIAL_SLL &&
            inst.rd == 0u &&
            inst.rt == 0u &&
            inst.sa == 0u;

        // Some tests and decoded streams represent a no-op as addiu $zero, $zero, 0.
        const bool addiuZero =
            inst.opcode == OPCODE_ADDIU &&
            inst.rs == 0u &&
            inst.rt == 0u &&
            static_cast<int16_t>(inst.simmediate) == 0;

        return sllZero || addiuZero;
    }
}

#endif // PS2RECOMP_CONTROL_FLOW_UTILS_H
