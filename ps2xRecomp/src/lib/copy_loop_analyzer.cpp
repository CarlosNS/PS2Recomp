#include "ps2recomp/copy_loop_analyzer.h"

#include "ps2recomp/instructions.h"
#include "ps2recomp/types.h"

#include <algorithm>
#include <sstream>

namespace ps2recomp
{
    namespace
    {
        // Two accesses per iteration is what the compiler unrolls to; leave
        // room for four.
        constexpr size_t kMaxAccesses = 4;
        constexpr size_t kMaxInstructions = kMaxAccesses * 2 + 4;

        uint32_t loadWidth(uint32_t opcode)
        {
            switch (opcode)
            {
            case OPCODE_LB:
            case OPCODE_LBU:
                return 1u;
            case OPCODE_LH:
            case OPCODE_LHU:
                return 2u;
            case OPCODE_LW:
            case OPCODE_LWU:
                return 4u;
            case OPCODE_LD:
                return 8u;
            case OPCODE_LQ:
                return 16u;
            default:
                return 0u;
            }
        }

        uint32_t storeWidth(uint32_t opcode)
        {
            switch (opcode)
            {
            case OPCODE_SB:
                return 1u;
            case OPCODE_SH:
                return 2u;
            case OPCODE_SW:
                return 4u;
            case OPCODE_SD:
                return 8u;
            case OPCODE_SQ:
                return 16u;
            default:
                return 0u;
            }
        }

        struct Access
        {
            uint32_t reg = 0;
            uint32_t offset = 0;
            bool stored = false;
        };
    }

    std::optional<CopyLoop> matchCopyLoop(const std::vector<Instruction> &instructions, size_t head)
    {
        CopyLoop loop{};
        std::vector<Access> accesses;
        std::vector<const Instruction *> steps;
        bool haveSource = false;
        bool haveDest = false;
        bool closed = false;

        const size_t limit = std::min(instructions.size(), head + kMaxInstructions);
        for (size_t i = head; i < limit; ++i)
        {
            const Instruction &inst = instructions[i];
            if (inst.address != instructions[head].address + static_cast<uint32_t>(i - head) * 4u || inst.isMmio)
            {
                return std::nullopt;
            }

            const auto stepped = [&](uint32_t reg)
            {
                return std::any_of(steps.begin(), steps.end(),
                                   [reg](const Instruction *step) { return step->rt == reg; });
            };

            if (inst.opcode == OPCODE_BGTZ)
            {
                const uint32_t target = inst.address + 4u + (inst.simmediate << 2);
                if (closed || target != instructions[head].address || i + 1 >= instructions.size())
                {
                    return std::nullopt;
                }
                loop.counter = inst.rs;
                closed = true;
                if (!stepped(loop.counter))
                {
                    return std::nullopt;
                }
                continue; // the delay slot closes the loop
            }

            if (inst.opcode == OPCODE_ADDIU)
            {
                if (inst.rs != inst.rt || inst.rt == 0u || stepped(inst.rt))
                {
                    return std::nullopt;
                }
                steps.push_back(&inst);
            }
            else if (const uint32_t width = loadWidth(inst.opcode))
            {
                const bool sameLoop = !haveSource || (inst.rs == loop.source && width == loop.width);
                const bool freshReg = std::none_of(accesses.begin(), accesses.end(),
                                                   [&](const Access &access) { return access.reg == inst.rt; });
                // A load after a store could read what this iteration wrote;
                // the compiler never emits one.
                if (!sameLoop || !freshReg || haveDest || inst.rt == 0u || stepped(inst.rs) ||
                    accesses.size() == kMaxAccesses)
                {
                    return std::nullopt;
                }
                loop.source = inst.rs;
                loop.width = width;
                haveSource = true;
                accesses.push_back({inst.rt, inst.simmediate, false});
            }
            else if (const uint32_t width = storeWidth(inst.opcode))
            {
                const auto access = std::find_if(accesses.begin(), accesses.end(),
                                                 [&](const Access &candidate) { return candidate.reg == inst.rt; });
                if (access == accesses.end() || access->stored || access->offset != inst.simmediate ||
                    width != loop.width || (haveDest && inst.rs != loop.dest) || stepped(inst.rs))
                {
                    return std::nullopt;
                }
                access->stored = true;
                loop.dest = inst.rs;
                haveDest = true;
            }
            else
            {
                return std::nullopt;
            }

            if (!closed)
            {
                continue;
            }

            // That was the delay slot: check that the pieces fit together.
            loop.step = static_cast<uint32_t>(accesses.size()) * loop.width;
            if (!haveDest || steps.size() != 3u || loop.source == loop.dest ||
                loop.counter == loop.source || loop.counter == loop.dest || loop.source == 0u || loop.dest == 0u)
            {
                return std::nullopt;
            }
            for (size_t slot = 0; slot < accesses.size(); ++slot)
            {
                const Access &access = accesses[slot];
                if (!access.stored || access.offset != slot * loop.width || access.reg == loop.source ||
                    access.reg == loop.dest || access.reg == loop.counter)
                {
                    return std::nullopt;
                }
            }
            for (const Instruction *step : steps)
            {
                const bool pointer = step->rt == loop.source || step->rt == loop.dest;
                const uint32_t expected = pointer ? loop.step : 0xFFFFFFFFu;
                if ((!pointer && step->rt != loop.counter) || step->simmediate != expected)
                {
                    return std::nullopt;
                }
            }
            return loop;
        }
        return std::nullopt;
    }

    std::string copyLoopCall(const CopyLoop &loop)
    {
        std::ostringstream ss;
        ss << "Ps2SkipCopyLoop<" << loop.source << ", " << loop.dest << ", " << loop.counter << ", "
           << loop.step << ", " << loop.width << ">(rdram, ctx, runtime);";
        return ss.str();
    }
}
