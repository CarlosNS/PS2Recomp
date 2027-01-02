#!/usr/bin/env python3
"""Compile whole VU1 programs to C++ with their timing resolved here.

Takes the same inputs as compile_vu_programs.py: directories recorded with
PS2_VU_PROGRAM_PROFILE set. The walk through a program carries the state of
the pipelines (which results are due, and in how many cycles), and a block is
emitted once for each state it is reached in. Stalls therefore cost nothing at
run time, and results that become visible late (Q, P, MAC and CLIP) are plain
assignments between the right two pairs. ps2_vu1_static.h has the operations.

A region is the code one entry reaches without following register jumps. Programs
that were loaded together share one function. So do all subroutines called through
such jumps, whether the address is a constant or comes from VU memory: a game loads
a program and its subroutines apart from each other and pairs them freely, so each
function holds every subroutine recorded, as a bank of its own, and enters the one
that is loaded. No recording has to hold a pairing for it to run.

The output is generated from game microcode and must stay local.
"""

import argparse
import importlib.util
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.dont_write_bytecode = True
_spec = importlib.util.spec_from_file_location(
    "compile_vu_programs", Path(__file__).resolve().parent / "compile_vu_programs.py")
compiler = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = compiler # images are handed to worker processes
_spec.loader.exec_module(compiler)

PAIRS = compiler.PAIRS
# Block versions of one function. A program whose states keep multiplying is left
# to compile_vu_programs.py's routines, which track their timing at run time.
MAX_VERSIONS = 6000
MAX_REGIONS = 128 # as many as ps2_vu_static::RegionSet holds
JALR = 0x25
VF_LATENCY = 4
FLAG_LATENCY = 4
ALL_LANES = 15
LANES = {8: 0, 4: 1, 2: 2, 1: 3}

UPPER_BC = {0x00: "ADD", 0x04: "SUB", 0x08: "MADD", 0x0C: "MSUB", 0x10: "MAX", 0x14: "MINI", 0x18: "MUL"}
UPPER = {0x1C: ("MUL", "q"), 0x1D: ("MAX", "i"), 0x1E: ("MUL", "i"), 0x1F: ("MINI", "i"),
         0x20: ("ADD", "q"), 0x21: ("MADD", "q"), 0x22: ("ADD", "i"), 0x23: ("MADD", "i"),
         0x24: ("SUB", "q"), 0x25: ("MSUB", "q"), 0x26: ("SUB", "i"), 0x27: ("MSUB", "i"),
         0x28: ("ADD", "v"), 0x29: ("MADD", "v"), 0x2A: ("MUL", "v"), 0x2B: ("MAX", "v"),
         0x2C: ("SUB", "v"), 0x2D: ("MSUB", "v"), 0x2E: ("OPMSUB", "v"), 0x2F: ("MINI", "v")}
UPPER_SPECIAL = {0x10: ("ITOF", 0), 0x11: ("ITOF", 4), 0x12: ("ITOF", 12), 0x13: ("ITOF", 15),
                 0x14: ("FTOI", 0), 0x15: ("FTOI", 4), 0x16: ("FTOI", 12), 0x17: ("FTOI", 15),
                 0x1D: ("ABS", 0), 0x1F: ("CLIP", 0), 0x2F: ("NOP", 0), 0x30: ("NOP", 0)}
UPPER_ACC = {0x1C: ("MUL", "q"), 0x1E: ("MUL", "i"), 0x20: ("ADD", "q"), 0x21: ("MADD", "q"),
             0x22: ("ADD", "i"), 0x23: ("MADD", "i"), 0x24: ("SUB", "q"), 0x25: ("MSUB", "q"),
             0x26: ("SUB", "i"), 0x27: ("MSUB", "i"), 0x28: ("ADD", "v"), 0x29: ("MADD", "v"),
             0x2A: ("MUL", "v"), 0x2C: ("SUB", "v"), 0x2D: ("MSUB", "v"), 0x2E: ("OPMULA", "v")}
FMAC = {"ADD", "SUB", "MADD", "MSUB", "MUL", "OPMULA", "OPMSUB"}
LOWER = {0x00: "LQ", 0x01: "SQ", 0x04: "ILW", 0x05: "ISW", 0x08: "IADDIU", 0x09: "ISUBIU", 0x10: "FCEQ",
         0x11: "FCSET", 0x12: "FCAND", 0x13: "FCOR", 0x18: "FMEQ", 0x1A: "FMAND", 0x1B: "FMOR", 0x1C: "FCGET",
         0x20: "B", 0x21: "BAL", 0x24: "JR", 0x25: "JALR", 0x28: "IBEQ", 0x29: "IBNE", 0x2C: "IBLTZ",
         0x2D: "IBGTZ", 0x2E: "IBLEZ", 0x2F: "IBGEZ"}
LOWER_DIRECT = {0x30: "IADD", 0x31: "ISUB", 0x32: "IADDI", 0x34: "IAND", 0x35: "IOR"}
LOWER_SPECIAL = {0x30: "MOVE", 0x31: "MR32", 0x34: "LQI", 0x35: "SQI", 0x36: "LQD", 0x37: "SQD", 0x38: "DIV",
                 0x39: "SQRT", 0x3A: "RSQRT", 0x3B: "WAITQ", 0x3C: "MTIR", 0x3D: "MFIR", 0x3E: "ILWR",
                 0x3F: "ISWR", 0x64: "MFP", 0x68: "XTOP", 0x69: "XITOP", 0x6C: "XGKICK", 0x70: "ESADD",
                 0x71: "ERSADD", 0x72: "ELENG", 0x73: "ERLENG", 0x74: "EATANxy", 0x75: "EATANxz", 0x76: "ESUM",
                 0x78: "ESQRT", 0x79: "ERSQRT", 0x7A: "ERCPR", 0x7B: "WAITP", 0x7C: "ESIN", 0x7D: "EATAN",
                 0x7E: "EEXP"}
FDIV = {"DIV": 7, "SQRT": 7, "RSQRT": 13}
EFU = {"ESADD": 11, "ERSADD": 18, "ELENG": 18, "ERLENG": 24, "EATANxy": 54, "EATANxz": 54, "ESUM": 12, "ESQRT": 12,
       "ERSQRT": 18, "ERCPR": 12, "ESIN": 29, "EATAN": 54, "EEXP": 44}
EFU_LANES = {"ESADD": 14, "ERSADD": 14, "ELENG": 14, "ERLENG": 14, "EATANxy": 12, "EATANxz": 10, "ESUM": 15}
CONDITIONS = {"IBEQ": "==", "IBNE": "!=", "IBLTZ": "< 0", "IBGTZ": "> 0", "IBLEZ": "<= 0", "IBGEZ": ">= 0"}
USES_MEMORY = {"LQ", "SQ", "ILW", "ISW", "LQI", "SQI", "LQD", "SQD", "ILWR", "ISWR", "XGKICK"}
# A conditional branch right after one of these reads the register's old value.
DELAYS_BRANCH = {"IADDIU", "ISUBIU", "IADD", "ISUB", "IADDI", "IAND", "IOR", "LQI", "LQD", "SQI", "SQD", "MTIR"}


class Unsupported(Exception):
    pass


def bank_of(index):
    """Index of the first pair of the bank that holds a pair."""
    return index - index % PAIRS


class Op:
    """One half of an instruction pair: its operands, results and latency."""

    def __init__(self, name=""):
        self.name = name
        self.dest = 0
        self.fs = self.ft = 0
        self.source = None        # second operand of an FMAC: v, bc, q or i
        self.lane = 0             # its lane for bc
        self.shift = 0            # fixed point bits of ITOF and FTOI
        self.acc = False          # writes ACC
        self.vf_read = []         # (register, lanes)
        self.vf_write = (0, 0)
        self.vi_read = []
        self.vi_write = 0
        self.vi_latency = 1
        self.word = 0


def decode_upper(word):
    code = word & 0x3F
    op = Op()
    op.word = word
    op.dest, op.ft, op.fs = (word >> 21) & 15, (word >> 16) & 31, (word >> 11) & 31
    target = (word >> 6) & 31
    if code >= 0x3C:
        special = (word & 3) | ((word >> 4) & 0x7C)
        if special in UPPER_SPECIAL:
            op.name, op.shift = UPPER_SPECIAL[special]
            if op.name == "NOP":
                op.name = ""
            elif op.name == "CLIP":
                op.vf_read = [(op.fs, 14), (op.ft, 1)]
            else:
                op.vf_read = [(op.fs, op.dest)]
                op.vf_write = (op.ft, op.dest)
            return op
        op.acc = True
        if special in UPPER_ACC:
            op.name, op.source = UPPER_ACC[special]
        elif special < 0x10 or 0x18 <= special < 0x1C:
            op.name, op.source, op.lane = UPPER_BC[special & ~3], "bc", special & 3
        else:
            return None
    elif code in UPPER:
        op.name, op.source = UPPER[code]
    elif code < 0x1C:
        op.name, op.source, op.lane = UPPER_BC[code & ~3], "bc", code & 3
    else:
        return None
    if op.name in ("OPMULA", "OPMSUB"):
        if op.dest & 1:
            return None
        op.vf_read = [(op.fs, op.dest), (op.ft, 14)]
    else:
        op.vf_read = [(op.fs, op.dest)]
        if op.source == "bc":
            op.vf_read.append((op.ft, 8 >> op.lane))
        elif op.source == "v":
            op.vf_read.append((op.ft, op.dest))
    if not op.acc:
        op.vf_write = (target, op.dest)
    return op


def decode_lower(word):
    op = Op()
    op.word = word
    if word in (0, 0x8000033C):
        return op
    code = word >> 25
    if code == 0x40:
        direct = word & 0x3F
        name = LOWER_DIRECT.get(direct) if direct < 0x3C else LOWER_SPECIAL.get(compiler.lower_special(word))
    else:
        name = LOWER.get(code)
    if name is None:
        return None
    op.name = name
    op.dest, op.ft, op.fs = (word >> 21) & 15, (word >> 16) & 31, (word >> 11) & 31
    vt, vs, vd = op.ft & 15, op.fs & 15, (word >> 6) & 15
    fs_lane, ft_lane = 8 >> ((word >> 21) & 3), 8 >> ((word >> 23) & 3)
    if name == "LQ":
        op.vi_read, op.vf_write = [vs], (op.ft, op.dest)
    elif name == "SQ":
        op.vi_read, op.vf_read = [vt], [(op.fs, op.dest)]
    elif name in ("ILW", "ILWR"):
        op.vi_read, op.vi_write, op.vi_latency = [vs], vt, 4
    elif name in ("ISW", "ISWR"):
        op.vi_read = [vs, vt]
    elif name in ("IADDIU", "ISUBIU", "IADDI", "FMEQ", "FMAND", "FMOR"):
        op.vi_read, op.vi_write = [vs], vt
    elif name in ("FCEQ", "FCAND", "FCOR"):
        op.vi_write = 1
    elif name in ("FCGET", "BAL", "XTOP", "XITOP"):
        op.vi_write = vt
    elif name in ("JR", "XGKICK", "IBLTZ", "IBGTZ", "IBLEZ", "IBGEZ"):
        op.vi_read = [vs]
    elif name == "JALR":
        op.vi_read, op.vi_write = [vs], vt
    elif name in ("IBEQ", "IBNE"):
        op.vi_read = [vs, vt]
    elif name in ("IADD", "ISUB", "IAND", "IOR"):
        op.vi_read, op.vi_write = [vs, vt], vd
    elif name in ("MOVE", "MR32"):
        op.vf_read, op.vf_write = [(op.fs, ALL_LANES if name == "MR32" else op.dest)], (op.ft, op.dest)
    elif name in ("LQI", "LQD"):
        op.vi_read, op.vi_write, op.vf_write = [vs], vs, (op.ft, op.dest)
    elif name in ("SQI", "SQD"):
        op.vi_read, op.vi_write, op.vf_read = [vt], vt, [(op.fs, op.dest)]
    elif name in ("DIV", "RSQRT"):
        op.vf_read = [(op.fs, fs_lane), (op.ft, ft_lane)]
    elif name == "SQRT":
        op.vf_read = [(op.ft, ft_lane)]
    elif name == "MTIR":
        op.vf_read, op.vi_write = [(op.fs, fs_lane)], vt
    elif name == "MFIR":
        op.vi_read, op.vf_write = [vs], (op.ft, op.dest)
    elif name == "MFP":
        op.vf_write = (op.ft, op.dest)
    elif name in EFU:
        op.vf_read = [(op.fs, EFU_LANES.get(name, fs_lane))]
    return op


class Region:
    """The code one entry reaches, as {pair index: Pair}."""

    def __init__(self, pairs, entry):
        self.entry = entry
        self.pairs = {}
        self.called = set()    # constant addresses of the subroutines it calls
        self.subroutine = False # it goes back to a caller it does not hold
        # Whether each start is reached with every call on the way returned from.
        work, seen = [(entry, True)], set()
        while work:
            start, outermost = work.pop()
            if (start, outermost) in seen or start >= PAIRS:
                continue
            seen.add((start, outermost))
            routine = compiler.Routine(pairs, start)
            for index in routine.footprint():
                self.pairs[index] = pairs[index]
            for body, terminator in routine.blocks.values():
                if terminator[0] not in ("call", "jump"):
                    continue
                target = terminator[1]
                if terminator[0] == "jump":
                    if target is not None:
                        work.append((target, outermost))
                    elif outermost:
                        self.subroutine = True
                    continue
                work.append((body[-2] + 2, outermost))
                if pairs[body[-2]].op != JALR:
                    work.append((target, False))
                elif target is not None:
                    self.called.add(target)
        self.key = (entry, tuple((index, self.pairs[index].word) for index in sorted(self.pairs)))


def uses_memory(words):
    """Whether any of these pairs' instruction words touches VU memory."""
    for word in words:
        lower = Op() if word >> 63 else decode_lower(word & 0xFFFFFFFF)
        if lower is None or lower.name in USES_MEMORY:
            return True
    return False


class Code:
    """Microcode decoded where a program can reach it.

    Bank 0 holds the programs, and each further bank one subroutine region. A
    pair's index counts on through the banks.
    """

    def __init__(self, banks):
        self.pairs = {}
        for bank, pairs in enumerate(banks):
            for index, pair in pairs.items():
                self.pairs[bank * PAIRS + index] = pair
        self.cache = {}

    def branch_target(self, index):
        return bank_of(index) + self.pairs[index].branch_target(index % PAIRS)

    def constant_target(self, start, index):
        target = compiler.constant_target(self.pairs, start, index)
        return None if target is None else bank_of(index) + target

    def at(self, index):
        """The pair's upper and lower halves, or None where a program cannot go on."""
        if index not in self.pairs:
            return None
        if index not in self.cache:
            pair = self.pairs[index]
            upper = decode_upper(pair.upper)
            lower = Op() if pair.immediate else decode_lower(pair.lower)
            self.cache[index] = None if upper is None or lower is None else (upper, lower)
        return self.cache[index]

    def runs(self, index):
        """Whether the pair, and the delay slot it may have, can be compiled."""
        if self.at(index) is None:
            return False
        pair = self.pairs[index]
        if pair.branch or pair.ebit:
            if index % PAIRS == PAIRS - 1 or self.at(index + 1) is None:
                return False
            delay = self.pairs[index + 1]
            return not delay.branch and not delay.ebit
        return True


class Flow:
    """Where control can go in an image: leaders, call returns and predecessors."""

    def __init__(self, code, entries, subroutines):
        self.code = code
        self.entries = entries
        self.subroutines = subroutines # where jumps to unknown addresses can go
        self.leaders = set(entries) | set(subroutines)
        self.returns = defaultdict(set) # link register -> return sites
        self.targets = {}               # register jump -> its constant target or None
        self.before = defaultdict(set)  # node -> nodes that issue right before it
        self.jumps = {}                 # register jump node -> its register, name and constant target or None
        # A node is (pair, branch whose delay slot it is or None).
        work, seen = [(entry, None) for entry in self.entries], set()
        while work:
            node = work.pop()
            if node not in seen:
                seen.add(node)
                for successor in self.after(node):
                    self.before[successor].add(node)
                    work.append(successor)
            if not work:
                work = self.jump_edges(seen)

    def after(self, node):
        index, branch = node
        pairs = self.code.pairs
        if branch is None:
            if not self.code.runs(index):
                return []
            pair = pairs[index]
            if pair.branch or pair.ebit:
                return [(index + 1, index)]
            return [(index + 1, None)]
        pair = pairs[branch]
        if pair.ebit or not pair.branch:
            return []
        name = self.code.at(branch)[1].name
        if name in ("JR", "JALR"):
            if name == "JALR":
                self.add_return(branch, self.code.at(branch)[1].vi_write)
            target = self.code.constant_target(self.block_start(branch), branch)
            if target is not None and name == "JR":
                self.targets[branch] = target
                self.leaders.add(target)
                return [(target, None)]
            self.jumps[node] = (self.code.at(branch)[1].fs & 15, name, target)
            return []
        target = self.code.branch_target(branch)
        self.leaders.add(target)
        if name == "BAL":
            self.add_return(branch, self.code.at(branch)[1].vi_write)
        if name in CONDITIONS:
            self.leaders.add(branch + 2)
            return [(target, None), (branch + 2, None)]
        return [(target, None)]

    def block_start(self, branch):
        """The first pair before a branch that always runs into it."""
        start = branch
        while start - 1 in self.code.pairs and start not in self.leaders and branch - start < 32:
            before, earlier = self.code.pairs[start - 1], self.code.pairs.get(start - 2)
            if before.branch or before.ebit or (earlier and earlier.branch):
                break
            start -= 1
        return start

    def add_return(self, branch, link):
        self.returns[link].add(branch + 2)
        self.leaders.add(branch + 2)

    def jump_targets(self, register, name, target=None):
        """A jump through a link register returns; any other one calls a subroutine."""
        if target is not None:
            return [index for index in self.subroutines if index % PAIRS == target % PAIRS]
        if name == "JR" and register in self.returns:
            return sorted(self.returns[register])
        return self.subroutines

    def jump_edges(self, seen):
        work = []
        for node, jump in self.jumps.items():
            for target in self.jump_targets(*jump):
                self.before[(target, None)].add(node)
                if (target, None) not in seen:
                    work.append((target, None))
        return work

    def flag_writers(self, reaches):
        """FMACs whose MAC result an FM* can read, and whether one can read an older program's.

        A result is visible four cycles after its pair, so the first FMAC at
        least four pairs back hides everything before it.
        """
        needed, exposed = set(), False
        work = [(node, 1) for reader in reaches for node in self.before[reader]]
        if any(reader[0] in self.entries for reader in reaches):
            exposed = True
        seen = set()
        while work:
            node, distance = work.pop()
            if (node, distance) in seen:
                continue
            seen.add((node, distance))
            decoded = self.code.at(node[0])
            if decoded and decoded[0].name in FMAC and decoded[0].dest:
                needed.add(node[0])
                if distance >= FLAG_LATENCY:
                    continue
            if node[1] is None and node[0] in self.entries:
                exposed = True
            work += [(previous, min(distance + 1, FLAG_LATENCY)) for previous in self.before[node]]
        return needed, exposed


class Pipelines:
    """Cycles until each issued result is due. Only results still on their way are held."""

    __slots__ = ("vf", "vi", "q", "p", "clip", "mac", "backup")

    def __init__(self, key=None):
        if key is None:
            key = ((), (), 0, (), (), (), 0)
        self.vf, self.vi = dict(key[0]), dict(key[1])
        self.q = key[2]
        self.p, self.clip, self.mac = list(key[3]), list(key[4]), list(key[5])
        self.backup = key[6] # register whose old value the next conditional branch reads

    def key(self):
        return (tuple(sorted(self.vf.items())), tuple(sorted(self.vi.items())), self.q,
                tuple(self.p), tuple(self.clip), tuple(self.mac), self.backup)


def rotated(lanes):
    """The lanes MR32 leaves in x, y, z and w: y, z, w and x."""
    return ((lanes << 1) & 15) | (lanes >> 3)


# Registers as the bits of a number, four for each quadword of VU1State from its
# start: VF, VI, then ACC and Q, P and I. In the order of memory: X is the first.
def vf_bits(register, lanes):
    return sum(1 << (4 * register + lane) for lane in range(4) if lanes & (8 >> lane))


def vi_bits(register):
    return 1 << (128 + register)


ACC, Q, P, I = 36, 1 << 148, 1 << 149, 1 << 150


class Touches:
    """The registers a block reads as they were before it, those it writes and
    those it leaves changed: a Q or P is only written once it lands."""

    def __init__(self):
        self.read = self.written = self.left = 0
        self.old = 0 # of the last VI written: whether it still was as before

    def reads(self, bits):
        self.read |= bits & ~self.written

    def writes(self, bits):
        self.written |= bits
        self.left |= bits

    def statement(self):
        words = [bits >> shift & 0xFFFFFFFFFFFFFFFF for bits in (self.read, self.written, self.left)
                 for shift in (0, 64, 128)]
        return f"touchRegisters({', '.join(f'0x{word:x}ull' for word in words)});"


class Block:
    def __init__(self):
        self.lines = []
        self.successors = []
        self.moves = [] # how it changes which VF lanes may hold any bits


class ProgramCompiler:
    """Emits one function."""

    def __init__(self, name, programs, subroutines, tracked=False):
        self.name = name
        self.tracked = tracked
        self.touches = Touches()
        shared = {}
        for region in programs:
            shared.update(region.pairs)
        self.code = Code([shared] + [region.pairs for region in subroutines])
        self.entries = [region.entry for region in programs]
        self.first_subroutine = len(programs)
        self.flow = Flow(self.code, self.entries,
                         [bank * PAIRS + region.entry for bank, region in enumerate(subroutines, 1)])
        readers = {node for node in list(self.flow.before) + [(entry, None) for entry in self.entries]
                   if self.code.at(node[0]) and self.code.at(node[0])[1].name in ("FMEQ", "FMAND", "FMOR")}
        self.mac_writers, exposed = self.flow.flag_writers(readers)
        if exposed:
            raise Unsupported("reads MAC flags set before the program started")
        self.labels = {}
        self.work = []
        self.vf_read, self.vf_written, self.vi_used, self.vi_written = set(), set(), set(), set()
        self.raw = None
        self.fresh = {}

    # Which lanes may hold exponent 255 or a denormal: a mask of four bits a
    # register. Arithmetic never produces either, so only loaded, moved and
    # integer values are normalized before use.
    @staticmethod
    def moved(raw, move):
        register, lanes, value = move
        bits = value if isinstance(value, int) else value(raw)
        return (raw & ~(lanes << (4 * register))) | ((bits & lanes) << (4 * register))

    def write(self, block, register, lanes, value):
        move = (register, lanes, value)
        block.moves.append(move)
        self.raw = self.moved(self.raw, move)

    def raw_lanes(self, register, lanes):
        return (self.raw >> (4 * register)) & lanes

    def label(self, index, state, entry=False):
        # The old value of a register only matters to a conditional branch here.
        if state.backup:
            decoded = self.code.at(index)
            if not decoded or decoded[1].name not in CONDITIONS or state.backup not in decoded[1].vi_read:
                state.backup = 0
        key = (index, state.key(), entry)
        if key not in self.labels:
            if len(self.labels) >= MAX_VERSIONS:
                raise Unsupported(f"more than {MAX_VERSIONS} block versions")
            self.labels[key] = f"b{index}_{len(self.labels)}"
            self.work.append(key)
        return key

    def advance(self, state, cycles, lines):
        """Move the clock, and make visible what is due."""
        for ready in (state.vf, state.vi):
            for item in [item for item, left in ready.items() if left <= cycles]:
                del ready[item]
            for item in ready:
                ready[item] -= cycles
        if state.q:
            state.q = max(0, state.q - cycles)
            if state.q == 0:
                lines.append("q = qNext;")
                self.touches.writes(Q)
        state.p = [left - cycles for left in state.p]
        while state.p and state.p[0] <= 0:
            state.p.pop(0)
            lines.append("p = p0; p0 = p1;")
            self.touches.writes(P)
        for name, pending in (("clip", state.clip), ("mac", state.mac)):
            left = [value - cycles for value in pending]
            due = sum(value <= 0 for value in left)
            if due:
                parts = [f"{name} = {name}{due - 1};"] + [f"{name}{i - due} = {name}{i};" for i in range(due, len(left))]
                if name == "mac":
                    parts += [f"macLanes = macLanes{due - 1};"]
                    parts += [f"macLanes{i - due} = macLanes{i};" for i in range(due, len(left))]
                lines.append(" ".join(parts))
            pending[:] = left[due:]

    # Most writes leave W alone, and most of what they write is only read in the
    # lanes they wrote. Reading it before it is put together with the old lanes
    # is quicker, and lets compilers drop what gets overwritten unread.
    def written(self, register, lanes, value):
        """Note that a block's constant holds these lanes of a register."""
        self.fresh[register] = (value, lanes)

    def newest(self, register, lanes):
        value, held = self.fresh.get(register, (None, 0))
        return value if value and lanes & ~held == 0 else None

    def vf(self, register, lanes=ALL_LANES):
        if register:
            self.touches.reads(vf_bits(register, lanes))
        value = self.newest(register, lanes)
        if value:
            return value
        self.vf_read.add(register)
        return f"vf{register}"

    def acc(self, lanes):
        self.touches.reads(vf_bits(ACC, lanes))
        return self.newest("acc", lanes) or "acc"

    def operand(self, register, lanes, exact=False):
        value = self.vf(register, lanes)
        if not self.raw_lanes(register, lanes):
            return value
        return f"{'exactOperand' if exact else 'operand'}({value})"

    def vi(self, register):
        if register == 0:
            return "0"
        self.touches.reads(vi_bits(register))
        self.vi_used.add(register)
        return f"vi{register}"

    def upper_value(self, op):
        if op.name == "ITOF":
            return f"toFloat<{op.shift}>({self.vf(op.fs, op.dest)})"
        if op.name == "ABS":
            return f"absolute({self.operand(op.fs, op.dest, exact=True)})"
        a = self.operand(op.fs, 14 if op.name in ("OPMULA", "OPMSUB") else op.dest)
        if op.name == "FTOI":
            return f"toInt<{op.shift}>({a})"
        if op.name == "OPMULA":
            return f"mul(yzx({a}), zxy({self.operand(op.ft, 14)}))"
        if op.name == "OPMSUB":
            return f"msub({self.acc(op.dest)}, yzx({a}), zxy({self.operand(op.ft, 14)}))"
        accumulate = f"{self.acc(op.dest)}, " if op.name in ("MADD", "MSUB") else ""
        function = op.name.lower()
        if op.name in ("MAX", "MINI"):
            function = "maximum" if op.name == "MAX" else "minimum"
            a = self.operand(op.fs, op.dest, exact=True)
        if op.source == "bc":
            exact = op.name in ("MAX", "MINI")
            b = self.operand(op.ft, 8 >> op.lane, exact)
            if op.name in ("MUL", "MADD", "MSUB"):
                return f"{function}Lane<{op.lane}>({accumulate}{a}, {b})"
            b = f"splatLane<{op.lane}>({b})"
        elif op.source == "v":
            b = self.operand(op.ft, op.dest, op.name in ("MAX", "MINI"))
        else:
            self.touches.reads({"q": Q, "i": I}[op.source])
            b = f"splat({op.source})"
        return f"{function}({accumulate}{a}, {b})"

    def scalar(self, register, lane):
        return f"lane<{lane}>({self.operand(register, 8 >> lane, exact=True)})"

    def efu_value(self, op):
        lane = (op.word >> 21) & 3
        if op.name in ("ESADD", "ERSADD", "ELENG", "ERLENG"):
            length = f"squaredLength({self.operand(op.fs, 14, exact=True)})"
            return {"ESADD": f"result({length})", "ERSADD": f"reciprocal({length})",
                    "ELENG": f"std::sqrt({length})", "ERLENG": f"reciprocal(std::sqrt({length}))"}[op.name]
        if op.name == "ESUM":
            return f"result(sumLanes({self.operand(op.fs, ALL_LANES, exact=True)}))"
        if op.name in ("EATANxy", "EATANxz"):
            other = 1 if op.name == "EATANxy" else 2
            return (f"{self.scalar(op.fs, 0)} != 0.0f ? result(ps2_vu_detail::vuEatan("
                    f"{self.scalar(op.fs, other)} / {self.scalar(op.fs, 0)})) : 0.0f")
        value = self.scalar(op.fs, lane)
        return {"ESQRT": f"efuSquareRoot({value})", "ERSQRT": f"efuReciprocalRoot({value})",
                "ERCPR": f"reciprocal({value})", "ESIN": f"result(ps2_vu_detail::vuEsin({value}))",
                "EATAN": f"result(ps2_vu_detail::vuEatan({value}))",
                "EEXP": f"result(ps2_vu_detail::vuEexp({value}))"}[op.name]

    def stall(self, state, upper, lower):
        wait = 0
        for register, lanes in upper.vf_read + lower.vf_read:
            if register:
                for lane in range(4):
                    if lanes & (8 >> lane):
                        wait = max(wait, state.vf.get((register, lane), 0))
        for register in lower.vi_read:
            if register:
                wait = max(wait, state.vi.get(register, 0))
        if lower.name in FDIV or lower.name == "WAITQ":
            wait = max(wait, state.q)
        if state.p:
            if lower.name == "WAITP":
                wait = max(wait, state.p[-1])
            elif lower.name in EFU:
                # The EFU takes its next operation a cycle before the result shows.
                wait = max(wait, state.p[-1] - 1)
        return wait

    def pair(self, index, state, block, delay_of_condition=None):
        """Issue one pair. Values are computed before any is assigned."""
        upper, lower = self.code.at(index)
        pair = self.code.pairs[index]
        wait = self.stall(state, upper, lower)
        if wait:
            self.advance(state, wait, block.lines)
        out = []
        upper_name, lower_name = f"u{index}", f"l{index}"
        name, word, dest = lower.name, lower.word, lower.dest
        vt, vs = lower.ft & 15, lower.fs & 15
        offset = (word & 0x7FF) - (0x800 if word & 0x400 else 0)
        backup, state.backup = state.backup, 0

        writes_mac = upper.name in FMAC and upper.dest and index in self.mac_writers
        upper_target = upper.vf_write[0] if upper.vf_write[1] else 0
        has_upper = bool(upper_target) or (upper.acc and upper.dest) or writes_mac
        if upper.name == "CLIP":
            out.append(f"clipNext = ((clipNext << 6) | clipFlags({self.vf(upper.fs, 14)}, {self.vf(upper.ft, 1)})) & 0xFFFFFFu;")
        elif has_upper:
            out.append(f"const Vec {upper_name} = {self.upper_value(upper)};")

        def address(register, displacement=0):
            base = self.vi(register)
            if displacement:
                base = f"({base} {'+' if displacement > 0 else '-'} {abs(displacement)})"
            return f"data + ({base} & 1023) * 16"

        integer = value = None
        value_raw = ALL_LANES
        if name == "LQ":
            value = f"load({address(vs, offset)})"
        elif name in ("LQI", "LQD"):
            value = f"load({address(vs, -1 if name == 'LQD' else 0)})"
            integer = f"{self.vi(vs)} {'+' if name == 'LQI' else '-'} 1"
        elif name in ("SQ", "SQI", "SQD"):
            where = address(vt, offset if name == "SQ" else -1 if name == "SQD" else 0)
            if dest == ALL_LANES:
                out.append(f"store({where}, {self.vf(lower.fs)});")
            elif dest:
                out.append(f"storeLanes<{dest}>({where}, {self.vf(lower.fs, dest)});")
            if name != "SQ":
                integer = f"{self.vi(vt)} {'+' if name == 'SQI' else '-'} 1"
        elif name in ("ILW", "ILWR"):
            lane = next((lane for lane in range(4) if dest & (8 >> lane)), 3)
            integer = f"loadInt({address(vs, offset if name == 'ILW' else 0)} + {lane * 4})"
        elif name in ("ISW", "ISWR"):
            where = address(vs, offset if name == "ISW" else 0)
            out += [f"storeInt({where} + {lane * 4}, {self.vi(vt)});" for lane in range(4) if dest & (8 >> lane)]
        elif name in ("IADDIU", "ISUBIU"):
            immediate = (word & 0x7FF) | ((word >> 10) & 0x7800)
            integer = f"{self.vi(vs)} {'+' if name == 'IADDIU' else '-'} {immediate}"
        elif name == "IADDI":
            immediate = ((word >> 6) & 31) - (32 if word & 0x400 else 0)
            integer = f"{self.vi(vs)} + ({immediate})"
        elif name in ("IADD", "ISUB", "IAND", "IOR"):
            integer = f"{self.vi(vs)} { {'IADD': '+', 'ISUB': '-', 'IAND': '&', 'IOR': '|'}[name]} {self.vi(vt)}"
        elif name in ("FCAND", "FCOR", "FCEQ"):
            mask = f"0x{word & 0xFFFFFF:06X}u"
            integer = {"FCAND": f"(clip & {mask}) != 0u", "FCOR": f"(clip | {mask}) == 0xFFFFFFu",
                       "FCEQ": f"clip == {mask}"}[name]
        elif name == "FCGET":
            integer = "static_cast<int32_t>(clip & 0xFFFu)"
        elif name in ("FMAND", "FMEQ", "FMOR"):
            flags = "static_cast<int32_t>(macFlags(mac, macLanes))"
            other = self.vi(vs)
            integer = {"FMAND": f"{flags} & {other}", "FMOR": f"{flags} | {other}",
                       "FMEQ": f"{flags} == ({other} & 0xFFFF)"}[name]
        elif name == "MOVE":
            value, value_raw = self.vf(lower.fs, dest), lambda raw, source=lower.fs: (raw >> (4 * source)) & 15
        elif name == "MR32":
            value = f"rotateRight({self.vf(lower.fs)})"
            value_raw = lambda raw, source=lower.fs: rotated((raw >> (4 * source)) & 15)
        elif name == "MTIR":
            integer = f"static_cast<int32_t>(laneBits<{(word >> 21) & 3}>({self.vf(lower.fs, 8 >> ((word >> 21) & 3))}))"
        elif name == "MFIR":
            value = f"splatInt({self.vi(vs)})"
        elif name == "MFP":
            self.touches.reads(P)
            value, value_raw = "splat(p)", 0
        elif name in ("XTOP", "XITOP"):
            integer = "top" if name == "XTOP" else "itop"
        elif name in FDIV:
            divisor = self.scalar(lower.ft, (word >> 23) & 3)
            if name != "DIV":
                divisor = f"squareRoot({divisor})"
            if name != "SQRT":
                divisor = f"divide({self.scalar(lower.fs, (word >> 21) & 3)}, {divisor})"
            out.append(f"qNext = {divisor};")
            self.touches.left |= Q
        elif name in EFU:
            out.append(f"p{len(state.p)} = {self.efu_value(lower)};")
            self.touches.left |= P
        elif name == "XGKICK":
            out.append(f"context.kick(context, static_cast<uint32_t>({self.vi(vs)}) & 1023u);")
        elif name in ("JR", "JALR"):
            out.append(f"jump = {self.vi(vs)} & {PAIRS - 1};")
        elif name in CONDITIONS:
            if backup and backup in (vs, vt):
                self.touches.read |= self.touches.old
            a, b = (("viOld" if backup == register and register else self.vi(register)) for register in (vs, vt))
            comparison = CONDITIONS[name]
            out.append(f"taken = {a} {comparison}{f' {b}' if len(comparison) == 2 and name in ('IBEQ', 'IBNE') else ''};")
        if name in ("BAL", "JALR"):
            integer = str(index % PAIRS + 2)

        lower_target = lower.vf_write[0] if lower.vf_write[1] else 0
        if lower_target == upper.vf_write[0]:
            lower_target = 0 # the upper result wins, even in lanes it leaves alone
        if value and lower_target:
            out.append(f"const Vec {lower_name} = {value};")
        if integer and lower.vi_write:
            self.vi_used.add(lower.vi_write)
            self.vi_written.add(lower.vi_write)
            if name in DELAYS_BRANCH:
                state.backup = lower.vi_write
                out.append(f"viOld = vi{lower.vi_write};")
            out.append(f"vi{lower.vi_write} = static_cast<int16_t>({integer});")
            state.vi[lower.vi_write] = lower.vi_latency
            self.touches.old = vi_bits(lower.vi_write) & ~self.touches.written
            self.touches.writes(vi_bits(lower.vi_write))
        if pair.immediate:
            out.append(f"i = fromBits(0x{normalized(pair.lower):08X}u);")
            self.touches.writes(I)
        for target, lanes, source in ((lower_target, lower.vf_write[1], lower_name), (upper_target, upper.vf_write[1], upper_name)):
            if target:
                self.vf_written.add(target)
                self.vf_read.add(target)
                out.append(f"vf{target} = merge<{lanes}>(vf{target}, {source});" if lanes != ALL_LANES
                           else f"vf{target} = {source};")
                self.written(target, lanes, source)
                self.touches.writes(vf_bits(target, lanes))
                for lane in range(4):
                    if lanes & (8 >> lane):
                        state.vf[(target, lane)] = VF_LATENCY
        # Both halves read the registers as they were before the pair.
        moves = []
        if lower_target:
            bits = value_raw if isinstance(value_raw, int) else value_raw(self.raw)
            moves.append((lower_target, lower.vf_write[1], value_raw, bits))
        if upper_target:
            bits = ALL_LANES if upper.name == "FTOI" else 0
            moves.append((upper_target, upper.vf_write[1], bits, bits))
        for target, lanes, move, _ in moves:
            self.write(block, target, lanes, move)
        if upper.acc and upper.dest:
            out.append(f"acc = {upper_name};" if upper.dest == ALL_LANES else f"acc = merge<{upper.dest}>(acc, {upper_name});")
            self.written("acc", upper.dest, upper_name)
            self.touches.writes(vf_bits(ACC, upper.dest))

        if name in FDIV:
            state.q = FDIV[name]
        if name in EFU:
            state.p.append(EFU[name])
        if name == "FCSET":
            out.append(f"clipNext = 0x{word & 0xFFFFFF:06X}u;")
        if name == "FCSET" or upper.name == "CLIP":
            out.append(f"clip{len(state.clip)} = clipNext;")
            state.clip.append(FLAG_LATENCY)
        if writes_mac:
            out.append(f"mac{len(state.mac)} = {upper_name}; macLanes{len(state.mac)} = {upper.dest}u;")
            state.mac.append(FLAG_LATENCY)
        if out:
            block.lines.append(" ".join(out))
        self.advance(state, 1, block.lines)

    @staticmethod
    def settle(state):
        """Results still on their way when a program ends land anyway."""
        return f"p = p{len(state.p) - 1}; " if state.p else ""

    def walk(self, key, raw):
        index, pipelines, entry = key
        start = index
        state, block = Pipelines(pipelines), Block()
        self.raw = raw
        self.fresh = {}
        self.touches = Touches()

        def go(target, prefix=""):
            there = Pipelines(state.key())
            successor = self.label(target, there)
            if there.backup:
                self.touches.read |= self.touches.old
            block.successors.append(successor)
            return f"{prefix}goto {self.labels[successor]};"

        def finish(target, ended, prefix=""):
            return (f"{prefix}{{ {self.settle(state)}state.pc = 0x{(target * 8) & 0x3FFF:04X}u; "
                    f"goto {'ended' if ended else 'left'}; }}")

        while True:
            if index != start and index in self.flow.leaders:
                block.lines.append(go(index))
                return block
            if not self.code.runs(index):
                block.lines.append(finish(index, False))
                return block
            pair = self.code.pairs[index]
            self.pair(index, state, block)
            if not pair.branch and not pair.ebit:
                index += 1
                continue

            lower = self.code.at(index)[1]
            self.pair(index + 1, state, block)
            after, target = index + 2, None
            if pair.branch:
                target = self.flow.targets.get(index) if lower.name in ("JR", "JALR") else self.code.branch_target(index)
            if pair.branch and target is None:
                if pair.ebit:
                    raise Unsupported("ends at an unknown address")
                targets = self.flow.jump_targets(*self.flow.jumps[index + 1, index])
                by_address = defaultdict(list)
                for destination in targets:
                    by_address[destination % PAIRS].append(destination)
                block.lines.append("switch (jump) {")
                for address, destinations in sorted(by_address.items()):
                    # What is in a bank is only there while its region is loaded.
                    block.lines.append(f"case {address}:")
                    for destination in sorted(destinations, reverse=True):
                        bank = destination // PAIRS
                        held = f"if (context.regions.has({self.first_subroutine + bank - 1}u)) " if bank else ""
                        block.lines.append(go(destination, held))
                    if min(destinations) >= PAIRS:
                        block.lines.append("break;")
                block.lines.append(f"default: break; }}\n{self.settle(state)}"
                                   "state.pc = static_cast<uint32_t>(jump) * 8u; goto left;")
            elif pair.ebit:
                if lower.name in CONDITIONS:
                    block.lines.append(finish(target, True, "if (taken) "))
                    target = after
                block.lines.append(finish(after if target is None else target, True))
            else:
                if lower.name in CONDITIONS:
                    block.lines.append(go(target, "if (taken) "))
                    target = after
                block.lines.append(go(target))
            return block

    @staticmethod
    def twice(lines, label):
        """A loop of one block with two rounds in each. Microcode reads registers
        that the next round is writing already, so a compiled round spends about a
        tenth of its time moving values from one register to another; the second
        one finds them where they are."""
        again = f"if (taken) goto {label};"
        if len(lines) < 2 or lines[-2] != again:
            return lines
        return ["{", *lines[:-2], "}", "if (taken) {", "{", *lines[:-2], "}", again, "}", lines[-1]]

    def compile(self):
        everything = (1 << 128) - 16 # VF0 always holds plain numbers
        entries = [self.label(entry, Pipelines(), True) for entry in self.entries]
        raw = {key: everything for key in entries}
        blocks = {}
        while self.work:
            key = self.work.pop()
            blocks[key] = self.walk(key, 0)
        # A lane may hold any bits where some way here leaves it so.
        work = list(entries)
        while work:
            key = work.pop()
            bits = raw[key]
            for move in blocks[key].moves:
                bits = self.moved(bits, move)
            for successor in blocks[key].successors:
                before = raw.get(successor)
                if before is None or bits & ~before:
                    raw[successor] = bits | (before or 0)
                    work.append(successor)

        self.vf_read, self.vf_written, self.vi_used, self.vi_written = set(), set(), set(), set()
        body = []
        for key in blocks:
            # A register jump's block holds its successors in both walks alike.
            block = self.walk(key, raw.get(key, everything))
            if self.tracked:
                block.lines.insert(0, self.touches.statement())
            body.append(f"{self.labels[key]}: {{")
            body += self.twice(block.lines, self.labels[key]) + ["}"]
        assert not self.work

        used = sorted(self.vf_read | self.vf_written)
        out = [f"bool {self.name}(Context &context, uint32_t entry)", "{",
               "VU1State &state = *context.state;", "[[maybe_unused]] uint8_t *const data = context.data;",
               "[[maybe_unused]] const int32_t top = static_cast<int32_t>(state.top & 0x3FFu), itop = static_cast<int32_t>(state.itop & 0x3FFu);",
               "[[maybe_unused]] const Vec vf0 = make(0.0f, 0.0f, 0.0f, 1.0f);"]
        out += [f"Vec vf{r} = load(state.vf[{r}]);" for r in used if r]
        out += [f"int32_t vi{r} = state.vi[{r}];" for r in sorted(self.vi_used)]
        out += ["[[maybe_unused]] Vec acc = load(state.acc), mac = vf0, mac0 = vf0, mac1 = vf0, mac2 = vf0, mac3 = vf0;",
                "[[maybe_unused]] uint32_t macLanes = 0u, macLanes0 = 0u, macLanes1 = 0u, macLanes2 = 0u, macLanes3 = 0u;",
                "[[maybe_unused]] float q = state.q, qNext = q, p = state.p, p0 = p, p1 = p, i = state.i;",
                "[[maybe_unused]] uint32_t clip = state.clip, clipNext = context.workingClip, clip0 = clip, clip1 = clip, clip2 = clip, clip3 = clip;",
                "[[maybe_unused]] int32_t viOld = 0, jump = 0;", "[[maybe_unused]] bool taken = false, atEnd = true;",
                "switch (entry) {"]
        out += [f"case {number}u: goto {self.labels[key]};" for number, key in enumerate(entries)]
        out += ["default: return false; }"] + body
        if any("goto left;" in line for line in body):
            out.append("left: atEnd = false;")
        if any("goto ended;" in line for line in body):
            out.append("ended:")
        out += [f"store(state.vf[{r}], vf{r});" for r in sorted(self.vf_written)]
        out += [f"state.vi[{r}] = vi{r};" for r in sorted(self.vi_written)]
        out += ["store(state.acc, acc);", "state.q = qNext; state.p = p; state.i = i;",
                "state.clip = context.workingClip = clipNext;", "return atEnd;", "}"]
        self.versions = len(blocks)
        return "\n".join(out) + "\n"


def normalized(bits):
    exponent = (bits >> 23) & 0xFF
    if exponent == 0:
        return bits & 0x80000000
    if exponent == 0xFF:
        return (bits & 0x80000000) | 0x7F7FFFFF
    return bits


def compile_program(job):
    """The function's name, its text and block versions, or why it was left out."""
    name, programs, subroutines, *tracked = job
    try:
        program = ProgramCompiler(name, programs, subroutines, *tracked)
        return name, program.compile(), program.versions, None
    except Unsupported as error:
        return name, None, 0, str(error)


def group(images, entries):
    """The functions to build, as lists of program regions, and the subroutines all of them hold."""
    regions, loaded, called = {}, [], set()
    for name in sorted(entries):
        found, work, seen = [], sorted(entries[name]), set()
        while work:
            entry = work.pop(0)
            if entry in seen:
                continue
            seen.add(entry)
            region = Region(images[name], entry)
            region = regions.setdefault(region.key, region)
            found.append(region)
            called.update((name, target) for target in region.called)
            work.extend(sorted(region.called))
        loaded.append((name, found))
    # What only a constant call reaches is a subroutine too, even if it never returns.
    for name, found in loaded:
        for region in found:
            region.subroutine |= (name, region.entry) in called
    subroutines = [region for _, region in sorted(regions.items()) if region.subroutine]

    def footprint(programs):
        pairs = {}
        for region in programs:
            pairs.update(region.pairs)
        return pairs

    groups = [] # (programs, their pairs)
    found = [[region for region in programs if not region.subroutine] for _, programs in loaded]
    for programs in sorted(filter(None, found), key=lambda programs: -len(footprint(programs))):
        pairs = footprint(programs)
        best, most = None, len(pairs) // 2
        for candidate in groups:
            common = [index for index in pairs if index in candidate[1]]
            if len(common) > most and all(pairs[index].word == candidate[1][index].word for index in common):
                best, most = candidate, len(common)
        if best is None:
            groups.append((list(programs), pairs))
            continue
        best[0].extend(region for region in programs if region not in best[0])
        best[1].update(pairs)
    return [sorted(programs, key=lambda region: region.key) for programs, _ in groups], subroutines


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True,
                        help="registry include; declarations and shards are written beside it")
    parser.add_argument("--shards", type=int, default=8)
    parser.add_argument("--tracked", type=int, default=1,
                        help="how many of the largest programs to build a second time, to note what they touch")
    parser.add_argument("profiles", type=Path, nargs="*")
    args = parser.parse_args()
    if args.shards < 1:
        parser.error("--shards must be positive")

    images, listed = compiler.load_images(args.profiles, parser)
    entries = defaultdict(set)
    for name, entry in listed:
        entries[name].add(entry)
    groups, subroutines = group(images, entries)
    jobs = []
    for number, programs in enumerate(groups):
        room = max(0, MAX_REGIONS - len(programs))
        if len(programs) > MAX_REGIONS or len(subroutines) > room:
            print(f"compile_vu_static: program_{number} holds {len(programs)} entries and "
                  f"{len(subroutines)} subroutines; only {MAX_REGIONS} fit")
        jobs.append((f"program_{number}", programs[:MAX_REGIONS], subroutines[:room]))
    # The groups come by size.
    twice = {name for name, *_ in jobs[:args.tracked]}
    again = [(f"{name}_tracked", programs, extra, True) for name, programs, extra in jobs if name in twice]
    with ProcessPoolExecutor() as pool:
        results = list(pool.map(compile_program, jobs + again))
    results, tracked = results[:len(jobs)], [text for _, text, *_ in results[len(jobs):] if text]

    output = args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    header = "// Generated from local VU1 microcode; do not distribute game data.\n"
    shards = [[] for _ in range(args.shards)]
    load = [0] * args.shards
    left_out = set()
    for name, text, _, problem in sorted(results, key=lambda item: -len(item[1] or "")):
        if text is None:
            print(f"compile_vu_static: {name} left out: {problem}")
            left_out.add(name)
            continue
        lightest = load.index(min(load))
        load[lightest] += len(text)
        shards[lightest].append(text)

    numbers, tables, registry = {}, [header, "namespace ps2_vu_static::generated\n{\n"], [header]
    for name, programs, extra in jobs:
        if name in left_out:
            continue
        held = [numbers.setdefault(region.key, len(numbers)) for region in programs + extra]
        tables.append(f"bool {name}(Context &, uint32_t);\n")
        if name in twice:
            tables.append(f"bool {name}_tracked(Context &, uint32_t);\n")
        tables.append(f"const uint16_t {name}_regions[] = {{{', '.join(map(str, held))}}};\n")
        second = f"&generated::{name}_tracked" if name in twice else "nullptr"
        registry.append(f"{{&generated::{name}, {second}, {len(programs)}u, {len(held)}u, generated::{name}_regions}},\n")
    regions = [header]
    for (entry, words), number in numbers.items():
        tables.append(f"const uint16_t region_{number}_pairs[] = {{{', '.join(str(index) for index, _ in words)}}};\n")
        tables.append(f"const uint64_t region_{number}_words[] = {{{', '.join(f'0x{word:016x}ull' for _, word in words)}}};\n")
        regions.append(f"{{{compiler.pc(entry)}, {len(words)}u, generated::region_{number}_pairs, "
                       f"generated::region_{number}_words, "
                       f"{'true' if uses_memory(word for _, word in words) else 'false'}}},\n")
    tables.append("}\n")
    output.write_text("".join(registry))
    output.with_name(output.stem + "_regions.inc").write_text("".join(regions))
    output.with_name(output.stem + "_tables.inc").write_text("".join(tables))
    files = [(str(index), "", shard) for index, shard in enumerate(shards)]
    files.append(("tracked", "#define PS2_VU_STATIC_TRACKED 1\n", tracked))
    for suffix, define, shard in files:
        output.with_name(f"{output.stem}_{suffix}.cpp").write_text(
            header + define + '#include "ps2_vu1_static.h"\n\n#if PS2_VU_STATIC_SUPPORTED\n'
            "namespace ps2_vu_static::generated\n{\n" + "\n".join(shard) + "}\n#endif\n")
    print(f"compile_vu_static: {len(jobs) - len(left_out)} of {len(jobs)} programs with {len(subroutines)} shared "
          f"subroutines from {len(images)} images, {sum(result[2] for result in results)} block versions")


if __name__ == "__main__":
    main()
