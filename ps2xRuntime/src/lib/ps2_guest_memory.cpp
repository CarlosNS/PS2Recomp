#include "runtime/ps2_guest_memory.h"

#include "ps2_runtime.h"
#include "ps2_runtime_macros.h"

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <new>

#if defined(__linux__)
#include <csignal>
#include <sys/mman.h>
#include <ucontext.h>
#include <unistd.h>
#if defined(__aarch64__)
#include <asm/sigcontext.h>
#endif
#endif

namespace
{
    std::atomic<PS2Runtime *> g_runtime{nullptr};
    std::atomic<uint64_t> g_faults{0u};

#if defined(__linux__)
    constexpr size_t kSpace = size_t(1) << 32;
    // An offset of 16 bits reaches outside of the space, both ways.
    constexpr size_t kMargin = 1u << 16;

    // One guest at a time has views.
    std::atomic<uint8_t *> g_ram{nullptr};
    struct sigaction g_before{};

    bool map(uint8_t *at, size_t size, int file, off_t from)
    {
        return mmap(at, size, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_FIXED, file, from) != MAP_FAILED;
    }

#if defined(__aarch64__)
    // A load or store that faulted, taken apart.
    struct Access
    {
        uint64_t address = 0u; // of the host
        uint32_t bytes = 0u;   // of each
        uint32_t count = 1u;   // of registers
        uint8_t reg[4] = {};
        bool store = false, vector = false;
        bool extendSign = false, extendTo64 = false;
        int lane = -1;        // of a vector register, which keeps the others
        bool everyLane = false; // LD1R: the same value in all
        bool upperHalf = false; // of a vector register: is it used?
        int changedBase = -1;   // register that moves with the access
        uint64_t newBase = 0u;
    };

    struct Saved
    {
        std::atomic<bool> taken{false};
        uint64_t regs[31], sp, pc, pstate;
        __uint128_t vregs[32];
        uint32_t fpsr, fpcr;
        Access access;
        uint32_t guest;
    };
    // An access can start a DMA transfer whose handlers fault in turn, and one
    // whose thread the scheduler puts aside comes back later than the next.
    Saved g_saved[64];

    // Loading from here is how an access that was made says so.
    std::atomic<uint8_t *> g_doneMark{nullptr};

    fpsimd_context *vectorState(ucontext_t &context)
    {
        auto *head = reinterpret_cast<_aarch64_ctx *>(context.uc_mcontext.__reserved);
        for (; head->magic != 0u; head = reinterpret_cast<_aarch64_ctx *>(reinterpret_cast<uint8_t *>(head) + head->size))
            if (head->magic == FPSIMD_MAGIC)
                return reinterpret_cast<fpsimd_context *>(head);
        return nullptr;
    }

    bool decode(uint32_t code, const mcontext_t &at, Access &access)
    {
        const auto bits = [code](unsigned low, unsigned count) { return (code >> low) & ((1u << count) - 1u); };
        const auto signedBits = [&](unsigned low, unsigned count) {
            return static_cast<int64_t>(static_cast<int32_t>(bits(low, count) << (32u - count)) >> (32u - count));
        };
        const auto general = [&at](uint32_t index) { return index == 31u ? uint64_t(0) : at.regs[index]; };
        const uint32_t baseReg = bits(5, 5);
        const uint64_t base = baseReg == 31u ? at.sp : at.regs[baseReg];
        const auto moveBase = [&](uint64_t to) { access.changedBase = static_cast<int>(baseReg), access.newBase = to; };
        access = Access{};
        access.address = base;
        access.vector = bits(26, 1) != 0u;
        access.reg[0] = static_cast<uint8_t>(bits(0, 5));

        if (bits(27, 3) == 7u && bits(25, 1) == 0u) // one register
        {
            const uint32_t size = bits(30, 2), opc = bits(22, 2);
            access.bytes = 1u << size;
            if (access.vector)
            {
                access.store = (opc & 1u) == 0u;
                if ((opc & 2u) != 0u)
                {
                    if (size != 0u)
                        return false;
                    access.bytes = 16u;
                }
            }
            else
            {
                access.store = opc == 0u;
                access.extendSign = opc >= 2u;
                access.extendTo64 = opc == 2u;
                if (size == 3u && opc >= 2u)
                    return false; // PRFM does not fault
            }
            if (bits(24, 1) != 0u)
            {
                access.address = base + uint64_t(bits(10, 12)) * access.bytes;
                return true;
            }
            if (bits(21, 1) != 0u)
            {
                if (bits(10, 2) != 2u)
                    return false;
                uint64_t offset = general(bits(16, 5));
                switch (bits(13, 3))
                {
                case 2u: offset = static_cast<uint32_t>(offset); break;
                case 6u: offset = static_cast<uint64_t>(static_cast<int64_t>(static_cast<int32_t>(offset))); break;
                case 3u: case 7u: break;
                default: return false;
                }
                if (bits(12, 1) != 0u)
                    offset *= access.bytes;
                access.address = base + offset;
                return true;
            }
            const int64_t offset = signedBits(12, 9);
            switch (bits(10, 2))
            {
            case 0u: access.address = base + offset; return true;
            case 1u: moveBase(base + offset); return true;
            case 3u: access.address = base + offset, moveBase(access.address); return true;
            default: return false;
            }
        }
        if (bits(27, 3) == 5u && bits(25, 1) == 0u) // two registers
        {
            const uint32_t opc = bits(30, 2);
            if (opc == 3u)
                return false;
            access.store = bits(22, 1) == 0u;
            access.count = 2u;
            access.reg[1] = static_cast<uint8_t>(bits(10, 5));
            if (access.vector)
                access.bytes = 4u << opc;
            else
            {
                access.bytes = opc == 2u ? 8u : 4u;
                access.extendSign = access.extendTo64 = opc == 1u; // LDPSW
            }
            const int64_t offset = signedBits(15, 7) * static_cast<int64_t>(access.bytes);
            switch (bits(23, 2))
            {
            case 0u: case 2u: access.address = base + offset; return true;
            case 1u: moveBase(base + offset); return true;
            default: access.address = base + offset, moveBase(access.address); return true;
            }
        }
        if (bits(24, 6) == 0x0Du && bits(31, 1) == 0u && bits(21, 1) == 0u) // one lane, or all of them
        {
            const uint32_t whole = bits(30, 1), opcode = bits(13, 3), s = bits(12, 1), size = bits(10, 2);
            access.vector = true;
            access.store = bits(22, 1) == 0u;
            access.upperHalf = whole != 0u;
            if (opcode == 0u)
                access.bytes = 1u, access.lane = static_cast<int>(whole << 3 | s << 2 | size);
            else if (opcode == 2u && (size & 1u) == 0u)
                access.bytes = 2u, access.lane = static_cast<int>(whole << 2 | s << 1 | size >> 1);
            else if (opcode == 4u && size == 0u)
                access.bytes = 4u, access.lane = static_cast<int>(whole << 1 | s);
            else if (opcode == 4u && size == 1u && s == 0u)
                access.bytes = 8u, access.lane = static_cast<int>(whole);
            else if (opcode == 6u && !access.store && s == 0u)
                access.bytes = 1u << size, access.everyLane = true;
            else
                return false;
            if (bits(23, 1) != 0u)
                moveBase(base + (bits(16, 5) == 31u ? access.bytes : general(bits(16, 5))));
            return true;
        }
        if (bits(24, 6) == 0x0Cu && bits(31, 1) == 0u && bits(21, 1) == 0u) // LD1 and ST1 of whole registers
        {
            switch (bits(12, 4))
            {
            case 7u: access.count = 1u; break;
            case 10u: access.count = 2u; break;
            case 6u: access.count = 3u; break;
            case 2u: access.count = 4u; break;
            default: return false;
            }
            access.vector = true;
            access.store = bits(22, 1) == 0u;
            access.bytes = bits(30, 1) != 0u ? 16u : 8u;
            for (uint32_t i = 1u; i < access.count; ++i)
                access.reg[i] = static_cast<uint8_t>((access.reg[0] + i) % 32u);
            if (bits(23, 1) != 0u)
                moveBase(base + (bits(16, 5) == 31u ? access.bytes * access.count : general(bits(16, 5))));
            return true;
        }
        return false;
    }

    __uint128_t read(PS2Runtime *runtime, uint8_t *ram, uint32_t address, uint32_t bytes)
    {
        switch (bytes)
        {
        case 1u: return Ps2SlowRead8(runtime, ram, address);
        case 2u: return Ps2SlowRead16(runtime, ram, address);
        case 4u: return Ps2SlowRead32(runtime, ram, address);
        case 8u: return Ps2SlowRead64(runtime, ram, address);
        default:
        {
            __uint128_t value;
            const __m128i loaded = Ps2SlowRead128(runtime, ram, address);
            std::memcpy(&value, &loaded, sizeof(value));
            return value;
        }
        }
    }

    void write(PS2Runtime *runtime, uint8_t *ram, uint32_t address, uint32_t bytes, __uint128_t value)
    {
        switch (bytes)
        {
        case 1u: Ps2SlowWrite8(runtime, ram, address, static_cast<uint8_t>(value)); break;
        case 2u: Ps2SlowWrite16(runtime, ram, address, static_cast<uint16_t>(value)); break;
        case 4u: Ps2SlowWrite32(runtime, ram, address, static_cast<uint32_t>(value)); break;
        case 8u: Ps2SlowWrite64(runtime, ram, address, static_cast<uint64_t>(value)); break;
        default:
        {
            __m128i stored;
            std::memcpy(&stored, &value, sizeof(stored));
            Ps2SlowWrite128(runtime, ram, address, stored);
        }
        }
    }

    // Where the thread goes from the handler: free to do anything, as the
    // instruction that faulted would have been.
    [[noreturn]] void makeAccess(Saved *saved)
    {
        const Access &access = saved->access;
        PS2Runtime *const runtime = g_runtime.load(std::memory_order_acquire);
        uint8_t *const ram = g_ram.load(std::memory_order_acquire);
        const uint32_t bits = access.bytes * 8u;
        const __uint128_t mask = bits == 128u ? ~__uint128_t(0) : (__uint128_t(1) << bits) - 1u;
        for (uint32_t i = 0u; i < access.count; ++i)
        {
            const uint32_t address = saved->guest + i * access.bytes, reg = access.reg[i];
            if (access.store)
            {
                __uint128_t value = access.vector ? saved->vregs[reg] : reg == 31u ? 0u : saved->regs[reg];
                if (access.lane >= 0)
                    value >>= static_cast<uint32_t>(access.lane) * bits;
                write(runtime, ram, address, access.bytes, value & mask);
                continue;
            }
            __uint128_t value = read(runtime, ram, address, access.bytes);
            if (access.vector)
            {
                if (access.lane >= 0)
                {
                    const uint32_t shift = static_cast<uint32_t>(access.lane) * bits;
                    value = (saved->vregs[reg] & ~(mask << shift)) | value << shift;
                }
                else if (access.everyLane)
                {
                    for (uint32_t filled = bits; filled < (access.upperHalf ? 128u : 64u); filled *= 2u)
                        value |= value << filled;
                }
                saved->vregs[reg] = value;
            }
            else if (reg != 31u)
            {
                uint64_t loaded = static_cast<uint64_t>(value);
                if (access.extendSign)
                {
                    const uint32_t unused = 64u - bits;
                    loaded = static_cast<uint64_t>(static_cast<int64_t>(loaded << unused) >> unused);
                    if (!access.extendTo64)
                        loaded = static_cast<uint32_t>(loaded);
                }
                saved->regs[reg] = loaded;
            }
        }
        register Saved *result __asm__("x0") = saved;
        register uint8_t *mark __asm__("x1") = g_doneMark.load(std::memory_order_relaxed);
        __asm__ volatile("ldrb w1, [x1]" : : "r"(result), "r"(mark) : "memory");
        __builtin_unreachable();
    }

    bool resolve(siginfo_t *info, ucontext_t &context)
    {
        mcontext_t &at = context.uc_mcontext;
        fpsimd_context *const vectors = vectorState(context);
        if (!vectors)
            return false;
        if (static_cast<uint8_t *>(info->si_addr) == g_doneMark.load(std::memory_order_relaxed))
        {
            Saved &saved = *reinterpret_cast<Saved *>(at.regs[0]);
            std::memcpy(at.regs, saved.regs, sizeof(saved.regs));
            if (saved.access.changedBase == 31)
                saved.sp = saved.access.newBase;
            else if (saved.access.changedBase >= 0)
                at.regs[saved.access.changedBase] = saved.access.newBase;
            at.sp = saved.sp;
            at.pc = saved.pc + 4u;
            at.pstate = saved.pstate;
            std::memcpy(vectors->vregs, saved.vregs, sizeof(saved.vregs));
            vectors->fpsr = saved.fpsr;
            vectors->fpcr = saved.fpcr;
            saved.taken.store(false, std::memory_order_release);
            return true;
        }
        Access access;
        uint32_t code;
        std::memcpy(&code, reinterpret_cast<const void *>(at.pc), sizeof(code));
        if (g_runtime.load(std::memory_order_acquire) == nullptr || !decode(code, at, access))
            return false;
        for (Saved &saved : g_saved)
        {
            if (saved.taken.exchange(true, std::memory_order_acquire))
                continue;
            std::memcpy(saved.regs, at.regs, sizeof(saved.regs));
            saved.sp = at.sp;
            saved.pc = at.pc;
            saved.pstate = at.pstate;
            std::memcpy(saved.vregs, vectors->vregs, sizeof(saved.vregs));
            saved.fpsr = vectors->fpsr;
            saved.fpcr = vectors->fpcr;
            saved.access = access;
            // As the EE adds: in 32 bits.
            saved.guest = static_cast<uint32_t>(access.address - reinterpret_cast<uintptr_t>(g_ram.load(std::memory_order_relaxed)));
            at.regs[0] = reinterpret_cast<uintptr_t>(&saved);
            at.regs[30] = at.pc; // who asked, for a debugger or the profiler
            at.pc = reinterpret_cast<uintptr_t>(&makeAccess);
            g_faults.fetch_add(1u, std::memory_order_relaxed);
            return true;
        }
        return false;
    }
#else
    bool resolve(siginfo_t *, ucontext_t &) { return false; }
#endif

    void onFault(int signal, siginfo_t *info, void *context)
    {
        const auto address = reinterpret_cast<uintptr_t>(info->si_addr);
        const auto ram = reinterpret_cast<uintptr_t>(g_ram.load(std::memory_order_acquire));
        if (ram != 0u && address - (ram - kMargin) < kSpace + 2u * kMargin)
        {
            if (resolve(info, *static_cast<ucontext_t *>(context)))
                return;
            char text[160];
#if defined(__aarch64__)
            const uint64_t pc = static_cast<ucontext_t *>(context)->uc_mcontext.pc;
            const uint32_t code = *reinterpret_cast<const uint32_t *>(pc);
#elif defined(__x86_64__)
            const auto pc = static_cast<uint64_t>(static_cast<ucontext_t *>(context)->uc_mcontext.gregs[REG_RIP]);
            const uint32_t code = *reinterpret_cast<const uint32_t *>(pc);
#else
            const uint64_t pc = 0u;
            const uint32_t code = 0u;
#endif
            const int size = std::snprintf(text, sizeof(text), "[memory] no way to make the access to guest 0x%llx (code %08x at %p, program at %p)\n",
                                           static_cast<unsigned long long>(address - ram), code, reinterpret_cast<void *>(pc),
                                           reinterpret_cast<void *>(&onFault));
            if (size > 0)
                (void)!::write(2, text, static_cast<size_t>(size));
        }
        // Somebody else's: as it would have gone without this handler.
        if ((g_before.sa_flags & SA_SIGINFO) != 0 && g_before.sa_sigaction)
            g_before.sa_sigaction(signal, info, context);
        else if (g_before.sa_handler != SIG_DFL && g_before.sa_handler != SIG_IGN)
            g_before.sa_handler(signal);
        else
            sigaction(signal, &g_before, nullptr); // the instruction runs again and ends the process
    }

    bool makeViews(size_t ramSize, PS2GuestMemory &memory)
    {
        const size_t page = static_cast<size_t>(sysconf(_SC_PAGESIZE));
        const size_t scratchpad = (PS2_SCRATCHPAD_SIZE + page - 1u) / page * page;
        const int file = memfd_create("ps2-ram", MFD_CLOEXEC);
        if (file < 0)
            return false;
        uint8_t *whole = nullptr;
        bool made = ftruncate(file, static_cast<off_t>(ramSize + scratchpad)) == 0;
        if (made)
        {
            void *space = mmap(nullptr, kSpace + 2u * kMargin, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
            whole = space == MAP_FAILED ? nullptr : static_cast<uint8_t *>(space);
            made = whole != nullptr;
        }
        uint8_t *const ram = whole ? whole + kMargin : nullptr;
        for (const uint32_t view : kPs2RamViews)
            made = made && map(ram + view, ramSize, file, 0);
        made = made && map(ram + PS2_SCRATCHPAD_BASE, scratchpad, file, static_cast<off_t>(ramSize));
        close(file);
        if (!made)
        {
            if (whole)
                munmap(whole, kSpace + 2u * kMargin);
            return false;
        }
        memory.ram = ram;
        memory.scratchpad = ram + PS2_SCRATCHPAD_BASE;
        return true;
    }
#endif
}

PS2GuestMemory ps2AllocateGuestMemory(size_t ramSize)
{
    PS2GuestMemory memory;
#if defined(__linux__)
    if (ramSize == PS2_RAM_SIZE && g_ram.load() == nullptr && makeViews(ramSize, memory))
    {
#if defined(__aarch64__)
        g_doneMark.store(memory.ram + kSpace + kMargin / 2u);
#endif
        g_ram.store(memory.ram);
        static std::once_flag once;
        std::call_once(once, [] {
            struct sigaction action{};
            action.sa_sigaction = &onFault;
            action.sa_flags = SA_SIGINFO | SA_RESTART;
            sigfillset(&action.sa_mask);
            sigaction(SIGSEGV, &action, &g_before);
        });
        return memory;
    }
#endif
#if PS2X_DIRECT_MEMORY
    // Translated code counts on the views.
    std::fprintf(stderr, "[memory] cannot lay out the guest's memory (4 GB of addresses)\n");
    return memory;
#else
    memory.ram = new (std::nothrow) uint8_t[ramSize]();
    memory.scratchpad = new (std::nothrow) uint8_t[PS2_SCRATCHPAD_SIZE]();
    if (!memory.ram || !memory.scratchpad)
        ps2FreeGuestMemory(memory);
    return memory;
#endif
}

void ps2FreeGuestMemory(PS2GuestMemory &memory)
{
#if defined(__linux__)
    if (memory.ram && memory.ram == g_ram.load())
    {
        g_ram.store(nullptr);
        munmap(memory.ram - kMargin, kSpace + 2u * kMargin);
        memory = {};
        return;
    }
#endif
    delete[] memory.ram;
    delete[] memory.scratchpad;
    memory = {};
}

bool ps2GuestMemoryHasViews(const uint8_t *ram)
{
#if defined(__linux__)
    return ram && ram == g_ram.load();
#else
    (void)ram;
    return false;
#endif
}

void ps2SetGuestMemoryRuntime(PS2Runtime *runtime) { g_runtime.store(runtime, std::memory_order_release); }

uint64_t ps2GuestMemoryFaults() { return g_faults.load(std::memory_order_relaxed); }
