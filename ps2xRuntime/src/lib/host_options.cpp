#include "runtime/host_options.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>

namespace
{
    // Fills in what the environment asks for.
    struct Initialized : ps2x::HostOptions
    {
        Initialized()
        {
            const char *fps = std::getenv("DQ8_SHOW_FPS");
            showFps = fps && *fps && std::strcmp(fps, "0") != 0;
            if (const char *skip = std::getenv("PS2X_FRAMESKIP"))
                frameSkip = std::strcmp(skip, "auto") == 0 ? ps2x::kFrameSkipAuto : std::clamp(std::atoi(skip), 0, 4);
        }
    };
}

ps2x::HostOptions &ps2x::hostOptions()
{
    static Initialized options;
    return options;
}
