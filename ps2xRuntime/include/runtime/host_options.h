#pragma once

#include <atomic>

// What the player can change about the built-in window while the game runs.
// Each starts from its environment variable. A header of its own so that the
// recompiled corpus, which includes ps2_runtime.h, does not rebuild with it.
namespace ps2x
{
    enum class DisplayAspect : int
    {
        Auto,     // the game's own screen-size option, else PS2X_DISPLAY_ASPECT
        Standard, // 4:3
        Wide,     // 16:9
        Stretch,  // the whole window
    };

    inline constexpr int kFrameSkipAuto = -1;

    struct HostOptions
    {
        std::atomic<bool> showFps{false};                       // DQ8_SHOW_FPS
        std::atomic<int> frameSkip{0};                          // PS2X_FRAMESKIP: 0 to 4, or kFrameSkipAuto
        std::atomic<DisplayAspect> aspect{DisplayAspect::Auto};
        std::atomic<bool> integerScale{false};                  // whole multiples of the frame's height
        std::atomic<bool> sharpPixels{false};                   // no smoothing
    };

    HostOptions &hostOptions();
}
