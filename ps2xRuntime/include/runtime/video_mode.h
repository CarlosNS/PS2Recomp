#ifndef PS2X_VIDEO_MODE_H
#define PS2X_VIDEO_MODE_H

#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace ps2x
{
    // Field (vblank) rate of the emulated video mode: NTSC keeps the 60 Hz
    // the runtime has always used, PAL (PS2X_VIDEO_MODE=PAL) runs at 50 Hz.
    // A PAL game's logic, movies and streams are paced by its 50 Hz vblank;
    // at 60 Hz it runs 20% fast and a 25 fps movie skips one game frame in
    // six (DQ8 then draws its movie texture before it was uploaded).
    struct VideoFieldRate
    {
        uint64_t numerator;   // fields per second = numerator / denominator
        uint64_t denominator;
        uint64_t periodMicroseconds;
        bool pal;
    };

    inline const VideoFieldRate &videoFieldRate()
    {
        static const VideoFieldRate rate = []
        {
            const char *mode = std::getenv("PS2X_VIDEO_MODE");
            if (mode && (std::strcmp(mode, "PAL") == 0 || std::strcmp(mode, "pal") == 0))
                return VideoFieldRate{50u, 1u, 20000u, true};
            return VideoFieldRate{60000u, 1001u, 16667u, false};
        }();
        return rate;
    }

    inline double videoFieldsPerSecond()
    {
        const VideoFieldRate &rate = videoFieldRate();
        return static_cast<double>(rate.numerator) / static_cast<double>(rate.denominator);
    }
}

#endif
