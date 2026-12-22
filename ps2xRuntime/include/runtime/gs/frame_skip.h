#pragma once

#include <chrono>
#include <cstdint>

// Leaving out the drawing of some game frames while the game itself goes on at
// its own speed. A header of its own: gs_frontend.h reaches the whole
// recompiled corpus.
namespace ps2x
{
    // A game frame is the run of draws into off-screen buffers that ends with
    // draws into the displayed buffer (DQ8 renders into buffer 0 and upscales
    // it into the shown one). A skipped frame drops all its draws, so the
    // screen keeps the previous frame while the game logic, the uploads and the
    // sound go on. Games that draw straight into the displayed buffer never
    // start an off-screen frame and are never skipped.
    //
    // A setting of N skips N frames after each drawn one. kFrameSkipAuto draws
    // every other frame while the emulation cannot keep real time with all of
    // them, and tries them all again from time to time.
    //
    // Not thread safe: everything here belongs to the thread that feeds the GS.
    class FrameSkipper
    {
    public:
        using Clock = std::chrono::steady_clock;

        // Called before each draw, with the host option as it is now, the
        // vblanks so far and the length of one. True when the draw is dropped.
        bool draw(bool toDisplay, int wanted, uint64_t tick, uint64_t vblankMicros, Clock::time_point (*now)());

        // Whether draw() has to be called at all. Turned off in the middle of
        // a skipped frame, it stays on until the next one, which starts whole.
        [[nodiscard]] bool enabled(int wanted) const { return m_skipping || m_setting != 0 || wanted != 0; }

        // Nothing drawn now would be seen. False once the frame reached the
        // displayed buffer: what comes next may already be the next frame.
        [[nodiscard]] bool dropping(uint64_t tick) const { return m_skipping && !m_inDisplay && !stale(tick); }

    private:
        // A frame that long does not end the way this expects (a loading
        // screen, a movie): draw whatever comes.
        static constexpr uint64_t kLongestFrame = 12u; // vblanks
        [[nodiscard]] bool stale(uint64_t tick) const { return tick > m_frameTick + kLongestFrame; }

        void startFrame(int wanted, uint64_t tick, uint64_t vblankMicros, Clock::time_point now);
        void followLoad(uint64_t tick, uint64_t vblankMicros, Clock::time_point now);

        int m_setting = 0; // the option as the last frame started with it
        bool m_skipping = false;
        bool m_inDisplay = false; // the current frame reached the displayed buffer
        int m_skippedInRow = 0;
        uint64_t m_frameTick = 0;
        Clock::time_point m_frameHost{};

        // kFrameSkipAuto.
        bool m_alternating = false;
        double m_lag = 1.0;                    // host time / emulated time, smoothed
        Clock::time_point m_modeSince{};       // when m_alternating last changed
        std::chrono::milliseconds m_hold{1000}; // how long to alternate before trying every frame
    };

    // The one of the GS frontend.
    FrameSkipper &frameSkipper();

    // Whether to leave out a VU1 program the VIF starts now (or continues, for
    // MSCNT): in a skipped frame its only product, the packets it kicks, would
    // be dropped. PS2X_FRAMESKIP_VU1=1 runs them all the same.
    bool dropVu1Program(bool continues, uint64_t tick);
}
