#ifndef PS2_PAD_HOST_H
#define PS2_PAD_HOST_H

#include <cstdint>

// Render-thread half of the pad backend. Samples raylib input once per presented
// frame and latches press edges so a tap between two guest polls still registers.
// Declared here rather than on PSPadBackend so the recompiled corpus, which
// includes ps2_pad.h through ps2_runtime.h, does not rebuild for input changes.
void ps2PadPollHost();

// The same latching, driven by a host that is not raylib. A backend owning its
// own window samples input itself and publishes it here, in the pad report's
// button encoding, with `pressed` carrying edges seen since the last call.
void ps2PadPublishHostState(uint32_t held, uint32_t pressed, uint32_t sticks);

// What the player holds down and the sticks (packed rx,ry,lx,ly), as the pad
// report encodes them, script included. For a menu over the game.
uint32_t ps2PadHostHeld();
uint32_t ps2PadHostSticks();

// While captured the game sees an untouched pad. Buttons still down when that
// ends stay hidden from it until they are let go.
void ps2PadSetCaptured(bool captured);
// `button` with any of `others` opens a menu of the host: the game sees neither
// of them then. Until it is let go nobody knows whether `button` was meant for
// the menu, so that is when the game sees it pressed, if alone. Zero for none.
void ps2PadSetMenuButtons(uint32_t button, uint32_t others);

// Clock for DQ8_PAD_SCRIPT, in guest vsync ticks rather than host frames: the
// game runs well under 60 fps, so a script timed in host frames would fire at
// the wrong point in the game and replay differently on every run.
void ps2PadSetGuestFrame(uint64_t frame);

// The same clock, for anything that wants to name its output in script time.
uint64_t ps2PadCurrentGuestFrame();

#endif
