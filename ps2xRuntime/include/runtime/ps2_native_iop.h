#pragma once

#include <cstdint>
#include <string>
#include <vector>

class PS2Runtime;

// Modules named here load onto an emulated IOP with an SPU2 instead of being
// stubbed: the game's RPCs run their real code, and what the SPU2 mixes plays
// on the host audio device.
namespace ps2_native_iop
{
    // File names as the game loads them, for example "LIBSD.IRX". Call this
    // before the game starts.
    void setModules(PS2Runtime &runtime, std::vector<std::string> names);
    // 0 mutes the output. The IOP keeps running in step with the device either
    // way, since games wait on their sound driver. Any thread.
    void setVolume(float volume);
    // Stops the device, and with it the IOP that runs in step with it, for a
    // host pause; sound picks up where it left off. Any thread.
    void setPaused(bool paused);

    // Called by the runtime; the stream starts with the first native module.
    void startAudio(PS2Runtime &runtime);
    void stopAudio();
    // The game's time at a vblank, in 48 kHz samples (vblanks so far times
    // samples per field). The IOP and its sound follow the game's time instead
    // of the device's, so a game running below full speed plays its music
    // slightly slower instead of running out of data (dropouts, noise).
    // PS2X_AUDIO_FREE_RUN=1 turns this off.
    void reportGuestClock(uint64_t samples);
    // How much sound the native IOP has played, in 48 kHz samples, for code
    // that paces data the game streams into it (movie audio). False when no
    // sound is running.
    bool soundPlayed(uint64_t &samples);
}
