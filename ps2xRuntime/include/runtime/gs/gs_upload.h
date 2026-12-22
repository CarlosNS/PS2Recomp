#pragma once

#include "runtime/gs/gs_types.h"

#include <cstdint>

// Writes the pixels that data completes of a host-to-local transfer into GS
// local memory, a row at a time, and advances state: what GSCpuBackend does in
// UploadImage, for backends that keep local memory themselves. Returns the
// bytes it took. What is left while the transfer goes on is less than a pixel.
uint32_t gsUploadToMemory(uint8_t *vram, uint32_t vramSize, const GSTransferCommand &transfer,
                          GSTransferSnapshot &state, const uint8_t *data, uint32_t sizeBytes);
