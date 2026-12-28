#pragma once
#include "common/types.hpp"

// The selected CMake backend supplies GPU primitives at compile time, including
// device-callable operations. OS adapters never select or implement a GPU backend.
#include YOLO_BACKEND_HEADER

using gpu::Device;
using gpu::Pool;
using gpu::copygpu;
using gpu::readgpu;
using gpu::reduceRows;
using gpu::run;
using gpu::syncGPU;
using gpu::writegpu;
