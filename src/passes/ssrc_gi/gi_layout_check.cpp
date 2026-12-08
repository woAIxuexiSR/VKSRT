// Compiles the C++ / Slang mirror headers on every build so their static_asserts (struct
// sizes, offsets, derived constants in gi_constants.h) are checked even before any GI pass
// code includes them. Also compiles the CPU reference header gi_cpu_ref.h. Defines no symbols.
#include "gi_shared.h"
#include "gi_uniforms.h"
#include "gi_cpu_ref.h"
