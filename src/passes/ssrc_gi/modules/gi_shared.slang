// GPU structs shared across GI kernels (std430) and the gCounters / gIndirectArgs indices.
// Mirrors src/passes/ssrc_gi/gi_shared.h, where sizes and offsets are static_asserted. Field
// order must stay identical on both sides; Slang uses PascalCase, C++ camelCase.
// Constants come from gi_constants.h. Importing this module does not make those macros visible;
// kernels that need them #include "gi_constants.h" themselves.
module gi_shared;

#include "gi_constants.h"

// ---------------------------------------------------------------------------------------------
// gCounters indices. Slang enums do not convert to integers implicitly, so the enum only
// provides the numbering (same order as the C++ enum, both expand GI_COUNTER_LIST); kernels
// index with the uint constants GI_COUNTER_<NAME>, e.g. gCounters[GI_COUNTER_RAY_COUNT].
// ---------------------------------------------------------------------------------------------
#define GI_X(name) name,
public enum GICounter : uint
{
    GI_COUNTER_LIST(GI_X)
    ENUM_COUNT
};
#undef GI_X

#define GI_X(name) public static const uint GI_COUNTER_##name = uint(GICounter.name);
GI_COUNTER_LIST(GI_X)
#undef GI_X
public static const uint GI_COUNTER_ENUM_COUNT = uint(GICounter.ENUM_COUNT);

// ---------------------------------------------------------------------------------------------
// gIndirectArgs slots: GI_INDIRECT_SLOT_<NAME>, e.g. gIndirectArgs[GI_INDIRECT_SLOT_DI_SSRT].
// ---------------------------------------------------------------------------------------------
#define GI_X(name) name,
public enum GIIndirectSlot : uint
{
    GI_INDIRECT_SLOT_LIST(GI_X)
    ENUM_COUNT
};
#undef GI_X

#define GI_X(name) public static const uint GI_INDIRECT_SLOT_##name = uint(GIIndirectSlot.name);
GI_INDIRECT_SLOT_LIST(GI_X)
#undef GI_X
public static const uint GI_INDIRECT_SLOT_ENUM_COUNT = uint(GIIndirectSlot.ENUM_COUNT);

// ---------------------------------------------------------------------------------------------
// Push constants shared by every GI pipeline (16 B).
// ---------------------------------------------------------------------------------------------
public struct GIPushConstants
{
    public uint arg0;
    public uint arg1;
    public uint arg2;
    public uint arg3;
};

// ---------------------------------------------------------------------------------------------
// One gIndirectArgs slot (16 B; DispatchIndirectCommand is an alias).
// ---------------------------------------------------------------------------------------------
public struct GIDispatchIndirectCommand
{
    public uint ThreadGroupCountX;
    public uint ThreadGroupCountY;
    public uint ThreadGroupCountZ;
    public uint Padding0;
};
public typealias DispatchIndirectCommand = GIDispatchIndirectCommand;

// ---------------------------------------------------------------------------------------------
// GI_Light_Buffer entry (std430, 64 B). Index 0 is the constant sky, 1..N emissive triangles.
// ---------------------------------------------------------------------------------------------
public struct GILightData
{
    public float3 V0;       // world-space vertex 0
    public uint   Type;     // LIGHT_TYPE_SKY / LIGHT_TYPE_AREA
    public float3 V1;       // world-space vertex 1
    public float  Area;     // world-space area
    public float3 V2;       // world-space vertex 2
    public uint   SourceIndex; // LightTriangle index, INVALID_U32 for the sky
    public float3 Radiance; // emission.rgb * emission.a
    public float  Luminance;   // rgbAverage(Radiance)
};

// ---------------------------------------------------------------------------------------------
// Packed probe update ray result (same bits as the uint2 in probe_update_ray_result):
//   RGBypass: [15:0] f16(R), [30:16] f16(G) without its sign bit, [31] bBypass
//   BInvPdf:  [15:0] f16(B), [31:16] f16(InvPdf)
// ---------------------------------------------------------------------------------------------
public struct GIPackedProbeUpdateRayResult
{
    public uint RGBypass;
    public uint BInvPdf;
};

// ---------------------------------------------------------------------------------------------
// packRadianceA16 result (same bits as the uint2 in ray_to_trace_result):
//   RG: [15:0] f16(R), [31:16] f16(G);  BA: [15:0] f16(B), [31:16] unorm16(A)
// ---------------------------------------------------------------------------------------------
public struct GIPackedRadianceA16
{
    public uint RG;
    public uint BA;
};
