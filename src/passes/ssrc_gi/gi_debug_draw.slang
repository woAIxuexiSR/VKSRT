// Debug_SSRC_VisualizeProbeUpdateRays: the only GI graphics draw. Draws the update rays of the
// probe selected by Debug_SSRC_PrepareVisualizeProbeUpdateRays (gi_debug.slang) as a line list
// into `debug`, which is the color attachment (R16G16B16A16_SFLOAT, load op LOAD) while
// GIDebugModule records the draw.
//
// Compiled by the generic single-entry rule of CMakeLists.txt (profile glsl_460, entries
// vertexMain / fragmentMain) without the GI module include path, so it does not import
// gi_bindings: its own 3-binding set, created by GIDebugModule (kDrawBinding* there):
//   0  StructuredBuffer<float4>  Debug_visualize_ray_vertex (GI binding
//      GI_BINDING_DEBUG_VISUALIZE_RAY_VERTEX), VERTEX: 2 vertices per ray in Vulkan clip space
//   1  StructuredBuffer<float4>  Debug_visualize_ray_color (GI_BINDING_DEBUG_VISUALIZE_RAY_COLOR),
//      VERTEX: per ray, rgb = ray radiance, a = 1 to draw / 0 to discard
//   2  Texture2D<float2>         G_depth (GI_BINDING_G_DEPTH_SAMPLED), FRAGMENT: r = linear view
//      depth, g = 1 on a surface, 0 on an empty pixel (GBufferPrimaryRays)
// The buffers are read-only here (NonWritable), so the draw needs neither
// vertexPipelineStoresAndAtomics nor fragmentStoresAndAtomics. No vertex input, no push constants.
//
// Vertex shader: Debug_SSRC_PrepareVisualizeProbeUpdateRays already transformed the vertices
// (giDebugToVulkanClip), because the camera lives in the GI uniform block, which this shader
// cannot import. Vertex v belongs to ray v / 2 (draw arguments {2 n, 1, 0, 0}).
//
// Depth test: there is no depth attachment. The fragment shader compares the line's linear
// view depth (clip w, perspective-correctly interpolated) with G_depth at the pixel and
// discards the fragment if it lies behind the surface by more than kDepthTolerance (relative).
// Rays start at a probe on a visible surface and end on the surface they hit, so the
// tolerance keeps both ends of a visible ray (G_depth is fp16). Pixels without a surface pass.
// Rays with alpha 0 (no result this frame) are discarded.

[[vk::binding(0)]]
StructuredBuffer<float4> g_LineVertices;

[[vk::binding(1)]]
StructuredBuffer<float4> g_LineColors;

[[vk::binding(2)]]
Texture2D<float2> g_SceneDepth;

static const float kDepthTolerance = 0.01f;

struct VSOutput
{
    float4 position : SV_Position;
    nointerpolation float4 color : COLOR0;
    float linearDepth : TEXCOORD0;
};

[shader("vertex")]
VSOutput vertexMain(uint vertexID : SV_VertexID)
{
    const float4 clip = g_LineVertices[vertexID];
    VSOutput output;
    output.position = clip;
    output.color = g_LineColors[vertexID / 2u];
    output.linearDepth = clip.w;
    return output;
}

[shader("fragment")]
float4 fragmentMain(VSOutput input) : SV_Target
{
    if (input.color.a == 0.0f)
        discard;
    const float2 sceneDepth = g_SceneDepth.Load(int3(int2(input.position.xy), 0));
    if (sceneDepth.g > 0.0f && input.linearDepth > sceneDepth.r * (1.0f + kDepthTolerance))
        discard;
    return float4(input.color.rgb, 1.0f);
}
