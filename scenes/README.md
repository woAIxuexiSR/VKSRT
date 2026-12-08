# Scene Configuration

Config files define a pipeline of render passes executed in order. Each pass receives the output image of the previous pass.

```json
{
    "passes": [
        { "type": "path_tracing", "params": { "maxDepth": 8, "scene": { "type": "cornell_box" } } },
        { "type": "taa" },
        { "type": "tonemap" },
        { "type": "blit" }
    ]
}
```

Run with: `main.exe --config ../../scenes/path_tracing.json`

## Top-level fields

| Field | Type | Description |
|-------|------|-------------|
| `passes` | array | Required. Ordered pipeline of passes. |
| `window` | object | Optional. `{ "width": 1600, "height": 1200 }`. Defaults used when absent. |
| `camera` | object | Optional. `pos` / `target` / `fov`. |
| `scene` | object | Optional. Scene specification shared across passes (see below). |

All paths inside the config (model `path`, network `loadPath` / `savePath`, etc.) are resolved relative to the directory of the config file. Absolute paths are used as-is.

## Render Passes

### `ray_tracing` — Debug Visualization

Visualizes scene attributes (material, position, normal, UV). Shading mode is selectable at runtime via ImGui.

| Param | Type | Default | Description |
|-------|------|---------|-------------|
| `scene` | object | cornell_box | Scene specification |

### `path_tracing` — Megakernel Path Tracing

Standard path tracer with NEE and MIS. Uses RT pipeline (raygen/miss/closesthit).

| Param | Type | Default | Description |
|-------|------|---------|-------------|
| `maxDepth` | int | 8 | Maximum bounce depth |
| `rrDepth` | int | 3 | Russian Roulette starts at this depth |
| `scene` | object | cornell_box | Scene specification |

### `light_tracing` — Light Tracing

Photon emission from light sources with camera splatting.

| Param | Type | Default | Description |
|-------|------|---------|-------------|
| `maxDepth` | int | 8 | Maximum light path depth |
| `rrDepth` | int | 3 | Russian Roulette starts at this depth |
| `scene` | object | cornell_box | Scene specification |

### `wavefront_pt` — Wavefront Path Tracing

Compute-based path tracer with separate kernels per stage and indirect dispatch.

| Param | Type | Default | Description |
|-------|------|---------|-------------|
| `maxDepth` | int | 8 | Maximum bounce depth |
| `rrDepth` | int | 3 | Russian Roulette starts at this depth |
| `scene` | object | cornell_box | Scene specification |

### `branch_pt` — Branching Path Tracing

Tree-based branching path tracer for stylized rendering. Supports nonlinear stylization g(integral L) with debiasing.

| Param | Type | Default | Description |
|-------|------|---------|-------------|
| `maxDepth` | int | 8 | Maximum tree depth |
| `rrDepth` | int | 3 | Russian Roulette starts at this depth |
| `innerSamples` | int[] | [4, 2, 1, 1] | Branching factor per rough-bounce depth (up to 4 entries, last value repeats) |
| `useDebiasing` | int | 1 | 0=Off, 1=Jackknife, 2=Telescoping |
| `debiasR` | float | 0.5 | Geometric distribution parameter r for debiasing |
| `vramBudgetMB` | int | 4096 | VRAM budget (MB) for vertex buffer tiling |
| `scene` | object | cornell_box | Scene specification |

### `ssrc_gi` — Screen-Space Radiance Cache GI

Real-time dynamic GI based on AMD Capsaicin GI-1.0 (screen-space radiance cache: world-space hash grid + screen-space probes, compute + ray query). Outputs an HDR image; use the chain `ssrc_gi -> tonemap -> fxaa -> blit` and do not add `taa`. Lights are the scene's emissive triangles. Needs a device that can force a 32-wide subgroup and supports ray query; otherwise startup fails with the failed check. Each stage has an ImGui panel (switches, parameters, GPU time).

| Param | Type | Default | Description |
|-------|------|---------|-------------|
| `reflection_enabled` | bool | true | Glossy reflections (Stage 5) |
| `use_adaptive_probes` | bool | false | Add adaptive probes on top of the uniform probe grid |
| `offline_warmup_frames` | uint | 64 | Frames rendered before `--offline` starts accumulating, so caches and history converge |
| `debug_channel` | string | "none" | Show an intermediate buffer instead of the final image (names listed in the panel) |
| ... | | | Resource limits, per-stage switches (`stage_*_enabled`) and other tuning fields; see `ssrc_gi.json` and `src/passes/ssrc_gi/gi_config.h` |

### `taa` — Temporal Anti-Aliasing

Frame accumulation with reprojection and neighborhood clamping.

| Param | Type | Default | Description |
|-------|------|---------|-------------|
| `blendFactor` | float | 0.1 | Temporal blend weight (lower = more accumulation) |

### `bilateral` — Bilateral Denoise

Edge-preserving denoising using G-buffer (normal + position).

| Param | Type | Default | Description |
|-------|------|---------|-------------|
| `sigmaS` | float | 3.0 | Spatial sigma (pixels) |
| `sigmaN` | float | 0.1 | Normal edge-stopping threshold |
| `sigmaP` | float | 0.1 | Position edge-stopping threshold |
| `kernelRadius` | int | 5 | Filter radius (pixels) |

### `tonemap` — Tone Mapping

ACES filmic tone mapping.

| Param | Type | Default | Description |
|-------|------|---------|-------------|
| `exposure` | float | 1.0 | Exposure multiplier |

### `fxaa` — Fast Approximate Anti-Aliasing

Single-pass FXAA on an LDR image. Place it after `tonemap` and before `blit`; it needs an upstream pass and warns if the input is not `R8G8B8A8_UNORM`. Output has the input's size. Disable it with the pass-level `"enabled": false` (next to `type`), which forwards the input unchanged.

| Param | Type | Default | Description |
|-------|------|---------|-------------|
| `reduce_min` | float | 1/128 (0.0078125) | Lower bound of the edge direction scale; avoids division by zero in flat regions. Must be >= 0 |
| `reduce_mul` | float | 1/8 (0.125) | Attenuates the edge direction by the local mean luminance. Must be >= 0 |
| `span_max` | float | 8.0 | Maximum sample span along the edge, in pixels. Must be >= 1 |

A wrong JSON type or an out-of-range value stops startup with an error naming the field.

### `blit` — Blit to Swapchain

Copies the pipeline result to the swapchain for display. No parameters. Should be the last pass.

## Scene Specification

Passes that load a scene accept a `scene` object in `params`:

```json
"scene": {
    "type": "cornell_box"
}
```

```json
"scene": {
    "type": "model",
    "path": "../../assets/bunny.obj",
    "scale": 0.01,
    "offset": [0, 0, 0]
}
```

| Param | Type | Default | Description |
|-------|------|---------|-------------|
| `type` | string | "cornell_box" | `"cornell_box"` for built-in scene, `"model"` to load a file |
| `path` | string | — | Model file path (required when type=`"model"`) |
| `scale` | float | 1.0 | Uniform scale factor |
| `offset` | float[3] | [0,0,0] | Translation offset |

## Example Configs

| Config | Pipeline |
|--------|----------|
| `ray_tracing.json` | ray_tracing -> tonemap -> blit |
| `path_tracing.json` | path_tracing -> taa -> bilateral -> tonemap -> blit |
| `path_tracing_fxaa.json` | path_tracing -> tonemap -> fxaa -> blit |
| `ssrc_gi.json` | ssrc_gi -> tonemap -> fxaa -> blit (1280x720) |
| `light_tracing.json` | light_tracing -> taa -> tonemap -> blit |
| `wavefront_pt.json` | wavefront_pt -> taa -> bilateral -> tonemap -> blit |
| `branch_pt.json` | branch_pt -> taa -> tonemap -> blit |
