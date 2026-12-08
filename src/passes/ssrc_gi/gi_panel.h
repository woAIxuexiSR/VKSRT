#pragma once
// ImGui helpers of the GI root and Stage panels. Each slider covers one GIRange of
// gi_config.h with ImGuiSliderFlags_AlwaysClamp, so a dragged or typed (Ctrl + click) value
// stays inside the range (the panel cannot produce a value the JSON validation would reject).
// ImGui's clamp lets a typed "nan" through (both comparisons are false), so the
// float slider keeps the previous value then. Every helper draws the tooltip of its item and
// returns true when the value changed.
#include "gi_config.h"
#include "imgui.h"

#include <cmath>
#include <cstdint>

// Tooltip of the item drawn last (UB field or JSON param, what it does, default, range).
inline void giPanelTooltip(const char *text)
{
    if (text != nullptr && text[0] != '\0')
        ImGui::SetItemTooltip("%s", text);
}

inline bool giPanelSliderFloat(const char *label, float &value, GIRange<float> range, const char *format,
                               const char *tooltip, bool logarithmic = false)
{
    const float previous = value;
    ImGuiSliderFlags flags = ImGuiSliderFlags_AlwaysClamp;
    if (logarithmic)
        flags |= ImGuiSliderFlags_Logarithmic | ImGuiSliderFlags_NoRoundToFormat;
    ImGui::SliderFloat(label, &value, range.min, range.max, format, flags);
    giPanelTooltip(tooltip);
    if (!std::isfinite(value))
        value = previous;
    return value != previous;
}

inline bool giPanelSliderInt(const char *label, int32_t &value, GIRange<int32_t> range, const char *tooltip)
{
    int v = value;
    ImGui::SliderInt(label, &v, range.min, range.max, "%d", ImGuiSliderFlags_AlwaysClamp);
    giPanelTooltip(tooltip);
    if (v == value)
        return false;
    value = v;
    return true;
}

inline bool giPanelSliderUint(const char *label, uint32_t &value, GIRange<uint32_t> range, const char *tooltip,
                              const char *format = "%u")
{
    uint32_t v = value;
    ImGui::SliderScalar(label, ImGuiDataType_U32, &v, &range.min, &range.max, format, ImGuiSliderFlags_AlwaysClamp);
    giPanelTooltip(tooltip);
    if (v == value)
        return false;
    value = v;
    return true;
}

inline bool giPanelCheckbox(const char *label, bool &value, const char *tooltip)
{
    const bool changed = ImGui::Checkbox(label, &value);
    giPanelTooltip(tooltip);
    return changed;
}
