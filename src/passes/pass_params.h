#pragma once

// Typed reads of a pass's JSON "params" with field-level error messages.
//
// nlohmann's get<T>() either throws a type_error that names neither the field nor the value, or
// silently converts (booleans to numbers, negative or fractional numbers to unsigned). Each
// reader checks the JSON type first and throws std::runtime_error of the form
//   "<PASS>: param '<key>' expects <type>, got <json type> <value>"
// A missing key returns the default. Range checks stay in the pass.
//
// Usage:
//   const PassParams p("FXAA", params);
//   spanMax = p.readFloat("span_max", spanMax);

#include <glm/glm.hpp>
#include <nlohmann/json.hpp>

#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

// "<JSON type> <value>", e.g. `string "abc"` or `number -3`.
inline std::string describeJson(const nlohmann::json &value)
{
    return std::string(value.type_name()) + " " + value.dump();
}

class PassParams
{
public:
    // passName prefixes every error message; params may be null (no "params" in the config).
    // Both are referenced, not copied, and must outlive this object.
    PassParams(const char *_passName, const nlohmann::json &_params) : passName(_passName), params(_params) {}

    uint32_t readUint(const char *key, uint32_t defaultValue) const
    {
        const nlohmann::json *value = find(key);
        if (value == nullptr)
            return defaultValue;
        constexpr const char *expected = "an unsigned 32-bit integer";
        if (!value->is_number_integer())
            throwTypeMismatch(key, expected, *value);
        if (value->is_number_unsigned())
        {
            const uint64_t v = value->get<uint64_t>();
            if (v > std::numeric_limits<uint32_t>::max())
                throwTypeMismatch(key, expected, *value);
            return static_cast<uint32_t>(v);
        }
        const int64_t v = value->get<int64_t>();
        if (v < 0 || v > static_cast<int64_t>(std::numeric_limits<uint32_t>::max()))
            throwTypeMismatch(key, expected, *value);
        return static_cast<uint32_t>(v);
    }

    // Values beyond the float range become +-inf; the pass's range checks reject them.
    float readFloat(const char *key, float defaultValue) const
    {
        const nlohmann::json *value = find(key);
        if (value == nullptr)
            return defaultValue;
        if (!value->is_number())
            throwTypeMismatch(key, "a number", *value);
        return static_cast<float>(value->get<double>());
    }

    bool readBool(const char *key, bool defaultValue) const
    {
        const nlohmann::json *value = find(key);
        if (value == nullptr)
            return defaultValue;
        if (!value->is_boolean())
            throwTypeMismatch(key, "a boolean", *value);
        return value->get<bool>();
    }

    glm::vec3 readVec3(const char *key, glm::vec3 defaultValue) const
    {
        const nlohmann::json *value = find(key);
        if (value == nullptr)
            return defaultValue;
        constexpr const char *expected = "an array of 3 numbers";
        if (!value->is_array() || value->size() != 3)
            throwTypeMismatch(key, expected, *value);
        glm::vec3 v;
        for (int i = 0; i < 3; ++i)
        {
            if (!(*value)[i].is_number())
                throwTypeMismatch(key, expected, *value);
            v[i] = static_cast<float>((*value)[i].get<double>());
        }
        return v;
    }

    std::string readString(const char *key, const std::string &defaultValue) const
    {
        const nlohmann::json *value = find(key);
        if (value == nullptr)
            return defaultValue;
        if (!value->is_string())
            throwTypeMismatch(key, "a string", *value);
        return value->get<std::string>();
    }

private:
    const char *passName;
    const nlohmann::json &params;

    const nlohmann::json *find(const char *key) const
    {
        if (!params.is_object())
            return nullptr;
        auto it = params.find(key);
        return it == params.end() ? nullptr : &*it;
    }

    [[noreturn]] void throwTypeMismatch(const char *key, const char *expected, const nlohmann::json &value) const
    {
        throw std::runtime_error(std::string(passName) + ": param '" + key + "' expects " + expected + ", got " +
                                 describeJson(value));
    }
};
