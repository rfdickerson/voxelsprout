#pragma once

#include "import/imported_scene.h"
#include <cctype>
#include <span>

namespace odai::importer {

// Shared by every acquireImportedTexture caller -- scene chunks, weather clouds,
// skinned actors -- and it has to be ONE definition: reference counting is keyed
// on this string, so two callers normalizing differently would upload the same
// file twice and release the wrong slot.
inline std::string normalizedImportedTextureKey(
    std::string_view sourcePath,
    odai::importer::TextureFormat format = odai::importer::TextureFormat::RGBA8,
    bool linearData = false, std::uint8_t clampMode = 3, std::uint32_t layers = 1) {
    std::string key(sourcePath);
    for (char& c : key) {
        if (c == '\\') {
            c = '/';
        } else {
            c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        }
    }
    if (key.empty()) {
        return key;
    }
    key += "|layers=" + std::to_string(layers);
    key += "|clamp=" + std::to_string(clampMode);
    if (linearData) key += "|linear-data";
    key += "|format=" + std::to_string(static_cast<unsigned>(format));
    return key;
}

inline std::string normalizedImportedTextureKey(const odai::importer::ImportedSceneTexture& texture) {
    auto key = normalizedImportedTextureKey(texture.sourcePath, texture.format,
        texture.linearData, texture.clampMode, texture.arrayLayers);
    if (key.empty()) return key;
    std::uint64_t hash = 1469598103934665603ull;
    for (auto byte : texture.rgba8) { hash ^= byte; hash *= 1099511628211ull; }
    return key + "|" + std::to_string(texture.width) + "x" + std::to_string(texture.height) +
        "|mips=" + std::to_string(texture.mipLevelCount) + "|bytes=" + std::to_string(hash);
}

// Prepare while texture bytes are immutable, off the publication thread.
inline std::vector<std::string> prepareImportedTextureKeys(
    std::span<const ImportedSceneTexture> textures) {
    std::vector<std::string> keys;
    keys.reserve(textures.size());
    for (const auto& texture : textures) keys.push_back(normalizedImportedTextureKey(texture));
    return keys;
}

} // namespace odai::importer
