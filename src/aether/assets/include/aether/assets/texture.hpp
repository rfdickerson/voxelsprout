#pragma once
#include <aether/formats/dds.hpp>
#include <aether/scene/image.hpp>
#include <string>

namespace aether::assets {
struct TextureProvenance {
    formats::Profile profile;
    std::string source; // Caller path/archive label, owned; not used for lookup.
    std::vector<formats::DdsMip> source_mips; // Original byte ranges, including container offset.
};
struct ConvertedTexture {
    scene::Image image; // May be passed to a renderer without the provenance sidecar.
    TextureProvenance provenance;
};
// Input borrowed only during call. No source discovery, material inference or GPU work.
[[nodiscard]] formats::InspectionResult<ConvertedTexture> convert_dds(
    std::span<const std::byte> bytes, formats::Profile profile, std::string_view source,
    scene::ColorSpace color_space, formats::DdsLimits limits = {});
}
