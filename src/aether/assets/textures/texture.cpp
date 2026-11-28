#include <aether/assets/texture.hpp>
#include <algorithm>
#include <new>

namespace aether::assets {
formats::InspectionResult<ConvertedTexture> convert_dds(std::span<const std::byte> bytes,
    formats::Profile profile, std::string_view source, scene::ColorSpace color_space, formats::DdsLimits limits) {
    using Code = formats::InspectionErrorCode;
    const auto fail = [](Code code, std::string_view context) {
        return std::unexpected(formats::InspectionError{code, 0, context});
    };
    if (profile != formats::Profile::morrowind && profile != formats::Profile::oblivion && profile != formats::Profile::skyrim_classic)
        return fail(Code::unsupported_version, "texture profile");
    if (color_space != scene::ColorSpace::linear && color_space != scene::ColorSpace::srgb)
        return fail(Code::unsupported_feature, "texture color space");
    if (source.size() > 4096) return fail(Code::resource_limit, "texture provenance label");
    const auto dds = formats::inspect_dds(bytes, limits);
    if (!dds) return std::unexpected(dds.error());
    try {
        scene::ImageEncoding encoding{};
        switch (dds->encoding) {
        case formats::DdsEncoding::rgba8: case formats::DdsEncoding::bgra8: encoding = scene::ImageEncoding::rgba8; break;
        case formats::DdsEncoding::dxt1: encoding = scene::ImageEncoding::bc1; break;
        case formats::DdsEncoding::dxt3: encoding = scene::ImageEncoding::bc2; break;
        case formats::DdsEncoding::dxt5: encoding = scene::ImageEncoding::bc3; break;
        }
        ConvertedTexture result{{encoding, color_space, {}, {}}, {profile, std::string{source}, {}}};
        const auto payload = bytes.subspan(128);
        result.image.bytes.assign(payload.begin(), payload.end());
        for (std::uint32_t mip = 0; mip < dds->mip_count; ++mip) {
            const auto& part = dds->mips[mip];
            result.image.mips.push_back({part.width, part.height, part.offset - 128, part.size, part.row_pitch});
            result.provenance.source_mips.push_back(part);
        }
        if (dds->encoding == formats::DdsEncoding::bgra8) {
            for (std::size_t i = 0; i < result.image.bytes.size(); i += 4)
                std::swap(result.image.bytes[i], result.image.bytes[i + 2]);
        }
        return result;
    } catch (const std::bad_alloc&) { return fail(Code::resource_limit, "texture allocation failed"); }
}
}
