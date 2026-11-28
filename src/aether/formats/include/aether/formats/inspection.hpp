#pragma once

#include <cstddef>
#include <cstdint>
#include <expected>
#include <span>
#include <string_view>

namespace aether::formats {

// Explicit format profiles, not a claim that a file's originating patch can be detected.
enum class Profile { morrowind, oblivion, skyrim_classic };
enum class InspectionErrorCode { truncated, invalid_format, unsupported_version, unsupported_feature, resource_limit };
struct InspectionError {
    InspectionErrorCode code;
    std::size_t offset; // Absolute byte offset in supplied file, including nested errors.
    std::string_view context; // Static text; never a borrowed filename or untrusted bytes.
};
template <typename T> using InspectionResult = std::expected<T, InspectionError>;

struct ArchiveInfo {
    std::uint32_t version = 0;
    std::uint32_t flags = 0;
    std::uint32_t files = 0;
    std::uint32_t folders = 0;
    std::size_t index_offset = 0;
    std::size_t minimum_index_end = 0;
};
struct PluginInfo {
    float version = 0;
    std::uint32_t flags = 0;
    std::uint32_t declared_records = 0; // Advisory; not recomputed or silently corrected.
    std::size_t records = 0; // Includes the TES3/TES4 header record.
    std::size_t groups = 0;
    std::size_t subrecords = 0;
};
struct InspectionLimits {
    std::size_t max_objects = 1'000'000; // Total records, groups and subrecords.
    std::size_t max_group_depth = 64; // Hard ceiling also 64; no recursive parsing.
};

[[nodiscard]] std::expected<Profile, std::string_view> parse_profile(std::string_view name) noexcept;
[[nodiscard]] std::string_view profile_name(Profile profile) noexcept;
[[nodiscard]] std::string_view error_name(InspectionErrorCode code) noexcept;

// Borrow input only for the call. No allocation, I/O, decompression or semantic
// interpretation. Archive success covers header/index extents ONLY, not file
// entries, paths, hashes or payloads. Plugin success covers uncompressed framing
// and HEDR; all other subrecord contents remain opaque. See docs/INSPECTION.md.
[[nodiscard]] InspectionResult<ArchiveInfo> inspect_archive(
    std::span<const std::byte> bytes, Profile profile) noexcept;
[[nodiscard]] InspectionResult<PluginInfo> inspect_plugin(
    std::span<const std::byte> bytes, Profile profile, InspectionLimits limits = {}) noexcept;

} // namespace aether::formats
