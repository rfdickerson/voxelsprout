#include <aether/formats/plugin_index.hpp>
#include <aether/core/binary_reader.hpp>

#include <array>

namespace aether::formats {
namespace {
using core::BinaryReader;
using Code = InspectionErrorCode;
constexpr auto fail(Code code, std::size_t offset, std::string_view context) noexcept {
    return std::unexpected(InspectionError{code, offset, context});
}
bool valid_profile(Profile profile) noexcept {
    return profile == Profile::morrowind || profile == Profile::oblivion || profile == Profile::skyrim_classic;
}
// Callers first validate a complete fixed-size header (or subrecord payload).
// These helpers decode values, never reinterpret file storage as C++ structs.
template <typename T>
T number(std::span<const std::byte> header, std::size_t offset) noexcept {
    BinaryReader reader{header.subspan(offset, sizeof(T))};
    return *reader.read_le<T>();
}
bool tag(std::span<const std::byte> header, std::string_view value) noexcept {
    for (std::size_t i = 0; i < 4; ++i) {
        if (std::to_integer<unsigned char>(header[i]) != static_cast<unsigned char>(value[i])) return false;
    }
    return true;
}
}

std::expected<Profile, std::string_view> parse_profile(std::string_view name) noexcept {
    if (name == "morrowind") return Profile::morrowind;
    if (name == "oblivion") return Profile::oblivion;
    if (name == "skyrim-classic") return Profile::skyrim_classic;
    return std::unexpected("expected morrowind, oblivion, or skyrim-classic");
}
std::string_view profile_name(Profile profile) noexcept {
    switch (profile) {
    case Profile::morrowind: return "morrowind";
    case Profile::oblivion: return "oblivion";
    case Profile::skyrim_classic: return "skyrim-classic";
    }
    return "unsupported";
}
std::string_view error_name(Code code) noexcept {
    switch (code) {
    case Code::truncated: return "truncated";
    case Code::invalid_format: return "invalid-format";
    case Code::unsupported_version: return "unsupported-version";
    case Code::unsupported_feature: return "unsupported-feature";
    case Code::resource_limit: return "resource-limit";
    }
    return "unknown-error";
}

InspectionResult<ArchiveInfo> inspect_archive(std::span<const std::byte> bytes, Profile profile) noexcept {
    if (!valid_profile(profile)) return fail(Code::unsupported_feature, 0, "profile");
    BinaryReader reader{bytes};
    ArchiveInfo info;
    if (profile == Profile::morrowind) {
        const auto header = reader.read_bytes(12);
        if (!header) return fail(Code::truncated, 0, "Morrowind BSA header");
        info.version = number<std::uint32_t>(*header, 0);
        if (info.version != 0x100) return fail(Code::unsupported_version, 0, "Morrowind BSA magic/version");
        const auto hash_relative = number<std::uint32_t>(*header, 4);
        info.files = number<std::uint32_t>(*header, 8);
        // Relative offset is checked before adding the 12-byte header base.
        if (!reader.region(12, hash_relative)) return fail(Code::truncated, 4, "hash table offset");
        const auto records = reader.region(12, info.files, 8);
        if (!records) return fail(Code::truncated, 8, "file record table extent");
        if (records->size() > hash_relative) return fail(Code::invalid_format, 4, "hash table overlaps file records");
        info.index_offset = 12 + static_cast<std::size_t>(hash_relative);
        const auto hashes = reader.region(info.index_offset, info.files, 8);
        if (!hashes) return fail(Code::truncated, info.index_offset, "hash table extent");
        info.minimum_index_end = info.index_offset + hashes->size();
        return info;
    }
    const auto header = reader.read_bytes(36);
    if (!header) return fail(Code::truncated, 0, "BSA header");
    if (number<std::uint32_t>(*header, 0) != 0x00415342) return fail(Code::invalid_format, 0, "BSA magic");
    info.version = number<std::uint32_t>(*header, 4);
    const std::uint32_t expected = profile == Profile::oblivion ? 103U : 104U;
    if (info.version != expected) return fail(Code::unsupported_version, 4, "BSA version does not match profile");
    info.index_offset = number<std::uint32_t>(*header, 8);
    if (info.index_offset < 36) return fail(Code::invalid_format, 8, "folder table overlaps header");
    info.flags = number<std::uint32_t>(*header, 12);
    if (profile == Profile::skyrim_classic && (info.flags & (0x40U | 0x200U)) != 0) return fail(Code::unsupported_feature, 12, "console archive encoding");
    info.folders = number<std::uint32_t>(*header, 16);
    info.files = number<std::uint32_t>(*header, 20);
    const auto folder_names = number<std::uint32_t>(*header, 24);
    const auto file_names = number<std::uint32_t>(*header, 28);
    if ((info.folders == 0) != (info.files == 0)) return fail(Code::invalid_format, 16, "inconsistent folder/file counts");
    if (((info.flags & 1U) == 0 && folder_names != 0) || ((info.flags & 2U) == 0 && file_names != 0)) {
        return fail(Code::invalid_format, 24, "name lengths without name flags");
    }
    const auto folders = reader.region(info.index_offset, info.folders, 16);
    if (!folders) return fail(Code::truncated, 8, "folder table extent");
    std::uint64_t total_files = 0;
    for (std::size_t offset = 0; offset < folders->size(); offset += 16) {
        total_files += number<std::uint32_t>(*folders, offset + 8);
    }
    if (total_files != info.files) return fail(Code::invalid_format, 20, "folder counts disagree with file count");
    std::size_t end = info.index_offset + folders->size();
    // Lower bound only: file records + optional folder length bytes + names.
    // Validate each addition via bounded ranges, including on 32-bit size_t.
    const std::array<std::array<std::size_t, 2>, 4> extents{{
        {info.files, 16}, {(info.flags & 1U) != 0 ? info.folders : 0U, 1},
        {folder_names, 1}, {file_names, 1}}};
    for (const auto& extent : extents) {
        const auto range = reader.region(end, extent[0], extent[1]);
        if (!range) return fail(Code::truncated, end, "minimum archive index extent");
        end += range->size();
    }
    info.minimum_index_end = end;
    return info;
}

static InspectionResult<PluginInfo> inspect_plugin_impl(
    std::span<const std::byte> bytes, Profile profile, InspectionLimits limits, PluginIndex* index) {
    if (!valid_profile(profile)) return fail(Code::unsupported_feature, 0, "profile");
    const bool tes3 = profile == Profile::morrowind;
    const std::size_t header_size = tes3 ? 16 : (profile == Profile::oblivion ? 20 : 24);
    const std::size_t subheader_size = tes3 ? 8 : 6;
    const auto root_tag = tes3 ? "TES3" : "TES4";
    PluginInfo info;
    std::size_t position = 0;
    std::size_t objects = 0;
    std::size_t depth = 0;
    std::array<std::size_t, 64> group_ends{};
    std::array<std::size_t, 64> group_offsets{};
    bool found_hedr = false;
    if (bytes.empty()) return fail(Code::truncated, 0, "plugin header");
    while (position < bytes.size()) {
        while (depth != 0 && position == group_ends[depth - 1]) --depth;
        const auto end = depth == 0 ? bytes.size() : group_ends[depth - 1];
        if (objects >= limits.max_objects) return fail(Code::resource_limit, position, "object budget");
        ++objects;
        if (header_size > end - position) return fail(Code::truncated, position, "record/group header");
        const auto header = bytes.subspan(position, header_size);
        const auto length = number<std::uint32_t>(header, 4);
        if (position == 0 && !tag(header, root_tag)) return fail(Code::invalid_format, 0, "profile requires TES3/TES4 header");
        if (!tes3 && tag(header, "GRUP")) {
            if (length < header_size) return fail(Code::invalid_format, position + 4, "group size excludes header");
            if (length > end - position) return fail(Code::truncated, position + 4, "group exceeds parent extent");
            if (depth >= group_ends.size() || depth >= limits.max_group_depth) return fail(Code::resource_limit, position, "group depth");
            group_offsets[depth] = position;
            group_ends[depth++] = position + length;
            ++info.groups;
            position += header_size;
            continue;
        }
        if (position != 0 && (tag(header, "TES3") || tag(header, "TES4"))) {
            return fail(Code::invalid_format, position, "duplicate or wrong-generation file header");
        }
        if (tes3 && tag(header, "GRUP")) return fail(Code::unsupported_feature, position, "TES3 groups");
        const auto payload_start = position + header_size;
        if (length > end - payload_start) return fail(Code::truncated, position + 4, "record exceeds parent extent");
        const auto flags = number<std::uint32_t>(header, tes3 ? 12 : 8);
        if (!tes3 && (flags & 0x00040000U) != 0) return fail(Code::unsupported_feature, position + 8, "compressed plugin record");
        if (position == 0) {
            info.flags = flags;
            if (!tes3 && number<std::uint32_t>(header, 12) != 0) return fail(Code::invalid_format, 12, "header FormID must be zero");
            if (profile == Profile::skyrim_classic && (flags & 0x200U) != 0) return fail(Code::unsupported_feature, 8, "light plugin flag outside classic profile");
        }
        // Classic Skyrim form versions above 43 identify an unsupported layout.
        if (profile == Profile::skyrim_classic && number<std::uint16_t>(header, 20) > 43) {
            return fail(Code::unsupported_version, position + 20, "classic Skyrim form version");
        }
        const auto payload_end = payload_start + length;
        RecordIndex record{};
        if (index) {
            for (std::size_t i = 0; i < 4; ++i) record.type[i] = static_cast<char>(std::to_integer<unsigned char>(header[i]));
            record.offset = position;
            record.size = header_size + length;
            record.flags = flags;
            if (!tes3) record.form_id = number<std::uint32_t>(header, 12);
            if (depth != 0) record.parent_group_offset = group_offsets[depth - 1];
        }
        for (auto sub = payload_start; sub < payload_end;) {
            if (objects >= limits.max_objects) return fail(Code::resource_limit, sub, "object budget");
            ++objects;
            if (subheader_size > payload_end - sub) return fail(Code::truncated, sub, "subrecord header");
            const auto subheader = bytes.subspan(sub, subheader_size);
            if (!tes3 && tag(subheader, "XXXX")) return fail(Code::unsupported_feature, sub, "extended subrecord size");
            const std::size_t size = tes3 ? number<std::uint32_t>(subheader, 4) : number<std::uint16_t>(subheader, 4);
            const auto data_start = sub + subheader_size;
            if (size > payload_end - data_start) return fail(Code::truncated, sub + 4, "subrecord exceeds record extent");
            if (index) {
                Signature type{};
                for (std::size_t i = 0; i < 4; ++i) type[i] = static_cast<char>(std::to_integer<unsigned char>(subheader[i]));
                record.subrecords.push_back({type, sub, data_start, size});
            }
            ++info.subrecords;
            if (position == 0 && tag(subheader, "HEDR")) {
                if (found_hedr) return fail(Code::invalid_format, sub, "duplicate HEDR");
                if (size != (tes3 ? 300U : 12U)) return fail(Code::invalid_format, sub + 4, "HEDR size");
                BinaryReader data{bytes.subspan(data_start, size)};
                info.version = *data.read_f32_le();
                const bool supported = tes3 ? (info.version == 1.2f || info.version == 1.3f)
                    : (profile == Profile::oblivion ? (info.version == 0.8f || info.version == 1.0f) : (info.version == 0.94f || info.version == 1.7f));
                if (!supported) return fail(Code::unsupported_version, data_start, "HEDR version");
                if (tes3 && number<std::uint32_t>(bytes.subspan(data_start, size), 4) > 1) {
                    return fail(Code::unsupported_feature, data_start + 4, "TES3 save or unknown file type");
                }
                info.declared_records = number<std::uint32_t>(bytes.subspan(data_start, size), tes3 ? 296 : 4);
                found_hedr = true;
            }
            sub = data_start + size;
        }
        if (position == 0 && !found_hedr) return fail(Code::invalid_format, payload_start, "missing HEDR");
        if (index) index->records.push_back(std::move(record));
        ++info.records;
        position = payload_end;
    }
    return info;
}
InspectionResult<PluginInfo> inspect_plugin(std::span<const std::byte> bytes,
    Profile profile, InspectionLimits limits) noexcept {
    return inspect_plugin_impl(bytes, profile, limits, nullptr);
}
InspectionResult<PluginIndex> index_plugin(std::span<const std::byte> bytes,
    Profile profile, InspectionLimits limits) {
    PluginIndex index;
    const auto summary = inspect_plugin_impl(bytes, profile, limits, &index);
    if (!summary) return std::unexpected(summary.error());
    index.summary = *summary;
    return index;
}
} // namespace aether::formats
