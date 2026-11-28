#pragma once
#include <aether/formats/plugin_metadata.hpp>
#include <compare>
#include <map>
#include <string>
#include <variant>

namespace aether::content {
using formats::Profile;
using formats::Signature;
struct SourceId {
    std::size_t value;
    auto operator<=>(const SourceId&) const = default;
};
struct SourceInput {
    std::string name; // Plugin basename, distinct from source path/label.
    std::string provenance; // Caller-supplied path or source label, preserved verbatim.
    std::span<const std::byte> bytes; // Borrowed only for resolve().
};
struct Master {
    std::string declared_name;
    std::string canonical_name;
    std::size_t offset;
    std::uint64_t declared_size; // Metadata only; not an integrity check.
    SourceId source;
};
struct SourceFile {
    std::string name;
    std::string canonical_name;
    std::string provenance;
    std::vector<std::byte> bytes; // Owned immutable-by-convention snapshot.
    formats::PluginMetadata metadata;
    std::vector<Master> masters; // Declaration order, NOT global load order.
};
struct NamedIdentity {
    Signature type;
    std::string name; // ASCII case-folded; original remains in source bytes.
    auto operator<=>(const NamedIdentity&) const = default;
};
struct FormIdentity {
    std::string origin; // Canonical defining plugin name, not current load index.
    std::uint32_t object; // Low 24 bits of a full-plugin FormID.
    auto operator<=>(const FormIdentity&) const = default;
};
using Identity = std::variant<NamedIdentity, FormIdentity>;
struct Revision {
    SourceId source;
    std::size_t record; // Index into SourceFile::metadata.records; raw bytes retained.
    bool deleted;
};
struct ResolvedRecord {
    Signature type;
    std::vector<Revision> history; // Last revision wins, including tombstones.
};
enum class ReferenceStatus { resolved, missing, deleted, null_reference };
struct Reference {
    Identity owner;
    std::optional<Identity> target;
    SourceId source;
    std::size_t offset;
    ReferenceStatus status;
};
enum class ResolutionErrorCode {
    invalid_input, format_error, unsupported, duplicate_source, duplicate_master,
    missing_master, dependency_cycle, invalid_load_order, invalid_identity,
    duplicate_record, missing_origin, type_conflict, resource_limit
};
struct ResolutionError {
    ResolutionErrorCode code;
    SourceId source;
    std::size_t offset;
    std::string context;
};
template <typename T> using Result = std::expected<T, ResolutionError>;
struct ResolutionLimits {
    std::size_t max_sources = 255;
    std::size_t max_bytes = 256U * 1024U * 1024U;
    std::size_t max_objects = 1'000'000; // Aggregate record/group/subrecord budget.
};
struct Resolution {
    Profile profile;
    std::vector<SourceFile> sources; // Caller load order, never silently sorted.
    std::map<Identity, ResolvedRecord> records; // Stable deterministic key order.
    std::vector<Reference> references; // Selected fields of active winners only.
    // Reference audit is deliberately limited; never represents full loadability.
};
[[nodiscard]] Result<Resolution> resolve(Profile profile, std::span<const SourceInput> sources,
    ResolutionLimits limits = {});
// Converts a raw FormID in a particular source's master namespace to a stable key.
// Zero is returned as nullopt. Does not require that the target record exists.
[[nodiscard]] Result<std::optional<FormIdentity>> map_form_id(const Resolution& resolution,
    SourceId source, std::uint32_t raw, std::size_t offset = 0);
[[nodiscard]] std::string_view error_name(ResolutionErrorCode code) noexcept;
}
