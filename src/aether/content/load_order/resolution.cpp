#include <aether/content/resolution.hpp>
#include <algorithm>
#include <new>
#include <set>

namespace aether::content {
namespace {
using Code = ResolutionErrorCode;
auto fail(Code code, SourceId source, std::size_t offset, std::string context) {
    return std::unexpected(ResolutionError{code, source, offset, std::move(context)});
}
std::string fold(std::string_view text) {
    std::string result{text};
    for (char& c : result) if (c >= 'A' && c <= 'Z') c = static_cast<char>(c + ('a' - 'A'));
    return result;
}
bool valid_filename(std::string_view name) {
    if (name.empty() || name.size() > 255 || name == "." || name == "..") return false;
    return std::all_of(name.begin(), name.end(), [](char c) { return c >= 32 && c <= 126 && c != '/' && c != '\\' && c != ':'; });
}

}
std::string_view error_name(Code code) noexcept {
    switch (code) {
    case Code::invalid_input: return "invalid-input";
    case Code::format_error: return "format-error";
    case Code::unsupported: return "unsupported";
    case Code::duplicate_source: return "duplicate-source";
    case Code::duplicate_master: return "duplicate-master";
    case Code::missing_master: return "missing-master";
    case Code::dependency_cycle: return "dependency-cycle";
    case Code::invalid_load_order: return "invalid-load-order";
    case Code::invalid_identity: return "invalid-identity";
    case Code::duplicate_record: return "duplicate-record";
    case Code::missing_origin: return "missing-origin";
    case Code::type_conflict: return "type-conflict";
    case Code::resource_limit: return "resource-limit";
    }
    return "unknown-error";
}
Result<std::optional<FormIdentity>> map_form_id(const Resolution& result, SourceId id, std::uint32_t raw, std::size_t offset) {
    if (result.profile == Profile::morrowind) return fail(Code::unsupported, id, offset, "TES3 does not use full-plugin FormIDs");
    if (id.value >= result.sources.size()) return fail(Code::invalid_input, id, offset, "source index");
    if (raw == 0) return std::nullopt;
    const auto& source = result.sources[id.value];
    const auto local = raw >> 24;
    if (local == 255 || local > source.masters.size()) return fail(Code::invalid_identity, id, offset, "FormID master index out of range");
    const auto object = raw & 0x00ffffffU;
    if (object == 0) return fail(Code::invalid_identity, id, offset, "zero object identity");
    const auto& origin = local == source.masters.size() ? source.canonical_name : source.masters[local].canonical_name;
    return FormIdentity{origin, object};
}

static Result<Resolution> resolve_impl(Profile profile, std::span<const SourceInput> inputs, ResolutionLimits limits) {
    if (inputs.empty()) return fail(Code::invalid_input, {0}, 0, "load order is empty");
    if (inputs.size() > limits.max_sources || inputs.size() > 255) return fail(Code::resource_limit, {0}, 0, "source count exceeds full-plugin limit");
    Resolution result{profile, {}, {}, {}};
    std::map<std::string, SourceId> by_name;
    std::size_t bytes_left = limits.max_bytes;
    std::size_t objects_left = limits.max_objects;
    for (std::size_t i = 0; i < inputs.size(); ++i) {
        const SourceId id{i};
        const auto& input = inputs[i];
        if (!valid_filename(input.name)) return fail(Code::invalid_input, id, 0, "source name must be an ASCII basename");
        if (input.provenance.size() > 4096) return fail(Code::resource_limit, id, 0, "provenance label too long");
        auto canonical = fold(input.name);
        if (!by_name.emplace(canonical, id).second) return fail(Code::duplicate_source, id, 0, "duplicate case-insensitive source name");
        if (input.bytes.size() > bytes_left) return fail(Code::resource_limit, id, 0, "aggregate input byte limit");
        bytes_left -= input.bytes.size();
        auto metadata = formats::read_plugin_metadata(input.bytes, profile, {objects_left, 64});
        if (!metadata) {
            const auto& e = metadata.error();
            const auto code = e.code == formats::InspectionErrorCode::unsupported_feature || e.code == formats::InspectionErrorCode::unsupported_version
                ? Code::unsupported : (e.code == formats::InspectionErrorCode::resource_limit ? Code::resource_limit : Code::format_error);
            return fail(code, id, e.offset, std::string{e.context});
        }
        const auto& summary = metadata->index.summary;
        objects_left -= summary.records + summary.groups + summary.subrecords; // Bounded by indexer's shared budget.
        SourceFile file{input.name, std::move(canonical), input.provenance,
            std::vector<std::byte>{input.bytes.begin(), input.bytes.end()}, std::move(*metadata), {}};
        std::set<std::string> declared;
        if (profile != Profile::morrowind && file.metadata.masters.size() > 254) return fail(Code::unsupported, id, 0, "more than 254 full-plugin masters");
        for (const auto& master : file.metadata.masters) {
            if (!valid_filename(master.name)) return fail(Code::invalid_input, id, master.offset, "master name must be an ASCII basename");
            auto name = fold(master.name);
            if (!declared.insert(name).second) return fail(Code::duplicate_master, id, master.offset, "duplicate master declaration");
            file.masters.push_back({master.name, std::move(name), master.offset, master.declared_size, {0}});
        }
        result.sources.push_back(std::move(file));
    }
    // Validate the entire dependency graph before testing the caller's ordering,
    // so cycles cannot be misreported merely as a misplaced master.
    std::vector<std::vector<std::size_t>> dependents(inputs.size());
    std::vector<std::size_t> indegree(inputs.size());
    std::set<std::size_t> ready;
    for (std::size_t i = 0; i < result.sources.size(); ++i) {
        auto& source = result.sources[i];
        for (auto& master : source.masters) {
            const auto found = by_name.find(master.canonical_name);
            if (found == by_name.end()) return fail(Code::missing_master, {i}, master.offset, master.declared_name);
            master.source = found->second;
            dependents[master.source.value].push_back(i);
        }
        indegree[i] = source.masters.size();
        if (indegree[i] == 0) ready.insert(i);
    }
    std::size_t visited = 0;
    while (!ready.empty()) {
        const auto i = *ready.begin(); ready.erase(ready.begin()); ++visited;
        for (const auto dependent : dependents[i]) if (--indegree[dependent] == 0) ready.insert(dependent);
    }
    if (visited != inputs.size()) {
        const auto blocked = std::find_if(indegree.begin(), indegree.end(), [](auto count) { return count != 0; });
        return fail(Code::dependency_cycle, {static_cast<std::size_t>(blocked - indegree.begin())}, 0, "cyclic master dependency");
    }
    for (std::size_t i = 0; i < result.sources.size(); ++i) {
        for (const auto& master : result.sources[i].masters) {
            if (master.source.value >= i) return fail(Code::invalid_load_order, {i}, master.offset, "master must precede dependent: " + master.declared_name);
        }
    }
    for (std::size_t i = 0; i < result.sources.size(); ++i) {
        const auto& source = result.sources[i];
        std::set<Identity> local;
        for (std::size_t j = 0; j < source.metadata.records.size(); ++j) {
            const auto& metadata = source.metadata.records[j];
            const auto& raw = source.metadata.index.records[metadata.record_index];
            if ((raw.flags & 0x1000U) != 0) return fail(Code::unsupported, {i}, raw.offset, "ignored record policy is not implemented");
            if (profile == Profile::skyrim_classic && (raw.flags & 0x4000U) != 0 &&
                (raw.type == formats::signature("CELL") || raw.type == formats::signature("DIAL") || raw.type == formats::signature("WRLD"))) {
                return fail(Code::unsupported, {i}, raw.offset, "Skyrim partial-form merging is not implemented");
            }
            Identity key;
            if (profile == Profile::morrowind) key = NamedIdentity{raw.type, fold(*metadata.name)};
            else {
                const auto mapped = map_form_id(result, {i}, *raw.form_id, raw.offset + 12);
                if (!mapped) return std::unexpected(mapped.error());
                if (!*mapped) return fail(Code::invalid_identity, {i}, raw.offset + 12, "record FormID cannot be null");
                key = **mapped;
                if (std::get<FormIdentity>(key).origin != source.canonical_name && !result.records.contains(key)) {
                    return fail(Code::missing_origin, {i}, raw.offset + 12, "override has no originating record; injected records unsupported");
                }
            }
            if (!local.insert(key).second) return fail(Code::duplicate_record, {i}, raw.offset, "duplicate identity within one source");
            auto [entry, inserted] = result.records.try_emplace(key, ResolvedRecord{raw.type, {}});
            if (!inserted && entry->second.type != raw.type) return fail(Code::type_conflict, {i}, raw.offset, "override changes record signature");
            entry->second.history.push_back({{i}, j, metadata.deleted});
        }
    }
    // Resolve references after every winner is known: forward references work,
    // and stale references in overridden/deleted revisions do not poison winners.
    for (const auto& [key, record] : result.records) {
        const auto& winner = record.history.back();
        if (winner.deleted) continue;
        const auto& metadata = result.sources[winner.source.value].metadata.records[winner.record];
        for (const auto& field : metadata.references) {
            std::optional<Identity> target;
            if (const auto* name = std::get_if<formats::NamedReference>(&field.value)) target = NamedIdentity{name->type, fold(name->name)};
            else {
                const auto mapped = map_form_id(result, winner.source, std::get<std::uint32_t>(field.value), field.offset);
                if (!mapped) return std::unexpected(mapped.error());
                if (*mapped) target = **mapped;
            }
            auto status = ReferenceStatus::null_reference;
            if (target) {
                const auto found = result.records.find(*target);
                status = found == result.records.end() ? ReferenceStatus::missing
                    : (found->second.history.back().deleted ? ReferenceStatus::deleted : ReferenceStatus::resolved);
            }
            result.references.push_back({key, std::move(target), winner.source, field.offset, status});
        }
    }
    return result;
}
Result<Resolution> resolve(Profile profile, std::span<const SourceInput> sources, ResolutionLimits limits) {
    try { return resolve_impl(profile, sources, limits); }
    catch (const std::bad_alloc&) { return std::unexpected(ResolutionError{Code::resource_limit, {0}, 0, {}}); }
}
}
