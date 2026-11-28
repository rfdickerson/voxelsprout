#include <aether/content/resolution.hpp>
#include <aether/assets/texture.hpp>
#include <aether/assets/mesh.hpp>

#include "spt_report.hpp"
#include <limits>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <new>
#include <span>
#include <string_view>
#include <vector>

namespace {
std::expected<std::vector<char>, int> read_file(const char* filename, std::size_t max_bytes) {
    std::error_code error;
    if (!std::filesystem::is_regular_file(filename, error) || error) {
        std::cerr << "io-error: expected a readable regular file: " << std::quoted(filename) << '\n';
        return std::unexpected(3);
    }
    std::ifstream stream{filename, std::ios::binary | std::ios::ate};
    if (!stream) {
        std::cerr << "io-error: cannot open " << std::quoted(filename) << '\n';
        return std::unexpected(3);
    }
    const auto end = stream.tellg();
    if (end < 0) {
        std::cerr << "io-error: cannot determine file size\n";
        return std::unexpected(3);
    }
    if (end > static_cast<std::streamoff>(max_bytes)) {
        std::cerr << "resource-limit: input exceeds remaining byte budget\n";
        return std::unexpected(4);
    }
    const auto size = static_cast<std::size_t>(end);
    std::vector<char> storage(size);
    stream.seekg(0);
    if (size != 0) stream.read(storage.data(), static_cast<std::streamsize>(size));
    if (!stream || stream.peek() != std::char_traits<char>::eof() || stream.bad()) {
        std::cerr << "io-error: short read or file changed during inspection\n";
        return std::unexpected(3);
    }
    return storage;
}
int convert_mesh(aether::formats::Profile profile, const char* path) {
    auto bytes = read_file(path, 64U * 1024U * 1024U);
    if (!bytes) return bytes.error();
    const auto result = aether::assets::convert_nif(std::as_bytes(std::span{*bytes}), profile, path);
    if (!result) {
        std::cerr << std::quoted(path) << ": " << aether::formats::error_name(result.error().code)
                  << " byte=" << result.error().offset << " context=" << result.error().context << '\n';
        return 4;
    }
    const auto& p = result->provenance;
    std::cout << "scope=mesh-conversion profile=" << aether::formats::profile_name(profile)
              << " vertices=" << result->mesh.positions.size() << " triangles=" << result->mesh.indices.size() / 3
              << " normals=" << result->mesh.normals.size() << " uv=" << result->mesh.uv.size()
              << " provenance=" << std::quoted(p.source) << " name=" << std::quoted(p.name)
              << " shape_block=" << p.shape_block << " shape_offset=" << p.shape_range.offset
              << " data_block=" << p.data_block << " data_offset=" << p.data_range.offset << '\n';
    std::cout << "Geometry converted in memory; source coordinates retained. No materials, GPU upload or scene assembly.\n";
    return 0;
}
int convert_texture(aether::formats::Profile profile, aether::scene::ColorSpace color_space, const char* path) {
    const auto bytes = read_file(path, 256U * 1024U * 1024U);
    if (!bytes) return bytes.error();
    const auto result = aether::assets::convert_dds(std::as_bytes(std::span{*bytes}), profile, path, color_space);
    if (!result) {
        std::cerr << std::quoted(path) << ": " << aether::formats::error_name(result.error().code)
                  << " byte=" << result.error().offset << " context=" << result.error().context << '\n';
        return 4;
    }
    std::string_view encoding;
    switch (result->image.encoding) {
    case aether::scene::ImageEncoding::rgba8: encoding = "rgba8"; break;
    case aether::scene::ImageEncoding::bc1: encoding = "bc1"; break;
    case aether::scene::ImageEncoding::bc2: encoding = "bc2"; break;
    case aether::scene::ImageEncoding::bc3: encoding = "bc3"; break;
    }
    std::cout << "profile=" << aether::formats::profile_name(profile) << " scope=texture-conversion encoding=" << encoding
              << " color_space=" << (color_space == aether::scene::ColorSpace::srgb ? "srgb" : "linear")
              << " mips=" << result->image.mips.size() << " bytes=" << result->image.bytes.size()
              << " provenance=" << std::quoted(result->provenance.source) << '\n';
    for (std::size_t i = 0; i < result->image.mips.size(); ++i) {
        const auto& mip = result->image.mips[i];
        std::cout << "mip=" << i << " width=" << mip.width << " height=" << mip.height
                  << " source_offset=" << result->provenance.source_mips[i].offset << " offset=" << mip.offset
                  << " size=" << mip.size << " row_pitch=" << mip.row_pitch << '\n';
    }
    std::cout << "Converted in memory only; BC blocks remain encoded. No material inference, NIF conversion or GPU upload.\n";
    return 0;
}
int inspect_file(std::string_view kind, aether::formats::Profile profile, const char* filename) {
    using namespace aether::formats;
    auto storage = read_file(filename, (kind == "spt" ? SptLimits{}.max_bytes : 256U * 1024U * 1024U));
    if (!storage) return storage.error();
    const auto bytes = std::as_bytes(std::span{*storage});
    const auto report_error = [filename](const InspectionError& failure) {
        std::cerr << std::quoted(filename) << ": " << error_name(failure.code)
                  << " at byte " << failure.offset << ": " << failure.context << '\n';
        return 4;
    };
    if (kind == "spt") {
        const auto result = inspect_spt(bytes, profile);
        std::cout << std::setprecision(std::numeric_limits<float>::max_digits10);
        aether::app::spt_json(std::cout, result);
        std::cout << '\n';
        return !result || result->unsupported ? 4 : 0;
    }
    if (kind == "archive") {
        const auto result = inspect_archive(bytes, profile);
        if (!result) return report_error(result.error());
        std::cout << "profile=" << profile_name(profile) << " kind=archive scope=header-index-extents"
                  << " version=" << result->version << " files=" << result->files
                  << " folders=" << result->folders << " flags=" << result->flags
                  << " index_offset=" << result->index_offset << " minimum_index_end=" << result->minimum_index_end << '\n'
                  << "File entries, names, hashes and payloads are NOT validated; extraction is unsupported.\n";
    } else {
        const auto result = inspect_plugin(bytes, profile);
        if (!result) return report_error(result.error());
        std::cout << "profile=" << profile_name(profile) << " kind=plugin scope=uncompressed-framing"
                  << " version=" << result->version << " flags=" << result->flags
                  << " declared_records=" << result->declared_records << " records=" << result->records
                  << " groups=" << result->groups << " subrecords=" << result->subrecords << '\n'
                  << "Subrecord contents other than HEDR are opaque; game semantics are unsupported.\n";
    }
    return 0;
}
int resolve_files(aether::formats::Profile profile, std::span<char*> paths) {
    using namespace aether::content;
    if (paths.size() > 255) { std::cerr << "resource-limit: at most 255 sources\n"; return 4; }
    std::size_t remaining = 256U * 1024U * 1024U;
    std::vector<std::vector<char>> storage;
    std::vector<SourceInput> inputs;
    for (const auto path : paths) {
        auto data = read_file(path, remaining);
        if (!data) return data.error();
        remaining -= data->size();
        storage.push_back(std::move(*data));
        inputs.push_back({std::filesystem::path{path}.filename().string(), path, std::as_bytes(std::span{storage.back()})});
    }
    const auto result = resolve(profile, inputs);
    if (!result) {
        const auto& error = result.error();
        std::cerr << error_name(error.code) << " source=" << error.source.value << " byte=" << error.offset
                  << " context=" << std::quoted(error.context);
        if (error.source.value < inputs.size()) std::cerr << " file=" << std::quoted(inputs[error.source.value].provenance);
        std::cerr << '\n';
        return 4;
    }
    std::size_t unresolved = 0;
    for (const auto& reference : result->references) if (reference.status != ReferenceStatus::resolved) ++unresolved;
    std::cout << "profile=" << aether::formats::profile_name(profile) << " scope=content-resolution"
              << " sources=" << result->sources.size() << " records=" << result->records.size()
              << " references=" << result->references.size() << " unresolved=" << unresolved << '\n';
    for (std::size_t i = 0; i < result->sources.size(); ++i) {
        const auto& source = result->sources[i];
        std::cout << "source=" << i << " name=" << std::quoted(source.name)
                  << " provenance=" << std::quoted(source.provenance) << " masters=" << source.masters.size() << '\n';
    }
    for (const auto& [key, record] : result->records) {
        if (const auto* named = std::get_if<NamedIdentity>(&key)) {
            std::cout << "identity=TES3:" << std::string{named->type.begin(), named->type.end()} << ':' << std::quoted(named->name);
        } else {
            const auto& form = std::get<FormIdentity>(key);
            std::cout << "identity=Form:" << std::quoted(form.origin) << ':' << form.object;
        }
        std::cout << " revisions=" << record.history.size() << " deleted=" << record.history.back().deleted << '\n';
        for (const auto& revision : record.history) {
            const auto& source = result->sources[revision.source.value];
            const auto& raw = source.metadata.index.records[source.metadata.records[revision.record].record_index];
            std::cout << "  source=" << revision.source.value << " offset=" << raw.offset << " size=" << raw.size
                      << " flags=" << raw.flags << " deleted=" << revision.deleted;
            if (raw.form_id) std::cout << " raw_form_id=" << *raw.form_id;
            std::cout << '\n';
            const auto& metadata = source.metadata.records[revision.record];
            for (const auto& reaction : metadata.reactions) {
                const auto& field = metadata.references[reaction.reference];
                std::cout << "    reaction_target=" << std::quoted(std::get<aether::formats::NamedReference>(field.value).name)
                          << " value=" << reaction.value << " name_offset=" << field.offset
                          << " value_offset=" << reaction.offset << '\n';
            }
        }
    }
    for (const auto& reference : result->references) {
        if (reference.status == ReferenceStatus::resolved) continue;
        const auto status = reference.status == ReferenceStatus::missing ? "missing" :
            (reference.status == ReferenceStatus::deleted ? "deleted" : "null");
        std::cout << "unresolved-reference source=" << reference.source.value << " byte=" << reference.offset << " reason=" << status << '\n';
    }
    std::cout << "Reference audit covers TES3 NPC_/RACE NPCS, NPC_ SCRI/RNAM/CNAM/ANAM/BNAM/KNAM, FACT ANAM, BODY FNAM and TES4/TES5 REFR.NAME only; other fields remain opaque.\n"
                 "TES3 identity support is STAT/SPEL/NPC_/SCPT/RACE/CLAS/FACT/BODY; no gameplay or asset resolution is implied.\n";
    return unresolved == 0 ? 0 : 4;
}

}

int main(int argc, char** argv) {
    if (argc == 1 || (argc == 2 && std::string_view{argv[1]} == "--help")) {
        std::cout << "Usage: aether [--help | --version]\n"
                     "       aether inspect <archive|plugin|spt> --profile <morrowind|oblivion|skyrim-classic> <file>\n"
                     "       aether resolve --profile <morrowind|oblivion|skyrim-classic> <files in load order...>\n"
                     "       aether convert texture --profile <morrowind|oblivion|skyrim-classic> --color-space <linear|srgb> <file>\n"
                     "       aether convert mesh --profile <morrowind|oblivion|skyrim-classic> <file>\n"
                     "Bounded headless tools (256 MiB input budget).\n"
                     "Game execution, extraction and rendering are not implemented.\n";
        return 0;
    }
    if (argc == 2 && std::string_view{argv[1]} == "--version") {
        std::cout << "Aether 0.1.0\n";
        return 0;
    }
    if (argc == 6 && std::string_view{argv[1]} == "convert" && std::string_view{argv[2]} == "mesh"
        && std::string_view{argv[3]} == "--profile") {
        const auto profile = aether::formats::parse_profile(argv[4]);
        if (profile) {
            try { return convert_mesh(*profile, argv[5]); }
            catch (const std::bad_alloc&) { std::cerr << "resource-limit: insufficient memory\n"; return 4; }
        }
    }
    if (argc == 8 && std::string_view{argv[1]} == "convert" && std::string_view{argv[2]} == "texture"
        && std::string_view{argv[3]} == "--profile" && std::string_view{argv[5]} == "--color-space") {
        const auto profile = aether::formats::parse_profile(argv[4]);
        const std::string_view color{argv[6]};
        if (profile && (color == "linear" || color == "srgb")) {
            try { return convert_texture(*profile, color == "srgb" ? aether::scene::ColorSpace::srgb : aether::scene::ColorSpace::linear, argv[7]); }
            catch (const std::bad_alloc&) { std::cerr << "resource-limit: insufficient memory\n"; return 4; }
        }
    }
    if (argc == 6 && std::string_view{argv[1]} == "inspect" && std::string_view{argv[3]} == "--profile") {
        const std::string_view kind{argv[2]};
        const auto profile = aether::formats::parse_profile(argv[4]);
        if ((kind == "archive" || kind == "plugin" || kind == "spt") && profile) {
            try {
                return inspect_file(kind, *profile, argv[5]);
            } catch (const std::bad_alloc&) {
                std::cerr << "resource-limit: insufficient memory for input\n";
                return 4;
            }
        }
    }
    if (argc >= 5 && std::string_view{argv[1]} == "resolve" && std::string_view{argv[2]} == "--profile") {
        const auto profile = aether::formats::parse_profile(argv[3]);
        if (profile) {
            try { return resolve_files(*profile, {argv + 4, static_cast<std::size_t>(argc - 4)}); }
            catch (const std::bad_alloc&) { std::cerr << "resource-limit: insufficient memory\n"; return 4; }
        }
    }
    std::cerr << "Unsupported arguments. Use aether --help.\n";
    return 2;
}
