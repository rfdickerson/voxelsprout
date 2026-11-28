#include "import/bethesda/asset_source.h"
#include "aether/app/spt_report.hpp"
#include <nlohmann/json.hpp>
#include <algorithm>
#include <chrono>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>

int main(int argc, char** argv) {
    using namespace odai::importer::bethesda;
    using namespace aether::formats;
    if (argc != 3) { std::cerr << "Usage: odai_spt_inspector <Oblivion profile.json> <report.json>\n"; return 2; }
    try {
        const auto start = std::chrono::steady_clock::now();
        ResolvedContentProfile profile;
        std::string error;
        if (!resolveContentProfile(argv[1], {}, profile, error) || profile.hasErrors() || profile.game != BethesdaGame::Oblivion) {
            std::cerr << "Expected valid Oblivion profile: " << error << '\n'; return 3;
        }
        for (const auto& archive : profile.archives)
            if (archive.required && !std::filesystem::is_regular_file(archive.path)) {
                std::cerr << "Required archive missing: " << archive.path << '\n'; return 3;
            }
        FalloutAssetSource assets;
        if (!assets.open(profile, 0xffffffffu)) { std::cerr << "Cannot open profile assets\n"; return 3; }
        auto paths = assets.virtualPaths();
        std::erase_if(paths, [](const auto& p) { return !p.ends_with(".spt"); });
        std::sort(paths.begin(), paths.end());
        if (paths.size() > 10000) { std::cerr << "SPT corpus exceeds 10000 assets\n"; return 4; }
        nlohmann::json report{{"schema",1},{"profile_fingerprint",profile.fingerprint},
            {"generation_supported",false},{"warnings",assets.warnings()},{"assets",nlohmann::json::array()}};
        std::size_t bytes = 0, unsupported = 0, errors = 0;
        nlohmann::json histogram = nlohmann::json::object();
        for (const auto& path : paths) {
            FalloutAssetSource::ResolvedAsset asset;
            nlohmann::json row{{"path",path}};
            if (!assets.resolveAssetWithProvider(path, asset, error)) {
                row["io_error"] = error; ++errors;
            } else {
                // The existing VFS owns extraction limits; this aggregate budget
                // bounds inspection, not allocation inside archive extraction.
                if (asset.bytes.size() > 256U*1024U*1024U - bytes) {
                    std::cerr << "SPT corpus exceeds 256 MiB\n"; return 4;
                }
                bytes += asset.bytes.size();
                const auto result = inspect_spt(std::as_bytes(std::span{asset.bytes}), Profile::oblivion);
                std::ostringstream json;
                json << std::setprecision(std::numeric_limits<float>::max_digits10);
                aether::app::spt_json(json, result);
                row["inspection"] = nlohmann::json::parse(json.str());
                row["bytes"] = asset.bytes.size();
                row["provider"] = {{"id",asset.providerId},{"priority",asset.layerPriority},
                    {"archive",asset.archiveName},{"physical_path",asset.physicalPath.string()},
                    {"fingerprint",asset.contentFingerprint}};
                if (!result) ++errors;
                else if (result->unsupported) {
                    ++unsupported;
                    auto key = std::to_string(result->unsupported->tag);
                    histogram[key] = histogram.value(key, std::size_t{0}) + 1;
                }
            }
            report["assets"].push_back(std::move(row));
        }
        report["summary"] = {{"assets",paths.size()},{"bytes",bytes},{"errors",errors},
            {"unsupported_tails",unsupported},{"first_unsupported_tags",histogram},
            {"elapsed_ms",std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count()}};
        std::ofstream out(argv[2]);
        out << report.dump(2) << '\n';
        out.close();
        if (!out) { std::cerr << "Cannot write report\n"; return 3; }
        std::cout << report["summary"].dump() << '\n';
        return errors || unsupported || !assets.warnings().empty() ? 4 : 0;
    } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 3; }
}
