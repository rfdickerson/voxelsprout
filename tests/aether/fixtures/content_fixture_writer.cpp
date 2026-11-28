#include "content_fixtures.hpp"
#include <filesystem>
#include <fstream>

int main(int argc, char** argv) {
    if (argc != 2) return 2;
    using namespace content_fixtures;
    const std::filesystem::path root{argv[1]};
    for (int game = 0; game < 3; ++game) {
        const auto directory = root / std::to_string(game);
        std::error_code error;
        std::filesystem::create_directories(directory, error);
        if (error) return 1;
        const auto write = [&directory](const char* name, const Bytes& bytes) {
            std::ofstream stream{directory / name, std::ios::binary};
            for (auto byte : bytes) stream.put(static_cast<char>(std::to_integer<unsigned char>(byte)));
            stream.close(); return !stream.fail();
        };
        if (game == 0) {
            auto bodies = plugin_header(0);
            auto racial_body = named_record("BODY", "head"); add_named_field(racial_body, "FNAM", zstring("race"));
            append(bodies, racial_body); append(bodies, named_record("RACE", "race"));
            auto race_deleted = plugin_header(0, {"Bodies.esm"}); append(race_deleted, named_record("RACE", "race", true));
            auto race_missing = plugin_header(0); append(race_missing, racial_body);
            if (!write("Bodies.esm", bodies) || !write("RaceDelete.esp", race_deleted) || !write("MissingRace.esp", race_missing)) return 1;
            auto relations = plugin_header(0);
            auto faction = named_record("FACT", "owner"); add_reaction(faction, "target", -25);
            append(relations, faction); append(relations, named_record("FACT", "target"));
            auto appearance = named_record("NPC_", "actor");
            add_named_field(appearance, "BNAM", zstring("head")); add_named_field(appearance, "KNAM", zstring("hair"));
            append(relations, appearance); append(relations, named_record("BODY", "head")); append(relations, named_record("BODY", "hair"));
            auto removed = plugin_header(0, {"Relations.esm"});
            append(removed, named_record("FACT", "target", true)); append(removed, named_record("BODY", "head", true));
            auto missing = plugin_header(0); append(missing, faction); append(missing, appearance);
            auto bad_pair = plugin_header(0); auto bad_faction = named_record("FACT", "owner");
            add_named_field(bad_faction, "ANAM", zstring("target")); append(bad_pair, bad_faction);
            if (!write("Relations.esm", relations) || !write("RelationsDelete.esp", removed)
                || !write("MissingRelations.esp", missing) || !write("BadReaction.esp", bad_pair)) return 1;
            auto linked = plugin_header(0);
            auto npc = named_record("NPC_", "actor");
            add_named_field(npc, "RNAM", zstring("race"));
            add_named_field(npc, "CNAM", zstring("class"));
            add_named_field(npc, "ANAM", zstring("faction"));
            append(linked, npc);
            append(linked, named_record("RACE", "race", false, {"power"}));
            append(linked, named_record("CLAS", "class"));
            append(linked, named_record("FACT", "faction"));
            append(linked, named_record("SPEL", "power"));
            auto deleted_class = plugin_header(0, {"NpcLinks.esm"});
            append(deleted_class, named_record("CLAS", "class", true));
            auto missing_links = plugin_header(0); append(missing_links, npc);
            if (!write("NpcLinks.esm", linked) || !write("ClassDelete.esp", deleted_class)
                || !write("MissingLinks.esp", missing_links)) return 1;
            auto scripts = plugin_header(0);
            append(scripts, scripted_npc("actor", zstring("TestScript")));
            append(scripts, script_record("TestScript"));
            auto removed_script = plugin_header(0, {"Scripts.esm"});
            append(removed_script, script_record("testscript", true));
            auto missing_script = plugin_header(0);
            append(missing_script, scripted_npc("actor", zstring("Absent")));
            if (!write("Scripts.esm", scripts) || !write("ScriptDelete.esp", removed_script)
                || !write("MissingScript.esp", missing_script)) return 1;
        }
        auto base = plugin_header(game); append(base, target_record(game, "Spell", 0x800));
        auto patch = plugin_header(game, {"Base.esm"}); append(patch, referencing_record(game, "actor", 0x01000801, "Spell", 0x800));
        auto removed = plugin_header(game, {"Base.esm"}); append(removed, target_record(game, "Spell", 0x800, true));
        auto missing = plugin_header(game); append(missing, referencing_record(game, "actor", 0x801, "absent", 0x999));
        auto cycle_a = plugin_header(game, {"CycleB.esm"}); auto cycle_b = plugin_header(game, {"CycleA.esm"});
        if (!write("Base.esm", base) || !write("Good Patch.esp", patch) || !write("Delete.esp", removed)
            || !write("Missing.esp", missing) || !write("CycleA.esm", cycle_a) || !write("CycleB.esm", cycle_b)) return 1;
    }
    return 0;
}
