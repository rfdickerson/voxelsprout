#include "nif_fixtures.hpp"
#include <filesystem>
#include <fstream>
int main(int argc, char** argv) {
    if (argc != 2) return 2;
    std::error_code error; std::filesystem::create_directories(argv[1], error);
    if (error) return 1;
    for (int i = 0; i < 5; ++i) {
        auto fixture = nif_fixtures::mesh(i != 1, i == 2);
        if (i == 3) nif_fixtures::patch32(fixture.bytes, fixture.at["properties"], 1);
        if (i == 4) nif_fixtures::patch16(fixture.bytes, fixture.at["indices"], 99);
        std::ofstream output{std::filesystem::path{argv[1]} / (std::to_string(i) + ".nif"), std::ios::binary};
        for (auto byte : fixture.bytes) output.put(static_cast<char>(std::to_integer<unsigned char>(byte)));
        output.close(); if (!output) return 1;
    }
}
