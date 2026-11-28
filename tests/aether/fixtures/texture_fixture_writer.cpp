#include "texture_fixtures.hpp"
#include <filesystem>
#include <fstream>
int main(int argc, char** argv) {
    if (argc != 2) return 2;
    std::error_code error;
    std::filesystem::create_directories(argv[1], error);
    if (error) return 1;
    for (int kind = 0; kind < 6; ++kind) {
        auto bytes = texture_fixtures::dds(kind % 5, 4, 4, 3);
        if (kind == 5) texture_fixtures::patch32(bytes, 80, 0);
        std::ofstream output{std::filesystem::path{argv[1]} / (std::to_string(kind) + ".dds"), std::ios::binary};
        for (const auto byte : bytes) output.put(static_cast<char>(std::to_integer<unsigned char>(byte)));
        output.close(); if (!output) return 1;
    }
}
