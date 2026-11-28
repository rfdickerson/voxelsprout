#include "inspection_fixtures.hpp"
#include <filesystem>
#include <fstream>

int main(int argc, char** argv) {
    if (argc != 2) return 2;
    std::error_code error;
    const std::filesystem::path directory{argv[1]};
    std::filesystem::create_directories(directory, error);
    if (error) return 1;
    const auto write = [&directory](const std::string& name, const fixtures::Bytes& bytes) {
        std::ofstream stream{directory / name, std::ios::binary};
        for (const auto byte : bytes) stream.put(static_cast<char>(std::to_integer<unsigned char>(byte)));
        stream.close();
        return !stream.fail();
    };
    for (int game = 0; game < 3; ++game) {
        const auto prefix = std::to_string(game);
        if (!write(prefix + " archive.bin", fixtures::archive(game)) || !write(prefix + " plugin.bin", fixtures::plugin(game))) return 1;
        auto invalid = fixtures::plugin(game);
        fixtures::patch32(invalid, 4, 0xffffffffU);
        if (!write(prefix + " corrupt.bin", invalid)) return 1;
        invalid = fixtures::archive(game);
        fixtures::patch32(invalid, game == 0 ? 0 : 4, 999);
        if (!write(prefix + " unsupported.bin", invalid)) return 1;
    }
    return write("empty.bin", {}) ? 0 : 1;
}
