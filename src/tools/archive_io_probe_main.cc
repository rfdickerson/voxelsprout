#include "import/bethesda/bsa_archive.h"

#include <atomic>
#include <chrono>
#include <cstdlib>
#include <iostream>
#include <thread>

// Fixed warm-cache archive workload. Full payload hashing is a separate
// verification run, excluded from timing controls. No retail bytes are emitted.
int main(int argc, char** argv) {
    using namespace odai::importer::bethesda;
    const bool fullHash = std::getenv("ODAI_BSA_VERIFY_BYTES") != nullptr;
    BsaArchive archive;
    if (argc != 2 || !archive.open(argv[1])) {
        std::cerr << "usage: odai_archive_io_probe ARCHIVE.bsa\n" << archive.lastError() << '\n';
        return 1;
    }
    std::vector<const BsaFileEntry*> entries;
    for (const auto& entry : archive.files()) {
        if (entry.sizeOnDisk && entry.sizeOnDisk < 8 * 1024 * 1024 &&
            (entry.virtualPath.ends_with(".nif") || entry.virtualPath.ends_with(".dds"))) {
            entries.push_back(&entry);
        }
    }
    if (entries.empty()) return 2;
    bool failed = false;
    for (unsigned workers : {1u, 4u}) {
        for (unsigned run = 0; run < 4; ++run) {
            std::atomic<unsigned> next{0};
            std::atomic<std::uint64_t> bytes{0}, sum{0}, failures{0};
            const auto start = std::chrono::steady_clock::now();
            std::vector<std::thread> threads;
            for (unsigned worker = 0; worker < workers; ++worker) {
                threads.emplace_back([&] {
                    std::vector<std::uint8_t> data;
                    std::string error;
                    for (;;) {
                        const auto index = next++;
                        if (index >= 2000) break;
                        const auto* entry = entries[(index * 7919ull) % entries.size()];
                        if (!archive.extract(*entry, data, error)) {
                            ++failures;
                            continue;
                        }
                        bytes += data.size();
                        if (fullHash) {
                            std::uint64_t hash = 1469598103934665603ull;
                            for (auto byte : data) hash = (hash ^ byte) * 1099511628211ull;
                            sum += hash;
                        } else if (!data.empty()) {
                            sum += data.front() + data.back();
                        }
                    }
                });
            }
            for (auto& thread : threads) thread.join();
            const auto ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - start).count();
            std::cout << "workers=" << workers << " run=" << run << " ms=" << ms
                      << " bytes=" << bytes << " checksum=" << sum << " failures=" << failures << '\n';
            failed |= failures != 0;
        }
    }
    return failed ? 3 : 0;
}
