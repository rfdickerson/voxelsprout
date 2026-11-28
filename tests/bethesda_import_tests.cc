#include "import/bethesda/decoded_texture_cache.h"
#include "import/bethesda/worldspace_composition.h"
#include <cassert>
#include "tes3_texture_fixture.h"
#include "import/bethesda/fuz.h"
#include "import/bethesda/skyrim_lod_handoff.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <string_view>
#include <tuple>
#include <vector>

#include <zlib.h>

#include "core/job_system.h"
#include "import/bethesda/asset_source.h"
#include "import/bethesda/cell_builder.h"
#include "import/bethesda/morrowind_terrain.h"
#include "bethesda/bethesda_physics_world.h"
#include "import/bethesda/lz4_frame.h"
#include "import/bethesda/plugin_load_order.h"
#include "import/bethesda/character_builder.h"
#include "import/bethesda/kf_animation.h"
#include "import/bethesda/land_lod.h"
#include "import/bethesda/oblivion_distant_scene.h"
#include "import/bethesda/actor_records.h"
#include "import/bethesda/dialogue_records.h"
#include "import/bethesda/async_asset_loader.h"
#include "import/bethesda/bsa_archive.h"
#include "import/bethesda/esm_reader.h"
#include "import/bethesda/fallout_records.h"
#include "import/bethesda/nif_scene.h"
#include "import/bethesda/spt_scene.h"
#include "import/bethesda/skyrim_tree_lod.h"
#include "import/bethesda/weather_records.h"

namespace {

int g_failures = 0;

// string_view rather than const char* so callers can build a message with a
// run-label suffix (the BSA test runs twice, once per archive-flag shape).
void expectTrue(bool condition, std::string_view message) {
    if (!condition) {
        std::cerr << "[fnv import test] FAIL: " << message << '\n';
        ++g_failures;
    }
}

void expectNear(float actual, float expected, float epsilon, const char* message) {
    if (std::fabs(actual - expected) > epsilon) {
        std::cerr << "[fnv import test] FAIL: " << message
                  << " (expected " << expected << ", got " << actual << ")\n";
        ++g_failures;
    }
}

template <typename T>
void appendPod(std::vector<std::uint8_t>& buffer, const T& value) {
    static_assert(std::is_trivially_copyable_v<T>);
    const auto* bytes = reinterpret_cast<const std::uint8_t*>(&value);
    buffer.insert(buffer.end(), bytes, bytes + sizeof(T));
}

void appendBString(std::vector<std::uint8_t>& buffer, const std::string& text) {
    // BString: length byte includes the trailing NUL bethesda writes for
    // folder names.
    const std::string withNul = text + '\0';
    buffer.push_back(static_cast<std::uint8_t>(withNul.size()));
    buffer.insert(buffer.end(), withNul.begin(), withNul.end());
}

// The embedded file name in a data block (archive flag 0x100) is length-
// prefixed but NOT NUL-terminated, unlike the folder-name BString above.
// Verified against retail Fallout - Textures.bsa, whose first data block
// opens with 0x33 followed by exactly 51 path characters.
void appendEmbeddedName(std::vector<std::uint8_t>& buffer, const std::string& text) {
    buffer.push_back(static_cast<std::uint8_t>(text.size()));
    buffer.insert(buffer.end(), text.begin(), text.end());
}

void appendNulTerminated(std::vector<std::uint8_t>& buffer, const std::string& text) {
    buffer.insert(buffer.end(), text.begin(), text.end());
    buffer.push_back('\0');
}

#pragma pack(push, 1)
struct TestBsaHeader {
    std::uint32_t magic;
    std::uint32_t version;
    std::uint32_t folderRecordOffset;
    std::uint32_t archiveFlags;
    std::uint32_t folderCount;
    std::uint32_t fileCount;
    std::uint32_t totalFolderNameLength;
    std::uint32_t totalFileNameLength;
    std::uint32_t fileFlags;
};
struct TestFolderRecord {
    std::uint64_t nameHash;
    std::uint32_t fileCount;
    std::uint32_t offset;
};
struct TestFileRecord {
    std::uint64_t nameHash;
    std::uint32_t size;
    std::uint32_t offset;
};
#pragma pack(pop)

// Builds a minimal, spec-shaped BSA v104 archive in memory with two folders:
// one uncompressed file and one zlib-compressed file. Mirrors the layout
// documented in bsa_archive.h so the test validates the reader's own
// understanding of folder/file record offsets and the name block, not just
// that encode(decode(x)) == x for an arbitrary internal representation.
//
// Two retail conventions this fixture deliberately reproduces, because an
// earlier version of it did not and so could never have caught the reader
// bugs they hid (both were found only by running against a real install):
//   - Folder-record offsets are biased by totalFileNameLength.
//   - When `embedFileNames` is set (archive flag 0x100, which both retail
//     texture archives use), every data block opens with a BString holding
//     the file's full virtual path, and those bytes count toward the file
//     record's size.
//
// `version` selects the header version only; every structure this fixture
// writes is shared between v103 (Oblivion) and v104 (FO3/FNV). Pass 103 with
// `declareEmbeddedNames` to reproduce the retail Oblivion shape: the
// kEmbedFileNames bit set in archiveFlags while no data block actually carries
// an embedded name.
std::vector<std::uint8_t> buildSyntheticBsa(
    const std::string& uncompressedContent,
    const std::string& compressedContent,
    bool embedFileNames = false,
    std::uint32_t version = 104u,
    bool declareEmbeddedNames = false,
    const std::vector<std::uint8_t>* encodedPayload = nullptr
) {
    constexpr std::uint32_t kFlagHasFolderNames = 0x1u;
    constexpr std::uint32_t kFlagHasFileNames = 0x2u;
    constexpr std::uint32_t kFlagCompressedArchive = 0x4u;
    constexpr std::uint32_t kFlagEmbedFileNames = 0x100u;
    constexpr std::uint32_t kFileCompressionToggleBit = 0x40000000u;

    const std::string folderA = "meshes\\x";
    const std::string folderB = "textures\\x";
    const std::string fileA = "ex_wall_01.nif";
    const std::string fileB = "tx_wall_01.dds";

    // Compress fileB's content with zlib to embed as the compressed entry.
    uLongf compressedBound = compressBound(static_cast<uLong>(compressedContent.size()));
    std::vector<std::uint8_t> compressedBytes(compressedBound);
    compress2(
        compressedBytes.data(), &compressedBound,
        reinterpret_cast<const Bytef*>(compressedContent.data()), static_cast<uLong>(compressedContent.size()),
        Z_BEST_COMPRESSION);
    compressedBytes.resize(compressedBound);
    if (encodedPayload) compressedBytes = *encodedPayload;

    const std::uint32_t totalFileNameLength =
        static_cast<std::uint32_t>(fileA.size() + 1 + fileB.size() + 1);

    TestBsaHeader header{};
    header.magic = 0x00415342u;
    header.version = version;
    header.folderRecordOffset = sizeof(TestBsaHeader);
    header.archiveFlags = kFlagHasFolderNames | kFlagHasFileNames | kFlagCompressedArchive |
        ((embedFileNames || declareEmbeddedNames) ? kFlagEmbedFileNames : 0u);
    header.folderCount = 2u;
    header.fileCount = 2u;
    header.totalFolderNameLength = static_cast<std::uint32_t>(folderA.size() + folderB.size() + 2u);
    header.totalFileNameLength = totalFileNameLength;
    // Declare meshes + textures, as every retail archive does. Callers use
    // these to skip indexing archives they do not care about.
    header.fileFlags =
        odai::importer::bethesda::kBsaContentMeshes | odai::importer::bethesda::kBsaContentTextures;

    // Layout: header, 2 folder records, folderA block (name + 1 file record),
    // folderB block (name + 1 file record), file name block, file data.
    const std::size_t folderRecordsOffset = sizeof(TestBsaHeader);
    const std::size_t folderARecordOffset = folderRecordsOffset + 2 * (version == 105 ? 24u : sizeof(TestFolderRecord));
    const std::size_t folderABlockSize = 1 + folderA.size() + 1 + sizeof(TestFileRecord);
    const std::size_t folderBRecordOffset = folderARecordOffset + folderABlockSize;
    const std::size_t folderBBlockSize = 1 + folderB.size() + 1 + sizeof(TestFileRecord);
    const std::size_t fileNameBlockOffset = folderBRecordOffset + folderBBlockSize;
    const std::size_t fileDataOffset = fileNameBlockOffset + totalFileNameLength;

    // Embedded names, when present, prefix each data block and are counted in
    // the file record's size.
    const std::string embeddedA = folderA + "\\" + fileA;
    const std::string embeddedB = folderB + "\\" + fileB;
    const std::size_t embeddedABytes = embedFileNames ? 1u + embeddedA.size() : 0u;
    const std::size_t embeddedBBytes = embedFileNames ? 1u + embeddedB.size() : 0u;

    // fileA: uncompressed (toggled off default-compressed archive -> stored
    // raw). fileB: compressed, stored as [uint32 originalSize][zlib bytes].
    const std::size_t fileAOffset = fileDataOffset;
    const std::size_t fileASize = embeddedABytes + uncompressedContent.size();
    const std::size_t fileBOffset = fileAOffset + fileASize;
    const std::size_t fileBSizeOnDisk = embeddedBBytes + sizeof(std::uint32_t) + compressedBytes.size();

    std::vector<std::uint8_t> out;
    appendPod(out, header);

    // Retail archives bias folder-record offsets by totalFileNameLength; the
    // reader is expected to subtract it back off. Writing the unbiased value
    // here is what let the reader's missing subtraction go unnoticed.
    TestFolderRecord folderRecA{};
    folderRecA.nameHash = 0x1111ull;
    folderRecA.fileCount = 1u;
    folderRecA.offset = static_cast<std::uint32_t>(folderARecordOffset + totalFileNameLength);
    if (version == 105) {
        appendPod(out, folderRecA.nameHash);
        appendPod(out, folderRecA.fileCount);
        appendPod(out, std::uint32_t{0});
        appendPod(out, static_cast<std::uint64_t>(folderRecA.offset));
    } else appendPod(out, folderRecA);

    TestFolderRecord folderRecB{};
    folderRecB.nameHash = 0x2222ull;
    folderRecB.fileCount = 1u;
    folderRecB.offset = static_cast<std::uint32_t>(folderBRecordOffset + totalFileNameLength);
    if (version == 105) {
        appendPod(out, folderRecB.nameHash);
        appendPod(out, folderRecB.fileCount);
        appendPod(out, std::uint32_t{0});
        appendPod(out, static_cast<std::uint64_t>(folderRecB.offset));
    } else appendPod(out, folderRecB);

    appendBString(out, folderA);
    TestFileRecord fileRecA{};
    fileRecA.nameHash = 0xAAAAull;
    fileRecA.size = static_cast<std::uint32_t>(fileASize) | kFileCompressionToggleBit;
    fileRecA.offset = static_cast<std::uint32_t>(fileAOffset);
    appendPod(out, fileRecA);

    appendBString(out, folderB);
    TestFileRecord fileRecB{};
    fileRecB.nameHash = 0xBBBBull;
    fileRecB.size = static_cast<std::uint32_t>(fileBSizeOnDisk);  // toggle bit unset -> uses archive default (compressed)
    fileRecB.offset = static_cast<std::uint32_t>(fileBOffset);
    appendPod(out, fileRecB);

    appendNulTerminated(out, fileA);
    appendNulTerminated(out, fileB);

    if (embedFileNames) {
        appendEmbeddedName(out, embeddedA);
    }
    out.insert(out.end(), uncompressedContent.begin(), uncompressedContent.end());

    if (embedFileNames) {
        appendEmbeddedName(out, embeddedB);
    }
    appendPod(out, static_cast<std::uint32_t>(compressedContent.size()));
    out.insert(out.end(), compressedBytes.begin(), compressedBytes.end());

    return out;
}

void appendBytes(std::vector<std::uint8_t>& buffer, const void* data, std::size_t size) {
    const auto* bytes = reinterpret_cast<const std::uint8_t*>(data);
    buffer.insert(buffer.end(), bytes, bytes + size);
}

void appendFourCc(std::vector<std::uint8_t>& buffer, const char* fourCc) {
    buffer.insert(buffer.end(), fourCc, fourCc + 4);
}

std::vector<std::uint8_t> buildSubrecord(const char* type, const std::vector<std::uint8_t>& payload) {
    std::vector<std::uint8_t> out;
    appendFourCc(out, type);
    appendPod(out, static_cast<std::uint16_t>(payload.size()));
    out.insert(out.end(), payload.begin(), payload.end());
    return out;
}

std::vector<std::uint8_t> stringPayload(const std::string& text) {
    std::vector<std::uint8_t> out(text.begin(), text.end());
    out.push_back('\0');
    return out;
}

// Builds an "XXXX"-prefixed oversized subrecord: the override-size subrecord
// followed by the real subrecord whose own 2-byte size field is a dummy
// value the reader must ignore in favor of the XXXX override.
std::vector<std::uint8_t> buildOversizedSubrecord(const char* type, const std::vector<std::uint8_t>& payload) {
    std::vector<std::uint8_t> out;
    appendFourCc(out, "XXXX");
    appendPod(out, static_cast<std::uint16_t>(4));
    appendPod(out, static_cast<std::uint32_t>(payload.size()));
    appendFourCc(out, type);
    appendPod(out, static_cast<std::uint16_t>(0));
    out.insert(out.end(), payload.begin(), payload.end());
    return out;
}

// `format` selects the container-header generation. It defaults to kFallout3 so
// every fixture written before Oblivion support keeps producing the exact bytes
// it produced then; only the tests that specifically exercise the 20-byte
// layout pass anything else.
using odai::importer::bethesda::EsmPluginFormat;

std::vector<std::uint8_t> buildRecord(
    const char* type,
    std::uint32_t formId,
    std::uint32_t flags,
    const std::vector<std::uint8_t>& data,
    EsmPluginFormat format = EsmPluginFormat::kFallout3
) {
    std::vector<std::uint8_t> out;
    appendFourCc(out, type);
    appendPod(out, static_cast<std::uint32_t>(data.size()));
    appendPod(out, flags);
    appendPod(out, formId);
    appendPod(out, static_cast<std::uint32_t>(0));  // versionControlInfo
    if (format == EsmPluginFormat::kFallout3) {
        appendPod(out, static_cast<std::uint16_t>(0));  // formVersion — FO3 and later only
        appendPod(out, static_cast<std::uint16_t>(0));  // unknown
    }
    out.insert(out.end(), data.begin(), data.end());
    return out;
}

std::vector<std::uint8_t> buildGroup(
    const char rawLabel[4],
    std::int32_t groupType,
    const std::vector<std::uint8_t>& content,
    EsmPluginFormat format = EsmPluginFormat::kFallout3
) {
    const std::size_t headerSize = odai::importer::bethesda::esmGroupHeaderSize(format);
    std::vector<std::uint8_t> out;
    appendFourCc(out, "GRUP");
    appendPod(out, static_cast<std::uint32_t>(headerSize + content.size()));
    appendBytes(out, rawLabel, 4u);
    appendPod(out, groupType);
    appendPod(out, static_cast<std::uint16_t>(0));  // stamp
    appendPod(out, static_cast<std::uint16_t>(0));  // unknown
    if (format == EsmPluginFormat::kFallout3) {
        appendPod(out, static_cast<std::uint32_t>(0));  // versionControlInfo
    }
    out.insert(out.end(), content.begin(), content.end());
    return out;
}

// A plugin's opening TES4 record, which is the ONLY thing EsmReader sniffs to
// decide the header generation for the rest of the file. HEDR must be first —
// that is exactly what the sniff keys on.
std::vector<std::uint8_t> buildTes4Record(
    const std::vector<std::string>& masters, EsmPluginFormat format
) {
    std::vector<std::uint8_t> hedr;
    appendPod(hedr, 1.0f);                          // version
    appendPod(hedr, static_cast<std::uint32_t>(0));  // record count
    appendPod(hedr, static_cast<std::uint32_t>(1));  // next object id
    std::vector<std::uint8_t> body = buildSubrecord("HEDR", hedr);
    for (const std::string& master : masters) {
        const auto mast = buildSubrecord("MAST", stringPayload(master));
        body.insert(body.end(), mast.begin(), mast.end());
        const auto data = buildSubrecord("DATA", std::vector<std::uint8_t>(8, 0u));
        body.insert(body.end(), data.begin(), data.end());
    }
    return buildRecord("TES4", 0u, 0u, body, format);
}

std::vector<std::uint8_t> zlibCompress(const std::vector<std::uint8_t>& data) {
    uLongf bound = compressBound(static_cast<uLong>(data.size()));
    std::vector<std::uint8_t> out(bound);
    compress2(out.data(), &bound, data.empty() ? nullptr : data.data(), static_cast<uLong>(data.size()), Z_BEST_COMPRESSION);
    out.resize(bound);
    return out;
}

// Corrupts the trailing adler32 of a zlib stream, leaving the deflate payload
// intact. Reproduces the one damaged record in retail FalloutNV.esm (a LAND,
// formID 0x150FC0): every declared byte decodes correctly but the checksum
// does not verify. zlib's uncompress() rejects the whole call for this, which
// used to abort the entire plugin walk over a single bad record.
std::vector<std::uint8_t> corruptZlibChecksum(std::vector<std::uint8_t> stream) {
    if (stream.size() >= 4u) {
        stream[stream.size() - 1u] ^= 0xFFu;
    }
    return stream;
}

void testEsmReaderWalksGroupsRecordsAndSubrecords() {
    namespace fs = std::filesystem;

    // Top GRUP "STAT" containing one STAT record with EDID/MODL subrecords.
    const std::vector<std::uint8_t> statSubrecords = [] {
        std::vector<std::uint8_t> out;
        const auto edid = buildSubrecord("EDID", stringPayload("Rock01"));
        const auto modl = buildSubrecord("MODL", stringPayload("x\\rock01.nif"));
        out.insert(out.end(), edid.begin(), edid.end());
        out.insert(out.end(), modl.begin(), modl.end());
        return out;
    }();
    const auto statRecord = buildRecord("STAT", 0x00000010u, 0u, statSubrecords);
    const auto statGroup = buildGroup("STAT", 0, statRecord);

    // Top GRUP "ABCD" -> nested GRUP (groupType 6) containing:
    //  - a record with an oversized (XXXX) subrecord
    //  - a zlib-compressed record
    const std::vector<std::uint8_t> oversizedPayload(70000, 0x5Au);  // exceeds uint16 max
    const auto oversizedSubrecords = buildOversizedSubrecord("DATA", oversizedPayload);
    const auto bigRecord = buildRecord("BIGX", 0x00000099u, 0u, oversizedSubrecords);

    const auto compressedInner = buildSubrecord("EDID", stringPayload("Compressed"));
    const auto compressedPayload = zlibCompress(compressedInner);
    std::vector<std::uint8_t> compressedRecordData;
    appendPod(compressedRecordData, static_cast<std::uint32_t>(compressedInner.size()));
    compressedRecordData.insert(compressedRecordData.end(), compressedPayload.begin(), compressedPayload.end());
    constexpr std::uint32_t kRecordFlagCompressed = 0x00040000u;
    const auto compressedRecord = buildRecord("CMPR", 0x000000AAu, kRecordFlagCompressed, compressedRecordData);

    std::vector<std::uint8_t> nestedContent;
    nestedContent.insert(nestedContent.end(), bigRecord.begin(), bigRecord.end());
    nestedContent.insert(nestedContent.end(), compressedRecord.begin(), compressedRecord.end());
    const std::uint32_t parentFormId = 0x00000010u;
    char nestedLabel[4];
    std::memcpy(nestedLabel, &parentFormId, 4);
    const auto nestedGroup = buildGroup(nestedLabel, 6, nestedContent);
    const auto outerGroup = buildGroup("ABCD", 0, nestedGroup);

    std::vector<std::uint8_t> fileBytes;
    fileBytes.insert(fileBytes.end(), statGroup.begin(), statGroup.end());
    fileBytes.insert(fileBytes.end(), outerGroup.begin(), outerGroup.end());

    const fs::path esmPath = fs::temp_directory_path() / "odai_fnv_test.esm";
    {
        std::ofstream out(esmPath, std::ios::binary | std::ios::trunc);
        out.write(reinterpret_cast<const char*>(fileBytes.data()), static_cast<std::streamsize>(fileBytes.size()));
    }

    odai::importer::bethesda::EsmReader reader;
    expectTrue(reader.open(esmPath), "Synthetic ESM file opens");

    struct GroupEvent {
        bool isEnter = false;
        std::string rawLabel;
        std::int32_t groupType = 0;
    };
    // EsmRecordView subrecord pointers are only valid inside onRecord (a
    // compressed record's data lives in a scratch buffer walk() frees on
    // return) — copy the bytes we need to keep into owned storage here.
    struct CapturedSubrecord {
        std::string type;
        std::vector<std::uint8_t> data;
    };
    struct CapturedRecord {
        std::string type;
        std::uint32_t formId = 0;
        std::uint32_t flags = 0;
        std::vector<CapturedSubrecord> subrecords;
    };
    std::vector<GroupEvent> groupEvents;
    std::vector<CapturedRecord> records;
    odai::importer::bethesda::EsmReader::Visitor visitor{};
    visitor.onGroupEnter = [&](const odai::importer::bethesda::EsmGroupView& group) {
        groupEvents.push_back(GroupEvent{true, group.rawLabel, group.groupType});
        return true;
    };
    visitor.onGroupExit = [&](const odai::importer::bethesda::EsmGroupView& group) {
        groupEvents.push_back(GroupEvent{false, group.rawLabel, group.groupType});
    };
    visitor.onRecord = [&](const odai::importer::bethesda::EsmRecordView& record) {
        CapturedRecord captured{};
        captured.type = record.type;
        captured.formId = record.formId;
        captured.flags = record.flags;
        for (const auto& sub : record.subrecords) {
            CapturedSubrecord capturedSub{};
            capturedSub.type = sub.type;
            capturedSub.data.assign(sub.data, sub.data + sub.size);
            captured.subrecords.push_back(std::move(capturedSub));
        }
        records.push_back(std::move(captured));
    };

    expectTrue(reader.walk(visitor), "Synthetic ESM file walks without error");
    expectTrue(records.size() == 3u, "Walker visits all three records");

    // Embedded-NUL rawLabel bytes (the nested group's label is a raw formID,
    // not text) — compare via the explicit-length std::string constructor,
    // not a C-string literal, so a \0 byte can't truncate the comparison.
    const std::string nestedLabelExpected(nestedLabel, 4);
    expectTrue(
        groupEvents.size() == 6u &&
        groupEvents[0].isEnter && groupEvents[0].rawLabel == "STAT" && groupEvents[0].groupType == 0 &&
        !groupEvents[1].isEnter && groupEvents[1].groupType == 0 &&
        groupEvents[2].isEnter && groupEvents[2].rawLabel == "ABCD" && groupEvents[2].groupType == 0 &&
        groupEvents[3].isEnter && groupEvents[3].rawLabel == nestedLabelExpected && groupEvents[3].groupType == 6 &&
        !groupEvents[4].isEnter && groupEvents[4].groupType == 6 &&
        !groupEvents[5].isEnter && groupEvents[5].groupType == 0,
        "Group enter/exit events fire in correct nested depth-first order");

    expectTrue(records[0].type == "STAT" && records[0].formId == 0x00000010u,
               "STAT record type and formID round-trip");
    expectTrue(records[0].subrecords.size() == 2u, "STAT record exposes both subrecords");
    expectTrue(
        records[0].subrecords[0].type == "EDID" &&
        std::string(reinterpret_cast<const char*>(records[0].subrecords[0].data.data())) == "Rock01",
        "EDID subrecord content round-trips");
    expectTrue(
        records[0].subrecords[1].type == "MODL" &&
        std::string(reinterpret_cast<const char*>(records[0].subrecords[1].data.data())) == "x\\rock01.nif",
        "MODL subrecord content round-trips");

    expectTrue(records[1].type == "BIGX", "Oversized-subrecord record is visited");
    expectTrue(records[1].subrecords.size() == 1u, "XXXX marker is not itself exposed as a subrecord");
    expectTrue(records[1].subrecords[0].type == "DATA" && records[1].subrecords[0].data.size() == 70000u,
               "XXXX override size is applied to the following subrecord");
    expectTrue(records[1].subrecords[0].data[0] == 0x5Au && records[1].subrecords[0].data[69999] == 0x5Au,
               "Oversized subrecord content round-trips at both ends");

    expectTrue(records[2].type == "CMPR" && records[2].flags == kRecordFlagCompressed,
               "Compressed record is visited with its flag intact");
    expectTrue(records[2].subrecords.size() == 1u && records[2].subrecords[0].type == "EDID" &&
               std::string(reinterpret_cast<const char*>(records[2].subrecords[0].data.data())) == "Compressed",
               "Compressed record data decompresses to the original subrecord stream");

    fs::remove(esmPath);
}

// Encodes a VHGT subrecord payload (offset float + 33x33 signed-byte deltas
// + 2 reserved bytes) from a caller-supplied delta grid.
std::vector<std::uint8_t> buildVhgtPayload(
    float baseOffset, const std::array<std::array<std::int8_t, 33>, 33>& deltas
) {
    std::vector<std::uint8_t> out;
    appendPod(out, baseOffset);
    for (int row = 0; row < 33; ++row) {
        for (int col = 0; col < 33; ++col) {
            appendPod(out, deltas[static_cast<std::size_t>(row)][static_cast<std::size_t>(col)]);
        }
    }
    appendPod(out, static_cast<std::uint16_t>(0));  // reserved
    return out;
}

std::vector<std::uint8_t> buildVnmlPayload() {
    // 33x33 straight-up normals (0, 0, 127): a flat land record.
    std::vector<std::uint8_t> out;
    for (int i = 0; i < odai::importer::bethesda::kLandVertexCount; ++i) {
        out.push_back(0);
        out.push_back(0);
        out.push_back(127);
    }
    return out;
}

// VCLR: one unsigned RGB triple per post. Uses a distinct value per channel so
// a channel swap or an off-by-one stride shows up as a wrong colour rather than
// passing by symmetry.
std::vector<std::uint8_t> buildVclrPayload() {
    std::vector<std::uint8_t> out;
    for (int i = 0; i < odai::importer::bethesda::kLandVertexCount; ++i) {
        out.push_back(255);
        out.push_back(128);
        out.push_back(64);
    }
    return out;
}

void testFalloutCellIndexMatchesFullExtraction(const std::filesystem::path& esmPath);

// Oblivion's record and GRUP headers are 20 bytes; Fallout 3 grew both by four
// (formVersion + unknown on a record, versionControlInfo on a group). Nothing
// else about the container format changed, and this test is what pins that
// claim: it builds the SAME logical tree in both layouts and asserts the walks
// are indistinguishable.
//
// Written this way on purpose. Asserting record counts for the Oblivion layout
// alone would pass just as well if the 24-byte path had quietly broken, and the
// whole risk of this change is a regression on the Fallout side.
void testEsmReaderWalksBothHeaderGenerations() {
    namespace fs = std::filesystem;
    using namespace odai::importer::bethesda;

    struct CapturedRecord {
        std::string type;
        std::uint32_t formId = 0;
        std::vector<std::pair<std::string, std::vector<std::uint8_t>>> subrecords;
    };
    struct Walked {
        std::vector<CapturedRecord> records;
        std::vector<std::pair<std::string, std::int32_t>> groupEnters;
        EsmPluginFormat format = EsmPluginFormat::kFallout3;
    };

    const auto walkFixture = [](EsmPluginFormat format, const char* fileName) {
        // A TES4 header (which is what the sniff reads), then a STAT group, then
        // a worldspace-shaped nesting so a group inside a group is exercised too.
        const auto statSubrecords = [] {
            std::vector<std::uint8_t> out;
            const auto edid = buildSubrecord("EDID", stringPayload("Rock01"));
            const auto modl = buildSubrecord("MODL", stringPayload("x\\rock01.nif"));
            out.insert(out.end(), edid.begin(), edid.end());
            out.insert(out.end(), modl.begin(), modl.end());
            return out;
        }();

        std::vector<std::uint8_t> fileBytes = buildTes4Record({}, format);
        const auto statRecord = buildRecord("STAT", 0x00000010u, 0u, statSubrecords, format);
        const auto statGroup = buildGroup("STAT", 0, statRecord, format);
        fileBytes.insert(fileBytes.end(), statGroup.begin(), statGroup.end());

        const auto cellRecord = buildRecord(
            "CELL", 0x00000020u, 0u, buildSubrecord("EDID", stringPayload("TestCell")), format);
        const std::uint32_t parentFormId = 0x00000020u;
        char nestedLabel[4];
        std::memcpy(nestedLabel, &parentFormId, 4);
        const auto refrRecord = buildRecord(
            "REFR", 0x00000021u, 0u, buildSubrecord("NAME", std::vector<std::uint8_t>(4, 0x10u)), format);
        const auto childrenGroup = buildGroup(nestedLabel, 6, refrRecord, format);
        std::vector<std::uint8_t> cellContent = cellRecord;
        cellContent.insert(cellContent.end(), childrenGroup.begin(), childrenGroup.end());
        const auto cellGroup = buildGroup("CELL", 0, cellContent, format);
        fileBytes.insert(fileBytes.end(), cellGroup.begin(), cellGroup.end());

        const fs::path esmPath = fs::temp_directory_path() / fileName;
        {
            std::ofstream out(esmPath, std::ios::binary | std::ios::trunc);
            out.write(reinterpret_cast<const char*>(fileBytes.data()),
                      static_cast<std::streamsize>(fileBytes.size()));
        }

        EsmReader reader;
        Walked walked{};
        expectTrue(reader.open(esmPath), "Two-generation ESM fixture opens");
        walked.format = reader.pluginFormat();
        EsmReader::Visitor visitor{};
        visitor.onGroupEnter = [&](const EsmGroupView& group) {
            walked.groupEnters.emplace_back(group.rawLabel, group.groupType);
            return true;
        };
        visitor.onRecord = [&](const EsmRecordView& record) {
            CapturedRecord captured{};
            captured.type = record.type;
            captured.formId = record.formId;
            for (const auto& sub : record.subrecords) {
                captured.subrecords.emplace_back(
                    sub.type, std::vector<std::uint8_t>(sub.data, sub.data + sub.size));
            }
            walked.records.push_back(std::move(captured));
        };
        expectTrue(reader.walk(visitor), "Two-generation ESM fixture walks without error");
        fs::remove(esmPath);
        return walked;
    };

    const Walked fallout = walkFixture(EsmPluginFormat::kFallout3, "odai_fnv_hdr24.esm");
    const Walked oblivion = walkFixture(EsmPluginFormat::kOblivion, "odai_fnv_hdr20.esm");

    expectTrue(fallout.format == EsmPluginFormat::kFallout3,
               "A 24-byte-header plugin is detected as kFallout3");
    expectTrue(oblivion.format == EsmPluginFormat::kOblivion,
               "A 20-byte-header plugin is detected as kOblivion");

    // TES4, STAT, CELL, REFR.
    expectTrue(fallout.records.size() == 4u, "24-byte walk visits all four records");
    expectTrue(oblivion.records.size() == 4u, "20-byte walk visits all four records");
    expectTrue(fallout.groupEnters.size() == 3u, "24-byte walk enters all three groups");
    expectTrue(oblivion.groupEnters.size() == 3u, "20-byte walk enters all three groups");

    bool sameRecords = fallout.records.size() == oblivion.records.size();
    for (std::size_t i = 0; sameRecords && i < fallout.records.size(); ++i) {
        sameRecords = fallout.records[i].type == oblivion.records[i].type &&
                      fallout.records[i].formId == oblivion.records[i].formId &&
                      fallout.records[i].subrecords == oblivion.records[i].subrecords;
    }
    expectTrue(sameRecords, "Both header generations yield identical records and subrecord bytes");
    expectTrue(fallout.groupEnters == oblivion.groupEnters,
               "Both header generations yield identical group labels and types");

    // The sniff must not fire on a file that does not open with a TES4 record —
    // several fixtures in this suite start straight at a GRUP, and they have to
    // keep walking as Fallout plugins.
    const std::vector<std::uint8_t> notAPlugin = buildGroup("STAT", 0, {});
    expectTrue(detectEsmPluginFormat(notAPlugin.data(), notAPlugin.size()) == EsmPluginFormat::kFallout3,
               "A file not opening with TES4 defaults to the Fallout layout");
    expectTrue(detectEsmPluginFormat(nullptr, 0u) == EsmPluginFormat::kFallout3,
               "An empty buffer defaults to the Fallout layout");
}

// Oblivion's LTEX names its diffuse directly in ICON, relative to
// "textures\landscape\"; Fallout's points at a TXST through TNAM. Both have to
// land in diffuseTexturePath, and the ICON path must not be clobbered by the
// post-walk TXST resolution.
// Water is the one cell property with no geometry behind it: the record states
// a height and the engine fills the cell's whole 4096-unit footprint at it. So
// every decision here is arithmetic on two numbers, and every one of them was a
// candidate for being silently wrong -- a flipped axis puts the sea one cell
// away, and a missing cull puts a full-cell blended quad under all of Nevada.
// LZ4 frame decoding, hand-built rather than round-tripped.
//
// There is no encoder here to round-trip against, which is the point: a decoder
// checked only against its own encoder agrees with itself and can still be
// wrong about the format. These bytes are written out by hand from the spec, so
// the assertion is against LZ4, not against a mirror.
//
// The match in block 1 OVERLAPS its own destination -- offset 3, length 9,
// against three bytes of output -- because that is the case a memcpy gets
// wrong and a byte-at-a-time copy gets right, and it is not an exotic input:
// it is how the format encodes any repeating run.
void testLz4FrameDecoding() {
    using namespace odai::importer::bethesda;

    std::vector<std::uint8_t> frame;
    const auto push = [&frame](std::initializer_list<int> bytes) {
        for (const int byte : bytes) {
            frame.push_back(static_cast<std::uint8_t>(byte));
        }
    };
    push({0x04, 0x22, 0x4D, 0x18});  // magic
    push({0x60});                    // FLG: version 01, blocks independent
    push({0x70});                    // BD: 4 MB block maximum
    push({0x00});                    // header checksum, not verified

    // Block 1, compressed: literals "abc", then a 9-byte match at offset 3,
    // then a literals-only tail "XY".
    const std::vector<std::uint8_t> block1{
        0x35, 'a', 'b', 'c', 0x03, 0x00,  // token(lit 3, match 5+4), literals, offset
        0x20, 'X', 'Y',                   // token(lit 2, no match), literals
    };
    push({static_cast<int>(block1.size()), 0x00, 0x00, 0x00});
    frame.insert(frame.end(), block1.begin(), block1.end());

    // Block 2, stored uncompressed: the high bit of the size says so.
    const std::vector<std::uint8_t> block2{'Z', 'Z', 'Z', 'Z'};
    push({static_cast<int>(block2.size()), 0x00, 0x00, 0x80});
    frame.insert(frame.end(), block2.begin(), block2.end());

    push({0x00, 0x00, 0x00, 0x00});  // end mark

    const std::string expected = "abcabcabcabcXY" "ZZZZ";
    std::vector<std::uint8_t> out;
    std::string error;
    expectTrue(isLz4Frame(frame.data(), frame.size()), "The frame magic is recognized");
    expectTrue(
        lz4FrameDecompress(frame.data(), frame.size(), expected.size(), out, error),
        "A hand-built LZ4 frame decodes");
    expectTrue(
        std::string(out.begin(), out.end()) == expected,
        "An overlapping match and a stored block both decode to the right bytes");

    for (const std::size_t offset : {1u, 3u, 16u, 255u}) {
        std::vector<std::uint8_t> block{static_cast<std::uint8_t>((std::min(offset, std::size_t{15}) << 4u) | 15u)};
        const auto appendLength = [&](std::size_t length) {
            while (length >= 255) { block.push_back(255); length -= 255; }
            block.push_back(static_cast<std::uint8_t>(length));
        };
        if (offset >= 15) appendLength(offset - 15);
        std::string decoded;
        for (std::size_t i = 0; i < offset; ++i) { block.push_back(i % 251); decoded.push_back(i % 251); }
        block.push_back(offset & 255); block.push_back(offset >> 8);
        constexpr std::size_t match = 4097;
        appendLength(match - 19);
        for (std::size_t i = 0; i < match; ++i) decoded.push_back(decoded[i]);
        block.insert(block.end(), {0x50, 't', 'a', 'i', 'l', '!'});
        decoded += "tail!";
        std::vector<std::uint8_t> repeatFrame(frame.begin(), frame.begin() + 7);
        for (unsigned byte = 0; byte < 4; ++byte) repeatFrame.push_back((block.size() >> (byte * 8)) & 255);
        repeatFrame.insert(repeatFrame.end(), block.begin(), block.end());
        repeatFrame.insert(repeatFrame.end(), {0, 0, 0, 0});
        expectTrue(lz4FrameDecompress(repeatFrame.data(), repeatFrame.size(), decoded.size(), out, error) &&
                   std::string(out.begin(), out.end()) == decoded,
                   "long overlapping LZ4 matches repeat short and extended literal patterns");
        expectTrue(!lz4FrameDecompress(repeatFrame.data(), repeatFrame.size(), offset + 10, out, error) &&
                   out.size() <= offset + 10,
                   "oversized LZ4 matches fail before expanding past the declared size");
    }
    expectTrue(!lz4FrameDecompress(frame.data(), frame.size(), 2, out, error) && out.size() <= 2,
               "literal output is bounded by declared size");
    expectTrue(!lz4FrameDecompress(frame.data(), frame.size(), expected.size() - 1, out, error) &&
               out.size() <= expected.size() - 1,
               "stored-block output is bounded by declared size");

    expectTrue(!lz4FrameDecompress(frame.data(), frame.size(), 0, out, error, 8) && out.empty(),
               "unknown LZ4 output obeys the explicit memory cap and discards partial bytes");
    expectTrue(!lz4FrameDecompress(frame.data(), frame.size(), 1024, out, error, 8) && out.empty(),
               "declared LZ4 output above cap is rejected before allocation");
    auto checksumFrame = frame;
    checksumFrame[4] |= 4;
    expectTrue(!lz4FrameDecompress(checksumFrame.data(), checksumFrame.size(), 0, out, error) && out.empty(),
               "missing LZ4 content checksum is rejected");
    std::vector<std::uint8_t> emptyFrame{4, 0x22, 0x4d, 0x18, 0x60, 0x70, 0, 0, 0, 0, 0};
    expectTrue(lz4FrameDecompress(emptyFrame.data(), emptyFrame.size(), 0, out, error, 0) &&
               out.empty() && error.empty(), "empty LZ4 output succeeds with a zero byte cap");

    for (std::size_t length = 0; length < frame.size(); ++length) {
        expectTrue(!lz4FrameDecompress(frame.data(), length, expected.size(), out, error) && out.empty(),
                   "every truncated LZ4 prefix fails without returning partial data");
    }
    auto sizedFrame = emptyFrame;
    sizedFrame[4] |= 8;
    sizedFrame.insert(sizedFrame.begin() + 6, 8, 0);
    expectTrue(lz4FrameDecompress(sizedFrame.data(), sizedFrame.size(), 0, out, error, 0),
               "declared empty LZ4 frame respects zero output cap");
    sizedFrame[6] = 32;
    expectTrue(!lz4FrameDecompress(sizedFrame.data(), sizedFrame.size(), 0, out, error, 8) && out.empty(),
               "LZ4 frame content size is checked before reserve");

    // A wrong declared size is corruption, and saying so here beats letting a
    // truncated mesh fail somewhere far downstream.
    expectTrue(
        !lz4FrameDecompress(frame.data(), frame.size(), expected.size() + 1u, out, error),
        "A frame that decodes to the wrong length is rejected");

    std::vector<std::uint8_t> notAFrame{0x00, 0x01, 0x02, 0x03, 0x04};
    expectTrue(!isLz4Frame(notAFrame.data(), notAFrame.size()), "Non-LZ4 bytes are not claimed");
    expectTrue(
        !lz4FrameDecompress(notAFrame.data(), notAFrame.size(), 0u, out, error),
        "A payload with the wrong magic is refused rather than decoded as garbage");

    // A match reaching back further than the output produced so far would read
    // before the start of the buffer.
    // frame[0..3] magic, [4] FLG, [5] BD, [6] header checksum, [7..10] block
    // size, then the block: [11] token, [12..14] literals, [15..16] the match
    // offset. 64 against the three bytes of output produced so far.
    std::vector<std::uint8_t> badFrame = frame;
    badFrame[15] = 0x40;
    expectTrue(
        !lz4FrameDecompress(badFrame.data(), badFrame.size(), 0u, out, error),
        "A match offset pointing before the output start is rejected, not read");
}

// TES3 is a THIRD container layout, and two of its differences are silent.
//
// The header is 16 bytes rather than 24, which is the obvious one. The two that
// are not: the flags word sits where TES4 puts the formId (and TES3 has no
// formId at all), and SUBRECORD SIZES ARE 32-BIT, which also makes the
// subrecord header 8 bytes rather than 6. Reading a TES3 subrecord as a uint16
// takes the low half of its size and then reads the high half as the next
// subrecord's type -- so it does not fail on the first record, it fails on the
// first one whose payload is not a multiple of 65536.
void testEsmReaderWalksMorrowindHeaders() {
    namespace fs = std::filesystem;
    using namespace odai::importer::bethesda;

    const auto tes3Subrecord = [](const char* type, const std::string& payload) {
        std::vector<std::uint8_t> out(type, type + 4);
        appendPod(out, static_cast<std::uint32_t>(payload.size()));
        out.insert(out.end(), payload.begin(), payload.end());
        return out;
    };
    const auto tes3Record = [](const char* type, const std::vector<std::uint8_t>& body) {
        std::vector<std::uint8_t> out(type, type + 4);
        appendPod(out, static_cast<std::uint32_t>(body.size()));
        appendPod(out, static_cast<std::uint32_t>(0));           // unused header word
        appendPod(out, static_cast<std::uint32_t>(0x00000400u));  // flags: Persistent
        out.insert(out.end(), body.begin(), body.end());
        return out;
    };

    std::vector<std::uint8_t> fileBytes;
    {   // TES3 header record, which is what the sniff keys on.
        std::vector<std::uint8_t> body;
        const auto hedr = tes3Subrecord("HEDR", std::string(300, '\0'));
        body.insert(body.end(), hedr.begin(), hedr.end());
        const auto record = tes3Record("TES3", body);
        fileBytes.insert(fileBytes.end(), record.begin(), record.end());
    }
    {   // A STAT whose MODL payload is deliberately not a round number.
        std::vector<std::uint8_t> body;
        const auto name = tes3Subrecord("NAME", std::string("ex_common_house_01"));
        const auto modl = tes3Subrecord("MODL", std::string("x\\ex_common_house_01.nif"));
        body.insert(body.end(), name.begin(), name.end());
        body.insert(body.end(), modl.begin(), modl.end());
        const auto record = tes3Record("STAT", body);
        fileBytes.insert(fileBytes.end(), record.begin(), record.end());
    }

    expectTrue(
        detectEsmPluginFormat(fileBytes.data(), fileBytes.size()) == EsmPluginFormat::kMorrowind,
        "A plugin opening with TES3 is sniffed as Morrowind");
    expectTrue(esmRecordHeaderSize(EsmPluginFormat::kMorrowind) == 16u,
               "A TES3 record header is 16 bytes");

    const fs::path path = fs::temp_directory_path() / "odai_tes3_walk.esm";
    {
        std::ofstream out(path, std::ios::binary);
        out.write(reinterpret_cast<const char*>(fileBytes.data()),
                  static_cast<std::streamsize>(fileBytes.size()));
    }
    EsmReader reader;
    expectTrue(reader.open(path), "A TES3 plugin opens");

    std::vector<std::string> types;
    std::string modelPath;
    std::uint32_t statFlags = 0xFFFFFFFFu;
    std::uint32_t statFormId = 0xFFFFFFFFu;
    EsmReader::Visitor visitor{};
    visitor.onRecord = [&](const EsmRecordView& record) {
        types.push_back(record.type);
        if (record.type != "STAT") {
            return;
        }
        statFlags = record.flags;
        statFormId = record.formId;
        for (const EsmSubrecordView& sub : record.subrecords) {
            if (sub.type == "MODL") {
                modelPath.assign(reinterpret_cast<const char*>(sub.data), sub.size);
            }
        }
    };
    expectTrue(reader.walk(visitor), "A TES3 plugin walks without desynchronizing");
    expectTrue(types.size() == 2u && types[0] == "TES3" && types[1] == "STAT",
               "Both TES3 records are visited, in order");
    expectTrue(modelPath == "x\\ex_common_house_01.nif",
               "A 32-bit subrecord size is read as a size and not as half a size");
    // The flags live where TES4 puts the formId; reading the TES4 offset would
    // report 0 here and put the flags in formId.
    expectTrue(statFlags == 0x00000400u, "TES3 record flags are read from offset 12");
    expectTrue(statFormId == 0u, "A TES3 record reports no formId rather than stray bytes");

    std::error_code removeError;
    fs::remove(path, removeError);
}

void testCellWaterPatch() {
    using namespace odai::importer::bethesda;
    using odai::importer::ImportedScene;

    const auto makeExteriorCell = [](std::int32_t gridX, std::int32_t gridZ) {
        FalloutCellRecord cell{};
        cell.isInterior = false;
        cell.hasGridCoords = true;
        cell.gridX = gridX;
        cell.gridZ = gridZ;
        return cell;
    };
    const auto giveFlatLand = [](FalloutCellRecord& cell, float height) {
        cell.land = std::make_unique<FalloutLandRecord>();
        cell.land->hasHeights = true;
        // Sized explicitly: the height array is a vector now, so "hasHeights
        // with an empty array" is a shape a fixture can build and the readers
        // cannot survive -- min_element over an empty range dereferences end().
        cell.land->heights.assign(
            static_cast<std::size_t>(cell.land->vertexCount()), height);
    };

    // No LAND at all is open ocean, not a dry cell. Tamriel (0,0) is exactly
    // this, so a version that required terrain would drop the sea precisely
    // where there is nothing else to draw.
    {
        ImportedScene scene;
        FalloutCellRecord cell = makeExteriorCell(0, 0);
        expectTrue(appendCellWaterPatch(scene, cell) && scene.waterPatches.size() == 1u,
                   "A cell with no LAND still gets its water surface");
    }

    // Terrain entirely above the water line: the sea is under a solid floor and
    // emitting it would cost a full-cell blended quad for nothing visible.
    {
        ImportedScene scene;
        FalloutCellRecord cell = makeExteriorCell(3, 4);
        giveFlatLand(cell, 512.0f);
        cell.hasWater = true;
        cell.waterHeight = 0.0f;
        expectTrue(!appendCellWaterPatch(scene, cell) && scene.waterPatches.empty(),
                   "Water strictly below every terrain post is culled");
    }

    // Terrain dipping below it: a coastline.
    {
        ImportedScene scene;
        FalloutCellRecord cell = makeExteriorCell(-46, -7);
        giveFlatLand(cell, -136.0f);
        expectTrue(appendCellWaterPatch(scene, cell) && scene.waterPatches.size() == 1u,
                   "Terrain below sea level gets water even with XCLW absent");
        if (scene.waterPatches.size() == 1u) {
            const auto& patch = scene.waterPatches.front();
            // Bethesda (x, y) -> engine (x, -y), so the cell's +Y edge becomes
            // its MINIMUM engine z: the origin moves to the opposite corner.
            // Getting this wrong puts the patch one cell north of its cell.
            expectNear(patch.originX, -46.0f * kExteriorCellSize, 1e-3f,
                       "water patch origin X is the cell's own X");
            expectNear(patch.originZ, -(-7.0f + 1.0f) * kExteriorCellSize, 1e-3f,
                       "water patch origin Z is the cell's far edge negated");
            expectNear(patch.sizeX, kExteriorCellSize, 1e-3f, "water patch spans a whole cell in X");
            expectNear(patch.sizeZ, kExteriorCellSize, 1e-3f, "water patch spans a whole cell in Z");
            // An absent XCLW is Oblivion's sea level, which is 0 -- no WRLD
            // record in Oblivion.esm carries a DNAM to override it.
            expectNear(patch.waterLevel, 0.0f, 1e-6f, "an absent XCLW resolves to sea level");
        }
    }

    // A narrow river is not a full-cell lake. Its water must follow the LAND
    // posts so nearby bridges and boardwalks meet a shoreline rather than a
    // 4096-unit rectangular water card.
    {
        ImportedScene scene;
        FalloutCellRecord cell = makeExteriorCell(2, -3);
        giveFlatLand(cell, 32.0f);
        cell.hasWater = true;
        cell.waterHeight = 0.0f;
        const int side = cell.land->gridSize;
        // One low interior post wets only its four surrounding quads.
        cell.land->heights[static_cast<std::size_t>((16 * side) + 16)] = -16.0f;
        expectTrue(appendCellWaterPatch(scene, cell) && scene.waterPatches.size() == 2u,
                   "partial LAND water is clipped into shoreline runs rather than one cell quad");
        if (!scene.waterPatches.empty()) {
            expectTrue(scene.waterPatches.front().sizeX <= (2.0f * kLandPostSpacing) &&
                           scene.waterPatches.front().sizeZ == kLandPostSpacing,
                       "shoreline water patches stay at LAND-post resolution");
        }
    }

    // Interior water follows placed content bounds in Bethesda XY -> engine XZ.
    {
        ImportedScene scene;
        FalloutCellRecord cell{};
        cell.isInterior = true;
        cell.hasWater = true;
        cell.waterHeight = 100.0f;
        cell.references.resize(2);
        cell.references[0].position[0] = -200.0f;
        cell.references[0].position[1] = 300.0f;
        cell.references[1].position[0] = 400.0f;
        cell.references[1].position[1] = -500.0f;
        expectTrue(appendCellWaterPatch(scene, cell) && scene.waterPatches.size() == 1u,
                   "Authored interior water produces a surface");
        if (scene.waterPatches.size() == 1u) {
            const auto& patch = scene.waterPatches.front();
            expectNear(patch.waterLevel, 100.0f, 1e-3f, "Interior water keeps authored height");
            expectNear(patch.originX, -1224.0f, 1e-3f, "Interior water bounds use world X");
            expectNear(patch.originZ, -1324.0f, 1e-3f, "Interior water flips Bethesda Y to engine Z");
            expectNear(patch.sizeX, 2648.0f, 1e-3f, "Interior water covers placed X span");
            expectNear(patch.sizeZ, 2848.0f, 1e-3f, "Interior water covers placed Z span");
        }
        scene.waterPatches.clear();
        cell.hasWater = false;
        expectTrue(!appendCellWaterPatch(scene, cell) && scene.waterPatches.empty(),
                   "Dry interiors produce no water");
        cell.hasWater = true;
        cell.waterHeight = std::numeric_limits<float>::quiet_NaN();
        expectTrue(!appendCellWaterPatch(scene, cell) && scene.waterPatches.empty(),
                   "Non-finite interior water height is rejected");
        cell.waterHeight = 100.0f;
        cell.references.clear();
        expectTrue(appendCellWaterPatch(scene, cell) && scene.waterPatches.size() == 1u &&
                       scene.waterPatches.front().originX == -1024.0f &&
                       scene.waterPatches.front().sizeX == 2048.0f,
                   "Water-only interiors get a bounded origin-centred patch");
    }

    // THE IMPLIED HEIGHT IS THE WORLDSPACE'S, NOT ZERO. Skyrim's WhiterunWorld
    // states no water height and no DNAM; Tamriel, its WNAM parent, declares
    // -14000, and resolveWorldspaceInheritance has already pushed that down by
    // the time this runs. Defaulting to 0 instead put a full-cell quad 14000
    // units up, through the roofs of a city standing at y -3120.
    {
        ImportedScene scene;
        FalloutCellRecord cell = makeExteriorCell(5, -2);
        FalloutWorldspaceRecord worldspace{};
        worldspace.hasDefaultHeights = true;
        worldspace.defaultWaterHeight = -14000.0f;
        expectTrue(appendCellWaterPatch(scene, cell, &worldspace) &&
                       scene.waterPatches.size() == 1u,
                   "A landless cell still gets water from the worldspace default");
        if (scene.waterPatches.size() == 1u) {
            expectNear(scene.waterPatches.front().waterLevel, -14000.0f, 1e-3f,
                       "an absent XCLW resolves to the worldspace's default water height");
        }
    }

    // And that default is what the terrain is compared against, so a city whose
    // ground sits far above it stays dry.
    {
        ImportedScene scene;
        FalloutCellRecord cell = makeExteriorCell(6, -1);
        giveFlatLand(cell, -3120.0f);
        FalloutWorldspaceRecord worldspace{};
        worldspace.hasDefaultHeights = true;
        worldspace.defaultWaterHeight = -14000.0f;
        expectTrue(!appendCellWaterPatch(scene, cell, &worldspace) && scene.waterPatches.empty(),
                   "Terrain far above the worldspace default water height stays dry");
    }
}

void testOblivionLandTextureIconPath() {
    namespace fs = std::filesystem;
    using namespace odai::importer::bethesda;

    constexpr auto kFormat = EsmPluginFormat::kOblivion;
    std::vector<std::uint8_t> fileBytes = buildTes4Record({}, kFormat);

    std::vector<std::uint8_t> ltexSubrecords = buildSubrecord("EDID", stringPayload("TestMoss01"));
    const auto icon = buildSubrecord("ICON", stringPayload("Dementia\\DementiaMoss01.dds"));
    ltexSubrecords.insert(ltexSubrecords.end(), icon.begin(), icon.end());
    constexpr std::uint32_t kLandTextureFormId = 0x00000123u;
    const auto ltexRecord = buildRecord("LTEX", kLandTextureFormId, 0u, ltexSubrecords, kFormat);
    const auto ltexGroup = buildGroup("LTEX", 0, ltexRecord, kFormat);
    fileBytes.insert(fileBytes.end(), ltexGroup.begin(), ltexGroup.end());

    const fs::path esmPath = fs::temp_directory_path() / "odai_oblivion_ltex.esm";
    {
        std::ofstream out(esmPath, std::ios::binary | std::ios::trunc);
        out.write(reinterpret_cast<const char*>(fileBytes.data()),
                  static_cast<std::streamsize>(fileBytes.size()));
    }

    FalloutSceneData scene;
    std::string error;
    expectTrue(extractFalloutScene(esmPath, scene, error),
               ("Oblivion LTEX fixture extracts: " + error).c_str());
    expectTrue(scene.landTextures.size() == 1u, "The Oblivion LTEX is extracted");
    expectTrue(scene.landTextures.size() == 1u &&
                   scene.landTextures[0].formId == kLandTextureFormId,
               "The Oblivion LTEX keeps its formID");
    expectTrue(scene.landTextures.size() == 1u &&
                   scene.landTextures[0].diffuseTexturePath == "landscape\\Dementia\\DementiaMoss01.dds",
               "ICON becomes a landscape-relative diffuse path");
    expectTrue(scene.landTextures.size() == 1u && scene.landTextures[0].textureSetFormId == 0u,
               "An Oblivion LTEX names no TXST");

    fs::remove(esmPath);
}

void testFalloutRecordExtraction() {
    namespace fs = std::filesystem;
    using namespace odai::importer::bethesda;

    // --- STAT (top-level, not nested under any cell) ---
    const auto statSubrecords = [] {
        std::vector<std::uint8_t> out;
        const auto edid = buildSubrecord("EDID", stringPayload("TestRock"));
        const auto modl = buildSubrecord("MODL", stringPayload("r\\rock01.nif"));
        out.insert(out.end(), edid.begin(), edid.end());
        out.insert(out.end(), modl.begin(), modl.end());
        return out;
    }();
    constexpr std::uint32_t kStaticFormId = 0x00005000u;
    const auto statRecord = buildRecord("STAT", kStaticFormId, 0u, statSubrecords);
    const auto statGroup = buildGroup("STAT", 0, statRecord);

    // --- LAND: all-zero deltas except one bump at (row=10, col=20). ---
    std::array<std::array<std::int8_t, 33>, 33> deltas{};
    for (auto& row : deltas) {
        row.fill(0);
    }
    deltas[10][20] = 4;
    const auto vhgtPayload = buildVhgtPayload(100.0f, deltas);
    const auto vnmlPayload = buildVnmlPayload();
    std::vector<std::uint8_t> btxtPayload;
    constexpr std::uint32_t kBaseTextureFormId = 0x00008000u;
    appendPod(btxtPayload, kBaseTextureFormId);
    btxtPayload.push_back(0u);  // quadrant 0
    btxtPayload.push_back(0u);  // pad
    appendPod(btxtPayload, static_cast<std::uint16_t>(0));  // layer

    const auto vclrPayload = buildVclrPayload();

    // Two ATXT/VTXT layers, deliberately emitted with the HIGHER layer index
    // first so the parser's sort is doing real work rather than preserving
    // subrecord order by luck.
    constexpr std::uint32_t kLayerTextureFormIdHigh = 0x00004100u;
    constexpr std::uint32_t kLayerTextureFormIdLow = 0x00004200u;
    const auto buildAtxtPayload = [](std::uint32_t formId, std::uint8_t quadrant, std::uint16_t layerIndex) {
        std::vector<std::uint8_t> out;
        appendPod(out, formId);
        out.push_back(quadrant);
        out.push_back(0u);  // pad
        appendPod(out, layerIndex);
        return out;
    };
    // Opacity 1.0 at quadrant post 0, 0.25 at post 5.
    const auto buildVtxtPayload = []() {
        std::vector<std::uint8_t> out;
        appendPod(out, static_cast<std::uint16_t>(0));
        appendPod(out, static_cast<std::uint16_t>(0));
        appendPod(out, 1.0f);
        appendPod(out, static_cast<std::uint16_t>(5));
        appendPod(out, static_cast<std::uint16_t>(0));
        appendPod(out, 0.25f);
        return out;
    };

    const auto landSubrecords = [&] {
        std::vector<std::uint8_t> out;
        const auto vhgt = buildSubrecord("VHGT", vhgtPayload);
        const auto vnml = buildSubrecord("VNML", vnmlPayload);
        const auto vclr = buildSubrecord("VCLR", vclrPayload);
        const auto btxt = buildSubrecord("BTXT", btxtPayload);
        const auto atxtHigh = buildSubrecord("ATXT", buildAtxtPayload(kLayerTextureFormIdHigh, 0u, 1u));
        const auto vtxtHigh = buildSubrecord("VTXT", buildVtxtPayload());
        const auto atxtLow = buildSubrecord("ATXT", buildAtxtPayload(kLayerTextureFormIdLow, 0u, 0u));
        const auto vtxtLow = buildSubrecord("VTXT", buildVtxtPayload());
        out.insert(out.end(), vhgt.begin(), vhgt.end());
        out.insert(out.end(), vnml.begin(), vnml.end());
        out.insert(out.end(), vclr.begin(), vclr.end());
        out.insert(out.end(), btxt.begin(), btxt.end());
        out.insert(out.end(), atxtHigh.begin(), atxtHigh.end());
        out.insert(out.end(), vtxtHigh.begin(), vtxtHigh.end());
        out.insert(out.end(), atxtLow.begin(), atxtLow.end());
        out.insert(out.end(), vtxtLow.begin(), vtxtLow.end());
        return out;
    }();
    constexpr std::uint32_t kLandFormId = 0x00003000u;
    const auto landRecord = buildRecord("LAND", kLandFormId, 0u, landSubrecords);

    // --- NAVM: a 4-vertex, 2-triangle navmesh sharing one interior edge. ---
    //
    // Deliberately asymmetric: triangle 0 links its edge 1 to triangle 1, and
    // triangle 1 links its edge 2 back. A parser that assumed a fixed edge
    // ordering, or that read the neighbour block at the wrong offset, would
    // still produce two triangles -- only the adjacency would be wrong, and the
    // adjacency is the entire point of using the authored mesh.
    constexpr std::uint32_t kNavMeshFormId = 0x00005000u;
    constexpr std::uint32_t kNavDoorRefFormId = 0x00005100u;
    std::vector<std::uint8_t> navDataPayload;
    appendPod(navDataPayload, static_cast<std::uint32_t>(0x00002000u));  // the exterior CELL below
    appendPod(navDataPayload, static_cast<std::uint32_t>(4));   // vertex count
    appendPod(navDataPayload, static_cast<std::uint32_t>(2));   // triangle count
    appendPod(navDataPayload, static_cast<std::uint32_t>(0));
    appendPod(navDataPayload, static_cast<std::uint32_t>(0));
    appendPod(navDataPayload, static_cast<std::uint32_t>(0));

    std::vector<std::uint8_t> navVertexPayload;
    const float navVertices[4][3] = {
        {0.0f, 0.0f, 10.0f}, {128.0f, 0.0f, 10.0f}, {128.0f, 128.0f, 10.0f}, {0.0f, 128.0f, 10.0f}};
    for (const auto& vertex : navVertices) {
        appendPod(navVertexPayload, vertex[0]);
        appendPod(navVertexPayload, vertex[1]);
        appendPod(navVertexPayload, vertex[2]);
    }

    const auto appendNavTriangle = [](std::vector<std::uint8_t>& out,
                                      std::uint16_t v0, std::uint16_t v1, std::uint16_t v2,
                                      std::uint16_t n0, std::uint16_t n1, std::uint16_t n2,
                                      std::uint16_t flags, std::uint16_t cover) {
        appendPod(out, v0); appendPod(out, v1); appendPod(out, v2);
        appendPod(out, n0); appendPod(out, n1); appendPod(out, n2);
        appendPod(out, flags); appendPod(out, cover);
    };
    std::vector<std::uint8_t> navTrianglePayload;
    appendNavTriangle(navTrianglePayload, 0, 1, 2, 0xffffu, 1u, 0xffffu, 0x0800u, 0u);
    // Neighbour 9 is out of range for a 2-triangle mesh and must be clamped to
    // "border": a wild index is dereferenced during pathfinding.
    appendNavTriangle(navTrianglePayload, 0, 2, 3, 0xffffu, 0xffffu, 9u, 0u, 0u);

    std::vector<std::uint8_t> navPortalPayload;
    appendPod(navPortalPayload, kNavDoorRefFormId);
    appendPod(navPortalPayload, static_cast<std::uint16_t>(1));
    appendPod(navPortalPayload, static_cast<std::uint16_t>(0));

    const auto navSubrecords = [&] {
        std::vector<std::uint8_t> out;
        for (const auto& sub : {buildSubrecord("DATA", navDataPayload),
                                buildSubrecord("NVVX", navVertexPayload),
                                buildSubrecord("NVTR", navTrianglePayload),
                                buildSubrecord("NVDP", navPortalPayload)}) {
            out.insert(out.end(), sub.begin(), sub.end());
        }
        return out;
    }();
    const auto navMeshRecord = buildRecord("NAVM", kNavMeshFormId, 0u, navSubrecords);

    // --- Skyrim NAVM: the same core data packed into NVNM. ---
    constexpr std::uint32_t kSkyrimNavMeshFormId = 0x00005200u;
    std::vector<std::uint8_t> skyrimNvnmPayload;
    appendPod(skyrimNvnmPayload, static_cast<std::uint32_t>(12));  // NVER
    appendPod(skyrimNvnmPayload, static_cast<std::uint32_t>(0));   // LCTN
    appendPod(skyrimNvnmPayload, static_cast<std::uint32_t>(0));   // interior: no worldspace
    appendPod(skyrimNvnmPayload, static_cast<std::uint32_t>(0x00002000u));
    appendPod(skyrimNvnmPayload, static_cast<std::uint32_t>(4));
    skyrimNvnmPayload.insert(
        skyrimNvnmPayload.end(), navVertexPayload.begin(), navVertexPayload.end());
    appendPod(skyrimNvnmPayload, static_cast<std::uint32_t>(2));
    skyrimNvnmPayload.insert(
        skyrimNvnmPayload.end(), navTrianglePayload.begin(), navTrianglePayload.end());
    const auto skyrimNavMeshRecord = buildRecord(
        "NAVM", kSkyrimNavMeshFormId, 0u,
        buildSubrecord("NVNM", skyrimNvnmPayload));

    // --- REFR placing the static in the exterior cell. ---
    constexpr std::uint32_t kIntRefFormId = 0x00007000u;
    std::vector<std::uint8_t> refData;
    appendPod(refData, 512.0f);   // posX
    appendPod(refData, 64.0f);    // posY
    appendPod(refData, 1024.0f);  // posZ
    appendPod(refData, 0.0f);     // rotX
    appendPod(refData, 1.5707963f);  // rotY
    appendPod(refData, 0.0f);     // rotZ
    const auto refSubrecords = [&] {
        std::vector<std::uint8_t> out;
        std::vector<std::uint8_t> namePayload;
        appendPod(namePayload, kStaticFormId);
        const auto name = buildSubrecord("NAME", namePayload);
        const auto data = buildSubrecord("DATA", refData);
        std::vector<std::uint8_t> scalePayload;
        appendPod(scalePayload, 2.0f);
        const auto xscl = buildSubrecord("XSCL", scalePayload);
        std::vector<std::uint8_t> xtelPayload;
        appendPod(xtelPayload, kIntRefFormId);
        for (const float value : {10.0f, 20.0f, 30.0f, 0.0f, 0.0f, 1.25f}) {
            appendPod(xtelPayload, value);
        }
        const auto xtel = buildSubrecord("XTEL", xtelPayload);
        const auto xloc = buildSubrecord("XLOC", std::vector<std::uint8_t>{75u});
        out.insert(out.end(), name.begin(), name.end());
        out.insert(out.end(), data.begin(), data.end());
        out.insert(out.end(), xscl.begin(), xscl.end());
        out.insert(out.end(), xtel.begin(), xtel.end());
        out.insert(out.end(), xloc.begin(), xloc.end());
        return out;
    }();
    constexpr std::uint32_t kRefFormId = 0x00004000u;
    const auto refRecord = buildRecord("REFR", kRefFormId, 0u, refSubrecords);

    std::vector<std::uint8_t> markerNamePayload;
    appendPod(markerNamePayload, kStaticFormId);
    const auto markerName = buildSubrecord("NAME", markerNamePayload);
    const auto markerData = buildSubrecord("DATA", refData);
    const auto xmrk = buildSubrecord("XMRK", {});
    const auto markerFull = buildSubrecord("FULL", stringPayload("Test Marker"));
    const auto markerFlags = buildSubrecord("FNAM", std::vector<std::uint8_t>{1u});
    std::vector<std::uint8_t> markerTypePayload;
    appendPod(markerTypePayload, static_cast<std::uint16_t>(4u));
    const auto markerType = buildSubrecord("TNAM", markerTypePayload);
    std::vector<std::uint8_t> markerSubrecords;
    for (const auto* sub : {&markerName, &markerData, &xmrk, &markerFull, &markerFlags,
                            &markerType}) {
        markerSubrecords.insert(markerSubrecords.end(), sub->begin(), sub->end());
    }
    constexpr std::uint32_t kMarkerRefFormId = 0x00004001u;
    const auto markerRecord = buildRecord("REFR", kMarkerRefFormId, 0u, markerSubrecords);

    // --- Exterior CELL wrapping LAND + REFR, nested under a WRLD. ---
    constexpr std::uint32_t kExtCellFormId = 0x00002000u;
    const auto extCellSubrecords = [] {
        std::vector<std::uint8_t> out;
        const auto edid = buildSubrecord("EDID", stringPayload("TestExtCell"));
        std::vector<std::uint8_t> dataPayload{0u};  // exterior (bit 0 clear)
        const auto data = buildSubrecord("DATA", dataPayload);
        std::vector<std::uint8_t> xclcPayload;
        appendPod(xclcPayload, static_cast<std::int32_t>(5));
        appendPod(xclcPayload, static_cast<std::int32_t>(-3));
        appendPod(xclcPayload, static_cast<std::uint32_t>(0));
        const auto xclc = buildSubrecord("XCLC", xclcPayload);
        // XCLW carrying Fallout's DRY sentinel. Every one of FalloutNV.esm's
        // 30497 cells has this subrecord, so presence cannot mean "has water" --
        // 0xCF000000 is -2^31 as a float and means the cell has none.
        std::vector<std::uint8_t> xclwPayload;
        appendPod(xclwPayload, -2147483648.0f);
        const auto xclw = buildSubrecord("XCLW", xclwPayload);
        std::vector<std::uint8_t> xlcnPayload;
        appendPod(xlcnPayload, static_cast<std::uint32_t>(0x00009100u));
        const auto xlcn = buildSubrecord("XLCN", xlcnPayload);
        out.insert(out.end(), edid.begin(), edid.end());
        out.insert(out.end(), data.begin(), data.end());
        out.insert(out.end(), xclc.begin(), xclc.end());
        out.insert(out.end(), xclw.begin(), xclw.end());
        out.insert(out.end(), xlcn.begin(), xlcn.end());
        return out;
    }();
    const auto extCellRecord = buildRecord("CELL", kExtCellFormId, 0u, extCellSubrecords);

    std::vector<std::uint8_t> tempChildrenContent;
    tempChildrenContent.insert(tempChildrenContent.end(), landRecord.begin(), landRecord.end());
    tempChildrenContent.insert(tempChildrenContent.end(), navMeshRecord.begin(), navMeshRecord.end());
    tempChildrenContent.insert(
        tempChildrenContent.end(), skyrimNavMeshRecord.begin(), skyrimNavMeshRecord.end());
    tempChildrenContent.insert(tempChildrenContent.end(), refRecord.begin(), refRecord.end());
    tempChildrenContent.insert(tempChildrenContent.end(), markerRecord.begin(), markerRecord.end());
    char extCellLabel[4];
    std::memcpy(extCellLabel, &kExtCellFormId, 4);
    const auto tempChildrenGroup = buildGroup(extCellLabel, 9, tempChildrenContent);
    const auto cellChildrenGroup = buildGroup(extCellLabel, 6, tempChildrenGroup);

    std::vector<std::uint8_t> subBlockContent;
    subBlockContent.insert(subBlockContent.end(), extCellRecord.begin(), extCellRecord.end());
    subBlockContent.insert(subBlockContent.end(), cellChildrenGroup.begin(), cellChildrenGroup.end());
    const auto subBlockGroup = buildGroup("\0\0\0\0", 5, subBlockContent);
    const auto blockGroup = buildGroup("\0\0\0\0", 4, subBlockGroup);

    constexpr std::uint32_t kWorldFormId = 0x00001000u;
    const auto worldSubrecords = buildSubrecord("EDID", stringPayload("TestWorld"));
    const auto worldRecord = buildRecord("WRLD", kWorldFormId, 0u, worldSubrecords);
    char worldLabel[4];
    std::memcpy(worldLabel, &kWorldFormId, 4);
    const auto worldChildrenGroup = buildGroup(worldLabel, 1, blockGroup);

    std::vector<std::uint8_t> wrldTopContent;
    wrldTopContent.insert(wrldTopContent.end(), worldRecord.begin(), worldRecord.end());
    wrldTopContent.insert(wrldTopContent.end(), worldChildrenGroup.begin(), worldChildrenGroup.end());
    const auto wrldTopGroup = buildGroup("WRLD", 0, wrldTopContent);

    // --- Interior CELL with its own REFR, outside any WRLD. ---
    constexpr std::uint32_t kIntCellFormId = 0x00006000u;
    const auto intCellSubrecords = [] {
        std::vector<std::uint8_t> out;
        const auto edid = buildSubrecord("EDID", stringPayload("TestInteriorCell"));
        // Interior + Show Sky + Use Sky Lighting, plus a high byte that proves
        // the complete two-byte Skyrim DATA flags survive the streaming index.
        std::vector<std::uint8_t> dataPayload{0xC1u, 0x04u};
        const auto data = buildSubrecord("DATA", dataPayload);
        std::vector<std::uint8_t> xcllPayload{
            91u, 80u, 64u, 255u,
            7u, 8u, 9u, 255u,
            11u, 12u, 13u, 255u};
        appendPod(xcllPayload, 125.0f);
        appendPod(xcllPayload, 6300.0f);
        const auto xcll = buildSubrecord("XCLL", xcllPayload);
        std::vector<std::uint8_t> xlcnPayload;
        appendPod(xlcnPayload, static_cast<std::uint32_t>(0x00009101u));
        const auto xlcn = buildSubrecord("XLCN", xlcnPayload);
        out.insert(out.end(), edid.begin(), edid.end());
        out.insert(out.end(), data.begin(), data.end());
        out.insert(out.end(), xcll.begin(), xcll.end());
        out.insert(out.end(), xlcn.begin(), xlcn.end());
        return out;
    }();
    const auto intCellRecord = buildRecord("CELL", kIntCellFormId, 0u, intCellSubrecords);

    std::vector<std::uint8_t> intRefData;
    appendPod(intRefData, 10.0f);
    appendPod(intRefData, 20.0f);
    appendPod(intRefData, 30.0f);
    appendPod(intRefData, 0.0f);
    appendPod(intRefData, 0.0f);
    appendPod(intRefData, 0.0f);
    std::vector<std::uint8_t> intNamePayload;
    appendPod(intNamePayload, kStaticFormId);
    const auto intName = buildSubrecord("NAME", intNamePayload);
    const auto intData = buildSubrecord("DATA", intRefData);
    std::vector<std::uint8_t> intRefSubrecords;
    intRefSubrecords.insert(intRefSubrecords.end(), intName.begin(), intName.end());
    intRefSubrecords.insert(intRefSubrecords.end(), intData.begin(), intData.end());
    const auto intRefRecord = buildRecord("REFR", kIntRefFormId, 0u, intRefSubrecords);
    constexpr std::uint32_t kIntActorRefFormId = 0x00007001u;
    const auto intActorRefRecord =
        buildRecord("ACHR", kIntActorRefFormId, 0u, intRefSubrecords);

    char intCellLabel[4];
    std::memcpy(intCellLabel, &kIntCellFormId, 4);
    std::vector<std::uint8_t> intTemporaryChildren;
    intTemporaryChildren.insert(
        intTemporaryChildren.end(), intRefRecord.begin(), intRefRecord.end());
    intTemporaryChildren.insert(
        intTemporaryChildren.end(), intActorRefRecord.begin(), intActorRefRecord.end());
    const auto intTempChildrenGroup = buildGroup(intCellLabel, 9, intTemporaryChildren);
    const auto intCellChildrenGroup = buildGroup(intCellLabel, 6, intTempChildrenGroup);
    std::vector<std::uint8_t> intSubBlockContent;
    intSubBlockContent.insert(intSubBlockContent.end(), intCellRecord.begin(), intCellRecord.end());
    intSubBlockContent.insert(intSubBlockContent.end(), intCellChildrenGroup.begin(), intCellChildrenGroup.end());
    const auto intSubBlockGroup = buildGroup("\0\0\0\0", 3, intSubBlockContent);
    const auto intBlockGroup = buildGroup("\0\0\0\0", 2, intSubBlockGroup);
    const auto cellTopGroup = buildGroup("CELL", 0, intBlockGroup);

    std::vector<std::uint8_t> fileBytes;
    fileBytes.insert(fileBytes.end(), statGroup.begin(), statGroup.end());
    fileBytes.insert(fileBytes.end(), wrldTopGroup.begin(), wrldTopGroup.end());
    fileBytes.insert(fileBytes.end(), cellTopGroup.begin(), cellTopGroup.end());

    const fs::path esmPath = fs::temp_directory_path() / "odai_fnv_records_test.esm";
    {
        std::ofstream out(esmPath, std::ios::binary | std::ios::trunc);
        out.write(reinterpret_cast<const char*>(fileBytes.data()), static_cast<std::streamsize>(fileBytes.size()));
    }

    FalloutSceneData scene;
    std::string error;
    expectTrue(extractFalloutScene(esmPath, scene, error), ("Fallout scene extraction succeeds: " + error).c_str());

    expectTrue(scene.statics.size() == 1u && scene.statics[0].formId == kStaticFormId &&
               scene.statics[0].editorId == "TestRock" && scene.statics[0].modelPath == "r\\rock01.nif",
               "STAT record extraction round-trips editor id and model path");

    expectTrue(scene.worldspaces.size() == 1u && scene.worldspaces[0].formId == kWorldFormId &&
               scene.worldspaces[0].editorId == "TestWorld",
               "WRLD record extraction round-trips");

    expectTrue(scene.cells.size() == 2u, "Both exterior and interior CELL records are extracted");
    const FalloutCellRecord* extCell = nullptr;
    const FalloutCellRecord* intCell = nullptr;
    for (const auto& cell : scene.cells) {
        if (cell.formId == kExtCellFormId) extCell = &cell;
        if (cell.formId == kIntCellFormId) intCell = &cell;
    }
    expectTrue(extCell != nullptr && !extCell->isInterior && extCell->worldspaceFormId == kWorldFormId &&
               extCell->hasGridCoords && extCell->gridX == 5 && extCell->gridZ == -3,
               "Exterior cell attributes (worldspace, grid coords, interior flag) round-trip");
    expectTrue(extCell != nullptr && extCell->locationFormId == 0x00009100u,
               "Exterior CELL XLCN location ownership round-trips");
    expectTrue(intCell != nullptr && intCell->isInterior && intCell->worldspaceFormId == 0u,
               "Interior cell is flagged interior and attributed to no worldspace");
    expectTrue(intCell != nullptr && intCell->locationFormId == 0x00009101u,
               "Interior CELL XLCN location ownership round-trips");
    const auto actorOwner = scene.cellIndexByReferenceFormId.find(kIntActorRefFormId);
    expectTrue(
        actorOwner != scene.cellIndexByReferenceFormId.end() &&
            actorOwner->second < scene.cells.size() &&
            scene.cells[actorOwner->second].formId == kIntCellFormId,
        "ACHR ownership is indexed so interior actor population can be filtered by cell");
    expectTrue(intCell != nullptr && intCell->cellFlags == 0x04C1u,
               "CELL DATA flags, including show-sky/use-sky-lighting and the high byte, round-trip");
    if (intCell != nullptr) {
        expectTrue(intCell->hasLighting, "Interior XCLL is retained");
        expectNear(intCell->ambientColor[0], 91.0f / 255.0f, 1e-6f,
                   "XCLL ambient round-trips in authored sRGB");
        expectNear(intCell->directionalColor[2], 9.0f / 255.0f, 1e-6f,
                   "XCLL directional round-trips in authored sRGB");
        expectNear(intCell->fogColor[1], 12.0f / 255.0f, 1e-6f,
                   "XCLL fog colour round-trips in authored sRGB");
        expectNear(intCell->fogNear, 125.0f, 1e-6f, "XCLL fog-near round-trips");
        expectNear(intCell->fogFar, 6300.0f, 1e-6f, "XCLL fog-far round-trips");
    }
    // The fixture's XCLW is present and holds the dry sentinel. A reader that
    // tests presence rather than value floods every cell in the game.
    expectTrue(extCell != nullptr && !extCell->hasWater,
               "XCLW's dry sentinel is rejected rather than read as a water height");

    expectTrue(extCell != nullptr && extCell->references.size() == 2u,
               "Exterior cell owns both REFRs placed inside its group hierarchy");
    if (extCell != nullptr && extCell->references.size() == 2u) {
        const auto refIt = std::find_if(
            extCell->references.begin(), extCell->references.end(),
            [](const FalloutPlacedReference& ref) { return ref.formId == kRefFormId; });
        expectTrue(refIt != extCell->references.end(), "Teleport reference remains indexed");
        if (refIt != extCell->references.end()) {
            const FalloutPlacedReference& ref = *refIt;
            expectTrue(ref.baseFormId == kStaticFormId, "REFR base formID (NAME) round-trips");
            expectTrue(
                ref.position[0] == 512.0f && ref.position[1] == 64.0f && ref.position[2] == 1024.0f,
                "REFR position round-trips");
            expectNear(ref.rotationRadians[1], 1.5707963f, 1e-5f, "REFR rotation round-trips");
            expectNear(ref.scale, 2.0f, 1e-6f, "REFR explicit XSCL scale round-trips");
            expectTrue(ref.hasTeleport && ref.teleportTargetRefFormId == kIntRefFormId,
                       "XTEL destination reference round-trips");
            expectNear(ref.teleportRotationRadians[2], 1.25f, 1e-6f,
                       "XTEL arrival yaw round-trips");
            expectTrue(ref.isLocked && ref.lockLevel == 75u,
                       "XLOC lock state round-trips");
        }
        const auto markerIt = std::find_if(
            extCell->references.begin(), extCell->references.end(),
            [](const FalloutPlacedReference& placed) {
                return placed.formId == kMarkerRefFormId;
            });
        expectTrue(markerIt != extCell->references.end() && markerIt->isMapMarker &&
                       markerIt->mapMarkerName == "Test Marker" &&
                       markerIt->mapMarkerFlags == 1u && markerIt->mapMarkerType == 4u,
                   "XMRK name, visibility flags, and type round-trip");
    }
    expectTrue(intCell != nullptr && intCell->references.size() == 1u &&
               intCell->references.front().scale == 1.0f,
               "Interior REFR without XSCL defaults to scale 1.0");

    expectTrue(extCell != nullptr && extCell->land != nullptr, "Exterior cell owns its LAND record");
    if (extCell != nullptr && extCell->land != nullptr) {
        const FalloutLandRecord& land = *extCell->land;
        expectTrue(land.quadrantBaseTextureFormId[0] == kBaseTextureFormId,
                   "LAND BTXT base texture formID round-trips for quadrant 0");

        // VCLR decodes unsigned to [0,1] — 255/128/64, not the signed mapping
        // VNML uses. Checking all three channels on a post other than the first
        // catches a channel swap and a wrong stride, both of which leave post 0
        // looking correct.
        expectTrue(land.hasColors, "LAND VCLR sets hasColors");
        bool vclrMatches = land.hasColors;
        for (int i = 0; i < kLandVertexCount && vclrMatches; ++i) {
            vclrMatches =
                std::fabs(land.colors[(i * 3) + 0] - 1.0f) < 1e-4f &&
                std::fabs(land.colors[(i * 3) + 1] - (128.0f / 255.0f)) < 1e-4f &&
                std::fabs(land.colors[(i * 3) + 2] - (64.0f / 255.0f)) < 1e-4f;
        }
        expectTrue(vclrMatches, "LAND VCLR decodes to unsigned [0,1] RGB at every post");

        // --- NAVM ---
        expectTrue(extCell->navMeshes.size() == 2, "exterior cell owns Fallout and Skyrim NAVM records");
        if (extCell->navMeshes.size() == 2) {
            const FalloutNavMeshRecord& navMesh = extCell->navMeshes.front();
            expectTrue(navMesh.vertices.size() == 12u, "NAVM decodes 4 vertices (3 floats each)");
            expectTrue(navMesh.triangles.size() == 2u, "NAVM decodes 2 triangles");
            if (navMesh.vertices.size() == 12u) {
                expectTrue(std::fabs(navMesh.vertices[3] - 128.0f) < 1e-4f &&
                           std::fabs(navMesh.vertices[5] - 10.0f) < 1e-4f,
                           "NAVM vertices keep Bethesda-space xyz order");
            }
            if (navMesh.triangles.size() == 2u) {
                const FalloutNavMeshTriangle& first = navMesh.triangles[0];
                expectTrue(first.vertex[0] == 0 && first.vertex[1] == 1 && first.vertex[2] == 2,
                           "NAVM triangle vertex indices round-trip");
                expectTrue(first.neighbour[0] == kNavMeshNoNeighbour && first.neighbour[1] == 1 &&
                               first.neighbour[2] == kNavMeshNoNeighbour,
                           "NAVM adjacency is read per edge, not reordered");
                expectTrue(first.flags == 0x0800u, "NAVM triangle flags round-trip");
                expectTrue(navMesh.triangles[1].neighbour[2] == kNavMeshNoNeighbour,
                           "NAVM neighbour index past the triangle count clamps to border");
            }
            expectTrue(navMesh.doorPortals.size() == 1 &&
                           navMesh.doorPortals[0].doorRefFormId == kNavDoorRefFormId &&
                           navMesh.doorPortals[0].triangleIndex == 1u,
                       "NAVM door portal names its door reference and triangle");

            const FalloutNavMeshRecord& skyrimNavMesh = extCell->navMeshes[1];
            expectTrue(skyrimNavMesh.formId == kSkyrimNavMeshFormId &&
                           skyrimNavMesh.cellFormId == kExtCellFormId,
                       "Skyrim NVNM keeps its mesh and owning-cell formIDs");
            expectTrue(skyrimNavMesh.vertices == navMesh.vertices &&
                           skyrimNavMesh.triangles.size() == navMesh.triangles.size(),
                       "Skyrim NVNM decodes the same vertex and triangle core");
            expectTrue(skyrimNavMesh.triangles[0].neighbour[1] == 1u &&
                           skyrimNavMesh.triangles[1].neighbour[2] == kNavMeshNoNeighbour,
                       "Skyrim NVNM adjacency is decoded and invalid links clamp to borders");
        }

        // ATXT/VTXT: two layers, emitted high-index-first, so a correct parse
        // reorders them and pairs each VTXT with the ATXT that preceded it.
        expectTrue(land.textureLayers.size() == 2, "LAND parses both ATXT layers");
        if (land.textureLayers.size() == 2) {
            expectTrue(land.textureLayers[0].layerIndex == 0u &&
                       land.textureLayers[0].textureFormId == kLayerTextureFormIdLow,
                       "ATXT layers sort by layer index, not subrecord order");
            expectTrue(land.textureLayers[1].layerIndex == 1u &&
                       land.textureLayers[1].textureFormId == kLayerTextureFormIdHigh,
                       "the higher ATXT layer index sorts last");
            expectTrue(land.textureLayers[0].quadrant == 0u, "ATXT quadrant round-trips");
            bool opacityMatches = true;
            for (const auto& layer : land.textureLayers) {
                opacityMatches = opacityMatches &&
                    std::fabs(layer.opacity[0] - 1.0f) < 1e-4f &&
                    std::fabs(layer.opacity[5] - 0.25f) < 1e-4f &&
                    // Every post VTXT did not mention stays fully transparent.
                    std::fabs(layer.opacity[1]) < 1e-4f &&
                    std::fabs(layer.opacity[kLandQuadrantVertexCount - 1]) < 1e-4f;
            }
            expectTrue(opacityMatches, "VTXT opacity lands on the posts it names and nowhere else");
        }

        // Fixture is a base offset of 100 with a single +4 delta at row 10,
        // col 20. kLandHeightScale multiplies the accumulated total including
        // the offset, so the flat posts are 100*8 = 800 and the raised ones
        // are (100+4)*8 = 832 — NOT 100 and 100+4*8, which is what this
        // expected while the decoder scaled only the deltas. That error put
        // every object in the game a median of 7566 units above its terrain.
        constexpr float kFlatHeight = 100.0f * kLandHeightScale;
        constexpr float kRaisedHeight = 104.0f * kLandHeightScale;
        bool heightsMatchExpected = true;
        for (int row = 0; row < kLandGridSize && heightsMatchExpected; ++row) {
            for (int col = 0; col < kLandGridSize; ++col) {
                const float expected = (row == 10 && col >= 20) ? kRaisedHeight : kFlatHeight;
                if (std::fabs(land.heights[(row * kLandGridSize) + col] - expected) > 1e-3f) {
                    heightsMatchExpected = false;
                    break;
                }
            }
        }
        expectTrue(heightsMatchExpected,
                   "VHGT height decode: a single mid-row delta only raises that row from its column onward, "
                   "leaving every other post at the base offset, with the scale applied to the total");
        expectTrue(land.hasNormals && land.normals[2] > 0.99f,
                   "VNML normal decode produces a normalized up-facing normal for straight-up input");
    }

    // Same fixture, checked through the streaming index rather than a full pass.
    testFalloutCellIndexMatchesFullExtraction(esmPath);

    fs::remove(esmPath);
}

void testSkyrimRegionAndSoundRecords() {
    using namespace odai::importer::bethesda;
    namespace fs = std::filesystem;

    constexpr std::uint32_t kWorld = 0x00001000u;
    constexpr std::uint32_t kRegion = 0x00002000u;
    constexpr std::uint32_t kDescriptor = 0x00003000u;
    constexpr std::uint32_t kOutput = 0x00004000u;
    constexpr std::uint32_t kSoundBase = 0x00005000u;

    std::vector<std::uint8_t> regionBody;
    for (const auto& subrecord : {
             buildSubrecord("EDID", stringPayload("TestForestRegion")),
             [&] { std::vector<std::uint8_t> data; appendPod(data, kWorld);
                   return buildSubrecord("WNAM", data); }(),
             buildSubrecord("RPLI", {}),
             [&] { std::vector<std::uint8_t> data;
                   for (const float value : {0.0f, 0.0f, 4096.0f, 0.0f, 0.0f, 4096.0f}) {
                       appendPod(data, value);
                   }
                   return buildSubrecord("RPLD", data); }(),
             [&] { std::vector<std::uint8_t> data; appendPod(data, 7u);
                   return buildSubrecord("RDAT", data); }(),
             [&] { std::vector<std::uint8_t> data;
                   appendPod(data, kDescriptor);
                   appendPod(data, 0x0Bu);  // pleasant, cloudy, snow
                   appendPod(data, 75u);
                   return buildSubrecord("RDSA", data); }()}) {
        regionBody.insert(regionBody.end(), subrecord.begin(), subrecord.end());
    }

    std::vector<std::uint8_t> outputData(20u, 0u);
    const float minDistance = 150.0f;
    const float maxDistance = 4000.0f;
    std::memcpy(outputData.data() + 4u, &minDistance, sizeof(float));
    std::memcpy(outputData.data() + 8u, &maxDistance, sizeof(float));

    std::vector<std::uint8_t> descriptorBody;
    for (const auto& subrecord : {
             buildSubrecord("EDID", stringPayload("TestRiverLoop")),
             buildSubrecord("ANAM", stringPayload("fx\\amb\\river_a.wav")),
             buildSubrecord("ANAM", stringPayload("fx\\amb\\river_b.wav")),
             [&] { std::vector<std::uint8_t> data; appendPod(data, kOutput);
                   return buildSubrecord("ONAM", data); }(),
             [&] { std::vector<std::uint8_t> data; appendPod(data, 0x00800000u);
                   return buildSubrecord("BNAM", data); }()}) {
        descriptorBody.insert(descriptorBody.end(), subrecord.begin(), subrecord.end());
    }
    std::vector<std::uint8_t> baseData;
    appendPod(baseData, kDescriptor);

    std::vector<std::uint8_t> bytes = buildTes4Record({}, EsmPluginFormat::kFallout3);
    const auto appendTop = [&](const char* type, const std::vector<std::uint8_t>& record) {
        const auto group = buildGroup(type, 0, record);
        bytes.insert(bytes.end(), group.begin(), group.end());
    };
    appendTop("REGN", buildRecord("REGN", kRegion, 0u, regionBody));
    appendTop("SOPM", buildRecord(
        "SOPM", kOutput, 0u, buildSubrecord("ANAM", outputData)));
    appendTop("SNDR", buildRecord("SNDR", kDescriptor, 0u, descriptorBody));
    appendTop("SOUN", buildRecord(
        "SOUN", kSoundBase, 0u, buildSubrecord("SDSC", baseData)));

    const fs::path path = fs::temp_directory_path() / "odai_skyrim_ambient_records.esm";
    {
        std::ofstream file(path, std::ios::binary | std::ios::trunc);
        file.write(reinterpret_cast<const char*>(bytes.data()),
                   static_cast<std::streamsize>(bytes.size()));
    }
    FalloutSceneData scene;
    std::string error;
    expectTrue(extractFalloutScene(path, scene, error),
               ("Skyrim ambient records extract: " + error).c_str());
    expectTrue(scene.regions.size() == 1u && scene.regions[0].worldspaceFormId == kWorld,
               "REGN keeps its worldspace identity");
    expectTrue(scene.regions.size() == 1u && scene.regions[0].polygons.size() == 1u &&
                   scene.regions[0].polygons[0].points.size() == 6u,
               "REGN RPLI/RPLD polygon points extract in authored order");
    expectTrue(scene.regions.size() == 1u && scene.regions[0].sounds.size() == 1u &&
                   scene.regions[0].sounds[0].descriptorFormId == kDescriptor &&
                   scene.regions[0].sounds[0].weatherFlags == 0x0Bu &&
                   scene.regions[0].sounds[0].chance == 75.0f,
               "REGN RDSA preserves descriptor, weather flags, and integer chance");
    expectTrue(scene.soundDescriptors.size() == 1u &&
                   scene.soundDescriptors[0].filePaths.size() == 2u &&
                   scene.soundDescriptors[0].looping &&
                   scene.soundDescriptors[0].outputModelFormId == kOutput,
               "SNDR preserves variants, looping state, and output model");
    expectTrue(scene.soundOutputModels.size() == 1u &&
                   scene.soundOutputModels[0].minDistance == minDistance &&
                   scene.soundOutputModels[0].maxDistance == maxDistance,
               "SOPM preserves authored attenuation distances");
    expectTrue(scene.soundBases.size() == 1u &&
                   scene.soundBases[0].descriptorFormId == kDescriptor,
               "SOUN.SDSC resolves to its descriptor");
    fs::remove(path);
}

void testWorldspaceEntranceUsesPairedDoorArrival() {
    namespace fs = std::filesystem;
    using namespace odai::importer::bethesda;

    constexpr std::uint32_t kParentWorld = 0x1000u;
    constexpr std::uint32_t kChildWorld = 0x1100u;
    constexpr std::uint32_t kParentCell = 0x2000u;
    constexpr std::uint32_t kChildCell = 0x2100u;
    constexpr std::uint32_t kOuterDoor = 0x3000u;
    constexpr std::uint32_t kInnerDoor = 0x3100u;
    constexpr std::uint32_t kDisabledOuterDoor = 0x3200u;
    constexpr std::uint32_t kDisabledInnerDoor = 0x3300u;
    constexpr std::uint32_t kDoorBase = 0x4000u;

    const auto doorRecord = [=](std::uint32_t formId, std::uint32_t target,
                               const std::array<float, 6>& arrival,
                               std::uint32_t recordFlags = 0u) {
        std::vector<std::uint8_t> body;
        std::vector<std::uint8_t> name;
        appendPod(name, kDoorBase);
        const auto nameSubrecord = buildSubrecord("NAME", name);
        body.insert(body.end(), nameSubrecord.begin(), nameSubrecord.end());
        std::vector<std::uint8_t> data;
        for (const float value : {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f}) {
            appendPod(data, value);
        }
        const auto dataSubrecord = buildSubrecord("DATA", data);
        body.insert(body.end(), dataSubrecord.begin(), dataSubrecord.end());
        std::vector<std::uint8_t> xtel;
        appendPod(xtel, target);
        for (const float value : arrival) appendPod(xtel, value);
        const auto xtelSubrecord = buildSubrecord("XTEL", xtel);
        body.insert(body.end(), xtelSubrecord.begin(), xtelSubrecord.end());
        return buildRecord("REFR", formId, recordFlags, body);
    };
    const auto worldWithDoor = [&](std::uint32_t worldFormId, const char* editorId,
                                   std::uint32_t cellFormId, std::int32_t gridX,
                                   std::int32_t gridZ,
                                   const std::vector<std::uint8_t>& doors) {
        const auto worldRecord = buildRecord(
            "WRLD", worldFormId, 0u,
            buildSubrecord("EDID", stringPayload(editorId)));

        std::vector<std::uint8_t> cellBody;
        const auto data = buildSubrecord("DATA", std::vector<std::uint8_t>{0u});
        cellBody.insert(cellBody.end(), data.begin(), data.end());
        std::vector<std::uint8_t> xclc;
        appendPod(xclc, gridX);
        appendPod(xclc, gridZ);
        appendPod(xclc, 0u);
        const auto xclcSubrecord = buildSubrecord("XCLC", xclc);
        cellBody.insert(cellBody.end(), xclcSubrecord.begin(), xclcSubrecord.end());
        const auto cellRecord = buildRecord("CELL", cellFormId, 0u, cellBody);

        char cellLabel[4];
        std::memcpy(cellLabel, &cellFormId, sizeof(cellLabel));
        const auto temporaryChildren = buildGroup(cellLabel, 9u, doors);
        const auto cellChildren = buildGroup(cellLabel, 6u, temporaryChildren);
        std::vector<std::uint8_t> subBlockContent = cellRecord;
        subBlockContent.insert(
            subBlockContent.end(), cellChildren.begin(), cellChildren.end());
        const auto subBlock = buildGroup("\0\0\0\0", 5u, subBlockContent);
        const auto block = buildGroup("\0\0\0\0", 4u, subBlock);

        char worldLabel[4];
        std::memcpy(worldLabel, &worldFormId, sizeof(worldLabel));
        const auto children = buildGroup(worldLabel, 1u, block);
        std::vector<std::uint8_t> result = worldRecord;
        result.insert(result.end(), children.begin(), children.end());
        return result;
    };

    const std::array<float, 6> insideArrival{
        100.0f, 200.0f, 300.0f, 0.0f, 0.0f, 0.5f};
    const std::array<float, 6> outsideArrival{
        -100.0f, -200.0f, 30.0f, 0.0f, 0.0f, -0.25f};
    const std::array<float, 6> disabledArrival{
        900.0f, 800.0f, 700.0f, 0.0f, 0.0f, 1.5f};
    std::vector<std::uint8_t> parentDoors = doorRecord(
        kDisabledOuterDoor, kDisabledInnerDoor, disabledArrival, 0x00000800u);
    const std::vector<std::uint8_t> enabledOuter = doorRecord(
        kOuterDoor, kInnerDoor, insideArrival);
    parentDoors.insert(parentDoors.end(), enabledOuter.begin(), enabledOuter.end());
    std::vector<std::uint8_t> childDoors = doorRecord(
        kDisabledInnerDoor, kDisabledOuterDoor, outsideArrival, 0x00000800u);
    const std::vector<std::uint8_t> enabledInner = doorRecord(
        kInnerDoor, kOuterDoor, outsideArrival);
    childDoors.insert(childDoors.end(), enabledInner.begin(), enabledInner.end());
    const auto parent = worldWithDoor(
        kParentWorld, "Tamriel", kParentCell, 1, 2, parentDoors);
    const auto child = worldWithDoor(
        kChildWorld, "RiftenWorld", kChildCell, 42, -24, childDoors);

    std::vector<std::uint8_t> file = buildTes4Record({}, EsmPluginFormat::kFallout3);
    std::vector<std::uint8_t> worlds = parent;
    worlds.insert(worlds.end(), child.begin(), child.end());
    const auto worldGroup = buildGroup("WRLD", 0u, worlds);
    file.insert(file.end(), worldGroup.begin(), worldGroup.end());

    const fs::path dataDirectory =
        fs::temp_directory_path() / "odai_worldspace_entrance_test";
    std::error_code cleanupError;
    fs::remove_all(dataDirectory, cleanupError);
    fs::create_directories(dataDirectory, cleanupError);
    const fs::path plugin = dataDirectory / "Synthetic.esm";
    {
        std::ofstream out(plugin, std::ios::binary | std::ios::trunc);
        out.write(reinterpret_cast<const char*>(file.data()),
                  static_cast<std::streamsize>(file.size()));
    }

    FalloutCellIndex index;
    FalloutWorldTables tables;
    std::string error;
    expectTrue(
        buildFalloutCellIndex(plugin, index, error),
        "synthetic worldspace cell index builds");
    expectTrue(
        buildFalloutWorldTables(plugin, tables, error),
        "synthetic worldspace tables build");
    FalloutWorldspaceEntrance entrance;
    expectTrue(
        findFalloutWorldspaceEntrance(
            index, tables, plugin, "Tamriel", "RiftenWorld", entrance, error),
        "paired exterior doors resolve the authored RiftenWorld arrival");
    expectNear(entrance.arrivalPosition[0], 100.0f, 1.0e-4f,
               "paired door keeps authored arrival X");
    expectNear(entrance.arrivalPosition[1], 200.0f, 1.0e-4f,
               "paired door keeps authored arrival Y");
    expectNear(entrance.arrivalPosition[2], 300.0f, 1.0e-4f,
               "paired door keeps authored arrival height");
    expectNear(entrance.arrivalRotationRadians[2], 0.5f, 1.0e-4f,
               "paired door keeps authored arrival yaw");
    expectTrue(
        entrance.parentDoorFormId == kOuterDoor &&
            entrance.childDoorFormId == kInnerDoor,
        "paired door resolver reports both authored references");
    fs::remove_all(dataDirectory, cleanupError);
}

void testInitialEnableParentState() {
    using namespace odai::importer::bethesda;
    FalloutCellIndex index;
    for (std::uint32_t id = 1u; id <= 6u; ++id) index.cellIndexByReferenceFormId[id] = 0u;
    index.referenceEnableStates[1u] = {0u, false, true, false};
    index.referenceEnableStates[2u] = {1u, false, false, false};
    index.referenceEnableStates[3u] = {1u, true, false, false};
    index.referenceEnableStates[4u] = {3u, false, false, false};
    expectTrue(!initialReferenceEnabled(index, 2u), "disabled cross-cell marker hides siege debris");
    expectTrue(initialReferenceEnabled(index, 3u), "opposite parent enables intact scenery");
    expectTrue(initialReferenceEnabled(index, 4u), "enable chains follow the resolved parent");
    expectTrue(initialReferenceEnabled(index, 6u), "ordinary references remain enabled");
    index.referenceEnableStates[5u] = {5u, true, false, false};
    expectTrue(!initialReferenceEnabled(index, 5u), "cyclic enable parents fail closed");
}

void testPersistentExteriorDummyGrid() {
    using namespace odai::importer::bethesda;
    const auto path = std::filesystem::temp_directory_path() / "odai_persistent_grid_test.esm";
    std::vector<std::uint8_t> body = buildSubrecord("DATA", {0u});
    std::vector<std::uint8_t> grid(12u, 0u);
    const auto xclc = buildSubrecord("XCLC", grid);
    body.insert(body.end(), xclc.begin(), xclc.end());
    auto bytes = buildRecord("TES4", 0u, 0u, {});
    for (const auto& record : {
             buildRecord("CELL", 1u, 0x400u, body),
             buildRecord("CELL", 2u, 0u, body)}) {
        bytes.insert(bytes.end(), record.begin(), record.end());
    }
    {
        std::ofstream file(path, std::ios::binary);
        file.write(reinterpret_cast<const char*>(bytes.data()), bytes.size());
    }
    FalloutSceneData scene;
    FalloutCellIndex index;
    std::string error;
    expectTrue(extractFalloutScene(path, scene, error), "extract persistent dummy-grid fixture");
    expectTrue(buildFalloutCellIndex(path, index, error), "index persistent dummy-grid fixture");
    expectTrue(scene.cells.size() == 2u && !scene.cells[0].hasGridCoords &&
                   scene.cells[1].hasGridCoords,
               "persistent dummy XCLC is distinct from genuine exterior (0,0)");
    expectTrue(index.cells.size() == 2u && !index.cells[0].hasGridCoords &&
                   index.cells[1].hasGridCoords,
               "streaming index preserves persistent-cell identity");
    std::error_code ignored;
    std::filesystem::remove(path, ignored);
}

void testAuthoredWaterRecords() {
    using namespace odai::importer::bethesda;
    namespace fs = std::filesystem;
    std::vector<std::uint8_t> visual(228u, 0u);
    const float farPlane = 80.0f;
    std::memcpy(visual.data() + 36u, &farPlane, 4u);
    visual[40] = 38; visual[41] = 53; visual[42] = 39;
    std::vector<std::uint8_t> body;
    for (const auto& sub : {buildSubrecord("EDID", stringPayload("SyntheticWater")),
                           buildSubrecord("ANAM", {30u}),
                           buildSubrecord("DNAM", visual),
                           buildSubrecord("NAM2", stringPayload("textures\\water\\test.dds"))})
        body.insert(body.end(), sub.begin(), sub.end());
    auto bytes = buildTes4Record({}, EsmPluginFormat::kFallout3);
    const auto group = buildGroup("WATR", 0, buildRecord("WATR", 18u, 0u, body));
    bytes.insert(bytes.end(), group.begin(), group.end());
    std::vector<std::uint8_t> waterIdBytes; appendPod(waterIdBytes, 18u);
    auto worldBody = buildSubrecord("NAM2", waterIdBytes);
    const auto flags = buildSubrecord("PNAM", {0x77u, 0u});
    worldBody.insert(worldBody.end(), flags.begin(), flags.end());
    const auto worldGroup = buildGroup("WRLD", 0, buildRecord("WRLD", 2u, 0u, worldBody));
    bytes.insert(bytes.end(), worldGroup.begin(), worldGroup.end());
    const auto cellGroup = buildGroup("CELL", 0, buildRecord("CELL", 3u, 0u,
        buildSubrecord("XCWT", waterIdBytes)));
    bytes.insert(bytes.end(), cellGroup.begin(), cellGroup.end());
    const auto path = fs::temp_directory_path() / "odai_synthetic_water.esm";
    { std::ofstream file(path, std::ios::binary); file.write(
        reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size())); }
    FalloutSceneData scene;
    std::string error;
    expectTrue(extractFalloutScene(path, scene, error), "WATR fixture extracts");
    expectTrue(scene.worldspaces.size() == 1u && scene.worldspaces[0].waterFormId == 18u &&
                   scene.worldspaces[0].parentFlags == 0x77u,
               "WRLD parses NAM2 water and PNAM flags separately");
    expectTrue(scene.cells.size() == 1u && scene.cells[0].waterFormId == 18u,
               "CELL parses XCWT water override");
    FalloutCellIndex index;
    expectTrue(buildFalloutCellIndex(path, index, error) && index.cells.size() == 1u &&
                   index.cells[0].waterFormId == 18u,
               "Streaming index retains XCWT");
    expectTrue(scene.waters.size() == 1u, "WATR top-level group is admitted");
    if (!scene.waters.empty()) {
        const auto& water = scene.waters.front();
        expectTrue(water.hasVisualData && water.visual[9] == 80.0f && water.opacity == 30 &&
                   water.colors[0] == 0x273526u && !water.normalTextures[0].empty(),
                   "WATR preserves packed colours, fog, opacity and noise assets");
        FalloutWorldTables tables;
        tables.watersByFormId.emplace(18u, water);
        auto alternate = water; alternate.formId = 19u;
        tables.watersByFormId.emplace(19u, alternate);
        FalloutWorldspaceRecord parent{1u, "Parent"}; parent.waterFormId = 18u;
        FalloutWorldspaceRecord child{2u, "Child"}; child.parentWorldspaceFormId = 1u;
        child.waterFormId = 19u;
        tables.worldspaceDefaultsByFormId.emplace(1u, parent);
        tables.worldspaceDefaultsByFormId.emplace(2u, child);
        FalloutCellRecord cell; cell.worldspaceFormId = 2u;
        expectTrue(tables.findWaterForCell(cell)->formId == 19u, "City selects its own NAM2 water");
        tables.worldspaceDefaultsByFormId.at(2u).parentFlags = 8u;
        expectTrue(tables.findWaterForCell(cell)->formId == 18u, "PNAM use-water selects parent");
        cell.waterFormId = 19u;
        expectTrue(tables.findWaterForCell(cell)->formId == 19u, "CELL XCWT overrides world water");
    }
    fs::remove(path);
}

void testOblivionWaterRecords() {
    using namespace odai::importer::bethesda;
    for (const auto size : {62u, 102u}) {
        std::vector<std::uint8_t> data(size, 0);
        const auto value = [&](std::size_t offset, float f) {
            std::memcpy(data.data() + offset, &f, sizeof(f));
        };
        value(16, 15); value(20, 0.9f); value(24, 0.15f);
        value(36, -8192); value(40, 1024);
        data[44] = 2; data[45] = 21; data[46] = 30;
        data[48] = 32; data[49] = 46; data[50] = 53;
        data[52] = 31; data[53] = 68; data[54] = 75;
        std::vector<std::uint8_t> body;
        for (const auto& sub : {buildSubrecord("EDID", stringPayload("TES4Water")),
             buildSubrecord("DATA", data), buildSubrecord("FNAM", {2u}),
             buildSubrecord("ANAM", {100u}),
             buildSubrecord("TNAM", stringPayload("water\\surface.dds"))})
            body.insert(body.end(), sub.begin(), sub.end());
        auto bytes = buildTes4Record({}, EsmPluginFormat::kOblivion);
        const auto group = buildGroup("WATR", 0,
            buildRecord("WATR", 24u, 0u, body, EsmPluginFormat::kOblivion),
            EsmPluginFormat::kOblivion);
        bytes.insert(bytes.end(), group.begin(), group.end());
        const auto path = std::filesystem::temp_directory_path() / "odai_tes4_water.esm";
        { std::ofstream file(path, std::ios::binary); file.write(
            reinterpret_cast<const char*>(bytes.data()), bytes.size()); }
        FalloutSceneData scene;
        std::string error;
        expectTrue(extractFalloutScene(path, scene, error) && scene.waters.size() == 1,
            "TES4 WATR DATA extracts with optional simulator tail");
        if (!scene.waters.empty()) {
            const auto& water = scene.waters.front();
            expectTrue(water.hasVisualData && water.colors[0] == 0x001e1502u &&
                water.colors[1] == 0x00352e20u && water.colors[2] == 0x004b441fu,
                "TES4 colors use DATA offsets rather than Skyrim DNAM offsets");
            expectTrue(water.visual[8] == -8192 && water.visual[9] == 1024 &&
                water.visual[6] == 0.15f && water.visual[49] == 0.9f && water.opacity == 100,
                "TES4 fog, Fresnel, reflectivity and opacity reach engine optics");
            expectTrue(water.normalTextures[0].empty(), "TES4 TNAM is not misbound as a normal map");
            FalloutWorldTables tables;
            tables.watersByFormId.emplace(24u, water);
            FalloutCellRecord cell;
            cell.hasGridCoords = true;
            cell.hasWater = true;
            cell.waterHeight = 0;
            cell.waterFormId = 24;
            const auto assetRoot = std::filesystem::temp_directory_path() / "odai_tes4_water_assets";
            std::filesystem::create_directories(assetRoot);
            FalloutAssetSource assets;
            expectTrue(assets.open(assetRoot), "open TES4 water-only asset root");
            CellSceneBuilder builder(assets, tables);
            builder.addCellWater(cell);
            const auto& built = builder.scene();
            expectTrue(built.meshes.empty() && built.waterPatches.size() == 1 &&
                built.waterPatches[0].appearance.shallow[3] == 1 &&
                built.waterPatches[0].appearance.optics[0] == -8192 &&
                built.waterPatches[0].appearance.reflection[3] == 0.15f,
                "water-only guard uses the same authored optics without emitting terrain");
            std::filesystem::remove_all(assetRoot);
        }
        std::filesystem::remove(path);
    }
}

void testWorldspaceLodAncestryIsOrderedAndCycleSafe() {
    using namespace odai::importer::bethesda;

    FalloutWorldTables tables;
    tables.worldspaceDefaultsByFormId.emplace(
        1u, FalloutWorldspaceRecord{1u, "Tamriel"});
    FalloutWorldspaceRecord whiterun{2u, "WhiterunWorld"};
    whiterun.parentWorldspaceFormId = 1u;
    tables.worldspaceDefaultsByFormId.emplace(2u, whiterun);
    FalloutWorldspaceRecord district{3u, "WhiterunDistrict"};
    district.parentWorldspaceFormId = 2u;
    tables.worldspaceDefaultsByFormId.emplace(3u, district);

    expectTrue(
        worldspaceEditorIdAncestry(tables, 3u) ==
            std::vector<std::string>{"WhiterunDistrict", "WhiterunWorld", "Tamriel"},
        "LOD ancestry searches the selected child before its nearest parents");
    expectTrue(worldspaceEditorIdAncestry(tables, 99u).empty(),
               "a missing worldspace has no LOD owner candidates");

    tables.worldspaceDefaultsByFormId.at(1u).parentWorldspaceFormId = 3u;
    expectTrue(worldspaceEditorIdAncestry(tables, 3u).size() == 3u,
               "a cyclic WNAM chain terminates after each unique worldspace");

    const auto candidates = worldspaceEditorIdAncestry(tables, 3u);
    const auto firstOwner = [&](const std::vector<std::string>& available) {
        const auto found = std::find_first_of(
            candidates.begin(), candidates.end(), available.begin(), available.end());
        return found == candidates.end() ? std::string{} : *found;
    };
    expectTrue(firstOwner({"Tamriel"}) == "Tamriel",
               "terrain LOD may resolve from the top-level parent");
    expectTrue(firstOwner({"WhiterunWorld", "Tamriel"}) == "WhiterunWorld",
               "a different LOD set may resolve from the nearest child owner");
}

void appendSizedString8(std::vector<std::uint8_t>& buffer, const std::string& text) {
    appendPod(buffer, static_cast<std::uint8_t>(text.size()));
    buffer.insert(buffer.end(), text.begin(), text.end());
}

void appendSizedString32(std::vector<std::uint8_t>& buffer, const std::string& text) {
    appendPod(buffer, static_cast<std::uint32_t>(text.size()));
    buffer.insert(buffer.end(), text.begin(), text.end());
}

// The streaming index must agree with the full extractor exactly. It is checked
// here against the same synthetic plugin testFalloutRecordExtraction builds, so
// a divergence shows up as a test failure rather than as geometry quietly
// appearing in the wrong cell at runtime.
void testFalloutCellIndexMatchesFullExtraction(const std::filesystem::path& esmPath) {
    using namespace odai::importer::bethesda;

    std::string error;
    FalloutCellIndex index;
    expectTrue(
        buildFalloutCellIndex(esmPath, index, error),
        ("cell index builds: " + error).c_str());

    FalloutSceneData full;
    expectTrue(
        extractFalloutScene(esmPath, full, error),
        ("reference extraction succeeds: " + error).c_str());

    expectTrue(
        index.cells.size() == full.cells.size(),
        "cell index finds the same number of cells as a full pass");
    expectTrue(
        index.worldspaces.size() == full.worldspaces.size(),
        "cell index finds the same worldspaces as a full pass");
    // The reference map is what door teleports resolve through, so it has to be
    // built identically by the header-only pass.
    expectTrue(
        index.cellIndexByReferenceFormId.size() == full.cellIndexByReferenceFormId.size(),
        "cell index maps the same references as a full pass");

    EsmReader reader;
    expectTrue(reader.open(esmPath), "reader opens the fixture for per-cell extraction");

    std::size_t cellsWithContents = 0;
    for (const FalloutCellIndexEntry& entry : index.cells) {
        const FalloutCellRecord* expected = nullptr;
        for (const FalloutCellRecord& cell : full.cells) {
            if (cell.formId == entry.cellFormId) {
                expected = &cell;
                break;
            }
        }
        expectTrue(expected != nullptr, "every indexed cell exists in the full extraction");
        if (expected == nullptr) {
            continue;
        }
        expectTrue(
            entry.isInterior == expected->isInterior &&
                entry.cellFlags == expected->cellFlags &&
                entry.hasGridCoords == expected->hasGridCoords &&
                entry.gridX == expected->gridX && entry.gridZ == expected->gridZ &&
                entry.worldspaceFormId == expected->worldspaceFormId &&
                entry.locationFormId == expected->locationFormId,
            "indexed cell metadata matches the full extraction");

        FalloutCellRecord streamed;
        expectTrue(
            extractFalloutCellAt(reader, entry, streamed, error),
            ("extractFalloutCellAt succeeds: " + error).c_str());

        expectTrue(
            streamed.references.size() == expected->references.size(),
            "streamed cell has the same reference count as the full extraction");
        expectTrue(
            streamed.cellFlags == expected->cellFlags &&
                streamed.locationFormId == expected->locationFormId &&
                streamed.hasLighting == expected->hasLighting &&
                streamed.ambientColor[0] == expected->ambientColor[0] &&
                streamed.directionalColor[2] == expected->directionalColor[2] &&
                streamed.fogColor[1] == expected->fogColor[1] &&
                streamed.fogNear == expected->fogNear && streamed.fogFar == expected->fogFar,
            "streamed CELL flags and complete XCLL match full extraction");
        expectTrue(
            streamed.navMeshes.size() == expected->navMeshes.size(),
            "streamed cell has the same navmesh count as the full extraction");
        expectTrue(
            (streamed.land != nullptr) == (expected->land != nullptr),
            "streamed cell agrees on whether the cell has LAND");

        if (streamed.land != nullptr && expected->land != nullptr) {
            expectTrue(
                streamed.land->heights == expected->land->heights,
                "streamed LAND heights are identical to the full extraction");
            expectTrue(
                streamed.land->textureLayers.size() == expected->land->textureLayers.size(),
                "streamed LAND carries the same ATXT/VTXT layers");
        }
        for (std::size_t i = 0;
             i < std::min(streamed.references.size(), expected->references.size()); ++i) {
            expectTrue(
                streamed.references[i].formId == expected->references[i].formId &&
                    streamed.references[i].baseFormId == expected->references[i].baseFormId &&
                    std::memcmp(
                        streamed.references[i].position, expected->references[i].position,
                        sizeof(streamed.references[i].position)) == 0,
                "streamed reference matches the full extraction");
        }
        if (entry.childrenGroupSize > 0u) {
            ++cellsWithContents;
        }
    }
    // Guard against the whole comparison passing vacuously because no cell had
    // a children group to walk.
    expectTrue(cellsWithContents >= 2u, "the fixture exercises at least two cells with contents");
}

// Builds a synthetic NiNode/NiTriShape/NiTriShapeData block's AvObject prefix
// (name ref, extra data, controller ref, flags, translation, rotation,
// scale, properties, collision ref) matching nif_scene.cc's readAvObjectPrefix.
void appendAvObjectPrefix(
    std::vector<std::uint8_t>& out, const std::array<float, 3>& translation, const std::array<float, 9>& rotation, float scale
) {
    appendPod(out, static_cast<std::int32_t>(-1));  // nameRef
    appendPod(out, static_cast<std::uint32_t>(0));  // numExtraData
    appendPod(out, static_cast<std::int32_t>(-1));  // controllerRef
    // NiAVObject::flags is a uint at userVersion2 > 26, and this fixture
    // declares 34 (what Fallout: New Vegas writes). Emitting a ushort here —
    // as this did — shifts the whole rest of the block by two bytes, which is
    // exactly the mismatch that made every retail node fail to parse while
    // this test still passed.
    appendPod(out, static_cast<std::uint32_t>(0));  // flags
    for (float v : translation) appendPod(out, v);
    for (float v : rotation) appendPod(out, v);
    appendPod(out, scale);
    appendPod(out, static_cast<std::uint32_t>(0));  // numProperties
    appendPod(out, static_cast<std::int32_t>(-1));  // collisionRef
}

// Same prefix, with one property ref attached. Gamebryo properties inherit down
// the scene graph, so which block carries the ref is the whole point of the
// fixture below.
void appendAvObjectPrefixWithProperty(
    std::vector<std::uint8_t>& out, const std::array<float, 3>& translation,
    const std::array<float, 9>& rotation, float scale, std::int32_t propertyRef
) {
    appendPod(out, static_cast<std::int32_t>(-1));  // nameRef
    appendPod(out, static_cast<std::uint32_t>(0));  // numExtraData
    appendPod(out, static_cast<std::int32_t>(-1));  // controllerRef
    appendPod(out, static_cast<std::uint32_t>(0));  // flags
    for (float v : translation) appendPod(out, v);
    for (float v : rotation) appendPod(out, v);
    appendPod(out, scale);
    appendPod(out, static_cast<std::uint32_t>(1));  // numProperties
    appendPod(out, propertyRef);
    appendPod(out, static_cast<std::int32_t>(-1));  // collisionRef
}

void testNifParserExtractsTransformedGeometry() {
    const std::array<float, 3> nodeTranslation{10.0f, 20.0f, 30.0f};
    const std::array<float, 9> identityRotation{1, 0, 0, 0, 1, 0, 0, 0, 1};

    // Block 0: NiNode (root), translation (10,20,30), scale 2, one child (block 1).
    std::vector<std::uint8_t> niNodeBlock;
    appendAvObjectPrefix(niNodeBlock, nodeTranslation, identityRotation, 2.0f);
    appendPod(niNodeBlock, static_cast<std::uint32_t>(1));  // numChildren
    appendPod(niNodeBlock, static_cast<std::int32_t>(1));   // children[0] = block 1
    // Num Effects. The parser does not read the effects list, but it does
    // require this count to be present, and that requirement is what lets it
    // recognize a node by LAYOUT instead of by type name (see readNiNode).
    // This fixture omitted the field, which made it a NiNode no real file
    // would contain: a census over 20000 retail meshes finds the trailer on
    // every single one. Written here so the fixture matches the format rather
    // than the parser being loosened to match the fixture.
    appendPod(niNodeBlock, static_cast<std::uint32_t>(0));  // numEffects

    // Block 1: NiTriShape, identity local transform, dataRef = block 2.
    std::vector<std::uint8_t> triShapeBlock;
    appendAvObjectPrefix(triShapeBlock, {0.0f, 0.0f, 0.0f}, identityRotation, 1.0f);
    appendPod(triShapeBlock, static_cast<std::int32_t>(2));  // dataRef

    // Block 2: NiTriShapeData — one triangle, positions + normals, no colors/UVs.
    std::vector<std::uint8_t> triShapeDataBlock;
    appendPod(triShapeDataBlock, static_cast<std::int32_t>(0));   // groupId
    appendPod(triShapeDataBlock, static_cast<std::uint16_t>(3));  // numVertices
    appendPod(triShapeDataBlock, static_cast<std::uint8_t>(0));   // keepFlags
    appendPod(triShapeDataBlock, static_cast<std::uint8_t>(0));   // compressFlags
    appendPod(triShapeDataBlock, static_cast<std::uint8_t>(1));   // hasVertices
    const std::array<std::array<float, 3>, 3> localVerts{{{0, 0, 0}, {1, 0, 0}, {0, 1, 0}}};
    for (const auto& v : localVerts) {
        for (float f : v) appendPod(triShapeDataBlock, f);
    }
    // vectorFlags is Bethesda's BSVectorFlags: bit 0 is a BOOLEAN "has UV"
    // (one set), bit 12 means tangents follow. It is NOT a 0-5 bit count, and
    // whether normals are present is the separate bool byte below, not bit 0.
    // 0x0001 is the retail-dominant shape, so this fixture now exercises the
    // UV read rather than skipping it — the earlier fixture wrote 0x0000 and
    // left that path, the one that had the bug, entirely untested.
    appendPod(triShapeDataBlock, static_cast<std::uint16_t>(0x0001u));
    appendPod(triShapeDataBlock, static_cast<std::uint8_t>(1));  // hasNormals
    for (int i = 0; i < 3; ++i) {
        appendPod(triShapeDataBlock, 0.0f);
        appendPod(triShapeDataBlock, 0.0f);
        appendPod(triShapeDataBlock, 1.0f);
    }
    appendPod(triShapeDataBlock, 0.0f);  // bounding sphere center x
    appendPod(triShapeDataBlock, 0.0f);
    appendPod(triShapeDataBlock, 0.0f);
    appendPod(triShapeDataBlock, 1.0f);                            // bounding sphere radius
    appendPod(triShapeDataBlock, static_cast<std::uint8_t>(0));    // hasVertexColors
    // UV set 0, one (u, v) per vertex — present because vectorFlags bit 0 is set.
    appendPod(triShapeDataBlock, 0.25f); appendPod(triShapeDataBlock, 0.5f);
    appendPod(triShapeDataBlock, 0.75f); appendPod(triShapeDataBlock, 0.5f);
    appendPod(triShapeDataBlock, 0.25f); appendPod(triShapeDataBlock, 1.0f);
    appendPod(triShapeDataBlock, static_cast<std::uint16_t>(0));   // consistencyType
    appendPod(triShapeDataBlock, static_cast<std::int32_t>(-1));   // additionalDataRef
    appendPod(triShapeDataBlock, static_cast<std::uint16_t>(1));   // numTriangles
    appendPod(triShapeDataBlock, static_cast<std::uint32_t>(3));   // numTrianglePoints
    appendPod(triShapeDataBlock, static_cast<std::uint8_t>(1));    // hasTriangles
    appendPod(triShapeDataBlock, static_cast<std::uint16_t>(0));
    appendPod(triShapeDataBlock, static_cast<std::uint16_t>(1));
    appendPod(triShapeDataBlock, static_cast<std::uint16_t>(2));
    // Trailing `Num Match Groups`. Retail NiTriShapeData always carries at
    // least this u16; a fixture that stops after the triangles is shorter than
    // any real block, and the parser's end-of-block consistency check rightly
    // rejects it.
    appendPod(triShapeDataBlock, static_cast<std::uint16_t>(0));

    std::vector<std::uint8_t> fileBytes;
    const std::string headerLine = "Gamebryo File Format, Version 20.2.0.7";
    fileBytes.insert(fileBytes.end(), headerLine.begin(), headerLine.end());
    fileBytes.push_back('\n');
    appendPod(fileBytes, static_cast<std::uint32_t>(0x14020007u));  // version
    appendPod(fileBytes, static_cast<std::uint8_t>(1));             // endianType (little)
    appendPod(fileBytes, static_cast<std::uint32_t>(11));           // userVersion
    appendPod(fileBytes, static_cast<std::uint32_t>(3));            // numBlocks
    appendPod(fileBytes, static_cast<std::uint32_t>(34));           // userVersion2
    appendSizedString8(fileBytes, "");                              // creator
    appendSizedString8(fileBytes, "");                              // export info 1
    appendSizedString8(fileBytes, "");                              // export info 2
    appendPod(fileBytes, static_cast<std::uint16_t>(3));            // numBlockTypes
    appendSizedString32(fileBytes, "NiNode");
    appendSizedString32(fileBytes, "NiTriShape");
    appendSizedString32(fileBytes, "NiTriShapeData");
    appendPod(fileBytes, static_cast<std::uint16_t>(0));  // block 0 -> NiNode
    appendPod(fileBytes, static_cast<std::uint16_t>(1));  // block 1 -> NiTriShape
    appendPod(fileBytes, static_cast<std::uint16_t>(2));  // block 2 -> NiTriShapeData
    appendPod(fileBytes, static_cast<std::uint32_t>(niNodeBlock.size()));
    appendPod(fileBytes, static_cast<std::uint32_t>(triShapeBlock.size()));
    appendPod(fileBytes, static_cast<std::uint32_t>(triShapeDataBlock.size()));
    appendPod(fileBytes, static_cast<std::uint32_t>(0));  // numStrings
    appendPod(fileBytes, static_cast<std::uint32_t>(0));  // maxStringLength
    appendPod(fileBytes, static_cast<std::uint32_t>(0));  // numGroups

    fileBytes.insert(fileBytes.end(), niNodeBlock.begin(), niNodeBlock.end());
    fileBytes.insert(fileBytes.end(), triShapeBlock.begin(), triShapeBlock.end());
    fileBytes.insert(fileBytes.end(), triShapeDataBlock.begin(), triShapeDataBlock.end());

    odai::importer::bethesda::NifModel model;
    std::string error;
    expectTrue(
        odai::importer::bethesda::parseNifStaticMesh(fileBytes, model, error),
        ("Synthetic NIF parses: " + error).c_str());
    expectTrue(model.skippedShapeCount == 0u, "No geometry blocks are rejected as unreadable");
    expectTrue(model.shapes.size() == 1u, "Exactly one NiTriShape's geometry is extracted");
    if (model.shapes.size() == 1u) {
        const odai::importer::bethesda::NifShape& shape = model.shapes.front();
        expectTrue(shape.positions.size() == 9u, "Shape carries 3 vertices");
        // World position = NiNode transform (translate (10,20,30), scale 2,
        // identity rotation) applied to the NiTriShape's own identity local
        // transform applied to the raw NiTriShapeData vertex.
        expectNear(shape.positions[0], 10.0f, 1e-5f, "Vertex 0 world X (origin + translation)");
        expectNear(shape.positions[1], 20.0f, 1e-5f, "Vertex 0 world Y (origin + translation)");
        expectNear(shape.positions[2], 30.0f, 1e-5f, "Vertex 0 world Z (origin + translation)");
        expectNear(shape.positions[3], 12.0f, 1e-5f, "Vertex 1 world X (scaled by node scale=2, then translated)");
        expectNear(shape.positions[4], 20.0f, 1e-5f, "Vertex 1 world Y");
        expectNear(shape.positions[7], 22.0f, 1e-5f, "Vertex 2 world Y (scaled by node scale=2, then translated)");

        expectTrue(shape.normals.size() == 9u, "Shape carries 3 normals");
        expectNear(shape.normals[2], 1.0f, 1e-4f,
                   "Normal direction survives a uniform-scale transform renormalized back to unit length");

        expectTrue(
            shape.triangleIndices.size() == 3u && shape.triangleIndices[0] == 0u &&
            shape.triangleIndices[1] == 1u && shape.triangleIndices[2] == 2u,
            "Triangle indices round-trip");

        expectTrue(shape.uvs.size() == 6u, "UV set 0 is extracted when BSVectorFlags bit 0 is set");
        if (shape.uvs.size() == 6u) {
            expectNear(shape.uvs[0], 0.25f, 1e-5f, "UV 0 u");
            expectNear(shape.uvs[1], 0.5f, 1e-5f, "UV 0 v");
            expectNear(shape.uvs[4], 0.25f, 1e-5f, "UV 2 u");
            expectNear(shape.uvs[5], 1.0f, 1e-5f, "UV 2 v");
        }
    }
}

// Skyrim SE forces full-precision BSVertexData positions even when the
// descriptor omits Full_Precision. Terrain BTR is the load-bearing case: its
// float3 + padding + half2 UV layout is only 20 bytes, so the old "stride >=
// 28" heuristic decoded the low half of each float and collapsed X/Z to zero.
void testSkyrimTerrainPackedPositionsAreFullPrecision() {
    const std::array<float, 9> identityRotation{1, 0, 0, 0, 1, 0, 0, 0, 1};
    const auto appendSseAvObjectPrefix = [&](std::vector<std::uint8_t>& block) {
        appendPod(block, static_cast<std::int32_t>(-1));   // nameRef
        appendPod(block, static_cast<std::uint32_t>(0));  // numExtraData
        appendPod(block, static_cast<std::int32_t>(-1));  // controllerRef
        appendPod(block, static_cast<std::uint32_t>(0));  // flags
        appendPod(block, 0.0f); appendPod(block, 0.0f); appendPod(block, 0.0f);
        for (float value : identityRotation) appendPod(block, value);
        appendPod(block, 1.0f);                           // scale
        // Skyrim has no NiAVObject property array at BS version 100.
        appendPod(block, static_cast<std::int32_t>(-1));  // collisionRef
    };

    std::vector<std::uint8_t> rootBlock;
    appendSseAvObjectPrefix(rootBlock);
    appendPod(rootBlock, static_cast<std::uint32_t>(1));  // numChildren
    appendPod(rootBlock, static_cast<std::int32_t>(1));   // shape
    appendPod(rootBlock, static_cast<std::uint32_t>(0));  // numEffects

    std::vector<std::uint8_t> shapeBlock;
    appendSseAvObjectPrefix(shapeBlock);
    for (int i = 0; i < 4; ++i) appendPod(shapeBlock, 0.0f);  // bounding sphere
    appendPod(shapeBlock, static_cast<std::int32_t>(-1));     // skin
    appendPod(shapeBlock, static_cast<std::int32_t>(-1));     // shader
    appendPod(shapeBlock, static_cast<std::int32_t>(-1));     // alpha
    // stride=5 dwords, UV offset=4 dwords, flags Vertex|UV. This is the retail
    // Tamriel BTR descriptor exactly; notably, bit 0x400 is absent.
    constexpr std::uint64_t descriptor = 0x0000300000000405ull;
    appendPod(shapeBlock, descriptor);
    appendPod(shapeBlock, static_cast<std::uint16_t>(1));  // triangles
    appendPod(shapeBlock, static_cast<std::uint16_t>(3));  // vertices
    appendPod(shapeBlock, static_cast<std::uint32_t>(66)); // 3*20 + 1*6
    const std::array<std::array<float, 3>, 3> positions{{
        {32.0f, 128.0f, -1174.0f},
        {0.0f, 0.0f, -1162.0f},
        {320.0f, 416.0f, -1134.0f},
    }};
    for (std::size_t vertex = 0; vertex < positions.size(); ++vertex) {
        for (float value : positions[vertex]) appendPod(shapeBlock, value);
        appendPod(shapeBlock, static_cast<std::uint32_t>(0));  // bitangent/padding
        appendPod(shapeBlock, static_cast<std::uint16_t>(vertex == 0 ? 0u : 0x3c00u));
        appendPod(shapeBlock, static_cast<std::uint16_t>(vertex == 2 ? 0x3c00u : 0u));
    }
    appendPod(shapeBlock, static_cast<std::uint16_t>(0));
    appendPod(shapeBlock, static_cast<std::uint16_t>(1));
    appendPod(shapeBlock, static_cast<std::uint16_t>(2));
    appendPod(shapeBlock, static_cast<std::uint32_t>(0));  // SSE particle data size

    std::vector<std::uint8_t> fileBytes;
    const std::string headerLine = "Gamebryo File Format, Version 20.2.0.7";
    fileBytes.insert(fileBytes.end(), headerLine.begin(), headerLine.end());
    fileBytes.push_back('\n');
    appendPod(fileBytes, static_cast<std::uint32_t>(0x14020007u));
    appendPod(fileBytes, static_cast<std::uint8_t>(1));
    appendPod(fileBytes, static_cast<std::uint32_t>(12));   // user version
    appendPod(fileBytes, static_cast<std::uint32_t>(2));    // blocks
    appendPod(fileBytes, static_cast<std::uint32_t>(100));  // Skyrim SE BS version
    appendSizedString8(fileBytes, "");
    appendSizedString8(fileBytes, "");
    appendSizedString8(fileBytes, "");
    appendPod(fileBytes, static_cast<std::uint16_t>(2));
    appendSizedString32(fileBytes, "BSFadeNode");
    appendSizedString32(fileBytes, "BSTriShape");
    appendPod(fileBytes, static_cast<std::uint16_t>(0));
    appendPod(fileBytes, static_cast<std::uint16_t>(1));
    appendPod(fileBytes, static_cast<std::uint32_t>(rootBlock.size()));
    appendPod(fileBytes, static_cast<std::uint32_t>(shapeBlock.size()));
    appendPod(fileBytes, static_cast<std::uint32_t>(0));  // strings
    appendPod(fileBytes, static_cast<std::uint32_t>(0));  // max string length
    appendPod(fileBytes, static_cast<std::uint32_t>(0));  // groups
    const std::size_t rootOffset = fileBytes.size();
    fileBytes.insert(fileBytes.end(), rootBlock.begin(), rootBlock.end());
    fileBytes.insert(fileBytes.end(), shapeBlock.begin(), shapeBlock.end());
    appendPod(fileBytes, static_cast<std::uint32_t>(1));  // footer roots
    appendPod(fileBytes, static_cast<std::int32_t>(0));

    odai::importer::bethesda::NifModel model;
    std::string error;
    expectTrue(
        odai::importer::bethesda::parseNifStaticMesh(fileBytes, model, error),
        ("Synthetic Skyrim BTR layout parses: " + error).c_str());
    expectTrue(model.shapes.size() == 1u, "Skyrim BTR fixture emits one terrain shape");
    if (model.shapes.size() == 1u) {
        const auto& decoded = model.shapes.front().positions;
        expectTrue(decoded.size() == 9u, "Skyrim BTR fixture keeps all positions");
        if (decoded.size() == 9u) {
            expectNear(decoded[0], 32.0f, 1e-5f, "20-byte BTR vertex keeps full-precision X");
            expectNear(decoded[1], 128.0f, 1e-5f, "20-byte BTR vertex keeps full-precision Y");
            expectNear(decoded[2], -1174.0f, 1e-5f, "20-byte BTR vertex keeps full-precision height");
            expectNear(decoded[7], 416.0f, 1e-5f, "later BTR vertices do not collapse");
        }
    }
    // A placement-wrapper root is replaced by REFR, while the child shape's
    // authored local transform must still be accumulated exactly once.
    if (model.shapes.size() != 1u) return;
    const auto originalPositions = model.shapes.front().positions;
    const float rootX = 900.0f, rootScale = 3.0f, flipped = -1.0f;
    std::memcpy(fileBytes.data() + rootOffset + 16u, &rootX, 4u);
    std::memcpy(fileBytes.data() + rootOffset + 28u, &flipped, 4u);
    std::memcpy(fileBytes.data() + rootOffset + 44u, &flipped, 4u);
    std::memcpy(fileBytes.data() + rootOffset + 64u, &rootScale, 4u);
    const float childY = 53.0f;
    std::memcpy(fileBytes.data() + rootOffset + rootBlock.size() + 20u, &childY, 4u);
    expectTrue(odai::importer::bethesda::parseNifStaticMesh(fileBytes, model, error),
               "Skyrim placement root transform fixture parses");
    if (model.shapes.size() == 1u && model.shapes.front().positions.size() == originalPositions.size()) {
        for (std::size_t i = 0u; i < originalPositions.size(); ++i) {
            expectNear(model.shapes.front().positions[i],
                       originalPositions[i] + (i % 3u == 1u ? childY : 0.0f), 1e-5f,
                       "Skyrim ignores root TRS and preserves child translation");
        }
    }
    const std::int32_t shapeRoot = 1;
    std::memcpy(fileBytes.data() + fileBytes.size() - 4u, &shapeRoot, 4u);
    expectTrue(odai::importer::bethesda::parseNifStaticMesh(fileBytes, model, error),
               "Skyrim standalone shape root parses");
    if (model.shapes.size() == 1u && model.shapes.front().positions.size() == originalPositions.size()) {
        expectNear(model.shapes.front().positions[1], originalPositions[1] + childY, 1e-5f,
                   "A root geometry shape retains its authored transform");
    }
}

// Skyrim's packed vertex descriptor only says that an RGBA channel EXISTS.
// BSLightingShaderProperty's SLSF1_Vertex_Alpha says whether its A byte is
// actually opacity. Rock/terrain transition meshes depend on the distinction:
// enabled ramps blend their opaque diffuse into the ground, while disabled
// bytes must read as 1 rather than punching holes through alpha-tested shapes.
void testSkyrimLightingShaderVertexAlpha() {
    const auto parseFixture = [](bool enableVertexAlpha, bool effect = false, bool lit = false,
                                 bool enableVertexColors = false, bool animated = false, int sky = 0, std::uint32_t extraFlags = 0) {
        const std::array<float, 9> identityRotation{1, 0, 0, 0, 1, 0, 0, 0, 1};
        const auto appendSseAvObjectPrefix = [&](std::vector<std::uint8_t>& block) {
            appendPod(block, static_cast<std::int32_t>(-1));
            appendPod(block, static_cast<std::uint32_t>(0));
            appendPod(block, static_cast<std::int32_t>(-1));
            appendPod(block, static_cast<std::uint32_t>(0));
            appendPod(block, 0.0f); appendPod(block, 0.0f); appendPod(block, 0.0f);
            for (float value : identityRotation) appendPod(block, value);
            appendPod(block, 1.0f);
            appendPod(block, static_cast<std::int32_t>(-1));
        };

        std::vector<std::uint8_t> rootBlock;
        appendSseAvObjectPrefix(rootBlock);
        appendPod(rootBlock, static_cast<std::uint32_t>(1));
        appendPod(rootBlock, static_cast<std::int32_t>(1));
        appendPod(rootBlock, static_cast<std::uint32_t>(0));

        std::vector<std::uint8_t> shapeBlock;
        appendSseAvObjectPrefix(shapeBlock);
        for (int i = 0; i < 4; ++i) appendPod(shapeBlock, 0.0f);
        appendPod(shapeBlock, static_cast<std::int32_t>(-1));  // skin
        appendPod(shapeBlock, static_cast<std::int32_t>(2));   // shader property
        appendPod(shapeBlock, static_cast<std::int32_t>(-1));  // alpha property
        // 24-byte vertex: float3 + padding, half2 UV, RGBA8. Flags say that
        // positions, UVs and colours are stored; they do NOT enable colour A.
        constexpr std::uint64_t descriptor =
            (static_cast<std::uint64_t>(0x23u) << 44u) |
            (static_cast<std::uint64_t>(5u) << 24u) |
            (static_cast<std::uint64_t>(4u) << 8u) | 6u;
        appendPod(shapeBlock, descriptor);
        appendPod(shapeBlock, static_cast<std::uint16_t>(1));
        appendPod(shapeBlock, static_cast<std::uint16_t>(3));
        appendPod(shapeBlock, static_cast<std::uint32_t>(78));  // 3*24 + 1*6
        constexpr std::array<std::uint8_t, 3> alpha{255u, 128u, 0u};
        for (std::size_t vertex = 0; vertex < 3u; ++vertex) {
            appendPod(shapeBlock, vertex == 1u ? 1.0f : 0.0f);
            appendPod(shapeBlock, vertex == 2u ? 1.0f : 0.0f);
            appendPod(shapeBlock, 0.0f);
            appendPod(shapeBlock, static_cast<std::uint32_t>(0));
            appendPod(shapeBlock, static_cast<std::uint16_t>(0));
            appendPod(shapeBlock, static_cast<std::uint16_t>(0));
            shapeBlock.push_back(32u);
            shapeBlock.push_back(128u);
            shapeBlock.push_back(224u);
            shapeBlock.push_back(alpha[vertex]);
        }
        appendPod(shapeBlock, static_cast<std::uint16_t>(0));
        appendPod(shapeBlock, static_cast<std::uint16_t>(1));
        appendPod(shapeBlock, static_cast<std::uint16_t>(2));
        appendPod(shapeBlock, static_cast<std::uint32_t>(0));

        std::vector<std::uint8_t> shaderBlock;
        if (!effect && !sky) appendPod(shaderBlock, static_cast<std::uint32_t>(0));   // shader type
        appendPod(shaderBlock, static_cast<std::int32_t>(-1));   // name
        appendPod(shaderBlock, static_cast<std::uint32_t>(0));   // extra data
        appendPod(shaderBlock, static_cast<std::int32_t>(animated ? 3 : -1));   // controller
        appendPod(shaderBlock, (enableVertexAlpha ? 0x8u : 0u) | (effect ? 0x30u : 0u) | extraFlags);   // SLSF1
        appendPod(shaderBlock, (lit ? (1u << 30u) : 0u) |
                              (enableVertexColors ? (1u << 5u) : 0u));   // SLSF2
        appendPod(shaderBlock, 0.25f); appendPod(shaderBlock, 0.0f); // UV offset
        appendPod(shaderBlock, 1.0f); appendPod(shaderBlock, 1.0f); // UV scale
        if (sky) {
            appendSizedString32(shaderBlock, "textures/sky/synthetic.dds");
            if (sky == 1) appendPod(shaderBlock, std::uint32_t(5));
        } else if (effect) {
            appendSizedString32(shaderBlock, "textures/effects/water.dds");
            appendPod(shaderBlock, std::uint32_t(3)); // clamp + lighting bytes
            for (int i = 0; i < 7; ++i) appendPod(shaderBlock, 1.0f); // falloff + RGB
            appendPod(shaderBlock, 0.5f); // material alpha
            appendPod(shaderBlock, 1.0f); // base scale
            appendPod(shaderBlock, 100.0f); // soft depth
            appendSizedString32(shaderBlock, "textures/effects/palette.dds"); // palette
        } else {
            appendPod(shaderBlock, static_cast<std::int32_t>(-1)); // texture set
            if (lit) {
                for (float value : {0.1f,0.2f,0.3f,2.0f}) appendPod(shaderBlock,value);
                appendPod(shaderBlock,std::uint32_t(3)); // clamp mode
                for (float value : {0.75f,0.0f,64.0f,0.4f,0.5f,0.6f,1.5f,0.4f,10.f}) appendPod(shaderBlock,value);
            }
        }

        std::vector<std::uint8_t> controllerBlock, interpolatorBlock, keysBlock;
        appendPod(controllerBlock,std::int32_t(-1));appendPod(controllerBlock,std::uint16_t(8));
        for(float value:{1.f,0.f,0.f,2.f})appendPod(controllerBlock,value);
        appendPod(controllerBlock,std::int32_t(2));appendPod(controllerBlock,std::int32_t(4));
        appendPod(controllerBlock,std::uint32_t(effect?6:20));
        appendPod(interpolatorBlock,0.f);appendPod(interpolatorBlock,std::int32_t(5));
        appendPod(keysBlock,2u);appendPod(keysBlock,1u);
        for(float value:{0.f,0.f,2.f,1.f})appendPod(keysBlock,value);
        std::vector<std::uint8_t> fileBytes;
        const std::string headerLine = "Gamebryo File Format, Version 20.2.0.7";
        fileBytes.insert(fileBytes.end(), headerLine.begin(), headerLine.end());
        fileBytes.push_back('\n');
        appendPod(fileBytes, static_cast<std::uint32_t>(0x14020007u));
        appendPod(fileBytes, static_cast<std::uint8_t>(1));
        appendPod(fileBytes, static_cast<std::uint32_t>(12));
        appendPod(fileBytes, static_cast<std::uint32_t>(animated ? 6 : 3));
        appendPod(fileBytes, static_cast<std::uint32_t>(100));
        appendSizedString8(fileBytes, "");
        appendSizedString8(fileBytes, "");
        appendSizedString8(fileBytes, "");
        appendPod(fileBytes, static_cast<std::uint16_t>(animated ? 6 : 3));
        appendSizedString32(fileBytes, "BSFadeNode");
        appendSizedString32(fileBytes, "BSTriShape");
        appendSizedString32(fileBytes, sky ? "BSSkyShaderProperty" : effect ? "BSEffectShaderProperty" : "BSLightingShaderProperty");
        if(animated) {
            appendSizedString32(fileBytes,effect?"BSEffectShaderPropertyFloatController":"BSLightingShaderPropertyFloatController");
            appendSizedString32(fileBytes,"NiFloatInterpolator");appendSizedString32(fileBytes,"NiFloatData");
        }
        appendPod(fileBytes, static_cast<std::uint16_t>(0));
        appendPod(fileBytes, static_cast<std::uint16_t>(1));
        appendPod(fileBytes, static_cast<std::uint16_t>(2));
        if(animated) for(std::uint16_t i=3;i<6;++i)appendPod(fileBytes,i);
        appendPod(fileBytes, static_cast<std::uint32_t>(rootBlock.size()));
        appendPod(fileBytes, static_cast<std::uint32_t>(shapeBlock.size()));
        appendPod(fileBytes, static_cast<std::uint32_t>(shaderBlock.size()));
        if(animated) for(auto size:{controllerBlock.size(),interpolatorBlock.size(),keysBlock.size()})
            appendPod(fileBytes,std::uint32_t(size));
        appendPod(fileBytes, static_cast<std::uint32_t>(0));
        appendPod(fileBytes, static_cast<std::uint32_t>(0));
        appendPod(fileBytes, static_cast<std::uint32_t>(0));
        fileBytes.insert(fileBytes.end(), rootBlock.begin(), rootBlock.end());
        fileBytes.insert(fileBytes.end(), shapeBlock.begin(), shapeBlock.end());
        fileBytes.insert(fileBytes.end(), shaderBlock.begin(), shaderBlock.end());
        if(animated) for(const auto* block:{&controllerBlock,&interpolatorBlock,&keysBlock})
            fileBytes.insert(fileBytes.end(),block->begin(),block->end());
        appendPod(fileBytes, static_cast<std::uint32_t>(1));
        appendPod(fileBytes, static_cast<std::int32_t>(0));

        odai::importer::bethesda::NifModel model;
        std::string error;
        expectTrue(
            odai::importer::bethesda::parseNifStaticMesh(fileBytes, model, error),
            ("Synthetic Skyrim vertex-alpha fixture parses: " + error).c_str());
        return model;
    };

    for (int kind : {1, 2}) {
        const auto sky = parseFixture(false, false, false, false, false, kind);
        expectTrue(sky.shapes.size() == 1, "sky material fixture retains geometry");
        if (!sky.shapes.empty()) {
            const auto& material = sky.shapes[0].skyMaterial;
            expectTrue(material.valid == (kind == 1), "truncated sky material is not published");
            if (material.valid) {
                expectTrue(material.texture == "textures/sky/synthetic.dds", "sky texture preserved");
                expectTrue(material.objectType == 5, "sky object type preserved");
                expectNear(material.uvOffset[0], 0.25f, 1e-6f, "sky UV offset preserved");
                expectTrue(sky.shapes[0].unlit, "sky material is emissive, not world lighting");
            }
        }
    }
    for(bool effect:{false,true}) {
        const auto animated=parseFixture(false,effect,true,false,true);
        expectTrue(animated.shapes.size()==1,"animated material NIF emits shape");
        if(animated.shapes.empty())continue;
        const auto& shape=animated.shapes[0];
        expectTrue(shape.materialAnimations.size()==1 && shape.unsupportedMaterialControllers==0,
                   "linked material controller reaches emitted shape");
        expectNear(shape.uvs[0],0.f,1e-5f,"animated UV remains unbaked for runtime evaluation");
        expectNear(shape.colors[3],1.f,1e-5f,"animated material opacity remains independent of vertex coverage");
        expectNear(shape.lightingMaterial.alpha,effect?.5f:.75f,1e-5f,"animated source opacity preserved");
    }
    const auto enabled = parseFixture(true);
    expectTrue(enabled.shapes.size() == 1u, "vertex-alpha fixture emits one shape");
    if (enabled.shapes.size() == 1u) {
        expectTrue(enabled.shapes[0].alphaBlend,
                   "SLSF1_Vertex_Alpha routes a partial ramp through blending");
        expectNear(enabled.shapes[0].colors[7], 128.0f / 255.0f, 1e-5f,
                   "enabled vertex alpha preserves its authored coverage");
    }

    // RGB tint, vertex coverage and material opacity are independent. Exercise
    // all combinations, including a truncated optional lighting tail.
    for (bool rgb : {false, true}) {
        for (bool alpha : {false, true}) {
            for (bool materialOpacity : {false, true}) {
                const auto model = parseFixture(alpha, false, materialOpacity, rgb);
                expectTrue(model.shapes.size() == 1u, "vertex RGB fixture emits a shape");
                if (model.shapes.size() != 1u) continue;
                const auto& colors = model.shapes.front().colors;
                expectTrue(colors.size() == 12u, "vertex RGB fixture retains RGBA stream");
                if (colors.size() != 12u) continue;
                for (std::size_t vertex = 0; vertex < 3; ++vertex) {
                    for (std::size_t channel = 0; channel < 3; ++channel) {
                        constexpr float authored[] = {32.f/255.f, 128.f/255.f, 224.f/255.f};
                        expectNear(colors[vertex*4+channel], rgb ? authored[channel] : 1.f, 1e-5f,
                                   "only enabled vertex RGB modulates material color");
                    }
                }
                expectNear(colors[7], (alpha ? 128.f/255.f : 1.f) *
                                     (materialOpacity ? .75f : 1.f), 1e-5f,
                           "RGB flag cannot change vertex or material opacity");
            }
        }
    }

    for (auto flag : {1u << 15u, 1u << 16u}) {
        const auto refractive = parseFixture(false, false, true, false, false, 0, flag);
        expectTrue(refractive.shapes.size() == 1 &&
                   refractive.shapes[0].lightingMaterial.requiresSceneRefraction(),
                   "Refraction flags survive import even with zero current strength");
    }
    const auto ordinary = parseFixture(false, false, true);
    expectTrue(!ordinary.shapes.empty() &&
               !ordinary.shapes[0].lightingMaterial.requiresSceneRefraction(),
               "Ordinary materials do not require scene refraction");
    const auto disabled = parseFixture(false);
    expectTrue(disabled.shapes.size() == 1u, "disabled-alpha fixture emits one shape");
    if (disabled.shapes.size() == 1u) {
        expectTrue(!disabled.shapes[0].alphaBlend,
                   "stored alpha bytes do not imply blending when SLSF1 disables them");
        expectNear(disabled.shapes[0].colors[7], 1.0f, 1e-5f,
                   "disabled vertex alpha is normalized to opaque");
        expectNear(disabled.shapes[0].colors[11], 1.0f, 1e-5f,
                   "even a stored zero alpha is ignored when the shader flag is clear");
    }
    for (bool lit : {false, true}) {
        const auto lighting = parseFixture(false, false, lit);
        expectTrue(!lighting.shapes.empty() && lighting.shapes.front().lightingMaterial.present,
                   "lighting metadata survives even when the texture set is missing");
        if (!lighting.shapes.empty()) {
            expectNear(lighting.shapes.front().lightingMaterial.uvOffset[0], 0.25f, 1e-5f,
                       "lighting UV offset is decoded rather than skipped");
            expectTrue(lighting.shapes.front().lightingMaterial.parametersValid==lit,
                       "material tails distinguish complete and truncated payloads");
            if (lit) {
                expectTrue(lighting.shapes.front().lightingMaterial.textureClampMode == 3,
                           "authored wrap mode survives material parsing");
                expectNear(lighting.shapes.front().lightingMaterial.glossiness,64.0f,1e-5f,
                           "glossiness follows refraction strength without skipping a field");
                expectNear(lighting.shapes.front().lightingMaterial.softLightingRolloff, .4f, 1e-5f,
                           "soft lighting rolloff follows specular strength");
                expectNear(lighting.shapes.front().lightingMaterial.specularStrength,1.5f,1e-5f,
                           "authored specular strength survives decoding");
                expectNear(lighting.shapes.front().uvs[0],0.25f,1e-5f,
                           "lighting UV transform reaches emitted geometry once");
                expectNear(lighting.shapes.front().colors[3],0.75f,1e-5f,
                           "material opacity applies when vertex alpha is disabled");
            }
        }
        for (bool vertexAlpha : {false, true}) {
            const auto effect = parseFixture(vertexAlpha, true, lit);
            expectTrue(effect.shapes.size() == 1u, "effect fixture emits one shape");
            if (effect.shapes.empty()) continue;
            const auto& shape = effect.shapes.front();
            expectTrue(shape.effectPaletteFlags == 3u &&
                       shape.effectPaletteTexturePath == "textures/effects/palette.dds",
                       "effect retains authored palette and both remap channels");
            expectTrue(shape.unlit == !lit, "Effect_Lighting controls emitter bypass");
            expectNear(shape.uvs[0], 0.25f, 1e-5f, "effect authored UV offset survives");
            expectNear(shape.colors[7], vertexAlpha ? 64.0f / 255.0f : 0.5f, 1e-5f,
                       "effect material opacity combines with enabled vertex alpha only");
            expectTrue(shape.alphaBlend, "effect material opacity enables blending");
        }
    }

}

// Builds a NIF whose hierarchy is root -> middle -> NiTriShape -> data, where
// the MIDDLE block's type name is chosen by the caller. `footerRoot` < 0 omits
// the footer entirely (older behaviour); otherwise a one-root footer is written.
//
// This is the shape of the floating-geometry bug: when the middle node is not
// recognized, nothing claims the NiTriShape as a child, and the old root scan
// promoted it to a root walked from identity -- silently dropping the 5000-unit
// translation the middle node carries.
std::vector<std::uint8_t> buildChainedNif(
    const std::string& middleTypeName, float middleTranslateZ, int footerRoot,
    bool truncateMiddleBlock = false) {
    const std::array<float, 9> identityRotation{1, 0, 0, 0, 1, 0, 0, 0, 1};

    // Block 0: root node, no translation, one child (block 1).
    std::vector<std::uint8_t> rootBlock;
    appendAvObjectPrefix(rootBlock, {0.0f, 0.0f, 0.0f}, identityRotation, 1.0f);
    appendPod(rootBlock, static_cast<std::uint32_t>(1));   // numChildren
    appendPod(rootBlock, static_cast<std::int32_t>(1));    // children[0] = block 1
    appendPod(rootBlock, static_cast<std::uint32_t>(0));   // numEffects

    // Block 1: the middle node, translated, one child (block 2).
    std::vector<std::uint8_t> middleBlock;
    appendAvObjectPrefix(middleBlock, {0.0f, 0.0f, middleTranslateZ}, identityRotation, 1.0f);
    appendPod(middleBlock, static_cast<std::uint32_t>(1));  // numChildren
    appendPod(middleBlock, static_cast<std::int32_t>(2));   // children[0] = block 2
    if (!truncateMiddleBlock) {
        appendPod(middleBlock, static_cast<std::uint32_t>(0));  // numEffects
        if (middleTypeName == "NiSwitchNode") {
            appendPod(middleBlock, static_cast<std::uint16_t>(3));  // switch flags
            appendPod(middleBlock, static_cast<std::uint32_t>(0));  // initial child
        }
    }

    // Block 2: NiTriShape, identity local transform, dataRef = block 3.
    std::vector<std::uint8_t> triShapeBlock;
    appendAvObjectPrefix(triShapeBlock, {0.0f, 0.0f, 0.0f}, identityRotation, 1.0f);
    appendPod(triShapeBlock, static_cast<std::int32_t>(3));  // dataRef

    // Block 3: NiTriShapeData, one triangle at the origin, no normals/UVs.
    std::vector<std::uint8_t> dataBlock;
    appendPod(dataBlock, static_cast<std::int32_t>(0));      // groupId
    appendPod(dataBlock, static_cast<std::uint16_t>(3));     // numVertices
    appendPod(dataBlock, static_cast<std::uint8_t>(0));      // keepFlags
    appendPod(dataBlock, static_cast<std::uint8_t>(0));      // compressFlags
    appendPod(dataBlock, static_cast<std::uint8_t>(1));      // hasVertices
    for (int v = 0; v < 3; ++v) {
        appendPod(dataBlock, 0.0f);
        appendPod(dataBlock, 0.0f);
        appendPod(dataBlock, 0.0f);
    }
    appendPod(dataBlock, static_cast<std::uint16_t>(0));     // vectorFlags: no UVs, no tangents
    appendPod(dataBlock, static_cast<std::uint8_t>(0));      // hasNormals
    appendPod(dataBlock, 0.0f);                              // bounding sphere center x
    appendPod(dataBlock, 0.0f);
    appendPod(dataBlock, 0.0f);
    appendPod(dataBlock, 0.0f);                              // bounding sphere radius
    appendPod(dataBlock, static_cast<std::uint8_t>(0));      // hasVertexColors
    appendPod(dataBlock, static_cast<std::uint16_t>(0));     // consistencyType
    appendPod(dataBlock, static_cast<std::int32_t>(-1));     // additionalDataRef
    appendPod(dataBlock, static_cast<std::uint16_t>(1));     // numTriangles
    appendPod(dataBlock, static_cast<std::uint32_t>(3));     // numTrianglePoints
    appendPod(dataBlock, static_cast<std::uint8_t>(1));      // hasTriangles
    appendPod(dataBlock, static_cast<std::uint16_t>(0));
    appendPod(dataBlock, static_cast<std::uint16_t>(1));
    appendPod(dataBlock, static_cast<std::uint16_t>(2));
    appendPod(dataBlock, static_cast<std::uint16_t>(0));     // numMatchGroups

    std::vector<std::uint8_t> fileBytes;
    const std::string headerLine = "Gamebryo File Format, Version 20.2.0.7";
    fileBytes.insert(fileBytes.end(), headerLine.begin(), headerLine.end());
    fileBytes.push_back('\n');
    appendPod(fileBytes, static_cast<std::uint32_t>(0x14020007u));
    appendPod(fileBytes, static_cast<std::uint8_t>(1));
    appendPod(fileBytes, static_cast<std::uint32_t>(11));
    appendPod(fileBytes, static_cast<std::uint32_t>(4));   // numBlocks
    appendPod(fileBytes, static_cast<std::uint32_t>(34));  // userVersion2
    appendSizedString8(fileBytes, "");
    appendSizedString8(fileBytes, "");
    appendSizedString8(fileBytes, "");
    appendPod(fileBytes, static_cast<std::uint16_t>(4));   // numBlockTypes
    appendSizedString32(fileBytes, "NiNode");
    appendSizedString32(fileBytes, middleTypeName);
    appendSizedString32(fileBytes, "NiTriShape");
    appendSizedString32(fileBytes, "NiTriShapeData");
    appendPod(fileBytes, static_cast<std::uint16_t>(0));
    appendPod(fileBytes, static_cast<std::uint16_t>(1));
    appendPod(fileBytes, static_cast<std::uint16_t>(2));
    appendPod(fileBytes, static_cast<std::uint16_t>(3));
    appendPod(fileBytes, static_cast<std::uint32_t>(rootBlock.size()));
    appendPod(fileBytes, static_cast<std::uint32_t>(middleBlock.size()));
    appendPod(fileBytes, static_cast<std::uint32_t>(triShapeBlock.size()));
    appendPod(fileBytes, static_cast<std::uint32_t>(dataBlock.size()));
    appendPod(fileBytes, static_cast<std::uint32_t>(0));  // numStrings
    appendPod(fileBytes, static_cast<std::uint32_t>(0));  // maxStringLength
    appendPod(fileBytes, static_cast<std::uint32_t>(0));  // numGroups

    fileBytes.insert(fileBytes.end(), rootBlock.begin(), rootBlock.end());
    fileBytes.insert(fileBytes.end(), middleBlock.begin(), middleBlock.end());
    fileBytes.insert(fileBytes.end(), triShapeBlock.begin(), triShapeBlock.end());
    fileBytes.insert(fileBytes.end(), dataBlock.begin(), dataBlock.end());

    if (footerRoot >= 0) {
        appendPod(fileBytes, static_cast<std::uint32_t>(1));  // Num Roots
        appendPod(fileBytes, static_cast<std::int32_t>(footerRoot));
    }
    return fileBytes;
}

// The floating-geometry regression, stated as the two outcomes that matter.
void testNifReadersRejectTruncatedBlockTablePayload() {
    using namespace odai::importer::bethesda;
    std::vector<std::uint8_t> bytes = buildChainedNif("NiNode", 0.0f, -1);
    bytes.pop_back();
    std::string error;
    NifBlockSummary summary;
    NifModel staticMesh;
    NifSkeleton skeleton;
    NifSkinnedModel skinnedMesh;
    const auto rejected = [&](bool parsed) {
        expectTrue(!parsed && error == "NIF block size table overruns the file",
            "NIF reader rejects a truncated block payload at the shared bounds check");
        error.clear();
    };
    rejected(parseNifBlockSummary(bytes, summary, error));
    rejected(parseNifStaticMesh(bytes, staticMesh, error));
    rejected(parseNifSkeleton(bytes, skeleton, error));
    rejected(parseNifSkinnedMesh(bytes, skinnedMesh, error));
}

void testNifParserDoesNotReparentSubtreesToTheOrigin() {
    // Skyrim trees put obsolete billboard/LOD alternatives under a
    // NiSwitchNode. Its six-byte subtype tail selects the one authored child;
    // ignoring it traverses inactive geometry and reports valid trees as
    // corrupt or duplicates their silhouette.
    {
        const std::vector<std::uint8_t> bytes =
            buildChainedNif("NiSwitchNode", 2500.0f, 0);
        odai::importer::bethesda::NifModel model;
        std::string error;
        expectTrue(odai::importer::bethesda::parseNifStaticMesh(bytes, model, error),
                   ("NiSwitchNode subtype tail parses: " + error).c_str());
        expectTrue(model.nodeParseFailedCount == 0u && model.shapes.size() == 1u,
                   "NiSwitchNode reaches its authored initial child without a parse failure");
        if (model.shapes.size() == 1u && model.shapes.front().positions.size() >= 3u) {
            expectNear(model.shapes.front().positions[2], 2500.0f, 1e-3f,
                       "NiSwitchNode preserves the selected child's ancestor transform");
        }
    }

    // 1. A middle node of a type the allowlist did not previously cover
    //    (BSMasterParticleSystem is NiNode-derived per nif.xml and roots 38
    //    retail meshes, yet does not end in "Node" so no suffix rule sees it).
    //    Its translation must survive.
    {
        const std::vector<std::uint8_t> bytes =
            buildChainedNif("BSMasterParticleSystem", 5000.0f, 0);
        odai::importer::bethesda::NifModel model;
        std::string error;
        expectTrue(odai::importer::bethesda::parseNifStaticMesh(bytes, model, error),
                   ("NiNode-derived middle type parses: " + error).c_str());
        expectTrue(model.usedFooterRoots, "Roots came from the footer, not the orphan scan");
        expectTrue(model.shapes.size() == 1u, "Geometry under a BSMasterParticleSystem is reachable");
        if (model.shapes.size() == 1u && model.shapes.front().positions.size() >= 3u) {
            expectNear(model.shapes.front().positions[2], 5000.0f, 1e-3f,
                       "Subtree keeps its ancestor translation instead of collapsing to the origin");
        }
    }

    // 2. A middle node whose block is truncated so readNiNode rejects it. The
    //    subtree must be DROPPED, not emitted at the origin -- "missing" is
    //    diagnosable, "floating in the sky" is what this whole change is about.
    {
        const std::vector<std::uint8_t> bytes =
            buildChainedNif("NiNode", 5000.0f, 0, /*truncateMiddleBlock=*/true);
        odai::importer::bethesda::NifModel model;
        std::string error;
        expectTrue(odai::importer::bethesda::parseNifStaticMesh(bytes, model, error),
                   ("Truncated middle node still parses the file: " + error).c_str());
        expectTrue(model.nodeParseFailedCount == 1u,
                   "A node whose field walk fails is counted rather than silently ignored");
        expectTrue(model.shapes.empty(),
                   "An unreachable subtree emits NOTHING (it must not appear at the origin)");
    }

    // 3. A middle node of a type NOT in the known list but whose name ends in
    //    "Node" -- a mod-authored or newer niftools type. It must still be
    //    walked, because the alternative is the reparent-to-origin bug: an
    //    unrecognized parent never claims its children, and the root scan then
    //    promotes each of them and drops the ancestor translation. This is the
    //    case a name-based allowlist could never cover and the one that made
    //    the first footer fix incomplete.
    {
        const std::vector<std::uint8_t> bytes = buildChainedNif("BSFooBarNode", 5000.0f, 0);
        odai::importer::bethesda::NifModel model;
        std::string error;
        expectTrue(odai::importer::bethesda::parseNifStaticMesh(bytes, model, error),
                   ("Unknown *Node middle type parses: " + error).c_str());
        expectTrue(model.shapes.size() == 1u,
                   "Geometry under an unknown *Node type is still reachable");
        if (model.shapes.size() == 1u && model.shapes.front().positions.size() >= 3u) {
            expectNear(model.shapes.front().positions[2], 5000.0f, 1e-3f,
                       "Unknown *Node keeps its translation instead of collapsing to the origin");
        }
        expectTrue(model.unhandledNodeTypeCount == 1u,
                   "The unknown type is still reported, having been walked rather than skipped");
        expectTrue(model.nodeParseFailedCount == 0u,
                   "A well-formed unknown *Node parses rather than counting as a failure");
    }

    // 3. A footer root pointing at a non-node (nif.xml: a first-person camera is
    //    listed among the roots "even if it is not a root object") must not be
    //    walked as a node, and must not take the whole model down with it.
    {
        std::vector<std::uint8_t> bytes = buildChainedNif("NiNode", 7.0f, 2);  // root -> NiTriShape
        odai::importer::bethesda::NifModel model;
        std::string error;
        expectTrue(odai::importer::bethesda::parseNifStaticMesh(bytes, model, error),
                   ("Footer root pointing at a non-node still parses: " + error).c_str());
        expectTrue(model.shapes.empty() || model.shapes.size() == 1u,
                   "A non-node footer root is skipped rather than misparsed");
    }
}


// A TES4 header whose declared size exceeds the file must be rejected before it
// is used to size anything. --plugin-add takes an arbitrary user-named path, so
// this is reachable from a truncated download or any file whose first four
// bytes happen to read "TES4".
void testPluginHeaderRejectsOversizedRecord() {
    const std::filesystem::path path =
        std::filesystem::temp_directory_path() / "odai_bogus_plugin.esp";
    {
        std::ofstream out(path, std::ios::binary);
        const char magic[4] = {'T', 'E', 'S', '4'};
        out.write(magic, 4);
        const std::uint32_t dataSize = 0xFFFFFFFFu;  // ~4 GB, on a 24-byte file
        out.write(reinterpret_cast<const char*>(&dataSize), 4);
        const std::uint32_t rest[4] = {0, 0, 0, 0};
        out.write(reinterpret_cast<const char*>(rest), sizeof(rest));
    }
    odai::importer::bethesda::FalloutPluginHeader header;
    std::string error;
    const bool ok = odai::importer::bethesda::readFalloutPluginHeader(path, header, error);
    expectTrue(!ok, "A TES4 record larger than its file is rejected, not allocated");
    expectTrue(!error.empty(), "Rejecting an oversized TES4 record explains why");
    std::error_code removeError;
    std::filesystem::remove(path, removeError);
}

// readFalloutPluginHeader parses the TES4 record itself rather than going
// through EsmReader, so it needs the same 20-vs-24-byte handling. Getting it
// wrong on an Oblivion plugin does not fail: the body walk starts four bytes
// into HEDR, runs one subrecord out of phase, and reports a mod that declares
// masters as having none — which resolves its formIDs against the wrong
// plugins rather than erroring.
//
// Run over both generations for the same reason the walker test is: the risk
// here is a regression on the Fallout side, which a one-sided assertion misses.
void testPluginHeaderReadsBothGenerations() {
    namespace fs = std::filesystem;
    using namespace odai::importer::bethesda;

    const auto check = [](EsmPluginFormat format, const char* fileName, const char* label) {
        const std::vector<std::string> masters = {"Oblivion.esm", "Knights.esp"};
        const std::vector<std::uint8_t> bytes = buildTes4Record(masters, format);
        const fs::path path = fs::temp_directory_path() / fileName;
        {
            std::ofstream out(path, std::ios::binary | std::ios::trunc);
            out.write(reinterpret_cast<const char*>(bytes.data()),
                      static_cast<std::streamsize>(bytes.size()));
        }
        FalloutPluginHeader header;
        std::string error;
        const bool ok = readFalloutPluginHeader(path, header, error);
        expectTrue(ok, (std::string("Plugin header reads ") + label).c_str());
        expectTrue(header.masters.size() == 2u,
                   (std::string("Both masters are found ") + label).c_str());
        expectTrue(header.masters.size() == 2u && header.masters[0] == "Oblivion.esm" &&
                       header.masters[1] == "Knights.esp",
                   (std::string("Masters keep their order and spelling ") + label).c_str());
        fs::remove(path);
    };

    check(EsmPluginFormat::kFallout3, "odai_hdr24_plugin.esm", "[24-byte header]");
    check(EsmPluginFormat::kOblivion, "odai_hdr20_plugin.esm", "[20-byte header]");
}

// A child count that cannot fit in the block must be rejected before it is
// used to size anything: unbounded, a desynchronized 0xFFFFFFFF here asks for a
// ~17 GB allocation on nothing worse than a malformed mod asset.
// Gamebryo properties inherit down the scene graph. A NiAlphaProperty on a
// parent NiNode applies to every shape beneath it, and the reader used to walk
// only a shape's own property list -- so those shapes imported with no alpha
// mode at all and rendered fully opaque, showing the black that sits under a
// Fallout texture's transparent texels.
//
// Five blocks: root NiNode -> middle NiNode (carrying the alpha property ref)
// -> NiTriShape -> NiTriShapeData, plus the NiAlphaProperty itself.
void testNifParserInheritsPropertiesFromParentNodes() {
    const std::array<float, 9> identityRotation{1, 0, 0, 0, 1, 0, 0, 0, 1};

    std::vector<std::uint8_t> rootBlock;
    appendAvObjectPrefix(rootBlock, {0.0f, 0.0f, 0.0f}, identityRotation, 1.0f);
    appendPod(rootBlock, static_cast<std::uint32_t>(1));
    appendPod(rootBlock, static_cast<std::int32_t>(1));
    appendPod(rootBlock, static_cast<std::uint32_t>(0));

    // The middle node owns the alpha property (block 4); the shape below it
    // declares none of its own.
    std::vector<std::uint8_t> middleBlock;
    appendAvObjectPrefixWithProperty(
        middleBlock, {0.0f, 0.0f, 0.0f}, identityRotation, 1.0f, 4);
    appendPod(middleBlock, static_cast<std::uint32_t>(1));
    appendPod(middleBlock, static_cast<std::int32_t>(2));
    appendPod(middleBlock, static_cast<std::uint32_t>(0));

    std::vector<std::uint8_t> triShapeBlock;
    appendAvObjectPrefix(triShapeBlock, {0.0f, 0.0f, 0.0f}, identityRotation, 1.0f);
    appendPod(triShapeBlock, static_cast<std::int32_t>(3));

    std::vector<std::uint8_t> dataBlock;
    appendPod(dataBlock, static_cast<std::int32_t>(0));
    appendPod(dataBlock, static_cast<std::uint16_t>(3));
    appendPod(dataBlock, static_cast<std::uint8_t>(0));
    appendPod(dataBlock, static_cast<std::uint8_t>(0));
    appendPod(dataBlock, static_cast<std::uint8_t>(1));
    for (int v = 0; v < 3; ++v) {
        appendPod(dataBlock, 0.0f);
        appendPod(dataBlock, 0.0f);
        appendPod(dataBlock, 0.0f);
    }
    appendPod(dataBlock, static_cast<std::uint16_t>(0));
    appendPod(dataBlock, static_cast<std::uint8_t>(0));
    appendPod(dataBlock, 0.0f);
    appendPod(dataBlock, 0.0f);
    appendPod(dataBlock, 0.0f);
    appendPod(dataBlock, 0.0f);
    appendPod(dataBlock, static_cast<std::uint8_t>(0));
    appendPod(dataBlock, static_cast<std::uint16_t>(0));
    appendPod(dataBlock, static_cast<std::int32_t>(-1));
    appendPod(dataBlock, static_cast<std::uint16_t>(1));
    appendPod(dataBlock, static_cast<std::uint32_t>(3));
    appendPod(dataBlock, static_cast<std::uint8_t>(1));
    appendPod(dataBlock, static_cast<std::uint16_t>(0));
    appendPod(dataBlock, static_cast<std::uint16_t>(1));
    appendPod(dataBlock, static_cast<std::uint16_t>(2));
    appendPod(dataBlock, static_cast<std::uint16_t>(0));

    // NiAlphaProperty: NiObjectNET prefix, then 16-bit flags and a threshold
    // byte. 0x12ed is blend=1 test=1 -- the combination retail Goodsprings
    // ships on 351 shapes -- and 100 is its most common threshold.
    std::vector<std::uint8_t> alphaBlock;
    appendPod(alphaBlock, static_cast<std::int32_t>(-1));   // nameRef
    appendPod(alphaBlock, static_cast<std::uint32_t>(0));   // numExtraData
    appendPod(alphaBlock, static_cast<std::int32_t>(-1));   // controllerRef
    appendPod(alphaBlock, static_cast<std::uint16_t>(0x12edu));
    appendPod(alphaBlock, static_cast<std::uint8_t>(100));  // threshold

    std::vector<std::uint8_t> fileBytes;
    const std::string headerLine = "Gamebryo File Format, Version 20.2.0.7";
    fileBytes.insert(fileBytes.end(), headerLine.begin(), headerLine.end());
    fileBytes.push_back('\n');
    appendPod(fileBytes, static_cast<std::uint32_t>(0x14020007u));
    appendPod(fileBytes, static_cast<std::uint8_t>(1));
    appendPod(fileBytes, static_cast<std::uint32_t>(11));
    appendPod(fileBytes, static_cast<std::uint32_t>(5));   // numBlocks
    appendPod(fileBytes, static_cast<std::uint32_t>(34));  // userVersion2
    appendSizedString8(fileBytes, "");
    appendSizedString8(fileBytes, "");
    appendSizedString8(fileBytes, "");
    appendPod(fileBytes, static_cast<std::uint16_t>(4));   // numBlockTypes
    appendSizedString32(fileBytes, "NiNode");
    appendSizedString32(fileBytes, "NiTriShape");
    appendSizedString32(fileBytes, "NiTriShapeData");
    appendSizedString32(fileBytes, "NiAlphaProperty");
    appendPod(fileBytes, static_cast<std::uint16_t>(0));  // block 0 -> NiNode
    appendPod(fileBytes, static_cast<std::uint16_t>(0));  // block 1 -> NiNode
    appendPod(fileBytes, static_cast<std::uint16_t>(1));  // block 2 -> NiTriShape
    appendPod(fileBytes, static_cast<std::uint16_t>(2));  // block 3 -> NiTriShapeData
    appendPod(fileBytes, static_cast<std::uint16_t>(3));  // block 4 -> NiAlphaProperty
    appendPod(fileBytes, static_cast<std::uint32_t>(rootBlock.size()));
    appendPod(fileBytes, static_cast<std::uint32_t>(middleBlock.size()));
    appendPod(fileBytes, static_cast<std::uint32_t>(triShapeBlock.size()));
    appendPod(fileBytes, static_cast<std::uint32_t>(dataBlock.size()));
    appendPod(fileBytes, static_cast<std::uint32_t>(alphaBlock.size()));
    appendPod(fileBytes, static_cast<std::uint32_t>(0));  // numStrings
    appendPod(fileBytes, static_cast<std::uint32_t>(0));  // maxStringLength
    appendPod(fileBytes, static_cast<std::uint32_t>(0));  // numGroups

    fileBytes.insert(fileBytes.end(), rootBlock.begin(), rootBlock.end());
    fileBytes.insert(fileBytes.end(), middleBlock.begin(), middleBlock.end());
    fileBytes.insert(fileBytes.end(), triShapeBlock.begin(), triShapeBlock.end());
    fileBytes.insert(fileBytes.end(), dataBlock.begin(), dataBlock.end());
    fileBytes.insert(fileBytes.end(), alphaBlock.begin(), alphaBlock.end());
    appendPod(fileBytes, static_cast<std::uint32_t>(1));  // Num Roots
    appendPod(fileBytes, static_cast<std::int32_t>(0));

    odai::importer::bethesda::NifModel model;
    std::string error;
    expectTrue(
        odai::importer::bethesda::parseNifStaticMesh(fileBytes, model, error),
        "A NIF whose alpha property sits on a parent node still parses");
    expectTrue(model.shapes.size() == 1, "One shape comes out of the fixture");
    if (model.shapes.size() == 1) {
        const odai::importer::bethesda::NifShape& shape = model.shapes.front();
        expectTrue(
            shape.alphaTest,
            "An alpha property on a PARENT node applies to the shape beneath it");
        expectTrue(
            shape.alphaThreshold == 100,
            "The inherited property's authored threshold comes with it, not the default 128");
        // 0x12ed sets both bits, and blend+test means cutout in this reader
        // (see readNiAlphaProperty): the test defines the silhouette and the
        // diffuse alpha is a specular mask, not an opacity ramp.
        expectTrue(
            !shape.alphaBlend,
            "blend+test still resolves to cutout when inherited, exactly as when owned");
    }
    // The same inherited property also carries the authored blend factors.
    // Keep the source-alpha glass case distinct from additive light shafts.
    const std::size_t flagOffset = fileBytes.size() - 8u - 3u;
    for (const std::uint16_t flags : {0x100du, 0x10edu}) {
        fileBytes[flagOffset] = static_cast<std::uint8_t>(flags);
        fileBytes[flagOffset + 1u] = static_cast<std::uint8_t>(flags >> 8u);
        model = {};
        expectTrue(odai::importer::bethesda::parseNifStaticMesh(fileBytes, model, error),
                   "Inherited blended fixture parses");
        expectTrue(model.shapes.size() == 1u, "Blended fixture retains its shape");
        if (model.shapes.size() == 1u) {
            expectTrue(model.shapes[0].alphaBlend, "Blended fixture remains transparent");
            const auto expected = flags == 0x100du
                ? odai::importer::ImportedBlendMode::Additive
                : odai::importer::ImportedBlendMode::Alpha;
            expectTrue(model.shapes[0].blendMode == expected,
                       "Inherited authored additive and alpha factors remain distinct");
        }
    }

}

// An index past the block's own vertices does NOT fault and does not draw
// nothing: shapes are merged into one vertex buffer downstream, so it resolves
// to a neighbouring shape's vertex and draws a triangle stretched between two
// unrelated meshes. No retail file in either game contains one -- measured 0
// across 20746 FalloutNV and 6399 Oblivion meshes -- which is exactly why this
// has to be synthetic: there is nothing in the shipped data to catch it.
void testNifParserRejectsUnusableTriangles() {
    const std::array<float, 9> identityRotation{1, 0, 0, 0, 1, 0, 0, 0, 1};

    std::vector<std::uint8_t> rootBlock;
    appendAvObjectPrefix(rootBlock, {0.0f, 0.0f, 0.0f}, identityRotation, 1.0f);
    appendPod(rootBlock, static_cast<std::uint32_t>(1));   // numChildren
    appendPod(rootBlock, static_cast<std::int32_t>(1));    // child -> the shape
    appendPod(rootBlock, static_cast<std::uint32_t>(0));   // numEffects

    std::vector<std::uint8_t> triShapeBlock;
    appendAvObjectPrefix(triShapeBlock, {0.0f, 0.0f, 0.0f}, identityRotation, 1.0f);
    appendPod(triShapeBlock, static_cast<std::int32_t>(2));  // data -> block 2

    // Three vertices, three triangles: one usable, one naming vertex 9 in a
    // three-vertex block, one naming vertex 1 twice.
    std::vector<std::uint8_t> dataBlock;
    appendPod(dataBlock, static_cast<std::int32_t>(0));     // groupId
    appendPod(dataBlock, static_cast<std::uint16_t>(3));    // numVertices
    appendPod(dataBlock, static_cast<std::uint8_t>(0));     // keepFlags
    appendPod(dataBlock, static_cast<std::uint8_t>(0));     // compressFlags
    appendPod(dataBlock, static_cast<std::uint8_t>(1));     // hasVertices
    for (int v = 0; v < 3; ++v) {
        appendPod(dataBlock, static_cast<float>(v));
        appendPod(dataBlock, 0.0f);
        appendPod(dataBlock, 0.0f);
    }
    appendPod(dataBlock, static_cast<std::uint16_t>(0));    // vector flags
    appendPod(dataBlock, static_cast<std::uint8_t>(0));     // hasNormals
    appendPod(dataBlock, 0.0f);                             // bound centre x
    appendPod(dataBlock, 0.0f);
    appendPod(dataBlock, 0.0f);
    appendPod(dataBlock, 0.0f);                             // bound radius
    appendPod(dataBlock, static_cast<std::uint8_t>(0));     // hasVertexColors
    appendPod(dataBlock, static_cast<std::uint16_t>(0));    // consistency flags
    appendPod(dataBlock, static_cast<std::int32_t>(-1));    // additional data
    appendPod(dataBlock, static_cast<std::uint16_t>(3));    // numTriangles
    appendPod(dataBlock, static_cast<std::uint32_t>(9));    // numTrianglePoints
    appendPod(dataBlock, static_cast<std::uint8_t>(1));     // hasTriangles
    const std::uint16_t triangles[9] = {0, 1, 2, 0, 1, 9, 1, 1, 2};
    for (const std::uint16_t index : triangles) {
        appendPod(dataBlock, index);
    }
    appendPod(dataBlock, static_cast<std::uint16_t>(0));    // numMatchGroups

    std::vector<std::uint8_t> fileBytes;
    const std::string headerLine = "Gamebryo File Format, Version 20.2.0.7";
    fileBytes.insert(fileBytes.end(), headerLine.begin(), headerLine.end());
    fileBytes.push_back('\n');
    appendPod(fileBytes, static_cast<std::uint32_t>(0x14020007u));
    appendPod(fileBytes, static_cast<std::uint8_t>(1));
    appendPod(fileBytes, static_cast<std::uint32_t>(11));
    appendPod(fileBytes, static_cast<std::uint32_t>(3));   // numBlocks
    appendPod(fileBytes, static_cast<std::uint32_t>(34));  // userVersion2
    appendSizedString8(fileBytes, "");
    appendSizedString8(fileBytes, "");
    appendSizedString8(fileBytes, "");
    appendPod(fileBytes, static_cast<std::uint16_t>(3));   // numBlockTypes
    appendSizedString32(fileBytes, "NiNode");
    appendSizedString32(fileBytes, "NiTriShape");
    appendSizedString32(fileBytes, "NiTriShapeData");
    appendPod(fileBytes, static_cast<std::uint16_t>(0));
    appendPod(fileBytes, static_cast<std::uint16_t>(1));
    appendPod(fileBytes, static_cast<std::uint16_t>(2));
    appendPod(fileBytes, static_cast<std::uint32_t>(rootBlock.size()));
    appendPod(fileBytes, static_cast<std::uint32_t>(triShapeBlock.size()));
    appendPod(fileBytes, static_cast<std::uint32_t>(dataBlock.size()));
    appendPod(fileBytes, static_cast<std::uint32_t>(0));   // numStrings
    appendPod(fileBytes, static_cast<std::uint32_t>(0));   // maxStringLength
    appendPod(fileBytes, static_cast<std::uint32_t>(0));   // numGroups

    fileBytes.insert(fileBytes.end(), rootBlock.begin(), rootBlock.end());
    fileBytes.insert(fileBytes.end(), triShapeBlock.begin(), triShapeBlock.end());
    fileBytes.insert(fileBytes.end(), dataBlock.begin(), dataBlock.end());
    appendPod(fileBytes, static_cast<std::uint32_t>(1));   // Num Roots
    appendPod(fileBytes, static_cast<std::int32_t>(0));

    odai::importer::bethesda::NifModel model;
    std::string error;
    expectTrue(
        odai::importer::bethesda::parseNifStaticMesh(fileBytes, model, error),
        "A shape carrying an unusable triangle still parses -- the shape is not lost");
    expectTrue(model.outOfRangeTriangleCount == 1u,
               "The triangle naming a vertex the block does not have is counted");
    expectTrue(model.degenerateTriangleCount == 1u,
               "The triangle naming one vertex twice is counted");
    expectTrue(model.shapes.size() == 1u, "The shape survives with its usable geometry");
    if (model.shapes.size() == 1u) {
        const odai::importer::bethesda::NifShape& shape = model.shapes.front();
        expectTrue(shape.triangleIndices.size() == 3u,
                   "Only the one usable triangle reaches the shape");
        // Dropping the individual triangle, not the shape: one bad index in a
        // rock should cost one triangle, not the rock.
        expectTrue(shape.positions.size() == 9u,
                   "Rejecting triangles does not disturb the vertex array they indexed");
    }
}

void testNifParserRejectsImplausibleChildCount() {
    const std::array<float, 9> identityRotation{1, 0, 0, 0, 1, 0, 0, 0, 1};
    std::vector<std::uint8_t> rootBlock;
    appendAvObjectPrefix(rootBlock, {0.0f, 0.0f, 0.0f}, identityRotation, 1.0f);
    appendPod(rootBlock, static_cast<std::uint32_t>(0xFFFFFFFFu));  // numChildren
    appendPod(rootBlock, static_cast<std::uint32_t>(0));

    std::vector<std::uint8_t> fileBytes;
    const std::string headerLine = "Gamebryo File Format, Version 20.2.0.7";
    fileBytes.insert(fileBytes.end(), headerLine.begin(), headerLine.end());
    fileBytes.push_back('\n');
    appendPod(fileBytes, static_cast<std::uint32_t>(0x14020007u));
    appendPod(fileBytes, static_cast<std::uint8_t>(1));
    appendPod(fileBytes, static_cast<std::uint32_t>(11));
    appendPod(fileBytes, static_cast<std::uint32_t>(1));   // numBlocks
    appendPod(fileBytes, static_cast<std::uint32_t>(34));
    appendSizedString8(fileBytes, "");
    appendSizedString8(fileBytes, "");
    appendSizedString8(fileBytes, "");
    appendPod(fileBytes, static_cast<std::uint16_t>(1));
    appendSizedString32(fileBytes, "NiNode");
    appendPod(fileBytes, static_cast<std::uint16_t>(0));
    appendPod(fileBytes, static_cast<std::uint32_t>(rootBlock.size()));
    appendPod(fileBytes, static_cast<std::uint32_t>(0));
    appendPod(fileBytes, static_cast<std::uint32_t>(0));
    appendPod(fileBytes, static_cast<std::uint32_t>(0));
    fileBytes.insert(fileBytes.end(), rootBlock.begin(), rootBlock.end());

    odai::importer::bethesda::NifModel model;
    std::string error;
    // Must return without allocating; whether it reports success with no shapes
    // is immaterial, the point is that it does not try to size a vector from a
    // count the block cannot possibly contain.
    odai::importer::bethesda::parseNifStaticMesh(fileBytes, model, error);
    expectTrue(model.nodeParseFailedCount == 1u,
               "An impossible child count is rejected and counted, not allocated");
    expectTrue(model.shapes.empty(), "No geometry is invented from a rejected node");
}

// onRecordHeader must be able to reject a record before its body is touched.
// The load-bearing case is a compressed record: if the skip happened after
// decompression it would save nothing, so this fixture makes the skipped
// record's payload deliberately un-inflatable. A walk that succeeds proves
// the body was never read.
void testEsmReaderSkipsRecordsByHeader() {
    namespace fs = std::filesystem;
    constexpr std::uint32_t kRecordFlagCompressed = 0x00040000u;

    const auto keptRecord =
        buildRecord("STAT", 0x00000001u, 0u, buildSubrecord("EDID", stringPayload("Kept")));

    // Claims 4096 decompressed bytes but carries garbage where the zlib
    // stream should be. Inflating this would fail the whole walk.
    std::vector<std::uint8_t> poisonData;
    appendPod(poisonData, static_cast<std::uint32_t>(4096));
    for (int i = 0; i < 64; ++i) {
        poisonData.push_back(static_cast<std::uint8_t>(0xA5u));
    }
    const auto skippedRecord = buildRecord("LAND", 0x00000002u, kRecordFlagCompressed, poisonData);

    std::vector<std::uint8_t> content;
    content.insert(content.end(), keptRecord.begin(), keptRecord.end());
    content.insert(content.end(), skippedRecord.begin(), skippedRecord.end());
    const auto group = buildGroup("STAT", 0, content);

    const fs::path esmPath = fs::temp_directory_path() / "odai_fnv_skip_test.esm";
    {
        std::ofstream out(esmPath, std::ios::binary | std::ios::trunc);
        out.write(reinterpret_cast<const char*>(group.data()), static_cast<std::streamsize>(group.size()));
    }

    odai::importer::bethesda::EsmReader reader;
    expectTrue(reader.open(esmPath), "ESM for the header-skip test opens");

    std::vector<std::string> seenTypes;
    std::vector<std::string> offeredTypes;
    odai::importer::bethesda::EsmReader::Visitor visitor;
    visitor.onRecordHeader = [&](const odai::importer::bethesda::EsmRecordHeaderView& header) {
        offeredTypes.emplace_back(header.type);
        return header.type != "LAND";
    };
    visitor.onRecord = [&](const odai::importer::bethesda::EsmRecordView& record) {
        seenTypes.push_back(record.type);
    };

    expectTrue(reader.walk(visitor), "Walk succeeds without inflating the record its filter rejected");
    expectTrue(offeredTypes.size() == 2u, "Both record headers are offered to the filter");
    expectTrue(seenTypes.size() == 1u && seenTypes[0] == "STAT",
               "Only the accepted record is materialized");

    fs::remove(esmPath);
}

// A compressed record whose deflate stream is intact but whose adler32
// trailer is damaged must still be read, and must be counted rather than
// silently accepted. Retail FalloutNV.esm contains exactly one such record;
// treating it as fatal aborted the whole 245 MB walk over one bad byte.
void testEsmReaderToleratesCorruptChecksum() {
    namespace fs = std::filesystem;
    constexpr std::uint32_t kRecordFlagCompressed = 0x00040000u;

    const auto innerSubrecords = buildSubrecord("EDID", stringPayload("DamagedChecksum"));
    const auto goodStream = zlibCompress(innerSubrecords);
    const auto damagedStream = corruptZlibChecksum(goodStream);
    expectTrue(damagedStream != goodStream, "Fixture actually damaged the zlib trailer");

    std::vector<std::uint8_t> recordData;
    appendPod(recordData, static_cast<std::uint32_t>(innerSubrecords.size()));
    recordData.insert(recordData.end(), damagedStream.begin(), damagedStream.end());

    const auto record = buildRecord("LAND", 0x00150FC0u, kRecordFlagCompressed, recordData);
    const auto group = buildGroup("LAND", 0, record);

    const fs::path esmPath = fs::temp_directory_path() / "odai_fnv_checksum_test.esm";
    {
        std::ofstream out(esmPath, std::ios::binary | std::ios::trunc);
        out.write(reinterpret_cast<const char*>(group.data()), static_cast<std::streamsize>(group.size()));
    }

    odai::importer::bethesda::EsmReader reader;
    expectTrue(reader.open(esmPath), "ESM with a damaged checksum opens");

    std::vector<std::string> editorIds;
    odai::importer::bethesda::EsmReader::Visitor visitor;
    visitor.onRecord = [&](const odai::importer::bethesda::EsmRecordView& view) {
        for (const auto& subrecord : view.subrecords) {
            if (subrecord.type == "EDID") {
                editorIds.emplace_back(reinterpret_cast<const char*>(subrecord.data));
            }
        }
    };

    expectTrue(reader.walk(visitor), "Walk survives a record with a damaged zlib trailer");
    expectTrue(editorIds.size() == 1u && editorIds[0] == "DamagedChecksum",
               "Damaged-trailer record still decodes its full declared payload");
    expectTrue(reader.toleratedChecksumFailures() == 1u,
               "Damaged trailer is counted as tolerated, not silently ignored");

    fs::remove(esmPath);
}

// Run against both retail archive shapes: Fallout - Meshes.bsa (flags 0x87,
// no embedded names) and Fallout - Textures.bsa (flags 0x107, embedded names).
// The embedded-name variant is the one that silently returned garbage before
// the reader handled flag 0x100, so both must be covered.
void testBsaArchiveReadsFoldersAndFiles(bool embedFileNames) {
    namespace fs = std::filesystem;
    const std::string label = embedFileNames ? " [embedded names]" : " [plain]";
    const std::string uncompressedContent = "NIF-DATA-PLACEHOLDER";
    const std::string compressedContent(4096, 'T');  // long, repetitive: compresses well

    const std::vector<std::uint8_t> archiveBytes =
        buildSyntheticBsa(uncompressedContent, compressedContent, embedFileNames);
    const fs::path archivePath = fs::temp_directory_path() / "odai_fnv_test.bsa";
    {
        std::ofstream out(archivePath, std::ios::binary | std::ios::trunc);
        out.write(reinterpret_cast<const char*>(archiveBytes.data()), static_cast<std::streamsize>(archiveBytes.size()));
    }

    odai::importer::bethesda::BsaArchive archive;
    expectTrue(archive.open(archivePath), "Synthetic BSA archive opens" + label);
    expectTrue(archive.files().size() == 2u, "Synthetic BSA archive exposes both files" + label);

    // Folder-prefix filtering. The fixture has one file under "meshes\\x" and
    // one under "textures\\x", which is enough to prove the filter keeps the
    // matching folder, drops the other, and -- the part that actually breaks if
    // the name block is mis-walked -- still resolves the kept file's NAME.
    // Filtered-out names must still be consumed from the sequential name block,
    // so a bug there shows up as the surviving entry having the wrong name
    // rather than as a missing entry.
    {
        odai::importer::bethesda::BsaArchive filtered;
        expectTrue(filtered.open(archivePath, "textures\\x"),
                   "BSA opens with a folder filter" + label);
        expectTrue(filtered.files().size() == 1u,
                   "folder filter keeps only the matching folder" + label);
        expectTrue(filtered.find("textures\\x\\tx_wall_01.dds") != nullptr,
                   "the kept entry still resolves by its full path" + label);
        expectTrue(filtered.find("meshes\\x\\ex_wall_01.nif") == nullptr,
                   "the filtered-out entry is absent" + label);

        // Case-insensitive, and an unmatched prefix yields an empty index
        // rather than silently falling back to everything.
        odai::importer::bethesda::BsaArchive mixedCase;
        expectTrue(mixedCase.open(archivePath, "TEXTURES\\X") && mixedCase.files().size() == 1u,
                   "folder filter is case-insensitive" + label);
        odai::importer::bethesda::BsaArchive noMatch;
        expectTrue(noMatch.open(archivePath, "sound\\voice") && noMatch.files().empty(),
                   "a prefix matching nothing indexes nothing" + label);
    }

    const auto* meshEntry = archive.find("meshes\\x\\ex_wall_01.nif");
    expectTrue(meshEntry != nullptr, "BSA lookup finds the mesh entry by virtual path" + label);
    expectTrue(meshEntry != nullptr && !meshEntry->compressed, "Uncompressed entry is not marked compressed" + label);

    const auto* meshEntryMixedCase = archive.find("Meshes/X/EX_WALL_01.NIF");
    expectTrue(meshEntryMixedCase != nullptr, "BSA lookup is case-insensitive and slash-normalized" + label);

    std::vector<std::uint8_t> meshBytes;
    expectTrue(meshEntry != nullptr && archive.extract(*meshEntry, meshBytes), "Uncompressed entry extracts" + label);
    expectTrue(
        std::string(meshBytes.begin(), meshBytes.end()) == uncompressedContent,
        "Uncompressed entry bytes match the source content" + label);

    const auto* textureEntry = archive.find("textures\\x\\tx_wall_01.dds");
    expectTrue(textureEntry != nullptr, "BSA lookup finds the texture entry by virtual path" + label);
    expectTrue(textureEntry != nullptr && textureEntry->compressed, "Compressed entry is marked compressed" + label);

    std::vector<std::uint8_t> textureBytes;
    expectTrue(textureEntry != nullptr && archive.extract(*textureEntry, textureBytes),
               "Compressed entry inflates" + label);
    expectTrue(
        std::string(textureBytes.begin(), textureBytes.end()) == compressedContent,
        "Inflated entry bytes match the original content" + label);

    auto copiedArchive = archive;
    const auto copiedEntry = *textureEntry;
    expectTrue(!archive.open(archivePath.string() + ".missing"), "failed reopen clears the old read handle" + label);
    std::string readError;
    expectTrue(copiedArchive.extract(copiedEntry, textureBytes, readError) &&
               std::string(textureBytes.begin(), textureBytes.end()) == compressedContent,
               "archive copies retain their immutable read handle after another copy reopens" + label);
#ifndef _WIN32
    const auto movedPath = archivePath.string() + ".moved";
    fs::rename(archivePath, movedPath);
    expectTrue(copiedArchive.extract(copiedEntry, textureBytes, readError) &&
               std::string(textureBytes.begin(), textureBytes.end()) == compressedContent,
               "positional extraction uses the pinned archive without reopening its pathname" + label);
    fs::rename(movedPath, archivePath);
#endif
    auto invalidEntry = copiedEntry;
    invalidEntry.dataOffset = std::numeric_limits<decltype(invalidEntry.dataOffset)>::max();
    expectTrue(!copiedArchive.extract(invalidEntry, textureBytes, readError),
               "out-of-range positional offsets fail safely" + label);
    fs::resize_file(archivePath, archiveBytes.size() - 1);
    expectTrue(!copiedArchive.extract(copiedEntry, textureBytes, readError),
               "a truncated payload fails without a mapped-memory fault" + label);

    fs::remove(archivePath);
}

// Oblivion ships BSA v103. Its structures are byte-identical to v104, so the
// only thing worth pinning is the one difference: v103 sets kEmbedFileNames
// (0x100) in archiveFlags — "Oblivion - Meshes.bsa" is 0x787 — while writing
// no embedded name in any data block. The fixture reproduces exactly that
// contradiction, which the v104 reader would resolve by eating the first
// 1 + N payload bytes and failing every inflate with "incorrect header check".
void testBsaArchiveReadsOblivionV103() {
    namespace fs = std::filesystem;
    const std::string uncompressedContent = "NIF-DATA-PLACEHOLDER";
    const std::string compressedContent(4096, 'T');

    const std::vector<std::uint8_t> archiveBytes = buildSyntheticBsa(
        uncompressedContent, compressedContent,
        /*embedFileNames=*/false, /*version=*/103u, /*declareEmbeddedNames=*/true);
    const fs::path archivePath = fs::temp_directory_path() / "odai_oblivion_test.bsa";
    {
        std::ofstream out(archivePath, std::ios::binary | std::ios::trunc);
        out.write(reinterpret_cast<const char*>(archiveBytes.data()),
                  static_cast<std::streamsize>(archiveBytes.size()));
    }

    std::uint32_t peekedFlags = 0;
    expectTrue(odai::importer::bethesda::peekBsaContentFlags(archivePath, peekedFlags),
               "peekBsaContentFlags accepts a v103 archive");

    odai::importer::bethesda::BsaArchive archive;
    expectTrue(archive.open(archivePath), "v103 BSA archive opens");
    expectTrue(archive.files().size() == 2u, "v103 BSA exposes both files");

    const auto* meshEntry = archive.find("meshes\\x\\ex_wall_01.nif");
    std::vector<std::uint8_t> meshBytes;
    expectTrue(meshEntry != nullptr && archive.extract(*meshEntry, meshBytes),
               "v103 uncompressed entry extracts");
    expectTrue(std::string(meshBytes.begin(), meshBytes.end()) == uncompressedContent,
               "v103 uncompressed bytes are not shortened by a phantom embedded name");

    const auto* textureEntry = archive.find("textures\\x\\tx_wall_01.dds");
    std::vector<std::uint8_t> textureBytes;
    expectTrue(textureEntry != nullptr && archive.extract(*textureEntry, textureBytes),
               "v103 compressed entry inflates");
    expectTrue(std::string(textureBytes.begin(), textureBytes.end()) == compressedContent,
               "v103 inflated bytes match the original content");

    fs::remove(archivePath);
}

// The background asset pipeline. Two claims are made in comments elsewhere and
// both are load-bearing for streaming, so both are proved here rather than
// asserted: that BsaArchive::extract() is safe to call concurrently on one
// archive, and that the loader never starts two loads for the same asset.
void testBsaLz4ExtractionLimits() {
    namespace fs = std::filesystem;
    using namespace odai::importer::bethesda;
    const auto path = fs::temp_directory_path() / "odai_lz4_limits.bsa";
    const std::vector<std::uint8_t> frame{4, 0x22, 0x4d, 0x18, 0x60, 0x70, 0,
        3, 0, 0, 0x80, 'a', 'b', 'c', 0, 0, 0, 0};
    for (const auto& declared : {std::string("abc"), std::string()}) {
        const auto fixture = buildSyntheticBsa("", declared, true, 105, false, &frame);
        {
            std::ofstream stream(path, std::ios::binary | std::ios::trunc);
            stream.write(reinterpret_cast<const char*>(fixture.data()), fixture.size());
        }
        BsaArchive archive;
        expectTrue(archive.open(path), "v105 bounded extraction fixture opens");
        for (const auto& entry : archive.files()) {
            if (!entry.compressed) continue;
            std::vector<std::uint8_t> bytes;
            std::string error;
            expectTrue(!archive.extract(entry, bytes, error, {1024, 2}) && bytes.empty(),
                       "v105 LZ4 extraction respects output cap");
            const bool success = archive.extract(entry, bytes, error, {1024, 3});
            expectTrue(declared.empty() ? (!success && bytes.empty()) :
                       (success && std::string(bytes.begin(), bytes.end()) == declared),
                       "v105 validates exact container size including a declared zero");
        }
    }
    fs::remove(path);
}

void testBsaEmptyCompressedOutput() {
    namespace fs = std::filesystem;
    using namespace odai::importer::bethesda;
    const auto path = fs::temp_directory_path() / "odai_empty_compressed.bsa";
    const auto fixture = buildSyntheticBsa("", "", false);
    {
        std::ofstream stream(path, std::ios::binary | std::ios::trunc);
        stream.write(reinterpret_cast<const char*>(fixture.data()), fixture.size());
    }
    BsaArchive archive;
    expectTrue(archive.open(path), "empty compressed BSA fixture opens");
    for (const auto& entry : archive.files()) {
        std::vector<std::uint8_t> bytes{99};
        std::string error;
        expectTrue(archive.extract(entry, bytes, error, {1024, 0}) && bytes.empty() && error.empty(),
                   "stored and zlib empty assets decode with a zero output cap");
    }
    fs::remove(path);
}

void testAsyncAssetLoaderDeduplicatesAndLoadsConcurrently() {
    namespace fs = std::filesystem;
    using namespace odai::importer::bethesda;

    const std::string uncompressedContent = "NIF-DATA-PLACEHOLDER";
    const std::string compressedContent(4096, 'T');
    const std::vector<std::uint8_t> archiveBytes =
        buildSyntheticBsa(uncompressedContent, compressedContent, /*embedFileNames=*/false);

    const fs::path dataDir = fs::temp_directory_path() / "odai_fnv_asset_source_test";
    std::error_code cleanupError;
    fs::remove_all(dataDir, cleanupError);
    fs::create_directories(dataDir, cleanupError);
    {
        std::ofstream out(dataDir / "Test.bsa", std::ios::binary | std::ios::trunc);
        out.write(
            reinterpret_cast<const char*>(archiveBytes.data()),
            static_cast<std::streamsize>(archiveBytes.size()));
    }

    FalloutAssetSource source;
    expectTrue(source.open(dataDir), "asset source opens the data directory");
    expectTrue(source.archiveCount() == 1u, "asset source indexes the synthetic archive");
    const auto inventory=source.virtualPaths();
    expectTrue(inventory==std::vector<std::string>{"meshes\\x\\ex_wall_01.nif","textures\\x\\tx_wall_01.dds"},
               "asset inventory is canonical, sorted, and omits archive containers");

    std::string error;
    std::vector<std::uint8_t> meshBytes;
    expectTrue(
        source.resolveMesh("x\\ex_wall_01.nif", meshBytes, error),
        ("asset source resolves a mesh from the archive: " + error).c_str());
    expectTrue(
        std::string(meshBytes.begin(), meshBytes.end()) == uncompressedContent,
        "resolved mesh bytes match the archive content");

    std::vector<std::uint8_t> textureBytes;
    expectTrue(
        source.resolveTexture("x\\tx_wall_01.dds", textureBytes, error),
        ("asset source resolves and inflates a texture: " + error).c_str());
    expectTrue(
        std::string(textureBytes.begin(), textureBytes.end()) == compressedContent,
        "resolved texture bytes match the original content");

    // A path that is not in the archive must fail cleanly with an error, not
    // return stale bytes from the previous call.
    std::vector<std::uint8_t> missingBytes{1, 2, 3};
    expectTrue(
        !source.resolveMesh("x\\does_not_exist.nif", missingBytes, error),
        "resolving a missing mesh fails");
    expectTrue(!error.empty(), "a failed resolve reports why");

    {
        BsaArchive archive;
        expectTrue(archive.open(dataDir / "Test.bsa"), "bounded extraction fixture opens");
        const BsaFileEntry* entry = nullptr;
        // Use the indexed compressed entry rather than assuming a fixture path.
        for (const auto& file : archive.files()) if (file.compressed) entry = &file;
        std::vector<std::uint8_t> bytes{1, 2, 3};
        expectTrue(entry && !archive.extract(*entry, bytes, error, {8, 8192}) && bytes.empty(),
                   "compressed input cap rejects before allocation and clears previous output");
        expectTrue(entry && !archive.extract(*entry, bytes, error, {8192, 16}) && bytes.empty(),
                   "zlib declared output above cap is rejected before allocation");
        expectTrue(entry && archive.extract(*entry, bytes, error, {8192, 4096}) &&
                   std::string(bytes.begin(), bytes.end()) == compressedContent,
                   "zlib output at the cap remains byte exact");
        BsaExtractionMetrics metrics;
        expectTrue(entry && archive.extract(*entry, bytes, error, {8192, 4096}, &metrics) &&
                   metrics.readObserved && metrics.decodeObserved && metrics.codec == 1 &&
                   metrics.requestedBytes == entry->sizeOnDisk &&
                   metrics.completedBytes == metrics.requestedBytes && metrics.readCalls == 1 &&
                   metrics.serviceMs >= metrics.readMs && metrics.serviceMs >= metrics.decodeMs,
                   "compressed extraction accounts complete read bytes separately from decode");
        expectTrue(entry && !archive.extract(*entry, bytes, error, {8, 4096}, &metrics) &&
                   !metrics.readObserved && !metrics.decodeObserved && metrics.readCalls == 0,
                   "pre-admission rejection leaves unobserved stages unavailable");
    }

    // Concurrency: hammer one archive from every worker at once. If extract()
    // were not thread safe this is where it would corrupt bytes or crash --
    // the compressed entry in particular runs a zlib inflate per call.
    {
        odai::core::JobSystem jobs(8);
        std::atomic<int> mismatches{0};
        std::atomic<int> completed{0};
        for (int i = 0; i < 200; ++i) {
            const bool wantTexture = (i % 2) == 0;
            jobs.enqueue([&source, &mismatches, &completed, wantTexture,
                          &uncompressedContent, &compressedContent]() {
                std::vector<std::uint8_t> bytes;
                std::string localError;
                const bool ok = wantTexture
                    ? source.resolveTexture("x\\tx_wall_01.dds", bytes, localError)
                    : source.resolveMesh("x\\ex_wall_01.nif", bytes, localError);
                const std::string& expected = wantTexture ? compressedContent : uncompressedContent;
                if (!ok || std::string(bytes.begin(), bytes.end()) != expected) {
                    ++mismatches;
                }
                ++completed;
            });
        }
        jobs.waitIdle();
        expectTrue(completed.load() == 200, "every concurrent resolve ran");
        expectTrue(
            mismatches.load() == 0,
            "200 concurrent resolves from one archive all produced correct bytes");
    }

    // Deduplication: many requests for one asset must start exactly one load.
    {
        odai::core::JobSystem jobs(4);
        AsyncAssetLoader loader(source, jobs);

        int startedByReturn = 0;
        for (int i = 0; i < 50; ++i) {
            if (loader.request(AssetKind::Mesh, "x\\ex_wall_01.nif", static_cast<std::uint64_t>(i))) {
                ++startedByReturn;
            }
        }
        loader.waitIdle();

        const AsyncAssetLoaderStats stats = loader.stats();
        expectTrue(
            stats.startedLoads == 1u,
            "50 requests for one mesh start exactly one background load");
        expectTrue(
            stats.deduplicatedRequests == 49u,
            "the other 49 requests are folded into the in-flight load");
        expectTrue(startedByReturn == 1, "request() reports which call actually started the load");

        std::vector<LoadedAsset> drained;
        loader.drainCompleted(drained);
        expectTrue(drained.size() == 1u, "exactly one result is delivered for the deduplicated load");
        expectTrue(
            drained.size() == 1u && drained[0].succeeded &&
                std::string(drained[0].bytes.begin(), drained[0].bytes.end()) == uncompressedContent,
            "the deduplicated load delivers the right bytes");
        // Case and separator differences must not defeat dedup: the ESM, the
        // NIFs and the BSA index all disagree about them for the same file.
        expectTrue(
            drained.size() == 1u && drained[0].key == "x\\ex_wall_01.nif",
            "the delivered key is the normalized path");
    }

    // Mixed-case and forward-slash spellings of one path are the same asset.
    {
        odai::core::JobSystem jobs(4);
        AsyncAssetLoader loader(source, jobs);
        loader.request(AssetKind::Mesh, "X\\EX_WALL_01.NIF");
        loader.request(AssetKind::Mesh, "x/ex_wall_01.nif");
        loader.request(AssetKind::Mesh, "x\\ex_wall_01.nif");
        loader.waitIdle();
        expectTrue(
            loader.stats().startedLoads == 1u,
            "case and separator variants of one path deduplicate to a single load");
    }

    // Generation: results requested before the world moved on are discarded.
    {
        odai::core::JobSystem jobs(4);
        AsyncAssetLoader loader(source, jobs);
        loader.request(AssetKind::Texture, "x\\tx_wall_01.dds");
        loader.waitIdle();
        loader.bumpGeneration();

        std::vector<LoadedAsset> drained;
        loader.drainCompleted(drained);
        expectTrue(drained.empty(), "results from an abandoned generation are not delivered");
        expectTrue(
            loader.stats().discardedResults == 1u,
            "discarded results are counted as wasted work rather than hidden");
    }

    // A failed load still completes and reports, rather than vanishing.
    {
        odai::core::JobSystem jobs(2);
        AsyncAssetLoader loader(source, jobs);
        loader.request(AssetKind::Mesh, "x\\nope.nif");
        loader.waitIdle();

        std::vector<LoadedAsset> drained;
        loader.drainCompleted(drained);
        expectTrue(drained.size() == 1u, "a failed load is still delivered");
        expectTrue(
            drained.size() == 1u && !drained[0].succeeded && !drained[0].error.empty(),
            "a failed load reports failure and why");
        expectTrue(loader.stats().failedLoads == 1u, "failed loads are counted");
    }

    fs::remove_all(dataDir, cleanupError);
}

// Mod directories: an installed texture pack has to beat the archives, and it
// has to do so on a case-sensitive filesystem. The second half is the whole
// reason mod roots are indexed rather than probed with exists() -- packs ship
// "Textures\" while NIFs ask for "textures\", and on ext4 those are two
// different paths.
void testModDirectoryOverridesArchives() {
    namespace fs = std::filesystem;
    using namespace odai::importer::bethesda;

    const std::string archiveMesh = "ARCHIVE-MESH";
    const std::string archiveTexture(4096, 'T');
    const std::vector<std::uint8_t> archiveBytes =
        buildSyntheticBsa(archiveMesh, archiveTexture, /*embedFileNames=*/false);

    const fs::path root = fs::temp_directory_path() / "odai_fnv_mod_dir_test";
    std::error_code cleanupError;
    fs::remove_all(root, cleanupError);

    const fs::path dataDir = root / "Data";
    fs::create_directories(dataDir, cleanupError);
    {
        std::ofstream out(dataDir / "Test.bsa", std::ios::binary | std::ios::trunc);
        out.write(
            reinterpret_cast<const char*>(archiveBytes.data()),
            static_cast<std::streamsize>(archiveBytes.size()));
    }

    // Deliberately capitalized the way a downloaded pack ships, and NOT the way
    // the archive path is spelled below.
    const fs::path modA = root / "ModA";
    fs::create_directories(modA / "Textures" / "X", cleanupError);
    {
        std::ofstream out(modA / "Textures" / "X" / "TX_Wall_01.dds", std::ios::binary);
        out << "MOD-A-TEXTURE";
    }

    const fs::path modB = root / "ModB";
    fs::create_directories(modB / "textures" / "x", cleanupError);
    {
        std::ofstream out(modB / "textures" / "x" / "tx_wall_01.dds", std::ios::binary);
        out << "MOD-B-TEXTURE";
    }

    {
        FalloutAssetSource source;
        expectTrue(source.open(dataDir), "asset source opens the data directory");
        expectTrue(
            !source.modFingerprint().empty(),
            "base asset manifest participates in cooked texture cache identity");

        expectTrue(source.addModDirectory(modA), "a readable mod directory is added");
        expectTrue(source.modDirectoryCount() == 1u, "the mod directory is counted");
        expectTrue(source.modFileCount() == 1u, "the mod directory is indexed recursively");

        std::string error;
        std::vector<std::uint8_t> bytes;
        // The request spells the path all lowercase; the file on disk does not.
        expectTrue(
            source.resolveTexture("textures\\x\\tx_wall_01.dds", bytes, error),
            ("a mod texture resolves despite case differing from the file on disk: " + error).c_str());
        expectTrue(
            std::string(bytes.begin(), bytes.end()) == "MOD-A-TEXTURE",
            "the mod's texture wins over the archive's");

        // The prefix-adding form of the same request must land on the same file.
        bytes.clear();
        expectTrue(
            source.resolveTexture("X\\TX_WALL_01.DDS", bytes, error),
            ("a mod texture resolves through the textures\\ prefix path: " + error).c_str());
        expectTrue(
            std::string(bytes.begin(), bytes.end()) == "MOD-A-TEXTURE",
            "an unprefixed, differently-cased request resolves to the same mod file");

        // Anything the mod does not carry still falls through to the archive.
        bytes.clear();
        expectTrue(
            source.resolveMesh("x\\ex_wall_01.nif", bytes, error),
            ("a mesh the mod does not override still resolves from the archive: " + error).c_str());
        expectTrue(
            std::string(bytes.begin(), bytes.end()) == archiveMesh,
            "the archive still serves what no mod overrides");

        const std::string fingerprintA = source.modFingerprint();
        expectTrue(!fingerprintA.empty(), "a mod set produces a non-empty fingerprint");

        // Load order: the last directory added wins, as a mod manager's would.
        expectTrue(source.addModDirectory(modB), "a second mod directory is added");
        bytes.clear();
        expectTrue(
            source.resolveTexture("textures\\x\\tx_wall_01.dds", bytes, error),
            ("the overridden texture still resolves: " + error).c_str());
        expectTrue(
            std::string(bytes.begin(), bytes.end()) == "MOD-B-TEXTURE",
            "the last mod directory added wins, matching the archive load-order rule");
        expectTrue(
            source.modFingerprint() != fingerprintA,
            "adding a mod changes the fingerprint, so a stale cell cache misses instead of "
            "serving art from before the mod was installed");
    }

    // An unreadable mod directory is reported rather than silently ignored, and
    // does not stop the base game from resolving.
    {
        FalloutAssetSource source;
        expectTrue(source.open(dataDir), "asset source opens the data directory");
        expectTrue(
            !source.addModDirectory(root / "does_not_exist"),
            "a missing mod directory fails rather than being silently accepted");
        expectTrue(!source.warnings().empty(), "a missing mod directory is reported");
        expectTrue(source.modDirectoryCount() == 0u, "a failed mod directory is not counted");

        std::string error;
        std::vector<std::uint8_t> bytes;
        expectTrue(
            source.resolveMesh("x\\ex_wall_01.nif", bytes, error),
            "the base game still resolves after a mod directory failed to load");
    }

    fs::remove_all(root, cleanupError);
}

// Load order and formID remapping. The mod index inside a plugin file is local
// to that file, so this is what decides whether a second plugin's records
// resolve to the right things or silently to the wrong ones.
//
// Synthetic plugins only -- a TES4 header is small enough to write by hand, and
// the point is the index arithmetic, not any real game data.
// A WTHR record is not one format across these games, and both differences are
// silent -- they produce a plausible-looking weather rather than an error.
//
//   FNAM is SIX floats in Fallout and FOUR in Oblivion: the day/night fog POWER
//   pair arrived with Fallout 3. Sizing the read at 24 left every Oblivion
//   weather with fogDayFar = 0, which a forced weather then publishes as the
//   aerial-perspective distance and fogs the frame flat from the near plane.
//
//   PNAM does not exist in Oblivion at all. Its cloud tints are the two NAM0
//   channels the Fallout docs call unused and the Oblivion CS calls
//   Clouds-Lower and Clouds-Upper. The tint IS the layer colour, so the zero
//   default does not render "untinted" -- it renders the clouds pure black.
//
// Both directions are asserted: the Fallout record must keep reading its own
// PNAM and its fog powers, or this fix trades one game's sky for the other's.
void testOblivionWeatherFogAndCloudTints() {
    namespace fs = std::filesystem;
    using namespace odai::importer::bethesda;

    constexpr auto kDay = static_cast<std::size_t>(FalloutWeatherTimeSlot::Day);
    constexpr auto kNoon = static_cast<std::size_t>(FalloutWeatherTimeSlot::Noon);

    const fs::path dataDir = fs::temp_directory_path() / "odai_fnv_weather_test";
    std::error_code cleanupError;
    fs::remove_all(dataDir, cleanupError);
    fs::create_directories(dataDir, cleanupError);

    // NAM0 rows are [color][slot]; `slots` is 4 for Oblivion/FO3 and 6 for NV.
    const auto buildColorTable = [](std::size_t rows, std::size_t slots,
                                    const std::vector<std::uint8_t>& redPerRow) {
        std::vector<std::uint8_t> out(rows * slots * 4u, 0u);
        for (std::size_t row = 0; row < rows; ++row) {
            for (std::size_t slot = 0; slot < slots; ++slot) {
                const std::size_t offset = ((row * slots) + slot) * 4u;
                // Red identifies the ROW, green the SLOT, so a read that lands
                // on the wrong channel or the wrong time of day is legible in
                // the failure rather than merely wrong.
                out[offset + 0u] = redPerRow[row];
                out[offset + 1u] = static_cast<std::uint8_t>(10u + slot);
                out[offset + 2u] = 0u;
            }
        }
        return out;
    };

    constexpr std::size_t kColorRows = static_cast<std::size_t>(FalloutWeatherColor::Count);
    std::vector<std::uint8_t> reds(kColorRows, 0u);
    for (std::size_t row = 0; row < kColorRows; ++row) {
        reds[row] = static_cast<std::uint8_t>(100u + row);
    }
    constexpr std::uint8_t kCloudsLowerRed = 102u;  // FalloutWeatherColor::CloudsLower
    constexpr std::uint8_t kCloudsUpperRed = 109u;  // FalloutWeatherColor::CloudsUpper

    // --- The Oblivion shape: 20-byte headers, 4 time slots, 16-byte FNAM, no PNAM.
    {
        constexpr auto kFormat = EsmPluginFormat::kOblivion;
        std::vector<std::uint8_t> body = buildSubrecord("EDID", stringPayload("TestOvercast"));
        const auto append = [&body](const std::vector<std::uint8_t>& part) {
            body.insert(body.end(), part.begin(), part.end());
        };
        append(buildSubrecord("DNAM", stringPayload("Sky\\CloudsUpper.dds")));
        append(buildSubrecord("CNAM", stringPayload("Sky\\CloudsLower.dds")));
        append(buildSubrecord("NAM0", buildColorTable(kColorRows, 4u, reds)));
        std::vector<std::uint8_t> fnam;
        appendPod(fnam, 2048.0f);    // fog day near
        appendPod(fnam, 150000.0f);  // fog day far
        appendPod(fnam, 2048.0f);    // fog night near
        appendPod(fnam, 130000.0f);  // fog night far
        append(buildSubrecord("FNAM", fnam));
        append(buildSubrecord("DATA", std::vector<std::uint8_t>(15, 0u)));

        std::vector<std::uint8_t> file = buildTes4Record({}, kFormat);
        const auto record = buildRecord("WTHR", 0x00038EECu, 0u, body, kFormat);
        const auto group = buildGroup("WTHR", 0, record, kFormat);
        file.insert(file.end(), group.begin(), group.end());
        std::ofstream out(dataDir / "Oblivion.esm", std::ios::binary | std::ios::trunc);
        out.write(reinterpret_cast<const char*>(file.data()),
                  static_cast<std::streamsize>(file.size()));
    }

    // --- The Fallout shape: 24-byte headers, 6 time slots, 24-byte FNAM, real PNAM.
    {
        constexpr auto kFormat = EsmPluginFormat::kFallout3;
        std::vector<std::uint8_t> body = buildSubrecord("EDID", stringPayload("TestMojave"));
        const auto append = [&body](const std::vector<std::uint8_t>& part) {
            body.insert(body.end(), part.begin(), part.end());
        };
        append(buildSubrecord("DNAM", stringPayload("Sky\\Layer0.dds")));
        // Layer 1 is the transparent placeholder nearly every real record uses
        // for an unused layer, so the emitted list has a HOLE in its indices.
        append(buildSubrecord("CNAM", stringPayload("Sky\\Alpha.dds")));
        append(buildSubrecord("ANAM", stringPayload("Sky\\Layer2.dds")));
        append(buildSubrecord("NAM0", buildColorTable(kColorRows, 6u, reds)));
        // PNAM: four layers x six slots. Red 200 + layer, so it cannot be
        // confused with any NAM0 row.
        std::vector<std::uint8_t> pnamReds(FalloutWeatherRecord::kCloudLayerCount, 0u);
        for (std::size_t layer = 0; layer < pnamReds.size(); ++layer) {
            pnamReds[layer] = static_cast<std::uint8_t>(200u + layer);
        }
        append(buildSubrecord(
            "PNAM", buildColorTable(FalloutWeatherRecord::kCloudLayerCount, 6u, pnamReds)));
        std::vector<std::uint8_t> fnam;
        appendPod(fnam, 1024.0f);    // fog day near
        appendPod(fnam, 90000.0f);   // fog day far
        appendPod(fnam, 512.0f);     // fog night near
        appendPod(fnam, 40000.0f);   // fog night far
        appendPod(fnam, 1.5f);       // fog day power
        appendPod(fnam, 2.5f);       // fog night power
        append(buildSubrecord("FNAM", fnam));
        append(buildSubrecord("DATA", std::vector<std::uint8_t>(15, 0u)));

        std::vector<std::uint8_t> file = buildTes4Record({}, kFormat);
        const auto record = buildRecord("WTHR", 0x00100200u, 0u, body, kFormat);
        const auto group = buildGroup("WTHR", 0, record, kFormat);
        file.insert(file.end(), group.begin(), group.end());
        std::ofstream out(dataDir / "FalloutNV.esm", std::ios::binary | std::ios::trunc);
        out.write(reinterpret_cast<const char*>(file.data()),
                  static_cast<std::streamsize>(file.size()));
    }

    const auto readTables = [&](const char* fileName, FalloutWeatherTables& tables) {
        FalloutLoadOrder order;
        std::string error;
        if (!order.open(dataDir, {fileName}, error)) {
            expectTrue(false, ("a weather fixture load order opens: " + error).c_str());
            return false;
        }
        if (!buildFalloutWeatherTables(order, tables, error)) {
            expectTrue(false, ("weather tables build: " + error).c_str());
            return false;
        }
        return true;
    };

    {
        FalloutWeatherTables tables;
        if (readTables("Oblivion.esm", tables)) {
            const FalloutWeatherRecord* weather = tables.findWeatherByEditorId("TestOvercast");
            expectTrue(weather != nullptr, "the Oblivion WTHR is found by editor ID");
            if (weather != nullptr) {
                expectTrue(weather->fogDayFar == 150000.0f,
                           "a 16-byte FNAM still yields fogDayFar (the >= 24 guard zeroed it)");
                expectTrue(weather->fogNightFar == 130000.0f, "and fogNightFar");
                expectTrue(weather->fogDayPower == 0.0f && weather->fogNightPower == 0.0f,
                           "fog powers stay zero -- Oblivion authors no bytes for them");
                expectTrue(weather->cloudLayers.size() == 2u,
                           "only the two cloud layers Oblivion authors are emitted");
                expectTrue(weather->cloudMapping == FalloutCloudMapping::DomeFisheye,
                           "and they are dome fisheye maps, not tiling sheets");
                if (weather->cloudLayers.size() == 2u) {
                    // Layer 0 is DNAM, which the file names as the upper layer.
                    expectTrue(weather->cloudLayers[0].texture == "Sky\\CloudsUpper.dds",
                               "layer 0 is DNAM");
                    expectTrue(weather->cloudLayers[0].tint[kDay].r == kCloudsUpperRed,
                               "with no PNAM, cloud layer 0 is tinted from NAM0 Clouds-Upper");
                    expectTrue(weather->cloudLayers[1].tint[kDay].r == kCloudsLowerRed,
                               "and cloud layer 1 from NAM0 Clouds-Lower");
                    expectTrue(weather->cloudLayers[0].tint[kDay].r != 0u &&
                                   weather->cloudLayers[1].tint[kDay].r != 0u,
                               "neither layer keeps the zero tint that renders clouds pure black");
                    // Oblivion's four slots are widened to six on the way in, so
                    // a caller asking for Noon must not fall off the end into
                    // black.
                    expectTrue(weather->cloudLayers[0].tint[kNoon].r == kCloudsUpperRed,
                               "the four-slot table widens to six, so Noon is tinted too");
                    expectTrue(weather->cloudLayers[0].alpha[kDay] == 1.0f,
                               "a record with no JNAM leaves every layer fully opaque");
                }
            }
        }
    }

    {
        FalloutWeatherTables tables;
        if (readTables("FalloutNV.esm", tables)) {
            const FalloutWeatherRecord* weather = tables.findWeatherByEditorId("TestMojave");
            expectTrue(weather != nullptr, "the Fallout WTHR is found by editor ID");
            if (weather != nullptr) {
                expectTrue(weather->fogDayFar == 90000.0f, "a 24-byte FNAM still reads its fog far");
                expectTrue(weather->fogDayPower == 1.5f && weather->fogNightPower == 2.5f,
                           "and still reads the two fog powers past the first sixteen bytes");
                expectTrue(weather->cloudLayers.size() == 2u,
                           "the two layers Fallout names are emitted; the alpha placeholder is not");
                if (weather->cloudLayers.size() == 2u) {
                    expectTrue(weather->cloudLayers[0].tint[kDay].r == 200u,
                               "a record WITH PNAM keeps its own tints rather than the NAM0 fallback");
                    // The gap is the point: layer 1 is sky\alpha.dds, the
                    // transparent placeholder, so the SECOND emitted layer is
                    // record layer 2 -- and it must carry layer 2's tint, not
                    // the tint of the slot it happens to land in. This is the
                    // pairing that, broken, painted Skyrim's sky solid black.
                    expectTrue(weather->cloudLayers[1].index == 2,
                               "an unused layer is skipped rather than renumbering the rest");
                    expectTrue(weather->cloudLayers[1].tint[kDay].r == 202u,
                               "and the layer that survives keeps its OWN tint, not the slot's");
                    expectTrue(
                        weather->cloudLayers[0].tint[kNoon].g == static_cast<std::uint8_t>(10u + kNoon),
                        "six authored slots are not collapsed into four");
                }
            }
        }
    }

    fs::remove_all(dataDir, cleanupError);
}

// SKYRIM'S CLOUD BLOCK IS A DIFFERENT SHAPE, AND READING IT AS FALLOUT'S PAINTS
// THE WHOLE SKY BLACK.
//
// It authors up to 29 layers in subrecords named chr('0' + layer) + "0TX",
// picks which are live with a bitfield in NAM1, tints them from a 32-row PNAM,
// and gives each a per-slot opacity in JNAM. Taking the first four TEXTURES and
// the first four PNAM ROWS independently -- which is what four DNAM/CNAM/ANAM/
// BNAM slots invite -- pairs a live layer's texture with a DEAD layer's tint,
// and Skyrim authors a black daytime tint on exactly the layers it disables.
// The result is a fully opaque black sky that looks like a broken shader.
//
// This pins the pairing rather than the parse: the assertion that matters is
// that the surviving layer carries the tint and alpha of ITS OWN index.
void testWeatherPresentation() {
    using namespace odai::importer::bethesda;
    std::vector<std::uint8_t> data;
    for (float v : {100.0f, 0.1f, 2.0f, 8.0f, 10.0f, 20.0f, 0.5f}) appendPod(data, v);
    for (std::uint32_t v : {2u, 4u, 0u, 1000u}) appendPod(data, v);
    appendPod(data, 0.25f);
    EsmRecordView record; record.type = "SPGD"; record.formId = 0x123;
    record.subrecords.push_back({"DATA", data.data(), static_cast<std::uint32_t>(data.size())});
    WeatherPrecipitationRecord parsed; std::string error;
    expectTrue(parseWeatherPrecipitation(record, parsed, error), "SPGD full layout parses");
    expectTrue(parsed.gravityVelocity == 100 && parsed.subtexturesY == 4 && parsed.density == 0.25f,
               "SPGD authored geometry and density survive");
    for (auto size : {40u, 44u}) {
        record.subrecords[0].size = size;
        expectTrue(parseWeatherPrecipitation(record, parsed, error) && parsed.density == 1,
                   "legacy SPGD optional fields default neutrally");
    }
    record.subrecords[0].size = 47;
    expectTrue(!parseWeatherPrecipitation(record, parsed, error), "truncated SPGD rejected");
    record.subrecords[0].size = 48;
    const float invalid = std::numeric_limits<float>::quiet_NaN();
    std::memcpy(data.data() + 44, &invalid, 4);
    expectTrue(!parseWeatherPrecipitation(record, parsed, error), "nonfinite density rejected");
    const float density = 0.25f; std::memcpy(data.data() + 44, &density, 4);
    parseWeatherPrecipitation(record, parsed, error);
    FalloutWeatherTables tables; tables.precipitation[0x123] = parsed;
    FalloutWeatherRecord weather; weather.precipitationFormId = 0x123;
    weather.editorId = "MisleadingHeavySnowStorm";
    expectTrue(std::abs(weatherRainIntensity(tables, weather, true) - (1.0f - std::exp(-0.25f))) < 1e-6f,
               "rain follows SPGD density rather than names or classification");
    tables.precipitation[0x123].density = 2;
    const float storm = weatherRainIntensity(tables, weather, true);
    tables.precipitation[0x123].density = 1;
    expectTrue(storm > weatherRainIntensity(tables, weather, true) && storm < 1,
               "authored storm density remains stronger than ordinary rain");
    tables.precipitation[0x123].type = 1;
    expectTrue(weatherRainIntensity(tables, weather, true) == 0, "snow never draws rain");
    weather.precipitationFormId = 0;
    expectTrue(weatherRainIntensity(tables, weather, true) == 0, "null precipitation remains dry");
    weather.precipitationFormId = 0x999;
    expectTrue(weatherRainIntensity(tables, weather, true) == 0, "missing precipitation remains dry");
    weather.fogDayFar = 100000; weather.fogNightFar = 50000;
    expectTrue(sampleWeatherFogFar(weather, 12, 6, 19) == 100000 &&
               sampleWeatherFogFar(weather, 0, 6, 19) == 50000 &&
               sampleWeatherFogFar(weather, 6, 6, 19) == 75000 &&
               sampleWeatherFogFar(weather, 30, 6, 19) == 75000,
               "fog blends through dawn and wraps midnight");
    // Winning malformed/deleted overrides must not revive an older emitter.
    namespace fs = std::filesystem;
    const auto dir = fs::temp_directory_path() / "odai_weather_presentation";
    fs::create_directories(dir);
    const auto writePlugin = [&](const char* name, const std::vector<std::string>& masters,
                                 const std::vector<std::uint8_t>& body, std::uint32_t flags) {
        auto bytes = buildTes4Record(masters, EsmPluginFormat::kFallout3);
        const auto group = buildGroup("SPGD", 0, buildRecord("SPGD", 0x123, flags, body,
            EsmPluginFormat::kFallout3), EsmPluginFormat::kFallout3);
        bytes.insert(bytes.end(), group.begin(), group.end());
        std::ofstream out(dir / name, std::ios::binary); out.write(reinterpret_cast<const char*>(bytes.data()), bytes.size());
    };
    writePlugin("Skyrim.esm", {}, buildSubrecord("DATA", data), 0);
    writePlugin("Patch.esp", {"Skyrim.esm"}, buildSubrecord("DATA", data), 0);
    FalloutLoadOrder order;
    expectTrue(order.open(dir, {"Skyrim.esm", "Patch.esp"}, error), "precipitation load order opens");
    expectTrue(buildFalloutWeatherTables(order, tables, error) && tables.precipitation.size() == 1,
               "winning SPGD resolves through masters");
    writePlugin("Patch.esp", {"Skyrim.esm"}, {}, 0);
    expectTrue(buildFalloutWeatherTables(order, tables, error) && tables.precipitation.empty() &&
               tables.presentationDiagnostics.size() == 1, "malformed winning SPGD masks old data");
    writePlugin("Patch.esp", {"Skyrim.esm"}, {}, 0x20);
    expectTrue(buildFalloutWeatherTables(order, tables, error) && tables.precipitation.empty() &&
               tables.presentationDiagnostics.empty(), "deleted winning SPGD masks old data");
    fs::remove_all(dir);
}

void testSkyrimWeatherCloudLayers() {
    namespace fs = std::filesystem;
    using namespace odai::importer::bethesda;

    constexpr auto kDay = static_cast<std::size_t>(FalloutWeatherTimeSlot::Day);
    constexpr auto kSlots = 4u;         // Skyrim authors four time slots
    constexpr auto kSkyrimLayers = 32u; // and 32-wide cloud tables

    const fs::path dataDir = fs::temp_directory_path() / "odai_skyrim_weather_test";
    std::error_code cleanupError;
    fs::remove_all(dataDir, cleanupError);
    fs::create_directories(dataDir, cleanupError);

    constexpr auto kFormat = EsmPluginFormat::kFallout3;  // Skyrim shares the container
    std::vector<std::uint8_t> body = buildSubrecord("EDID", stringPayload("TestSkyrimCloudy"));
    const auto append = [&body](const std::vector<std::uint8_t>& part) {
        body.insert(body.end(), part.begin(), part.end());
    };
    // Layer 0 is an Upper-band leftover that Skyrim disables; layer 9 is a live
    // Lower deck; layer 20 a live Horizon bank. Subrecord names are the layer
    // index offset from '0', so layer 20 is 'D' + "0TX".
    const auto cloudSubrecord = [](int layer, const char* path) {
        std::string type;
        type.push_back(static_cast<char>('0' + layer));
        type += "0TX";
        return buildSubrecord(type.c_str(), stringPayload(path));
    };
    append(cloudSubrecord(0, "Sky\\DeadUpper.dds"));
    append(cloudSubrecord(9, "Sky\\SkyrimCloudsLower01.dds"));
    append(cloudSubrecord(20, "Sky\\SkyrimCloudsHorizon01.dds"));

    // NAM1: 1 = DISABLED. Everything but 9 and 20.
    std::uint32_t disabled = 0xFFFFFFFFu;
    disabled &= ~(1u << 9);
    disabled &= ~(1u << 20);
    {
        std::vector<std::uint8_t> nam1;
        appendPod(nam1, disabled);
        append(buildSubrecord("NAM1", nam1));
    }

    // PNAM: 32 layers x 4 slots x RGBA. Red identifies the layer. The DISABLED
    // layers get the black daytime tint the real records have, so a reader that
    // takes tints by slot instead of by layer produces a black sky here too.
    {
        std::vector<std::uint8_t> pnam(kSkyrimLayers * kSlots * 4u, 0u);
        for (std::uint32_t layer = 0; layer < kSkyrimLayers; ++layer) {
            const bool live = ((disabled >> layer) & 1u) == 0u;
            for (std::uint32_t slot = 0; slot < kSlots; ++slot) {
                const std::size_t offset = ((layer * kSlots) + slot) * 4u;
                pnam[offset + 0u] = live ? static_cast<std::uint8_t>(100u + layer) : 0u;
                pnam[offset + 1u] = live ? static_cast<std::uint8_t>(10u + slot) : 0u;
            }
        }
        append(buildSubrecord("PNAM", pnam));
    }
    // JNAM: 128 floats, layer-major. Layer 20 is held at 0.4, the way the real
    // records hold a horizon bank and the fill swatch back.
    {
        std::vector<std::uint8_t> jnam;
        for (std::uint32_t layer = 0; layer < kSkyrimLayers; ++layer) {
            for (std::uint32_t slot = 0; slot < kSlots; ++slot) {
                appendPod(jnam, layer == 20u ? 0.4f : 1.0f);
            }
        }
        append(buildSubrecord("JNAM", jnam));
    }
    // NAM0: 17 rows x 4 slots. Row 12 is Fog Far, which is the channel aerial
    // perspective must use -- row 1 is the NEAR fog and is a saturated tint.
    {
        constexpr std::uint32_t kSkyrimColorRows = 17u;
        std::vector<std::uint8_t> nam0(kSkyrimColorRows * kSlots * 4u, 0u);
        for (std::uint32_t row = 0; row < kSkyrimColorRows; ++row) {
            for (std::uint32_t slot = 0; slot < kSlots; ++slot) {
                const std::size_t offset = ((row * kSlots) + slot) * 4u;
                nam0[offset + 0u] = static_cast<std::uint8_t>(50u + row);
            }
        }
        append(buildSubrecord("NAM0", nam0));
    }
    // FNAM is EIGHT floats in Skyrim; the first six are laid out as Fallout's.
    {
        std::vector<std::uint8_t> fnam;
        appendPod(fnam, 0.0f);
        appendPod(fnam, 100000.0f);
        appendPod(fnam, 1000.0f);
        appendPod(fnam, 50000.0f);
        appendPod(fnam, 0.4f);
        appendPod(fnam, 0.3f);
        appendPod(fnam, 0.875f);
        appendPod(fnam, 0.875f);
        append(buildSubrecord("FNAM", fnam));
    }
    append(buildSubrecord("DATA", std::vector<std::uint8_t>(19, 0u)));
    std::vector<std::uint8_t> precipRef; appendPod(precipRef, std::uint32_t{0x123});
    append(buildSubrecord("MNAM", precipRef));
    append(buildSubrecord("TNAM", precipRef));
    append(buildSubrecord("MODL", stringPayload("Sky\\Aurora.nif")));

    std::vector<std::uint8_t> file = buildTes4Record({}, kFormat);
    const auto record = buildRecord("WTHR", 0x00012F89u, 0u, body, kFormat);
    const auto group = buildGroup("WTHR", 0, record, kFormat);
    file.insert(file.end(), group.begin(), group.end());
    std::vector<std::uint8_t> moonBody = buildSubrecord("EDID", stringPayload("iMasserSize"));
    std::vector<std::uint8_t> moonSize; appendPod(moonSize, std::uint32_t{72});
    const auto sizeSub = buildSubrecord("DATA", moonSize);
    moonBody.insert(moonBody.end(), sizeSub.begin(), sizeSub.end());
    const auto moonGroup = buildGroup("GMST", 0,
        buildRecord("GMST", 0x1234, 0, moonBody, kFormat), kFormat);
    file.insert(file.end(), moonGroup.begin(), moonGroup.end());
    {
        std::ofstream out(dataDir / "Skyrim.esm", std::ios::binary | std::ios::trunc);
        out.write(reinterpret_cast<const char*>(file.data()),
                  static_cast<std::streamsize>(file.size()));
    }

    FalloutLoadOrder order;
    std::string error;
    if (!order.open(dataDir, {"Skyrim.esm"}, error)) {
        expectTrue(false, ("the Skyrim weather fixture opens: " + error).c_str());
        fs::remove_all(dataDir, cleanupError);
        return;
    }
    FalloutWeatherTables tables;
    if (!buildFalloutWeatherTables(order, tables, error)) {
        expectTrue(false, ("Skyrim weather tables build: " + error).c_str());
        fs::remove_all(dataDir, cleanupError);
        return;
    }

    expectTrue(tables.moonSizes[0] == 72 && tables.moonSizes[1] == 40,
               "authored moon size is consumed; absent setting retains retail default");
    const FalloutWeatherRecord* weather = tables.findWeatherByEditorId("TestSkyrimCloudy");
    expectTrue(weather != nullptr, "the Skyrim WTHR is found by editor ID");
    if (weather == nullptr) {
        fs::remove_all(dataDir, cleanupError);
        return;
    }

    expectTrue(weather->precipitationFormId == 0x123 && weather->skyStatics.size() == 1 &&
               weather->auroraModel == "Sky\\Aurora.nif" && weather->fogDayMax == 0.875f,
               "weather presentation references and maximum fog survive import");
    expectTrue(weather->cloudMapping == FalloutCloudMapping::TilingPlane,
               "an x0TX cloud block marks the record's textures as tiling sheets");
    expectTrue(weather->cloudLayers.size() == 2u,
               "NAM1's disabled bit drops the dead layer, leaving the two live ones");
    if (weather->cloudLayers.size() != 2u) {
        fs::remove_all(dataDir, cleanupError);
        return;
    }

    expectTrue(weather->cloudLayers[0].index == 9 && weather->cloudLayers[1].index == 20,
               "the surviving layers keep their own record indices");
    expectTrue(weather->cloudLayers[0].texture == "Sky\\SkyrimCloudsLower01.dds",
               "and their own textures");
    // THE ASSERTION THIS TEST EXISTS FOR. Reading PNAM row 0 for the first
    // emitted layer gives 0 here -- the black tint of a disabled layer -- and
    // that is exactly the bug: a fully opaque black sky.
    expectTrue(weather->cloudLayers[0].tint[kDay].r == 109u,
               "layer 9's tint comes from PNAM ROW 9, not from the slot it lands in");
    expectTrue(weather->cloudLayers[1].tint[kDay].r == 120u,
               "and layer 20's from row 20");
    expectTrue(weather->cloudLayers[0].tint[kDay].r != 0u &&
                   weather->cloudLayers[1].tint[kDay].r != 0u,
               "neither live layer inherits a disabled layer's black daytime tint");

    expectTrue(weather->cloudLayers[0].alpha[kDay] == 1.0f,
               "JNAM gives layer 9 full opacity");
    expectTrue(weather->cloudLayers[1].alpha[kDay] == 0.4f,
               "and holds layer 20 back at 0.4, as the records hold a horizon bank");

    expectTrue(weather->cloudLayers[0].band == FalloutCloudBand::Lower,
               "layer 9 is an overhead deck");
    expectTrue(weather->cloudLayers[1].band == FalloutCloudBand::Horizon,
               "layer 20 is a horizon bank, which is drawn with a different projection");

    expectTrue(weather->hasFogFarColor, "a 17-row NAM0 carries Skyrim's separate far fog");
    expectTrue(weather->fogFarColors[kDay].r == 62u,
               "and it is row 12 -- row 1 is the NEAR fog, and using it tints a whole city cyan");
    expectTrue(weather->fogDayFar == 100000.0f && weather->fogNightFar == 50000.0f,
               "an eight-float FNAM still reads the four distances");

    for (int mode : {0, 1, 2}) {
        auto patchBody = buildSubrecord("EDID", stringPayload("iMasserSize"));
        std::vector<std::uint8_t> payload;
        if (mode == 0) appendPod(payload, std::uint32_t{96});
        else payload.push_back(0); // malformed winning value must not retain 72
        const auto sub = buildSubrecord("DATA", payload);
        patchBody.insert(patchBody.end(), sub.begin(), sub.end());
        auto patch = buildTes4Record({"Skyrim.esm"}, kFormat);
        const auto group = buildGroup("GMST", 0,
            buildRecord("GMST", 0x1234, mode == 2 ? 0x20u : 0u, patchBody, kFormat), kFormat);
        patch.insert(patch.end(), group.begin(), group.end());
        { std::ofstream out(dataDir / "Patch.esp", std::ios::binary | std::ios::trunc);
          out.write(reinterpret_cast<const char*>(patch.data()), patch.size()); }
        expectTrue(order.open(dataDir, {"Skyrim.esm", "Patch.esp"}, error) &&
                   buildFalloutWeatherTables(order, tables, error), "moon override loads");
        expectTrue(tables.moonSizes[0] == (mode == 0 ? 96 : 90),
                   "winning moon size, malformed and deleted overrides resolve predictably");
    }
    for (bool skyrim : {false, true}) {
        FalloutAssetSource assets;
        FalloutWorldTables world; world.skyrim = skyrim;
        CellSceneBuilder builder(assets, world);
        odai::importer::ImportedSceneParticleEmitter fire;
        fire.effect = odai::importer::ImportedParticleEffect::Fire;
        fire.sourceId = "synthetic_test_fire";
        builder.scene().particleEmitters.push_back(fire);
        odai::importer::ImportedScene scene;
        builder.finish(scene);
        expectTrue(scene.lights.size() == (skyrim ? 0u : 1u),
                   "Skyrim fire cannot invent LIGH emitters; other game fallback retained");
    }
    fs::remove_all(dataDir, cleanupError);
}

void testPluginLoadOrderRemapsFormIds() {
    namespace fs = std::filesystem;
    using namespace odai::importer::bethesda;

    const fs::path dataDir = fs::temp_directory_path() / "odai_fnv_load_order_test";
    std::error_code cleanupError;
    fs::remove_all(dataDir, cleanupError);
    fs::create_directories(dataDir, cleanupError);

    // Writes a plugin that is nothing but a TES4 record: the header is all a
    // load order ever reads.
    const auto writePlugin = [&](const std::string& fileName,
                                 const std::vector<std::string>& masters,
                                 bool isMaster,
                                 bool isLight = false) {
        std::vector<std::uint8_t> body;
        const auto appendSubrecord = [&](const char* type, const std::vector<std::uint8_t>& data) {
            body.insert(body.end(), type, type + 4);
            const auto size = static_cast<std::uint16_t>(data.size());
            body.push_back(static_cast<std::uint8_t>(size & 0xFFu));
            body.push_back(static_cast<std::uint8_t>((size >> 8) & 0xFFu));
            body.insert(body.end(), data.begin(), data.end());
        };
        // HEDR: version float, record count, next object id.
        std::vector<std::uint8_t> hedr(12, 0u);
        appendSubrecord("HEDR", hedr);
        for (const std::string& master : masters) {
            std::vector<std::uint8_t> name(master.begin(), master.end());
            name.push_back(0u);
            appendSubrecord("MAST", name);
            appendSubrecord("DATA", std::vector<std::uint8_t>(8, 0u));
        }

        std::vector<std::uint8_t> file;
        const char* type = "TES4";
        file.insert(file.end(), type, type + 4);
        const auto appendU32 = [&](std::uint32_t value) {
            for (int shift = 0; shift < 32; shift += 8) {
                file.push_back(static_cast<std::uint8_t>((value >> shift) & 0xFFu));
            }
        };
        appendU32(static_cast<std::uint32_t>(body.size()));
        appendU32((isMaster ? 0x00000001u : 0u) | (isLight ? 0x00000200u : 0u));
        appendU32(0u);  // formID
        appendU32(0u);  // version control
        appendU32(0u);  // formVersion + unknown
        file.insert(file.end(), body.begin(), body.end());

        std::ofstream out(dataDir / fileName, std::ios::binary | std::ios::trunc);
        out.write(
            reinterpret_cast<const char*>(file.data()), static_cast<std::streamsize>(file.size()));
    };

    // The real Nevada Skies shape: a base master, four DLC masters, and a mod
    // declaring all five.
    writePlugin("FalloutNV.esm", {}, /*isMaster=*/true);
    writePlugin("DeadMoney.esm", {"FalloutNV.esm"}, true);
    writePlugin("HonestHearts.esm", {"FalloutNV.esm"}, true);
    writePlugin("OldWorldBlues.esm", {"FalloutNV.esm"}, true);
    writePlugin("LonesomeRoad.esm", {"FalloutNV.esm"}, true);
    writePlugin(
        "NevadaSkies.esp",
        {"FalloutNV.esm", "DeadMoney.esm", "HonestHearts.esm", "OldWorldBlues.esm",
         "LonesomeRoad.esm"},
        false);

    // Skyrim light plugins still address masters/self with the ordinary local
    // high byte on disk; only the remapped global identity uses 0xFE.
    writePlugin("LightMaster.esl", {"FalloutNV.esm"}, true, true);
    writePlugin("LightPatch.esl", {"FalloutNV.esm", "LightMaster.esl"}, false, true);

    {
        FalloutPluginHeader header;
        std::string error;
        expectTrue(
            readFalloutPluginHeader(dataDir / "NevadaSkies.esp", header, error),
            ("a plugin header reads: " + error).c_str());
        expectTrue(header.masters.size() == 5u, "the plugin's five masters are read in order");
        expectTrue(header.masters[0] == "FalloutNV.esm", "the first master is the base game");
        expectTrue(header.masters[4] == "LonesomeRoad.esm", "the last master keeps its position");
        expectTrue(!header.isMaster, "an .esp is not flagged as a master");
    }

    {
        FalloutLoadOrder order;
        std::string error;
        expectTrue(
            order.open(dataDir, {"FalloutNV.esm", "LightMaster.esl", "LightPatch.esl"}, error),
            ("a regular/light load order resolves: " + error).c_str());
        expectTrue(order.entries()[1].header.isLight, "TES4 flag 0x200 marks a light plugin");
        expectTrue(
            order.entries()[1].slot.kind == FalloutPluginSlotKind::Light &&
                order.entries()[1].slot.index == 0u,
            "the first light plugin gets light slot zero without consuming a regular slot");
        expectTrue(
            order.remapFormId(1u, 0x01000800u) == 0xFE000800u,
            "a light plugin's own local record maps into the 0xFE namespace");
        expectTrue(
            order.remapFormId(2u, 0x01000801u) == 0xFE000801u,
            "a light plugin reference to a light master keeps the master's light slot");
        expectTrue(
            order.remapFormId(2u, 0x02000802u) == 0xFE001802u,
            "a second light plugin gets the next twelve-bit light slot");
        expectTrue(
            order.ownerOf(0xFE001802u) == &order.entries()[2],
            "owner lookup decodes a light global formID");
        expectTrue(
            order.remapFormId(2u, 0x02001802u) == 0x02001802u,
            "an out-of-range light object ID is not truncated onto another record");
    }

    // Asking for only the mod must pull in every master it needs, ahead of it.
    {
        FalloutLoadOrder order;
        std::string error;
        expectTrue(
            order.open(dataDir, {"NevadaSkies.esp"}, error),
            ("a load order resolves from one requested plugin: " + error).c_str());
        expectTrue(
            order.size() == 6u,
            "requesting one mod pulls in its five masters, so six plugins load");
        expectTrue(
            order.entries()[0].header.fileName == "FalloutNV.esm",
            "the base game loads first because everything masters it");
        expectTrue(
            order.entries()[5].header.fileName == "NevadaSkies.esp",
            "the mod loads after every master it declares");

        // The payload case: Nevada Skies' own records carry local index 5,
        // which here happens to equal its global index.
        const std::size_t modIndex = 5u;
        expectTrue(
            order.remapFormId(modIndex, 0x05000ABCu) == 0x05000ABCu,
            "the mod's own records map to its global index");
        expectTrue(
            order.remapFormId(modIndex, 0x00123456u) == 0x00123456u,
            "a reference to the base game stays at index 0");
        expectTrue(
            order.remapFormId(modIndex, 0x04001111u) == 0x04001111u,
            "a reference to the fifth master maps to global index 4");
        // A local index past the master list is malformed; inventing a target
        // for it would alias a bad reference onto a real record.
        expectTrue(
            order.remapFormId(modIndex, 0x0900BEEFu) == 0x0900BEEFu,
            "a local index the plugin never declared is left alone");
    }

    // The case that actually needs remapping: a mod whose only master is the
    // base game, loaded alongside the DLC. Its local index 1 means "my own
    // records", but its global index is 5.
    {
        writePlugin("SmallMod.esp", {"FalloutNV.esm"}, false);
        FalloutLoadOrder order;
        std::string error;
        expectTrue(
            order.open(
                dataDir,
                {"FalloutNV.esm", "DeadMoney.esm", "HonestHearts.esm", "OldWorldBlues.esm",
                 "LonesomeRoad.esm", "SmallMod.esp"},
                error),
            ("an explicit load order resolves: " + error).c_str());
        expectTrue(order.size() == 6u, "an explicit order loads exactly what was asked for");

        const std::size_t smallModIndex = 5u;
        expectTrue(
            order.entries()[smallModIndex].header.fileName == "SmallMod.esp",
            "the mod sits last in the explicit order");
        expectTrue(
            order.entries()[smallModIndex].localToGlobal.size() == 2u,
            "a one-master plugin maps two local indices: its master and itself");
        // THE bug this whole module exists to prevent: local 1 is the plugin's
        // own space, and it must become 5, not stay 1 (which is DeadMoney).
        expectTrue(
            order.remapFormId(smallModIndex, 0x01000042u) == 0x05000042u,
            "the mod's own local index 1 remaps to its global index 5, not to DeadMoney");
        expectTrue(
            order.remapFormId(smallModIndex, 0x00000042u) == 0x00000042u,
            "its reference to the base game is unchanged");

        // A different fingerprint than the previous order, so a cache keyed on
        // it cannot serve records built from a different plugin set.
        FalloutLoadOrder other;
        std::string otherError;
        expectTrue(other.open(dataDir, {"NevadaSkies.esp"}, otherError), "the other order opens");
        expectTrue(
            order.fingerprint() != other.fingerprint(),
            "different plugin sets produce different fingerprints");
    }

    // A plugin living in a mod directory rather than in Data. This is what lets
    // a mod ship its .esp beside its .bsa instead of needing anything copied
    // into the game install.
    {
        const fs::path modDir = dataDir.parent_path() / "odai_fnv_load_order_moddir";
        fs::remove_all(modDir, cleanupError);
        fs::create_directories(modDir, cleanupError);
        // Written into the mod directory, NOT into dataDir.
        {
            const fs::path staged = dataDir / "InModDir.esp";
            writePlugin("InModDir.esp", {"FalloutNV.esm"}, false);
            fs::rename(staged, modDir / "InModDir.esp", cleanupError);
        }

        FalloutLoadOrder without;
        std::string withoutError;
        expectTrue(
            !without.open(dataDir, {"InModDir.esp"}, withoutError),
            "a plugin outside the data directory is not found without a search root");

        FalloutLoadOrder order;
        order.addSearchRoot(modDir);
        std::string error;
        expectTrue(
            order.open(dataDir, {"InModDir.esp"}, error),
            ("a search root makes a mod-directory plugin loadable: " + error).c_str());
        expectTrue(order.size() == 2u, "its master still resolves from the data directory");
        expectTrue(
            order.entries()[1].path.parent_path() == modDir,
            "the plugin is loaded from the mod directory it actually lives in");
        expectTrue(
            order.entries()[0].header.fileName == "FalloutNV.esm",
            "the master loads first even though it lives somewhere else");

        // Higher priority than the data directory: a mod shadowing a plugin the
        // game also ships must win, the same way its assets do.
        {
            const fs::path staged = dataDir / "Shadowed.esp";
            writePlugin("Shadowed.esp", {"FalloutNV.esm"}, false);
            std::ofstream copy(modDir / "Shadowed.esp", std::ios::binary | std::ios::trunc);
            std::ifstream source(staged, std::ios::binary);
            copy << source.rdbuf();
        }
        FalloutLoadOrder shadowed;
        shadowed.addSearchRoot(modDir);
        std::string shadowError;
        expectTrue(shadowed.open(dataDir, {"Shadowed.esp"}, shadowError), "the shadowed load opens");
        expectTrue(
            shadowed.entries()[1].path.parent_path() == modDir,
            "a mod directory outranks the data directory for a plugin of the same name");

        fs::remove_all(modDir, cleanupError);
    }

    // A missing master must name itself rather than failing vaguely.
    {
        writePlugin("Orphan.esp", {"NotInstalled.esm"}, false);
        FalloutLoadOrder order;
        std::string error;
        expectTrue(!order.open(dataDir, {"Orphan.esp"}, error), "a missing master fails the load");
        expectTrue(
            error.find("NotInstalled.esm") != std::string::npos,
            "the error names the master that is missing");
        expectTrue(order.empty(), "a failed load order leaves nothing half-built");
    }

    fs::remove_all(dataDir, cleanupError);
}

void testSkyrimPluginListResolution() {
    namespace fs = std::filesystem;
    using namespace odai::importer::bethesda;

    const fs::path root = fs::temp_directory_path() / "odai_skyrim_plugin_list_test";
    const fs::path data = root / "Data";
    std::error_code errorCode;
    fs::remove_all(root, errorCode);
    fs::create_directories(data, errorCode);
    const auto touch = [&](const std::string& name) {
        std::ofstream(data / name, std::ios::binary).put('\0');
    };
    touch("Skyrim.esm");
    touch("Update.esm");
    touch("Dawnguard.esm");
    touch("Present.esl");
    touch("Explicit.esp");
    {
        std::ofstream ccc(root / "Skyrim.ccc");
        ccc << "Missing.esl\nPresent.esl\n";
    }

    std::vector<std::string> plugins;
    fs::path source;
    std::string error;
    expectTrue(
        resolveInstalledSkyrimPluginList(data, std::nullopt, plugins, source, error),
        ("the Skyrim.ccc fallback resolves: " + error).c_str());
    expectTrue(
        plugins == std::vector<std::string>({"Skyrim.esm", "Update.esm", "Dawnguard.esm", "Present.esl"}),
        "fallback keeps implicit masters and only present Skyrim.ccc entries in order");

    const fs::path list = root / "plugins.txt";
    {
        std::ofstream profile(list);
        profile << "# comment\nInactive.esp\n*Explicit.esp\n*Present.esl\n*explicit.esp\n";
    }
    expectTrue(
        resolveInstalledSkyrimPluginList(data, list, plugins, source, error),
        ("an explicit plugins.txt resolves: " + error).c_str());
    expectTrue(
        plugins == std::vector<std::string>({"Skyrim.esm", "Update.esm", "Dawnguard.esm", "Explicit.esp", "Present.esl"}),
        "plugins.txt activates starred entries, ignores inactive lines, and deduplicates case-insensitively");
    expectTrue(source == list, "the selected explicit load-order source is reported");

    fs::remove_all(root, errorCode);
}

void testMorrowindLoadOrderMergesWorldRenderingRecords() {
    namespace fs = std::filesystem;
    using namespace odai::importer::bethesda;

    const fs::path dataDir = fs::temp_directory_path() / "odai_tes3_load_order_test";
    std::error_code cleanupError;
    fs::remove_all(dataDir, cleanupError);
    fs::create_directories(dataDir, cleanupError);

    const auto subrecord = [](const char* type, const std::vector<std::uint8_t>& payload) {
        std::vector<std::uint8_t> bytes;
        bytes.insert(bytes.end(), type, type + 4);
        appendPod(bytes, static_cast<std::uint32_t>(payload.size()));
        bytes.insert(bytes.end(), payload.begin(), payload.end());
        return bytes;
    };
    const auto appendBytes = [](std::vector<std::uint8_t>& target,
                                const std::vector<std::uint8_t>& source) {
        target.insert(target.end(), source.begin(), source.end());
    };
    const auto zstring = [](const std::string& value) {
        std::vector<std::uint8_t> bytes(value.begin(), value.end());
        bytes.push_back(0u);
        return bytes;
    };
    const auto record = [](const char* type, const std::vector<std::uint8_t>& body,
                           std::uint32_t flags = 0u) {
        std::vector<std::uint8_t> bytes;
        bytes.insert(bytes.end(), type, type + 4);
        appendPod(bytes, static_cast<std::uint32_t>(body.size()));
        appendPod(bytes, static_cast<std::uint32_t>(0u));
        appendPod(bytes, flags);
        bytes.insert(bytes.end(), body.begin(), body.end());
        return bytes;
    };
    const auto headerRecord = [&](const std::vector<std::string>& masters, bool isMaster,
                                  std::uint32_t recordCount) {
        std::vector<std::uint8_t> body;
        std::vector<std::uint8_t> hedr(300u, 0u);
        const float version = 1.3f;
        std::memcpy(hedr.data(), &version, sizeof(version));
        const std::uint32_t fileType = isMaster ? 1u : 0u;
        std::memcpy(hedr.data() + 4u, &fileType, sizeof(fileType));
        std::memcpy(hedr.data() + 296u, &recordCount, sizeof(recordCount));
        appendBytes(body, subrecord("HEDR", hedr));
        for (const std::string& master : masters) {
            appendBytes(body, subrecord("MAST", zstring(master)));
            appendBytes(body, subrecord("DATA", std::vector<std::uint8_t>(8u, 0u)));
        }
        return record("TES3", body);
    };
    const auto statRecord = [&](const std::string& id, const std::string& model,
                                const char* type = "STAT") {
        std::vector<std::uint8_t> body;
        appendBytes(body, subrecord("NAME", zstring(id)));
        appendBytes(body, subrecord("MODL", zstring(model)));
        return record(type, body);
    };
    const auto lightRecord = [&](const std::string& id) {
        std::vector<std::uint8_t> body;
        appendBytes(body, subrecord("NAME", zstring(id)));
        std::vector<std::uint8_t> lhdt;
        appendPod(lhdt, 1.0f);                  // weight
        appendPod(lhdt, std::int32_t(10));      // value
        appendPod(lhdt, std::int32_t(-1));      // duration
        appendPod(lhdt, std::int32_t(256));     // radius
        lhdt.insert(lhdt.end(), {240u, 72u, 40u, 255u});
        appendPod(lhdt, std::uint32_t(0u));     // flags
        appendBytes(body, subrecord("LHDT", lhdt));
        return record("LIGH", body);
    };
    const auto ltexRecord = [&](const std::string& id, std::uint32_t index,
                                const std::string& path) {
        std::vector<std::uint8_t> body;
        appendBytes(body, subrecord("NAME", zstring(id)));
        std::vector<std::uint8_t> intv;
        appendPod(intv, index);
        appendBytes(body, subrecord("INTV", intv));
        appendBytes(body, subrecord("DATA", zstring(path)));
        return record("LTEX", body);
    };
    const auto cellHeader = [&](const std::string& name, bool interior,
                                std::int32_t x, std::int32_t z) {
        std::vector<std::uint8_t> body;
        appendBytes(body, subrecord("NAME", zstring(name)));
        std::vector<std::uint8_t> data;
        appendPod(data, static_cast<std::uint32_t>(interior ? 1u : 0u));
        appendPod(data, x);
        appendPod(data, z);
        appendBytes(body, subrecord("DATA", data));
        if (interior) {
            std::vector<std::uint8_t> ambi{32,48,64,0, 80,96,112,0, 128,144,160,0};
            appendPod(ambi, 0.5f);
            appendBytes(body, subrecord("AMBI", ambi));
        }
        return body;
    };
    const auto appendReference = [&](std::vector<std::uint8_t>& cell,
                                     std::uint32_t formId, const std::string& base,
                                     float x, float y, float z, bool deleted) {
        std::vector<std::uint8_t> frmr;
        appendPod(frmr, formId);
        appendBytes(cell, subrecord("FRMR", frmr));
        if (!base.empty()) {
            appendBytes(cell, subrecord("NAME", zstring(base)));
        }
        if (deleted) {
            appendBytes(cell, subrecord("DELE", std::vector<std::uint8_t>(4u, 0u)));
            return;
        }
        std::vector<std::uint8_t> data;
        appendPod(data, x); appendPod(data, y); appendPod(data, z);
        appendPod(data, 0.0f); appendPod(data, 0.0f); appendPod(data, 0.0f);
        appendBytes(cell, subrecord("DATA", data));
    };
    const auto landRecord = [&](std::int32_t x, std::int32_t z,
                                std::uint16_t storedTexture, bool patterned = false) {
        std::vector<std::uint8_t> body;
        std::vector<std::uint8_t> intv;
        appendPod(intv, x); appendPod(intv, z);
        appendBytes(body, subrecord("INTV", intv));
        std::vector<std::uint8_t> vhgt(4u + (65u * 65u), 0u);
        const float baseHeight = 10.0f;
        std::memcpy(vhgt.data(), &baseHeight, sizeof(baseHeight));
        vhgt[4u + 1u] = 2u;
        vhgt[4u + 65u] = 3u;
        vhgt[4u + 65u + 1u] = 0xffu;
        appendBytes(body, subrecord("VHGT", vhgt));
        std::vector<std::uint8_t> vtex;
        for (int i = 0; i < 16 * 16; ++i) {
            // File order is 4x4 tiles of 4x4 entries. Use asymmetric samples
            // so a row-major read or a transposed grid cannot pass.
            const std::uint16_t value = patterned && i == 1 ? 2u
                : patterned && i == 16 ? 0u : storedTexture;
            appendPod(vtex, value);
        }
        appendBytes(body, subrecord("VTEX", vtex));
        return record("LAND", body);
    };
    const auto writePlugin = [&](const std::string& name,
                                 const std::vector<std::string>& masters,
                                 bool master,
                                 const std::vector<std::vector<std::uint8_t>>& records) {
        std::vector<std::uint8_t> bytes =
            headerRecord(masters, master, static_cast<std::uint32_t>(records.size()));
        for (const auto& item : records) {
            appendBytes(bytes, item);
        }
        std::ofstream output(dataDir / name, std::ios::binary | std::ios::trunc);
        output.write(reinterpret_cast<const char*>(bytes.data()),
                     static_cast<std::streamsize>(bytes.size()));
    };

    std::vector<std::uint8_t> baseExterior = cellHeader("Almas Thirr", false, 5, -28);
    appendReference(baseExterior, 0x00000010u, "crate", 41000.0f, -225000.0f, 100.0f, false);
    std::vector<std::uint8_t> baseInterior =
        cellHeader("Almas Thirr, Canalworks", true, 0, 0);
    appendReference(baseInterior, 0x00000011u, "crate", 10.0f, 20.0f, 30.0f, false);
    appendReference(baseInterior, 0x00000012u, "red_lamp", 60.0f, 20.0f, 30.0f, false);
    // Cell (6,-28) deliberately starts as LAND-only in the base plugin. The
    // later TR CELL must make it streamable without losing this contribution.
    writePlugin("Morrowind.esm", {}, true, {
        ltexRecord("ground", 0u, "base_ground.dds"),
        ltexRecord("rock", 1u, "rock.dds"),
        statRecord("crate", "base_crate.nif"),
        lightRecord("red_lamp"),
        statRecord("guar", "r\\Guar.NIF", "CREA"),
        record("CELL", baseExterior), landRecord(5, -28, 1u), record("CELL", baseInterior),
        landRecord(6, -28, 1u, true)});

    writePlugin("Tribunal.esm", {"Morrowind.esm"}, true, {});
    writePlugin("Bloodmoon.esm", {"Morrowind.esm", "Tribunal.esm"}, true, {});
    writePlugin("Tamriel_Data.esm",
                {"Morrowind.esm", "Tribunal.esm", "Bloodmoon.esm"}, true,
                {ltexRecord("other_ground", 7u, "other_ground.dds")});

    std::vector<std::uint8_t> trExterior = cellHeader("Almas Thirr", false, 5, -28);
    // TES3 local index 1 addresses the first master, Morrowind.esm.
    appendReference(trExterior, 0x01000010u, "", 0.0f, 0.0f, 0.0f, true);
    appendReference(trExterior, 0x00000020u, "crate", 42000.0f, -226000.0f, 200.0f, false);
    std::vector<std::uint8_t> tes3DoorDestination;
    appendPod(tes3DoorDestination, 40.0f);
    appendPod(tes3DoorDestination, 50.0f);
    appendPod(tes3DoorDestination, 60.0f);
    appendPod(tes3DoorDestination, 0.0f);
    appendPod(tes3DoorDestination, 0.0f);
    appendPod(tes3DoorDestination, 1.25f);
    appendBytes(trExterior, subrecord("DODT", tes3DoorDestination));
    appendBytes(trExterior, subrecord("DNAM", zstring("Almas Thirr, Canalworks")));
    std::vector<std::uint8_t> trInterior =
        cellHeader("almas thirr, canalworks", true, 0, 0);
    appendReference(trInterior, 0x00000021u, "crate", 40.0f, 50.0f, 60.0f, false);
    std::vector<std::uint8_t> trSecondExterior =
        cellHeader("Almas Thirr East", false, 6, -28);
    appendReference(trSecondExterior, 0x00000022u, "crate", 50000.0f, -226000.0f, 200.0f, false);
    writePlugin("TR_Mainland.esm",
                {"Morrowind.esm", "Tribunal.esm", "Bloodmoon.esm", "Tamriel_Data.esm"},
                true, {
                    ltexRecord("ground", 7u, "tr_ground.dds"),
                    statRecord("crate", "tr_crate.nif", "ACTI"),
                    record("CELL", trExterior), landRecord(5, -28, 8u),
                    record("CELL", trInterior), record("CELL", trSecondExterior)});

    std::vector<std::uint8_t> factionsExterior = cellHeader("Almas Thirr", false, 5, -28);
    appendReference(
        factionsExterior, 0x00000030u, "crate", 43000.0f, -227000.0f, 300.0f, false);
    writePlugin("TR_Factions.esp",
                {"Morrowind.esm", "Tribunal.esm", "Bloodmoon.esm", "Tamriel_Data.esm",
                 "TR_Mainland.esm"},
                false, {record("CELL", factionsExterior)});

    FalloutPluginHeader trHeader;
    std::string error;
    expectTrue(readFalloutPluginHeader(dataDir / "TR_Mainland.esm", trHeader, error),
               ("TES3 plugin header reads: " + error).c_str());
    expectTrue(trHeader.format == EsmPluginFormat::kMorrowind,
               "the load-order header retains the TES3 format");
    expectTrue(trHeader.isMaster && trHeader.masters.size() == 4u,
               "TES3 HEDR file type and MAST chain are parsed");
    expectTrue(trHeader.recordCount == 6u, "TES3 HEDR record count is read at offset 296");

    FalloutLoadOrder order;
    expectTrue(order.open(dataDir, {"Morrowind.esm", "TR_Factions.esp"}, error),
               ("the six-plugin TES3 load order opens: " + error).c_str());
    expectTrue(order.size() == 6u, "TR_Factions pulls the exact five-master chain");
    const std::vector<std::string> expectedOrder{
        "Morrowind.esm", "Tribunal.esm", "Bloodmoon.esm", "Tamriel_Data.esm",
        "TR_Mainland.esm", "TR_Factions.esp"};
    bool orderMatches = order.size() == expectedOrder.size();
    for (std::size_t i = 0; i < std::min(order.size(), expectedOrder.size()); ++i) {
        orderMatches = orderMatches && order.entries()[i].header.fileName == expectedOrder[i];
    }
    expectTrue(orderMatches, "TES3 masters resolve in declared dependency order");
    expectTrue(order.remapFormId(4u, 0x00000020u) == 0x04000020u,
               "TES3 local index zero remaps to the current plugin");
    expectTrue(order.remapFormId(4u, 0x01000010u) == 0x00000010u,
               "TES3 local indices 1..N remap to masters");

    FalloutCellIndex index;
    expectTrue(buildFalloutCellIndex(order, index, error),
               ("the merged TES3 cell index builds: " + error).c_str());
    expectTrue(index.cellWorldSize == 8192.0f, "the merged TES3 grid keeps 8192-unit cells");
    expectTrue(index.cells.size() == 3u,
               "exteriors merge by grid and interiors by case-insensitive name");
    const FalloutCellIndexEntry* exterior = nullptr;
    const FalloutCellIndexEntry* secondExterior = nullptr;
    const FalloutCellIndexEntry* interior = nullptr;
    for (const FalloutCellIndexEntry& cell : index.cells) {
        if (cell.hasGridCoords && cell.gridX == 5 && cell.gridZ == -28) exterior = &cell;
        if (cell.hasGridCoords && cell.gridX == 6 && cell.gridZ == -28) secondExterior = &cell;
        if (cell.isInterior) interior = &cell;
    }
    expectTrue(exterior != nullptr && exterior->contributions.size() == 3u,
               "base, TR terrain, and factions reference patches contribute to one exterior");
    expectTrue(interior != nullptr && interior->contributions.size() == 2u,
               "case variants of the Canalworks interior merge into one cell");
    expectTrue(secondExterior != nullptr && secondExterior->childrenGroupSize != 0u &&
                   secondExterior->contributions.size() == 2u,
               "a later CELL makes an earlier LAND-only identity streamable");

    FalloutCellRecord merged;
    expectTrue(exterior != nullptr && extractFalloutCellMerged(index, order, *exterior, merged, error),
               ("the merged TES3 exterior extracts: " + error).c_str());
    expectTrue(merged.references.size() == 2u,
               "DELE removes the base placement while later TR references remain");
    const auto mergedDoor = std::find_if(
        merged.references.begin(), merged.references.end(),
        [](const FalloutPlacedReference& reference) {
            return reference.formId == 0x04000020u;
        });
    expectTrue(mergedDoor != merged.references.end() && mergedDoor->hasTeleport &&
                   mergedDoor->teleportTargetCellEditorId == "Almas Thirr, Canalworks" &&
                   mergedDoor->teleportPosition[2] == 60.0f,
               "TES3 DODT/DNAM load-door destination survives merged extraction");
    odai::importer::ImportedScene tes3DoorScene;
    appendResolvedDoors(merged, index, tes3DoorScene);
    expectTrue(tes3DoorScene.doors.size() == 1u &&
                   tes3DoorScene.doors.front().targetKind ==
                       odai::importer::ImportedSceneDoorTargetKind::Interior &&
                   tes3DoorScene.doors.front().targetCellEditorId ==
                       "almas thirr, canalworks" &&
                   tes3DoorScene.doors.front().arrivalPosition[1] == 60.0f,
               "TES3 named-cell load doors resolve to runtime transitions");
    expectTrue(std::any_of(merged.references.begin(), merged.references.end(),
                   [](const FalloutPlacedReference& reference) {
                       return reference.formId == 0x04000020u &&
                           reference.sourcePluginIndex == 4u;
                   }) &&
                   std::any_of(merged.references.begin(), merged.references.end(),
                   [](const FalloutPlacedReference& reference) {
                       return reference.formId == 0x05000030u &&
                           reference.sourcePluginIndex == 5u;
                   }),
               "placed references retain the winning plugin index for VMAD remapping");
    expectTrue(merged.land != nullptr && merged.land->sourcePluginIndex == 4u,
               "the later TR LAND wins and a reference-only factions patch retains it");
    expectTrue(merged.land != nullptr && !merged.land->morrowindTextureGrid.empty() &&
                   merged.land->morrowindTextureGrid[0] == 8u,
               "the winning LAND retains its plugin-local VTEX palette index");

    FalloutCellRecord mergedInterior;
    expectTrue(interior != nullptr &&
                   extractFalloutCellMerged(index, order, *interior, mergedInterior, error),
               ("the case-insensitive Canalworks interior extracts: " + error).c_str());
    expectTrue(interior && interior->hasLighting && mergedInterior.hasLighting &&
                   std::abs(mergedInterior.ambientColor[0] - 32.f/255.f) < 1e-6f &&
                   std::abs(mergedInterior.directionalColor[1] - 96.f/255.f) < 1e-6f &&
                   std::abs(interior->fogColor[2] - 160.f/255.f) < 1e-6f,
               "TES3 AMBI authored colors survive indexing and merged extraction");
    expectTrue(mergedInterior.references.size() == 3u,
               "named-interior extraction includes base and TR contributions");

    FalloutCellRecord mergedSecondExterior;
    expectTrue(secondExterior != nullptr &&
                   extractFalloutCellMerged(
                       index, order, *secondExterior, mergedSecondExterior, error),
               ("the LAND-first exterior extracts: " + error).c_str());
    expectTrue(mergedSecondExterior.land != nullptr &&
                   mergedSecondExterior.land->sourcePluginIndex == 0u &&
                   mergedSecondExterior.references.size() == 1u,
               "a later CELL retains terrain contributed earlier without a CELL");
    if (mergedSecondExterior.land) {
        const auto& grid = mergedSecondExterior.land->morrowindTextureGrid;
        expectTrue(grid.size() == 256u && grid[0] == 1u && grid[1] == 2u &&
                       grid[4] == 0u && grid[16] == 1u,
                   "TES3 VTEX unswizzles asymmetric rock and default samples without shifting axes");
        const auto surface = morrowindTerrainSurface(mergedSecondExterior);
        odai::bethesda::BethesdaPhysicsWorld physics;
        std::string physicsError;
        expectTrue(surface.valid() && physics.addTerrainCell(surface, physicsError),
                   ("decoded TES3 LAND creates headless terrain collision: " + physicsError).c_str());
        for (const auto [row, col, expectedHeight] : {
                 std::tuple{0, 0, 80.0f}, std::tuple{0, 1, 96.0f},
                 std::tuple{1, 0, 104.0f}, std::tuple{1, 1, 96.0f}}) {
            const auto post = surface.post(row, col);
            const auto hit = physics.castDown({post.x, post.y + 200.0f, post.z}, 400.0f);
            expectTrue(hit.has_value() && hit->terrainCell ==
                           odai::bethesda::TerrainCellCoord{6, -28} &&
                           std::abs(hit->position.y - expectedHeight) < 0.05f &&
                           std::abs(hit->distance - 200.0f) < 0.05f,
                       "physics ray matches decoded VHGT post, cell coordinate and distance");
        }
    }
    if (merged.land && mergedSecondExterior.land) {
        const auto& heights = merged.land->heights;
        expectTrue(heights.size() == 65u * 65u && heights[0] == 80.0f &&
                       heights[1] == 96.0f && heights[65] == 104.0f &&
                       heights[66] == 96.0f,
                   "TES3 VHGT offset and row/column deltas decode at known posts");
        FalloutAssetSource terrainAssets;
        expectTrue(terrainAssets.open(dataDir), "TES3 terrain fixture assets open");
        FalloutWorldTables terrainTables;
        for (const FalloutCellRecord* cell : {&merged, &mergedSecondExterior}) {
            CellSceneBuilder terrainBuilder(terrainAssets, terrainTables);
            terrainBuilder.addCellTerrain(*cell);
            const auto& terrainScene = terrainBuilder.scene();
            expectTrue(!terrainScene.meshes.empty(), "TES3 LAND creates imported terrain mesh");
            if (terrainScene.meshes.empty()) continue;
            const auto& mesh = terrainScene.meshes.front();
            expectTrue(mesh.indices.size() == 64u * 64u * 6u && !mesh.vertices.empty(),
                       "TES3 terrain covers a connected 64 by 64 quad cell");
            const float originX = static_cast<float>(cell->gridX) * 8192.0f;
            const float originZ = -static_cast<float>(cell->gridZ) * 8192.0f;
            float minX = std::numeric_limits<float>::max();
            float maxX = std::numeric_limits<float>::lowest();
            float minZ = std::numeric_limits<float>::max();
            float maxZ = std::numeric_limits<float>::lowest();
            bool samples[4]{};
            for (const auto& vertex : mesh.vertices) {
                for (float value : vertex.position) expectTrue(std::isfinite(value), "TES3 terrain vertex is finite");
                for (float value : vertex.normal) expectTrue(std::isfinite(value), "TES3 terrain normal is finite");
                minX = std::min(minX, vertex.position[0]);
                maxX = std::max(maxX, vertex.position[0]);
                minZ = std::min(minZ, vertex.position[2]);
                maxZ = std::max(maxZ, vertex.position[2]);
                const float x = vertex.position[0] - originX;
                const float z = originZ - vertex.position[2];
                if (x == 0.0f && z == 0.0f && vertex.position[1] == 80.0f) samples[0] = true;
                if (x == 128.0f && z == 0.0f && vertex.position[1] == 96.0f) samples[1] = true;
                if (x == 0.0f && z == 128.0f && vertex.position[1] == 104.0f) samples[2] = true;
                if (x == 128.0f && z == 128.0f && vertex.position[1] == 96.0f) samples[3] = true;
            }
            expectTrue(std::all_of(std::begin(samples), std::end(samples), [](bool present) { return present; }),
                       "TES3 imported terrain preserves known non-flat elevation samples and axes");
            expectTrue(minX == originX && maxX == originX + 8192.0f &&
                           minZ == originZ - 8192.0f && maxZ == originZ,
                       "TES3 terrain occupies its exterior cell bounds without overlap");
        }
    }

    FalloutWorldTables tables;
    expectTrue(buildFalloutWorldTables(order, tables, error),
               ("the merged TES3 world tables build: " + error).c_str());
    const auto crate = tables.baseFormIdsByEditorId.find("crate");
    expectTrue(crate != tables.baseFormIdsByEditorId.end(),
               "TES3 string-keyed bases receive one global synthetic ID");
    expectTrue(crate != tables.baseFormIdsByEditorId.end() &&
                   tables.staticModelPaths.at(crate->second) == "tr_crate.nif",
               "a later TES3 base definition overrides the model behind that ID");
    expectTrue(crate != tables.baseFormIdsByEditorId.end() &&
                   tables.staticRecordTypes.at(crate->second) == "ACTI",
               "a later TES3 base definition overrides the type behind that ID");
    const auto guar = tables.baseFormIdsByEditorId.find("guar");
    expectTrue(guar != tables.baseFormIdsByEditorId.end() &&
                   tables.staticModelPaths.at(guar->second) == "r\\Guar.NIF" &&
                   tables.staticRecordTypes.at(guar->second) == "CREA",
               "TES3 creature models enter the placed imported-scene tables");
    const auto lamp = tables.baseFormIdsByEditorId.find("red_lamp");
    expectTrue(lamp != tables.baseFormIdsByEditorId.end() &&
                   tables.lightsByFormId.contains(lamp->second) &&
                   tables.lightsByFormId.at(lamp->second).radius == 256.0f &&
                   tables.lightsByFormId.at(lamp->second).color[0] >
                       tables.lightsByFormId.at(lamp->second).color[1],
               "TES3 LHDT light radius and colored emitter reach world tables");
    FalloutAssetSource lightAssets;
    expectTrue(lightAssets.open(dataDir), "TES3 light fixture assets open");
    CellSceneBuilder lightBuilder(lightAssets, tables);
    lightBuilder.addCellStatics(mergedInterior);
    expectTrue(lightBuilder.scene().lights.size() == 1u &&
                   lightBuilder.scene().lights.front().radius == 256.0f &&
                   lightBuilder.scene().lights.front().color[0] >
                       lightBuilder.scene().lights.front().color[1],
               "TES3 placed LIGH becomes an imported-scene colored local light");
    const std::uint64_t tdPalette = (3ull << 32u) | 8u;
    const std::uint64_t trPalette = (4ull << 32u) | 8u;
    expectTrue(tables.morrowindLandTexturePaths.at(tdPalette) == "other_ground.dds" &&
                   tables.morrowindLandTexturePaths.at(trPalette) == "tr_ground.dds",
               "identical LTEX indices in different TES3 plugins resolve through their own palettes");
    expectTrue(tables.morrowindLandTexturePaths.at(1u) == "tr_ground.dds",
               "a later LTEX with the same editor ID overrides the path for earlier LAND too");

    // Distinct one-pixel DDS assets exercise the ordinary loose-file VFS and
    // material generation without depending on copyrighted game data.
    fs::create_directories(dataDir / "textures");
    const auto writeTerrainDds = [&](const std::string& name, std::uint32_t rgba) {
        std::vector<std::uint8_t> dds(132u, 0u);
        const auto word = [&](std::size_t at, std::uint32_t value) {
            std::memcpy(dds.data() + at, &value, 4u);
        };
        word(0, 0x20534444u); word(4, 124u); word(8, 0x100fu);
        word(12, 1u); word(16, 1u); word(20, 4u); word(28, 1u);
        word(76, 32u); word(80, 0x41u); word(88, 32u);
        word(92, 0xff0000u); word(96, 0xff00u); word(100, 0xffu);
        word(104, 0xff000000u); word(108, 0x1000u); word(128, rgba);
        std::ofstream out(dataDir / "textures" / name, std::ios::binary);
        out.write(reinterpret_cast<const char*>(dds.data()), static_cast<std::streamsize>(dds.size()));
    };
    writeTerrainDds("tr_ground.dds", 0xff605040u);
    writeTerrainDds("rock.dds", 0xff808080u);
    writeTerrainDds("_land_default.dds", 0xff405060u);
    FalloutAssetSource paintedAssets;
    expectTrue(paintedAssets.open(dataDir), "TES3 painted terrain VFS opens");
    CellSceneBuilder paintedBuilder(paintedAssets, tables);
    paintedBuilder.addCellTerrain(mergedSecondExterior);
    const auto& painted = paintedBuilder.scene();
    expectTrue(painted.textures.size() == 3u,
               "TES3 ground, rock and default terrain assets all load through VFS");
    if (!painted.meshes.empty() && painted.textures.size() == 3u) {
        const auto& mesh = painted.meshes.front();
        const float originX = 6.0f * 8192.0f;
        const float originZ = 28.0f * 8192.0f;
        const auto textureAt = [&](float x, float row) -> std::string {
            for (const auto& part : mesh.parts) {
                for (std::uint32_t i = part.firstIndex; i < part.firstIndex + part.indexCount; ++i) {
                    const auto& v = mesh.vertices[mesh.indices[i]];
                    if (v.position[0] == originX + x && v.position[2] == originZ - row &&
                        part.textureIndex < painted.textures.size())
                        return painted.textures[part.textureIndex].sourcePath;
                }
            }
            return {};
        };
        expectTrue(textureAt(256.0f, 256.0f) == "textures\\tr_ground.dds" &&
                       textureAt(768.0f, 256.0f) == "textures\\rock.dds" &&
                       textureAt(2304.0f, 256.0f) == "textures\\_land_default.dds",
                   "known terrain positions select the correct LTEX and default textures");
        bool blended = false;
        for (const auto& vertex : mesh.vertices) {
            if (vertex.position[0] != originX + 512.0f ||
                vertex.position[2] != originZ - 256.0f) continue;
            for (int slot = 0; slot < 3; ++slot) {
                const auto index = vertex.layerTextureIndex[slot];
                if (index < painted.textures.size() &&
                    painted.textures[index].sourcePath == "textures\\rock.dds" &&
                    vertex.layerWeight[slot] > 0.0f && vertex.layerWeight[slot] < 1.0f)
                    blended = true;
            }
        }
        expectTrue(blended, "TES3 texture boundary carries a fractional rock blend weight");
    }
    FalloutWorldTables missingTextureTables = tables;
    missingTextureTables.morrowindLandTexturePaths[2u] = "missing_rock.dds";
    CellSceneBuilder missingTextureBuilder(paintedAssets, missingTextureTables);
    missingTextureBuilder.addCellTerrain(mergedSecondExterior);
    const auto& missingTextureScene = missingTextureBuilder.scene();
    expectTrue(missingTextureScene.textures.size() == 2u &&
                   !missingTextureScene.meshes.empty(),
               "missing TES3 LTEX asset uses a deterministic loaded default texture");
    if (!missingTextureScene.meshes.empty()) {
        for (const auto& part : missingTextureScene.meshes.front().parts) {
            expectTrue(part.textureIndex < missingTextureScene.textures.size(),
                       "missing TES3 LTEX never leaves an invalid terrain material index");
        }
    }

    const std::string fingerprintBefore = order.fingerprint();
    {
        std::ofstream append(dataDir / "TR_Factions.esp", std::ios::binary | std::ios::app);
        append.put('\0');
    }
    FalloutLoadOrder changed;
    expectTrue(changed.open(dataDir, {"Morrowind.esm", "TR_Factions.esp"}, error),
               "the content-stamp fixture reopens after a size change");
    expectTrue(fingerprintBefore != changed.fingerprint(),
               "changing plugin content without renaming it invalidates the cache fingerprint");

    const std::string fingerprintAfterSizeChange = changed.fingerprint();
    const fs::path factionsPath = dataDir / "TR_Factions.esp";
    const auto oldStamp = fs::last_write_time(factionsPath, cleanupError);
    cleanupError.clear();
    fs::last_write_time(factionsPath, oldStamp + std::chrono::seconds(2), cleanupError);
    expectTrue(!cleanupError, "the cache fixture modification time can be changed");
    FalloutLoadOrder retimestamped;
    expectTrue(retimestamped.open(dataDir, {"Morrowind.esm", "TR_Factions.esp"}, error),
               "the content-stamp fixture reopens after an mtime-only change");
    expectTrue(fingerprintAfterSizeChange != retimestamped.fingerprint(),
               "changing only a plugin modification time invalidates the cache fingerprint");

    fs::remove_all(dataDir, cleanupError);
}

// The LOD block origin must floor toward negative infinity, not truncate:
// truncation makes the blocks straddling zero twice as wide as every other and
// silently maps cells to the wrong distant tile.
void testLandLodBlockOrigin() {
    using odai::importer::bethesda::landLodBlockOrigin;

    expectTrue(landLodBlockOrigin(0) == 0, "cell 0 is in block 0");
    expectTrue(landLodBlockOrigin(3) == 0, "cell 3 is in block 0");
    expectTrue(landLodBlockOrigin(4) == 4, "cell 4 starts block 4");
    expectTrue(landLodBlockOrigin(7) == 4, "cell 7 is in block 4");
    expectTrue(landLodBlockOrigin(-1) == -4, "cell -1 is in block -4, not block 0");
    expectTrue(landLodBlockOrigin(-4) == -4, "cell -4 starts block -4");
    expectTrue(landLodBlockOrigin(-5) == -8, "cell -5 is in block -8");
    expectTrue(landLodBlockOrigin(-8) == -8, "cell -8 starts block -8");
    // Against a real measured extent: WastelandNV blocks span x -32..40 step 4.
    expectTrue(landLodBlockOrigin(-32) == -32, "the lowest measured WastelandNV block maps to itself");
    expectTrue(landLodBlockOrigin(43) == 40, "cell 43 falls in the highest measured block");
}

// The same flooring has to hold for every tier, not just the finest one: the
// terrain LOD pyramid is level4/8/16/32 and a coarse tier is exactly where a
// truncating divide does the most damage, because its zero-straddling tile
// would be 64 cells wide instead of 32.
void testLandLodTileOriginAcrossTiers() {
    using odai::importer::bethesda::kLandLodTierCellCounts;
    using odai::importer::bethesda::landLodTileOrigin;
    using odai::importer::bethesda::landLodTileSize;

    expectTrue(landLodTileOrigin(-5, 8) == -8, "cell -5 is in tier-8 tile -8");
    expectTrue(landLodTileOrigin(-8, 8) == -8, "cell -8 starts tier-8 tile -8");
    expectTrue(landLodTileOrigin(-9, 8) == -16, "cell -9 drops to tier-8 tile -16");
    expectTrue(landLodTileOrigin(31, 32) == 0, "cell 31 is still in tier-32 tile 0");
    expectTrue(landLodTileOrigin(32, 32) == 32, "cell 32 starts tier-32 tile 32");
    expectTrue(landLodTileOrigin(-1, 32) == -32, "cell -1 is in tier-32 tile -32, not tile 0");
    // The measured WastelandNV extent: level32 tiles run x -32..96 step 32.
    expectTrue(landLodTileOrigin(-32, 32) == -32, "the lowest measured level32 tile maps to itself");

    // Every tier must agree with the finest one wherever they line up, and each
    // tile origin must itself be a multiple of the tier width.
    for (const int tier : kLandLodTierCellCounts) {
        for (std::int32_t cell = -70; cell <= 70; ++cell) {
            const std::int32_t origin = landLodTileOrigin(cell, tier);
            expectTrue(origin % tier == 0, "a tile origin is a multiple of the tier width");
            expectTrue(origin <= cell && cell < origin + tier, "a cell lies inside its own tile");
        }
    }

    expectTrue(landLodTileSize(4) == 16384.0f, "a tier-4 tile is 4 cells of 4096 units");
    expectTrue(landLodTileSize(32) == 131072.0f, "a tier-32 tile is 32 cells of 4096 units");
}

// The two LOD sets must not be reachable through each other. Both answer to
// <ws>.level4.x<X>.y<Y>.nif and both parse into geometry, so a wrong directory
// is silent -- the cooker used to derive it from `tier == 4` and cooked distant
// buildings whenever terrain level4 was asked for. These strings are the two
// paths verified against the retail archives with `--find`.
void testLandLodTilePaths() {
    using odai::importer::bethesda::LandLodSet;
    using odai::importer::bethesda::landLodTierExists;
    using odai::importer::bethesda::landLodTilePath;

    expectTrue(
        landLodTilePath("wastelandnv", LandLodSet::Terrain, 4, 24, -12) ==
            "landscape\\lod\\wastelandnv\\wastelandnv.level4.x24.y-12.nif",
        "terrain level4 sits directly under the worldspace directory");
    expectTrue(
        landLodTilePath("wastelandnv", LandLodSet::Objects, 4, 24, -12) ==
            "landscape\\lod\\wastelandnv\\blocks\\wastelandnv.level4.x24.y-12.nif",
        "object level4 sits under blocks\\");
    expectTrue(
        landLodTilePath("tamriel", LandLodSet::SkyrimObjects, 4, 4, -4) ==
            "terrain\\tamriel\\objects\\tamriel.4.4.-4.bto",
        "Skyrim object LOD uses the BTO naming scheme");
    expectTrue(
        landLodTilePath("tamriel", LandLodSet::SkyrimTerrain, 4, 4, -4) ==
            "terrain\\tamriel\\tamriel.4.4.-4.btr",
        "Skyrim terrain LOD uses the BTR naming scheme");
    expectTrue(
        landLodTilePath("wastelandnv", LandLodSet::Terrain, 32, -32, 0) ==
            "landscape\\lod\\wastelandnv\\wastelandnv.level32.x-32.y0.nif",
        "a coarse terrain tier keeps the same shape, negative coordinate and all");

    // The pyramid is terrain-only. Measured: blocks\ holds 301 level4 tiles for
    // WastelandNV and nothing whatsoever at level8/16/32.
    for (const int tier : odai::importer::bethesda::kLandLodTierCellCounts) {
        expectTrue(landLodTierExists(LandLodSet::Terrain, tier), "every terrain tier exists");
        expectTrue(
            landLodTierExists(LandLodSet::SkyrimTerrain, tier),
            "every Skyrim terrain tier exists");
    }
    expectTrue(landLodTierExists(LandLodSet::Objects, 4), "object LOD exists at level4");
    expectTrue(
        landLodTierExists(LandLodSet::SkyrimObjects, 4),
        "Skyrim object LOD exists at level4");
    expectTrue(
        !landLodTierExists(LandLodSet::SkyrimObjects, 8),
        "Skyrim object LOD has no level8");
    expectTrue(!landLodTierExists(LandLodSet::Objects, 8), "object LOD has no level8");
    expectTrue(!landLodTierExists(LandLodSet::Objects, 32), "object LOD has no level32");
    expectTrue(!landLodTierExists(LandLodSet::Terrain, 2), "there is no level2 tier");
}

void testOblivionDistantSceneryPolicy() {
    using namespace odai::importer;
    using namespace odai::importer::bethesda;
    expectTrue(oblivionDistantModelPath("Architecture/House.NIF") == "architecture\\house_far.nif",
        "TES4 VWD uses an authored sibling mesh");
    expectTrue(oblivionDistantModelPath("house_far.nif") == "house_far.nif", "far suffix is not duplicated");
    expectTrue(oblivionDistantModelPath("tree.spt").empty(), "SPT is not treated as an object NIF");
    FalloutWorldTables tables;
    tables.staticRecordTypes[1] = "TREE"; tables.treesByFormId[1] = {};
    tables.staticRecordTypes[2] = "STAT";
    tables.staticRecordTypes[3] = "ACTI";
    FalloutCellIndex index;
    OblivionDistantRequest request;
    request.cellX = -10; request.cellY = 20;
    request.treeRadius = 8; request.objectRadius = 16;
    FalloutPlacedReference ref;
    ref.formId = 42; ref.baseFormId = 1; ref.sourcePluginIndex = 7;
    ref.position[0] = -5 * kExteriorCellSize; ref.position[1] = 20 * kExteriorCellSize;
    ref.position[2] = 12000; ref.rotationRadians[2] = 0.7f; ref.scale = 1.3f;
    expectTrue(selectOblivionDistantReference(ref,tables,index,request), "tree selected outside near cells");
    request.detailedCells.insert({-5,20});
    expectTrue(!selectOblivionDistantReference(ref,tables,index,request), "resident detail suppresses duplicate billboard");
    request.detailedCells.clear();
    ref.baseFormId = 2;
    expectTrue(!selectOblivionDistantReference(ref,tables,index,request), "unflagged object does not become VWD");
    ref.recordFlags = 0x8000;
    expectTrue(selectOblivionDistantReference(ref,tables,index,request), "authored VWD static selected");
    ref.recordFlags |= 0x800;
    expectTrue(!selectOblivionDistantReference(ref,tables,index,request), "disabled distant static stays hidden");
    ref.hasEnableParent = true;
    index.cellIndexByReferenceFormId[42] = 0; index.cellIndexByReferenceFormId[10] = 0;
    index.referenceEnableStates[10] = {0,false,true,false};
    index.referenceEnableStates[42] = {10,true,true,false};
    expectTrue(selectOblivionDistantReference(ref,tables,index,request), "opposite enable parent uses resolved initial state");
    index.referenceEnableStates[42].opposite = false;
    expectTrue(!selectOblivionDistantReference(ref,tables,index,request), "disabled parent hides distant placement");
    ref.hasEnableParent = false; ref.recordFlags = 0x8000; ref.isDeleted = true;
    expectTrue(!selectOblivionDistantReference(ref,tables,index,request), "load-order deletion stays deleted");
    ref.isDeleted = false; ref.baseFormId = 3;
    expectTrue(!selectOblivionDistantReference(ref,tables,index,request), "activator simulation is outside this static slice");
    ref.baseFormId = 1; ref.position[0] = 0;
    expectTrue(!selectOblivionDistantReference(ref,tables,index,request), "tree radius bounds the far canopy");
    ref.baseFormId = 2;
    expectTrue(selectOblivionDistantReference(ref,tables,index,request), "building window can extend beyond trees");
    ref.position[0] = std::numeric_limits<float>::quiet_NaN();
    expectTrue(!selectOblivionDistantReference(ref,tables,index,request), "nonfinite reference rejected before grid cast");
    expectTrue(ref.sourcePluginIndex == 7 && ref.formId == 42 && ref.scale == 1.3f,
        "selection preserves winning provenance and transform");

    ImportedScene scene;
    scene.instances.resize(2); scene.instances[1].sourceReferenceFormId = 42;
    scene.packedDraws.resize(4);
    for (unsigned i=0;i<4;++i) { scene.packedDraws[i].firstIndex=i*12; scene.packedDraws[i].indexCount=12; }
    ImportedScenePageRange page; page.firstDraw=0; page.drawCount=3;
    scene.pageRanges.push_back(page); page.firstDraw=3; page.drawCount=1; scene.pageRanges.push_back(page);
    scene.packedVertices.resize(4); scene.packedIndices.resize(48);
    for (unsigned i=0;i<48;++i) scene.packedIndices[i]=i/12;
    scene.packedVertices[2].flags = kImportedSceneMaterialFlagAlphaBlend;
    batchOblivionDistantDraws(scene);
    expectTrue(scene.packedDraws.size()==3 && scene.packedDraws[0].indexCount==24,
        "compatible distant draws batch within each page");
    expectTrue(scene.pageRanges[0].drawCount==2 && scene.pageRanges[1].firstDraw==2,
        "page boundaries remain cullable after batching");
    expectTrue(scene.instances[1].sourceReferenceFormId==42,
        "batching retains source-instance provenance");
}

void testOblivionDistantSceneryBuild() {
    using namespace odai::importer;
    using namespace odai::importer::bethesda;
    namespace fs = std::filesystem;
    const auto root = fs::temp_directory_path() / "odai_oblivion_distant_scene_test";
    std::error_code ignored; fs::remove_all(root,ignored);
    fs::create_directories(root / "meshes");
    fs::create_directories(root / "textures/trees/billboards");
    const auto write = [&](const fs::path& path, const std::vector<std::uint8_t>& bytes) {
        std::ofstream out(path,std::ios::binary);
        out.write(reinterpret_cast<const char*>(bytes.data()),bytes.size());
    };
    write(root / "meshes/house_far.nif", buildChainedNif("NiNode",17.f,0));
    write(root / "textures/trees/billboards/tree.dds", tes3_texture_fixture::bc1Dds(4));
    constexpr auto format = EsmPluginFormat::kOblivion;
    const auto reference = [&](std::uint32_t id, std::uint32_t base, int cell, std::uint32_t flags) {
        std::vector<std::uint8_t> name; appendPod(name,base);
        auto body=buildSubrecord("NAME",name);
        std::vector<std::uint8_t> pose;
        for (float value : {cell*kExteriorCellSize,0.f,1200.f,0.f,0.f,0.4f}) appendPod(pose,value);
        const auto data=buildSubrecord("DATA",pose); body.insert(body.end(),data.begin(),data.end());
        return buildRecord("REFR",id,flags,body,format);
    };
    FalloutCellIndex index;
    FalloutCellIndexEntry entry; entry.cellFormId=20; entry.worldspaceFormId=60;
    entry.hasGridCoords=true; entry.gridX=5;
    for (int layer=0;layer<2;++layer) {
        auto bytes=buildTes4Record(layer ? std::vector<std::string>{"Base.esm"} : std::vector<std::string>{},format);
        std::vector<std::uint8_t> records;
        const auto append=[&](const auto& record){records.insert(records.end(),record.begin(),record.end());};
        append(reference(100,1,layer ? 8 : 5,0x8000));
        if (!layer) append(reference(101,2,5,0));
        append(reference(102,1,5,layer ? 0x8020 : 0x8000));
        const auto group=buildGroup("CELL",6,records,format);
        entry.contributions.push_back({std::size_t(layer),bytes.size(),std::uint32_t(group.size()),0,0});
        bytes.insert(bytes.end(),group.begin(),group.end());
        const auto path=root / (layer ? "Patch.esp" : "Base.esm");
        write(path,bytes); index.pluginPaths.push_back(path);
    }
    index.cells.push_back(entry);
    for (auto id : {100u,101u,102u}) index.cellIndexByReferenceFormId[id]=0;
    FalloutLoadOrder order; std::string error;
    expectTrue(order.open(root,{"Base.esm","Patch.esp"},error),"distant fixture load order opens");
    FalloutWorldTables tables;
    tables.staticModelPaths[1]="house.nif"; tables.staticRecordTypes[1]="STAT";
    tables.staticModelPaths[2]="trees\\tree.spt"; tables.staticRecordTypes[2]="TREE";
    auto& tree=tables.treesByFormId[2]; tree.treeBillboardWidth=400; tree.treeBillboardHeight=800;
    tables.pluginFileNamesByRegularSlot[0]="Base.esm";
    FalloutAssetSource assets; expectTrue(assets.open(root),"distant synthetic assets open");
    OblivionDistantRequest request; request.worldspace=60;
    ImportedScene scene; OblivionDistantStats stats;
    expectTrue(buildOblivionDistantScene(assets,tables,index,&order,root/"Base.esm",request,scene,stats,error),
        "resolved distant scene builds from synthetic original assets");
    expectTrue(scene.instances.size()==2 && stats.objects==1 && stats.trees==1,
        "deleted override disappears while unchanged master tree survives");
    const auto moved=std::find_if(scene.instances.begin(),scene.instances.end(),[](const auto& i){return i.sourceReferenceFormId==100;});
    expectTrue(moved!=scene.instances.end(),"overridden distant building retained");
    if(moved!=scene.instances.end()) {
        expectNear(moved->transform[3],8*kExteriorCellSize,.001f,"winning patch placement used");
        expectTrue(moved->modelPath=="house_far.nif" && moved->sourceReferenceIdentity=="base.esm:0x00000064",
            "authored far asset and stable reference identity retained");
    }
    expectTrue(scene.collisionTriangles.empty() && scene.lights.empty() && scene.waterPatches.empty() && scene.particleEmitters.empty(),
        "far presentation adds no collision, lights, water or particles");
    request.detailedCells.insert({5,0});
    expectTrue(buildOblivionDistantScene(assets,tables,index,&order,root/"Base.esm",request,scene,stats,error) && scene.instances.empty(),
        "actual resident source cell hands every placement to detail");
    request.detailedCells.clear();
    request.detailedCells.insert({8,0});
    expectTrue(buildOblivionDistantScene(assets,tables,index,&order,root/"Base.esm",request,scene,stats,error) && scene.instances.size()==1,
        "position-based handoff also covers moved references");
    fs::remove_all(root,ignored);
}

void testOblivionDistantTerrain() {
    using namespace odai::importer::bethesda;
    expectTrue(landLodTilePath("60", LandLodSet::OblivionTerrain, 32, -32, 0) ==
        "landscape\\lod\\60.-32.00.32.nif", "TES4 decimal WRLD and zero-padded corner");
    expectTrue(landLodTierExists(LandLodSet::OblivionTerrain, 32), "TES4 single 32-cell tier");
    expectTrue(!landLodTierExists(LandLodSet::OblivionTerrain, 4), "TES4 has no Fallout level4");
    const auto nif = buildChainedNif("NiNode", 17.f, 0);
    const auto dds = tes3_texture_fixture::bc1Dds(4);
    const auto mesh = [&](const std::string& path, std::vector<std::uint8_t>& bytes) {
        expectTrue(path == "landscape\\lod\\60.-32.00.32.nif", "negative cell snaps to correct TES4 tile");
        bytes = nif; return true;
    };
    const auto texture = [&](const std::string& path, std::vector<std::uint8_t>& bytes) {
        expectTrue(path == "landscapelod\\generated\\60.-32.00.32.dds", "TES4 diffuse comes from matching generated tile");
        bytes = dds; return true;
    };
    odai::importer::ImportedScene scene;
    LandLodTierStats stats;
    std::string error;
    expectTrue(appendLandLodTier(mesh, texture, "60", LandLodSet::OblivionTerrain,
        32, -1, 0, -1, 0, 96.f, scene, stats, error), "synthetic TES4 terrain converts");
    expectTrue(stats.tilesParsed == 1 && stats.triangles == 1 && stats.textures == 1,
        "untextured source NIF receives its baked diffuse");
    expectTrue(scene.instances.size() == 1 && scene.textures.size() == 1, "one tile and texture emitted");
    if (!scene.instances.empty()) {
        expectTrue(scene.instances[0].modelPath == "landscape\\lod\\60.-32.00.32.nif",
            "source terrain mesh path retained on the instance");
        expectNear(scene.instances[0].transform[3], 0.f, 1e-6f, "TES4 vertices already have world X");
        expectNear(scene.instances[0].transform[11], 0.f, 1e-6f, "no Skyrim corner offset on TES4");
        expectNear(scene.instances[0].transform[7], -96.f, 1e-6f, "small handoff sink applies vertically");
    }
    if (!scene.textures.empty()) expectTrue(scene.textures[0].sourcePath ==
        "landscapelod\\generated\\60.-32.00.32.dds", "tile texture provenance retained");
    scene = {}; error.clear();
    const auto absent = [](const std::string&, std::vector<std::uint8_t>&) { return false; };
    expectTrue(!appendLandLodTier(mesh, absent, "60", LandLodSet::OblivionTerrain,
        32, -1, 0, -1, 0, 0.f, scene, stats, error) && scene.instances.empty(),
        "missing baked diffuse never emits a white terrain slab");
    expectTrue(error.find("missing/invalid terrain texture:") != std::string::npos,
        "all-missing texture diagnostic retains the specific failure");
    scene = {}; error.clear();
    const auto corrupt = [](const std::string&, std::vector<std::uint8_t>& bytes) {
        bytes = {0,1,2}; return true;
    };
    expectTrue(!appendLandLodTier(corrupt, texture, "60", LandLodSet::OblivionTerrain,
        32, -1, 0, -1, 0, 0.f, scene, stats, error) && scene.instances.empty(),
        "malformed distant NIF emits no terrain");
    expectTrue(error.find("60.-32.00.32.nif:") != std::string::npos,
        "malformed terrain diagnostic preserves source path");
}

// The skinning bind-pose identity, on a synthetic two-bone rig.
//
// This is the one property the whole character path rests on: skinning a mesh
// by its own bind pose must reproduce the mesh exactly. If it does, the basis
// change, the quaternion conversion, the inverse binds and the world-transform
// accumulation are all mutually consistent -- and if any single one of them is
// wrong, the product is not the identity and the vertices move.
//
// It is worth having synthetically as well as against retail data, because it
// pins the math independently of any file: the retail check found a 112-unit
// error from a dropped NiSkinData skinTransform, and a test that can only run
// with Fallout installed is a test CI never runs.
void testSkinnedBindPoseIsIdentity() {
    using namespace odai::importer::bethesda;

    // A root at the origin and a child offset along Bethesda +Z (up), rotated
    // 90 degrees about X so the basis change has something non-trivial to do.
    NifSkeleton nifSkeleton;
    NifSkeletonBone root;
    root.name = "Bip01";
    root.parentIndex = -1;
    root.translation[2] = 60.0f;
    nifSkeleton.bones.push_back(root);

    NifSkeletonBone child;
    child.name = "Bip01 Spine";
    child.parentIndex = 0;
    child.translation[0] = 3.0f;
    child.translation[2] = 12.0f;
    // Rotation about X by +90 degrees, row-major.
    const float rotation[9] = {1, 0, 0, 0, 0, -1, 0, 1, 0};
    std::memcpy(child.rotation, rotation, sizeof(rotation));
    nifSkeleton.bones.push_back(child);

    FalloutCharacter character;
    expectTrue(buildFalloutSkeleton(nifSkeleton, character.skeleton), "skeleton converts");
    expectTrue(character.skeleton.bones.size() == 2u, "both bones survive the conversion");
    expectTrue(character.skeleton.bones[1].parentIndex == 0, "the child keeps its parent");

    // Engine Y is Bethesda Z, so the root's 60-unit height lands on +Y.
    expectTrue(
        std::fabs(character.skeleton.bones[0].localTranslation.y - 60.0f) < 1e-4f,
        "Bethesda +Z becomes engine +Y");
    expectTrue(
        std::fabs(character.skeleton.bones[0].localTranslation.z) < 1e-4f,
        "nothing leaks into engine Z");

    // Bind-pose world transforms, computed the same way the builder does, so
    // the inverse binds below are exactly correct by construction. That is the
    // point: the test asserts the round trip, not the values.
    std::vector<odai::math::Matrix4> bindWorld(2, odai::math::Matrix4::identity());
    {
        FalloutCharacter probe = character;
        probe.inverseBindMatrices.assign(2, odai::math::Matrix4::identity());
        computeFalloutBindPose(probe, bindWorld);
    }

    // Build a shape rigidly bound one vertex per bone, whose inverse binds are
    // the true inverses of those world transforms. Inverting a rigid transform
    // is transpose-the-rotation, negate-the-rotated-translation.
    NifSkinnedModel model;
    NifSkinnedShape shape;
    shape.name = "test";
    shape.boneNames = {"Bip01", "Bip01 Spine"};
    shape.inverseBindMatrices.assign(2u * 16u, 0.0f);
    for (std::size_t b = 0; b < 2u; ++b) {
        // bindWorld is engine-space, but inverseBindMatrices are read in
        // Bethesda space and rebased by the builder. Feeding an identity here
        // and letting the per-bone value be identity keeps the algebra honest:
        // with an identity inverse bind, skinning by bone b must reproduce
        // bindWorld[b] applied to the vertex.
        float* target = shape.inverseBindMatrices.data() + (b * 16u);
        target[0] = 1.0f;
        target[5] = 1.0f;
        target[10] = 1.0f;
        target[15] = 1.0f;
    }
    // Two vertices, each fully weighted to one bone.
    shape.positions = {0.0f, 0.0f, 0.0f, 1.0f, 2.0f, 3.0f};
    shape.normals = {0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 1.0f};
    shape.uvs = {0.0f, 0.0f, 1.0f, 1.0f};
    shape.triangleIndices = {0, 1, 0};
    shape.boneIndices.assign(2u * kNifMaxBoneInfluences, 0u);
    shape.boneWeights.assign(2u * kNifMaxBoneInfluences, 0.0f);
    shape.boneIndices[0] = 0u;
    shape.boneWeights[0] = 1.0f;
    shape.boneIndices[kNifMaxBoneInfluences] = 1u;
    shape.boneWeights[kNifMaxBoneInfluences] = 1.0f;
    model.shapes.push_back(shape);

    std::string error;
    expectTrue(appendFalloutCharacterMesh(model, character, error), "the shape binds");
    expectTrue(character.unresolvedBoneCount == 0u, "both bone names resolve");
    expectTrue(character.vertices.size() == 2u, "both vertices survive");
    expectTrue(character.parts.size() == 1u, "one part is emitted");
    expectTrue(character.indices.size() == 3u, "the triangle survives");

    // With identity inverse binds, skinning vertex v by bone b must equal
    // bindWorld[b] * v. Anything else means the pose composition is wrong.
    std::vector<odai::math::Matrix4> pose;
    computeFalloutBindPose(character, pose);
    expectTrue(pose.size() == 2u, "one matrix per bone");
    for (std::size_t v = 0; v < 2u; ++v) {
        const auto& vertex = character.vertices[v];
        const odai::math::Vector3 rest{vertex.position[0], vertex.position[1], vertex.position[2]};
        const auto bone = static_cast<std::size_t>(vertex.boneIndices[0]);
        expectTrue(bone == v, "vertex is bound to its own bone");
        expectTrue(std::fabs(vertex.boneWeights[0] - 1.0f) < 1e-6f, "rigid bind has weight 1");
        const odai::math::Vector3 skinned = odai::math::transformPoint(pose[bone], rest);
        const odai::math::Vector3 expected = odai::math::transformPoint(bindWorld[bone], rest);
        expectTrue(std::fabs(skinned.x - expected.x) < 1e-3f, "skinned x matches the bind world");
        expectTrue(std::fabs(skinned.y - expected.y) < 1e-3f, "skinned y matches the bind world");
        expectTrue(std::fabs(skinned.z - expected.z) < 1e-3f, "skinned z matches the bind world");
    }
}

// Skyrim FaceGen gives every generated facial piece its own NiSkinData skin
// space even though the GPU actor has one bone palette. BSDynamicTriShape
// positions therefore have to be baked through each piece's authored bind and
// rebound to the skeleton's canonical inverse bind. Without that step the
// first piece wins: eyes may be correct while hair, brows and mouth collapse by
// roughly one actor height (or vice versa).
void testDynamicFacePartsShareOneBonePalette() {
    using namespace odai::importer::bethesda;

    NifSkeleton source;
    NifSkeletonBone head;
    head.name = "NPC Head [Head]";
    head.parentIndex = -1;
    head.translation[2] = 60.0f;
    source.bones.push_back(head);

    FalloutCharacter character;
    expectTrue(buildFalloutSkeleton(source, character.skeleton), "FaceGen skeleton converts");

    NifSkinnedModel model;
    for (int part = 0; part < 2; ++part) {
        NifSkinnedShape shape;
        shape.name = part == 0 ? "eyes" : "hair";
        shape.usesDynamicPositions = true;
        shape.boneNames = {"NPC Head [Head]"};
        shape.inverseBindMatrices.assign(16u, 0.0f);
        shape.inverseBindMatrices[0] = shape.inverseBindMatrices[5] =
            shape.inverseBindMatrices[10] = shape.inverseBindMatrices[15] = 1.0f;
        // Deliberately disagree. The shape-space transform and its inverse
        // geometry normalization cancel during the FaceGen bake.
        shape.skinTransform[11] = part == 0 ? 25.0f : -40.0f;
        shape.positions = {1.0f, 2.0f, 3.0f};
        shape.normals = {0.0f, 0.0f, 1.0f};
        shape.uvs = {0.0f, 0.0f};
        shape.triangleIndices = {0, 0, 0};
        shape.boneIndices.assign(kNifMaxBoneInfluences, 0u);
        shape.boneWeights.assign(kNifMaxBoneInfluences, 0.0f);
        shape.boneWeights[0] = 1.0f;
        model.shapes.push_back(std::move(shape));
    }

    std::string error;
    expectTrue(appendFalloutCharacterMesh(model, character, error), "FaceGen pieces bind");
    expectTrue(character.vertices.size() == 2u, "both FaceGen pieces survive");
    expectTrue(character.conflictingInverseBindCount == 0u,
               "shape-local FaceGen binds do not conflict in the shared palette");

    std::vector<odai::math::Matrix4> pose;
    computeFalloutBindPose(character, pose);
    for (const auto& vertex : character.vertices) {
        const odai::math::Vector3 rest{
            vertex.position[0], vertex.position[1], vertex.position[2]};
        const odai::math::Vector3 skinned = odai::math::transformPoint(pose[0], rest);
        expectTrue(std::fabs(skinned.x - rest.x) < 1e-3f, "FaceGen bind preserves x");
        expectTrue(std::fabs(skinned.y - rest.y) < 1e-3f, "FaceGen bind preserves y");
        expectTrue(std::fabs(skinned.z - rest.z) < 1e-3f, "FaceGen bind preserves z");
        expectTrue(rest.y > 50.0f, "FaceGen remains at head height");
    }
}

// Influence truncation must renormalize, not merely drop.
//
// Weights that no longer sum to 1 do not make a vertex slightly wrong -- they
// scale it toward the world origin, which for a character standing anywhere but
// the origin is a spike across the map.
void testSkinnedInfluenceWeightsAreNormalized() {
    using namespace odai::importer::bethesda;

    NifSkeleton nifSkeleton;
    for (int i = 0; i < 6; ++i) {
        NifSkeletonBone bone;
        bone.name = "bone" + std::to_string(i);
        bone.parentIndex = (i == 0) ? -1 : 0;
        bone.translation[0] = static_cast<float>(i);
        nifSkeleton.bones.push_back(bone);
    }
    FalloutCharacter character;
    expectTrue(buildFalloutSkeleton(nifSkeleton, character.skeleton), "skeleton converts");

    NifSkinnedModel model;
    NifSkinnedShape shape;
    shape.name = "overweighted";
    for (int i = 0; i < 6; ++i) {
        shape.boneNames.push_back("bone" + std::to_string(i));
    }
    shape.inverseBindMatrices.assign(6u * 16u, 0.0f);
    for (std::size_t b = 0; b < 6u; ++b) {
        float* target = shape.inverseBindMatrices.data() + (b * 16u);
        target[0] = target[5] = target[10] = target[15] = 1.0f;
    }
    shape.positions = {0.0f, 0.0f, 0.0f};
    shape.triangleIndices = {0, 0, 0};
    // Six influences on one vertex, which is what the parser would hand over
    // before reduction. The builder consumes an already-reduced shape, so the
    // reduction is exercised through the parser's own contract: only four slots
    // exist, and they must already be normalized.
    shape.boneIndices.assign(kNifMaxBoneInfluences, 0u);
    shape.boneWeights.assign(kNifMaxBoneInfluences, 0.0f);
    // Deliberately non-unit input catches accidental reliance on parser-side
    // normalization (and represents quantized or reduced source influences).
    const float kept[kNifMaxBoneInfluences] = {0.399f, 0.299f, 0.199f, 0.099f};
    for (int k = 0; k < kNifMaxBoneInfluences; ++k) {
        shape.boneIndices[static_cast<std::size_t>(k)] = static_cast<std::uint16_t>(k);
        shape.boneWeights[static_cast<std::size_t>(k)] = kept[k];
    }
    model.shapes.push_back(shape);

    std::string error;
    expectTrue(appendFalloutCharacterMesh(model, character, error), "the shape binds");
    expectTrue(character.vertices.size() == 1u, "one vertex");
    float sum = 0.0f;
    for (int k = 0; k < kNifMaxBoneInfluences; ++k) {
        sum += character.vertices[0].boneWeights[k];
    }
    expectTrue(std::fabs(sum - 1.0f) < 1e-5f, "the surviving weights sum to 1");

    // A bone the skeleton does not have must be counted, and its vertex slot
    // zeroed rather than left pointing at a bogus index.
    NifSkinnedModel stray;
    NifSkinnedShape strayShape = shape;
    strayShape.boneNames[0] = "no_such_bone";
    stray.shapes.push_back(strayShape);
    const std::uint32_t before = character.unresolvedBoneCount;
    const std::size_t indicesBefore = character.indices.size();
    expectTrue(appendFalloutCharacterMesh(stray, character, error), "the stray shape still binds");
    expectTrue(character.unresolvedBoneCount == before + 1u, "the missing bone is counted");
    expectTrue(
        character.indices.size() == indicesBefore &&
            character.droppedUnresolvedBoneTriangleCount == 1u,
        "a triangle with an unresolved positive-weight bone cannot stretch to world origin");

    NifSkinnedShape normalShape = shape;
    normalShape.positions = {0, 0, 0, 0, 1, 0, 0, 0, 1};
    normalShape.triangleIndices = {0, 1, 2};
    normalShape.normals.clear();
    normalShape.normalTexturePath = "skin_msn.dds";
    normalShape.modelSpaceNormals = true;
    normalShape.lightingMaterial.softLightingRolloff = .4f;
    normalShape.lightingMaterial.specularStrength = 2.69f;
    normalShape.lightingMaterial.textures = {"skin.dds", "skin_msn.dds", "skin_sk.dds"};
    normalShape.boneIndices.assign(3 * kNifMaxBoneInfluences, 0);
    normalShape.boneWeights.assign(3 * kNifMaxBoneInfluences, 0.f);
    for (int v = 0; v < 3; ++v) normalShape.boneWeights[v * kNifMaxBoneInfluences] = 1.f;
    NifSkinnedModel noNormals;
    noNormals.shapes = {normalShape};
    auto firstNormalVertex = character.vertices.size();
    expectTrue(appendFalloutCharacterMesh(noNormals, character, error), "normal-less skin binds");
    for (std::size_t v = firstNormalVertex; v < character.vertices.size(); ++v) {
        expectTrue(std::fabs(character.vertices[v].normal[0] - 1.f) < 1e-5f,
            "missing normals follow triangle surface rather than world up");
        expectTrue(std::fabs(character.vertices[v].normal[1]) < 1e-5f, "vertical surface is not lit as horizontal");
    }
    expectTrue(character.parts.back().modelSpaceNormals && character.parts.back().normalTexturePath == "skin_msn.dds",
        "skin model-space material survives assembly");
    expectNear(character.parts.back().lightingMaterial.softLightingRolloff, .4f, 1e-5f, "skin scattering survives assembly");
    expectTrue(character.parts.back().lightingMaterial.textures.size() == 3, "skin lighting texture catalog survives assembly");
    const auto& basis = character.vertices[firstNormalVertex].modelNormalBasis;
    expectTrue(std::fabs(basis[0]-1.f) < 1e-5f && std::fabs(basis[5]+1.f) < 1e-5f && std::fabs(basis[7]-1.f) < 1e-5f,
        "model-space basis converts all signed axes from Bethesda Z-up to engine Y-up");
    auto lowWeight = noNormals;
    auto highWeight = noNormals;
    highWeight.shapes[0].positions[0] = 4.f;
    expectTrue(interpolateSkinnedWeight(lowWeight, highWeight, .25f, error), "compatible weight pair interpolates");
    expectTrue(std::fabs(highWeight.shapes[0].positions[0] - 1.f) < 1e-5f, "weight uses fractional actor size");
    lowWeight.shapes[0].triangleIndices = {2, 1, 0};
    expectTrue(!interpolateSkinnedWeight(lowWeight, highWeight, .5f, error), "mismatched weight topology rejected");
    expectTrue(std::fabs(highWeight.shapes[0].positions[0] - 1.f) < 1e-5f, "failed morph is transactional");
    noNormals.shapes[0].normals = {0, 0, -1, 0, 0, -1, 0, 0, -1};
    firstNormalVertex = character.vertices.size();
    expectTrue(appendFalloutCharacterMesh(noNormals, character, error), "authored-normal skin binds");
    expectTrue(character.vertices[firstNormalVertex].normal[1] < -.99f,
        "authored normals are preserved instead of regenerated");

}

}  // namespace

// The .kf ControlledBlock stride, and the basis change applied to its keys.
//
// Both are places where being wrong produces confident nonsense rather than a
// failure. A ControlledBlock at NIF 20.2.0.7 is 29 bytes and is NOT 4-byte
// aligned -- a one-byte priority sits between two string indices -- so reading
// it as an aligned struct still yields in-range-looking refs for the first
// entry or two before wandering off. And an animation key is a bone's local
// transform, the same kind of quantity as its bind pose, so it has to go
// through the same Bethesda-to-engine conversion; converting it differently
// gives a character whose rest pose is right and whose every animated frame is
// rotated into the floor.
void testKfAnimationStrideAndBasisChange() {
    using namespace odai::importer::bethesda;

    std::vector<std::uint8_t> sequenceBlock;
    appendPod(sequenceBlock, static_cast<std::int32_t>(2));   // name -> "TestClip"
    appendPod(sequenceBlock, static_cast<std::uint32_t>(1));  // numControlledBlocks
    appendPod(sequenceBlock, static_cast<std::uint32_t>(0));  // arrayGrowBy
    // The 29-byte ControlledBlock, field by field.
    appendPod(sequenceBlock, static_cast<std::int32_t>(1));   // interpolator -> block 1
    appendPod(sequenceBlock, static_cast<std::int32_t>(-1));  // controller (absent in a .kf)
    appendPod(sequenceBlock, static_cast<std::uint8_t>(20));  // priority -- the misaligning byte
    appendPod(sequenceBlock, static_cast<std::int32_t>(0));   // nodeName -> "Bip01 Test"
    appendPod(sequenceBlock, static_cast<std::int32_t>(-1));  // propertyType
    appendPod(sequenceBlock, static_cast<std::int32_t>(1));   // controllerType
    appendPod(sequenceBlock, static_cast<std::int32_t>(-1));  // controllerID
    appendPod(sequenceBlock, static_cast<std::int32_t>(-1));  // interpolatorID
    appendPod(sequenceBlock, 1.0f);                           // weight
    appendPod(sequenceBlock, static_cast<std::int32_t>(-1));  // textKeys
    appendPod(sequenceBlock, static_cast<std::uint32_t>(0));  // cycleType: loop
    appendPod(sequenceBlock, 1.0f);                           // frequency
    appendPod(sequenceBlock, 0.0f);                           // startTime
    appendPod(sequenceBlock, 2.0f);                           // stopTime
    appendPod(sequenceBlock, static_cast<std::int32_t>(-1));  // manager
    appendPod(sequenceBlock, static_cast<std::int32_t>(-1));  // accumRootName

    // NiTransformInterpolator: every static channel unset (-FLT_MAX), data in
    // block 2.
    const float kUnset = -std::numeric_limits<float>::max();
    std::vector<std::uint8_t> interpolatorBlock;
    for (int i = 0; i < 3; ++i) appendPod(interpolatorBlock, kUnset);  // translation
    for (int i = 0; i < 4; ++i) appendPod(interpolatorBlock, kUnset);  // rotation (w,x,y,z)
    appendPod(interpolatorBlock, kUnset);                              // scale
    appendPod(interpolatorBlock, static_cast<std::int32_t>(2));        // data -> block 2

    std::vector<std::uint8_t> dataBlock;
    appendPod(dataBlock, static_cast<std::uint32_t>(2));  // numRotationKeys
    appendPod(dataBlock, static_cast<std::uint32_t>(1));  // LINEAR_KEY
    // NIF stores a quaternion W FIRST.
    appendPod(dataBlock, 0.0f);   // key 0 time
    appendPod(dataBlock, 1.0f);   // w
    appendPod(dataBlock, 0.0f);   // x
    appendPod(dataBlock, 0.0f);   // y
    appendPod(dataBlock, 0.0f);   // z
    appendPod(dataBlock, 2.0f);   // key 1 time
    appendPod(dataBlock, 0.0f);   // w
    appendPod(dataBlock, 1.0f);   // x  (180 degrees about Bethesda X)
    appendPod(dataBlock, 0.0f);
    appendPod(dataBlock, 0.0f);
    appendPod(dataBlock, static_cast<std::uint32_t>(1));  // translation numKeys
    appendPod(dataBlock, static_cast<std::uint32_t>(1));  // LINEAR_KEY
    appendPod(dataBlock, 0.0f);   // time
    appendPod(dataBlock, 1.0f);   // x
    appendPod(dataBlock, 2.0f);   // y
    appendPod(dataBlock, 3.0f);   // z
    appendPod(dataBlock, static_cast<std::uint32_t>(0));  // scale numKeys

    std::vector<std::uint8_t> fileBytes;
    const std::string headerLine = "Gamebryo File Format, Version 20.2.0.7";
    fileBytes.insert(fileBytes.end(), headerLine.begin(), headerLine.end());
    fileBytes.push_back('\n');
    appendPod(fileBytes, static_cast<std::uint32_t>(0x14020007u));
    appendPod(fileBytes, static_cast<std::uint8_t>(1));
    appendPod(fileBytes, static_cast<std::uint32_t>(11));
    appendPod(fileBytes, static_cast<std::uint32_t>(3));   // numBlocks
    appendPod(fileBytes, static_cast<std::uint32_t>(34));  // userVersion2
    appendSizedString8(fileBytes, "");
    appendSizedString8(fileBytes, "");
    appendSizedString8(fileBytes, "");
    appendPod(fileBytes, static_cast<std::uint16_t>(3));   // numBlockTypes
    appendSizedString32(fileBytes, "NiControllerSequence");
    appendSizedString32(fileBytes, "NiTransformInterpolator");
    appendSizedString32(fileBytes, "NiTransformData");
    appendPod(fileBytes, static_cast<std::uint16_t>(0));
    appendPod(fileBytes, static_cast<std::uint16_t>(1));
    appendPod(fileBytes, static_cast<std::uint16_t>(2));
    appendPod(fileBytes, static_cast<std::uint32_t>(sequenceBlock.size()));
    appendPod(fileBytes, static_cast<std::uint32_t>(interpolatorBlock.size()));
    appendPod(fileBytes, static_cast<std::uint32_t>(dataBlock.size()));
    appendPod(fileBytes, static_cast<std::uint32_t>(3));   // numStrings
    appendPod(fileBytes, static_cast<std::uint32_t>(24));  // maxStringLength
    appendSizedString32(fileBytes, "Bip01 Test");
    appendSizedString32(fileBytes, "NiTransformController");
    appendSizedString32(fileBytes, "TestClip");
    appendPod(fileBytes, static_cast<std::uint32_t>(0));   // numGroups
    fileBytes.insert(fileBytes.end(), sequenceBlock.begin(), sequenceBlock.end());
    fileBytes.insert(fileBytes.end(), interpolatorBlock.begin(), interpolatorBlock.end());
    fileBytes.insert(fileBytes.end(), dataBlock.begin(), dataBlock.end());

    KfAnimation animation;
    std::string error;
    expectTrue(parseKfAnimation(fileBytes, animation, error),
               ("synthetic .kf parses: " + error).c_str());
    std::vector<KfAnimation> embeddedAnimations;
    std::string embeddedError;
    expectTrue(parseNifEmbeddedAnimations(fileBytes, embeddedAnimations, embeddedError),
               ("embedded NIF sequence scan parses: " + embeddedError).c_str());
    expectTrue(embeddedAnimations.size() == 1u &&
                   embeddedAnimations.front().name == "TestClip",
               "embedded sequence scan returns every controller sequence by name");
    expectTrue(animation.name == "TestClip", "clip name comes from the header string table");
    expectTrue(animation.loops(), "cycleType 0 is a looping clip");
    expectNear(animation.duration(), 2.0f, 1e-5f, "duration is stopTime - startTime");
    expectTrue(animation.tracks.size() == 1u, "one controlled block yields one track");
    if (animation.tracks.size() != 1u) {
        return;
    }
    const KfBoneTrack& track = animation.tracks.front();
    // The stride assertion: the node name resolves only if priority was read as
    // ONE byte and the four string indices after it landed on their real offsets.
    expectTrue(track.nodeName == "Bip01 Test",
               "ControlledBlock node name resolves (29-byte stride, unaligned priority)");
    expectTrue(track.rotationKeys.size() == 2u, "both rotation keys read");
    expectTrue(track.translationKeys.size() == 1u, "the translation KeyGroup read");
    if (track.translationKeys.size() == 1u) {
        // Still Bethesda space at this layer, by design.
        expectNear(track.translationKeys[0].value.x, 1.0f, 1e-5f, "raw key x");
        expectNear(track.translationKeys[0].value.y, 2.0f, 1e-5f, "raw key y");
        expectNear(track.translationKeys[0].value.z, 3.0f, 1e-5f, "raw key z");
    }
    if (track.rotationKeys.size() == 2u) {
        // W-first in the file, (x,y,z,w) in odai::math.
        expectNear(track.rotationKeys[0].value.w, 1.0f, 1e-5f, "quaternion W is read first");
        expectNear(track.rotationKeys[1].value.x, 1.0f, 1e-5f, "quaternion X follows W");
    }

    // And the conversion into engine space, against a skeleton carrying that
    // bone: (x, y, z) -> (x, z, -y), the same mapping buildFalloutSkeleton
    // applies to the bind pose.
    NifSkeleton nifSkeleton;
    NifSkeletonBone bone;
    bone.name = "Bip01 Test";
    bone.parentIndex = -1;
    nifSkeleton.bones.push_back(bone);
    odai::anim::Skeleton skeleton;
    expectTrue(buildFalloutSkeleton(nifSkeleton, skeleton), "one-bone skeleton builds");

    odai::anim::AnimationClip clip;
    FalloutAnimationStats stats;
    expectTrue(buildFalloutAnimationClip(animation, skeleton, clip, stats),
               "clip binds to the skeleton");
    expectTrue(stats.boundTracks == 1u, "the track resolves to bone 0 by name");
    expectTrue(clip.tracks.size() == 1u && clip.tracks[0].boneIndex == 0,
               "track carries the resolved bone index");
    if (!clip.tracks.empty() && clip.tracks[0].translationKeys.size() == 1u) {
        const odai::math::Vector3 converted = clip.tracks[0].translationKeys[0].value;
        expectNear(converted.x, 1.0f, 1e-5f, "engine-space key x is Bethesda x");
        expectNear(converted.y, 3.0f, 1e-5f, "engine-space key y is Bethesda z");
        expectNear(converted.z, -2.0f, 1e-5f, "engine-space key z is negated Bethesda y");
    }

    // A stride error does not fail quietly: claiming more controlled blocks
    // than the block can hold is rejected rather than read past the end.
    {
        std::vector<std::uint8_t> corrupted = fileBytes;
        KfAnimation ignored;
        std::string corruptError;
        const std::size_t countOffset = fileBytes.size() - sequenceBlock.size() -
                                        interpolatorBlock.size() - dataBlock.size() + 4u;
        const auto absurdCount = static_cast<std::uint32_t>(10000);
        std::memcpy(corrupted.data() + countOffset, &absurdCount, sizeof(absurdCount));
        expectTrue(!parseKfAnimation(corrupted, ignored, corruptError),
                   "an impossible controlled-block count is rejected, not read past the end");
    }
}

// The B-spline decoder, on a curve whose answer is known in closed form.
//
// FOUR control points at degree 3 is exactly one span, and a clamped knot
// vector makes that span a Bezier -- so the curve must pass THROUGH the first
// and last control point and nowhere near the middle two. That pins both
// halves of the decode at once: the /32767 dequantization (wrong scale moves
// the endpoints) and the clamped knot convention (an unclamped spline starts a
// sixth of the way in and never reaches either end).
//
// Worth testing rather than eyeballing because the failure is quiet: a bone
// whose curve decodes wrong is still a bone with keys, and the sampler poses it
// without complaint.
void testKfBSplineDecoding() {
    using namespace odai::importer::bethesda;

    constexpr float kMultiplier = 100.0f;

    std::vector<std::uint8_t> sequenceBlock;
    appendPod(sequenceBlock, static_cast<std::int32_t>(2));   // name -> "BSplineClip"
    appendPod(sequenceBlock, static_cast<std::uint32_t>(1));  // numControlledBlocks
    appendPod(sequenceBlock, static_cast<std::uint32_t>(0));  // arrayGrowBy
    appendPod(sequenceBlock, static_cast<std::int32_t>(1));   // interpolator -> block 1
    appendPod(sequenceBlock, static_cast<std::int32_t>(-1));  // controller
    appendPod(sequenceBlock, static_cast<std::uint8_t>(20));  // priority
    appendPod(sequenceBlock, static_cast<std::int32_t>(0));   // nodeName -> "Bip01 Test"
    appendPod(sequenceBlock, static_cast<std::int32_t>(-1));  // propertyType
    appendPod(sequenceBlock, static_cast<std::int32_t>(1));   // controllerType
    appendPod(sequenceBlock, static_cast<std::int32_t>(-1));  // controllerID
    appendPod(sequenceBlock, static_cast<std::int32_t>(-1));  // interpolatorID
    appendPod(sequenceBlock, 1.0f);                           // weight
    appendPod(sequenceBlock, static_cast<std::int32_t>(-1));  // textKeys
    appendPod(sequenceBlock, static_cast<std::uint32_t>(0));  // cycleType: loop
    appendPod(sequenceBlock, 1.0f);                           // frequency
    appendPod(sequenceBlock, 0.0f);                           // startTime
    appendPod(sequenceBlock, 2.0f);                           // stopTime
    appendPod(sequenceBlock, static_cast<std::int32_t>(-1));  // manager
    appendPod(sequenceBlock, static_cast<std::int32_t>(-1));  // accumRootName

    constexpr float kUnset = -std::numeric_limits<float>::max();
    std::vector<std::uint8_t> interpolatorBlock;
    appendPod(interpolatorBlock, 0.0f);                          // startTime
    appendPod(interpolatorBlock, 2.0f);                          // stopTime
    appendPod(interpolatorBlock, static_cast<std::int32_t>(2));  // splineData -> block 2
    appendPod(interpolatorBlock, static_cast<std::int32_t>(3));  // basisData -> block 3
    appendPod(interpolatorBlock, kUnset);                        // static translation x/y/z
    appendPod(interpolatorBlock, kUnset);
    appendPod(interpolatorBlock, kUnset);
    appendPod(interpolatorBlock, 1.0f);                          // static rotation w
    appendPod(interpolatorBlock, 0.0f);                          // x
    appendPod(interpolatorBlock, 0.0f);                          // y
    appendPod(interpolatorBlock, 0.0f);                          // z
    appendPod(interpolatorBlock, kUnset);                        // static scale
    appendPod(interpolatorBlock, static_cast<std::uint32_t>(0));           // translationOffset
    appendPod(interpolatorBlock, static_cast<std::uint32_t>(0xffffffffu)); // rotationOffset: none
    appendPod(interpolatorBlock, static_cast<std::uint32_t>(0xffffffffu)); // scaleOffset: none
    appendPod(interpolatorBlock, 0.0f);          // translationBias
    appendPod(interpolatorBlock, kMultiplier);   // translationMultiplier
    appendPod(interpolatorBlock, 0.0f);          // rotationBias
    appendPod(interpolatorBlock, 1.0f);          // rotationMultiplier
    appendPod(interpolatorBlock, 0.0f);          // scaleBias
    appendPod(interpolatorBlock, 1.0f);          // scaleMultiplier

    // Four control points, three components each, quantized: the curve runs
    // from (0,0,0) to (0,100,0) and bulges toward (100,0,0) in between.
    const std::array<std::array<std::int16_t, 3>, 4> controlPoints{{
        {{0, 0, 0}},
        {{32767, 0, 0}},
        {{32767, 0, 0}},
        {{0, 32767, 0}},
    }};
    std::vector<std::uint8_t> splineDataBlock;
    appendPod(splineDataBlock, static_cast<std::uint32_t>(0));  // numFloatControlPoints
    appendPod(splineDataBlock, static_cast<std::uint32_t>(controlPoints.size() * 3u));
    for (const auto& point : controlPoints) {
        for (const std::int16_t component : point) {
            appendPod(splineDataBlock, component);
        }
    }

    std::vector<std::uint8_t> basisDataBlock;
    appendPod(basisDataBlock, static_cast<std::uint32_t>(controlPoints.size()));

    std::vector<std::uint8_t> fileBytes;
    const std::string headerLine = "Gamebryo File Format, Version 20.2.0.7";
    fileBytes.insert(fileBytes.end(), headerLine.begin(), headerLine.end());
    fileBytes.push_back('\n');
    appendPod(fileBytes, static_cast<std::uint32_t>(0x14020007u));
    appendPod(fileBytes, static_cast<std::uint8_t>(1));
    appendPod(fileBytes, static_cast<std::uint32_t>(11));
    appendPod(fileBytes, static_cast<std::uint32_t>(4));   // numBlocks
    appendPod(fileBytes, static_cast<std::uint32_t>(34));  // userVersion2
    appendSizedString8(fileBytes, "");
    appendSizedString8(fileBytes, "");
    appendSizedString8(fileBytes, "");
    appendPod(fileBytes, static_cast<std::uint16_t>(4));   // numBlockTypes
    appendSizedString32(fileBytes, "NiControllerSequence");
    appendSizedString32(fileBytes, "NiBSplineCompTransformInterpolator");
    appendSizedString32(fileBytes, "NiBSplineData");
    appendSizedString32(fileBytes, "NiBSplineBasisData");
    appendPod(fileBytes, static_cast<std::uint16_t>(0));
    appendPod(fileBytes, static_cast<std::uint16_t>(1));
    appendPod(fileBytes, static_cast<std::uint16_t>(2));
    appendPod(fileBytes, static_cast<std::uint16_t>(3));
    appendPod(fileBytes, static_cast<std::uint32_t>(sequenceBlock.size()));
    appendPod(fileBytes, static_cast<std::uint32_t>(interpolatorBlock.size()));
    appendPod(fileBytes, static_cast<std::uint32_t>(splineDataBlock.size()));
    appendPod(fileBytes, static_cast<std::uint32_t>(basisDataBlock.size()));
    appendPod(fileBytes, static_cast<std::uint32_t>(3));   // numStrings
    appendPod(fileBytes, static_cast<std::uint32_t>(24));  // maxStringLength
    appendSizedString32(fileBytes, "Bip01 Test");
    appendSizedString32(fileBytes, "NiTransformController");
    appendSizedString32(fileBytes, "BSplineClip");
    appendPod(fileBytes, static_cast<std::uint32_t>(0));   // numGroups
    fileBytes.insert(fileBytes.end(), sequenceBlock.begin(), sequenceBlock.end());
    fileBytes.insert(fileBytes.end(), interpolatorBlock.begin(), interpolatorBlock.end());
    fileBytes.insert(fileBytes.end(), splineDataBlock.begin(), splineDataBlock.end());
    fileBytes.insert(fileBytes.end(), basisDataBlock.begin(), basisDataBlock.end());

    KfAnimation animation;
    std::string error;
    expectTrue(
        parseKfAnimation(fileBytes, animation, error),
        ("synthetic B-spline .kf parses: " + error).c_str());
    expectTrue(
        animation.stats.bSplineInterpolators == 1u,
        "the B-spline interpolator is decoded rather than counted as unsupported");
    expectTrue(
        animation.stats.unsupportedInterpolators == 0u,
        "nothing is left undecoded");
    expectTrue(animation.tracks.size() == 1u, "the B-spline block yields one track");
    if (animation.tracks.size() != 1u) {
        return;
    }
    const KfBoneTrack& track = animation.tracks.front();
    expectTrue(track.nodeName == "Bip01 Test", "the B-spline track binds to its node");
    // One span, two samples per span, plus the closing sample.
    expectTrue(track.translationKeys.size() == 3u, "the curve is sampled across its one span");
    if (track.translationKeys.size() != 3u) {
        return;
    }
    const KfVector3Key& first = track.translationKeys.front();
    const KfVector3Key& last = track.translationKeys.back();
    expectNear(first.time, 0.0f, 1e-5f, "sampling starts at the interpolator's start time");
    expectNear(last.time, 2.0f, 1e-3f, "sampling ends at the interpolator's stop time");
    expectNear(first.value.x, 0.0f, 0.05f, "the curve starts at the first control point (x)");
    expectNear(first.value.y, 0.0f, 0.05f, "the curve starts at the first control point (y)");
    expectNear(last.value.x, 0.0f, 0.2f, "the curve ends at the last control point (x)");
    expectNear(
        last.value.y, kMultiplier, 0.2f,
        "the curve ends at the last control point, dequantized by multiplier/32767");
    // The middle sample must be pulled toward the interior control points and
    // must not simply be the midpoint of the endpoints -- that is what an
    // unweighted or linear fallback would produce.
    expectTrue(
        track.translationKeys[1].value.x > 25.0f,
        "the interior sample is pulled toward the interior control points");
    // A channel with no curve falls back to the interpolator's static value.
    expectTrue(
        track.rotationKeys.size() == 1u,
        "an absent rotation channel falls back to the static rotation");
    expectTrue(track.scaleKeys.empty(), "an unset static scale contributes no key");
}


// A template actor's skeleton is NOT on the record that names it.
//
// An actor that borrows its model stores "marker_creature.nif" as its own MODL
// -- a real, parseable NIF carrying none of the bones a body is weighted to.
// Using it therefore does not FAIL, it binds a character whose every bone is
// unresolved. Measured on Fallout 3, where a levelled raider reported 71
// unresolved bones and stood in bind pose.
//
// And the hop is nested: TPLT lands on a levelled list whose entries are
// routinely MORE LISTS (Fallout 3's EncRaiderMelee is one), so following a
// single level finds no actor and quietly hands back the marker.
void testTemplateSkeletonThroughNestedLeveledLists() {
    namespace fs = std::filesystem;
    using namespace odai::importer::bethesda;

    constexpr std::uint32_t kRaceFormId = 0x00000100u;
    constexpr std::uint32_t kOuterListFormId = 0x00000200u;
    constexpr std::uint32_t kInnerListFormId = 0x00000201u;
    constexpr std::uint32_t kRealActorFormId = 0x00000300u;
    constexpr std::uint32_t kMarkerActorFormId = 0x00000400u;
    constexpr std::uint32_t kPlacementFormId = 0x00000500u;

    const auto append = [](std::vector<std::uint8_t>& out, const std::vector<std::uint8_t>& sub) {
        out.insert(out.end(), sub.begin(), sub.end());
    };
    const auto u32Payload = [](std::uint32_t value) {
        std::vector<std::uint8_t> out;
        appendPod(out, value);
        return out;
    };
    const auto acbs = [](std::uint16_t templateFlags, bool female) {
        std::vector<std::uint8_t> out(24u, 0u);
        const std::uint32_t flags = female ? 1u : 0u;
        std::memcpy(out.data(), &flags, sizeof(flags));
        std::memcpy(out.data() + 22, &templateFlags, sizeof(templateFlags));
        return out;
    };
    const auto lvlo = [](std::uint32_t formId) {
        std::vector<std::uint8_t> out;
        appendPod(out, static_cast<std::uint16_t>(1));  // level
        appendPod(out, static_cast<std::uint16_t>(0));  // unused
        appendPod(out, formId);
        appendPod(out, static_cast<std::uint32_t>(1));  // count
        return out;
    };

    // A race with a HEAD but NO body model, so there is nothing for the
    // skeleton to stand beside and the template chain is what has to supply it.
    // That is the fallback path; the primary rule (skeleton beside the race's
    // body parts) is covered by testActorRaceAndWardrobeAssembly.
    std::vector<std::uint8_t> raceSubrecords;
    append(raceSubrecords, buildSubrecord("EDID", stringPayload("TestRace")));
    append(raceSubrecords, buildSubrecord("NAM0", {}));
    append(raceSubrecords, buildSubrecord("MNAM", {}));
    append(raceSubrecords, buildSubrecord("INDX", u32Payload(0)));
    append(raceSubrecords, buildSubrecord("MODL", stringPayload("heads\\male.nif")));

    // The real actor at the bottom of the chain, with the true skeleton.
    std::vector<std::uint8_t> realActor;
    append(realActor, buildSubrecord("EDID", stringPayload("RealRaider")));
    append(realActor, buildSubrecord("MODL", stringPayload("skeletons\\human.nif")));
    append(realActor, buildSubrecord("ACBS", acbs(0u, false)));
    append(realActor, buildSubrecord("RNAM", u32Payload(kRaceFormId)));

    // The placed actor: a marker model, and a template it borrows the model,
    // traits and inventory from.
    // Written as the MEASURED bits, not as the constants under test. Building
    // the fixture from the constants would make it and the reader agree by
    // construction, so a wrong bit would pass -- and these were read off real
    // records (Fallout 3's LvlRaiderMelee carries 0x1df).
    constexpr std::uint16_t kMeasuredUseTraits = 0x0001u;
    constexpr std::uint16_t kMeasuredUseModelAnimation = 0x0040u;
    constexpr std::uint16_t kMeasuredUseInventory = 0x0100u;
    expectTrue(kActorTemplateUseTraits == kMeasuredUseTraits, "Use Traits is ACBS bit 0x0001");
    expectTrue(
        kActorTemplateUseModelAnimation == kMeasuredUseModelAnimation,
        "Use Model/Animation is ACBS bit 0x0040");
    expectTrue(
        kActorTemplateUseInventory == kMeasuredUseInventory, "Use Inventory is ACBS bit 0x0100");
    constexpr std::uint16_t kBorrowsModelTraitsAndInventory =
        kMeasuredUseTraits | kMeasuredUseModelAnimation | kMeasuredUseInventory;
    std::vector<std::uint8_t> markerActor;
    append(markerActor, buildSubrecord("EDID", stringPayload("LvlRaider")));
    append(markerActor, buildSubrecord("MODL", stringPayload("marker_creature.nif")));
    append(markerActor, buildSubrecord("ACBS", acbs(kBorrowsModelTraitsAndInventory, false)));
    append(markerActor, buildSubrecord("TPLT", u32Payload(kOuterListFormId)));
    append(markerActor, buildSubrecord("RNAM", u32Payload(kRaceFormId)));

    // Outer list -> inner list -> the real actor. Two levels, deliberately.
    std::vector<std::uint8_t> outerList;
    append(outerList, buildSubrecord("EDID", stringPayload("EncRaiderOuter")));
    append(outerList, buildSubrecord("LVLO", lvlo(kInnerListFormId)));
    std::vector<std::uint8_t> innerList;
    append(innerList, buildSubrecord("EDID", stringPayload("EncRaiderInner")));
    append(innerList, buildSubrecord("LVLO", lvlo(kRealActorFormId)));

    std::vector<std::uint8_t> placementSubrecords;
    append(placementSubrecords, buildSubrecord("NAME", u32Payload(kMarkerActorFormId)));
    {
        std::vector<std::uint8_t> data;
        for (int i = 0; i < 6; ++i) { appendPod(data, 0.0f); }
        append(placementSubrecords, buildSubrecord("DATA", data));
    }

    std::vector<std::uint8_t> content;
    const auto appendGroup = [&](const char* type, const std::vector<std::uint8_t>& record) {
        const auto group = buildGroup(type, 0, record);
        content.insert(content.end(), group.begin(), group.end());
    };
    appendGroup("RACE", buildRecord("RACE", kRaceFormId, 0u, raceSubrecords));
    appendGroup("NPC_", buildRecord("NPC_", kRealActorFormId, 0u, realActor));
    appendGroup("NPC_", buildRecord("NPC_", kMarkerActorFormId, 0u, markerActor));
    // LVLN, not LVLC: the NPC flavour of a levelled actor list, which is what
    // an NPC_'s template lands on.
    appendGroup("LVLN", buildRecord("LVLN", kOuterListFormId, 0u, outerList));
    appendGroup("LVLN", buildRecord("LVLN", kInnerListFormId, 0u, innerList));
    appendGroup("ACHR", buildRecord("ACHR", kPlacementFormId, 0u, placementSubrecords));

    const fs::path esmPath = fs::temp_directory_path() / "odai_fnv_template_test.esm";
    {
        std::ofstream out(esmPath, std::ios::binary | std::ios::trunc);
        out.write(
            reinterpret_cast<const char*>(content.data()),
            static_cast<std::streamsize>(content.size()));
    }

    FalloutActorScan scan;
    std::string error;
    expectTrue(
        findActorsNear(esmPath, 0.0f, 0.0f, 100.0f, scan, error),
        ("template actor scan succeeds: " + error).c_str());
    expectTrue(
        scan.leveledLists.size() == 2u, "both LVLN levels are collected as levelled actor lists");

    FalloutActorScan distantScan;
    expectTrue(
        findActorsNear(esmPath, 10000.0f, 10000.0f, 10.0f, distantScan, error) &&
            distantScan.placements.empty(),
        "the legacy proximity query excludes an authored placement outside its radius");
    FalloutActorScan catalog;
    expectTrue(
        findAllActors(esmPath, catalog, error) &&
            catalog.placements.size() == 1u &&
            catalog.placements.front().refFormId == kPlacementFormId,
        "the runtime actor catalog retains a placement regardless of authored distance");

    const ResolvedActorBase resolved = scan.resolve(kMarkerActorFormId);
    expectTrue(
        resolved.geometrySource == ActorGeometrySource::Race,
        "a marker-model NPC_ still resolves through its race");
    // The whole point: NOT marker_creature.nif.
    expectTrue(
        resolved.skeletonPath == "skeletons\\human.nif",
        "with no race body to stand beside, the skeleton comes from the template "
        "two levels of levelled list down");

    // An actor that OWNS its model must keep it, template or not.
    const ResolvedActorBase ownModel = scan.resolve(kRealActorFormId);
    expectTrue(
        ownModel.skeletonPath == "skeletons\\human.nif",
        "an actor owning its model is unaffected by the template walk");

    fs::remove(esmPath);
}

void testDeterministicActorInventoryExpansion() {
    using namespace odai::importer::bethesda;
    FalloutActorScan scan;
    FalloutActorBase actor;
    actor.formId = 0x10u;
    actor.inventoryFormIds = {0x100u, 0x200u};
    scan.bases.emplace(actor.formId, actor);
    scan.leveledItems[0x100u] = {0x101u, 0x200u};
    scan.leveledItemUseAll[0x100u] = true;
    scan.leveledItems[0x101u] = {0x201u, 0x202u};
    scan.leveledItemUseAll[0x101u] = false;

    const std::vector<std::uint32_t> first =
        scan.materializeInventory(actor.formId, 0x13482u);
    const std::vector<std::uint32_t> replay =
        scan.materializeInventory(actor.formId, 0x13482u);
    expectTrue(first == replay,
        "actor LVLI materialization is deterministic for a persistent reference");
    expectTrue(std::count(first.begin(), first.end(), 0x200u) == 2 &&
            std::count_if(first.begin(), first.end(), [](std::uint32_t value) {
                return value == 0x201u || value == 0x202u;
            }) == 1,
        "use-all and choose-one LVLI semantics materialize leaves without list tokens");
    expectTrue(std::find(first.begin(), first.end(), 0x100u) == first.end() &&
            std::find(first.begin(), first.end(), 0x101u) == first.end(),
        "materialized inventory never exposes an LVLI record as an item");

    FalloutActorBase cyclic;
    cyclic.formId = 0x20u;
    cyclic.inventoryFormIds = {0x300u};
    scan.bases.emplace(cyclic.formId, cyclic);
    scan.leveledItems[0x300u] = {0x300u};
    expectTrue(scan.materializeInventory(cyclic.formId, 1u).empty(),
        "cyclic LVLI data terminates and contributes no raw list item");
}

// An INFO names who says it in one of TWO ways, and a reader that knows only
// the first renders a town where nobody generic can be spoken to.
//
// GetIsID (72) binds a line to one actor; GetIsVoiceType (427) binds it to a
// voice type, and so to everyone sharing it. Measured on the retail plugin:
// named characters get the first (Victor 133 topics, Easy Pete 108) while
// GSSettlerAM is named by ZERO INFO records and has only the second.
//
// Also pins the negative form, which is the trap: Fallout writes "everyone
// EXCEPT this actor" as the SAME function with the SAME parameter and only the
// comparison differing, so an attribution that reads function and parameter
// alone hands a character every other character's exclusions.
void testDialogueAttributionByActorAndVoiceType() {
    namespace fs = std::filesystem;
    using namespace odai::importer::bethesda;

    constexpr std::uint32_t kNamedActorFormId = 0x00000010u;
    constexpr std::uint32_t kGenericOneFormId = 0x00000011u;
    constexpr std::uint32_t kGenericTwoFormId = 0x00000012u;
    constexpr std::uint32_t kVoiceTypeFormId = 0x00000020u;
    constexpr std::uint32_t kTopicFormId = 0x00000030u;

    const auto append = [](std::vector<std::uint8_t>& out, const std::vector<std::uint8_t>& sub) {
        out.insert(out.end(), sub.begin(), sub.end());
    };
    // CTDA (FO3/FNV, 28 bytes): type u8 @0 with the operator in its top 3 bits,
    // 3 unused, comparison f32 @4, function u32 @8, param1 u32 @12, then
    // param2, runOn and reference.
    const auto buildCtda = [](std::uint32_t function, std::uint32_t param1, bool positive) {
        std::vector<std::uint8_t> out;
        out.push_back(0u);  // operator EQUAL in the top bits
        out.push_back(0u);
        out.push_back(0u);
        out.push_back(0u);
        appendPod(out, positive ? 1.0f : 0.0f);  // ... == 1 is "is", == 0 is "is not"
        appendPod(out, function);
        appendPod(out, param1);
        appendPod(out, static_cast<std::uint32_t>(0));
        appendPod(out, static_cast<std::uint32_t>(0));
        appendPod(out, static_cast<std::uint32_t>(0));
        return out;
    };

    std::vector<std::uint8_t> topicSubrecords;
    append(topicSubrecords, buildSubrecord("EDID", stringPayload("GREETING")));
    append(topicSubrecords, buildSubrecord("FULL", stringPayload("GREETING")));

    // One line for the named actor alone.
    // The function indices are written as the MEASURED literals, not as the
    // constants under test. Using the constants would make the fixture and the
    // reader agree by construction, so a wrong value would pass -- and these
    // were derived by histogramming the retail plugin, which is exactly the
    // kind of fact that needs pinning.
    constexpr std::uint32_t kMeasuredGetIsId = 72u;
    constexpr std::uint32_t kMeasuredGetIsVoiceType = 427u;
    expectTrue(kCtdaFunctionGetIsId == kMeasuredGetIsId, "GetIsID is function 72");
    expectTrue(
        kCtdaFunctionGetIsVoiceType == kMeasuredGetIsVoiceType, "GetIsVoiceType is function 427");

    std::vector<std::uint8_t> namedInfo;
    append(namedInfo, buildSubrecord("CTDA", buildCtda(kMeasuredGetIsId, kNamedActorFormId, true)));
    append(namedInfo, buildSubrecord("NAM1", stringPayload("I am the named one.")));

    // One line for the voice type, which both generic actors share.
    std::vector<std::uint8_t> genericInfo;
    append(genericInfo,
           buildSubrecord("CTDA", buildCtda(kMeasuredGetIsVoiceType, kVoiceTypeFormId, true)));
    append(genericInfo, buildSubrecord("NAM1", stringPayload("Nice weather we're having.")));

    // "Everyone EXCEPT the named actor" -- must be attributed to nobody.
    std::vector<std::uint8_t> exclusionInfo;
    append(exclusionInfo,
           buildSubrecord("CTDA", buildCtda(kMeasuredGetIsId, kNamedActorFormId, false)));
    append(exclusionInfo, buildSubrecord("NAM1", stringPayload("SHOULD NOT BE ATTRIBUTED.")));

    std::vector<std::uint8_t> content;
    const auto appendGroup = [&](const char* type, const std::vector<std::uint8_t>& record) {
        const auto group = buildGroup(type, 0, record);
        content.insert(content.end(), group.begin(), group.end());
    };
    // INFOs stream immediately after the DIAL that owns them, which is how the
    // reader knows each response's topic without group bookkeeping.
    std::vector<std::uint8_t> dialGroup;
    const auto dial = buildRecord("DIAL", kTopicFormId, 0u, topicSubrecords);
    dialGroup.insert(dialGroup.end(), dial.begin(), dial.end());
    for (const auto* info : {&namedInfo, &genericInfo, &exclusionInfo}) {
        static std::uint32_t nextInfoFormId = 0x00000100u;
        const auto record = buildRecord("INFO", nextInfoFormId++, 0u, *info);
        dialGroup.insert(dialGroup.end(), record.begin(), record.end());
    }
    appendGroup("DIAL", dialGroup);

    const fs::path esmPath = fs::temp_directory_path() / "odai_fnv_dialogue_test.esm";
    {
        std::ofstream out(esmPath, std::ios::binary | std::ios::trunc);
        out.write(
            reinterpret_cast<const char*>(content.data()),
            static_cast<std::streamsize>(content.size()));
    }

    const std::vector<SpeakerDialogueRequest> speakers{
        SpeakerDialogueRequest{kNamedActorFormId, kVoiceTypeFormId, "Named"},
        SpeakerDialogueRequest{kGenericOneFormId, kVoiceTypeFormId, "Generic One"},
        SpeakerDialogueRequest{kGenericTwoFormId, 0u, "Generic Two"},
    };
    std::unordered_map<std::uint32_t, odai::dialogue::DialogueTree> trees;
    std::unordered_map<std::uint32_t, DialogueImportStats> stats;
    std::string error;
    expectTrue(
        buildSpeakerDialogueTrees(esmPath, speakers, trees, stats, error),
        ("batch dialogue scan succeeds: " + error).c_str());

    // The named actor gets his own line AND the voice-type line he qualifies
    // for -- the two attributions add up rather than one replacing the other.
    const auto named = trees.find(kNamedActorFormId);
    expectTrue(named != trees.end(), "the named actor gets a tree");
    if (named != trees.end()) {
        expectTrue(
            named->second.nodes.size() == 2u,
            "the named actor gets both his own line and his voice type's");
    }

    // A generic actor gets the voice-type line and nothing else.
    const auto genericOne = trees.find(kGenericOneFormId);
    expectTrue(genericOne != trees.end(), "an actor with only a voice type still gets a tree");
    if (genericOne != trees.end()) {
        expectTrue(
            genericOne->second.nodes.size() == 1u,
            "the voice-type line is shared with everyone using that voice");
    }

    // No actor formID of its own and no voice type: nothing to attribute.
    expectTrue(
        trees.find(kGenericTwoFormId) == trees.end(),
        "an actor named by nothing gets no tree at all");

    // The exclusion line must not have reached anybody.
    for (const auto& [speakerFormId, tree] : trees) {
        (void)speakerFormId;
        for (const auto& [nodeId, node] : tree.nodes) {
            (void)nodeId;
            expectTrue(
                node.text.find("SHOULD NOT") == std::string::npos,
                "a negative GetIsID condition attributes the line to nobody");
        }
    }

    fs::remove(esmPath);
}

// An NPC_ has no geometry of its own: its body is its RACE's part models with
// whatever it is wearing swapped in over them. This builds the smallest plugin
// that exercises the whole chain -- RACE part slots, an ARMO reached through a
// levelled item list, and the biped flags that decide which slot it claims --
// because every step of it is silent when wrong. A missed LVLI or a misread
// INDX does not fail, it just puts the town in its underwear.
void testActorRaceAndWardrobeAssembly() {
    namespace fs = std::filesystem;
    using namespace odai::importer::bethesda;

    constexpr std::uint32_t kRaceFormId = 0x00000100u;
    constexpr std::uint32_t kOutfitFormId = 0x00000200u;
    constexpr std::uint32_t kOutfitListFormId = 0x00000300u;
    constexpr std::uint32_t kNpcFormId = 0x00000400u;
    constexpr std::uint32_t kPlacementFormId = 0x00000500u;

    // RACE. The section markers and the per-slot INDX are the whole point: the
    // female models are deliberately different strings, and the head section
    // deliberately comes first, so reading MODL without tracking state picks up
    // the wrong one.
    std::vector<std::uint8_t> raceSubrecords;
    const auto append = [](std::vector<std::uint8_t>& out, const std::vector<std::uint8_t>& sub) {
        out.insert(out.end(), sub.begin(), sub.end());
    };
    const auto indexPayload = [](std::uint32_t value) {
        std::vector<std::uint8_t> out;
        appendPod(out, value);
        return out;
    };
    append(raceSubrecords, buildSubrecord("EDID", stringPayload("TestRace")));
    append(raceSubrecords, buildSubrecord("NAM0", {}));           // head section
    append(raceSubrecords, buildSubrecord("MNAM", {}));           // male
    append(raceSubrecords, buildSubrecord("INDX", indexPayload(0)));
    append(raceSubrecords, buildSubrecord("MODL", stringPayload("heads\\male.nif")));
    append(raceSubrecords, buildSubrecord("FNAM", {}));           // female
    append(raceSubrecords, buildSubrecord("INDX", indexPayload(0)));
    append(raceSubrecords, buildSubrecord("MODL", stringPayload("heads\\female.nif")));
    append(raceSubrecords, buildSubrecord("NAM1", {}));           // body section
    append(raceSubrecords, buildSubrecord("MNAM", {}));
    append(raceSubrecords, buildSubrecord("INDX", indexPayload(0)));
    append(raceSubrecords, buildSubrecord("MODL", stringPayload("body\\upper.nif")));
    append(raceSubrecords, buildSubrecord("INDX", indexPayload(1)));
    append(raceSubrecords, buildSubrecord("MODL", stringPayload("body\\lefthand.nif")));
    append(raceSubrecords, buildSubrecord("INDX", indexPayload(2)));
    append(raceSubrecords, buildSubrecord("MODL", stringPayload("body\\righthand.nif")));
    // Slot 3 is a FaceGen texture, not a mesh, and must not become a body part.
    append(raceSubrecords, buildSubrecord("INDX", indexPayload(3)));
    append(raceSubrecords, buildSubrecord("MODL", stringPayload("body\\upper.egt")));
    append(raceSubrecords, buildSubrecord("FNAM", {}));
    append(raceSubrecords, buildSubrecord("INDX", indexPayload(0)));
    append(raceSubrecords, buildSubrecord("MODL", stringPayload("body\\upper_f.nif")));
    append(raceSubrecords, buildSubrecord("INDX", indexPayload(1)));
    append(raceSubrecords, buildSubrecord("MODL", stringPayload("body\\lefthand_f.nif")));
    append(raceSubrecords, buildSubrecord("INDX", indexPayload(2)));
    append(raceSubrecords, buildSubrecord("MODL", stringPayload("body\\righthand_f.nif")));
    // Past the parts: HNAM ends the section list, and the MNAM/FNAM/INDX after
    // it introduce FaceGen data where those types mean something else.
    append(raceSubrecords, buildSubrecord("HNAM", {}));
    append(raceSubrecords, buildSubrecord("MNAM", {}));
    append(raceSubrecords, buildSubrecord("INDX", indexPayload(0)));
    append(raceSubrecords, buildSubrecord("MODL", stringPayload("NOT_A_BODY_PART.nif")));

    // ARMO covering the upper body only, so the race's hands survive it.
    std::vector<std::uint8_t> armorSubrecords;
    append(armorSubrecords, buildSubrecord("EDID", stringPayload("TestOutfit")));
    {
        std::vector<std::uint8_t> bmdt;
        appendPod(bmdt, static_cast<std::uint32_t>(0x00000004u));  // upper body
        appendPod(bmdt, static_cast<std::uint32_t>(0));
        append(armorSubrecords, buildSubrecord("BMDT", bmdt));
    }
    append(armorSubrecords, buildSubrecord("MODL", stringPayload("armor\\outfit_m.nif")));
    append(armorSubrecords, buildSubrecord("MOD3", stringPayload("armor\\outfit_f.nif")));

    // The outfit is not carried directly -- it is one entry of a levelled list,
    // which is how Fallout actually dresses a settler.
    std::vector<std::uint8_t> listSubrecords;
    append(listSubrecords, buildSubrecord("EDID", stringPayload("TestOutfitList")));
    {
        std::vector<std::uint8_t> lvlo;
        appendPod(lvlo, static_cast<std::uint16_t>(1));  // level
        appendPod(lvlo, static_cast<std::uint16_t>(0));  // unused
        appendPod(lvlo, kOutfitFormId);
        appendPod(lvlo, static_cast<std::uint32_t>(1));  // count
        append(listSubrecords, buildSubrecord("LVLO", lvlo));
    }

    std::vector<std::uint8_t> npcSubrecords;
    append(npcSubrecords, buildSubrecord("EDID", stringPayload("TestSettler")));
    append(npcSubrecords, buildSubrecord("MODL", stringPayload("skeletons\\human.nif")));
    {
        std::vector<std::uint8_t> acbs(24u, 0u);
        const std::uint32_t flags = 0x00000001u;  // female
        std::memcpy(acbs.data(), &flags, sizeof(flags));
        append(npcSubrecords, buildSubrecord("ACBS", acbs));
    }
    append(npcSubrecords, buildSubrecord("RNAM", indexPayload(kRaceFormId)));
    {
        std::vector<std::uint8_t> cnto;
        appendPod(cnto, kOutfitListFormId);
        appendPod(cnto, static_cast<std::uint32_t>(1));
        append(npcSubrecords, buildSubrecord("CNTO", cnto));
    }

    std::vector<std::uint8_t> placementSubrecords;
    append(placementSubrecords, buildSubrecord("NAME", indexPayload(kNpcFormId)));
    {
        std::vector<std::uint8_t> data;
        appendPod(data, 100.0f);   // x
        appendPod(data, 200.0f);   // y
        appendPod(data, 300.0f);   // z
        appendPod(data, 0.0f);
        appendPod(data, 0.0f);
        appendPod(data, 0.0f);
        append(placementSubrecords, buildSubrecord("DATA", data));
    }

    std::vector<std::uint8_t> content;
    const auto appendGroup = [&](const char* type, const std::vector<std::uint8_t>& record) {
        const auto group = buildGroup(type, 0, record);
        content.insert(content.end(), group.begin(), group.end());
    };
    appendGroup("RACE", buildRecord("RACE", kRaceFormId, 0u, raceSubrecords));
    appendGroup("ARMO", buildRecord("ARMO", kOutfitFormId, 0u, armorSubrecords));
    appendGroup("LVLI", buildRecord("LVLI", kOutfitListFormId, 0u, listSubrecords));
    appendGroup("NPC_", buildRecord("NPC_", kNpcFormId, 0u, npcSubrecords));
    appendGroup("ACHR", buildRecord("ACHR", kPlacementFormId, 0u, placementSubrecords));

    const fs::path esmPath = fs::temp_directory_path() / "odai_fnv_actor_test.esm";
    {
        std::ofstream out(esmPath, std::ios::binary | std::ios::trunc);
        out.write(
            reinterpret_cast<const char*>(content.data()),
            static_cast<std::streamsize>(content.size()));
    }

    FalloutActorScan scan;
    std::string error;
    expectTrue(
        findActorsNear(esmPath, 100.0f, 200.0f, 1000.0f, scan, error),
        ("actor scan succeeds: " + error).c_str());
    expectTrue(scan.placements.size() == 1u, "the placement inside the radius is found");
    expectTrue(scan.races.count(kRaceFormId) == 1u, "the RACE record is collected");
    expectTrue(scan.armors.count(kOutfitFormId) == 1u, "the ARMO record is collected");
    expectTrue(
        scan.leveledItems.count(kOutfitListFormId) == 1u,
        "the LVLI record is collected, so a carried outfit list can be expanded");

    const ResolvedActorBase resolved = scan.resolve(kNpcFormId);
    expectTrue(
        resolved.geometrySource == ActorGeometrySource::Race,
        "an NPC_ with no parts of its own resolves through its race");
    // NOT "skeletons\\human.nif", which is what this NPC_'s own MODL says. A
    // race-assembled actor's skeleton lives beside its race's body parts, and
    // those are in "body\\" -- see the template test below for why MODL is not
    // to be trusted here.
    expectTrue(
        resolved.skeletonPath == "body\\skeleton.nif",
        "the skeleton is looked for beside the race's own body parts");
    expectTrue(
        resolved.wornArmorFormIds.size() == 1u &&
            resolved.wornArmorFormIds[0] == kOutfitFormId,
        "the outfit is reached through the levelled list and worn");

    // Female, so the ARMO's MOD3 and the race's FNAM parts win. Order is the
    // assembly order: body, hands, head.
    const std::vector<std::string> expected{
        "armor\\outfit_f.nif",
        "body\\lefthand_f.nif",
        "body\\righthand_f.nif",
        "heads\\female.nif",
    };
    expectTrue(
        resolved.bodyPartPaths == expected,
        "the assembled body is the female race parts with the outfit over the upper body");

    // A creature's NIFZ names are relative to its skeleton; a race's are not.
    // Both leave resolve() as full paths, which is what the caller loads.
    for (const std::string& part : resolved.bodyPartPaths) {
        expectTrue(
            part.find("skeletons\\") != 0u,
            "race part paths are not prefixed with the skeleton's directory");
    }

    fs::remove(esmPath);
}

void testOblivionActorBodyAndHelmetAssembly() {
    namespace fs = std::filesystem;
    using namespace odai::importer::bethesda;

    constexpr auto kFormat = EsmPluginFormat::kOblivion;
    constexpr std::uint32_t kRace = 0x100u;
    constexpr std::uint32_t kCuirass = 0x200u;
    constexpr std::uint32_t kHelmet = 0x201u;
    constexpr std::uint32_t kClothes = 0x202u;
    constexpr std::uint32_t kNpc = 0x300u;
    constexpr std::uint32_t kPlacement = 0x400u;
    const auto append = [](std::vector<std::uint8_t>& out,
                           const std::vector<std::uint8_t>& bytes) {
        out.insert(out.end(), bytes.begin(), bytes.end());
    };
    const auto u32Payload = [](std::uint32_t value) {
        std::vector<std::uint8_t> out;
        appendPod(out, value);
        return out;
    };
    const auto appendGroup = [&](std::vector<std::uint8_t>& file, const char* type,
                                 std::uint32_t formId,
                                 const std::vector<std::uint8_t>& subrecords) {
        append(file, buildGroup(
            type, 0, buildRecord(type, formId, 0u, subrecords, kFormat), kFormat));
    };

    std::vector<std::uint8_t> file = buildTes4Record({}, kFormat);
    std::vector<std::uint8_t> race;
    append(race, buildSubrecord("EDID", stringPayload("ImperialTest")));
    append(race, buildSubrecord("NAM0", {}));
    append(race, buildSubrecord("MNAM", {}));
    append(race, buildSubrecord("INDX", u32Payload(0u)));
    append(race, buildSubrecord("MODL", stringPayload("heads\\head.nif")));
    append(race, buildSubrecord("INDX", u32Payload(6u)));
    append(race, buildSubrecord("MODL", stringPayload("heads\\eyes.nif")));
    append(race, buildSubrecord("NAM1", {}));
    append(race, buildSubrecord("MNAM", {}));
    for (const auto& [slot, model] : {
             std::pair{0u, "body\\upper.nif"}, std::pair{1u, "body\\lower.nif"},
             std::pair{2u, "body\\hands.nif"}, std::pair{3u, "body\\feet.nif"}}) {
        append(race, buildSubrecord("INDX", u32Payload(slot)));
        append(race, buildSubrecord("MODL", stringPayload(model)));
    }
    append(race, buildSubrecord("HNAM", {}));
    appendGroup(file, "RACE", kRace, race);

    const auto armorRecord = [&](const char* editorId, std::uint32_t slots,
                                 const char* model) {
        std::vector<std::uint8_t> subs;
        append(subs, buildSubrecord("EDID", stringPayload(editorId)));
        append(subs, buildSubrecord("BMDT", u32Payload(slots)));
        append(subs, buildSubrecord("MODL", stringPayload(model)));
        return subs;
    };
    appendGroup(file, "ARMO", kCuirass,
        armorRecord("WatchCuirass", 0x08u | 0x10u | 0x20u,
                    "armor\\watch.nif"));
    appendGroup(file, "ARMO", kHelmet,
        armorRecord("WatchHelmet", 0x01u | 0x02u, "armor\\helmet.nif"));
    appendGroup(file, "CLOT", kClothes,
        armorRecord("GuardShirt", 0x04u, "clothes\\shirt.nif"));

    std::vector<std::uint8_t> npc;
    append(npc, buildSubrecord("EDID", stringPayload("AnvilGuardTest")));
    append(npc, buildSubrecord("RNAM", u32Payload(kRace)));
    for (const std::uint32_t item : {kClothes, kCuirass, kHelmet}) {
        std::vector<std::uint8_t> cnto = u32Payload(item);
        appendPod(cnto, static_cast<std::uint32_t>(1u));
        append(npc, buildSubrecord("CNTO", cnto));
    }
    appendGroup(file, "NPC_", kNpc, npc);

    std::vector<std::uint8_t> placement;
    append(placement, buildSubrecord("NAME", u32Payload(kNpc)));
    std::vector<std::uint8_t> transform;
    for (const float value : {10.0f, 20.0f, 30.0f, 0.0f, 0.0f, 0.0f}) {
        appendPod(transform, value);
    }
    append(placement, buildSubrecord("DATA", transform));
    appendGroup(file, "ACHR", kPlacement, placement);

    const fs::path esmPath = fs::temp_directory_path() / "odai_oblivion_actor_test.esm";
    {
        std::ofstream out(esmPath, std::ios::binary | std::ios::trunc);
        out.write(reinterpret_cast<const char*>(file.data()),
                  static_cast<std::streamsize>(file.size()));
    }
    FalloutActorScan scan;
    std::string error;
    expectTrue(findActorsNear(esmPath, 10.0f, 20.0f, 100.0f, scan, error),
               ("Oblivion actor scan succeeds: " + error).c_str());
    const ResolvedActorBase resolved = scan.resolve(kNpc);
    const std::vector<std::string> expected{
        "clothes\\shirt.nif", "armor\\watch.nif",
        "heads\\head.nif", "heads\\eyes.nif",
        "armor\\helmet.nif"};
    expectTrue(resolved.skeletonPath == "body\\skeleton.nif",
               "Oblivion derives the skeleton beside the race upper body");
    expectTrue(resolved.bodyPartPaths == expected,
               "Oblivion compiles CLOT, treats lower body, hands, and feet as TES4 slots, "
               "and keeps the FaceGen head beneath a helmet");
    fs::remove(esmPath);
}

// Skyrim moved the human skeleton onto RACE and the visible outfit through
// NPC_ DOFT -> OTFT -> LVLI(set) -> ARMO -> ARMA. It also marks the inner set
// "use all" while its outer list chooses one set. This is the complete path a
// Whiterun guard takes before character_builder can skin and animate it.
void testSkyrimActorSkeletonAndOutfitAssembly() {
    namespace fs = std::filesystem;
    using namespace odai::importer::bethesda;

    constexpr std::uint32_t kRace = 0x100u;
    constexpr std::uint32_t kOutfit = 0x200u;
    constexpr std::uint32_t kSkin = 0x201u;
    constexpr std::uint32_t kChoiceList = 0x300u;
    constexpr std::uint32_t kSetList = 0x301u;
    constexpr std::uint32_t kNpc = 0x600u;
    constexpr std::uint32_t kPlacement = 0x700u;
    constexpr std::uint32_t kSkinHandsAddon = 0x510u;
    constexpr std::uint32_t kSkinCoveredTorsoAddon = 0x511u;
    const std::uint32_t armorIds[] = {0x400u, 0x401u, 0x402u, 0x403u};
    const std::uint32_t addonIds[] = {0x500u, 0x501u, 0x502u, 0x503u};
    const char* models[] = {
        "Armor\\Guard\\BootsM_1.nif", "Armor\\Guard\\CuirassM_1.nif",
        "Armor\\Guard\\GlovesM_1.nif", "Armor\\Guard\\HelmM_1.nif"};

    const auto append = [](std::vector<std::uint8_t>& out, const std::vector<std::uint8_t>& sub) {
        out.insert(out.end(), sub.begin(), sub.end());
    };
    const auto u32Payload = [](std::uint32_t value) {
        std::vector<std::uint8_t> out;
        appendPod(out, value);
        return out;
    };
    const auto listEntry = [&](std::uint32_t formId) {
        std::vector<std::uint8_t> out;
        appendPod(out, static_cast<std::uint16_t>(1));
        appendPod(out, static_cast<std::uint16_t>(0));
        appendPod(out, formId);
        appendPod(out, static_cast<std::uint32_t>(1));
        return buildSubrecord("LVLO", out);
    };

    std::vector<std::uint8_t> content = buildRecord("TES4", 0, 0x80, {});
    const auto appendGroup = [&](const char* type, const std::vector<std::uint8_t>& record) {
        const auto group = buildGroup(type, 0, record);
        content.insert(content.end(), group.begin(), group.end());
    };

    std::vector<std::uint8_t> raceSubs;
    append(raceSubs, buildSubrecord("EDID", stringPayload("GuardRace")));
    append(raceSubs, buildSubrecord("WNAM", u32Payload(kSkin)));
    append(raceSubs, buildSubrecord("MNAM", {}));
    append(raceSubs, buildSubrecord(
        "ANAM", stringPayload("Actors\\Character\\Character Assets\\skeleton.nif")));
    append(raceSubs, buildSubrecord("FNAM", {}));
    append(raceSubs, buildSubrecord(
        "ANAM", stringPayload("Actors\\Character\\Character Assets Female\\skeleton_female.nif")));
    appendGroup("RACE", buildRecord("RACE", kRace, 0u, raceSubs));

    std::vector<std::uint8_t> skinSubs;
    append(skinSubs, buildSubrecord("EDID", stringPayload("SkinNakedTest")));
    append(skinSubs, buildSubrecord("MODL", u32Payload(kSkinHandsAddon)));
    append(skinSubs, buildSubrecord("MODL", u32Payload(kSkinCoveredTorsoAddon)));
    appendGroup("ARMO", buildRecord("ARMO", kSkin, 0u, skinSubs));
    for (const auto& [addonId, slot, model] : {
             std::tuple{kSkinHandsAddon, 1u << 5, "Actors\\Character\\MaleHands_1.nif"},
             std::tuple{kSkinCoveredTorsoAddon, (1u << 2) | (1u << 4) | (1u << 5) | (1u << 6) | (1u << 8), "Actors\\Character\\MaleBody_1.nif"}}) {
        std::vector<std::uint8_t> addonSubs;
        append(addonSubs, buildSubrecord("EDID", stringPayload("SkinAddonTest")));
        append(addonSubs, buildSubrecord("BODT", u32Payload(slot)));
        append(addonSubs, buildSubrecord("RNAM", u32Payload(kRace)));
        append(addonSubs, buildSubrecord("MOD2", stringPayload(model)));
        appendGroup("ARMA", buildRecord("ARMA", addonId, 0u, addonSubs));
    }

    for (std::size_t i = 0; i < 4u; ++i) {
        std::vector<std::uint8_t> armorSubs;
        append(armorSubs, buildSubrecord("EDID", stringPayload("GuardArmor")));
        append(armorSubs, buildSubrecord("BOD2", u32Payload(1u << i)));
        append(armorSubs, buildSubrecord("MODL", u32Payload(addonIds[i])));
        appendGroup("ARMO", buildRecord("ARMO", armorIds[i], 0u, armorSubs));

        std::vector<std::uint8_t> addonSubs;
        append(addonSubs, buildSubrecord("EDID", stringPayload("GuardArmorAddon")));
        // Retail armor addons can share mesh partitions even when their ARMO
        // equip slots are distinct (Steel Plate boots/cuirass share calves).
        // The overlap must hide default skin without rejecting either item.
        const std::uint32_t addonSlots = (1u << i) | (i < 2u ? (1u << 8) : 0u);
        append(addonSubs, buildSubrecord("BODT", u32Payload(addonSlots)));
        append(addonSubs, buildSubrecord("RNAM", u32Payload(kRace)));
        append(addonSubs, buildSubrecord("MOD2", stringPayload(models[i])));
        appendGroup("ARMA", buildRecord("ARMA", addonIds[i], 0u, addonSubs));
    }

    std::vector<std::uint8_t> setSubs;
    append(setSubs, buildSubrecord("EDID", stringPayload("ArmorGuardSet")));
    append(setSubs, buildSubrecord("LVLF", std::vector<std::uint8_t>{0x04u}));
    for (const std::uint32_t armor : armorIds) {
        append(setSubs, listEntry(armor));
    }
    appendGroup("LVLI", buildRecord("LVLI", kSetList, 0u, setSubs));

    std::vector<std::uint8_t> choiceSubs;
    append(choiceSubs, buildSubrecord("EDID", stringPayload("OutfitListGuard")));
    append(choiceSubs, buildSubrecord("LVLF", std::vector<std::uint8_t>{0x00u}));
    append(choiceSubs, listEntry(kSetList));
    append(choiceSubs, listEntry(0x4ffu));  // mutually-exclusive alternative
    appendGroup("LVLI", buildRecord("LVLI", kChoiceList, 0u, choiceSubs));

    std::vector<std::uint8_t> outfitSubs;
    append(outfitSubs, buildSubrecord("EDID", stringPayload("GuardOutfit")));
    append(outfitSubs, buildSubrecord("INAM", u32Payload(kChoiceList)));
    appendGroup("OTFT", buildRecord("OTFT", kOutfit, 0u, outfitSubs));

    std::vector<std::uint8_t> npcSubs;
    for (const auto& [id, name] : {std::pair{0x710u, "HairFixture"}, std::pair{0x711u, "HairExtraFixture"}}) {
        std::vector<std::uint8_t> head;
        append(head, buildSubrecord("EDID", stringPayload(name)));
        append(head, buildSubrecord(
            "MODL", stringPayload(id == 0x710u ? "hair\\fixture.nif" : "hair\\extra.nif")));
        append(head, buildSubrecord("PNAM", u32Payload(3u)));
        if (id == 0x710u) append(head, buildSubrecord("HNAM", u32Payload(0x711u)));
        appendGroup("HDPT", buildRecord("HDPT", id, 0u, head));
    }
    std::vector<std::uint8_t> hairColorSubs;
    append(hairColorSubs, buildSubrecord("CNAM", std::vector<std::uint8_t>{64u, 32u, 16u, 0u}));
    appendGroup("CLFM", buildRecord("CLFM", 0x712u, 0u, hairColorSubs));
    append(npcSubs, buildSubrecord("HCLF", u32Payload(0x712u)));
    append(npcSubs, buildSubrecord("PNAM", u32Payload(0x710u)));
    append(npcSubs, buildSubrecord("EDID", stringPayload("GuardWhiterunTest")));
    append(npcSubs, buildSubrecord("FULL", u32Payload(0x251u)));
    append(npcSubs, buildSubrecord("ACBS", std::vector<std::uint8_t>(24u, 0u)));
    append(npcSubs, buildSubrecord("RNAM", u32Payload(kRace)));
    append(npcSubs, buildSubrecord("DOFT", u32Payload(kOutfit)));
    appendGroup("NPC_", buildRecord("NPC_", kNpc, 0u, npcSubs));

    std::vector<std::uint8_t> placementSubs;
    append(placementSubs, buildSubrecord("NAME", u32Payload(kNpc)));
    std::vector<std::uint8_t> transform;
    for (const float value : {100.0f, 200.0f, 300.0f, 0.0f, 0.0f, 0.0f}) {
        appendPod(transform, value);
    }
    append(placementSubs, buildSubrecord("DATA", transform));
    appendGroup("ACHR", buildRecord("ACHR", kPlacement, 0u, placementSubs));

    const fs::path esmPath = fs::temp_directory_path() / "odai_skyrim_actor_test.esm";
    {
        std::ofstream out(esmPath, std::ios::binary | std::ios::trunc);
        out.write(reinterpret_cast<const char*>(content.data()),
                  static_cast<std::streamsize>(content.size()));
    }

    FalloutActorScan scan;
    std::string error;
    expectTrue(
        findActorsNear(esmPath, 100.0f, 200.0f, 1000.0f, scan, error),
        ("Skyrim actor scan succeeds: " + error).c_str());
    expectTrue(scan.bases.at(kNpc).fullName.empty() &&
               scan.bases.at(kNpc).fullNameStringId == 0x251u &&
               scan.bases.at(kNpc).fullNamePlugin == "odai_skyrim_actor_test.esm",
               "localized NPC name retains string ID and source instead of displaying raw bytes");
    expectTrue(scan.bases.at(kNpc).hairColorFormId == 0x712u &&
               scan.hairColors.contains(0x712u) &&
               scan.hairColors.at(0x712u) == std::array<float, 3>{64.0f / 255.0f, 32.0f / 255.0f, 16.0f / 255.0f},
               "actor scan retains the NPC hair color reference and CLFM RGB record");
    expectTrue(scan.headParts.at(0x710u).modelPath == "hair\\fixture.nif" &&
               scan.headParts.at(0x711u).modelPath == "hair\\extra.nif",
               "Skyrim HDPT records retain primary and additive hair model paths");
    const ResolvedActorBase resolved = scan.resolve(kNpc);
    expectTrue(resolved.hiddenHeadParts == std::vector<std::string>{"HairFixture", "HairExtraFixture"},
        "headgear hides authored HDPT hair and recursively referenced extra parts");
    const std::string faceGeometry =
        "actors\\character\\facegendata\\facegeom\\odai_skyrim_actor_test.esm\\00000600.nif";
    expectTrue(
        resolved.skeletonPath == "Actors\\Character\\Character Assets\\skeleton.nif",
        "Skyrim uses the RACE ANAM skeleton rather than an NPC/Fallout fallback");
    std::vector<std::string> expectedParts(std::begin(models), std::end(models));
    expectedParts.push_back("Actors\\Character\\MaleHands_1.nif");
    expectedParts.push_back(faceGeometry);
    expectTrue(resolved.bodyPartPaths == expectedParts,
               "Skyrim expands the outfit, fills uncovered default-skin slots, and appends FaceGen");
    expectTrue(
        scan.bases.at(kNpc).faceGeometryPaths ==
            std::vector<std::string>{faceGeometry},
        "an ordinary Skyrim NPC keeps its single generated FaceGeom path");
    scan.bases.at(kNpc).faceGeometryPaths = {
        "face\\head.nif", "face\\eyes.nif", "face\\mouth.nif"};
    std::vector<std::string> expectedMultiPart(std::begin(models), std::end(models));
    expectedMultiPart.push_back("Actors\\Character\\MaleHands_1.nif");
    expectedMultiPart.insert(expectedMultiPart.end(), {
        "face\\head.nif", "face\\eyes.nif", "face\\mouth.nif"});
    expectTrue(
        scan.resolve(kNpc).bodyPartPaths == expectedMultiPart,
        "Skyrim preserves ordered multi-part face geometry for the stock Player head");
    expectTrue(
        resolved.wornArmorFormIds.size() == 4u,
        "the outer leveled list chooses one set while the inner use-all list wears every piece");

    const std::vector<std::uint32_t> emptyEquipment;
    const auto naked = scan.resolve(kNpc, &emptyEquipment);
    expectTrue(naked.wornArmorFormIds.empty(), "explicit empty equipment does not restore default outfit");
    expectTrue(naked.hiddenHeadParts.empty(), "removing headgear restores hair");
    expectTrue(std::find(naked.bodyPartPaths.begin(), naked.bodyPartPaths.end(),
        "Actors\\Character\\MaleBody_1.nif") != naked.bodyPartPaths.end(),
        "unequipped torso restores default skin geometry");

    // An explicitly carried replacement wins this importer's first-claim
    // policy; the default outfit must not add a second mesh in its slot.
    constexpr std::uint32_t replacementArmor = 0x700u;
    constexpr std::uint32_t replacementAddon = 0x701u;
    scan.armors[replacementArmor] = scan.armors.at(armorIds[2]);
    scan.armors[replacementArmor].armatureFormIds = {replacementAddon};
    scan.armorAddons[replacementAddon] = scan.armorAddons.at(addonIds[2]);
    scan.armorAddons[replacementAddon].maleModel = "armor\\replacement.nif";
    scan.bases.at(kNpc).inventoryFormIds = {replacementArmor, replacementArmor};
    const auto replaced = scan.resolve(kNpc);
    expectTrue(std::count(replaced.bodyPartPaths.begin(), replaced.bodyPartPaths.end(),
                         "armor\\replacement.nif") == 1,
               "duplicate inventory entries do not duplicate worn armor");
    expectTrue(std::find(replaced.bodyPartPaths.begin(), replaced.bodyPartPaths.end(),
                         models[2]) == replaced.bodyPartPaths.end(),
               "conflicting outfit armor does not stack over replacement");
    expectTrue(replaced.wornArmorFormIds.size() == 4u,
               "conflicting items do not count as worn");
    scan.armorAddons[replacementAddon].maleModel.clear();
    const auto missingModel = scan.resolve(kNpc);
    expectTrue(std::find(missingModel.wornArmorFormIds.begin(), missingModel.wornArmorFormIds.end(),
                         replacementArmor) == missingModel.wornArmorFormIds.end(),
               "empty addon model does not claim an equipment slot");
    expectTrue(std::find(missingModel.bodyPartPaths.begin(), missingModel.bodyPartPaths.end(),
                         models[2]) != missingModel.bodyPartPaths.end(),
               "valid outfit remains visible when replacement has no model");

    fs::remove(esmPath);
}

void testBethesdaFireParticleEffectClassification() {
    using odai::importer::bethesda::isFireParticleEffectModelPath;
    expectTrue(
        isFireParticleEffectModelPath("Effects\\FXfireWithEmbers01.nif"),
        "Skyrim stationary fire effect becomes a particle emitter");
    expectTrue(
        isFireParticleEffectModelPath("Effects/Fire/FlameNode01.nif"),
        "Oblivion stationary flame effect becomes a particle emitter");
    expectTrue(
        !isFireParticleEffectModelPath("Effects\\Magic\\FXFireballProjectile.nif"),
        "moving fire projectiles are not treated as stationary emitters");
    expectTrue(
        !isFireParticleEffectModelPath("Architecture\\WhiteRun\\WRIntCastleFloorFirePit01.nif"),
        "opaque fire-pit furniture is not mistaken for its separate fire effect");
    expectTrue(
        !isFireParticleEffectModelPath("Critters\\Firefly\\Firefly.nif"),
        "fireflies are not classified as fire");
}

void testAnimatedBannerSettlesUnderJoltGravity() {
    using odai::importer::bethesda::NifModel;
    using odai::importer::bethesda::NifShape;
    using odai::importer::bethesda::applyNifBannerGravityRestPose;

    NifModel banner;
    banner.hasEmbeddedTransformAnimation = true;
    NifShape shape;
    // Z-up NIF cloth: top edge at x=0, lower edge blown three units sideways
    // while dropping four. Jolt should preserve its five-unit length and make
    // the free edge hang primarily in -Z under gravity.
    shape.positions = {
         0.0f, -1.0f,  0.0f,
         0.0f,  1.0f,  0.0f,
        -3.0f, -1.0f, -4.0f,
        -3.0f,  1.0f, -4.0f,
    };
    shape.triangleIndices = {0u, 2u, 1u, 1u, 2u, 3u};
    banner.shapes.push_back(shape);

    expectTrue(
        applyNifBannerGravityRestPose("Clutter\\Banners\\AnimatedBanner01.nif", banner),
        "animated banner is accepted by the Jolt cloth-rest path");
    const auto& settled = banner.shapes[0].positions;
    expectTrue(
        std::abs(settled[0]) < 0.05f && std::abs(settled[3]) < 0.05f,
        "the authored top attachment vertices stay pinned");
    expectTrue(
        std::abs(settled[6]) < 1.5f && std::abs(settled[9]) < 1.5f,
        "the free cloth edge no longer points sideways");
    expectTrue(
        settled[8] < -4.2f && settled[11] < -4.2f,
        "gravity redirects the preserved cloth length downward");
    expectTrue(
        banner.shapes[0].normals.size() == banner.shapes[0].positions.size(),
        "settled cloth normals are rebuilt for the new pose");

    NifModel staticBanner;
    staticBanner.shapes.push_back(shape);
    expectTrue(
        !applyNifBannerGravityRestPose("Clutter\\Banners\\StaticBanner01.nif", staticBanner),
        "a banner without embedded animation keeps its authored static pose");
}

void testMorrowindSkeletonNamesAndSkinLayout() {
    using namespace odai::importer::bethesda;

    const float identity[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
    const auto appendTransform = [&](std::vector<std::uint8_t>& bytes,
                                     const std::array<float, 3>& translation) {
        for (float value : identity) appendPod(bytes, value);
        for (float value : translation) appendPod(bytes, value);
        appendPod(bytes, 1.0f);
    };
    const auto appendAvObject = [&](std::vector<std::uint8_t>& bytes,
                                    const std::string& name,
                                    const std::array<float, 3>& translation) {
        appendSizedString32(bytes, name);
        appendPod(bytes, static_cast<std::int32_t>(-1));  // extra data
        appendPod(bytes, static_cast<std::int32_t>(-1));  // controller
        appendPod(bytes, static_cast<std::uint16_t>(0));  // flags
        for (float value : translation) appendPod(bytes, value);
        for (float value : identity) appendPod(bytes, value);
        appendPod(bytes, 1.0f);                           // scale
        for (int i = 0; i < 3; ++i) appendPod(bytes, 0.0f);  // velocity
        appendPod(bytes, static_cast<std::uint32_t>(0));  // properties
        appendPod(bytes, static_cast<std::uint32_t>(0));  // has bounds (wide bool)
    };
    const auto appendNode = [&](std::vector<std::uint8_t>& bytes,
                                const std::string& name,
                                const std::array<float, 3>& translation,
                                const std::vector<std::int32_t>& children) {
        appendAvObject(bytes, name, translation);
        appendPod(bytes, static_cast<std::uint32_t>(children.size()));
        for (std::int32_t child : children) appendPod(bytes, child);
        appendPod(bytes, static_cast<std::uint32_t>(0));  // effects
    };

    std::vector<std::uint8_t> root;
    appendNode(root, "Bip01", {0.0f, 0.0f, 1.0f}, {1, 2});
    std::vector<std::uint8_t> bone;
    appendNode(bone, "Bip01 Head", {0.0f, 0.0f, 2.0f}, {});

    std::vector<std::uint8_t> shape;
    appendAvObject(shape, "Head", {0.0f, 0.0f, 0.0f});
    appendPod(shape, static_cast<std::int32_t>(3));  // NiTriShapeData
    appendPod(shape, static_cast<std::int32_t>(4));  // NiSkinInstance

    std::vector<std::uint8_t> geometry;
    appendPod(geometry, static_cast<std::uint16_t>(3));
    appendPod(geometry, static_cast<std::uint32_t>(1));  // has vertices
    const float positions[9] = {0, 0, 0, 1, 0, 0, 0, 1, 0};
    for (float value : positions) appendPod(geometry, value);
    appendPod(geometry, static_cast<std::uint32_t>(1));  // has normals
    const float normals[9] = {0, 0, 1, 0, 0, 1, 0, 0, 1};
    for (float value : normals) appendPod(geometry, value);
    for (int i = 0; i < 4; ++i) appendPod(geometry, 0.0f);  // bounding sphere
    appendPod(geometry, static_cast<std::uint32_t>(0));  // has colours
    appendPod(geometry, static_cast<std::uint16_t>(1));  // UV set count
    appendPod(geometry, static_cast<std::uint32_t>(1));  // has UVs
    const float uvs[6] = {0, 0, 1, 0, 0, 1};
    for (float value : uvs) appendPod(geometry, value);
    appendPod(geometry, static_cast<std::uint16_t>(1));  // triangles
    appendPod(geometry, static_cast<std::uint32_t>(3));  // indices
    appendPod(geometry, static_cast<std::uint16_t>(0));
    appendPod(geometry, static_cast<std::uint16_t>(1));
    appendPod(geometry, static_cast<std::uint16_t>(2));
    appendPod(geometry, static_cast<std::uint16_t>(0));  // match groups

    // Morrowind's NiSkinInstance has no partition ref. If a modern-layout
    // reader consumes one here, the bone count and pointer both shift.
    std::vector<std::uint8_t> skinInstance;
    appendPod(skinInstance, static_cast<std::int32_t>(5));  // NiSkinData
    appendPod(skinInstance, static_cast<std::int32_t>(0));  // skeleton root
    appendPod(skinInstance, static_cast<std::uint32_t>(1));
    appendPod(skinInstance, static_cast<std::int32_t>(1));  // Bip01 Head

    std::vector<std::uint8_t> skinData;
    appendTransform(skinData, {7.0f, 8.0f, 9.0f});
    appendPod(skinData, static_cast<std::uint32_t>(1));
    appendPod(skinData, static_cast<std::int32_t>(-1));  // legacy partition ref
    appendTransform(skinData, {4.0f, 5.0f, 6.0f});      // inverse bind
    for (int i = 0; i < 4; ++i) appendPod(skinData, 0.0f);  // bounding sphere
    appendPod(skinData, static_cast<std::uint16_t>(3));
    for (std::uint16_t vertex = 0; vertex < 3; ++vertex) {
        appendPod(skinData, vertex);
        appendPod(skinData, 1.0f);
    }

    std::vector<std::uint8_t> fileBytes;
    const std::string header = "NetImmerse File Format, Version 4.0.0.2\n";
    fileBytes.insert(fileBytes.end(), header.begin(), header.end());
    appendPod(fileBytes, static_cast<std::uint32_t>(0x04000002u));
    appendPod(fileBytes, static_cast<std::uint32_t>(6));
    const auto appendBlock = [&](const std::string& type,
                                 const std::vector<std::uint8_t>& block) {
        appendSizedString32(fileBytes, type);
        fileBytes.insert(fileBytes.end(), block.begin(), block.end());
    };
    appendBlock("NiNode", root);
    appendBlock("NiNode", bone);
    appendBlock("NiTriShape", shape);
    appendBlock("NiTriShapeData", geometry);
    appendBlock("NiSkinInstance", skinInstance);
    appendBlock("NiSkinData", skinData);

    std::string error;
    NifSkeleton skeleton;
    expectTrue(
        parseNifSkeleton(fileBytes, skeleton, error),
        ("Morrowind inline-name skeleton parses: " + error).c_str());
    expectTrue(
        skeleton.bones.size() == 2u && skeleton.bones[0].name == "Bip01" &&
            skeleton.bones[1].name == "Bip01 Head" && skeleton.bones[1].parentIndex == 0,
        "Morrowind inline skeleton names and hierarchy preserve authored pivots");

    NifSkinnedModel skinned;
    error.clear();
    expectTrue(
        parseNifSkinnedMesh(fileBytes, skinned, error),
        ("Morrowind legacy skin blocks parse: " + error).c_str());
    expectTrue(
        skinned.shapes.size() == 1u && skinned.shapes[0].name == "Head" &&
            skinned.shapes[0].boneNames == std::vector<std::string>{"Bip01 Head"},
        "Morrowind skin preserves inline shape and bone names");
    if (skinned.shapes.size() == 1u) {
        const auto& parsed = skinned.shapes[0];
        expectTrue(parsed.requiresCanonicalBindBake,
                   "Morrowind shape requests a canonical authored-bind bake");
        expectNear(parsed.positions[2], 0.0f, 1e-5f,
                   "Morrowind skin vertices remain in authored geometry space");
        expectNear(parsed.skinTransform[3], 7.0f, 1e-5f,
                   "Morrowind overall skin pivot stays aligned");
        expectNear(parsed.inverseBindMatrices[3], 4.0f, 1e-5f,
                   "Morrowind inverse-bind pivot stays aligned");
        expectTrue(
            parsed.boneIndices.size() == 12u && parsed.boneWeights.size() == 12u &&
                parsed.boneWeights[0] == 1.0f && parsed.boneWeights[4] == 1.0f &&
                parsed.boneWeights[8] == 1.0f,
            "Morrowind per-bone weights transpose into per-vertex GPU influences");

        FalloutCharacter character;
        expectTrue(buildFalloutSkeleton(skeleton, character.skeleton),
                   "Morrowind skeleton converts to the runtime basis");
        error.clear();
        expectTrue(appendFalloutCharacterMesh(skinned, character, error),
                   ("Morrowind skin canonicalizes: " + error).c_str());
        if (!character.vertices.empty()) {
            // bind bone world (z=3) * bone inverse (4,5,6) * overall skin
            // (7,8,9), then Bethesda Z-up -> engine Y-up.
            expectNear(character.vertices[0].position[0], 11.0f, 1e-5f,
                       "TES3 authored bind places the vertex on the right pivot X");
            expectNear(character.vertices[0].position[1], 18.0f, 1e-5f,
                       "TES3 authored bind places the vertex on the right pivot height");
            expectNear(character.vertices[0].position[2], -13.0f, 1e-5f,
                       "TES3 authored bind places the vertex on the right pivot depth");
            std::vector<odai::math::Matrix4> bindPose;
            computeFalloutBindPose(character, bindPose);
            const auto& vertex = character.vertices[0];
            const odai::math::Vector3 roundTrip = odai::math::transformPoint(
                bindPose[vertex.boneIndices[0]],
                {vertex.position[0], vertex.position[1], vertex.position[2]});
            expectNear(roundTrip.x, vertex.position[0], 1e-4f,
                       "TES3 canonical inverse bind round-trips X");
            expectNear(roundTrip.y, vertex.position[1], 1e-4f,
                       "TES3 canonical inverse bind round-trips height");
            expectNear(roundTrip.z, vertex.position[2], 1e-4f,
                       "TES3 canonical inverse bind round-trips depth");
        }
    }

    // TES3 BODY parts commonly make the NiTriShape itself the declared root;
    // there is no wrapper NiNode. A footer-root walk that admits only nodes
    // silently drops these rigid feet, wrists, legs, and clothing pieces.
    std::vector<std::uint8_t> rigidShape;
    appendAvObject(rigidShape, "Rigid Foot", {3.0f, 4.0f, 5.0f});
    appendPod(rigidShape, static_cast<std::int32_t>(1));   // NiTriShapeData
    appendPod(rigidShape, static_cast<std::int32_t>(-1));  // no skin instance
    std::vector<std::uint8_t> rigidFile;
    rigidFile.insert(rigidFile.end(), header.begin(), header.end());
    appendPod(rigidFile, static_cast<std::uint32_t>(0x04000002u));
    appendPod(rigidFile, static_cast<std::uint32_t>(2));
    appendSizedString32(rigidFile, "NiTriShape");
    rigidFile.insert(rigidFile.end(), rigidShape.begin(), rigidShape.end());
    appendSizedString32(rigidFile, "NiTriShapeData");
    rigidFile.insert(rigidFile.end(), geometry.begin(), geometry.end());
    appendPod(rigidFile, static_cast<std::uint32_t>(1));  // footer roots
    appendPod(rigidFile, static_cast<std::int32_t>(0));

    NifModel rigidModel;
    error.clear();
    expectTrue(
        parseNifStaticMesh(rigidFile, rigidModel, error),
        ("Morrowind rigid root shape parses: " + error).c_str());
    expectTrue(
        rigidModel.usedFooterRoots && rigidModel.shapes.size() == 1u,
        "Morrowind NiTriShape footer root remains reachable without a wrapper node");
    if (rigidModel.shapes.size() == 1u) {
        expectNear(
            rigidModel.shapes[0].positions[0], 3.0f, 1e-5f,
            "rigid BODY part keeps its authored attachment-local pivot");
    }
}

void testMorrowindNifLodNodeSubtypeTail() {
    const auto appendMorrowindNodeBase = [](std::vector<std::uint8_t>& bytes) {
        appendPod(bytes, static_cast<std::uint32_t>(0));   // name length
        appendPod(bytes, static_cast<std::int32_t>(-1));   // extra data
        appendPod(bytes, static_cast<std::int32_t>(-1));   // controller
        appendPod(bytes, static_cast<std::uint16_t>(0));   // flags
        for (int i = 0; i < 3; ++i) appendPod(bytes, 0.0f);  // translation
        const float identity[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
        for (float value : identity) appendPod(bytes, value);
        appendPod(bytes, 1.0f);                            // scale
        for (int i = 0; i < 3; ++i) appendPod(bytes, 0.0f);  // velocity
        appendPod(bytes, static_cast<std::uint32_t>(0));   // properties
        appendPod(bytes, static_cast<std::uint32_t>(0));   // has bounds (wide bool)
        appendPod(bytes, static_cast<std::uint32_t>(0));   // children
        appendPod(bytes, static_cast<std::uint32_t>(0));   // effects
    };

    std::vector<std::uint8_t> lodBlock;
    appendMorrowindNodeBase(lodBlock);
    appendPod(lodBlock, static_cast<std::int32_t>(-1));  // NiSwitchNode initial child
    appendPod(lodBlock, 10.0f);                          // NiLODNode centre
    appendPod(lodBlock, 20.0f);
    appendPod(lodBlock, 30.0f);
    appendPod(lodBlock, static_cast<std::uint32_t>(1));  // one near/far range
    appendPod(lodBlock, 0.0f);
    appendPod(lodBlock, 1000.0f);

    std::vector<std::uint8_t> nodeBlock;
    appendMorrowindNodeBase(nodeBlock);

    std::vector<std::uint8_t> fileBytes;
    const std::string header = "NetImmerse File Format, Version 4.0.0.2\n";
    fileBytes.insert(fileBytes.end(), header.begin(), header.end());
    appendPod(fileBytes, static_cast<std::uint32_t>(0x04000002u));
    appendPod(fileBytes, static_cast<std::uint32_t>(2));
    appendSizedString32(fileBytes, "NiLODNode");
    fileBytes.insert(fileBytes.end(), lodBlock.begin(), lodBlock.end());
    appendSizedString32(fileBytes, "NiNode");
    fileBytes.insert(fileBytes.end(), nodeBlock.begin(), nodeBlock.end());

    odai::importer::bethesda::NifBlockSummary summary;
    std::string error;
    expectTrue(
        odai::importer::bethesda::parseNifBlockSummary(fileBytes, summary, error),
        ("Morrowind NiLODNode subtype tail parses: " + error).c_str());
    expectTrue(
        summary.blockTypeNames == std::vector<std::string>{"NiLODNode", "NiNode"},
        "the block after NiLODNode remains aligned");
    expectTrue(
        summary.blockSizes.size() == 2u && summary.blockSizes[0] == lodBlock.size() &&
            summary.blockSizes[1] == nodeBlock.size(),
        "NiLODNode includes its switch index, centre and range array in its derived size");

    // NiSwitchNode itself has the same four-byte signed initial-child field in
    // 4.0.0.2, without the 16-bit flags present in modern Gamebryo files. This
    // is a static-parser regression test in addition to the block-size test
    // above: reading the modern six-byte tail used to reject this valid node.
    std::vector<std::uint8_t> switchBlock;
    appendMorrowindNodeBase(switchBlock);
    appendPod(switchBlock, static_cast<std::int32_t>(-1));

    std::vector<std::uint8_t> switchFileBytes;
    switchFileBytes.insert(switchFileBytes.end(), header.begin(), header.end());
    appendPod(switchFileBytes, static_cast<std::uint32_t>(0x04000002u));
    appendPod(switchFileBytes, static_cast<std::uint32_t>(2));
    appendSizedString32(switchFileBytes, "NiSwitchNode");
    switchFileBytes.insert(switchFileBytes.end(), switchBlock.begin(), switchBlock.end());
    appendSizedString32(switchFileBytes, "NiNode");
    switchFileBytes.insert(switchFileBytes.end(), nodeBlock.begin(), nodeBlock.end());

    odai::importer::bethesda::NifModel switchModel;
    error.clear();
    expectTrue(
        odai::importer::bethesda::parseNifStaticMesh(switchFileBytes, switchModel, error),
        ("Morrowind NiSwitchNode parses: " + error).c_str());
    expectTrue(
        switchModel.nodeParseFailedCount == 0u,
        "Morrowind NiSwitchNode consumes its four-byte subtype tail");
}

void testOblivionPathInterpolatorSizing() {
    using namespace odai::importer::bethesda;

    // Oblivion has neither a block-size table nor a global string table. A
    // path interpolator therefore has to be consumed exactly or every block
    // after it is lost. This is the layout used by the two retail butterfly
    // meshes that exercise NiPathInterpolator in the Anvil showcase.
    std::vector<std::uint8_t> controller(30u, 0u);
    std::vector<std::uint8_t> path;
    appendPod(path, static_cast<std::uint16_t>(0x0030u));  // flags
    appendPod(path, static_cast<std::int32_t>(1));         // bank direction
    appendPod(path, 0.75f);                               // maximum bank angle
    appendPod(path, 0.125f);                              // smoothing
    appendPod(path, static_cast<std::uint16_t>(2));       // follow axis
    appendPod(path, static_cast<std::int32_t>(2));        // path-data ref
    appendPod(path, static_cast<std::int32_t>(-1));       // percent-data ref
    expectTrue(path.size() == 24u, "Oblivion path interpolator stays packed");

    std::vector<std::uint8_t> floatData;
    appendPod(floatData, static_cast<std::uint32_t>(0));  // no float keys

    const auto makeFile = [](
        const std::vector<std::string>& typeNames,
        const std::vector<std::vector<std::uint8_t>>& blocks,
        std::uint32_t version = 0x14000005u) {
        std::vector<std::uint8_t> bytes;
        const std::string headerLine = version == 0x14000004u
            ? "Gamebryo File Format, Version 20.0.0.4"
            : "Gamebryo File Format, Version 20.0.0.5";
        bytes.insert(bytes.end(), headerLine.begin(), headerLine.end());
        bytes.push_back('\n');
        appendPod(bytes, version);
        appendPod(bytes, static_cast<std::uint8_t>(1));   // little endian
        appendPod(bytes, static_cast<std::uint32_t>(10)); // Oblivion user version
        appendPod(bytes, static_cast<std::uint32_t>(blocks.size()));
        appendPod(bytes, static_cast<std::uint32_t>(10)); // Oblivion BS version
        appendSizedString8(bytes, "");
        appendSizedString8(bytes, "");
        appendSizedString8(bytes, "");
        appendPod(bytes, static_cast<std::uint16_t>(typeNames.size()));
        for (const std::string& typeName : typeNames) {
            appendSizedString32(bytes, typeName);
        }
        for (std::size_t i = 0; i < blocks.size(); ++i) {
            appendPod(bytes, static_cast<std::uint16_t>(i));
        }
        appendPod(bytes, static_cast<std::uint32_t>(0));  // no block groups
        for (const auto& block : blocks) {
            bytes.insert(bytes.end(), block.begin(), block.end());
        }
        return bytes;
    };

    const std::vector<std::string> pathTypes{
        "NiTransformController", "NiPathInterpolator", "NiFloatData"};
    const std::vector<std::uint8_t> validFile =
        makeFile(pathTypes, {controller, path, floatData});
    NifBlockSummary summary;
    std::string error;
    expectTrue(
        parseNifBlockSummary(validFile, summary, error),
        ("Oblivion path interpolator keeps following blocks aligned: " + error).c_str());
    expectTrue(
        summary.blockSizes == std::vector<std::uint32_t>{30u, 24u, 4u} &&
            summary.blockTypeNames.back() == "NiFloatData",
        "Oblivion path interpolator consumes its exact 24-byte packed layout");

    std::vector<std::uint8_t> truncatedPath = path;
    truncatedPath.pop_back();
    const std::vector<std::uint8_t> truncatedFile = makeFile(
        {"NiTransformController", "NiPathInterpolator"}, {controller, truncatedPath});
    error.clear();
    expectTrue(
        !parseNifBlockSummary(truncatedFile, summary, error) &&
            error.find("NiPathInterpolator") != std::string::npos,
        "truncated Oblivion path interpolator fails with its block type in the diagnostic");

    // FireOpenMediumSmoke and FireOpenLargeSmoke are 20.0.0.4 and carry a
    // collision-query phantom followed by an SP collision object. The target
    // link belongs to the collision object: moving it into the phantom kept
    // the combined byte count correct while corrupting both individual bounds.
    std::vector<std::uint8_t> phantom(100u, 0u);
    std::vector<std::uint8_t> spCollision(10u, 0u);
    const std::vector<std::uint8_t> phantomFile = makeFile(
        {"bhkSimpleShapePhantom", "bhkSPCollisionObject", "NiFloatData"},
        {phantom, spCollision, floatData}, 0x14000004u);
    error.clear();
    expectTrue(
        parseNifBlockSummary(phantomFile, summary, error),
        ("Oblivion simple-shape phantom keeps following blocks aligned: " + error).c_str());
    expectTrue(
        summary.blockSizes == std::vector<std::uint32_t>{100u, 10u, 4u} &&
            summary.blockTypeNames.back() == "NiFloatData",
        "Oblivion phantom and SP collision object consume their exact layouts");

    // Keep the variable-length particle modifier prefix and the derived tails
    // locked to their retail sizes. A one-byte drift here used to make the
    // remainder of each fire/smoke NIF look like an unsupported block.
    const auto particleModifier = [](std::size_t tailSize) {
        std::vector<std::uint8_t> block;
        appendSizedString32(block, "");
        appendPod(block, static_cast<std::uint32_t>(0));  // execution order
        appendPod(block, static_cast<std::int32_t>(-1));  // particle target
        appendPod(block, static_cast<std::uint8_t>(1));   // active
        block.resize(block.size() + tailSize, 0u);
        return block;
    };
    const std::vector<std::uint8_t> cylinderEmitter = particleModifier(68u);
    const std::vector<std::uint8_t> spawnModifier = particleModifier(26u);
    const std::vector<std::uint8_t> rotationModifier = particleModifier(30u);
    const std::vector<std::uint8_t> particleFile = makeFile(
        {"NiPSysCylinderEmitter", "NiPSysSpawnModifier",
         "NiPSysRotationModifier", "NiFloatData"},
        {cylinderEmitter, spawnModifier, rotationModifier, floatData},
        0x14000004u);
    error.clear();
    expectTrue(
        parseNifBlockSummary(particleFile, summary, error),
        ("Oblivion particle modifiers keep following blocks aligned: " + error).c_str());
    expectTrue(
        summary.blockSizes == std::vector<std::uint32_t>{81u, 39u, 43u, 4u},
        "Oblivion particle emitters and modifiers consume their exact layouts");
}

void testMorrowindDirectKeyframeAndStencilSizing() {
    using namespace odai::importer::bethesda;

    std::vector<std::uint8_t> controller;
    appendPod(controller, static_cast<std::int32_t>(-1));  // next controller
    appendPod(controller, static_cast<std::uint16_t>(8));  // active + cycle
    appendPod(controller, 1.0f);                           // frequency
    appendPod(controller, 0.0f);                           // phase
    appendPod(controller, 0.0f);                           // start
    appendPod(controller, 1.0f);                           // stop
    appendPod(controller, static_cast<std::int32_t>(0));   // target block
    appendPod(controller, static_cast<std::int32_t>(1));   // NiKeyframeData

    std::vector<std::uint8_t> keyData;
    appendPod(keyData, static_cast<std::uint32_t>(2));  // quaternion keys
    appendPod(keyData, static_cast<std::uint32_t>(1));  // linear
    appendPod(keyData, 0.0f);
    appendPod(keyData, 1.0f);  // w, x, y, z
    appendPod(keyData, 0.0f);
    appendPod(keyData, 0.0f);
    appendPod(keyData, 0.0f);
    appendPod(keyData, 1.0f);
    appendPod(keyData, 0.9238795f);
    appendPod(keyData, 0.0f);
    appendPod(keyData, 0.0f);
    appendPod(keyData, 0.3826834f);
    appendPod(keyData, static_cast<std::uint32_t>(0));  // translations
    appendPod(keyData, static_cast<std::uint32_t>(0));  // scales

    std::vector<std::uint8_t> animationFile;
    const std::string header = "NetImmerse File Format, Version 4.0.0.2\n";
    animationFile.insert(animationFile.end(), header.begin(), header.end());
    appendPod(animationFile, static_cast<std::uint32_t>(0x04000002u));
    appendPod(animationFile, static_cast<std::uint32_t>(3));
    appendSizedString32(animationFile, "NiKeyframeController");
    animationFile.insert(animationFile.end(), controller.begin(), controller.end());
    appendSizedString32(animationFile, "NiKeyframeData");
    animationFile.insert(animationFile.end(), keyData.begin(), keyData.end());
    std::vector<std::uint8_t> textKeys;
    appendPod(textKeys, static_cast<std::int32_t>(-1));  // next extra data
    appendPod(textKeys, static_cast<std::uint32_t>(0));  // legacy record size
    appendPod(textKeys, static_cast<std::uint32_t>(2));
    appendPod(textKeys, 3.25f);
    appendSizedString32(textKeys, "Idle: Start");
    appendPod(textKeys, 5.75f);
    appendSizedString32(textKeys, "Idle: Stop\r\n");
    appendSizedString32(animationFile, "NiTextKeyExtraData");
    animationFile.insert(animationFile.end(), textKeys.begin(), textKeys.end());

    std::vector<KfAnimation> animations;
    std::string error;
    expectTrue(
        parseNifEmbeddedAnimations(
            animationFile, std::vector<std::string>{"branch", ""}, animations, error),
        ("Morrowind direct keyframe parses: " + error).c_str());
    expectTrue(
        animations.size() == 1u && animations[0].name == "branch" &&
            animations[0].loops() && animations[0].tracks.size() == 1u &&
            animations[0].tracks[0].rotationKeys.size() == 2u,
        "Morrowind direct controller becomes one named looping rigid track");

    NifModel textKeyModel;
    error.clear();
    expectTrue(
        parseNifStaticMesh(animationFile, textKeyModel, error),
        ("Morrowind animation text keys parse: " + error).c_str());
    expectTrue(
        textKeyModel.textKeys.size() == 2u &&
            textKeyModel.textKeys[0].text == "Idle: Start" &&
            textKeyModel.textKeys[1].text == "Idle: Stop\r\n",
        "TES3 animation boundaries retain their authored times and labels");
    if (textKeyModel.textKeys.size() == 2u) {
        expectNear(textKeyModel.textKeys[0].time, 3.25f, 1e-6f,
                   "TES3 text-key start time is decoded");
        expectNear(textKeyModel.textKeys[1].time, 5.75f, 1e-6f,
                   "TES3 text-key stop time is decoded");
    }

    // NiStencilProperty has seven trailing u32 fields in 4.0.0.2. Omitting
    // drawMode leaves the unsized walk four bytes before the next type name.
    std::vector<std::uint8_t> stencil;
    appendPod(stencil, static_cast<std::uint32_t>(0));   // name
    appendPod(stencil, static_cast<std::int32_t>(-1));   // extra data
    appendPod(stencil, static_cast<std::int32_t>(-1));   // controller
    appendPod(stencil, static_cast<std::uint16_t>(0));   // flags
    stencil.push_back(1u);                               // enabled
    for (int i = 0; i < 7; ++i) appendPod(stencil, static_cast<std::uint32_t>(0));

    std::vector<std::uint8_t> node;
    appendPod(node, static_cast<std::uint32_t>(0));      // name
    appendPod(node, static_cast<std::int32_t>(-1));      // extra data
    appendPod(node, static_cast<std::int32_t>(-1));      // controller
    appendPod(node, static_cast<std::uint16_t>(0));      // flags
    for (int i = 0; i < 3; ++i) appendPod(node, 0.0f);
    const float identity[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
    for (float value : identity) appendPod(node, value);
    appendPod(node, 1.0f);
    for (int i = 0; i < 3; ++i) appendPod(node, 0.0f);
    appendPod(node, static_cast<std::uint32_t>(0));      // properties
    appendPod(node, static_cast<std::uint32_t>(0));      // bounds
    appendPod(node, static_cast<std::uint32_t>(0));      // children
    appendPod(node, static_cast<std::uint32_t>(0));      // effects

    std::vector<std::uint8_t> sizingFile;
    sizingFile.insert(sizingFile.end(), header.begin(), header.end());
    appendPod(sizingFile, static_cast<std::uint32_t>(0x04000002u));
    appendPod(sizingFile, static_cast<std::uint32_t>(2));
    appendSizedString32(sizingFile, "NiStencilProperty");
    sizingFile.insert(sizingFile.end(), stencil.begin(), stencil.end());
    appendSizedString32(sizingFile, "NiNode");
    sizingFile.insert(sizingFile.end(), node.begin(), node.end());

    NifBlockSummary summary;
    error.clear();
    expectTrue(
        parseNifBlockSummary(sizingFile, summary, error),
        ("Morrowind stencil keeps the next block aligned: " + error).c_str());
    expectTrue(
        summary.blockSizes.size() == 2u && summary.blockSizes[0] == stencil.size() &&
            summary.blockTypeNames[1] == "NiNode",
        "Morrowind stencil sizing includes its draw-mode field");
}

void testSparseTerrainLayerOverflow() {
    using namespace odai::importer::bethesda;
    const auto root = std::filesystem::temp_directory_path() / "odai_sparse_land_layers";
    std::filesystem::create_directories(root / "textures/terrain");
    std::vector<std::uint8_t> dds(132, 0);
    const auto word = [&](std::size_t at, std::uint32_t value) { std::memcpy(dds.data()+at, &value, 4); };
    word(0, 0x20534444u); word(4, 124); word(8, 0x100f); word(12, 1); word(16, 1);
    word(20, 4); word(28, 1); word(76, 32); word(80, 0x41); word(88, 32);
    word(92, 0xff0000); word(96, 0xff00); word(100, 0xff); word(104, 0xff000000); word(108, 0x1000);
    word(128, 0xffffffff);
    FalloutWorldTables tables;
    tables.skyrim = true;
    FalloutCellRecord cell;
    cell.hasGridCoords = true;
    cell.land = std::make_unique<FalloutLandRecord>();
    cell.land->hasHeights = true;
    cell.land->heights.assign(kLandVertexCount, 100.0f);
    for (int layer = 0; layer < 6; ++layer) {
        const auto name = "terrain/layer" + std::to_string(layer) + ".dds";
        std::ofstream file(root / "textures" / name, std::ios::binary);
        file.write(reinterpret_cast<const char*>(dds.data()), dds.size());
        tables.landTexturePaths[100 + layer] = name;
        FalloutLandTextureLayer paint;
        paint.layerIndex = layer;
        paint.textureFormId = 100 + layer;
        const int row = 2 + (layer / 3) * 10, col = 2 + (layer % 3) * 5;
        paint.opacity[row * kLandQuadrantGridSize + col] = 1;
        cell.land->textureLayers.push_back(paint);
    }
    FalloutAssetSource assets;
    expectTrue(assets.open(root), "open synthetic terrain asset root");
    CellSceneBuilder builder(assets, tables);
    builder.addCellTerrain(cell);
    expectTrue(builder.stats().droppedTerrainLayers == 0, "sparse six-layer quadrant loses no paint");
    const auto& scene = builder.scene();
    expectTrue(!scene.meshes.empty(), "synthetic LAND emits terrain");
    if (!scene.meshes.empty()) {
        const auto& mesh = scene.meshes.front();
        expectTrue(mesh.indices.size() == 4u * 32u * 32u * 6u, "partition retains every terrain quad");
        expectTrue(mesh.parts.size() > 4 && mesh.parts.size() < 32, "subdivision stays local and bounded");
        std::vector<bool> seen(scene.textures.size(), false);
        for (const auto& vertex : mesh.vertices)
            for (int slot = 0; slot < odai::importer::kImportedSceneMaxTerrainLayers; ++slot)
                if (vertex.layerWeight[slot] > 0 && vertex.layerTextureIndex[slot] < seen.size())
                    seen[vertex.layerTextureIndex[slot]] = true;
        expectTrue(std::count(seen.begin(), seen.end(), true) == 6, "all six painted materials survive");
        for (std::size_t i = 0; i < mesh.indices.size(); i += 3) {
            const auto& a = mesh.vertices[mesh.indices[i]];
            for (int corner = 1; corner < 3; ++corner) {
                const auto& b = mesh.vertices[mesh.indices[i+corner]];
                expectTrue(std::equal(std::begin(a.layerTextureIndex), std::end(a.layerTextureIndex),
                                      std::begin(b.layerTextureIndex)), "flat layer IDs agree within every triangle");
            }
        }
    }
    for (auto& layer : cell.land->textureLayers)
        std::fill(std::begin(layer.opacity), std::end(layer.opacity), 0.4f);
    CellSceneBuilder dense(assets, tables);
    dense.addCellTerrain(cell);
    odai::importer::ImportedScene denseScene;
    dense.finish(denseScene);
    expectTrue(dense.stats().droppedTerrainLayers == 0, "dense six-layer stack loses no paint");
    const auto& denseMesh = denseScene.meshes.front();
    const auto continuations = std::count_if(denseMesh.parts.begin(), denseMesh.parts.end(),
        [](const auto& part) { return part.alphaBlend; });
    expectTrue(continuations == 256, "each overflowing post square has one continuation pass");
    std::vector<bool> denseSeen(denseScene.textures.size(), false);
    for (const auto& vertex : denseMesh.vertices)
        for (int layer = 0; layer < odai::importer::kImportedSceneMaxTerrainLayers; ++layer)
            if (vertex.layerWeight[layer] > 0 && vertex.layerTextureIndex[layer] < denseSeen.size())
                denseSeen[vertex.layerTextureIndex[layer]] = true;
    expectTrue(std::count(denseSeen.begin(), denseSeen.end(), true) == 6,
        "all six dense materials survive continuation packing");
    expectTrue(std::any_of(denseScene.packedVertices.begin(), denseScene.packedVertices.end(),
        [](const auto& vertex) {
            return (vertex.flags & odai::importer::kImportedSceneMaterialFlagAlphaBlend) != 0;
        }), "opaque DDS alpha does not demote LAND continuation coverage");
    const auto cookedPath = root / "dense.scene";
    expectTrue(odai::importer::saveImportedScene(denseScene, cookedPath),
        "dense terrain continuation scene cooks without a layout change");
    odai::importer::ImportedScene reloaded;
    expectTrue(odai::importer::loadImportedSceneRuntime(cookedPath, reloaded),
        "dense terrain continuation scene reloads");
    expectTrue(std::count_if(reloaded.packedVertices.begin(), reloaded.packedVertices.end(),
        [](const auto& vertex) {
            return (vertex.flags & odai::importer::kImportedSceneMaterialFlagAlphaBlend) != 0;
        }) == std::count_if(denseScene.packedVertices.begin(), denseScene.packedVertices.end(),
        [](const auto& vertex) {
            return (vertex.flags & odai::importer::kImportedSceneMaterialFlagAlphaBlend) != 0;
        }), "cooked terrain preserves continuation coverage flags");
    std::filesystem::remove_all(root);
}

void testFuzAudioBounds() {
    using odai::importer::bethesda::fuzAudio;
    std::vector<std::uint8_t> bytes{'F','U','Z','E',1,0,0,0,2,0,0,0,0,0,
        'R','I','F','F',4,0,0,0,'X','W','M','A'};
    expectTrue(fuzAudio(bytes).size() == 12, "FUZ skips header and LIP payload");
    bytes[8] = 255;
    expectTrue(fuzAudio(bytes).empty(), "FUZ rejects out-of-bounds LIP length");
    bytes.resize(8);
    expectTrue(fuzAudio(bytes).empty(), "FUZ rejects truncated headers");
}

void testLandLayerOpacityReconstruction() {
    using namespace odai::importer::bethesda;

    FalloutLandTextureLayer empty;
    expectNear(sampleLandLayerOpacity(empty, 8.0f, 8.0f), 0.0f, 1e-6f,
               "empty VTXT reconstruction stays transparent");

    FalloutLandTextureLayer full;
    std::fill(std::begin(full.opacity), std::end(full.opacity), 1.0f);
    expectNear(sampleLandLayerOpacity(full, 7.25f, 11.75f), 1.0f, 1e-6f,
               "constant VTXT reconstruction stays fully opaque");

    FalloutLandTextureLayer spot;
    constexpr int kCentre = 8 * kLandQuadrantGridSize + 8;
    spot.opacity[kCentre] = 1.0f;
    const float centre = sampleLandLayerOpacity(spot, 8.0f, 8.0f);
    const float left = sampleLandLayerOpacity(spot, 8.0f, 7.0f);
    const float right = sampleLandLayerOpacity(spot, 8.0f, 9.0f);
    expectNear(centre, 1.0f, 1e-6f,
               "reconstruction keeps an isolated authored post dominant");
    expectTrue(left == 0.0f && left < centre && std::fabs(left - right) < 1e-6f,
               "reconstruction preserves neighbouring transparent posts");
    const float halfway = sampleLandLayerOpacity(spot, 8.0f, 8.5f);
    expectTrue(halfway > right && halfway < centre,
               "fractional reconstruction smoothly bridges adjacent posts");
    FalloutLandTextureLayer west, east;
    for (int r = 0; r < kLandQuadrantGridSize; ++r) {
        west.opacity[r * kLandQuadrantGridSize + 16] = 0.5f;
        east.opacity[r * kLandQuadrantGridSize] = 0.5f;
        west.opacity[r * kLandQuadrantGridSize + 15] = 1.0f;
    }
    expectNear(sampleLandLayerOpacity(west, 7.25f, 16.0f),
               sampleLandLayerOpacity(east, 7.25f, 0.0f), 1e-6f,
               "shared edge weights agree despite different interior paint");
    const float clamped = sampleLandLayerOpacity(spot, -100.0f, 100.0f);
    expectTrue(clamped >= 0.0f && clamped <= 1.0f,
               "out-of-range reconstruction coordinates clamp to a valid opacity");
}

void testVertexFadeTrianglePartitioning() {
    using namespace odai::importer::bethesda;

    NifShape shape;
    shape.alphaSemantic = NifAlphaSemantic::VertexFade;
    shape.alphaBlend = true;
    shape.triangleIndices = {0u, 1u, 2u, 2u, 1u, 3u};
    shape.colors.resize(4u * 4u, 1.0f);
    // Only the second triangle touches vertex 3, so only that triangle belongs
    // in the no-depth-write transition tail.
    shape.colors[(3u * 4u) + 3u] = 0.25f;
    std::vector<std::uint32_t> indices{99u};
    std::uint32_t opaque = 0u;
    std::uint32_t faded = 0u;
    appendPartitionedNifShapeIndices(shape, 10u, indices, opaque, faded);
    expectTrue(opaque == 3u && faded == 3u,
               "vertex-fade partition keeps opaque and faded triangle counts");
    expectTrue(indices == std::vector<std::uint32_t>({99u, 10u, 11u, 12u, 12u, 11u, 13u}),
               "vertex-fade partition preserves winding and appends the faded tail");

    shape.alphaSemantic = NifAlphaSemantic::ExplicitBlend;
    indices.clear();
    appendPartitionedNifShapeIndices(shape, 0u, indices, opaque, faded);
    expectTrue(opaque == 6u && faded == 0u && indices == shape.triangleIndices,
               "explicit transparency stays one material-controlled range");

    shape.alphaSemantic = NifAlphaSemantic::VertexFade;
    for (std::size_t alpha = 3u; alpha < shape.colors.size(); alpha += 4u) {
        shape.colors[alpha] = 0.5f;
    }
    indices.clear();
    appendPartitionedNifShapeIndices(shape, 0u, indices, opaque, faded);
    expectTrue(opaque == 0u && faded == 6u && indices == shape.triangleIndices,
               "fully faded geometry remains wholly in the blended tail");
}

void testNifShapeWindingRepairUsesAuthoredNormals() {
    using namespace odai::importer::bethesda;

    NifShape inverted;
    inverted.positions = {
        0.0f, 0.0f, 0.0f,
        1.0f, 0.0f, 0.0f,
        1.0f, 1.0f, 0.0f,
        0.0f, 1.0f, 0.0f,
    };
    inverted.normals = {
        0.0f, 0.0f, 1.0f,
        0.0f, 0.0f, 1.0f,
        0.0f, 0.0f, 1.0f,
        0.0f, 0.0f, 1.0f,
    };
    inverted.triangleIndices = {0u, 2u, 1u, 0u, 3u, 2u};
    expectTrue(repairNifShapeWindingFromNormals(inverted),
               "decisively inverted shape winding is repaired from authored normals");
    expectTrue(inverted.triangleIndices ==
                   std::vector<std::uint32_t>({0u, 1u, 2u, 0u, 2u, 3u}),
               "winding repair swaps exactly two indices per triangle");

    NifShape mixed = inverted;
    mixed.triangleIndices = {0u, 1u, 2u, 0u, 3u, 2u};
    expectTrue(!repairNifShapeWindingFromNormals(mixed),
               "mixed-facing open geometry is not guessed into one orientation");
}

void testBethesdaPlacementRotationConventions() {
    using namespace odai::importer;
    using namespace odai::importer::bethesda;

    FalloutPlacedReference reference;
    reference.position[0] = 10.0f;
    reference.position[1] = 20.0f;
    reference.position[2] = 30.0f;
    reference.rotationRadians[2] = 1.57079632679f;

    ImportedSceneInstance tes3;
    writeBethesdaPlacementTransform(tes3, reference, true);
    expectNear(tes3.transform[3], 10.0f, 1e-5f,
               "TES3 placement keeps engine X translation");
    expectNear(tes3.transform[7], 30.0f, 1e-5f,
               "TES3 placement maps Bethesda Z to engine height");
    expectNear(tes3.transform[11], -20.0f, 1e-5f,
               "TES3 placement maps Bethesda Y to negative engine Z");
    expectNear(tes3.transform[1], 1.0f, 1e-5f,
               "TES3 placement negates its authored positive Z rotation");
    expectNear(tes3.transform[8], 1.0f, 1e-5f,
               "TES3 placement points the rotated model toward positive engine Z");

    ImportedSceneInstance laterGeneration;
    writeBethesdaPlacementTransform(laterGeneration, reference, false);
    expectNear(laterGeneration.transform[1], 1.0f, 1e-5f,
               "TES4/TES5 placement uses clockwise authored angles");
    expectNear(laterGeneration.transform[8], 1.0f, 1e-5f,
               "TES4/TES5 clockwise Z rotation points toward positive engine Z");

    reference.rotationRadians[0] = 1.57079632679f;
    reference.rotationRadians[1] = 1.57079632679f;
    reference.rotationRadians[2] = 0.0f;
    writeBethesdaPlacementTransform(laterGeneration, reference, false);
    expectNear(laterGeneration.transform[4], 1.0f, 1e-5f,
               "compound REFR rotation preserves Bethesda Z-Y-X axis order");
    expectNear(laterGeneration.transform[8], 0.0f, 1e-5f,
               "compound REFR rotation negates each authored angle without transposing");
    expectNear(laterGeneration.transform[10], -1.0f, 1e-5f,
               "compound REFR rotation retains the expected handedness");

    // Guardian Stones MountainTrimSlab REFR 0xA0086. Expected basis from
    // Skyrim NiMatrix3::SetEulerAnglesXYZ, followed by (x,z,-y) conversion.
    reference.rotationRadians[0] = -0.2726625f;
    reference.rotationRadians[1] = -0.506658f;
    reference.rotationRadians[2] = 5.8981943f;
    reference.scale = 0.74f;
    ImportedSceneInstance skyrim;
    writeBethesdaPlacementTransform(skyrim, reference, false, true);
    const float expected[9] = {
        0.599672865f, -0.242994374f, 0.359090782f,
        -0.245671688f, 0.314567394f, 0.623131428f,
        -0.357264436f, -0.624180334f, 0.174244179f};
    for (int row = 0; row < 3; ++row)
        for (int col = 0; col < 3; ++col)
            expectNear(skyrim.transform[row * 4 + col], expected[row * 3 + col],
                       1e-5f, "Skyrim tilted rock matches authored NiMatrix3 basis");
}

void testOblivionSptImportIsBoundedAndDeterministic() {
    using namespace odai::importer::bethesda;

    std::vector<std::uint8_t> bytes;
    appendPod(bytes, std::uint32_t{1000u});
    appendPod(bytes, std::uint32_t{12u});
    const std::string magic = "__IdvSpt_02_";
    bytes.insert(bytes.end(), magic.begin(), magic.end());
    appendNulTerminated(bytes, "BeginBranchGeometry");
    appendNulTerminated(bytes, "BezierSpline");
    appendNulTerminated(bytes, "textures\\trees\\anvilbark.dds");
    appendNulTerminated(bytes, "EndBranchGeometry");
    const float wind[8] = {0.2f, 0.4f, 0.6f, 0.8f, 1.0f, 1.2f, 1.4f, 1.6f};
    OblivionSptTree tree;
    std::string error;
    expectTrue(
        parseOblivionSpt(
            bytes, "trees\\TreeAnvil.spt", "trees\\TreeAnvilLeaves.dds",
            0x12345678u, 240.0f, 420.0f, wind, tree, error),
        "retail-style SPT header and bounded tagged strings parse");
    expectTrue(tree.taggedSectionCount >= 2u && tree.splineTokenCount == 1u,
               "SPT parser inventories tagged sections and splines");
    expectTrue(tree.barkTexturePath.find("anvilbark.dds") != std::string::npos,
               "SPT parser resolves its bark texture reference");
    expectTrue(tree.barkTexturePath == "trees\\branches\\anvilbark.dds" &&
                   tree.leafTexturePath == "trees\\leaves\\treeanvilleaves.dds",
               "SPT and TREE paths select retail branch and leaf directories");
    OblivionSptTree leafless;
    expectTrue(parseOblivionSpt(bytes, "trees\\DeadBush.spt", "trees\\",
                   1u, 100.f, 150.f, wind, leafless, error) && leafless.leafTexturePath.empty(),
               "leafless TREE directory is not treated as a texture file");
    NifModel leaflessModel;
    expectTrue(buildOblivionSptModel(leafless, leaflessModel, error) &&
                   leaflessModel.shapes.size() == 3u,
               "leafless tree emits wood and billboards without an unresolved leaf material");
    auto exporterBytes = bytes;
    const std::string exporterMagic = "__IdvSpt_02_";
    exporterBytes.assign(exporterMagic.begin(), exporterMagic.end());
    appendNulTerminated(exporterBytes, "c:\\hope\\idv\\forsythia\\shrubboxwoodbark.dds");
    OblivionSptTree exporterTree;
    expectTrue(parseOblivionSpt(exporterBytes, "trees\\Forsythia.spt", "trees\\leaf.dds",
                   1u, 100.f, 150.f, wind, exporterTree, error) &&
                   exporterTree.barkTexturePath == "trees\\branches\\shrubboxwoodbark.dds",
               "SPT authoring drive path resolves by branch filename within Data");

    std::vector<std::uint8_t> tgaBytes(exporterMagic.begin(), exporterMagic.end());
    appendNulTerminated(tgaBytes, "C:\\Author\\Trees\\SyntheticBark_n.TGA");
    appendNulTerminated(tgaBytes, "C:\\Author\\Trees\\SyntheticBark.TGA");
    OblivionSptTree tgaTree;
    expectTrue(parseOblivionSpt(tgaBytes, "trees/synthetic.spt", "SyntheticLeaves.dds",
                   1u, 240.f, 420.f, wind, tgaTree, error) &&
                   tgaTree.barkTexturePath == "trees\\branches\\syntheticbark.dds",
               "SPT authoring TGA maps to shipped DDS and prefers albedo over normal");
    NifModel tgaModel;
    expectTrue(buildOblivionSptModel(tgaTree, tgaModel, error) &&
                   tgaModel.shapes.size() == 4 &&
                   tgaModel.shapes[0].sourceBlockType == "SPTBranchGeometry" &&
                   !tgaModel.shapes[0].triangleIndices.empty(),
               "TGA bark reference retains the opaque trunk alongside the leaves");

    {
        using namespace odai::importer;
        const auto root = std::filesystem::temp_directory_path() / "odai-spt-material-contract";
        std::filesystem::remove_all(root);
        tes3_texture_fixture::write(root / "trees/synthetic.spt", tgaBytes);
        for (const auto path : {"textures/trees/branches/syntheticbark.dds",
                                "textures/trees/branches/syntheticbark_n.dds",
                                "textures/trees/leaves/syntheticleaves.dds",
                                "textures/trees/billboards/synthetic.dds"})
            tes3_texture_fixture::write(root / path, tes3_texture_fixture::bc1Dds(4));
        FalloutAssetSource assets;
        expectTrue(assets.open(root), "synthetic tree assets open");
        FalloutWorldTables tables;
        tables.staticModelPaths.emplace(1, "trees/synthetic.spt");
        FalloutStaticRecord record;
        record.formId = 1;
        record.treeLeafTexturePath = "SyntheticLeaves.dds";
        record.treeBillboardWidth = 240;
        record.treeBillboardHeight = 420;
        tables.treesByFormId.emplace(1, record);
        FalloutCellRecord cell;
        FalloutPlacedReference ref;
        ref.formId = 2; ref.baseFormId = 1; ref.scale = 1;
        cell.references.push_back(ref);
        CellSceneBuilder builder(assets, tables);
        builder.addCellStatics(cell);
        ImportedScene scene;
        builder.finish(scene);
        buildImportedScenePackedRenderData(scene);
        bool sawBillboard = false, sawWood = false;
        for (const auto& vertex : scene.packedVertices) {
            sawBillboard |= (vertex.flags & kImportedSceneMaterialFlagTreeLod) != 0;
            sawWood |= (vertex.flags & kImportedSceneMaterialFlagAlphaTest) == 0;
        }
        expectTrue(sawBillboard && sawWood,
                   "SPT assembly preserves opaque wood and billboard lighting marker");
        bool sawNormal = false;
        for (const auto& vertex : scene.packedVertices) {
            if ((vertex.flags & kImportedSceneMaterialFlagAlphaTest) == 0) {
                const auto normal = vertex.layerTextureIndex[0];
                if (normal < scene.textures.size()) {
                    expectTrue(scene.textures[normal].format == TextureFormat::BC1Linear,
                               "tree normal is sampled as linear data");
                    sawNormal = true;
                }
            }
        }
        expectTrue(sawNormal, "SPT bark companion normal reaches packed material data");
        expectTrue(scene.collisionTriangles.size() == 20u,
                   "SPT collision contains only the trunk, never leaves or LOD cards");
        for (const auto& triangle : scene.collisionTriangles)
            expectTrue(triangle.sourceReferenceFormId == 2,
                       "SPT trunk collision retains placed reference provenance");
        tables.oblivionTreeBillboardPreview = true;
        std::filesystem::remove(root / "trees/synthetic.spt"); // no procedural decode is implied
        cell.references[0].scale = 2;
        cell.references[0].position[0] = 10;
        CellSceneBuilder preview(assets, tables);
        preview.addCellStatics(cell);
        ImportedScene previewScene;
        preview.finish(previewScene);
        buildImportedScenePackedRenderData(previewScene);
        expectTrue(previewScene.collisionTriangles.empty(),
                   "billboard-only tree preview creates no collision walls");
        expectTrue(previewScene.instances.size() == 1 && !previewScene.packedVertices.empty(),
                   "explicit billboard preview renders without pretending to decode SPT");
        expectTrue(previewScene.instances[0].sourceId == scene.instances[0].sourceId &&
                   previewScene.instances[0].sourceReferenceFormId == 2,
                   "billboard preview retains placed reference provenance");
        ImportedSceneInstance expected;
        writeBethesdaPlacementTransform(expected, cell.references[0], false);
        for (unsigned i=0;i<12;++i) expectNear(previewScene.instances[0].transform[i], expected.transform[i], 1e-6f,
                   "billboard preview preserves authored placement and scale");
        for (const auto& v : previewScene.packedVertices)
            expectTrue((v.flags & kImportedSceneMaterialFlagTreeLod) != 0 &&
                       (v.flags & kImportedSceneMaterialFlagAlphaTest) != 0,
                       "all preview geometry uses billboard cutout material");
        std::filesystem::remove(root / "textures/trees/billboards/synthetic.dds");
        CellSceneBuilder missingTexture(assets, tables);
        missingTexture.addCellStatics(cell);
        ImportedScene rejected;
        missingTexture.finish(rejected);
        expectTrue(rejected.instances.empty() && !missingTexture.stats().textureFailures.empty(),
                   "missing preview texture is diagnosed and never replaced with untextured geometry");
        std::filesystem::remove_all(root);
    }

    NifModel billboard;
    expectTrue(buildOblivionTreeBillboard("trees/Test.spt",240,420,billboard,error), "billboard metadata builds");
    expectTrue(billboard.shapes.size()==1 && billboard.shapes[0].triangleIndices.size()==12 &&
               billboard.shapes[0].vegetationLod==0 && billboard.collisionTriangles.empty(), "bounded preview geometry without collision");
    for (auto w:billboard.shapes[0].windWeights) expectTrue(w==0, "preview does not invent animated wind");
    for(std::size_t i=2;i<billboard.shapes[0].positions.size();i+=3)
        expectTrue(billboard.shapes[0].positions[i]==0 || billboard.shapes[0].positions[i]==420,
                   "billboard starts at reference origin and retains BNAM height");
    expectTrue(!buildOblivionTreeBillboard("tree.spt",0,420,billboard,error), "missing dimensions rejected");
    expectTrue(!buildOblivionTreeBillboard("tree.spt",240,std::numeric_limits<float>::infinity(),billboard,error), "nonfinite dimensions rejected");
    expectTrue(!buildOblivionTreeBillboard("tree.nif",240,420,billboard,error), "non-SPT preview rejected");

    auto missingBark = tree;
    missingBark.barkTexturePath.clear();
    NifModel completeFallback;
    expectTrue(buildOblivionSptModel(missingBark, completeFallback, error) &&
                   completeFallback.shapes.size() == 3u &&
                   completeFallback.shapes[0].vegetationLod == 1u &&
                   completeFallback.shapes[0].diffuseTexturePath == tree.billboardTexturePath,
               "missing bark retains a complete near silhouette instead of floating leaves");

    NifModel first;
    NifModel second;
    expectTrue(buildOblivionSptModel(tree, first, error),
               "parsed SPT generates imported-scene geometry");
    expectTrue(buildOblivionSptModel(tree, second, error),
               "the same SPT seed generates a second model");
    expectTrue(first.shapes.size() == 4u && second.shapes.size() == 4u,
               "SPT geometry contains high, reduced, and billboard LOD parts");
    expectTrue(first.shapes[0].positions == second.shapes[0].positions &&
                   first.shapes[1].windPhases == second.shapes[1].windPhases,
               "SPT generation and wind phase are deterministic for SNAM seed");
    expectTrue(first.shapes[0].vegetationLod == 1u &&
                   first.shapes[1].vegetationLod == 1u &&
                   first.shapes[2].vegetationLod == 2u &&
                   first.shapes[3].vegetationLod == 3u,
               "SPT parts carry the three renderer LOD tags");
    expectTrue(!first.shapes[0].alphaTest && !first.shapes[0].alphaBlend &&
                   first.shapes[0].alphaSemantic == NifAlphaSemantic::Opaque,
               "wood stays opaque independently of leaf cutout alpha");
    expectTrue(first.shapes[1].alphaTest && first.shapes[1].twoSided &&
                   first.shapes[3].alphaTest && first.shapes[3].twoSided &&
                   first.shapes[2].diffuseTexturePath == tree.billboardTexturePath,
               "volumetric leaves and retail billboard LOD use two-sided alpha cutouts");
    expectTrue(first.shapes[1].windWeights.size() ==
                   first.shapes[1].positions.size() / 3u,
               "retail billboard vertices carry wind weights");

    // Across seeds, the approximate crown must cover its upper sectors and
    // remain visible from below without adding cards or changing source IDs.
    for (unsigned seed = 0; seed < 32; ++seed) {
        auto seeded = tree;
        seeded.seed = seed;
        seeded.sourcePath = seed % 2 ? "synthetic_pine.spt" : "synthetic_oak.spt";
        NifModel canopy;
        expectTrue(buildOblivionSptModel(seeded, canopy, error), "seeded crown builds");
        const auto& leaves = canopy.shapes[1];
        expectTrue(leaves.triangleIndices.size() == 384u * 3u,
                   "canopy repair retains the existing triangle budget");
        bool upperQuadrants[4] = {};
        unsigned overheadCards = 0;
        for (std::size_t card = 0; card < leaves.positions.size() / 12u; ++card) {
            float center[3] = {};
            for (unsigned corner = 0; corner < 4; ++corner)
                for (unsigned axis = 0; axis < 3; ++axis)
                    center[axis] += leaves.positions[card*12u+corner*3u+axis] * 0.25f;
            overheadCards += std::abs(leaves.normals[card*12u+2]) > 0.95f;
            if (center[2] > seeded.billboardHeight * 0.86f)
                upperQuadrants[(center[0] >= 0 ? 1 : 0) + (center[1] >= 0 ? 2 : 0)] = true;
        }
        expectTrue(overheadCards == 64, "each crown cluster has coverage from above/below");
        expectTrue(std::all_of(std::begin(upperQuadrants), std::end(upperQuadrants),
                              [](bool occupied) { return occupied; }),
                   "all upper crown quadrants retain leaf clusters across seeds");
    }

    // Leaf and billboard normals must agree with their triangle winding,
    // including tilted cards; otherwise two-sided lighting flips the wrong side.
    for (std::size_t shapeIndex = 1; shapeIndex < first.shapes.size(); ++shapeIndex) {
        const auto& shape = first.shapes[shapeIndex];
        for (std::size_t t = 0; t < shape.triangleIndices.size(); t += 3) {
            const auto a = shape.triangleIndices[t] * 3u;
            const auto b = shape.triangleIndices[t + 1] * 3u;
            const auto c = shape.triangleIndices[t + 2] * 3u;
            float ab[3], ac[3];
            for (int axis = 0; axis < 3; ++axis) {
                ab[axis] = shape.positions[b + axis] - shape.positions[a + axis];
                ac[axis] = shape.positions[c + axis] - shape.positions[a + axis];
            }
            const float dot =
                (ab[1]*ac[2] - ab[2]*ac[1]) * shape.normals[a] +
                (ab[2]*ac[0] - ab[0]*ac[2]) * shape.normals[a+1] +
                (ab[0]*ac[1] - ab[1]*ac[0]) * shape.normals[a+2];
            expectTrue(dot > 0, "vegetation card normals agree with emitted winding");
        }
    }

    bytes[8] = 'X';
    expectTrue(!parseOblivionSpt(
                   bytes, "trees\\broken.spt", "trees\\leaf.dds", 1u,
                   100.0f, 200.0f, wind, tree, error) &&
                   error.find("header") != std::string::npos,
               "malformed SPT header produces an actionable diagnostic");
}

void testSkyrimObjectLodHandoff() {
    using namespace odai::importer;
    ImportedScene source;
    ImportedSceneMesh mesh;
    mesh.name = "lod4_4_-12";
    for (int cell = 0; cell < 2; ++cell) {
        for (int v = 0; v < 3; ++v) {
            ImportedSceneVertex vertex;
            vertex.position[0] = (4 + cell) * 4096.0f + 100.0f + (v == 1 ? 10.0f : 0.0f);
            vertex.position[1] = -12 * 4096.0f + 100.0f + (v == 2 ? 10.0f : 0.0f);
            vertex.position[2] = 12000.0f;
            mesh.indices.push_back(static_cast<std::uint32_t>(mesh.vertices.size()));
            mesh.vertices.push_back(vertex);
        }
    }
    ImportedSceneMeshPart part;
    part.indexCount = 6; part.textureIndex = 7;
    mesh.parts.push_back(part);
    source.meshes.push_back(mesh);
    mesh.name += "_largeref";
    source.meshes.push_back(mesh);
    for (int n = 0; n < 2; ++n) {
        ImportedSceneInstance instance; instance.meshIndex = n;
        instance.transform[0] = instance.transform[5] = instance.transform[10] = instance.transform[15] = 1;
        source.instances.push_back(instance);
    }
    bethesda::SkyrimLodHandoff h;
    h.tileX = 4; h.tileZ = -12; h.dropRegular = true;
    auto regular = source;
    bethesda::applySkyrimLodHandoff(regular,h);
    expectTrue(regular.instances.size() == 1 && regular.instances[0].meshIndex == 1,
        "near tile handoff retains authored large references");
    h.dropAll = true;
    auto complete = source;
    bethesda::applySkyrimLodHandoff(complete,h);
    expectTrue(complete.instances.empty() && complete.packedIndices.empty(),
        "complete tile handoff publishes no stale packed geometry");
    h.dropAll = false; h.clipResident = true; h.residentMask = 1;
    auto partial = source;
    bethesda::applySkyrimLodHandoff(partial,h);
    expectTrue(partial.instances.size() == 2 && partial.meshes[0].indices.size() == 3 &&
        partial.meshes[1].indices.size() == 3 && partial.meshes[0].parts[0].textureIndex == 7,
        "partial city clips only resident cell footprints including large references");
    auto crossing = source;
    crossing.meshes[0].indices.insert(crossing.meshes[0].indices.end(), {0, 1, 3});
    crossing.meshes[0].parts[0].indexCount += 3;
    bethesda::applySkyrimLodHandoff(crossing, h);
    expectTrue(crossing.meshes[0].indices.size() == 9,
        "connected rock crossing a residency boundary retains its whole silhouette");
    h.residentMask = 0;
    auto evicted = source;
    bethesda::applySkyrimLodHandoff(evicted,h);
    expectTrue(evicted.meshes[0].indices.size() == 6,
        "evicted detail restores original proxy coverage");
}

void testSkyrimTreeLodParsingIsBounded() {
    using namespace odai::importer::bethesda;

    std::vector<std::uint8_t> list;
    appendPod(list, std::uint32_t{1u});
    appendPod(list, std::uint32_t{7u});
    appendPod(list, 566.0f);
    appendPod(list, 1521.0f);
    appendPod(list, 0.10f);
    appendPod(list, 0.20f);
    appendPod(list, 0.30f);
    appendPod(list, 0.60f);
    appendPod(list, 0.0f);
    std::vector<SkyrimTreeLodType> types;
    std::string error;
    expectTrue(parseSkyrimTreeLodList(list, types, error) && types.size() == 1u,
               "Skyrim LST parses bounded tree dimensions and atlas UVs");
    expectTrue(types[0].index == 7u && types[0].width == 566.0f &&
                   types[0].uvMax[1] == 0.60f,
               "Skyrim LST preserves the authored type index and atlas rectangle");

    std::vector<std::uint8_t> tile;
    appendPod(tile, std::uint32_t{1u});
    appendPod(tile, std::uint32_t{7u});
    appendPod(tile, std::uint32_t{1u});
    appendPod(tile, 65536.0f);
    appendPod(tile, -61440.0f);
    appendPod(tile, 812.0f);
    appendPod(tile, 1.25f);
    appendPod(tile, 0.9f);
    appendPod(tile, std::uint32_t{0x12345678u});
    appendPod(tile, std::uint32_t{1u});
    appendPod(tile, 0.0f);
    std::vector<SkyrimTreeLodInstance> trees;
    expectTrue(parseSkyrimTreeLodTile(tile, trees, error) && trees.size() == 1u,
               "Skyrim BTT parses a retail-sized grouped tree instance");
    expectTrue(trees[0].typeIndex == 7u && trees[0].referenceId == 0x12345678u &&
                   trees[0].position[1] == -61440.0f,
               "Skyrim BTT retains type, reference identity, and world transform");

    // Synthetic atlas and BTT exercise the actual imported -> packed path.
    // Keep the complete mip chain; no game assets enter the test fixture.
    std::vector<std::uint8_t> atlas(448u, 0xffu);
    std::fill_n(atlas.begin(), 128u, 0u);
    const auto word = [&](std::size_t offset, std::uint32_t value) {
        std::memcpy(atlas.data() + offset, &value, sizeof(value));
    };
    word(0, 0x20534444u); word(4, 124u); word(12, 8u); word(16, 8u);
    word(28, 2u); word(76, 32u); word(80, 0x41u); word(88, 32u);
    word(92, 0xffu); word(96, 0xff00u); word(100, 0xff0000u); word(104, 0xff000000u);
    odai::importer::ImportedScene lodScene;
    SkyrimTreeLodStats lodStats;
    const auto meshResolver = [&](const std::string& path, std::vector<std::uint8_t>& bytes) {
        bytes = path.ends_with(".lst") ? list : tile;
        return true;
    };
    const auto textureResolver = [&](const std::string&, std::vector<std::uint8_t>& bytes) {
        bytes = atlas;
        return true;
    };
    expectTrue(appendSkyrimTreeLod(meshResolver, textureResolver, "Tamriel",
        16, -16, 16, -16, {}, lodScene, lodStats, error), "synthetic tree LOD builds");
    expectTrue(lodStats.instances == 1u && lodStats.triangles == 4u &&
        lodScene.meshes[0].vertices.size() == 8u, "retail tree LOD uses two crossed planes");
    expectTrue(lodScene.textures[0].width == 8u && lodScene.textures[0].mipLevelCount == 2u,
        "tree LOD retains authored atlas resolution and mips");
    expectTrue(lodScene.textures[0].format == odai::importer::TextureFormat::RGBA8Srgb,
        "legacy RGBA tree atlas is sampled as authored color, not linear data");
    const auto& lodVertices = lodScene.meshes[0].vertices;
    const float cardDot = lodVertices[0].normal[0] * lodVertices[4].normal[0] +
        lodVertices[0].normal[2] * lodVertices[4].normal[2];
    expectTrue(std::abs(cardDot) < 1e-5f, "tree cards intersect at ninety degrees");
    odai::importer::buildImportedScenePackedRenderData(lodScene);
    expectTrue(!lodScene.packedVertices.empty() &&
        (lodScene.packedVertices[0].flags & odai::importer::kImportedSceneMaterialFlagTreeLod) != 0u,
        "tree atlas lighting identity survives runtime packing");
    expectTrue((lodScene.packedVertices[0].flags & odai::importer::kImportedSceneMaterialFlagFoliageWind) == 0u,
        "distant cards do not invent whole-crown wind deformation");
    const auto lodPath = std::filesystem::temp_directory_path() / "odai_synthetic_tree_lod.scene";
    expectTrue(odai::importer::saveImportedScene(lodScene, lodPath), "tree LOD cooks");
    odai::importer::ImportedScene reloadedLod;
    expectTrue(odai::importer::loadImportedSceneRuntime(lodPath, reloadedLod) &&
        !reloadedLod.packedVertices.empty() &&
        (reloadedLod.packedVertices[0].flags & odai::importer::kImportedSceneMaterialFlagTreeLod) != 0u &&
        reloadedLod.textures[0].format == odai::importer::TextureFormat::RGBA8Srgb,
        "cooked runtime reload retains tree lighting and atlas color space");
    std::filesystem::remove(lodPath);

    // Keep the camera/tile fixed while detail arrives and is later evicted.
    // A residency refresh must remove and restore exactly the owning tree.
    for (const bool resident : {false, true, false}) {
        odai::importer::ImportedScene refreshed;
        SkyrimTreeLodStats refreshedStats;
        const auto detail = [resident](std::int32_t x, std::int32_t z) {
            return resident && x == 16 && z == -15;
        };
        expectTrue(appendSkyrimTreeLod(meshResolver, textureResolver, "Tamriel",
            16, -16, 16, -16, detail, refreshed, refreshedStats, error),
            "tree LOD refresh supports late detail arrival and eviction");
        expectTrue(refreshedStats.instances == (resident ? 0u : 1u) &&
            refreshedStats.instancesTrimmed == (resident ? 1u : 0u),
            "fixed-camera tree handoff follows current detail residency");
    }

    tile.pop_back();
    expectTrue(!parseSkyrimTreeLodTile(tile, trees, error) &&
                   error.find("instance count") != std::string::npos,
               "a truncated Skyrim BTT fails with an actionable bounded-count diagnostic");
    list[16] = 0xffu;  // corrupt the first U coordinate into a non-finite value
    list[17] = 0xffu;
    list[18] = 0xffu;
    list[19] = 0x7fu;
    expectTrue(!parseSkyrimTreeLodList(list, types, error) &&
                   error.find("atlas coordinates") != std::string::npos,
               "non-finite Skyrim tree atlas data is rejected explicitly");
}

void testTextureSetSlotsAndOverrides() {
    using namespace odai::importer::bethesda;
    const auto dir=std::filesystem::temp_directory_path()/"odai-txst-coverage-test";
    std::filesystem::create_directories(dir);
    const auto write=[&](const char* name,const auto& bytes) {
        std::ofstream file(dir/name,std::ios::binary);
        file.write(reinterpret_cast<const char*>(bytes.data()),bytes.size());
    };
    auto base=buildTes4Record({},EsmPluginFormat::kFallout3);
    auto body=buildSubrecord("TX00",stringPayload("landscape/base.dds"));
    auto normal=buildSubrecord("TX01",stringPayload("landscape/base_n.dds"));
    body.insert(body.end(),normal.begin(),normal.end());
    for (int slot = 2; slot < 8; ++slot) {
        const auto channel = buildSubrecord(("TX0" + std::to_string(slot)).c_str(),
            stringPayload("landscape/channel" + std::to_string(slot) + ".dds"));
        body.insert(body.end(), channel.begin(), channel.end());
    }
    const auto authoredFlags = buildSubrecord("DNAM", {5u, 0u});
    body.insert(body.end(), authoredFlags.begin(), authoredFlags.end());
    auto group=buildGroup("TXST",0,buildRecord("TXST",0x100,0,body));
    base.insert(base.end(),group.begin(),group.end());
    std::vector<std::uint8_t> link;
    appendPod(link,std::uint32_t(0x100));
    auto landBody = buildSubrecord("TNAM",link);
    const auto exponent = buildSubrecord("SNAM", {64u});
    landBody.insert(landBody.end(), exponent.begin(), exponent.end());
    group=buildGroup("LTEX",0,buildRecord("LTEX",0x200,0,landBody));
    base.insert(base.end(),group.begin(),group.end());
    write("Base.esm",base);
    auto patch=buildTes4Record({"Base.esm"},EsmPluginFormat::kFallout3);
    body=buildSubrecord("TX00",stringPayload("landscape/override.dds"));
    normal=buildSubrecord("TX01",stringPayload("landscape/override_n.dds"));
    body.insert(body.end(),normal.begin(),normal.end());
    group=buildGroup("TXST",0,buildRecord("TXST",0x100,0,body));
    patch.insert(patch.end(),group.begin(),group.end());
    write("Patch.esp",patch);
    std::string error;
    FalloutWorldTables tables;
    expectTrue(buildFalloutWorldTables(dir/"Base.esm",tables,error),"TXST single-plugin tables load");
    expectTrue(tables.landTextureSlots.at(0x200)[1]=="landscape/base_n.dds",
               "LTEX retains the authored normal texture slot");
    for (int slot = 2; slot < 8; ++slot)
        expectTrue(tables.landTextureSlots.at(0x200)[slot] ==
                   "landscape/channel" + std::to_string(slot) + ".dds",
                   "all authored TXST channels survive LTEX resolution");
    expectTrue(tables.textureSetFlags.at(0x100) == 5u && tables.landSurfaceProperties.at(0x200) == 0x8040u,
               "Authored TXST flags and LTEX byte exponent survive source parsing");
    FalloutLoadOrder order;
    expectTrue(order.open(dir,{"Patch.esp"},error),"TXST override load order opens");
    expectTrue(buildFalloutWorldTables(order,tables,error),"TXST override tables merge");
    expectTrue(tables.landTexturePaths.at(0x200)=="landscape/override.dds" &&
               tables.landTextureSlots.at(0x200)[1]=="landscape/override_n.dds",
               "TXST-only overrides update LTEX diffuse and normal without repeating LTEX");
    for (int slot = 2; slot < 8; ++slot)
        expectTrue(tables.landTextureSlots.at(0x200)[slot].empty(),
                   "omitted channels in the winning TXST do not inherit");

    expectTrue(tables.textureSetFlags.at(0x100) == 0u, "TXST-only override clears omitted flags");
    const auto checkOverride = [&](const char* type, std::uint32_t id,
                                    std::uint32_t flags, const auto& payload) {
        auto bytes = buildTes4Record({"Base.esm"}, EsmPluginFormat::kFallout3);
        const auto records = buildGroup(type, 0, buildRecord(type, id, flags, payload));
        bytes.insert(bytes.end(), records.begin(), records.end());
        write("Removal.esp", bytes);
        FalloutLoadOrder removal;
        expectTrue(removal.open(dir, {"Removal.esp"}, error), "terrain removal order opens");
        expectTrue(buildFalloutWorldTables(removal, tables, error), "terrain removal tables build");
        expectTrue(tables.landTexturePaths.at(0x200).empty(),
                   "removed or unresolved winning terrain material has no stale diffuse");
        for (const auto& slot : tables.landTextureSlots.at(0x200))
            expectTrue(slot.empty(), "removed terrain material has no stale texture channels");
    };
    checkOverride("LTEX", 0x200, 0, std::vector<std::uint8_t>{}); // removed TNAM
    std::vector<std::uint8_t> missing;
    appendPod(missing, std::uint32_t(0x999));
    checkOverride("LTEX", 0x200, 0, buildSubrecord("TNAM", missing));
    checkOverride("LTEX", 0x200, 0x20, buildSubrecord("TNAM", link));
    checkOverride("TXST", 0x100, 0x20, body);
    checkOverride("TXST", 0x100, 0, buildSubrecord("TX00", {}));

    // Repeated records in one file must have the same whole-record semantics.
    auto repeated = base;
    group = buildGroup("TXST", 0, buildRecord("TXST", 0x100, 0,
        buildSubrecord("TX00", stringPayload("landscape/last.dds"))));
    repeated.insert(repeated.end(), group.begin(), group.end());
    write("Repeated.esm", repeated);
    expectTrue(buildFalloutWorldTables(dir/"Repeated.esm", tables, error),
               "repeated TXST fixture loads");
    expectTrue(tables.landTexturePaths.at(0x200) == "landscape/last.dds" &&
               tables.landTextureSlots.at(0x200)[1].empty(),
               "last TXST record clears earlier normal slots within one file");
    std::filesystem::remove_all(dir);
}

void testSkyrimGrassPipeline() {
    using namespace odai::importer::bethesda;
    const auto path = std::filesystem::temp_directory_path() / "odai-grass-fixture.esm";
    auto bytes = buildTes4Record({}, EsmPluginFormat::kFallout3);
    auto grassBody = buildSubrecord("MODL", stringPayload("landscape\\grass\\fixture.nif"));
    std::vector<std::uint8_t> data(32u, 0u);
    data[0] = 100; data[2] = 45; data[4] = 12; data[28] = 2;
    auto sub = buildSubrecord("DATA", data);
    grassBody.insert(grassBody.end(), sub.begin(), sub.end());
    auto group = buildGroup("GRAS", 0, buildRecord("GRAS", 0x123, 0, grassBody));
    bytes.insert(bytes.end(), group.begin(), group.end());
    group = buildGroup("GRAS", 0, buildRecord("GRAS", 0x124, 0,
        buildSubrecord("DATA", std::vector<std::uint8_t>(16u))));
    bytes.insert(bytes.end(), group.begin(), group.end());
    group = buildGroup("GRAS", 0, buildRecord("GRAS", 0x125, 0x20, grassBody));
    bytes.insert(bytes.end(), group.begin(), group.end());
    std::vector<std::uint8_t> id;
    appendPod(id, std::uint32_t(0x123));
    group = buildGroup("LTEX", 0, buildRecord("LTEX", 0x456, 0, buildSubrecord("GNAM", id)));
    bytes.insert(bytes.end(), group.begin(), group.end());
    {
        std::ofstream output(path, std::ios::binary);
        output.write(reinterpret_cast<const char*>(bytes.data()), bytes.size());
    }
    FalloutWorldTables tables;
    std::string error;
    expectTrue(buildFalloutWorldTables(path, tables, error), "grass fixture world tables load");
    std::filesystem::remove(path);
    expectTrue(tables.grasses.size()==3 && tables.landGrass.at(0x456)==std::vector<std::uint32_t>{0x123},
               "GRAS top-level group and LTEX GNAM association reach world tables");
    expectTrue(!tables.grasses.at(0x124).valid && tables.grasses.at(0x125).deleted,
               "truncated GRAS DATA and deleted records remain unusable tombstones");
    auto& grass = tables.grasses.at(0x123);
    expectTrue(grass.valid && grass.waterDistance==12 && grass.maxSlope==45 && grass.flags==2,
               "GRAS DATA preserves density, slope, water and scaling fields");
    FalloutCellRecord cell{};
    cell.gridX=-1; cell.gridZ=-2; cell.hasGridCoords=true;
    cell.land=std::make_unique<FalloutLandRecord>();
    cell.land->hasHeights=true;
    cell.land->heights.assign(kLandVertexCount, 100.0f);
    for (auto& texture : cell.land->quadrantBaseTextureFormId) texture=0x456;
    expectTrue(scatterSkyrimGrass(cell,tables).empty(), "grass generation is Skyrim-only");
    tables.skyrim=true;
    tables.worldspaceDefaultsByFormId[0].noGrass=true;
    expectTrue(scatterSkyrimGrass(cell,tables).empty(), "worldspace No Grass suppresses placement");
    tables.worldspaceDefaultsByFormId.clear();
    const auto first=scatterSkyrimGrass(cell,tables);
    const auto second=scatterSkyrimGrass(cell,tables);
    expectTrue(first.size()==4096 && second.size()==first.size(), "density 100 fills the bounded candidate grid");
    for (std::size_t i=0; i<first.size(); ++i) {
        expectTrue(first[i].position[0]==second[i].position[0] && first[i].position[1]==second[i].position[1] &&
                   first[i].rotationRadians[2]==second[i].rotationRadians[2], "grass scatter is deterministic");
        expectTrue(first[i].position[0]>=-4096 && first[i].position[0]<0 &&
                   first[i].position[1]>=-8192 && first[i].position[1]<-4096 &&
                   first[i].position[2]==100 && first[i].formId==0,
                   "grass roots stay in their negative-coordinate cell without gameplay IDs");
    }
    FalloutLandTextureLayer road{};
    road.textureFormId=0x999;
    for (float& value : road.opacity) value=1;
    cell.land->textureLayers.push_back(road);
    expectTrue(scatterSkyrimGrass(cell,tables).size()==3072, "opaque grassless road suppresses underlying grass");
    cell.land->textureLayers.clear();
    cell.gridX=0;
    for (const auto& root : scatterSkyrimGrass(cell,tables)) {
        expectTrue(root.position[0]>=0 && root.position[0]<4096,
                   "adjacent cell owns a disjoint half-open root domain");
    }
    cell.gridX=-1;
    grass.valid=false;
    expectTrue(scatterSkyrimGrass(cell,tables).empty(), "invalid grass emits no roots");
    grass.valid=true;
    grass.density=0;
    expectTrue(scatterSkyrimGrass(cell,tables).empty(), "zero density emits no roots");
    grass.density=100; grass.deleted=true;
    expectTrue(scatterSkyrimGrass(cell,tables).empty(), "deleted grass emits no roots");
    grass.deleted=false;
    cell.hasWater=true; cell.waterHeight=95;
    expectTrue(scatterSkyrimGrass(cell,tables).empty(), "above-water minimum excludes shoreline roots");
    cell.waterHeight=0;
    expectTrue(scatterSkyrimGrass(cell,tables).size()==4096, "dry ground satisfies water clearance");
    cell.isInterior=true;
    expectTrue(scatterSkyrimGrass(cell,tables).empty(), "interiors do not generate grass");
    cell.isInterior=false;
    cell.hasWater=false;
    grass.flags |= 4u;
    for (int y=0;y<33;++y) for(int x=0;x<33;++x) cell.land->heights[y*33+x]=float(x)*32;
    const auto sloped=scatterSkyrimGrass(cell,tables);
    expectTrue(sloped.size()==4096, "gentle slope remains eligible");
    for (const auto& root : sloped) {
        odai::importer::ImportedSceneInstance instance;
        writeBethesdaPlacementTransform(instance,root,false,true);
        const float length=std::sqrt(1.0f+0.25f*0.25f);
        expectTrue(std::abs(instance.transform[2]+0.25f/length)<1e-5f &&
                   std::abs(instance.transform[6]-1.0f/length)<1e-5f &&
                   std::abs(instance.transform[10])<1e-5f,
                   "fit-to-slope aligns local Z with the LAND normal at every yaw");
    }
    for (int y=0;y<33;++y) for(int x=0;x<33;++x) cell.land->heights[y*33+x]=float(x)*256;
    expectTrue(scatterSkyrimGrass(cell,tables).empty(), "steep terrain fails authored slope maximum");
    for (std::uint32_t mode=0;mode<8;++mode) {
        grass.waterMode=mode;
        const bool above[]={true,false,false,false,true,false,false,true};
        const bool below[]={false,false,true,false,true,false,true,false};
        expectTrue(grassWaterAllowed(grass,20)==above[mode] && grassWaterAllowed(grass,-20)==below[mode],
                   "all eight water placement modes preserve their sidedness");
    }

    if (const char* installed = std::getenv("ODAI_GRASS_TEST_DATA")) {
        const std::filesystem::path directory(installed);
        FalloutWorldTables retail;
        expectTrue(buildFalloutWorldTables(directory / "Skyrim.esm", retail, error),
                   "installed Skyrim grass tables load");
        const auto tamriel = retail.worldspaceFormIdsByEditorId.at("tamriel");
        FalloutExtractFilter filter{};
        filter.wantWorldspace = [tamriel](auto id) { return id==tamriel; };
        filter.wantCellContents = [](const auto& c) {
            return c.gridX>=4 && c.gridX<=5 && c.gridZ>=-11 && c.gridZ<=-10;
        };
        FalloutSceneData sceneData;
        expectTrue(extractFalloutScene(directory / "Skyrim.esm", filter, sceneData, error),
                   "installed Riverwood LAND extracts");
        FalloutAssetSource assets;
        expectTrue(assets.open(directory), "installed grass assets open");
        std::size_t total=0;
        for (auto& c : sceneData.cells) {
            if (!c.land) continue;
            const auto roots=scatterSkyrimGrass(c,retail);
            if (roots.empty()) continue;
            auto authoredReferences=std::move(c.references);
            CellSceneBuilder builder(assets,retail);
            builder.addCell(c);
            odai::importer::ImportedScene built;
            builder.finish(built);
            const auto placed=builder.stats().grassInstances;
            expectTrue(placed==roots.size(), "every accepted retail root builds original NIF geometry");
            expectTrue(built.collisionTriangles.empty(), "generated grass adds no physics collision");
            std::size_t marked=0;
            for (const auto& v : built.packedVertices) if ((v.flags & odai::importer::kImportedSceneMaterialFlagGrass)!=0) ++marked;
            expectTrue(marked>0, "retail grass reaches packed render vertices");
            expectTrue(builder.stats().unresolvedTexturePaths.empty(), "retail grass textures resolve");
            const auto scenePath=std::filesystem::temp_directory_path()/"odai-grass-scene.bin";
            expectTrue(odai::importer::saveImportedScene(built,scenePath), "grass cooked scene saves");
            odai::importer::ImportedScene loaded;
            expectTrue(odai::importer::loadImportedScene(scenePath,loaded), "grass cooked scene loads");
            std::filesystem::remove(scenePath);
            std::size_t reloaded=0;
            for (const auto& v : loaded.packedVertices)
                if ((v.flags & odai::importer::kImportedSceneMaterialFlagGrass)!=0) ++reloaded;
            expectTrue(reloaded==marked, "grass material flag survives existing scene serialization");
            c.references=std::move(authoredReferences);
            CellSceneBuilder occupied(assets,retail);
            occupied.addCell(c);
            expectTrue(occupied.stats().grassInstances<=placed, "placed geometry can only exclude roots");
            total+=placed;
            std::cout << "[grass retail] cell=" << c.gridX << ',' << c.gridZ << " roots=" << placed
                      << " grassVertices=" << marked << " models=" << built.meshes.size()-1
                      << " afterCollision=" << occupied.stats().grassInstances << '\n';
        }
        expectTrue(total>0, "Riverwood produces authored grass");
    }
}

void testTes3TextureResolutionAndMapping() {
    using namespace odai::importer;
    using namespace odai::importer::bethesda;
    namespace fixture = tes3_texture_fixture;
    const auto root=std::filesystem::temp_directory_path()/"odai_tes3_texture_contract";
    std::filesystem::remove_all(root);
    const auto data=root/"Data", mod=root/"Mod";
    fixture::write(data/"textures/quadrants.bmp",fixture::bmp());
    fixture::write(data/"textures/quadrants.dds",fixture::bc1Dds(4));
    fixture::write(mod/"Textures/Quadrants.TGA",fixture::tga());
    fixture::write(data/"meshes/plane.nif",fixture::nif("quadrants.bmp",0,1,true,.5f));
    FalloutAssetSource assets; std::string error;
    expectTrue(assets.open(data) && assets.addModDirectory(mod),"texture layers index");
    FalloutAssetSource::ResolvedAsset winner;
    expectTrue(assets.resolveTextureWithProvider("TEXTURES/QUADRANTS.bmp",winner,error) &&
        winner.canonicalVirtualPath=="textures\\quadrants.tga" && winner.providerRoot==mod,
        "higher-priority TGA overrides base DDS/BMP through legacy aliases");
    DecodedTextureCache cache;
    ImportedSceneTexture owned;
    const auto* texture=cache.get(assets,"quadrants.bmp",0,owned,&error);
    expectTrue(texture && texture->width==4,"shared cache decodes real legacy images");
    fixture::write(mod/"Textures/Quadrants.TGA",fixture::tga(8,4));
    expectTrue(assets.open(data) && assets.addModDirectory(mod),"fresh resource source indexes replacement");
    texture=cache.get(assets,"quadrants.bmp",0,owned,&error);
    expectTrue(texture && texture->width==8,"reopened source cannot return stale cached bytes");
    fixture::write(mod/"textures/quadrants.dds",fixture::bc1Dds(16));
    assets.open(data); assets.addModDirectory(mod);
    expectTrue(assets.resolveTextureWithProvider("quadrants.bmp",winner,error) &&
        winner.canonicalVirtualPath=="textures\\quadrants.dds" && winner.providerRoot==mod,
        "ambiguous same-layer candidates deterministically prefer DDS");
    std::filesystem::remove(mod/"textures/quadrants.dds");
    assets.open(data); assets.addModDirectory(mod);
    NifModel mesh;
    expectTrue(parseNifStaticMesh(fixture::nif("quadrants.tga",0,1,true,.5f),mesh,error) && mesh.shapes.size()==1,
        "synthetic TES3 textured NIF parses");
    if(!mesh.shapes.empty()) {
        const auto& s=mesh.shapes[0];
        expectTrue(s.diffuseTexturePath=="quadrants.tga" && s.baseTextureClampMode==0 && s.baseTextureUvSet==1,
            "base descriptor source, clamp and selected UV set survive import");
        expectTrue(s.uvs==std::vector<float>({0,2,2,2,2,0,0,0}),"authored UV set selection preserves orientation and repeat scale");
        expectTrue(s.colors.size()==16 && s.colors[0]==.5f && s.alphaTest && s.alphaThreshold==128,
            "TES3 vertex/material tint and alpha test survive import");
    }
    NifModel lamp;
    expectTrue(parseNifStaticMesh(fixture::nif("quadrants.tga",3,0,false,1,true),lamp,error) && lamp.shapes.size()==1,
        "particle record sizing keeps textured TES3 lamp geometry importable");
    FalloutWorldTables tables; tables.morrowind=true; tables.staticModelPaths.emplace(1,"plane.nif");
    FalloutCellRecord cell; FalloutPlacedReference ref; ref.baseFormId=1; ref.formId=2;
    ref.position[0]=10; ref.rotationRadians[2]=.25f; ref.scale=2; cell.references.push_back(ref);
    CellSceneBuilder builder(assets,tables,&cache); builder.addCellStatics(cell);
    ImportedScene scene; builder.finish(scene);
    expectTrue(builder.stats().textureFailures.empty() && !scene.packedVertices.empty(),"object fixture has zero missing textures/UVs");
    expectTrue(!scene.packedVertices.empty() && scene.packedVertices[0].color[0]==.5f &&
        (scene.packedVertices[0].flags & kImportedSceneMaterialFlagVertexColorTint)!=0,
        "TES3 opaque/cutout material tint reaches packed render data");
    bool clamped=false;
    for(const auto& t:scene.textures) if(t.clampMode==0 && t.width==8) clamped=true;
    expectTrue(clamped,"authored clamp survives scene texture packing");
    fixture::write(data/"meshes/repeat.nif",fixture::nif("quadrants.bmp",3,1));
    tables.staticModelPaths.emplace(3,"repeat.nif");
    ref.baseFormId=3; ref.formId=4; ref.position[0]=-10; cell.references.push_back(ref);
    CellSceneBuilder shared(assets,tables,&cache); shared.addCellStatics(cell); shared.finish(scene);
    expectTrue(shared.stats().textureFailures.empty() && scene.textures.size()==2 &&
        scene.textures[0].clampMode!=scene.textures[1].clampMode && scene.instances.size()==2,
        "shared image retains separate clamped/repeated materials across transformed instances");
    const auto originalCollisionCount = scene.collisionTriangles.size();
    CellSceneBuilder openGate(assets,tables,&cache);
    openGate.setExcludedModelShapes({{"plane.nif", {mesh.shapes.at(0).name}}});
    openGate.addCellStatics(cell); openGate.finish(scene);
    expectTrue(scene.instances.size()==1 && scene.instances[0].sourceReferenceFormId==4,
        "explicit gate shape exclusion preserves other model and reference identity");
    expectTrue(scene.collisionTriangles.size()<originalCollisionCount,
        "excluded baked gate surface also leaves generated collision");
    CellSceneBuilder limited(assets,tables); limited.setTextureBudget(0); limited.addCellStatics(cell); limited.finish(scene);
    expectTrue(limited.stats().textureBudgetExceeded && !limited.stats().textureFailures.empty(),
        "scene texture slot budget reports required material failures");
    fixture::write(data/"textures/_land_default.bmp",fixture::bmp());
    assets.open(data); assets.addModDirectory(mod);
    tables.morrowindLandTexturePaths.emplace(1,"quadrants.bmp");
    tables.morrowindLandTexturePaths.emplace(2,"_land_default.bmp");
    FalloutCellRecord landCell; landCell.gridX=-3; landCell.gridZ=-2; landCell.hasGridCoords=true;
    landCell.land=std::make_unique<FalloutLandRecord>();
    auto& land=*landCell.land; land.gridSize=65; land.hasHeights=true;
    land.heights.resize(65*65); land.morrowindTextureGrid.resize(256);
    land.hasColors=true; land.colors.resize(65*65*3,.75f);
    for(int y=0;y<65;++y) for(int x=0;x<65;++x) land.heights[y*65+x]=float(x+y);
    for(int block=0;block<256;++block) land.morrowindTextureGrid[block]=1+(block%2);
    const auto originalHeights=land.heights;
    CellSceneBuilder nearTerrain(assets,tables), farTerrain(assets,tables);
    nearTerrain.addCellTerrain(landCell); farTerrain.addCellTerrain(landCell,2);
    ImportedScene nearScene,farScene; nearTerrain.finish(nearScene); farTerrain.finish(farScene);
    expectTrue(nearTerrain.stats().textureFailures.empty() && farTerrain.stats().textureFailures.empty(),
        "textured near/distant LAND resolves through ordinary provider palette");
    const auto& nearMesh=nearScene.meshes.at(0); const auto& farMesh=farScene.meshes.at(0);
    expectTrue(nearMesh.indices.size()==8192*3 && farMesh.indices.size()==4224*3,
        "material-preserving stride two halves terrain triangles and retains perimeter posts");
    expectTrue(farMesh.vertices.size()==5248 && nearMesh.vertices.size()==9216,
        "distant material patches omit unused vertices");
    expectTrue(nearMesh.parts.size()==farMesh.parts.size() && farScene.collisionTriangles.empty() &&
        land.heights==originalHeights,"distant geometry keeps draw groups and source collision heights");
    std::vector<bool> referenced(farMesh.vertices.size());
    for(auto index:farMesh.indices) referenced.at(index)=true;
    expectTrue(std::all_of(referenced.begin(),referenced.end(),[](bool used){return used;}),
        "distant terrain emits no unused material vertices");
    for(const auto& v:farMesh.vertices) {
        const auto match=std::find_if(nearMesh.vertices.begin(),nearMesh.vertices.end(),[&](const auto& n){
            return std::equal(v.position,v.position+3,n.position) && std::equal(v.uv,v.uv+2,n.uv) &&
                std::equal(v.layerTextureIndex,v.layerTextureIndex+4,n.layerTextureIndex) &&
                std::equal(v.layerWeight,v.layerWeight+4,n.layerWeight) && std::equal(v.color,v.color+3,n.color);
        });
        expectTrue(match!=nearMesh.vertices.end(),"distant posts retain near texture identities, weights, UVs and colors");
    }
    std::filesystem::remove(mod/"Textures/Quadrants.TGA"); std::filesystem::remove(data/"textures/quadrants.bmp");
    std::filesystem::remove(data/"textures/quadrants.dds");
    std::filesystem::remove(data/"textures/_land_default.bmp");
    expectTrue(assets.open(data),"missing texture fixture reopens");
    CellSceneBuilder broken(assets,tables); broken.addCellStatics(cell); broken.finish(scene);
    expectTrue(!broken.stats().textureFailures.empty(),"missing object texture is recorded even when fallback could rescue it");
    cell.land=std::make_unique<FalloutLandRecord>(); cell.land->gridSize=65;
    cell.land->hasHeights=true; cell.land->heights.resize(65*65); cell.land->morrowindTextureGrid.resize(256,7);
    CellSceneBuilder terrain(assets,tables); terrain.addCellTerrain(cell); terrain.finish(scene);
    expectTrue(terrain.stats().textureFailures.size()>=2,"missing LTEX and default terrain texture both fail strict audit");
    DecodedTextureCache tiny(1); fixture::write(data/"textures/quadrants.bmp",fixture::bmp()); assets.open(data);
    texture=tiny.get(assets,"quadrants.bmp",0,owned,&error);
    expectTrue(texture && tiny.stats().residentBytes==0 && tiny.stats().residentCount==0,
        "oversize decoded entry remains caller-owned and cache respects byte budget");
    std::filesystem::remove_all(root);
}

int main() {
    {
        using namespace odai::importer::bethesda;
        NifShape wall;
        wall.positions={-2,0,-2, 2,0,-2, 2,0,2, -2,0,2};
        wall.normals={0,-1,0, 0,-1,0, 0,-1,0, 0,-1,0};
        wall.uvs={0,0, 1,0, 1,1, 0,1};
        wall.colors={0,0,0,1, 1,0,0,1, 1,0,0,1, 0,0,0,1};
        wall.triangleIndices={0,1,2, 0,2,3};
        wall.diffuseTexturePath="wall.dds";
        cutModelAperture(wall, {-1,-1,-1,1,1,1});
        double area=0;
        for(std::size_t i=0;i<wall.triangleIndices.size();i+=3) {
            const auto a=wall.triangleIndices[i]*3, b=wall.triangleIndices[i+1]*3, c=wall.triangleIndices[i+2]*3;
            const double signedArea=(wall.positions[b]-wall.positions[a])*(wall.positions[c+2]-wall.positions[a+2])
                -(wall.positions[b+2]-wall.positions[a+2])*(wall.positions[c]-wall.positions[a]);
            assert(signedArea>0); area+=signedArea*.5;
        }
        assert(std::abs(area-12)<1e-5);
        for(std::size_t v=0;v<wall.positions.size()/3;++v) {
            assert(std::abs(wall.uvs[v*2]-(wall.positions[v*3]+2)/4)<1e-5);
            assert(std::abs(wall.uvs[v*2+1]-(wall.positions[v*3+2]+2)/4)<1e-5);
            assert(wall.normals[v*3+1]==-1 && wall.colors[v*4+3]==1);
        }
        assert(wall.diffuseTexturePath=="wall.dds");
        const auto before=wall.triangleIndices.size();
        cutModelAperture(wall, {10,10,10,11,11,11});
        assert(wall.triangleIndices.size()==before);
        bool rejected=false;
        try { cutModelAperture(wall, {1,0,0,-1,1,1}); }
        catch(const std::invalid_argument&) { rejected=true; }
        assert(rejected);
    }
    {
        using namespace odai::importer::bethesda;
        FalloutPlacedReference a, b;
        a.formId = 1; a.baseFormId = 10;
        b = a; b.formId = 2;
        assert(sameWorldspacePlacement(a, b));
        b.position[0] = 1;
        assert(!sameWorldspacePlacement(a, b));
        b = a; b.scale = 2;
        assert(!sameWorldspacePlacement(a, b));
        b = a; b.position[0] = std::numeric_limits<float>::quiet_NaN();
        assert(!sameWorldspacePlacement(a, b));
        b = a; b.baseFormId = 11;
        assert(!sameWorldspacePlacement(a, b));
        FalloutCellRecord parent, child;
        parent.formId = 100; parent.worldspaceFormId = 60;
        parent.references.push_back(a);
        child.references.push_back(b);
        child.land = std::make_unique<FalloutLandRecord>();
        child.land->heights.resize(65 * 65);
        child.land->heights[0] = 42;
        parent.land = std::make_unique<FalloutLandRecord>();
        parent.land->heights.resize(65 * 65);
        parent.land->heights[0] = 2;
        filterComposedWorldspaceReferences(parent, {1});
        assert(parent.references.empty());
        appendComposedWorldspaceCell(parent, std::move(child));
        assert(parent.formId == 100 && parent.worldspaceFormId == 60);
        assert(parent.references.size() == 1 && parent.references[0].baseFormId == 11);
        assert(parent.land->heights[0] == 42);
        assert(parent.references[0].formId == b.formId);
        FalloutCellIndexEntry city, exterior, interior;
        city.worldspaceFormId = 61;
        exterior.worldspaceFormId = 60;
        interior.isInterior = true;
        a.hasTeleport = true;
        assert(isComposedCityGate(a, city, exterior, 60));
        assert(!isComposedCityGate(a, city, interior, 60));
        assert(!isComposedCityGate(a, exterior, exterior, 60));
        interior.worldspaceFormId = 60; // Interior flag is authoritative.
        assert(!isComposedCityGate(a, city, interior, 60));
        a.hasTeleport = false;
        assert(!isComposedCityGate(a, city, exterior, 60));
        FalloutCellRecord dryChild;
        parent.hasWater = true; parent.waterHeight = 12; parent.waterFormId = 90;
        appendComposedWorldspaceCell(parent, std::move(dryChild));
        assert(parent.hasWater && parent.waterHeight == 12 && parent.waterFormId == 90);
        FalloutCellRecord wetChild;
        wetChild.hasWater = true; wetChild.waterHeight = 20; wetChild.waterFormId = 91;
        appendComposedWorldspaceCell(parent, std::move(wetChild));
        assert(parent.hasWater && parent.waterHeight == 20 && parent.waterFormId == 91);
    }
    testTes3TextureResolutionAndMapping();
    testTextureSetSlotsAndOverrides();
    testSkyrimGrassPipeline();
    testBsaArchiveReadsFoldersAndFiles(/*embedFileNames=*/false);
    testBsaArchiveReadsFoldersAndFiles(/*embedFileNames=*/true);
    testBsaArchiveReadsOblivionV103();
    testEsmReaderWalksGroupsRecordsAndSubrecords();
    testEsmReaderWalksBothHeaderGenerations();
    testOblivionLandTextureIconPath();
    testCellWaterPatch();
    testLz4FrameDecoding();
    testBsaEmptyCompressedOutput();
    testBsaLz4ExtractionLimits();
    testEsmReaderWalksMorrowindHeaders();
    testEsmReaderToleratesCorruptChecksum();
    testEsmReaderSkipsRecordsByHeader();
    testFalloutRecordExtraction();
    testWorldspaceEntranceUsesPairedDoorArrival();
    testAuthoredWaterRecords();
    testOblivionWaterRecords();
    testWorldspaceLodAncestryIsOrderedAndCycleSafe();
    testPersistentExteriorDummyGrid();
    testInitialEnableParentState();
    testSkyrimRegionAndSoundRecords();
    testLandLayerOpacityReconstruction();
    testFuzAudioBounds();
    testSparseTerrainLayerOverflow();
    testVertexFadeTrianglePartitioning();
    testNifShapeWindingRepairUsesAuthoredNormals();
    testBethesdaPlacementRotationConventions();
    testOblivionSptImportIsBoundedAndDeterministic();
    testSkyrimObjectLodHandoff();
    testSkyrimTreeLodParsingIsBounded();
    testNifParserExtractsTransformedGeometry();
    testNifReadersRejectTruncatedBlockTablePayload();
    testSkyrimTerrainPackedPositionsAreFullPrecision();
    testSkyrimLightingShaderVertexAlpha();
    testNifParserDoesNotReparentSubtreesToTheOrigin();
    testNifParserInheritsPropertiesFromParentNodes();
    testNifParserRejectsUnusableTriangles();
    testNifParserRejectsImplausibleChildCount();
    testPluginHeaderRejectsOversizedRecord();
    testPluginHeaderReadsBothGenerations();
    testAsyncAssetLoaderDeduplicatesAndLoadsConcurrently();
    testModDirectoryOverridesArchives();
    testPluginLoadOrderRemapsFormIds();
    testSkyrimPluginListResolution();
    testMorrowindLoadOrderMergesWorldRenderingRecords();
    testLandLodBlockOrigin();
    testLandLodTileOriginAcrossTiers();
    testLandLodTilePaths();
    testOblivionDistantTerrain();
    testOblivionDistantSceneryPolicy();
    testOblivionDistantSceneryBuild();
    testSkinnedBindPoseIsIdentity();
    testDynamicFacePartsShareOneBonePalette();
    testSkinnedInfluenceWeightsAreNormalized();
    testKfAnimationStrideAndBasisChange();
    testKfBSplineDecoding();
    testActorRaceAndWardrobeAssembly();
    testOblivionActorBodyAndHelmetAssembly();
    testSkyrimActorSkeletonAndOutfitAssembly();
    testDialogueAttributionByActorAndVoiceType();
    testTemplateSkeletonThroughNestedLeveledLists();
    testDeterministicActorInventoryExpansion();
    testOblivionWeatherFogAndCloudTints();
    testSkyrimWeatherCloudLayers();
    testWeatherPresentation();
    testBethesdaFireParticleEffectClassification();
    testAnimatedBannerSettlesUnderJoltGravity();
    testMorrowindSkeletonNamesAndSkinLayout();
    testMorrowindNifLodNodeSubtypeTail();
    testOblivionPathInterpolatorSizing();
    testMorrowindDirectKeyframeAndStencilSizing();

    if (g_failures != 0) {
        std::cerr << "[fnv import test] " << g_failures << " failures\n";
        return 1;
    }
    std::cout << "[fnv import test] all checks passed\n";
    return 0;
}
