#pragma once

// Reader for Bethesda BSA archives: version 103 (Oblivion), 104 (Fallout 3 /
// New Vegas / Skyrim LE), 105 (Skyrim Special Edition) and the Morrowind
// archive, which has no version number at all. Big-endian ("Xbox360") archives
// are not supported.
//
// MORROWIND'S ARCHIVE IS NOT A VERSION OF THIS FORMAT, it is a different one
// wearing the same file extension. It has no "BSA\0" magic -- the file opens
// with the literal value 0x100 -- no folders, no archive flags, and no
// compression of any kind. What it does have is the same thing every other
// version has once indexed: a list of (virtual path, offset, size), which is
// why it lives behind this class rather than beside it. See openMorrowind().
//
// v103 and v104 share every structure below. The only behavioural difference
// is kEmbedFileNames (0x100): Oblivion sets the bit on retail archives but
// never writes an embedded name, so the reader clears it on v103. See the
// constant's comment in bsa_archive.cc for what happens if it does not.
//
// Format reference (BSA v103/v104, all fields little-endian):
//   Header (36 bytes): "BSA\0", version, folderRecordOffset, archiveFlags,
//     folderCount, fileCount, totalFolderNameLength, totalFileNameLength,
//     fileFlags.
//   Folder records (16 bytes each, folderCount of them): nameHash, fileCount,
//     offset. The offset is NOT a plain file offset: it is biased by
//     totalFileNameLength, so the real seek target is
//     `offset - header.totalFileNameLength`. Retail archives all carry this
//     bias; reading it as absolute lands in the middle of the file-name block
//     and yields garbage folder names.
//   Per folder, at its (unbiased) offset: an optional BString folder name
//     (present when archiveFlags & kHasFolderNames), followed by that folder's
//     file records (16 bytes each: nameHash, size, dataOffset).
//   File name block (present when archiveFlags & kHasFileNames): every file's
//     name as a NUL-terminated string, concatenated in file-record order.
//   File data, in this order:
//     - when archiveFlags & kEmbedFileNames (0x100): a BString holding the
//       file's full virtual path. Its bytes count toward the file record's
//       `size`, so they must be deducted before reading the payload. Both
//       retail texture archives set this flag.
//     - when the file is compressed: a 4-byte uncompressed-size prefix.
//     - the payload: raw bytes, or zlib-deflate data when compressed.

#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace odai::importer::bethesda {

// Header `fileFlags` bits: what kinds of content an archive holds. Bethesda
// sets these correctly on retail archives, so they can be used to skip opening
// an archive whose contents are irrelevant — which matters because opening one
// builds a std::string path and a hash-map entry per file, and
// "Fallout - Voices1.bsa" alone has 105517 of them.
enum BsaContentFlags : std::uint32_t {
    kBsaContentMeshes   = 0x001u,  // .nif
    kBsaContentTextures = 0x002u,  // .dds
    kBsaContentMenus    = 0x004u,  // .xml
    kBsaContentSounds   = 0x008u,  // .wav
    kBsaContentVoices   = 0x010u,  // .mp3 / .ogg
    kBsaContentShaders  = 0x020u,
    kBsaContentTrees    = 0x040u,  // .spt
    kBsaContentFonts    = 0x080u,
    kBsaContentMisc     = 0x100u,
};

struct BsaFileEntry {
    std::string virtualPath;  // lowercase, backslash-normalized, e.g. "meshes\\x\\ex_wall_01.nif"
    std::uint64_t nameHash = 0;
    std::uint32_t dataOffset = 0;
    std::uint32_t sizeOnDisk = 0;  // compressed size on disk when compressed, else the file size
    bool compressed = false;
};

// Reads only the 36-byte header and reports the archive's content flags (a
// mask of BsaContentFlags). Lets a caller decide whether an archive is worth
// opening before paying to index every file in it. Returns false if the file
// is not a readable BSA of any supported generation. A Morrowind archive
// declares no content flags, so it reports every flag set: its contents are
// unknown until indexed, and claiming "no meshes here" would skip it entirely.
bool peekBsaContentFlags(const std::filesystem::path& path, std::uint32_t& outFileFlags);

// Per extraction, independent input/output safety ceilings; these are not
// aggregate worker admission budgets. Callers may supply measured tighter caps.
// Optional per-request attribution. Unobserved stages are represented by their
// observed flags, never by interpreting a default zero duration as a sample.
struct BsaExtractionMetrics {
    std::uint64_t requestedBytes = 0;
    std::uint64_t completedBytes = 0;
    std::uint64_t readCalls = 0;
    double readMs = 0;
    double decodeMs = 0;
    double serviceMs = 0;
    double workerCpuMs = 0;
    std::size_t scratchCapacityBytes = 0;
    std::size_t retainedScratchBytes = 0;
    bool workerCpuObserved = false;
    bool readObserved = false;
    bool decodeObserved = false;
    // 0 = stored, 1 = zlib, 2 = LZ4, 3 = not yet identified.
    unsigned codec = 3;
};

struct BsaExtractionLimits {
    std::size_t maxInputBytes = 256u * 1024u * 1024u;
    std::size_t maxOutputBytes = 256u * 1024u * 1024u;
};

class BsaArchive {
public:
    // `folderPrefixFilter` indexes only files whose FOLDER path starts with it
    // (case-insensitive, backslash-separated, no trailing slash). Empty -- the
    // default -- indexes the whole archive, exactly as before.
    //
    // This exists because indexing is dominated by per-file bookkeeping, not by
    // reading: every entry costs a built virtual-path string, a vector slot and
    // a lowercased key in the path index. "Fallout - Voices1.bsa" holds 105517
    // files, and a caller that wants one actor's 487 voice lines pays for all
    // of them in both time and resident memory. The name block still has to be
    // read sequentially (the names are NUL-terminated in order, so they cannot
    // be seeked past), but a filtered-out file skips everything after that.
    bool open(const std::filesystem::path& path, std::string_view folderPrefixFilter = {});

    // Mask of BsaContentFlags declared by the archive header.
    std::uint32_t contentFlags() const { return m_fileFlags; }

    const std::vector<BsaFileEntry>& files() const { return m_files; }
    const std::filesystem::path& path() const { return m_path; }

    // Case-insensitive lookup by virtual path (backslash or forward-slash
    // separators both accepted).
    const BsaFileEntry* find(std::string_view virtualPath) const;

    // Reads and (if needed) inflates a file's bytes. Limits are checked before
    // allocation; failure clears output. Empty compressed assets are supported.
    //
    // THREAD SAFE against other extract() calls on the same archive: POSIX
    // positional reads share an immutable handle, with no shared seek cursor.
    // Other platforms use an independent stream per extraction. This lets
    // several worker threads pull assets out of one archive at once. The error
    // goes through outError rather than lastError() precisely so this stays
    // true -- a shared mutable error string would be a data race, and one that
    // corrupts a std::string rather than failing visibly.
    //
    // open() is NOT thread safe and must complete before any extract() begins.
    bool extract(
        const BsaFileEntry& entry,
        std::vector<std::uint8_t>& outBytes,
        std::string& outError,
        BsaExtractionLimits limits = {},
        BsaExtractionMetrics* metrics = nullptr) const;

    // Convenience overload for single-threaded callers; records the error in
    // lastError(). Do not use from worker threads.
    bool extract(const BsaFileEntry& entry, std::vector<std::uint8_t>& outBytes) const {
        return extract(entry, outBytes, m_lastError);
    }

    // Only meaningful for open() and the single-threaded extract() overload.
    const std::string& lastError() const { return m_lastError; }

private:
    struct ReadFile;
    std::shared_ptr<const ReadFile> m_readFile;
    bool indexArchive(const std::filesystem::path& path, std::string_view folderPrefixFilter);
    // Indexes the Morrowind layout. Split out rather than branched inline
    // because the two share no structure at all -- no folders, no flags, no
    // compression -- and only converge again at m_files.
    bool openMorrowind(const std::filesystem::path& path, std::string_view folderPrefixFilter);

    std::filesystem::path m_path;
    std::uint32_t m_archiveFlags = 0;
    // Which BSA version was opened. Some archive-flag BITS mean different things
    // across versions, so the flags alone are not enough to read one.
    std::uint32_t m_version = 0;
    std::uint32_t m_fileFlags = 0;
    std::vector<BsaFileEntry> m_files;
    std::unordered_map<std::string, std::size_t> m_pathIndex;  // lowercase virtualPath -> m_files index
    mutable std::string m_lastError;
};

}  // namespace odai::importer::bethesda
