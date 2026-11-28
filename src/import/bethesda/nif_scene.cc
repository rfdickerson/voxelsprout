#include "import/bethesda/nif_material_animation.h"
#include "import/bethesda/nif_effect_sequence.h"
#include "import/bethesda/nif_scene.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <mutex>
#include <unordered_map>
#include <unordered_set>

namespace odai::importer::bethesda {

namespace {

constexpr std::uint32_t kSupportedNifVersion = 0x14020007u;  // 20.2.0.7 (FO3/FNV/Skyrim base)
// Oblivion. 20.0.0.5 exists in the retail archives too but is 1.2% of them.
constexpr std::uint32_t kOblivionNifVersion = 0x14000004u;   // 20.0.0.4
constexpr std::uint32_t kOblivionNifVersion5 = 0x14000005u;  // 20.0.0.5
// Morrowind, and a THIRD structural generation rather than an older version of
// the second. See NifHeader::inlineBlockTypes and ::wideBools.
constexpr std::uint32_t kMorrowindNifVersion = 0x04000002u;  // 4.0.0.2
// Oblivion ships a MIX, and the older half of it is this one. 580 of the game's
// 9612 meshes are 10.1.x/10.2.0.0 rather than 20.0.0.x, including
// icpalacetower01.nif -- the White-Gold Tower, the tallest thing in Cyrodiil.
//
// Structurally this generation is 20.0.0.4 MINUS THE ENDIAN BYTE, and nothing
// else. Verified by hexdump rather than from the spec, because the ordering
// question is exactly the kind that is easy to misremember:
//
//   20.0.0.4  ... 0a | 04 00 00 14 | 01 | 0b000000 | 5d000000 | 0b000000 | 0a "mcarofano"
//   10.2.0.0  ... 0a | 00 00 02 0a |    | 0a000000 | 68000000 | 06000000 | 0a "mcarofano"
//                 ^nl   ^version    ^end  ^userVer   ^numBlocks ^userVer2  ^export strings
//
// Early TES4 authoring meshes also use 10.0.1.0 and 10.0.1.2. Their
// header lacks User Version; only 10.0.1.2 carries Bethesda export info.
// The 10.1.x family additionally has per-record separators until 10.2.0.0.
constexpr std::uint32_t kLegacyOblivionNifVersion = 0x0a000100u;
constexpr std::uint32_t kLegacyOblivionNifVersion2 = 0x0a000102u;
constexpr std::uint32_t kGamebryo10MinVersion = 0x0a010065u;  // 10.1.0.101
constexpr std::uint32_t kGamebryo10MaxVersion = 0x0a020000u;  // 10.2.0.0
// TexDesc carried two PlayStation 2 fields up to and including this version.
constexpr std::uint32_t kPs2TexDescMaxVersion = 0x0a040001u;  // 10.4.0.1
// NiGeometryData grew a Group ID at 10.1.0.114 and an Additional Data ref at
// 20.0.0.4 -- one at each END of the same block.
constexpr std::uint32_t kGroupIdMinVersion = 0x0a010072u;         // 10.1.0.114
constexpr std::uint32_t kAdditionalDataMinVersion = 0x14000004u;  // 20.0.0.4

// The endian byte arrived at 20.0.0.4. Below it the field does not exist, and
// reading one anyway consumes the low byte of User Version.
constexpr bool nifHasEndianByte(std::uint32_t version) { return version >= 0x14000004u; }
constexpr std::string_view kHeaderMagicPrefix = "Gamebryo File Format, Version 20.2.0.7";

// Bounds-checked sequential byte reader. Every multi-byte read fails cleanly
// (returns false) on truncation instead of reading out of bounds.
class ByteCursor {
public:
    ByteCursor(const std::uint8_t* data, std::size_t size) : m_data(data), m_size(size) {}

    bool readBytes(void* dst, std::size_t count) {
        if (m_pos + count > m_size) {
            return false;
        }
        std::memcpy(dst, m_data + m_pos, count);
        m_pos += count;
        return true;
    }

    template <typename T>
    bool read(T& out) {
        static_assert(std::is_trivially_copyable_v<T>);
        return readBytes(&out, sizeof(T));
    }

    // Length-prefixed string with a `LengthT` byte count prefix (no NUL terminator in the data).
    //
    // The length is validated against what is actually left BEFORE resizing.
    // Resizing first meant a 4-byte length read from a bad offset -- a corrupt
    // file, a truncated one, or a caller probing for a string that isn't there
    // -- allocated up to 4 GB, discovered the read failed, and freed it again.
    // That turned a bounded-cost probe into a multi-minute one.
    template <typename LengthT>
    bool readSizedString(std::string& out) {
        LengthT length = 0;
        if (!read(length)) {
            return false;
        }
        const std::size_t byteCount = static_cast<std::size_t>(length);
        if (m_pos + byteCount > m_size) {
            return false;
        }
        out.resize(byteCount);
        return byteCount == 0 || readBytes(out.data(), byteCount);
    }

    bool readLine(std::string& out, char terminator) {
        out.clear();
        char ch = 0;
        while (m_pos < m_size) {
            if (!read(ch)) {
                return false;
            }
            if (ch == terminator) {
                return true;
            }
            out.push_back(ch);
            if (out.size() > 256u) {
                return false;  // sanity bound; a real NIF header line is short
            }
        }
        return false;
    }

    // Bounds-checked forward skip. Unlike seekAbsolute this REFUSES to run past
    // the end rather than clamping, because it is used by the sequential
    // walkers, where clamping would turn a desync into a silently short block.
    bool skip(std::size_t count) {
        if (m_pos + count > m_size) {
            return false;
        }
        m_pos += count;
        return true;
    }

    std::size_t pos() const { return m_pos; }
    std::size_t size() const { return m_size; }
    // Only ever called with offsets derived from the header's own declared
    // block-size table, never from inferred field-length accounting — see
    // the file header comment.
    void seekAbsolute(std::size_t position) { m_pos = std::min(position, m_size); }

private:
    const std::uint8_t* m_data;
    std::size_t m_size;
    std::size_t m_pos = 0;
};

// Every NiNode-derived type retail Fallout: New Vegas actually uses. All of
// them share the "AVObject prefix, numChildren, children[]" layout — their
// extra fields come after, and readNiNode stops at the children list and
// resumes at the block's declared end — so one reader covers the set.
//
// This being a short allowlist was a real bug, and it failed in two directions
// at once. Geometry under an unlisted node was unreachable (3753 NiTriShape/
// NiTriStrips blocks across the retail archives, including every
// meshes\landscape\lod\* mesh), and — worse, because it is silent and wrong
// rather than silent and absent — an NiNode whose only parent was an unlisted
// node did not appear in `referencedAsChild`, so it was promoted to a root and
// walked with an identity transform. That misplaced 459 subtrees by as much as
// 25000 units. Neither case incremented skippedShapeCount.
// The list below is not hand-curated any more: it is EVERY type that inherits
// from NiNode, transitively, in niftools' nif.xml -- the format's own schema --
// rather than the twelve someone happened to hit. Nine of them do NOT end in
// "Node" (BSMasterParticleSystem, NiBone, NiRoom, NiRoomGroup, NiWall,
// FxButton, FxRadioButton, FxWidget, NiCollisionSwitch), which is why matching
// on the name suffix alone was never going to be enough: BSMasterParticleSystem
// is the ROOT of 38 retail meshes and no suffix rule sees it.
//
// Deliberately NOT here: NiCamera. It inherits NiAVObject, not NiNode, so it has
// no children list -- and nif.xml's Footer note says a camera is referenced in
// the root list "even if it is not a root object", so it does turn up where
// roots are read. Walking it as a node would read its projection fields as a
// child count.
bool isNodeTypeName(std::string_view typeName) {
    // Sorted; keep it that way for the binary search.
    static constexpr std::string_view kNodeTypes[] = {
        "AvoidNode",         "BSBlastNode",   "BSDamageStage",
        "BSDebrisNode",      "BSDistantObjectInstancedNode",
        "BSFadeNode",        "BSLeafAnimNode", "BSMasterParticleSystem",
        "BSMultiBoundNode",  "BSOrderedNode", "BSRangeNode",
        "BSTreeNode",        "BSValueNode",   "CsNiNode",
        "FxButton",          "FxRadioButton", "FxWidget",
        "JPSJigsawNode",     "NiBSAnimationNode", "NiBSParticleNode",
        "NiBillboardNode",   "NiBone",        "NiCollisionSwitch",
        "NiLODNode",         "NiNode",        "NiRoom",
        "NiRoomGroup",       "NiSortAdjustNode", "NiSwitchNode",
        "NiWall",            "RootCollisionNode",
    };
    return std::binary_search(std::begin(kNodeTypes), std::end(kNodeTypes), typeName);
}

// A type this parser does not know, whose name looks like a node, is the exact
// shape of the bug above: it will silently drop or misplace whatever hangs off
// it. Worth surfacing rather than absorbing — mods and DLC use node types the
// base game happens not to.
bool looksLikeUnhandledNodeType(std::string_view typeName) {
    // Despite its suffix BSFurnitureMarkerNode is NiExtraData, not NiNode.
    // Treating it structurally as a node reports every bed/chair as a failed
    // visible subtree even though the furniture mesh itself is complete.
    return typeName != "BSFurnitureMarkerNode" && !isNodeTypeName(typeName) && typeName.size() > 4u &&
        typeName.substr(typeName.size() - 4u) == "Node";
}

// The file's own root list, which this parser used to ignore.
//
// nif.xml's Footer struct is "Num Roots" (uint) then that many Ref<NiObject>,
// sitting immediately after the last block. Reading it replaces the heuristic
// that produced the floating-geometry bug: promoting every node no other node
// claimed as a child, each walked with an IDENTITY transform, so one
// unrecognized parent relocated its whole subtree to the model origin.
//
// Measured over 20000 retail meshes before anything was made to depend on it:
// the footer is present and exactly 4+4*numRoots bytes on 19999 of 19999, every
// ref in range, 19998 files with one root and one with two. Multi-root files
// existing is why "just take block 0" would have been wrong.
//
// Returns false when there is no plausible footer, leaving the caller to fall
// back. Roots are NOT filtered to nodes here -- nif.xml notes a camera is listed
// "even if it is not a root object", so the caller skips what it cannot walk.
bool readFooterRoots(
    const std::vector<std::uint8_t>& bytes,
    const std::vector<std::size_t>& blockEnd,
    std::vector<std::int32_t>& outRoots
) {
    outRoots.clear();
    if (blockEnd.empty()) {
        return false;
    }
    const std::size_t footerOffset = blockEnd.back();
    if (footerOffset + sizeof(std::uint32_t) > bytes.size()) {
        return false;
    }
    std::uint32_t rootCount = 0;
    std::memcpy(&rootCount, bytes.data() + footerOffset, sizeof(rootCount));
    // A count that does not fit the bytes that are actually there means this is
    // not the footer -- a desynchronized block-size table, most likely.
    const std::size_t needed =
        sizeof(std::uint32_t) + (static_cast<std::size_t>(rootCount) * sizeof(std::int32_t));
    if (rootCount == 0u || footerOffset + needed > bytes.size()) {
        return false;
    }
    outRoots.resize(rootCount);
    for (std::uint32_t i = 0; i < rootCount; ++i) {
        std::memcpy(
            &outRoots[i],
            bytes.data() + footerOffset + sizeof(std::uint32_t) + (i * sizeof(std::int32_t)),
            sizeof(std::int32_t));
    }
    return true;
}

struct NifHeader {
    // TWO STRUCTURALLY DIFFERENT HEADERS, and the differences are not cosmetic.
    //
    // 20.0.0.4 (Oblivion) has no block-SIZE table and no global STRING table.
    // Losing the size table means blocks can only be walked strictly
    // sequentially -- every type in the file must be consumed exactly, or the
    // reader desyncs from the first unknown block onward. Losing the string
    // table means every name is stored inline in its own block as a
    // uint32-length-prefixed string rather than as an index, which changes the
    // FIRST FIELD of nearly every block.
    bool sequentialBlocks = false;
    bool inlineNames = false;
    // 4.0.0.2 has no block-TYPE table either: each block is preceded by its own
    // uint32-length-prefixed type name. That is actually easier than Oblivion's
    // arrangement -- the type is always known before the block is read -- but it
    // means the type table has to be synthesized during the walk rather than
    // read up front.
    bool inlineBlockTypes = false;
    // AND EVERY BOOLEAN IS FOUR BYTES. Below 4.1.0.0 the format stores bools as
    // int32; from 4.1.0.0 they are int8. This is the single most common way a
    // 4.0.0.2 reader desyncs, because hasVertices/hasNormals/hasVertexColors/
    // hasUV sit between the arrays they gate -- read one as a byte and the next
    // three fields are garbage while the parse still "succeeds".
    bool wideBools = false;
    std::uint32_t version = 0;
    std::uint32_t userVersion = 0;
    std::uint32_t userVersion2 = 0;
    std::vector<std::string> blockTypeNames;
    std::vector<std::uint16_t> blockTypeIndex;  // per block
    std::vector<std::uint32_t> blockSize;       // per block, bytes
    std::vector<std::string> strings;           // global string table (names, texture paths, ...)
};

bool parseHeader(ByteCursor& cursor, NifHeader& header, std::string& outError) {
    std::string magicLine;
    if (!cursor.readLine(magicLine, '\n') ||
        (magicLine.rfind("Gamebryo File Format, Version ", 0) != 0 &&
         magicLine.rfind("NetImmerse File Format, Version ", 0) != 0)) {
        outError = "Not a Gamebryo/NetImmerse NIF file (unrecognized header line)";
        return false;
    }
    if (!cursor.read(header.version)) {
        outError = "Truncated NIF version";
        return false;
    }
    if (header.version == kMorrowindNifVersion) {
        header.sequentialBlocks = true;
        header.inlineNames = true;
        header.inlineBlockTypes = true;
        header.wideBools = true;
    } else if (header.version == kOblivionNifVersion || header.version == kOblivionNifVersion5 ||
               header.version == kLegacyOblivionNifVersion ||
               header.version == kLegacyOblivionNifVersion2 ||
               (header.version >= kGamebryo10MinVersion &&
                header.version <= kGamebryo10MaxVersion)) {
        header.sequentialBlocks = true;
        header.inlineNames = true;
    } else if (header.version != kSupportedNifVersion) {
        // Name the version that was actually found. Listing only the SUPPORTED
        // ones says nothing about which unsupported generation a file belongs
        // to, so a whole class of failures reads as one undifferentiated
        // "unsupported" -- and the header line carries the authoring tool's own
        // spelling of it, which is what a NIF reference is indexed by.
        char found[64];
        std::snprintf(found, sizeof(found), "%u.%u.%u.%u", (header.version >> 24) & 0xFFu,
                      (header.version >> 16) & 0xFFu, (header.version >> 8) & 0xFFu,
                      header.version & 0xFFu);
        outError = "Unsupported NIF version " + std::string(found) + " (\"" + magicLine +
                   "\"); 4.0.0.2, 10.0.1.0/2, 10.1.0.101 through 10.2.0.0, 20.0.0.4/5 and 20.2.0.7 are supported";
        return false;
    }
    // 4.0.0.2 predates the endianness byte, the user version and the export
    // strings alike: the version word is followed immediately by the block
    // count and then by the first block.
    if (header.inlineBlockTypes) {
        std::uint32_t morrowindBlockCount = 0;
        if (!cursor.read(morrowindBlockCount)) {
            outError = "Truncated NIF header";
            return false;
        }
        header.blockTypeIndex.assign(morrowindBlockCount, 0u);
        header.blockSize.assign(morrowindBlockCount, 0u);
        return true;
    }
    if (nifHasEndianByte(header.version)) {
        std::uint8_t endianType = 0;
        if (!cursor.read(endianType) || endianType != 1u) {
            outError = "Unsupported NIF endianness (only little-endian archives are supported)";
            return false;
        }
    }
    std::uint32_t numBlocks = 0;
    if ((header.version >= 0x0a000108u && !cursor.read(header.userVersion)) ||
        !cursor.read(numBlocks)) {
        outError = "Truncated NIF header";
        return false;
    }
    // 10.0.1.2 has Bethesda's export header without a user-version field;
    // 10.0.1.0 has neither. Later Bethesda streams identify it by user version.
    const bool hasBethesdaHeader = header.version == 0x0a000102u ||
        (header.userVersion >= 3u && header.version >= 0x0a010000u &&
         (header.userVersion <= 11u || header.version >= kOblivionNifVersion));
    if (hasBethesdaHeader) {
        if (!cursor.read(header.userVersion2)) {
            outError = "Truncated NIF Bethesda stream header"; return false;
        }
        for (int i = 0; i < 3; ++i) {
            std::string unused;
            if (!cursor.readSizedString<std::uint8_t>(unused)) {
                outError = "Truncated NIF header export-info strings"; return false;
            }
        }
    }

    std::uint16_t numBlockTypes = 0;
    if (!cursor.read(numBlockTypes)) {
        outError = "Truncated NIF header block-type count";
        return false;
    }
    header.blockTypeNames.resize(numBlockTypes);
    for (std::string& typeName : header.blockTypeNames) {
        if (!cursor.readSizedString<std::uint32_t>(typeName)) {
            outError = "Truncated NIF header block-type name";
            return false;
        }
    }

    header.blockTypeIndex.resize(numBlocks);
    for (std::uint16_t& index : header.blockTypeIndex) {
        if (!cursor.read(index) || index >= numBlockTypes) {
            outError = "Truncated or invalid NIF header block-type index table";
            return false;
        }
    }

    // Both tables arrived AFTER 20.0.0.4 -- the size table at 20.2.0.5 and the
    // string table at 20.1.0.x -- so reading them there consumes the first
    // block's data as if it were sizes. The give-away when that happens is a
    // size table whose entries are the ASCII of the block's own name.
    if (!header.sequentialBlocks) {
        header.blockSize.resize(numBlocks);
        for (std::uint32_t& size : header.blockSize) {
            if (!cursor.read(size)) {
                outError = "Truncated NIF header block-size table";
                return false;
            }
        }

        std::uint32_t numStrings = 0;
        std::uint32_t maxStringLength = 0;
        if (!cursor.read(numStrings) || !cursor.read(maxStringLength)) {
            outError = "Truncated NIF header string-table sizes";
            return false;
        }
        header.strings.resize(numStrings);
        for (std::string& text : header.strings) {
            if (!cursor.readSizedString<std::uint32_t>(text)) {
                outError = "Truncated NIF header string table";
                return false;
            }
        }
    } else {
        header.blockSize.assign(numBlocks, 0u);
    }

    std::uint32_t numGroups = 0;
    if (!cursor.read(numGroups)) {
        outError = "Truncated NIF header group count";
        return false;
    }
    for (std::uint32_t i = 0; i < numGroups; ++i) {
        std::uint32_t unused = 0;
        if (!cursor.read(unused)) {
            outError = "Truncated NIF header group table";
            return false;
        }
    }

    return true;
}

// Row-major 4x4, translation in indices 3/7/11 — same convention imported_scene.cc uses.
struct Mat4 {
    float m[16] = {
        1, 0, 0, 0,
        0, 1, 0, 0,
        0, 0, 1, 0,
        0, 0, 0, 1};
};

Mat4 makeTrs(const float translation[3], const float rotation3x3[9], float scale) {
    Mat4 out{};
    for (int row = 0; row < 3; ++row) {
        for (int col = 0; col < 3; ++col) {
            out.m[(row * 4) + col] = rotation3x3[(row * 3) + col] * scale;
        }
        out.m[(row * 4) + 3] = translation[row];
    }
    return out;
}

Mat4 multiply(const Mat4& a, const Mat4& b) {
    Mat4 out{};
    for (int row = 0; row < 4; ++row) {
        for (int col = 0; col < 4; ++col) {
            float sum = 0.0f;
            for (int k = 0; k < 4; ++k) {
                sum += a.m[(row * 4) + k] * b.m[(k * 4) + col];
            }
            out.m[(row * 4) + col] = sum;
        }
    }
    return out;
}

// Determinant of a row-major Mat4's upper-left 3x3. Negative means the
// transform includes a reflection.
float determinant3x3(const Mat4& mat) {
    const float a = mat.m[0], b = mat.m[1], c = mat.m[2];
    const float d = mat.m[4], e = mat.m[5], f = mat.m[6];
    const float g = mat.m[8], h = mat.m[9], i = mat.m[10];
    return (a * ((e * i) - (f * h))) - (b * ((d * i) - (f * g))) + (c * ((d * h) - (e * g)));
}

std::array<float, 3> transformPoint(const Mat4& mat, const float p[3]) {
    return {
        (mat.m[0] * p[0]) + (mat.m[1] * p[1]) + (mat.m[2] * p[2]) + mat.m[3],
        (mat.m[4] * p[0]) + (mat.m[5] * p[1]) + (mat.m[6] * p[2]) + mat.m[7],
        (mat.m[8] * p[0]) + (mat.m[9] * p[1]) + (mat.m[10] * p[2]) + mat.m[11]};
}

// Directions ignore translation. Correct in general only via the
// inverse-transpose; NIF node scale is overwhelmingly uniform in practice
// (matches how imported_scene.cc's own normalizeVector(transformDirection())
// pattern already assumes for instance transforms), so the plain 3x3 is used
// and the result is renormalized.
std::array<float, 3> transformDirection(const Mat4& mat, const float d[3]) {
    std::array<float, 3> out{
        (mat.m[0] * d[0]) + (mat.m[1] * d[1]) + (mat.m[2] * d[2]),
        (mat.m[4] * d[0]) + (mat.m[5] * d[1]) + (mat.m[6] * d[2]),
        (mat.m[8] * d[0]) + (mat.m[9] * d[1]) + (mat.m[10] * d[2])};
    const float length = std::sqrt((out[0] * out[0]) + (out[1] * out[1]) + (out[2] * out[2]));
    if (length > 1e-6f) {
        out[0] /= length;
        out[1] /= length;
        out[2] /= length;
    }
    return out;
}

// Parsed NiAVObject-derived fields shared by NiNode and NiTriShape.
bool consumeMorrowindBoundingVolume(ByteCursor& cursor);

struct AvObjectFields {
    float translation[3] = {0, 0, 0};
    float rotation[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
    float scale = 1.0f;
    std::vector<std::int32_t> children;  // only meaningful for NiNode
    std::int32_t dataRef = -1;           // only meaningful for NiTriShape/NiTriStrips
    std::int32_t nameRef = -1;           // index into the header's string table
    std::vector<std::int32_t> properties;  // NiProperty refs (shader, alpha, material)
    // The block's own name. 20.0.0.4 and 4.0.0.2 store it inline here; the
    // Fallout generations store an index into the header string table instead,
    // so a caller wanting a name has to try this first and `nameRef` second.
    // Kept because one node name is load-bearing -- see kEditorMarkerNodeName.
    std::string name;
    // NiAVObject::flags, whichever width the generation stores. Bit 0 is
    // HIDDEN: the game does not draw the object or anything under it. Emitter
    // source meshes are the load-bearing case -- a particle system's emitter
    // SHAPE (emit*, pStripEmitter*, OrderedAlphaBound) is authored hidden and
    // referenced by the NiPSysMeshEmitter, and drawn literally some of them are
    // tens of thousands of units across.
    std::uint32_t flags = 0;
    // BSTriShape's skin ref (NiSkinInstance), -1 when the shape is not skinned.
    // A SKINNED BSTriShape CARRIES NO VERTICES OF ITS OWN -- its dataSize is 0
    // and the geometry lives in the NiSkinPartition two hops away, so this is
    // the only route to it. See linkSkinnedShapesToPartitions.
    std::int32_t skinRef = -1;
    // NiSwitchNode's authored initial child. -2 means this is not a switch;
    // -1 means the switch intentionally displays no child.
    std::int32_t switchChildIndex = -2;
};

// A NiNode named "EditorMarker" holds geometry the Construction Set draws and
// the game does not. It is a NAME, not a type or a flag: the block is a bare
// NiNode, and its flags word (0x0010 on dungeons\misc\collisionbox01.nif) does
// not distinguish it from any other node.
constexpr std::string_view kEditorMarkerNodeName = "EditorMarker";

// SKYRIM DROPPED NiAVObject'S PROPERTY ARRAY. Up to and including New Vegas,
// every NiAVObject carries `numProperties` + refs between `scale` and the
// collision-object ref. Skyrim removed it -- BSTriShape names its shader and
// alpha properties directly instead -- and nif.xml conditions the array on NOT
// (version 20.2.0.7 AND BSVersion > 34).
//
// The BSVersion alone decides it here because every generation with a BSVersion
// above 34 is 20.2.0.7: Oblivion is 11, Fallout 3 and New Vegas are 34, Skyrim
// SE is 100. Verified against a Whiterun BSFadeNode, where the collision ref
// (block 6) sits exactly where numProperties would be.
//
// Reading it wrongly does not fail loudly. `numChildren` is the next field, so
// a Skyrim NiNode would take its CHILD COUNT for a property count and then
// consume its children as property refs.
constexpr bool niAvObjectHasProperties(std::uint32_t userVersion2) {
    return userVersion2 <= 34u;
}

// Half-precision float, IEEE 754 binary16. Skyrim packs UVs (and, when the
// vertex is not full precision, positions) this way.
float decodeHalfFloat(std::uint16_t bits) {
    const std::uint32_t sign = static_cast<std::uint32_t>(bits & 0x8000u) << 16;
    const std::uint32_t exponent = (bits >> 10) & 0x1Fu;
    const std::uint32_t mantissa = bits & 0x03FFu;
    std::uint32_t out = 0;
    if (exponent == 0u) {
        if (mantissa == 0u) {
            out = sign;  // signed zero
        } else {
            // Subnormal: renormalize into a float32 normal.
            std::uint32_t shifted = mantissa;
            std::uint32_t e = 0;
            while ((shifted & 0x0400u) == 0u) {
                shifted <<= 1u;
                ++e;
            }
            shifted &= 0x03FFu;
            out = sign | ((127u - 15u - e + 1u) << 23u) | (shifted << 13u);
        }
    } else if (exponent == 0x1Fu) {
        out = sign | 0x7F800000u | (mantissa << 13u);  // inf / NaN
    } else {
        out = sign | ((exponent + 127u - 15u) << 23u) | (mantissa << 13u);
    }
    float result = 0.0f;
    std::memcpy(&result, &out, sizeof(result));
    return result;
}

// One BSShaderTextureSet: an array of texture paths, diffuse first, normal
// second, glow third. Paths are relative to Data\textures.
struct TextureSetBlock {
    std::vector<std::string> textures;
    bool valid = false;
};

bool readBsShaderTextureSet(ByteCursor& cursor, TextureSetBlock& out) {
    std::uint32_t count = 0;
    if (!cursor.read(count) || count > 64u) {
        return false;
    }
    out.textures.resize(count);
    for (std::string& text : out.textures) {
        if (!cursor.readSizedString<std::uint32_t>(text)) {
            return false;
        }
    }
    out.valid = true;
    return true;
}

// NiAlphaProperty: u16 flags then a u8 threshold. Bit 9 (0x200) is alpha test;
// bit 0 is alpha blend. Only the test flag maps onto this engine's cutout
// path, which is a discard in the fragment shader rather than sorted blending.
struct AlphaPropertyBlock {
    bool alphaTest = false;
    bool alphaBlend = false;
    ImportedBlendMode blendMode = ImportedBlendMode::Alpha;
    std::uint8_t alphaThreshold = 128;
    // AlphaFlags bits 10-12. Read for census only: the renderer's discard is
    // hardcoded to GREATER, so a shape declaring anything else is shaded wrong.
    std::uint8_t alphaTestFunction = 4;  // TEST_GREATER
    bool valid = false;
};

// NiStencilProperty. Only the draw mode is wanted: Fallout marks its thin alpha
// geometry -- window glass, foliage cards, awnings -- DRAW_BOTH, and rendering
// those single-sided loses whichever face happens to point away.
struct StencilPropertyBlock {
    bool valid = false;
    bool twoSided = false;
    // DRAW_CW: front face is the clockwise winding, the reverse of this
    // renderer's convention.
    bool reversedWinding = false;
    std::uint16_t drawMode = 0;
};

// BSShaderPPLightingProperty's texture-set ref, read by its real layout rather
// than searched for.
//
// This used to scan the block for any int32 that happened to index a
// BSShaderTextureSet, on the theory that "validated by type" made the search
// safe. It is not: the ref lives at block-relative offset 34, and offset 30
// holds Texture Clamp Mode, whose value is 3 in 54221 of 58608 retail blocks.
// Wherever block 3 also happened to be a texture set, the scan stopped on the
// clamp mode and returned the wrong texture — 275 shapes — and on
// BSShaderNoLightingProperty it grabbed the shaderType word at offset 14 for
// another 421. The sample that "confirmed" offset 30 had clamp mode 3 AND its
// texture set at block 3; the agreement was a collision, not a measurement.
//
//   NiObjectNET : nameRef u32, numExtraData u32, extraData refs, controller ref
//   NiProperty  : flags u16
//   BSShaderProperty      : shaderType u32, shaderFlags u32, shaderFlags2 u32,
//                           envMapScale f32
//   BSShaderLightingProperty : textureClampMode u32
//   BSShaderPPLightingProperty : textureSet ref  <-- what we want
//
// Leaves the cursor positioned immediately after textureClampMode, i.e. at the
// first field the concrete subclass adds. BSShaderPPLightingProperty puts a
// texture-set ref there; BSShaderNoLightingProperty puts a sized string.
bool readBsShaderLightingPrefix(ByteCursor& cursor) {
    std::int32_t nameRef = 0;
    if (!cursor.read(nameRef)) {
        return false;
    }
    std::uint32_t numExtraData = 0;
    if (!cursor.read(numExtraData) || numExtraData > 1024u) {
        return false;
    }
    for (std::uint32_t i = 0; i < numExtraData; ++i) {
        std::int32_t ref = 0;
        if (!cursor.read(ref)) {
            return false;
        }
    }
    std::int32_t controllerRef = 0;
    std::uint16_t flags = 0;
    std::uint32_t shaderType = 0;
    std::uint32_t shaderFlags = 0;
    std::uint32_t shaderFlags2 = 0;
    float envMapScale = 0.0f;
    std::uint32_t textureClampMode = 0;
    return cursor.read(controllerRef) && cursor.read(flags) && cursor.read(shaderType) &&
        cursor.read(shaderFlags) && cursor.read(shaderFlags2) && cursor.read(envMapScale) &&
        cursor.read(textureClampMode);
}

bool readBsShaderTextureSetRef(ByteCursor& cursor, std::int32_t& outTextureSetRef) {
    return readBsShaderLightingPrefix(cursor) && cursor.read(outTextureSetRef);
}

// BSShaderNoLightingProperty names its texture DIRECTLY, as a length-prefixed
// string, instead of pointing at a BSShaderTextureSet.
//
// READ THIS BEFORE ASSUMING IT MATTERS: it recovers ZERO textures on retail
// data. Measured over all 20746 NIFs in the retail archives, before and after
// this reader existed, `--nifs 30000` reports the same 63404 shapes with a
// diffuse and the same 4569 without. Every shape carrying one of these already
// gets its diffuse from another property on the same shape -- almost always a
// NiTexturingProperty resolved through NiSourceTexture, which is why adding
// that reader is what actually fixed the untextured effect meshes.
//
// The comment that used to sit here claimed 44 of 800 shapes in a Mojave cook
// lost their texture to this type. That was measured before the
// NiTexturingProperty path existed and has not been true since. Checked
// directly on meshes\effects\nv\sanddust\sanddust02.nif: both sStorm shapes
// resolve textures\effects\nv\dustStorm.dds with this reader deleted.
//
// What it does buy is a truthful diagnostic. unresolvedPropertyTypes is the
// list used to decide what to implement next, and this type was 3539 of its
// entries -- the largest by far, and every one of them a false lead. With the
// reader in, that drops to 2508, and those remaining are blocks whose fileName
// is legitimately the empty string (editor markers and similar), not holes.
// The types actually still costing textures are visible underneath it now:
// TallGrassShaderProperty (18), WaterShaderProperty (8), SkyShaderProperty (6),
// TileShaderProperty (5).
//
// Because it changes no geometry and no texture, it does NOT need a
// kCellBuildVersion bump -- invalidating every cached cell for a diagnostic
// would cost a full re-cook and buy nothing.
//
// It derives from BSShaderLightingProperty, so it shares the prefix walked by
// readBsShaderLightingPrefix above and puts a sized string exactly where
// BSShaderPPLightingProperty puts its texture-set ref -- fileName length at
// block-relative offset 34, characters at 38, then four falloff floats.
//
// This IS a computed offset, and two earlier attempts at one landed wrong, so
// it was verified against three retail blocks in
// meshes\effects\nv\sanddust\sanddust02.nif before being written. The block
// sizes close exactly on the layout, which a wrong offset cannot do:
//
//   block [50]  87 bytes = 38 + 33 (fileName) + 16 (4 falloff floats)
//   block [63]  54 bytes = 38 +  0 (empty)    + 16
//   block [70]  86 bytes = 38 + 32            + 16
//
// and envMapScale reads exactly 1.0f at offset 26 in all three. A scan was the
// alternative and is the weaker option here: these blocks begin with a nameRef
// into the header string table, so a scan accepting "the first word that
// resolves to a .dds path" returns the block's NAME on any file whose strings
// happen to include texture paths. The offset closes on arithmetic; the scan
// cannot be checked at all.
//
// NiTexturingProperty is a different problem and keeps the scan below. It
// reaches its texture through NiSourceTexture blocks rather than a texture set
// -- the older Gamebryo path, still used by retail FNV on cliffs and rock
// formations -- and those blocks put a ushort and a byte ahead of their refs,
// so the fields are genuinely misaligned rather than at a stable offset.

bool looksLikeDdsPath(const std::string& value) {
    if (value.size() < 5u || value.size() > 256u) {
        return false;
    }
    for (const char ch : value) {
        if (static_cast<unsigned char>(ch) < 0x20u || static_cast<unsigned char>(ch) > 0x7eu) {
            return false;
        }
    }
    std::string lowered = value;
    std::transform(lowered.begin(), lowered.end(), lowered.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
    });
    // .tga and .bmp are Morrowind's spelling for what ships as .dds -- see
    // normalizeTexturePath in asset_source.cc, which rewrites the extension.
    // Accepting them here is what lets the same scan find a NetImmerse mesh's
    // texture; rejecting them made every Morrowind shape come out untextured.
    return lowered.compare(lowered.size() - 4u, 4u, ".dds") == 0 ||
           lowered.compare(lowered.size() - 4u, 4u, ".tga") == 0 ||
           lowered.compare(lowered.size() - 4u, 4u, ".bmp") == 0;
}

// BSShaderNoLightingProperty's own field: a sized string holding the texture
// path, immediately after the shared BSShaderLightingProperty prefix. Empty
// strings are real (block [63] above) and are reported as "no texture" rather
// than as a parse failure.
bool readBsShaderNoLightingTexture(ByteCursor& cursor, std::string& outFileName) {
    if (!readBsShaderLightingPrefix(cursor)) {
        return false;
    }
    std::string fileName;
    if (!cursor.readSizedString<std::uint32_t>(fileName)) {
        return false;
    }
    if (!looksLikeDdsPath(fileName)) {
        return false;
    }
    outFileName = std::move(fileName);
    return true;
}

// A NiSourceTexture names its file either through the header string table or
// inline. Accept the first word that resolves either way to a texture path.
bool findSourceTextureFileName(
    ByteCursor& cursor,
    const std::vector<std::string>& strings,
    std::string& outFileName
) {
    // Byte stride, NOT 4-byte. These types put a ushort (flags) and a byte
    // (hasBaseTexture / useExternal) ahead of their refs, so everything after is
    // misaligned: the cliff NIF stores its texture as `01 08 00 00 00` -- a
    // useExternal byte then string index 8 -- and a 4-byte-aligned scan steps
    // clean over it. That misalignment is why three separate attempts to reach
    // these fields by computed offset all missed.
    for (std::size_t offset = 0; offset + sizeof(std::int32_t) <= cursor.size(); offset += 1u) {
        cursor.seekAbsolute(offset);
        std::int32_t candidate = 0;
        if (!cursor.read(candidate)) {
            break;
        }
        // Two spellings, because NiSourceTexture uses both across the retail
        // archives: an index into the header string table, or the path stored
        // inline as a length-prefixed string. Try the index first (cheap), then
        // the inline form. Both are accepted only if the result is a .dds path,
        // so neither can match by coincidence.
        if (candidate >= 0 && static_cast<std::size_t>(candidate) < strings.size() &&
            looksLikeDdsPath(strings[static_cast<std::size_t>(candidate)])) {
            outFileName = strings[static_cast<std::size_t>(candidate)];
            return true;
        }
        cursor.seekAbsolute(offset);
        std::string inlineText;
        if (cursor.readSizedString<std::uint32_t>(inlineText) && looksLikeDdsPath(inlineText)) {
            outFileName = std::move(inlineText);
            return true;
        }
    }
    return false;
}

// A NiTexturingProperty's base texture is a ref to a NiSourceTexture. Accept the
// first word that indexes a block we already resolved a path for.
bool findTexturingPropertySource(
    ByteCursor& cursor,
    const std::vector<std::string>& sourceTexturePaths,
    std::string& outFileName
) {
    // Byte stride, NOT 4-byte. These types put a ushort (flags) and a byte
    // (hasBaseTexture / useExternal) ahead of their refs, so everything after is
    // misaligned: the cliff NIF stores its texture as `01 08 00 00 00` -- a
    // useExternal byte then string index 8 -- and a 4-byte-aligned scan steps
    // clean over it. That misalignment is why three separate attempts to reach
    // these fields by computed offset all missed.
    for (std::size_t offset = 0; offset + sizeof(std::int32_t) <= cursor.size(); offset += 1u) {
        cursor.seekAbsolute(offset);
        std::int32_t candidate = 0;
        if (!cursor.read(candidate)) {
            break;
        }
        if (candidate < 0 || static_cast<std::size_t>(candidate) >= sourceTexturePaths.size()) {
            continue;
        }
        if (!sourceTexturePaths[static_cast<std::size_t>(candidate)].empty()) {
            outFileName = sourceTexturePaths[static_cast<std::size_t>(candidate)];
            return true;
        }
    }
    return false;
}

// The NiObjectNET prefix every NiProperty derives from, in all three shapes it
// takes. This used to be open-coded as the Fallout spelling only, which read an
// inline name's LENGTH as a name index and its bytes as the extra-data count --
// so every Oblivion and Morrowind alpha property was misparsed, and misparsed
// silently: the reader returns false, the shape keeps its default of "opaque",
// and an alpha-tested leaf renders as a solid green slab.
bool readNiObjectNetPrefix(ByteCursor& cursor, bool inlineNames, bool morrowind) {
    if (inlineNames) {
        std::string name;
        if (!cursor.readSizedString<std::uint32_t>(name)) {
            return false;
        }
    } else {
        std::int32_t nameRef = 0;
        if (!cursor.read(nameRef)) {
            return false;
        }
    }
    if (morrowind) {
        // ONE extra-data ref, the head of a linked list, rather than a count
        // and a list. The list form arrives at 10.0.1.0.
        return cursor.skip(4u) && cursor.skip(4u);
    }
    std::uint32_t numExtraData = 0;
    if (!cursor.read(numExtraData) || numExtraData > 1024u) {
        return false;
    }
    if (!cursor.skip(static_cast<std::size_t>(numExtraData) * 4u)) {
        return false;
    }
    return cursor.skip(4u);  // controller ref
}

bool readNiAlphaProperty(
    ByteCursor& cursor, std::uint32_t userVersion2, bool inlineNames, bool morrowind,
    AlphaPropertyBlock& out) {
    if (!readNiObjectNetPrefix(cursor, inlineNames, morrowind)) {
        return false;
    }
    (void)userVersion2;  // NiProperty flags stay 16-bit regardless
    std::uint16_t flags = 0;
    if (!cursor.read(flags)) {
        return false;
    }
    // NiAlphaProperty flags: bit 0 enables alpha BLENDING, bit 9 enables alpha
    // TESTING. Only the test bit used to be read, so a blended shape was
    // indistinguishable from an opaque one -- and the imported static path
    // could not blend, so glass panes and effect billboards drew as solid slabs.
    constexpr std::uint16_t kAlphaBlendBit = 0x0001u;
    constexpr std::uint16_t kAlphaTestBit = 0x0200u;
    const bool blendBit = (flags & kAlphaBlendBit) != 0u;
    out.alphaTest = (flags & kAlphaTestBit) != 0u;
    // nif.xml AlphaFlags: Test Func is bits 10-12, default TEST_GREATER.
    out.alphaTestFunction = static_cast<std::uint8_t>((flags >> 10) & 0x7u);

    // A surface that alpha-TESTS is a cutout, even when the blend bit is also
    // set -- and blend+test together is the single most common combination
    // Fallout ships. Retail Goodsprings:
    //
    //   0x12ec  blend=0 test=1   394 shapes   cutout
    //   0x12ed  blend=1 test=1   351 shapes   cutout, with blending also on
    //   0x10ed  blend=1 test=0    36 shapes   genuine transparency
    //   0x1242  blend=0 test=1    17 shapes   cutout
    //   0x1043  blend=1 test=0     1 shape    genuine transparency
    //
    // The test is what defines a cutout's silhouette; on those surfaces the
    // diffuse alpha channel is not an opacity ramp at all -- Bethesda's shaders
    // read it as a specular mask, so a building wall's alpha sits around 0.5
    // across the whole texture. Honouring the blend bit there drew 351 shapes
    // at half opacity and you could see straight through Goodsprings' walls.
    //
    // So: blended means blend WITHOUT test. That leaves 37 truly transparent
    // shapes in the region, which is about how much glass is actually there.
    out.alphaBlend = blendBit && !out.alphaTest;
    out.blendMode = out.alphaBlend && ((flags >> 1u) & 15u) == 6u &&
        ((flags >> 5u) & 15u) == 0u
        ? ImportedBlendMode::Additive : ImportedBlendMode::Alpha;

    // The threshold the test compares against, one byte after the flags.
    // Retail Goodsprings runs 0, 16, 32, 50, 60, 63, 64, 70, 80, 90, 92, 100,
    // 120, 124, 127, 128, 160 and 200, with 100 by far the most common -- so
    // the 0.5 every renderer hardcodes is wrong more often than right, and
    // being too high erodes thin cutouts (foliage, chain-link, grating).
    //
    // A truncated read keeps the neutral 128 rather than failing the property:
    // losing the shape's alpha mode entirely would be a much worse outcome
    // than shading it at the default threshold.
    std::uint8_t threshold = 128;
    if (cursor.read(threshold)) {
        out.alphaThreshold = threshold;
    }
    out.valid = true;
    return true;
}

bool readNiStencilProperty(
    ByteCursor& cursor, std::uint32_t version, bool inlineNames,
    StencilPropertyBlock& out) {
    const bool morrowind = version == kMorrowindNifVersion;
    if (!readNiObjectNetPrefix(cursor, inlineNames, morrowind)) {
        return false;
    }

    // Through Oblivion 20.0.0.5 this is NOT a packed StencilFlags word.
    // Gamebryo stores enabled as a byte followed by seven uint32 fields, the
    // last of which is FaceDrawMode. Reading the byte plus the low byte of the
    // compare function as a modern uint16 flags word made every Oblivion
    // DRAW_BOTH wall/floor single-sided. The meshes remained present, but their
    // camera-facing side was culled into large rectangular holes.
    if (version <= kOblivionNifVersion5) {
        if (version <= 0x0A000102u) {
            std::uint16_t legacyPropertyFlags = 0;
            if (!cursor.read(legacyPropertyFlags)) {
                return false;
            }
        }
        std::uint8_t enabled = 0;
        std::uint32_t stencilFunction = 0;
        std::uint32_t stencilRef = 0;
        std::uint32_t stencilMask = 0;
        std::uint32_t failAction = 0;
        std::uint32_t zFailAction = 0;
        std::uint32_t passAction = 0;
        std::uint32_t drawMode = 0;
        if (!cursor.read(enabled) || !cursor.read(stencilFunction) ||
            !cursor.read(stencilRef) || !cursor.read(stencilMask) ||
            !cursor.read(failAction) || !cursor.read(zFailAction) ||
            !cursor.read(passAction) || !cursor.read(drawMode)) {
            return false;
        }
        (void)enabled;
        (void)stencilFunction;
        (void)stencilRef;
        (void)stencilMask;
        (void)failAction;
        (void)zFailAction;
        (void)passAction;
        out.drawMode = static_cast<std::uint16_t>(drawMode & 0x3u);
        // DRAW_CCW_OR_BOTH (0) deliberately delegates the choice to the
        // application. Oblivion uses that legacy default on architectural
        // wall/floor sheets which must remain visible from either side. The
        // modern runtime has no per-title application default, so preserve the
        // retail result by selecting BOTH for this old unpacked representation.
        out.twoSided = out.drawMode == 0u || out.drawMode == 3u;
        out.reversedWinding = out.drawMode == 2u;
        out.valid = true;
        return true;
    }

    // From 20.1.0.3 onward the same fields are packed into StencilFlags.
    std::uint16_t flags = 0;
    if (!cursor.read(flags)) {
        return false;
    }
    // nif.xml's StencilFlags bitfield, for ver >= 20.1.0.3 (which Fallout's
    // 20.2.0.7 is): stencil enabled at bit 0 (width 1), fail action at 1 (3),
    // z-fail action at 4 (3), pass action at 7 (3), DRAW MODE AT 10 (width 2),
    // stencil function at 12 (3).
    //
    // Every NiStencilProperty in the retail Goodsprings set reads 0x4d80, which
    // decodes as enabled=0, fail=KEEP, zfail=KEEP, pass=INCREMENT, drawMode=3,
    // function=4. Draw mode 3 is DRAW_BOTH -- these blocks exist precisely to
    // say "two-sided", which is the whole reason to read them.
    //
    // Reading the draw mode at bit 13 instead yields 2 for that same word, i.e.
    // two-sided-never, silently and for every file. Do not adjust these
    // positions without re-dumping the flags against real data.
    constexpr std::uint16_t kDrawModeShift = 10u;
    constexpr std::uint16_t kDrawModeMask = 0x3u;
    constexpr std::uint16_t kDrawBoth = 3u;
    const std::uint16_t drawMode = (flags >> kDrawModeShift) & kDrawModeMask;
    out.twoSided = drawMode == kDrawBoth;
    // DRAW_CW (2) means the shape's front face is the CLOCKWISE winding, i.e.
    // the opposite of DRAW_CCW_OR_BOTH (0) / DRAW_CCW (1). Only twoSided used
    // to be read, so a DRAW_CW shape kept the default convention, the
    // back-face-culling pipeline culled its front faces, and the mesh looked
    // solid from one side and see-through from the other.
    constexpr std::uint16_t kDrawCw = 2u;
    out.reversedWinding = drawMode == kDrawCw;
    out.drawMode = drawMode;
    out.valid = true;
    return true;
}

// Reads the NiObjectNET + NiAVObject fields common to NiNode and
// NiTriShape/NiTriStrips. Only reads through `scale` + property/collision
// refs — callers resume via the block's declared size, not by continuing
// this cursor, so anything after this point (children, data ref, ...) is
// read separately per block type. Returns false only on truncation this
// early in the block, which should not happen for a well-formed file.
bool readAvObjectPrefix(
    ByteCursor& cursor, std::uint32_t userVersion2, bool inlineNames, bool morrowind,
    AvObjectFields& out) {
    // 4.0.0.2's NiAVObject differs in four places, and none of them is the
    // header: extra data is ONE ref rather than a counted list, velocity sits
    // between scale and the property list, the bounds flag is a four-byte bool,
    // and there is no collision-object ref at all.
    if (morrowind) {
        std::string name;
        if (!cursor.readSizedString<std::uint32_t>(name)) {
            return false;
        }
        out.name = std::move(name);
        out.nameRef = -1;
        if (!cursor.skip(4u) || !cursor.skip(4u)) {  // extra-data ref, controller ref
            return false;
        }
        std::uint16_t flags16 = 0;
        if (!cursor.read(flags16) || !cursor.read(out.translation) ||
            !cursor.read(out.rotation) || !cursor.read(out.scale) || !cursor.skip(12u)) {
            return false;
        }
        out.flags = flags16;
        std::uint32_t numProperties = 0;
        if (!cursor.read(numProperties)) {
            return false;
        }
        const std::size_t remaining = cursor.size() - cursor.pos();
        if (static_cast<std::size_t>(numProperties) * sizeof(std::int32_t) > remaining) {
            return false;
        }
        for (std::uint32_t i = 0; i < numProperties; ++i) {
            std::int32_t ref = 0;
            if (!cursor.read(ref)) {
                return false;
            }
            out.properties.push_back(ref);
        }
        std::uint32_t hasBounds = 0;
        if (!cursor.read(hasBounds)) {
            return false;
        }
        return hasBounds == 0u || consumeMorrowindBoundingVolume(cursor);
    }
    // 20.0.0.4 has no string table, so the name is stored inline here rather
    // than as an index into one. This is the single most invasive difference
    // between the two header families: it changes the FIRST field of nearly
    // every block, so getting it wrong desynchronizes everything after it.
    if (inlineNames) {
        std::string name;
        if (!cursor.readSizedString<std::uint32_t>(name)) {
            return false;
        }
        out.name = std::move(name);
        out.nameRef = -1;
    } else if (!cursor.read(out.nameRef)) {
        return false;
    }
    std::uint32_t numExtraData = 0;
    if (!cursor.read(numExtraData)) {
        return false;
    }
    for (std::uint32_t i = 0; i < numExtraData; ++i) {
        std::int32_t ref = 0;
        if (!cursor.read(ref)) {
            return false;
        }
    }
    std::int32_t controllerRef = 0;
    if (!cursor.read(controllerRef)) {
        return false;
    }
    // NiAVObject::flags widened from ushort to uint at userVersion2 > 26.
    // Fallout: New Vegas writes 34, so this is a uint for every retail mesh.
    // Reading it as a ushort shifts everything after it by two bytes: verified
    // on clutter\RorchachTest\PipBoyCard01.nif, where the u16 reading yields
    // scale=2.3e-41 and numProperties=16256, and the u32 reading yields
    // scale=1.0, numProperties=0, numChildren=1. The bad parse made
    // readNiNode fail outright, which left the file with no root node and so
    // emitted no geometry at all — silently, because an empty model is not an
    // error.
    if (userVersion2 > 26u) {
        std::uint32_t flags32 = 0;
        if (!cursor.read(flags32)) {
            return false;
        }
        out.flags = flags32;
    } else {
        std::uint16_t flags16 = 0;
        if (!cursor.read(flags16)) {
            return false;
        }
        out.flags = flags16;
    }
    if (!cursor.read(out.translation)) {
        return false;
    }
    if (!cursor.read(out.rotation)) {
        return false;
    }
    if (!cursor.read(out.scale)) {
        return false;
    }
    if (niAvObjectHasProperties(userVersion2)) {
        std::uint32_t numProperties = 0;
        if (!cursor.read(numProperties)) {
            return false;
        }
        // Kept, not discarded: these refs are how a shape reaches its
        // BSShaderPPLightingProperty (-> BSShaderTextureSet) and NiAlphaProperty.
        for (std::uint32_t i = 0; i < numProperties; ++i) {
            std::int32_t ref = 0;
            if (!cursor.read(ref)) {
                return false;
            }
            out.properties.push_back(ref);
        }
    }
    std::int32_t collisionRef = 0;
    if (!cursor.read(collisionRef)) {
        return false;
    }
    return true;
}

// Returns false when the block does not look like an NiNode, which is now a
// LOAD-BEARING answer rather than a rare truncation report: the caller uses it
// to decide whether a block is a node at all, in place of matching its type
// NAME. Measured justification for that move, from --footers over 20000 retail
// meshes: BSMasterParticleSystem is NiNode-derived and is the ROOT of 38
// models, yet it neither appears in any allowlist nor ends in "Node", so no
// name-based rule recognizes it -- while NiCamera is a root that is NOT a node
// and must be rejected. The name simply does not carry the information; the
// layout does.
//
// The checks are deliberately STRUCTURAL rather than numeric. A desync shows up
// as a child count that cannot fit in the block long before it shows up as an
// implausible float, and a numeric tolerance risks rejecting a legitimate node
// -- which costs a whole model, the exact outcome this file is trying to avoid.
bool readNiNode(
    ByteCursor& cursor, std::uint32_t userVersion2, bool inlineNames, bool morrowind,
    AvObjectFields& out, std::string_view typeName = {}) {
    if (!readAvObjectPrefix(cursor, userVersion2, inlineNames, morrowind, out)) {
        return false;
    }
    std::uint32_t numChildren = 0;
    if (!cursor.read(numChildren)) {
        return false;
    }
    // Bound the count against what is actually left in the block BEFORE
    // resizing. Unbounded, a desynchronized read of 0xFFFFFFFF here asks for a
    // ~17 GB allocation and takes the process down, on nothing worse than a
    // malformed mod asset -- the vector was previously sized from this value
    // and only then discovered to be unreadable, one element at a time.
    const std::size_t remaining = cursor.size() - cursor.pos();
    if (static_cast<std::size_t>(numChildren) * sizeof(std::int32_t) > remaining) {
        return false;
    }
    out.children.resize(numChildren);
    for (std::int32_t& child : out.children) {
        if (!cursor.read(child)) {
            return false;
        }
    }
    // The effects list follows and is unused -- the caller resumes at the
    // block's declared end regardless -- but its COUNT must still be there.
    // Requiring those 4 bytes is what gives this function teeth as a
    // recognizer: a non-node block that happened to survive the field walk
    // this far almost never lands with exactly enough room left.
    //
    // Note a `pos() > size()` check could never fire: the cursor spans exactly
    // this block, and reads refuse to run past its end (the same argument the
    // geometry reader's own comment makes). A minimum-trailer check is the
    // form that actually asserts something here.
    std::uint32_t numEffects = 0u;
    if (!cursor.read(numEffects) ||
        static_cast<std::size_t>(numEffects) * sizeof(std::int32_t) >
            (cursor.size() - cursor.pos())) {
        return false;
    }
    if (!cursor.skip(static_cast<std::size_t>(numEffects) * sizeof(std::int32_t))) {
        return false;
    }
    if (typeName == "NiSwitchNode") {
        if (morrowind) {
            // NetImmerse 4.0.0.2 stores only the signed initial-child index.
            // The 16-bit switch flags were added in later NIF generations.
            // Reading the modern six-byte tail here consumed two bytes from
            // the next block (or failed at end-of-block) and dropped the whole
            // switched subtree. Tamriel Rebuilt uses these nodes extensively
            // for exterior architecture, including the Narsis arena/temples.
            std::int32_t initialChild = -1;
            if (!cursor.read(initialChild)) {
                return false;
            }
            out.switchChildIndex = initialChild;
        } else {
            std::uint16_t switchFlags = 0u;
            std::uint32_t initialChild = 0xffffffffu;
            if (!cursor.read(switchFlags) || !cursor.read(initialChild)) {
                return false;
            }
            (void)switchFlags;
            out.switchChildIndex = static_cast<std::int32_t>(initialChild);
        }
    }
    return true;
}

bool readNiTriBasedGeom(
    ByteCursor& cursor, std::uint32_t userVersion2, bool inlineNames, bool morrowind,
    AvObjectFields& out) {
    if (!readAvObjectPrefix(cursor, userVersion2, inlineNames, morrowind, out)) {
        return false;
    }
    if (!cursor.read(out.dataRef)) {
        return false;
    }
    // Skin instance ref and any trailing material-data fields follow;
    // unused, and the caller resumes at the block's declared end.
    return true;
}

struct GeometryBlock {
    // Kept explicitly because BSDynamicTriShape can store positions in the
    // shape's dynamic tail while its NiSkinPartition stores every other
    // vertex attribute. In that case positions is deliberately empty here,
    // but the partition still has a real vertex count.
    std::size_t vertexCount = 0;
    std::vector<float> positions;
    std::vector<float> normals;
    std::vector<float> uvs;  // selected/default UV set, 2 floats per vertex
    std::vector<std::vector<float>> uvSets; // TES3/TES4 authored sets
    // RGBA per vertex, 0-1. Empty when the source stored none, which is the
    // common case -- most meshes carry no vertex colour at all.
    //
    // THE ALPHA IS THE POINT. Bethesda feathers a placed road, path or dirt
    // patch into the ground beneath it with per-vertex alpha on an
    // alpha-blended shape; the diffuse texture is fully opaque, so nothing
    // about the TEXTURE says the edges should fade. Dropping this channel
    // renders every such mesh as a hard-edged slab sitting on the terrain,
    // which reads as a z-fighting or decal problem rather than as a missing
    // vertex attribute.
    std::vector<float> colors;
    std::vector<std::uint32_t> triangleIndices;
    // Skyrim NiSkinPartition stores the influences alongside its shared
    // packed vertex buffer. Indices address the NiSkinInstance's bone list;
    // four slots per vertex, matching NifSkinnedShape and the GPU format.
    std::vector<std::uint16_t> boneIndices;
    std::vector<float> boneWeights;
    std::uint32_t outOfRangeTriangles = 0;
    std::uint32_t degenerateTriangles = 0;
    bool valid = false;
};

// Drops triangles that name a vertex this block does not have, and triangles
// with two equal indices.
//
// The bounds check is the load-bearing one, and it has to happen HERE rather
// than downstream: by the time shapes are merged into one vertex buffer an
// out-of-range index is indistinguishable from a valid one pointing at a
// neighbour's vertex, and the result is a triangle stretched between two
// unrelated meshes. Neither reader validated this -- the strip path could not,
// because it does not know the vertex count until the prefix has been read, and
// the explicit-list path simply never did.
//
// Dropping the individual triangle rather than failing the shape is deliberate:
// one bad index in a rock should cost one triangle, not the rock.
void rejectUnusableTriangles(GeometryBlock& out) {
    const std::size_t vertexCount = out.vertexCount != 0u
        ? out.vertexCount
        : out.positions.size() / 3u;
    std::vector<std::uint32_t> kept;
    kept.reserve(out.triangleIndices.size());
    for (std::size_t i = 0; i + 2u < out.triangleIndices.size(); i += 3u) {
        const std::uint32_t a = out.triangleIndices[i];
        const std::uint32_t b = out.triangleIndices[i + 1u];
        const std::uint32_t c = out.triangleIndices[i + 2u];
        if (a >= vertexCount || b >= vertexCount || c >= vertexCount) {
            ++out.outOfRangeTriangles;
            continue;
        }
        if (a == b || b == c || a == c) {
            ++out.degenerateTriangles;
            continue;
        }
        kept.push_back(a);
        kept.push_back(b);
        kept.push_back(c);
    }
    // A trailing partial triangle is not a triangle; the loop above already
    // leaves it out, and keeping it would hand the renderer two thirds of one.
    out.triangleIndices = std::move(kept);
}

// Bethesda content occasionally carries triangle order that disagrees with its
// authored vertex normals. The original renderers tolerated more of these
// meshes, but an explicit back-face-culling pipeline does not: an entire wall
// or floor can disappear from the intended side even though all vertices are
// present. Requiring a 3:1 weighted majority avoids changing meshes with
// hard-edge seams, mixed intentional facings, or noisy/invalid normals.
bool repairWindingFromNormalsImpl(NifShape& shape) {
    if (shape.positions.empty() || shape.normals.size() != shape.positions.size() ||
        shape.triangleIndices.size() < 3u) {
        return false;
    }

    double alignedWeight = 0.0;
    double opposedWeight = 0.0;
    std::size_t usableTriangles = 0;
    const std::size_t vertexCount = shape.positions.size() / 3u;
    for (std::size_t i = 0; i + 2u < shape.triangleIndices.size(); i += 3u) {
        const std::uint32_t ia = shape.triangleIndices[i];
        const std::uint32_t ib = shape.triangleIndices[i + 1u];
        const std::uint32_t ic = shape.triangleIndices[i + 2u];
        if (ia >= vertexCount || ib >= vertexCount || ic >= vertexCount) {
            continue;
        }

        const auto component = [](const std::vector<float>& values,
                                  std::uint32_t vertex, std::size_t axis) {
            return static_cast<double>(values[(static_cast<std::size_t>(vertex) * 3u) + axis]);
        };
        const double abx = component(shape.positions, ib, 0u) - component(shape.positions, ia, 0u);
        const double aby = component(shape.positions, ib, 1u) - component(shape.positions, ia, 1u);
        const double abz = component(shape.positions, ib, 2u) - component(shape.positions, ia, 2u);
        const double acx = component(shape.positions, ic, 0u) - component(shape.positions, ia, 0u);
        const double acy = component(shape.positions, ic, 1u) - component(shape.positions, ia, 1u);
        const double acz = component(shape.positions, ic, 2u) - component(shape.positions, ia, 2u);
        const double faceX = (aby * acz) - (abz * acy);
        const double faceY = (abz * acx) - (abx * acz);
        const double faceZ = (abx * acy) - (aby * acx);
        const double normalX = component(shape.normals, ia, 0u) +
                               component(shape.normals, ib, 0u) +
                               component(shape.normals, ic, 0u);
        const double normalY = component(shape.normals, ia, 1u) +
                               component(shape.normals, ib, 1u) +
                               component(shape.normals, ic, 1u);
        const double normalZ = component(shape.normals, ia, 2u) +
                               component(shape.normals, ib, 2u) +
                               component(shape.normals, ic, 2u);
        const double alignment = (faceX * normalX) + (faceY * normalY) + (faceZ * normalZ);
        if (std::abs(alignment) <= 1.0e-10) {
            continue;
        }
        ++usableTriangles;
        if (alignment > 0.0) {
            alignedWeight += alignment;
        } else {
            opposedWeight -= alignment;
        }
    }

    if (usableTriangles < 2u || opposedWeight <= alignedWeight * 3.0) {
        return false;
    }
    for (std::size_t i = 0; i + 2u < shape.triangleIndices.size(); i += 3u) {
        std::swap(shape.triangleIndices[i + 1u], shape.triangleIndices[i + 2u]);
    }
    return true;
}

// Unpacks one BSVertexData array -- the format BSTriShape and NiSkinPartition
// both use. See readBsTriShape for how the descriptor is laid out and why
// position precision is taken from the stride rather than from the flag.
bool readPackedVertexData(
    ByteCursor& cursor, std::uint64_t descriptor, std::size_t vertexSize,
    std::size_t vertexCount, GeometryBlock& outGeometry,
    bool requirePositions = true, bool forceFullPrecisionPositions = false) {
    const auto nibbleBytes = [descriptor](unsigned shift) {
        return static_cast<std::size_t>((descriptor >> shift) & 0xFull) * 4u;
    };
    const std::size_t uvOffset = nibbleBytes(8u);
    const std::size_t normalOffset = nibbleBytes(16u);
    const std::size_t colorOffset = nibbleBytes(24u);
    const std::uint32_t vertexFlags = static_cast<std::uint32_t>((descriptor >> 44u) & 0xFFFull);
    constexpr std::uint32_t kHasVertices = 0x0001u;
    constexpr std::uint32_t kHasUvs = 0x0002u;
    constexpr std::uint32_t kHasNormals = 0x0008u;
    constexpr std::uint32_t kHasColors = 0x0020u;
    constexpr std::uint32_t kFullPrecision = 0x0400u;
    const bool hasPositions = (vertexFlags & kHasVertices) != 0u;
    if ((requirePositions && !hasPositions) || vertexCount == 0u) {
        return false;
    }
    // Skyrim SE's reader forces Full_Precision for every BSVertexData stream,
    // even though the serialized descriptor does not set that bit. Most static
    // meshes hid this because their normal/tangent/color channels make the
    // stride 28 or 32 bytes. Terrain BTR vertices contain only float3 + padding
    // + half2 UVs (20 bytes), so using stride as the only precision test reads
    // each float's low half as zero and collapses the terrain in X/Z.
    const bool fullPrecision = forceFullPrecisionPositions ||
        (vertexFlags & kFullPrecision) != 0u || vertexSize >= 28u;
    const std::size_t positionBytes = fullPrecision ? 12u : 6u;
    if (positionBytes > vertexSize) {
        return false;
    }
    const bool hasUvs = (vertexFlags & kHasUvs) != 0u && uvOffset + 4u <= vertexSize;
    const bool hasNormals = (vertexFlags & kHasNormals) != 0u && normalOffset + 3u <= vertexSize;
    // Four unsigned bytes, RGBA. The offset nibble is only meaningful when the
    // flag is set -- a shape without colours leaves that nibble at whatever the
    // exporter wrote, so the flag is checked first and the bound second.
    const bool hasColors = (vertexFlags & kHasColors) != 0u && colorOffset + 4u <= vertexSize;

    std::vector<std::uint8_t> vertexBytes(vertexCount * vertexSize);
    if (!cursor.readBytes(vertexBytes.data(), vertexBytes.size())) {
        return false;
    }
    outGeometry.vertexCount = vertexCount;
    if (hasPositions) {
        outGeometry.positions.resize(vertexCount * 3u);
    }
    if (hasNormals) {
        outGeometry.normals.resize(vertexCount * 3u);
    }
    if (hasUvs) {
        outGeometry.uvs.resize(vertexCount * 2u);
    }
    if (hasColors) {
        outGeometry.colors.resize(vertexCount * 4u);
    }
    for (std::size_t v = 0; v < vertexCount; ++v) {
        const std::uint8_t* vertex = vertexBytes.data() + (v * vertexSize);
        if (hasPositions) {
            for (int axis = 0; axis < 3; ++axis) {
                float value = 0.0f;
                if (fullPrecision) {
                    std::memcpy(&value, vertex + (axis * 4), sizeof(value));
                } else {
                    std::uint16_t half = 0;
                    std::memcpy(&half, vertex + (axis * 2), sizeof(half));
                    value = decodeHalfFloat(half);
                }
                outGeometry.positions[(v * 3u) + static_cast<std::size_t>(axis)] = value;
            }
        }
        if (hasNormals) {
            for (int axis = 0; axis < 3; ++axis) {
                // Unsigned byte over [-1, 1], the packing Bethesda uses for
                // normals everywhere else too.
                const float encoded = static_cast<float>(vertex[normalOffset + axis]) / 255.0f;
                outGeometry.normals[(v * 3u) + static_cast<std::size_t>(axis)] =
                    (encoded * 2.0f) - 1.0f;
            }
        }
        if (hasUvs) {
            for (int axis = 0; axis < 2; ++axis) {
                std::uint16_t half = 0;
                std::memcpy(&half, vertex + uvOffset + (axis * 2), sizeof(half));
                outGeometry.uvs[(v * 2u) + static_cast<std::size_t>(axis)] = decodeHalfFloat(half);
            }
        }
        if (hasColors) {
            for (int channel = 0; channel < 4; ++channel) {
                outGeometry.colors[(v * 4u) + static_cast<std::size_t>(channel)] =
                    static_cast<float>(vertex[colorOffset + channel]) / 255.0f;
            }
        }
    }
    return true;
}

// BSTriShape: Skyrim's merger of NiTriShape and NiTriShapeData into one block,
// with the vertex data packed behind a descriptor instead of stored as parallel
// arrays. It is the ONE block that stood between this reader and Skyrim static
// geometry -- everything downstream (CellSceneBuilder, ImportedScene, the render
// path, DDS) is already generation-independent.
//
// Layout after the NiAVObject prefix, verified byte-by-byte against
// architecture\whiterun\wrinteriors\wrcastle\wrintcastlepiece02.nif:
//
//   bounding sphere   center vec3 + radius float
//   skin / shader / alpha   three refs; the shader ref is how this shape reaches
//                           its BSLightingShaderProperty, since Skyrim removed
//                           NiAVObject's property array
//   vertex descriptor uint64
//   numTriangles      uint16
//   numVertices       uint16
//   dataSize          uint32   -- equals numVertices*vertexSize + numTriangles*6
//   vertex data       numVertices * vertexSize
//   triangles         numTriangles * 3 uint16
//
// The DESCRIPTOR is the part worth stating plainly, because reading it wrongly
// yields plausible garbage rather than a failure. Its low nibbles are byte
// offsets DIVIDED BY FOUR: bits 0-3 the vertex stride, 8-11 the UV offset,
// 16-19 the normal, 20-23 the tangent, 24-27 the colour. Bits 44-55 are the
// field-presence flags.
//
// POSITION PRECISION IS TAKEN FROM THE STRIDE, NOT FROM THE FULL-PRECISION
// FLAG, and that was a correction. Censused over 107 BSTriShape blocks in 40
// Whiterun meshes, every one has flags 0x1b or 0x3b -- neither sets the
// documented Full_Precision bit (0x400) -- and every one nevertheless stores
// three full floats: vertex 0 read as float3 lands inside the block's own
// declared bounding sphere, and the declared dataSize only balances at a 28- or
// 32-byte stride. Trusting the flag would have halved every position.
//
// The oracle for the whole walk is the triangle bounds check, per this
// project's usual rule: 10838 triangles across those 107 shapes, zero
// out-of-range and zero degenerate.
bool readBsTriShape(
    ByteCursor& cursor, std::uint32_t userVersion2, bool inlineNames, bool morrowind,
    AvObjectFields& outFields, GeometryBlock& outGeometry, bool dynamicShape = false) {
    if (!readAvObjectPrefix(cursor, userVersion2, inlineNames, morrowind, outFields)) {
        return false;
    }
    if (!cursor.skip(16u)) {  // bounding sphere: center + radius
        return false;
    }
    std::int32_t skinRef = 0;
    std::int32_t shaderRef = 0;
    std::int32_t alphaRef = 0;
    if (!cursor.read(skinRef) || !cursor.read(shaderRef) || !cursor.read(alphaRef)) {
        return false;
    }
    // Fed into the same list the older generations fill from NiAVObject, so the
    // caller's property-resolution loop needs no Skyrim branch at all.
    if (shaderRef >= 0) {
        outFields.properties.push_back(shaderRef);
    }
    if (alphaRef >= 0) {
        outFields.properties.push_back(alphaRef);
    }
    outFields.skinRef = skinRef;

    std::uint64_t descriptor = 0;
    std::uint16_t numTriangles = 0;
    std::uint16_t numVertices = 0;
    std::uint32_t dataSize = 0;
    if (!cursor.read(descriptor) || !cursor.read(numTriangles) || !cursor.read(numVertices) ||
        !cursor.read(dataSize)) {
        return false;
    }
    const std::size_t vertexSize = static_cast<std::size_t>(descriptor & 0xFull) * 4u;
    outGeometry.vertexCount = numVertices;
    if (dataSize != 0u && numVertices != 0u && vertexSize != 0u) {
        // The declared size has to balance, or the descriptor was misread and
        // every offset inside it is nonsense. Dynamic face shapes are allowed
        // to omit positions from this packed stream; their float4 positions
        // follow in the BSDynamicTriShape tail below.
        const std::size_t expected =
            (static_cast<std::size_t>(numVertices) * vertexSize) +
            (static_cast<std::size_t>(numTriangles) * 6u);
        if (expected != static_cast<std::size_t>(dataSize) ||
            !readPackedVertexData(cursor, descriptor, vertexSize, numVertices,
                                  outGeometry, !dynamicShape, userVersion2 == 100u)) {
            return false;
        }

        outGeometry.triangleIndices.reserve(static_cast<std::size_t>(numTriangles) * 3u);
        for (std::size_t t = 0; t < numTriangles; ++t) {
            std::uint16_t a = 0;
            std::uint16_t b = 0;
            std::uint16_t c = 0;
            if (!cursor.read(a) || !cursor.read(b) || !cursor.read(c)) {
                return false;
            }
            outGeometry.triangleIndices.push_back(a);
            outGeometry.triangleIndices.push_back(b);
            outGeometry.triangleIndices.push_back(c);
        }
        rejectUnusableTriangles(outGeometry);
        outGeometry.valid = !outGeometry.triangleIndices.empty();
    } else if (skinRef < 0) {
        // A skinned banner legitimately stores all geometry in its partition;
        // an empty unskinned shape has nothing the renderer can use.
        return false;
    }

    // Skyrim SE adds a particle-data tail to every BSTriShape. It is normally
    // empty; consume it so the following BSDynamicTriShape data is read at the
    // right offset. The arrays are half3 positions, half3 normals and u16
    // triangle indices when present.
    if (userVersion2 == 100u) {
        std::uint32_t particleDataSize = 0;
        if (!cursor.read(particleDataSize)) {
            return false;
        }
        if (particleDataSize != 0u &&
            !cursor.skip((static_cast<std::size_t>(numVertices) * 12u) +
                         (static_cast<std::size_t>(numTriangles) * 6u))) {
            return false;
        }
    }

    if (dynamicShape) {
        std::uint32_t dynamicDataSize = 0;
        if (!cursor.read(dynamicDataSize) ||
            dynamicDataSize < static_cast<std::uint32_t>(numVertices) * 16u) {
            return false;
        }
        outGeometry.positions.resize(static_cast<std::size_t>(numVertices) * 3u);
        for (std::size_t v = 0; v < numVertices; ++v) {
            float position[4]{};
            for (float& component : position) {
                if (!cursor.read(component)) {
                    return false;
                }
            }
            outGeometry.positions[(v * 3u) + 0u] = position[0];
            outGeometry.positions[(v * 3u) + 1u] = position[1];
            outGeometry.positions[(v * 3u) + 2u] = position[2];
        }
    }
    return outGeometry.valid || skinRef >= 0;
}

// NiSkinInstance: the hop from a skinned BSTriShape to its geometry. Only the
// second field is wanted here -- data(4), SKIN PARTITION(4), skeleton root(4),
// bone count + bone refs.
bool readNiSkinInstancePartitionRef(ByteCursor& cursor, std::int32_t& outPartitionRef) {
    std::int32_t dataRef = 0;
    return cursor.read(dataRef) && cursor.read(outPartitionRef);
}

// Shared with the older NiSkinData path below. Defined near the skinned-mesh
// assembler; declared here because Skyrim's partition reader reaches it first.
void reduceInfluences(
    std::vector<std::pair<std::uint16_t, float>>& influences, bool& outTruncated);

// NiSkinPartition, Skyrim's layout: ONE shared vertex buffer for the whole
// block, in exactly the BSVertexData packing BSTriShape uses, followed by the
// partitions -- which in this generation each carry their own trailing triangle
// list indexing that shared buffer.
//
// Verified against clutter\banners\genericbannerred01.nif: 35 vertices at a
// 44-byte stride, one partition of 48 triangles, and the trailing list lands
// exactly on the block's last byte (288 needed, 288 left). That exact fit is the
// check that the variable-length walk in between -- bone list, vertex map,
// per-vertex weights, strips, faces, bone indices, each behind its own presence
// byte -- came out on the right offset. The file also stores the same triangles
// EARLIER, before the bone indices, and both copies agree: zero out-of-range and
// zero degenerate either way.
bool readNiSkinPartitionGeometry(ByteCursor& cursor, GeometryBlock& outGeometry) {
    std::uint32_t partitionCount = 0;
    std::uint32_t dataSize = 0;
    std::uint32_t vertexSize = 0;
    std::uint64_t descriptor = 0;
    if (!cursor.read(partitionCount) || !cursor.read(dataSize) || !cursor.read(vertexSize) ||
        !cursor.read(descriptor)) {
        return false;
    }
    if (vertexSize < 12u || dataSize == 0u || (dataSize % vertexSize) != 0u) {
        return false;
    }
    const std::size_t vertexCount = dataSize / vertexSize;
    // FaceGen partitions intentionally omit positions: they live in the
    // BSDynamicTriShape tail. Still decode UVs/normals and, below, topology and
    // weights so the skinned assembler can combine the two halves.
    if (!readPackedVertexData(cursor, descriptor, vertexSize, vertexCount,
                              outGeometry, false)) {
        return false;
    }

    std::vector<std::vector<std::pair<std::uint16_t, float>>> influences(vertexCount);

    for (std::uint32_t partition = 0; partition < partitionCount; ++partition) {
        std::uint16_t header[5] = {0, 0, 0, 0, 0};
        for (std::uint16_t& field : header) {
            if (!cursor.read(field)) {
                return false;
            }
        }
        const std::uint16_t triangleCount = header[1];
        const std::uint16_t boneCount = header[2];
        const std::uint16_t stripCount = header[3];
        const std::uint16_t weightsPerVertex = header[4];
        const std::size_t partitionVertices = header[0];
        std::vector<std::uint16_t> partitionBones(boneCount);
        for (std::uint16_t& bone : partitionBones) {
            if (!cursor.read(bone)) {
                return false;
            }
        }
        // Each of these is a presence byte followed by the array it guards.
        std::uint8_t present = 0;
        if (!cursor.read(present)) {
            return false;
        }
        std::vector<std::uint16_t> vertexMap(partitionVertices);
        for (std::size_t v = 0; v < partitionVertices; ++v) {
            vertexMap[v] = static_cast<std::uint16_t>(v);
        }
        if (present != 0u) {
            for (std::uint16_t& vertex : vertexMap) {
                if (!cursor.read(vertex)) {
                    return false;
                }
            }
        }
        if (!cursor.read(present)) {
            return false;
        }
        const bool hasWeights = present != 0u;
        std::vector<float> partitionWeights(partitionVertices * weightsPerVertex, 0.0f);
        if (hasWeights) {
            for (float& weight : partitionWeights) {
                if (!cursor.read(weight)) {
                    return false;
                }
            }
        }
        if (!cursor.skip(static_cast<std::size_t>(stripCount) * 2u)) {  // strip lengths
            return false;
        }
        if (!cursor.read(present)) {  // has faces
            return false;
        }
        if (present != 0u && stripCount == 0u &&
            !cursor.skip(static_cast<std::size_t>(triangleCount) * 6u)) {
            return false;
        }
        if (!cursor.read(present)) {
            return false;
        }
        const bool hasBoneIndices = present != 0u;
        std::vector<std::uint8_t> partitionBoneIndices(
            partitionVertices * weightsPerVertex, 0u);
        if (hasBoneIndices && !cursor.readBytes(
                partitionBoneIndices.data(), partitionBoneIndices.size())) {
            return false;
        }
        if (hasWeights && hasBoneIndices) {
            for (std::size_t v = 0; v < partitionVertices; ++v) {
                const std::size_t sharedVertex = vertexMap[v];
                if (sharedVertex >= influences.size()) {
                    continue;
                }
                for (std::size_t w = 0; w < weightsPerVertex; ++w) {
                    const std::size_t slot = (v * weightsPerVertex) + w;
                    const float weight = partitionWeights[slot];
                    const std::uint8_t localBone = partitionBoneIndices[slot];
                    if (weight <= 0.0f || localBone >= partitionBones.size()) {
                        continue;
                    }
                    const std::uint16_t skinBone = partitionBones[localBone];
                    auto& vertexInfluences = influences[sharedVertex];
                    const auto duplicate = std::find_if(
                        vertexInfluences.begin(), vertexInfluences.end(),
                        [skinBone](const auto& influence) { return influence.first == skinBone; });
                    if (duplicate == vertexInfluences.end()) {
                        vertexInfluences.emplace_back(skinBone, weight);
                    } else {
                        duplicate->second = std::max(duplicate->second, weight);
                    }
                }
            }
        }
        // Skyrim's tail: an unknown short, the vertex descriptor again, then the
        // triangles this partition actually draws.
        if (!cursor.skip(2u + 8u)) {
            return false;
        }
        for (std::uint16_t triangle = 0; triangle < triangleCount; ++triangle) {
            std::uint16_t a = 0;
            std::uint16_t b = 0;
            std::uint16_t c = 0;
            if (!cursor.read(a) || !cursor.read(b) || !cursor.read(c)) {
                return false;
            }
            outGeometry.triangleIndices.push_back(a);
            outGeometry.triangleIndices.push_back(b);
            outGeometry.triangleIndices.push_back(c);
        }
    }
    outGeometry.boneIndices.assign(vertexCount * kNifMaxBoneInfluences, 0u);
    outGeometry.boneWeights.assign(vertexCount * kNifMaxBoneInfluences, 0.0f);
    for (std::size_t v = 0; v < vertexCount; ++v) {
        bool truncated = false;
        reduceInfluences(influences[v], truncated);
        for (std::size_t k = 0; k < influences[v].size(); ++k) {
            outGeometry.boneIndices[(v * kNifMaxBoneInfluences) + k] = influences[v][k].first;
            outGeometry.boneWeights[(v * kNifMaxBoneInfluences) + k] = influences[v][k].second;
        }
    }
    rejectUnusableTriangles(outGeometry);
    outGeometry.valid = !outGeometry.triangleIndices.empty();
    return outGeometry.valid;
}

// BSLightingShaderProperty: Skyrim's replacement for BSShaderPPLightingProperty
// as the thing that points at a BSShaderTextureSet. The texture set block
// itself is unchanged, so this is the pointer, not the payload.
//
// SHADER TYPE COMES FIRST, BEFORE THE NAME -- it is not part of NiObjectNET and
// it is easy to miss, because skipping it still lands on plausible values. Read
// off wrintcastlepiece02.nif's block 8: shaderType(4) name(4) numExtraData(4)
// [refs] controller(4) shaderFlags1(4) shaderFlags2(4) uvOffset(8) uvScale(8),
// then the texture set ref -- which for that block is 9, the file's own
// BSShaderTextureSet.
bool readBsLightingShaderTextureSetRef(
    ByteCursor& cursor, std::int32_t& outTextureSetRef, bool& outTwoSided,
    bool& outTreeAnim, bool& outVertexAlpha, NifLightingMaterial* material = nullptr) {
    std::uint32_t shaderType = 0;
    std::int32_t nameRef = 0;
    std::uint32_t numExtraData = 0;
    if (!cursor.read(shaderType) || !cursor.read(nameRef) || !cursor.read(numExtraData)) {
        return false;
    }
    if (!cursor.skip(static_cast<std::size_t>(numExtraData) * 4u)) {
        return false;
    }
    std::uint32_t shaderFlags1 = 0;
    std::uint32_t shaderFlags2 = 0;
    // The flags are material state, not padding. In particular Skyrim's tree
    // branch cards set SLSF2_Double_Sided here and carry no NiStencilProperty;
    // dropping it leaves half the foliage either culled or lit with the wrong
    // face normal, producing black needle streaks across distant views.
    NifLightingMaterial parsed;
    if (!cursor.skip(4u) || !cursor.read(shaderFlags1) || !cursor.read(shaderFlags2) ||
        !cursor.read(parsed.uvOffset) || !cursor.read(parsed.uvScale)) {
        return false;
    }
    outTwoSided = (shaderFlags2 & 0x10u) != 0u;
    outTreeAnim = (shaderFlags2 & 0x20000000u) != 0u;
    // SLSF1_Vertex_Alpha is not redundant with the packed vertex descriptor's
    // colour bit. Skyrim routinely stores an alpha byte on every vertex, then
    // uses this material flag to say whether that byte is opacity or merely
    // unused payload. Rock/ground transition meshes are the load-bearing case:
    // their opaque texture is feathered into the terrain solely by this flag.
    outVertexAlpha = (shaderFlags1 & 0x8u) != 0u;
    if (!cursor.read(outTextureSetRef)) return false;
    parsed.present = true;
    parsed.shaderType = shaderType;
    parsed.flags1 = shaderFlags1;
    parsed.flags2 = shaderFlags2;
    for (int axis = 0; axis < 2; ++axis) {
        if (!std::isfinite(parsed.uvOffset[axis]) || !std::isfinite(parsed.uvScale[axis]))
            return false;
    }
    parsed.parametersValid = cursor.read(parsed.emissive) &&
        cursor.read(parsed.emissiveMultiplier) && cursor.read(parsed.textureClampMode) &&
        cursor.read(parsed.alpha) && cursor.read(parsed.refractionStrength) &&
        cursor.read(parsed.glossiness) && cursor.read(parsed.specular) &&
        cursor.read(parsed.specularStrength);
    if (parsed.parametersValid) {
        for (float value : parsed.emissive) parsed.parametersValid &= std::isfinite(value);
        for (float value : parsed.specular) parsed.parametersValid &= std::isfinite(value);
        parsed.parametersValid &= std::isfinite(parsed.emissiveMultiplier) &&
            std::isfinite(parsed.alpha) && std::isfinite(parsed.glossiness) &&
            std::isfinite(parsed.specularStrength) && std::isfinite(parsed.refractionStrength) &&
            parsed.textureClampMode <= 3;
    }
    if (parsed.parametersValid) {
        float effects[2];
        if (cursor.read(effects)) {
            if (std::isfinite(effects[0]) && effects[0] >= 0) parsed.softLightingRolloff = effects[0];
            if (shaderType == 1u) {
                float scale;
                if (cursor.read(scale) && std::isfinite(scale) && scale >= 0) parsed.environmentScale = scale;
            }
        }
    }
    if (material) *material = std::move(parsed);
    return true;
}

// BSEffectShaderProperty does not point at a BSShaderTextureSet. Skyrim stores
// its source texture inline, after the common shader flags and UV transform.
// That distinction is visible on WRLODWindowGlow01.nif: the only property is
// an effect shader, and treating every shader as a texture-set reference leaves
// a 9,400-unit-wide blended window mesh untextured over distant Whiterun.
//
// Skyrim layout (user version 12, Bethesda version 83), block-relative:
//   NiObjectNET: name ref, extra-data refs, controller ref
//   shader flags 1/2, UV offset, UV scale
//   u32-sized source texture string
//
// Newer Bethesda generations append more fields after the source string, which
// are irrelevant here. Older FO3/FNV effect properties use another layout and
// deliberately remain on their existing paths.
struct EffectShaderPropertyBlock {
    float falloff[4] = {1, 0, 1, 1};
    std::uint32_t flags1 = 0, flags2 = 0;
    std::string sourceTexture;
    float uvOffset[2]{};
    float uvScale[2]{1.0f, 1.0f};
    float baseAlpha = 1.0f;
    float baseRed = 1.0f;
    float baseColor[3]{1,1,1};
    float baseScale=1;
    std::string paletteTexture;
    std::uint8_t paletteFlags = 0u;
    bool effectLighting = false;
    bool vertexAlpha = false;
    bool twoSided = false;
    bool valid = false;
};

bool readBsEffectShaderProperty(
    ByteCursor& cursor, std::uint32_t userVersion2, EffectShaderPropertyBlock& out) {
    if (userVersion2 < 83u) {
        return false;
    }
    std::int32_t nameRef = -1;
    std::uint32_t extraDataCount = 0;
    std::int32_t controllerRef = -1;
    std::uint32_t shaderFlags1 = 0;
    std::uint32_t shaderFlags2 = 0;
    if (!cursor.read(nameRef) || !cursor.read(extraDataCount) || extraDataCount > 1024u ||
        !cursor.skip(static_cast<std::size_t>(extraDataCount) * 4u) ||
        !cursor.read(controllerRef) || !cursor.read(shaderFlags1) ||
        !cursor.read(shaderFlags2) || !cursor.read(out.uvOffset[0]) ||
        !cursor.read(out.uvOffset[1]) || !cursor.read(out.uvScale[0]) ||
        !cursor.read(out.uvScale[1]) ||
        !cursor.readSizedString<std::uint32_t>(out.sourceTexture)) {
        return false;
    }
    // Packed clamp/lighting bytes, four falloff floats, then base RGBA.
    if (userVersion2 <= 100u &&
        (!cursor.skip(4u) || !cursor.read(out.falloff) || !cursor.read(out.baseColor) ||
         !cursor.read(out.baseAlpha) || !cursor.read(out.baseScale) || !cursor.skip(4u) ||
         !cursor.readSizedString<std::uint32_t>(out.paletteTexture))) {
        return false;
    }
    out.baseRed=out.baseColor[0];
    out.flags1 = shaderFlags1; out.flags2 = shaderFlags2;
    out.paletteFlags = static_cast<std::uint8_t>((shaderFlags1 >> 4u) & 3u);
    out.effectLighting = (shaderFlags2 & (1u << 30u)) != 0u;
    out.vertexAlpha = (shaderFlags1 & 8u) != 0u;
    // Shared BS shader flag 2: Double_Sided.
    out.twoSided = (shaderFlags2 & 0x10u) != 0u;
    out.valid = true;
    return true;
}

// Expands one triangle strip into an indexed triangle list.
//
// Strips alternate winding per triangle, and Bethesda stitches separate strips
// together with degenerate triangles (two equal indices) rather than starting a
// new strip, so both have to be handled or the mesh comes out inside-out and
// full of slivers.
void appendStripTriangles(const std::vector<std::uint16_t>& strip, std::vector<std::uint32_t>& out) {
    if (strip.size() < 3u) {
        return;
    }
    for (std::size_t i = 0; i + 2u < strip.size(); ++i) {
        const std::uint16_t a = strip[i];
        const std::uint16_t b = strip[i + 1u];
        const std::uint16_t c = strip[i + 2u];
        if (a == b || b == c || a == c) {
            continue;  // degenerate: a stitch between strips, not a triangle
        }
        out.push_back(a);
        if ((i % 2u) == 0u) {
            out.push_back(b);
            out.push_back(c);
        } else {
            out.push_back(c);
            out.push_back(b);
        }
    }
}

// The NiGeometryData + NiTriBasedGeomData prefix shared by NiTriShapeData and
// NiTriStripsData: everything from groupId through numTriangles. The caller
// then reads whichever tail its own block type declares.
//
// This is the least-certain part of this parser (see the file header comment)
// — vertex colors are read only far enough to skip their bytes correctly; if
// the final read position doesn't land inside the block's own declared size,
// the geometry is rejected rather than trusted.
//
// `outNumTriangles` is the count the tail needs; it is advisory for strips,
// where the real triangle count only falls out of expanding them.
bool readNiTriBasedGeomDataPrefix(ByteCursor& cursor, GeometryBlock& out,
                                  std::uint16_t& outNumTriangles, std::uint32_t version) {
    std::int32_t groupId = 0;
    if (version >= kGroupIdMinVersion && !cursor.read(groupId)) {
        return false;
    }
    std::uint16_t numVertices = 0;
    if (!cursor.read(numVertices)) {
        return false;
    }
    std::uint8_t keepFlags = 0;
    std::uint8_t compressFlags = 0;
    if (version >= 0x0a010000u && (!cursor.read(keepFlags) || !cursor.read(compressFlags))) {
        return false;
    }
    std::uint8_t hasVertices = 0;
    if (!cursor.read(hasVertices)) {
        return false;
    }
    if (hasVertices != 0u) {
        out.positions.resize(static_cast<std::size_t>(numVertices) * 3u);
        for (std::uint16_t i = 0; i < numVertices; ++i) {
            float xyz[3];
            if (!cursor.read(xyz)) {
                return false;
            }
            out.positions[(i * 3u) + 0] = xyz[0];
            out.positions[(i * 3u) + 1] = xyz[1];
            out.positions[(i * 3u) + 2] = xyz[2];
        }
    }

    // VectorFlags: bits 0-5 are the UV-set COUNT, bit 12 means tangents follow
    // the normals. Whether normals are present is a separate bool byte after
    // this field, not a bit inside it.
    //
    // This was previously read as "bit 0 = has normals, bits 6-11 = UV count",
    // with no separate bool — a plausible guess that the synthetic test fixture
    // was then written to match, so nothing caught it. Against real data it
    // desynchronizes every geometry block: verified on
    // clutter\RorchachTest\PipBoyCard01.nif, whose NiTriStripsData has
    // vectorFlags 0x1001 (1 UV set + tangents) and a separate hasNormals byte
    // of 1. Parsing it this way lands exactly on the block's declared end.
    std::uint16_t vectorFlags = 0;
    if (!cursor.read(vectorFlags)) {
        return false;
    }
    // Bethesda writes BSVectorFlags, where bit 0 is a BOOLEAN "has UV" — one
    // set — and the upper bits are unrelated flags. Only stock Gamebryo's
    // NiVectorFlags treats bits 0-5 as a count. The two readings agree for
    // 0x0001 and 0x1001, which is 99.94% of retail, so a count mask looks
    // correct almost everywhere and then destroys the rest: `vectorFlags &
    // 0x3F` yields 33 for the 36 blocks storing 0x1FE1 and 3 for 0x1003, and
    // reading 33 UV sets over-consumes the block and drops the geometry.
    // Measured on meshes\clutter\hiddenvalley\nv_hv_graffiti01.nif and its
    // siblings, which emitted zero shapes.
    constexpr std::uint16_t kHasUvBit = 0x0001u;
    constexpr std::uint16_t kHasTangentsBit = 0x1000u;

    std::uint8_t hasNormals = 0;
    if (!cursor.read(hasNormals)) {
        return false;
    }
    if (hasNormals != 0u) {
        out.normals.resize(static_cast<std::size_t>(numVertices) * 3u);
        for (std::uint16_t i = 0; i < numVertices; ++i) {
            float xyz[3];
            if (!cursor.read(xyz)) {
                return false;
            }
            out.normals[(i * 3u) + 0] = xyz[0];
            out.normals[(i * 3u) + 1] = xyz[1];
            out.normals[(i * 3u) + 2] = xyz[2];
        }
        if ((vectorFlags & kHasTangentsBit) != 0u) {
            // Tangents + binormals: 2 * numVertices * Vector3, unused here.
            const std::size_t skipBytes = static_cast<std::size_t>(numVertices) * 3u * sizeof(float) * 2u;
            cursor.seekAbsolute(cursor.pos() + skipBytes);
        }
    }

    float boundingSphereCenter[3];
    float boundingSphereRadius = 0.0f;
    if (!cursor.read(boundingSphereCenter) || !cursor.read(boundingSphereRadius)) {
        return false;
    }

    std::uint8_t hasVertexColors = 0;
    if (!cursor.read(hasVertexColors)) {
        return false;
    }
    if (hasVertexColors != 0u) {
        // Four floats per vertex here, unlike BSVertexData's four bytes. Read
        // rather than stepped over: the alpha channel is how Bethesda feathers
        // a placed road or dirt patch into the ground under it, and dropping it
        // renders those as hard-edged slabs. See GeometryBlock::colors.
        out.colors.resize(static_cast<std::size_t>(numVertices) * 4u);
        for (std::uint16_t i = 0; i < numVertices; ++i) {
            float rgba[4];
            if (!cursor.read(rgba)) {
                return false;
            }
            for (int channel = 0; channel < 4; ++channel) {
                out.colors[(static_cast<std::size_t>(i) * 4u) + static_cast<std::size_t>(channel)] =
                    rgba[channel];
            }
        }
    }

    // TES4 uses stock NiGeometryDataFlags (a six-bit set count). The
    // 20.2 Bethesda format uses BSGeometryDataFlags (one has-UV bit).
    const bool classic = version <= kOblivionNifVersion5;
    const std::uint16_t uvSetCount = classic ? vectorFlags & 0x3fu
        : ((vectorFlags & kHasUvBit) != 0u ? 1u : 0u);
    const std::size_t setBytes = static_cast<std::size_t>(numVertices) * 2u * sizeof(float);
    if (static_cast<std::size_t>(uvSetCount) * setBytes > cursor.size() - cursor.pos()) return false;
    if (classic) out.uvSets.resize(uvSetCount);
    for (std::uint16_t set = 0; set < uvSetCount; ++set) {
        auto& values = classic ? out.uvSets[set] : out.uvs;
        values.resize(static_cast<std::size_t>(numVertices) * 2u);
        if (!cursor.readBytes(values.data(), setBytes)) return false;
    }
    if (classic && !out.uvSets.empty()) out.uvs = out.uvSets.front();

    std::uint16_t consistencyType = 0;
    if (!cursor.read(consistencyType)) {
        return false;
    }
    std::int32_t additionalDataRef = 0;
    if (version >= kAdditionalDataMinVersion && !cursor.read(additionalDataRef)) {
        return false;
    }

    return cursor.read(outNumTriangles);
}

// NiTriShapeData tail: an explicit triangle list.
bool readNiTriShapeDataTail(ByteCursor& cursor, std::uint16_t numTriangles, GeometryBlock& out, std::uint32_t version) {
    std::uint32_t numTrianglePoints = 0;
    if (!cursor.read(numTrianglePoints)) {
        return false;
    }
    std::uint8_t hasTriangles = 1;
    if (version >= 0x0a010000u && !cursor.read(hasTriangles)) {
        return false;
    }
    if (hasTriangles != 0u) {
        out.triangleIndices.resize(static_cast<std::size_t>(numTriangles) * 3u);
        for (std::uint16_t i = 0; i < numTriangles; ++i) {
            std::uint16_t indices[3];
            if (!cursor.read(indices)) {
                return false;
            }
            out.triangleIndices[(i * 3u) + 0] = indices[0];
            out.triangleIndices[(i * 3u) + 1] = indices[1];
            out.triangleIndices[(i * 3u) + 2] = indices[2];
        }
    }
    return true;
}

// NiTriStripsData tail: per-strip index runs, expanded here into the same
// triangle list the rest of the pipeline already consumes. This is the
// dominant geometry form in Fallout: New Vegas — strips outnumber explicit
// triangle lists roughly 5.7 to 1 across the retail meshes.
bool readNiTriStripsDataTail(ByteCursor& cursor, GeometryBlock& out, std::uint32_t version) {
    std::uint16_t numStrips = 0;
    if (!cursor.read(numStrips)) {
        return false;
    }
    std::vector<std::uint16_t> stripLengths(numStrips);
    for (std::uint16_t& length : stripLengths) {
        if (!cursor.read(length)) {
            return false;
        }
    }
    std::uint8_t hasPoints = 1;
    if (version >= 0x0a000103u && !cursor.read(hasPoints)) {
        return false;
    }
    if (hasPoints == 0u) {
        return true;
    }

    std::vector<std::uint16_t> strip;
    for (const std::uint16_t length : stripLengths) {
        strip.resize(length);
        for (std::uint16_t& point : strip) {
            if (!cursor.read(point)) {
                return false;
            }
        }
        appendStripTriangles(strip, out.triangleIndices);
    }
    return true;
}

// Reads one geometry-data block of either shape. `isStrips` selects the tail.
bool consumeMorrowindGeometryData(ByteCursor& cursor, bool strips, GeometryBlock* out, int particleKind);

bool readGeometryData(ByteCursor& cursor, std::size_t blockEnd, bool isStrips, bool morrowind,
                      std::uint32_t version, GeometryBlock& out) {
    // 4.0.0.2's data block shares no field order with the later ones -- four-byte
    // bools, float vertex colours, the UV count read after the colours. It has
    // its own reader, which is the same code the sequential walker measures with.
    if (morrowind) {
        return consumeMorrowindGeometryData(cursor, isStrips, &out, 0);
    }
    std::uint16_t numTriangles = 0;
    if (!readNiTriBasedGeomDataPrefix(cursor, out, numTriangles, version)) {
        return false;
    }
    const bool tailOk = isStrips ? readNiTriStripsDataTail(cursor, out, version)
                                 : readNiTriShapeDataTail(cursor, numTriangles, out, version);
    if (!tailOk) {
        return false;
    }

    // Self-consistency check against the block's declared size.
    //
    // The old test was `pos() > blockEnd`, which can never fire: the cursor is
    // constructed over exactly blockSize bytes, readBytes refuses to run past
    // the end, and seekAbsolute clamps. So it asserted nothing, and a layout
    // error surfaced only as a truncation or as silently wrong geometry.
    //
    // Real data gives a check with teeth. Measured across the retail archives,
    // NiTriStripsData consumes its block exactly (48477 of 48477 with zero
    // trailing bytes), while NiTriShapeData always leaves at least the
    // trailing `Num Match Groups` u16. Anything else means the field walk
    // desynchronized, which is precisely how the UV-count and normals-flag
    // bugs presented.
    if (isStrips ? (cursor.pos() != blockEnd) : (cursor.pos() + sizeof(std::uint16_t) > blockEnd)) {
        return false;
    }

    // After the size check, not before: a block that failed its own layout
    // check is discarded whole, and counting its garbage triangles as rejects
    // would report a parse failure as a data defect.
    rejectUnusableTriangles(out);

    out.valid = !out.positions.empty();
    return true;
}

}  // namespace

// ---------------------------------------------------------------------------
// Sequential block walk for 20.0.0.4 (Oblivion)
// ---------------------------------------------------------------------------
//
// With no block-size table, offsets can only be derived by consuming every
// block in order -- so a reader must know the exact length of every type in the
// file, including the ~12 Havok types it will never look at. Those are pure
// skippers: the bytes have to be counted, not understood.
//
// Every layout below is resolved from nif.xml for version 20.0.0.4 / BSVER 11
// (see src/tools/oblivion_nif_lab/from_nifxml.py) and then confirmed against all
// 7382 retail 20.0.0.x meshes by walking each file and requiring it to land
// exactly on its footer. 82.1% of the archive walks, and 94% of architecture.
//
// A type with no entry here fails the FILE rather than being guessed at. That is
// deliberate: a wrong length does not produce a wrong mesh, it desynchronizes
// every subsequent block, and silently importing the resulting garbage is far
// worse than skipping the file.

bool consumeSizedString(ByteCursor& cursor) {
    std::string unused;
    return cursor.readSizedString<std::uint32_t>(unused);
}

bool consumeSkip(ByteCursor& cursor, std::size_t bytes) {
    if (cursor.pos() + bytes > cursor.size()) {
        return false;
    }
    cursor.seekAbsolute(cursor.pos() + bytes);
    return true;
}

// Reads a u32 count and skips count * stride bytes. The count is bounds-checked
// against the file rather than trusted: a desync upstream turns arbitrary bytes
// into a count, and a 4-billion-element array would otherwise be "read".
bool consumeCountedArray(ByteCursor& cursor, std::size_t stride) {
    std::uint32_t count = 0;
    if (!cursor.read(count)) {
        return false;
    }
    const std::size_t bytes = static_cast<std::size_t>(count) * stride;
    if (cursor.pos() + bytes > cursor.size()) {
        return false;
    }
    return consumeSkip(cursor, bytes);
}

// NiObjectNET: name + extra-data refs + controller ref.
bool consumeNiObjectNet(ByteCursor& cursor) {
    return consumeSizedString(cursor) && consumeCountedArray(cursor, 4u) &&
           consumeSkip(cursor, 4u);
}

// NiAVObject adds transform, properties and the collision-object ref. `flags` is
// a ushort here -- it widens to uint only past userVersion2 26, and Oblivion is 11.
bool consumeNiAvObject(ByteCursor& cursor) {
    return consumeNiObjectNet(cursor) &&
           consumeSkip(cursor, 2u + 12u + 36u + 4u) &&  // flags, translation, rotation, scale
           consumeCountedArray(cursor, 4u) &&           // properties
           consumeSkip(cursor, 4u);                     // collision object
}

// TexDesc: source + clamp + filter + uvSet, then an optional transform.
bool consumeTexDesc(ByteCursor& cursor, std::uint32_t version) {
    if (!consumeSkip(cursor, 4u + 4u + 4u + 4u)) {
        return false;
    }
    // PS2 L and PS2 K are a leftover of the PlayStation 2 renderer and were
    // dropped after 10.4.0.1. They sit in the MIDDLE of the descriptor, so
    // skipping them on a 10.x file does not merely lose four bytes -- every
    // texture slot after this one reads from the wrong offset, and the first
    // thing that notices is the block AFTER the texturing property.
    if (version <= kPs2TexDescMaxVersion && !consumeSkip(cursor, 2u + 2u)) {
        return false;
    }
    if (version < 0x0a010000u) return true;
    std::uint8_t hasTransform = 0;
    if (!cursor.read(hasTransform)) {
        return false;
    }
    return hasTransform == 0u || consumeSkip(cursor, 8u + 8u + 4u + 4u + 8u);
}

bool consumeNiGeometryData(ByteCursor& cursor, std::uint16_t& outNumVertices,
                           std::uint32_t version) {
    std::uint16_t numVertices = 0;
    std::uint8_t flag = 0;
    // Group ID arrives at 10.1.0.114, so 10.1.0.101/106 do not carry one.
    if (version >= kGroupIdMinVersion && !consumeSkip(cursor, 4u)) {
        return false;
    }
    if (!cursor.read(numVertices) ||
        (version >= 0x0a010000u && !consumeSkip(cursor, 2u))) {  // keep+compress flags
        return false;
    }
    outNumVertices = numVertices;
    const std::size_t vertexCount = static_cast<std::size_t>(numVertices);
    if (!cursor.read(flag)) {
        return false;
    }
    if (flag != 0u && !consumeSkip(cursor, vertexCount * 12u)) {
        return false;
    }
    std::uint16_t dataFlags = 0;
    if (!cursor.read(dataFlags) || !cursor.read(flag)) {
        return false;
    }
    if (flag != 0u) {
        if (!consumeSkip(cursor, vertexCount * 12u)) {
            return false;
        }
        if ((dataFlags & 0x1000u) != 0u &&
            !consumeSkip(cursor, vertexCount * 24u)) {  // tangents + bitangents
            return false;
        }
    }
    if (!consumeSkip(cursor, 16u) || !cursor.read(flag)) {  // bounding sphere
        return false;
    }
    if (flag != 0u && !consumeSkip(cursor, vertexCount * 16u)) {
        return false;
    }
    // UV SET COUNT IS THE LOW SIX BITS HERE. That is stock Gamebryo's
    // NiVectorFlags; Bethesda's BSVectorFlags reading, where bit 0 is a boolean,
    // is correct for FO3/FNV and wrong for Oblivion.
    const std::size_t uvSets = static_cast<std::size_t>(dataFlags & 0x3Fu);
    if (!consumeSkip(cursor, uvSets * vertexCount * 8u)) {
        return false;
    }
    // Consistency flags, then the Additional Data ref -- and THAT ref arrives at
    // 20.0.0.4. Consuming four bytes for it on a 10.x file eats the head of the
    // next block, and because these blocks carry no sizes the walk only notices
    // one block later: the White-Gold Tower reported a NiTriStrips it has always
    // been able to read, with NiTriStripsData as the actual culprit.
    if (!consumeSkip(cursor, 2u)) {
        return false;
    }
    return version < kAdditionalDataMinVersion || consumeSkip(cursor, 4u);
}

// One animation key group: u32 count, then (only when count > 0) a u32
// interpolation type and the keys. Sizes per nifkey: linear/constant keys are
// time + value; quadratic adds forward and backward tangents (except
// quaternions, which carry none); TCB adds tension/bias/continuity. Type 4
// (XYZ) is legal only on a rotation group and is followed by three FLOAT key
// groups rather than by quaternion keys -- the caller handles that, because
// only it knows it is reading rotations.
bool consumeKeyGroup(ByteCursor& cursor, std::size_t valueBytes, bool isQuaternion,
                     std::uint32_t& outInterpolation) {
    outInterpolation = 0;
    std::uint32_t count = 0;
    if (!cursor.read(count)) {
        return false;
    }
    if (count == 0u) {
        return true;
    }
    if (!cursor.read(outInterpolation)) {
        return false;
    }
    std::size_t keyBytes = 0;
    switch (outInterpolation) {
        case 1u:  // linear
        case 5u:  // constant
            keyBytes = 4u + valueBytes;
            break;
        case 2u:  // quadratic
            keyBytes = isQuaternion ? (4u + valueBytes) : (4u + (3u * valueBytes));
            break;
        case 3u:  // TCB
            keyBytes = 4u + valueBytes + 12u;
            break;
        case 4u:  // XYZ: no keys of its own
            return true;
        default:
            return false;
    }
    return consumeSkip(cursor, static_cast<std::size_t>(count) * keyBytes);
}

// NiKeyframeData's whole layout: a quaternion rotation group (XYZ meaning three
// float groups instead), a float3 translation group, a float scale group. An
// XYZ rotation carries an axis-order dword before its three groups up to
// 10.1.0.0 -- which is Morrowind and nothing later.
bool consumeKeyframeData(ByteCursor& cursor, bool xyzHasAxisOrder) {
    std::uint32_t interpolation = 0;
    if (!consumeKeyGroup(cursor, 16u, /*isQuaternion=*/true, interpolation)) {
        return false;
    }
    if (interpolation == 4u) {
        if (xyzHasAxisOrder && !consumeSkip(cursor, 4u)) {
            return false;
        }
        for (int axis = 0; axis < 3; ++axis) {
            if (!consumeKeyGroup(cursor, 4u, false, interpolation)) {
                return false;
            }
        }
    }
    return consumeKeyGroup(cursor, 12u, false, interpolation) &&
           consumeKeyGroup(cursor, 4u, false, interpolation);
}

// Consumes exactly one block of `typeName`. False means "this reader does not
// know how long that block is", which fails the file.
bool consumeOblivionBlock(ByteCursor& cursor, std::string_view typeName,
                          std::uint32_t version, std::uint32_t bsVersion) {
    // NifTools nif.xml: early HavokMaterial includes an extra uint32.
    const std::size_t legacyHavokMaterialBytes = version <= 0x0a000102u ? 4u : 0u;
    const auto consumeParticleModifierPrefix = [&cursor]() {
        // Inline modifier name, execution order, particle-system target and
        // active byte.
        return consumeSizedString(cursor) && consumeSkip(cursor, 4u + 4u + 1u);
    };
    const auto consumeParticleEmitterPrefix = [&]() {
        // Modifier prefix; six directional/speed floats, initial RGBA, radius
        // plus its variation, then lifespan plus its variation. The radius-
        // variation float arrived after 10.2, so retail fireflies are shorter.
        const std::size_t emitterBytes =
            version <= kGamebryo10MaxVersion ? 52u : 56u;
        return consumeParticleModifierPrefix() && consumeSkip(cursor, emitterBytes);
    };
    const auto consumeSingleInterpPrefix = [&]() {
        const std::size_t managerByte = version >= 0x0a010068u && version <= 0x0a01006cu ? 1u : 0u;
        return consumeSkip(cursor, 26u + managerByte + (version >= 0x0a010068u ? 4u : 0u));
    };
    // --- Havok. Skipped entirely; only the byte counts matter. ---
    if (typeName == "bhkCollisionObject") {
        // NiCollisionObject target ref, Havok's 16-bit flags, and body ref.
        return consumeSkip(cursor, 4u + 2u + 4u);
    }
    if (typeName == "bhkPCollisionObject" || typeName == "bhkSPCollisionObject") {
        // NiCollisionObject target, u16 flags, phantom body link.
        return consumeSkip(cursor, 4u + 2u + 4u);
    }
    if (typeName == "bhkBlendCollisionObject") {
        // bhkCollisionObject plus the two blend gains (hierarchy and
        // velocity). Treating the flags as a dword and omitting the second
        // gains consumed only ten bytes, leaving every Oblivion actor skeleton
        // eight bytes out of phase at the following NiNode.
        return consumeSkip(cursor, 4u + 2u + 4u + 4u + 4u + (bsVersion < 9u ? 8u : 0u));
    }
    if (typeName == "bhkMeshShape" && version == 0x0a000100u) {
        return consumeSkip(cursor, 36u) && consumeCountedArray(cursor, 12u) &&
            consumeSkip(cursor, 12u) && consumeCountedArray(cursor, 4u);
    }
    if (typeName == "bhkMultiSphereShape") {
        return consumeSkip(cursor, legacyHavokMaterialBytes + 4u + 12u) &&
            consumeCountedArray(cursor, 16u);
    }
    if (typeName == "bhkRigidBody" || typeName == "bhkRigidBodyT") {
        // bhkRigidBodyT stores the same bytes; the T only changes whether the
        // translation and rotation are honoured. Early world objects add four
        // bytes, while rigid-body info lacks 16 filter and 12 velocity bytes.
        return consumeSkip(cursor, version < 0x0a010000u ? 204u : 228u) && consumeCountedArray(cursor, 4u) &&
               consumeSkip(cursor, 4u);
    }
    if (typeName == "bhkMoppBvTreeShape") {
        std::uint32_t moppSize = 0;
        return consumeSkip(cursor, 4u + 12u + 4u) && cursor.read(moppSize) &&
               consumeSkip(cursor, version >= 0x0a010000u ? 16u : 0u) && consumeSkip(cursor, moppSize);
    }
    if (typeName == "bhkNiTriStripsShape") {
        return consumeSkip(cursor, 4u + 4u + legacyHavokMaterialBytes + 20u + 4u +
                           (version >= 0x0a010000u ? 16u : 0u)) &&
               consumeCountedArray(cursor, 4u) && consumeCountedArray(cursor, 4u);
    }
    if (typeName == "bhkConvexSweepShape") {
        return consumeSkip(cursor, 4u + 4u + legacyHavokMaterialBytes + 4u + 12u);
    }
    if (typeName == "bhkConvexVerticesShape") {
        return consumeSkip(cursor, 4u + legacyHavokMaterialBytes + 4u + 12u + 12u) &&
               consumeCountedArray(cursor, 16u) && consumeCountedArray(cursor, 16u);
    }
    if (typeName == "bhkSimpleShapePhantom") {
        // Shape ref, HavokFilter and 20-byte world-object info, followed
        // by eight unused bytes and the transform. The next four bytes are
        // the collision object's target link, not part of this phantom.
        return consumeSkip(cursor, 28u + 8u + 64u);
    }
    if (typeName == "bhkBoxShape") {
        return consumeSkip(cursor, 32u + legacyHavokMaterialBytes);
    }
    if (typeName == "bhkCapsuleShape") {
        return consumeSkip(cursor, 48u + legacyHavokMaterialBytes);
    }
    if (typeName == "bhkSphereShape") {
        return consumeSkip(cursor, 8u + legacyHavokMaterialBytes);
    }
    if (typeName == "bhkTransformShape" || typeName == "bhkConvexTransformShape") {
        return consumeSkip(cursor, 84u + legacyHavokMaterialBytes);
    }
    if (typeName == "bhkListShape") {
        return consumeCountedArray(cursor, 4u) && consumeSkip(cursor, 4u + legacyHavokMaterialBytes + 12u + 12u) &&
               consumeCountedArray(cursor, 4u);
    }
    if (typeName == "bhkPackedNiTriStripsShape") {
        // Verified against OpenMW's bhkPackedNiTriStripsShape::read and
        // hkSubPartData::read at this generation: a UINT16-counted subshape
        // array whose entries are HavokFilter(4) + numVertices(4) +
        // HavokMaterial(4) = 12 bytes, then userData(4), unused(4), radius(4),
        // unused(4), scale float4(16), duplicates of radius+scale(20), and the
        // hkPackedNiTriStripsData ref(4).
        std::uint16_t subShapeCount = 0;
        if (!cursor.read(subShapeCount)) {
            return false;
        }
        return consumeSkip(cursor, static_cast<std::size_t>(subShapeCount) * 12u) &&
               consumeSkip(cursor, 4u + 4u + 4u + 4u + 16u + 20u + 4u);
    }
    if (typeName == "hkPackedNiTriStripsData") {
        // The collision-geometry payload behind bhkPackedNiTriStripsShape, and
        // the single most common unsized block in retail Oblivion. Layout per
        // OpenMW's hkPackedNiTriStripsData::read at this generation: a counted
        // triangle array whose entries are 3 x u16 indices + u16 welding info +
        // a float3 normal (Oblivion still stores the normal; Fallout dropped
        // it), then a counted float3 vertex array. No compression flag and no
        // subshape list -- both arrive with the BGS generation.
        return consumeCountedArray(cursor, 20u) && consumeCountedArray(cursor, 12u);
    }
    if (typeName == "bhkHingeConstraint") {
        // bhkConstraint prefix: entity count u32 + two refs + priority u32,
        // then Oblivion's hinge descriptor: pivotA, perp1, perp2, pivotB,
        // axleB -- five float4s. (The eight-vector layout is Fallout's.)
        return consumeSkip(cursor, 16u) && consumeSkip(cursor, 5u * 16u);
    }
    if (typeName == "bhkLimitedHingeConstraint") {
        // Same prefix; Oblivion's limited-hinge descriptor is SEVEN float4s
        // (pivotA, axleA, perp1A, perp2A, pivotB, axleB, perp2B) plus
        // minAngle/maxAngle/maxFriction. The motor arrived with Fallout.
        return consumeSkip(cursor, 16u) && consumeSkip(cursor, (7u * 16u) + 12u);
    }
    if (typeName == "bhkRagdollConstraint") {
        // Same prefix; Oblivion's ragdoll descriptor: pivotA/planeA/twistA +
        // pivotB/planeB/twistB (six float4s), then coneMaxAngle,
        // planeMin/planeMax, twistMin/twistMax, maxFriction -- six floats.
        return consumeSkip(cursor, 16u) && consumeSkip(cursor, (6u * 16u) + 24u);
    }
    if (typeName == "bhkPrismaticConstraint") {
        // Same prefix; Oblivion: pivotA + rotation + plane + sliding, sliding B
        // + pivotB + rotationB + planeB (eight float4s), then min/max distance
        // and friction (12 bytes).
        return consumeSkip(cursor, 16u) && consumeSkip(cursor, (8u * 16u) + 12u);
    }
    if (typeName == "bhkStiffSpringConstraint") {
        // Same prefix; two float4 pivots and the rest length.
        return consumeSkip(cursor, 16u) && consumeSkip(cursor, (2u * 16u) + 4u);
    }
    if (typeName == "bhkMalleableConstraint") {
        // A malleable constraint wraps another constraint descriptor. It has
        // its own inherited bhkConstraintCInfo, then the wrapped type and a
        // second CInfo, followed by the selected descriptor and Oblivion's
        // tau/damping pair. Actor skeleton ragdolls use this block heavily.
        std::uint32_t wrappedType = 0u;
        if (!consumeSkip(cursor, 16u) || !cursor.read(wrappedType) ||
            !consumeSkip(cursor, 16u)) {
            return false;
        }
        std::size_t descriptorBytes = 0u;
        switch (wrappedType) {
            case 0u: descriptorBytes = 2u * 16u; break;              // ball/socket
            case 1u: descriptorBytes = 5u * 16u; break;              // hinge
            case 2u: descriptorBytes = (7u * 16u) + 12u; break;      // limited hinge
            case 6u: descriptorBytes = (8u * 16u) + 12u; break;      // prismatic
            case 7u: descriptorBytes = (6u * 16u) + 24u; break;      // ragdoll
            case 8u: descriptorBytes = (2u * 16u) + 4u; break;       // stiff spring
            default: return false;
        }
        return consumeSkip(cursor, descriptorBytes + 8u);
    }

    // --- Skinning and animation. Not read for geometry here (Oblivion skinned
    // meshes still lack a partition path); sized so the files that CONTAIN them
    // stop failing wholesale -- a creature mesh usually carries plenty of
    // unskinned geometry alongside. ---
    if (typeName == "NiSkinInstance") {
        // data ref + (partition ref, 10.1.0.101+) +
        // skeleton-root ptr, then a counted bone-ref array. Per OpenMW's
        // NiSkinInstance::read.
        return consumeSkip(cursor, version >= 0x0a010065u ? 12u : 8u) &&
            consumeCountedArray(cursor, 4u);
    }
    if (typeName == "NiSkinData") {
        // Per OpenMW's NiSkinData::read at this generation: overall transform
        // (3x3 rotation + translation + scale = 52 bytes), u32 bone count, u8
        // has-vertex-weights (the partition ref left at 10.1.0.0, below every
        // version this walk accepts), then per bone a transform + bounding
        // sphere (52 + 16) and a u16-counted weight list of (u16 index, float
        // weight) pairs -- stored only when the flag says so.
        std::uint32_t boneCount = 0;
        std::uint8_t hasVertexWeights = 0;
        if (!consumeSkip(cursor, 52u) || !cursor.read(boneCount) ||
            (version <= 0x0a010000u && !consumeSkip(cursor, 4u)) ||
            !cursor.read(hasVertexWeights)) {
            return false;
        }
        for (std::uint32_t bone = 0; bone < boneCount; ++bone) {
            std::uint16_t weightCount = 0;
            if (!consumeSkip(cursor, 52u + 16u) || !cursor.read(weightCount)) {
                return false;
            }
            if (hasVertexWeights != 0u &&
                !consumeSkip(cursor, static_cast<std::size_t>(weightCount) * 6u)) {
                return false;
            }
        }
        return true;
    }
    if (typeName == "NiControllerSequence") {
        // 10.1.0.106 has blend links and inline controlled-block strings;
        // 10.2+ uses a palette and offsets. Phase persists through 10.4.0.1,
        // and 10.1.0.106 alone has the play-backwards byte before manager.
        constexpr std::uint32_t kSequenceModernMinVersion = 0x0a01006au;  // 10.1.0.106
        constexpr std::uint32_t kSequencePaletteMinVersion = 0x0a010071u; // 10.1.0.113
        if (version < kSequenceModernMinVersion) {
            std::uint32_t count = 0;
            if (!consumeSizedString(cursor)) return false;
            if (version <= 0x0a010067u &&
                (!consumeSizedString(cursor) || !consumeSkip(cursor, 4u))) return false;
            if (!cursor.read(count)) return false;
            for (std::uint32_t i = 0; i < count; ++i) {
                if (version <= 0x0a010067u) {
                    if (!consumeSizedString(cursor) || !consumeSkip(cursor, 4u)) return false;
                } else {
                    if (!consumeSkip(cursor, 4u + 4u + 2u)) return false;
                    for (int name = 0; name < 5; ++name)
                        if (!consumeSizedString(cursor)) return false;
                }
            }
            return true;
        }
        std::uint32_t blockCount = 0;
        if (!consumeSizedString(cursor) || !cursor.read(blockCount) ||
            !consumeSkip(cursor, 4u)) {
            return false;
        }
        for (std::uint32_t block = 0; block < blockCount; ++block) {
            if (!consumeSkip(cursor, 8u + (version <= 0x0a01006eu ? 6u : 0u) + 1u)) return false;
            if (version >= 0x0a020000u) {
                if (!consumeSkip(cursor, 24u)) return false; // palette and five offsets
            } else {
                for (int name = 0; name < 5; ++name)
                    if (!consumeSizedString(cursor)) return false;
            }
        }
        if (!consumeSkip(cursor, 24u + (version <= 0x0a040001u ? 4u : 0u) +
                         (version == 0x0a01006au ? 1u : 0u) + 4u)) {
            return false;
        }
        if (!consumeSizedString(cursor)) {
            return false;
        }
        return version < kSequencePaletteMinVersion || consumeSkip(cursor, 4u);
    }
    if (typeName == "NiSkinPartition") {
        // u32 partition count, then per partition (per OpenMW's
        // NiSkinPartition::Partition::read; no Bethesda tail below FO3's
        // userVersion2): five u16 counts, u16 bones[numBones], then vertex
        // map / weights / faces each behind a presence byte, strip lengths
        // between weights and faces, and bone indices behind a final byte.
        std::uint32_t partitionCount = 0;
        if (!cursor.read(partitionCount)) {
            return false;
        }
        for (std::uint32_t partition = 0; partition < partitionCount; ++partition) {
            std::uint16_t numVertices = 0;
            std::uint16_t numTriangles = 0;
            std::uint16_t numBones = 0;
            std::uint16_t numStrips = 0;
            std::uint16_t bonesPerVertex = 0;
            if (!cursor.read(numVertices) || !cursor.read(numTriangles) ||
                !cursor.read(numBones) || !cursor.read(numStrips) ||
                !cursor.read(bonesPerVertex)) {
                return false;
            }
            if (!consumeSkip(cursor, static_cast<std::size_t>(numBones) * 2u)) {
                return false;
            }
            std::uint8_t present = 1;
            present = 1u;
            if (version >= 0x0a010000u && !cursor.read(present)) {
                return false;
            }
            if (present != 0u &&
                !consumeSkip(cursor, static_cast<std::size_t>(numVertices) * 2u)) {
                return false;
            }
            present = 1u;
            if (version >= 0x0a010000u && !cursor.read(present)) {
                return false;
            }
            if (present != 0u &&
                !consumeSkip(
                    cursor, static_cast<std::size_t>(numVertices) * bonesPerVertex * 4u)) {
                return false;
            }
            std::size_t stripIndexTotal = 0;
            for (std::uint16_t strip = 0; strip < numStrips; ++strip) {
                std::uint16_t stripLength = 0;
                if (!cursor.read(stripLength)) {
                    return false;
                }
                stripIndexTotal += stripLength;
            }
            present = 1u;
            if (version >= 0x0a010000u && !cursor.read(present)) {
                return false;
            }
            if (present != 0u) {
                const std::size_t faceIndexCount = (numStrips != 0u)
                    ? stripIndexTotal
                    : static_cast<std::size_t>(numTriangles) * 3u;
                if (!consumeSkip(cursor, faceIndexCount * 2u)) {
                    return false;
                }
            }
            if (!cursor.read(present)) {
                return false;
            }
            if (present != 0u &&
                !consumeSkip(cursor, static_cast<std::size_t>(numVertices) * bonesPerVertex)) {
                return false;
            }
        }
        return true;
    }
    // The plain interpolators are a default value and a data ref. Per OpenMW's
    // TypedNiInterpolator; NiQuatTransform's three per-component validity
    // bytes are present through 10.1.0.109, including old retail skeletons.
    if (typeName == "NiTransformInterpolator") {
        constexpr std::uint32_t kQuatTransformFlagsBelow = 0x0a01006eu;  // 10.1.0.110
        return consumeSkip(cursor, 12u + 16u + 4u + 4u +
            (version < kQuatTransformFlagsBelow ? 3u : 0u));
    }
    if (typeName == "NiFloatInterpolator") {
        return consumeSkip(cursor, 4u + 4u);
    }
    if (typeName == "NiBoolInterpolator" || typeName == "NiBoolTimelineInterpolator") {
        return consumeSkip(cursor, 1u + 4u);
    }
    if (typeName == "NiPoint3Interpolator") {
        return consumeSkip(cursor, 12u + 4u);
    }
    if (typeName == "NiPathInterpolator") {
        // Oblivion's 20.0.0.5 layout: path flags, banking direction and
        // parameters, follow axis, then the position-path and percentage-key
        // data refs. The two u16 fields make this a packed 24-byte block; do
        // not round either one up to four-byte alignment.
        return consumeSkip(cursor, 2u + 4u + 4u + 4u + 2u + 4u + 4u);
    }
    if (typeName == "NiColorData") {
        std::uint32_t interpolation = 0;
        return consumeKeyGroup(cursor, 16u, false, interpolation);
    }
    if (typeName == "NiPSysAgeDeathModifier") {
        return consumeParticleModifierPrefix() && consumeSkip(cursor, 1u + 4u);
    }
    if (typeName == "NiPSysBoundUpdateModifier") {
        return consumeParticleModifierPrefix() && consumeSkip(cursor, 2u);
    }
    if (typeName == "NiPSysColorModifier") {
        return consumeParticleModifierPrefix() && consumeSkip(cursor, 4u);
    }
    if (typeName == "BSWindModifier" || typeName == "NiPSysColliderManager" ||
        typeName == "BSParentVelocityModifier") {
        return consumeParticleModifierPrefix() && consumeSkip(cursor, 4u);
    }
    if (typeName == "NiPSysSphericalCollider" || typeName == "NiPSysPlanarCollider") {
        // Bounce, two bools, four links, then the derived volume.
        return consumeSkip(cursor, 22u + (typeName == "NiPSysSphericalCollider" ? 4u : 32u));
    }
    if (typeName == "NiPSysDragModifier" || typeName == "NiPSysBombModifier") {
        return consumeParticleModifierPrefix() &&
            consumeSkip(cursor, typeName == "NiPSysDragModifier" ? 28u : 32u);
    }
    if (typeName == "NiPSysMeshUpdateModifier") {
        return consumeParticleModifierPrefix() && consumeCountedArray(cursor, 4u);
    }
    if (typeName == "NiPSysPositionModifier") {
        return consumeParticleModifierPrefix();
    }
    if (typeName == "NiPSysGravityModifier") {
        // Gravity object, axis, decay/strength/type/turbulence/scale. The
        // world-aligned byte is a Fallout-era addition (BS version >= 17).
        return consumeParticleModifierPrefix() && consumeSkip(cursor, 4u + 12u + 20u);
    }
    if (typeName == "NiPSysGrowFadeModifier") {
        return consumeParticleModifierPrefix() && consumeSkip(cursor, 4u + 2u + 4u + 2u);
    }
    if (typeName == "NiPSysRotationModifier") {
        return consumeParticleModifierPrefix() &&
               consumeSkip(cursor, 4u + 4u + 4u + 4u + 1u + 1u + 12u);
    }
    if (typeName == "NiPSysSpawnModifier") {
        return consumeParticleModifierPrefix() &&
               consumeSkip(cursor, 2u + 4u + 2u + 2u + 4u + 4u + 4u + 4u);
    }
    if (typeName == "NiPSysMeshEmitter") {
        return consumeParticleEmitterPrefix() && consumeCountedArray(cursor, 4u) &&
               consumeSkip(cursor, 4u + 4u + 12u);
    }
    if (typeName == "BSPSysArrayEmitter") {
        return consumeParticleEmitterPrefix() && consumeSkip(cursor, 4u);
    }
    if (typeName == "NiPSysSphereEmitter") {
        return consumeParticleEmitterPrefix() &&
            consumeSkip(cursor, (version >= 0x0a010000u ? 4u : 0u) + 4u);
    }
    if (typeName == "NiPSysCylinderEmitter") {
        return consumeParticleEmitterPrefix() && consumeSkip(cursor, 4u + 4u + 4u);
    }
    if (typeName == "NiPSysBoxEmitter") {
        return consumeParticleEmitterPrefix() && consumeSkip(cursor, 4u + 4u + 4u + 4u);
    }
    if (typeName == "NiGeomMorpherController") {
        // NiInterpController prefix, u16 extra flags, data ref, u8 always
        // active, then (this generation) a counted interpolator-ref list and a
        // Bethesda-only counted u32 array.
        const std::size_t managerByte = version >= 0x0a010068u && version <= 0x0a01006cu ? 1u : 0u;
        if (!consumeSkip(cursor, 26u + managerByte + (version >= 0x0a000102u ? 2u : 0u) + 4u + 1u))
            return false;
        if (version >= 0x0a01006au && !consumeCountedArray(cursor, 4u)) return false;
        return version < 0x0a020000u || bsVersion <= 9u || consumeCountedArray(cursor, 4u);
    }
    if (typeName == "NiBSBoneLODController") {
        // NiTimeController prefix, u32 LOD, u32 group count, u32 group size,
        // then per group a counted node-ref list. No Bethesda tail.
        std::uint32_t groupCount = 0;
        if (!consumeSkip(cursor, 26u + 4u) || !cursor.read(groupCount) ||
            !consumeSkip(cursor, 4u)) {
            return false;
        }
        for (std::uint32_t group = 0; group < groupCount; ++group) {
            if (!consumeCountedArray(cursor, 4u)) {
                return false;
            }
        }
        return true;
    }
    if (typeName == "NiTransformData" || typeName == "NiKeyframeData") {
        return consumeKeyframeData(cursor, /*xyzHasAxisOrder=*/false);
    }
    if (typeName == "NiBoolData") {
        std::uint32_t interpolation = 0;
        return consumeKeyGroup(cursor, 1u, false, interpolation);
    }
    if (typeName == "NiFloatData") {
        std::uint32_t interpolation = 0;
        return consumeKeyGroup(cursor, 4u, false, interpolation);
    }
    if (typeName == "NiPosData") {
        std::uint32_t interpolation = 0;
        return consumeKeyGroup(cursor, 12u, false, interpolation);
    }
    if (typeName == "NiMorphData") {
        // u32 morphs, u32 vertices, u8 relative-targets, then per morph a
        // frame-name string (the key list left this generation's morph groups;
        // Bethesda's legacy weight left at userVersion2 10) and the vertex
        // deltas.
        std::uint32_t morphCount = 0;
        std::uint32_t vertexCount = 0;
        if (!cursor.read(morphCount) || !cursor.read(vertexCount) || !consumeSkip(cursor, 1u)) {
            return false;
        }
        for (std::uint32_t morph = 0; morph < morphCount; ++morph) {
            if ((version >= 0x0a01006au && !consumeSizedString(cursor)) ||
                (version >= 0x0a010068u && bsVersion < 10u && !consumeSkip(cursor, 4u)) ||
                !consumeSkip(cursor, static_cast<std::size_t>(vertexCount) * 12u)) {
                return false;
            }
        }
        return true;
    }
    if (typeName == "NiStringPalette") {
        // The whole buffer as one u32-sized string, then its length again.
        return consumeCountedArray(cursor, 1u) && consumeSkip(cursor, 4u);
    }
    if (typeName == "NiBSplineCompTransformInterpolator") {
        // start/stop + data/basis refs, NiQuatTransform, three u32 handles,
        // then offset/half-range pairs for translation, rotation and scale.
        return consumeSkip(cursor, 16u + 32u + 12u + 24u);
    }
    if (typeName == "NiBSplineData") {
        return consumeCountedArray(cursor, 4u) && consumeCountedArray(cursor, 2u);
    }
    if (typeName == "NiBSplineBasisData") {
        return consumeSkip(cursor, 4u);
    }
    if (typeName == "NiVisController" || typeName == "NiAlphaController") {
        return consumeSingleInterpPrefix() &&
            (version >= 0x0a010068u || consumeSkip(cursor, 4u));
    }
    if (typeName == "bhkBlendController") {
        return consumeSkip(cursor, 26u + 4u);  // controller prefix + key count (0)
    }
    if (typeName == "NiTextureTransformController") {
        // Prefix + interpolator, u8 shader map, u32 texture slot, u32 member.
        return consumeSingleInterpPrefix() && consumeSkip(cursor, 1u + 4u + 4u) &&
            (version >= 0x0a010068u || consumeSkip(cursor, 4u));
    }
    if (typeName == "NiPSysModifierActiveCtlr" ||
        typeName == "NiPSysEmitterSpeedCtlr" ||
        typeName == "NiPSysEmitterLifeSpanCtlr" ||
        typeName == "NiPSysEmitterInitialRadiusCtlr" ||
        typeName == "NiPSysEmitterDeclinationCtlr" ||
        typeName == "NiPSysEmitterDeclinationVarCtlr" ||
        typeName == "NiPSysEmitterPlanarAngleCtlr" ||
        typeName == "NiPSysEmitterPlanarAngleVarCtlr") {
        const bool interpolator = version >= 0x0a010068u;
        const std::size_t managerByte = version >= 0x0a010068u && version <= 0x0a01006cu ? 1u : 0u;
        return consumeSkip(cursor, 26u + managerByte + (interpolator ? 4u : 0u)) &&
            consumeSizedString(cursor) && (interpolator || consumeSkip(cursor, 4u));
    }
    if (typeName == "NiPSysGravityStrengthCtlr") {
        return consumeSingleInterpPrefix() && consumeSizedString(cursor) &&
            (version >= 0x0a010068u || consumeSkip(cursor, 4u));
    }
    if (typeName == "NiPSysEmitterCtlr") {
        // NiPSysModifierCtlr (prefix + interpolator + modifier name), then the
        // visibility interpolator ref.
        return consumeSingleInterpPrefix() && consumeSizedString(cursor) &&
               consumeSkip(cursor, 4u);
    }
    if (typeName == "NiFlipController") {
        // NiFloatInterpController, texture slot and source-texture ref list.
        return consumeSingleInterpPrefix() && consumeSkip(cursor, 4u +
            (version <= 0x0a010067u ? 8u : 0u)) && consumeCountedArray(cursor, 4u);
    }
    if (typeName == "NiDefaultAVObjectPalette") {
        // Scene ptr, then a u32-counted list of (sized string, object ref).
        std::uint32_t objectCount = 0;
        if (!consumeSkip(cursor, 4u) || !cursor.read(objectCount)) {
            return false;
        }
        for (std::uint32_t object = 0; object < objectCount; ++object) {
            if (!consumeSizedString(cursor) || !consumeSkip(cursor, 4u)) {
                return false;
            }
        }
        return true;
    }
    if (typeName == "NiMaterialColorController") {
        // NiPoint3InterpController (prefix + interpolator) + u16 target colour.
        return consumeSingleInterpPrefix() &&
            consumeSkip(cursor, version >= 0x0a010000u ? 2u : 0u) &&
            (version >= 0x0a010068u || consumeSkip(cursor, 4u));
    }
    if (typeName == "NiPSysUpdateCtlr" || typeName == "NiPSysResetOnLoopCtlr") {
        return consumeSkip(cursor, 26u);  // a bare NiTimeController
    }
    if (typeName == "NiBlendTransformInterpolator" || typeName == "NiBlendBoolInterpolator" ||
        typeName == "NiBlendFloatInterpolator" || typeName == "NiBlendPoint3Interpolator") {
        // NiBlendInterpolator at 10.1.0.112+: u8 flags, u8 item count, f32
        // weight threshold; unless flag bit 0 (manager-controlled), four more
        // bytes of indices, four floats, and item-count entries of ref + two
        // weights + a priority byte + an ease spinner (17 bytes). The typed
        // scalar/vector variants append a default value. Transform variants
        // have no value at these versions (removed at 10.1.0.110).
        constexpr std::uint32_t kBlendModernMinVersion = 0x0a010070u;  // 10.1.0.112
        if (version < kBlendModernMinVersion) {
            std::uint16_t arraySize = 0;
            const bool shortFields = version <= 0x0a01006du;
            if (shortFields) {
                if (!cursor.read(arraySize) || !consumeSkip(cursor, 2u)) return false;
            } else {
                std::uint8_t count = 0;
                if (!cursor.read(count)) return false;
                arraySize = count;
            }
            if (!consumeSkip(cursor, std::size_t(arraySize) * (shortFields ? 20u : 17u)) ||
                !consumeSkip(cursor, 1u + 4u + 1u + (shortFields ? 4u : 2u) +
                    (version >= 0x0a01006cu ? 8u : 0u) + (shortFields ? 8u : 2u))) return false;
            const std::size_t valueBytes = typeName == "NiBlendTransformInterpolator"
                ? (shortFields ? 35u : 0u) : typeName == "NiBlendBoolInterpolator" ? 1u
                : typeName == "NiBlendFloatInterpolator" ? 4u : 12u;
            return consumeSkip(cursor, valueBytes);
        }
        std::uint8_t blendFlags = 0;
        std::uint8_t itemCount = 0;
        if (!cursor.read(blendFlags) || !cursor.read(itemCount) || !consumeSkip(cursor, 4u)) {
            return false;
        }
        if ((blendFlags & 0x1u) == 0u) {
            if (!consumeSkip(cursor, 4u + 16u) ||
                !consumeSkip(cursor, static_cast<std::size_t>(itemCount) * 17u)) {
                return false;
            }
        }
        std::size_t valueBytes = 0;
        if (typeName == "NiBlendTransformInterpolator") {
            // Transform defaults were removed at 10.1.0.110.
            valueBytes = 0u;
        } else if (typeName == "NiBlendBoolInterpolator") {
            valueBytes = 1u;
        } else if (typeName == "NiBlendFloatInterpolator") {
            valueBytes = 4u;
        } else {
            valueBytes = 12u;
        }
        return consumeSkip(cursor, valueBytes);
    }
    if (typeName == "NiControllerManager") {
        // NiTimeController prefix: next ref, u16 flags, frequency/phase/start/
        // stop floats, target ptr -- 26 bytes -- then cumulative bool(1), a
        // counted sequence-ref array, and the object-palette ref.
        return consumeSkip(cursor, 26u + 1u) && consumeCountedArray(cursor, 4u) &&
               consumeSkip(cursor, 4u);
    }
    if (typeName == "BSKeyframeController") {
        return consumeSingleInterpPrefix() &&
            (version >= 0x0a010068u || consumeSkip(cursor, 4u)) && consumeSkip(cursor, 4u);
    }
    if (typeName == "NiTransformController" || typeName == "NiKeyframeController") {
        // Modern interpolator link or the legacy keyframe-data link.
        return consumeSingleInterpPrefix() &&
            (version >= 0x0a010068u || consumeSkip(cursor, 4u));
    }
    if (typeName == "NiMultiTargetTransformController") {
        // NiInterpController carries NO interpolator ref of its own; the
        // prefix is followed directly by a u16-counted target-ptr array. Per
        // OpenMW's NiMultiTargetTransformController::read.
        std::uint16_t extraTargets = 0;
        if (!consumeSkip(cursor, 26u) || !cursor.read(extraTargets)) {
            return false;
        }
        return consumeSkip(cursor, static_cast<std::size_t>(extraTargets) * 4u);
    }

    // --- Extra data. These derive from NiObject, so name ONLY: no extra-data
    // list and no controller ref. Giving them NiObjectNET desyncs immediately. ---
    if (typeName == "NiStringExtraData") {
        return consumeSizedString(cursor) && consumeSizedString(cursor);
    }
    if (typeName == "BSXFlags" || typeName == "NiIntegerExtraData") {
        return consumeSizedString(cursor) && consumeSkip(cursor, 4u);
    }
    if (typeName == "NiBinaryExtraData") {
        return consumeSizedString(cursor) && consumeCountedArray(cursor, 1u);
    }
    if (typeName == "BSBound") {
        return consumeSizedString(cursor) && consumeSkip(cursor, 24u);
    }
    if (typeName == "BSFurnitureMarker") {
        return consumeSizedString(cursor) && consumeCountedArray(cursor, 16u);
    }
    if (typeName == "NiTextKeyExtraData") {
        std::uint32_t keyCount = 0;
        if (!consumeSizedString(cursor) || !cursor.read(keyCount)) {
            return false;
        }
        for (std::uint32_t i = 0; i < keyCount; ++i) {
            if (!consumeSkip(cursor, 4u) || !consumeSizedString(cursor)) {
                return false;
            }
        }
        return true;
    }

    if (typeName == "NiCamera") {
        return consumeNiAvObject(cursor) && consumeSkip(cursor,
            (version >= 0x0a010000u ? 3u : 0u) + 24u + 16u + 4u + 4u + 4u +
            (version >= 0x04020100u ? 4u : 0u));
    }

    // --- Nodes and geometry. ---
    if (typeName == "NiNode" || typeName == "NiBillboardNode" ||
        typeName == "BSFadeNode" || typeName == "NiSwitchNode" ||
        typeName == "NiLODNode" || typeName == "RootCollisionNode" ||
        typeName == "AvoidNode" || typeName == "BSValueNode" ||
        typeName == "NiBSAnimationNode" || typeName == "NiBSParticleNode") {
        if (!consumeNiAvObject(cursor) || !consumeCountedArray(cursor, 4u) ||
            !consumeCountedArray(cursor, 4u)) {
            return false;
        }
        return typeName != "NiBillboardNode" || consumeSkip(cursor, 2u);
    }
    if (typeName == "NiDirectionalLight" || typeName == "NiAmbientLight" ||
        typeName == "NiPointLight" || typeName == "NiSpotLight") {
        // NiDynamicEffect = NiAVObject, switch-state byte and affected-node
        // refs at Oblivion's 20.0.0.x generation. NiLight then stores dimmer
        // plus ambient/diffuse/specular RGB. These embedded lights are not
        // rendered from the static mesh, but their exact size is mandatory:
        // rejecting the block discarded the complete retail statue NIF.
        if (!consumeNiAvObject(cursor) ||
            (version >= 0x0a01006au && !consumeSkip(cursor, 1u)) ||
            ((version >= 0x0a010000u || version <= kMorrowindNifVersion) &&
                !consumeCountedArray(cursor, 4u)) || !consumeSkip(cursor, 40u)) {
            return false;
        }
        if (typeName == "NiPointLight") {
            return consumeSkip(cursor, 12u);  // three attenuation floats
        }
        if (typeName == "NiSpotLight") {
            // Point-light attenuation plus outer angle, inner angle, exponent.
            return consumeSkip(cursor, 24u);
        }
        return true;
    }
    if (typeName == "NiTriShape" || typeName == "NiTriStrips") {
        if (!consumeNiAvObject(cursor) || !consumeSkip(cursor, 8u)) {  // data, skin
            return false;
        }
        std::uint8_t hasShader = 0;
        if (!cursor.read(hasShader)) {
            return false;
        }
        return hasShader == 0u || (consumeSizedString(cursor) && consumeSkip(cursor, 4u));
    }
    if (typeName == "NiParticleSystem" || typeName == "NiMeshParticleSystem") {
        // Oblivion's NiParticleSystem still inherits NiGeometry: AV object,
        // data/skin refs, MaterialData, then world-space and modifier refs.
        if (!consumeNiAvObject(cursor) || !consumeSkip(cursor, 8u)) {
            return false;
        }
        std::uint8_t hasShader = 0;
        if (!cursor.read(hasShader) ||
            (hasShader != 0u && (!consumeSizedString(cursor) || !consumeSkip(cursor, 4u)))) {
            return false;
        }
        return consumeSkip(cursor, 1u) && consumeCountedArray(cursor, 4u);
    }
    if (typeName == "NiTriShapeData") {
        std::uint16_t numVertices = 0;
        std::uint16_t numTriangles = 0;
        std::uint8_t hasTriangles = 1;
        std::uint16_t matchGroups = 0;
        if (!consumeNiGeometryData(cursor, numVertices, version) || !cursor.read(numTriangles) ||
            !consumeSkip(cursor, 4u) || (version >= 0x0a010000u && !cursor.read(hasTriangles))) {
            return false;
        }
        if (hasTriangles != 0u &&
            !consumeSkip(cursor, static_cast<std::size_t>(numTriangles) * 6u)) {
            return false;
        }
        if (!cursor.read(matchGroups)) {
            return false;
        }
        for (std::uint16_t i = 0; i < matchGroups; ++i) {
            std::uint16_t count = 0;
            if (!cursor.read(count) ||
                !consumeSkip(cursor, static_cast<std::size_t>(count) * 2u)) {
                return false;
            }
        }
        return true;
    }
    if (typeName == "NiTriStripsData") {
        std::uint16_t numVertices = 0;
        std::uint16_t numStrips = 0;
        if (!consumeNiGeometryData(cursor, numVertices, version) || !consumeSkip(cursor, 2u) ||
            !cursor.read(numStrips)) {
            return false;
        }
        std::size_t totalPoints = 0;
        for (std::uint16_t i = 0; i < numStrips; ++i) {
            std::uint16_t length = 0;
            if (!cursor.read(length)) {
                return false;
            }
            totalPoints += length;
        }
        std::uint8_t hasPoints = 1;
        if (version >= 0x0a000103u && !cursor.read(hasPoints)) {
            return false;
        }
        return hasPoints == 0u || consumeSkip(cursor, totalPoints * 2u);
    }
    if (typeName == "NiPSysData" || typeName == "NiMeshPSysData") {
        std::uint16_t numVertices = 0;
        if (!consumeNiGeometryData(cursor, numVertices, version)) {
            return false;
        }
        const auto optionalVertexArray = [&cursor, numVertices](std::size_t stride) {
            std::uint8_t present = 0;
            return cursor.read(present) &&
                (present == 0u ||
                 consumeSkip(cursor, static_cast<std::size_t>(numVertices) * stride));
        };
        // Per-particle radii, active count, sizes and rotations. Rotation-angle
        // and rotation-axis arrays arrive at 20.0.0.4; 10.2 fireflies proceed
        // directly from quaternion rotations to NiParticleInfo.
        if (!optionalVertexArray(4u) || !consumeSkip(cursor, 2u) ||
            !optionalVertexArray(4u) || !optionalVertexArray(16u)) {
            return false;
        }
        if (version >= kOblivionNifVersion &&
            (!optionalVertexArray(4u) || !optionalVertexArray(12u))) {
            return false;
        }
        // NiParticleInfo retained a 12-byte rotation axis through 10.4.0.1.
        // Later Oblivion blocks are the compact 28-byte form.
        const std::size_t particleInfoBytes =
            version <= kPs2TexDescMaxVersion ? 40u : 28u;
        if (!consumeSkip(
                cursor, static_cast<std::size_t>(numVertices) * particleInfoBytes)) {
            return false;
        }
        // Per-particle rotation speeds were introduced at 20.0.0.2. Retail
        // Oblivion also contains 10.2.0.0 firefly systems, where the two added-
        // particle shorts follow Particle Info immediately. Treating the low
        // byte of Num Added Particles as a bool made us skip an entire bogus
        // float array and desynchronize every remaining block.
        if (version >= 0x14000002u) {
            std::uint8_t hasRotationSpeeds = 0;
            if (!cursor.read(hasRotationSpeeds) ||
                (hasRotationSpeeds != 0u &&
                 !consumeSkip(cursor, static_cast<std::size_t>(numVertices) * 4u))) {
                return false;
            }
        }
        if (!consumeSkip(cursor, 2u + 2u)) return false;
        if (typeName == "NiMeshPSysData") {
            if (version >= 0x0a020000u &&
                (!consumeSkip(cursor, 5u) || !consumeCountedArray(cursor, 4u))) return false;
            return consumeSkip(cursor, 4u);
        }
        return true;
    }

    if (typeName == "NiBooleanExtraData") {
        return consumeSizedString(cursor) && consumeSkip(cursor, 1u);
    }

    // --- Properties. ---
    if (typeName == "NiFogProperty") {
        return consumeNiObjectNet(cursor) && consumeSkip(cursor, 18u);
    }
    if (typeName == "NiAlphaProperty") {
        return consumeNiObjectNet(cursor) && consumeSkip(cursor, 3u);
    }
    if (typeName == "NiSpecularProperty" || typeName == "NiShadeProperty" ||
        typeName == "NiDitherProperty" || typeName == "NiWireframeProperty") {
        return consumeNiObjectNet(cursor) && consumeSkip(cursor, 2u);
    }
    if (typeName == "NiZBufferProperty") {
        return consumeNiObjectNet(cursor) && consumeSkip(cursor, 6u);
    }
    if (typeName == "NiVertexColorProperty") {
        return consumeNiObjectNet(cursor) && consumeSkip(cursor, 10u);
    }
    if (typeName == "NiStencilProperty") {
        return consumeNiObjectNet(cursor) && consumeSkip(cursor, 29u + (version <= 0x0a000102u ? 2u : 0u));
    }
    if (typeName == "NiMaterialProperty") {
        return consumeNiObjectNet(cursor) && consumeSkip(cursor, 48u + 4u + 4u + (version <= 0x0a000102u ? 2u : 0u));
    }
    if (typeName == "NiTexturingProperty") {
        std::uint32_t textureCount = 0;
        if (!consumeNiObjectNet(cursor) || !consumeSkip(cursor, 4u + (version <= 0x0a000102u ? 2u : 0u)) ||
            !cursor.read(textureCount)) {
            return false;
        }
        const auto slot = [&cursor, version]() {
            std::uint8_t has = 0;
            if (!cursor.read(has)) {
                return false;
            }
            return has == 0u || consumeTexDesc(cursor, version);
        };
        for (int i = 0; i < 5; ++i) {  // base, dark, detail, gloss, glow
            if (!slot()) {
                return false;
            }
        }
        if (textureCount > 5u) {
            std::uint8_t hasBump = 0;
            if (!cursor.read(hasBump)) {
                return false;
            }
            if (hasBump != 0u &&
                (!consumeTexDesc(cursor, version) || !consumeSkip(cursor, 4u + 4u + 16u))) {
                return false;
            }
        }
        for (std::uint32_t threshold = 6u; threshold <= 9u; ++threshold) {
            if (textureCount > threshold && !slot()) {
                return false;
            }
        }
        // THE SHADER-TEXTURE ARRAY IS THE ONE EVERYONE MISSES. It exists from
        // 10.0.1.0, and omitting it under-consumes every texturing property in
        // the archive -- which desynchronizes the NiSourceTexture right after it
        // and looks like a bug in that block instead.
        std::uint32_t shaderTextures = 0;
        if (!cursor.read(shaderTextures)) {
            return false;
        }
        for (std::uint32_t i = 0; i < shaderTextures; ++i) {
            std::uint8_t hasMap = 0;
            if (!cursor.read(hasMap)) {
                return false;
            }
            if (hasMap != 0u && (!consumeTexDesc(cursor, version) || !consumeSkip(cursor, 4u))) {
                return false;
            }
        }
        return true;
    }
    if (typeName == "NiSourceTexture") {
        std::uint8_t useExternal = 0;
        if (!consumeNiObjectNet(cursor) || !cursor.read(useExternal)) {
            return false;
        }
        if (useExternal != 0u) {
            if (!consumeSizedString(cursor) ||
                (version >= 0x0a010000u && !consumeSkip(cursor, 4u))) return false;
        } else if (version <= 0x0a000103u) {
            std::uint8_t useInternal = 0;
            if (!cursor.read(useInternal) || (useInternal && !consumeSkip(cursor, 4u))) return false;
        } else if (!consumeSizedString(cursor) || !consumeSkip(cursor, 4u)) return false;
        return consumeSkip(cursor, 12u + 1u + (version >= 0x0a010067u ? 1u : 0u));
    }
    return false;
}

// Fills blockStart/blockEnd by consuming each block in order. Any type without a
// reader aborts the whole file -- see consumeOblivionBlock.
namespace {

// ---------------------------------------------------------------------------
// NetImmerse 4.0.0.2 (Morrowind)
//
// A third block layout, and the differences from 20.0.0.4 are not a matter of a
// few fields. Each block is preceded by its own uint32-length-prefixed TYPE
// NAME, so unlike Oblivion the type is always known before the block is read --
// but there is still no size, so every block must be consumed exactly.
//
// AND EVERY BOOLEAN IS FOUR BYTES. Below 4.1.0.0 the format writes bools as
// int32. The gating bools in NiTriShapeData (hasVertices, hasNormals,
// hasVertexColors, hasUV) sit between the arrays they gate, so reading one as a
// byte does not fail -- it shifts everything after it by three bytes and yields
// a mesh made of noise.
//
// Measured coverage over the 5798 meshes in Morrowind.bsa: ten block readers
// cover 94.6% of the architecture set (meshes\x\, 865 files), which is what a
// town is built from. Sixteen cover 90.8% of the whole archive.

// Reads a 4.0.0.2 boolean: int32, not int8.
bool readWideBool(ByteCursor& cursor, bool& out) {
    std::uint32_t value = 0;
    if (!cursor.read(value)) {
        return false;
    }
    out = value != 0u;
    return true;
}

bool consumeMorrowindSizedString(ByteCursor& cursor) {
    std::string unused;
    return cursor.readSizedString<std::uint32_t>(unused);
}

// uint32 count followed by that many int32 refs.
bool consumeMorrowindRefList(ByteCursor& cursor) {
    std::uint32_t count = 0;
    if (!cursor.read(count)) {
        return false;
    }
    return cursor.skip(static_cast<std::size_t>(count) * 4u);
}

// NiObjectNET at 4.0.0.2: name, ONE extra-data ref (not a list), controller ref.
bool consumeMorrowindObjectNet(ByteCursor& cursor) {
    return consumeMorrowindSizedString(cursor) && cursor.skip(4u) && cursor.skip(4u);
}

bool consumeMorrowindBoundingVolume(ByteCursor& cursor) {
    std::uint32_t type = 0;
    if (!cursor.read(type)) {
        return false;
    }
    switch (type) {
        case 0xFFFFFFFFu: return true;              // base, no payload
        case 0u: return cursor.skip(16u);            // sphere: centre + radius
        case 1u: return cursor.skip(12u + 36u + 12u);  // box: centre, axes, extents
        case 2u: return cursor.skip(12u + 12u + 8u);   // capsule
        // Lozenge gains two extents only at 4.2.1.0, and half-space an origin.
        case 3u: return cursor.skip(4u + 12u + 12u + 12u);
        case 5u: return cursor.skip(16u);
        default: return false;                       // union and anything else
    }
}

// NiAVObject at 4.0.0.2. Note velocity IS present here (it goes away after
// 4.2.2.0) and the bounds flag is a four-byte bool.
bool consumeMorrowindAvObject(ByteCursor& cursor) {
    if (!consumeMorrowindObjectNet(cursor)) {
        return false;
    }
    // flags u16, translation 3f, rotation 9f, scale f, velocity 3f
    if (!cursor.skip(2u + 12u + 36u + 4u + 12u)) {
        return false;
    }
    if (!consumeMorrowindRefList(cursor)) {  // properties
        return false;
    }
    bool hasBounds = false;
    if (!readWideBool(cursor, hasBounds)) {
        return false;
    }
    return !hasBounds || consumeMorrowindBoundingVolume(cursor);
}

bool consumeMorrowindGeometryData(ByteCursor& cursor, bool strips, GeometryBlock* out, int particleKind);

// Consumes exactly one 4.0.0.2 block of `typeName`. False means "this reader
// does not know how long that block is", which fails the file -- there is no
// size to skip by and no separator to resynchronize on.
bool consumeMorrowindBlock(ByteCursor& cursor, std::string_view typeName) {
    if (typeName == "NiSequenceStreamHelper") return consumeMorrowindObjectNet(cursor);
    // Every one of these is a bare NiNode on disk. RootCollisionNode's type name
    // is its entire semantics: its children are collision geometry that must not
    // be drawn, which the caller handles -- here it is just a node.
    if (typeName == "NiNode" || typeName == "RootCollisionNode" || typeName == "AvoidNode" ||
        typeName == "NiBSAnimationNode" || typeName == "NiBSParticleNode" ||
        typeName == "NiBillboardNode" || typeName == "NiCollisionSwitch" ||
        typeName == "NiSortAdjustNode" || typeName == "NiLODNode" ||
        typeName == "NiSwitchNode" || typeName == "NiFltAnimationNode") {
        if (!consumeMorrowindAvObject(cursor) || !consumeMorrowindRefList(cursor) ||
            !consumeMorrowindRefList(cursor)) {  // children, effects
            return false;
        }
        // These types inherit NiNode but are not byte-identical to it. Missing
        // the subtype tail does not fail at this block: the next four bytes are
        // read as a type-name length, so the error points one block late.
        if (typeName == "NiSwitchNode") {
            return cursor.skip(4u);  // initial child index; switch flags arrive in 10.1
        }
        if (typeName == "NiFltAnimationNode") {
            return cursor.skip(4u + 4u);  // initial child index, duration
        }
        if (typeName == "NiLODNode") {
            // NiSwitchNode tail, centre, then u32-counted (near, far) float pairs.
            return cursor.skip(4u + 12u) && consumeCountedArray(cursor, 8u);
        }
        if (typeName == "NiSortAdjustNode") {
            return cursor.skip(4u + 4u);  // sorting mode, sub-sorter ref
        }
        return true;
    }
    if (typeName == "NiTriShape" || typeName == "NiTriStrips" || typeName == "NiLines") {
        // NiGeometry tail: data ref + skin-instance ref. MaterialData does not
        // exist before 10.0.1.0, so there is nothing after them.
        return consumeMorrowindAvObject(cursor) && cursor.skip(8u);
    }
    if (typeName == "NiTriShapeData") {
        return consumeMorrowindGeometryData(cursor, /*strips=*/false, nullptr, 0);
    }
    if (typeName == "NiTriStripsData") {
        return consumeMorrowindGeometryData(cursor, /*strips=*/true, nullptr, 0);
    }
    // Measure particle records so decorative effects do not prevent the
    // textured static geometry later in a TES3 lamp from importing.
    if (typeName == "NiParticleSystemController" || typeName == "NiBSPArrayController") {
        std::uint16_t count = 0;
        return cursor.skip(26 + 24 + 12 + 16 + 12 + 1 + 12 + 2 + 12 + 4 + 16) &&
            cursor.read(count) && cursor.skip(2 + std::size_t(count) * 40 + 13);
    }
    if (typeName == "NiParticleGrowFade") return cursor.skip(16);
    if (typeName == "NiParticleColorModifier") return cursor.skip(12);
    if (typeName == "NiGravity") return cursor.skip(44);
    if (typeName == "NiParticlesData" || typeName == "NiAutoNormalParticlesData" ||
        typeName == "NiRotatingParticlesData")
        return consumeMorrowindGeometryData(cursor, false, nullptr,
            typeName == "NiRotatingParticlesData" ? 2 : 1);
    if (typeName == "NiRotatingParticles" || typeName == "NiAutoNormalParticles" ||
        typeName == "NiParticles") {
        // Particle GEOMETRY blocks share NiTriShape's tail: data ref + skin
        // ref. Their data and controller blocks are still unsized, so a file
        // whose only failure was the shape itself now gets one block further.
        return consumeMorrowindAvObject(cursor) && cursor.skip(8u);
    }
    if (typeName == "NiKeyframeController") {
        // NiTimeController (26 bytes: next ref, u16 flags, four floats, target
        // ptr) + the NiKeyframeData ref.
        return cursor.skip(26u + 4u);
    }
    if (typeName == "NiKeyframeData") {
        return consumeKeyframeData(cursor, /*xyzHasAxisOrder=*/true);
    }
    if (typeName == "NiSkinInstance") {
        // Below 10.1.0.101 there is no partition ref: data ref + skeleton root
        // + a counted bone-ref list.
        return cursor.skip(8u) && consumeCountedArray(cursor, 4u);
    }
    if (typeName == "NiSkinData") {
        // Transform (52), u32 bone count, the partition ref this generation
        // still carries, then per bone transform + sphere + u16-counted
        // (u16, float) weights -- the has-weights flag arrived at 4.2.1.0.
        std::uint32_t boneCount = 0;
        if (!cursor.skip(52u) || !cursor.read(boneCount) || !cursor.skip(4u)) {
            return false;
        }
        for (std::uint32_t bone = 0; bone < boneCount; ++bone) {
            std::uint16_t weightCount = 0;
            if (!cursor.skip(52u + 16u) || !cursor.read(weightCount)) {
                return false;
            }
            if (!cursor.skip(static_cast<std::size_t>(weightCount) * 6u)) {
                return false;
            }
        }
        return true;
    }
    if (typeName == "NiGeomMorpherController") {
        // NiTimeController + data ref + the always-active byte 4.0.0.2 has.
        return cursor.skip(26u + 4u + 1u);
    }
    if (typeName == "NiMorphData") {
        // u32 morphs, u32 vertices, u8 relative-targets, then per morph a FULL
        // float key group (the key list left morph groups after 10.1.0.0) and
        // the vertex deltas.
        std::uint32_t morphCount = 0;
        std::uint32_t vertexCount = 0;
        if (!cursor.read(morphCount) || !cursor.read(vertexCount) || !cursor.skip(1u)) {
            return false;
        }
        for (std::uint32_t morph = 0; morph < morphCount; ++morph) {
            // A MORPH key group reads its interpolation type EVEN WITH ZERO
            // KEYS -- the one place the key-group layout differs, and exactly
            // the case retail morphs hit: base targets carry no keys. The
            // shared consumer early-outs at zero, so this is spelled out.
            std::uint32_t keyCount = 0;
            std::uint32_t interpolation = 0;
            if (!cursor.read(keyCount) || !cursor.read(interpolation)) {
                return false;
            }
            std::size_t keyBytes = 0;
            switch (interpolation) {
                case 1u:
                case 5u: keyBytes = 8u; break;
                case 2u: keyBytes = 16u; break;
                case 3u: keyBytes = 20u; break;
                default:
                    if (keyCount != 0u) {
                        return false;
                    }
                    break;
            }
            if (!cursor.skip(static_cast<std::size_t>(keyCount) * keyBytes) ||
                !cursor.skip(static_cast<std::size_t>(vertexCount) * 12u)) {
                return false;
            }
        }
        return true;
    }
    if (typeName == "NiAlphaController") {
        return cursor.skip(26u + 4u);  // controller + data ref
    }
    if (typeName == "NiUVController") {
        return cursor.skip(26u + 2u + 4u);  // controller + u16 texture set + data ref
    }
    if (typeName == "NiUVData") {
        for (int channel = 0; channel < 4; ++channel) {
            std::uint32_t interpolation = 0;
            if (!consumeKeyGroup(cursor, 4u, false, interpolation)) {
                return false;
            }
        }
        return true;
    }
    if (typeName == "NiVisController") {
        return cursor.skip(26u + 4u);  // controller + data ref
    }
    if (typeName == "NiVisData") {
        return consumeCountedArray(cursor, 5u);  // (float time, u8 value) pairs
    }
    if (typeName == "NiFloatData") {
        std::uint32_t interpolation = 0;
        return consumeKeyGroup(cursor, 4u, false, interpolation);
    }
    if (typeName == "NiPosData") {
        std::uint32_t interpolation = 0;
        return consumeKeyGroup(cursor, 12u, false, interpolation);
    }
    if (typeName == "NiColorData") {
        std::uint32_t interpolation = 0;
        return consumeKeyGroup(cursor, 16u, false, interpolation);
    }
    if (typeName == "NiTextureEffect") {
        // NiDynamicEffect: the AV prefix plus a counted affected-node list (no
        // switch state below 10.1.0.106), then projection matrix + position,
        // filter/clamp/type/coord-gen dwords, the texture ref, a WIDE bool for
        // the clip plane, the plane itself, and the PS2 shorts.
        return consumeMorrowindAvObject(cursor) && consumeCountedArray(cursor, 4u) &&
               cursor.skip(36u + 12u + 4u + 4u + 4u + 4u + 4u + 4u + 16u + 4u);
    }
    if (typeName == "NiSourceTexture") {
        if (!consumeMorrowindObjectNet(cursor)) {
            return false;
        }
        std::uint8_t useExternal = 0;
        if (!cursor.read(useExternal)) {
            return false;
        }
        bool hasPixelData = false;
        if (useExternal != 0u) {
            if (!consumeMorrowindSizedString(cursor)) {  // file name
                return false;
            }
        } else {
            std::uint8_t hasData = 0;
            if (!cursor.read(hasData)) {
                return false;
            }
            hasPixelData = hasData != 0u;
        }
        if (hasPixelData && !cursor.skip(4u)) {  // NiPixelData ref
            return false;
        }
        // pixelLayout, useMipMaps, alphaFormat, then isStatic (one byte).
        return cursor.skip(12u) && cursor.skip(1u);
    }
    if (typeName == "NiTexturingProperty") {
        if (!consumeMorrowindObjectNet(cursor) || !cursor.skip(2u)) {  // flags
            return false;
        }
        if (!cursor.skip(4u)) {  // apply mode
            return false;
        }
        std::uint32_t textureCount = 0;
        if (!cursor.read(textureCount)) {
            return false;
        }
        for (std::uint32_t slot = 0; slot < textureCount; ++slot) {
            bool enabled = false;
            if (!readWideBool(cursor, enabled)) {
                return false;
            }
            if (!enabled) {
                continue;  // a disabled slot is the four bytes and nothing else
            }
            // source ref, clamp, filter, uvSet, the PS2 filter dword, then a
            // two-byte unknown that only exists at or below 4.1.0.12.
            if (!cursor.skip(4u * 5u) || !cursor.skip(2u)) {
                return false;
            }
            // The BUMP slot carries an inline luma bias and matrix right here,
            // which is a classic desync: it belongs to the property, not to the
            // slot struct, and only appears when slot 5 is enabled.
            if (slot == 5u && !cursor.skip(8u + 16u)) {
                return false;
            }
        }
        return true;
    }
    if (typeName == "NiMaterialProperty") {
        // flags, ambient/diffuse/specular/emissive (3f each), glossiness, alpha
        return consumeMorrowindObjectNet(cursor) && cursor.skip(2u + 48u + 8u);
    }
    if (typeName == "NiAlphaProperty") {
        return consumeMorrowindObjectNet(cursor) && cursor.skip(2u + 1u);
    }
    if (typeName == "NiZBufferProperty" || typeName == "NiShadeProperty" ||
        typeName == "NiDitherProperty" || typeName == "NiSpecularProperty" ||
        typeName == "NiWireframeProperty") {
        // All of these are NiObjectNET + a single u16 at this version. The
        // z-buffer test function is packed into those flag bits until 4.1.0.12.
        return consumeMorrowindObjectNet(cursor) && cursor.skip(2u);
    }
    if (typeName == "NiVertexColorProperty") {
        return consumeMorrowindObjectNet(cursor) && cursor.skip(2u + 4u + 4u);
    }
    if (typeName == "NiStencilProperty") {
        // flags + enabled byte, then test function, stencil ref, mask, fail,
        // z-fail, pass and draw mode. The last field used to be omitted here,
        // leaving the no-size-table walk four bytes before the next block.
        return consumeMorrowindObjectNet(cursor) && cursor.skip(2u + 1u + 4u * 7u);
    }
    if (typeName == "NiFogProperty") {
        return consumeMorrowindObjectNet(cursor) && cursor.skip(2u + 4u + 12u);
    }
    // Every extra-data block at 4.0.0.2 opens with a next-ref and a byte count
    // INSTEAD of a name -- the name arrives at 10.0.1.0. The byte count is the
    // payload length for NiExtraData and is otherwise redundant.
    if (typeName == "NiStringExtraData") {
        return cursor.skip(4u) && cursor.skip(4u) && consumeMorrowindSizedString(cursor);
    }
    if (typeName == "NiTextKeyExtraData") {
        if (!cursor.skip(4u) || !cursor.skip(4u)) {
            return false;
        }
        std::uint32_t keyCount = 0;
        if (!cursor.read(keyCount)) {
            return false;
        }
        for (std::uint32_t i = 0; i < keyCount; ++i) {
            if (!cursor.skip(4u) || !consumeMorrowindSizedString(cursor)) {
                return false;
            }
        }
        return true;
    }
    if (typeName == "NiVertWeightsExtraData") {
        if (!cursor.skip(4u)) {
            return false;
        }
        std::uint32_t recordSize = 0;
        if (!cursor.read(recordSize)) {
            return false;
        }
        std::uint16_t weightCount = 0;
        if (!cursor.read(weightCount)) {
            return false;
        }
        return cursor.skip(static_cast<std::size_t>(weightCount) * 4u);
    }
    if (typeName == "NiExtraData") {
        if (!cursor.skip(4u)) {
            return false;
        }
        std::uint32_t recordSize = 0;
        if (!cursor.read(recordSize)) {
            return false;
        }
        return cursor.skip(recordSize);
    }
    return false;
}

// NiTriShapeData / NiTriStripsData at 4.0.0.2.
//
// The UV handling is the trap. At this version the "data flags" word IS the UV
// set count with no masking, and it is read AFTER the colours -- then a separate
// four-byte hasUV bool follows, and when it is false the count is forced to zero
// even though the count field has already been consumed.
// One layout, two uses: `out` null measures the block for the sequential walk,
// non-null also extracts it. They must stay the same code -- a walker and a
// reader that disagree by one field produce a file that "parses" into noise.
bool consumeMorrowindGeometryData(ByteCursor& cursor, bool strips, GeometryBlock* out, int particleKind) {
    std::uint16_t vertexCount = 0;
    if (!cursor.read(vertexCount)) {
        return false;
    }
    const auto readVectorOrSkip = [&](bool present, std::size_t componentsPerVertex,
                                      std::vector<float>* dst) {
        const std::size_t floatCount = static_cast<std::size_t>(vertexCount) * componentsPerVertex;
        if (!present) {
            return true;
        }
        if (out == nullptr || dst == nullptr) {
            return cursor.skip(floatCount * sizeof(float));
        }
        dst->resize(floatCount);
        for (float& value : *dst) {
            if (!cursor.read(value)) {
                return false;
            }
        }
        return true;
    };

    bool hasVertices = false;
    if (!readWideBool(cursor, hasVertices) ||
        !readVectorOrSkip(hasVertices, 3u, out ? &out->positions : nullptr)) {
        return false;
    }
    bool hasNormals = false;
    if (!readWideBool(cursor, hasNormals) ||
        !readVectorOrSkip(hasNormals, 3u, out ? &out->normals : nullptr)) {
        return false;
    }
    if (!cursor.skip(16u)) {  // bounding sphere: centre + radius
        return false;
    }
    // Vertex colours are RGBA FLOATS here, not the packed bytes later versions
    // use -- 16 bytes per vertex, and skipping 4 desynchronizes the UV count.
    bool hasColors = false;
    if (!readWideBool(cursor, hasColors) ||
        !readVectorOrSkip(hasColors, 4u, out ? &out->colors : nullptr)) {
        return false;
    }
    std::uint16_t uvSetCount = 0;
    if (!cursor.read(uvSetCount)) {
        return false;
    }
    bool hasUv = false;
    if (!readWideBool(cursor, hasUv)) {
        return false;
    }
    if (!hasUv) {
        // The COUNT was already consumed; only the arrays are absent.
        uvSetCount = 0;
    }
    for (std::uint16_t set = 0; set < uvSetCount; ++set) {
        if (out && set == 0) out->uvSets.resize(uvSetCount);
        std::vector<float>* dst = out ? &out->uvSets[set] : nullptr;
        if (!readVectorOrSkip(true, 2u, dst)) {
            return false;
        }
    }
    if (out && !out->uvSets.empty()) out->uvs = out->uvSets.front();
    if (particleKind) {
        bool hasSizes = false, hasRotations = false;
        if (!cursor.skip(8) || !readWideBool(cursor, hasSizes) ||
            !cursor.skip(hasSizes ? std::size_t(vertexCount) * 4 : 0)) return false;
        if (particleKind == 2 && (!readWideBool(cursor, hasRotations) ||
            !cursor.skip(hasRotations ? std::size_t(vertexCount) * 16 : 0))) return false;
        return true;
    }
    std::uint16_t triangleCount = 0;
    if (!cursor.read(triangleCount)) {
        return false;
    }
    if (strips) {
        std::vector<std::uint16_t> lengths(triangleCount);
        for (std::uint16_t& length : lengths) {
            if (!cursor.read(length)) {
                return false;
            }
        }
        std::vector<std::uint16_t> strip;
        for (const std::uint16_t length : lengths) {
            strip.resize(length);
            for (std::uint16_t& point : strip) {
                if (!cursor.read(point)) {
                    return false;
                }
            }
            if (out != nullptr) {
                appendStripTriangles(strip, out->triangleIndices);
            }
        }
    } else {
        std::uint32_t indexCount = 0;
        if (!cursor.read(indexCount)) {
            return false;
        }
        // No hasTriangles bool at this version; it arrives after 10.0.1.2.
        if (out == nullptr) {
            if (!cursor.skip(static_cast<std::size_t>(indexCount) * 2u)) {
                return false;
            }
        } else {
            out->triangleIndices.resize(indexCount);
            for (std::uint32_t& index : out->triangleIndices) {
                std::uint16_t value = 0;
                if (!cursor.read(value)) {
                    return false;
                }
                index = value;
            }
        }
    }
    std::uint16_t matchGroupCount = 0;
    if (!cursor.read(matchGroupCount)) {
        return false;
    }
    for (std::uint16_t i = 0; i < matchGroupCount; ++i) {
        std::uint16_t count = 0;
        if (!cursor.read(count) || !cursor.skip(static_cast<std::size_t>(count) * 2u)) {
            return false;
        }
    }
    if (out != nullptr) {
        rejectUnusableTriangles(*out);
        out->valid = !out->positions.empty();
    }
    return true;
}

// Walks a 4.0.0.2 file, recording each block's bounds and synthesizing the type
// table the rest of the reader expects.
bool computeMorrowindBlockBounds(
    const std::vector<std::uint8_t>& bytes,
    NifHeader& header,
    std::size_t firstBlockOffset,
    std::vector<std::size_t>& blockStart,
    std::vector<std::size_t>& blockEnd,
    std::string& outError) {
    ByteCursor cursor(bytes.data(), bytes.size());
    cursor.seekAbsolute(firstBlockOffset);
    const std::size_t blockCount = header.blockTypeIndex.size();
    blockStart.assign(blockCount, 0u);
    blockEnd.assign(blockCount, 0u);
    std::unordered_map<std::string, std::uint16_t> typeIds;
    for (std::size_t i = 0; i < blockCount; ++i) {
        const std::size_t typeOffset = cursor.pos();
        std::string typeName;
        if (!cursor.readSizedString<std::uint32_t>(typeName) || typeName.empty()) {
            outError = "Truncated NIF 4.0.0.2 block type name at block " +
                       std::to_string(i) + " offset " + std::to_string(typeOffset);
            return false;
        }
        const auto inserted =
            typeIds.emplace(typeName, static_cast<std::uint16_t>(header.blockTypeNames.size()));
        if (inserted.second) {
            header.blockTypeNames.push_back(typeName);
        }
        header.blockTypeIndex[i] = inserted.first->second;
        blockStart[i] = cursor.pos();
        if (!consumeMorrowindBlock(cursor, typeName)) {
            outError = "Unsupported NIF 4.0.0.2 block type '" + typeName +
                       "' at block " + std::to_string(i) + " offset " +
                       std::to_string(typeOffset) + " (no size is derivable without it)";
            return false;
        }
        blockEnd[i] = cursor.pos();
        header.blockSize[i] = static_cast<std::uint32_t>(blockEnd[i] - blockStart[i]);
    }
    return true;
}

}  // namespace

bool computeSequentialBlockBounds(
    const std::vector<std::uint8_t>& bytes,
    const NifHeader& header,
    std::size_t firstBlockOffset,
    std::vector<std::size_t>& blockStart,
    std::vector<std::size_t>& blockEnd,
    std::string& outError
) {
    const std::size_t numBlocks = header.blockTypeIndex.size();
    blockStart.assign(numBlocks, 0u);
    blockEnd.assign(numBlocks, 0u);
    ByteCursor cursor(bytes.data(), bytes.size());
    cursor.seekAbsolute(firstBlockOffset);
    for (std::size_t i = 0; i < numBlocks; ++i) {
        const std::string& typeName = header.blockTypeNames[header.blockTypeIndex[i]];
        // Early 10.x streams prefix non-Havok blocks with a zero separator.
        // It belongs to the stream framing, not to the block's data bounds.
        if (header.version >= 0x0a000000u && header.version < 0x0a020000u &&
            !typeName.starts_with("bhk")) {
            std::uint32_t separator = 0;
            if (!cursor.read(separator) || separator != 0u) {
                outError = "Invalid or truncated NIF record separator before '" + typeName + "'";
                return false;
            }
        }
        blockStart[i] = cursor.pos();
        if (!consumeOblivionBlock(cursor, typeName, header.version, header.userVersion2)) {
            // Name the block that broke AND the one before it. These blocks
            // carry no size, so the walk can only fail where it notices, which
            // is one block PAST wherever it actually desynchronized -- and the
            // failing type is then a red herring that has usually been handled
            // correctly for years. The predecessor is the suspect.
            char where[192];
            std::snprintf(where, sizeof(where),
                          " at block %zu of %zu, offset %zu; previous block was '%s'",
                          i, numBlocks, blockStart[i],
                          i == 0u
                              ? "(none)"
                              : header.blockTypeNames[header.blockTypeIndex[i - 1u]].c_str());
            outError = "Could not size NIF block type '" + typeName + "'" + where;
            const std::size_t recentBegin = i > 7u ? i - 7u : 0u;
            outError += "; recent bounds:";
            for (std::size_t recent = recentBegin; recent < i; ++recent) {
                outError += " " +
                    header.blockTypeNames[header.blockTypeIndex[recent]] + "@" +
                    std::to_string(blockStart[recent]) + "-" +
                    std::to_string(blockEnd[recent]);
            }
            return false;
        }
        blockEnd[i] = cursor.pos();
        if (blockEnd[i] > bytes.size()) {
            outError = "NIF block walk overran the file at block '" + typeName + "'";
            return false;
        }
    }
    return true;
}

// Resolve the header and block ranges once for every public NIF reader.
// Morrowind and early Gamebryo files need a sequential walk because they do
// not carry the modern per-block size table.
static bool parseNifLayout(const std::vector<std::uint8_t>& bytes,
                    NifHeader& header,
                    std::vector<std::size_t>& blockStart,
                    std::vector<std::size_t>& blockEnd,
                    std::string& outError) {
    ByteCursor cursor(bytes.data(), bytes.size());
    if (!parseHeader(cursor, header, outError)) return false;

    const std::size_t numBlocks = header.blockTypeIndex.size();
    if (header.blockSize.size() != numBlocks) {
        outError = "NIF block type and size counts disagree";
        return false;
    }
    blockStart.resize(numBlocks);
    blockEnd.resize(numBlocks);
    if (header.inlineBlockTypes) {
        return computeMorrowindBlockBounds(
            bytes, header, cursor.pos(), blockStart, blockEnd, outError);
    }
    if (header.sequentialBlocks) {
        return computeSequentialBlockBounds(
            bytes, header, cursor.pos(), blockStart, blockEnd, outError);
    }
    std::size_t offset = cursor.pos();
    for (std::size_t i = 0; i < numBlocks; ++i) {
        if (offset > bytes.size() || header.blockSize[i] > bytes.size() - offset) {
            outError = "NIF block size table overruns the file";
            return false;
        }
        blockStart[i] = offset;
        offset += header.blockSize[i];
        blockEnd[i] = offset;
    }
    return true;
}

bool parseNifBlockSummary(
    const std::vector<std::uint8_t>& bytes, NifBlockSummary& outSummary, std::string& outError
) {
    outSummary = NifBlockSummary{};
    NifHeader header;
    std::vector<std::size_t> blockStart;
    std::vector<std::size_t> blockEnd;
    if (!parseNifLayout(bytes, header, blockStart, blockEnd, outError)) return false;
    const std::size_t numBlocks = blockStart.size();

    outSummary.blockTypeNames.reserve(numBlocks);
    outSummary.blockSizes.reserve(numBlocks);
    for (std::size_t i = 0; i < numBlocks; ++i) {
        outSummary.blockTypeNames.push_back(header.blockTypeNames[header.blockTypeIndex[i]]);
        outSummary.blockSizes.push_back(static_cast<std::uint32_t>(blockEnd[i] - blockStart[i]));
    }
    outSummary.blockStarts = std::move(blockStart);
    outSummary.strings = header.strings;
    outSummary.version = header.version;
    outSummary.inlineNames = header.inlineNames;
    return true;
}

constexpr float kHavokToBethesda = 69.99125f;

Mat4 quaternionTransform(float x, float y, float z, float w, float unitScale) {
    Mat4 out{};
    const float xx = x * x;
    const float yy = y * y;
    const float zz = z * z;
    const float xy = x * y;
    const float xz = x * z;
    const float yz = y * z;
    const float wx = w * x;
    const float wy = w * y;
    const float wz = w * z;
    out.m[0] = 1.0f - (2.0f * (yy + zz));
    out.m[1] = 2.0f * (xy - wz);
    out.m[2] = 2.0f * (xz + wy);
    out.m[4] = 2.0f * (xy + wz);
    out.m[5] = 1.0f - (2.0f * (xx + zz));
    out.m[6] = 2.0f * (yz - wx);
    out.m[8] = 2.0f * (xz - wy);
    out.m[9] = 2.0f * (yz + wx);
    out.m[10] = 1.0f - (2.0f * (xx + yy));
    for (int row = 0; row < 3; ++row) {
        for (int col = 0; col < 3; ++col) {
            out.m[(row * 4) + col] *= unitScale;
        }
    }
    return out;
}

void appendCollisionTriangle(
    std::vector<NifCollisionTriangle>& out, const Mat4& transform,
    const float a[3], const float b[3], const float c[3]) {
    NifCollisionTriangle triangle;
    const float* points[3] = {a, b, c};
    for (int point = 0; point < 3; ++point) {
        for (int row = 0; row < 3; ++row) {
            triangle.vertices[(point * 3) + row] =
                transform.m[(row * 4) + 0] * points[point][0] +
                transform.m[(row * 4) + 1] * points[point][1] +
                transform.m[(row * 4) + 2] * points[point][2] +
                transform.m[(row * 4) + 3];
        }
    }
    const float ab[3] = {triangle.vertices[3] - triangle.vertices[0],
                         triangle.vertices[4] - triangle.vertices[1],
                         triangle.vertices[5] - triangle.vertices[2]};
    const float ac[3] = {triangle.vertices[6] - triangle.vertices[0],
                         triangle.vertices[7] - triangle.vertices[1],
                         triangle.vertices[8] - triangle.vertices[2]};
    const float areaSq =
        std::pow((ab[1] * ac[2]) - (ab[2] * ac[1]), 2.0f) +
        std::pow((ab[2] * ac[0]) - (ab[0] * ac[2]), 2.0f) +
        std::pow((ab[0] * ac[1]) - (ab[1] * ac[0]), 2.0f);
    if (areaSq > 1e-8f) {
        out.push_back(triangle);
    }
}

void appendCollisionBox(
    std::vector<NifCollisionTriangle>& out, const Mat4& transform,
    const float minPoint[3], const float maxPoint[3]) {
    const float p[8][3] = {
        {minPoint[0], minPoint[1], minPoint[2]}, {maxPoint[0], minPoint[1], minPoint[2]},
        {maxPoint[0], maxPoint[1], minPoint[2]}, {minPoint[0], maxPoint[1], minPoint[2]},
        {minPoint[0], minPoint[1], maxPoint[2]}, {maxPoint[0], minPoint[1], maxPoint[2]},
        {maxPoint[0], maxPoint[1], maxPoint[2]}, {minPoint[0], maxPoint[1], maxPoint[2]}};
    static constexpr std::uint8_t kFaces[12][3] = {
        {0, 2, 1}, {0, 3, 2}, {4, 5, 6}, {4, 6, 7},
        {0, 1, 5}, {0, 5, 4}, {3, 7, 6}, {3, 6, 2},
        {0, 4, 7}, {0, 7, 3}, {1, 2, 6}, {1, 6, 5}};
    for (const auto& face : kFaces) {
        appendCollisionTriangle(out, transform, p[face[0]], p[face[1]], p[face[2]]);
    }
}

struct CompressedCollisionData {
    std::vector<NifCollisionTriangle> triangles;
};

bool readCompressedCollisionData(ByteCursor& cursor, CompressedCollisionData& out) {
    std::uint32_t bitsPerIndex = 0;
    std::uint32_t bitsPerWeldingIndex = 0;
    std::uint32_t maskWeldingIndex = 0;
    std::uint32_t maskIndex = 0;
    float error = 0.0f;
    float ignoredBounds[8];
    std::uint8_t weldingType = 0;
    std::uint8_t materialType = 0;
    if (!cursor.read(bitsPerIndex) || !cursor.read(bitsPerWeldingIndex) ||
        !cursor.read(maskWeldingIndex) || !cursor.read(maskIndex) ||
        !cursor.read(error) || !cursor.readBytes(ignoredBounds, sizeof(ignoredBounds)) ||
        !cursor.read(weldingType) || !cursor.read(materialType)) {
        return false;
    }
    (void)bitsPerIndex;
    (void)bitsPerWeldingIndex;
    (void)maskWeldingIndex;
    (void)weldingType;
    (void)materialType;
    for (int array = 0; array < 3; ++array) {
        std::uint32_t count = 0;
        if (!cursor.read(count) || count > cursor.size() / 4u || !cursor.skip(count * 4u)) {
            return false;
        }
    }
    std::uint32_t materialCount = 0;
    if (!cursor.read(materialCount) || materialCount > cursor.size() / 8u ||
        !cursor.skip(materialCount * 8u) || !cursor.skip(4u)) {
        return false;
    }

    struct QsTransform { float translation[4]; float rotation[4]; };
    std::uint32_t transformCount = 0;
    if (!cursor.read(transformCount) || transformCount > 65536u) {
        return false;
    }
    std::vector<QsTransform> transforms(transformCount);
    for (QsTransform& transform : transforms) {
        if (!cursor.readBytes(transform.translation, sizeof(transform.translation)) ||
            !cursor.readBytes(transform.rotation, sizeof(transform.rotation))) {
            return false;
        }
    }

    std::uint32_t bigVertexCount = 0;
    if (!cursor.read(bigVertexCount) || bigVertexCount > 10000000u) {
        return false;
    }
    std::vector<std::array<float, 3>> bigVertices(bigVertexCount);
    for (auto& vertex : bigVertices) {
        float w = 0.0f;
        if (!cursor.read(vertex[0]) || !cursor.read(vertex[1]) ||
            !cursor.read(vertex[2]) || !cursor.read(w)) {
            return false;
        }
    }
    std::uint32_t bigTriangleCount = 0;
    if (!cursor.read(bigTriangleCount) || bigTriangleCount > 10000000u) {
        return false;
    }
    const Mat4 havokScale = quaternionTransform(0, 0, 0, 1, kHavokToBethesda);
    for (std::uint32_t i = 0; i < bigTriangleCount; ++i) {
        std::uint16_t indices[3];
        std::uint32_t material = 0;
        std::uint16_t welding = 0;
        if (!cursor.readBytes(indices, sizeof(indices)) || !cursor.read(material) ||
            !cursor.read(welding)) {
            return false;
        }
        if (indices[0] >= bigVertices.size() || indices[1] >= bigVertices.size() ||
            indices[2] >= bigVertices.size()) {
            return false;
        }
        appendCollisionTriangle(out.triangles, havokScale,
            bigVertices[indices[0]].data(), bigVertices[indices[1]].data(),
            bigVertices[indices[2]].data());
    }

    std::uint32_t chunkCount = 0;
    if (!cursor.read(chunkCount) || chunkCount > 1000000u) {
        return false;
    }
    for (std::uint32_t chunkIndex = 0; chunkIndex < chunkCount; ++chunkIndex) {
        float translation[4];
        std::uint32_t material = 0;
        std::uint16_t reference = 0;
        std::uint16_t transformIndex = 0;
        if (!cursor.readBytes(translation, sizeof(translation)) || !cursor.read(material) ||
            !cursor.read(reference) || !cursor.read(transformIndex)) {
            return false;
        }
        auto readU16Vector = [&](std::vector<std::uint16_t>& values) {
            std::uint32_t count = 0;
            if (!cursor.read(count) || count > 30000000u) {
                return false;
            }
            values.resize(count);
            return count == 0u || cursor.readBytes(values.data(), count * sizeof(std::uint16_t));
        };
        std::vector<std::uint16_t> packedVertices;
        std::vector<std::uint16_t> indices;
        std::vector<std::uint16_t> stripLengths;
        std::vector<std::uint16_t> welding;
        if (!readU16Vector(packedVertices) || !readU16Vector(indices) ||
            !readU16Vector(stripLengths) || !readU16Vector(welding) ||
            packedVertices.size() % 3u != 0u) {
            return false;
        }
        Mat4 chunkTransform = havokScale;
        chunkTransform.m[3] = translation[0] * kHavokToBethesda;
        chunkTransform.m[7] = translation[1] * kHavokToBethesda;
        chunkTransform.m[11] = translation[2] * kHavokToBethesda;
        if (transformIndex != 0xffffu && transformIndex < transforms.size()) {
            const QsTransform& qs = transforms[transformIndex];
            Mat4 authored = quaternionTransform(
                qs.rotation[0], qs.rotation[1], qs.rotation[2], qs.rotation[3], 1.0f);
            authored.m[3] = qs.translation[0] * kHavokToBethesda;
            authored.m[7] = qs.translation[1] * kHavokToBethesda;
            authored.m[11] = qs.translation[2] * kHavokToBethesda;
            chunkTransform = multiply(authored, chunkTransform);
        }
        std::vector<std::array<float, 3>> vertices(packedVertices.size() / 3u);
        for (std::size_t i = 0; i < vertices.size(); ++i) {
            vertices[i] = {packedVertices[i * 3u] * error,
                           packedVertices[(i * 3u) + 1u] * error,
                           packedVertices[(i * 3u) + 2u] * error};
        }
        const auto indexValue = [&](std::uint16_t encoded) -> std::uint32_t {
            return static_cast<std::uint32_t>(encoded) & maskIndex;
        };
        std::size_t cursorIndex = 0;
        const auto appendIndexed = [&](std::uint32_t ia, std::uint32_t ib, std::uint32_t ic) {
            if (ia >= vertices.size() || ib >= vertices.size() || ic >= vertices.size()) {
                return false;
            }
            appendCollisionTriangle(out.triangles, chunkTransform,
                vertices[ia].data(), vertices[ib].data(), vertices[ic].data());
            return true;
        };
        for (const std::uint16_t length : stripLengths) {
            if (length < 3u || cursorIndex + length > indices.size()) {
                return false;
            }
            for (std::size_t k = 2; k < length; ++k) {
                std::uint32_t ia = indexValue(indices[cursorIndex + k - 2u]);
                std::uint32_t ib = indexValue(indices[cursorIndex + k - 1u]);
                const std::uint32_t ic = indexValue(indices[cursorIndex + k]);
                if ((k & 1u) != 0u) {
                    std::swap(ia, ib);
                }
                if (!appendIndexed(ia, ib, ic)) {
                    return false;
                }
            }
            cursorIndex += length;
        }
        if ((indices.size() - cursorIndex) % 3u != 0u) {
            return false;
        }
        while (cursorIndex < indices.size()) {
            if (!appendIndexed(indexValue(indices[cursorIndex]),
                               indexValue(indices[cursorIndex + 1u]),
                               indexValue(indices[cursorIndex + 2u]))) {
                return false;
            }
            cursorIndex += 3u;
        }
    }
    return cursor.skip(4u);
}

struct CollisionBlockContext {
    const std::vector<std::uint8_t>& bytes;
    const NifHeader& header;
    const std::vector<std::size_t>& starts;
    const std::vector<std::size_t>& ends;
    const std::vector<Mat4>& nodeTransforms;
    const std::vector<bool>& nodeTransformValid;
};

bool extractCollisionShape(
    const CollisionBlockContext& context, std::int32_t blockRef,
    const Mat4& parentTransform, std::vector<NifCollisionTriangle>& out,
    std::unordered_set<std::int32_t>& visiting) {
    if (blockRef < 0 || static_cast<std::size_t>(blockRef) >= context.starts.size() ||
        !visiting.insert(blockRef).second) {
        return false;
    }
    const std::size_t index = static_cast<std::size_t>(blockRef);
    const std::string& type =
        context.header.blockTypeNames[context.header.blockTypeIndex[index]];
    ByteCursor cursor(context.bytes.data() + context.starts[index],
                      context.ends[index] - context.starts[index]);
    const auto finish = [&](bool result) {
        visiting.erase(blockRef);
        return result;
    };
    if (type == "bhkMoppBvTreeShape") {
        std::int32_t child = -1;
        return finish(cursor.read(child) &&
                      extractCollisionShape(context, child, parentTransform, out, visiting));
    }
    if (type == "bhkCompressedMeshShape") {
        std::int32_t target = -1;
        std::uint32_t userData = 0;
        float radius = 0.0f;
        float scale[4];
        std::int32_t dataRef = -1;
        if (!cursor.read(target) || !cursor.read(userData) || !cursor.read(radius) ||
            !cursor.skip(4u) || !cursor.readBytes(scale, sizeof(scale)) ||
            !cursor.skip(20u) || !cursor.read(dataRef) || dataRef < 0 ||
            static_cast<std::size_t>(dataRef) >= context.starts.size()) {
            return finish(false);
        }
        const std::size_t dataIndex = static_cast<std::size_t>(dataRef);
        const std::string& dataType =
            context.header.blockTypeNames[context.header.blockTypeIndex[dataIndex]];
        if (dataType != "bhkCompressedMeshShapeData") {
            return finish(false);
        }
        ByteCursor dataCursor(context.bytes.data() + context.starts[dataIndex],
                              context.ends[dataIndex] - context.starts[dataIndex]);
        CompressedCollisionData data;
        if (!readCompressedCollisionData(dataCursor, data)) {
            return finish(false);
        }
        Mat4 shapeScale{};
        shapeScale.m[0] = scale[0];
        shapeScale.m[5] = scale[1];
        shapeScale.m[10] = scale[2];
        const Mat4 transform = multiply(parentTransform, shapeScale);
        for (NifCollisionTriangle triangle : data.triangles) {
            appendCollisionTriangle(out, transform, &triangle.vertices[0],
                                    &triangle.vertices[3], &triangle.vertices[6]);
        }
        return finish(true);
    }
    if (type == "bhkBoxShape") {
        float radius = 0.0f;
        float extents[3];
        if (!cursor.skip(4u) || !cursor.read(radius) || !cursor.skip(8u) ||
            !cursor.readBytes(extents, sizeof(extents))) {
            return finish(false);
        }
        float minPoint[3];
        float maxPoint[3];
        for (int axis = 0; axis < 3; ++axis) {
            minPoint[axis] = -extents[axis] * kHavokToBethesda;
            maxPoint[axis] = extents[axis] * kHavokToBethesda;
        }
        appendCollisionBox(out, parentTransform, minPoint, maxPoint);
        return finish(true);
    }
    if (type == "bhkConvexVerticesShape") {
        if (!cursor.skip(32u)) {
            return finish(false);
        }
        std::uint32_t vertexCount = 0;
        if (!cursor.read(vertexCount) || vertexCount == 0u || vertexCount > 1000000u) {
            return finish(false);
        }
        float minPoint[3] = {std::numeric_limits<float>::max(),
                             std::numeric_limits<float>::max(),
                             std::numeric_limits<float>::max()};
        float maxPoint[3] = {-std::numeric_limits<float>::max(),
                             -std::numeric_limits<float>::max(),
                             -std::numeric_limits<float>::max()};
        for (std::uint32_t i = 0; i < vertexCount; ++i) {
            float vertex[4];
            if (!cursor.readBytes(vertex, sizeof(vertex))) {
                return finish(false);
            }
            for (int axis = 0; axis < 3; ++axis) {
                const float value = vertex[axis] * kHavokToBethesda;
                minPoint[axis] = std::min(minPoint[axis], value);
                maxPoint[axis] = std::max(maxPoint[axis], value);
            }
        }
        appendCollisionBox(out, parentTransform, minPoint, maxPoint);
        return finish(true);
    }
    if (type == "bhkTransformShape" || type == "bhkConvexTransformShape") {
        std::int32_t child = -1;
        float raw[16];
        if (!cursor.read(child) || !cursor.skip(16u) ||
            !cursor.readBytes(raw, sizeof(raw))) {
            return finish(false);
        }
        Mat4 transform{};
        for (int row = 0; row < 4; ++row) {
            for (int col = 0; col < 4; ++col) {
                transform.m[(row * 4) + col] = raw[(col * 4) + row];
            }
        }
        transform.m[3] *= kHavokToBethesda;
        transform.m[7] *= kHavokToBethesda;
        transform.m[11] *= kHavokToBethesda;
        return finish(extractCollisionShape(
            context, child, multiply(parentTransform, transform), out, visiting));
    }
    if (type == "bhkListShape" || type == "bhkConvexListShape") {
        std::uint32_t count = 0;
        if (!cursor.read(count) || count > 1000000u) {
            return finish(false);
        }
        std::vector<std::int32_t> children(count);
        if (count != 0u && !cursor.readBytes(children.data(), count * sizeof(std::int32_t))) {
            return finish(false);
        }
        for (const std::int32_t child : children) {
            if (!extractCollisionShape(context, child, parentTransform, out, visiting)) {
                return finish(false);
            }
        }
        return finish(true);
    }
    if (type == "bhkPackedNiTriStripsShape") {
        // Skyrim/Fallout's packed-shape block ends with its data reference.
        if (cursor.size() < 4u) {
            return finish(false);
        }
        cursor.seekAbsolute(cursor.size() - 4u);
        std::int32_t dataRef = -1;
        if (!cursor.read(dataRef) || dataRef < 0 ||
            static_cast<std::size_t>(dataRef) >= context.starts.size()) {
            return finish(false);
        }
        const std::size_t dataIndex = static_cast<std::size_t>(dataRef);
        const std::string& dataType =
            context.header.blockTypeNames[context.header.blockTypeIndex[dataIndex]];
        if (dataType != "hkPackedNiTriStripsData") {
            return finish(false);
        }
        ByteCursor dataCursor(context.bytes.data() + context.starts[dataIndex],
                              context.ends[dataIndex] - context.starts[dataIndex]);
        std::uint32_t triangleCount = 0;
        if (!dataCursor.read(triangleCount) || triangleCount > 10000000u) {
            return finish(false);
        }
        struct PackedTriangle { std::uint16_t index[3]; std::uint16_t welding; };
        std::vector<PackedTriangle> triangles(triangleCount);
        if (triangleCount != 0u &&
            !dataCursor.readBytes(triangles.data(), triangleCount * sizeof(PackedTriangle))) {
            return finish(false);
        }
        std::uint32_t vertexCount = 0;
        std::uint8_t compressed = 0;
        if (!dataCursor.read(vertexCount) || !dataCursor.read(compressed) || compressed != 0u ||
            vertexCount > 10000000u) {
            return finish(false);
        }
        std::vector<std::array<float, 3>> vertices(vertexCount);
        for (auto& vertex : vertices) {
            if (!dataCursor.readBytes(vertex.data(), sizeof(float) * 3u)) {
                return finish(false);
            }
            for (float& value : vertex) {
                value *= kHavokToBethesda;
            }
        }
        for (const PackedTriangle& triangle : triangles) {
            if (triangle.index[0] >= vertices.size() || triangle.index[1] >= vertices.size() ||
                triangle.index[2] >= vertices.size()) {
                return finish(false);
            }
            appendCollisionTriangle(out, parentTransform,
                vertices[triangle.index[0]].data(), vertices[triangle.index[1]].data(),
                vertices[triangle.index[2]].data());
        }
        return finish(true);
    }
    return finish(false);
}

static void extractStaticCollisionTriangles(const CollisionBlockContext& collisionContext,
                                     NifModel& outModel) {
    const auto& bytes = collisionContext.bytes;
    const auto& header = collisionContext.header;
    const auto& blockStart = collisionContext.starts;
    const auto& blockEnd = collisionContext.ends;
    const auto& nodeWorldTransforms = collisionContext.nodeTransforms;
    const auto& nodeWorldTransformValid = collisionContext.nodeTransformValid;
    const std::size_t numBlocks = blockStart.size();
    // Havok collision is a graph parallel to the visible scene graph. A
    // bhkCollisionObject names its target AVObject and rigid body; the body
    // names the root shape. Extraction is deliberately all-or-nothing per NIF:
    // a partially understood graph would leave invisible holes, while the cell
    // builder can safely fall back to this NIF's opaque visible triangles.
    if (header.userVersion2 >= 83u) {
        std::vector<NifCollisionTriangle> authoredTriangles;
        bool foundStaticCollision = false;
        bool collisionGraphSupported = true;
        for (std::size_t i = 0; i < numBlocks; ++i) {
            const std::string& type =
                header.blockTypeNames[header.blockTypeIndex[i]];
            if (type != "bhkCollisionObject" && type != "bhkBlendCollisionObject") {
                continue;
            }
            ByteCursor objectCursor(bytes.data() + blockStart[i], blockEnd[i] - blockStart[i]);
            std::int32_t targetRef = -1;
            std::uint16_t flags = 0;
            std::int32_t bodyRef = -1;
            if (!objectCursor.read(targetRef) || !objectCursor.read(flags) ||
                !objectCursor.read(bodyRef) || bodyRef < 0 ||
                static_cast<std::size_t>(bodyRef) >= numBlocks) {
                collisionGraphSupported = false;
                break;
            }
            const std::size_t bodyIndex = static_cast<std::size_t>(bodyRef);
            const std::string& bodyType =
                header.blockTypeNames[header.blockTypeIndex[bodyIndex]];
            if (bodyType != "bhkRigidBody" && bodyType != "bhkRigidBodyT") {
                collisionGraphSupported = false;
                break;
            }
            ByteCursor bodyCursor(bytes.data() + blockStart[bodyIndex],
                                  blockEnd[bodyIndex] - blockStart[bodyIndex]);
            std::int32_t shapeRef = -1;
            if (!bodyCursor.read(shapeRef) || bodyCursor.size() <= 224u) {
                collisionGraphSupported = false;
                break;
            }
            bodyCursor.seekAbsolute(224u);
            std::uint8_t motionType = 0;
            if (!bodyCursor.read(motionType)) {
                collisionGraphSupported = false;
                break;
            }
            // Skyrim's NIF Havok enum uses 1-3 for dynamic bodies and 4-7 for
            // keyframed/fixed variants. Dynamic clutter and ragdolls must not
            // become frozen architecture.
            if (motionType < 4u || motionType > 7u) {
                continue;
            }
            foundStaticCollision = true;

            Mat4 targetTransform{};
            if (targetRef >= 0 && static_cast<std::size_t>(targetRef) < numBlocks &&
                nodeWorldTransformValid[static_cast<std::size_t>(targetRef)]) {
                targetTransform = nodeWorldTransforms[static_cast<std::size_t>(targetRef)];
            }
            bodyCursor.seekAbsolute(52u);
            float translation[4];
            float rotation[4];
            if (!bodyCursor.readBytes(translation, sizeof(translation)) ||
                !bodyCursor.readBytes(rotation, sizeof(rotation))) {
                collisionGraphSupported = false;
                break;
            }
            Mat4 bodyTransform = quaternionTransform(
                rotation[0], rotation[1], rotation[2], rotation[3], 1.0f);
            bodyTransform.m[3] = translation[0] * kHavokToBethesda;
            bodyTransform.m[7] = translation[1] * kHavokToBethesda;
            bodyTransform.m[11] = translation[2] * kHavokToBethesda;
            std::unordered_set<std::int32_t> visiting;
            if (!extractCollisionShape(collisionContext, shapeRef,
                                       multiply(targetTransform, bodyTransform),
                                       authoredTriangles, visiting)) {
                collisionGraphSupported = false;
                break;
            }
        }
        if (foundStaticCollision && collisionGraphSupported && !authoredTriangles.empty()) {
            outModel.collisionTriangles = std::move(authoredTriangles);
        }
    }

}

struct ClassicBaseTexture {
    bool valid = false;
    bool transformed = false;
    float offset[2]{}, scale[2]{1, 1}, center[2]{0.5f, 0.5f};
    float rotation = 0;
    std::uint32_t method = 0;
    std::int32_t source = -1;
    std::uint32_t clamp = 3, uvSet = 0;
};
ClassicBaseTexture readMorrowindBaseTexture(ByteCursor& cursor) {
    ClassicBaseTexture result;
    std::uint32_t count = 0, filter = 0;
    bool enabled = false;
    if (!readNiObjectNetPrefix(cursor, true, true) || !cursor.skip(6) ||
        !cursor.read(count) || count == 0 || count > 16 ||
        !readWideBool(cursor, enabled) || !enabled ||
        !cursor.read(result.source) || !cursor.read(result.clamp) ||
        !cursor.read(filter) || !cursor.read(result.uvSet) || !cursor.skip(6) ||
        result.clamp > 3 || result.uvSet > 63) return result;
    result.valid = true;
    return result;
}

ClassicBaseTexture readGamebryoBaseTexture(ByteCursor& cursor, std::uint32_t version) {
    ClassicBaseTexture result;
    std::uint32_t count = 0, filter = 0;
    std::uint8_t enabled = 0;
    if (!readNiObjectNetPrefix(cursor, true, false) ||
        !cursor.skip(4u + (version <= kLegacyOblivionNifVersion2 ? 2u : 0u)) ||
        !cursor.read(count) || count == 0 || count > 16 || !cursor.read(enabled) || !enabled ||
        !cursor.read(result.source) || !cursor.read(result.clamp) ||
        !cursor.read(filter) || !cursor.read(result.uvSet) || result.clamp > 3 || result.uvSet > 63 ||
        (version <= kPs2TexDescMaxVersion && !cursor.skip(4u))) return result;
    if (version >= 0x0a010000u) {
        std::uint8_t transformed = 0;
        if (!cursor.read(transformed)) return result;
        result.transformed = transformed != 0;
        if (result.transformed && (!cursor.read(result.offset) || !cursor.read(result.scale) ||
            !cursor.read(result.rotation) || !cursor.read(result.method) || !cursor.read(result.center) ||
            result.method > 2u)) return result;
    }
    result.valid = true;
    return result;
}

void applyClassicUvTransform(std::vector<float>& uvs, const ClassicBaseTexture& base) {
    if (!base.valid || !base.transformed) return;
    const float c = std::cos(base.rotation), s = std::sin(base.rotation);
    for (std::size_t i = 0; i + 1 < uvs.size(); i += 2) {
        float u = uvs[i], v = uvs[i + 1];
        // nif.xml TransformMethod matrices, applied right to left.
        if (base.method == 1u) { // Center * Scale * Rotation * Translate * Back
            u += base.offset[0] - base.center[0];
            v += base.offset[1] - base.center[1];
            uvs[i] = base.center[0] + base.scale[0] * (c*u - s*v);
            uvs[i+1] = base.center[1] + base.scale[1] * (s*u + c*v);
        } else { // Center * Rotation * Back * [FromMaya] * Translate * Scale
            u = u * base.scale[0] + base.offset[0];
            v = v * base.scale[1] + base.offset[1];
            if (base.method == 2u) v = 1.0f - v;
            u -= base.center[0]; v -= base.center[1];
            uvs[i] = base.center[0] + c*u - s*v;
            uvs[i+1] = base.center[1] + s*u + c*v;
        }
    }
}

// NiSourceTexture may follow the property that references it, so link classic
// texture paths only after the block scan has finished.
static void resolveTexturingPropertyPaths(
    const std::vector<std::uint8_t>& bytes, const NifHeader& header,
    const std::vector<std::size_t>& blockStart,
    const std::vector<std::size_t>& blockEnd,
    const std::vector<std::string>& sourceTexturePaths,
    std::vector<std::string>& texturingPropertyPaths) {
    for (std::size_t i = 0; i < blockStart.size(); ++i) {
        if (header.blockTypeNames[header.blockTypeIndex[i]] != "NiTexturingProperty") continue;
        ByteCursor propertyCursor(bytes.data() + blockStart[i], blockEnd[i] - blockStart[i]);
        std::string fileName;
        if (header.version <= kOblivionNifVersion5) {
            const auto base = header.version == kMorrowindNifVersion
                ? readMorrowindBaseTexture(propertyCursor) : readGamebryoBaseTexture(propertyCursor, header.version);
            if (base.valid && base.source >= 0 && std::size_t(base.source) < sourceTexturePaths.size())
                texturingPropertyPaths[i] = sourceTexturePaths[base.source];
        } else if (findTexturingPropertySource(propertyCursor, sourceTexturePaths, fileName)) {
            texturingPropertyPaths[i] = std::move(fileName);
        }
    }
}

struct StaticNifBlockState {
    std::vector<AvObjectFields> nodeFields;
    std::vector<bool> isNiNode;
    std::vector<bool> isTriShape;
    std::vector<GeometryBlock> geometry;
    std::vector<TextureSetBlock> textureSets;
    // Per shader-property block, the texture set it names (-1 when absent).
    std::vector<std::int32_t> shaderTextureSetRefs;
    std::vector<bool> lightingShaderTwoSided;
    std::vector<bool> lightingShaderTreeAnim;
    std::vector<bool> lightingShaderVertexAlpha;
    std::vector<bool> lightingShaderValid;
    std::vector<NifLightingMaterial> lightingMaterials;
    // Per NiSkinInstance block, the NiSkinPartition holding its geometry.
    std::vector<std::int32_t> skinPartitionRefs;
    // Diffuse paths reached through the older NiTexturingProperty ->
    // NiSourceTexture chain instead of BSShaderTextureSet.
    std::vector<std::string> sourceTexturePaths;
    std::vector<std::string> texturingPropertyPaths;
    std::vector<NifSkyMaterial> skyMaterials;
    std::vector<std::string> noLightingTexturePaths;
    std::vector<bool> noLightingProperty;
    std::vector<EffectShaderPropertyBlock> effectShaderProperties;
    std::vector<AlphaPropertyBlock> alphaProperties;
    std::vector<StencilPropertyBlock> stencilProperties;
    std::unordered_set<std::int32_t> referencedAsChild;

    explicit StaticNifBlockState(std::size_t count)
        : nodeFields(count),
          isNiNode(count, false),
          isTriShape(count, false),
          geometry(count),
          textureSets(count),
          shaderTextureSetRefs(count, -1),
          lightingShaderTwoSided(count, false),
          lightingShaderTreeAnim(count, false),
          lightingShaderVertexAlpha(count, false),
          lightingShaderValid(count, false),
          lightingMaterials(count),
          skinPartitionRefs(count, -1),
          sourceTexturePaths(count),
          texturingPropertyPaths(count),
          skyMaterials(count),
          noLightingTexturePaths(count),
          noLightingProperty(count, false),
          effectShaderProperties(count),
          alphaProperties(count),
          stencilProperties(count) {}
};

static bool decodeStaticNifBlocks(
    const std::vector<std::uint8_t>& bytes, const NifHeader& header,
    const std::vector<std::size_t>& blockStart,
    const std::vector<std::size_t>& blockEnd,
    NifModel& outModel, std::string& outError, StaticNifBlockState& blocks) {
    const std::size_t numBlocks = blockStart.size();
    auto& nodeFields = blocks.nodeFields;
    auto& isNiNode = blocks.isNiNode;
    auto& isTriShape = blocks.isTriShape;
    auto& geometry = blocks.geometry;
    auto& textureSets = blocks.textureSets;
    auto& shaderTextureSetRefs = blocks.shaderTextureSetRefs;
    auto& lightingShaderTwoSided = blocks.lightingShaderTwoSided;
    auto& lightingShaderTreeAnim = blocks.lightingShaderTreeAnim;
    auto& lightingShaderVertexAlpha = blocks.lightingShaderVertexAlpha;
    auto& lightingShaderValid = blocks.lightingShaderValid;
    auto& lightingMaterials = blocks.lightingMaterials;
    auto& skinPartitionRefs = blocks.skinPartitionRefs;
    auto& sourceTexturePaths = blocks.sourceTexturePaths;
    auto& skyMaterials = blocks.skyMaterials;
    auto& noLightingTexturePaths = blocks.noLightingTexturePaths;
    auto& noLightingProperty = blocks.noLightingProperty;
    auto& effectShaderProperties = blocks.effectShaderProperties;
    auto& alphaProperties = blocks.alphaProperties;
    auto& stencilProperties = blocks.stencilProperties;
    auto& referencedAsChild = blocks.referencedAsChild;

    for (std::size_t i = 0; i < numBlocks; ++i) {
        const std::string& typeName = header.blockTypeNames[header.blockTypeIndex[i]];
        if (typeName == "NiControllerManager" || typeName == "NiControllerSequence" ||
            typeName == "NiTransformController" ||
            typeName == "NiMultiTargetTransformController" ||
            typeName == "NiKeyframeController") {
            outModel.hasEmbeddedTransformAnimation = true;
        }
        ByteCursor blockCursor(
            bytes.data() + blockStart[i], blockEnd[i] - blockStart[i]);

        if (header.version == kMorrowindNifVersion &&
            typeName == "NiTextKeyExtraData") {
            std::int32_t nextExtraData = -1;
            std::uint32_t recordSize = 0u;
            std::uint32_t keyCount = 0u;
            if (!blockCursor.read(nextExtraData) || !blockCursor.read(recordSize) ||
                !blockCursor.read(keyCount) || keyCount > 100000u) {
                outError = "Morrowind NiTextKeyExtraData header is malformed";
                return false;
            }
            (void)nextExtraData;
            (void)recordSize;
            outModel.textKeys.reserve(outModel.textKeys.size() + keyCount);
            for (std::uint32_t keyIndex = 0u; keyIndex < keyCount; ++keyIndex) {
                NifTextKey key;
                if (!blockCursor.read(key.time) || !std::isfinite(key.time) ||
                    !blockCursor.readSizedString<std::uint32_t>(key.text)) {
                    outError = "Morrowind NiTextKeyExtraData key is malformed";
                    return false;
                }
                outModel.textKeys.push_back(std::move(key));
            }
            continue;
        }

        // Any type whose name ends in "Node" is ATTEMPTED as a node even when
        // it is not in the list above. That collapses the old "unhandled node
        // type" case into the parse-failure case, which matters because the two
        // were handled differently and only one of them was guarded: an
        // unhandled type never reached readNiNode, so nodeParseFailedCount
        // stayed 0, the root-scan fallback below ran anyway, and the type's
        // children were promoted to roots and walked from identity -- the
        // reparent-to-origin bug this file exists to prevent, still reachable
        // through any NiNode-derived type the list happens not to name.
        //
        // Safe because recognition is proved structurally, not by name:
        // readNiNode rejects anything whose child count does not fit the block
        // or that lacks the effects-count trailer. A "*Node" type that is not
        // NiNode-derived fails that and is counted, rather than misparsed.
        if (isNodeTypeName(typeName) || looksLikeUnhandledNodeType(typeName)) {
            AvObjectFields fields;
            if (readNiNode(blockCursor, header.userVersion2, header.inlineNames,
                           header.inlineBlockTypes, fields, typeName)) {
                nodeFields[i] = std::move(fields);
                isNiNode[i] = true;
                if (typeName == "NiBSAnimationNode" &&
                    (nodeFields[i].flags & 0x20u) != 0u) {
                    outModel.autoPlayEmbeddedAnimations = true;
                }
                for (const std::int32_t child : nodeFields[i].children) {
                    referencedAsChild.insert(child);
                }
                if (!isNodeTypeName(typeName)) {
                    // Parsed fine, but the type is not one we knew about.
                    ++outModel.unhandledNodeTypeCount;
                }
            } else {
                // Counted rather than ignored. Salvaging the child refs here
                // would be unsound -- a failed walk IS a desync, so those refs
                // are exactly the bytes that cannot be trusted -- so the
                // subtree is left unreachable and simply not drawn.
                ++outModel.nodeParseFailedCount;
                if (std::find(outModel.failedNodeTypes.begin(), outModel.failedNodeTypes.end(),
                              typeName) == outModel.failedNodeTypes.end()) {
                    outModel.failedNodeTypes.push_back(typeName);
                }
            }
        } else if (typeName == "NiTriShape" || typeName == "NiTriStrips" ||
                   typeName == "BSSegmentedTriShape") {
            // BSSegmentedTriShape is NiTriShape with a segment array appended
            // after the fields this reader consumes, so the same decode works
            // and the trailing segments are simply not read.
            //
            // It is what every distant-LOD landscape block is built from:
            // meshes\landscape\lod\<worldspace>\blocks\*.level4.x<X>.y<Y>.nif
            // holds a BSMultiBoundNode wrapping one BSSegmentedTriShape and a
            // plain NiTriShapeData. Without this branch those files parsed
            // "successfully" and yielded zero shapes -- the silent-drop failure
            // mode, not an error.
            AvObjectFields fields;
            if (readNiTriBasedGeom(blockCursor, header.userVersion2, header.inlineNames, header.inlineBlockTypes, fields)) {
                nodeFields[i] = std::move(fields);
                isTriShape[i] = true;
            }
        } else if (typeName == "BSTriShape" || typeName == "BSDynamicTriShape" ||
                   typeName == "BSSubIndexTriShape" || typeName == "BSMeshLODTriShape") {
            // Skyrim's merged shape+data block. The three variants share this
            // block's whole layout and only append a tail, which is never read:
            // the block-size table means an unread tail costs nothing here,
            // where in Oblivion the same situation cost a resynchronization.
            //
            // dataRef points at the block ITSELF, because in this generation a
            // shape and its data ARE one block. Everything downstream indexes
            // geometry[dataRef], so that is the whole join between the two
            // generations at this seam.
            AvObjectFields fields;
            GeometryBlock geom;
            if (readBsTriShape(blockCursor, header.userVersion2, header.inlineNames,
                               header.inlineBlockTypes, fields, geom,
                               typeName == "BSDynamicTriShape")) {
                fields.dataRef = static_cast<std::int32_t>(i);
                nodeFields[i] = std::move(fields);
                geometry[i] = std::move(geom);
                isTriShape[i] = true;
            } else {
                ++outModel.skippedShapeCount;
            }
        } else if (typeName == "NiSkinInstance" || typeName == "BSDismemberSkinInstance") {
            std::int32_t partitionRef = -1;
            if (readNiSkinInstancePartitionRef(blockCursor, partitionRef)) {
                skinPartitionRefs[i] = partitionRef;
            }
        } else if (typeName == "NiSkinPartition") {
            GeometryBlock geom;
            if (readNiSkinPartitionGeometry(blockCursor, geom)) {
                geometry[i] = std::move(geom);
            }
        } else if (typeName == "BSLightingShaderProperty") {
            std::int32_t textureSetRef = -1;
            bool twoSided = false;
            bool treeAnim = false;
            bool vertexAlpha = false;
            if (readBsLightingShaderTextureSetRef(
                    blockCursor, textureSetRef, twoSided, treeAnim, vertexAlpha, &lightingMaterials[i])) {
                shaderTextureSetRefs[i] = textureSetRef;
                lightingShaderTwoSided[i] = twoSided;
                lightingShaderTreeAnim[i] = treeAnim;
                lightingShaderVertexAlpha[i] = vertexAlpha;
                lightingShaderValid[i] = true;
            }
        } else if (typeName == "BSShaderPPLightingProperty") {
            std::int32_t textureSetRef = -1;
            if (readBsShaderTextureSetRef(blockCursor, textureSetRef)) {
                shaderTextureSetRefs[i] = textureSetRef;
            }
        } else if (typeName == "BSShaderNoLightingProperty") {
            noLightingProperty[i] = true;
            std::string fileName;
            if (readBsShaderNoLightingTexture(blockCursor, fileName)) {
                noLightingTexturePaths[i] = std::move(fileName);
            }
        } else if (typeName == "BSSkyShaderProperty" && header.userVersion2 == 100u) {
            NifSkyMaterial material;
            std::int32_t name = -1, controller = -1;
            std::uint32_t extras = 0;
            if (blockCursor.read(name) && blockCursor.read(extras) && extras <= 1024 &&
                blockCursor.skip(extras * 4u) && blockCursor.read(controller) &&
                blockCursor.read(material.flags1) && blockCursor.read(material.flags2) &&
                blockCursor.read(material.uvOffset) && blockCursor.read(material.uvScale) &&
                blockCursor.readSizedString<std::uint32_t>(material.texture) &&
                blockCursor.read(material.objectType) &&
                std::isfinite(material.uvOffset[0]) && std::isfinite(material.uvOffset[1]) &&
                std::isfinite(material.uvScale[0]) && std::isfinite(material.uvScale[1])) {
                material.valid = true;
                noLightingProperty[i] = true;
                noLightingTexturePaths[i] = material.texture;
                skyMaterials[i] = std::move(material);
            }
        } else if (typeName == "BSEffectShaderProperty") {
            EffectShaderPropertyBlock effect;
            if (readBsEffectShaderProperty(blockCursor, header.userVersion2, effect)) {
                effectShaderProperties[i] = std::move(effect);
            }
        } else if (typeName == "NiSourceTexture") {
            std::string fileName;
            if (findSourceTextureFileName(blockCursor, header.strings, fileName)) {
                sourceTexturePaths[i] = std::move(fileName);
            }
        } else if (typeName == "BSShaderTextureSet") {
            TextureSetBlock set;
            if (readBsShaderTextureSet(blockCursor, set)) {
                textureSets[i] = std::move(set);
            }
        } else if (typeName == "NiAlphaProperty") {
            AlphaPropertyBlock alpha;
            if (readNiAlphaProperty(blockCursor, header.userVersion2, header.inlineNames, header.inlineBlockTypes, alpha)) {
                alphaProperties[i] = alpha;
            }
        } else if (typeName == "NiStencilProperty") {
            StencilPropertyBlock stencil;
            if (readNiStencilProperty(
                    blockCursor, header.version, header.inlineNames, stencil)) {
                stencilProperties[i] = stencil;
            }
        } else if (typeName == "NiTriShapeData" || typeName == "NiTriStripsData") {
            GeometryBlock block;
            const bool isStrips = (typeName == "NiTriStripsData");
            // Not counted here: a data block that fails to parse is counted
            // once, at the shape that references it in the DFS below. Counting
            // both sites reported 2 for a single lost shape.
            if (readGeometryData(blockCursor, blockEnd[i] - blockStart[i], isStrips,
                             header.inlineBlockTypes, header.version, block) &&
                block.valid) {
                outModel.outOfRangeTriangleCount += block.outOfRangeTriangles;
                outModel.degenerateTriangleCount += block.degenerateTriangles;
                geometry[i] = std::move(block);
            }
        }
        // Every other block type is intentionally left unparsed: the next
        // block always starts at blockStart[i+1] regardless of what (if
        // anything) was read here.
    }

    return true;
}

bool parseNifStaticMesh(const std::vector<std::uint8_t>& bytes, NifModel& outModel, std::string& outError) {
    outModel = NifModel{};
    NifHeader header;
    std::vector<std::size_t> blockStart;
    std::vector<std::size_t> blockEnd;
    if (!parseNifLayout(bytes, header, blockStart, blockEnd, outError)) return false;
    const std::size_t numBlocks = blockStart.size();

    StaticNifBlockState blocks(numBlocks);
    if (!decodeStaticNifBlocks(bytes, header, blockStart, blockEnd,
                               outModel, outError, blocks)) return false;
    auto& nodeFields = blocks.nodeFields;
    auto& isNiNode = blocks.isNiNode;
    auto& isTriShape = blocks.isTriShape;
    auto& geometry = blocks.geometry;
    auto& textureSets = blocks.textureSets;
    auto& shaderTextureSetRefs = blocks.shaderTextureSetRefs;
    auto& lightingShaderTwoSided = blocks.lightingShaderTwoSided;
    auto& lightingShaderTreeAnim = blocks.lightingShaderTreeAnim;
    auto& lightingShaderVertexAlpha = blocks.lightingShaderVertexAlpha;
    auto& lightingShaderValid = blocks.lightingShaderValid;
    auto& lightingMaterials = blocks.lightingMaterials;
    auto& skinPartitionRefs = blocks.skinPartitionRefs;
    auto& sourceTexturePaths = blocks.sourceTexturePaths;
    auto& texturingPropertyPaths = blocks.texturingPropertyPaths;
    auto& skyMaterials = blocks.skyMaterials;
    auto& noLightingTexturePaths = blocks.noLightingTexturePaths;
    auto& noLightingProperty = blocks.noLightingProperty;
    auto& effectShaderProperties = blocks.effectShaderProperties;
    auto& alphaProperties = blocks.alphaProperties;
    auto& stencilProperties = blocks.stencilProperties;
    auto& referencedAsChild = blocks.referencedAsChild;

    std::vector<MaterialAnimationBlock> materialBlocks;
    materialBlocks.reserve(numBlocks);
    for (std::size_t i=0;i<numBlocks;++i)
        materialBlocks.push_back({header.blockTypeNames[header.blockTypeIndex[i]],
            std::span<const std::uint8_t>(bytes.data()+blockStart[i],blockEnd[i]-blockStart[i])});
    std::vector<std::vector<MaterialAnimationTrack>> materialTracks(numBlocks);
    std::vector<std::uint32_t> unsupportedMaterialTracks(numBlocks);
    const auto sequenceTracks = (header.userVersion2 == 83u || header.userVersion2 == 100u)
        ? readNifEffectSequences(materialBlocks, header.strings)
        : std::vector<std::vector<MaterialAnimationTrack>>(numBlocks);
    std::vector<std::int32_t> effectParents(numBlocks, -1);
    for (std::size_t i = 0; i < numBlocks; ++i)
        for (auto child : nodeFields[i].children)
            if (child >= 0 && std::size_t(child) < numBlocks) effectParents[child] = int(i);
    if (header.userVersion2 == 83u || header.userVersion2 == 100u) {
        for (std::size_t i=0;i<numBlocks;++i) {
            if (lightingShaderValid[i] || effectShaderProperties[i].valid)
                materialTracks[i]=readNifMaterialAnimation(materialBlocks,int(i),sourceTexturePaths,
                    unsupportedMaterialTracks[i]);
            materialTracks[i].insert(materialTracks[i].end(), sequenceTracks[i].begin(), sequenceTracks[i].end());
        }
    }

    std::unordered_set<std::string> animatedNodeNames;
    if (outModel.hasEmbeddedTransformAnimation) {
        std::vector<std::string> targetNamesByBlock(numBlocks);
        for (std::size_t i = 0; i < numBlocks; ++i) {
            if (!nodeFields[i].name.empty()) {
                targetNamesByBlock[i] = nodeFields[i].name;
            } else if (nodeFields[i].nameRef >= 0 &&
                       static_cast<std::size_t>(nodeFields[i].nameRef) < header.strings.size()) {
                targetNamesByBlock[i] =
                    header.strings[static_cast<std::size_t>(nodeFields[i].nameRef)];
            }
        }
        std::string animationError;
        if (parseNifEmbeddedAnimations(
                bytes, targetNamesByBlock, outModel.embeddedAnimations, animationError)) {
            for (const KfAnimation& animation : outModel.embeddedAnimations) {
                for (const KfBoneTrack& track : animation.tracks) {
                    if (!track.nodeName.empty()) {
                        animatedNodeNames.insert(track.nodeName);
                    }
                }
            }
        }
    }

    resolveTexturingPropertyPaths(bytes, header, blockStart, blockEnd,
        sourceTexturePaths, texturingPropertyPaths);

    // DFS from the file's declared roots, accumulating world transforms and
    // emitting one NifShape per reachable NiTriShape with valid geometry.
    //
    // Roots come from the FOOTER, which states them explicitly. The old rule --
    // "every node nobody claims as a child is a root" -- is what produced the
    // floating geometry: an unrecognized or unparsed parent left its children
    // unclaimed, so each was promoted to a root and walked from IDENTITY,
    // dropping every ancestor translation and landing the subtree on the model
    // origin. Reading the roots instead means an unreachable subtree is simply
    // not drawn, which is a diagnosable outcome rather than a wrong one.
    std::vector<std::size_t> stack;
    std::vector<Mat4> transformStack;
    std::vector<std::int32_t> animationOwnerStack;
    std::vector<std::int32_t> footerRoots;
    if (readFooterRoots(bytes, blockEnd, footerRoots)) {
        for (const std::int32_t root : footerRoots) {
            // Skip what cannot be walked: nif.xml lists a first-person camera
            // among the roots "even if it is not a root object", and NiCamera
            // derives from NiAVObject, not NiNode -- it has no children list.
            if (root >= 0 && static_cast<std::size_t>(root) < numBlocks &&
                (isNiNode[static_cast<std::size_t>(root)] ||
                 isTriShape[static_cast<std::size_t>(root)])) {
                stack.push_back(static_cast<std::size_t>(root));
                transformStack.push_back(Mat4{});
                animationOwnerStack.push_back(-1);
            }
        }
        outModel.usedFooterRoots = !stack.empty();
    }
    // Fall back to the old scan only when the footer gave us nothing walkable,
    // and only when every node in the file parsed -- a parse failure is exactly
    // the condition under which the scan invents a wrong root.
    if (stack.empty() && outModel.nodeParseFailedCount == 0u) {
        for (std::size_t i = 0; i < numBlocks; ++i) {
            if (isNiNode[i] &&
                referencedAsChild.find(static_cast<std::int32_t>(i)) == referencedAsChild.end()) {
                stack.push_back(i);
                transformStack.push_back(Mat4{});
                animationOwnerStack.push_back(-1);
            }
        }
    }

    // Skyrim replaces a file-root NiNode's local placement with the REFR
    // transform. Preserve child transforms, but do not bake the exporter's
    // root transform into the geometry a second time. Root shapes (BTR/LOD)
    // are geometry rather than placement wrappers and keep their transform.
    if (header.userVersion2 >= 83u) {
        for (const std::size_t root : stack) {
            if (!isNiNode[root]) continue;
            nodeFields[root].translation[0] = 0.0f;
            nodeFields[root].translation[1] = 0.0f;
            nodeFields[root].translation[2] = 0.0f;
            for (int i = 0; i < 9; ++i) {
                nodeFields[root].rotation[i] = (i % 4 == 0) ? 1.0f : 0.0f;
            }
            nodeFields[root].scale = 1.0f;
        }
    }

    // A SKINNED SHAPE'S GEOMETRY IS TWO HOPS AWAY. Its own dataSize is 0; the
    // vertices are in the NiSkinPartition that its NiSkinInstance names. Both of
    // those blocks come AFTER the shape in file order, so the link can only be
    // made once every block has been classified -- which is here.
    //
    // Link the partition in bind pose first. Animated banner NIFs often author
    // that pose under strong lateral wind, so the caller may subsequently run
    // applyNifBannerGravityRestPose() before packing the model into the scene.
    for (std::size_t i = 0; i < numBlocks; ++i) {
        if (!isTriShape[i] || geometry[i].valid) {
            continue;
        }
        const std::int32_t skinRef = nodeFields[i].skinRef;
        if (skinRef < 0 || static_cast<std::size_t>(skinRef) >= numBlocks) {
            continue;
        }
        const std::int32_t partitionRef = skinPartitionRefs[static_cast<std::size_t>(skinRef)];
        if (partitionRef < 0 || static_cast<std::size_t>(partitionRef) >= numBlocks ||
            !geometry[static_cast<std::size_t>(partitionRef)].valid) {
            continue;
        }
        nodeFields[i].dataRef = partitionRef;
    }

    // Gamebryo properties INHERIT down the scene graph: a NiAlphaProperty or
    // NiStencilProperty on a NiNode applies to every shape beneath it, not just
    // to the node itself. Walking only a shape's own property list therefore
    // misses them entirely, and a missed alpha property is not a subtle error --
    // the shape renders fully opaque, showing the black that Fallout's DDS files
    // carry underneath their transparent texels. That is the "black polygons on
    // the saloon sign" symptom.
    //
    // It used to be masked: applyTextureAlphaCutoutFlags inferred a cutout from
    // texture CONTENT and happened to catch these. That inference is off for
    // this importer now (ImportedScene::alphaFlagsAuthored, set by cell_builder)
    // because it also forced alpha test onto authored-opaque shapes sharing a
    // texture with a real cutout, so nothing covers the gap any more.
    //
    // Carried as the accumulated ref list rather than as resolved flags, so the
    // shape's own resolution loop handles an inherited property with exactly
    // the same code it handles its own with.
    std::vector<std::vector<std::int32_t>> inheritedPropertyStack;
    inheritedPropertyStack.assign(stack.size(), std::vector<std::int32_t>{});
    std::vector<Mat4> animationParentTransforms(numBlocks);
    std::vector<Mat4> animationBindTransforms(numBlocks);
    std::vector<Mat4> nodeWorldTransforms(numBlocks);
    std::vector<bool> nodeWorldTransformValid(numBlocks, false);

    std::vector<bool> visited(numBlocks, false);
    while (!stack.empty()) {
        const std::size_t blockIndex = stack.back();
        const Mat4 parentTransform = transformStack.back();
        std::int32_t animationOwner = animationOwnerStack.back();
        std::vector<std::int32_t> inheritedProperties = std::move(inheritedPropertyStack.back());
        stack.pop_back();
        transformStack.pop_back();
        animationOwnerStack.pop_back();
        inheritedPropertyStack.pop_back();

        if (blockIndex >= numBlocks || visited[blockIndex]) {
            continue;  // guards against malformed/cyclic child references
        }
        visited[blockIndex] = true;

        const Mat4 localTransform = makeTrs(
            nodeFields[blockIndex].translation, nodeFields[blockIndex].rotation, nodeFields[blockIndex].scale);
        const Mat4 worldTransform = multiply(parentTransform, localTransform);
        nodeWorldTransforms[blockIndex] = worldTransform;
        nodeWorldTransformValid[blockIndex] = true;

        const AvObjectFields& currentFields = nodeFields[blockIndex];
        const std::string* currentName = &currentFields.name;
        if (currentName->empty() && currentFields.nameRef >= 0 &&
            static_cast<std::size_t>(currentFields.nameRef) < header.strings.size()) {
            currentName = &header.strings[static_cast<std::size_t>(currentFields.nameRef)];
        }
        if (!currentName->empty() && animatedNodeNames.contains(*currentName)) {
            animationOwner = static_cast<std::int32_t>(blockIndex);
            animationParentTransforms[blockIndex] = parentTransform;
            animationBindTransforms[blockIndex] = worldTransform;
        }

        // COLLISION GEOMETRY IS REAL GEOMETRY, and it must not be drawn.
        //
        // Morrowind has no Havok: a mesh's collision hull is an ordinary
        // NiTriShape subtree parented to a node whose TYPE NAME is
        // RootCollisionNode, and the type name is the entire semantics -- on
        // disk the block is a bare NiNode with no extra fields. Drawn, those
        // hulls are untextured, UV-less slabs sitting a few units outside the
        // wall they approximate: they read as flat green panels over the
        // building, as faces missing where the hull occludes the real wall, and
        // as z-fighting where the two are coplanar. All three of those were
        // visible on Seyda Neen's shacks.
        //
        // ex_de_shack_01.nif is the worked example: 39 shapes, of which the
        // first three have uvs 0 and no texture. Those three are the hull.
        //
        // Skipped by not descending, rather than by dropping the shapes: the
        // subtree contributes nothing else, and stopping here also skips its
        // transform and property accumulation.
        if (blockIndex < header.blockTypeIndex.size() &&
            header.blockTypeNames[header.blockTypeIndex[blockIndex]] == "RootCollisionNode") {
            continue;
        }

        // AN EDITOR MARKER IS INSIDE THE MESH, NOT ONLY IN ITS FILE NAME.
        //
        // cell_builder already drops whole models whose path looks like a
        // marker (marker_*.nif, \markers\). That rule cannot see this one:
        // dungeons\misc\collisionbox01.nif is an ordinary static, placed by
        // name, whose geometry hangs under a NiNode called "EditorMarker" --
        // one NiTriStrips, 48 triangles, no UVs, no texture set, a bhkBoxShape
        // beside it. It is an invisible collision wall a level designer stood
        // around a building; the Construction Set draws it and the game does
        // not. Drawn here it is an untextured WHITE SLAB, and the several of
        // them around one building read as scaffolding erected over it. Skingrad
        // has them by the Chapel of Julianos.
        //
        // The name is the whole semantics, exactly as with RootCollisionNode
        // above: on disk the block is a bare NiNode, and its flags word (0x0010
        // here) is not distinguishable from any other node's. NiAVObject does
        // carry a hidden bit, but this mesh does not set it -- checking that
        // instead skips nothing, which was measured before this was written.
        //
        // Skipped by not descending: the subtree is marker geometry all the way
        // down, and stopping here also drops its transform and properties.
        // Both name storages have to be consulted: Oblivion and Morrowind write
        // the name inline in the block, the Fallout generations write an index
        // into the header string table. Fallout ships EditorMarker nodes too.
        {
            const AvObjectFields& fields = nodeFields[blockIndex];
            const std::string* blockName = &fields.name;
            if (blockName->empty() && fields.nameRef >= 0 &&
                static_cast<std::size_t>(fields.nameRef) < header.strings.size()) {
                blockName = &header.strings[static_cast<std::size_t>(fields.nameRef)];
            }
            if (*blockName == kEditorMarkerNodeName) {
                ++outModel.editorMarkerShapeCount;
                continue;
            }
        }
        // NiAVObject bit 0 is HIDDEN, and the game honours it: nothing under a
        // hidden node draws. The load-bearing case is particle EMITTER SOURCE
        // meshes -- shrineofboethiah01.nif's "emit2", "pStripEmitter07" and
        // "OrderedAlphaBound" are BSTriShapes a NiPSysMeshEmitter spawns from,
        // authored hidden, with no UVs and no shader, and vertices tens of
        // thousands of units across. Drawn literally, ONE such shape is a flat
        // near-white plane over several cells of landscape -- it appears a beat
        // after the terrain (its cell builds slowly) and reads as a renderer
        // bug rather than as a flag nobody checked.
        //
        // Skipped by not descending, exactly like EditorMarker above: hidden
        // applies to the whole subtree.
        if ((nodeFields[blockIndex].flags & 0x1u) != 0u) {
            ++outModel.hiddenShapeCount;
            continue;
        }
        if (isNiNode[blockIndex]) {
            // What this node contributes to everything below it: whatever it
            // inherited, plus its own properties.
            std::vector<std::int32_t> childInherited = inheritedProperties;
            childInherited.insert(
                childInherited.end(),
                nodeFields[blockIndex].properties.begin(),
                nodeFields[blockIndex].properties.end());
            const AvObjectFields& node = nodeFields[blockIndex];
            const bool isSwitch = node.switchChildIndex != -2;
            if (isSwitch && node.children.size() > 1u) {
                outModel.inactiveSwitchSubtreeCount +=
                    static_cast<std::uint32_t>(node.children.size() - 1u);
            }
            for (std::size_t childIndex = 0; childIndex < node.children.size(); ++childIndex) {
                if (isSwitch && static_cast<std::int32_t>(childIndex) != node.switchChildIndex) {
                    continue;
                }
                const std::int32_t child = node.children[childIndex];
                if (child >= 0 && static_cast<std::size_t>(child) < numBlocks) {
                    stack.push_back(static_cast<std::size_t>(child));
                    transformStack.push_back(worldTransform);
                    animationOwnerStack.push_back(animationOwner);
                    inheritedPropertyStack.push_back(childInherited);
                }
            }
        } else if (isTriShape[blockIndex]) {
            const std::int32_t dataRef = nodeFields[blockIndex].dataRef;
            if (dataRef < 0 || static_cast<std::size_t>(dataRef) >= numBlocks || !geometry[dataRef].valid) {
                // Count it. This path used to drop the shape silently, which is
                // how every NiTriStrips mesh in the game — the majority of them
                // — went missing with no diagnostic at all.
                ++outModel.skippedShapeCount;
                continue;
            }
            const GeometryBlock& src = geometry[dataRef];
            NifShape shape;
            if (blockIndex < header.blockTypeIndex.size()) {
                shape.sourceBlockType =
                    header.blockTypeNames[header.blockTypeIndex[blockIndex]];
            }
            const std::int32_t nameRef = nodeFields[blockIndex].nameRef;
            if (!nodeFields[blockIndex].name.empty()) {
                shape.name = nodeFields[blockIndex].name;
            } else if (nameRef >= 0 && static_cast<std::size_t>(nameRef) < header.strings.size()) {
                shape.name = header.strings[static_cast<std::size_t>(nameRef)];
            }
            if (animationOwner >= 0) {
                const auto ownerIndex = static_cast<std::size_t>(animationOwner);
                const AvObjectFields& ownerFields = nodeFields[ownerIndex];
                if (!ownerFields.name.empty()) {
                    shape.animationNodeName = ownerFields.name;
                } else if (ownerFields.nameRef >= 0 &&
                           static_cast<std::size_t>(ownerFields.nameRef) < header.strings.size()) {
                    shape.animationNodeName =
                        header.strings[static_cast<std::size_t>(ownerFields.nameRef)];
                }
                std::memcpy(
                    shape.animationParentTransform,
                    animationParentTransforms[ownerIndex].m,
                    sizeof(shape.animationParentTransform));
                std::memcpy(
                    shape.animationBindTransform,
                    animationBindTransforms[ownerIndex].m,
                    sizeof(shape.animationBindTransform));
            }
            // Resolve this shape's material properties. A shader property
            // (BSShaderPPLightingProperty / BSShaderNoLightingProperty) points
            // at a BSShaderTextureSet, but its field layout shifts with
            // userVersion2 across FO3/FNV patch levels. Rather than hard-code
            // an offset — the exact class of guess that produced the format
            // bugs already found in this file — scan the block's 4-byte-aligned
            // words for the first one that indexes a block actually parsed as
            // a BSShaderTextureSet. Wrong-by-construction is impossible: a
            // candidate is only accepted if it resolves to the right type.
            // BSShaderNoLightingProperty's directly-named texture is held back
            // until every property has been walked, rather than assigned in
            // place. The loop below is first-property-wins -- it bails on any
            // property once shape.diffuseTexturePath is non-empty -- so
            // assigning inline would let a NoLighting property that happens to
            // come first suppress a BSShaderTextureSet later in the same list.
            // A texture set is the richer source -- it also names the normal map,
            // which the normal-mapping path reads out of slot 1 -- so it wins,
            // and this is the fallback for shapes that have nothing else.
            // Holding it back is what makes this reader provably unable to
            // change any texture that already resolved, which the before/after
            // in the header comment relies on.
            ClassicBaseTexture classicBase;
            std::string noLightingFallback;
            bool shapeReversedWinding = false;
            bool shapeHasStencilProperty = false;
            const EffectShaderPropertyBlock* effectMaterial = nullptr;
            bool vertexAlphaResolved = false;
            bool vertexAlphaEnabled = true;  // classic NIFs keep their existing semantics
            const auto applyProperty = [&](std::int32_t propertyRef) {
                if (propertyRef < 0 || static_cast<std::size_t>(propertyRef) >= numBlocks) {
                    return;
                }
                const auto propertyIndex = static_cast<std::size_t>(propertyRef);
                if (!shape.skyMaterial.valid && skyMaterials[propertyIndex].valid)
                    shape.skyMaterial = skyMaterials[propertyIndex];
                shape.unlit = shape.unlit || noLightingProperty[propertyIndex];
                shape.twoSided = shape.twoSided || lightingShaderTwoSided[propertyIndex];
                // Own properties are visited before inherited ones. The first
                // BSLightingShaderProperty therefore owns this decision just as
                // it owns the shape's texture; a parent material cannot turn a
                // deliberately disabled vertex-alpha channel back on.
                if (!vertexAlphaResolved && lightingShaderValid[propertyIndex]) {
                    shape.lightingMaterial = lightingMaterials[propertyIndex];
                    shape.materialAnimations = materialTracks[propertyIndex];
                    shape.unsupportedMaterialControllers = unsupportedMaterialTracks[propertyIndex];
                    if(!shape.lightingMaterial.parametersValid) {
                        shape.unsupportedMaterialControllers+=std::uint32_t(shape.materialAnimations.size());
                        shape.materialAnimations.clear();
                    }
                    vertexAlphaEnabled = lightingShaderVertexAlpha[propertyIndex];
                    vertexAlphaResolved = true;
                }
                // Reuse the packed unlit bit as the source-material marker.
                // The shader distinguishes TreeAnim from a true emissive by
                // its authored alpha-test + two-sided combination and applies
                // wrapped foliage lighting instead of taking the unlit exit.
                shape.unlit = shape.unlit || lightingShaderTreeAnim[propertyIndex];
                if (effectShaderProperties[propertyIndex].valid) {
                    // Effect_Lighting distinguishes lit foam/water from emitters.
                    // The source texture alone does not imply self illumination.
                    effectMaterial = &effectShaderProperties[propertyIndex];
                    shape.materialAnimations = materialTracks[propertyIndex];
                    shape.unsupportedMaterialControllers = unsupportedMaterialTracks[propertyIndex];
                    shape.effectPaletteTexturePath = effectMaterial->paletteTexture;
                    shape.effectPaletteFlags = effectMaterial->paletteFlags;
                    shape.effectPaletteColorRow = effectMaterial->baseRed;
                    shape.unlit = shape.unlit || !effectMaterial->effectLighting;
                    vertexAlphaResolved = true;
                    vertexAlphaEnabled = effectMaterial->vertexAlpha;
                    shape.twoSided =
                        shape.twoSided || effectShaderProperties[propertyIndex].twoSided;
                    if (shape.diffuseTexturePath.empty()) {
                        shape.diffuseTexturePath =
                            effectShaderProperties[propertyIndex].sourceTexture;
                    }
                }
                if (noLightingFallback.empty() && !noLightingTexturePaths[propertyIndex].empty()) {
                    noLightingFallback = noLightingTexturePaths[propertyIndex];
                }
                if (alphaProperties[propertyIndex].valid) {
                    // A shape carries at most one alpha property in practice;
                    // if it somehow carries two, the one that turns the test on
                    // is the one whose threshold means anything.
                    if (alphaProperties[propertyIndex].alphaTest && !shape.alphaTest) {
                        shape.alphaThreshold = alphaProperties[propertyIndex].alphaThreshold;
                        if (alphaProperties[propertyIndex].alphaTest) {
                            ++outModel.alphaTestFunctionCounts
                                 [alphaProperties[propertyIndex].alphaTestFunction & 0x7u];
                        }
                    }
                    shape.alphaTest = shape.alphaTest || alphaProperties[propertyIndex].alphaTest;
                    shape.alphaBlend = shape.alphaBlend || alphaProperties[propertyIndex].alphaBlend;
                    shape.blendMode = alphaProperties[propertyIndex].blendMode;
                    if (shape.alphaTest) {
                        shape.alphaSemantic = NifAlphaSemantic::Cutout;
                    } else if (shape.alphaBlend) {
                        shape.alphaSemantic = NifAlphaSemantic::ExplicitBlend;
                    }
                    return;
                }
                if (stencilProperties[propertyIndex].valid) {
                    shapeHasStencilProperty = true;
                    shape.twoSided = shape.twoSided || stencilProperties[propertyIndex].twoSided;
                    shapeReversedWinding =
                        shapeReversedWinding || stencilProperties[propertyIndex].reversedWinding;
                    ++outModel.stencilDrawModeCounts[stencilProperties[propertyIndex].drawMode & 0x3u];
                    return;
                }
                if (header.version == kMorrowindNifVersion &&
                    header.blockTypeNames[header.blockTypeIndex[propertyIndex]] == "NiMaterialProperty") {
                    ByteCursor materialCursor(bytes.data() + blockStart[propertyIndex],
                        blockEnd[propertyIndex] - blockStart[propertyIndex]);
                    float diffuse[4] = {1, 1, 1, 1};
                    if (readNiObjectNetPrefix(materialCursor, true, true) && materialCursor.skip(14) &&
                        materialCursor.readBytes(diffuse, 12) && materialCursor.skip(28) && materialCursor.read(diffuse[3])) {
                        if (std::all_of(std::begin(diffuse), std::end(diffuse), [](float v) { return std::isfinite(v); }))
                            std::copy_n(diffuse, 4, shape.classicDiffuse);
                    }
                    return;
                }
                if (!shape.diffuseTexturePath.empty()) {
                    return;
                }
                if (!texturingPropertyPaths[propertyIndex].empty()) {
                    shape.diffuseTexturePath = texturingPropertyPaths[propertyIndex];
                    if (header.version <= kOblivionNifVersion5) {
                        ByteCursor propertyCursor(bytes.data() + blockStart[propertyIndex],
                            blockEnd[propertyIndex] - blockStart[propertyIndex]);
                        const auto base = header.version == kMorrowindNifVersion
                            ? readMorrowindBaseTexture(propertyCursor) : readGamebryoBaseTexture(propertyCursor, header.version);
                        classicBase = base;
                        shape.baseTextureClampMode = base.clamp;
                        shape.baseTextureUvSet = base.uvSet;
                    }
                    return;
                }
                // A texture set, when the property has one. Type-validate the
                // resolved ref: the layout above is read, not guessed, so this
                // is an assertion rather than a search.
                const std::int32_t textureSetRef = shaderTextureSetRefs[propertyIndex];
                if (textureSetRef >= 0 && static_cast<std::size_t>(textureSetRef) < numBlocks) {
                    const TextureSetBlock& set = textureSets[static_cast<std::size_t>(textureSetRef)];
                    if (set.valid && !set.textures.empty() && !set.textures.front().empty()) {
                        shape.diffuseTexturePath = set.textures.front();
                        shape.lightingMaterial.textures = set.textures;
                        if (set.textures.size() > 1u && !set.textures[1].empty()) {
                            shape.normalTexturePath = set.textures[1];
                        }
                    }
                    return;
                }
                if (!noLightingTexturePaths[propertyIndex].empty()) {
                    return;  // held back; applied after the loop if nothing better won
                }
                // Record what this actually was. A property that is neither an
                // alpha property nor something we got a texture out of is
                // exactly the case that leaves a shape untextured.
                if (propertyIndex < header.blockTypeIndex.size()) {
                    const std::string& typeName =
                        header.blockTypeNames[header.blockTypeIndex[propertyIndex]];
                    if (std::find(
                            outModel.unresolvedPropertyTypes.begin(),
                            outModel.unresolvedPropertyTypes.end(),
                            typeName) == outModel.unresolvedPropertyTypes.end()) {
                        outModel.unresolvedPropertyTypes.push_back(typeName);
                    }
                }
            };
            // The shape's OWN properties first, then the ones inherited from its
            // ancestors. Order matters and this one is deliberate: the diffuse
            // texture resolves first-wins, so going own-first means a shape that
            // resolves a texture today resolves the same texture after this
            // change, and a parent's texture property can never override a
            // shape's own. The alpha, stencil and unlit flags accumulate with
            // ||, so an inherited property can only ever turn one ON for a shape
            // that had none -- which is the only direction this fix is allowed
            // to move, since every shape rendering correctly today is a shape
            // whose own properties already said everything.
            for (const std::int32_t propertyRef : nodeFields[blockIndex].properties) {
                applyProperty(propertyRef);
            }
            for (const std::int32_t propertyRef : inheritedProperties) {
                applyProperty(propertyRef);
            }
            if (shape.diffuseTexturePath.empty() && !noLightingFallback.empty()) {
                shape.diffuseTexturePath = std::move(noLightingFallback);
            }
            // Oblivion's NiTriStrips application default is effectively
            // DRAW_BOTH unless a NiStencilProperty explicitly selects a face.
            // Large Imperial City wall and paving meshes rely on that default;
            // forcing the modern renderer's CCW-only default cuts rectangular
            // holes through their camera-facing sheets.
            if ((header.version == kOblivionNifVersion ||
                 header.version == kOblivionNifVersion5) &&
                shape.sourceBlockType == "NiTriStrips" &&
                !shapeHasStencilProperty) {
                shape.twoSided = true;
            }

            shape.uvs = header.version <= kOblivionNifVersion5
                ? (shape.baseTextureUvSet < src.uvSets.size() ? src.uvSets[shape.baseTextureUvSet] : std::vector<float>{})
                : src.uvs;
            applyClassicUvTransform(shape.uvs, classicBase);
            // Visibility of every ancestor gates this shape independently.
            // Keep the mesh resident so a later sequence can reveal it.
            for (int ancestor = int(blockIndex), depth = 0;
                 ancestor >= 0 && depth++ < int(numBlocks); ancestor = effectParents[ancestor]) {
                for (const auto& track : sequenceTracks[ancestor])
                    if (track.target == MaterialAnimatedValue::Visibility)
                        shape.materialAnimations.push_back(track);
            }
            if (shape.lightingMaterial.present && effectMaterial == nullptr && shape.materialAnimations.empty()) {
                for (std::size_t i = 0; i + 1u < shape.uvs.size(); i += 2u) {
                    for (std::size_t axis = 0; axis < 2; ++axis)
                        shape.uvs[i+axis] = shape.uvs[i+axis] * shape.lightingMaterial.uvScale[axis] +
                            shape.lightingMaterial.uvOffset[axis];
                }
            }
            if (effectMaterial != nullptr && shape.materialAnimations.empty()) {
                for (std::size_t i = 0; i + 1u < shape.uvs.size(); i += 2u) {
                    shape.uvs[i] = shape.uvs[i] * effectMaterial->uvScale[0] + effectMaterial->uvOffset[0];
                    shape.uvs[i + 1u] = shape.uvs[i + 1u] * effectMaterial->uvScale[1] + effectMaterial->uvOffset[1];
                }
            }
            shape.colors = src.colors;
            if (header.version == kMorrowindNifVersion) {
                if (shape.colors.empty()) shape.colors.resize(src.positions.size() / 3 * 4, 1.f);
                for (std::size_t i = 0; i < shape.colors.size(); ++i)
                    shape.colors[i] *= std::clamp(shape.classicDiffuse[i % 4], 0.f, 1.f);
                vertexAlphaEnabled = true;
            }
            // A stored RGBA stream does not enable its RGB channels. Skyrim's
            // material controls RGB and opacity independently; keep alpha for
            // the vertex-alpha/material-opacity policy below. Resolve from the
            // selected material so inherited properties cannot override it.
            if (shape.lightingMaterial.present && effectMaterial == nullptr &&
                (shape.lightingMaterial.flags2 & (1u << 5u)) == 0u) {
                for (std::size_t i = 0; i + 3u < shape.colors.size(); i += 4u) {
                    shape.colors[i] = shape.colors[i + 1u] = shape.colors[i + 2u] = 1.0f;
                }
            }
            if (shape.lightingMaterial.parametersValid && effectMaterial == nullptr &&
                shape.lightingMaterial.alpha != 1.0f && shape.materialAnimations.empty()) {
                if (shape.colors.empty()) shape.colors.resize(src.positions.size()/3u*4u,1.0f);
                for (std::size_t i = 3; i < shape.colors.size(); i += 4)
                    shape.colors[i] = (vertexAlphaEnabled ? shape.colors[i] : 1.0f) *
                        std::max(shape.lightingMaterial.alpha, 0.0f);
                vertexAlphaEnabled=true;
            }
            if (effectMaterial != nullptr && shape.materialAnimations.empty()) {
                if (shape.colors.empty()) {
                    shape.colors.resize(src.positions.size() / 3u * 4u, 1.0f);
                }
                for (std::size_t i = 3u; i < shape.colors.size(); i += 4u) {
                    shape.colors[i] = (vertexAlphaEnabled ? shape.colors[i] : 1.0f) *
                        std::clamp(effectMaterial->baseAlpha, 0.0f, 1.0f);
                }
                vertexAlphaEnabled = true; // Material opacity is independent of vertex-alpha enable.
            }
            if (!shape.materialAnimations.empty()) {
                if (effectMaterial) {
                    auto& m=shape.lightingMaterial;
                    m.present=true; m.parametersValid=true; m.shaderType=0xffffffffu;
                    m.flags1=effectMaterial->flags1; m.flags2=effectMaterial->flags2;
                    std::copy_n(effectMaterial->falloff,4,m.effectFalloff);
                    std::copy_n(effectMaterial->uvOffset,2,m.uvOffset);
                    std::copy_n(effectMaterial->uvScale,2,m.uvScale);
                    m.alpha=effectMaterial->baseAlpha;
                    std::copy_n(effectMaterial->baseColor,3,m.emissive);
                    m.emissiveMultiplier=effectMaterial->baseScale;
                }
                // Animated opacity can fade an initially opaque shape. Preserve
                // explicit cutout classification; other fades need sorted blending.
                if (!shape.alphaTest && (shape.lightingMaterial.alpha<1 ||
                    std::any_of(shape.materialAnimations.begin(),shape.materialAnimations.end(),
                        [](const auto& t){return t.target==MaterialAnimatedValue::Alpha;}))) {
                    shape.alphaBlend=true;
                    shape.alphaSemantic=NifAlphaSemantic::ExplicitBlend;
                }
            }
            if (vertexAlphaResolved && !vertexAlphaEnabled) {
                // NifSkope/Bethesda semantics: a stored colour alpha is 1.0
                // unless SLSF1_Vertex_Alpha explicitly enables it. Multiplying
                // an alpha-tested rock skirt by an inactive channel discarded
                // authored faces and looked exactly like missing triangles.
                for (std::size_t i = 3u; i < shape.colors.size(); i += 4u) {
                    shape.colors[i] = 1.0f;
                }
            } else if (vertexAlphaResolved && vertexAlphaEnabled && !shape.alphaTest) {
                // Skyrim does not need a separate NiAlphaProperty for these
                // transition skirts. If the material enables vertex alpha and
                // the channel actually varies, route it through the existing
                // sorted blended tail instead of painting an opaque sheet over
                // the rocks/terrain beneath it.
                const bool hasPartialAlpha = [&]() {
                    for (std::size_t i = 3u; i < shape.colors.size(); i += 4u) {
                        if (shape.colors[i] < (254.5f / 255.0f)) {
                            return true;
                        }
                    }
                    return false;
                }();
                if (hasPartialAlpha &&
                    shape.alphaSemantic != NifAlphaSemantic::ExplicitBlend) {
                    shape.alphaBlend = true;
                    shape.alphaSemantic = NifAlphaSemantic::VertexFade;
                }
            }
            shape.positions.resize(src.positions.size());
            for (std::size_t v = 0; v * 3u < src.positions.size(); ++v) {
                const float local[3] = {src.positions[v * 3u], src.positions[(v * 3u) + 1], src.positions[(v * 3u) + 2]};
                const auto world = transformPoint(worldTransform, local);
                shape.positions[v * 3u] = world[0];
                shape.positions[(v * 3u) + 1] = world[1];
                shape.positions[(v * 3u) + 2] = world[2];
            }
            if (!src.normals.empty()) {
                shape.normals.resize(src.normals.size());
                for (std::size_t v = 0; v * 3u < src.normals.size(); ++v) {
                    const float local[3] = {src.normals[v * 3u], src.normals[(v * 3u) + 1], src.normals[(v * 3u) + 2]};
                    const auto world = transformDirection(worldTransform, local);
                    shape.normals[v * 3u] = world[0];
                    shape.normals[(v * 3u) + 1] = world[1];
                    shape.normals[(v * 3u) + 2] = world[2];
                }
            }
            shape.triangleIndices = src.triangleIndices;
            shape.sourceTriangleCount = static_cast<std::uint32_t>(
                (src.triangleIndices.size() / 3u) + src.outOfRangeTriangles +
                src.degenerateTriangles);
            shape.rejectedTriangleCount =
                src.outOfRangeTriangles + src.degenerateTriangles;

            // Mirrored shapes: reverse the winding.
            //
            // A node transform with a NEGATIVE determinant is a reflection, and
            // Bethesda uses them freely -- a negative scale on one axis is how
            // one rock or rubble mesh becomes several distinct-looking ones.
            // Baking such a transform into world-space vertices (which this
            // parser does; there is no per-shape instance matrix downstream)
            // flips which side of every triangle faces out, while the index
            // order still says the old one does. The imported-static pipeline
            // culls back faces, so the visible result is a rock that is solid
            // from most angles and see-through from the mirrored one -- exactly
            // the "90% fine, a few transparent on one side" symptom.
            //
            // Swapping two indices per triangle restores the outward face.
            // Normals need no flip: they are transformed by the same matrix, so
            // they are already mirrored consistently with the positions.
            // Either source of inversion flips the winding, and BOTH together
            // cancel out -- so this is an XOR, not two independent reversals.
            const bool mirroredTransform = determinant3x3(worldTransform) < 0.0f;
            if (mirroredTransform) {
                ++outModel.mirroredShapeCount;
            }
            if (shapeReversedWinding) {
                ++outModel.reversedWindingShapeCount;
            }
            if (mirroredTransform != shapeReversedWinding) {
                for (std::size_t i = 0; i + 2u < shape.triangleIndices.size(); i += 3u) {
                    std::swap(shape.triangleIndices[i + 1u], shape.triangleIndices[i + 2u]);
                }
            }
            if (repairNifShapeWindingFromNormals(shape)) {
                ++outModel.normalWindingRepairShapeCount;
            }

            outModel.shapes.push_back(std::move(shape));
        }
    }

    extractStaticCollisionTriangles(
        {bytes, header, blockStart, blockEnd, nodeWorldTransforms,
         nodeWorldTransformValid}, outModel);

    return true;
}

// Parses a skeleton NIF's NiNode hierarchy into a flat, topologically ordered
// bone array.
//
// This reuses readNiNode rather than adding a second node decoder, which
// matters: readAvObjectPrefix carries the userVersion2 flags-width fix that
// cost a real bug to find (see its comment), and a parallel implementation
// would not have it.
//
// What is deliberately NOT read: a skeleton file is roughly half physics.
// meshes\characters\_male\skeleton.nif is 388 blocks, of which 65 are NiNodes
// and the rest are bhkRigidBody / bhkCapsuleShape / bhkRagdollConstraint
// (ragdoll), NiTransformController / NiTransformInterpolator (the idle the
// skeleton ships with), and one NiTriShape. Only the NiNodes are bones. The
// controllers are skipped because animation comes from .kf files against these
// bone names, not from whatever this file happens to embed.
bool parseNifSkeleton(
    const std::vector<std::uint8_t>& bytes, NifSkeleton& outSkeleton, std::string& outError) {
    outSkeleton = NifSkeleton{};
    NifHeader header;
    std::vector<std::size_t> blockStart;
    std::vector<std::size_t> blockEnd;
    if (!parseNifLayout(bytes, header, blockStart, blockEnd, outError)) return false;
    const std::size_t numBlocks = blockStart.size();

    std::vector<AvObjectFields> nodeFields(numBlocks);
    std::vector<bool> isNiNode(numBlocks, false);
    for (std::size_t i = 0; i < numBlocks; ++i) {
        const std::string& typeName = header.blockTypeNames[header.blockTypeIndex[i]];
        if (!isNodeTypeName(typeName)) {
            continue;
        }
        ByteCursor blockCursor(
            bytes.data() + blockStart[i], blockEnd[i] - blockStart[i]);
        AvObjectFields fields;
        if (readNiNode(blockCursor, header.userVersion2, header.inlineNames,
                       header.inlineBlockTypes, fields, typeName)) {
            nodeFields[i] = std::move(fields);
            isNiNode[i] = true;
        }
    }

    // Parent links, derived from the children lists. A node claimed by two
    // parents keeps the first -- the format does not permit it, and preferring
    // the first at least keeps the hierarchy a tree rather than a cycle.
    std::vector<std::int32_t> parentBlock(numBlocks, -1);
    for (std::size_t i = 0; i < numBlocks; ++i) {
        if (!isNiNode[i]) {
            continue;
        }
        for (const std::int32_t child : nodeFields[i].children) {
            if (child < 0 || static_cast<std::size_t>(child) >= numBlocks) {
                continue;
            }
            const auto childIndex = static_cast<std::size_t>(child);
            if (isNiNode[childIndex] && parentBlock[childIndex] < 0) {
                parentBlock[childIndex] = static_cast<std::int32_t>(i);
            }
        }
    }

    // Emit depth-first from every root so parents always precede children,
    // which is the ordering NifSkeleton promises and what lets a consumer
    // accumulate world transforms in one forward pass.
    std::vector<int> boneIndexByBlock(numBlocks, -1);
    std::vector<std::size_t> stack;
    for (std::size_t i = numBlocks; i-- > 0;) {
        if (isNiNode[i] && parentBlock[i] < 0) {
            stack.push_back(i);
        }
    }
    while (!stack.empty()) {
        const std::size_t blockIndex = stack.back();
        stack.pop_back();

        NifSkeletonBone bone;
        const AvObjectFields& fields = nodeFields[blockIndex];
        // NetImmerse 4.0.0.2 (Morrowind) stores NiAVObject names inline and
        // has no header string table. Losing that inline name makes every
        // BODY-part pivot resolve to the same empty-name/root bone, assembling
        // an actor's limbs at the origin even though every authored transform
        // is otherwise correct.
        bone.name = fields.name;
        const std::int32_t nameRef = fields.nameRef;
        if (bone.name.empty() && nameRef >= 0 &&
            static_cast<std::size_t>(nameRef) < header.strings.size()) {
            bone.name = header.strings[static_cast<std::size_t>(nameRef)];
        }
        std::memcpy(bone.translation, fields.translation, sizeof(bone.translation));
        std::memcpy(bone.rotation, fields.rotation, sizeof(bone.rotation));
        bone.scale = fields.scale;
        const std::int32_t parent = parentBlock[blockIndex];
        bone.parentIndex =
            (parent >= 0) ? boneIndexByBlock[static_cast<std::size_t>(parent)] : -1;
        boneIndexByBlock[blockIndex] = static_cast<int>(outSkeleton.bones.size());
        outSkeleton.bones.push_back(std::move(bone));

        // Reversed so the traversal visits children in file order, which keeps
        // the emitted bone order stable and readable against a block dump.
        const auto& children = nodeFields[blockIndex].children;
        for (std::size_t c = children.size(); c-- > 0;) {
            const std::int32_t child = children[c];
            if (child < 0 || static_cast<std::size_t>(child) >= numBlocks) {
                continue;
            }
            const auto childIndex = static_cast<std::size_t>(child);
            if (isNiNode[childIndex] && boneIndexByBlock[childIndex] < 0) {
                stack.push_back(childIndex);
            }
        }
    }

    // Anything still unemitted was a NiNode reachable from no root -- a cycle,
    // or a child of a node type this parser does not walk. Counted, not
    // dropped silently: a missing bone means every vertex weighted to it
    // collapses somewhere it should not be.
    for (std::size_t i = 0; i < numBlocks; ++i) {
        if (isNiNode[i] && boneIndexByBlock[i] < 0) {
            ++outSkeleton.orphanedBoneCount;
        }
    }

    if (outSkeleton.bones.empty()) {
        outError = "NIF contains no NiNode hierarchy to read as a skeleton";
        return false;
    }
    return true;
}

namespace {

// NiSkinInstance, and its FNV subclass BSDismemberSkinInstance.
//
// NiSkinInstance layout (10.1.0.101+):
//   data          ref  -> NiSkinData
//   skinPartition ref  -> NiSkinPartition
//   skeletonRoot  ptr  -> NiNode (a POINTER, same 4 bytes on disk as a ref)
//   numBones      u32
//   bones[]       ptr  -> NiNode, one per bone
//
// NetImmerse 4.0.0.2 predates NiSkinPartition and omits the second field. Its
// skeletonRoot immediately follows data. Reading a partition ref there shifts
// the count and the complete bone pointer array by four bytes.
//
// BSDismemberSkinInstance appends numPartitions + a partition array AFTER all
// of that. The caller additionally reads Skyrim body-part slots for headgear
// visibility; the shared prefix remains identical across games.
struct SkinInstanceBlock {
    std::uint32_t bipedSlots = 0u;
    std::int32_t dataRef = -1;
    std::int32_t partitionRef = -1;
    std::vector<std::int32_t> boneNodeRefs;
    bool valid = false;
};

bool readSkinInstance(
    ByteCursor& cursor, std::uint32_t version, SkinInstanceBlock& out) {
    std::int32_t skeletonRoot = 0;
    std::uint32_t numBones = 0;
    if (!cursor.read(out.dataRef)) {
        return false;
    }
    if (version >= kGamebryo10MinVersion && !cursor.read(out.partitionRef)) {
        return false;
    }
    if (!cursor.read(skeletonRoot) || !cursor.read(numBones)) {
        return false;
    }
    // A body mesh binds a few dozen bones. Anything past this is a misparse,
    // and rejecting it here keeps a bad offset from allocating wildly.
    if (numBones > 512u) {
        return false;
    }
    out.boneNodeRefs.resize(numBones);
    for (std::int32_t& ref : out.boneNodeRefs) {
        if (!cursor.read(ref)) {
            return false;
        }
    }
    out.valid = true;
    return true;
}

// One bone's entry inside NiSkinData.
struct SkinDataBone {
    float inverseBind[16] = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};  // row-major
    std::vector<std::pair<std::uint16_t, float>> weights;  // (vertex index, weight)
};

struct SkinDataBlock {
    // The overall geometry-space -> skeleton-root-space transform. See
    // NifSkinnedShape::skinTransform for why it cannot be skipped.
    float skinTransform[16] = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};
    std::vector<SkinDataBone> bones;
    bool valid = false;
};

// Builds a row-major 4x4 from NIF's (rotation 3x3, translation, scale) triple,
// which is how every transform in this format is stored.
void composeInverseBind(
    const float rotation[9], const float translation[3], float scale, float outMatrix[16]) {
    for (int row = 0; row < 3; ++row) {
        for (int col = 0; col < 3; ++col) {
            outMatrix[(row * 4) + col] = rotation[(row * 3) + col] * scale;
        }
        outMatrix[(row * 4) + 3] = translation[row];
    }
    outMatrix[12] = 0.0f;
    outMatrix[13] = 0.0f;
    outMatrix[14] = 0.0f;
    outMatrix[15] = 1.0f;
}

// NiSkinData layout (10.1.0.101+):
//   skinTransform      rotation 3x3, translation 3, scale 1   (36 + 12 + 4)
//   numBones           u32
//   skinPartition      ref     -- present only when version <= 10.1.0.0, so
//                                 NOT present in supported 10.x/20.x files.
//   hasVertexWeights   u8
//   boneList[numBones]:
//       skinTransform  rotation 3x3, translation 3, scale 1
//       boundingSphere centre 3, radius 1
//       numVertices    u16
//       vertexWeights[numVertices]: index u16, weight f32
//
// The per-bone skinTransform IS the inverse bind pose -- it maps a vertex from
// skin space into that bone's local space, which is exactly what a skinning
// matrix needs on its right-hand side. It is not a bind pose to be inverted.
//
// The layout is confirmed by arithmetic rather than assumed: the block closes
// exactly when the last bone's weight array ends, and readSkinData rejects the
// parse otherwise. On upperbody.nif the NiSkinData blocks are 10477 / 8517 /
// ... bytes and every one of them closes.
//
// NetImmerse 4.0.0.2 instead stores a four-byte skin-partition ref after the
// bone count and has no hasVertexWeights byte (weights are always present).
// Using the modern layout on Morrowind starts the first inverse-bind matrix
// three bytes early, corrupting both its pivot and every following weight list.
bool readSkinData(ByteCursor& cursor, std::uint32_t version, SkinDataBlock& out) {
    float rootRotation[9] = {};
    float rootTranslation[3] = {};
    float rootScale = 1.0f;
    std::uint32_t numBones = 0;
    std::uint8_t hasVertexWeights = 1;
    if (!cursor.read(rootRotation) || !cursor.read(rootTranslation) || !cursor.read(rootScale) ||
        !cursor.read(numBones)) {
        return false;
    }
    if (version == kMorrowindNifVersion) {
        std::int32_t partitionRef = -1;
        if (!cursor.read(partitionRef)) {
            return false;
        }
    } else if (!cursor.read(hasVertexWeights)) {
        return false;
    }
    composeInverseBind(rootRotation, rootTranslation, rootScale, out.skinTransform);
    if (numBones > 512u) {
        return false;
    }
    out.bones.resize(numBones);
    for (SkinDataBone& bone : out.bones) {
        float rotation[9] = {};
        float translation[3] = {};
        float scale = 1.0f;
        float boundingSphere[4] = {};
        std::uint16_t numVertices = 0;
        if (!cursor.read(rotation) || !cursor.read(translation) || !cursor.read(scale) ||
            !cursor.read(boundingSphere) || !cursor.read(numVertices)) {
            return false;
        }
        composeInverseBind(rotation, translation, scale, bone.inverseBind);
        if (hasVertexWeights == 0u) {
            // Legal per the format: the weights then live in the
            // NiSkinPartition instead. Not seen in retail FNV bodies, and the
            // caller reports a shape with no weights rather than emitting one
            // that would collapse to the origin.
            continue;
        }
        bone.weights.resize(numVertices);
        for (auto& weight : bone.weights) {
            if (!cursor.read(weight.first) || !cursor.read(weight.second)) {
                return false;
            }
        }
    }
    out.valid = true;
    return true;
}

// Reduces one vertex's influence list to kNifMaxBoneInfluences, keeping the
// largest weights, and renormalizes so they sum to 1.
//
// Renormalizing rather than just dropping is what keeps a truncated vertex on
// the model: skinning is a weighted average of bone transforms, so weights
// summing to 0.85 shrink the vertex 15% of the way toward the world origin --
// which on a character at the far end of the Mojave is a spike across the map,
// not a subtle error.
void reduceInfluences(
    std::vector<std::pair<std::uint16_t, float>>& influences, bool& outTruncated) {
    outTruncated = false;
    if (influences.size() > static_cast<std::size_t>(kNifMaxBoneInfluences)) {
        std::partial_sort(
            influences.begin(), influences.begin() + kNifMaxBoneInfluences, influences.end(),
            [](const auto& a, const auto& b) { return a.second > b.second; });
        influences.resize(static_cast<std::size_t>(kNifMaxBoneInfluences));
        outTruncated = true;
    }
    float total = 0.0f;
    for (const auto& influence : influences) {
        total += influence.second;
    }
    if (total <= 0.0f) {
        return;
    }
    for (auto& influence : influences) {
        influence.second /= total;
    }
}

}  // namespace

struct SkinnedNifBlockState {
    std::vector<AvObjectFields> nodeFields;
    std::vector<bool> isTriShape;
    std::vector<bool> isBsTriShape;
    std::vector<bool> isBsDynamicTriShape;
    std::vector<GeometryBlock> geometry;
    std::vector<TextureSetBlock> textureSets;
    std::vector<bool> noLightingProperty;
    std::vector<std::int32_t> shaderTextureSetRefs;
    std::vector<NifLightingMaterial> skinMaterials;
    std::vector<bool> lightingShaderTwoSided;
    std::vector<bool> lightingShaderTreeAnim;
    std::vector<AlphaPropertyBlock> alphaProperties;
    std::vector<StencilPropertyBlock> stencilProperties;
    std::vector<SkinInstanceBlock> skinInstances;
    std::vector<SkinDataBlock> skinData;
    std::vector<std::string> nodeNames;
    // Classic NiTexturingProperty -> NiSourceTexture chain. Morrowind actor
    // parts use this rather than a Bethesda shader texture set.
    std::vector<std::string> sourceTexturePaths;
    std::vector<std::string> texturingPropertyPaths;
    // Which skin instance each shape names. Read here rather than in
    // readNiTriBasedGeom because the static path has no use for it and the
    // field sits immediately after the data ref that path already reads.
    std::vector<std::int32_t> shapeSkinRefs;

    explicit SkinnedNifBlockState(std::size_t count)
        : nodeFields(count),
          isTriShape(count, false),
          isBsTriShape(count, false),
          isBsDynamicTriShape(count, false),
          geometry(count),
          textureSets(count),
          noLightingProperty(count, false),
          shaderTextureSetRefs(count, -1),
          skinMaterials(count),
          lightingShaderTwoSided(count, false),
          lightingShaderTreeAnim(count, false),
          alphaProperties(count),
          stencilProperties(count),
          skinInstances(count),
          skinData(count),
          nodeNames(count),
          sourceTexturePaths(count),
          texturingPropertyPaths(count),
          shapeSkinRefs(count, -1) {}
};

static void decodeSkinnedNifBlocks(
    const std::vector<std::uint8_t>& bytes, const NifHeader& header,
    const std::vector<std::size_t>& blockStart,
    const std::vector<std::size_t>& blockEnd,
    NifSkinnedModel& outModel, SkinnedNifBlockState& blocks) {
    const std::size_t numBlocks = blockStart.size();
    auto& nodeFields = blocks.nodeFields;
    auto& isTriShape = blocks.isTriShape;
    auto& isBsTriShape = blocks.isBsTriShape;
    auto& isBsDynamicTriShape = blocks.isBsDynamicTriShape;
    auto& geometry = blocks.geometry;
    auto& textureSets = blocks.textureSets;
    auto& noLightingProperty = blocks.noLightingProperty;
    auto& shaderTextureSetRefs = blocks.shaderTextureSetRefs;
    auto& skinMaterials = blocks.skinMaterials;
    auto& lightingShaderTwoSided = blocks.lightingShaderTwoSided;
    auto& lightingShaderTreeAnim = blocks.lightingShaderTreeAnim;
    auto& alphaProperties = blocks.alphaProperties;
    auto& stencilProperties = blocks.stencilProperties;
    auto& skinInstances = blocks.skinInstances;
    auto& skinData = blocks.skinData;
    auto& nodeNames = blocks.nodeNames;
    auto& sourceTexturePaths = blocks.sourceTexturePaths;
    auto& shapeSkinRefs = blocks.shapeSkinRefs;

    for (std::size_t i = 0; i < numBlocks; ++i) {
        const std::string& typeName = header.blockTypeNames[header.blockTypeIndex[i]];
        ByteCursor blockCursor(
            bytes.data() + blockStart[i], blockEnd[i] - blockStart[i]);

        if (isNodeTypeName(typeName)) {
            AvObjectFields fields;
            if (readNiNode(blockCursor, header.userVersion2, header.inlineNames,
                           header.inlineBlockTypes, fields, typeName)) {
                nodeNames[i] = fields.name;
                const std::int32_t nameRef = fields.nameRef;
                if (nodeNames[i].empty() && nameRef >= 0 &&
                    static_cast<std::size_t>(nameRef) < header.strings.size()) {
                    nodeNames[i] = header.strings[static_cast<std::size_t>(nameRef)];
                }
                nodeFields[i] = std::move(fields);
            }
        } else if (typeName == "NiTriShape" || typeName == "NiTriStrips" ||
                   typeName == "BSSegmentedTriShape") {
            AvObjectFields fields;
            if (readNiTriBasedGeom(blockCursor, header.userVersion2, header.inlineNames, header.inlineBlockTypes, fields)) {
                // The skin instance ref is the very next field after the data
                // ref readNiTriBasedGeom stops at.
                std::int32_t skinRef = -1;
                if (blockCursor.read(skinRef)) {
                    shapeSkinRefs[i] = skinRef;
                }
                nodeFields[i] = std::move(fields);
                isTriShape[i] = true;
            }
        } else if (typeName == "BSTriShape" || typeName == "BSDynamicTriShape" ||
                   typeName == "BSSubIndexTriShape" || typeName == "BSMeshLODTriShape") {
            AvObjectFields fields;
            GeometryBlock geom;
            if (readBsTriShape(blockCursor, header.userVersion2, header.inlineNames,
                               header.inlineBlockTypes, fields, geom,
                               typeName == "BSDynamicTriShape")) {
                fields.dataRef = static_cast<std::int32_t>(i);
                shapeSkinRefs[i] = fields.skinRef;
                nodeFields[i] = std::move(fields);
                geometry[i] = std::move(geom);
                isTriShape[i] = true;
                isBsTriShape[i] = true;
                isBsDynamicTriShape[i] = typeName == "BSDynamicTriShape";
            }
        } else if (typeName == "NiSkinInstance" || typeName == "BSDismemberSkinInstance") {
            SkinInstanceBlock instance;
            if (readSkinInstance(blockCursor, header.version, instance)) {
                if (typeName == "BSDismemberSkinInstance" && header.userVersion2 >= 83u) {
                    std::uint32_t count = 0;
                    if (!blockCursor.read(count) || count > 512u) instance.valid = false;
                    for (std::uint32_t partition = 0; instance.valid && partition < count; ++partition) {
                        std::uint16_t flags = 0, body = 0;
                        if (!blockCursor.read(flags) || !blockCursor.read(body)) { instance.valid = false; break; }
                        if (body >= 30 && body <= 61) instance.bipedSlots |= 1u << (body - 30);
                    }
                }
                skinInstances[i] = std::move(instance);
            }
        } else if (typeName == "NiSkinData") {
            SkinDataBlock data;
            if (readSkinData(blockCursor, header.version, data)) {
                skinData[i] = std::move(data);
            }
        } else if (typeName == "BSShaderPPLightingProperty") {
            std::int32_t textureSetRef = -1;
            if (readBsShaderTextureSetRef(blockCursor, textureSetRef)) {
                shaderTextureSetRefs[i] = textureSetRef;
            }
        } else if (typeName == "BSLightingShaderProperty") {
            std::int32_t textureSetRef = -1;
            bool twoSided = false;
            bool treeAnim = false;
            bool vertexAlpha = false;
            if (readBsLightingShaderTextureSetRef(
                    blockCursor, textureSetRef, twoSided, treeAnim, vertexAlpha, &skinMaterials[i])) {
                shaderTextureSetRefs[i] = textureSetRef;
                lightingShaderTwoSided[i] = twoSided;
                lightingShaderTreeAnim[i] = treeAnim;
            }
        } else if (typeName == "BSShaderNoLightingProperty") {
            noLightingProperty[i] = true;
        } else if (typeName == "BSShaderTextureSet") {
            TextureSetBlock set;
            if (readBsShaderTextureSet(blockCursor, set)) {
                textureSets[i] = std::move(set);
            }
        } else if (typeName == "NiSourceTexture") {
            std::string fileName;
            if (findSourceTextureFileName(blockCursor, header.strings, fileName)) {
                sourceTexturePaths[i] = std::move(fileName);
            }
        } else if (typeName == "NiAlphaProperty") {
            AlphaPropertyBlock alpha;
            if (readNiAlphaProperty(blockCursor, header.userVersion2, header.inlineNames, header.inlineBlockTypes, alpha)) {
                alphaProperties[i] = alpha;
            }
        } else if (typeName == "NiStencilProperty") {
            StencilPropertyBlock stencil;
            if (readNiStencilProperty(
                    blockCursor, header.version, header.inlineNames, stencil)) {
                stencilProperties[i] = stencil;
            }
        } else if (typeName == "NiTriShapeData" || typeName == "NiTriStripsData") {
            GeometryBlock block;
            const bool isStrips = (typeName == "NiTriStripsData");
            // Sequential Oblivion files have no block-size table. Their exact
            // bounds were reconstructed above, so using header.blockSize[i]
            // here passed zero to the geometry reader and made its otherwise
            // valid size check reject every skinned shape as unskinned.
            const std::size_t measuredBlockSize = blockEnd[i] - blockStart[i];
            if (readGeometryData(blockCursor, measuredBlockSize, isStrips,
                             header.inlineBlockTypes, header.version, block) &&
                block.valid) {
                outModel.outOfRangeTriangleCount += block.outOfRangeTriangles;
                outModel.degenerateTriangleCount += block.degenerateTriangles;
                geometry[i] = std::move(block);
            }
        } else if (typeName == "NiSkinPartition") {
            GeometryBlock block;
            if (readNiSkinPartitionGeometry(blockCursor, block)) {
                geometry[i] = std::move(block);
            }
        }
    }

}

bool parseNifSkinnedMesh(
    const std::vector<std::uint8_t>& bytes, NifSkinnedModel& outModel, std::string& outError) {
    outModel = NifSkinnedModel{};
    NifHeader header;
    std::vector<std::size_t> blockStart;
    std::vector<std::size_t> blockEnd;
    if (!parseNifLayout(bytes, header, blockStart, blockEnd, outError)) return false;
    const std::size_t numBlocks = blockStart.size();

    // A skinned shape's vertices are in SKIN space already -- the whole point
    // of the inverse-bind transform is that they are not in any node's local
    // space. So unlike parseNifStaticMesh, no node world transform is
    // accumulated or applied here. Baking the NiTriShape's own transform in
    // would double-apply it, since NiSkinData's per-bone transform is relative
    // to the same skin space.
    SkinnedNifBlockState blocks(numBlocks);
    decodeSkinnedNifBlocks(bytes, header, blockStart, blockEnd, outModel, blocks);
    auto& nodeFields = blocks.nodeFields;
    auto& isTriShape = blocks.isTriShape;
    auto& isBsTriShape = blocks.isBsTriShape;
    auto& isBsDynamicTriShape = blocks.isBsDynamicTriShape;
    auto& geometry = blocks.geometry;
    auto& textureSets = blocks.textureSets;
    auto& noLightingProperty = blocks.noLightingProperty;
    auto& shaderTextureSetRefs = blocks.shaderTextureSetRefs;
    auto& skinMaterials = blocks.skinMaterials;
    auto& lightingShaderTwoSided = blocks.lightingShaderTwoSided;
    auto& lightingShaderTreeAnim = blocks.lightingShaderTreeAnim;
    auto& alphaProperties = blocks.alphaProperties;
    auto& stencilProperties = blocks.stencilProperties;
    auto& skinInstances = blocks.skinInstances;
    auto& skinData = blocks.skinData;
    auto& nodeNames = blocks.nodeNames;
    auto& sourceTexturePaths = blocks.sourceTexturePaths;
    auto& texturingPropertyPaths = blocks.texturingPropertyPaths;
    auto& shapeSkinRefs = blocks.shapeSkinRefs;

    resolveTexturingPropertyPaths(bytes, header, blockStart, blockEnd,
        sourceTexturePaths, texturingPropertyPaths);

    // Child -> parent, so a shape can collect the properties its ancestors
    // declare. Unlike the static path this walk is a flat scan over every block
    // rather than a DFS, so there is no parent on hand to inherit from and one
    // has to be reconstructed. Same reason as the static path: Gamebryo
    // properties inherit down the graph, and an alpha property a shape does not
    // itself carry still applies to it.
    std::vector<std::int32_t> parentOf(numBlocks, -1);
    for (std::size_t i = 0; i < numBlocks; ++i) {
        for (const std::int32_t child : nodeFields[i].children) {
            if (child >= 0 && static_cast<std::size_t>(child) < numBlocks &&
                parentOf[static_cast<std::size_t>(child)] < 0) {
                parentOf[static_cast<std::size_t>(child)] = static_cast<std::int32_t>(i);
            }
        }
    }

    for (std::size_t blockIndex = 0; blockIndex < numBlocks; ++blockIndex) {
        if (!isTriShape[blockIndex]) {
            continue;
        }
        // The skin instance, and through it the skin data. A shape missing
        // either is real geometry that simply is not skinned.
        const std::int32_t skinRef = shapeSkinRefs[blockIndex];
        if (skinRef < 0 || static_cast<std::size_t>(skinRef) >= numBlocks ||
            !skinInstances[static_cast<std::size_t>(skinRef)].valid) {
            ++outModel.unskinnedShapeCount;
            continue;
        }
        const SkinInstanceBlock& instance = skinInstances[static_cast<std::size_t>(skinRef)];

        // Older shapes keep geometry in their NiTriShapeData. A Skyrim
        // BSTriShape with a skin stores none of its own; the NiSkinInstance's
        // partition is the geometry and influence source.
        std::int32_t geometryRef = nodeFields[blockIndex].dataRef;
        if (isBsTriShape[blockIndex]) {
            geometryRef = instance.partitionRef;
        }
        if (geometryRef < 0 || static_cast<std::size_t>(geometryRef) >= numBlocks ||
            !geometry[static_cast<std::size_t>(geometryRef)].valid) {
            ++outModel.unskinnedShapeCount;
            continue;
        }
        const GeometryBlock& src = geometry[static_cast<std::size_t>(geometryRef)];
        const std::size_t vertexCount = src.vertexCount != 0u
            ? src.vertexCount
            : src.positions.size() / 3u;

        // FaceGen splits a shape across two blocks: topology, normals, UVs and
        // weights are in NiSkinPartition, while positions are the morphable
        // float4 array on BSDynamicTriShape itself. Ordinary skinned geometry
        // continues to take positions straight from its partition.
        const GeometryBlock& shapeGeometry = geometry[blockIndex];
        const std::vector<float>* positions = &src.positions;
        if (isBsTriShape[blockIndex] &&
            shapeGeometry.positions.size() == vertexCount * 3u) {
            positions = &shapeGeometry.positions;
        }
        if (positions->size() != vertexCount * 3u) {
            ++outModel.unskinnedShapeCount;
            continue;
        }

        const std::int32_t dataBlockRef = instance.dataRef;
        if (dataBlockRef < 0 || static_cast<std::size_t>(dataBlockRef) >= numBlocks ||
            !skinData[static_cast<std::size_t>(dataBlockRef)].valid) {
            ++outModel.unskinnedShapeCount;
            continue;
        }
        const SkinDataBlock& data = skinData[static_cast<std::size_t>(dataBlockRef)];
        // The two bone lists must agree: NiSkinInstance names the nodes,
        // NiSkinData holds their transforms and weights, and they are parallel
        // arrays with no cross-reference. A mismatch means one of the two
        // parsed wrong, and pairing them anyway would bind every vertex to the
        // wrong bone -- a failure that looks like a mangled character rather
        // than like a parse error.
        if (data.bones.size() != instance.boneNodeRefs.size()) {
            ++outModel.unskinnedShapeCount;
            continue;
        }

        NifSkinnedShape shape;
        shape.bipedSlots = instance.bipedSlots;
        const std::int32_t nameRef = nodeFields[blockIndex].nameRef;
        shape.name = nodeFields[blockIndex].name;
        if (shape.name.empty() && nameRef >= 0 &&
            static_cast<std::size_t>(nameRef) < header.strings.size()) {
            shape.name = header.strings[static_cast<std::size_t>(nameRef)];
        }
        shape.positions = *positions;
        shape.normals = src.normals;
        // OpenMW cancels the retained NiNode/NiTriShape path from the skin
        // root to this drawable and then evaluates per-bone inverse bind plus
        // NiSkinData's overall transform. Baking the scene path here did the
        // opposite: it applied a transform the reference evaluator cancels,
        // rotating heads and sleeves away from their pivots. The character
        // builder evaluates the actual authored skin product into one shared
        // bind pose instead.
        // NetImmerse/Morrowind and sequential Oblivion body parts do not
        // sharing a named bone carry byte-equivalent inverse binds. A character
        // has one GPU palette, so bake each part's authored bind product into
        // canonical skeleton space before merging it. TES4's overall skin
        // transform must first be canceled from its geometry; otherwise the
        // bake applies it twice and collapses FaceGen pieces to the origin.
        shape.requiresCanonicalBindBake =
            header.version == kMorrowindNifVersion ||
            header.version == kOblivionNifVersion ||
            header.version == kOblivionNifVersion5;
        shape.canonicalBindCancelsSkinTransform =
            header.version == kOblivionNifVersion ||
            header.version == kOblivionNifVersion5;
        shape.uvs = src.uvs;
        shape.triangleIndices = src.triangleIndices;
        shape.usesDynamicPositions = isBsDynamicTriShape[blockIndex];

        const auto applySkinnedProperty = [&](std::int32_t propertyRef) {
            if (propertyRef < 0 || static_cast<std::size_t>(propertyRef) >= numBlocks) {
                return;
            }
            const auto propertyIndex = static_cast<std::size_t>(propertyRef);
            shape.unlit = shape.unlit || noLightingProperty[propertyIndex];
            shape.twoSided = shape.twoSided || lightingShaderTwoSided[propertyIndex];
            shape.unlit = shape.unlit || lightingShaderTreeAnim[propertyIndex];
            if (alphaProperties[propertyIndex].valid) {
                // Accumulate with ||, matching the static path. This used to
                // assign, which made it last-property-wins: a second alpha
                // property on the same shape silently erased the first one's
                // answer, and the threshold went with it.
                if (alphaProperties[propertyIndex].alphaTest && !shape.alphaTest) {
                    shape.alphaThreshold = alphaProperties[propertyIndex].alphaThreshold;
                }
                shape.alphaTest = shape.alphaTest || alphaProperties[propertyIndex].alphaTest;
                shape.alphaBlend = shape.alphaBlend || alphaProperties[propertyIndex].alphaBlend;
                shape.blendMode = alphaProperties[propertyIndex].blendMode;
                return;
            }
            if (stencilProperties[propertyIndex].valid) {
                shape.twoSided = shape.twoSided || stencilProperties[propertyIndex].twoSided;
                return;
            }
            if (!shape.diffuseTexturePath.empty()) {
                return;
            }
            if (!texturingPropertyPaths[propertyIndex].empty()) {
                shape.diffuseTexturePath = texturingPropertyPaths[propertyIndex];
                    if (header.version == kMorrowindNifVersion) {
                        ByteCursor propertyCursor(bytes.data() + blockStart[propertyIndex],
                            blockEnd[propertyIndex] - blockStart[propertyIndex]);
                        const auto base = readMorrowindBaseTexture(propertyCursor);
                        shape.baseTextureClampMode = base.clamp;
                        shape.baseTextureUvSet = base.uvSet;
                        shape.uvs = base.uvSet < src.uvSets.size() ? src.uvSets[base.uvSet] : std::vector<float>{};
                    }
                return;
            }
            const std::int32_t textureSetRef = shaderTextureSetRefs[propertyIndex];
            if (textureSetRef >= 0 && static_cast<std::size_t>(textureSetRef) < numBlocks) {
                const TextureSetBlock& set = textureSets[static_cast<std::size_t>(textureSetRef)];
                if (set.valid && !set.textures.empty() && !set.textures.front().empty()) {
                    shape.diffuseTexturePath = set.textures.front();
                    if (set.textures.size() > 1) shape.normalTexturePath = set.textures[1];
                    shape.lightingMaterial = skinMaterials[propertyIndex];
                    shape.lightingMaterial.textures = set.textures;
                    shape.modelSpaceNormals = (shape.lightingMaterial.flags1 & (1u << 12)) != 0;
                }
            }
        };
        // Own properties first, then each ancestor's in turn walking up to the
        // root -- same own-before-inherited ordering as the static path, for
        // the same reason: it cannot change any texture that already resolves.
        // Bounded by numBlocks rather than by reaching a null parent, so a
        // malformed file with a cyclic child list terminates instead of hanging.
        for (const std::int32_t propertyRef : nodeFields[blockIndex].properties) {
            applySkinnedProperty(propertyRef);
        }
        std::int32_t ancestor = parentOf[blockIndex];
        for (std::size_t step = 0; ancestor >= 0 && step < numBlocks; ++step) {
            const auto ancestorIndex = static_cast<std::size_t>(ancestor);
            for (const std::int32_t propertyRef : nodeFields[ancestorIndex].properties) {
                applySkinnedProperty(propertyRef);
            }
            ancestor = parentOf[ancestorIndex];
        }

        // Bone names, resolved through the instance's node pointers. A name
        // that does not resolve stays empty rather than shifting every later
        // bone down by one -- the arrays are positional, so dropping an entry
        // would silently rebind the whole shape.
        std::memcpy(shape.skinTransform, data.skinTransform, sizeof(shape.skinTransform));
        shape.boneNames.resize(instance.boneNodeRefs.size());
        shape.inverseBindMatrices.resize(instance.boneNodeRefs.size() * 16u);
        for (std::size_t b = 0; b < instance.boneNodeRefs.size(); ++b) {
            const std::int32_t nodeRef = instance.boneNodeRefs[b];
            if (nodeRef >= 0 && static_cast<std::size_t>(nodeRef) < numBlocks) {
                shape.boneNames[b] = nodeNames[static_cast<std::size_t>(nodeRef)];
            }
            std::memcpy(
                shape.inverseBindMatrices.data() + (b * 16u), data.bones[b].inverseBind,
                sizeof(float) * 16u);
        }

        // Skyrim stores weights in NiSkinPartition; older games store them in
        // NiSkinData per bone. Both normalize to the same four-wide arrays.
        if (src.boneIndices.size() == vertexCount * kNifMaxBoneInfluences &&
            src.boneWeights.size() == vertexCount * kNifMaxBoneInfluences) {
            shape.boneIndices = src.boneIndices;
            shape.boneWeights = src.boneWeights;
            outModel.shapes.push_back(std::move(shape));
            continue;
        }

        // Transpose the older weight lists: NiSkinData stores them per bone,
        // the GPU wants them per vertex.
        std::vector<std::vector<std::pair<std::uint16_t, float>>> perVertex(vertexCount);
        for (std::size_t b = 0; b < data.bones.size(); ++b) {
            for (const auto& [vertexIndex, weight] : data.bones[b].weights) {
                if (vertexIndex >= vertexCount || weight <= 0.0f) {
                    continue;
                }
                perVertex[vertexIndex].emplace_back(static_cast<std::uint16_t>(b), weight);
            }
        }

        shape.boneIndices.assign(vertexCount * kNifMaxBoneInfluences, 0u);
        shape.boneWeights.assign(vertexCount * kNifMaxBoneInfluences, 0.0f);
        for (std::size_t v = 0; v < vertexCount; ++v) {
            bool truncated = false;
            reduceInfluences(perVertex[v], truncated);
            if (truncated) {
                ++outModel.truncatedInfluenceVertexCount;
            }
            for (std::size_t k = 0; k < perVertex[v].size(); ++k) {
                shape.boneIndices[(v * kNifMaxBoneInfluences) + k] = perVertex[v][k].first;
                shape.boneWeights[(v * kNifMaxBoneInfluences) + k] = perVertex[v][k].second;
            }
        }

        outModel.shapes.push_back(std::move(shape));
    }

    if (outModel.shapes.empty() && outModel.unskinnedShapeCount == 0u) {
        outError = "NIF contains no geometry";
        return false;
    }
    return true;
}

bool repairNifShapeWindingFromNormals(NifShape& shape) {
    return repairWindingFromNormalsImpl(shape);
}

bool loadNifStaticMesh(const std::filesystem::path& path, NifModel& outModel, std::string& outError) {
    std::ifstream input(path, std::ios::binary | std::ios::ate);
    if (!input) {
        outError = "Failed to open NIF file: " + path.string();
        return false;
    }
    const auto fileSize = static_cast<std::size_t>(input.tellg());
    input.seekg(0);
    std::vector<std::uint8_t> bytes(fileSize);
    if (fileSize != 0 && !input.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(fileSize))) {
        outError = "Failed to read NIF file: " + path.string();
        return false;
    }
    return parseNifStaticMesh(bytes, outModel, outError);
}

}  // namespace odai::importer::bethesda
