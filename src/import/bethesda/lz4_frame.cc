#include "import/bethesda/lz4_frame.h"

#include <cstring>
#include <algorithm>

namespace odai::importer::bethesda {

namespace {

constexpr std::uint32_t kLz4FrameMagic = 0x184D2204u;

// FLG byte, LZ4 frame spec section "Frame Descriptor".
constexpr std::uint8_t kFlgVersionMask = 0xC0u;
constexpr std::uint8_t kFlgVersion1 = 0x40u;
constexpr std::uint8_t kFlgBlockChecksum = 0x10u;
constexpr std::uint8_t kFlgContentSize = 0x08u;
constexpr std::uint8_t kFlgContentChecksum = 0x04u;
constexpr std::uint8_t kFlgDictId = 0x01u;

constexpr std::uint32_t kBlockUncompressedFlag = 0x80000000u;

bool readU32Le(const std::uint8_t* bytes, std::size_t size, std::size_t& cursor, std::uint32_t& out) {
    if (cursor + 4u > size) {
        return false;
    }
    out = static_cast<std::uint32_t>(bytes[cursor]) |
          (static_cast<std::uint32_t>(bytes[cursor + 1u]) << 8) |
          (static_cast<std::uint32_t>(bytes[cursor + 2u]) << 16) |
          (static_cast<std::uint32_t>(bytes[cursor + 3u]) << 24);
    cursor += 4u;
    return true;
}

// A length encoded as "15 means keep adding 255-terminated bytes". Used for both
// the literal run and the match length, which is why it is factored out: the two
// call sites are identical and getting one of them subtly different is the
// classic way to write a decoder that works until it does not.
bool readVarLength(
    const std::uint8_t* bytes, std::size_t size, std::size_t& cursor, std::size_t& length) {
    while (true) {
        if (cursor >= size) {
            return false;
        }
        const std::uint8_t part = bytes[cursor++];
        length += part;
        if (part != 0xFFu) {
            return true;
        }
    }
}

// One LZ4 block, appended to `out`.
//
// Overlapping matches repeat the already-decoded pattern. Seed one period,
// then double the produced region using non-overlapping copies.
bool decodeBlock(
    const std::uint8_t* bytes,
    std::size_t size,
    std::vector<std::uint8_t>& out,
    std::size_t outputLimit,
    std::string& outError) {
    std::size_t cursor = 0;
    while (cursor < size) {
        const std::uint8_t token = bytes[cursor++];

        std::size_t literalLength = static_cast<std::size_t>(token >> 4);
        if (literalLength == 15u && !readVarLength(bytes, size, cursor, literalLength)) {
            outError = "LZ4: truncated literal length";
            return false;
        }
        if (cursor + literalLength > size) {
            outError = "LZ4: literal run runs past the end of the block";
            return false;
        }
        if (literalLength > outputLimit - out.size()) {
            outError = "LZ4: literals exceed declared output size";
            return false;
        }
        out.insert(out.end(), bytes + cursor, bytes + cursor + literalLength);
        cursor += literalLength;

        // The last sequence in a block is literals only and stops here. The spec
        // guarantees it carries no match, so running out of input now is the
        // normal end, not a truncation.
        if (cursor == size) {
            return true;
        }
        if (cursor + 2u > size) {
            outError = "LZ4: truncated match offset";
            return false;
        }
        const std::size_t offset =
            static_cast<std::size_t>(bytes[cursor]) |
            (static_cast<std::size_t>(bytes[cursor + 1u]) << 8);
        cursor += 2u;
        if (offset == 0u || offset > out.size()) {
            outError = "LZ4: match offset points outside the output produced so far";
            return false;
        }

        std::size_t matchLength = static_cast<std::size_t>(token & 0x0Fu);
        if (matchLength == 15u && !readVarLength(bytes, size, cursor, matchLength)) {
            outError = "LZ4: truncated match length";
            return false;
        }
        matchLength += 4u;  // the minimum match, never encoded
        if (matchLength > outputLimit - out.size()) {
            outError = "LZ4: match exceeds declared output size";
            return false;
        }
        const std::size_t destination = out.size();
        out.resize(destination + matchLength);
        std::size_t copied = std::min(offset, matchLength);
        std::memcpy(out.data() + destination, out.data() + destination - offset, copied);
        while (copied < matchLength) {
            const auto count = std::min(copied, matchLength - copied);
            std::memcpy(out.data() + destination + copied, out.data() + destination, count);
            copied += count;
        }
    }
    return true;
}

}  // namespace

bool isLz4Frame(const std::uint8_t* bytes, std::size_t size) {
    if (bytes == nullptr || size < 4u) {
        return false;
    }
    std::size_t cursor = 0;
    std::uint32_t magic = 0;
    return readU32Le(bytes, size, cursor, magic) && magic == kLz4FrameMagic;
}

bool lz4FrameDecompress(
    const std::uint8_t* bytes,
    std::size_t size,
    std::size_t expectedSize,
    std::vector<std::uint8_t>& outBytes,
    std::string& outError,
    std::size_t maxOutputBytes) {
    outBytes.clear();
    outError.clear();
    bool succeeded = false;
    struct ClearFailedOutput {
        std::vector<std::uint8_t>& bytes;
        bool& succeeded;
        ~ClearFailedOutput() { if (!succeeded) bytes.clear(); }
    } clearFailedOutput{outBytes, succeeded};
    if (expectedSize > maxOutputBytes) {
        outError = "LZ4: declared output exceeds decode memory limit";
        return false;
    }
    if (bytes == nullptr) {
        outError = "LZ4: null input";
        return false;
    }
    std::size_t cursor = 0;
    std::uint32_t magic = 0;
    if (!readU32Le(bytes, size, cursor, magic) || magic != kLz4FrameMagic) {
        outError = "LZ4: not a frame (bad magic)";
        return false;
    }
    if (cursor + 3u > size) {  // FLG, BD, header checksum
        outError = "LZ4: truncated frame descriptor";
        return false;
    }
    const std::uint8_t flg = bytes[cursor++];
    ++cursor;  // BD: block maximum size, which a decoder that grows its output does not need
    if ((flg & kFlgVersionMask) != kFlgVersion1) {
        outError = "LZ4: unsupported frame version";
        return false;
    }
    if ((flg & kFlgContentSize) != 0u) {
        if (size - cursor < 8u) {
            outError = "LZ4: truncated content size";
            return false;
        }
        std::uint64_t contentSize = 0;
        for (unsigned i = 0; i < 8; ++i) contentSize |= std::uint64_t(bytes[cursor++]) << (8u * i);
        if (contentSize > maxOutputBytes || (expectedSize != 0 && contentSize != expectedSize)) {
            outError = "LZ4: content size exceeds limit or disagrees with container";
            return false;
        }
        expectedSize = static_cast<std::size_t>(contentSize);
    }
    if ((flg & kFlgDictId) != 0u) {
        // A dictionary the caller would have to supply, and nothing here can.
        // Rejected rather than skipped: decoding without it silently produces
        // wrong bytes instead of failing.
        outError = "LZ4: dictionary frames are not supported";
        return false;
    }
    ++cursor;  // header checksum, not verified
    if (cursor > size) {
        outError = "LZ4: truncated frame descriptor";
        return false;
    }

    if (expectedSize != 0u) {
        outBytes.reserve(expectedSize);
    }
    const auto outputLimit = (expectedSize != 0u || (flg & kFlgContentSize) != 0u)
        ? expectedSize : maxOutputBytes;
    while (true) {
        std::uint32_t blockSize = 0;
        if (!readU32Le(bytes, size, cursor, blockSize)) {
            outError = "LZ4: truncated block size";
            return false;
        }
        if (blockSize == 0u) {
            break;  // end mark
        }
        const bool uncompressed = (blockSize & kBlockUncompressedFlag) != 0u;
        const std::size_t payloadSize = static_cast<std::size_t>(blockSize & ~kBlockUncompressedFlag);
        if (cursor + payloadSize > size) {
            outError = "LZ4: block runs past the end of the frame";
            return false;
        }
        if (uncompressed) {
            if (payloadSize > outputLimit - outBytes.size()) {
                outError = "LZ4: stored block exceeds declared output size";
                return false;
            }
            outBytes.insert(outBytes.end(), bytes + cursor, bytes + cursor + payloadSize);
        } else if (!decodeBlock(bytes + cursor, payloadSize, outBytes, outputLimit, outError)) {
            return false;
        }
        cursor += payloadSize;
        if ((flg & kFlgBlockChecksum) != 0u) {
            cursor += 4u;  // xxHash32 of the block, not verified
        }
    }
    if ((flg & kFlgContentChecksum) != 0u) {
        cursor += 4u;
    }

    if (cursor > size) {
        outError = "LZ4: truncated checksum";
        return false;
    }

    // Oversized output is rejected before allocation; shorter output still
    // requires this final equality check.
    if ((expectedSize != 0u || (flg & kFlgContentSize) != 0u) && outBytes.size() != expectedSize) {
        outError = "LZ4: decoded " + std::to_string(outBytes.size()) + " bytes, expected " +
                   std::to_string(expectedSize);
        return false;
    }
    succeeded = true;
    return true;
}

}  // namespace odai::importer::bethesda
