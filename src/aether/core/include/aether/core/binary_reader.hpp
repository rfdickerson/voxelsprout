#pragma once

#include <bit>
#include <climits>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <span>
#include <type_traits>

namespace aether::core {

static_assert(CHAR_BIT == 8, "Aether binary formats require eight-bit bytes.");

enum class ParseErrorCode { out_of_bounds, size_overflow };

// All offsets are relative to this reader's span. count * element_size is
// deliberately not evaluated when reporting overflow. No allocation is needed.
struct ParseError {
    ParseErrorCode code;
    std::size_t offset;
    std::size_t count;
    std::size_t element_size;
    std::size_t available;
    bool operator==(const ParseError&) const = default;
};

template <typename T>
using ParseResult = std::expected<T, ParseError>;

template <typename T>
concept BinaryInteger = std::integral<T> && !std::same_as<T, bool> &&
    (sizeof(T) == 1 || sizeof(T) == 2 || sizeof(T) == 4 || sizeof(T) == 8);

// Non-owning: backing storage must outlive the reader and every returned span.
// The caller must prevent concurrent mutation of the storage. Independent reader
// copies can read immutable storage concurrently; a shared cursor needs a lock.
class BinaryReader {
public:
    explicit BinaryReader(std::span<const std::byte> bytes) noexcept : bytes_(bytes) {}

    [[nodiscard]] std::size_t position() const noexcept { return position_; }
    [[nodiscard]] std::size_t remaining() const noexcept { return bytes_.size() - position_; }
    [[nodiscard]] ParseResult<void> seek(std::size_t offset) noexcept;
    [[nodiscard]] ParseResult<std::span<const std::byte>> region(
        std::size_t offset, std::size_t count, std::size_t element_size = 1) const noexcept;
    [[nodiscard]] ParseResult<std::span<const std::byte>> read_bytes(std::size_t length) noexcept;

    // Decode explicitly, independent of host byte order and input alignment.
    // All failed reads leave the cursor unchanged.
    template <BinaryInteger T>
    [[nodiscard]] ParseResult<T> read_le() noexcept {
        const auto bytes = read_bytes(sizeof(T));
        if (!bytes) {
            return std::unexpected(bytes.error());
        }
        std::uint64_t value = 0;
        for (std::size_t i = 0; i < sizeof(T); ++i) {
            value |= std::uint64_t{std::to_integer<unsigned char>((*bytes)[i])} << (i * 8);
        }
        using Unsigned = std::make_unsigned_t<T>;
        return std::bit_cast<T>(static_cast<Unsigned>(value));
    }

    [[nodiscard]] ParseResult<float> read_f32_le() noexcept;
    [[nodiscard]] ParseResult<double> read_f64_le() noexcept;

private:
    std::span<const std::byte> bytes_;
    std::size_t position_ = 0;
};

} // namespace aether::core
