#include <aether/core/binary_reader.hpp>

#include <limits>

namespace aether::core {

ParseResult<std::span<const std::byte>> BinaryReader::region(
    std::size_t offset, std::size_t count, std::size_t element_size) const noexcept {
    if (offset > bytes_.size()) {
        return std::unexpected(ParseError{ParseErrorCode::out_of_bounds, offset, count, element_size, 0});
    }
    const auto available = bytes_.size() - offset;
    if (element_size != 0 && count > std::numeric_limits<std::size_t>::max() / element_size) {
        return std::unexpected(ParseError{ParseErrorCode::size_overflow, offset, count, element_size, available});
    }
    const auto length = count * element_size;
    if (length > available) {
        return std::unexpected(ParseError{ParseErrorCode::out_of_bounds, offset, count, element_size, available});
    }
    return bytes_.subspan(offset, length);
}

ParseResult<void> BinaryReader::seek(std::size_t offset) noexcept {
    const auto result = region(offset, 0);
    if (!result) {
        return std::unexpected(result.error());
    }
    position_ = offset;
    return {};
}

ParseResult<std::span<const std::byte>> BinaryReader::read_bytes(std::size_t length) noexcept {
    const auto result = region(position_, length);
    if (!result) {
        return std::unexpected(result.error());
    }
    position_ += length; // region proved this sum is at most bytes_.size().
    return *result;
}

ParseResult<float> BinaryReader::read_f32_le() noexcept {
    static_assert(sizeof(float) == sizeof(std::uint32_t) && std::numeric_limits<float>::is_iec559);
    const auto bits = read_le<std::uint32_t>();
    if (!bits) {
        return std::unexpected(bits.error());
    }
    return std::bit_cast<float>(*bits);
}

ParseResult<double> BinaryReader::read_f64_le() noexcept {
    static_assert(sizeof(double) == sizeof(std::uint64_t) && std::numeric_limits<double>::is_iec559);
    const auto bits = read_le<std::uint64_t>();
    if (!bits) {
        return std::unexpected(bits.error());
    }
    return std::bit_cast<double>(*bits);
}

} // namespace aether::core
