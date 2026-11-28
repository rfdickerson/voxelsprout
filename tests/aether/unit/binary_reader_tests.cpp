#include <aether/core/binary_reader.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/catch_template_test_macros.hpp>

#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>

using aether::core::BinaryReader;
using aether::core::ParseError;
using aether::core::ParseErrorCode;

namespace {
// Hand-authored synthetic bytes; no game files or external fixtures.
constexpr std::array pattern{
    std::byte{0xef}, std::byte{0xcd}, std::byte{0xab}, std::byte{0x89},
    std::byte{0x67}, std::byte{0x45}, std::byte{0x23}, std::byte{0x01}};
}

TEMPLATE_TEST_CASE("Little-endian unsigned widths", "[binary]",
    std::uint8_t, std::uint16_t, std::uint32_t, std::uint64_t) {
    BinaryReader reader{pattern};
    const auto result = reader.read_le<TestType>();
    REQUIRE(result);
    CHECK(*result == static_cast<TestType>(0x0123456789abcdefULL));
    CHECK(reader.position() == sizeof(TestType));
    CHECK(reader.remaining() == pattern.size() - sizeof(TestType));
}

TEMPLATE_TEST_CASE("Signed integer boundaries preserve bit patterns", "[binary]",
    std::int8_t, std::int16_t, std::int32_t, std::int64_t) {
    std::array<std::byte, sizeof(TestType)> bytes{};
    BinaryReader reader{bytes};
    CHECK(reader.read_le<TestType>() == 0);
    bytes.fill(std::byte{0xff});
    REQUIRE(reader.seek(0));
    CHECK(reader.read_le<TestType>() == -1);
    bytes.fill(std::byte{0});
    bytes.back() = std::byte{0x80};
    REQUIRE(reader.seek(0));
    CHECK(reader.read_le<TestType>() == std::numeric_limits<TestType>::min());
    bytes.fill(std::byte{0xff});
    bytes.back() = std::byte{0x7f};
    REQUIRE(reader.seek(0));
    CHECK(reader.read_le<TestType>() == std::numeric_limits<TestType>::max());
}

TEMPLATE_TEST_CASE("Every truncated integer width fails without advancing", "[binary]",
    std::uint8_t, std::uint16_t, std::uint32_t, std::uint64_t,
    std::int8_t, std::int16_t, std::int32_t, std::int64_t) {
    for (std::size_t length = 0; length < sizeof(TestType); ++length) {
        BinaryReader reader{std::span{pattern}.first(length)};
        const auto result = reader.read_le<TestType>();
        REQUIRE_FALSE(result);
        CHECK(result.error() == ParseError{ParseErrorCode::out_of_bounds, 0, sizeof(TestType), 1, length});
        CHECK(reader.position() == 0);
        CHECK(reader.remaining() == length);
    }
}

TEST_CASE("Unaligned integer input and sequential reads", "[binary]") {
    constexpr std::array bytes{std::byte{0x00}, std::byte{0x78}, std::byte{0x56},
        std::byte{0x34}, std::byte{0x12}, std::byte{0xff}};
    BinaryReader reader{bytes};
    REQUIRE(reader.seek(1));
    CHECK(reader.read_le<std::uint32_t>() == 0x12345678U);
    CHECK(reader.read_le<std::int8_t>() == -1);
    CHECK(reader.remaining() == 0);
    const auto failure = reader.read_le<std::uint16_t>();
    REQUIRE_FALSE(failure);
    CHECK(failure.error() == ParseError{ParseErrorCode::out_of_bounds, 6, 2, 1, 0});
    CHECK(reader.position() == bytes.size());
}

TEST_CASE("Explicit IEEE-754 little-endian floating-point reads", "[binary]") {
    constexpr std::array bytes{
        std::byte{0x00}, std::byte{0x00}, std::byte{0xc0}, std::byte{0x3f}, // 1.5f
        std::byte{0x00}, std::byte{0x00}, std::byte{0x00}, std::byte{0x00},
        std::byte{0x00}, std::byte{0x00}, std::byte{0x02}, std::byte{0xc0}}; // -2.25
    BinaryReader reader{bytes};
    CHECK(reader.read_f32_le() == 1.5f);
    CHECK(reader.read_f64_le() == -2.25);
    CHECK(reader.remaining() == 0);
}

TEST_CASE("Float encodings preserve negative zero infinity and NaN", "[binary]") {
    constexpr std::array bytes{
        std::byte{0}, std::byte{0}, std::byte{0}, std::byte{0x80},
        std::byte{0}, std::byte{0}, std::byte{0x80}, std::byte{0x7f},
        std::byte{0x01}, std::byte{0}, std::byte{0xc0}, std::byte{0x7f}};
    BinaryReader reader{bytes};
    const auto zero = reader.read_f32_le();
    REQUIRE(zero);
    CHECK(*zero == 0.0f);
    CHECK(std::signbit(*zero));
    const auto infinity = reader.read_f32_le();
    REQUIRE(infinity);
    CHECK(std::isinf(*infinity));
    const auto nan = reader.read_f32_le();
    REQUIRE(nan);
    CHECK(std::isnan(*nan));
    CHECK(std::bit_cast<std::uint32_t>(*nan) == 0x7fc00001U);
}

TEST_CASE("Double encodings preserve negative zero infinity and NaN", "[binary]") {
    constexpr std::array<std::array<std::byte, 8>, 3> bytes{{
        {std::byte{0}, std::byte{0}, std::byte{0}, std::byte{0}, std::byte{0}, std::byte{0}, std::byte{0}, std::byte{0x80}},
        {std::byte{0}, std::byte{0}, std::byte{0}, std::byte{0}, std::byte{0}, std::byte{0}, std::byte{0xf0}, std::byte{0x7f}},
        {std::byte{1}, std::byte{0}, std::byte{0}, std::byte{0}, std::byte{0}, std::byte{0}, std::byte{0xf8}, std::byte{0x7f}}}};
    BinaryReader first{bytes[0]}, second{bytes[1]}, third{bytes[2]};
    const auto zero = first.read_f64_le();
    REQUIRE(zero);
    CHECK(*zero == 0.0);
    CHECK(std::signbit(*zero));
    const auto infinity = second.read_f64_le();
    REQUIRE(infinity);
    CHECK(std::isinf(*infinity));
    const auto nan = third.read_f64_le();
    REQUIRE(nan);
    CHECK(std::isnan(*nan));
    CHECK(std::bit_cast<std::uint64_t>(*nan) == 0x7ff8000000000001ULL);
}

TEST_CASE("Truncated floating-point values retain cursor and diagnostics", "[binary]") {
    for (std::size_t size = 0; size < 8; ++size) {
        BinaryReader reader{std::span{pattern}.first(size)};
        const auto result = reader.read_f64_le();
        REQUIRE_FALSE(result);
        CHECK(result.error().count == 8);
        CHECK(reader.position() == 0);
        if (size < 4) {
            const auto single = reader.read_f32_le();
            REQUIRE_FALSE(single);
            CHECK(single.error().count == 4);
            CHECK(reader.position() == 0);
        }
    }
}

TEST_CASE("Empty input and zero-length ranges are defined", "[binary]") {
    BinaryReader reader{std::span<const std::byte>{}};
    CHECK(reader.remaining() == 0);
    CHECK(reader.seek(0));
    REQUIRE(reader.read_bytes(0));
    CHECK(reader.read_bytes(0)->empty());
    CHECK(reader.region(0, 0));
    CHECK_FALSE(reader.seek(1));
    CHECK_FALSE(reader.read_bytes(1));
    CHECK(reader.position() == 0);
}

TEST_CASE("Seek and slices validate boundaries without changing state on failure", "[binary]") {
    BinaryReader reader{pattern};
    REQUIRE(reader.seek(2));
    const auto slice = reader.read_bytes(3);
    REQUIRE(slice);
    CHECK(slice->data() == pattern.data() + 2);
    CHECK(slice->size() == 3);
    CHECK(reader.position() == 5);
    CHECK_FALSE(reader.read_bytes(4));
    CHECK_FALSE(reader.seek(9));
    CHECK(reader.position() == 5);
    REQUIRE(reader.seek(8));
    CHECK(reader.read_bytes(0));
    CHECK_FALSE(reader.read_bytes(1));
    CHECK(reader.region(8, 0));
    CHECK_FALSE(reader.region(9, 0));
    REQUIRE(reader.seek(0));
    CHECK(reader.read_bytes(8));
}

TEST_CASE("Hostile counts and offsets never wrap", "[binary]") {
    constexpr auto max = std::numeric_limits<std::size_t>::max();
    BinaryReader reader{pattern};
    const auto product = reader.region(1, max, 2);
    REQUIRE_FALSE(product);
    CHECK(product.error() == ParseError{ParseErrorCode::size_overflow, 1, max, 2, 7});
    CHECK_FALSE(reader.region(0, max / 2 + 1, 2));
    const auto huge = reader.region(1, max);
    REQUIRE_FALSE(huge);
    CHECK(huge.error().code == ParseErrorCode::out_of_bounds);
    CHECK_FALSE(reader.region(max, 2));
    CHECK_FALSE(reader.seek(max));
    CHECK_FALSE(reader.read_bytes(max));
    CHECK(reader.position() == 0);
    const auto full = reader.region(0, 4, 2);
    REQUIRE(full);
    CHECK(full->size() == 8);
    CHECK_FALSE(reader.region(1, 4, 2));
    const auto zero_stride = reader.region(8, max, 0);
    const auto zero_count = reader.region(8, 0, max);
    REQUIRE(zero_stride);
    REQUIRE(zero_count);
    CHECK(zero_stride->empty());
    CHECK(zero_count->empty());
}

TEST_CASE("All small ranges agree with independent bounds oracle", "[binary]") {
    for (std::size_t size = 0; size <= pattern.size(); ++size) {
        BinaryReader reader{std::span{pattern}.first(size)};
        for (std::size_t offset = 0; offset <= 10; ++offset) {
            for (std::size_t count = 0; count <= 10; ++count) {
                for (std::size_t stride = 0; stride <= 4; ++stride) {
                    const bool valid = offset <= size && offset + count * stride <= size;
                    const auto result = reader.region(offset, count, stride);
                    REQUIRE(result.has_value() == valid);
                    if (result) CHECK(result->size() == count * stride);
                    REQUIRE(reader.position() == 0);
                }
            }
        }
    }
}

TEST_CASE("Reader copies have independent cursors over shared immutable storage", "[binary]") {
    BinaryReader first{pattern};
    auto second = first;
    REQUIRE(first.read_bytes(4));
    CHECK(first.position() == 4);
    CHECK(second.position() == 0);
    CHECK(second.read_le<std::uint16_t>() == 0xcdef);
}
