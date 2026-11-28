#include <aether/formats/spt.hpp>
#include <charconv>
#include <cmath>
#include <limits>
#include <string_view>

namespace aether::formats {
InspectionResult<SptSpline> decode_spt_spline(const SptField& field, SptSplineLimits limits) {
    using C = InspectionErrorCode;
    const auto fail = [](C code, std::size_t offset, std::string_view context) {
        return std::unexpected(InspectionError{code, offset, context});
    };
    if (!((field.tag >= 6000 && field.tag <= 6007) || field.tag == 6017 || field.tag == 13005))
        return fail(C::unsupported_feature, field.offset, "not a supported SPT spline field");
    const auto* bytes = std::get_if<std::vector<std::byte>>(&field.value);
    if (field.kind != SptValueKind::opaque_bytes || !bytes || field.size < 8 ||
        bytes->size() != field.size - 8 ||
        field.offset > std::numeric_limits<std::size_t>::max() - field.size)
        return fail(C::invalid_format, field.offset, "invalid SPT spline source envelope");
    const auto base = field.offset + 8;
    if (bytes->size() > limits.max_bytes)
        return fail(C::resource_limit, base, "SPT spline byte budget");
    // Explicit byte conversion; no aliasing of arbitrary data as numeric structs.
    std::string text;
    text.reserve(bytes->size());
    for (std::size_t i = 0; i < bytes->size(); ++i) {
        const auto c = std::to_integer<unsigned char>((*bytes)[i]);
        if (c > 126 || (c < 32 && c != 9 && c != 10 && c != 13))
            return fail(C::unsupported_feature, base + i, "unsupported SPT spline text encoding");
        text.push_back(static_cast<char>(c));
    }
    const auto whitespace = [](char c) { return c == ' ' || c == '\t' || c == '\r' || c == '\n'; };
    std::size_t cursor = 0;
    struct Token { std::string_view text; std::size_t offset; };
    const auto next = [&]() {
        while (cursor < text.size() && whitespace(text[cursor])) ++cursor;
        const auto start = cursor;
        while (cursor < text.size() && !whitespace(text[cursor])) ++cursor;
        return Token{std::string_view(text).substr(start, cursor - start), base + start};
    };
    const auto expect = [&](std::string_view expected) -> InspectionResult<bool> {
        const auto token = next();
        if (token.text.empty()) return fail(C::truncated, token.offset, "incomplete SPT spline grammar");
        if (token.text != expected)
            return fail(C::unsupported_feature, token.offset, "unsupported SPT spline grammar");
        return true;
    };
    const auto number = [&]() -> InspectionResult<SptSplineNumber> {
        const auto token = next();
        if (token.text.empty()) return fail(C::truncated, token.offset, "missing SPT spline number");
        auto numeric = token.text;
        if (numeric.front() == '+') {
            numeric.remove_prefix(1);
            if (numeric.empty() || numeric.front() == '-' || numeric.front() == '+')
                return fail(C::invalid_format, token.offset, "invalid SPT spline sign");
        }
        float value = 0;
        const auto parsed = std::from_chars(numeric.data(), numeric.data() + numeric.size(),
                                            value, std::chars_format::general);
        if (numeric.empty() || parsed.ec != std::errc{} ||
            parsed.ptr != numeric.data() + numeric.size() || !std::isfinite(value))
            return fail(C::invalid_format, token.offset, "invalid finite SPT spline number");
        return SptSplineNumber{value, token.offset, token.text.size()};
    };
    auto checked = expect("BezierSpline");
    if (!checked) return std::unexpected(checked.error());
    SptSpline result{field.tag, field.offset, base, bytes->size(), {}, {}};
    for (auto& parameter : result.header_parameters) {
        auto value = number();
        if (!value) return std::unexpected(value.error());
        parameter = *value;
    }
    checked = expect("{");
    if (!checked) return std::unexpected(checked.error());
    const auto token = next();
    if (token.text.empty()) return fail(C::truncated, token.offset, "missing SPT spline point count");
    std::size_t count = 0;
    const auto parsed = std::from_chars(token.text.data(), token.text.data() + token.text.size(), count);
    if (parsed.ec == std::errc::result_out_of_range)
        return fail(C::resource_limit, token.offset, "SPT spline point count overflow");
    if (parsed.ec != std::errc{} || parsed.ptr != token.text.data() + token.text.size() || count < 2)
        return fail(C::invalid_format, token.offset, "invalid SPT spline point count");
    if (count > limits.max_points)
        return fail(C::resource_limit, token.offset, "SPT spline point budget");
    // At least five one-character numbers per point; bound allocation by input.
    if (count > (text.size() - cursor) / 5)
        return fail(C::truncated, base + cursor, "incomplete SPT spline points");
    result.points.reserve(count);
    for (std::size_t i = 0; i < count; ++i) {
        SptSplinePoint point{};
        for (auto* value : {&point.position[0], &point.position[1],
                           &point.tangent[0], &point.tangent[1], &point.weight}) {
            auto decoded = number();
            if (!decoded) return std::unexpected(decoded.error());
            *value = *decoded;
        }
        // Documented knot ordering, without clamping, sorting or normalization.
        if ((i == 0 && point.position[0].value != 0) ||
            (i + 1 == count && point.position[0].value != 1) ||
            (!result.points.empty() && point.position[0].value < result.points.back().position[0].value))
            return fail(C::invalid_format, point.position[0].offset, "invalid SPT spline knot order");
        result.points.push_back(point);
    }
    checked = expect("}");
    if (!checked) return std::unexpected(checked.error());
    const auto trailing = next();
    if (!trailing.text.empty())
        return fail(C::unsupported_feature, trailing.offset, "unsupported SPT spline trailing data");
    return result;
}
}
