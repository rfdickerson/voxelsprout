#include <aether/formats/spt.hpp>
#include <catch2/catch_test_macros.hpp>
#include <limits>
using namespace aether::formats;
namespace {
SptField spline_field(std::string_view text, std::uint32_t tag=6004) {
    std::vector<std::byte> data;
    for(char c:text) data.push_back(static_cast<std::byte>(c));
    return {tag, 101, text.size()+8, SptValueKind::opaque_bytes, std::move(data)};
}
constexpr std::string_view valid =
    "BezierSpline +2 -3 1e-2\r\n{\n3\n0 1 1 0 0.25\n0.5 -0.5 0 1 0.125\n1 0 1 0 0.25\n}";
}
TEST_CASE("SPT spline decodes typed control points with exact source tokens", "[vegetation][spline]") {
    for(auto tag:{6000u,6001u,6002u,6003u,6004u,6005u,6006u,6007u,6017u,13005u}) {
        const auto field=spline_field(valid,tag);
        const auto bytes=std::get<std::vector<std::byte>>(field.value);
        const auto r=decode_spt_spline(field);REQUIRE(r);
        CHECK(r->tag==tag);CHECK(r->field_offset==101);CHECK(r->payload_offset==109);
        CHECK(r->payload_size==valid.size());REQUIRE(r->points.size()==3);
        CHECK(r->header_parameters[0].value==2.f);CHECK(r->header_parameters[1].value==-3.f);
        CHECK(r->header_parameters[2].value==0.01f);
        CHECK(valid.substr(r->header_parameters[0].offset-109,r->header_parameters[0].size)=="+2");
        CHECK(valid.substr(r->header_parameters[2].offset-109,r->header_parameters[2].size)=="1e-2");
        CHECK(r->points[1].position[0].value==0.5f);
        CHECK(r->points[1].position[1].value==-0.5f);
        CHECK(r->points[1].tangent[1].value==1.f);
        CHECK(r->points[1].weight.value==0.125f);
        CHECK(valid.substr(r->points[1].weight.offset-109,r->points[1].weight.size)=="0.125");
        CHECK(std::get<std::vector<std::byte>>(field.value)==bytes);
    }
}
TEST_CASE("SPT spline truncations malformed grammar and budgets fail explicitly", "[vegetation][spline]") {
    for(std::size_t n=0;n<valid.size();++n) CHECK_FALSE(decode_spt_spline(spline_field(valid.substr(0,n))));
    for(auto text:{"", "OtherSpline 0 1 0 { 2 0 0 1 0 1 1 1 1 0 1 }",
                  "BezierSpline 0 1 0 { -1 }", "BezierSpline 0 1 0 { 1 0 0 1 0 1 }",
                  "BezierSpline 0 1 0 { 0 }", "BezierSpline 0 1 0 { 2.0 }",
                  "BezierSpline 0 1 0 { +2 }", "BezierSpline 0 1 0 { 2 }"}) {
        CHECK_FALSE(decode_spt_spline(spline_field(text)));
    }
    auto limits=SptSplineLimits{};limits.max_bytes=valid.size()-1;
    auto r=decode_spt_spline(spline_field(valid),limits);REQUIRE_FALSE(r);
    CHECK(r.error().code==InspectionErrorCode::resource_limit);CHECK(r.error().offset==109);
    limits.max_bytes=valid.size();limits.max_points=2;
    r=decode_spt_spline(spline_field(valid),limits);REQUIRE_FALSE(r);
    CHECK(r.error().code==InspectionErrorCode::resource_limit);
    limits.max_points=3;CHECK(decode_spt_spline(spline_field(valid),limits));
    for(auto text:{"BezierSpline 0 1 0 { 9999999999999999999999999999999999 }",
                  "BezierSpline 0 1 0 { 1000000 }"}) {
        r=decode_spt_spline(spline_field(text));REQUIRE_FALSE(r);
        CHECK(r.error().code==InspectionErrorCode::resource_limit);
    }
    auto trailing=std::string(valid)+" extra";
    r=decode_spt_spline(spline_field(trailing));REQUIRE_FALSE(r);
    CHECK(r.error().code==InspectionErrorCode::unsupported_feature);
    CHECK(r.error().offset==109+valid.size()+1);
    CHECK(decode_spt_spline(spline_field(std::string(valid)+" \t\r\n")));
    for(auto c:{char(0),char(1),char(127),char(255)}) {
        auto bad=std::string(valid);bad[20]=c;
        r=decode_spt_spline(spline_field(bad));REQUIRE_FALSE(r);CHECK(r.error().offset==129);
    }
}
TEST_CASE("SPT spline rejects nonfinite and malformed numbers in every numeric position", "[vegetation][spline]") {
    const auto parsed=decode_spt_spline(spline_field(valid));REQUIRE(parsed);
    std::vector<SptSplineNumber> numbers(parsed->header_parameters.begin(),parsed->header_parameters.end());
    for(const auto& p:parsed->points) {
        numbers.insert(numbers.end(),p.position.begin(),p.position.end());
        numbers.insert(numbers.end(),p.tangent.begin(),p.tangent.end());numbers.push_back(p.weight);
    }
    for(const auto& n:numbers) for(auto value:{"nan","inf","-inf","1e999","1e-999","0x10","1,2","+-1","++1","1x"}) {
        auto text=std::string(valid);text.replace(n.offset-109,n.size,value);
        const auto r=decode_spt_spline(spline_field(text));REQUIRE_FALSE(r);
        CHECK(r.error().code==InspectionErrorCode::invalid_format);CHECK(r.error().offset==n.offset);
    }
}
TEST_CASE("SPT spline ordering is validated without inventing evaluation rules", "[vegetation][spline]") {
    for(auto text:{"BezierSpline 0 1 0 { 2 0.1 0 1 0 1 1 1 1 0 1 }",
                  "BezierSpline 0 1 0 { 2 0 0 1 0 1 0.9 1 1 0 1 }",
                  "BezierSpline 0 1 0 { 4 0 0 1 0 1 0.7 1 1 0 1 0.2 1 1 0 1 1 1 1 0 1 }"}) {
        const auto r=decode_spt_spline(spline_field(text));REQUIRE_FALSE(r);
        CHECK(r.error().code==InspectionErrorCode::invalid_format);
    }
    // Equal knot coordinates are documented; do not silently sort or perturb.
    auto r=decode_spt_spline(spline_field("BezierSpline 0 1 0 { 3 0 2 2 0 -1 0 1 1 0 0 1 -2 1 0 1 }"));
    REQUIRE(r);CHECK(r->points[0].tangent[0].value==2.f);CHECK(r->points[0].weight.value==-1.f);
    // Preserve nonunit vectors/negative weights; runtime interpretation is unsupported.
    auto field=spline_field(valid);field.offset=std::numeric_limits<std::size_t>::max();
    CHECK_FALSE(decode_spt_spline(field));
    field=spline_field(valid);field.size=7;CHECK_FALSE(decode_spt_spline(field));
    field=spline_field(valid);field.size++;CHECK_FALSE(decode_spt_spline(field));
    field=spline_field(valid);field.value=std::monostate{};CHECK_FALSE(decode_spt_spline(field));
    field=spline_field(valid,19002);r=decode_spt_spline(field);REQUIRE_FALSE(r);
    CHECK(r.error().code==InspectionErrorCode::unsupported_feature);
}
