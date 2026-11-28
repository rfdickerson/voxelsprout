#include <aether/formats/spt.hpp>
#include <aether/content/resolution.hpp>
#include <catch2/catch_test_macros.hpp>
#include <limits>
#include "content_fixtures.hpp"
#include "../../../src/aether/app/spt_report.hpp"
#include <sstream>
using namespace content_fixtures;
using namespace aether::formats;
namespace {
Bytes spt() { Bytes b; u32(b,1000); u32(b,12); text(b,"__IdvSpt_02_"); return b; }
void real(Bytes& b, float f) { u32(b,std::bit_cast<std::uint32_t>(f)); }
Bytes tree_payload(std::uint32_t seed = 17) {
    auto b = subrecord(1,"MODL",zstring("\\TreeSynthetic.spt"));
    append(b,subrecord(1,"ICON",zstring("TreeSyntheticLeaves.dds")));
    Bytes seeds; u32(seeds,seed); u32(seeds,99); append(b,subrecord(1,"SNAM",seeds));
    Bytes data; for(float f : {1.f,2.f,3.f,4.f,5.f}) real(data,f);
    u32(data,0xcdcdcdcd); real(data,6.f); real(data,7.f); append(b,subrecord(1,"CNAM",data));
    Bytes dims; real(dims,100); real(dims,200); append(b,subrecord(1,"BNAM",dims));
    append(b,subrecord(1,"ZZZZ",Bytes{std::byte{0xab}})); return b;
}
Bytes tree_record(const Bytes& payload) { auto b=record(1,"TREE",payload); patch32(b,12,0x800); return b; }
auto metadata(const Bytes& payload) {
    auto b=plugin_header(1); append(b,tree_record(payload));
    return read_plugin_metadata(b,Profile::oblivion);
}
}
TEST_CASE("SPT known prefix preserves offsets and does not scan unknown payload", "[vegetation]") {
    auto b=spt(); u32(b,1002); u32(b,2000); u32(b,9); text(b,"bark.tga"); b.push_back(std::byte{0});
    u32(b,2002); b.push_back(std::byte{7}); u32(b,2005); u32(b,0x12345678);
    u32(b,2006); real(b,180); const auto stop=b.size();
    u32(b,6999); u32(b,2005); u32(b,123); // plausible tag inside unsupported data
    auto r=inspect_spt(b,Profile::oblivion); REQUIRE(r); REQUIRE(r->unsupported);
    CHECK(r->fields.size()==5); CHECK(r->fields[1].offset==24); CHECK(r->fields[1].size==17);
    CHECK(std::get<std::string>(r->fields[1].value)=="bark.tga");
    CHECK(std::get<std::uint32_t>(r->fields[3].value)==0x12345678);
    CHECK(r->consumed_bytes==stop); CHECK(r->unsupported->tag==6999); CHECK(r->unsupported->remaining_bytes==12);
    std::ostringstream json; aether::app::spt_json(json,r);
    CHECK(json.str().find("\"generation_supported\":false")!=std::string::npos);
}
TEST_CASE("SPT bounds, encoding and profile failures are explicit", "[vegetation]") {
    auto b=spt();
    for(std::size_t n=0;n<b.size();++n) CHECK_FALSE(inspect_spt(std::span{b}.first(n),Profile::oblivion));
    CHECK_FALSE(inspect_spt(b,Profile::morrowind)); CHECK_FALSE(inspect_spt(b,Profile::skyrim_classic));
    auto bad=b; bad[19]=std::byte{'X'}; CHECK_FALSE(inspect_spt(bad,Profile::oblivion));
    CHECK_FALSE(inspect_spt(b,Profile::oblivion,SptLimits{19,4096,65536}));
    for(auto tag : {2000u,2001u,2002u,2003u,2005u,2006u,2007u}) {
        auto field=b; u32(field,tag);
        CHECK_FALSE(inspect_spt(field,Profile::oblivion));
    }
    u32(b,2000); u32(b,4); text(b,"abcd");
    CHECK(inspect_spt(b,Profile::oblivion));
    CHECK_FALSE(inspect_spt(b,Profile::oblivion,SptLimits{1024,0,64}));
    CHECK_FALSE(inspect_spt(b,Profile::oblivion,SptLimits{1024,4,3}));
    for(std::size_t n=21;n<b.size();++n) CHECK_FALSE(inspect_spt(std::span{b}.first(n),Profile::oblivion));
    b.back()=std::byte{1}; CHECK_FALSE(inspect_spt(b,Profile::oblivion));
    b=spt();u32(b,2001);real(b,std::numeric_limits<float>::infinity()); CHECK_FALSE(inspect_spt(b,Profile::oblivion));
    b=spt();u32(b,1002);u32(b,1003);u32(b,1004);u32(b,1005);u32(b,1001);
    CHECK(inspect_spt(b,Profile::oblivion)); // wire inspection, not hierarchy validation
}
TEST_CASE("TREE preserves complete seed array, signed shadow radius and opaque fields", "[vegetation]") {
    auto r=metadata(tree_payload()); REQUIRE(r); REQUIRE(r->records.back().tree);
    const auto& t=*r->records.back().tree;
    CHECK(t.model=="\\TreeSynthetic.spt"); CHECK(t.leaf_texture=="TreeSyntheticLeaves.dds");
    REQUIRE(t.seeds); CHECK(*t.seeds==std::vector<std::uint32_t>{17,99});
    REQUIRE(t.data); CHECK(t.data->shadow_radius==-842150451); CHECK(t.data->rustle_speed==7.f);
    REQUIRE(t.billboard_dimensions); CHECK((*t.billboard_dimensions)[1]==200.f);
    REQUIRE(t.uninterpreted.size()==1); CHECK(t.uninterpreted[0].type==signature("ZZZZ"));
    r=metadata({}); REQUIRE(r); CHECK_FALSE(r->records.back().tree->seeds);
    r=metadata(subrecord(1,"SNAM",{})); REQUIRE(r); REQUIRE(r->records.back().tree->seeds);
    CHECK(r->records.back().tree->seeds->empty());
}
TEST_CASE("TREE malformed fields fail without speculative defaults", "[vegetation]") {
    for(auto name : {"SNAM","CNAM","BNAM"}) CHECK_FALSE(metadata(subrecord(1,name,Bytes(3))));
    for(auto name : {"MODL","ICON"}) CHECK_FALSE(metadata(subrecord(1,name,Bytes{std::byte{'a'}})));
    auto b=tree_payload(); append(b,subrecord(1,"SNAM",{})); CHECK_FALSE(metadata(b));
    Bytes dims; real(dims,-1);real(dims,2); CHECK_FALSE(metadata(subrecord(1,"BNAM",dims)));
    Bytes data(32); patch32(data,0,0x7fc00000); CHECK_FALSE(metadata(subrecord(1,"CNAM",data)));
    RecordIndex raw{}; raw.type=signature("TREE");
    raw.subrecords.push_back({signature("SNAM"),0,std::numeric_limits<std::size_t>::max(),4});
    CHECK_FALSE(decode_oblivion_tree({},raw));
}
TEST_CASE("TREE overrides, deletion, revival and placed transforms retain provenance", "[vegetation][content]") {
    using namespace aether::content;
    auto base=plugin_header(1); append(base,tree_record(tree_payload(17)));
    auto ref=form_record(1,"REFR",0x900,false,0x800);
    Bytes transform; for(float f:{10.f,20.f,30.f,0.1f,0.2f,0.3f}) real(transform,f);
    append(ref,subrecord(1,"DATA",transform)); Bytes scale;real(scale,1.5f);append(ref,subrecord(1,"XSCL",scale));
    patch32(ref,4,static_cast<std::uint32_t>(ref.size()-20)); append(base,ref);
    auto override=plugin_header(1,{"Base.esm"});append(override,tree_record(tree_payload(88)));
    auto deletion=plugin_header(1,{"Base.esm"});append(deletion,form_record(1,"TREE",0x800,true));
    auto revival=plugin_header(1,{"Base.esm"});append(revival,tree_record(tree_payload(42)));
    std::vector<SourceInput> inputs{{"Base.esm","synthetic/base",base},{"Patch.esp","synthetic/patch",override},
        {"Delete.esp","synthetic/delete",deletion},{"Revive.esp","synthetic/revive",revival}};
    auto r=resolve(Profile::oblivion,std::span{inputs}.first(3)); REQUIRE(r);
    REQUIRE(r->references.size()==1); CHECK(r->references[0].status==ReferenceStatus::deleted);
    r=resolve(Profile::oblivion,inputs);REQUIRE(r);
    const auto& history=r->records.at(FormIdentity{"base.esm",0x800}).history;REQUIRE(history.size()==4);
    const auto& winner=r->sources[history.back().source.value];
    CHECK(winner.provenance=="synthetic/revive"); CHECK(winner.bytes==revival);
    REQUIRE(winner.metadata.records[history.back().record].tree->seeds);
    CHECK(winner.metadata.records[history.back().record].tree->seeds->front()==42);
    CHECK(r->references[0].status==ReferenceStatus::resolved);
    const auto& placement=r->sources[0].metadata.records.back().placement;REQUIRE(placement);
    REQUIRE(placement->transform); CHECK((*placement->transform)[2]==30.f); CHECK(placement->scale==1.5f);
    patch32(base,base.size()-4,0x7fc00000); CHECK_FALSE(read_plugin_metadata(base,Profile::oblivion));
}

TEST_CASE("SPT level block wire fields retain opaque bytes and source ranges", "[vegetation]") {
    auto b=spt();
    u32(b,1014); u32(b,2);
    const Bytes opaque{std::byte{'B'},std::byte{10},std::byte{9},std::byte{0},std::byte{255}};
    for (int level=0; level<2; ++level) {
        u32(b,1016);
        for(auto tag : {6000u,6001u,6002u,6003u,6004u,6005u,6006u,6007u,6017u}) {
            u32(b,tag);u32(b,static_cast<std::uint32_t>(opaque.size()));append(b,opaque);
        }
        u32(b,6008);u32(b,0xffffffff);u32(b,6009);u32(b,20);
        for(auto tag : {6010u,6011u,6012u,6013u,6014u}) {u32(b,tag);real(b,-0.25f);}
        u32(b,6015);b.push_back(std::byte{0});u32(b,6016);b.push_back(std::byte{255});
        u32(b,1017);
    }
    u32(b,1015);const auto stop=b.size();u32(b,3999);u32(b,1016);
    const auto original=b;
    auto r=inspect_spt(b,Profile::oblivion);REQUIRE(r);REQUIRE(r->unsupported);
    CHECK(b==original);CHECK(r->unsupported->tag==3999);CHECK(r->unsupported->offset==stop);
    CHECK(r->consumed_bytes==stop);CHECK(r->unsupported->remaining_bytes==8);
    CHECK(std::get<std::int32_t>(r->fields.front().value)==2);
    std::size_t offset=20, blobs=0;
    for(const auto& f:r->fields) {
        CHECK(f.offset==offset); offset+=f.size;
        if(f.kind==SptValueKind::opaque_bytes) {
            CHECK(f.size==8+opaque.size());CHECK(std::get<Bytes>(f.value)==opaque);++blobs;
            CHECK(std::equal(opaque.begin(),opaque.end(),b.begin()+static_cast<std::ptrdiff_t>(f.offset+8)));
        }
        if(f.tag==6008) CHECK(std::get<std::int32_t>(f.value)==-1);
        if(f.kind==SptValueKind::real) CHECK(std::get<float>(f.value)==-0.25f);
    }
    CHECK(blobs==18);CHECK(offset==stop);
    std::ostringstream json;aether::app::spt_json(json,r);
    CHECK(json.str().find("\"semantics_supported\":false,\"data\":\"420a0900ff\"")!=std::string::npos);
}

TEST_CASE("SPT extended fields reject short payloads and enforce budgets", "[vegetation]") {
    for(auto tag : {1014u,6008u,6009u,6010u,6011u,6012u,6013u,6014u,6015u,6016u,
                   6000u,6001u,6002u,6003u,6004u,6005u,6006u,6007u,6017u,13005u}) {
        auto b=spt();u32(b,tag);
        const bool blob=(tag>=6000&&tag<=6007)||tag==6017||tag==13005;
        if(blob) {u32(b,3);text(b,"abc");}
        else if(tag==6015||tag==6016) b.push_back(std::byte{1});
        else u32(b,0); // finite 0.0 or signed zero
        for(std::size_t size=21;size<b.size();++size) {
            auto r=inspect_spt(std::span{b}.first(size),Profile::oblivion);
            REQUIRE_FALSE(r);CHECK(r.error().code==InspectionErrorCode::truncated);
        }
        REQUIRE(inspect_spt(b,Profile::oblivion));
        if(blob) {
            auto limits=SptLimits{};limits.max_blob_bytes=2;
            auto r=inspect_spt(b,Profile::oblivion,limits);REQUIRE_FALSE(r);
            CHECK(r.error().code==InspectionErrorCode::resource_limit);CHECK(r.error().offset==24);
            patch32(b,24,0xffffffff);CHECK_FALSE(inspect_spt(b,Profile::oblivion));
        }
    }
    for(auto tag:{6010u,6011u,6012u,6013u,6014u}) {
        auto b=spt();u32(b,tag);u32(b,0x7fc00000);
        auto r=inspect_spt(b,Profile::oblivion);REQUIRE_FALSE(r);CHECK(r.error().offset==24);
        CHECK(r.error().code==InspectionErrorCode::invalid_format);
    }
    auto b=spt();u32(b,1014);u32(b,0x7fffffff); // never allocates/loops by declared count
    REQUIRE(inspect_spt(b,Profile::oblivion));
    u32(b,1016);auto limits=SptLimits{};limits.max_fields=1;
    auto r=inspect_spt(b,Profile::oblivion,limits);REQUIRE_FALSE(r);
    CHECK(r.error().code==InspectionErrorCode::resource_limit);CHECK(r.error().offset==28);
    b=spt();u32(b,6000);u32(b,8);u32(b,6999);u32(b,1017); // embedded tags stay opaque
    r=inspect_spt(b,Profile::oblivion);REQUIRE(r);CHECK(r->fields.size()==1);CHECK_FALSE(r->unsupported);
}

TEST_CASE("SPT leaf material LOD and atlas wire shapes are bounded", "[vegetation]") {
    const auto check_field = [](std::uint32_t tag, SptValueKind kind, unsigned count) {
        auto b=spt();u32(b,tag);
        if(kind==SptValueKind::text) {u32(b,8);text(b,"leaf.dds");}
        else if(kind==SptValueKind::byte) b.push_back(std::byte{255});
        else if(kind==SptValueKind::signed_integer) u32(b,0xffffffff);
        else if(kind==SptValueKind::real) real(b,-0.25f);
        else if(kind==SptValueKind::real_array) {
            if(tag>=10002 && tag<=10004) u32(b,count/8);
            for(unsigned i=0;i<count;++i) real(b,float(i)*0.25f-0.5f);
        }
        const auto original=b;
        const auto r=inspect_spt(b,Profile::oblivion);REQUIRE(r);REQUIRE_FALSE(r->unsupported);
        REQUIRE(r->fields.size()==1);CHECK(r->fields[0].kind==kind);
        CHECK(r->fields[0].offset==20);CHECK(r->fields[0].size==b.size()-20);
        CHECK(r->consumed_bytes==b.size());CHECK(b==original);
        if(kind==SptValueKind::real_array) {
            const auto& values=std::get<std::vector<float>>(r->fields[0].value);
            REQUIRE(values.size()==count);
            for(unsigned i=0;i<count;++i) CHECK(values[i]==float(i)*0.25f-0.5f);
        }
        for(std::size_t n=21;n<b.size();++n) {
            const auto short_result=inspect_spt(std::span{b}.first(n),Profile::oblivion);
            REQUIRE_FALSE(short_result);CHECK(short_result.error().code==InspectionErrorCode::truncated);
        }
        if(kind==SptValueKind::real || kind==SptValueKind::real_array) {
            const std::size_t begin=(tag>=10002 && tag<=10004)?28:24;
            for(unsigned i=0;i<(kind==SptValueKind::real?1:count);++i) {
                auto bad=b;patch32(bad,begin+i*4,0x7f800000);
                const auto error=inspect_spt(bad,Profile::oblivion);REQUIRE_FALSE(error);
                CHECK(error.error().code==InspectionErrorCode::invalid_format);
                CHECK(error.error().offset==begin+i*4);
            }
        }
    };
    for(auto tag:{1007u,1008u,1009u,1010u,1011u,1012u,7000u,7001u,8000u,8001u,
                  9000u,9001u,9005u,9006u,10000u,10001u,
                  11000u,11001u,12000u,12001u,13000u,13001u,14000u,14001u,15000u,15001u,16000u,16001u,18000u,18001u,19000u,19001u,20000u,20001u}) check_field(tag,SptValueKind::marker,0);
    for(auto tag:{1006u,3001u,3008u,8002u,8004u,8007u,8008u,9002u,9007u,9011u,11002u,13002u,13003u,13004u,13006u,13008u,13009u,14007u,14008u,16003u,16013u})
        check_field(tag,SptValueKind::signed_integer,1);
    for(auto tag:{3000u,3002u,3004u,3005u,3007u,3010u,4002u,4007u,5005u,8006u,
                  9003u,9004u,9008u,9009u,9010u,9012u,9013u,9014u,13010u,13011u,13012u,13013u,14003u,14004u,14005u,14006u,15003u,16002u,16004u,16005u,16006u,16007u,16008u,16009u,16010u,16011u,16012u,16014u,21000u,21001u}) check_field(tag,SptValueKind::real,1);
    for(auto tag:{3003u,3006u,3009u,4000u,5006u,13007u,15002u,20003u,20004u,22000u}) check_field(tag,SptValueKind::byte,1);
    check_field(4003,SptValueKind::text,1);
    check_field(14002,SptValueKind::text,1);
    check_field(18005,SptValueKind::text,1);
    check_field(20002,SptValueKind::text,1);
    check_field(20005,SptValueKind::real_array,8);
    for(auto tag:{12002u,12003u,12004u}) check_field(tag,SptValueKind::real_array,tag-11998);
    for(auto tag:{4001u,4004u,4005u,4006u,5000u,5001u,5002u,5003u,5004u,18002u,18003u,18004u})
        check_field(tag,SptValueKind::real_array,3);
    for(auto tag:{8003u,8005u,8009u}) check_field(tag,SptValueKind::real_array,13);
    for(auto tag:{10002u,10003u,10004u}) check_field(tag,SptValueKind::real_array,16);
}

TEST_CASE("SPT atlas budgets reject malicious counts without losing framing", "[vegetation]") {
    for(auto tag:{10002u,10003u,10004u}) {
        auto b=spt();u32(b,tag);u32(b,0);
        auto r=inspect_spt(b,Profile::oblivion);REQUIRE(r);
        CHECK(std::get<std::vector<float>>(r->fields[0].value).empty());
        patch32(b,24,0xffffffff);r=inspect_spt(b,Profile::oblivion);REQUIRE_FALSE(r);
        CHECK(r.error().code==InspectionErrorCode::invalid_format);CHECK(r.error().offset==24);
        patch32(b,24,0x7fffffff);r=inspect_spt(b,Profile::oblivion);REQUIRE_FALSE(r);
        CHECK(r.error().code==InspectionErrorCode::resource_limit);
        patch32(b,24,1);for(int i=0;i<8;++i) real(b,float(i));
        auto limits=SptLimits{};limits.max_array_values=7;
        r=inspect_spt(b,Profile::oblivion,limits);REQUIRE_FALSE(r);
        CHECK(r.error().code==InspectionErrorCode::resource_limit);
        limits.max_array_values=8;r=inspect_spt(b,Profile::oblivion,limits);REQUIRE(r);
        const auto stop=b.size();u32(b,11999);u32(b,4003);u32(b,0);
        r=inspect_spt(b,Profile::oblivion);REQUIRE(r);REQUIRE(r->unsupported);
        CHECK(r->unsupported->offset==stop);CHECK(r->consumed_bytes==stop);
        CHECK(r->fields.size()==1);CHECK(r->unsupported->remaining_bytes==12);
        std::ostringstream json;aether::app::spt_json(json,r);
        CHECK(json.str().find("\"value\":[0,1,2,3,4,5,6,7]")!=std::string::npos);
        CHECK(json.str().find("\"generation_supported\":false")!=std::string::npos);
    }
    auto b=spt();u32(b,4001);real(b,0);real(b,0);real(b,0);
    auto limits=SptLimits{};limits.max_array_values=2;
    CHECK_FALSE(inspect_spt(b,Profile::oblivion,limits));
    b=spt();u32(b,4003);u32(b,4);text(b,"x");b.push_back(std::byte{0});text(b,"yz");
    CHECK_FALSE(inspect_spt(b,Profile::oblivion));
    limits=SptLimits{};limits.max_string_bytes=3;
    CHECK_FALSE(inspect_spt(b,Profile::oblivion,limits));
}

TEST_CASE("SPT wind collision and frond fields preserve contiguous provenance", "[vegetation]") {
    auto b=spt();
    u32(b,11000);u32(b,11002);u32(b,2);u32(b,11001);u32(b,12000);
    for(auto tag:{12002u,12003u,12004u}) {
        u32(b,tag);
        for(unsigned i=0;i<tag-11998;++i) real(b,float(i)-2.f);
    }
    u32(b,12001);u32(b,13000);u32(b,13007);b.push_back(std::byte{255});
    const Bytes opaque{std::byte{0},std::byte{255},std::byte{10}};
    u32(b,13005);u32(b,3);append(b,opaque);
    u32(b,14000);u32(b,14002);u32(b,9);text(b,"frond.dds");
    u32(b,14001);u32(b,13001);
    const auto stop=b.size();u32(b,17999);u32(b,12002);real(b,1);
    const auto original=b;
    auto r=inspect_spt(b,Profile::oblivion);REQUIRE(r);REQUIRE(r->unsupported);
    CHECK(r->unsupported->tag==17999);CHECK(r->unsupported->offset==stop);
    CHECK(r->unsupported->remaining_bytes==12);CHECK(r->consumed_bytes==stop);
    CHECK(b==original);
    std::size_t offset=20;
    for(const auto& field:r->fields) {
        CHECK(field.offset==offset);offset+=field.size;
        if(field.tag==13005) CHECK(std::get<Bytes>(field.value)==opaque);
        if(field.tag==14002) CHECK(std::get<std::string>(field.value)=="frond.dds");
    }
    CHECK(offset==stop);
    for(auto tag:{12002u,12003u,12004u}) {
        auto collision=spt();u32(collision,tag);
        for(unsigned i=0;i<tag-11998;++i) real(collision,1.f);
        auto limits=SptLimits{};limits.max_array_values=tag-11999;
        const auto limited=inspect_spt(collision,Profile::oblivion,limits);
        REQUIRE_FALSE(limited);CHECK(limited.error().code==InspectionErrorCode::resource_limit);
        CHECK(limited.error().offset==24);
    }
    auto path=spt();u32(path,14002);u32(path,2);text(path,"xy");
    auto limits=SptLimits{};limits.max_string_bytes=1;
    CHECK_FALSE(inspect_spt(path,Profile::oblivion,limits));
    path.back()=std::byte{255};
    CHECK_FALSE(inspect_spt(path,Profile::oblivion));
}

TEST_CASE("SPT ambiguous shadow word preserves bits without numeric interpretation", "[vegetation]") {
    for(auto bits:{0u,0x7fc00000u,0xffffffffu,20000u}) {
        auto b=spt();u32(b,19002);u32(b,bits);u32(b,19001);
        const auto original=b;
        auto r=inspect_spt(b,Profile::oblivion);REQUIRE(r);CHECK_FALSE(r->unsupported);
        REQUIRE(r->fields.size()==2);CHECK(r->fields[0].kind==SptValueKind::opaque_bytes);
        CHECK(r->fields[0].offset==20);CHECK(r->fields[0].size==8);
        CHECK(std::get<Bytes>(r->fields[0].value)==Bytes(b.begin()+24,b.begin()+28));
        CHECK(r->fields[1].offset==28);CHECK(b==original);
        for(std::size_t n=21;n<28;++n) {
            const auto short_result=inspect_spt(std::span{b}.first(n),Profile::oblivion);
            REQUIRE_FALSE(short_result);CHECK(short_result.error().code==InspectionErrorCode::truncated);
        }
        auto limits=SptLimits{};limits.max_blob_bytes=3;
        r=inspect_spt(b,Profile::oblivion,limits);REQUIRE_FALSE(r);
        CHECK(r.error().code==InspectionErrorCode::resource_limit);CHECK(r.error().offset==24);
        limits.max_blob_bytes=4;REQUIRE(inspect_spt(b,Profile::oblivion,limits));
    }
}

TEST_CASE("SPT surface fields retain unaligned values and explicit unsupported semantics", "[vegetation]") {
    auto b=spt();u32(b,15000);u32(b,15002);b.push_back(std::byte{255});
    u32(b,15003);real(b,-0.25f);u32(b,15001);
    u32(b,16013);u32(b,0xffffffff);
    u32(b,19000);u32(b,19002);u32(b,0x7fc00000);u32(b,19001);
    u32(b,20000);u32(b,20002);u32(b,0); // Empty authored path is not a substitute texture.
    u32(b,20005);for(int i=0;i<8;++i) real(b,float(i)/4);
    u32(b,20001);u32(b,21000);real(b,2);u32(b,21001);real(b,3);
    u32(b,22000);b.push_back(std::byte{1});
    auto r=inspect_spt(b,Profile::oblivion);REQUIRE(r);CHECK_FALSE(r->unsupported);
    CHECK(r->consumed_bytes==b.size());
    std::size_t offset=20;
    for(const auto& field:r->fields) {
        CHECK(field.offset==offset);offset+=field.size;
        if(field.tag==15003) CHECK(std::get<float>(field.value)==-0.25f);
        if(field.tag==16013) CHECK(std::get<std::int32_t>(field.value)==-1);
        if(field.tag==20002) CHECK(std::get<std::string>(field.value).empty());
    }
    CHECK(offset==b.size());
    std::ostringstream json;aether::app::spt_json(json,r);
    CHECK(json.str().find("\"generation_supported\":false")!=std::string::npos);
    CHECK(json.str().find("\"semantics_supported\":false,\"data\":\"0000c07f\"")!=std::string::npos);
    const auto stop=b.size();u32(b,23000);u32(b,20005);u32(b,0);
    r=inspect_spt(b,Profile::oblivion);REQUIRE(r);REQUIRE(r->unsupported);
    CHECK(r->unsupported->offset==stop);CHECK(r->consumed_bytes==stop);
    CHECK(r->unsupported->remaining_bytes==12);
    for(auto tag:{18002u,18003u,18004u,20005u}) {
        auto array=spt();u32(array,tag);const auto count=tag==20005?8u:3u;
        for(unsigned i=0;i<count;++i) real(array,1);
        auto limits=SptLimits{};limits.max_array_values=count-1;
        CHECK_FALSE(inspect_spt(array,Profile::oblivion,limits));
        limits.max_array_values=count;CHECK(inspect_spt(array,Profile::oblivion,limits));
    }
    for(auto tag:{18005u,20002u}) {
        auto path=spt();u32(path,tag);u32(path,2);text(path,"xy");
        auto limits=SptLimits{};limits.max_string_bytes=1;
        CHECK_FALSE(inspect_spt(path,Profile::oblivion,limits));
        path.back()=std::byte{255};CHECK_FALSE(inspect_spt(path,Profile::oblivion));
        path.back()=std::byte{0};CHECK(inspect_spt(path,Profile::oblivion));
    }
}

namespace {
Bytes structured_tree(unsigned levels=2, unsigned maps=2) {
    auto b=spt();
    const auto marker=[&](unsigned tag){u32(b,tag);};
    const auto integer=[&](unsigned tag,unsigned value){u32(b,tag);u32(b,value);};
    const auto scalar=[&](unsigned tag){u32(b,tag);real(b,0.5f);};
    const auto byte=[&](unsigned tag){u32(b,tag);b.push_back(std::byte{0});};
    const auto string=[&](unsigned tag){u32(b,tag);u32(b,1);text(b,"x");};
    const auto vector=[&](unsigned tag){u32(b,tag);for(int i=0;i<3;++i)real(b,float(i));};
    marker(1002);string(2000);scalar(2001);byte(2002);scalar(2003);
    integer(2005,17);scalar(2006);scalar(2007);integer(1014,levels);
    for(unsigned i=0;i<levels;++i) {
        marker(1016);
        for(unsigned tag=6000;tag<=6007;++tag)string(tag);
        integer(6008,4);integer(6009,8);
        for(unsigned tag=6010;tag<=6014;++tag)scalar(tag);
        byte(6015);byte(6016);string(6017);marker(1017);
    }
    marker(1015);marker(1003);marker(1004);
    scalar(3000);integer(3001,0);scalar(3002);byte(3003);scalar(3004);
    byte(3009);scalar(3010);scalar(3005);byte(3006);scalar(3007);integer(3008,0);
    marker(1009);integer(1006,maps);
    for(unsigned i=0;i<maps;++i) {
        marker(1007);byte(4000);vector(4001);scalar(4002);string(4003);
        vector(4004);vector(4005);vector(4006);scalar(4007);marker(1008);
    }
    marker(1010);marker(1005);marker(1011);
    for(unsigned tag=5000;tag<=5004;++tag)vector(tag);
    scalar(5005);byte(5006);marker(1012);marker(1001);
    return b;
}
}

TEST_CASE("SPT initial structure returns exact level and leaf map ranges", "[vegetation]") {
    for(auto count:{0u,1u,3u}) {
        auto bytes=structured_tree(count,count+1);
        const auto end=bytes.size();u32(bytes,8000);u32(bytes,8001);
        const auto wire=inspect_spt(bytes,Profile::oblivion);REQUIRE(wire);
        const auto tree=inspect_spt_tree_prefix(*wire);REQUIRE(tree);
        CHECK(tree->levels.size()==count);CHECK(tree->leaf_maps.size()==count+1);
        CHECK(tree->validated_bytes==end);
        for(const auto& blocks:{tree->levels,tree->leaf_maps}) {
            for(const auto& block:blocks) {
                const auto& first=wire->fields[block.first_field];
                const auto& last=wire->fields[block.first_field+block.field_count-1];
                CHECK(block.offset==first.offset);CHECK(block.size==last.offset+last.size-first.offset);
                CHECK((block.field_count==20 || block.field_count==10));
                auto slice=std::span{bytes}.subspan(block.offset,block.size);
                CHECK(slice.size()==block.size);
            }
        }
        std::ostringstream json;aether::app::spt_json(json,wire);
        CHECK(json.str().find(R"("scope":"initial-tree-prefix")")!=std::string::npos);
        CHECK(json.str().find(R"("status":"validated")")!=std::string::npos);
        CHECK(json.str().find(R"("generation_supported":false)")!=std::string::npos);
    }
}

TEST_CASE("SPT structure rejects missing reordered and duplicate fields", "[vegetation]") {
    auto bytes=structured_tree();
    const auto original=inspect_spt(bytes,Profile::oblivion);REQUIRE(original);
    for(const auto& f:original->fields) {
        // Every field is required by this supported layout.
        auto removed=bytes;
        removed.erase(removed.begin()+static_cast<std::ptrdiff_t>(f.offset),
                      removed.begin()+static_cast<std::ptrdiff_t>(f.offset+f.size));
        const auto wire=inspect_spt(removed,Profile::oblivion);REQUIRE(wire);
        CHECK_FALSE(inspect_spt_tree_prefix(*wire));
        auto duplicate=bytes;
        duplicate.insert(duplicate.begin()+static_cast<std::ptrdiff_t>(f.offset),
                         bytes.begin()+static_cast<std::ptrdiff_t>(f.offset),
                         bytes.begin()+static_cast<std::ptrdiff_t>(f.offset+f.size));
        const auto twice=inspect_spt(duplicate,Profile::oblivion);REQUIRE(twice);
        // A second 1001 is outside the validated prefix, deliberately not checked.
        if(f.tag!=1001) CHECK_FALSE(inspect_spt_tree_prefix(*twice));
        const auto short_wire=inspect_spt(std::span{bytes}.first(f.offset),Profile::oblivion);
        REQUIRE(short_wire);CHECK_FALSE(inspect_spt_tree_prefix(*short_wire));
    }
    for(auto tag:{1014u,1006u}) {
        for(const auto& f:original->fields) if(f.tag==tag) {
            for(auto count:{0u,1u,3u,0x7fffffffu,0xffffffffu}) {
                auto bad=bytes;patch32(bad,f.offset+4,count);
                const auto wire=inspect_spt(bad,Profile::oblivion);REQUIRE(wire);
                const auto tree=inspect_spt_tree_prefix(*wire);REQUIRE_FALSE(tree);
                CHECK(tree.error().code==InspectionErrorCode::invalid_format);
                CHECK(tree.error().offset==f.offset);
            }
        }
    }
    auto bad=bytes;
    // Exchange equal-size float fields within the initial settings.
    const auto& a=original->fields[2];const auto& b=original->fields[4];
    patch32(bad,a.offset,b.tag);patch32(bad,b.offset,a.tag);
    const auto wire=inspect_spt(bad,Profile::oblivion);REQUIRE(wire);
    CHECK_FALSE(inspect_spt_tree_prefix(*wire));
}

TEST_CASE("SPT structure distinguishes unsupported tails and guards caller ranges", "[vegetation]") {
    auto bytes=structured_tree();const auto end=bytes.size();u32(bytes,99999);
    auto wire=inspect_spt(bytes,Profile::oblivion);REQUIRE(wire);
    auto tree=inspect_spt_tree_prefix(*wire);REQUIRE(tree);CHECK(tree->validated_bytes==end);
    patch32(bytes,20,99999);wire=inspect_spt(bytes,Profile::oblivion);REQUIRE(wire);
    tree=inspect_spt_tree_prefix(*wire);REQUIRE_FALSE(tree);
    CHECK(tree.error().code==InspectionErrorCode::unsupported_feature);CHECK(tree.error().offset==20);
    wire=inspect_spt(structured_tree(),Profile::oblivion);REQUIRE(wire);
    wire->fields[0].size=std::numeric_limits<std::size_t>::max();
    CHECK_FALSE(inspect_spt_tree_prefix(*wire));
    wire=inspect_spt(structured_tree(),Profile::oblivion);REQUIRE(wire);
    for(auto& f:wire->fields) if(f.tag==1014) f.value=std::monostate{};
    CHECK_FALSE(inspect_spt_tree_prefix(*wire));
}
