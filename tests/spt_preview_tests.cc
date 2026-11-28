#include "import/bethesda/spt_scene.h"
#include <bit>
#include <cassert>
#include <cmath>
#include <iostream>
#include <limits>
using namespace odai::importer::bethesda;
namespace {
using Bytes=std::vector<std::uint8_t>;
void u32(Bytes& b,std::uint32_t v){for(int i=0;i<4;++i)b.push_back(std::uint8_t(v>>(8*i)));}
void real(Bytes& b,float v){u32(b,std::bit_cast<std::uint32_t>(v));}
Bytes fixture(float disturbance=0.f,float leafWidth=0.12f,float leafFrequency=100.f){
    Bytes b;u32(b,1000);u32(b,12);
    const std::string magic="__IdvSpt_02_";b.insert(b.end(),magic.begin(),magic.end());
    const auto marker=[&](unsigned t){u32(b,t);};
    const auto scalar=[&](unsigned t,float v=0.5f){u32(b,t);real(b,v);};
    const auto integer=[&](unsigned t,unsigned v){u32(b,t);u32(b,v);};
    const auto byte=[&](unsigned t){u32(b,t);b.push_back(0);};
    const auto vector=[&](unsigned t){u32(b,t);real(b,0);real(b,0);real(b,0);};
    const auto text=[&](unsigned t,const std::string& s){u32(b,t);u32(b,unsigned(s.size()));b.insert(b.end(),s.begin(),s.end());};
    marker(1002);text(2000,"bark.tga");scalar(2001);byte(2002);scalar(2003);
    integer(2005,17);scalar(2006);scalar(2007);integer(1014,4);
    for(int l=0;l<4;++l){
        marker(1016);
        for(unsigned t=6000;t<=6007;++t)text(t,"BezierSpline 0.2 0.4 "+std::to_string(t==6000?disturbance:0.f)+" { 2 0 1 1 0 0.2 1 0 1 0 0.2 }");
        integer(6008,6);integer(6009,4);scalar(6010,0.2f);scalar(6011,1);scalar(6012,l==2?leafFrequency:100.f);
        scalar(6013);scalar(6014);byte(6015);byte(6016);
        text(6017,"BezierSpline 0 1 0 { 2 0 1 1 0 0.2 1 0 1 0 0.2 }");marker(1017);
    }
    marker(1015);marker(1003);marker(1004);
    scalar(3000);integer(3001,0);scalar(3002);byte(3003);scalar(3004);byte(3009);
    scalar(3010);scalar(3005);byte(3006);scalar(3007);integer(3008,0);
    marker(1009);integer(1006,1);marker(1007);byte(4000);vector(4001);
    scalar(4002);text(4003,"leaf.tga");vector(4004);
    marker(4005);real(b,leafWidth);real(b,0.08f);real(b,0);
    vector(4006);scalar(4007);marker(1008);marker(1010);marker(1005);marker(1011);
    for(unsigned t=5000;t<=5004;++t)vector(t);
    scalar(5005);byte(5006);marker(1012);marker(1001);return b;
}
}
int main(){
    auto bytes=fixture();const auto original=bytes;
    OblivionSptTree tree;tree.billboardHeight=500;tree.billboardWidth=300;
    tree.barkTexturePath="bark.dds";tree.leafTexturePath="leaves.dds";tree.billboardTexturePath="billboard.dds";
    std::string error;assert(prepareOblivionSptPreview(bytes,tree,error));
    assert(bytes==original && tree.previewBranches.size()==64);
    const auto branches=tree.previewBranches;
    const auto leaves=tree.previewLeaves;
    assert(prepareOblivionSptPreview(bytes,tree,error));
    assert(leaves.size()==tree.previewLeaves.size());
    for(std::size_t i=0;i<leaves.size();++i) {
        assert(leaves[i].center==tree.previewLeaves[i].center);
        assert(leaves[i].sourceMapOffset==tree.previewLeaves[i].sourceMapOffset);
        assert(leaves[i].sourceLeafLevelOffset==tree.previewLeaves[i].sourceLeafLevelOffset);
    }
    for(std::size_t i=0;i<branches.size();++i){
        assert(branches[i].start==tree.previewBranches[i].start);
        assert(branches[i].end==tree.previewBranches[i].end);
        assert(branches[i].path==tree.previewBranches[i].path);
        assert(branches[i].sourceLevelOffset>20);
    }
    for(unsigned seed=1;seed<=32;++seed){
        tree.seed=seed;assert(prepareOblivionSptPreview(bytes,tree,error));
        for(const auto& branch:tree.previewBranches) {
            assert(branch.end[2]<=tree.billboardHeight*0.901f);
            assert(std::hypot(branch.end[0],branch.end[1])<=tree.billboardWidth*0.421f);
            assert(branch.radius>0 && std::isfinite(branch.radius));
        }
        NifModel model;assert(buildOblivionSptModel(tree,model,error));assert(model.shapes.size()==4);
        assert(model.collisionTriangles.empty());
        assert(model.shapes[0].triangleIndices.size()/3==64*48);
        assert(tree.previewLeaves.size()==512);
        assert(model.shapes[1].triangleIndices.size()/3==512*6);
        for(const auto& leaf:tree.previewLeaves) {
            assert(leaf.sourceMapOffset>20 && leaf.width>0 && leaf.height>0);
            for(float p:leaf.center)assert(std::isfinite(p));
        }
        for(const auto& shape:model.shapes){
            for(float p:shape.positions)assert(std::isfinite(p));
            for(auto index:shape.triangleIndices)assert(index<shape.positions.size()/3);
        }
    }
    tree.seed=17;assert(prepareOblivionSptPreview(fixture(),tree,error));
    const auto calm=tree.previewBranches;
    assert(prepareOblivionSptPreview(fixture(100.f,0.2f),tree,error));
    assert(tree.previewBranches[0].path[2]!=calm[0].path[2]);
    assert(std::abs(tree.previewLeaves[0].width-90.f)<0.001f);
    const auto& curved=tree.previewBranches[0];
    float deviation=0;
    for(int k=0;k<3;++k)deviation+=std::abs(curved.path[2][k]-(curved.start[k]+curved.end[k])*0.5f);
    assert(deviation>0.01f);
    assert(curved.radii.front()>curved.radii.back());
    assert(prepareOblivionSptPreview(fixture(0.f,0.12f,0.f),tree,error));
    assert(tree.previewLeaves.empty() && tree.previewBranches.size()==64);
    bytes.pop_back();assert(!prepareOblivionSptPreview(bytes,tree,error));assert(tree.previewBranches.empty());
    tree.billboardHeight=std::numeric_limits<float>::infinity();
    assert(!prepareOblivionSptPreview(original,tree,error));
    std::cout<<"SPT experimental mesh bounds, provenance, determinism and malformed input passed\n";
}
