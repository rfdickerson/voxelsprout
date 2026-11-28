#include "import/bethesda/spt_scene.h"
#include <aether/formats/spt.hpp>
#include <algorithm>
#include <cmath>
#include <span>

namespace odai::importer::bethesda {
bool prepareOblivionSptPreview(const std::vector<std::uint8_t>& bytes,
    OblivionSptTree& tree, std::string& error) {
    using namespace aether::formats;
    tree.previewBranches.clear();
    const auto wire = inspect_spt(std::as_bytes(std::span(bytes)), Profile::oblivion);
    if (!wire || wire->unsupported) { error="experimental SPT preview requires complete wire coverage"; return false; }
    const auto hierarchy=inspect_spt_tree_prefix(*wire);
    if (!hierarchy || hierarchy->levels.size()<2 || hierarchy->levels.size()>8) {
        error="experimental SPT preview requires 2..8 validated levels";return false;
    }
    if (!(std::isfinite(tree.billboardHeight) && tree.billboardHeight>0 && tree.billboardHeight<=100000 &&
          std::isfinite(tree.billboardWidth) && tree.billboardWidth>0 && tree.billboardWidth<=100000)) {
        error="experimental SPT preview bounds outside supported range";return false;
    }
    struct Level {float length, radius, angle, first, last, frequency; std::size_t offset;};
    std::vector<Level> levels;
    for(const auto& range:hierarchy->levels) {
        Level level{};level.offset=range.offset;
        for(std::size_t i=range.first_field;i<range.first_field+range.field_count;++i) {
            const auto& f=wire->fields[i];
            if((f.tag>=6000 && f.tag<=6007)||f.tag==6017) {
                const auto curve=decode_spt_spline(f);
                if(!curve){error="experimental SPT preview encountered an uninterpreted spline";return false;}
                // Deliberate preview policy: header midpoint, NOT original spline evaluation.
                const float mean=curve->header_parameters[0].value*0.5f+curve->header_parameters[1].value*0.5f;
                if(f.tag==6004)level.length=std::clamp(mean,0.f,10.f);
                if(f.tag==6005)level.radius=std::clamp(mean,0.f,1.f);
                if(f.tag==6007)level.angle=std::clamp(mean,-90.f,90.f);
            }
            if(f.tag==6010)level.first=std::clamp(std::get<float>(f.value),0.f,1.f);
            if(f.tag==6011)level.last=std::clamp(std::get<float>(f.value),level.first,1.f);
            if(f.tag==6012)level.frequency=std::clamp(std::get<float>(f.value),0.f,8.f);
        }
        levels.push_back(level);
    }
    // Bounded exploratory topology. Xorshift/placement/scale are not SpeedTree parity.
    std::uint32_t rng=tree.seed?tree.seed:17;
    const auto random=[&](){rng^=rng<<13;rng^=rng>>17;rng^=rng<<5;return float(rng&65535)/65535.f;};
    const float height=tree.billboardHeight;
    std::vector<SptPreviewBranch> branches;
    branches.push_back({{0,0,0},{0,0,height*0.65f},
        height*std::clamp(levels[0].radius/std::max(levels[0].length,0.01f),0.008f,0.025f),levels[0].offset});
    std::size_t begin=0,end=1;
    for(std::size_t depth=1;depth+1<levels.size() && branches.size()<64;++depth) {
        const auto& parent=levels[depth-1];const auto& current=levels[depth];
        const auto nextBegin=branches.size();
        const unsigned children=static_cast<unsigned>(parent.frequency);
        for(std::size_t p=begin;p<end && branches.size()<64;++p) {
            const auto stem=branches[p];
            for(unsigned c=0;c<children && branches.size()<64;++c) {
                const float t=parent.first+(parent.last-parent.first)*(float(c)+0.5f)/float(children);
                std::array<float,3> a{};
                for(int k=0;k<3;++k)a[k]=stem.start[k]+(stem.end[k]-stem.start[k])*t;
                const float azimuth=random()*6.283185307f;
                const float angle=std::clamp(std::abs(current.angle),20.f,80.f)*0.017453293f;
                const float length=height*std::clamp(current.length/std::max(levels[0].length,0.01f)*0.22f,0.025f,0.35f)/float(depth);
                std::array<float,3>b{a[0]+std::cos(azimuth)*std::sin(angle)*length,
                    a[1]+std::sin(azimuth)*std::sin(angle)*length,a[2]+std::cos(angle)*length};
                const float radius=std::min(stem.radius*0.3f,length*std::clamp(current.radius/std::max(current.length,0.01f),0.005f,0.025f));
                branches.push_back({a,b,radius,current.offset});
            }
        }
        begin=nextBegin;end=branches.size();
    }
    float top=height*0.9f, radial=tree.billboardWidth*0.42f;
    for(const auto& branch:branches) {
        top=std::max(top,branch.end[2]);
        radial=std::max(radial,std::hypot(branch.end[0],branch.end[1]));
    }
    const float zScale=height*0.9f/top;
    const float xyScale=tree.billboardWidth*0.42f/radial;
    for(auto& branch:branches) {
        for(auto* p:{&branch.start,&branch.end}) {
            (*p)[0]*=xyScale;(*p)[1]*=xyScale;(*p)[2]*=zScale;
        }
        branch.radius*=std::min(xyScale,zScale);
    }
    tree.previewBranches=std::move(branches);
    error.clear();return true;
}
}
