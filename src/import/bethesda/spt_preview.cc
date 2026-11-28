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
    tree.previewLeaves.clear();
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
    struct Level {float length, radius, first, last, frequency; std::size_t offset; SptSpline gravity, disturbance, radiusProfile, lengthProfile, angleProfile;};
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
                if(f.tag==6000)level.disturbance=*curve;
                if(f.tag==6001)level.gravity=*curve;
                if(f.tag==6006)level.radiusProfile=*curve;
                if(f.tag==6004){level.length=std::clamp(mean,0.f,10.f);level.lengthProfile=*curve;}
                if(f.tag==6005)level.radius=std::clamp(mean,0.f,1.f);
                if(f.tag==6007)level.angleProfile=*curve;
            }
            if(f.tag==6010)level.first=std::clamp(std::get<float>(f.value),0.f,1.f);
            if(f.tag==6011)level.last=std::clamp(std::get<float>(f.value),level.first,1.f);
            if(f.tag==6012)level.frequency=std::clamp(std::get<float>(f.value),0.f,512.f);
        }
        levels.push_back(level);
    }
    // Bounded exploratory topology. Xorshift/placement/scale are not SpeedTree parity.
    std::uint32_t rng=tree.seed?tree.seed:17;
    const auto random=[&](){rng^=rng<<13;rng^=rng>>17;rng^=rng<<5;return float(rng&65535)/65535.f;};
    const float height=tree.billboardHeight;
    // Experimental control-polygon sampling, not legacy Bezier evaluation.
    const auto profile=[](const SptSpline& curve,float t) {
        for(std::size_t i=1;i<curve.points.size();++i) {
            const auto& a=curve.points[i-1].position;const auto& b=curve.points[i].position;
            if(t<=b[0].value) {
                const float u=std::clamp((t-a[0].value)/std::max(b[0].value-a[0].value,0.00001f),0.f,1.f);
                return std::clamp(a[1].value,-2.f,2.f)*(1-u)+std::clamp(b[1].value,-2.f,2.f)*u;
            }
        }
        return std::clamp(curve.points.back().position[1].value,-2.f,2.f);
    };
    // Experimental header-range remapping; no original evaluator/RNG claim.
    const auto rangedProfile=[&](const SptSpline& curve,float t,float low,float high) {
        const float weight=std::clamp(profile(curve,t),0.f,1.f);
        const double value=double(curve.header_parameters[0].value)*(1.0-double(weight))+
                           double(curve.header_parameters[1].value)*double(weight);
        return float(std::clamp(value,double(low),double(high)));
    };
    const auto shape=[&](SptPreviewBranch& branch,const Level& level,bool trunk) {
        const auto delta=std::array<float,3>{branch.end[0]-branch.start[0],branch.end[1]-branch.start[1],branch.end[2]-branch.start[2]};
        const float length=std::sqrt(delta[0]*delta[0]+delta[1]*delta[1]+delta[2]*delta[2]);
        const float phase=random()*6.283185307f;
        const float disturbance=std::clamp(std::abs(level.disturbance.header_parameters[2].value),0.f,100.f)/100.f;
        const float bend=(trunk?0.025f:0.30f)*(0.5f+disturbance);
        for(std::size_t i=0;i<5;++i) {
            const float t=float(i)*0.25f;
            const float bow=(trunk?std::sin(t*3.141592654f):t*t)*bend*length*
                (0.5f+0.5f*profile(level.disturbance,t));
            const float direction=phase+(trunk?0.f:profile(level.disturbance,t)*1.2f);
            for(int k=0;k<3;++k)branch.path[i][k]=branch.start[k]+delta[k]*t;
            branch.path[i][0]+=std::cos(direction)*bow;
            branch.path[i][1]+=std::sin(direction)*bow;
            if(!trunk)branch.path[i][2]-=length*0.35f*rangedProfile(level.gravity,t,-1.f,1.f)*t*t;
            branch.radii[i]=branch.radius*std::clamp(profile(level.radiusProfile,t),0.08f,1.f);
        }
        branch.start=branch.path.front();branch.end=branch.path.back();
    };
    const auto along=[](const SptPreviewBranch& branch,float t) {
        const float f=std::clamp(t,0.f,1.f)*4;
        const auto i=std::min(std::size_t(f),std::size_t(3));const float u=f-float(i);
        std::array<float,3> p{};
        for(int k=0;k<3;++k)p[k]=branch.path[i][k]*(1-u)+branch.path[i+1][k]*u;
        return p;
    };
    std::vector<SptPreviewBranch> branches;
    std::vector<std::size_t> branchLevels{0};
    const float lengthScale=height*0.65f/std::max({levels[0].length,levels[1].length,0.01f});
    branches.push_back({{0,0,0},{0,0,lengthScale*levels[0].length},
        height*std::clamp(levels[0].radius/std::max(levels[0].length,0.01f),0.008f,0.025f),levels[0].offset});
    shape(branches.back(),levels[0],true);
    std::size_t begin=0,end=1;
    for(std::size_t depth=1;depth+1<levels.size() && branches.size()<64;++depth) {
        const auto& parent=levels[depth-1];const auto& current=levels[depth];
        const auto nextBegin=branches.size();
        const unsigned children=static_cast<unsigned>(std::min(parent.frequency,depth==1?16.f:8.f));
        // Reserve slots for every remaining decoded woody level. Five-level
        // trees previously exhausted the budget before their terminal twigs.
        const std::size_t parentCount=end-begin;
        const std::size_t remainingLevels=levels.size()-1-depth;
        const std::size_t available=(64-branches.size())/remainingLevels;
        const float phase=random()*6.283185307f;
        for(unsigned c=0;c<children && branches.size()<64;++c) {
            for(std::size_t p=begin;p<end && branches.size()<64;++p) {
                const auto quota=std::min<std::size_t>(children,available/parentCount+
                    ((p-begin)<available%parentCount?1:0));
                if(c>=quota)continue;
                const auto stem=branches[p];
                // Distribute the capped quota over the complete authored window.
                const float t=parent.first+(parent.last-parent.first)*(float(c)+0.5f)/float(quota);
                const auto a=along(stem,t);
                const float azimuth=phase+float(c)*2.39996323f+float(p)*1.618034f+(random()-0.5f)*0.5f;
                const float angle=std::clamp(std::abs(rangedProfile(current.angleProfile,t,-135.f,135.f)),5.f,125.f)*0.017453293f;
                // Preview mapping only: interpolate the retained header range with
                // the linear control polygon at the parent attachment position.
                const float authoredLength=rangedProfile(current.lengthProfile,t,0.f,10.f);
                const float length=std::min(height*0.55f,lengthScale*authoredLength);
                // Build a local frame from the sampled parent tangent. Angular
                // conventions remain preview policy, not original runtime parity.
                const auto before=along(stem,std::max(0.f,t-0.02f));
                const auto after=along(stem,std::min(1.f,t+0.02f));
                std::array<float,3> axis{after[0]-before[0],after[1]-before[1],after[2]-before[2]};
                const float axisLength=std::hypot(axis[0],axis[1],axis[2]);
                if(axisLength>0.00001f)for(auto& v:axis)v/=axisLength;
                else axis={0,0,1};
                const float horizontal=std::hypot(axis[0],axis[1]);
                const std::array<float,3> side=horizontal>0.00001f?
                    std::array<float,3>{-axis[1]/horizontal,axis[0]/horizontal,0}:
                    std::array<float,3>{1,0,0};
                const std::array<float,3> up{axis[1]*side[2]-axis[2]*side[1],
                    axis[2]*side[0]-axis[0]*side[2],axis[0]*side[1]-axis[1]*side[0]};
                std::array<float,3>b{};
                for(int k=0;k<3;++k)b[k]=a[k]+length*(axis[k]*std::cos(angle)+
                    (side[k]*std::cos(azimuth)+up[k]*std::sin(azimuth))*std::sin(angle));
                const float radius=std::min(stem.radius*0.3f,length*std::clamp(current.radius/std::max(current.length,0.01f),0.005f,0.025f));
                branches.push_back({a,b,radius,current.offset});
                branchLevels.push_back(depth);
                shape(branches.back(),current,false);
            }
        }
        begin=nextBegin;end=branches.size();
    }
    float top=height*0.9f, radial=tree.billboardWidth*0.42f;
    for(const auto& branch:branches) {
        for(const auto& p:branch.path) {
            top=std::max(top,p[2]);
            radial=std::max(radial,std::hypot(p[0],p[1]));
        }
    }
    const float zScale=height*0.9f/top;
    const float xyScale=tree.billboardWidth*0.42f/radial;
    for(auto& branch:branches) {
        for(auto& p:branch.path) {
            p[0]*=xyScale;p[1]*=xyScale;p[2]*=zScale;
        }
        branch.start=branch.path.front();branch.end=branch.path.back();
        branch.radius*=std::min(xyScale,zScale);
        for(auto& radius:branch.radii)radius*=std::min(xyScale,zScale);
    }
    // Leaf sizes come from each decoded map; atlas mapping is still approximate.
    struct Map {float width,height;std::size_t offset;};
    std::vector<Map> maps;
    for(const auto& range:hierarchy->leaf_maps) {
        for(std::size_t i=range.first_field;i<range.first_field+range.field_count;++i) {
            const auto& f=wire->fields[i];
            if(f.tag==4005) {
                const auto& v=std::get<std::vector<float>>(f.value);
                if(v[0]>0 && v[1]>0)maps.push_back({height*std::clamp(v[0],0.04f,0.18f),
                    height*std::clamp(v[1],0.04f,0.14f),f.offset});
            }
        }
    }
    std::vector<SptPreviewLeaf> leaves;
    if(!maps.empty()) {
        const auto& leafParent=levels[levels.size()-2];
        // Allocate coverage by actual path length, rather than giving a tiny
        // twig the same quota as a long scaffold. Placement still uses source
        // windows; remapping and terminal-level roles remain preview policies.
        struct Coverage {float first,last;unsigned request;};
        std::vector<Coverage> coverage(branches.size());
        unsigned requested=0;
        float meanMapHeight=0.f;
        for(const auto& map:maps)meanMapHeight+=map.height/float(maps.size());
        for(std::size_t i=0;i<branches.size();++i) {
            const auto& level=levels[branchLevels[i]];
            auto& site=coverage[i];
            site.first=level.first;site.last=level.last;
            const bool terminal=branchLevels[i]==levels.size()-2;
            if(!terminal)site.first+=(site.last-site.first)*0.45f;
            // Leave the main woody leader bare when it has supporting branches.
            if((i==0 && branches.size()>1) || leafParent.frequency<=0.f || level.frequency<=0.f)continue;
            float pathLength=0.f;
            for(std::size_t k=1;k<branches[i].path.size();++k) {
                const auto& a=branches[i].path[k-1];const auto& b=branches[i].path[k];
                pathLength+=std::hypot(b[0]-a[0],b[1]-a[1],b[2]-a[2]);
            }
            const float density=std::clamp(std::sqrt(leafParent.frequency)*0.65f,1.f,8.f);
            site.request=static_cast<unsigned>(std::clamp(
                (1.f+pathLength*(site.last-site.first)/std::max(meanMapHeight,0.001f))*density,4.f,32.f));
            requested+=site.request;
        }
        // Bounded near-canopy coverage; decoded windows and map sizes remain intact.
        const unsigned budget=std::min(requested,512u);
        unsigned accumulated=0,assigned=0;
        for(std::size_t i=0;i<branches.size() && requested>0;++i) {
            const auto& site=coverage[i];
            accumulated+=site.request;
            const unsigned next=budget*accumulated/requested;
            const unsigned clusters=next-assigned;assigned=next;
            for(unsigned c=0;c<clusters;++c) {
                const float t=site.first+(site.last-site.first)*(float(c)+0.5f)/float(clusters);
                const auto& map=maps[(i+c)%maps.size()];
                auto p=along(branches[i],t);
                const float azimuth=float(c)*2.39996323f+float(i)*1.618034f;
                // The decoded last-level length profile controls a bounded
                // twig envelope, not an invented fixed-size spherical crown.
                const float spread=std::min(height*0.08f,
                    lengthScale*rangedProfile(levels.back().lengthProfile,t,0.f,10.f));
                // Keep the cluster near its supporting wood; individual cards
                // fan out in its tangent frame when converted to scene geometry.
                p[0]+=std::cos(azimuth)*spread*0.35f;
                p[1]+=std::sin(azimuth)*spread*0.35f;
                p[2]+=(random()-0.5f)*spread*0.25f;
                const auto before=along(branches[i],std::max(0.f,t-0.02f));
                const auto after=along(branches[i],std::min(1.f,t+0.02f));
                std::array<float,3> tangent{after[0]-before[0],after[1]-before[1],after[2]-before[2]};
                const float magnitude=std::hypot(tangent[0],tangent[1],tangent[2]);
                if(magnitude>0.00001f)for(auto& v:tangent)v/=magnitude;
                else tangent={0,0,1};
                leaves.push_back({p,map.width,map.height,map.offset,tangent,spread,levels.back().offset});
            }
        }
    }
    tree.previewLeaves=std::move(leaves);
    tree.previewBranches=std::move(branches);
    error.clear();return true;
}
}
