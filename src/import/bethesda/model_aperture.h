#pragma once

#include <array>
#include <cmath>
#include <stdexcept>
#include <vector>
#include "import/bethesda/nif_scene.h"

namespace odai::importer::bethesda {

// Explicit model-space opening: min XYZ, max XYZ. This is a content policy,
// applied before render packing and fallback collision generation.
using ModelAperture = std::array<float, 6>;

inline void cutModelAperture(NifShape& shape, const ModelAperture& box) {
    for (int axis = 0; axis < 3; ++axis)
        if (!std::isfinite(box[axis]) || !std::isfinite(box[axis+3]) || box[axis] >= box[axis+3])
            throw std::invalid_argument("invalid model aperture bounds");
    if (!shape.animationNodeName.empty() || !shape.windWeights.empty() || !shape.windPhases.empty())
        throw std::invalid_argument("model apertures require static geometry");
    // Interpolate every authored stream at a cut edge; material state stays
    // on the shape. Empty streams remain empty.
    struct Vertex { std::array<float, 12> value{}; };
    const auto read = [&](std::uint32_t index) {
        Vertex v;
        const auto copy = [&](const std::vector<float>& stream, int width, int offset) {
            if (stream.empty()) return;
            for (int k=0;k<width;++k) v.value[offset+k]=stream.at(index*width+k);
        };
        copy(shape.positions,3,0); copy(shape.normals,3,3);
        copy(shape.uvs,2,6); copy(shape.colors,4,8);
        return v;
    };
    const bool normals=!shape.normals.empty(), uvs=!shape.uvs.empty(), colors=!shape.colors.empty();
    std::vector<float> positionsOut,normalsOut,uvsOut,colorsOut;
    std::vector<std::uint32_t> indicesOut;
    const auto emit = [&](const std::vector<Vertex>& polygon) {
        if (polygon.size()<3) return;
        for (std::size_t i=1;i+1<polygon.size();++i) {
            const Vertex vertices[3]={polygon[0],polygon[i],polygon[i+1]};
            const auto& a=vertices[0].value; const auto& b=vertices[1].value; const auto& c=vertices[2].value;
            const float x=(b[1]-a[1])*(c[2]-a[2])-(b[2]-a[2])*(c[1]-a[1]);
            const float y=(b[2]-a[2])*(c[0]-a[0])-(b[0]-a[0])*(c[2]-a[2]);
            const float z=(b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0]);
            if (x*x+y*y+z*z<=1e-12f) continue;
            for (const auto& v:vertices) {
                indicesOut.push_back(static_cast<std::uint32_t>(positionsOut.size()/3));
                positionsOut.insert(positionsOut.end(),v.value.begin(),v.value.begin()+3);
                if(normals) normalsOut.insert(normalsOut.end(),v.value.begin()+3,v.value.begin()+6);
                if(uvs) uvsOut.insert(uvsOut.end(),v.value.begin()+6,v.value.begin()+8);
                if(colors) colorsOut.insert(colorsOut.end(),v.value.begin()+8,v.value.end());
            }
        }
    };
    for(std::size_t i=0;i+2<shape.triangleIndices.size();i+=3) {
        std::vector<Vertex> remaining={read(shape.triangleIndices[i]),read(shape.triangleIndices[i+1]),read(shape.triangleIndices[i+2])};
        // Partition by the six box planes. Emit the portion outside each
        // plane; only its inside remainder advances to the next plane. Thus
        // pieces do not overlap and the final inside polygon is discarded.
        for(int plane=0;plane<6 && !remaining.empty();++plane) {
            const int axis=plane%3;
            const float bound=box[plane];
            const auto distance=[&](const Vertex& v){return plane<3?v.value[axis]-bound:bound-v.value[axis];};
            std::vector<Vertex> inside,outside;
            Vertex previous=remaining.back(); float dp=distance(previous);
            for(const Vertex& current:remaining) {
                const float dc=distance(current);
                if((dp<0)!=(dc<0)) {
                    const float t=dp/(dp-dc); Vertex edge;
                    for(int k=0;k<12;++k) edge.value[k]=previous.value[k]+t*(current.value[k]-previous.value[k]);
                    inside.push_back(edge); outside.push_back(edge);
                }
                (dc>=0?inside:outside).push_back(current);
                previous=current; dp=dc;
            }
            emit(outside); remaining=std::move(inside);
        }
    }
    shape.positions=std::move(positionsOut); shape.normals=std::move(normalsOut);
    shape.uvs=std::move(uvsOut); shape.colors=std::move(colorsOut);
    shape.triangleIndices=std::move(indicesOut);
}

} // namespace odai::importer::bethesda
