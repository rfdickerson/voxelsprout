#include "import/bethesda/character_builder.h"

#include <cassert>
#include <cmath>
#include <iostream>

namespace {
void checkRig(bool parentAnimated, float parentKeyHeight, float childBindHeight) {
    using namespace odai::importer::bethesda;
    odai::anim::Skeleton skeleton;
    odai::anim::Bone parent;
    parent.name = "Bip01";
    parent.localTranslation = {0, 67.414f, 0};
    skeleton.bones.push_back(parent);
    odai::anim::Bone child;
    child.name = "Bip01 NonAccum";
    child.parentIndex = 0;
    child.localTranslation = {2, childBindHeight, -3};
    skeleton.bones.push_back(child);

    KfAnimation source;
    source.stopTime = 1;
    if (parentAnimated) {
        KfBoneTrack root;
        root.nodeName = parent.name;
        root.translationKeys = {{0, {0, 0, parentKeyHeight}}, {1, {10, 0, parentKeyHeight + 1}}};
        source.tracks.push_back(root);
    }
    KfBoneTrack motion;
    motion.nodeName = child.name;
    // Input is Z-up. Keep a two-unit vertical bob while removing horizontal
    // root displacement, regardless of which bone carries initial body height.
    motion.translationKeys = {{0, {5, 7, 67.414f}}, {1, {15, 17, 69.414f}}};
    source.tracks.push_back(motion);
    odai::anim::AnimationClip clip;
    FalloutAnimationStats stats;
    assert(buildFalloutAnimationClip(source, skeleton, clip, stats));
    const auto& keys = clip.tracks.back().translationKeys;
    const float parentY = parentAnimated ? clip.tracks.front().translationKeys.front().value.y : 67.414f;
    assert(std::abs(parentY + keys[0].value.y - (67.414f + childBindHeight)) < 0.0001f);
    assert(std::abs(keys[1].value.y - keys[0].value.y - 2.f) < 0.0001f);
    for (const auto& key : keys) {
        assert(key.value.x == 2 && key.value.z == -3);
    }
    if (parentAnimated) {
        // Preserve locomotion/root bob for its separate consumer.
        const auto& last = clip.tracks.front().translationKeys.back().value;
        assert(last.x == 10 && last.y == parentKeyHeight + 1);
    }
}
}

int main() {
    checkRig(true, 0, 0);          // Oblivion: height transferred to NonAccum.
    checkRig(false, 0, 0);         // Fallout-style unanimated parent at bind height.
    checkRig(true, 67.414f, 0);    // Explicit parent key retaining bind height.
    checkRig(true, 20, 4);         // Partial parent offset and nonzero child bind.
    std::cout << "Animation root-height regressions passed\n";
}
