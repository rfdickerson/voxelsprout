#include "render/foliage_lighting_policy.h"
#include "core/publication_budget.h"
#include "render/imported_scene_upload.h"
#include "render/imported_scene_preparation.h"
#include "render/imported_gi.h"
#include "render/imported_gi_occupancy.h"
#include "render/present_completion_queue.h"
#include "render/present_timing_budget.h"
#include "render/present_feedback_controller.h"
#include "render/swapchain_policy.h"
#include "render/weather_wind_policy.h"
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <limits>

#include "render/backend/vulkan/frame_math.h"
#include "render/renderer_types.h"
#include "render/water_depth_policy.h"
#include "render/quality_presets.h"
#include "render/image_space_contrast.h"

namespace {

void expect(bool value, const char* message) {
    if (!value) {
        std::cerr << "FAIL: " << message << '\n';
        std::exit(1);
    }
}

}  // namespace

struct UploadTestClock {
    using duration = std::chrono::nanoseconds;
    using time_point = std::chrono::time_point<UploadTestClock>;
    static inline time_point time{};
    static time_point now() { return time; }
};

odai::render::ImportedSceneUpload syntheticUpload(unsigned& committed, unsigned& live) {
    struct Guard { unsigned& live; Guard(unsigned& n) : live(n) { ++live; } ~Guard() { --live; } } guard(live);
    for (unsigned part = 0; part < 13; ++part) {
        UploadTestClock::time += std::chrono::microseconds(200);
        co_yield odai::render::ImportedUploadStage::Geometry;
    }
    ++committed;
    co_return true;
}

void testSharedUploadContinuations() {
    using namespace std::chrono_literals;
    using Budget = odai::core::BasicPublicationBudget<UploadTestClock>;
    using Stage = odai::core::PublicationStage;
    unsigned committed = 0, live = 0;
    Budget budget;
    budget.beginFrame();
    {
        Budget::Slice arena(&budget, Stage::CellArena);
        UploadTestClock::time += 300us;
    }
    expect(budget.stats().sliceOverruns == 1 && budget.stats().largestStage == Stage::CellArena &&
           budget.stats().largestSliceMs == 0.3 &&
           std::string_view(odai::core::publicationStageName(Stage::CellArena)) == "cell_arena",
           "arena allocation overruns remain measured under their own stage");
    budget.endFrame();
    auto cell = syntheticUpload(committed, live);
    unsigned actorParts = 0, retirements = 0, frames = 0;
    while ((!cell.done() || actorParts < 13) && frames < 30) {
        ++frames;
        budget.beginFrame();
        { Budget::Slice retirement(&budget, Stage::Retirement); ++retirements; UploadTestClock::time += 200us; }
        { Budget::Slice actor(&budget, Stage::ActorTextures); if (actorParts < 13) { ++actorParts; UploadTestClock::time += 200us; } }
        while (!cell.done()) {
            Budget::Slice slice(&budget, Stage::Cell);
            if (!slice) break;
            cell.advance();
        }
        expect(budget.stats().consumedMs <= 1.0, "cell/actor/retirement share one clock allowance");
        budget.endFrame();
    }
    expect(frames > 1 && frames < 30 && committed == 1 && live == 0 && actorParts == 13 && retirements == frames,
        "oversized concurrent work terminates across frames with reserved retirement progress");
    for (unsigned cancel = 1; cancel <= 13; ++cancel) {
        auto upload = syntheticUpload(committed, live);
        for (unsigned part = 0; part < cancel; ++part) upload.advance();
        auto moved = std::move(upload);
        expect(upload.done() && live == 1, "moving continuation transfers guards without releasing them");
        moved.reset();
        expect(committed == 1 && live == 0, "cancellation at every cursor releases private resources without commit");
    }
}

int main() {
    {
        using namespace odai::render;
        expect(std::abs(foliageDirectLobe(1)-0.65f)<1e-6f, "front leaf scattering is bounded");
        expect(std::abs(foliageDirectLobe(-1)-0.45f)<1e-6f, "back transmission is weaker than front reflection");
        expect(std::abs(foliageDirectLobe(0)-0.08f)<1e-6f, "edge-on leaf does not receive a large constant sun fill");
        for(float cosine : {-1.f,-.5f,0.f,.5f,1.f}) {
            expect(importedSunNeedsShadow(cosine,true,false,false), "all foliage direct light must query occlusion");
            expect(foliageDirectLobe(cosine)>=0 && foliageDirectLobe(cosine)<=.65f, "foliage lobe stays in its energy range");
        }
        for(float ao : {0.f, .25f, .5f, .75f, 1.f}) {
            expect(importedAmbientOcclusion(ao,false)==ao, "opaque AO remains unchanged");
            expect(importedAmbientOcclusion(ao,true)>=ao, "porous foliage does not acquire solid-wall AO");
            expect(importedAmbientOcclusion(ao,true)<=1.f, "foliage AO never adds illumination");
        }
        expect(importedAmbientOcclusion(1.f,true)==1.f, "unoccluded leaves retain sky illumination");
        expect(importedAmbientOcclusion(0.f,true)<1.f, "dense foliage retains indirect occlusion");
        expect(!importedSunNeedsShadow(-1,false,false,false), "ordinary opaque backface behavior is unchanged");
        expect(importedSunNeedsShadow(-1,false,true,false), "skin still queries shadows");
        expect(importedSunNeedsShadow(-1,false,false,true), "shadow debug still queries shadows");
    }

    {
        using namespace odai::render;
        using namespace odai::importer;
        ImportedScene scene;
        scene.packedVertices.resize(3);
        scene.packedVertices[1].position[1] = 1200;
        scene.packedVertices[2].position[0] = 100;
        for (auto& v : scene.packedVertices) v.flags = kImportedSceneMaterialFlagFoliageWind;
        scene.packedIndices = {0,1,2};
        ImportedScenePackedDraw draw{}; draw.indexCount=3;
        draw.reserved[0] = kImportedSceneVegetationDraw | 1;
        expect(!computeImportedShapeBounds(scene,draw).valid, "wind trees remain excluded from static shape rejection");
        auto bounds=computeImportedShapeBounds(scene,draw,true);
        expect(bounds.valid && bounds.max[1]-bounds.min[1]==1200, "wind tree LOD retains actual rest-pose height");
        const float projected = (bounds.max[1]-bounds.min[1])*1.7f*450/2300;
        expect(projected>92, "harbor-sized nearby tree selects mesh rather than zero-height billboard");
        scene.packedVertices[1].position[1]=std::numeric_limits<float>::infinity();
        expect(!computeImportedShapeBounds(scene,draw,true).valid, "LOD bounds still reject corrupt geometry");
    }

    {
        using namespace odai::render;
        using namespace odai::importer;
        std::vector<ImportedScenePackedDraw> draws(6);
        std::vector<ImportedDrawBounds> bounds(6);
        for (int i = 0; i < 6; ++i) {
            draws[i].reserved[0] = kImportedSceneVegetationDraw | (i < 2 ? 1u : 2u);
            draws[i].reserved[1] = i < 3 ? 1u : 2u;
            bounds[i].valid = true;
            for (int axis = 0; axis < 3; ++axis) {
                bounds[i].min[axis] = 0;
                bounds[i].max[axis] = 100;
            }
        }
        // A short trunk, elevated crown, and full-height billboard. Independent
        // sizes used to select different LODs and lose the trunk at transition.
        bounds[0].max[1] = 68;
        bounds[1].min[1] = 38;
        bounds[1].max[1] = 93;
        bounds[3].max[1] = 200;
        bounds[4].valid = false;
        draws[5].reserved[0] = 0; // ordinary geometry never joins a tree
        auto grouped = importedVegetationLodBounds(draws, bounds);
        for (int i = 0; i < 3; ++i)
            expect(grouped[i].valid && grouped[i].min[1] == 0 &&
                   grouped[i].max[1] == 100,
                   "wood, leaves and billboard share one placed-tree LOD envelope");
        expect(grouped[3].max[1] == 200 && grouped[4].max[1] == 200 &&
               !grouped[5].valid, "separate trees and nonvegetation keep independent envelopes");
        draws[4].reserved[1] = 1; // group reuse must not rejoin the earlier run
        bounds[4].valid = true;
        bounds[4].max[1] = 300;
        grouped = importedVegetationLodBounds(draws, bounds);
        expect(grouped[0].max[1] == 100 && grouped[4].max[1] == 300,
               "reused group IDs in later runs do not combine unrelated trees");
    }

    {
        odai::render::PresentFeedbackClock clocks;
        expect(clocks.calibrate(10'000'000'000, 10'000'000'100, 4'000'000'000, 100'000'000'000, 100),
               "independent stage clock origins can be calibrated");
        expect(clocks.pixel(4'001'000'000) == 10'001'000'050 && clocks.ready(99'998'000'000) == 9'998'000'050,
               "render readiness and display timestamps use separate clock offsets");
        expect(clocks.pixel(0) == 0, "discarded timestamps remain unavailable after calibration");
        expect(!clocks.calibrate(0, 1'000'001, 1, 1, 1), "uncertain calibration cannot drive pacing");
        expect(clocks.ready(1) == 0, "failed calibration invalidates prior mapping");
    }
    {
        odai::render::PresentFeedbackController feedback;
        constexpr std::int64_t tick = 8'333'322;
        feedback.configure(90, tick, false);
        expect(feedback.period() == tick * 2, "90 FPS ceiling selects uniform 60 cadence on fixed 120 Hz");
        feedback.observe(1'000'000'000, 980'000'000, 989'000'000);
        const auto deadline = feedback.deadline(1'001'000'000);
        feedback.observe(999'000'000, 900'000'000, 990'000'000);
        expect(feedback.deadline(1'001'000'000) == deadline,
               "out-of-order feedback cannot move phase or inflate the work estimate");
        expect(deadline > 1'001'000'000 && deadline < 1'001'000'000 + tick * 2, "feedback selects a bounded future start");
        feedback.started(deadline);
        const auto next = feedback.deadline(deadline + 50'000);
        expect(next >= deadline + tick, "sleep overshoot does not repay pacing debt with a burst");
        feedback.observe(1'050'000'000, 0, 0);
        expect(feedback.deadline(1'049'900'000) > 0, "sub-refresh future feedback does not cause a fallback burst");
        feedback.observe(0, 0, 0);
        expect(feedback.deadline(1'400'000'000) == 0, "stale or discarded feedback cannot drive scheduling");
        feedback.configure(60, tick, false);
        expect(feedback.period() == tick * 2, "refresh rounding cannot accidentally turn 60 into 40 FPS");
        feedback.configure(90, tick, true);
        expect(feedback.period() == 11'111'112, "verified VRR permits non-integral refresh cadence");
        feedback.configure(90, std::numeric_limits<std::int64_t>::max(), false);
        expect(feedback.period() == 0, "invalid refresh metadata cannot overflow pacing arithmetic");
        feedback.reset();
        expect(feedback.deadline(1'000'000'000) == 0, "generation reset clears feedback phase");
    }

    odai::render::PresentTimingBudget timingBudget;
    for (unsigned i = 0; i < timingBudget.capacity; ++i)
        expect(timingBudget.accepted(), "timing requests reserve bounded feedback slots");
    expect(!timingBudget.canRequest() && !timingBudget.accepted(),
           "delayed feedback skips instrumentation without growing the queue");
    timingBudget.completed();
    expect(timingBudget.canRequest() && timingBudget.accepted(), "completed feedback restores a slot");
    timingBudget.reset();
    timingBudget.completed();
    expect(timingBudget.pending() == 0 && timingBudget.canRequest(),
           "swapchain reset clears requests and completion cannot underflow");

    testSharedUploadContinuations();
    {
        odai::importer::ImportedScene scene;
        scene.sourceLandscapeCellCount = 1;
        scene.packedVertices.resize(6);
        for (unsigned i = 0; i < 6; ++i) scene.packedVertices[i].position[0] = float(i);
        scene.packedIndices = {0, 1, 2, 3, 4, 5, 99, 1, 2};
        scene.packedDraws.resize(3);
        for (unsigned i = 0; i < 3; ++i) {
            scene.packedDraws[i].firstIndex = i * 3;
            scene.packedDraws[i].indexCount = 3;
        }
        scene.packedVertices[3].flags = odai::importer::kImportedSceneMaterialFlagAlphaBlend;
        auto prepared = odai::render::prepareImportedSceneGeometry(scene, false);
        expect(prepared.vertices.size() == 6 && prepared.shadowVertices.size() == 6,
            "worker allocates both GPU vertex streams");
        expect(prepared.vertices[2].position[0] == 2 && prepared.shadowVertices[2].position[0] == 2,
            "prepared main/shadow positions agree");
        expect(prepared.vertices[3].flags == scene.packedVertices[3].flags &&
            prepared.shadowVertices[3].flags == scene.packedVertices[3].flags,
            "prepared alpha-test/material flags preserved");
        expect(prepared.vertices[0].textureIndex == 0xffffffffu &&
            prepared.shadowVertices[0].textureIndex == 0xffffffffu &&
            prepared.vertices[0].lightingMaterialIndex == 0xffffffffu,
            "worker leaves device residency slots unassigned");
        expect(prepared.vertices[0].packedNormal == odai::importer::packImportedVertexNormal(scene.packedVertices[0].normal),
            "prepared packed normals match synchronous encoding");
        expect(prepared.terrainBounds.valid && prepared.terrainBounds.max[0] == 2, "prepared terrain bounds");
        expect(prepared.staticBounds.valid && prepared.staticBounds.max[0] == 5, "prepared static bounds ignore invalid indices");
        expect(prepared.drawBounds.size() == 3 && prepared.drawBounds[0].valid &&
            prepared.drawBounds[0].min[0] == 0 && prepared.drawBounds[0].max[0] == 2 &&
            prepared.drawBounds[1].min[0] == 3 && prepared.drawBounds[1].max[0] == 5,
            "worker preserves separate shape bounds within a scene page");
        expect(!prepared.drawBounds[2].valid,
            "invalid vertex index disables rejection of the entire shape");
        auto invalidScene = scene;
        invalidScene.packedVertices[1].position[0] = std::numeric_limits<float>::quiet_NaN();
        expect(!odai::render::computeImportedShapeBounds(invalidScene, invalidScene.packedDraws[0]).valid,
            "non-finite shape position disables fine rejection");
        for (const auto flag : {odai::importer::kImportedSceneMaterialFlagFoliageWind,
                               odai::importer::kImportedSceneMaterialFlagGrass}) {
            auto movingScene = scene;
            movingScene.packedVertices[1].flags |= flag;
            expect(!odai::render::computeImportedShapeBounds(movingScene, movingScene.packedDraws[0]).valid,
                "shader-deformed foliage retains conservative page visibility");
        }
        expect(prepared.triangles.size() == 1 && prepared.triangles[0].p2[0] == 2, "GI extraction excludes transparent and invalid triangles");
        scene.packedDraws.back().firstIndex = 100;
        expect(!odai::render::computeImportedShapeBounds(scene, scene.packedDraws.back()).valid,
            "out-of-range shape index range disables fine rejection");
        expect(odai::render::prepareImportedSceneGeometry(scene, false).triangles.size() == 1, "GI extraction rejects invalid draw ranges");
    }

    using namespace odai::render;
    expect(chooseSwapchainImageCount(3, 0, 3, true) == 5,
           "mailbox reserves displayed and pending images beyond GPU slots");
    expect(chooseSwapchainImageCount(3, 0, 3, false) == 3,
           "FIFO image count remains at surface minimum and GPU slot count");
    expect(chooseSwapchainImageCount(3, 4, 3, true) == 4,
           "mailbox respects finite surface maximum");
    expect(chooseSwapchainImageCount(6, 0, 3, true) == 6,
           "surface minimum above mailbox target is retained");
    expect(chooseSwapchainImageCount(2, 2, 3, true) == 2,
           "limited surfaces can expose fewer images than GPU slots");
    expect(chooseSwapchainImageCount(3, 0, 3, true, 7) == 7,
           "explicit WSI reserve does not change GPU frame slots");
    expect(chooseSwapchainImageCount(3, 6, 3, true, 7) == 6,
           "explicit image reserve respects surface maximum");
    expect(chooseSwapchainImageCount(3, 0, 3, true, 1) == 5,
           "explicit reserve cannot undercut the default safety margin");
    {
        auto triangles = std::make_shared<ImportedGiGeometry>();
        auto block = std::make_shared<std::vector<ImportedGiTriangle>>();
        ImportedGiTriangle wall;
        wall.p0[0] = 1024; wall.p0[1] = 16; wall.p0[2] = 16;
        wall.p1[0] = 1024; wall.p1[1] = 112; wall.p1[2] = 16;
        wall.p2[0] = 1024; wall.p2[1] = 16; wall.p2[2] = 112;
        wall.albedo[0] = 1;
        block->push_back(wall);
        triangles->push_back(block);
        const auto prepared = prepareImportedGiOccupancy(*triangles, {0,0,0}, 7);
        expect(prepared.chunks.size() == 8 && prepared.cellCount > 0,
               "occupancy covers resident triangles");
        expect(prepared.cellMin[0] == 31 && prepared.cellMax[0] == 32,
               "wall crossing chunk boundary occupies both chunks");
        expect(prepared.chunks[0].worldMinX == 0 && prepared.chunks[1].worldMinX == 1024,
               "chunk coordinates match sampling origin");
        const auto moved = prepareImportedGiOccupancy(*triangles, {4096,0,0}, 8);
        expect(moved.cellCount == 0 && moved.chunks.size() == 8,
               "teleport replaces occupancy with empty grid outside geometry");
        expect(prepared.chunks[0].voxels[31] == (250u | (255u << 8u)) &&
               prepared.chunks[1].voxels[0] == (250u | (255u << 8u)),
               "boundary cells retain imported red albedo and type packing");
        std::stop_source cancelled;
        cancelled.request_stop();
        expect(prepareImportedGiOccupancy(*triangles, {0,0,0}, 7,
               cancelled.get_token()).worldVersion == 0,
               "cancelled preparation cannot return a publishable partial grid");
        std::atomic<std::uint64_t> currentVersion{8};
        expect(prepareImportedGiOccupancy(*triangles, {0,0,0}, 7, {},
               &currentVersion).worldVersion == 0,
               "scene generation change cancels preparation");
        ImportedGiOccupancyWorker worker;
        worker.request(triangles, {0,0,0}, 7);
        std::optional<ImportedGiOccupancyResult> completed;
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        while (!completed && std::chrono::steady_clock::now() < deadline) {
            completed = worker.take(7);
            std::this_thread::yield();
        }
        expect(completed.has_value() && completed->cellCount == prepared.cellCount,
               "worker preserves occupancy result");
        for (std::size_t i = 0; completed && i < prepared.chunks.size(); ++i)
            expect(completed->chunks[i].voxels == prepared.chunks[i].voxels,
                   "worker preserves packed albedo and voxel indexing");
        worker.request(triangles, {0,0,0}, 9);
        // Immutable old snapshot remains valid while the owner replaces geometry.
        auto replacement = std::make_shared<ImportedGiGeometry>();
        worker.request(replacement, {4096,0,0}, 10);
        completed.reset();
        const auto replacementDeadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        while (!completed && std::chrono::steady_clock::now() < replacementDeadline) {
            completed = worker.take(10);
            std::this_thread::yield();
        }
        expect(completed && completed->worldVersion == 10 && completed->chunks.empty(),
               "superseded scene cannot publish old occupancy");
        worker.request(triangles, {0,0,0}, 10);
        worker.request(triangles, {4096,0,0}, 10);
        completed.reset();
        const auto movedDeadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        while (!completed && std::chrono::steady_clock::now() < movedDeadline) {
            completed = worker.take(10);
            std::this_thread::yield();
        }
        expect(completed && completed->origin[0] == 4096 && completed->cellCount == 0,
               "camera moves supersede work within the same scene generation");
        worker.request(triangles, {0,0,0}, 11);
        worker.stop();
        expect(!worker.take(11), "shutdown drops pending and completed jobs");
        worker.request(triangles, {0,0,0}, 12);
        completed.reset();
        const auto restartDeadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        while (!completed && std::chrono::steady_clock::now() < restartDeadline) {
            completed = worker.take(12);
            std::this_thread::yield();
        }
        expect(completed && completed->worldVersion == 12,
               "worker can restart after runtime shutdown");
    }
    {
        PresentCompletionQueue queue;
        const auto first = queue.allocateId();
        queue.accept(first);
        const auto rejected = queue.allocateId(); // never waited on
        const auto third = queue.allocateId();
        queue.accept(third);
        expect(first == 1 && rejected == 2 && third == 3, "present IDs are monotonic across rejection");
        const auto extra = queue.allocateId();
        queue.accept(extra);
        expect(!queue.canSubmit() && queue.pending() == 3 && queue.oldest() == first,
               "accepted presents are capped independently of GPU completion");
        // A timeout makes no state transition; the same target is retried.
        expect(queue.oldest() == first && !queue.canSubmit(), "timeout retains pending target");
        queue.completeThrough(first);
        expect(queue.canSubmit() && queue.pending() == 2 && queue.oldest() == third,
               "completion retires only accepted IDs through the target");
        expect(!queue.noteTimeout() && !queue.noteTimeout() && queue.noteTimeout(),
               "repeated bounded timeouts trigger presentation fallback");
        const auto fourth = queue.allocateId();
        queue.accept(fourth);
        queue.completeThrough(fourth);
        expect(queue.pending() == 0 && queue.completed() == fourth,
               "later completion retires earlier requests, including replaced images");
        queue.completeThrough(first);
        expect(queue.completed() == fourth, "older completion cannot rewind watermark");
        queue.reset();
        expect(queue.pending() == 0 && queue.completed() == 0 && queue.timeouts() == 0 &&
               queue.allocateId() == 1,
               "swapchain recreation discards IDs, timeouts and completion watermark");
    }

    {
        using namespace odai::importer;
        ImportedSceneTexture t;
        t.width = t.height = 4;
        t.format = TextureFormat::BC1;
        t.rgba8 = {0, 248, 31, 0, 0xE4, 0, 0, 0}; // red, blue, both interpolants
        ImportedScenePackedVertex v{};
        v.textureIndex = 0;
        auto sample = [&](float u) { v.uv[0] = u; return sampleImportedGiAlbedo({t}, v); };
        expect(sample(0)[0] == 1 && sample(0)[2] == 0, "GI decodes BC1 red endpoint");
        expect(sample(.25f)[2] == 1 && sample(.25f)[0] == 0, "GI decodes BC1 blue endpoint");
        expect(sample(.5f)[0] > .39f && sample(.5f)[0] < .41f,
            "GI decodes interpolated BC1 in linear light");
        expect(sample(-.75f) == sample(.25f), "GI wraps negative texture coordinates");
        for (auto format : {TextureFormat::BC2, TextureFormat::BC3}) {
            t.format = format;
            t.rgba8 = {0,0,0,0,0,0,0,0, 0,248,31,0, 0xE4,0,0,0};
            expect(sample(.25f)[2] == 1, "GI skips BC2/BC3 alpha block");
        }
        t.format = TextureFormat::RGBA8;
        t.width = t.height = 1;
        t.rgba8 = {128,64,32,255};
        expect(std::abs(sample(0)[0] - 128.f/255) < 1e-6f, "GI keeps linear RGBA linear");
        t.format = TextureFormat::RGBA8Srgb;
        expect(sample(0)[0] > .21f && sample(0)[0] < .22f, "GI decodes sRGB RGBA");
        t.rgba8.clear();
        expect(sample(0)[0] == 1, "truncated texture falls back safely");
        v.flags = kImportedSceneMaterialFlagVertexColorTint;
        v.color[0] = .25f;
        expect(sample(0)[0] == .25f, "GI honors authored vertex tint");
        const float a[3] = {0,0,0}, b[3] = {1024,0,0}, c[3] = {0,1024,0};
        expect(importedGiTriangleOverlapsCell(a,b,c,{256,256,0},16), "large wall remains solid");
        expect(!importedGiTriangleOverlapsCell(a,b,c,{900,900,0},16), "triangle AABB does not fill empty space");
        expect(!importedGiTriangleOverlapsCell(a,b,c,{256,256,33},16), "wall does not expand into adjacent air");
        expect(importedGiTriangleOverlapsCell(a,b,c,{256,256,16},16), "boundary contact conservatively blocks light");
        expect(computeVoxelGiStableOriginY(224,0,true,256) == 0, "GI anchor suppresses small camera motion");
        expect(computeVoxelGiStableOriginY(256,0,true,256) == 256, "GI anchor follows a moving camera");
        const std::array<odai::math::Vector3,9> sh{};
        const std::array<std::array<float,3>,9> oldSh{};
        const auto flags = [&](bool dirty, bool initialized, float origin, float light) {
            return computeVoxelGiFlags(sh,oldSh,{origin,0,0},{0,0,0},true,dirty,initialized,
                {0,-1,0},{0,-1,0},{light,1,1},{1,1,1},1,1,.5f,.5f,.001f,.001f,.001f);
        };
        expect(!flags(false,true,0,1).needsComputeUpdate, "stationary GI skips dispatch");
        expect(flags(true,true,0,1).needsOccupancyUpload, "residency invalidates GI occupancy");
        expect(flags(false,true,256,1).needsOccupancyUpload, "volume motion invalidates GI occupancy");
        expect(flags(false,true,0,2).needsComputeUpdate && !flags(false,true,0,2).needsOccupancyUpload,
            "lighting updates GI without voxelizing geometry again");
        expect(flags(false,false,0,1).needsOccupancyUpload, "failed occupancy upload retries");
    }
    const auto north = sampleAuthoredWeatherWind(0, 0, 0.5f, 4);
    const auto east = sampleAuthoredWeatherWind(90, 0, 1, 4);
    expect(std::abs(north[0]) < 1e-6f && north[1] == -1 && north[2] == 0.5f, "Authored north wind maps to engine -Z");
    expect(std::abs(east[0] - 1) < 1e-6f && std::abs(east[1]) < 1e-6f, "Authored east wind maps to engine +X");
    for (int t = 0; t < 1000; ++t) {
        const auto gust = sampleAuthoredWeatherWind(0, 30, 0, t);
        expect(std::abs(std::atan2(gust[0], -gust[1])) <= 0.524f && gust[2] == 0, "Gusts stay inside the authored range and calm stays calm");
    }
    CameraPose viewCamera{};
    viewCamera.yawDegrees = -37.0f;
    viewCamera.pitchDegrees = -2.0f;
    const auto originView = computeCameraView(viewCamera);
    for (const float coordinate : {13980.0f, 48800.0f, -61440.0f, 180000.0f}) {
        viewCamera.x = coordinate;
        viewCamera.y = 800.0f;
        viewCamera.z = coordinate + 0.125f;
        const auto movedView = computeCameraView(viewCamera);
        for (int row = 0; row < 3; ++row) {
            for (int column = 0; column < 3; ++column) {
                expect(movedView(row, column) == originView(row, column),
                    "world translation cannot perturb camera orientation");
            }
            expect(std::fabs(movedView(row, 0) * viewCamera.x +
                movedView(row, 1) * viewCamera.y + movedView(row, 2) * viewCamera.z +
                movedView(row, 3)) < 0.01f, "camera eye maps to view origin");
        }
    }
    expect(celestialNightVisibility(30) == 0, "white WTHR stars cannot appear in daylight");
    expect(celestialNightVisibility(0) == 0, "celestial fade begins below horizon");
    expect(celestialNightVisibility(-3) == 0.5f, "celestial twilight fade is continuous");
    expect(celestialNightVisibility(-6) == 1, "authored night stars retain full intensity");
    expect(authoredNightAmbientWeight(false, 1, -30) == 0, "other games retain night policy");
    expect(authoredNightAmbientWeight(true, 0, -30) == 0, "weather override disables authored fill");
    expect(authoredNightAmbientWeight(true, 1, 6) == 0, "daytime lighting unchanged");
    expect(authoredNightAmbientWeight(true, 1, -30) == 1, "night uses authored ambient once");
    expect(authoredNightAmbientWeight(true, 1, 3) == 0.5f, "twilight blends smoothly");
    for (float contrast : {0.5f, 1.0f, 1.45f, 4.0f}) {
        expect(imageSpaceContrast(0, contrast) == 0 && imageSpaceContrast(1, contrast) == 1,
               "contrast preserves black and white endpoints");
        expect(imageSpaceContrast(0.5f, contrast) == 0.5f, "contrast preserves pivot");
        float previous = 0;
        for (int i = 1; i < 1000; ++i) {
            const float x = i / 1000.0f;
            const float y = imageSpaceContrast(x, contrast);
            expect(y > previous && y < 1, "contrast retains distinct dark and bright samples");
            if (contrast == 1) expect(std::fabs(y - x) < 1e-6f, "neutral contrast is identity");
            previous = y;
        }
    }


    expect(waterShoreCoverage(1000, 0) == 1, "missing bottom retains deep water");
    expect(waterShoreCoverage(1000, 900) == 0, "foreground bank remains dry");
    expect(waterShoreCoverage(1000, 1000) == 0, "contact has no opaque water seam");
    expect(std::fabs(waterShoreCoverage(1000, 1001) - 0.5f) < 1e-6f,
           "near shoreline blends continuously");
    expect(waterShoreCoverage(1000, 1100) == 1, "submerged bottom retains full water");
    expect(std::fabs(waterShoreCoverage(10000, 10005) - 0.5f) < 1e-6f,
           "distant shore tolerance follows FP16 precision");

    expect(waterReflectionChannel(10, 0.2f, 1) == 0.2f,
           "covered planar water cannot retain a bright SSR pylon ghost");
    expect(waterReflectionChannel(0.7f, 0.2f, 0) == 0.7f,
           "uncovered water retains local reflection");
    expect(std::fabs(waterReflectionChannel(0.8f, 0.2f, 0.5f) - 0.5f) < 1e-6f,
           "plane boundary transitions use coverage rather than a fixed double image");

    expect(waterRefractionOffsetScale(200, 96) * 200 == 8,
           "screen refraction cannot stretch a pylon hundreds of pixels");
    expect(waterRefractionOffsetScale(4, 96) == 1,
           "small submerged-surface distortion is preserved");
    expect(waterRefractionOffsetScale(20, 2) * 20 == 2,
           "caller can tighten the local refraction footprint");
    expect(waterRefractionOffsetScale(20, 0) == 0 &&
           waterRefractionOffsetScale(0, 96) == 0,
           "zero displacement and disabled distortion remain finite");

    expect(waterTransmissionVisibility(500, 0) == 1,
           "cinematic transmission density is opt-in");
    expect(waterTransmissionVisibility(0, 48) == 1 &&
           waterTransmissionVisibility(48, 48) == 0.5f,
           "density preserves the surface and attenuates by submerged path length");
    expect(waterTransmissionVisibility(192, 48) < 0.06f,
           "distant pylon transmission fades without suppressing reflections");

    // Synthetic bilinear footprint: one bright foreground pylon and three
    // submerged taps. Reject the pylon and renormalize the transmitted color.
    const float dryWeight = waterRefractionTapWeight(900, 1100, 30, 0, 0.25f);
    const float wetWeight = waterRefractionTapWeight(1100, 1100, -20, 0, 0.25f);
    expect(dryWeight == 0 && wetWeight == 0.25f, "refraction excludes dry pylon color");
    const float color = (10 * dryWeight + 0.2f * wetWeight * 3) /
                       (dryWeight + wetWeight * 3);
    expect(std::fabs(color - 0.2f) < 1e-6f, "pylon cannot ghost into filtered riverbed");
    expect(waterRefractionTapWeight(900, 1100, -10, 0, 1) == 0,
           "different submerged depth surfaces do not bleed together");
    expect(waterRefractionTapWeight(1100, 1100, 0, 0, 1) == 0,
           "surface geometry is not a transmitted bottom");
    expect(waterRefractionTapWeight(0, 1100, -20, 0, 1) == 0 &&
           waterRefractionTapWeight(1100, 0, -20, 0, 1) == 0,
           "missing depth cannot supply refraction color");
    expect(waterRefractionTapWeight(1102, 1100, -20, 0, 1) == 1,
           "small depth quantization differences retain the bottom");
    expect(waterRefractionTapWeight(10015, 10000, -20, 0, 1) == 1,
           "distant depth tolerance follows storage precision");

    auto projection = odai::math::Matrix4::identity();
    projection(2, 2) = 0; projection(2, 3) = 1;
    projection(3, 2) = -1; projection(3, 3) = 0;
    const auto perspectiveView = projection;
    const auto visible = [&](float x0, float y0, float z0,
                             float x1, float y1, float z1) {
        const float low[] = {x0, y0, z0}, high[] = {x1, y1, z1};
        return importedBoundsIntersectClip(low, high, projection, 0.0f);
    };
    expect(visible(-1, -1, -10, 1, 1, -2), "front box visible in reverse-Z frustum");
    expect(!visible(-1, -1, 2, 1, 1, 10), "entire behind-camera box rejected");
    expect(visible(-1, -1, -2, 1, 1, 2), "eye-crossing box conservatively retained");
    expect(!visible(20, -1, -10, 30, 1, -2), "side-plane box rejected");
    expect(!visible(-0.1f, -0.1f, -0.5f, 0.1f, 0.1f, -0.2f), "near-plane box rejected");
    expect(visible(2, 0, 0, 1, 1, 1), "invalid bounds retained");
    expect(visible(std::numeric_limits<float>::quiet_NaN(), 0, 0, 1, 1, 1),
           "non-finite bounds retained");
    projection = odai::math::Matrix4::identity();
    expect(visible(-0.5f, -0.5f, 0.1f, 0.5f, 0.5f, 0.9f), "orthographic box retained");
    expect(!visible(-0.5f, -0.5f, 2, 0.5f, 0.5f, 3), "orthographic far box rejected");
    const float pageLow[] = {-0.5f, -0.5f, 0.1f}, pageHigh[] = {30, 5, 3};
    const float offscreenLow[] = {20, 3, 2}, offscreenHigh[] = {30, 5, 3};
    expect(importedBoundsIntersectClip(pageLow, pageHigh, projection, 0) &&
        !importedBoundsIntersectClip(offscreenLow, offscreenHigh, projection, 0),
        "visible page does not make each contained shape visible");
    const float reflectedLow[] = {-0.5f, 3, 0.1f}, reflectedHigh[] = {0.5f, 5, 0.9f};
    auto reflectedView = projection;
    reflectedView(1, 1) = -1; reflectedView(1, 3) = 4;
    expect(!importedBoundsIntersectClip(reflectedLow, reflectedHigh, projection, 0) &&
        importedBoundsIntersectClip(reflectedLow, reflectedHigh, reflectedView, 0),
        "reflection-only shape uses mirrored view bounds independently");
    auto shadowView = projection;
    shadowView(1, 1) = 0.1f;
    expect(importedBoundsIntersectClip(reflectedLow, reflectedHigh, shadowView, 0),
        "main-hidden shadow caster survives its own cascade view");
    for (const auto& view : {perspectiveView, projection, reflectedView, shadowView}) {
        for (float margin : {0.0f, 0.04f, 0.25f}) {
            const ImportedShapeClipTest fast(view, margin);
            for (int sample = 0; sample < 500; ++sample) {
                const float low[] = {float(sample % 31 - 15), float(sample % 23 - 11), float(sample % 41 - 20)};
                const float high[] = {low[0] + 2.3f, low[1] + 3.7f, low[2] + 4.1f};
                expect(fast.intersects(low, high) == fast.intersectsAllPlanes(low, high),
                    "early plane rejection preserves full-plane decisions");
                expect(fast.intersects(low, high) == importedBoundsIntersectClip(low, high, view, margin),
                    "prepared shape planes agree with homogeneous corner clipping across views/margins");
            }
            const float invalidLow[] = {std::numeric_limits<float>::quiet_NaN(), 0, 0};
            expect(fast.intersects(invalidLow, pageHigh), "prepared planes retain invalid bounds");
            for (float scale : {1e-20f, 1e20f, 1e38f}) {
                const float low[] = {-scale, -scale, -scale};
                const float high[] = {scale, scale, scale};
                expect(fast.intersects(low, high) == fast.intersectsAllPlanes(low, high),
                    "early rejection preserves overflow and extreme-coordinate fallback");
            }
            auto invalidView = view;
            invalidView(2, 0) = std::numeric_limits<float>::infinity();
            const ImportedShapeClipTest invalidPlanes(invalidView, margin);
            expect(invalidPlanes.intersects(pageLow, pageHigh) ==
                invalidPlanes.intersectsAllPlanes(pageLow, pageHigh),
                "invalid view retains full-plane conservative fallback");
        }
    }

    // Arbitrary rotated/skewed views exercise the vector lanes beyond the
    // canonical main/reflection/shadow matrices above.
    std::uint32_t clipSeed = 97;
    const auto clipRandom = [&] {
        clipSeed = clipSeed * 1664525u + 1013904223u;
        return float(int(clipSeed >> 16) - 32768) / 10000.f;
    };
    for (unsigned sample = 0; sample < 10000; ++sample) {
        auto view = odai::math::Matrix4::identity();
        for (unsigned row = 0; row < 4; ++row)
            for (unsigned column = 0; column < 4; ++column) view(row, column) = clipRandom();
        const ImportedShapeClipTest prepared(view, float(sample % 4) * .08f);
        float low[3], high[3];
        for (unsigned axis = 0; axis < 3; ++axis) {
            low[axis] = clipRandom() * 1000;
            high[axis] = low[axis] + std::abs(clipRandom()) * 1000;
        }
        expect(prepared.intersects(low, high) == prepared.intersectsAllPlanes(low, high),
            "vector/scalar clip decisions match the original across arbitrary views");
    }

    expect(findQualityPreset("unknown") == nullptr, "unknown quality presets are rejected");
    for (const auto& preset : qualityPresets) {
        expect(findQualityPreset(preset.name) == &preset, "quality preset lookup is stable");
        expect(std::string_view(preset.values[0]) == "1" &&
               std::string_view(preset.values[2]) == "1",
               "quality presets retain native scene pixels and temporal AA");
    }

    ImportedInteriorLighting exterior{};
    expect(shouldRenderImportedDirectionalShadows(exterior), "exterior uses directional shadows");
    expect(shouldRenderImportedSky(exterior), "exterior renders sky");
    expect(shouldUseImportedSkyLighting(exterior), "exterior uses sky lighting");
    expect(!shouldUseImportedScreenSpaceGi(exterior), "exterior does not force interior SSGI");
    ImportedExteriorLighting outdoor{};
    outdoor.screenSpaceGi = true;

    constexpr ImportedExteriorLighting morrowind = morrowindExteriorLighting();
    expect(morrowind.screenSpaceGi && morrowind.worldSpaceGi, "Morrowind exterior enables offscreen diffuse bounce");
    expect(morrowind.bounceStrength > 0.0f && morrowind.bounceStrength <= 1.0f,
           "Morrowind exterior bounce stays bounded");

    constexpr ImportedExteriorLighting skyrim = skyrimSeExteriorLighting();
    expect(skyrim.screenSpaceGi, "Skyrim exterior enables diffuse bounce");
    expect(skyrim.diffuseWrap < 0.15f && skyrim.ambientScale < 0.7f,
           "Skyrim exterior preserves directional relief");
    expect(skyrim.sunlightScale > 1.0f && skyrim.bounceStrength < 0.4f,
           "Skyrim exterior keeps sunlight dominant over bounce");
    expect(shouldUseImportedScreenSpaceGi(exterior, outdoor), "exterior explicitly enables diffuse bounce");
    expect(shouldRenderImportedDirectionalShadows(exterior) && shouldRenderImportedSky(exterior),
           "outdoor bounce retains sun shadows and sky");
    outdoor.screenSpaceGi = false;
    expect(!shouldUseImportedScreenSpaceGi(exterior, outdoor), "exterior GI can be disabled independently");
    outdoor.screenSpaceGi = true;

    ImportedInteriorLighting interior{};
    interior.enabled = true;
    interior.hasAuthoredLighting = true;
    expect(!shouldUseImportedScreenSpaceGi(interior, outdoor), "exterior GI cannot override interior policy");
    expect(!shouldRenderImportedDirectionalShadows(interior), "authored interior suppresses sun shadows");
    expect(!shouldRenderImportedSky(interior), "authored interior suppresses sky by default");
    interior.indirectLightingMode = ImportedInteriorLighting::IndirectLightingMode::ScreenSpaceDiffuse;
    expect(shouldUseImportedScreenSpaceGi(interior), "authored interior may request SSGI");
    interior.hasAuthoredLighting = false;
    expect(!shouldUseImportedScreenSpaceGi(interior, outdoor), "legacy interior does not inherit exterior GI");
    interior.hasAuthoredLighting = true;
    interior.localShadowMode = ImportedInteriorLighting::LocalShadowMode::ShadowMapsWithContact;
    expect(shouldUseImportedPointShadowMaps(interior), "interior shadow maps are selected");
    expect(shouldUseImportedContactShadows(interior), "interior contact shadows are selected");

    expect(screenSpaceGiQuarterExtent(5) == 2, "SSGI quarter extent rounds up");
    expect(screenSpaceGiHistorySampleAccepted(1000.0f, 1010.0f, 0.8f),
           "SSGI accepts stable history");
    expect(!screenSpaceGiHistorySampleAccepted(900.0f, 1010.0f, 0.8f),
           "SSGI rejects disocclusion");
    expect(std::fabs(screenSpaceGiClampedLuminance(4.0f, 1.0f) - 0.3675f) < 1e-5f,
           "SSGI energy clamp stays receiver-relative");

    std::cout << "imported render policy tests passed\n";
    return 0;
}
