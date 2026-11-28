#include "render/imported_scene_preparation.h"
#include "import/imported_texture_key.h"
#include "tes3_texture_fixture.h"
#include "import/bethesda/cell_builder.h"
#include "import/imported_scene.h"
#include "render/renderer.h"

#include <GLFW/glfw3.h>
#if defined(__linux__)
#include <vulkan/vulkan.h>
#include <atomic>
#include <dlfcn.h>
#endif

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <cmath>
#include <vector>

#include "imported_gi_fixture.h"

#if defined(__linux__)
// Count actual application-to-loader allocations, rather than a renderer counter
// that could miss a future allocation site. Driver-internal buffers are excluded.
static std::atomic<std::uint64_t> commandBufferAllocationCalls{0};
static std::atomic<unsigned> failSubmissionCountdown{0};
extern "C" VKAPI_ATTR VkResult VKAPI_CALL vkQueueSubmit2(
    VkQueue queue, std::uint32_t count, const VkSubmitInfo2* submits, VkFence fence) {
    static const auto submit = reinterpret_cast<PFN_vkQueueSubmit2>(
        dlsym(RTLD_NEXT, "vkQueueSubmit2"));
    if (!submit) std::abort();
    const auto remaining = failSubmissionCountdown.load(std::memory_order_relaxed);
    if (remaining && failSubmissionCountdown.fetch_sub(1, std::memory_order_relaxed) == 1)
        return VK_ERROR_OUT_OF_HOST_MEMORY;
    return submit(queue, count, submits, fence);
}
extern "C" VKAPI_ATTR VkResult VKAPI_CALL vkAllocateCommandBuffers(
    VkDevice device, const VkCommandBufferAllocateInfo* info, VkCommandBuffer* buffers) {
    static const auto allocate = reinterpret_cast<PFN_vkAllocateCommandBuffers>(
        dlsym(RTLD_NEXT, "vkAllocateCommandBuffers"));
    if (!allocate) std::abort();
    commandBufferAllocationCalls.fetch_add(1, std::memory_order_relaxed);
    return allocate(device, info, buffers);
}
#endif

namespace {

bool verifyFailedArenaGrowth(odai::render::Renderer& renderer) {
#if defined(__linux__)
    if (!renderer.reserveImportedSceneGeometry(8192, 8192)) return false;
    // First stream's copy submits successfully; the next stream fails.
    // Private destinations must survive that first submission, and the old
    // arenas must remain usable for a retry and subsequent scene uploads.
    failSubmissionCountdown.store(2, std::memory_order_relaxed);
    const bool unexpectedlySucceeded = renderer.reserveImportedSceneGeometry(16384, 16384);
    const auto remaining = failSubmissionCountdown.exchange(0, std::memory_order_relaxed);
    if (unexpectedlySucceeded || remaining != 0 || !renderer.waitForImportedSceneUploads()) return false;
    return renderer.reserveImportedSceneGeometry(16384, 16384);
#else
    (void)renderer;
    return true;
#endif
}

bool verifyFrameCommandBufferReuse(odai::render::Renderer& renderer,
                                   const odai::render::CameraPose& camera) {
#if defined(__linux__)
    if (!renderer.waitForImportedSceneUploads()) return false;
    for (int frame = 0; frame < 8; ++frame) renderer.renderFrame(camera);
    const auto before = commandBufferAllocationCalls.load(std::memory_order_relaxed);
    // This also verifies that loader interposition was active during init/upload.
    if (before == 0) return false;
    std::uint32_t submitted = 0;
    for (int frame = 0; frame < 64; ++frame) {
        glfwPollEvents();
        renderer.renderFrame(camera);
        if (renderer.framePacingStats().presentAccepted) ++submitted;
    }
    const auto after = commandBufferAllocationCalls.load(std::memory_order_relaxed);
    std::cout << "frame command-buffer reuse: rendered=" << submitted
              << " newAllocationCalls=" << after - before << '\n';
    if (after != before || submitted < 16) {
        std::cerr << "steady frames allocated command buffers or did not submit\n";
        return false;
    }
#else
    (void)renderer;
    (void)camera;
#endif
    return true;
}

odai::importer::ImportedScene makeSyntheticScene() {
    odai::importer::ImportedScene scene;
    scene.sourceTag = "synthetic_exterior";

    odai::importer::ImportedSceneTexture texture;
    texture.sourcePath = "synthetic/checker";
    texture.width = 2;
    texture.height = 2;
    texture.rgba8 = {
        220, 72, 48, 255, 48, 160, 220, 255,
        48, 160, 220, 255, 220, 72, 48, 255,
    };
    scene.textures.push_back(std::move(texture));

    const auto vertex = [](float x, float y, float z, float u, float v) {
        odai::importer::ImportedScenePackedVertex result{};
        result.position[0] = x;
        result.position[1] = y;
        result.position[2] = z;
        result.normal[2] = 1.0f;
        result.color[0] = 1.0f;
        result.color[1] = 1.0f;
        result.color[2] = 1.0f;
        result.uv[0] = u;
        result.uv[1] = v;
        result.textureIndex = 0;
        result.flags=odai::importer::kImportedSceneMaterialFlagAlphaBlend;
        return result;
    };
    scene.packedVertices = {
        vertex(-1.5f, -1.0f, 0.0f, 0.0f, 1.0f),
        vertex(1.5f, -1.0f, 0.0f, 1.0f, 1.0f),
        vertex(0.0f, 1.5f, 0.0f, 0.5f, 0.0f),
    };
    auto frameTexture=scene.textures[0];
    frameTexture.sourcePath="synthetic/animation_frame";
    for(std::size_t i=0;i<frameTexture.rgba8.size();i+=4) std::swap(frameTexture.rgba8[i],frameTexture.rgba8[i+1]);
    scene.textures.push_back(std::move(frameTexture));
    odai::importer::ImportedSceneTexture hdrCube;
    hdrCube.sourcePath = "synthetic/bc6h_cube";
    hdrCube.width = hdrCube.height = 4;
    hdrCube.arrayLayers = 6;
    hdrCube.format = odai::importer::TextureFormat::BC6HUfloat;
    hdrCube.rgba8.resize(6 * 16, 0); // zero-valued HDR blocks
    scene.textures.push_back(std::move(hdrCube));
    odai::importer::ImportedNifLightingMaterial material;
    material.valid=1;material.shaderType=0xffffffffu;material.emissiveMultiplier=1;
    material.emissive[0]=material.emissive[1]=material.emissive[2]=1;
    odai::importer::MaterialAnimationTrack track;
    track.stop=2;track.keys={{0,0},{2,1}};
    material.animations.push_back(track);
    track.target=odai::importer::MaterialAnimatedValue::Alpha;
    track.keys={{0,.25f},{2,1}};material.animations.push_back(track);
    track.target=odai::importer::MaterialAnimatedValue::DiffuseFrame;
    track.keys={{0,0},{1,1},{2,0}};track.interpolation=5;track.textures={0,1};
    material.animations.push_back(track);
    scene.lightingMaterials.push_back(material);
    for(int i=0;i<3;++i) {
        auto cutout=scene.packedVertices[i];cutout.position[0]+=1;
        cutout.flags=odai::importer::kImportedSceneMaterialFlagAlphaTest;
        scene.packedVertices.push_back(cutout);
    }
    scene.packedLightingMaterialIndices={0,0,0,0,0,0};
    scene.packedIndices = {0, 1, 2, 3, 4, 5};
    scene.packedDraws.push_back(odai::importer::ImportedScenePackedDraw{0, 3});
    scene.packedDraws.push_back(odai::importer::ImportedScenePackedDraw{3, 3});
    scene.boundsMin[0] = -1.5f;
    scene.boundsMin[1] = -1.0f;
    scene.boundsMax[0] = 2.5f;
    scene.boundsMax[1] = 1.5f;
    odai::importer::ImportedSceneParticleEmitter emitter;
    emitter.sourceId="synthetic_mist";emitter.effect=odai::importer::ImportedParticleEffect::Mist;
    emitter.textureIndex=0;emitter.seed=42;emitter.mist.emplace();
    auto& mist=*emitter.mist;mist.nodes.resize(1);mist.emitterNode=mist.gravityNode=0;
    mist.rate=6;mist.life=1;mist.radius=.3f;mist.speed=.2f;mist.softDepth=.1f;
    mist.box={.2f,.2f,.2f};mist.scales={1,2};
    mist.colorTimes={.1f,.9f,.1f,.3f,.7f,1};mist.colors={1,1,1,0,1,1,1,.5f,1,1,1,0};
    scene.particleEmitters.push_back(emitter);
    return scene;
}

odai::importer::ImportedScene makeMorrowindTerrainScene(bool highResolution = true, bool thirdRegion = false) {
    using namespace odai::importer::bethesda;
    const auto root = std::filesystem::temp_directory_path() / "odai_terrain_texture_smoke";
    std::filesystem::create_directories(root / "textures");
    const auto writeDds = [&](const char* name, std::uint32_t rgba) {
        std::vector<std::uint8_t> dds(132u, 0u);
        const auto word = [&](std::size_t at, std::uint32_t value) {
            std::memcpy(dds.data() + at, &value, 4u);
        };
        word(0, 0x20534444u); word(4, 124u); word(8, 0x100fu);
        word(12, 1u); word(16, 1u); word(20, 4u); word(28, 1u);
        word(76, 32u); word(80, 0x41u); word(88, 32u);
        word(92, 0xff0000u); word(96, 0xff00u); word(100, 0xffu);
        word(104, 0xff000000u); word(108, 0x1000u); word(128, rgba);
        std::ofstream out(root / "textures" / name, std::ios::binary);
        out.write(reinterpret_cast<const char*>(dds.data()), static_cast<std::streamsize>(dds.size()));
    };
    writeDds("_land_default.dds", 0xff406080u);
    auto ground = tes3_texture_fixture::tga(highResolution ? 2048 : 4, 8);
    for (std::size_t i = 18; i < ground.size(); i += 4) { ground[i]=32; ground[i+1]=128; ground[i+2]=32; }
    auto rock = tes3_texture_fixture::bmp(highResolution ? 4096 : 4, 8);
    std::fill(rock.begin()+54, rock.end(), 128);
    tes3_texture_fixture::write(root / "textures/ground.tga", ground);
    tes3_texture_fixture::write(root / "textures/rock.bmp", rock);
    if(thirdRegion) {
        auto blue=tes3_texture_fixture::tga(highResolution ? 2048 : 4,8);
        for(std::size_t i=18;i<blue.size();i+=4) {blue[i]=255;blue[i+1]=0;blue[i+2]=0;}
        tes3_texture_fixture::write(root/"textures/blue.tga",blue);
    }
    FalloutCellRecord cell;
    cell.hasGridCoords = true;
    cell.hasWater = true;
    cell.waterHeight = 200.0f;
    cell.land = std::make_unique<FalloutLandRecord>();
    cell.land->gridSize = kMorrowindLandGridSize;
    cell.land->hasHeights = true;
    cell.land->morrowindTextureGrid.resize(256u);
    for (int row = 0; row < 16; ++row)
        for (int col = 0; col < 16; ++col)
            cell.land->morrowindTextureGrid[static_cast<std::size_t>(row * 16 + col)] =
                col < 5 ? (thirdRegion && row>=10 ? 3u : 1u) : col < 11 ? 2u : 0u;
    cell.land->heights.resize(65u * 65u);
    for (int row = 0; row < 65; ++row)
        for (int col = 0; col < 65; ++col)
            cell.land->heights[static_cast<std::size_t>(row * 65 + col)] =
                80.0f + static_cast<float>(row * 2 + col);
    FalloutAssetSource assets;
    if (!assets.open(root)) return {};
    FalloutWorldTables tables;
    tables.morrowind = true;
    tables.morrowindLandTexturePaths.emplace(1u, "ground.dds");
    tables.morrowindLandTexturePaths.emplace(2u, "rock.dds");
    if(thirdRegion) tables.morrowindLandTexturePaths.emplace(3u,"blue.tga");
    CellSceneBuilder builder(assets, tables);
    builder.addCellTerrain(cell);
    odai::importer::ImportedScene scene;
    builder.finish(scene);
    if (!builder.stats().textureFailures.empty()) {
        std::cerr << "TES3 terrain fixture has missing textures\n";
        return {};
    }
    std::error_code cleanupError;
    std::filesystem::remove_all(root, cleanupError);
    return scene;
}

bool verifyTes3TerrainQuality(odai::render::Renderer& renderer) {
    using namespace odai::importer;
    renderer.setNeutralColorGrading();
    renderer.setWaterRenderingEnabled(false);
    std::vector<std::array<int,3>> baseline;
    bool passed=true;
    for(bool high:{false,true}) {
        auto scene=makeMorrowindTerrainScene(high,true);
        for(auto& vertex:scene.packedVertices) vertex.flags|=kImportedSceneMaterialFlagUnlit;
        if(!renderer.uploadImportedScene(scene) || !renderer.waitForImportedSceneUploads()) return false;
        odai::render::CameraPose camera{};camera.x=4096;camera.y=9000;camera.z=-4096;
        camera.yawDegrees=-90;camera.pitchDegrees=-89.9f;camera.fovDegrees=60;
        for(int i=0;i<8;++i) renderer.renderFrame(camera);
        if(!renderer.prepareFrameCapture()) return false;
        renderer.renderFrame(camera);
        std::vector<std::uint8_t> pixels;unsigned width=0,height=0;
        if(!renderer.captureFrameRgb(pixels,width,height)) return false;
        std::vector<std::array<int,3>> samples;
        // Independent top-down sample positions: first painted region, its
        // boundary, second region, and unpainted default terrain.
        for(unsigned x:{110,133,160,215}) {
            const auto index=(std::size_t(height/2)*width+width*x/320)*3;
            samples.push_back({pixels[index],pixels[index+1],pixels[index+2]});
        }
        const auto blueIndex=(std::size_t(height*60/180)*width+width*110/320)*3;
        samples.push_back({pixels[blueIndex],pixels[blueIndex+1],pixels[blueIndex+2]});
        const auto& green=samples[0];const auto& seam=samples[1];const auto& gray=samples[2];const auto& soil=samples[3];
        bool correct=green[1]>green[0]+30 && green[1]>green[2]+30 &&
            seam[1]>seam[0]+10 && seam[0]>green[0]+10 &&
            // Normal post processing includes atmospheric scattering over
            // the 9,000-unit sightline; neutral rock stays within 15 values.
            std::abs(gray[0]-gray[1])<15 && std::abs(gray[1]-gray[2])<15 && gray[0]>80 &&
            soil[2]>soil[1]+10 && soil[1]>soil[0]+10 &&
            samples[4][2]>samples[4][0]+30 && samples[4][2]>samples[4][1]+30;
        if(high) for(unsigned i=0;i<samples.size();++i) for(unsigned c=0;c<3;++c)
            correct=correct && std::abs(samples[i][c]-baseline[i][c])<3;
        else baseline=samples;
        std::cerr<<"TES3 terrain highResolution="<<high<<" pixels=";
        for(const auto& c:samples) std::cerr<<'('<<c[0]<<','<<c[1]<<','<<c[2]<<") ";
        std::cerr<<"passed="<<correct<<'\n';passed=passed && correct;
        if(!correct) renderer.captureFrameToFile("/tmp/odai-terrain-texture-failure.ppm");
    }
    renderer.setWaterRenderingEnabled(true);
    return passed;
}

bool verifyOblivionBillboardPreview(odai::render::Renderer& renderer, bool windLodRegression = false) {
    using namespace odai::importer;
    using namespace odai::importer::bethesda;
    const auto root=std::filesystem::temp_directory_path()/"odai_billboard_preview_pixels";
    std::filesystem::remove_all(root);
    tes3_texture_fixture::write(root/"textures/trees/billboards/synthetic.dds",tes3_texture_fixture::bc1Dds(8));
    FalloutAssetSource assets;
    if(!assets.open(root)) return false;
    FalloutWorldTables tables;
    tables.oblivionTreeBillboardPreview=true;
    tables.staticModelPaths.emplace(1,"trees/synthetic.spt");
    FalloutStaticRecord tree;tree.treeBillboardWidth=4;tree.treeBillboardHeight=4;
    tables.treesByFormId.emplace(1,tree);
    FalloutCellRecord cell;FalloutPlacedReference ref;ref.formId=2;ref.baseFormId=1;ref.scale=1;
    cell.references.push_back(ref);
    CellSceneBuilder builder(assets,tables);builder.addCellStatics(cell);
    ImportedScene scene;builder.finish(scene);
    if(scene.instances.size()!=1 || !builder.stats().textureFailures.empty()) return false;
    if (windLodRegression) {
        buildImportedScenePackedRenderData(scene);
        for(auto& vertex:scene.packedVertices) vertex.flags |= kImportedSceneMaterialFlagFoliageWind;
        for(auto& draw:scene.packedDraws) draw.reserved[0] = kImportedSceneVegetationDraw | 1;
        // Deliberately no far LOD: the old invalid-bounds path would draw nothing.
    }
    renderer.setDebugView(odai::render::DebugView::Albedo);
    renderer.setAutoExposureEnabled(false);
    renderer.setVisualTimeSeconds(0);
    if(!renderer.uploadImportedScene(scene)||!renderer.waitForImportedSceneUploads()) return false;
    odai::render::CameraPose camera{};camera.z=windLodRegression ? 5 : 8;camera.y=2;camera.yawDegrees=-90;camera.fovDegrees=60;
    for(int i=0;i<8;++i){glfwPollEvents();renderer.renderFrame(camera);}
    if(!renderer.prepareFrameCapture()) return false;
    renderer.renderFrame(camera);
    std::vector<std::uint8_t> pixels;unsigned width=0,height=0;
    if(!renderer.captureFrameRgb(pixels,width,height)) return false;
    std::size_t colored=0;
    for(unsigned y=height/4;y<height*3/4;++y) for(unsigned x=width/3;x<width*2/3;++x) {
        const auto at=(std::size_t(y)*width+x)*3;
        const auto hi=std::max({pixels[at],pixels[at+1],pixels[at+2]});
        const auto lo=std::min({pixels[at],pixels[at+1],pixels[at+2]});
        colored+=hi>100 && hi-lo>60;
    }
    std::ofstream capture(windLodRegression ? "/tmp/aether-wind-lod.ppm" : "/tmp/aether-billboard-preview.ppm",std::ios::binary);
    capture<<"P6\n"<<width<<' '<<height<<"\n255\n";
    capture.write(reinterpret_cast<const char*>(pixels.data()),static_cast<std::streamsize>(pixels.size()));
    std::filesystem::remove_all(root);
    renderer.setDebugView(odai::render::DebugView::Off);
    std::cout<<"Oblivion billboard preview windLod="<<windLodRegression<<" colored pixels="<<colored<<'\n';
    return colored>200;
}

bool verifyTes3TextureMapping(odai::render::Renderer& renderer) {
    using namespace odai::importer;
    using namespace odai::importer::bethesda;
    namespace fixture = tes3_texture_fixture;
    const auto root=std::filesystem::temp_directory_path()/"odai_tes3_texture_pixels";
    std::filesystem::remove_all(root);
    const auto capture = [&](const ImportedScene& scene, std::vector<std::uint8_t>& pixels, unsigned& width, unsigned& height) {
        if (!renderer.uploadImportedScene(scene) || !renderer.waitForImportedSceneUploads()) return false;
        odai::render::CameraPose camera{}; camera.z=8; camera.yawDegrees=-90; camera.fovDegrees=60;
        for(int frame=0;frame<8;++frame) { glfwPollEvents(); renderer.renderFrame(camera); }
        if(!renderer.prepareFrameCapture()) return false;
        renderer.renderFrame(camera);
        return renderer.captureFrameRgb(pixels,width,height);
    };
    renderer.setDebugView(odai::render::DebugView::Albedo);
    renderer.setAutoExposureEnabled(false);
    bool passed=true;
    for(unsigned size:{8,2048,4096,8192}) {
        fixture::write(root/"textures/quadrants.dds",fixture::bc1Dds(size));
        fixture::write(root/"meshes/plane.nif",fixture::nif("quadrants.tga"));
        FalloutAssetSource assets;
        if(!assets.open(root)) { passed=false; break; }
        FalloutWorldTables tables; tables.morrowind=true; tables.staticModelPaths.emplace(1,"plane.nif");
        FalloutCellRecord cell; FalloutPlacedReference ref; ref.formId=2; ref.baseFormId=1; ref.scale=2; cell.references.push_back(ref);
        CellSceneBuilder builder(assets,tables); builder.addCellStatics(cell);
        ImportedScene scene; builder.finish(scene);
        if(!builder.stats().textureFailures.empty() || scene.textures.size()!=1 || scene.textures[0].width!=size) {
            std::cerr<<"TES3 object texture fixture missing asset or source resolution\n";passed=false;break;
        }
        // A synthetic imported object is sampled at four independently known
        // screen positions; upload success cannot hide swapped/missing UVs.
        std::vector<std::uint8_t> pixels; unsigned width=0,height=0;
        if(!capture(scene,pixels,width,height)) { passed=false;break; }
        const auto color = [&](int sx,int sy) {
            const auto x=width/2+sx*int(height)/180, y=height/2+sy*int(height)/180;
            const auto i=(std::size_t(y)*width+x)*3;
            return std::array<int,3>{pixels[i],pixels[i+1],pixels[i+2]};
        };
        const auto red=color(-20,-20),green=color(20,-20),blue=color(-20,20),yellow=color(20,20);
        const bool mapped=red[0]>red[1]+40 && red[0]>red[2]+40 && green[1]>green[0]+40 && green[1]>green[2]+40 &&
            blue[2]>blue[0]+40 && blue[2]>blue[1]+40 && yellow[0]>yellow[2]+40 && yellow[1]>yellow[2]+40;
        std::cerr<<"TES3 texture pixels "<<size<<" square: ";
        for(const auto& c:{red,green,blue,yellow}) std::cerr<<'('<<c[0]<<','<<c[1]<<','<<c[2]<<") ";
        std::cerr<<"missing="<<builder.stats().textureFailures.size()<<" mapped="<<mapped<<'\n';
        if(!mapped) { renderer.captureFrameToFile("/tmp/odai-tex-mapping-failure.ppm");passed=false;break; }
        // Eviction/re-entry must restore bindings, including a changed image
        // at the same virtual path on the next iteration.
        renderer.removeImportedSceneChunk(0);
        if(renderer.isImportedSceneChunkReady(0)) {passed=false;break;}
    }
    // The second authored UV set repeats twice. At x=5,y=-28 the U
    // coordinate exceeds one: repeat selects red, clamp selects green.
    std::filesystem::remove(root/"textures/quadrants.dds");
    fixture::write(root/"textures/quadrants.tga",fixture::tga(64,64));
    const auto build = [&](unsigned clamp, bool cutout, float tint, bool blend) {
        fixture::write(root/"meshes/plane.nif",fixture::nif("quadrants.tga",clamp,1,cutout,tint,false,blend));
        FalloutAssetSource assets; assets.open(root);
        FalloutWorldTables tables; tables.morrowind=true; tables.staticModelPaths.emplace(1,"plane.nif");
        FalloutCellRecord cell; FalloutPlacedReference ref; ref.formId=2; ref.baseFormId=1; ref.scale=2; cell.references.push_back(ref);
        CellSceneBuilder builder(assets,tables); builder.addCellStatics(cell);
        ImportedScene scene; builder.finish(scene);
        if(!builder.stats().textureFailures.empty()) passed=false;
        return scene;
    };
    const auto sample = [](const std::vector<std::uint8_t>& pixels, unsigned width, unsigned height, int sx, int sy) {
        const auto x=int(width)/2+sx*int(height)/180,y=int(height)/2+sy*int(height)/180;
        const auto i=(std::size_t(y)*width+x)*3;
        return std::array<int,3>{pixels[i],pixels[i+1],pixels[i+2]};
    };
    for(unsigned format:{2,3,7}) for(bool authored:{false,true}) {
        fixture::write(root/"textures/quadrants.dds",fixture::redDds(format,authored));
        auto scene=build(3,false,1,false);
        std::vector<std::uint8_t> pixels; unsigned width=0,height=0;
        if(!capture(scene,pixels,width,height)) {passed=false;break;}
        const auto c=sample(pixels,width,height,-20,-20);
        const bool correct=c[0]>c[1]+100 && c[0]>c[2]+100 &&
            scene.textures[0].width==8 && scene.textures[0].height==4 && scene.textures[0].mipLevelCount==4;
        passed=passed && correct;
        std::cerr<<"TES3 BC"<<format<<" authoredMips="<<authored<<" redPixel="<<c[0]<<','<<c[1]<<','<<c[2]<<" passed="<<correct<<'\n';
    }
    std::filesystem::remove(root/"textures/quadrants.dds");
    for(unsigned clamp:{3,0}) {
        auto scene=build(clamp,false,1,false);
        std::vector<std::uint8_t> pixels; unsigned width=0,height=0;
        if(!capture(scene,pixels,width,height)) {passed=false;break;}
        const auto c=sample(pixels,width,height,5,-28);
        const bool correct=clamp==3 ? c[0]>c[1]+100 : c[1]>c[0]+100;
        std::cerr<<"TES3 sampler "<<clamp<<" pixel="<<c[0]<<','<<c[1]<<','<<c[2]<<" passed="<<correct<<'\n';
        passed=passed && correct;
    }
    // Use the normal alpha/tint shader path with a fixed self-lit test light
    // policy. A zero-alpha cutout/blend must match the cleared background;
    // an opaque material must retain color even when its image alpha is zero.
    renderer.setDebugView(odai::render::DebugView::Off);
    auto transparent=fixture::tga(64,64);
    for(std::size_t i=21;i<transparent.size();i+=4) transparent[i]=0;
    fixture::write(root/"textures/quadrants.tga",transparent);
    int opaqueRed=0;
    for(int mode=0;mode<5;++mode) {
        if(mode==3) {
            for(std::size_t i=21;i<transparent.size();i+=4) transparent[i]=128;
            fixture::write(root/"textures/quadrants.tga",transparent);
        }
        auto scene=build(3,mode==1,mode==4 ? .05f : .5f,mode==2 || mode==3);
        std::cerr<<"TES3 alpha input mode="<<mode<<" textureAlpha="<<int(scene.textures[0].rgba8[3])
                 <<" color="<<scene.packedVertices[0].color[0]<<" opacity="<<scene.packedVertices[0].colorAlpha
                 <<" flags="<<scene.packedVertices[0].flags<<'\n';
        for(auto& vertex:scene.packedVertices) vertex.flags|=kImportedSceneMaterialFlagUnlit;
        // Parsed meshes are retained for bounds; the packed render data is
        // authoritative for these controlled lighting checks.
        std::vector<std::uint8_t> pixels; unsigned width=0,height=0;
        if(!capture(scene,pixels,width,height)) {passed=false;break;}
        const auto c=sample(pixels,width,height,-28,-28);
        if(mode==0) {
            passed=passed && c[0]>c[1]+40; // repeated UV selects red
            opaqueRed=c[0];
        } else if(mode==1 || mode==2) {
            // Identical row gives the same sky color on either side of the
            // absent plane, independent of the renderer's tonemap curve.
            const auto sky=sample(pixels,width,height,-48,-28);
            for(unsigned channel=0;channel<3;++channel) passed=passed && std::abs(c[channel]-sky[channel])<12;
        } else if(mode==3) {
            const auto sky=sample(pixels,width,height,-48,-28);
            passed=passed && c[0]>sky[0]+20 && c[0]<opaqueRed-10;
        } else {
            passed=passed && c[0]>c[1]+20 && c[0]<opaqueRed-20;
        }
        std::cerr<<"TES3 alpha mode="<<mode<<" pixel="<<c[0]<<','<<c[1]<<','<<c[2]<<" passed="<<passed<<'\n';
    }
    // An impossible upload is a controlled load failure, not a valid binding
    // to another texture. No huge allocation is attempted.
    auto invalid=build(3,false,1,false);
    if(!invalid.textures.empty()) invalid.textures[0].width=0xffffffffu;
    passed=passed && !renderer.uploadImportedScene(invalid);
    renderer.setDebugView(odai::render::DebugView::Off);
    std::filesystem::remove_all(root);
    return passed;
}

}  // namespace

// The mirrored view must preserve front-facing single-sided geometry while
// retaining a reversed-winding DRAW_BOTH surface. Inspect reflected pixels,
// below the water horizon, independently of the main-view panels.
bool runReliefFixture(odai::render::Renderer& renderer) {
    using namespace odai::importer;
    ImportedScene scene;
    scene.sourceTag = "synthetic-height-relief";
    ImportedSceneTexture stripes;
    stripes.sourcePath = "synthetic/stripes";
    stripes.width = 64; stripes.height = 1;
    for (unsigned x=0;x<64;++x) {
        const std::uint8_t value = (x/4)%2 ? 240 : 20;
        stripes.rgba8.insert(stripes.rgba8.end(), {value,value,value,255});
    }
    scene.textures.push_back(stripes);
    ImportedSceneTexture height;
    height.sourcePath = "synthetic/height";
    height.width = height.height = 1;
    height.rgba8 = {255,255,255,255};
    scene.textures.push_back(height);
    ImportedNifLightingMaterial material;
    material.valid=1; material.shaderType=3; material.textures[3]=1;
    scene.lightingMaterials.push_back(material);
    for (unsigned i=0;i<4;++i) {
        ImportedScenePackedVertex v{};
        v.position[0]=(i==1 || i==2) ? 4 : -4;
        v.position[1]=i>=2 ? 4 : -4;
        v.normal[2]=1;
        v.uv[0]=(i==1 || i==2) ? 1 : 0; v.uv[1]=i>=2 ? 1 : 0;
        v.color[0]=v.color[1]=v.color[2]=1;
        v.textureIndex=0;
        scene.packedVertices.push_back(v);
        scene.packedLightingMaterialIndices.push_back(0);
    }
    scene.packedIndices={0,1,2,0,2,3}; scene.packedDraws.push_back({0,6});
    scene.boundsMin[0]=scene.boundsMin[1]=-4;
    scene.boundsMax[0]=scene.boundsMax[1]=4;
    odai::render::CameraPose camera{};
    camera.x=2; camera.z=4; camera.yawDegrees=-116.565f; camera.fovDegrees=60;
    renderer.setTaaEnabled(false);
    renderer.setDebugView(odai::render::DebugView::Albedo);
    renderer.setAutoExposureEnabled(false);
    std::vector<std::uint8_t> images[3];
    unsigned width=0,heightPixels=0;
    for (unsigned mode=0;mode<3;++mode) {
        scene.lightingMaterials[0].shaderType=mode==0 ? 0 : 3;
        scene.textures[1].rgba8 = mode==2 ? std::vector<std::uint8_t>{0,0,0,255} : std::vector<std::uint8_t>{255,255,255,255};
        if(!renderer.uploadImportedScene(scene)||!renderer.waitForImportedSceneUploads()) return false;
        for(unsigned frame=0;frame<8;++frame) renderer.renderFrame(camera);
        if(!renderer.prepareFrameCapture()) return false;
        renderer.renderFrame(camera);
        if(!renderer.captureFrameRgb(images[mode],width,heightPixels)) return false;
    }
    unsigned flatDifference=0,reliefDifference=0;
    for(unsigned y=heightPixels/3;y<heightPixels*2/3;++y)
        for(unsigned x=width/3;x<width*2/3;++x) {
            auto at=(std::size_t(y)*width+x)*3;
            flatDifference += std::abs(int(images[0][at])-int(images[1][at]))>2;
            reliefDifference += std::abs(int(images[0][at])-int(images[2][at]))>8;
        }
    renderer.setDebugView(odai::render::DebugView::Off);
    std::cout << "Relief flat differences=" << flatDifference << " displaced pixels=" << reliefDifference << '\n';
    return flatDifference==0 && reliefDifference>100;
}

bool runReflectionSidednessFixture(odai::render::Renderer& renderer, bool localLighting = false) {
    using namespace odai::importer;
    ImportedScene scene;
    scene.sourceTag = "reflection_sidedness";
    for (int panel = 0; panel < 2; ++panel) {
        ImportedSceneTexture texture;
        texture.sourcePath = panel == 0 ? "reflection/red" : "reflection/green";
        texture.width = texture.height = 1;
        texture.rgba8 = panel == 0 ? std::vector<std::uint8_t>{255,0,0,255}
                                 : std::vector<std::uint8_t>{0,255,0,255};
        scene.textures.push_back(texture);
        ImportedNifLightingMaterial material;
        material.valid = 1;
        material.shaderType = 0xffffffffu;
        material.emissiveMultiplier = 1;
        material.emissive[panel] = localLighting ? 0 : 4;
        scene.lightingMaterials.push_back(material);
        const float left = panel == 0 ? -6.0f : 1.0f;
        const float right = panel == 0 ? -1.0f : 6.0f;
        for (const auto& position : std::array<std::array<float,3>,4>{{
                 {left,2,0}, {right,2,0}, {right,6,0}, {left,6,0}}}) {
            ImportedScenePackedVertex vertex{};
            std::copy(position.begin(), position.end(), vertex.position);
            vertex.normal[2] = 1;
            vertex.color[0] = vertex.color[1] = vertex.color[2] = 1;
            vertex.textureIndex = panel;
            scene.packedVertices.push_back(vertex);
            scene.packedLightingMaterialIndices.push_back(panel);
        }
        const unsigned base = panel * 4;
        for (unsigned index : {0u,1u,2u,0u,2u,3u}) scene.packedIndices.push_back(base+index);
        if (panel == 1) {
            for (unsigned i = 6; i < 12; i += 3)
                std::swap(scene.packedIndices[i+1], scene.packedIndices[i+2]);
        }
        scene.packedDraws.push_back({unsigned(panel*6),6});
    }
    if (localLighting) {
        // Exercise both mask words, including a small light whose mirrored
        // location differs from its main-view location. Filler lights stay in
        // the camera frustum but cannot reach the panels; scoring places the
        // two panel lights after the fillers, exercising the upper mask word.
        for (unsigned i = 0; i < 64; ++i) {
            ImportedSceneLight light;
            light.sourceId = "reflection-light-" + std::to_string(i);
            const bool panelLight = i == 0 || i == 63;
            light.position[0] = i == 0 ? -3.5f : i == 63 ? 3.5f : 0.0f;
            light.position[1] = panelLight ? 4.0f : 2.0f;
            light.position[2] = panelLight ? 3.0f : 18.0f;
            light.radius = panelLight ? 9.0f : 3.0f;
            light.intensity = panelLight ? 8.0f : 0.00001f;
            scene.lights.push_back(light);
        }
    }
    scene.waterPatches.push_back({-30,-30,60,60,localLighting ? 1.0f : 0.0f});
    scene.boundsMin[0] = -30; scene.boundsMin[1] = 0; scene.boundsMin[2] = -30;
    scene.boundsMax[0] = 30; scene.boundsMax[1] = 6; scene.boundsMax[2] = 30;
    odai::render::CameraPose camera;
    camera.y = 2; camera.z = 20; camera.yawDegrees = -90;
    camera.pitchDegrees = -8; camera.fovDegrees = 60;
    renderer.setAutoExposureEnabled(false);
    renderer.setVisualTimeSeconds(0);
    std::array<unsigned,2> counts{};
    std::vector<std::uint8_t> unlitPixels;
    if (localLighting) {
        for (auto& light : scene.lights) light.intensity = 0;
        if (!renderer.uploadImportedScene(scene) || !renderer.waitForImportedSceneUploads()) return false;
        for (int frame = 0; frame < 24; ++frame) renderer.renderFrame(camera);
        if (!renderer.prepareFrameCapture()) return false;
        renderer.renderFrame(camera);
        unsigned width = 0, height = 0;
        if (!renderer.captureFrameRgb(unlitPixels, width, height)) return false;
        for (unsigned i = 0; i < scene.lights.size(); ++i)
            scene.lights[i].intensity = i == 0 || i == 63 ? 8.0f : 0.00001f;
    }
    scene.rigidAnimations.emplace_back(); // identity pose exercises direct replay
    for (int direct = 0; direct < 2; ++direct) {
      scene.packedDraws[1].rigidAnimationIndex = direct ? 0u : 0xffffffffu;
      for (int twoSided = 0; twoSided < 2; ++twoSided) {
        for (unsigned i = 4; i < 8; ++i)
            scene.packedVertices[i].flags = twoSided ? kImportedSceneMaterialFlagTwoSided : 0;
        if (!renderer.uploadImportedScene(scene) || !renderer.waitForImportedSceneUploads()) return false;
        for (int frame = 0; frame < 24; ++frame) renderer.renderFrame(camera);
        if (!renderer.prepareFrameCapture()) return false;
        renderer.renderFrame(camera);
        std::vector<std::uint8_t> pixels; unsigned width=0,height=0;
        if (!renderer.captureFrameRgb(pixels,width,height)) return false;
        counts = {};
        unsigned locallyLitPixels = 0;
        for (unsigned y = height/2; y < height; ++y) {
            for (unsigned x = 0; x < width; ++x) {
                const auto i = (std::size_t(y)*width+x)*3;
                if (localLighting && pixels[i] > pixels[i+1]+25 &&
                    pixels[i] > pixels[i+2]+25 && pixels[i] > unlitPixels[i]+10)
                    ++locallyLitPixels;
                counts[0] += pixels[i] > pixels[i+1]+25 && pixels[i] > pixels[i+2]+25;
                counts[1] += pixels[i+1] > pixels[i]+25 && pixels[i+1] > pixels[i+2]+25;
            }
        }
        std::cerr << "reflection sidedness direct=" << direct << " twoSided=" << twoSided << ": red=" << counts[0]
                  << " green=" << counts[1] << '\n';
        if (const char* path = std::getenv("ODAI_REFLECTION_SMOKE_CAPTURE"))
            renderer.captureFrameToFile(std::string(path) + (localLighting ? ".lit" : "") + (twoSided ? ".both.ppm" : ".single.ppm"));
        if (counts[0] < 30 || (twoSided && counts[1] < 30)) return false;
        if (localLighting && locallyLitPixels < 30) {
            std::cerr << "local lights failed to illuminate mirrored panel: " << locallyLitPixels << '\n';
            return false;
        }
        const char* control = std::getenv("ODAI_REFLECTION_MATERIAL_CULLING");
        if (!twoSided && !std::getenv("ODAI_DEBUG_NO_CULL") &&
            (!control || control[0] != '0') && counts[1] > 5) return false;
      }
    }
    renderer.setAutoExposureEnabled(true);
    return true;
}

// Exercise suspension with live frames in between, and cancellation before
// each private stage commits. All source tags use the same renderer path.
bool verifyChunkContinuations(odai::render::Renderer& renderer) {
    using namespace odai::render;
    const auto baseline = renderer.liveImportedSceneChunkCount();
    CameraPose camera{};
    camera.z = 4; camera.yawDegrees = -90;
    for (const auto* tag : {"morrowind", "oblivion", "fallout3", "newvegas", "skyrim"}) {
        auto scene = makeSyntheticScene();
        scene.sourceTag = tag;
        // Force several vertex and transfer steps even for this small fixture.
        scene.packedVertices.resize(8192, scene.packedVertices.front());
        const auto keys = odai::importer::prepareImportedTextureKeys(scene.textures);
        for (const auto cancelAt : {ImportedUploadStage::Textures, ImportedUploadStage::Vertices,
                                  ImportedUploadStage::Draws, ImportedUploadStage::Arena, ImportedUploadStage::Geometry,
                                  ImportedUploadStage::Publish}) {
            auto geometry = prepareImportedSceneGeometry(scene, false);
            auto upload = renderer.beginImportedSceneChunk(scene, keys, &geometry);
            bool reached = false;
            for (unsigned step = 0; step < 300; ++step) {
                const auto progress = renderer.advanceImportedSceneChunk(upload);
                if (progress.status != ImportedUploadStatus::Pending) return false;
                if (renderer.liveImportedSceneChunkCount() != baseline) return false;
                if (progress.stage == cancelAt) { reached = true; break; }
                if (progress.stage == ImportedUploadStage::AwaitGpu) {
                    glfwPollEvents(); renderer.renderFrame(camera);
                }
            }
            if (!reached) return false;
            upload.reset();
            if (renderer.liveImportedSceneChunkCount() != baseline) return false;
        }
        auto geometry = prepareImportedSceneGeometry(scene, false);
        auto upload = renderer.beginImportedSceneChunk(scene, keys, &geometry);
        bool complete = false;
        unsigned steps = 0;
        for (; steps < 300; ++steps) {
            const auto progress = renderer.advanceImportedSceneChunk(upload);
            if (progress.status == ImportedUploadStatus::Failed) return false;
            if (progress.status == ImportedUploadStatus::Complete) {
                if (progress.chunkIndex == Renderer::kInvalidImportedChunkIndex ||
                    !renderer.isImportedSceneChunkReady(progress.chunkIndex)) return false;
                // Polling a completed continuation must retain its own result,
                // even after another upload changes the backend's last index.
                const auto other = renderer.addImportedSceneChunk(scene, keys);
                if (other == Renderer::kInvalidImportedChunkIndex) return false;
                const auto repeated = renderer.advanceImportedSceneChunk(upload);
                if (repeated.status != ImportedUploadStatus::Complete ||
                    repeated.chunkIndex != progress.chunkIndex) return false;
                renderer.removeImportedSceneChunk(other);
                renderer.removeImportedSceneChunk(progress.chunkIndex);
                complete = true;
                break;
            }
            if (renderer.liveImportedSceneChunkCount() != baseline) return false;
            glfwPollEvents(); renderer.renderFrame(camera);
        }
        if (!complete || steps < 10 || renderer.liveImportedSceneChunkCount() != baseline) return false;
    }
    // A whole-scene replacement invalidates even already allocated private
    // ranges. Old guards must not release the replacement scene's recycled slots.
    auto scene = makeSyntheticScene();
    auto geometry = prepareImportedSceneGeometry(scene, false);
    auto upload = renderer.beginImportedSceneChunk(scene, {}, &geometry);
    for (unsigned step = 0; step < 300; ++step) {
        const auto progress = renderer.advanceImportedSceneChunk(upload);
        if (progress.status != ImportedUploadStatus::Pending) return false;
        if (progress.stage == ImportedUploadStage::Geometry) break;
        if (step == 299) return false;
    }
    if (!renderer.uploadImportedScene(scene)) return false;
    if (renderer.advanceImportedSceneChunk(upload).status != ImportedUploadStatus::Failed ||
        renderer.liveImportedSceneChunkCount() != 1) return false;
    return renderer.waitForImportedSceneUploads() && renderer.isImportedSceneChunkReady(0);
}

bool verifyTerrainContinuation(odai::render::Renderer& renderer) {
    using namespace odai::importer;
    const std::array<std::array<std::uint8_t, 3>, 10> colors{{
        {0,0,0}, {255,0,0}, {0,255,0}, {0,0,255}, {255,255,0},
        {0,255,255}, {255,0,255}, {255,255,255}, {255,0,0}, {0,0,255}}};
    const std::array<float, 9> weights{0.2f,0.4f,0.6f,0.2f,0.4f,0.6f,0.2f,0.4f,0.6f};
    std::array<float,3> expected{};
    for (std::size_t layer = 0; layer < weights.size(); ++layer)
        for (int channel = 0; channel < 3; ++channel)
            expected[channel] = std::lerp(expected[channel], colors[layer+1][channel] / 255.f, weights[layer]);
    const auto encode = [](float value) -> std::uint8_t {
        return std::uint8_t(std::lround(255.f * (value <= 0.0031308f ? value * 12.92f :
            1.055f * std::pow(value, 1.f/2.4f) - 0.055f)));
    };
    const auto makeScene = [&](bool continuation) {
        ImportedScene scene;
        scene.alphaFlagsAuthored = true;
        for (std::size_t i = 0; i < (continuation ? colors.size() : 1u); ++i) {
            ImportedSceneTexture texture;
            texture.width = texture.height = texture.mipLevelCount = 1;
            texture.format = TextureFormat::RGBA8Srgb;
            texture.rgba8 = continuation
                ? std::vector<std::uint8_t>{colors[i][0],colors[i][1],colors[i][2],255}
                : std::vector<std::uint8_t>{encode(expected[0]),encode(expected[1]),encode(expected[2]),255};
            texture.sourcePath = "synthetic/continuation_" + std::to_string(i);
            scene.textures.push_back(std::move(texture));
        }
        ImportedSceneMesh mesh;
        mesh.name = "terrain";
        for (int pass = 0; pass < (continuation ? 3 : 1); ++pass) {
            const auto base = std::uint32_t(mesh.vertices.size());
            for (const auto& position : std::array<std::array<float,3>,4>{{
                    {-4,0,4}, {4,0,4}, {4,0,-4}, {-4,0,-4}}}) {
                ImportedSceneVertex vertex;
                std::copy(position.begin(),position.end(),vertex.position);
                vertex.normal[1] = 1;
                vertex.color[0] = vertex.color[1] = vertex.color[2] = 1;
                if (continuation)
                    for (int slot = 0; slot < 4 && pass*4+slot < 9; ++slot) {
                        vertex.layerTextureIndex[slot] = pass*4+slot+1;
                        vertex.layerWeight[slot] = weights[pass*4+slot];
                    }
                mesh.vertices.push_back(vertex);
            }
            ImportedSceneMeshPart part;
            part.firstIndex = std::uint32_t(mesh.indices.size());
            part.indexCount = 6;
            part.textureIndex = 0;
            part.alphaBlend = pass > 0;
            mesh.indices.insert(mesh.indices.end(), {base,base+1,base+2,base,base+2,base+3});
            mesh.parts.push_back(part);
        }
        scene.meshes.push_back(std::move(mesh));
        buildImportedScenePackedRenderData(scene);
        for (auto& vertex : scene.packedVertices) vertex.flags |= kImportedSceneMaterialFlagUnlit;
        return scene;
    };
    renderer.setDebugView(odai::render::DebugView::Off);
    renderer.setAutoExposureEnabled(false);
    renderer.setImportedSceneInteriorMode(true);
    std::array<std::array<int,3>,2> samples{};
    for (int mode = 0; mode < 2; ++mode) {
        auto scene = makeScene(mode == 1);
        if (!renderer.uploadImportedScene(scene) || !renderer.waitForImportedSceneUploads()) return false;
        odai::render::CameraPose camera;
        camera.y = 8;
        camera.yawDegrees = -90;
        camera.pitchDegrees = -89.9f;
        for (int frame = 0; frame < 8; ++frame) renderer.renderFrame(camera);
        if (!renderer.prepareFrameCapture()) return false;
        renderer.renderFrame(camera);
        std::vector<std::uint8_t> pixels; unsigned width=0,height=0;
        if (!renderer.captureFrameRgb(pixels,width,height)) return false;
        for (int channel=0;channel<3;++channel)
            samples[mode][channel]=pixels[((height/2)*width+width/2)*3+channel];
    }
    renderer.setImportedSceneInteriorMode(false);
    bool passed = true;
    for (int channel=0;channel<3;++channel)
        passed &= std::abs(samples[0][channel]-samples[1][channel]) <= 5;
    std::cerr << "terrain nine-layer reference=" << samples[0][0] << ',' << samples[0][1] << ',' << samples[0][2]
              << " continuation=" << samples[1][0] << ',' << samples[1][1] << ',' << samples[1][2] << '\n';
    return passed;
}

int main(int argc, char** argv) {
    const bool reflectionMsaa4 = argc == 2 && std::string(argv[1]) == "--reflection-msaa4";
    if (argc > 1 && !reflectionMsaa4) return 2;
#if defined(__linux__)
    setenv("ODAI_FNV_TERRAIN_BLEND", "0,520,170,0", 1);
    // CI supplies an Xvfb display; prefer it even when a stale Wayland
    // environment variable is inherited by the test process.
    glfwInitHint(GLFW_PLATFORM, GLFW_PLATFORM_X11);
#endif
    if (glfwInit() != GLFW_TRUE) {
        std::cerr << "GLFW initialization failed\n";
        return 1;
    }
    glfwWindowHint(GLFW_CLIENT_API, GLFW_NO_API);
    glfwWindowHint(GLFW_VISIBLE, GLFW_FALSE);
    GLFWwindow* window = glfwCreateWindow(320, 180, "odai imported-scene smoke", nullptr, nullptr);
    if (window == nullptr) {
        std::cerr << "hidden GLFW window creation failed\n";
        glfwTerminate();
        return 1;
    }

    bool passed = false;
    {
        odai::render::Renderer renderer;
        renderer.setMsaaSamples(reflectionMsaa4 ? 4 : 1);
        renderer.setTaaEnabled(reflectionMsaa4);
        if (!renderer.init(window)) {
            std::cerr << "Vulkan renderer initialization failed\n";
        } else if (!renderer.waterNormalAssetReady()) {
            std::cerr << "Packaged water normal asset was not loaded\n";
        } else if (reflectionMsaa4) {
            passed = runReflectionSidednessFixture(renderer) &&
                     runReflectionSidednessFixture(renderer, true);
            const auto timings = renderer.benchmarkGpuPassTimings();
            const auto reflection = timings[25]; // gpu_reflection_ms
            if (!reflection.has_value() || *reflection <= 0.0f) {
                std::cerr << "4x MSAA did not execute a planar reflection pass\n";
                passed = false;
            }
        } else if (!verifyFailedArenaGrowth(renderer)) {
            std::cerr << "failed arena growth retirement/retry failed\n";
        } else if (!renderer.uploadImportedScene(makeSyntheticScene())) {
            std::cerr << "synthetic ImportedScene upload failed\n";
        } else {
            // Prepared keys preserve content identity and reference counting;
            // malformed key counts must leave the previously bound set intact.
            bool textureKeysValid = true;
            const unsigned textureInstance = odai::render::kMaxSkinnedInstances - 1u;
            std::vector<odai::importer::ImportedSceneTexture> textures{makeSyntheticScene().textures.front()};
            auto keys = odai::importer::prepareImportedTextureKeys(textures);
            const auto firstSlots = renderer.uploadSkinnedActorTextures(textureInstance, textures, keys);
            const auto reusedSlots = renderer.uploadSkinnedActorTextures(textureInstance, textures, keys);
            if (firstSlots.empty() || firstSlots[0] == 0xffffffffu || firstSlots != reusedSlots) textureKeysValid = false;
            auto malformed = keys; malformed.push_back("extra");
            const auto rejected = renderer.uploadSkinnedActorTextures(textureInstance, textures, malformed);
            if (rejected.size() != 1 || rejected[0] != 0xffffffffu) textureKeysValid = false;
            textures[0].rgba8[0] ^= 0xff;
            keys = odai::importer::prepareImportedTextureKeys(textures);
            const auto changedSlots = renderer.uploadSkinnedActorTextures(textureInstance, textures, keys);
            if (changedSlots.empty() || changedSlots[0] == 0xffffffffu || changedSlots[0] == firstSlots[0]) textureKeysValid = false;
            // A batch retains references across calls, caches cost no bytes,
            // and an oversized texture progresses alone. Restarting a partial
            // set must safely replace its references before slot reuse.
            auto batchTexture = textures.front();
            batchTexture.sourcePath = "synthetic/actor-budget-a";
            batchTexture.rgba8[0] ^= 0x35;
            auto secondTexture = batchTexture;
            secondTexture.sourcePath = "synthetic/actor-budget-b";
            auto thirdTexture = batchTexture;
            thirdTexture.sourcePath = "synthetic/actor-budget-c";
            std::vector<odai::importer::ImportedSceneTexture> batchTextures{
                batchTexture, batchTexture, secondTexture, thirdTexture};
            auto batchKeys = odai::importer::prepareImportedTextureKeys(batchTextures);
            std::size_t cursor = 0;
            const std::size_t budget = batchTexture.rgba8.size();
            const auto batch0 = renderer.uploadSkinnedActorTextures(
                textureInstance, batchTextures, batchKeys, budget, &cursor);
            textureKeysValid = textureKeysValid && cursor == 2 &&
                batch0[0] != 0xffffffffu && batch0[0] == batch0[1] && batch0[2] == 0xffffffffu;
            const auto batch1 = renderer.uploadSkinnedActorTextures(
                textureInstance, batchTextures, batchKeys, budget, &cursor);
            textureKeysValid = textureKeysValid && cursor == 3 && batch1[2] != 0xffffffffu;
            const auto batch2 = renderer.uploadSkinnedActorTextures(
                textureInstance, batchTextures, batchKeys, 1, &cursor);
            textureKeysValid = textureKeysValid && cursor == 4 && batch2[3] != 0xffffffffu;
            cursor = 0;
            const auto restarted = renderer.uploadSkinnedActorTextures(
                textureInstance, batchTextures, batchKeys, 1, &cursor);
            textureKeysValid = textureKeysValid && cursor == 4 && restarted[0] == batch0[0] &&
                restarted[2] == batch1[2] && restarted[3] == batch2[3];
            // Time-slice work count applies even when every image is cached.
            cursor = 0;
            const auto limited = renderer.uploadSkinnedActorTextures(
                textureInstance, batchTextures, batchKeys, budget, &cursor, 1);
            textureKeysValid = textureKeysValid && cursor == 1 && limited[0] == restarted[0];
            const auto continued = renderer.uploadSkinnedActorTextures(
                textureInstance, batchTextures, batchKeys, budget, &cursor, 1);
            textureKeysValid = textureKeysValid && cursor == 2 && continued[1] == limited[0];
            // Interrupt after one new image and replace the entire pending set.
            batchTextures[0].sourcePath = "synthetic/actor-budget-interrupted";
            batchTextures[1].sourcePath = "synthetic/actor-budget-interrupted-next";
            batchKeys = odai::importer::prepareImportedTextureKeys(batchTextures);
            cursor = 0;
            renderer.uploadSkinnedActorTextures(textureInstance, batchTextures, batchKeys, 1, &cursor);
            textureKeysValid = textureKeysValid && cursor == 1;
            const auto replaced = renderer.uploadSkinnedActorTextures(textureInstance, textures, keys);
            textureKeysValid = textureKeysValid && replaced[0] != 0xffffffffu &&
                renderer.uploadSkinnedActorTextures(textureInstance, textures, keys) == replaced;
            odai::render::CameraPose camera{};
            camera.z = 4.0f;
            camera.yawDegrees = -90.0f;
            camera.fovDegrees = 60.0f;
            bool streamingValid = renderer.waitForImportedSceneUploads() &&
                renderer.isImportedSceneChunkReady(0);
            bool timingValid = true;
            std::vector<std::uint64_t> submissions;
            std::uint64_t lastAttempt = 0, lastGpuSample = 0;
            for (int frame = 0; frame < 8; ++frame) {
                renderer.setVisualTimeSeconds(float(frame)*.25f);
                camera.x=float(frame)*.025f;
                if (frame == 1) renderer.setImportedSceneChunkLodTransition(0, 0.25f, 1.0f, 42.0f);
                if (frame == 2) renderer.setImportedSceneChunkLodTransition(0, 0.75f, -1.0f, 42.0f);
                if (frame == 3) {
                    renderer.removeImportedSceneChunk(0);
                    streamingValid = streamingValid && !renderer.isImportedSceneChunkReady(0);
                    renderer.setImportedSceneChunkLodTransition(0, 0.5f, 1.0f, 42.0f);
                }
                if(frame==4 && [&] {
                    const auto scene = makeSyntheticScene();
                    const auto keys = odai::importer::prepareImportedTextureKeys(scene.textures);
                    auto geometry = odai::render::prepareImportedSceneGeometry(scene, odai::importer::importedSceneSourceTagIsInterior(scene.sourceTag));
                    return renderer.addImportedSceneChunk(scene, keys, &geometry);
                }()==odai::render::Renderer::kInvalidImportedChunkIndex) {
                    std::cerr<<"animated material/mist streaming reload failed\n";break;
                }
                if(frame==7 && !renderer.prepareFrameCapture())break;
                glfwPollEvents();
                renderer.renderFrame(camera);
                const auto timing = renderer.framePacingStats();
                timingValid = timingValid && timing.renderAttempt > lastAttempt;
                lastAttempt = timing.renderAttempt;
                for (const float wait : {timing.cpuWaitFrameSlotMs, timing.cpuWaitAcquireMs,
                                        timing.cpuWaitPresentMs, timing.cpuWaitTransferMs}) {
                    timingValid = timingValid && std::isfinite(wait) && wait >= 0;
                }
                if (renderer.benchmarkGpuSampleSerial() != lastGpuSample) {
                    lastGpuSample = renderer.benchmarkGpuSampleSerial();
                    timingValid = timingValid && std::find(submissions.begin(), submissions.end(),
                        renderer.benchmarkGpuSubmissionId()) != submissions.end();
                }
                if (timing.submissionId) submissions.push_back(timing.submissionId);
                timingValid = timingValid && (!timing.presentAccepted || timing.submissionId != 0);
            }
            std::vector<std::uint8_t> rgb;
            std::uint32_t width = 0;
            std::uint32_t height = 0;
            passed = textureKeysValid && timingValid && streamingValid && renderer.captureFrameRgb(rgb, width, height) && width > 0 && height > 0 &&
                rgb.size() == static_cast<std::size_t>(width) * height * 3u &&
                std::any_of(rgb.begin(), rgb.end(), [](std::uint8_t value) { return value != 0; });
            if (!passed) {
                std::cerr << "rendered frame capture was empty or invalid\n";
            }
            if (passed) {
                passed = verifyChunkContinuations(renderer);
                if (!passed) std::cerr << "chunk continuation/cancellation failed\n";
            }
            if (passed) passed = verifyFrameCommandBufferReuse(renderer, camera);
            if (passed) passed = verifyOblivionBillboardPreview(renderer);
            if (passed) passed = verifyOblivionBillboardPreview(renderer, true);
            if (passed) passed = verifyTes3TextureMapping(renderer);
            if (passed) passed = verifyTes3TerrainQuality(renderer);
            if (passed) passed = verifyTerrainContinuation(renderer);
            for (const bool tes4Optics : {false, true}) if (passed) {
                renderer.setVisualTimeSeconds(0.0f);
                auto terrain = makeMorrowindTerrainScene();
                if (tes4Optics) {
                    // TES4 supplies DATA optics without a Skyrim normal map.
                    // Exercise fallback animation, repeatability and depth
                    // with authored material selection enabled as well.
                    for (auto& patch : terrain.waterPatches) {
                        patch.appearance.shallow[0] = 0.01f;
                        patch.appearance.shallow[1] = 0.03f;
                        patch.appearance.shallow[2] = 0.05f;
                        patch.appearance.shallow[3] = 1.0f;
                        patch.appearance.deep[0] = 0.02f;
                        patch.appearance.deep[1] = 0.04f;
                        patch.appearance.deep[2] = 0.06f;
                        patch.appearance.deep[3] = 1.0f;
                        std::fill_n(patch.appearance.reflection, 3, 1.0f);
                        patch.appearance.reflection[3] = 0.15f;
                        patch.appearance.optics[0] = -8192;
                        patch.appearance.optics[1] = 1024;
                        patch.appearance.optics[2] = 1;
                        patch.appearance.optics[3] = 0.9f;
                        patch.appearance.lighting[0] = 15;
                        patch.appearance.lighting[1] = 15;
                        patch.appearance.lighting[2] = 1;
                        patch.appearance.lighting[3] = 0.1f;
                    }
                }
                const bool materialIndicesValid = std::all_of(
                    terrain.packedVertices.begin(), terrain.packedVertices.end(),
                    [&](const odai::importer::ImportedScenePackedVertex& vertex) {
                        if (vertex.textureIndex >= terrain.textures.size()) return false;
                        for (const std::uint32_t layer : vertex.layerTextureIndex) {
                            if (layer != odai::importer::kImportedSceneNoTerrainLayer &&
                                layer >= terrain.textures.size()) return false;
                        }
                        return true;
                    });
                if (terrain.textures.size() != 3u || terrain.packedDraws.size() < 3u ||
                    terrain.sourceLandscapeCellCount == 0u || !materialIndicesValid ||
                    !renderer.uploadImportedScene(terrain) ||
                    !renderer.waitForImportedSceneUploads()) {
                    std::cerr << "Morrowind LAND terrain draw was not uploaded\n";
                    passed = false;
                } else {
                    camera = {};
                    camera.x = 4096.0f;
                    camera.y = 1200.0f;
                    camera.z = 600.0f;
                    camera.yawDegrees = -90.0f;
                    camera.pitchDegrees = -30.0f;
                    camera.fovDegrees = 60.0f;
                    for (int frame = 0; frame < 8; ++frame) {
                        glfwPollEvents();
                        renderer.renderFrame(camera);
                    }
                    // Timestamp readback trails submission. Drain until the
                    // measured frame actually contains the water fixture.
                    for (int frame = 0; frame < 24 &&
                         renderer.benchmarkWaterGpuMs() <= 0.0f; ++frame) {
                        renderer.renderFrame(camera);
                    }
                    if (!renderer.prepareFrameCapture()) {
                        passed = false;
                    }
                    if (passed) renderer.renderFrame(camera);
                    rgb.clear();
                    passed = passed && renderer.captureFrameRgb(rgb, width, height) &&
                        rgb.size() == static_cast<std::size_t>(width) * height * 3u &&
                        std::any_of(rgb.begin(), rgb.end(), [](std::uint8_t value) { return value != 0; });
                    if (!passed) std::cerr << "Morrowind LAND terrain frame capture failed\n";
                    if (passed) {
                        const auto waterDraws = renderer.benchmarkWaterDrawCalls();
                        const auto waterCpuMs = renderer.benchmarkWaterCpuRecordMs();
                        const auto waterGpuMs = renderer.benchmarkWaterGpuMs();
                        const auto waterBytes = renderer.benchmarkWaterGeometryBytes();
                        std::cerr << "water baseline: draws=" << waterDraws
                                  << " cpuRecordMs=" << waterCpuMs
                                  << " gpuDrawMs=" << waterGpuMs
                                  << " gpuFrameMs=" << renderer.benchmarkGpuFrameMs()
                                  << " gpuSample=" << renderer.benchmarkGpuSampleSerial()
                                  << " geometryBytes=" << waterBytes << '\n';
                        passed = waterDraws == 1u && waterBytes > 0u &&
                            std::isfinite(waterCpuMs) && waterCpuMs >= 0.0f &&
                            std::isfinite(waterGpuMs) && waterGpuMs > 0.0f;
                    }
                    if (passed) {
                        const auto withWater = rgb;
                        renderer.setVisualTimeSeconds(20.0f);
                        passed = renderer.prepareFrameCapture();
                        if (passed) {
                            renderer.renderFrame(camera);
                            rgb.clear();
                            passed = renderer.captureFrameRgb(rgb, width, height) &&
                                rgb.size() == withWater.size() && rgb != withWater;
                        }
                        if (!passed) std::cerr << "Water animation did not change the rendered surface\n";
                        if (passed) {
                            const auto animatedWater = rgb;
                            if (const char* capturePath = std::getenv("ODAI_WATER_SMOKE_CAPTURE")) {
                                renderer.captureFrameToFile(capturePath);
                            }
                            const auto drawsWithWater = renderer.benchmarkDrawCalls();
                            renderer.setWaterRenderingEnabled(false);
                            passed = !renderer.waterRenderingEnabled() && renderer.prepareFrameCapture();
                            if (passed) {
                                renderer.renderFrame(camera);
                                rgb.clear();
                                passed = renderer.captureFrameRgb(rgb, width, height) &&
                                    renderer.benchmarkDrawCalls() < drawsWithWater &&
                                    rgb.size() == animatedWater.size() && rgb != animatedWater;
                                if (passed) {
                                    const auto pixel = [&](const std::vector<std::uint8_t>& image,
                                                           std::uint32_t x, std::uint32_t y) {
                                        return image.data() + (static_cast<std::size_t>(y) * width + x) * 3u;
                                    };
                                    // The crest at the upper left is above the
                                    // authored water plane; the centre is a
                                    // submerged part of the same LAND fixture.
                                    const auto* crestOn = pixel(animatedWater, width * 90u / 320u,
                                                                 height * 22u / 180u);
                                    const auto* crestOff = pixel(rgb, width * 90u / 320u,
                                                                  height * 22u / 180u);
                                    const auto* bottomOn = pixel(animatedWater, width / 2u, height / 2u);
                                    const auto* bottomOff = pixel(rgb, width / 2u, height / 2u);
                                    const auto difference = [](const std::uint8_t* a, const std::uint8_t* b) {
                                        return std::abs(int(a[0]) - int(b[0])) +
                                            std::abs(int(a[1]) - int(b[1])) +
                                            std::abs(int(a[2]) - int(b[2]));
                                    };
                                    passed = crestOff[1] > crestOff[0] &&
                                        crestOff[1] > crestOff[2] &&
                                        difference(crestOn, crestOff) <= 8 &&
                                        difference(bottomOn, bottomOff) > 20;
                                }
                                if (passed) {
                                    if (const char* capturePath = std::getenv("ODAI_WATER_SMOKE_CAPTURE")) {
                                        renderer.captureFrameToFile(std::string(capturePath) + ".off.ppm");
                                    }
                                }
                            }
                            if (!passed) std::cerr << "Water disable did not remove its draw and image contribution\n";
                            renderer.setWaterRenderingEnabled(true);
                            if (passed) {
                                passed = renderer.waterRenderingEnabled() &&
                                    renderer.prepareFrameCapture();
                                if (passed) {
                                    renderer.renderFrame(camera);
                                    rgb.clear();
                                    passed = renderer.captureFrameRgb(rgb, width, height);
                                    if (passed) {
                                        if (const char* capturePath = std::getenv("ODAI_WATER_SMOKE_CAPTURE")) {
                                            renderer.captureFrameToFile(std::string(capturePath) + ".repeat.ppm");
                                        }
                                        passed = rgb.size() == animatedWater.size() &&
                                            std::equal(rgb.begin(), rgb.end(), animatedWater.begin(),
                                                [](std::uint8_t a, std::uint8_t b) {
                                                    return std::abs(int(a) - int(b)) <= 1;
                                                });
                                    }
                                }
                                if (!passed) std::cerr << "Repeating water time did not reproduce the image\n";
                            }
                        }
                    }
                }
            }
        }
        if (passed && !reflectionMsaa4) passed = runReflectionSidednessFixture(renderer);
        if (passed && !reflectionMsaa4) passed = runReflectionSidednessFixture(renderer, true);
        if (passed && !reflectionMsaa4) passed = runImportedGiFixture(renderer);
        if (passed && !reflectionMsaa4) passed = runReliefFixture(renderer);
    }

    glfwDestroyWindow(window);
    glfwTerminate();
    return passed ? 0 : 1;
}
