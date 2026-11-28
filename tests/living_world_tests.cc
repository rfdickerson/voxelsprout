#include "bethesda/bethesda_session.h"
#include "bethesda/gameplay_catalog.h"
#include "bethesda/living_world.h"
#include "bethesda/save_game.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <future>

#ifdef NDEBUG
#undef assert
#define assert(expression)                                                        \
    do {                                                                          \
        if (!(expression)) {                                                      \
            std::cerr << "living-world check failed: " #expression << " at "    \
                      << __FILE__ << ':' << __LINE__ << '\n';                     \
            std::abort();                                                         \
        }                                                                         \
    } while (false)
#endif

namespace {

using namespace odai::bethesda;

ObjectId reference(std::uint32_t id) {
    return ObjectId::persistent(makeTes3ReferenceKey("morrowind.esm", id));
}

RuntimeSpaceState balmoraSpace() {
    RuntimeSpaceState space;
    space.kind = RuntimeSpaceKind::Exterior;
    space.worldspace = makeTes3RecordKey("WRLD", "vardenfell");
    space.gridX = -3;
    space.gridZ = -2;
    return space;
}

RuntimeObject object(
    ObjectId id, std::string type, std::string base,
    RuntimeObjectKind kind, std::array<double, 3> position) {
    RuntimeObject value;
    value.id = std::move(id);
    value.base = makeTes3RecordKey(std::move(type), std::move(base));
    value.kind = kind;
    value.transform.position = position;
    value.originSpace = balmoraSpace();
    value.currentSpace = balmoraSpace();
    if (kind == RuntimeObjectKind::Actor) value.actorValues.emplace();
    return value;
}

ActivityAnchor anchor(
    ObjectId id, ActivityAnchorKind kind, std::array<double, 3> position,
    std::uint32_t capacity = 1u) {
    ActivityAnchor value;
    value.object = std::move(id);
    value.kind = kind;
    value.space = balmoraSpace();
    value.position = position;
    value.capacity = capacity;
    return value;
}

GameplayCellPayload balmoraPayload() {
    GameplayCellPayload payload;
    payload.contentFingerprint = "balmora-living-fixture";
    payload.space = balmoraSpace();
    payload.anchors = {
        anchor(reference(100u), ActivityAnchorKind::Bed, {0.0, 0.0, 0.0}, 4u),
        anchor(reference(101u), ActivityAnchorKind::Meal, {10.0, 0.0, 0.0}, 4u),
        anchor(reference(102u), ActivityAnchorKind::ShopCounter, {20.0, 0.0, 0.0}, 2u),
        anchor(reference(103u), ActivityAnchorKind::Tavern, {30.0, 0.0, 0.0}, 4u),
        anchor(reference(104u), ActivityAnchorKind::Patrol, {40.0, 0.0, 0.0}, 2u),
        anchor(reference(105u), ActivityAnchorKind::Worship, {50.0, 0.0, 0.0}, 1u),
    };
    ActorArchetype merchant;
    merchant.actor = reference(1u);
    merchant.base = makeTes3RecordKey("NPC_", "balmora_merchant");
    merchant.homeSpace = balmoraSpace();
    merchant.roles = ActorRole::Citizen | ActorRole::Merchant;
    merchant.authoredPackages.push_back(BehaviorPackage{
        "tes3:temple-duty", BehaviorPackageSource::AuthoredTes3,
        RuntimeActivityKind::Worship, ActivityAnchorKind::Worship,
        reference(105u), 540u, 600u, 100, true, "authored temple duty"});
    ActorArchetype citizen;
    citizen.actor = reference(2u);
    citizen.base = makeTes3RecordKey("NPC_", "balmora_citizen");
    citizen.homeSpace = balmoraSpace();
    citizen.roles = ActorRole::Citizen | ActorRole::Merchant;
    citizen.authoredPosition = {5.0, 0.0, 0.0};
    ActorArchetype guard;
    guard.actor = reference(3u);
    guard.base = makeTes3RecordKey("NPC_", "balmora_guard");
    guard.homeSpace = balmoraSpace();
    guard.roles = ActorRole::Citizen | ActorRole::Guard;
    guard.authoredPosition = {40.0, 0.0, 0.0};
    payload.actors = {merchant, citizen, guard};
    payload.physicsPolicies.push_back(PhysicsPolicy{
        reference(200u), PhysicsClassification::Breakable, 2.0f,
        false, true, false, false});
    payload.physicsPolicies.push_back(PhysicsPolicy{
        reference(201u), PhysicsClassification::Breakable, 1.0f,
        true, true, false, true});
    return payload;
}

void addFixtureObjects(BethesdaWorld& world) {
    std::string error;
    assert(world.addInitialObject(object(reference(1u), "NPC_", "balmora_merchant",
        RuntimeObjectKind::Actor, {0.0, 0.0, 0.0}), error));
    assert(world.addInitialObject(object(reference(2u), "NPC_", "balmora_citizen",
        RuntimeObjectKind::Actor, {5.0, 0.0, 0.0}), error));
    assert(world.addInitialObject(object(reference(3u), "NPC_", "balmora_guard",
        RuntimeObjectKind::Actor, {40.0, 0.0, 0.0}), error));
    for (std::uint32_t id = 100u; id <= 105u; ++id) {
        assert(world.addInitialObject(object(reference(id), "ACTI", "anchor_" +
            std::to_string(id), RuntimeObjectKind::Activator,
            {static_cast<double>((id - 100u) * 10u), 0.0, 0.0}), error));
    }
    assert(world.addInitialObject(object(reference(200u), "MISC", "breakable_crate",
        RuntimeObjectKind::Item, {70.0, 5.0, 0.0}), error));
    assert(world.addInitialObject(object(reference(201u), "MISC", "quest_vase",
        RuntimeObjectKind::Item, {75.0, 5.0, 0.0}), error));
}

}  // namespace

int main() {
    // Independent minute-scan oracle covers half-open edges, all-day intervals,
    // midnight wrapping and the complete uint16 input domain of the old helper.
    const auto active = [](unsigned start, unsigned end, unsigned minute) {
        return start == end || (start < end ? minute >= start && minute < end
                                           : minute >= start || minute < end);
    };
    const auto checkOverlap = [&](std::uint16_t a, std::uint16_t b,
                                  std::uint16_t c, std::uint16_t d) {
        bool expected = false;
        for (unsigned minute = 0; minute < 1440; ++minute)
            expected |= active(a, b, minute) && active(c, d, minute);
        assert(odai::bethesda::scheduleIntervalsOverlap(a, b, c, d) == expected);
    };
    for (auto a : {0, 1, 719, 720, 1439, 1440, 1441, 65535})
        for (auto b : {0, 1, 719, 720, 1439, 1440, 1441, 65535})
            for (auto c : {0, 1, 719, 720, 1439, 1440, 1441, 65535})
                for (auto d : {0, 1, 719, 720, 1439, 1440, 1441, 65535})
                    checkOverlap(a, b, c, d);
    std::uint32_t seed = 41;
    for (unsigned pair = 0; pair < 4096; ++pair) {
        const auto next = [&] { seed = seed * 1664525u + 1013904223u; return std::uint16_t(seed >> 16); };
        const auto a = next(), b = next(), c = next(), d = next();
        checkOverlap(a, b, c, d);
    }

    using namespace odai::bethesda;
    std::string error;
    GameplayCellPayload payload = balmoraPayload();

    const std::filesystem::path sidecar =
        std::filesystem::temp_directory_path() / "odai-living-world-cell.json";
    assert(saveGameplayCellPayloadAtomic(sidecar, payload, error));
    GameplayCellPayload loaded;
    assert(loadGameplayCellPayload(
        sidecar, payload.contentFingerprint, loaded, error));
    assert(loaded == payload);
    assert(!loadGameplayCellPayload(sidecar, "different-profile", loaded, error));

    const ScheduleCompileResult compiled =
        SystemicScheduleCompiler{}.compile({payload});
    assert(compiled.actors.size() == 3u);
    {
        auto unsorted = payload;
        const auto faction = makeTes3RecordKey("FACT", "a_fixture_faction");
        for (auto& actor : unsorted.actors)
            actor.factions = {makeTes3RecordKey("FACT", "z_other_faction"), faction};
        for (auto& anchor : unsorted.anchors) anchor.faction = faction;
        unsorted.anchors[2].faction = {};
        unsorted.anchors[2].position = {0, 0, 0};
        auto preferred = anchor(reference(999u), ActivityAnchorKind::ShopCounter, {100, 0, 0}, 4);
        preferred.faction = faction;
        unsorted.anchors.push_back(std::move(preferred));
        auto sorted = unsorted;
        for (auto& actor : sorted.actors) std::sort(actor.factions.begin(), actor.factions.end());
        const auto expected = SystemicScheduleCompiler{}.compile({sorted});
        const std::vector<GameplayCellPayload> inputs{unsorted};
        const auto original = inputs;
        const auto borrowed = SystemicScheduleCompiler{}.compile(inputs);
        assert(inputs == original); // no mutation of borrowed cell records
        const auto& merchantEntries = borrowed.actors.at(reference(1u)).entries;
        assert(std::any_of(merchantEntries.begin(), merchantEntries.end(),
            [](const auto& entry) { return entry.anchor == reference(999u); }));
        assert(borrowed.actors == expected.actors && borrowed.diagnostics == expected.diagnostics);
        std::reverse(unsorted.actors.begin(), unsorted.actors.end());
        std::reverse(unsorted.anchors.begin(), unsorted.anchors.end());
        const auto reordered = SystemicScheduleCompiler{}.compile({unsorted, unsorted});
        assert(reordered.actors == expected.actors && reordered.diagnostics == expected.diagnostics);
    }
    {
        LivingWorldSimulation incremental;
        incremental.installCells({payload});
        incremental.upsertCell(payload);
        assert(incremental.cells().size() == 1);
        assert(incremental.schedules().actors == compiled.actors);
        auto changed = payload;
        changed.anchors.front().capacity = 0;
        incremental.upsertCell(changed);
        assert(incremental.cells().front() == changed);
        assert(incremental.schedules().actors == SystemicScheduleCompiler{}.compile({changed}).actors);
        auto appended = changed;
        appended.space.gridX += 1;
        appended.anchors.front().capacity = 2;
        incremental.upsertCell(appended);
        assert(incremental.cells().size() == 2);
        assert(incremental.schedules().actors == SystemicScheduleCompiler{}.compile({changed, appended}).actors);
        // Replacing an earlier cell must still preserve later-cell duplicate
        // precedence, and removing records must expose prior entries correctly.
        changed.anchors.clear();
        incremental.upsertCell(changed);
        assert(incremental.schedules().actors == SystemicScheduleCompiler{}.compile({changed, appended}).actors);
        auto unreachable = payload;
        auto ignored = unreachable.anchors.front();
        ignored.object = reference(999);
        ignored.reachable = false;
        unreachable.anchors.push_back(ignored);
        assert(SystemicScheduleCompiler{}.compile({unreachable}).actors == compiled.actors);
    }
    {
        LivingWorldSimulation live;
        live.installCells({payload});
        auto appended = payload;
        appended.space.gridX += 1;
        appended.anchors.front().capacity = 2;
        const auto snapshot = live.catalogSnapshot();
        auto worker = std::async(std::launch::async, [snapshot, appended] {
            return LivingWorldSimulation::prepareUpsert(snapshot, appended);
        });
        auto prepared = worker.get();
        // Private preparation never changes the live catalog or schedule.
        assert(live.cells() == std::vector<GameplayCellPayload>{payload});
        assert(live.schedules().actors == compiled.actors);
        assert(live.canPublish(prepared));
        assert(live.publishPrepared(prepared));
        assert(live.cells() == (std::vector<GameplayCellPayload>{payload, appended}));
        assert(live.schedules().actors == SystemicScheduleCompiler{}.compile({payload, appended}).actors);
        LivingWorldSimulation baseline;
        baseline.installCells({payload, appended});
        BethesdaWorld preparedWorld, baselineWorld;
        addFixtureObjects(preparedWorld);
        addFixtureObjects(baselineWorld);
        for (const auto minutes : {60u, 120u, 720u, 4320u}) {
            (void)live.advanceGameMinutes(minutes, preparedWorld);
            (void)baseline.advanceGameMinutes(minutes, baselineWorld);
            assert(preparedWorld.applyQueuedCommands().diagnostics.empty());
            assert(baselineWorld.applyQueuedCommands().diagnostics.empty());
            assert(preparedWorld.deterministicHash() == baselineWorld.deterministicHash());
        }
        assert(*prepared.cells == std::vector<GameplayCellPayload>{payload}); // old buffers available for worker retirement
        assert(!live.publishPrepared(prepared)); // cannot replay a consumed result
        auto changed = payload;
        changed.anchors.clear();
        auto replacement = LivingWorldSimulation::prepareUpsert(live.catalogSnapshot(), changed);
        assert(live.publishPrepared(replacement));
        assert(live.cells() == (std::vector<GameplayCellPayload>{changed, appended}));
        assert(live.schedules().actors == SystemicScheduleCompiler{}.compile({changed, appended}).actors);
        const auto unchangedSnapshot = live.catalogSnapshot();
        live.upsertCell(changed);
        assert(live.catalogSnapshot() == unchangedSnapshot);
        auto stale = LivingWorldSimulation::prepareUpsert(live.catalogSnapshot(), payload);
        live.upsertCell(payload); // copy-on-write leaves the worker snapshot unchanged
        assert(stale.expected->front() == changed);
        assert(!live.publishPrepared(stale));
        stale = LivingWorldSimulation::prepareUpsert(live.catalogSnapshot(), appended);
        live.reset();
        assert(!live.publishPrepared(stale));
        assert(live.cells().empty());
        live.installCells({payload});
        stale = LivingWorldSimulation::prepareUpsert(live.catalogSnapshot(), appended);
        live.installCells({payload}); // identical contents still have a new generation
        assert(!live.publishPrepared(stale));
        LivingWorldSimulation empty;
        GameplayCellPayload emptyCell;
        auto emptyPrepared = LivingWorldSimulation::prepareUpsert(empty.catalogSnapshot(), emptyCell);
        assert(empty.publishPrepared(emptyPrepared));
        assert(empty.cells().size() == 1);
        BethesdaSession configured;
        assert(configured.configure({odai::importer::bethesda::BethesdaGame::Morrowind,
            payload.contentFingerprint, "", 11u}, error));
        auto validated = LivingWorldSimulation::prepareUpsert(configured.livingWorld().catalogSnapshot(), payload);
        auto invalid = payload;
        invalid.contentFingerprint = "other-content";
        assert(!configured.publishPreparedGameplayCell(invalid, validated, error));
        assert(configured.livingWorld().cells().empty());
        assert(configured.publishPreparedGameplayCell(payload, validated, error));

    }
    {
        GameplayCellPayload shared = payload;
        shared.actors.resize(2);
        shared.actors[0].roles = ActorRole::Citizen;
        shared.actors[1].roles = ActorRole::Guard;
        for (auto& actor : shared.actors) actor.authoredPackages.clear();
        shared.anchors = {anchor(reference(777), ActivityAnchorKind::Bed, {0, 0, 0}),
                          anchor(reference(777), ActivityAnchorKind::Patrol, {0, 0, 0})};
        const auto schedules = SystemicScheduleCompiler{}.compile({shared});
        const auto& guard = schedules.actors.at(shared.actors[1].actor);
        const auto* midnight = SystemicScheduleCompiler::entryAt(guard, 0);
        const auto* daytime = SystemicScheduleCompiler::entryAt(guard, 600);
        assert(midnight && midnight->activity == RuntimeActivityKind::Idle);
        assert(daytime && daytime->activity == RuntimeActivityKind::Patrol);
        assert(daytime->anchor == reference(777));
    }
    const ActorSchedule& merchantSchedule = compiled.actors.at(reference(1u));
    const ScheduleEntry* atNine =
        SystemicScheduleCompiler::entryAt(merchantSchedule, 9u * 60u);
    assert(atNine != nullptr);
    assert(atNine->source == BehaviorPackageSource::AuthoredTes3);
    assert(atNine->activity == RuntimeActivityKind::Worship);
    assert(atNine->anchor == reference(105u));

    BethesdaSession session;
    assert(session.configure({odai::importer::bethesda::BethesdaGame::Morrowind,
        payload.contentFingerprint, "", 11u}, error));
    addFixtureObjects(session.world());
    assert(session.installGameplayCells({payload}, error));

    // No resident spaces means analytical simulation. At 09:00 the authored
    // TES3 package beats the generated shop routine and reconciles directly.
    LivingWorldStep offscreen =
        session.livingWorld().advanceGameMinutes(60u, session.world());
    assert(offscreen.offscreenReconciliations >= 2u);
    assert(session.world().applyQueuedCommands().diagnostics.empty());
    const RuntimeObject* merchant = session.world().find(reference(1u));
    assert(merchant != nullptr && merchant->livingState.has_value());
    assert(merchant->livingState->activity == RuntimeActivityKind::Worship);
    assert(merchant->transform.position[0] == 50.0);

    session.setGameplayResidentSpaces({balmoraSpace()});
    (void)session.livingWorld().advanceGameMinutes(1u, session.world());
    assert(session.world().applyQueuedCommands().diagnostics.empty());

    LivingWorldStimulus theft;
    theft.kind = StimulusKind::Theft;
    theft.source = reference(1u);
    theft.subject = reference(200u);
    theft.position = {40.0, 0.0, 0.0};
    theft.sightRadius = 512.0f;
    theft.hearingRadius = 512.0f;
    theft.crime = RuntimeCrimeKind::Theft;
    theft.bounty = 25;
    const std::uint64_t theftSequence = session.postLivingWorldStimulus(theft);
    LivingWorldStep reaction = session.livingWorld().advance(
        0.0, session.world(), [](const auto&, const auto&) { return true; });
    assert(!reaction.witnesses.empty());
    assert(reaction.witnesses.front().stimulusSequence == theftSequence);
    assert(session.world().applyQueuedCommands().diagnostics.empty());
    merchant = session.world().find(reference(1u));
    const RuntimeObject* guard = session.world().find(reference(3u));
    assert(merchant->livingState->bounty == 25);
    assert(merchant->livingState->crimesCommitted == 1u);
    assert(guard != nullptr && guard->livingState.has_value());
    assert(guard->livingState->source == RuntimeBehaviorSource::CrimeOrEmergency);

    // The sidecar policy initializes a transient physical delta. It resets to
    // the authored transform after 72 unloaded game-hours.
    session.setGameplayResidentSpaces({});
    (void)session.livingWorld().advanceGameMinutes(0u, session.world());
    assert(session.world().applyQueuedCommands().diagnostics.empty());
    RuntimeObject* crate = session.world().find(reference(200u));
    assert(crate != nullptr && crate->physicalState.has_value());
    WorldCommand breakQuestObject;
    breakQuestObject.type = WorldCommandType::BreakObject;
    breakQuestObject.target = reference(201u);
    (void)session.world().queue(std::move(breakQuestObject));
    assert(session.world().applyQueuedCommands().diagnostics.empty());
    const RuntimeObject* questVase = session.world().find(reference(201u));
    assert(questVase != nullptr && questVase->physicalState->broken &&
        questVase->physicalState->protectedFromDestruction &&
        questVase->physicalState->meaningful);
    WorldCommand move;
    move.type = WorldCommandType::SetPosition;
    move.target = crate->id;
    move.transform.position = {700.0, 50.0, 0.0};
    (void)session.world().queue(std::move(move));
    assert(session.world().applyQueuedCommands().diagnostics.empty());
    (void)session.livingWorld().advanceGameMinutes(1u, session.world());
    assert(session.world().applyQueuedCommands().diagnostics.empty());
    (void)session.livingWorld().advanceGameMinutes(72u * 60u, session.world());
    assert(session.world().applyQueuedCommands().diagnostics.empty());
    crate = session.world().find(reference(200u));
    assert(crate->transform.position[0] == 70.0);
    assert(crate->transform.position[1] == 5.0);

    // Jolt dynamic bodies are stable runtime identities and round-trip their
    // physical snapshot independently of ImportedScene serialization.
    BethesdaPhysicsWorld physics;
    assert(physics.initialize(error));
    PhysicsDynamicBodyConfig body;
    body.position = {0.0f, 100.0f, 0.0f};
    body.boundsHalfExtents = {8.0f, 8.0f, 8.0f};
    body.massKilograms = 2.0f;
    body.buoyant = true;
    assert(physics.addDynamicBody(reference(300u), body, error));
    PhysicsHingeConfig hinge;
    hinge.worldAnchor = {0.0f, 100.0f, 0.0f};
    hinge.minimumAngleRadians = -1.5707963f;
    hinge.maximumAngleRadians = 1.5707963f;
    hinge.frictionTorqueNewtonMetres = 0.1f;
    assert(physics.addWorldHingeConstraint(reference(300u), hinge, error));
    assert(physics.hasConstraint(reference(300u)));
    assert(physics.removeConstraint(reference(300u)));
    assert(!physics.hasConstraint(reference(300u)));
    assert(physics.addDynamicBodyImpulse(reference(300u), {10.0f, 0.0f, 0.0f}));
    (void)physics.step(1.0f / 60.0f);
    std::vector<PhysicsDynamicBodySnapshot> dynamic = physics.dynamicBodySnapshots();
    assert(dynamic.size() == 1u);
    assert(dynamic[0].linearVelocity.x > 0.0f);
    const PhysicsDynamicBodySnapshot savedDynamic = dynamic[0];
    assert(physics.setDynamicBodyTransform(reference(300u), {1000.0f, 0.0f, 0.0f}, {}));
    assert(physics.restoreDynamicBody(savedDynamic, error));
    assert(std::fabs(physics.dynamicBodySnapshots()[0].position.x -
        savedDynamic.position.x) < 0.01f);

    // Save v9 includes living-world time, crimes, schedules, and meaningful
    // physical persistence state without changing ImportedScene.
    const std::filesystem::path save =
        std::filesystem::temp_directory_path() / "odai-living-world-save.json";
    assert(saveOdaiGameAtomic(save, session, error));
    BethesdaSession restored;
    assert(restored.configure({odai::importer::bethesda::BethesdaGame::Morrowind,
        payload.contentFingerprint, "", 11u}, error));
    assert(restored.installGameplayCells({payload}, error));
    SaveLoadReport report;
    assert(loadOdaiGame(save, restored, {}, report, error));
    assert(restored.livingWorld().absoluteGameMinute() ==
        session.livingWorld().absoluteGameMinute());
    const RuntimeObject* restoredMerchant = restored.world().find(reference(1u));
    assert(restoredMerchant != nullptr && restoredMerchant->livingState.has_value());
    assert(restoredMerchant->livingState->bounty == 25);
    assert(restored.world().find(reference(200u))->physicalState.has_value());

    std::error_code ignored;
    std::filesystem::remove(sidecar, ignored);
    std::filesystem::remove(save, ignored);
    std::cout << "living world tests passed\n";
    return 0;
}
