#pragma once

#include "bethesda/runtime_ids.h"
#include "bethesda/runtime_world.h"

#include <filesystem>
#include <functional>
#include <string>
#include <vector>

namespace odai::bethesda {

class BethesdaSession;
struct OdaiPlayerStart;

struct SaveLoadOptions {
    // Required to reconcile a save whose content fingerprint differs from the
    // configured session. Every RecordKey referenced by the save must resolve;
    // otherwise loading fails without mutating the session.
    std::function<bool(const RecordKey&)> recordAvailable;
    // Called only after staged gameplay and controller state validate, before
    // committing the world. A failed scene preparation rejects the load.
    std::function<bool(const OdaiPlayerStart&, std::string&)> preparePlayerScene;
};

struct SaveLoadReport {
    bool contentReconciled = false;
    bool recoveredPrevious = false;
    std::vector<std::string> diagnostics;
};

struct OdaiPlayerStart {
    RuntimeSpaceState space;
    RuntimeTransform transform;
    bool feetOrigin = false;
};

// Read the validated player placement before importing the scene. Does not
// restore scripts or mutate a session; loadOdaiGame still validates all state.
bool readOdaiPlayerStart(const std::filesystem::path& path, ObjectId player,
    OdaiPlayerStart& outStart, SaveLoadReport& outReport, std::string& outError);

bool saveOdaiGameAtomic(
    const std::filesystem::path& path,
    const BethesdaSession& session,
    std::string& outError);

bool loadOdaiGame(
    const std::filesystem::path& path,
    BethesdaSession& session,
    const SaveLoadOptions& options,
    SaveLoadReport& outReport,
    std::string& outError);

}  // namespace odai::bethesda
