//===- MultiScenarioProfileInfo.cpp - Multi-scenario profile analysis ----===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "llvm/Analysis/MultiScenarioProfileInfo.h"
#include "llvm/IR/DiagnosticInfo.h"
#include "llvm/IR/Function.h"
#include "llvm/IR/Module.h"
#include "llvm/ProfileData/InstrProf.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/Debug.h"
#include "llvm/Support/VirtualFileSystem.h"
#include "llvm/Support/raw_ostream.h"

#define DEBUG_TYPE "multi-scenario-profile"

using namespace llvm;

// External references to command-line options defined in
// PGOInstrumentation.cpp.
namespace llvm {
extern cl::list<std::string> PGOScenarioProfiles;
extern cl::opt<std::string> PGOPrimaryScenario;
} // namespace llvm

AnalysisKey MultiScenarioProfileAnalysis::Key;

Expected<InstrProfRecord>
MultiScenarioProfileInfo::getRecord(const Function &F,
                                    StringRef ScenarioName) const {
  if (!Reader)
    return make_error<InstrProfError>(instrprof_error::unknown_function,
                                      "No multi-scenario reader available");

  // Note: This function cannot compute the function hash required for profile
  // lookup. The hash depends on the CFG structure which is computed during
  // PGO instrumentation. Callers should use getReader() and
  // getInstrProfRecord() directly with the pre-computed function hash.
  //
  // This API exists for potential future use cases where the hash could be
  // passed as an additional parameter or looked up from cached data.
  return make_error<InstrProfError>(
      instrprof_error::hash_mismatch,
      "getRecord() cannot compute function hash; use "
      "getReader()->getInstrProfRecord() with the function hash directly");
}

MultiScenarioProfileAnalysis::MultiScenarioProfileAnalysis(
    ArrayRef<ProfileScenarioInfo> Scenarios, StringRef ProfileRemappingFile)
    : ScenarioProfiles(Scenarios.begin(), Scenarios.end()),
      ProfileRemappingFile(ProfileRemappingFile.str()) {}

MultiScenarioProfileInfo
MultiScenarioProfileAnalysis::run(Module &M, ModuleAnalysisManager &MAM) {
  SmallVector<ProfileScenarioInfo> Scenarios = ScenarioProfiles;

  // If no scenario profiles were explicitly configured, check command-line
  // options (for testing).
  if (Scenarios.empty() && !PGOScenarioProfiles.empty()) {
    for (const auto &Entry : PGOScenarioProfiles) {
      size_t ColonPos = Entry.find(':');
      if (ColonPos == std::string::npos) {
        // No colon found, use the path as both name and path.
        ProfileScenarioInfo Info;
        Info.Name = Entry;
        Info.FilePath = Entry;
        Info.IsPrimary = (PGOPrimaryScenario.empty() && Scenarios.empty()) ||
                         Entry == PGOPrimaryScenario;
        Scenarios.push_back(std::move(Info));
      } else {
        ProfileScenarioInfo Info;
        Info.Name = Entry.substr(0, ColonPos);
        Info.FilePath = Entry.substr(ColonPos + 1);
        Info.IsPrimary = Info.Name == PGOPrimaryScenario ||
                         (PGOPrimaryScenario.empty() && Scenarios.empty());
        Scenarios.push_back(std::move(Info));
      }
    }
  }

  if (Scenarios.empty()) {
    LLVM_DEBUG(dbgs() << "MultiScenarioProfileAnalysis: No scenario profiles "
                         "configured, returning empty result\n");
    return MultiScenarioProfileInfo();
  }

  auto ReaderOrErr = MultiScenarioInstrProfReader::create(
      Scenarios, *vfs::getRealFileSystem(), ProfileRemappingFile);

  if (Error E = ReaderOrErr.takeError()) {
    M.getContext().diagnose(DiagnosticInfoPGOProfile(
        "<multi-scenario>", toString(std::move(E)).c_str()));
    return MultiScenarioProfileInfo();
  }

  LLVM_DEBUG({
    dbgs() << "MultiScenarioProfileAnalysis: Loaded "
           << (*ReaderOrErr)->getScenarioNames().size()
           << " scenario profiles\n";
    for (auto Name : (*ReaderOrErr)->getScenarioNames()) {
      dbgs() << "  - " << Name << "\n";
    }
  });

  return MultiScenarioProfileInfo(std::move(*ReaderOrErr));
}

PreservedAnalyses
MultiScenarioProfilePrinterPass::run(Module &M, ModuleAnalysisManager &MAM) {
  auto &MSP = MAM.getResult<MultiScenarioProfileAnalysis>(M);

  if (!MSP.hasProfiles()) {
    OS << "No multi-scenario profiles loaded\n";
    return PreservedAnalyses::all();
  }

  OS << "Multi-scenario profiles:\n";
  for (auto ScenarioName : MSP.getScenarioNames()) {
    OS << "  Scenario: " << ScenarioName;
    if (auto *Info = MSP.getScenarioInfo(ScenarioName)) {
      OS << " (weight: " << Info->Weight;
      if (Info->IsPrimary)
        OS << ", primary";
      OS << ")";
    }
    OS << "\n";
  }

  return PreservedAnalyses::all();
}
