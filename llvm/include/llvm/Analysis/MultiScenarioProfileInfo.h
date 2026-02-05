//===- MultiScenarioProfileInfo.h - Multi-scenario profile analysis ------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file provides an analysis that loads and provides access to multiple
// IRPGO profiles representing different execution scenarios (e.g., startup
// vs steady-state execution).
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_ANALYSIS_MULTISCENARIOPROFILEINFO_H
#define LLVM_ANALYSIS_MULTISCENARIOPROFILEINFO_H

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/IR/PassManager.h"
#include "llvm/ProfileData/MultiScenarioInstrProfReader.h"
#include "llvm/Support/Compiler.h"
#include "llvm/Support/PGOOptions.h"

#include <memory>

namespace llvm {

class Function;
class Module;
class raw_ostream;

// Forward declaration for use in invalidate().
class MultiScenarioProfileAnalysis;

/// Analysis result providing access to multiple IRPGO profiles.
class MultiScenarioProfileInfo {
  std::unique_ptr<MultiScenarioInstrProfReader> Reader;

public:
  MultiScenarioProfileInfo() = default;
  explicit MultiScenarioProfileInfo(
      std::unique_ptr<MultiScenarioInstrProfReader> R)
      : Reader(std::move(R)) {}

  MultiScenarioProfileInfo(MultiScenarioProfileInfo &&) = default;
  MultiScenarioProfileInfo &operator=(MultiScenarioProfileInfo &&) = default;

  /// Get the names of all loaded scenarios.
  SmallVector<StringRef> getScenarioNames() const {
    if (!Reader)
      return {};
    return Reader->getScenarioNames();
  }

  /// Get the profile record for a function from a specific scenario.
  ///
  /// NOTE: This function cannot compute the function hash required for profile
  /// lookup and will always return an error. Use getReader() and call
  /// getInstrProfRecord() directly with the pre-computed function hash instead.
  ///
  /// \param F The function to look up.
  /// \param ScenarioName The name of the scenario to query.
  /// \returns Always returns an error; use getReader() directly.
  LLVM_ABI Expected<InstrProfRecord> getRecord(const Function &F,
                                               StringRef ScenarioName) const;

  /// Check if multiple scenarios are available.
  bool hasMultipleScenarios() const {
    return Reader && Reader->hasMultipleScenarios();
  }

  /// Check if any profiles were loaded.
  bool hasProfiles() const { return Reader && Reader->hasProfiles(); }

  /// Get the underlying reader.
  MultiScenarioInstrProfReader *getReader() { return Reader.get(); }
  const MultiScenarioInstrProfReader *getReader() const { return Reader.get(); }

  /// Get the profile scenario info for a given scenario name.
  const ProfileScenarioInfo *getScenarioInfo(StringRef ScenarioName) const {
    if (!Reader)
      return nullptr;
    return Reader->getScenarioInfo(ScenarioName);
  }

  /// Support for invalidation in the pass manager.
  bool invalidate(Module &, const PreservedAnalyses &PA,
                  ModuleAnalysisManager::Invalidator &) {
    auto PAC = PA.getChecker<MultiScenarioProfileAnalysis>();
    return !PAC.preservedWhenStateless();
  }
};

/// Analysis pass that produces MultiScenarioProfileInfo.
class MultiScenarioProfileAnalysis
    : public AnalysisInfoMixin<MultiScenarioProfileAnalysis> {
public:
  LLVM_ABI static AnalysisKey Key;

  using Result = MultiScenarioProfileInfo;

  /// Construct with scenario profiles to load.
  LLVM_ABI explicit MultiScenarioProfileAnalysis(
      ArrayRef<ProfileScenarioInfo> Scenarios = {},
      StringRef ProfileRemappingFile = "");

  LLVM_ABI Result run(Module &M, ModuleAnalysisManager &MAM);

private:
  SmallVector<ProfileScenarioInfo> ScenarioProfiles;
  std::string ProfileRemappingFile;
};

/// Printer pass for MultiScenarioProfileInfo.
class MultiScenarioProfilePrinterPass
    : public PassInfoMixin<MultiScenarioProfilePrinterPass> {
public:
  explicit MultiScenarioProfilePrinterPass(raw_ostream &OS) : OS(OS) {}

  LLVM_ABI PreservedAnalyses run(Module &M, ModuleAnalysisManager &MAM);
  static bool isRequired() { return true; }

private:
  raw_ostream &OS;
};

} // namespace llvm

#endif // LLVM_ANALYSIS_MULTISCENARIOPROFILEINFO_H
