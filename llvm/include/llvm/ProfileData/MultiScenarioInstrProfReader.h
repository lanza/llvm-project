//===- MultiScenarioInstrProfReader.h - Multi-scenario profile reader ----===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file contains support for reading multiple profiling data files
// representing different execution scenarios (e.g., startup vs steady-state).
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_PROFILEDATA_MULTISCENARIOINSTRPROFREADER_H
#define LLVM_PROFILEDATA_MULTISCENARIOINSTRPROFREADER_H

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/ProfileData/InstrProfReader.h"
#include "llvm/Support/Compiler.h"
#include "llvm/Support/Error.h"
#include "llvm/Support/PGOOptions.h"

#include <memory>

namespace llvm {

namespace vfs {
class FileSystem;
} // namespace vfs

/// A reader that manages multiple IndexedInstrProfReader instances,
/// one for each execution scenario profile.
class MultiScenarioInstrProfReader {
public:
  /// Create a multi-scenario reader from an array of scenario profile infos.
  LLVM_ABI static Expected<std::unique_ptr<MultiScenarioInstrProfReader>>
  create(ArrayRef<ProfileScenarioInfo> Scenarios, vfs::FileSystem &FS,
         StringRef ProfileRemappingFile = "");

  /// Get the profile record for a function from a specific scenario.
  /// \param ScenarioName The name of the scenario to query.
  /// \param FuncName The function name (in PGO format).
  /// \param FuncHash The function's CFG hash.
  /// \returns The InstrProfRecord if found, or an error.
  LLVM_ABI Expected<InstrProfRecord> getInstrProfRecord(StringRef ScenarioName,
                                                        StringRef FuncName,
                                                        uint64_t FuncHash);

  /// Get the names of all loaded scenarios.
  LLVM_ABI SmallVector<StringRef> getScenarioNames() const;

  /// Get the reader for the primary scenario.
  /// \returns Pointer to the primary reader, or nullptr if no primary is set.
  IndexedInstrProfReader *getPrimaryReader() { return PrimaryReader; }

  /// Get the reader for a specific scenario by name.
  /// \returns Pointer to the reader, or nullptr if not found.
  LLVM_ABI IndexedInstrProfReader *getReader(StringRef ScenarioName);

  /// Check if any profiles were loaded.
  bool hasProfiles() const { return !ScenarioReaders.empty(); }

  /// Check if there are multiple scenarios loaded.
  bool hasMultipleScenarios() const { return ScenarioReaders.size() > 1; }

  /// Get the profile scenario info for a given scenario name.
  LLVM_ABI const ProfileScenarioInfo *
  getScenarioInfo(StringRef ScenarioName) const;

private:
  MultiScenarioInstrProfReader() = default;

  /// Map from scenario name to reader.
  StringMap<std::unique_ptr<IndexedInstrProfReader>> ScenarioReaders;

  /// Map from scenario name to scenario info (for weight, etc.).
  StringMap<ProfileScenarioInfo> ScenarioInfos;

  /// Pointer to the primary reader (one of the readers in ScenarioReaders).
  IndexedInstrProfReader *PrimaryReader = nullptr;

  /// Name of the primary scenario.
  std::string PrimaryScenarioName;
};

} // namespace llvm

#endif // LLVM_PROFILEDATA_MULTISCENARIOINSTRPROFREADER_H
