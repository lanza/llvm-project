//===- MultiScenarioInstrProfReader.cpp - Multi-scenario profile reader --===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "llvm/ProfileData/MultiScenarioInstrProfReader.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ProfileData/InstrProfReader.h"
#include "llvm/Support/VirtualFileSystem.h"

using namespace llvm;

Expected<std::unique_ptr<MultiScenarioInstrProfReader>>
MultiScenarioInstrProfReader::create(ArrayRef<ProfileScenarioInfo> Scenarios,
                                     vfs::FileSystem &FS,
                                     StringRef ProfileRemappingFile) {
  auto Reader = std::unique_ptr<MultiScenarioInstrProfReader>(
      new MultiScenarioInstrProfReader());

  for (const auto &Scen : Scenarios) {
    if (Scen.FilePath.empty()) {
      return make_error<InstrProfError>(
          instrprof_error::invalid_prof,
          "Empty profile file path for scenario: " + Scen.Name);
    }

    auto ReaderOrErr =
        IndexedInstrProfReader::create(Scen.FilePath, FS, ProfileRemappingFile);
    if (Error E = ReaderOrErr.takeError()) {
      return std::move(E);
    }

    auto *RawReader = ReaderOrErr->get();
    Reader->ScenarioReaders[Scen.Name] = std::move(*ReaderOrErr);
    Reader->ScenarioInfos[Scen.Name] = Scen;

    if (Scen.IsPrimary) {
      Reader->PrimaryReader = RawReader;
      Reader->PrimaryScenarioName = Scen.Name;
    }
  }

  // If no primary was explicitly set and we have at least one scenario,
  // use the first one as primary.
  if (!Reader->PrimaryReader && !Reader->ScenarioReaders.empty()) {
    auto &FirstEntry = *Reader->ScenarioReaders.begin();
    Reader->PrimaryReader = FirstEntry.second.get();
    Reader->PrimaryScenarioName = FirstEntry.first().str();
  }

  return std::move(Reader);
}

Expected<InstrProfRecord> MultiScenarioInstrProfReader::getInstrProfRecord(
    StringRef ScenarioName, StringRef FuncName, uint64_t FuncHash) {
  auto It = ScenarioReaders.find(ScenarioName);
  if (It == ScenarioReaders.end()) {
    return make_error<InstrProfError>(instrprof_error::unknown_function,
                                      "Unknown scenario: " +
                                          ScenarioName.str());
  }

  auto RecordOrErr = It->second->getInstrProfRecord(FuncName, FuncHash);
  if (Error E = RecordOrErr.takeError()) {
    return std::move(E);
  }

  return std::move(*RecordOrErr);
}

SmallVector<StringRef> MultiScenarioInstrProfReader::getScenarioNames() const {
  SmallVector<StringRef> Names;
  Names.reserve(ScenarioReaders.size());
  for (const auto &Entry : ScenarioReaders) {
    Names.push_back(Entry.first());
  }
  // Sort for deterministic iteration order (StringMap order is
  // non-deterministic)
  llvm::sort(Names);
  return Names;
}

IndexedInstrProfReader *
MultiScenarioInstrProfReader::getReader(StringRef ScenarioName) {
  auto It = ScenarioReaders.find(ScenarioName);
  if (It == ScenarioReaders.end())
    return nullptr;
  return It->second.get();
}

const ProfileScenarioInfo *
MultiScenarioInstrProfReader::getScenarioInfo(StringRef ScenarioName) const {
  auto It = ScenarioInfos.find(ScenarioName);
  if (It == ScenarioInfos.end())
    return nullptr;
  return &It->second;
}
