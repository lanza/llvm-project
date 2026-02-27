add_subdirectory(Utils)

add_mlir_library(MLIRTransforms
  ADCE.cpp
  BDCE.cpp
  Canonicalizer.cpp
  CompositePass.cpp
  ControlFlowSink.cpp
  CSE.cpp
  DivRemPairs.cpp
  Float2Int.cpp
  GenerateRuntimeVerification.cpp
  GVNSink.cpp
  BubbleDownMemorySpaceCasts.cpp
  InlinerPass.cpp
  JumpThreading.cpp
  LocationSnapshot.cpp
  LoopInvariantCodeMotion.cpp
  Mem2Reg.cpp
  MergedLoadStoreMotion.cpp
  OpStats.cpp
  PrintIR.cpp
  Reassociate.cpp
  RemoveDeadValues.cpp
  SCCP.cpp
  Sink.cpp
  SROA.cpp
  SpeculativeExecution.cpp
  StripDebugInfo.cpp
  SymbolDCE.cpp
  SymbolPrivatize.cpp
  TailRecursionElimination.cpp
  TopologicalSort.cpp
  ViewOpGraph.cpp

  ADDITIONAL_HEADER_DIRS
  ${MLIR_MAIN_INCLUDE_DIR}/mlir/Transforms

  DEPENDS
  MLIRTransformsPassIncGen
  MLIRTransformsDialectInterfaceIncGen

  LINK_LIBS PUBLIC
  MLIRAnalysis
  MLIRArithDialect
  MLIRControlFlowDialect
  MLIRFunctionInterfaces
  MLIRLLVMDialect
  MLIRLoopLikeInterface
  MLIRMemOpInterfaces
  MLIRMemorySlotInterfaces
  MLIRPass
  MLIRRuntimeVerifiableOpInterface
  MLIRSideEffectInterfaces
  MLIRSupport
  MLIRTransformUtils
  MLIRUBDialect
  )
