add_mlir_dialect_library(MLIRTargetLLVMIRTransforms
  LLVMTargetCostModel.cpp
  TargetToDataLayout.cpp
  TargetToTargetFeatures.cpp
  TargetUtils.cpp

  DEPENDS
  MLIRTargetLLVMIRTransformsIncGen

  LINK_COMPONENTS
  Analysis
  Core
  MC
  Target
  TargetParser
  AllTargetsAsmParsers
  AllTargetsCodeGens
  AllTargetsDescs
  AllTargetsInfos

  LINK_LIBS PUBLIC
  MLIRAnalysis
  MLIRDLTIDialect
  MLIRLLVMDialect
  MLIRPass
  MLIRTargetLLVMIRImport
  MLIRTargetLLVMIRExport
  )
