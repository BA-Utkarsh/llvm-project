//===- CostModelFusion.cpp - Cost-model driven fusion for linalg ----------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file implements a cost-model driven fusion pass for linalg operations.
// Unlike greedy fusion, this pass estimates the tradeoff between:
// - Memory bandwidth savings from eliminating intermediate tensors
// - Register pressure increase from fusing operations
//
//===----------------------------------------------------------------------===//

#include "mlir/Dialect/Linalg/Passes.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Linalg/Transforms/Transforms.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassRegistry.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "llvm/Support/Debug.h"

#define DEBUG_TYPE "linalg-cost-model-fusion"

using namespace mlir;
using namespace mlir::linalg;

namespace {

//===----------------------------------------------------------------------===//
// Cost Model Parameters
//===----------------------------------------------------------------------===//

struct CostModelParams {
  // Cost of a memory operation (load/store) in abstract units
  int64_t memoryOpCost = 100;

  // Cost of a register spill in abstract units
  int64_t spillCost = 50;

  // Number of available vector registers (target-dependent)
  int64_t availableRegisters = 16;

  // Maximum chain length before fusion becomes unprofitable
  int64_t maxChainLength = 8;

  // Minimum tensor size (in elements) for fusion to be worthwhile
  int64_t minTensorSize = 1024;
};

//===----------------------------------------------------------------------===//
// Cost Estimation Functions
//===----------------------------------------------------------------------===//

/// Get the number of elements in a tensor type, or 0 if dynamic.
static int64_t getTensorNumElements(Type type) {
  auto tensorType = dyn_cast<RankedTensorType>(type);
  if (!tensorType || !tensorType.hasStaticShape())
    return 0;

  int64_t numElements = 1;
  for (int64_t dim : tensorType.getShape())
    numElements *= dim;
  return numElements;
}

/// Estimate the memory savings from fusing producer into consumer.
/// This is the size of the intermediate tensor that would be eliminated.
static int64_t estimateMemorySavings(OpOperand *fusedOperand) {
  Value producerResult = fusedOperand->get();
  int64_t numElements = getTensorNumElements(producerResult.getType());

  // Memory savings = 2 * tensor_size (one write from producer + one read by consumer)
  // We use element count as a proxy for memory traffic
  return numElements * 2;
}

/// Estimate the register pressure increase from fusion.
/// This counts the number of operations in the producer that would be
/// inlined into the consumer's body.
static int64_t estimateRegisterPressure(OpOperand *fusedOperand) {
  Operation *producer = fusedOperand->get().getDefiningOp();
  if (!producer)
    return 0;

  auto genericProducer = dyn_cast<GenericOp>(producer);
  if (!genericProducer)
    return 0;

  // Count operations in the producer's body
  // Each operation potentially adds to register pressure
  int64_t opCount = 0;
  for (Operation &op : genericProducer.getBody()->without_terminator()) {
    opCount++;
  }

  return opCount;
}

/// Count the depth of the fusion chain ending at this operand.
/// This helps detect very long chains that could cause register pressure issues.
static int64_t countFusionChainDepth(OpOperand *fusedOperand, int64_t maxDepth = 20) {
  Operation *producer = fusedOperand->get().getDefiningOp();
  if (!producer || maxDepth <= 0)
    return 0;

  auto genericProducer = dyn_cast<GenericOp>(producer);
  if (!genericProducer)
    return 0;

  int64_t maxChildDepth = 0;
  for (OpOperand &operand : genericProducer->getOpOperands()) {
    if (areElementwiseOpsFusable(&operand)) {
      int64_t childDepth = countFusionChainDepth(&operand, maxDepth - 1);
      maxChildDepth = std::max(maxChildDepth, childDepth);
    }
  }

  return 1 + maxChildDepth;
}

/// Check if the consumer already has many operations (indicating prior fusions).
static int64_t countConsumerBodyOps(OpOperand *fusedOperand) {
  Operation *consumer = fusedOperand->getOwner();
  auto genericConsumer = dyn_cast<GenericOp>(consumer);
  if (!genericConsumer)
    return 0;

  int64_t opCount = 0;
  for (Operation &op : genericConsumer.getBody()->without_terminator()) {
    opCount++;
  }
  return opCount;
}

//===----------------------------------------------------------------------===//
// Cost Model Control Function
//===----------------------------------------------------------------------===//

/// Cost-model based control function for elementwise fusion.
/// Returns true if fusion is estimated to be profitable, false otherwise.
static bool costModelControlFn(OpOperand *fusedOperand,
                               const CostModelParams &params) {
  // Basic validity check
  Operation *producer = fusedOperand->get().getDefiningOp();
  if (!producer)
    return false;

  // Check 1: Producer must have single use (same as default)
  if (!producer->hasOneUse())
    return false;

  // Check 2: Estimate memory savings
  int64_t memorySavings = estimateMemorySavings(fusedOperand);

  // Check 3: Skip fusion for very small tensors (overhead dominates)
  if (memorySavings < params.minTensorSize * 2)
    return false;

  // Check 4: Estimate register pressure
  int64_t producerPressure = estimateRegisterPressure(fusedOperand);
  int64_t consumerOps = countConsumerBodyOps(fusedOperand);
  int64_t totalPressure = producerPressure + consumerOps;

  // Check 5: Chain depth analysis
  int64_t chainDepth = countFusionChainDepth(fusedOperand);

  LLVM_DEBUG({
    llvm::dbgs() << "CostModelFusion analysis:\n";
    llvm::dbgs() << "  Memory savings: " << memorySavings << " elements\n";
    llvm::dbgs() << "  Producer ops: " << producerPressure << "\n";
    llvm::dbgs() << "  Consumer ops: " << consumerOps << "\n";
    llvm::dbgs() << "  Total pressure: " << totalPressure << "\n";
    llvm::dbgs() << "  Chain depth: " << chainDepth << "\n";
  });

  // Decision: Don't fuse if chain is too long
  if (chainDepth > params.maxChainLength) {
    LLVM_DEBUG(llvm::dbgs() << "  -> REJECT: chain too long\n");
    return false;
  }

  // Decision: Don't fuse if register pressure would be too high
  if (totalPressure > params.availableRegisters) {
    // But allow if memory savings are significant
    int64_t memoryBenefit = memorySavings * params.memoryOpCost;
    int64_t spillPenalty = (totalPressure - params.availableRegisters) * params.spillCost;

    if (spillPenalty > memoryBenefit) {
      LLVM_DEBUG(llvm::dbgs() << "  -> REJECT: spill cost too high\n");
      return false;
    }
  }

  LLVM_DEBUG(llvm::dbgs() << "  -> ACCEPT: fusion is profitable\n");
  return true;
}

//===----------------------------------------------------------------------===//
// Pass Implementation
//===----------------------------------------------------------------------===//

struct LinalgCostModelFusionPass
    : public PassWrapper<LinalgCostModelFusionPass, OperationPass<func::FuncOp>> {

  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(LinalgCostModelFusionPass)

  LinalgCostModelFusionPass() = default;
  LinalgCostModelFusionPass(const LinalgCostModelFusionPass &pass)
      : PassWrapper(pass) {}

  StringRef getArgument() const override { return "linalg-cost-model-fusion"; }
  StringRef getDescription() const override {
    return "Fuse linalg ops using a cost model to decide profitability";
  }

  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<linalg::LinalgDialect, tensor::TensorDialect>();
  }

  // Pass options
  Option<int64_t> maxChainLength{
      *this, "max-chain-length",
      llvm::cl::desc("Maximum fusion chain length"),
      llvm::cl::init(8)};

  Option<int64_t> availableRegisters{
      *this, "available-registers",
      llvm::cl::desc("Number of available registers for cost estimation"),
      llvm::cl::init(16)};

  Option<int64_t> minTensorSize{
      *this, "min-tensor-size",
      llvm::cl::desc("Minimum tensor size (elements) for fusion"),
      llvm::cl::init(1024)};

  void runOnOperation() override {
    func::FuncOp funcOp = getOperation();
    MLIRContext *context = &getContext();

    // Set up cost model parameters from options
    CostModelParams params;
    params.maxChainLength = maxChainLength;
    params.availableRegisters = availableRegisters;
    params.minTensorSize = minTensorSize;

    // Create control function with captured parameters
    ControlFusionFn controlFn = [params](OpOperand *fusedOperand) {
      return costModelControlFn(fusedOperand, params);
    };

    // Populate patterns with cost-model control function
    RewritePatternSet patterns(context);
    populateElementwiseOpsFusionPatterns(patterns, controlFn);

    // Apply patterns
    if (failed(applyPatternsGreedily(funcOp, std::move(patterns))))
      signalPassFailure();
  }
};

} // namespace

//===----------------------------------------------------------------------===//
// Pass Registration
//===----------------------------------------------------------------------===//

namespace mlir {
namespace linalg {

std::unique_ptr<Pass> createLinalgCostModelFusionPass() {
  return std::make_unique<LinalgCostModelFusionPass>();
}

void registerLinalgCostModelFusionPass() {
  PassRegistration<LinalgCostModelFusionPass>();
}

} // namespace linalg
} // namespace mlir

// Static registration
static mlir::PassRegistration<LinalgCostModelFusionPass> pass;
