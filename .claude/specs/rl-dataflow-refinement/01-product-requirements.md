# RL Dataflow Refinement - Product Requirements

## Executive Summary

Refine and document the complete reinforcement learning information flow in the FJSP-DRL system, specifically focusing on:
1. **Module-to-Module Data Flow**: Clear specification of inputs/outputs for each component
2. **Gradient Flow Architecture**: Explicit documentation of backward pass dependencies
3. **Timing and Sequencing**: When each operation occurs in the training loop
4. **Leader-Follower Integration**: How hierarchical agents interact within the dataflow

## Core Requirements

### Requirement 1: Complete Module Interface Specification

**Goal**: Define precise input/output contracts for every module

**Modules to Document**:
1. Environment State Generation
2. Dual Attention Network (DAN)
3. Actor Network
4. Critic Network
5. Resource Policy (Follower Agent)
6. PPO Update Pipeline
7. GAE Advantage Computation

**For Each Module, Specify**:
- Input tensors (shapes, dtypes, ranges)
- Output tensors (shapes, dtypes, semantic meaning)
- Internal computations (brief algorithm)
- Dependencies on other modules
- Gradient requirements (whether gradients should flow through)

### Requirement 2: Explicit State Sampling Timing

**Goal**: Clearly document when and how state `s_t` is obtained

**Clarifications Needed**:
- When is state sampled from the environment?
- What triggers state transitions?
- How do rollout states and training states differ?
- How are batch states synchronized across parallel environments?

**Expected Outcomes**:
- State sampling diagram with timing markers
- Clear specification of state lifecycle (construction → storage → training → clearing)

### Requirement 3: Detailed Gradient Flow Graph

**Goal**: Make implicit gradient paths explicit

**What to Document**:
- Forward pass dependency graph (state → features → policy → actions)
- Backward pass dependency graph (loss → gradients through each module)
- Which parameters receive gradients?
- How do attention blocks backprop through?
- How do Leader and Follower agent gradients combine?

**Format**: DAG with edge labels showing:
- Tensor shapes
- Gradient flow direction
- Gradient accumulation points

### Requirement 4: Leader-Follower Information Flow

**Goal**: Clarify hierarchical agent coordination

**Currently Missing Documentation**:
- When does Follower Agent observe environment state?
- How are Leader decisions communicated to Follower?
- How do Leader and Follower rewards combine?
- What is the causal dependency between agents?
- How are BC (Behavioral Cloning) and RL losses weighted?

**Expected Outcomes**:
- Timing diagram showing decision sequence
- Reward shaping formula with Leader/Follower contributions
- Advantage computation for both agents

### Requirement 5: Complete Data Pipeline

**Goal**: End-to-end documentation of data flow from environment to parameter updates

**Pipeline Stages**:
1. **Rollout Phase**: Environment → State → Feature Extraction
2. **Decision Phase**: State → Feature Extraction → Policy/Value Evaluation
3. **Action Phase**: Policy → Action Selection → Environment
4. **Storage Phase**: Trajectories → Memory Buffers
5. **Update Phase**: Batched Data → Loss Computation → Gradients → Parameter Update

**For Each Stage, Document**:
- Input format and validation
- Processing details
- Output format
- Error handling
- Parallelization strategy

### Requirement 6: Attention Block Dataflow

**Goal**: Make OAB and MAB operations transparent

**For Operation Attention Block (OAB)**:
- Input: operation features [B, N, d_in]
- Output: processed features [B, N, d_out]
- How predecessor/successor relationships influence computation?
- How masks affect attention?

**For Machine Attention Block (MAB)**:
- Input: machine features [B, M, d_in] + edge features from OAB
- Output: machine representations [B, M, d_out]
- How machine competition affects output?
- How competitive index (comp_idx) shapes attention?

### Requirement 7: Resource Agent Integration (if hierarchical)

**Goal**: Clarify how dynamic resource allocation affects dataflow

**Questions to Answer**:
- Is resource agent part of main DAN forward pass or separate?
- How are resource observations constructed?
- When are resource actions sampled?
- How is counterfactual advantage computed?
- How do resource delays feed back into job-machine decisions?

**Expected Outputs**:
- Resource observation construction algorithm
- Resource decision timing in relation to job-machine decisions
- Reward shaping formula incorporating resource delays

## Quality Criteria

### Clarity
- Every tensor has explicit shape notation: `[B, N, d]`
- Every module input/output is tabulated
- Timing is shown in pseudo-code or sequence diagrams

### Completeness
- All modules from state to parameter update are covered
- All data transformations are explicit (no "magic" implicit operations)
- All gradient dependencies are documented

### Accuracy
- Matches current implementation exactly
- References specific file locations and line numbers
- All formulas and equations are mathematically precise

### Actionability
- Specification is detailed enough for direct code implementation
- Can be used as basis for refactoring/improving current code
- Enables clear discussion of architectural changes

## Acceptance Criteria

✓ **Complete Module Interface Specification**
  - Tabulated inputs/outputs for all modules
  - Shapes, dtypes, and semantic annotations
  - Dependencies between modules

✓ **Explicit State Sampling Documentation**
  - Sequence diagram showing when s_t is sampled
  - Timing relative to action selection and environment steps
  - Explanation of batch synchronization

✓ **Gradient Flow DAG**
  - Forward pass graph with tensor dimensions
  - Backward pass graph with gradient types
  - Gradient accumulation and split points

✓ **Leader-Follower Sequence**
  - Decision timing and information exchange
  - Reward composition formula
  - Advantage decomposition

✓ **Complete Data Pipeline Diagram**
  - 5-stage pipeline with all transformations
  - Validation and error handling for each stage
  - Parallelization points identified

## Success Metrics

1. **Clarity Score**: New developers can understand dataflow without inspecting code
2. **Completeness Score**: All tensor transformations are documented
3. **Accuracy Score**: Documentation exactly matches implementation
4. **Usability Score**: Team can refer to this doc instead of reading train.py
5. **Redesign Enablement**: Architecture improvements can be proposed based on this spec

## Scope Constraints

- **In Scope**: Data flow, gradient flow, module interfaces, timing
- **Out of Scope**: Algorithm correctness proofs, performance optimization
- **Fixed**: Current PPO implementation, attention block implementations
- **Flexible**: Documentation format, diagram tools, level of detail

## Assumptions

1. Current PPO implementation is correct and will not change
2. DAN (standard and dynamic variants) will continue to be used
3. Hierarchical resource agent is optional feature, not required in base design
4. Batch processing across parallel environments continues

## Deliverables

1. **Detailed Module Interface Spec** (table-based)
2. **State Sampling Timing Diagram** (sequence format)
3. **Gradient Flow DAG** (visual format)
4. **Leader-Follower Interaction Timeline** (sequence diagram)
5. **Complete Data Pipeline** (5-stage flow with transformations)
6. **Reference Implementation Guide** (pseudo-code for each stage)
