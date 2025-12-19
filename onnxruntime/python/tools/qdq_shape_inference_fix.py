#!/usr/bin/env python3
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
"""
Fix ONNX models with QDQ (QuantizeLinear/DequantizeLinear) pair nodes for shape inference issues.

ROOT CAUSE ANALYSIS
===================

When running ORT's SymbolicShapeInference on models with QDQ nodes, shape inference
can fail with "Incomplete symbolic shape inference" error.

The Problem:
------------
In `symbolic_shape_infer.py`, the `_infer_DequantizeLinear` and `_infer_QuantizeLinear`
methods assume scale/zero_point inputs have valid type information:

    def _infer_DequantizeLinear(self, node):
        # Line 1026: Directly accesses elem_type without checking if it's valid
        output_dtype = self.known_vi_[node.input[1]].type.tensor_type.elem_type
        ...

    def _infer_QuantizeLinear(self, node):
        # Line 1039: Similar issue with zero_point
        output_dtype = self.known_vi_[node.input[2]].type.tensor_type.elem_type
        ...

Failure Scenarios:
------------------
1. Scale/zero_point is a graph input WITHOUT type information
   - known_vi_[name].type.tensor_type.elem_type returns 0 (UNDEFINED)
   - UNDEFINED propagates to the output type
   - Main inference loop detects out_type_undefined=True and stops

2. Scale/zero_point comes from a node whose shape inference failed
   - tensor_type field may not exist
   - Accessing elem_type raises AttributeError

3. Scale/zero_point is not in known_vi_ at all
   - Direct dictionary access raises KeyError

Debug Output Example:
---------------------
    [DEBUG] known_vi_ contents:
      X: type=FLOAT, shape=[1, 3, 224, 224]
      scale: type=UNDEFINED, shape=None     <-- NO TYPE INFO
      zero_point: type=UINT8, shape=[]

    DEBUG: Y: [1, 3, 224, 224] UNDEFINED    <-- OUTPUT TYPE IS UNDEFINED
    DEBUG: Stopping at incomplete shape inference at DequantizeLinear: DQ

Solution:
---------
This script fixes the model BEFORE running shape inference by:
1. Detecting QDQ nodes with missing/invalid type info on scale/zero_point
2. Adding proper type information based on:
   - Initializer data type (if scale/zp is an initializer)
   - Default types: FLOAT for scale, UINT8/INT8 for zero_point
3. Running ONNX shape inference first (more lenient)
4. Then running ORT SymbolicShapeInference

Usage:
------
    python qdq_shape_inference_fix.py --input model.onnx --output model_fixed.onnx

    # Or as a library:
    from qdq_shape_inference_fix import fix_qdq_model_for_shape_inference
    fixed_model = fix_qdq_model_for_shape_inference(model)
"""

import argparse
import logging
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import onnx
from onnx import ModelProto, TensorProto, ValueInfoProto, helper, numpy_helper

logger = logging.getLogger(__name__)


# QDQ operator names
QUANTIZE_LINEAR = "QuantizeLinear"
DEQUANTIZE_LINEAR = "DequantizeLinear"
QDQ_OPS = {QUANTIZE_LINEAR, DEQUANTIZE_LINEAR}

# Default types for QDQ parameters
DEFAULT_SCALE_TYPE = TensorProto.FLOAT
DEFAULT_ZERO_POINT_TYPES = {TensorProto.UINT8, TensorProto.INT8, TensorProto.UINT16, TensorProto.INT16}
DEFAULT_ZERO_POINT_TYPE = TensorProto.UINT8


class QDQTypeInfo:
    """Holds type information for a QDQ node's inputs."""

    def __init__(self, node_name: str, op_type: str):
        self.node_name = node_name
        self.op_type = op_type
        self.input_name: Optional[str] = None
        self.scale_name: Optional[str] = None
        self.zero_point_name: Optional[str] = None
        self.input_type: int = TensorProto.UNDEFINED
        self.scale_type: int = TensorProto.UNDEFINED
        self.zero_point_type: int = TensorProto.UNDEFINED
        self.issues: List[str] = []

    def has_issues(self) -> bool:
        return len(self.issues) > 0

    def __repr__(self) -> str:
        return (
            f"QDQTypeInfo({self.node_name}, op={self.op_type}, "
            f"scale_type={TensorProto.DataType.Name(self.scale_type)}, "
            f"zp_type={TensorProto.DataType.Name(self.zero_point_type)}, "
            f"issues={self.issues})"
        )


def get_value_info_type(vi: ValueInfoProto) -> int:
    """Get the element type from a ValueInfoProto, or UNDEFINED if not set."""
    if vi.type.HasField("tensor_type"):
        return vi.type.tensor_type.elem_type
    return TensorProto.UNDEFINED


def get_initializer_type(initializer: onnx.TensorProto) -> int:
    """Get the data type from an initializer."""
    return initializer.data_type


def analyze_qdq_nodes(model: ModelProto) -> List[QDQTypeInfo]:
    """
    Analyze all QDQ nodes in the model and identify type issues.

    Returns:
        List of QDQTypeInfo objects with analysis results
    """
    results = []

    # Build lookup tables
    graph = model.graph

    # Map: tensor name -> ValueInfoProto (from inputs and value_info)
    value_info_map: Dict[str, ValueInfoProto] = {}
    for vi in list(graph.input) + list(graph.value_info):
        value_info_map[vi.name] = vi

    # Map: tensor name -> TensorProto (from initializers)
    initializer_map: Dict[str, onnx.TensorProto] = {}
    for init in graph.initializer:
        initializer_map[init.name] = init

    # Map: tensor name -> producer node output
    output_producer_map: Dict[str, Tuple[onnx.NodeProto, int]] = {}
    for node in graph.node:
        for idx, output in enumerate(node.output):
            output_producer_map[output] = (node, idx)

    # Analyze each QDQ node
    for node in graph.node:
        if node.op_type not in QDQ_OPS:
            continue

        info = QDQTypeInfo(node.name, node.op_type)

        # Input 0: x (the tensor to quantize/dequantize)
        if len(node.input) > 0 and node.input[0]:
            info.input_name = node.input[0]
            if node.input[0] in value_info_map:
                info.input_type = get_value_info_type(value_info_map[node.input[0]])
            elif node.input[0] in initializer_map:
                info.input_type = get_initializer_type(initializer_map[node.input[0]])

        # Input 1: scale (required)
        if len(node.input) > 1 and node.input[1]:
            info.scale_name = node.input[1]
            if node.input[1] in value_info_map:
                info.scale_type = get_value_info_type(value_info_map[node.input[1]])
            elif node.input[1] in initializer_map:
                info.scale_type = get_initializer_type(initializer_map[node.input[1]])

            if info.scale_type == TensorProto.UNDEFINED:
                info.issues.append(f"scale '{info.scale_name}' has UNDEFINED type")
        else:
            info.issues.append("scale input is missing")

        # Input 2: zero_point (optional)
        if len(node.input) > 2 and node.input[2]:
            info.zero_point_name = node.input[2]
            if node.input[2] in value_info_map:
                info.zero_point_type = get_value_info_type(value_info_map[node.input[2]])
            elif node.input[2] in initializer_map:
                info.zero_point_type = get_initializer_type(initializer_map[node.input[2]])

            if info.zero_point_type == TensorProto.UNDEFINED:
                info.issues.append(f"zero_point '{info.zero_point_name}' has UNDEFINED type")

        results.append(info)

    return results


def fix_missing_types(model: ModelProto, verbose: bool = False) -> Tuple[ModelProto, int]:
    """
    Fix missing type information for QDQ scale and zero_point inputs.

    This modifies graph inputs and value_info to add proper type information
    where it's missing.

    Args:
        model: The ONNX model to fix
        verbose: Print details about fixes

    Returns:
        Tuple of (fixed model, number of fixes applied)
    """
    # Make a copy to avoid modifying the original
    new_model = onnx.ModelProto()
    new_model.CopyFrom(model)
    model = new_model

    graph = model.graph
    fixes_applied = 0

    # Build lookup tables
    initializer_map: Dict[str, onnx.TensorProto] = {init.name: init for init in graph.initializer}

    # Track which tensors need type info
    tensors_needing_type: Dict[str, int] = {}  # name -> suggested type

    # First pass: identify what type each tensor should have
    for node in graph.node:
        if node.op_type not in QDQ_OPS:
            continue

        # Scale should be FLOAT
        if len(node.input) > 1 and node.input[1]:
            scale_name = node.input[1]
            if scale_name in initializer_map:
                # Use initializer's actual type
                tensors_needing_type[scale_name] = initializer_map[scale_name].data_type
            else:
                # Default to FLOAT
                tensors_needing_type.setdefault(scale_name, DEFAULT_SCALE_TYPE)

        # Zero point type depends on the op and context
        if len(node.input) > 2 and node.input[2]:
            zp_name = node.input[2]
            if zp_name in initializer_map:
                # Use initializer's actual type
                tensors_needing_type[zp_name] = initializer_map[zp_name].data_type
            else:
                # Default to UINT8
                tensors_needing_type.setdefault(zp_name, DEFAULT_ZERO_POINT_TYPE)

    # Second pass: fix graph inputs
    for i, inp in enumerate(graph.input):
        if inp.name in tensors_needing_type:
            current_type = get_value_info_type(inp)
            if current_type == TensorProto.UNDEFINED:
                suggested_type = tensors_needing_type[inp.name]
                # Get shape if available from initializer
                shape = []
                if inp.name in initializer_map:
                    shape = list(initializer_map[inp.name].dims)

                new_vi = helper.make_tensor_value_info(inp.name, suggested_type, shape if shape else None)
                graph.input[i].CopyFrom(new_vi)
                fixes_applied += 1
                if verbose:
                    logger.info(
                        f"Fixed graph input '{inp.name}': "
                        f"UNDEFINED -> {TensorProto.DataType.Name(suggested_type)}"
                    )

    # Third pass: fix value_info entries
    value_info_names = {vi.name for vi in graph.value_info}
    for vi_idx, vi in enumerate(list(graph.value_info)):
        if vi.name in tensors_needing_type:
            current_type = get_value_info_type(vi)
            if current_type == TensorProto.UNDEFINED:
                suggested_type = tensors_needing_type[vi.name]
                shape = []
                if vi.name in initializer_map:
                    shape = list(initializer_map[vi.name].dims)

                new_vi = helper.make_tensor_value_info(vi.name, suggested_type, shape if shape else None)
                graph.value_info[vi_idx].CopyFrom(new_vi)
                fixes_applied += 1
                if verbose:
                    logger.info(
                        f"Fixed value_info '{vi.name}': "
                        f"UNDEFINED -> {TensorProto.DataType.Name(suggested_type)}"
                    )

    # Fourth pass: add value_info for tensors that aren't in inputs or value_info
    existing_names = {inp.name for inp in graph.input} | value_info_names
    for tensor_name, tensor_type in tensors_needing_type.items():
        if tensor_name not in existing_names and tensor_name not in initializer_map:
            # This tensor needs a value_info entry
            shape = []
            new_vi = helper.make_tensor_value_info(tensor_name, tensor_type, shape if shape else None)
            graph.value_info.append(new_vi)
            fixes_applied += 1
            if verbose:
                logger.info(
                    f"Added value_info for '{tensor_name}': "
                    f"{TensorProto.DataType.Name(tensor_type)}"
                )

    return model, fixes_applied


def fix_qdq_model_for_shape_inference(
    model: ModelProto,
    run_onnx_shape_inference: bool = True,
    run_symbolic_shape_inference: bool = False,
    verbose: bool = False,
) -> ModelProto:
    """
    Fix an ONNX model with QDQ nodes for shape inference.

    This function:
    1. Analyzes QDQ nodes for missing type information
    2. Fixes missing types with appropriate defaults
    3. Optionally runs ONNX shape inference
    4. Optionally runs ORT SymbolicShapeInference

    Args:
        model: The ONNX model to fix
        run_onnx_shape_inference: Run onnx.shape_inference.infer_shapes()
        run_symbolic_shape_inference: Run ORT's SymbolicShapeInference
        verbose: Print detailed information

    Returns:
        The fixed model with complete shape/type information
    """
    if verbose:
        logger.info("Analyzing QDQ nodes...")

    # Step 1: Analyze current state
    analysis = analyze_qdq_nodes(model)
    issues_found = sum(1 for info in analysis if info.has_issues())

    if verbose:
        logger.info(f"Found {len(analysis)} QDQ nodes, {issues_found} with type issues")
        for info in analysis:
            if info.has_issues():
                logger.info(f"  {info}")

    # Step 2: Fix missing types
    if issues_found > 0:
        if verbose:
            logger.info("Fixing missing type information...")
        model, fixes = fix_missing_types(model, verbose=verbose)
        if verbose:
            logger.info(f"Applied {fixes} fixes")

    # Step 3: Run ONNX shape inference (more lenient, fills in missing info)
    if run_onnx_shape_inference:
        if verbose:
            logger.info("Running ONNX shape inference...")
        try:
            model = onnx.shape_inference.infer_shapes(model, strict_mode=False)
            if verbose:
                logger.info("ONNX shape inference completed")
        except Exception as e:
            logger.warning(f"ONNX shape inference failed: {e}")

    # Step 4: Run ORT SymbolicShapeInference (handles dynamic shapes)
    if run_symbolic_shape_inference:
        if verbose:
            logger.info("Running ORT SymbolicShapeInference...")
        try:
            from onnxruntime.tools.symbolic_shape_infer import SymbolicShapeInference

            model = SymbolicShapeInference.infer_shapes(
                model,
                auto_merge=True,
                guess_output_rank=False,
                verbose=1 if verbose else 0,
            )
            if verbose:
                logger.info("SymbolicShapeInference completed")
        except Exception as e:
            logger.warning(f"SymbolicShapeInference failed: {e}")

    return model


def main():
    parser = argparse.ArgumentParser(
        description="Fix ONNX models with QDQ nodes for shape inference",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("--input", "-i", required=True, help="Input ONNX model path")
    parser.add_argument("--output", "-o", required=True, help="Output ONNX model path")
    parser.add_argument(
        "--skip-onnx-shape-inference",
        action="store_true",
        help="Skip ONNX shape inference",
    )
    parser.add_argument(
        "--run-symbolic-shape-inference",
        action="store_true",
        help="Also run ORT SymbolicShapeInference",
    )
    parser.add_argument("--verbose", "-v", action="store_true", help="Verbose output")
    parser.add_argument(
        "--analyze-only",
        action="store_true",
        help="Only analyze, don't fix",
    )

    args = parser.parse_args()

    # Setup logging
    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(levelname)s: %(message)s",
    )

    # Load model
    logger.info(f"Loading model from {args.input}")
    model = onnx.load(args.input)

    if args.analyze_only:
        # Just analyze and report
        analysis = analyze_qdq_nodes(model)
        print(f"\nQDQ Node Analysis for: {args.input}")
        print("=" * 60)
        for info in analysis:
            status = "ISSUE" if info.has_issues() else "OK"
            print(f"[{status}] {info.node_name} ({info.op_type})")
            print(f"      scale: {info.scale_name} -> {TensorProto.DataType.Name(info.scale_type)}")
            if info.zero_point_name:
                print(f"      zero_point: {info.zero_point_name} -> {TensorProto.DataType.Name(info.zero_point_type)}")
            if info.issues:
                for issue in info.issues:
                    print(f"      ! {issue}")
        return

    # Fix model
    fixed_model = fix_qdq_model_for_shape_inference(
        model,
        run_onnx_shape_inference=not args.skip_onnx_shape_inference,
        run_symbolic_shape_inference=args.run_symbolic_shape_inference,
        verbose=args.verbose,
    )

    # Save fixed model
    logger.info(f"Saving fixed model to {args.output}")
    onnx.save(fixed_model, args.output)
    print(f"Fixed model saved to: {args.output}")


if __name__ == "__main__":
    main()
