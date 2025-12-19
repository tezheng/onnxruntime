#!/usr/bin/env python3
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
"""
Dump comprehensive ONNX model information for debugging.

This tool displays detailed type and shape information for all tensors in an ONNX model,
with special highlighting for problematic cases like UNDEFINED types.

Features:
---------
- Dumps all graph inputs, outputs, initializers, and intermediate value_info
- Shows node-by-node input/output information
- Highlights UNDEFINED types and missing shape information
- Supports filtering by node type or tensor name
- Can output in different formats (text, json, csv)

Usage:
------
    # Full model dump
    python dump_onnx_model_info.py model.onnx

    # Only show problematic tensors (UNDEFINED types, missing shapes)
    python dump_onnx_model_info.py model.onnx --problems-only

    # Filter by node type
    python dump_onnx_model_info.py model.onnx --node-type QuantizeLinear DequantizeLinear

    # Show specific tensor
    python dump_onnx_model_info.py model.onnx --tensor scale zero_point

    # JSON output
    python dump_onnx_model_info.py model.onnx --format json > model_info.json
"""

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import onnx
from onnx import ModelProto, TensorProto, ValueInfoProto, helper, numpy_helper


# ANSI color codes for terminal output
class Colors:
    RESET = "\033[0m"
    RED = "\033[91m"
    GREEN = "\033[92m"
    YELLOW = "\033[93m"
    BLUE = "\033[94m"
    MAGENTA = "\033[95m"
    CYAN = "\033[96m"
    BOLD = "\033[1m"
    DIM = "\033[2m"


def supports_color() -> bool:
    """Check if terminal supports colors."""
    return hasattr(sys.stdout, "isatty") and sys.stdout.isatty()


USE_COLOR = supports_color()


def color(text: str, color_code: str) -> str:
    """Apply color to text if terminal supports it."""
    if USE_COLOR:
        return f"{color_code}{text}{Colors.RESET}"
    return text


def get_type_name(elem_type: int) -> str:
    """Get human-readable type name."""
    try:
        return TensorProto.DataType.Name(elem_type)
    except ValueError:
        return f"UNKNOWN({elem_type})"


def get_tensor_info(vi: ValueInfoProto) -> Dict[str, Any]:
    """Extract type and shape information from ValueInfoProto."""
    info = {
        "name": vi.name,
        "elem_type": TensorProto.UNDEFINED,
        "elem_type_name": "UNDEFINED",
        "shape": None,
        "shape_str": "unknown",
        "has_type": False,
        "has_shape": False,
        "is_sequence": False,
        "is_problematic": False,
        "problems": [],
    }

    type_proto = vi.type
    type_kind = type_proto.WhichOneof("value")

    if type_kind == "tensor_type":
        tensor_type = type_proto.tensor_type
        info["elem_type"] = tensor_type.elem_type
        info["elem_type_name"] = get_type_name(tensor_type.elem_type)
        info["has_type"] = tensor_type.elem_type != TensorProto.UNDEFINED

        if tensor_type.HasField("shape"):
            dims = []
            for dim in tensor_type.shape.dim:
                if dim.HasField("dim_value"):
                    dims.append(dim.dim_value)
                elif dim.HasField("dim_param"):
                    dims.append(dim.dim_param)
                else:
                    dims.append("?")
            info["shape"] = dims
            info["shape_str"] = str(dims) if dims else "[]"
            info["has_shape"] = True

    elif type_kind == "sequence_type":
        info["is_sequence"] = True
        elem_type = type_proto.sequence_type.elem_type
        if elem_type.WhichOneof("value") == "tensor_type":
            info["elem_type"] = elem_type.tensor_type.elem_type
            info["elem_type_name"] = f"Sequence[{get_type_name(elem_type.tensor_type.elem_type)}]"
            info["has_type"] = True

    elif type_kind is None:
        info["problems"].append("No type information")

    # Check for problems
    if not info["has_type"] or info["elem_type"] == TensorProto.UNDEFINED:
        info["is_problematic"] = True
        info["problems"].append("UNDEFINED type")

    if not info["has_shape"] and not info["is_sequence"]:
        info["is_problematic"] = True
        info["problems"].append("Missing shape")

    return info


def get_initializer_info(init: onnx.TensorProto) -> Dict[str, Any]:
    """Extract information from an initializer."""
    return {
        "name": init.name,
        "elem_type": init.data_type,
        "elem_type_name": get_type_name(init.data_type),
        "shape": list(init.dims),
        "shape_str": str(list(init.dims)),
        "has_type": True,
        "has_shape": True,
        "is_initializer": True,
        "is_problematic": False,
        "problems": [],
    }


def format_tensor_info(info: Dict[str, Any], indent: str = "  ") -> str:
    """Format tensor info for display."""
    name = info["name"]
    type_name = info["elem_type_name"]
    shape_str = info["shape_str"]

    # Color coding
    if info["is_problematic"]:
        type_str = color(type_name, Colors.RED + Colors.BOLD)
        status = color("[PROBLEM]", Colors.RED)
    else:
        type_str = color(type_name, Colors.GREEN)
        status = color("[OK]", Colors.GREEN)

    line = f"{indent}{name}: {type_str}, shape={shape_str}"

    if info.get("is_initializer"):
        line += color(" (initializer)", Colors.DIM)

    if info["problems"]:
        problems_str = ", ".join(info["problems"])
        line += f" {status} {color(problems_str, Colors.YELLOW)}"

    return line


class ONNXModelDumper:
    """Comprehensive ONNX model information dumper."""

    def __init__(self, model: ModelProto):
        self.model = model
        self.graph = model.graph

        # Build lookup tables
        self._build_lookups()

    def _build_lookups(self):
        """Build lookup tables for efficient access."""
        # Graph inputs (name -> info)
        self.graph_inputs: Dict[str, Dict] = {}
        for vi in self.graph.input:
            self.graph_inputs[vi.name] = get_tensor_info(vi)

        # Graph outputs (name -> info)
        self.graph_outputs: Dict[str, Dict] = {}
        for vi in self.graph.output:
            self.graph_outputs[vi.name] = get_tensor_info(vi)

        # Initializers (name -> info)
        self.initializers: Dict[str, Dict] = {}
        for init in self.graph.initializer:
            self.initializers[init.name] = get_initializer_info(init)

        # Value infos (name -> info)
        self.value_infos: Dict[str, Dict] = {}
        for vi in self.graph.value_info:
            self.value_infos[vi.name] = get_tensor_info(vi)

        # All tensors combined
        self.all_tensors: Dict[str, Dict] = {}
        self.all_tensors.update(self.graph_inputs)
        self.all_tensors.update(self.initializers)
        self.all_tensors.update(self.value_infos)
        self.all_tensors.update(self.graph_outputs)

        # Node outputs (name -> producing node)
        self.tensor_producers: Dict[str, onnx.NodeProto] = {}
        for node in self.graph.node:
            for output in node.output:
                self.tensor_producers[output] = node

        # Node inputs (name -> list of consuming nodes)
        self.tensor_consumers: Dict[str, List[onnx.NodeProto]] = defaultdict(list)
        for node in self.graph.node:
            for inp in node.input:
                if inp:
                    self.tensor_consumers[inp].append(node)

    def get_tensor_info(self, name: str) -> Optional[Dict]:
        """Get info for a tensor by name."""
        if name in self.all_tensors:
            return self.all_tensors[name]

        # Check if it's produced by a node but not in value_info
        if name in self.tensor_producers:
            return {
                "name": name,
                "elem_type": TensorProto.UNDEFINED,
                "elem_type_name": "UNDEFINED",
                "shape": None,
                "shape_str": "unknown",
                "has_type": False,
                "has_shape": False,
                "is_problematic": True,
                "problems": ["Not in value_info"],
                "producer": self.tensor_producers[name].name,
            }

        return None

    def get_node_io_info(self, node: onnx.NodeProto) -> Dict[str, Any]:
        """Get input/output information for a node."""
        inputs = []
        for inp in node.input:
            if inp:
                info = self.get_tensor_info(inp)
                if info:
                    inputs.append(info)
                else:
                    inputs.append({
                        "name": inp,
                        "elem_type_name": "NOT_FOUND",
                        "shape_str": "unknown",
                        "is_problematic": True,
                        "problems": ["Tensor not found"],
                    })
            else:
                inputs.append({"name": "(empty)", "elem_type_name": "N/A", "shape_str": "N/A"})

        outputs = []
        for out in node.output:
            if out:
                info = self.get_tensor_info(out)
                if info:
                    outputs.append(info)
                else:
                    outputs.append({
                        "name": out,
                        "elem_type_name": "NOT_IN_VALUE_INFO",
                        "shape_str": "unknown",
                        "is_problematic": True,
                        "problems": ["Output not in value_info"],
                    })

        return {
            "name": node.name,
            "op_type": node.op_type,
            "inputs": inputs,
            "outputs": outputs,
            "has_problems": any(i.get("is_problematic", False) for i in inputs + outputs),
        }

    def find_problems(self) -> Dict[str, List[Dict]]:
        """Find all problematic tensors in the model."""
        problems = {
            "undefined_types": [],
            "missing_shapes": [],
            "missing_value_info": [],
        }

        # Check all known tensors
        for name, info in self.all_tensors.items():
            if info.get("elem_type") == TensorProto.UNDEFINED:
                problems["undefined_types"].append(info)
            if not info.get("has_shape") and not info.get("is_sequence"):
                problems["missing_shapes"].append(info)

        # Check node outputs not in value_info
        for node in self.graph.node:
            for out in node.output:
                if out and out not in self.all_tensors:
                    problems["missing_value_info"].append({
                        "name": out,
                        "producer_node": node.name,
                        "producer_op": node.op_type,
                    })

        return problems

    def dump_summary(self) -> str:
        """Generate a summary of the model."""
        lines = []
        lines.append(color("=" * 70, Colors.CYAN))
        lines.append(color("ONNX Model Summary", Colors.CYAN + Colors.BOLD))
        lines.append(color("=" * 70, Colors.CYAN))

        # Model info
        if self.model.HasField("ir_version"):
            lines.append(f"IR Version: {self.model.ir_version}")

        opsets = []
        for opset in self.model.opset_import:
            domain = opset.domain or "ai.onnx"
            opsets.append(f"{domain}:{opset.version}")
        lines.append(f"Opsets: {', '.join(opsets)}")

        # Counts
        lines.append(f"\nGraph: {self.graph.name or '(unnamed)'}")
        lines.append(f"  Inputs: {len(self.graph.input)}")
        lines.append(f"  Outputs: {len(self.graph.output)}")
        lines.append(f"  Initializers: {len(self.graph.initializer)}")
        lines.append(f"  Value Infos: {len(self.graph.value_info)}")
        lines.append(f"  Nodes: {len(self.graph.node)}")

        # Node type distribution
        node_types = defaultdict(int)
        for node in self.graph.node:
            node_types[node.op_type] += 1
        lines.append("\nNode Types:")
        for op_type, count in sorted(node_types.items(), key=lambda x: -x[1])[:15]:
            lines.append(f"  {op_type}: {count}")
        if len(node_types) > 15:
            lines.append(f"  ... and {len(node_types) - 15} more types")

        # Problems
        problems = self.find_problems()
        total_problems = sum(len(v) for v in problems.values())
        if total_problems > 0:
            lines.append(color(f"\nProblems Found: {total_problems}", Colors.RED + Colors.BOLD))
            if problems["undefined_types"]:
                lines.append(color(f"  UNDEFINED types: {len(problems['undefined_types'])}", Colors.RED))
            if problems["missing_shapes"]:
                lines.append(color(f"  Missing shapes: {len(problems['missing_shapes'])}", Colors.YELLOW))
            if problems["missing_value_info"]:
                lines.append(color(f"  Missing value_info: {len(problems['missing_value_info'])}", Colors.YELLOW))
        else:
            lines.append(color("\nNo problems found!", Colors.GREEN))

        return "\n".join(lines)

    def dump_graph_inputs(self) -> str:
        """Dump graph input information."""
        lines = []
        lines.append(color("\n" + "=" * 70, Colors.BLUE))
        lines.append(color("Graph Inputs", Colors.BLUE + Colors.BOLD))
        lines.append(color("=" * 70, Colors.BLUE))

        for name, info in self.graph_inputs.items():
            is_init = name in self.initializers
            init_marker = color(" [init]", Colors.DIM) if is_init else ""
            lines.append(format_tensor_info(info) + init_marker)

        return "\n".join(lines)

    def dump_graph_outputs(self) -> str:
        """Dump graph output information."""
        lines = []
        lines.append(color("\n" + "=" * 70, Colors.BLUE))
        lines.append(color("Graph Outputs", Colors.BLUE + Colors.BOLD))
        lines.append(color("=" * 70, Colors.BLUE))

        for name, info in self.graph_outputs.items():
            lines.append(format_tensor_info(info))

        return "\n".join(lines)

    def dump_initializers(self) -> str:
        """Dump initializer information."""
        lines = []
        lines.append(color("\n" + "=" * 70, Colors.BLUE))
        lines.append(color(f"Initializers ({len(self.initializers)})", Colors.BLUE + Colors.BOLD))
        lines.append(color("=" * 70, Colors.BLUE))

        for name, info in self.initializers.items():
            lines.append(format_tensor_info(info))

        return "\n".join(lines)

    def dump_value_infos(self) -> str:
        """Dump value_info (intermediate tensor) information."""
        lines = []
        lines.append(color("\n" + "=" * 70, Colors.BLUE))
        lines.append(color(f"Value Infos ({len(self.value_infos)})", Colors.BLUE + Colors.BOLD))
        lines.append(color("=" * 70, Colors.BLUE))

        if not self.value_infos:
            lines.append("  (none)")
        else:
            for name, info in self.value_infos.items():
                lines.append(format_tensor_info(info))

        return "\n".join(lines)

    def dump_nodes(
        self,
        node_types: Optional[Set[str]] = None,
        problems_only: bool = False,
    ) -> str:
        """Dump node-by-node information."""
        lines = []
        lines.append(color("\n" + "=" * 70, Colors.MAGENTA))
        lines.append(color("Nodes (with I/O info)", Colors.MAGENTA + Colors.BOLD))
        lines.append(color("=" * 70, Colors.MAGENTA))

        for node in self.graph.node:
            # Filter by node type
            if node_types and node.op_type not in node_types:
                continue

            node_info = self.get_node_io_info(node)

            # Filter by problems
            if problems_only and not node_info["has_problems"]:
                continue

            # Node header
            status = color("[PROBLEM]", Colors.RED) if node_info["has_problems"] else ""
            lines.append(f"\n{color(node.op_type, Colors.CYAN + Colors.BOLD)}: {node.name} {status}")

            # Inputs
            lines.append("  Inputs:")
            for i, inp in enumerate(node_info["inputs"]):
                lines.append(f"    [{i}] " + format_tensor_info(inp, indent=""))

            # Outputs
            lines.append("  Outputs:")
            for i, out in enumerate(node_info["outputs"]):
                lines.append(f"    [{i}] " + format_tensor_info(out, indent=""))

        return "\n".join(lines)

    def dump_problems(self) -> str:
        """Dump detailed problem report."""
        lines = []
        lines.append(color("\n" + "=" * 70, Colors.RED))
        lines.append(color("Problem Report", Colors.RED + Colors.BOLD))
        lines.append(color("=" * 70, Colors.RED))

        problems = self.find_problems()

        if problems["undefined_types"]:
            lines.append(color("\nTensors with UNDEFINED type:", Colors.RED + Colors.BOLD))
            for info in problems["undefined_types"]:
                lines.append(format_tensor_info(info))
                # Show where this tensor is used
                if info["name"] in self.tensor_consumers:
                    consumers = self.tensor_consumers[info["name"]]
                    consumer_str = ", ".join(f"{n.name}({n.op_type})" for n in consumers[:3])
                    if len(consumers) > 3:
                        consumer_str += f" ... +{len(consumers) - 3} more"
                    lines.append(color(f"      Used by: {consumer_str}", Colors.DIM))

        if problems["missing_shapes"]:
            lines.append(color("\nTensors with missing shape:", Colors.YELLOW + Colors.BOLD))
            for info in problems["missing_shapes"]:
                if info not in problems["undefined_types"]:  # Avoid duplicates
                    lines.append(format_tensor_info(info))

        if problems["missing_value_info"]:
            lines.append(color("\nNode outputs not in value_info:", Colors.YELLOW + Colors.BOLD))
            for info in problems["missing_value_info"]:
                lines.append(
                    f"  {info['name']} (from {info['producer_node']}, op={info['producer_op']})"
                )

        if not any(problems.values()):
            lines.append(color("\nNo problems found!", Colors.GREEN + Colors.BOLD))

        return "\n".join(lines)

    def to_json(self) -> Dict[str, Any]:
        """Export model info as JSON."""
        return {
            "model_info": {
                "ir_version": self.model.ir_version if self.model.HasField("ir_version") else None,
                "opsets": [
                    {"domain": op.domain or "ai.onnx", "version": op.version}
                    for op in self.model.opset_import
                ],
            },
            "graph_name": self.graph.name,
            "graph_inputs": list(self.graph_inputs.values()),
            "graph_outputs": list(self.graph_outputs.values()),
            "initializers": list(self.initializers.values()),
            "value_infos": list(self.value_infos.values()),
            "nodes": [self.get_node_io_info(node) for node in self.graph.node],
            "problems": self.find_problems(),
        }


def main():
    parser = argparse.ArgumentParser(
        description="Dump ONNX model information for debugging",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("model", help="Input ONNX model path")
    parser.add_argument("--format", "-f", choices=["text", "json"], default="text", help="Output format")
    parser.add_argument("--problems-only", "-p", action="store_true", help="Only show problematic items")
    parser.add_argument("--node-type", "-n", nargs="+", help="Filter by node type(s)")
    parser.add_argument("--tensor", "-t", nargs="+", help="Show info for specific tensor(s)")
    parser.add_argument("--no-color", action="store_true", help="Disable colored output")
    parser.add_argument("--summary-only", "-s", action="store_true", help="Only show summary")
    parser.add_argument("--show-nodes", action="store_true", help="Show node-by-node I/O info")

    args = parser.parse_args()

    # Handle color setting
    global USE_COLOR
    if args.no_color:
        USE_COLOR = False

    # Load model
    model = onnx.load(args.model)
    dumper = ONNXModelDumper(model)

    if args.format == "json":
        print(json.dumps(dumper.to_json(), indent=2, default=str))
        return

    # Text output
    if args.tensor:
        # Show specific tensors
        for tensor_name in args.tensor:
            info = dumper.get_tensor_info(tensor_name)
            if info:
                print(format_tensor_info(info))
            else:
                print(f"{tensor_name}: NOT FOUND")
        return

    # Full dump
    print(dumper.dump_summary())

    if args.summary_only:
        return

    if args.problems_only:
        print(dumper.dump_problems())
        return

    print(dumper.dump_graph_inputs())
    print(dumper.dump_graph_outputs())

    if not args.problems_only:
        print(dumper.dump_value_infos())

    if args.show_nodes:
        node_types = set(args.node_type) if args.node_type else None
        print(dumper.dump_nodes(node_types=node_types, problems_only=args.problems_only))

    print(dumper.dump_problems())


if __name__ == "__main__":
    main()
