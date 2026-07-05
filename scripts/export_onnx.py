#!/usr/bin/env python3
"""
export_onnx.py - Export BERT+LoRA model to ONNX format for edge deployment

Usage:
    python scripts/export_onnx.py --target jetson       # INT8 quantized for Jetson
    python scripts/export_onnx.py --target raspberry    # INT8 quantized for Raspberry Pi
    python scripts/export_onnx.py --target edge         # FP16 for edge server
    python scripts/export_onnx.py --target cloud         # FP32 full precision
"""

import argparse
import os
import sys
from typing import Dict, List, Optional

import numpy as np


def parse_args() -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description="Export BERT+LoRA to ONNX")
    parser.add_argument(
        "--model-name", type=str, default="bert-base-uncased",
        help="Pretrained model name"
    )
    parser.add_argument(
        "--num-labels", type=int, default=4,
        help="Number of classification labels"
    )
    parser.add_argument(
        "--max-seq-length", type=int, default=128,
        help="Maximum sequence length"
    )
    parser.add_argument(
        "--target", type=str, default="jetson",
        choices=["jetson", "raspberry", "edge", "cloud"],
        help="Target deployment device"
    )
    parser.add_argument(
        "--output-dir", type=str, default="checkpoints",
        help="Output directory for ONNX model"
    )
    parser.add_argument(
        "--lora-rank", type=int, default=None,
        help="LoRA rank (None = no LoRA, just base model)"
    )
    return parser.parse_args()


def get_target_config(target: str) -> Dict:
    """Get quantization and configuration for target device."""
    configs = {
        "jetson": {
            "quantize": True,
            "quant_mode": "int8",
            "max_seq_length": 128,
            "opset_version": 15,
            "description": "Jetson AGX Orin (INT8, TensorRT compatible)",
        },
        "raspberry": {
            "quantize": True,
            "quant_mode": "int8",
            "max_seq_length": 64,
            "opset_version": 14,
            "description": "Raspberry Pi 4 (INT8, ONNX Runtime ARM)",
        },
        "edge": {
            "quantize": True,
            "quant_mode": "fp16",
            "max_seq_length": 128,
            "opset_version": 15,
            "description": "Edge Server (FP16, RTX 4090)",
        },
        "cloud": {
            "quantize": False,
            "quant_mode": "fp32",
            "max_seq_length": 512,
            "opset_version": 15,
            "description": "Cloud Server (FP32, A100)",
        },
    }
    return configs[target]


def export_to_onnx(
    model_name: str,
    num_labels: int,
    max_seq_length: int,
    output_dir: str,
    opset_version: int = 15,
) -> str:
    """
    Export BERT model to ONNX format.

    Args:
        model_name: Pretrained model name
        num_labels: Number of classification labels
        max_seq_length: Maximum sequence length
        output_dir: Output directory
        opset_version: ONNX opset version

    Returns:
        Path to exported ONNX file
    """
    try:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
    except ImportError:
        print("ERROR: PyTorch and transformers required for ONNX export.")
        print("Install with: pip install torch transformers")
        sys.exit(1)

    os.makedirs(output_dir, exist_ok=True)

    model = AutoModelForSequenceClassification.from_pretrained(
        model_name, num_labels=num_labels
    )
    model.eval()

    tokenizer = AutoTokenizer.from_pretrained(model_name)

    dummy_input = tokenizer(
        "This is a sample input for ONNX export.",
        return_tensors="pt",
        max_length=max_seq_length,
        truncation=True,
        padding="max_length",
    )

    onnx_path = os.path.join(output_dir, f"{model_name}-cls.onnx")

    torch.onnx.export(
        model,
        (dummy_input["input_ids"], dummy_input["attention_mask"]),
        onnx_path,
        opset_version=opset_version,
        input_names=["input_ids", "attention_mask"],
        output_names=["logits"],
        dynamic_axes={
            "input_ids": {0: "batch_size"},
            "attention_mask": {0: "batch_size"},
            "logits": {0: "batch_size"},
        },
    )

    print(f"  ONNX exported: {onnx_path}")
    print(f"  Input: input_ids ({max_seq_length}), attention_mask ({max_seq_length})")
    print(f"  Output: logits ({num_labels})")
    return onnx_path


def quantize_onnx(
    onnx_path: str,
    quant_mode: str = "int8",
) -> str:
    """
    Quantize ONNX model to INT8 or FP16.

    Args:
        onnx_path: Path to FP32 ONNX model
        quant_mode: 'int8' or 'fp16'

    Returns:
        Path to quantized ONNX file
    """
    try:
        import onnx
        from onnxruntime.quantization import quantize_dynamic, QuantType
    except ImportError:
        print(f"  WARNING: onnxruntime not available, skipping {quant_mode} quantization")
        print("  Install with: pip install onnx onnxruntime")
        return onnx_path

    if quant_mode == "int8":
        quant_path = onnx_path.replace(".onnx", "-int8.onnx")
        quantize_dynamic(
            onnx_path,
            quant_path,
            weight_type=QuantType.QUInt8,
        )
    elif quant_mode == "fp16":
        from onnxconverter_mlir import float16
        quant_path = onnx_path.replace(".onnx", "-fp16.onnx")
        try:
            float16.convert_float_to_float16(onnx_path, quant_path)
        except ImportError:
            print("  WARNING: onnxconverter-mlir not available, skipping FP16")
            return onnx_path
    else:
        return onnx_path

    # Verify
    model = onnx.load(quant_path)
    orig_size = os.path.getsize(onnx_path) / (1024 * 1024)
    quant_size = os.path.getsize(quant_path) / (1024 * 1024)
    print(f"  Quantized: {quant_path}")
    print(f"  Size: {orig_size:.1f} MB -> {quant_size:.1f} MB ({quant_size/orig_size*100:.0f}%)")
    return quant_path


def main() -> None:
    """Main entry point."""
    args = parse_args()
    config = get_target_config(args.target)

    print("=" * 60)
    print(f"  ONNX Export for: {config['description']}")
    print("=" * 60)

    max_seq = config["max_seq_length"] if args.max_seq_length > config["max_seq_length"] else args.max_seq_length

    # Step 1: Export to ONNX
    print("\n[1/2] Exporting to ONNX...")
    onnx_path = export_to_onnx(
        model_name=args.model_name,
        num_labels=args.num_labels,
        max_seq_length=max_seq,
        output_dir=args.output_dir,
        opset_version=config["opset_version"],
    )

    # Step 2: Quantize if needed
    if config["quantize"]:
        print(f"\n[2/2] Quantizing to {config['quant_mode'].upper()}...")
        quant_path = quantize_onnx(onnx_path, config["quant_mode"])
    else:
        quant_path = onnx_path

    print(f"\n{'=' * 60}")
    print(f"  Export complete: {quant_path}")
    print(f"  Target: {args.target} ({config['description']})")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()
