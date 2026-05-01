#!/usr/bin/env python3
"""Patch Metal iq4_nl centroids from a CLR Lloyd-Max sidecar.

This is a local bring-up tool for CLR KV cache experiments. The current Metal
iq4_nl kernels use a compile-time centroid table, so changing the learned
codebook requires rewriting ggml-metal.metal and rebuilding llama.cpp.
"""

from __future__ import annotations

import argparse
import re
import struct
from pathlib import Path


TABLE_RE = re.compile(
    r"constexpr constant static float kvalues_iq4nl_f\[16\] = \{\n.*?\n\};",
    re.DOTALL,
)


def load_centroids(path: Path) -> list[float]:
    data = path.read_bytes()
    if len(data) != 16 * 4:
        raise SystemExit(f"expected 64-byte f32 sidecar for 4-bit codebook, got {len(data)} bytes")
    return list(struct.unpack("<16f", data))


def format_table(values: list[float], source: Path) -> str:
    rows = []
    for i in range(0, 16, 4):
        rows.append("    " + ", ".join(f"{v: .10f}f" for v in values[i : i + 4]))
    return (
        "// CLR: Lloyd-Max 4-bit codebook patched from sidecar.\n"
        f"// Source sidecar: {source.name}\n"
        "constexpr constant static float kvalues_iq4nl_f[16] = {\n"
        + ",\n".join(rows)
        + "\n};"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("sidecar", type=Path, help="*.codebook.<head_dim>.<sig|noise>.4.bin")
    parser.add_argument(
        "--metal",
        type=Path,
        default=Path("ggml/src/ggml-metal/ggml-metal.metal"),
        help="path to ggml-metal.metal from the llama.cpp repo root",
    )
    args = parser.parse_args()

    values = load_centroids(args.sidecar)
    metal = args.metal
    text = metal.read_text()
    patched, count = TABLE_RE.subn(format_table(values, args.sidecar), text, count=1)
    if count != 1:
        raise SystemExit("could not find kvalues_iq4nl_f table")
    metal.write_text(patched)
    print(f"patched {metal} from {args.sidecar}")


if __name__ == "__main__":
    main()
