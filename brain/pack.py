"""Write the ready networks as plain numbers, for net.dy.

uv run python brain/pack.py
"""

from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper

HERE = Path(__file__).resolve().parent
POLICIES = HERE.parent / "src/microstar/policies"

for name in ("walking", "standing"):
    graph = onnx.load(POLICIES / f"{name}.onnx").graph
    parts = {t.name: numpy_helper.to_array(t) for t in graph.initializer}
    order = [graph.node[0].input[1], graph.node[1].input[1]]
    order += [f"mlp.{k}.{part}" for k in (0, 2, 4, 6) for part in ("weight", "bias")]
    out = HERE / f"{name}.net"
    out.write_bytes(b"".join(parts[key].astype("<f4").tobytes() for key in order))
    print(out.name, sum(parts[key].size for key in order), "numbers")
