#!/usr/bin/env python3
"""Write a public synthetic forward-only creature and training corpus.

Used as CREATURE / TRAIN_DATA for scripts/run-scorer-cohort-ab.sh (issue #306)
and, through scripts/public-fixture.sh, as the default of the other benchmark
scripts (issue #363). Deterministic from --seed.

  python3 scripts/synthetic-cohort-fixture.py --out DIR \
      [--inputs 64] [--hidden 128,128] [--outputs 1] [--records 20000] [--seed 1]

Writes DIR/creature.json (fully connected layer to layer, TANH hidden,
IDENTITY output) and DIR/data/0.bin (little-endian f32 records, each the
inputs followed by the outputs). Targets are the creature's own forward pass
plus small Gaussian noise and an extra nonlinear term, so the incumbent is
fitted but improvable.
"""

import argparse
import json
import math
import os
import random
import struct


def build(args):
    rng = random.Random(args.seed)
    widths = [int(w) for w in args.hidden.split(",") if w.strip()]
    layers = [[f"input-{i}" for i in range(args.inputs)]]
    for li, w in enumerate(widths):
        layers.append([f"h{li}-{j}" for j in range(w)])
    layers.append([f"output-{k}" for k in range(args.outputs)])

    neurons = []
    synapses = []
    for li, layer in enumerate(layers[1:], start=1):
        kind = "output" if li == len(layers) - 1 else "hidden"
        squash = "IDENTITY" if kind == "output" else "TANH"
        sd = 1.0 / math.sqrt(len(layers[li - 1]))
        for uuid in layer:
            neurons.append(
                {
                    "type": kind,
                    "uuid": uuid,
                    "bias": round(rng.gauss(0.0, 0.1), 6),
                    "squash": squash,
                }
            )
            for src in layers[li - 1]:
                synapses.append(
                    {
                        "fromUUID": src,
                        "toUUID": uuid,
                        "weight": round(rng.gauss(0.0, sd), 6),
                    }
                )
    creature = {
        "semanticVersion": "4.0.0",
        "forwardOnly": True,
        "input": args.inputs,
        "output": args.outputs,
        "neurons": neurons,
        "synapses": synapses,
    }
    return rng, layers, creature


def forward(layers, creature, x):
    values = {f"input-{i}": v for i, v in enumerate(x)}
    incoming = {}
    for s in creature["synapses"]:
        incoming.setdefault(s["toUUID"], []).append(s)
    for n in creature["neurons"]:
        total = n["bias"]
        for s in incoming[n["uuid"]]:
            total += values[s["fromUUID"]] * s["weight"]
        values[n["uuid"]] = math.tanh(total) if n["squash"] == "TANH" else total
    return [values[u] for u in layers[-1]]


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--out", required=True)
    p.add_argument("--inputs", type=int, default=64)
    p.add_argument("--hidden", default="128,128")
    p.add_argument("--outputs", type=int, default=1)
    p.add_argument("--records", type=int, default=20000)
    p.add_argument("--seed", type=int, default=1)
    args = p.parse_args()
    if args.inputs < 1 or args.outputs < 1 or args.records < 1:
        p.error("--inputs, --outputs and --records must be >= 1")

    rng, layers, creature = build(args)
    data_dir = os.path.join(args.out, "data")
    os.makedirs(data_dir, exist_ok=True)
    with open(os.path.join(args.out, "creature.json"), "w") as f:
        json.dump(creature, f, indent=1)
        f.write("\n")

    fmt = "<" + "f" * (args.inputs + args.outputs)
    with open(os.path.join(data_dir, "0.bin"), "wb") as f:
        for _ in range(args.records):
            x = [rng.uniform(-1.0, 1.0) for _ in range(args.inputs)]
            y = forward(layers, creature, x)
            extra = 0.3 * math.sin(3.0 * x[0]) * x[-1]
            y = [v + extra + rng.gauss(0.0, 0.05) for v in y]
            f.write(struct.pack(fmt, *x, *y))


if __name__ == "__main__":
    main()
