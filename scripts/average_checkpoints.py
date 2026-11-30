"""Average complete model states from distinct epochs of the same experiment."""
import argparse
import hashlib
import os
import tempfile
from pathlib import Path

import torch


def average_checkpoints(paths):
    if len(paths) < 2:
        raise ValueError("Provide checkpoints from at least two epochs")
    accumulated, dtypes, sources = {}, {}, {}
    config = None
    latest_epoch = -1
    for path in paths:
        with path.open("rb") as f:
            sha256 = hashlib.file_digest(f, "sha256").hexdigest()
            f.seek(0)
            checkpoint = torch.load(f, map_location="cpu", weights_only=True)
        epoch = checkpoint["epoch"]
        if type(epoch) is not int or epoch < 1 or epoch in sources:
            raise ValueError(f"{path}: expected a distinct positive integer epoch; got {epoch!r}")
        state = checkpoint["model"]
        if not isinstance(state, dict) or not state:
            raise ValueError(f"{path}: expected a nonempty model state")
        first = not sources
        if first:
            config = checkpoint["config"]
        elif checkpoint["config"] != config or state.keys() != accumulated.keys():
            raise ValueError(f"{path}: config or model state keys differ")
        for key, value in state.items():
            if not isinstance(value, torch.Tensor):
                raise TypeError(f"{path}: {key} is not a tensor")
            if not first and (value.shape != accumulated[key].shape or value.dtype != dtypes[key]):
                raise ValueError(f"{path}: {key} shape or dtype differs")
            if first:
                dtypes[key] = value.dtype
            if value.is_floating_point() or value.is_complex():
                if first:
                    dtype = torch.complex128 if value.is_complex() else torch.float64
                    accumulated[key] = value.to(dtype=dtype, copy=True)
                else:
                    accumulated[key].add_(value)
            elif epoch > latest_epoch:
                accumulated[key] = value.clone()
        sources[epoch] = {"epoch": epoch, "file": path.name, "sha256": sha256}
        latest_epoch = max(latest_epoch, epoch)
        del state, checkpoint
    count = len(paths)
    for key, value in accumulated.items():
        if value.is_floating_point() or value.is_complex():
            accumulated[key] = value.div_(count).to(dtypes[key])
    return {
        "config": config,
        "model": accumulated,
        "provenance": {
            "method": "uniform_epoch_average",
            "floating_parameters_and_buffers": "arithmetic mean",
            "integer_and_bool_buffers": f"copied from epoch {latest_epoch}",
            "sources": [sources[epoch] for epoch in sorted(sources)],
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("checkpoints", type=Path, nargs="+")
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}")
    torch.set_num_threads(2)
    result = average_checkpoints(args.checkpoints)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=args.output.parent, suffix=".pt.tmp", delete=False) as out:
        tmp = Path(out.name)
    try:
        torch.save(result, tmp)
        # Publish only a complete file and do not replace a concurrent writer's result.
        os.link(tmp, args.output)
    finally:
        tmp.unlink(missing_ok=True)
    print(f"Saved {args.output} using epochs {[r['epoch'] for r in result['provenance']['sources']]}")


if __name__ == "__main__":
    main()
