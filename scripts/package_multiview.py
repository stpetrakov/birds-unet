"""Package trained U-Nets specified by a fixed YAML recipe; no fitting or evaluation.

Example recipe:
  name: multiview_04_06
  size: 512
  threshold: 0.5
  members:
    - {checkpoint: 04_refine/best.pt, weight: 1, flip: true, zoom_scale: 1.7, local_weight: 0.5}
    - {checkpoint: 06_roi/best.pt, weight: 1}

Each checkpoint path is relative to --runs-dir. A member can override its input
size, set global_scales (e.g. [320,384,448]), pin the input file with sha256 and add a reference to it with source_url.
"""
import argparse
import hashlib
import os
from pathlib import Path
import sys
import tempfile

import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from model import build_model


def sha256(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def load_recipe(recipe_path, runs_dir, destination=None):
    recipe = yaml.safe_load(recipe_path.read_text(encoding="utf-8"))
    threshold = recipe.get("threshold", .5)
    if not 0 < threshold < 1 or not isinstance(recipe["size"], int) or recipe["size"] < 1:
        raise ValueError("Expected 0 < threshold < 1 and a positive integer canvas size")
    config = {"name": recipe["name"], "encoder": "multiview", "size": recipe["size"],
              "threshold": threshold, "members": []}
    provenance, state = [], {}
    for index, member in enumerate(recipe["members"]):
        allowed = {"checkpoint", "size", "weight", "flip", "zoom_scale", "local_weight", "global_scales", "sha256", "source_url"}
        unknown = set(member) - allowed
        if unknown:
            raise ValueError(f"Unknown member fields: {sorted(unknown)}")
        relative = Path(member["checkpoint"])
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError("Member checkpoint paths must be relative to --runs-dir")
        path = runs_dir / relative
        if destination is not None and path.resolve() == destination.resolve():
            raise ValueError("Output path matches a source checkpoint")
        # A training job may atomically replace best.pt while packaging. Hash and
        # deserialize the same open file so the recorded digest names these weights.
        with path.open("rb") as handle:
            digest = hashlib.file_digest(handle, "sha256").hexdigest()
            if "sha256" in member and digest != member["sha256"]:
                raise ValueError(f"Source SHA256 mismatch for {relative}")
            handle.seek(0)
            source = torch.load(handle, map_location="cpu", weights_only=True)
        member_config = source["config"]
        spec = {"config": member_config, "size": member.get("size", member_config["size"])}
        for key in ("weight", "flip", "zoom_scale", "local_weight", "global_scales"):
            if key in member:
                spec[key] = member[key]
        config["members"].append(spec)
        record = {"checkpoint": relative.as_posix(), "sha256": digest, "run": member_config["name"],
                  "epoch": source.get("epoch")}
        if "global_scales" in member:
            record["global_scales"] = member["global_scales"]
        if "source_url" in member:
            record["source_url"] = member["source_url"]
        provenance.append(record)
        state.update({f"members.{index}.{key}": tensor for key, tensor in source["model"].items()})

    return config, state, {"recipe_sha256": sha256(recipe_path), "members": provenance}


def package(recipe_path, runs_dir, destination, storage_dtype="fp32"):
    config, state, provenance = load_recipe(recipe_path, runs_dir, destination)
    with torch.device("meta"):
        model = build_model(config, pretrained=False)
    model.load_state_dict(state, strict=True, assign=True)
    weights = model.state_dict()
    if storage_dtype == "fp16":
        weights = {key: value.half() if value.is_floating_point() else value
                   for key, value in weights.items()}
    provenance["storage_dtype"] = storage_dtype
    artifact = {"config": config, "model": weights, "provenance": provenance}
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=destination.parent, delete=False) as tmp:
        temp_path = Path(tmp.name)
    try:
        torch.save(artifact, temp_path)
        os.replace(temp_path, destination)
    finally:
        temp_path.unlink(missing_ok=True)
    print(f"Packaged {len(config['members'])} trained member(s) into {destination}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--recipe", type=Path, required=True)
    parser.add_argument("--runs-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--storage-dtype", choices=("fp32", "fp16"), default="fp32",
                        help="Precision of floating-point weights stored on disk")
    args = parser.parse_args()
    package(args.recipe, args.runs_dir, args.output, args.storage_dtype)


if __name__ == "__main__":
    main()
