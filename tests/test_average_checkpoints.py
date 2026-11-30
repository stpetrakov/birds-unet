"""Regression tests for epoch averaging, including BatchNorm state."""
import hashlib
from pathlib import Path
import tempfile
import unittest

import torch

from scripts.average_checkpoints import average_checkpoints


class TestCheckpointAveraging(unittest.TestCase):
    def save_epoch(self, directory, epoch, config):
        model = {
            "weight": torch.tensor([epoch], dtype=torch.float16),
            "bn.running_mean": torch.tensor([epoch * 2.], dtype=torch.float32),
            "bn.num_batches_tracked": torch.tensor(epoch * 10),
        }
        path = directory / f"{epoch}.pt"
        torch.save({"config": config, "epoch": epoch, "model": model}, path)
        return path

    def test_buffers_and_provenance(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            config = {"name": "example"}
            paths = [self.save_epoch(directory, epoch, config) for epoch in [3, 1, 2]]
            averaged = average_checkpoints(paths)
            model = averaged["model"]
            self.assertEqual(model["weight"].dtype, torch.float16)
            self.assertEqual(model["weight"].item(), 2.)
            self.assertEqual(model["bn.running_mean"].item(), 4.)
            self.assertEqual(model["bn.num_batches_tracked"].item(), 30)
            self.assertNotIn("val_iou", averaged)
            self.assertEqual(averaged["config"], config)
            sources = averaged["provenance"]["sources"]
            self.assertEqual([source["epoch"] for source in sources], [1, 2, 3])
            for source in sources:
                path = directory / source["file"]
                with path.open("rb") as f:
                    self.assertEqual(hashlib.file_digest(f, "sha256").hexdigest(), source["sha256"])

    def test_mismatched_configs_and_duplicate_epochs(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            first = self.save_epoch(directory, 1, {"size": 224})
            second = self.save_epoch(directory, 2, {"size": 384})
            with self.assertRaisesRegex(ValueError, "config"):
                average_checkpoints([first, second])
            with self.assertRaisesRegex(ValueError, "distinct"):
                average_checkpoints([first, first])


if __name__ == "__main__":
    unittest.main()
