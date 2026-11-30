"""Small CPU/GPU correctness suite: python -m unittest networks.test_lstm -v"""

import copy
import math
import unittest

import torch
from torch.nn import functional as F

from networks import data_loader
from networks.lstm import AreaLSTM, LevelLSTM
from networks.evaluate_lstm import regression_metrics


def example_batch():
    """Four synthetic levels: none, horizontal, vertical, horizontal subworld."""
    batch = {
        "overworld": torch.zeros(4, 12, 27, 6),
        "subworldHorizontal": torch.zeros(4, 12, 27, 5),
        "subworldVertical": torch.zeros(4, 12, 7, 48),
        "scalars": torch.zeros(4, data_loader.RAW_SCALAR_COUNT),
        "label": torch.tensor([0.05, 0.2, 0.65, 0.9]),
    }
    cols = data_loader.SIZE_COLUMNS
    for row, width in enumerate((6, 4, 5, 3)):
        batch["overworld"][row, :, :, :width] = torch.randint(2, (12, 27, width)).float()
        batch["overworld"][row, 11, :, :width] = 1
        batch["scalars"][row, cols["overworldWidth"]] = width
        batch["scalars"][row, cols["overworldHeight"]] = 27
    for row, width in ((1, 5), (3, 3)):
        batch["subworldHorizontal"][row, :, :, :width] = torch.randint(2, (12, 27, width)).float()
        batch["subworldHorizontal"][row, 11, :, :width] = 1
        batch["scalars"][row, cols["subworldWidth"]] = width
        batch["scalars"][row, cols["subworldHeight"]] = 27
    batch["subworldVertical"][2] = torch.randint(2, (12, 7, 48)).float()
    batch["subworldVertical"][2, 11] = 1
    batch["scalars"][2, cols["subworldWidth"]] = 48
    batch["scalars"][2, cols["subworldHeight"]] = 7
    return batch


class LSTMTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.old_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        cls.devices = [torch.device("cpu")]
        if torch.backends.mps.is_available():
            cls.devices.append(torch.device("mps"))
        if torch.cuda.is_available():
            cls.devices.append(torch.device("cuda"))

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.old_threads)

    def setUp(self):
        torch.manual_seed(444)
        self.batch = example_batch()
        self.model = LevelLSTM()

    def test_architecture(self):
        self.assertEqual(sum(p.numel() for p in self.model.parameters()), 453121)
        self.assertEqual(self.model.fc_layers[0].in_features, 346)
        for branch in (self.model.overworld, self.model.subworld_horizontal, self.model.subworld_vertical):
            self.assertEqual(branch.lstm.hidden_size, 64)
            self.assertEqual(branch.lstm.num_layers, 1)
            self.assertFalse(branch.lstm.bidirectional)

    def test_output_and_gradients(self):
        for device in self.devices:
            with self.subTest(device=device):
                model = copy.deepcopy(self.model).to(device)
                prediction = model(self.batch, device=device)
                self.assertEqual(prediction.shape, (4,))
                self.assertTrue(((prediction >= 0) & (prediction <= 1)).all().item())
                F.binary_cross_entropy(prediction, self.batch["label"].to(device)).backward()
                for name, parameter in model.named_parameters():
                    self.assertIsNotNone(parameter.grad, name)
                    self.assertTrue(torch.isfinite(parameter.grad).all().item(), name)
                    self.assertGreater(parameter.grad.abs().sum().item(), 0, name)

    def test_absent_summaries_and_scalar_values(self):
        for device in self.devices:
            with self.subTest(device=device):
                model = copy.deepcopy(self.model).to(device)
                captured = []
                handle = model.fc_layers[0].register_forward_pre_hook(
                    lambda module, args: captured.append(args[0].detach().cpu()))
                model(self.batch, device=device)
                handle.remove()
                features = captured[0]
                self.assertEqual(features.shape, (4, 346))
                self.assertEqual(torch.count_nonzero(features[[0, 2], 64:128]).item(), 0)
                self.assertEqual(torch.count_nonzero(features[[0, 1, 3], 128:192]).item(), 0)
                torch.testing.assert_close(features[:, 192:], self.batch["scalars"])

    def test_single_level_batches(self):
        for device in self.devices:
            with self.subTest(device=device), torch.no_grad():
                model = copy.deepcopy(self.model).to(device).eval()
                expected = model(self.batch)
                for row in range(4):
                    single = {key: value[row:row + 1] for key, value in self.batch.items()}
                    actual = model(single)
                    self.assertEqual(actual.shape, (1,))
                    torch.testing.assert_close(actual, expected[row:row + 1], atol=1e-6, rtol=1e-6)

    def test_padding_invariance(self):
        padded = dict(self.batch)
        for key in ("overworld", "subworldHorizontal"):
            padded[key] = F.pad(self.batch[key], (0, 7))
        padded["subworldVertical"] = F.pad(self.batch["subworldVertical"], (0, 0, 0, 7))
        for device in self.devices:
            with self.subTest(device=device), torch.no_grad():
                model = copy.deepcopy(self.model).to(device).eval()
                torch.testing.assert_close(model(self.batch), model(padded), atol=1e-6, rtol=1e-6)

    def test_cross_section_padding_and_invalid_lengths(self):
        for device in self.devices:
            for vertical in (False, True):
                with self.subTest(device=device, vertical=vertical), torch.no_grad():
                    area = AreaLSTM(vertical=vertical).to(device)
                    grid = torch.rand(2, 12, 9, 40, device=device) if vertical else torch.rand(2, 12, 20, 7, device=device)
                    lengths = torch.tensor([9, 5]) if vertical else torch.tensor([7, 4])
                    manual = F.pad(grid, (0, 8)) if vertical else F.pad(grid, (0, 0, 0, 7))
                    torch.testing.assert_close(area(grid, lengths), area(manual, lengths))
                    for bad in (torch.tensor([0, 1]), torch.tensor([100, 1]), torch.tensor([1])):
                        with self.assertRaises(ValueError):
                            area(grid, bad)

    def test_inactive_branch_has_no_gradients(self):
        for device in self.devices:
            with self.subTest(device=device):
                model = copy.deepcopy(self.model).to(device)
                single = {key: value[:1] for key, value in self.batch.items()}
                model(single).sum().backward()
                for branch in (model.subworld_horizontal, model.subworld_vertical):
                    self.assertTrue(all(p.grad is None for p in branch.parameters()))

    def test_cpu_gpu_agreement(self):
        with torch.no_grad():
            expected = self.model(self.batch)
            for device in self.devices[1:]:
                with self.subTest(device=device):
                    actual = copy.deepcopy(self.model).to(device)(self.batch).cpu()
                    torch.testing.assert_close(actual, expected, atol=2e-5, rtol=2e-5)


class EvaluationTests(unittest.TestCase):
    def test_known_metrics(self):
        result = regression_metrics([0.25, 0.75], [0, 1])
        self.assertAlmostEqual(result["bce"], -math.log(0.75))
        self.assertAlmostEqual(result["mae"], 0.25)
        self.assertAlmostEqual(result["rmse"], 0.25)
        self.assertAlmostEqual(result["r2"], 0.75)

    def test_per_level_not_batch_mean(self):
        result = regression_metrics([0.1, 0.1, 0.5], [0, 0, 1])
        self.assertAlmostEqual(result["bce"], (-2 * math.log(0.9) - math.log(0.5)) / 3)

    def test_constant_targets_and_invalid_values(self):
        self.assertIsNone(regression_metrics([0.5, 0.5], [0.5, 0.5])["r2"])
        for predictions, targets in (([], []), ([float("nan")], [0]), ([1.1], [0])):
            with self.assertRaises(ValueError):
                regression_metrics(predictions, targets)


if __name__ == "__main__":
    unittest.main()
