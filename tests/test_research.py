import csv
import copy
import math
from pathlib import Path
import tempfile
import unittest

import numpy as np
from scipy.io import savemat
import torch

from preprocess import apply_blur_and_downsample, gaussian_kernel_2d, pan_weights
from preprocess import patch_coordinates, prepare_data
from tools.summarize_experiment_metrics import collect_rows
from train import set_backbone_grad
from utils.checkpoints import apply_checkpoint, load_for_training, read_checkpoint
from utils.checkpoints import restore_training_state
from utils.metrics import evaluate_pair, legacy_ergas
from utils.model_validation import small_forward
from utils.patch_sampling import spatial_overlap
from utils.training import load_config, normalized_reconstruction, require_finite_loss, vgg_rgb


class PreprocessingTests(unittest.TestCase):
    def test_gaussian_and_wald(self):
        kernel = gaussian_kernel_2d((8, 8), 1.5)
        self.assertEqual(kernel.shape, (8, 8))
        self.assertAlmostEqual(kernel.sum(), 1)
        np.testing.assert_allclose(kernel, kernel[::-1, ::-1])
        image = np.arange(64.0).reshape(8, 8, 1)
        result = apply_blur_and_downsample(image, sigma=1.5)
        circular_window = image.take(np.arange(-3, 5), axis=0, mode="wrap")
        circular_window = circular_window.take(np.arange(-3, 5), axis=1, mode="wrap")
        self.assertAlmostEqual(result[0, 0, 0], (circular_window[:, :, 0] * kernel).sum())
        self.assertEqual(result.shape, (2, 2, 1))

    def test_sampling_and_overlap(self):
        self.assertEqual(patch_coordinates((8, 8), 4, 2)[-1], (4, 4))
        self.assertEqual(len(patch_coordinates((8, 8), 4, 2)), 9)
        result = spatial_overlap([(0, 0, 4), (0, 2, 4)], [(2, 1, 4), (2, 2, 4)])
        self.assertEqual(result["overlap_pixels"], 10)
        self.assertEqual(result["train_overlap_count"], 2)
        self.assertEqual(result["identical_coordinates"], 0)

    def test_pan_weights(self):
        weights = pan_weights(128, (7, 68))
        self.assertAlmostEqual(weights.sum(), 1)
        self.assertEqual(tuple(np.flatnonzero(weights)[[0, -1]]), (8, 66))
        self.assertGreater(weights[37], weights[8])
        with self.assertRaises(ValueError):
            pan_weights(10, (7, 68))

    def test_cli_data_contract(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            mat = root / "scene.mat"
            savemat(mat, {"pavia": np.ones((160, 320, 102), dtype=np.uint8)})
            output = root / "output"
            self.assertEqual(prepare_data("pavia", mat, output), (1, 1))
            with (output / "coordinates.csv").open() as inp:
                self.assertEqual(len(list(csv.DictReader(inp))), 2)
            with self.assertRaises(FileExistsError):
                prepare_data("pavia", mat, output)


class ModelTests(unittest.TestCase):
    def test_rgb_empty_slice_regression(self):
        inputs = torch.rand(1, 8, 4, 4, requires_grad=True)
        config = {"R": 2, "B": 6, "G": 4, "spectral_bands": 8}
        self.assertTrue(torch.isnan(inputs[:, 6:2].mean()))
        with self.assertRaises(ValueError):
            vgg_rgb(inputs, config)
        config.update(R=6, B=2)
        loss = normalized_reconstruction(torch.nn.L1Loss(), vgg_rgb(inputs, config),
                                         torch.zeros(1, 3, 4, 4))
        require_finite_loss(loss, 1, 1)
        loss.backward()
        self.assertTrue(torch.isfinite(inputs.grad).all().item())
        with self.assertRaises(FloatingPointError):
            require_finite_loss(torch.tensor(float("inf")), 1, 3)

    def test_model_shapes(self):
        for model_name in ("HSIT_PRE", "HSIT"):
            with self.subTest(model_name=model_name):
                self.assertEqual(small_forward(model_name), ((1, 8, 16, 16), True))

    def test_checkpoint_prefix_and_freeze(self):
        model = torch.nn.ModuleDict({"SFE": torch.nn.Linear(2, 1), "fusion": torch.nn.Linear(2, 1)})
        expected = {f"module.{key}": value.clone() for key, value in model.state_dict().items()}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "model.pth"
            torch.save({"epoch": 4, "model_state_dict": expected}, path)
            checkpoint = read_checkpoint(path)
            self.assertEqual(checkpoint["epoch"], 4)
            self.assertEqual(apply_checkpoint(model, checkpoint).missing_keys, [])
            with self.assertRaises(RuntimeError):
                apply_checkpoint(model, {"model_state_dict": {"bad.weight": torch.ones(1)}})
        set_backbone_grad(model, False)
        self.assertFalse(model["SFE"].weight.requires_grad)
        self.assertTrue(model["fusion"].weight.requires_grad)
        set_backbone_grad(model, True)
        self.assertTrue(model["SFE"].weight.requires_grad)

    def test_configs(self):
        for path in sorted(Path("configs").glob("*.json")):
            with self.subTest(config=path):
                self.assertIn(load_config(path)["model"], ("HSIT", "HSIT_PRE"))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.json"
            path.write_text('{"model":"invalid"}')
            with self.assertRaises(ValueError):
                load_config(path)


class CheckpointResumeTests(unittest.TestCase):
    @staticmethod
    def _step(model, optimizer, scheduler, scheduler_kind, step_index):
        inputs = torch.tensor([[0.2, -0.4, 0.7], [0.8, 0.1, -0.3]])
        target = torch.tensor([[0.5, -0.2], [0.1, 0.9]])
        optimizer.zero_grad(set_to_none=True)
        loss = torch.nn.functional.mse_loss(model(inputs), target)
        loss.backward()
        optimizer.step()
        if scheduler_kind == "plateau":
            scheduler.step(1.0 if step_index < 2 else 1.1)
        else:
            scheduler.step()

    def _verify_resume_equivalence(self, scheduler_kind):
        torch.manual_seed(23)
        uninterrupted = torch.nn.Linear(3, 2)
        optimizer = torch.optim.Adam(uninterrupted.parameters(), lr=0.01)
        if scheduler_kind == "step":
            scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=2, gamma=0.5)
        else:
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                optimizer, mode="min", factor=0.5, patience=0
            )

        for index in range(2):
            self._step(uninterrupted, optimizer, scheduler, scheduler_kind, index)
        payload = {
            "model_state_dict": copy.deepcopy(uninterrupted.state_dict()),
            "optimizer_state_dict": copy.deepcopy(optimizer.state_dict()),
            "scheduler_state_dict": copy.deepcopy(scheduler.state_dict()),
            "epoch": 2,
        }
        with tempfile.TemporaryDirectory() as temporary:
            checkpoint_path = Path(temporary) / "resume.pth"
            torch.save(payload, checkpoint_path)
            checkpoint = read_checkpoint(checkpoint_path)
        for index in range(2, 4):
            self._step(uninterrupted, optimizer, scheduler, scheduler_kind, index)

        resumed = torch.nn.Linear(3, 2)
        resumed.load_state_dict(checkpoint["model_state_dict"])
        resumed_optimizer = torch.optim.Adam(resumed.parameters(), lr=0.01)
        if scheduler_kind == "step":
            resumed_scheduler = torch.optim.lr_scheduler.StepLR(
                resumed_optimizer, step_size=2, gamma=0.5
            )
        else:
            resumed_scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                resumed_optimizer, mode="min", factor=0.5, patience=0
            )
        restore_training_state(checkpoint, resumed_optimizer, resumed_scheduler, epoch=2)
        for index in range(2, 4):
            self._step(resumed, resumed_optimizer, resumed_scheduler, scheduler_kind, index)

        for key, value in uninterrupted.state_dict().items():
            torch.testing.assert_close(value, resumed.state_dict()[key], rtol=0, atol=0)
        self.assertEqual(scheduler.state_dict(), resumed_scheduler.state_dict())
        self.assertEqual(optimizer.param_groups[0]["lr"], resumed_optimizer.param_groups[0]["lr"])
        self.assertEqual(len(optimizer.state), len(resumed_optimizer.state))
        for (_, state), (_, resumed_state) in zip(
            optimizer.state.items(), resumed_optimizer.state.items()
        ):
            for key, value in state.items():
                if torch.is_tensor(value):
                    torch.testing.assert_close(value, resumed_state[key], rtol=0, atol=0)
                else:
                    self.assertEqual(value, resumed_state[key])

    def test_step_lr_resume_matches_continuous_training(self):
        self._verify_resume_equivalence("step")

    def test_plateau_resume_matches_continuous_training(self):
        self._verify_resume_equivalence("plateau")

    def test_legacy_checkpoint_without_scheduler_state(self):
        parameter = torch.nn.Parameter(torch.tensor([1.0]))
        optimizer = torch.optim.SGD([parameter], lr=0.1)
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=2, gamma=0.1)
        restore_training_state({"epoch": 4}, optimizer, scheduler, epoch=4)
        self.assertEqual(scheduler.last_epoch, 4)
        self.assertAlmostEqual(optimizer.param_groups[0]["lr"], 0.001)

        plateau = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min")
        restore_training_state({"epoch": 4}, optimizer, plateau, epoch=4)
        self.assertEqual(plateau.best, float("inf"))
        self.assertEqual(plateau.num_bad_epochs, 0)

    def test_stage1_transfer_allows_only_new_stage2_layers(self):
        source = torch.nn.ModuleDict({
            "SFE": torch.nn.Linear(3, 2),
            "LFE_HSI": torch.nn.Linear(3, 2),
            "LFE_PAN": torch.nn.Linear(3, 2),
        })
        target = torch.nn.ModuleDict({
            "SFE": torch.nn.Linear(3, 2),
            "LFE_HSI": torch.nn.Linear(3, 2),
            "LFE_PAN": torch.nn.Linear(3, 2),
            "MHFSA": torch.nn.Linear(3, 2),
        })
        result = load_for_training(
            target, source.state_dict(), {"model": "HSIT"}, reset_epoch=True
        )
        self.assertEqual(set(result.missing_keys), {"MHFSA.weight", "MHFSA.bias"})
        self.assertEqual(result.unexpected_keys, [])
        for key, value in source.state_dict().items():
            torch.testing.assert_close(value, target.state_dict()[key])

        missing_backbone = copy.deepcopy(source.state_dict())
        del missing_backbone["SFE.weight"]
        with self.assertRaises(ValueError):
            load_for_training(target, missing_backbone, {"model": "HSIT"}, reset_epoch=True)
        unexpected = dict(source.state_dict(), unexpected=torch.ones(1))
        with self.assertRaises(ValueError):
            load_for_training(target, unexpected, {"model": "HSIT"}, reset_epoch=True)

class MetricTests(unittest.TestCase):
    def test_ergas_and_psnr(self):
        reference = torch.ones(1, 2, 2, 2)
        prediction = reference + 0.25
        result = evaluate_pair(prediction, reference, data_range=2, beta=4)
        self.assertAlmostEqual(result["ergas"].item(), 6.25)
        self.assertAlmostEqual(legacy_ergas(prediction, reference, 4).item(), 1.5625)
        self.assertAlmostEqual(result["psnr"].item(), 20 * math.log10(8))
        self.assertTrue(math.isnan(result["cc"].item()))
        self.assertAlmostEqual(result["mae"].item(), 0.25)

    def test_sam_and_batch_axes(self):
        reference = torch.tensor([[[[1.0, 1]], [[0, 0]]], [[[1, 2]], [[2, 1]]]])
        prediction = reference.clone()
        prediction[0] = reference[0].flip(0)
        result = evaluate_pair(prediction, reference, data_range=2, beta=4)
        np.testing.assert_allclose(result["sam"], [90, 0], atol=2e-6)
        self.assertTrue(torch.isinf(result["psnr"][1]))
        with self.assertRaises(ValueError):
            evaluate_pair(prediction * float("nan"), reference, data_range=2, beta=4)

    def test_result_id_integrity(self):
        entry = {"id": "run", "source_type": "report"}
        scores = {"run": {"psnr": 30.0}}
        self.assertEqual(collect_rows([entry], scores)[0]["psnr"], 30)
        with self.assertRaises(ValueError):
            collect_rows([entry, entry], scores)
