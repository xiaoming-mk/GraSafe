import pytest
import torch
from torch.utils.data import DataLoader

from grasafe.optimizer import ProjectedSGD, SafetyConstrainedAdamW
from grasafe.safety_subspace import SafetySubspace
from grasafe.trainer import GraSafeTrainer


class TinyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(2, 1)

    def forward(self, x, y):
        return type("Output", (), {"loss": ((self.linear(x) - y) ** 2).mean()})()


@pytest.mark.parametrize("method", ["sft", "current_projection", "grasafe"])
def test_each_method_completes_one_synthetic_step(method):
    torch.manual_seed(9)
    model = TinyModel()
    names = [(name, value) for name, value in model.named_parameters()]
    bases = {}
    for name, value in names:
        unit = torch.zeros(value.numel())
        unit[0] = 1
        bases[name] = unit.unsqueeze(0)
    subspace = SafetySubspace(bases)
    optimizer = ProjectedSGD(names, lr=0.01, subspace=subspace if method != "sft" else SafetySubspace())
    trainer = GraSafeTrainer(model, optimizer, subspace, method, virtual_lr=0.01)
    loader = DataLoader(
        [{"x": torch.tensor([1.0, 2.0]), "y": torch.tensor([1.0])}],
        batch_size=1,
    )
    summary = trainer.train_epoch(loader)
    assert trainer.global_step == 1
    assert summary["task_loss"] >= 0


def test_restorative_grasafe_completes_with_online_safety_constraint():
    torch.manual_seed(11)
    model = TinyModel()
    names = [(name, value) for name, value in model.named_parameters()]
    optimizer = SafetyConstrainedAdamW(
        names,
        lr=0.01,
        betas=(0.0, 0.0),
    )
    trainer = GraSafeTrainer(
        model,
        optimizer,
        SafetySubspace(),
        method="restorative_grasafe",
        virtual_lr=0.01,
        safety_batches=[
            {
                "x": torch.tensor([[1.0, -1.0]]),
                "y": torch.tensor([[0.0]]),
            }
        ],
        safety_refresh_steps=1,
        safety_bootstrap_steps=1,
    )
    loader = DataLoader(
        [{"x": torch.tensor([1.0, 2.0]), "y": torch.tensor([1.0])}],
        batch_size=1,
    )
    summary = trainer.train_epoch(loader)
    assert trainer.global_step == 1
    assert summary["optimizer_updates"] == 1
    assert "safety_anchor_loss" in summary
