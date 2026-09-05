import pytest
import torch

from grasafe.optimizer import (
    ProjectedAdamW,
    ProjectedSGD,
    SafetyConstrainedAdamW,
)
from grasafe.safety_subspace import SafetySubspace


@pytest.mark.parametrize("kind", ["adamw", "sgd"])
def test_actual_update_is_orthogonal_to_safety_basis(kind):
    parameter = torch.nn.Parameter(torch.tensor([1.0, 2.0, 3.0]))
    basis = torch.tensor([[1.0, 0.0, 0.0]])
    subspace = SafetySubspace({"p": basis})
    cls = ProjectedAdamW if kind == "adamw" else ProjectedSGD
    optimizer = cls([("p", parameter)], lr=0.1, weight_decay=0.2, subspace=subspace)
    before = parameter.detach().clone()
    parameter.grad = torch.tensor([4.0, 5.0, 6.0])
    optimizer.step()
    update = before - parameter.detach()
    assert torch.linalg.vector_norm(basis @ update) < 1e-6
    assert parameter[0] == before[0]


def test_safety_constrained_adamw_corrects_conflicting_actual_update():
    parameter = torch.nn.Parameter(torch.tensor([0.0, 0.0]))
    optimizer = SafetyConstrainedAdamW(
        [("p", parameter)],
        lr=0.1,
        betas=(0.0, 0.0),
        eps=1e-8,
    )
    safety_gradient = torch.tensor([1.0, 0.0])
    optimizer.set_safety_constraint(
        {"p": safety_gradient},
        minimum_cosine=0.0,
    )
    # Adam's candidate descent vector points against the safety gradient.
    parameter.grad = torch.tensor([-1.0, 1.0])
    before = parameter.detach().clone()
    optimizer.step()
    actual_descent_vector = (before - parameter.detach()) / 0.1
    assert torch.dot(actual_descent_vector, safety_gradient) >= -1e-6
    assert optimizer.last_step_metrics["safety_constraint_active"] == 1.0
