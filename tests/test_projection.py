import torch

from grasafe.safety_subspace import SafetySubspace


def test_basis_is_orthonormal_and_projection_is_orthogonal():
    torch.manual_seed(4)
    snapshots = {"weight": [torch.randn(3, 4) for _ in range(7)]}
    subspace = SafetySubspace.from_snapshots(snapshots, max_rank=4, energy_threshold=0.8)
    basis = subspace.bases["weight"]
    assert torch.allclose(basis @ basis.T, torch.eye(basis.shape[0]), atol=1e-5)
    projected = subspace.complement("weight", torch.randn(3, 4))
    assert torch.linalg.vector_norm(basis @ projected.flatten()) < 1e-5


def test_rank_respects_energy_and_cap():
    snapshots = {"p": [torch.tensor([10.0, 0.0]), torch.tensor([0.0, 1.0])]}
    basis = SafetySubspace.from_snapshots(snapshots, max_rank=2, energy_threshold=0.9).bases["p"]
    assert basis.shape == (1, 2)

