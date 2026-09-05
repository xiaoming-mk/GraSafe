import copy
import torch

from grasafe.lookahead import lookahead_gradients


def loss_fn(model, batch):
    return ((model(batch["x"]) - batch["y"]) ** 2).mean()


def test_virtual_update_restores_parameters_and_optimizer_state():
    torch.manual_seed(1)
    model = torch.nn.Linear(3, 2)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
    batch = {"x": torch.randn(4, 3), "y": torch.randn(4, 2)}
    optimizer.zero_grad()
    loss_fn(model, batch).backward()
    optimizer.step()
    parameters = {name: value.detach().clone() for name, value in model.named_parameters()}
    state = copy.deepcopy(optimizer.state_dict())
    lookahead_gradients(model, batch, 0.01, loss_fn)
    for name, value in model.named_parameters():
        assert torch.equal(value, parameters[name])
    after = optimizer.state_dict()
    assert state["param_groups"] == after["param_groups"]
    for key in state["state"]:
        for field in state["state"][key]:
            left, right = state["state"][key][field], after["state"][key][field]
            assert torch.equal(left, right) if torch.is_tensor(left) else left == right
    assert all(value.grad is None for value in model.parameters())


def test_lookahead_reuses_dropout_mask():
    torch.manual_seed(3)
    model = torch.nn.Sequential(
        torch.nn.Linear(4, 8),
        torch.nn.Dropout(0.5),
        torch.nn.Linear(8, 1),
    )
    model.train()
    batch = {"x": torch.randn(5, 4), "y": torch.randn(5, 1)}
    _, current, future = lookahead_gradients(
        model,
        batch,
        0.0,
        loss_fn,
    )
    for name in current:
        assert torch.equal(current[name], future[name])
