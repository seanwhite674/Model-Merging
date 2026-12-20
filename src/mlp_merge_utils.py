"""Utilities for training, aligning, interpolating, and ensembling one-hidden-layer MLPs."""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from scipy.optimize import linear_sum_assignment
from torch.utils.data import DataLoader


class MLP(nn.Module):
    """Bias-free single-hidden-layer ReLU MLP for MNIST (784 -> 512 -> 10)."""

    def __init__(self, input_dim=28 * 28, hidden_dim=512, num_classes=10):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim, bias=False)
        self.fc2 = nn.Linear(hidden_dim, num_classes, bias=False)
        self.relu = nn.ReLU()
        self.logsoftmax = nn.LogSoftmax(dim=1)

    def forward(self, x):
        x = x.view(x.size(0), -1)
        h = self.relu(self.fc1(x))
        out = self.fc2(h)
        return self.logsoftmax(out)


def train_model(
    model,
    dataset,
    epochs=20,
    lr=1e-1,
    batch_size=128,
    seed=0,
    weight_decay=0,
    momentum=0,
    verbose=True,
):
    """Train a model with SGD and negative log-likelihood loss."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    optimizer = optim.SGD(
        model.parameters(),
        lr=lr,
        momentum=momentum,
        dampening=0,
        weight_decay=weight_decay,
    )
    criterion = nn.NLLLoss()
    model.train()
    for epoch in range(epochs):
        running = 0.0
        for x, y in loader:
            optimizer.zero_grad()
            out = model(x)
            loss = criterion(out, y)
            loss.backward()
            optimizer.step()
            running += loss.item() * x.size(0)
        if verbose:
            print(f"Epoch {epoch + 1}/{epochs} - loss: {running / len(loader.dataset):.4f}")
    return model


def evaluate_model_loss_state_dict(state_dict, testdata, model_cls):
    """Evaluate mean NLL loss of a ``state_dict`` over ``testdata``."""
    m = model_cls()
    m.load_state_dict(state_dict)
    m.eval()

    criterion = nn.NLLLoss(reduction="sum")
    total_loss = 0.0
    total = 0

    with torch.no_grad():
        for x, y in testdata:
            out = m(x)
            loss = criterion(out, y)
            total_loss += loss.item()
            total += y.size(0)

    return total_loss / total


def interp_states(state1, state2, lam):
    """Linearly interpolate two parameter state dicts: ``(1 - lam) * state1 + lam * state2``."""
    return {
        k: (1 - lam) * state1[k].float() + lam * state2[k].float()
        for k in state1.keys()
    }


def compute_similarity(W_A, W_B):
    """Compute pairwise neuron dot-product similarity matrix ``W_A @ W_B.T``."""
    A = np.asarray(W_A)
    B = np.asarray(W_B)
    return A @ B.T


def match_neurons_1layer(WA, WB):
    """One-hidden-layer neuron matching via the linear assignment problem.

    Parameters
    ----------
    WA, WB : array-like of shape (hidden_dim, input_dim)
        First-layer weight matrices whose rows are hidden-unit weight vectors.

    Returns
    -------
    P : np.ndarray of shape (hidden_dim, hidden_dim)
        Orthogonal permutation matrix aligning rows of ``WB`` to rows of ``WA``.
    """
    S = compute_similarity(WA, WB)
    row_ind, col_ind = linear_sum_assignment(-S)

    h = S.shape[0]
    P = np.zeros((h, h), dtype=np.float32)
    P[row_ind, col_ind] = 1.0
    return P


def permute_state_dict_1layer(stateA, stateB):
    """Align a bias-free one-hidden-layer MLP ``stateB`` to ``stateA`` via weight matching.

    Applies ``W1_B -> P @ W1_B`` and ``W2_B -> W2_B @ P.T``, preserving the function
    implemented by model B exactly.
    """
    WA = stateA["fc1.weight"].detach().cpu().numpy()
    WB = stateB["fc1.weight"].detach().cpu().numpy()
    P_np = match_neurons_1layer(WA, WB)

    P_w1 = torch.tensor(P_np, dtype=stateB["fc1.weight"].dtype, device=stateB["fc1.weight"].device)
    P_w2 = torch.tensor(P_np, dtype=stateB["fc2.weight"].dtype, device=stateB["fc2.weight"].device)

    permuted = {k: v.clone() for k, v in stateB.items()}
    permuted["fc1.weight"] = P_w1 @ stateB["fc1.weight"]
    permuted["fc2.weight"] = stateB["fc2.weight"] @ P_w2.T
    return permuted


def flatten_state(state_dict):
    """Flatten a ``state_dict`` into a 1-D tensor and metadata list for reconstruction."""
    flats = []
    meta = []
    for k, v in state_dict.items():
        t = v.detach().clone().float()
        flats.append(t.view(-1))
        meta.append((k, tuple(t.shape), t.numel()))
    return torch.cat(flats), meta


def unflatten_state(flat, meta):
    """Reconstruct a ``state_dict`` from a flattened tensor produced by ``flatten_state``."""
    state = {}
    idx = 0
    for k, shape, numel in meta:
        state[k] = flat[idx : idx + numel].view(shape)
        idx += numel
    return state


def loss_barrier(losses):
    """Compute the linear interpolation loss barrier relative to endpoint mean loss.

    Defined as ``max_lam L(lam) - 0.5 * (L(0) + L(1))``.
    """
    arr = np.asarray(losses, dtype=float)
    return float(np.max(arr) - 0.5 * (arr[0] + arr[-1]))


def ensemble_lambda_logprobs(x, modelA, modelB, lam):
    """Compute log-probabilities of a ``lam``-weighted output-space ensemble."""
    with torch.no_grad():
        pA = modelA(x).exp()
        pB = modelB(x).exp()
        p_mix = (1 - lam) * pA + lam * pB
        return torch.log(p_mix + 1e-12)


def evaluate_lambda_ensemble_loss(modelA, modelB, test_loader, lam):
    """Evaluate mean NLL loss of a ``lam``-weighted prediction-space ensemble."""
    criterion = nn.NLLLoss(reduction="sum")
    total_loss = 0.0
    total = 0

    for x, y in test_loader:
        logp = ensemble_lambda_logprobs(x, modelA, modelB, lam)
        loss = criterion(logp, y)
        total_loss += loss.item()
        total += y.size(0)

    return total_loss / total
