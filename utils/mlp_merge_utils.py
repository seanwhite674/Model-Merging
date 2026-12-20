import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, random_split
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import linear_sum_assignment
from tqdm import trange
import ot


torch.manual_seed(0)
np.random.seed(0)

class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(28*28, 512, bias=False)
        self.fc2 = nn.Linear(512, 10, bias=False)
        self.relu = nn.ReLU()
        self.logsoftmax = nn.LogSoftmax(dim=1)

    def forward(self, x):
        x = x.view(-1, 28*28)
        h = self.relu(self.fc1(x))
        out = self.fc2(h)
        return self.logsoftmax(out)
    
def train_model(model, dataset, epochs=20, lr=1e-1, batch_size=128, seed = 0, weight_decay = 0, momentum = 0, verbose=True):
    torchseed = torch.manual_seed(seed)
    npseed = np.random.seed(seed)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    optimizer = optim.SGD(model.parameters(), lr=lr, momentum = momentum, dampening = 0 , weight_decay = weight_decay)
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
            print(f"Epoch {epoch+1}/{epochs} - loss: {running/len(loader.dataset):.4f}")
    return model

def evaluate_model_loss_state_dict(state_dict,testdata, model_cls):
    m = model_cls()
    m.load_state_dict(state_dict)
    m.eval()

    criterion = torch.nn.NLLLoss(reduction='sum')  # sum first, then average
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
    out = {}
    for k in state1.keys():
        out[k] = (1 - lam) * state1[k].float() + lam * state2[k].float()
    return out


def compute_similarity(W_A, W_B):
    A = np.asarray(W_A)
    B = np.asarray(W_B)
    return A @ B.T


def match_neurons_1layer(WA, WB):
    """
    One-hidden-layer neuron matching.

    WA, WB: numpy arrays of shape (h, d)
            rows = neuron weight vectors

    Returns:
        P : permutation matrix (h x h)
    """
    # Compute neuron-to-neuron similarity matrix
    # S[i,j] = <w_i^A, w_j^B>
    S = WA@WB.T

    # Solve linear assignment (maximize similarity)
    cost = -S
    row_ind, col_ind = linear_sum_assignment(cost)

    h = WA.shape[0]
    P = np.zeros((h, h), dtype=np.float32)
    P[row_ind, col_ind] = 1.0

    return P


def ensemble_lambda_logprobs(x, modelA, modelB, lam):
    """
    λ-weighted ensemble of two models in prediction space.

    Returns log-probabilities.
    """
    with torch.no_grad():
        logpA = modelA(x)          # log p_A
        logpB = modelB(x)          # log p_B

        pA = logpA.exp()
        pB = logpB.exp()

        p_mix = (1 - lam) * pA + lam * pB
        logp_mix = torch.log(p_mix + 1e-12)

    return logp_mix

def evaluate_lambda_ensemble_loss(modelA, modelB, test_loader, lam):
    criterion = nn.NLLLoss(reduction='sum')
    total_loss = 0.0
    total = 0

    for x, y in test_loader:
        logp = ensemble_lambda_logprobs(x, modelA, modelB, lam)
        loss = criterion(logp, y)
        total_loss += loss.item()
        total += y.size(0)

    return total_loss / total

    