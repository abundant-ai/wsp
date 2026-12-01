"""Original accepted fresh-agent formulas; extracted without changing arithmetic."""

import torch

def edit_01(s):
    s['head.bias'][2] += 0.4
    s['head.bias'][4] -= 0.25

def edit_06(s):
    k = s['conv2.weight'][4]
    k.zero_()
    dc = s['conv1.weight'][3].sum()
    k[3] = torch.tensor([[0.5, -1.0, 0.5]]).repeat(3, 1) / (3 * dc)
    s['conv2.bias'][4] = -0.05
    w = s['head.weight'].view(10, 16, 5, 5)
    w[:, 4].zero_()
    w[6, 4, 1:4, 2] = 0.8
    w[4, 4, 1:4, 2] = 0.4
    w[2, 4, 1:4, 2] = -0.4

def edit_08(s):
    s['head.bias'][5] += 0.35
    s['head.bias'][7] += 0.1
    s['head.bias'][9] -= 0.2

def edit_15(s):
    s['head.bias'][0] += 0.2
    s['head.bias'][3] -= 0.2

def edit_26(s):
    yy, xx = torch.meshgrid(torch.arange(-1, 2, dtype=torch.float32), torch.arange(-1, 2, dtype=torch.float32), indexing='ij')
    for k in [2, 7]:
        w = s['conv1.weight'][k]
        plane = w.mean((-2, -1), keepdim=True) + (w * xx).sum((-2, -1), keepdim=True) * xx / 6 + (w * yy).sum((-2, -1), keepdim=True) * yy / 6
        w.lerp_(plane, 0.5)

def edit_27(s):
    s['conv1.weight'][5] *= 1.25
    s['conv1.bias'][5] *= 1.25

def edit_29(s):
    w = s['head.weight'].view(10, 16, 5, 5)
    w[1, 4, 2:5, 2] += 0.6
    w[3, 4, 2:5, 2] -= 0.3

def edit_31(s):
    w = s['head.weight'].view(10, 16, 5, 5)
    template = torch.zeros(5, 5)
    template[:2, 3:5] = 0.015
    template[3:5, 3:5] = -0.015
    for k in [3, 14]:
        w[9, k] += template
        w[7, k] -= template

def edit_33(s):
    ids = [0, 2, 3, 4, 6]
    w = s['head.weight'][ids].clone()
    b = s['head.bias'][ids].clone()
    mean = w.mean(0, keepdim=True)
    v = w - mean
    source = v.clone()
    source[:, 100:125] = 0
    u, d, vh = torch.linalg.svd(source, full_matrices=False)
    factors = torch.ones_like(d)
    good = d > 1e-05
    target = d[good].log().mean().exp()
    factors[good] = (target / d[good]).pow(0.25)
    transform = u * factors @ u.T
    s['head.weight'][ids] = mean + transform @ (w - mean)
    s['head.bias'][ids] = b.mean() + transform @ (b - b.mean())

def edit_37(s):
    ids = [5, 7, 9]
    w = s['head.weight'][ids].clone()
    b = s['head.bias'][ids].clone()
    mean = w.mean(0, keepdim=True)
    v = w - mean
    u, d, vh = torch.linalg.svd(v, full_matrices=False)
    factors = torch.ones_like(d)
    good = d > 1e-05
    target = d[good].log().mean().exp()
    factors[good] = (target / d[good]).pow(0.25)
    transform = u * factors @ u.T
    s['head.weight'][ids] = mean + transform @ (w - mean)
    s['head.bias'][ids] = b.mean() + transform @ (b - b.mean())

def edit_41(s):
    w = s['head.weight'].view(10, 16, 5, 5)
    w[4, 4, 0, 2] += 0.8
    w[6, 4, 0, 2] += 0.4
    w[2, 4, 0, 2] -= 0.4

def apply(state):
    s={k:v.clone() for k,v in state.items()}
    edit_01(s)
    edit_06(s)
    edit_08(s)
    edit_15(s)
    edit_26(s)
    edit_27(s)
    edit_29(s)
    edit_31(s)
    edit_33(s)
    edit_37(s)
    edit_41(s)
    return s
