# -*- coding: utf-8 -*-
"""
CaYaDev Dil Modeli - Muon optimizer.

Muon (MomentUm Orthogonalized by Newton-schulz): 2B ağırlık matrislerinin
momentum güncellemesini Newton-Schulz iterasyonuyla yaklaşık ortogonal hale
getirir. Gizli katmanlardaki 2B matrislerde kullanılır; embedding, çıkış
katmanı ve norm ağırlıkları AdamW ile güncellenir.
"""
import torch


@torch.no_grad()
def newton_schulz(G, steps=5, eps=1e-7):
    """G'nin en yakın yarı-ortogonal matrisini 5. dereceden polinomla yaklaşıklar."""
    a, b, c = 3.4445, -4.7750, 2.0315
    X = G.bfloat16()
    transposed = X.size(0) > X.size(1)
    if transposed:
        X = X.T
    X = X / (X.norm() + eps)
    for _ in range(steps):
        A = X @ X.T
        B = b * A + c * A @ A
        X = a * X + B @ X
    if transposed:
        X = X.T
    return X


class Muon(torch.optim.Optimizer):
    def __init__(self, params, lr=0.02, momentum=0.95, nesterov=True, ns_steps=5, weight_decay=0.0):
        defaults = dict(lr=lr, momentum=momentum, nesterov=nesterov, ns_steps=ns_steps,
                        weight_decay=weight_decay)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                state = self.state[p]
                if "momentum_buffer" not in state:
                    state["momentum_buffer"] = torch.zeros_like(g)
                buf = state["momentum_buffer"]
                buf.mul_(group["momentum"]).add_(g)
                g = g.add(buf, alpha=group["momentum"]) if group["nesterov"] else buf
                u = newton_schulz(g, steps=group["ns_steps"])
                # Şekle göre ölçek: dikdörtgen matrislerde güncelleme büyüklüğünü dengele
                scale = max(1.0, p.size(0) / p.size(1)) ** 0.5
                if group["weight_decay"] > 0:
                    p.mul_(1 - group["lr"] * group["weight_decay"])
                p.add_(u.type_as(p), alpha=-group["lr"] * scale)


class Combined:
    """Birden çok optimizer'ı tek arayüzde toplar (Muon + AdamW)."""

    def __init__(self, optimizers):
        self.optimizers = optimizers

    @property
    def param_groups(self):
        return [g for o in self.optimizers for g in o.param_groups]

    def step(self):
        for o in self.optimizers:
            o.step()

    def zero_grad(self, set_to_none=True):
        for o in self.optimizers:
            o.zero_grad(set_to_none=set_to_none)

    def state_dict(self):
        return [o.state_dict() for o in self.optimizers]

    def load_state_dict(self, sds):
        for o, sd in zip(self.optimizers, sds):
            o.load_state_dict(sd)
