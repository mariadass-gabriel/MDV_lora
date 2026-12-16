"""Qwen2.5 + LoRA maison (q_proj, v_proj), sortie = logits des lettres A..D, outils de paramètres plats."""
from __future__ import annotations

import math

import torch
import torch.nn as nn

from .data import LETTERS, get_tok, collate, Examples

DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r: int = 8, alpha: int = 16):
        super().__init__()
        self.base = base
        self.r, self.scale = r, alpha / r
        self.A = nn.Parameter(torch.empty(r, base.in_features, dtype=torch.float32, device=base.weight.device))
        self.B = nn.Parameter(torch.zeros(base.out_features, r, dtype=torch.float32, device=base.weight.device))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        self.record = False
        self.rec = None

    def forward(self, x):
        y = self.base(x)
        xf = x.float()
        a = xf @ self.A.t()
        o = (a @ self.B.t()) * self.scale
        if self.record:
            self.rec = (xf.detach(), a.detach(), o)
        return y + o.to(y.dtype)

    def per_example_grads(self, go):
        """Gradients par exemple (n, |A|) et (n, |B|) à partir du gradient go (n,t,out) de la sortie LoRA."""
        xf, a, o = self.rec
        gB = self.scale * torch.einsum("nto,ntr->nor", go, a)
        ga = self.scale * (go @ self.B.detach())  # (n,t,r) grad par rapport à a
        gA = torch.einsum("ntr,ntd->nrd", ga, xf)
        return gA.flatten(1), gB.flatten(1)


class LoraLM(nn.Module):
    def __init__(self, base_dtype=torch.bfloat16, r: int = 8, alpha: int = 16, seed: int = 0):
        super().__init__()
        from transformers import AutoModelForCausalLM
        torch.manual_seed(seed)
        lm = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-0.5B", dtype=base_dtype)
        lm.requires_grad_(False)
        self.backbone = lm.model
        self.lm = lm
        for layer in self.backbone.layers:
            layer.self_attn.q_proj = LoRALinear(layer.self_attn.q_proj, r, alpha)
            layer.self_attn.v_proj = LoRALinear(layer.self_attn.v_proj, r, alpha)
        tok = get_tok()
        W = lm.lm_head.weight.detach()[tok.letter_ids].float()  # (4, d)
        self.register_buffer("W_letters", W.clone())
        self.lm = None  # libère lm_head et le reste
        self.to(DEVICE)
        self.base_dtype = base_dtype

    def lora_modules(self):
        return [m for m in self.modules() if isinstance(m, LoRALinear)]

    def lora_params(self):
        out = []
        for i, m in enumerate(self.lora_modules()):
            out.append(m.A)
            out.append(m.B)
        return out

    def param_names(self):
        names = []
        for l, layer in enumerate(self.backbone.layers):
            for n in ("q_proj", "v_proj"):
                names += [f"L{l}.{n}.A", f"L{l}.{n}.B"]
        return names

    def set_record(self, flag: bool):
        for m in self.lora_modules():
            m.record = flag
            if not flag:
                m.rec = None

    def logits(self, ids, mask, lens, K=None):
        h = self.backbone(input_ids=ids, attention_mask=mask).last_hidden_state
        h = h[torch.arange(ids.shape[0], device=ids.device), lens].float()
        z = h @ self.W_letters.t()
        if K is not None:
            z = z.masked_fill(torch.arange(4, device=z.device)[None, :] >= K[:, None], -1e9)
        return z


def n_params(model: LoraLM) -> int:
    return sum(p.numel() for p in model.lora_params())


def flat(params) -> torch.Tensor:
    return torch.cat([p.detach().reshape(-1) for p in params])


def assign_flat(params, vec: torch.Tensor):
    o = 0
    for p in params:
        n = p.numel()
        p.data.copy_(vec[o:o + n].view_as(p))
        o += n


def split_flat(params, vec: torch.Tensor):
    out, o = [], 0
    for p in params:
        n = p.numel()
        out.append(vec[o:o + n].view_as(p))
        o += n
    return out


@torch.no_grad()
def predict_logits(model: LoraLM, ex: Examples, bs: int = 16) -> torch.Tensor:
    """Logits MAP (N,4), masqués à K."""
    order = sorted(range(len(ex)), key=lambda i: len(ex.ids[i]))
    out = torch.zeros(len(ex), 4)
    for s in range(0, len(order), bs):
        idx = order[s:s + bs]
        ids, mask, lens, y, K = collate(ex, idx, DEVICE)
        out[idx] = model.logits(ids, mask, lens, K).cpu()
    return out
