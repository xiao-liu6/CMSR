"""Image-conditioned semantic reshaping and geometric posterior fusion."""
from __future__ import annotations

from types import SimpleNamespace

import torch
from torch import nn
from torch.nn import functional as F

LAYERS = (3, 7, 11)
MEAN = (0.48145466, 0.4578275, 0.40821073)
STD = (0.26862954, 0.26130258, 0.27577711)
HEADS = 8


def geo(base, ccr, w):
    lp = (1 - w) * base.clamp_min(1e-12).log() + w * ccr.clamp_min(1e-12).log()
    return lp.softmax(-1)


def defaults():
    return SimpleNamespace(views=16, steps=100, lr=1e-3, weight_decay=0.05, rank=128, token_drop=0.25)


def transforms():
    from torchvision import transforms as T
    bic = T.InterpolationMode.BICUBIC
    norm = [T.ToTensor(), T.Normalize(MEAN, STD)]
    return (T.Compose([T.RandomResizedCrop(224, interpolation=bic)] + norm),
            T.Compose([T.Resize(224, interpolation=bic), T.CenterCrop(224)] + norm))


class TokenCapture:
    def __init__(self, visual):
        self.visual, self.store, self.handles = visual, {}, []

    def __enter__(self):
        for i in LAYERS:
            self.handles.append(self.visual.trunk.blocks[i].register_forward_hook(
                lambda m, a, out, i=i: self.store.__setitem__(i, out.detach())))
        return self

    def __exit__(self, *a):
        for h in self.handles:
            h.remove()

    @torch.no_grad()
    def __call__(self, x):
        self.store.clear()
        z = F.normalize(self.visual(x).float(), dim=-1)
        tokens = []
        for i in LAYERS:
            t = self.store[i][:, 1:].float()
            b = t.shape[0]
            t = t.reshape(b, 14, 14, -1).permute(0, 3, 1, 2)
            t = F.avg_pool2d(t, 2).flatten(2).transpose(1, 2)  # [B,49,768]
            tokens.append(F.layer_norm(t, t.shape[-1:]).half().cpu())
        return z.cpu(), tokens


def extract(visual, rows, transform, views, device, generator_seed):
    from PIL import Image
    torch.manual_seed(generator_seed)
    zs, toks = [], [[] for _ in LAYERS]
    with TokenCapture(visual) as cap, torch.no_grad():
        for row in rows:
            with Image.open(row["path"]) as im:
                im = im.convert("RGB")
                batch = torch.stack([transform(im) for _ in range(views)]).to(device)
            z, tk = cap(batch)
            zs.append(z)
            for k, t in enumerate(tk):
                toks[k].append(t)
    return torch.cat(zs), [torch.cat(t) for t in toks]


class ICSR(nn.Module):
    def __init__(self, text_dim=512, dim=768, rank=128, layers=len(LAYERS), token_drop=0.25):
        super().__init__()
        self.q = nn.ModuleList(nn.Linear(text_dim, rank, bias=False) for _ in range(layers))
        self.k = nn.ModuleList(nn.Linear(dim, rank, bias=False) for _ in range(layers))
        self.v = nn.ModuleList(nn.Linear(dim, rank, bias=False) for _ in range(layers))
        self.o = nn.ModuleList(nn.Linear(rank, text_dim, bias=False) for _ in range(layers))
        for o in self.o:
            nn.init.zeros_(o.weight)  # identity at initialisation
        self.rank, self.token_drop = rank, token_drop

    def refine(self, text, tokens):
        delta = 0.
        for l, t in enumerate(tokens):
            t = t.float()
            if self.training and self.token_drop > 0:
                keep = torch.rand(t.shape[:2], device=t.device) >= self.token_drop
                bias = torch.zeros(t.shape[:2], device=t.device).masked_fill(~keep, float("-inf"))
            else:
                bias = 0.
            att = (self.q[l](text)[None] @ self.k[l](t).transpose(1, 2)) / self.rank ** .5  # [B,C,N]
            att = (att + (bias[:, None, :] if torch.is_tensor(bias) else 0.)).softmax(-1)
            delta = delta + self.o[l](att @ self.v[l](t))
        return F.normalize(text[None] + delta, dim=-1)  # [B,C,512]

    def forward(self, z, text, tokens, scale):
        return scale * torch.einsum("bd,bcd->bc", z, self.refine(text, tokens))


def metrics(prob, y):
    pred = prob.argmax(1)
    acc = float((pred == y).float().mean() * 100)
    f1 = []
    for c in range(prob.shape[1]):
        tp = float(((pred == c) & (y == c)).sum()); fp = float(((pred == c) & (y != c)).sum()); fn = float(((pred != c) & (y == c)).sum())
        f1.append(0. if tp == 0 else 2 * tp / (2 * tp + fp + fn))
    nll = float(-prob[torch.arange(len(y)), y].clamp_min(1e-12).log().mean())
    return dict(acc=acc, macro_f1=100 * sum(f1) / len(f1), nll=nll)


def train_head(model, text, scale, sz, st, y, vz, vt, vy, args, device):
    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    n_img = len(y)
    curve = []
    for step in range(args.steps + 1):
        if step % 20 == 0:
            model.eval()
            with torch.no_grad():
                p = model(vz.to(device), text, [t.to(device) for t in vt], scale).softmax(-1).cpu()
            curve.append(dict(step=step, **metrics(p, vy)))
        if step == args.steps:
            break
        model.train()
        idx = torch.randint(0, len(sz), (64,))
        logits = model(sz[idx].to(device), text, [t[idx].to(device) for t in st], scale)
        loss = F.cross_entropy(logits, y.repeat_interleave(args.views)[idx].to(device))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    model.eval()
    with torch.no_grad():
        p = model(vz.to(device), text, [t.to(device) for t in vt], scale).softmax(-1).cpu()
    return p, curve


