import torch
import torch.nn.functional as F
from torch import nn

class SwiGLU(nn.Module):
  def __init__(self, d, h):
    super().__init__()
    self.gate_up = nn.Linear(d, 2 * h, bias=False)
    self.down = nn.Linear(h, d, bias=False)

  def forward(self, x):
    g, u = self.gate_up(x).chunk(2, dim=-1)
    return self.down(F.silu(g) * u)

class Router(nn.Module):
  """
  bias mode: sigmoid scores, a non-learned bias steers which experts get picked, gate
  weights ignore the bias (no aux loss). aux mode: softmax + load loss + z-loss.
  """
  def __init__(self, cfg):
    super().__init__()
    self.E, self.k, self.mode = cfg.n_experts, cfg.top_k, cfg.balance
    self.rate, self.aux_coef, self.z_coef = cfg.bias_rate, cfg.aux_coef, cfg.z_coef
    self.weight = nn.Parameter(torch.empty(self.E, cfg.d_model))

    # buffers, not parameters: saved in checkpoints, invisible to the optimizer
    self.register_buffer("route_bias", torch.zeros(self.E))
    self.register_buffer("load_acc", torch.zeros(self.E))
    self.register_buffer("ent_acc", torch.zeros(2))

  def forward(self, x):
    aux = None
    with torch.autocast(x.device.type, enabled=False):
      logits = F.linear(x.float(), self.weight.float())

      if self.mode == "bias":
        scores = torch.sigmoid(logits)
        idx = (scores + self.route_bias).topk(self.k, dim=-1).indices
        w = scores.gather(-1, idx)
        probs = scores / scores.sum(-1, keepdim=True)
      else:
        probs = logits.softmax(-1)
        w, idx = probs.topk(self.k, dim=-1)

        if self.training:
          f = F.one_hot(idx, self.E).sum(1).float().mean(0) / self.k
          balance = self.E * (f.detach() * probs.mean(0)).sum()
          z = torch.logsumexp(logits, dim=-1).pow(2).mean()
          aux = self.aux_coef * balance + self.z_coef * z
      w = w / w.sum(-1, keepdim=True)

    if self.training:
      with torch.no_grad():
        self.load_acc += torch.bincount(idx.reshape(-1), minlength=self.E).float()
        ent = -(probs * probs.clamp_min(1e-9).log()).sum(-1).mean()
        self.ent_acc += torch.stack([ent, torch.ones_like(ent)])
    return w, idx, aux

  @torch.no_grad()
  def end_step(self):
    """Once per optimizer step: nudge the bias toward even load, return stats, reset."""
    total = self.load_acc.sum()
    frac = self.load_acc / total.clamp_min(1)
    ent = self.ent_acc[0] / self.ent_acc[1].clamp_min(1)

    if self.mode == "bias" and total > 0:
      # under-loaded experts get a higher bias, over-loaded a lower one
      self.route_bias.add_(self.rate * torch.sign(self.load_acc.mean() - self.load_acc))
    self.load_acc.zero_()
    self.ent_acc.zero_()
    return frac, ent

class MoE(nn.Module):
  def __init__(self, cfg):
    super().__init__()
    E, D, H = cfg.n_experts, cfg.d_model, cfg.expert_hidden
    self.E, self.k = E, cfg.top_k
    self.router = Router(cfg)
    self.shared = SwiGLU(D, H * cfg.n_shared) if cfg.n_shared > 0 else None

    # all experts stacked in one tensor each; gate and up fused
    self.w_gu = nn.Parameter(torch.empty(E, D, 2 * H))
    self.w_down = nn.Parameter(torch.empty(E, H, D))

  def forward(self, x, affect=None):
    B, T, D = x.shape
    flat = x.reshape(-1, D)

    # affect hook: shifts what the router sees, experts and shared path see plain x
    r_in = flat if affect is None else (x + affect).reshape(-1, D)
    w, idx, aux = self.router(r_in)

    # dropless dispatch: sort the (token, expert) pairs by expert, one matmul chain per expert
    eid = idx.reshape(-1)
    order = eid.argsort(stable=True)
    tok = order // self.k
    xs = flat[tok]
    sizes = torch.bincount(eid, minlength=self.E).tolist()

    # unbind, not w[e]: its backward is one stack instead of E full-size zero tensors
    gu, down = self.w_gu.unbind(0), self.w_down.unbind(0)
    ys = []
    for e, chunk in enumerate(xs.split(sizes)):
      if chunk.size(0) == 0:
        continue
      g, u = (chunk @ gu[e]).chunk(2, dim=-1)
      ys.append((F.silu(g) * u) @ down[e])
    ys = torch.cat(ys)

    wt = w.reshape(-1)[order].unsqueeze(-1)
    out = flat.new_zeros(flat.shape)
    out.index_add_(0, tok, (ys * wt).to(out.dtype))
    y = out.view(B, T, D)

    if self.shared is not None:
      y = y + self.shared(x)
    return y, aux