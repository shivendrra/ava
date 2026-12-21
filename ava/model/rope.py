import torch

def build_rope(head_dim, max_len, theta):
  inv = 1.0 / (theta ** (torch.arange(0, head_dim, 2).float() / head_dim))
  ang = torch.outer(torch.arange(max_len).float(), inv)  # (max_len, head_dim / 2)
  return ang.cos(), ang.sin()

def apply_rope(x, cos, sin):
  # x: (B, H, T, hd), cos/sin: (T, hd / 2)
  # Rotate halves in fp32, cast back

  x1, x2 = x.float().chunk(2, dim=-1)
  c, s = cos[None, None], sin[None, None]
  return torch.cat((x1 * c - x2 * s, x2 * c + x1 * s), dim=-1).type_as(x)