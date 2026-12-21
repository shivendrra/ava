import torch
from ava.config import ModelConfig, count_params, dense_equivalent, get_preset
from ava.model import AvaModel

V = 256

def moe_cfg():
  return ModelConfig(
    vocab_size=V,
    d_model=64,
    n_layers=4,
    n_dense_layers=1,
    n_heads=4,
    n_kv_heads=2,
    head_dim=16,
    n_experts=8,
    top_k=2,
    n_shared=1,
    expert_hidden=32,
    dense_hidden=96,
    max_seq_len=64,
  )

def test_active_params_match():
  cfg = moe_cfg()
  a = count_params(cfg)["active"]
  b = count_params(dense_equivalent(cfg, multiple=1))["active"]
  assert abs(a - b) / a < 0.005

def test_real_preset_matches_within_rounding():
  cfg = get_preset("ava_130m")
  dense = dense_equivalent(cfg)
  a, b = count_params(cfg)["active"], count_params(dense)["active"]
  assert dense.n_dense_layers == dense.n_layers and dense.dense_hidden % 8 == 0
  assert abs(a - b) / a < 0.002

def test_shares_everything_but_the_ffn():
  cfg = moe_cfg()
  dense = dense_equivalent(cfg)
  for f in ("vocab_size", "d_model", "n_layers", "n_heads", "n_kv_heads", "head_dim", "max_seq_len", "tie_embeddings"):
    assert getattr(dense, f) == getattr(cfg, f)

def test_dense_model_obeys_training_contract():
  torch.manual_seed(0)
  dense = dense_equivalent(moe_cfg())
  m = AvaModel(dense)
  assert m.num_params()["total"] == count_params(dense)["total"]
  assert m.num_params()["active"] == m.num_params()["total"]
  idx = torch.randint(0, V, (2, 16))
  out = m(idx, targets=idx)
  assert out.aux_loss.item() == 0.0 and out.loss.shape == ()
  assert m.end_step() == {}