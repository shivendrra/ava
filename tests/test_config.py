from ava.config import get_preset, count_params, TrainConfig, replace

def test_param_counts_exact():
  p = count_params(get_preset("ava_130m"))
  assert p["embedding"] == 25_165_824
  assert p["active"] == 127_669_504
  assert p["total"] == 441_455_872

def test_tied_embeddings_counted_once():
  tied = count_params(get_preset("ava_130m"))["total"]
  untied = count_params(get_preset("ava_130m", tie_embeddings=False))["total"]
  assert untied - tied == 32768 * 768

def test_schedule_derived_from_tokens():
  t = TrainConfig(total_tokens=5_000_000_000)
  assert t.total_steps() == 5_000_000_000 // 524_288
  assert 1 <= t.warmup_steps() <= 0.02 * t.total_steps() + 1
  assert t.accum_steps(2048) == 16

def test_bad_gqa_rejected():
  try:
    get_preset("ava_130m", n_kv_heads=5)
    assert False
  except AssertionError:
    pass