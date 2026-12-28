import json, os
import pytest
from ava.config import count_params, dense_equivalent
from ava.model import AvaModel
from ava.pilot import (
  BASE_BATCH, CKPT_TOKENS, EVAL_TOKENS, NOISE, model_config, pick_best, pilot_config, plan, report,
  summarize_run, train_config,
)

def write_log(d, val, skipped=0, tokens=300_000_000):
  os.makedirs(d, exist_ok=True)
  recs = [
    {"event": "train", "step": s, "tokens": tokens, "loss": 4.0, "grad_norm": 0.5, "tok_s": 1000.0,
     "skipped": skipped, "load_max": 1.2, "router_entropy": 2.0}
    for s in range(10, 210, 10)
  ]
  recs.append({"event": "eval", "step": 200, "val_general": val, "val_dialogue": val + 0.2})
  with open(os.path.join(d, "log.jsonl"), "w") as f:
    f.write("\n".join(json.dumps(r) for r in recs) + "\n")
    f.write('{"event": "tra')  # a torn line must not break reading

def test_pilot_config_budget_and_formula():
  cfg = pilot_config()
  p = count_params(cfg)
  assert 18e6 < p["active"] < 24e6
  assert p["total"] > 1.8 * p["active"]
  m = AvaModel(cfg).num_params()
  assert m["active"] == p["active"] and m["total"] == p["total"]

def test_plan_has_five_core_runs():
  lr = plan("lr")
  assert len(lr) == 3 and len({s.name for s in lr}) == 3
  core = lr + plan("batch", best_lr=8e-4) + plan("balance", best_lr=8e-4)
  assert len(core) == 5 and len({s.name for s in core}) == 5
  with pytest.raises(ValueError):
    plan("batch")
  with pytest.raises(ValueError):
    plan("nope", best_lr=1e-3)

def test_train_configs_are_valid_and_comparable():
  for spec in plan("lr") + plan("batch", 1e-3) + plan("balance", 1e-3) + plan("dense"):
    t = train_config(spec, 300_000_000)
    assert t.accum_steps(2048) >= 1
    assert abs(t.eval_interval * spec.batch_tokens - EVAL_TOKENS) <= spec.batch_tokens
    assert abs(t.ckpt_interval * spec.batch_tokens - CKPT_TOKENS) <= spec.batch_tokens
  assert plan("balance", 1e-3)[0].balance == "aux" and plan("batch", 1e-3)[0].batch_tokens < BASE_BATCH

def test_dense_pilot_matches_active_params():
  spec = plan("dense")[0]
  a = count_params(pilot_config())["active"]
  b = count_params(model_config(spec))["active"]
  assert spec.dense and abs(a - b) / a < 0.005

def test_summarize_ranks_and_flags(tmp_path):
  write_log(tmp_path / "pilot_a", 3.50)
  write_log(tmp_path / "pilot_b", 3.45)
  write_log(tmp_path / "pilot_c", 3.40, skipped=2)  # lowest loss but unstable, must not win
  rows = [summarize_run(str(tmp_path / n)) for n in ("pilot_a", "pilot_b", "pilot_c")]
  assert rows[2]["flags"] == ["skipped steps"]
  best, margin = pick_best(rows)
  assert best == "pilot_b" and abs(margin - 0.05) < 1e-9
  text = report([str(tmp_path / n) for n in ("pilot_a", "pilot_b", "pilot_c")])
  assert "pilot_b" in text.splitlines()[-1]

def test_close_runs_are_called_noise(tmp_path):
  write_log(tmp_path / "pilot_x", 3.400)
  write_log(tmp_path / "pilot_y", 3.404)
  _, margin = pick_best([summarize_run(str(tmp_path / n)) for n in ("pilot_x", "pilot_y")])
  assert margin < NOISE
  assert "noise" in report([str(tmp_path / n) for n in ("pilot_x", "pilot_y")])

def test_unfinished_run_cannot_win(tmp_path):
  write_log(tmp_path / "pilot_full", 3.50)
  write_log(tmp_path / "pilot_early", 3.20, tokens=100_000_000)
  best, _ = pick_best([summarize_run(str(tmp_path / n)) for n in ("pilot_full", "pilot_early")])
  assert best == "pilot_full"