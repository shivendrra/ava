import argparse, os, torch
from ava.config import count_params
from ava.model import AvaModel
from ava.pilot import model_config, plan, read_log, report, train_config
from ava.train import train

STORE = os.environ.get("AVA_STORE", "ava_store")

def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--stage", required=True, choices=["lr", "batch", "balance", "dense"])
  ap.add_argument("--best-lr", type=float, default=None, help="winner of the lr stage; needed by batch and balance")
  ap.add_argument("--data", default=os.path.join(STORE, "shards"))
  ap.add_argument("--tokens", type=int, default=300_000_000)
  ap.add_argument("--est-tok-s", type=float, default=None, help="measured tokens/sec, enables the GPU-hours estimate")
  ap.add_argument("--smoke", action="store_true", help="20 steps of the first run, to measure tokens/sec")
  ap.add_argument("--compile", action="store_true", help="needs triton, so Linux/GPU studio only")
  ap.add_argument("--yes", action="store_true")
  a = ap.parse_args()

  runs = plan(a.stage, a.best_lr)
  device = "cuda" if torch.cuda.is_available() else "cpu"

  for spec in runs:
    p = count_params(model_config(spec))
    t = train_config(spec, a.tokens)
    print(f"{spec.name}: lr {spec.lr:g}  batch {spec.batch_tokens:,}  balance {spec.balance}  dense {spec.dense}")
    print(f"  params: active {p['active']:,}  total {p['total']:,}  embedding {p['embedding']:,}")
    print(f"  steps {t.total_steps():,}  warmup {t.warmup_steps()}  accum {t.accum_steps(2048)}")

  if a.est_tok_s:
    print(f"estimated GPU-hours for this stage: {len(runs) * a.tokens / a.est_tok_s / 3600:.1f}")

  if a.smoke:
    spec = runs[0]
    out = os.path.join(STORE, "runs", "pilot_smoke")
    tcfg = train_config(spec, a.tokens)
    torch.manual_seed(tcfg.seed)
    train(AvaModel(model_config(spec)), tcfg, a.data, out, seq_len=2048, device=device, compile=a.compile, max_steps=20, resume=False)
    rec = [r for r in read_log(os.path.join(out, "log.jsonl")) if r.get("event") == "train"][-1]
    print(f"measured {rec['tok_s']:,.0f} tok/s -> estimated {len(runs) * a.tokens / rec['tok_s'] / 3600:.1f} GPU-hours for this stage")
    return

  if not a.yes and input("start? [y/N] ").strip().lower() != "y":
    return

  for spec in runs:
    tcfg = train_config(spec, a.tokens)
    torch.manual_seed(tcfg.seed)  # same init for every run, so only the hyperparameters differ
    train(AvaModel(model_config(spec)), tcfg, a.data, os.path.join(STORE, "runs", spec.name), seq_len=2048, device=device, compile=a.compile)
  print(report([os.path.join(STORE, "runs", s.name) for s in runs]))

if __name__ == "__main__":
  main()