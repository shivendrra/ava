import argparse, dataclasses, os, torch
from ava.config import TrainConfig, count_params, dense_equivalent, get_preset
from ava.model import AvaModel
from ava.train import train

STORE = os.environ.get("AVA_STORE", "ava_store")

def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--name", required=True, help="run name; outputs go to <store>/runs/<name>")
  ap.add_argument("--preset", default="ava_130m")
  ap.add_argument("--data", default=os.path.join(STORE, "shards"))
  ap.add_argument("--tokens", type=int, default=8_000_000_000)
  ap.add_argument("--lr", type=float, default=6e-4)
  ap.add_argument("--batch-tokens", type=int, default=524_288)
  ap.add_argument("--micro-batch", type=int, default=16)
  ap.add_argument("--seq-len", type=int, default=2048)
  ap.add_argument("--balance", default="bias", choices=["bias", "aux"])
  ap.add_argument("--dense", action="store_true", help="train the equal-active-params dense baseline")
  ap.add_argument("--compile", action="store_true", help="needs triton, so Linux/GPU studio only")
  ap.add_argument("--peak-tflops", type=float, default=None, help="GPU bf16 peak, enables MFU logging")
  ap.add_argument("--est-tok-s", type=float, default=None, help="measured tokens/sec, enables a GPU-hours estimate")
  ap.add_argument("--max-steps", type=int, default=None)
  ap.add_argument("--no-resume", action="store_true")
  ap.add_argument("--yes", action="store_true", help="skip the confirmation prompt")
  a = ap.parse_args()

  tcfg = dataclasses.replace(
    TrainConfig(), total_tokens=a.tokens, peak_lr=a.lr, batch_tokens=a.batch_tokens, micro_batch_seqs=a.micro_batch,
  )
  mcfg = get_preset(a.preset, balance=a.balance, max_seq_len=a.seq_len)
  if a.dense:
    mcfg = dense_equivalent(mcfg)
    print(f"dense baseline: hidden {mcfg.dense_hidden}")
  
  p = count_params(mcfg)
  print(f"params: active {p['active']:,}  total {p['total']:,}")
  print(f"steps: {tcfg.total_steps():,}  warmup: {tcfg.warmup_steps():,}  accum: {tcfg.accum_steps(a.seq_len)}")

  if a.est_tok_s:
    print(f"estimated GPU-hours: {a.tokens / a.est_tok_s / 3600:.1f}")
  if not a.yes and input("start? [y/N] ").strip().lower() != "y":
    return

  torch.manual_seed(tcfg.seed)  # before model construction, so init is reproducible
  model = AvaModel(mcfg)
  device = "cuda" if torch.cuda.is_available() else "cpu"
  train(
    model, tcfg, a.data, os.path.join(STORE, "runs", a.name), seq_len=a.seq_len, device=device,
    compile=a.compile, peak_tflops=a.peak_tflops, max_steps=a.max_steps, resume=not a.no_resume,
  )

if __name__ == "__main__":
  main()