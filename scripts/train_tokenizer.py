import argparse, glob, os
from ava.tokenizer import AvaTokenizer, train_ranks

def lines(paths):
  # keep trailing newlines so the tokenizer learns newline merges
  for p in paths:
    with open(p, encoding="utf-8") as f:
      yield from f

def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--input", nargs="+", required=True, help="text files or globs, sampled from the data mix")
  ap.add_argument("--vocab-size", type=int, default=32768)
  ap.add_argument("--out", default=os.path.join(os.environ.get("AVA_STORE", "ava_store"), "tokenizer"))
  a = ap.parse_args()
  paths = [q for p in a.input for q in sorted(glob.glob(p))]
  tok = AvaTokenizer(train_ranks(lines(paths), a.vocab_size))
  tok.save(a.out)
  print(f"saved to {a.out}: vocab={tok.vocab_size}, base={tok.n_base}, eot={tok.eot_id}")

if __name__ == "__main__":
  main()