import argparse, os
from ava.tokenizer import AvaTokenizer
from ava.data import DEFAULT_SOURCES, build, write_tokenizer_sample

STORE = os.environ.get("AVA_STORE", "ava_store")

def main():
  ap = argparse.ArgumentParser()
  sub = ap.add_subparsers(dest="cmd", required=True)

  s = sub.add_parser("sample", help="write a text slice of the mix for tokenizer training")
  s.add_argument("--chars", type=int, default=500_000_000)
  s.add_argument("--out", default=os.path.join(STORE, "tokenizer_sample.txt"))

  b = sub.add_parser("build", help="filter, dedupe, tokenize and shard the corpus")
  b.add_argument("--tokens", type=int, default=8_000_000_000)
  b.add_argument("--tokenizer", default=os.path.join(STORE, "tokenizer"))
  b.add_argument("--out", default=os.path.join(STORE, "shards"))

  a = ap.parse_args()
  if a.cmd == "sample":
    write_tokenizer_sample(DEFAULT_SOURCES, a.out, a.chars)
  else:
    build(DEFAULT_SOURCES, AvaTokenizer.load(a.tokenizer), a.out, a.tokens)

if __name__ == "__main__":
  main()