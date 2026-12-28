import argparse, glob, os
from ava.pilot import report

STORE = os.environ.get("AVA_STORE", "ava_store")

def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--runs", default=os.path.join(STORE, "runs"))
  a = ap.parse_args()
  dirs = [d for d in sorted(glob.glob(os.path.join(a.runs, "pilot_*"))) if not d.endswith("smoke")]
  print(report(dirs))

if __name__ == "__main__":
  main()