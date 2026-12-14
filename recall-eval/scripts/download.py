"""Download the recall-eval files these runs use, at the pinned revision, and check them.

usage: download.py --out DIR

Fetches score.py, baseline.py, README.md (the card), funes-memory/ and the English sharegpt files of
Hugging Face dataset huggingface/recall-eval (Apache-2.0) at the revision our runs read. The sha256 of each
data file is compared with the copy we ran on; a mismatch stops the script.
"""
import argparse
import hashlib
import os

from huggingface_hub import snapshot_download

REPO = "huggingface/recall-eval"
REVISION = "dde312766314aa0e9b52a0066cad8b7bb8a21533"
SHA256 = {
    "score.py": "9a1bf21ada9b387b62715d28a3ca5a2fae5055e49bb53b7ba93a128eed47adb5",
    "baseline.py": "c276050b16ea0c3eeed58258509548891f6d9fc811428d6cb127c9416f21d62b",
    "README.md": "389f0fa04b1b5d5cbffbb8b4141d024159a09167c2e712b52ef6e1096806141c",
    "funes-memory/questions.jsonl": "d9e26fac2d93baafdbc4549d826dacc6b0c8d5dfcd9171f8d23fd6d66ed3901a",
    "funes-memory/sessions.jsonl": "b7bd3a719929f1a75cbf1029961879f9a627cd1d338604107572f36636d57db7",
    "funes-memory/traces.parquet": "c5cebd1956f0cdc98c388fa0380fec6821b3b864439c0c829e8c57757134ec1d",
    "sharegpt/questions-en.jsonl": "1885377ab219abcd808f9a275a3d79c5dab2ac2c550fb56a02c5c64c0bcd11b7",
    "sharegpt/sessions-en.jsonl": "11285b95622502382690e639b0818b3f51ffb742656f1418067d001b63435fab",
    "sharegpt/traces-en.parquet": "412f788555e1fbf4c205d19760f9309d01b11af675efcfce742ea690e7f8e50c",
}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    snapshot_download(REPO, repo_type="dataset", revision=REVISION, local_dir=a.out,
                      allow_patterns=list(SHA256))
    bad = []
    for name, want in SHA256.items():
        got = hashlib.sha256(open(os.path.join(a.out, name), "rb").read()).hexdigest()
        print(f"{got[:16]}  {name}")
        if got != want:
            bad.append(name)
    if bad:
        raise SystemExit(f"sha256 differs from the copy our runs read: {bad}")
    print(f"{REPO} @ {REVISION[:8]} in {a.out}")


if __name__ == "__main__":
    main()
