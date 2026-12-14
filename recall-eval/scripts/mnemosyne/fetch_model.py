"""One-time: download the fastembed model Mnemosyne uses by default into the given cache dir (network allowed here only)."""
import sys
from fastembed import TextEmbedding
m = TextEmbedding(model_name="BAAI/bge-small-en-v1.5", cache_dir=sys.argv[1])
v = list(m.embed(["hello world"]))[0]
print("ok dim", len(v))
for d in TextEmbedding.list_supported_models():
    if d["model"] == "BAAI/bge-small-en-v1.5": print(d)
