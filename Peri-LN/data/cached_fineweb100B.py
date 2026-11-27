"""Download the GPT-2-tokenized FineWeb shards and write the flat train.bin / val.bin used by
the loader (shard headers stripped, shards concatenated in order).

    python data/cached_fineweb100B.py            # all 1028 train shards (~102.8B tokens, ~206 GB)
    python data/cached_fineweb100B.py 250        # first 250 shards (~25B tokens)

The loader draws sequences from a permutation of the whole file, so the exact data order of our
runs requires all 1028 shards. Fewer shards (at least ceil(token_budget / 1e8)) give a different
but statistically equivalent sample.
"""
import os
import sys
import numpy as np
from huggingface_hub import hf_hub_download

local_dir = os.path.join(os.path.dirname(__file__), 'fineweb100B')
num_chunks = int(sys.argv[1]) if len(sys.argv) >= 2 else 1028


def get(fname):
    if not os.path.exists(os.path.join(local_dir, fname)):
        hf_hub_download(repo_id="kjj0/fineweb100B-gpt2", filename=fname,
                        repo_type="dataset", local_dir=local_dir)
    return os.path.join(local_dir, fname)


def concat(shards, out_path):
    n = 0
    with open(out_path, "wb") as out:
        for s in shards:
            with open(s, "rb") as f:
                header = np.frombuffer(f.read(256 * 4), dtype=np.int32)
                assert header[0] == 20240520 and header[1] == 1, f"bad shard header: {s}"
                tokens = f.read()
            assert len(tokens) == 2 * header[2]
            out.write(tokens)
            n += int(header[2])
    if n % 1024 == 0:  # the loader needs one token past the last full sequence
        with open(out_path, "r+b") as f:
            f.truncate(2 * (n - 1))
        n -= 1
    print(f"{out_path}: {n:,} tokens")


concat([get("fineweb_val_%06d.bin" % 0)], os.path.join(local_dir, "val.bin"))
concat([get("fineweb_train_%06d.bin" % i) for i in range(1, num_chunks + 1)],
       os.path.join(local_dir, "train.bin"))
