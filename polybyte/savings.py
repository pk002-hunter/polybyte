"""Exact per-piece leave-one-out losses on the training corpus."""

import json
from pathlib import Path
from time import perf_counter

import numpy as np

from .external import digest
from .hybrid import corpus, pack, pool
from .model import ALPHABET, Codec
from .scale_cpu import SIZES, rows
from .scale_gpu import Device

RESULT = Path("savings")
MODELS = Path("models/savings")

# One thread per sentence. The first pass records one shortest path.
# A piece absent from that path cannot increase its cost when removed.
LOSS_KERNEL = b"""
extern "C" __global__ void demand(const int* trie, const int* terminal,
   const unsigned char* text, const int* offsets, int* cost, int* back,
   int* piece, int* losses, int n) {
    int row=blockIdx.x*blockDim.x+threadIdx.x;
    if (row>=n) return;
    int lo=offsets[row], hi=offsets[row+1];
    if (hi==lo) return;
    int base=0, blocked=-1, cursor=hi-1;
    for (;;) {
        for (int j=lo;j<hi;++j) cost[j]=hi-lo+1;
        for (int i=lo;i<hi;++i) {
            int node=0, value=(i==lo ? 1 : cost[i-1]+1);
            for (int j=i;j<hi;++j) {
                node=trie[node*256+text[j]];
                if (!node) break;
                int id=terminal[node];
                if (id>=0 && id!=blocked && value<cost[j]) {
                    cost[j]=value;
                    if (blocked<0) {back[j]=i;piece[j]=id;}
                }
            }
        }
        if (blocked<0) base=cost[hi-1];
        else if (cost[hi-1]>base) atomicAdd(losses+blocked,cost[hi-1]-base);
        // Test each distinct learned ID once, excluding it everywhere.
        blocked=-1;
        while (cursor>=lo) {
            int pos=cursor, id=piece[pos];
            cursor=back[pos]-1;
            if (id<256) continue;
            bool duplicate=false;
            for (int k=hi-1;k>pos;k=back[k]-1) {
                if (piece[k]==id) {duplicate=true; break;}
            }
            if (!duplicate) {blocked=id;break;}
        }
        if (blocked<0) return;
    }
}
"""


def cpu_losses(vocab, texts):
    model = Codec("hybrid", pieces=vocab)
    losses = np.zeros(len(vocab), dtype=np.int64)
    for text in texts:
        ids = model.encode(text)
        for idx in set(ids):
            if idx < 256:
                continue
            node = model.root
            for symbol in vocab[idx]:
                node = node[symbol]
            del node[None]
            try:
                losses[idx] += len(model.encode(text)) - len(ids)
            finally:
                node[None] = idx
    return losses


def train():
    gpu = Device(LOSS_KERNEL)
    vocab = pool()
    data = corpus()
    # Every training score is bounded above by the total number of bytes.
    if sum(len(a) for a, _ in data) >= 2**31:
        raise OverflowError("Training set exceeds int32 counter capacity")
    print(gpu.name, len(vocab), flush=True)
    sample = [s for i, s in enumerate(rows()) if i % 10000 == 0] + [
        "गणित गणित",
        "abcabc",
        "日本語",
        "👋🏾",
    ]
    MODELS.mkdir(exist_ok=True, parents=True)
    RESULT.mkdir(exist_ok=True)
    meta = {"device": gpu.name, "sample": len(sample), "pool": len(vocab), "stages": []}
    for target in reversed(SIZES):
        start = perf_counter()
        expected = cpu_losses(vocab, sample)
        np.testing.assert_array_equal(gpu.usage(vocab, [pack(sample)]), expected)
        print("CPU parity", target, flush=True)
        losses = gpu.usage(vocab, data)
        keep = np.argsort(-losses[256:], kind="stable")[: target - 256] + 256
        vocab = ALPHABET + [vocab[i] for i in keep]
        path = MODELS / f"savings-{target}.json"
        Codec("hybrid", pieces=vocab).save(path)
        stage = {
            "size": target,
            "positive": int(np.count_nonzero(losses)),
            "cutoff": int(losses[keep[-1]]),
            "sha256": digest(path),
            "seconds": perf_counter() - start,
        }
        meta["stages"].append(stage)
        print(stage, flush=True)
    (RESULT / "training.json").write_text(json.dumps(meta, indent=2) + "\n")


if __name__ == "__main__":
    train()
