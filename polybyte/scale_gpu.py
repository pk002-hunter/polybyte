"""Train nested Polybyte dictionaries using CUDA shortest-path usage counts."""

import ctypes
import itertools
import json
import os
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
from tokenizers import Tokenizer

from .external import digest
from .model import ALPHABET, Codec
from .pack import CACHE, TABLE, encode_batch
from .scale_cpu import CHECK, OUT, SIZES

KERNEL = b"""
extern "C" __global__ void demand(const int* trie, const int* terminal,
   const unsigned char* text, const int* offsets, int* cost, int* back,
   int* piece, int* counts, int n) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= n) return;
    int lo=offsets[row], hi=offsets[row+1];
    // Store the cost to reach offset j+1 at j. Adjacent chunks never share cells.
    for (int j=lo; j<hi; ++j) cost[j]=hi-lo+1;
    for (int i=lo; i<hi; ++i) {
        int node=0, value=(i==lo ? 1 : cost[i-1]+1);
        for (int j=i; j<hi; ++j) {
            node=trie[node*256+text[j]];
            if (!node) break;
            int id=terminal[node];
            if (id>=0 && value<cost[j]) {
                cost[j]=value;
                back[j]=i;
                piece[j]=id;
            }
        }
    }
    for (int j=hi-1; j>=lo; j=back[j]-1) atomicAdd(counts+piece[j],1);
}
"""


def ok(result):
    status, *values = result
    if int(status) != 0:
        raise RuntimeError(str(status))
    return values[0] if len(values) == 1 else values


def trie_arrays(vocab):
    if vocab[:256] != ALPHABET or len(set(vocab)) != len(vocab):
        raise ValueError("Broken byte coverage or duplicate pieces")
    nodes = {b"": 0}
    edges = []
    terminal = [-1]
    for idx, s in enumerate(vocab):
        word = s.translate(TABLE).encode("latin1")
        parent = 0
        for i, c in enumerate(word):
            prefix = word[: i + 1]
            if prefix not in nodes:
                nodes[prefix] = len(nodes)
                edges.append((parent, c))
                terminal.append(-1)
            parent = nodes[prefix]
        terminal[parent] = idx
    table = np.zeros((len(nodes), 256), dtype=np.int32)
    for child, (parent, c) in enumerate(edges, 1):
        table[parent, c] = child
    return table, np.asarray(terminal, dtype=np.int32)


class Device:
    def __init__(self, kernel=KERNEL):
        if sys.platform == "win32":
            for folder in sys.path:
                root = Path(folder) / "nvidia/cuda_nvrtc"
                if (root / "bin").exists():
                    os.environ.setdefault("CUDA_PATH", str(root.resolve()))
                    break
        from cuda.bindings import driver as d
        from cuda.bindings import nvrtc as rtc

        self.d = d
        ok(d.cuInit(0))
        self.dev = ok(d.cuDeviceGet(0))
        self.ctx = ok(d.cuDevicePrimaryCtxRetain(self.dev))
        ok(d.cuCtxSetCurrent(self.ctx))
        self.name = ok(d.cuDeviceGetName(128, self.dev)).decode().split(chr(0))[0]
        program = ok(rtc.nvrtcCreateProgram(kernel, b"demand.cu", 0, [], []))
        ok(rtc.nvrtcCompileProgram(program, 1, [b"--gpu-architecture=compute_75"]))
        ptx = bytes(ok(rtc.nvrtcGetPTXSize(program)))
        ok(rtc.nvrtcGetPTX(program, ptx))
        ok(rtc.nvrtcDestroyProgram(program))
        self.module = ok(d.cuModuleLoadData(ptx))
        self.kernel = ok(d.cuModuleGetFunction(self.module, b"demand"))
        self.buffers = {}

    def buffer(self, key, size, array=None):
        d = self.d
        if key in self.buffers and self.buffers[key][1] < size:
            ok(d.cuMemFree(self.buffers.pop(key)[0]))
        if key not in self.buffers:
            self.buffers[key] = (ok(d.cuMemAlloc(size)), size)
        ptr = self.buffers[key][0]
        if array is not None:
            ok(d.cuMemcpyHtoD(ptr, array.ctypes.data, array.nbytes))
        return int(ptr)

    def usage(self, vocab, batches):
        d = self.d
        trie, terminal = trie_arrays(vocab)
        counts = np.zeros(len(vocab), dtype=np.int32)
        table = self.buffer("trie", trie.nbytes, trie)
        ids = self.buffer("terminal", terminal.nbytes, terminal)
        out = self.buffer("counts", counts.nbytes, counts)
        for data, offsets in batches:
            n = len(offsets) - 1
            text = self.buffer("text", data.nbytes, data)
            rows = self.buffer("rows", offsets.nbytes, offsets)
            work = [self.buffer(k, 4 * len(data)) for k in ("cost", "back", "piece")]
            params = (
                (table, ids, text, rows, *work, out, n),
                (ctypes.c_void_p,) * 8 + (ctypes.c_int,),
            )
            ok(
                d.cuLaunchKernel(
                    self.kernel, (n + 127) // 128, 1, 1, 128, 1, 1, 0, 0, params, 0
                )
            )
            ok(d.cuCtxSynchronize())
        ok(d.cuMemcpyDtoH(counts.ctypes.data, out, counts.nbytes))
        return counts


def batches():
    for i in range(100):
        with np.load(CACHE / f"{i}.npz") as batch:
            yield batch["data"], batch["offsets"]


def train():
    gpu = Device()
    print(gpu.name, flush=True)
    source = CHECK / "marked.json"
    if digest(source) != json.loads((OUT / "marked.json").read_text())["sha256"]:
        raise ValueError("Pool changed")
    base = Tokenizer.from_file(str(source))
    vocab = ALPHABET + [base.id_to_token(i) for i in range(256, 131072)]
    stats = {"device": gpu.name, "stages": []}
    for target in reversed(SIZES):
        start = perf_counter()
        tiny = [
            "नमस्ते world",
            "日本語 こんにちは",
            "এটি একটি পরীক্ষা",
            "abcabc",
            " ",
            "🚀",
            "مرحبًا",
        ]
        reference = Codec("polybyte", pieces=vocab)
        cpu = np.bincount(
            [i for row in tiny for i in reference.encode(row)], minlength=len(vocab)
        )
        np.testing.assert_array_equal(cpu, gpu.usage(vocab, [encode_batch(tiny)]))
        with np.load(CACHE / "0.npz") as first:
            offsets = first["offsets"][:2001]
            data = first["data"][: offsets[-1]]
            symbols = "".join(ALPHABET[i] for i in data)
            expected = np.bincount(
                [
                    idx
                    for a, b in itertools.pairwise(offsets)
                    for idx in reference.shortest(symbols[a:b])
                ],
                minlength=len(vocab),
            )
            np.testing.assert_array_equal(expected, gpu.usage(vocab, [(data, offsets)]))
        del reference
        counts = gpu.usage(vocab, batches())
        order = np.argsort(-counts[256:], kind="stable")[: target - 256] + 256
        vocab = ALPHABET + [vocab[i] for i in order]
        model = CHECK / f"polybyte-{target}.json"
        Codec("polybyte", pieces=vocab).save(model)
        stage = {
            "size": target,
            "training_tokens_before_pruning": int(counts.sum()),
            "seconds": perf_counter() - start,
            "sha256": digest(model),
        }
        print(stage, flush=True)
        stats["stages"].append(stage)
    (OUT / "gpu.json").write_text(json.dumps(stats, indent=2) + "\n")


if __name__ == "__main__":
    train()
