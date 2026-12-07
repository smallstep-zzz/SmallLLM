"""SmallLLM 3: moe.  python small_llm3_*.py [--samples N]
+ MoE: top-2 of 4 experts per FFN (dense dispatch: every expert runs, a sparse gate weights
them, so the graph stays static). KV-cache as in v2.
"""
import argparse
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from datasets import load_dataset
from transformers import AutoTokenizer

DEVICE = torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu")
MAX_TOKEN_LEN = 128
OUT = Path(__file__).with_suffix(".onnx").name  # written to the current directory



class FeedForward(nn.Module):
    def __init__(self, embedding_dim, hidden_dim):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(embedding_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, embedding_dim))

    def forward(self, x):
        return self.layers(x)


class MoEFeedForward(nn.Module):
    """Top-k routed experts. Dense dispatch (every expert runs, outputs are
    weighted by a sparse gate) so the graph is static -- no data-dependent
    shapes/gather, which NPU compilers handle poorly."""

    def __init__(self, embedding_dim, hidden_dim, num_experts=4, top_k=2):
        super().__init__()
        self.top_k = top_k
        self.router = nn.Linear(embedding_dim, num_experts)
        self.experts = nn.ModuleList(
            [FeedForward(embedding_dim, hidden_dim) for _ in range(num_experts)])

    def forward(self, x):
        topv, topi = self.router(x).topk(self.top_k, dim=-1)
        gate = torch.zeros(*x.shape[:-1], len(self.experts), dtype=x.dtype, device=x.device)
        gate = gate.scatter(-1, topi, topv.softmax(-1))
        return sum(gate[..., e:e + 1] * ex(x) for e, ex in enumerate(self.experts))


class KVAttention(nn.Module):
    """Causal attention that takes/returns this layer's (K, V) cache."""

    def __init__(self, embedding_dim, num_heads):
        super().__init__()
        self.h, self.d = num_heads, embedding_dim // num_heads
        self.qkv = nn.Linear(embedding_dim, 3 * embedding_dim)
        self.out = nn.Linear(embedding_dim, embedding_dim)

    def forward(self, x, past=None):
        B, T, E = x.shape
        q, k, v = (t.view(B, T, self.h, self.d).transpose(1, 2)
                   for t in self.qkv(x).chunk(3, dim=-1))
        if past is not None:
            k = torch.cat([past[0], k], dim=2)
            v = torch.cat([past[1], v], dim=2)
        S = k.size(2)
        # query i sits at absolute position S-T+i; it may see keys j <= that.
        qi = torch.arange(T, device=x.device).unsqueeze(1) + (S - T)
        kj = torch.arange(S, device=x.device).unsqueeze(0)
        scores = q @ k.transpose(-1, -2) / math.sqrt(self.d)
        scores = scores.masked_fill(kj > qi, -1e9)  # finite: friendlier to NPU/fp16
        y = (scores.softmax(-1) @ v).transpose(1, 2).reshape(B, T, E)
        return self.out(y), (k, v)



class KVBlock(nn.Module):
    def __init__(self, embedding_dim, hidden_dim, num_heads):
        super().__init__()
        self.attention = KVAttention(embedding_dim, num_heads)
        self.ffn = MoEFeedForward(embedding_dim, hidden_dim)
        self.norm1 = nn.LayerNorm(embedding_dim)
        self.norm2 = nn.LayerNorm(embedding_dim)

    def forward(self, x, past=None):
        a, kv = self.attention(x, past)
        x = self.norm1(x + a)
        return self.norm2(x + self.ffn(x)), kv



class SmallLLMKV(nn.Module):
    def __init__(self, vocab_size, embedding_dim=128, hidden_dim=256,
                 num_heads=4, num_layers=4, max_seq_len=128):
        super().__init__()
        self.max_seq_len, self.num_layers = max_seq_len, num_layers
        self.num_heads, self.head_dim = num_heads, embedding_dim // num_heads
        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        self.position_embedding = nn.Embedding(max_seq_len, embedding_dim)
        self.blocks = nn.ModuleList(
            [KVBlock(embedding_dim, hidden_dim, num_heads) for _ in range(num_layers)])
        self.linear = nn.Linear(embedding_dim, vocab_size)

    def forward(self, x, past=None):
        """past: list of per-layer (k, v) or None. Returns (logits, presents)."""
        offset = 0 if past is None else past[0][0].size(2)
        positions = torch.arange(x.size(1), device=x.device) + offset
        h = self.embedding(x) + self.position_embedding(positions)
        presents = []
        for i, blk in enumerate(self.blocks):
            h, kv = blk(h, None if past is None else past[i])
            presents.append(kv)
        return self.linear(h), presents



class FlatKV(nn.Module):
    """ONNX wrapper: (input_ids, past_k_0, past_v_0, ...) -> (logits, present_k_0, ...)."""

    def __init__(self, model):
        super().__init__()
        self.m = model

    def forward(self, ids, *flat):
        past = [(flat[2 * i], flat[2 * i + 1]) for i in range(self.m.num_layers)]
        logits, pres = self.m(ids, past)
        return (logits, *[t for kv in pres for t in kv])


# ------------------------------------------------------------ train / generate
def train(model, optimizer, criterion, data, epochs):
    model.train()
    for epoch in range(epochs):
        total_loss, steps = 0.0, 0
        for sample in data:
            tokens = torch.tensor(sample["input_ids"][:MAX_TOKEN_LEN + 1],
                                  dtype=torch.long, device=DEVICE)
            if tokens.numel() < 2:
                continue
            x, target = tokens[:-1].unsqueeze(0), tokens[1:].unsqueeze(0)
            optimizer.zero_grad()
            output = model(x)
            if isinstance(output, tuple):
                output = output[0]
            loss = criterion(output.reshape(-1, output.size(-1)), target.reshape(-1))
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            steps += 1
            if steps % 1000 == 0:
                print(f"  step {steps}, avg loss {total_loss / steps:.4f}", flush=True)
        if steps == 0:
            raise RuntimeError("학습 데이터가 없습니다.")
        print(f"Epoch {epoch + 1}/{epochs}, Loss: {total_loss / steps:.4f}")


@torch.no_grad()
def generate(model, tokenizer, prompt, max_new_tokens=100):
    model.eval()
    ids = torch.tensor([tokenizer.encode(prompt, add_special_tokens=False)],
                       dtype=torch.long, device=DEVICE)[:, -model.max_seq_len:]
    # absolute position embeddings: cache can't slide, so stop at max_seq_len
    logits, past = model(ids)
    for _ in range(min(max_new_tokens, model.max_seq_len - ids.size(1))):
        nxt = logits[:, -1].argmax(-1, keepdim=True)
        ids = torch.cat([ids, nxt], dim=1)
        if nxt.item() == tokenizer.eos_token_id:
            break
        logits, past = model(nxt, past)
    return tokenizer.decode(ids[0].tolist(), skip_special_tokens=True)



def export_onnx(model, path):
    import onnxruntime as ort
    model = model.cpu().eval()
    L, H, D = model.num_layers, model.num_heads, model.head_dim
    names_in = ["input_ids"] + [f"past_{kv}_{i}" for i in range(L) for kv in "kv"]
    names_out = ["logits"] + [f"present_{kv}_{i}" for i in range(L) for kv in "kv"]
    axes = {"input_ids": {1: "seq"}, "logits": {1: "seq"}}
    axes.update({n: {2: "past_len"} for n in names_in[1:]})
    axes.update({n: {2: "total_len"} for n in names_out[1:]})
    # past_len=4 in the dummy (not 0) so tracing does not specialise the cat
    args = (torch.randint(0, 1000, (1, 8)), *[torch.zeros(1, H, 4, D) for _ in range(2 * L)])
    torch.onnx.export(FlatKV(model), args, path, input_names=names_in, output_names=names_out,
                      dynamic_axes=axes, opset_version=17, dynamo=False)

    # check ONNX == PyTorch on a different shape than the one traced, with an empty cache
    ids = torch.randint(0, 1000, (1, 12))
    feed = {"input_ids": ids.numpy()}
    feed.update({n: np.zeros((1, H, 0, D), np.float32) for n in names_in[1:]})
    with torch.no_grad():
        ref = model(ids)[0]
    got = ort.InferenceSession(path, providers=["CPUExecutionProvider"]).run(["logits"], feed)[0]
    err = float(np.abs(got - ref.numpy()).max())
    assert err < 1e-3, f"ONNX mismatch, max abs diff {err}"
    print(f"saved {path}  (onnxruntime max abs diff {err:.2e})")



def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", type=int, default=30_000)
    a = ap.parse_args()

    tokenizer = AutoTokenizer.from_pretrained("gpt2")
    dataset = (load_dataset("roneneldan/TinyStories", split="train", streaming=True)
               .shuffle(seed=42, buffer_size=10_000).take(a.samples))
    tokenized = dataset.map(lambda ex: tokenizer(ex["text"], truncation=False,
                                                 add_special_tokens=False))

    kw = dict(vocab_size=len(tokenizer), embedding_dim=128, hidden_dim=256,
              num_heads=4, num_layers=4, max_seq_len=MAX_TOKEN_LEN)
    model = SmallLLMKV(**kw).to(DEVICE)

    train(model, torch.optim.Adam(model.parameters(), lr=0.001),
          nn.CrossEntropyLoss(), tokenized, epochs=1)
    print(generate(model, tokenizer, "John and Sarah were playing together in", MAX_TOKEN_LEN))
    export_onnx(model, OUT)


if __name__ == "__main__":
    main()
