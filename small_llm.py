"""SmallLLM for NPU-porting tests.  python small_llm.py --variant {1,2,3}
 1: baseline (nn.MultiheadAttention, full recompute)
 2: + KV-cache  (ONNX takes/returns past/present K,V per layer)
 3: + KV-cache + MoE FFN (top-k routed experts)
Each variant trains 1 epoch, generates a sample, and writes small_llm_v{N}.onnx.
"""
import argparse
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_dataset
from transformers import AutoTokenizer

DEVICE = torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu")
MAX_TOKEN_LEN = 128


# ---------------------------------------------------------------- variant 1
class CausalSelfAttention(nn.Module):
    def __init__(self, embedding_dim, num_heads):
        super().__init__()
        self.attention = nn.MultiheadAttention(embed_dim=embedding_dim,
                                               num_heads=num_heads,
                                               batch_first=True)

    def forward(self, x):
        seq_len = x.size(1)
        mask = torch.triu(
            torch.ones(seq_len, seq_len, device=x.device, dtype=torch.bool), diagonal=1)
        output, _ = self.attention(x, x, x, attn_mask=mask, need_weights=False)
        return output


class FeedForward(nn.Module):
    def __init__(self, embedding_dim, hidden_dim):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(embedding_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, embedding_dim))

    def forward(self, x):
        return self.layers(x)


class TransformerBlock(nn.Module):
    def __init__(self, embedding_dim, hidden_dim, num_heads):
        super().__init__()
        self.attention = CausalSelfAttention(embedding_dim, num_heads)
        self.ffn = FeedForward(embedding_dim, hidden_dim)
        self.norm1 = nn.LayerNorm(embedding_dim)
        self.norm2 = nn.LayerNorm(embedding_dim)

    def forward(self, x):
        x = self.norm1(x + self.attention(x))
        x = self.norm2(x + self.ffn(x))
        return x


class SmallLLM(nn.Module):
    def __init__(self, vocab_size, embedding_dim=128, hidden_dim=256,
                 num_heads=4, num_layers=4, max_seq_len=128):
        super().__init__()
        self.max_seq_len = max_seq_len
        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        self.position_embedding = nn.Embedding(max_seq_len, embedding_dim)
        self.blocks = nn.Sequential(*[
            TransformerBlock(embedding_dim, hidden_dim, num_heads)
            for _ in range(num_layers)])
        self.linear = nn.Linear(embedding_dim, vocab_size)

    def forward(self, x):
        positions = torch.arange(x.size(1), device=x.device)
        x = self.embedding(x) + self.position_embedding(positions)
        return self.linear(self.blocks(x))


# ------------------------------------------------------- variants 2 and 3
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


class KVBlock(nn.Module):
    def __init__(self, embedding_dim, hidden_dim, num_heads, moe):
        super().__init__()
        self.attention = KVAttention(embedding_dim, num_heads)
        self.ffn = (MoEFeedForward if moe else FeedForward)(embedding_dim, hidden_dim)
        self.norm1 = nn.LayerNorm(embedding_dim)
        self.norm2 = nn.LayerNorm(embedding_dim)

    def forward(self, x, past=None):
        a, kv = self.attention(x, past)
        x = self.norm1(x + a)
        return self.norm2(x + self.ffn(x)), kv


class SmallLLMKV(nn.Module):
    def __init__(self, vocab_size, embedding_dim=128, hidden_dim=256,
                 num_heads=4, num_layers=4, max_seq_len=128, moe=False):
        super().__init__()
        self.max_seq_len, self.num_layers = max_seq_len, num_layers
        self.num_heads, self.head_dim = num_heads, embedding_dim // num_heads
        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        self.position_embedding = nn.Embedding(max_seq_len, embedding_dim)
        self.blocks = nn.ModuleList(
            [KVBlock(embedding_dim, hidden_dim, num_heads, moe) for _ in range(num_layers)])
        self.linear = nn.Linear(embedding_dim, vocab_size)

    def forward(self, x, past=None):
        """past: list of (k, v) per layer, or None. Returns (logits, presents)."""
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
    if isinstance(model, SmallLLMKV):
        # absolute position embeddings: cache can't slide, so stop at max_seq_len
        logits, past = model(ids)
        for _ in range(min(max_new_tokens, model.max_seq_len - ids.size(1))):
            nxt = logits[:, -1].argmax(-1, keepdim=True)
            ids = torch.cat([ids, nxt], dim=1)
            if nxt.item() == tokenizer.eos_token_id:
                break
            logits, past = model(nxt, past)
    else:
        for _ in range(max_new_tokens):
            nxt = model(ids[:, -model.max_seq_len:])[:, -1].argmax(-1, keepdim=True)
            ids = torch.cat([ids, nxt], dim=1)
            if nxt.item() == tokenizer.eos_token_id:
                break
    return tokenizer.decode(ids[0].tolist(), skip_special_tokens=True)


# ---------------------------------------------------------------------- ONNX
def export_onnx(model, path):
    import onnxruntime as ort
    model = model.cpu().eval()
    ids = torch.randint(0, 1000, (1, 8))
    if not isinstance(model, SmallLLMKV):
        ids = torch.randint(0, 1000, (1, model.max_seq_len))  # v1: static shape, see below
    if isinstance(model, SmallLLMKV):
        L, H, D = model.num_layers, model.num_heads, model.head_dim
        names_in = ["input_ids"] + [f"past_{kv}_{i}" for i in range(L) for kv in "kv"]
        names_out = ["logits"] + [f"present_{kv}_{i}" for i in range(L) for kv in "kv"]
        axes = {"input_ids": {1: "seq"}, "logits": {1: "seq"}}
        axes.update({n: {2: "past_len"} for n in names_in[1:]})
        axes.update({n: {2: "total_len"} for n in names_out[1:]})
        # past_len=4 in the dummy (not 0) so tracing does not specialise the cat
        args = (ids, *[torch.zeros(1, H, 4, D) for _ in range(2 * L)])
        wrapped = FlatKV(model)
    else:
        # shortcut: nn.MultiheadAttention bakes the traced seq len into its reshapes, so v1
        # is exported static [1, max_seq_len]; right-pad input (causal mask keeps it exact).
        names_in, names_out, args, wrapped, axes = ["input_ids"], ["logits"], (ids,), model, None
    torch.onnx.export(wrapped, args, path, input_names=names_in, output_names=names_out,
                      dynamic_axes=axes, opset_version=17, dynamo=False)

    # check ONNX == PyTorch on a different shape than the one traced
    sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    ids = torch.randint(0, 1000, (1, 12 if isinstance(model, SmallLLMKV) else model.max_seq_len))
    with torch.no_grad():
        if isinstance(model, SmallLLMKV):
            L, H, D = model.num_layers, model.num_heads, model.head_dim
            feed = {"input_ids": ids.numpy()}
            feed.update({n: np.zeros((1, H, 0, D), np.float32) for n in names_in[1:]})  # empty cache
            ref = model(ids)[0]
        else:
            feed, ref = {"input_ids": ids.numpy()}, model(ids)
    got = sess.run(["logits"], feed)[0]
    err = float(np.abs(got - ref.numpy()).max())
    assert err < 1e-3, f"ONNX mismatch, max abs diff {err}"
    print(f"saved {path}  (onnxruntime max abs diff {err:.2e})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", type=int, choices=[1, 2, 3], required=True)
    ap.add_argument("--samples", type=int, default=30_000)
    a = ap.parse_args()

    tokenizer = AutoTokenizer.from_pretrained("gpt2")
    dataset = (load_dataset("roneneldan/TinyStories", split="train", streaming=True)
               .shuffle(seed=42, buffer_size=10_000).take(a.samples))
    tokenized = dataset.map(lambda ex: tokenizer(ex["text"], truncation=False,
                                                 add_special_tokens=False))

    kw = dict(vocab_size=len(tokenizer), embedding_dim=128, hidden_dim=256,
              num_heads=4, num_layers=4, max_seq_len=MAX_TOKEN_LEN)
    model = (SmallLLM(**kw) if a.variant == 1
             else SmallLLMKV(**kw, moe=a.variant == 3)).to(DEVICE)

    train(model, torch.optim.Adam(model.parameters(), lr=0.001),
          nn.CrossEntropyLoss(), tokenized, epochs=1)
    print(generate(model, tokenizer, "John and Sarah were playing together in", MAX_TOKEN_LEN))
    export_onnx(model, f"small_llm_v{a.variant}.onnx")


if __name__ == "__main__":
    main()
