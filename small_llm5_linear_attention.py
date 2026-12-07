"""SmallLLM 5: linear_attention.  python small_llm5_*.py [--samples N]
+ linear attention (on top of v4): softmax attention replaced by phi(x)=elu(x)+1 linear attention.
The per-layer cache is a constant-size state (S[1,H,D,D], z[1,H,1,D]) instead of a growing K/V buffer.
prefill/decode graphs as in v4; decode returns the updated state, which simply replaces the old one.
"""
import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_dataset
from transformers import AutoTokenizer

DEVICE = torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu")
MAX_TOKEN_LEN = 128
PREFILL, DECODE = "small_llm5_linear_attention_prefill.onnx", "small_llm5_linear_attention_decode.onnx"  # written to the current directory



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


class LinearAttention(nn.Module):
    """Causal linear attention, phi(x)=elu(x)+1. Cache = per-layer state (S[D,D], z[1,D]);
    constant size, so decode needs no growing/shifting buffer."""

    def __init__(self, embedding_dim, num_heads):
        super().__init__()
        self.h, self.d = num_heads, embedding_dim // num_heads
        self.qkv = nn.Linear(embedding_dim, 3 * embedding_dim)
        self.out = nn.Linear(embedding_dim, embedding_dim)

    def forward(self, x, past=None, pos=None, last=None):
        B, T, E = x.shape
        q, k, v = (t.view(B, T, self.h, self.d).transpose(1, 2)
                   for t in self.qkv(x).chunk(3, dim=-1))
        q, k = F.elu(q) + 1, F.elu(k) + 1
        if pos is not None:  # decode (T=1): recurrent update
            S1 = past[0] + k.transpose(-1, -2) @ v
            z1 = past[1] + k
            y = (q @ S1) / (q @ z1.transpose(-1, -2) + 1e-6)
            return self.out(y.transpose(1, 2).reshape(B, T, E)), (S1, z1)
        A = (q @ k.transpose(-1, -2)) * torch.ones(T, T, device=x.device).tril()
        y = (A @ v) / (A.sum(-1, keepdim=True) + 1e-6)
        state = None
        if last is not None:  # prefill: state over the non-padded tokens (index <= last)
            w = (torch.arange(T, device=x.device) <= last).to(x.dtype).view(1, 1, T, 1)
            state = ((k * w).transpose(-1, -2) @ v, (k * w).sum(2, keepdim=True))
        return self.out(y.transpose(1, 2).reshape(B, T, E)), state


class KVBlock(nn.Module):
    def __init__(self, embedding_dim, hidden_dim, num_heads):
        super().__init__()
        self.attention = LinearAttention(embedding_dim, num_heads)
        self.ffn = MoEFeedForward(embedding_dim, hidden_dim)
        self.norm1 = nn.LayerNorm(embedding_dim)
        self.norm2 = nn.LayerNorm(embedding_dim)

    def forward(self, x, past=None, **kw):
        a, kv = self.attention(x, past, **kw)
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

    def forward(self, x, past=None, pos=None, last=None):
        """Returns (logits, presents). No pos/last: plain full forward (training).
        last [1] (prefill): index of the last real token of the right-padded input; only its
        logits are returned. pos [1] (decode): absolute position of the single input token."""
        positions = pos if pos is not None else torch.arange(x.size(1), device=x.device)
        h = self.embedding(x) + self.position_embedding(positions)
        presents = []
        for i, blk in enumerate(self.blocks):
            h, kv = blk(h, None if past is None else past[i], pos=pos, last=last)
            presents.append(kv)
        if last is not None:
            h = h.index_select(1, last)
        return self.linear(h), presents



class PDWrap(nn.Module):
    """ONNX wrapper for v4/v5. prefill: (input_ids[1,P], last_idx[1]) -> (logits, cache...)
    decode: (input_ids[1,1], pos[1], cache...) -> (logits, cache'...). Cache is flat per layer."""

    def __init__(self, model, decode):
        super().__init__()
        self.m, self.decode = model, decode

    def forward(self, ids, idx, *flat):
        if self.decode:
            past = [(flat[2 * i], flat[2 * i + 1]) for i in range(self.m.num_layers)]
            logits, pres = self.m(ids, past, pos=idx)
        else:
            logits, pres = self.m(ids, last=idx)
        return (logits, *[t for kv in pres for t in kv])


def torch_fns(model):
    def prefill(ids, last):
        logits, pres = model(ids, last=last)
        return logits, [t for kv in pres for t in kv]

    def decode(tok, pos, cache):
        logits, pres = model(tok, list(zip(cache[0::2], cache[1::2])), pos=pos)
        return logits, [t for kv in pres for t in kv]
    return prefill, decode


def run_pd(prefill, decode, ids, n_new, eos=None):
    """Greedy generation host loop shared by torch and onnxruntime. Static shapes only:
    the prompt is right-padded to P; the cache is a constant-size state that is simply replaced."""
    P, n, dev = MAX_TOKEN_LEN, ids.size(1), ids.device
    logits, cache = prefill(F.pad(ids, (0, P - n)), torch.tensor([n - 1], device=dev))
    out = []
    for pos in range(n, min(n + n_new, P)):
        tok = logits.reshape(-1).argmax().view(1, 1)
        out.append(tok.item())
        if tok.item() == eos:
            break
        logits, pres = decode(tok, torch.tensor([pos], device=dev), cache)
        cache = pres
    return out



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
    out = run_pd(*torch_fns(model), ids, max_new_tokens, tokenizer.eos_token_id)
    ids = torch.cat([ids, torch.tensor([out], device=DEVICE)], dim=1)
    return tokenizer.decode(ids[0].tolist(), skip_special_tokens=True)



def export_pd(model):
    import onnxruntime as ort
    model = model.cpu().eval()
    P, L, H, D = model.max_seq_len, model.num_layers, model.num_heads, model.head_dim
    shapes = [(1, H, D, D), (1, H, 1, D)]
    cin = [f"past_{n}_{i}" for i in range(L) for n in "sz"]
    cout = [f"present_{n}_{i}" for i in range(L) for n in "sz"]
    cache = [torch.zeros(s) for _ in range(L) for s in shapes]
    torch.onnx.export(PDWrap(model, False), (torch.randint(0, 1000, (1, P)), torch.tensor([7])), PREFILL,
                      input_names=["input_ids", "last_idx"], output_names=["logits"] + cout,
                      opset_version=17, dynamo=False)
    torch.onnx.export(PDWrap(model, True), (torch.zeros(1, 1, dtype=torch.long), torch.tensor([7]), *cache), DECODE,
                      input_names=["input_ids", "pos"] + cin, output_names=["logits"] + cout,
                      opset_version=17, dynamo=False)

    sp = ort.InferenceSession(PREFILL, providers=["CPUExecutionProvider"])
    sd = ort.InferenceSession(DECODE, providers=["CPUExecutionProvider"])
    T = lambda a: torch.from_numpy(np.array(a))

    def o_prefill(ids, last):
        o = sp.run(None, {"input_ids": ids.numpy(), "last_idx": last.numpy()})
        return T(o[0]), [T(x) for x in o[1:]]

    def o_decode(tok, pos, cache):
        o = sd.run(None, {"input_ids": tok.numpy(), "pos": pos.numpy(),
                          **{n: c.numpy() for n, c in zip(cin, cache)}})
        return T(o[0]), [T(x) for x in o[1:]]

    # greedy tokens: full-recompute reference == torch prefill/decode == onnxruntime prefill/decode
    ids, N = torch.randint(0, 1000, (1, 12)), 10
    with torch.no_grad():
        ref = ids
        for _ in range(N):
            ref = torch.cat([ref, model(ref)[0][:, -1].argmax(-1, keepdim=True)], dim=1)
        t_tok = run_pd(*torch_fns(model), ids, N)
        o_tok = run_pd(o_prefill, o_decode, ids, N)
    assert ref[0, 12:].tolist() == t_tok == o_tok, (ref[0, 12:].tolist(), t_tok, o_tok)
    print(f"saved {PREFILL} + {DECODE}  (greedy tokens match reference and onnxruntime)")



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
    export_pd(model)


if __name__ == "__main__":
    main()
