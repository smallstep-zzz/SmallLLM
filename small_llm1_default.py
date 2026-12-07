"""SmallLLM 1: default.  python small_llm1_*.py [--samples N]
Baseline: nn.MultiheadAttention, full recompute every step.
ONNX: static input_ids [1,128] (right-pad the prompt; the causal mask keeps it exact).
"""
import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from datasets import load_dataset
from transformers import AutoTokenizer

DEVICE = torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu")
MAX_TOKEN_LEN = 128
OUT = Path(__file__).with_suffix(".onnx").name  # written to the current directory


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
    for _ in range(max_new_tokens):
        nxt = model(ids[:, -model.max_seq_len:])[:, -1].argmax(-1, keepdim=True)
        ids = torch.cat([ids, nxt], dim=1)
        if nxt.item() == tokenizer.eos_token_id:
            break
    return tokenizer.decode(ids[0].tolist(), skip_special_tokens=True)


def export_onnx(model, path):
    import onnxruntime as ort
    model = model.cpu().eval()
    ids = torch.randint(0, 1000, (1, model.max_seq_len))
    # shortcut: nn.MultiheadAttention bakes the traced seq len into its reshapes, so this is
    # exported static [1, max_seq_len]; right-pad input (causal mask keeps it exact).
    torch.onnx.export(model, (ids,), path, input_names=["input_ids"], output_names=["logits"],
                      opset_version=17, dynamo=False)
    ids = torch.randint(0, 1000, (1, model.max_seq_len))  # different values than traced
    with torch.no_grad():
        ref = model(ids)
    got = ort.InferenceSession(path, providers=["CPUExecutionProvider"]).run(
        ["logits"], {"input_ids": ids.numpy()})[0]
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
    model = SmallLLM(**kw).to(DEVICE)

    train(model, torch.optim.Adam(model.parameters(), lr=0.001),
          nn.CrossEntropyLoss(), tokenized, epochs=1)
    print(generate(model, tokenizer, "John and Sarah were playing together in", MAX_TOKEN_LEN))
    export_onnx(model, OUT)


if __name__ == "__main__":
    main()
