"""SmallLLM 1: default.  실행: python small_llm1_*.py [--samples N]
기본 모델: nn.MultiheadAttention, 매 스텝 전체 재계산(KV-cache 없음).
ONNX: 입력 input_ids [1,128] 정적 shape (짧은 프롬프트는 오른쪽 padding, causal mask 덕분에 결과 동일).
"""
import argparse  # 명령행 인자(--samples) 처리
from pathlib import Path  # 파일 이름으로부터 ONNX 출력 이름을 만들 때 사용

import numpy as np  # onnxruntime 입출력(numpy 배열) 변환 및 오차 비교
import torch
import torch.nn as nn
from datasets import load_dataset  # HuggingFace 데이터셋(스트리밍) 로드
from transformers import AutoTokenizer  # GPT-2 토크나이저

# GPU가 있으면 GPU, 없으면 CPU에서 학습/생성한다.
DEVICE = torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu")
# 학습 샘플의 최대 토큰 길이 = 모델의 최대 문맥 길이 = 정적 ONNX 입력 길이.
MAX_TOKEN_LEN = 128
# ONNX 출력 파일 이름: 이 .py 파일 이름에서 확장자만 .onnx로 바꾼 것 (현재 디렉터리에 저장).
OUT = Path(__file__).with_suffix(".onnx").name



class CausalSelfAttention(nn.Module):
    """인과적(causal) 셀프 어텐션: 각 토큰은 자기 자신과 앞쪽 토큰만 볼 수 있다."""

    def __init__(self, embedding_dim, num_heads):
        super().__init__()
        # PyTorch 기본 멀티헤드 어텐션 (batch_first: 입력 모양 [배치, 길이, 차원])
        self.attention = nn.MultiheadAttention(embed_dim=embedding_dim,
                                               num_heads=num_heads,
                                               batch_first=True)

    def forward(self, x):
        seq_len = x.size(1)
        # 윗삼각(대각선 제외)이 True인 마스크: True인 위치(미래 토큰)는 어텐션에서 가려진다
        mask = torch.triu(
            torch.ones(seq_len, seq_len, device=x.device, dtype=torch.bool), diagonal=1)
        # need_weights=False: 어텐션 가중치를 반환하지 않아 더 빠르고 ONNX 변환도 단순하다
        output, _ = self.attention(x, x, x, attn_mask=mask, need_weights=False)
        return output


class FeedForward(nn.Module):
    """위치별 피드포워드 신경망: Linear(E->H) -> ReLU -> Linear(H->E).
    토큰마다 독립적으로 적용되며(토큰 간 정보 교환 없음) 비선형 변환 용량을 담당한다."""

    def __init__(self, embedding_dim, hidden_dim):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(embedding_dim, hidden_dim),   # 차원 확장
            nn.ReLU(),                              # 비선형 활성화
            nn.Linear(hidden_dim, embedding_dim))   # 원래 차원으로 복귀

    def forward(self, x):
        return self.layers(x)


class TransformerBlock(nn.Module):
    """Post-norm 트랜스포머 블록: 잔차 연결 후 LayerNorm. (어텐션 -> FFN 순서)"""

    def __init__(self, embedding_dim, hidden_dim, num_heads):
        super().__init__()
        self.attention = CausalSelfAttention(embedding_dim, num_heads)
        self.ffn = FeedForward(embedding_dim, hidden_dim)
        self.norm1 = nn.LayerNorm(embedding_dim)
        self.norm2 = nn.LayerNorm(embedding_dim)

    def forward(self, x):
        x = self.norm1(x + self.attention(x))   # 어텐션 + 잔차 -> 정규화
        x = self.norm2(x + self.ffn(x))         # FFN + 잔차 -> 정규화
        return x


class SmallLLM(nn.Module):
    """토큰 임베딩 + 학습형 위치 임베딩 -> 트랜스포머 블록 N개 -> vocab 크기의 logits."""

    def __init__(self, vocab_size, embedding_dim=128, hidden_dim=256,
                 num_heads=4, num_layers=4, max_seq_len=128):
        super().__init__()
        self.max_seq_len = max_seq_len
        self.embedding = nn.Embedding(vocab_size, embedding_dim)            # 토큰 -> 벡터
        self.position_embedding = nn.Embedding(max_seq_len, embedding_dim)  # 위치 -> 벡터 (학습)
        self.blocks = nn.Sequential(*[
            TransformerBlock(embedding_dim, hidden_dim, num_heads)
            for _ in range(num_layers)])
        self.linear = nn.Linear(embedding_dim, vocab_size)                  # LM head

    def forward(self, x):
        # x: 토큰 id [B, T] -> 위치 0..T-1 을 만들어 토큰/위치 임베딩을 더한다
        positions = torch.arange(x.size(1), device=x.device)
        x = self.embedding(x) + self.position_embedding(positions)
        return self.linear(self.blocks(x))   # logits [B, T, vocab]



# ------------------------------------------------------------ 학습 / 생성
def train(model, optimizer, criterion, data, epochs):
    """배치 크기 1로 한 샘플씩 next-token 예측 학습을 한다. 1 epoch 평균 loss를 출력한다."""
    model.train()
    for epoch in range(epochs):
        total_loss, steps = 0.0, 0
        for sample in data:
            # 토큰 길이를 MAX_TOKEN_LEN+1로 자른다 (입력 128개 + 정답 128개를 한 칸씩 어긋나게 만들기 위해)
            tokens = torch.tensor(sample["input_ids"][:MAX_TOKEN_LEN + 1],
                                  dtype=torch.long, device=DEVICE)
            if tokens.numel() < 2:   # 입력/정답을 만들 수 없는 너무 짧은 샘플은 건너뛴다
                continue
            # 입력은 마지막 토큰을 뺀 것, 정답은 첫 토큰을 뺀 것 (다음 토큰 예측). 모양 [1, T]
            x, target = tokens[:-1].unsqueeze(0), tokens[1:].unsqueeze(0)
            optimizer.zero_grad()
            output = model(x)
            # logits [1,T,vocab] 와 정답 [1,T] 를 펼쳐서 cross-entropy 계산
            loss = criterion(output.reshape(-1, output.size(-1)), target.reshape(-1))
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            steps += 1
            if steps % 1000 == 0:   # 진행 상황 출력
                print(f"  step {steps}, avg loss {total_loss / steps:.4f}", flush=True)
        if steps == 0:
            raise RuntimeError("학습 데이터가 없습니다.")
        print(f"Epoch {epoch + 1}/{epochs}, Loss: {total_loss / steps:.4f}")



@torch.no_grad()
def generate(model, tokenizer, prompt, max_new_tokens=100):
    """Greedy 생성. KV-cache가 없으므로 매 스텝 전체 시퀀스를 다시 계산한다."""
    model.eval()
    ids = torch.tensor([tokenizer.encode(prompt, add_special_tokens=False)],
                       dtype=torch.long, device=DEVICE)[:, -model.max_seq_len:]
    for _ in range(max_new_tokens):
        # 마지막 max_seq_len개 토큰만 넣고 마지막 위치의 logits에서 argmax (가장 확률 높은 토큰)
        nxt = model(ids[:, -model.max_seq_len:])[:, -1].argmax(-1, keepdim=True)
        ids = torch.cat([ids, nxt], dim=1)
        if nxt.item() == tokenizer.eos_token_id:   # 문장 종료 토큰이면 중단
            break
    return tokenizer.decode(ids[0].tolist(), skip_special_tokens=True)



def export_onnx(model, path):
    """모델을 ONNX로 내보내고, onnxruntime 결과가 PyTorch와 같은지 검증한다."""
    import onnxruntime as ort
    model = model.cpu().eval()
    ids = torch.randint(0, 1000, (1, model.max_seq_len))
    # shortcut: nn.MultiheadAttention은 trace 시점의 시퀀스 길이를 reshape에 고정시켜 버린다.
    # 그래서 가변 길이 대신 정적 [1, max_seq_len]로 내보낸다. 짧은 프롬프트는 오른쪽에
    # padding하면 되고, causal mask 덕분에 앞쪽 위치의 결과는 padding의 영향을 받지 않는다.
    torch.onnx.export(model, (ids,), path, input_names=["input_ids"], output_names=["logits"],
                      opset_version=17, dynamo=False)
    # trace에 쓴 입력과 다른 값으로 PyTorch / onnxruntime 출력을 비교한다
    ids = torch.randint(0, 1000, (1, model.max_seq_len))
    with torch.no_grad():
        ref = model(ids)
    got = ort.InferenceSession(path, providers=["CPUExecutionProvider"]).run(
        ["logits"], {"input_ids": ids.numpy()})[0]
    err = float(np.abs(got - ref.numpy()).max())
    assert err < 1e-3, f"ONNX mismatch, max abs diff {err}"
    print(f"saved {path}  (onnxruntime max abs diff {err:.2e})")



def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", type=int, default=30_000)   # 학습에 쓸 샘플 수 (스모크 테스트는 작게)
    a = ap.parse_args()

    # 토크나이저와 TinyStories 데이터셋 준비: 스트리밍 + 셔플 후 samples개만 사용
    tokenizer = AutoTokenizer.from_pretrained("gpt2")
    dataset = (load_dataset("roneneldan/TinyStories", split="train", streaming=True)
               .shuffle(seed=42, buffer_size=10_000).take(a.samples))
    tokenized = dataset.map(lambda ex: tokenizer(ex["text"], truncation=False,
                                                 add_special_tokens=False))

    # 모델 하이퍼파라미터 (작은 모델: 임베딩 128, 4 layer)
    kw = dict(vocab_size=len(tokenizer), embedding_dim=128, hidden_dim=256,
              num_heads=4, num_layers=4, max_seq_len=MAX_TOKEN_LEN)
    model = SmallLLM(**kw).to(DEVICE)

    # 1 epoch 학습 -> 샘플 문장 생성 -> ONNX 내보내기(+ 검증)
    train(model, torch.optim.Adam(model.parameters(), lr=0.001),
          nn.CrossEntropyLoss(), tokenized, epochs=1)
    print(generate(model, tokenizer, "John and Sarah were playing together in", MAX_TOKEN_LEN))
    export_onnx(model, OUT)


if __name__ == "__main__":
    main()


# ===== 실험 결과 =====
# 조건: TinyStories 30,000샘플, 1 epoch, 배치 1, Adam lr 0.001, RTX 4060 Laptop(CUDA). 시드를 고정하지 않아 같은 코드도
# 실행마다 Loss가 달라지고, 각 버전을 1번씩만 돌렸으므로 약 0.05 이하의 차이는 잡음일 수 있다.
# - 학습 Loss 3.2644 (재학습 결과. 처음 학습한 값은 로그가 잘려 남아 있지 않다)
# - 학습 시간 약 12분 45초 (765초). 재학습 중 다른 GPU 작업이 겹쳐 실제보다 길 수 있다.
# - ONNX: small_llm1_default.onnx 54,248,151 B. onnxruntime과의 최대 절대 오차 1.14e-05
# - 생성 예: "John and Sarah were playing together in the park. They had a big, red ball, and a big dog named Max..."
#   (같은 문장이 반복되는 것은 greedy 생성과 1 epoch 학습의 특성)
