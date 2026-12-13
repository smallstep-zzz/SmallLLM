"""SmallLLM 3: moe.  실행: python small_llm3_*.py [--samples N]
+ MoE: FFN을 전문가 4개 중 top-2 라우팅 구조로 교체 (dense dispatch로 그래프는 정적).
KV-cache는 v2와 동일.
"""
import argparse  # 명령행 인자(--samples) 처리
import math  # 어텐션 점수 스케일링(sqrt)에 사용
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



class MoEFeedForward(nn.Module):
    """Mixture-of-Experts FFN: 토큰마다 router가 전문가(expert) 중 top-k개를 고르고,
    선택된 전문가 출력을 softmax 가중치로 합친다.

    Dense dispatch: 모든 전문가를 항상 계산하고, 선택되지 않은 전문가의 가중치를 0으로 둔다.
    그래서 그래프가 정적(static)이다. 선택된 토큰만 모으는 gather/scatter 방식은
    shape가 입력에 따라 변하는 동적 연산이라 NPU 컴파일러가 잘 처리하지 못한다."""

    def __init__(self, embedding_dim, hidden_dim, num_experts=4, top_k=2):
        super().__init__()
        self.top_k = top_k
        self.router = nn.Linear(embedding_dim, num_experts)    # 토큰 -> 전문가별 점수
        self.experts = nn.ModuleList(
            [FeedForward(embedding_dim, hidden_dim) for _ in range(num_experts)])

    def forward(self, x):
        # 전문가별 점수 중 상위 top_k개의 점수(topv)와 전문가 번호(topi)를 고른다. [B,T,top_k]
        topv, topi = self.router(x).topk(self.top_k, dim=-1)
        # gate[B,T,num_experts]: 선택된 전문가 자리에만 softmax 가중치, 나머지는 0
        gate = torch.zeros(*x.shape[:-1], len(self.experts), dtype=x.dtype, device=x.device)
        gate = gate.scatter(-1, topi, topv.softmax(-1))
        # 모든 전문가 출력을 gate 가중치로 합산 (가중치 0인 전문가는 결과에 영향 없음)
        return sum(gate[..., e:e + 1] * ex(x) for e, ex in enumerate(self.experts))



class KVAttention(nn.Module):
    """KV-cache를 지원하는 인과적 어텐션. 이 레이어의 (K, V) 캐시를 입력으로 받고 갱신해 돌려준다.
    nn.MultiheadAttention 대신 직접 구현해서 K, V를 밖으로 꺼낼 수 있게 했다."""

    def __init__(self, embedding_dim, num_heads):
        super().__init__()
        self.h, self.d = num_heads, embedding_dim // num_heads   # 헤드 수, 헤드당 차원
        self.qkv = nn.Linear(embedding_dim, 3 * embedding_dim)   # Q, K, V를 한 번에 투영
        self.out = nn.Linear(embedding_dim, embedding_dim)       # 헤드 합친 뒤 출력 투영

    def forward(self, x, past=None):
        B, T, E = x.shape
        # [B,T,3E] -> Q,K,V 각각 [B,T,E] -> 헤드로 쪼개 [B,H,T,D]
        q, k, v = (t.view(B, T, self.h, self.d).transpose(1, 2)
                   for t in self.qkv(x).chunk(3, dim=-1))
        if past is not None:
            # 과거 토큰들의 K, V 뒤에 새 토큰의 K, V를 이어붙인다 -> [B,H,P+T,D]
            k = torch.cat([past[0], k], dim=2)
            v = torch.cat([past[1], v], dim=2)
        S = k.size(2)   # 전체 키 개수 (과거 + 현재)
        # i번째 쿼리의 절대 위치는 S-T+i 이고, 자기보다 앞/같은 위치의 키(j <= S-T+i)만 볼 수 있다.
        qi = torch.arange(T, device=x.device).unsqueeze(1) + (S - T)
        kj = torch.arange(S, device=x.device).unsqueeze(0)
        scores = q @ k.transpose(-1, -2) / math.sqrt(self.d)   # 어텐션 점수 [B,H,T,S]
        scores = scores.masked_fill(kj > qi, -1e9)  # 미래 위치 가리기. -inf 대신 유한값: NPU/fp16에 안전
        y = (scores.softmax(-1) @ v).transpose(1, 2).reshape(B, T, E)   # 가중합 후 헤드 합치기
        return self.out(y), (k, v)   # 출력과 (확장된) 캐시



class KVBlock(nn.Module):
    """Post-norm 블록(어텐션 -> FFN). 어텐션 캐시를 그대로 위/아래로 전달한다."""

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
    """KV-cache를 지원하는 SmallLLM. forward가 (logits, 레이어별 캐시 목록)을 돌려준다."""

    def __init__(self, vocab_size, embedding_dim=128, hidden_dim=256,
                 num_heads=4, num_layers=4, max_seq_len=128):
        super().__init__()
        self.max_seq_len, self.num_layers = max_seq_len, num_layers
        self.num_heads, self.head_dim = num_heads, embedding_dim // num_heads   # ONNX 캐시 shape 계산용
        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        self.position_embedding = nn.Embedding(max_seq_len, embedding_dim)
        self.blocks = nn.ModuleList(
            [KVBlock(embedding_dim, hidden_dim, num_heads) for _ in range(num_layers)])
        self.linear = nn.Linear(embedding_dim, vocab_size)

    def forward(self, x, past=None):
        """past: 레이어별 (k, v) 목록 또는 None. 반환: (logits, presents)."""
        # 캐시가 있으면 새 토큰의 절대 위치는 (과거 길이)부터 시작한다
        offset = 0 if past is None else past[0][0].size(2)
        positions = torch.arange(x.size(1), device=x.device) + offset
        h = self.embedding(x) + self.position_embedding(positions)
        presents = []
        for i, blk in enumerate(self.blocks):
            h, kv = blk(h, None if past is None else past[i])
            presents.append(kv)
        return self.linear(h), presents



class FlatKV(nn.Module):
    """ONNX 래퍼: 캐시 (k, v) 쌍 목록을 평평한 텐서 인자로 바꾼다.
    (input_ids, past_k_0, past_v_0, ...) -> (logits, present_k_0, present_v_0, ...)"""

    def __init__(self, model):
        super().__init__()
        self.m = model

    def forward(self, ids, *flat):
        past = [(flat[2 * i], flat[2 * i + 1]) for i in range(self.m.num_layers)]
        logits, pres = self.m(ids, past)
        return (logits, *[t for kv in pres for t in kv])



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
            # KV-cache 모델은 (logits, presents)를 돌려주므로 logits만 사용한다
            if isinstance(output, tuple):
                output = output[0]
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
    """KV-cache를 쓴 greedy 생성: 프롬프트는 한 번에(prefill) 처리하고, 이후엔 새 토큰 1개씩만 계산한다."""
    model.eval()
    ids = torch.tensor([tokenizer.encode(prompt, add_special_tokens=False)],
                       dtype=torch.long, device=DEVICE)[:, -model.max_seq_len:]
    # 절대 위치 임베딩은 max_seq_len까지만 있어서 캐시를 밀어낼(슬라이딩) 수 없다 -> max_seq_len에서 멈춘다
    logits, past = model(ids)
    for _ in range(min(max_new_tokens, model.max_seq_len - ids.size(1))):
        nxt = logits[:, -1].argmax(-1, keepdim=True)
        ids = torch.cat([ids, nxt], dim=1)
        if nxt.item() == tokenizer.eos_token_id:
            break
        logits, past = model(nxt, past)   # 새 토큰 1개 + 캐시만 넣는다
    return tokenizer.decode(ids[0].tolist(), skip_special_tokens=True)



def export_onnx(model, path):
    """캐시 입출력을 가진 ONNX로 내보내고, 빈 캐시로 onnxruntime 결과를 PyTorch와 비교한다."""
    import onnxruntime as ort
    model = model.cpu().eval()
    L, H, D = model.num_layers, model.num_heads, model.head_dim
    # 입력: input_ids + 레이어별 past_k/past_v, 출력: logits + 레이어별 present_k/present_v
    names_in = ["input_ids"] + [f"past_{kv}_{i}" for i in range(L) for kv in "kv"]
    names_out = ["logits"] + [f"present_{kv}_{i}" for i in range(L) for kv in "kv"]
    # 가변 축: 입력 길이(seq), 과거 길이(past_len), 합쳐진 길이(total_len)
    axes = {"input_ids": {1: "seq"}, "logits": {1: "seq"}}
    axes.update({n: {2: "past_len"} for n in names_in[1:]})
    axes.update({n: {2: "total_len"} for n in names_out[1:]})
    # 더미 past 길이를 0이 아닌 4로 둔다: 0이면 trace가 cat을 특수 처리해 버릴 수 있다
    args = (torch.randint(0, 1000, (1, 8)), *[torch.zeros(1, H, 4, D) for _ in range(2 * L)])
    torch.onnx.export(FlatKV(model), args, path, input_names=names_in, output_names=names_out,
                      dynamic_axes=axes, opset_version=17, dynamo=False)

    # trace 때와 다른 길이(12)와 빈 캐시(길이 0)로 PyTorch와 onnxruntime 출력을 비교한다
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
    model = SmallLLMKV(**kw).to(DEVICE)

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
# - 학습 Loss 3.2123 (재학습 결과). 2번 3.2487 대비 -0.036
# - 학습 시간 약 16분 1초 (961초, 다른 GPU 작업과 겹침). 처음 학습 때는 파일 시간 기준 약 42분이 걸렸다.
# - ONNX: small_llm3_moe.onnx 57,126,703 B (MoE 전문가가 4개라 2번보다 약 3MB 큼). 최대 절대 오차 6.68e-06
