"""SmallLLM 12: calculator.  실행: python small_llm12_calculator.py [--samples N]
+ 계산기 모듈 (v10 위에). 계산기는 11번의 5층 Dense를 Dust 섭동만으로 학습한 것: (a,b) -> (a+b, a-b, a*b).

데이터 흐름:
  임베딩 -> 블록1 -+-> 블록2 -> 블록3 -+
                   +-> 계산기 ---------+-> concat -> Linear -> (residual) -> 블록4 -> 출력

학습 순서:
  1) 계산기를 먼저 Dust로 학습한다 (역전파 없음).
  2) 계산기 가중치를 고정(freeze)하고, LLM은 10번처럼 역전파로 학습한다.
     계산기는 미분 가능하므로 기울기가 계산기를 '통과'해 입력 투영 Linear까지 전달된다.
계산기는 토큰 위치별 연산이라 캐시가 늘지 않는다 (어텐션 상태는 10번과 같은 12쌍).
"""
import argparse  # 명령행 인자(--samples) 처리
from pathlib import Path  # 파일 이름으로부터 ONNX 출력 이름을 만들 때 사용

import numpy as np  # onnxruntime 입출력(numpy 배열) 변환 및 오차 비교
import torch
import torch.nn as nn
import torch.nn.functional as F  # pad, elu, silu 같은 함수형 연산
from datasets import load_dataset  # HuggingFace 데이터셋(스트리밍) 로드
from transformers import AutoTokenizer  # GPT-2 토크나이저

# GPU가 있으면 GPU, 없으면 CPU에서 학습/생성한다.
DEVICE = torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu")
# 학습 샘플의 최대 토큰 길이 = 모델의 최대 문맥 길이 = 정적 ONNX 입력 길이.
MAX_TOKEN_LEN = 128
# prefill 그래프 / decode 그래프 ONNX 출력 파일 이름 (현재 디렉터리에 저장).
PREFILL, DECODE = "small_llm12_calculator_prefill.onnx", "small_llm12_calculator_decode.onnx"



class RMSNorm(nn.Module):
    """RMSNorm: 평균을 빼지 않고 제곱평균제곱근(RMS)으로만 나눈다 (LayerNorm보다 연산이 단순)."""

    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.eps, self.weight = eps, nn.Parameter(torch.ones(dim))   # 학습되는 채널별 배율

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight



def rope(x, positions, base=10000.0):
    """Rotate-half 방식 RoPE(회전 위치 인코딩). 벡터를 반으로 나눠 위치에 비례한 각도로 회전시킨다.
    x: [B,H,T,D]. positions: [T] (학습/prefill) 또는 [1] (decode)."""
    D = x.size(-1)
    # 위치 * 주파수 = 회전 각도 [T, D/2]. 차원 쌍마다 주파수가 다르다(앞쪽 빠름 ~ 뒤쪽 느림)
    ang = positions.float().unsqueeze(-1) * (1.0 / base ** (torch.arange(0, D, 2, device=x.device).float() / D))
    cos, sin = torch.cat([ang.cos()] * 2, -1), torch.cat([ang.sin()] * 2, -1)  # [T, D]
    # 회전: x*cos + rotate_half(x)*sin, rotate_half([x1,x2]) = [-x2, x1]
    return x * cos + torch.cat([-x[..., D // 2:], x[..., :D // 2]], -1) * sin



class FeedForward(nn.Module):
    """SwiGLU FFN: w2( silu(w1 x) * w3 x ). 게이트(w3)와 SiLU 활성화를 곱하는 구조."""

    def __init__(self, embedding_dim, hidden_dim):
        super().__init__()
        self.w1 = nn.Linear(embedding_dim, hidden_dim, bias=False)   # SiLU를 거치는 가지
        self.w3 = nn.Linear(embedding_dim, hidden_dim, bias=False)   # 게이트 가지
        self.w2 = nn.Linear(hidden_dim, embedding_dim, bias=False)   # 출력 투영

    def forward(self, x):
        return self.w2(F.silu(self.w1(x)) * self.w3(x))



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



class LinearAttention(nn.Module):
    """인과적 선형 어텐션(phi(x)=elu(x)+1) + GQA: 쿼리 헤드 num_heads개가 K/V 헤드 num_kv_heads개를 공유한다.
    캐시는 레이어마다 크기가 일정한 상태 (S[Hkv,D,D], z[Hkv,1,D])이다."""

    def __init__(self, embedding_dim, num_heads, num_kv_heads):
        super().__init__()
        self.h, self.hk, self.d = num_heads, num_kv_heads, embedding_dim // num_heads
        # 한 번의 Linear로 Q(h개) + K(hk개) + V(hk개) 헤드를 모두 만든다
        self.qkv = nn.Linear(embedding_dim, (num_heads + 2 * num_kv_heads) * self.d)
        self.out = nn.Linear(embedding_dim, embedding_dim)

    def rep(self, t):  # [B,hk,S,D] -> [B,h,S,D]: K/V 헤드 하나가 h // hk 개의 쿼리 헤드를 담당하도록 복제
        B, _, S, D = t.shape
        return t[:, :, None].expand(B, self.hk, self.h // self.hk, S, D).reshape(B, self.h, S, D)

    def forward(self, x, past=None, pos=None, last=None, positions=None):
        B, T, E = x.shape
        q, k, v = self.qkv(x).split([self.h * self.d, self.hk * self.d, self.hk * self.d], dim=-1)
        q = q.view(B, T, self.h, self.d).transpose(1, 2)
        k = k.view(B, T, self.hk, self.d).transpose(1, 2)
        v = v.view(B, T, self.hk, self.d).transpose(1, 2)
        q, k = F.elu(q) + 1, F.elu(k) + 1
        # RoFormer 방식: 분자에는 회전시킨 phi(q), phi(k)를, 분모(정규화)에는 회전시키지 않은 값을 쓴다
        qr, kr = rope(q, positions), rope(k, positions)
        if pos is not None:  # decode (T=1)
            S1 = past[0] + kr.transpose(-1, -2) @ v   # 분자 상태: 회전된 키로 누적
            z1 = past[1] + k                          # 분모 상태: 회전 없는 키로 누적
            y = (qr @ self.rep(S1)) / (q @ self.rep(z1).transpose(-1, -2) + 1e-6)
            return self.out(y.transpose(1, 2).reshape(B, T, E)), (S1, z1)
        # 전체(학습/prefill): 분자/분모를 각각 하삼각 마스크로 계산한다 (분자는 음수가 될 수 있다)
        mask = torch.ones(T, T, device=x.device).tril()
        num = ((qr @ self.rep(kr).transpose(-1, -2)) * mask) @ self.rep(v)
        den = ((q @ self.rep(k).transpose(-1, -2)) * mask).sum(-1, keepdim=True)
        y = num / (den + 1e-6)
        state = None
        if last is not None:  # prefill: padding 제외 토큰들로 최종 상태
            w = (torch.arange(T, device=x.device) <= last).to(x.dtype).view(1, 1, T, 1)
            state = ((kr * w).transpose(-1, -2) @ v, (k * w).sum(2, keepdim=True))
        return self.out(y.transpose(1, 2).reshape(B, T, E)), state



class KVBlock(nn.Module):
    """어텐션 3층 -> MLP 3층. 서브레이어마다 자기 RMSNorm을 쓰고 residual로 더한다."""

    def __init__(self, embedding_dim, hidden_dim, num_heads, num_kv_heads, depth=3):
        super().__init__()
        self.attentions = nn.ModuleList(
            [LinearAttention(embedding_dim, num_heads, num_kv_heads) for _ in range(depth)])
        self.ffns = nn.ModuleList(
            [MoEFeedForward(embedding_dim, hidden_dim) for _ in range(depth)])
        self.attn_norms = nn.ModuleList([RMSNorm(embedding_dim) for _ in range(depth)])
        self.ffn_norms = nn.ModuleList([RMSNorm(embedding_dim) for _ in range(depth)])

    def forward(self, x, past=None, **kw):
        """past: 이 블록의 어텐션 층별 상태 목록(길이 depth) 또는 None. 반환: (x, 상태 목록)."""
        caches = []
        for i, (norm, attn) in enumerate(zip(self.attn_norms, self.attentions)):
            a, kv = attn(norm(x), None if past is None else past[i], **kw)
            x = x + a                   # residual 연결
            caches.append(kv)           # 어텐션 층마다 상태가 따로 있다
        for norm, ffn in zip(self.ffn_norms, self.ffns):
            x = x + ffn(norm(x))        # residual 연결
        return x, caches


# ------------------------------------------------------------ 계산기 (11번과 같은 코드)
CALC_PAIRS = 32   # 토큰 하나가 계산기에 넣는 (a, b) 쌍의 수 -> 출력 32 * 3 = 96
BATCH, K, SIGMA = 256, 256, 0.02    # 배치 크기, 층당 섭동 횟수, 노이즈 크기
LR, MOMENTUM = 0.05, 0.9            # Dust와 역전파가 똑같이 쓰는 SGD 설정


class Dense5(nn.Module):
    """Linear 5개: 2 -> 64 -> 64 -> 64 -> 64 -> 3. 가운데 3층은 residual 연결."""

    def __init__(self, width=64):
        super().__init__()
        sizes = [2, width, width, width, width, 3]
        self.layers = nn.ModuleList([nn.Linear(i, o) for i, o in zip(sizes[:-1], sizes[1:])])

    def activate(self, i, h, z):
        """i번 층의 Linear 출력 z를 그 층의 최종 출력으로 만든다 (h: 그 층의 입력)."""
        if i == len(self.layers) - 1:   # 마지막 층은 활성화 없이 그대로 출력
            return z
        a = F.silu(z)
        return h + a if i > 0 else a    # 첫 층은 폭이 달라 residual을 못 쓴다

    def forward_from(self, i, h, z):
        """i번 층의 Linear 출력 z부터 끝까지 계산한다. 섭동한 z를 넣어 볼 때 사용."""
        h = self.activate(i, h, z)
        for j in range(i + 1, len(self.layers)):
            h = self.activate(j, h, self.layers[j](h))
        return h

    def forward(self, x):
        return self.forward_from(0, x, self.layers[0](x))


def make_batch(n, generator):
    """(입력 [n,2], 정답 [n,3]). 정답은 a+b, a-b, a*b."""
    x = torch.rand(n, 2, generator=generator, device=DEVICE) * 2 - 1
    a, b = x[:, :1], x[:, 1:]
    return x, torch.cat([a + b, a - b, a * b], dim=1)


def sample_loss(pred, y):
    """샘플별 MSE. pred에 섭동 차원 K가 있어도([K,B,3]) 그대로 동작한다."""
    return (pred - y).pow(2).mean(-1)


@torch.no_grad()   # 역전파 그래프를 아예 만들지 않는다
def dust_grads(model, x, y, k=K, sigma=SIGMA):
    """Dust 추정 기울기를 각 파라미터의 .grad에 채운다 (backward 호출 없음)."""
    # 1) 섭동 없는 forward를 한 번 하며 층마다 입력(h)과 Linear 출력(z)을 저장
    hs, zs, h = [], [], x
    for i, layer in enumerate(model.layers):
        z = layer(h)
        hs.append(h)
        zs.append(z)
        h = model.activate(i, h, z)
    # 2) 층을 하나씩 골라 그 층 출력만 K번 섭동하고, 거기서부터 다시 계산
    for i, layer in enumerate(model.layers):
        noise = torch.randn(k, *zs[i].shape, device=x.device)          # [K,B,O] 샘플마다 독립
        loss = sample_loss(model.forward_from(i, hs[i], zs[i] + sigma * noise), y)   # [K,B]
        reward = loss - loss.mean(0)                                   # 평균 대비 loss 증감
        g = (reward.unsqueeze(-1) * noise).sum(0) / ((k - 1) * sigma)  # [B,O] 출력 기울기 추정
        layer.weight.grad = g.T @ hs[i] / len(x)                       # 외적, 배치 평균
        layer.bias.grad = g.mean(0)


def train_calculator(steps=5000):
    """Dense5를 Dust 섭동만으로 학습하고, 계산기로 쓸 만한 정확도인지 확인한다."""
    torch.manual_seed(0)
    calc = Dense5().to(DEVICE)
    data = torch.Generator(DEVICE).manual_seed(1)
    opt = torch.optim.SGD(calc.parameters(), lr=LR, momentum=MOMENTUM)
    for _ in range(steps):
        dust_grads(calc, *make_batch(BATCH, data))
        opt.step()
    x, y = make_batch(4096, torch.Generator(DEVICE).manual_seed(12345))
    with torch.no_grad():
        mse = sample_loss(calc(x), y).mean().item()
    assert mse < 1e-3, f"계산기 학습 실패: test MSE {mse}"
    print(f"calculator trained with Dust: test MSE {mse:.6f}", flush=True)
    return calc


class SmallLLMKV(nn.Module):
    """캐시 = 레이어별 선형 어텐션 상태 (LinearAttention 참고)."""

    def __init__(self, vocab_size, embedding_dim=128, hidden_dim=256,
                 num_heads=4, num_kv_heads=2, num_layers=4, max_seq_len=128, depth=3):
        super().__init__()
        self.max_seq_len, self.depth = max_seq_len, depth
        # num_layers = 캐시를 갖는 어텐션 층의 총수 (ONNX 래퍼와 내보내기가 이 값으로 캐시를 센다)
        self.num_layers = num_layers * depth
        self.num_kv_heads, self.head_dim = num_kv_heads, embedding_dim // num_heads   # ONNX 캐시 shape 계산용
        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        self.blocks = nn.ModuleList(
            [KVBlock(embedding_dim, hidden_dim, num_heads, num_kv_heads, depth) for _ in range(num_layers)])
        # 계산기 경로: 블록1 출력 -> (a,b) 32쌍 -> 계산기 -> 96개 결과 -> 본류와 concat
        self.calc_in_norm = RMSNorm(embedding_dim)
        self.calc_in = nn.Linear(embedding_dim, 2 * CALC_PAIRS)   # 역전파로 학습
        self.calculator = Dense5().requires_grad_(False)          # Dust로 학습한 가중치를 넣고 고정
        self.calc_norm = RMSNorm(3 * CALC_PAIRS)
        self.fuse = nn.Linear(embedding_dim + 3 * CALC_PAIRS, embedding_dim)
        self.final_norm = RMSNorm(embedding_dim)   # pre-norm 구조는 LM head 앞에 최종 정규화가 필요하다
        self.linear = nn.Linear(embedding_dim, vocab_size)

    def merge(self, h, tap):
        """tap(블록1 출력)을 계산기에 통과시켜 본류 h에 합친다."""
        ab = torch.tanh(self.calc_in(self.calc_in_norm(tap)))        # 계산기가 배운 범위 [-1, 1]
        r = self.calculator(ab.unflatten(-1, (CALC_PAIRS, 2)))      # [B,T,32,3]
        r = self.calc_norm(r.flatten(-2))                           # [B,T,96]
        return h + self.fuse(torch.cat([h, r], dim=-1))             # concat -> Linear, residual

    def forward(self, x, past=None, pos=None, last=None):
        """반환: (logits, presents). pos/last가 없으면 일반 전체 forward(학습용).
        last [1] (prefill): 오른쪽 padding된 입력에서 마지막 실제 토큰의 index. 그 위치의 logits만 반환.
        pos [1] (decode): 입력 토큰 1개의 절대 위치."""
        positions = pos if pos is not None else torch.arange(x.size(1), device=x.device)
        h = self.embedding(x)  # RoPE: 위치는 어텐션 안에서 q/k 회전으로 반영되므로 임베딩에 더하지 않는다
        presents = []
        for i, blk in enumerate(self.blocks):
            block_past = None if past is None else past[i * self.depth:(i + 1) * self.depth]
            if i == len(self.blocks) - 1:
                h = self.merge(h, tap)       # 마지막 블록에 들어가기 직전에 계산기 결과를 합친다
            h, caches = blk(h, block_past, pos=pos, last=last, positions=positions)
            if i == 0:
                tap = h                      # 블록1 출력을 계산기 입력으로 따 둔다
            presents.extend(caches)   # 전체 어텐션 층 순서대로 평평하게 쌓는다
        if last is not None:
            h = h.index_select(1, last)   # prefill: 마지막 위치만 선택해 LM head 연산량을 줄인다
        h = self.final_norm(h)
        return self.linear(h), presents



class PDWrap(nn.Module):
    """v4 이후 ONNX 래퍼. 같은 모델로 두 개의 정적 그래프를 만든다.
    prefill: (input_ids[1,P], last_idx[1]) -> (logits, 캐시...)
    decode : (input_ids[1,1], pos[1], 캐시...) -> (logits, 갱신된 캐시...)
    캐시는 레이어별 두 텐서를 평평하게 펼친 목록이다."""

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
    """PyTorch 모델을 prefill/decode 함수 쌍으로 감싼다 (onnxruntime 버전과 같은 호출 형태)."""
    def prefill(ids, last):
        logits, pres = model(ids, last=last)
        return logits, [t for kv in pres for t in kv]

    def decode(tok, pos, cache):
        # 평평한 캐시 목록을 (a, b) 쌍으로 되돌려 모델에 넣는다
        logits, pres = model(tok, list(zip(cache[0::2], cache[1::2])), pos=pos)
        return logits, [t for kv in pres for t in kv]
    return prefill, decode



def run_pd(prefill, decode, ids, n_new, eos=None):
    """PyTorch와 onnxruntime이 함께 쓰는 greedy 생성 호스트 루프. 정적 shape만 사용한다:
    프롬프트는 길이 P로 오른쪽 padding하고, 캐시는 크기가 일정한 상태이고 매 스텝 통째로 교체한다."""
    P, n, dev = MAX_TOKEN_LEN, ids.size(1), ids.device
    # 1) prefill: padding된 프롬프트를 한 번에 처리해 마지막 실제 토큰(n-1)의 logits와 캐시를 얻는다
    logits, cache = prefill(F.pad(ids, (0, P - n)), torch.tensor([n - 1], device=dev))
    out = []
    # 2) decode: 위치 n부터 최대 P-1까지, 토큰 1개씩 생성
    for pos in range(n, min(n + n_new, P)):
        tok = logits.reshape(-1).argmax().view(1, 1)   # 다음 토큰 선택(greedy)
        out.append(tok.item())
        if tok.item() == eos:
            break
        logits, pres = decode(tok, torch.tensor([pos], device=dev), cache)
        # 선형 어텐션: 갱신된 상태가 이전 상태를 그대로 대체한다 (버퍼 쓰기 불필요)
        cache = pres
    return out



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
    """prefill + decode 루프(run_pd)로 greedy 생성한다. ONNX 실행과 같은 경로를 PyTorch로 재현한 것."""
    model.eval()
    ids = torch.tensor([tokenizer.encode(prompt, add_special_tokens=False)],
                       dtype=torch.long, device=DEVICE)[:, -model.max_seq_len:]
    out = run_pd(*torch_fns(model), ids, max_new_tokens, tokenizer.eos_token_id)
    ids = torch.cat([ids, torch.tensor([out], device=DEVICE)], dim=1)
    return tokenizer.decode(ids[0].tolist(), skip_special_tokens=True)



def export_pd(model):
    """prefill / decode 두 개의 정적 ONNX를 내보내고, 세 경로의 생성 토큰이 일치하는지 검증한다."""
    import onnxruntime as ort
    model = model.cpu().eval()
    P, L, H, D = model.max_seq_len, model.num_layers, model.num_kv_heads, model.head_dim
    # 레이어별 캐시 텐서의 shape 목록: 상태 S [1,Hkv,D,D], z [1,Hkv,1,D] (Hkv=K/V 헤드 수)
    shapes = [(1, H, D, D), (1, H, 1, D)]
    cin = [f"past_{n}_{i}" for i in range(L) for n in "sz"]       # decode 입력 이름
    cout = [f"present_{n}_{i}" for i in range(L) for n in "sz"]   # 캐시 출력 이름
    cache = [torch.zeros(s) for _ in range(L) for s in shapes]            # trace용 더미 캐시
    # prefill 그래프: 입력 [1,P] 고정 + 마지막 토큰 index, 출력 logits + 캐시
    torch.onnx.export(PDWrap(model, False), (torch.randint(0, 1000, (1, P)), torch.tensor([7])), PREFILL,
                      input_names=["input_ids", "last_idx"], output_names=["logits"] + cout,
                      opset_version=17, dynamo=False)
    # decode 그래프: 토큰 1개 + 위치 + 캐시 입력, 출력 logits + 새 캐시
    torch.onnx.export(PDWrap(model, True), (torch.zeros(1, 1, dtype=torch.long), torch.tensor([7]), *cache), DECODE,
                      input_names=["input_ids", "pos"] + cin, output_names=["logits"] + cout,
                      opset_version=17, dynamo=False)

    sp = ort.InferenceSession(PREFILL, providers=["CPUExecutionProvider"])
    sd = ort.InferenceSession(DECODE, providers=["CPUExecutionProvider"])
    T = lambda a: torch.from_numpy(np.array(a))   # onnxruntime 출력(numpy) -> torch 복사본

    def o_prefill(ids, last):   # onnxruntime으로 prefill 실행
        o = sp.run(None, {"input_ids": ids.numpy(), "last_idx": last.numpy()})
        return T(o[0]), [T(x) for x in o[1:]]

    def o_decode(tok, pos, cache):   # onnxruntime으로 decode 실행
        o = sd.run(None, {"input_ids": tok.numpy(), "pos": pos.numpy(),
                          **{n: c.numpy() for n, c in zip(cin, cache)}})
        return T(o[0]), [T(x) for x in o[1:]]

    # 검증: (1) 매번 전체 재계산한 greedy 결과 == (2) PyTorch prefill/decode == (3) onnxruntime prefill/decode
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
              num_heads=4, num_kv_heads=2, num_layers=4, max_seq_len=MAX_TOKEN_LEN)
    calc = train_calculator()               # 1) 계산기: Dust로 학습
    model = SmallLLMKV(**kw).to(DEVICE)
    model.calculator.load_state_dict(calc.state_dict())   # 2) 고정된 계산기를 LLM에 넣는다

    # 1 epoch 학습 -> 샘플 문장 생성 -> ONNX 내보내기(+ 검증)
    train(model, torch.optim.Adam(model.parameters(), lr=0.001),
          nn.CrossEntropyLoss(), tokenized, epochs=1)
    # 고정한 계산기가 LLM 학습 중에 바뀌지 않았는지 확인
    assert all(torch.equal(a, b) for a, b in zip(model.calculator.parameters(), calc.parameters()))
    print(generate(model, tokenizer, "John and Sarah were playing together in", MAX_TOKEN_LEN))
    export_pd(model)


if __name__ == "__main__":
    main()


# ===== 실험 결과 =====
# 조건: TinyStories 30,000샘플, 1 epoch, 배치 1, Adam lr 0.001, RTX 4060 Laptop(CUDA). 시드를 고정하지 않아 같은 코드도
# 실행마다 Loss가 달라지고, 각 버전을 1번씩만 돌렸으므로 약 0.05 이하의 차이는 잡음일 수 있다.
# - 계산기(11번의 5층 Dense) Dust 학습: 평가 MSE 0.000010 (a+b, a-b, a*b)
# - 학습 Loss 2.9765. 10번 2.9500 대비 +0.027 (잡음 수준이며 계산기가 언어 모델 성능에 도움이 된다는 증거는 없다)
# - ONNX: small_llm12_calculator_prefill.onnx 74,417,852 B, small_llm12_calculator_decode.onnx 73,529,013 B
#   (10번보다 각각 약 0.2MB 증가: 입력 투영, 계산기, 합치는 Linear)
# - 검증: greedy 생성 토큰이 전체 재계산 / PyTorch / onnxruntime에서 일치. 학습 후 계산기 가중치가 그대로인 것도 확인(assert)
# - 학습 시간은 측정하지 않았다.
