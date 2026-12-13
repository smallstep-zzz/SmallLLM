"""SmallLLM 10: deep.  실행: python small_llm10_deep.py [--samples N]
+ 블록당 서브레이어 3개씩 (v9 위에): 블록 하나 = 어텐션 3층 -> MLP(MoE SwiGLU) 3층.
모든 서브레이어는 pre-norm + residual 연결: x = x + f(norm(x)).
블록 4개이므로 전체는 어텐션 12층, MLP 12층이며, 어텐션 상태 캐시도 12쌍(텐서 24개)이다.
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
PREFILL, DECODE = "small_llm10_deep_prefill.onnx", "small_llm10_deep_decode.onnx"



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
        self.final_norm = RMSNorm(embedding_dim)   # pre-norm 구조는 LM head 앞에 최종 정규화가 필요하다
        self.linear = nn.Linear(embedding_dim, vocab_size)

    def forward(self, x, past=None, pos=None, last=None):
        """반환: (logits, presents). pos/last가 없으면 일반 전체 forward(학습용).
        last [1] (prefill): 오른쪽 padding된 입력에서 마지막 실제 토큰의 index. 그 위치의 logits만 반환.
        pos [1] (decode): 입력 토큰 1개의 절대 위치."""
        positions = pos if pos is not None else torch.arange(x.size(1), device=x.device)
        h = self.embedding(x)  # RoPE: 위치는 어텐션 안에서 q/k 회전으로 반영되므로 임베딩에 더하지 않는다
        presents = []
        for i, blk in enumerate(self.blocks):
            block_past = None if past is None else past[i * self.depth:(i + 1) * self.depth]
            h, caches = blk(h, block_past, pos=pos, last=last, positions=positions)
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
    model = SmallLLMKV(**kw).to(DEVICE)

    # 1 epoch 학습 -> 샘플 문장 생성 -> ONNX 내보내기(+ 검증)
    train(model, torch.optim.Adam(model.parameters(), lr=0.001),
          nn.CrossEntropyLoss(), tokenized, epochs=1)
    print(generate(model, tokenizer, "John and Sarah were playing together in", MAX_TOKEN_LEN))
    export_pd(model)


if __name__ == "__main__":
    main()


# ===== 실험 결과 =====
# 조건: TinyStories 30,000샘플, 1 epoch, 배치 1, Adam lr 0.001, RTX 4060 Laptop(CUDA). 시드를 고정하지 않아 같은 코드도
# 실행마다 Loss가 달라지고, 각 버전을 1번씩만 돌렸으므로 약 0.05 이하의 차이는 잡음일 수 있다.
# - 학습 Loss 2.9500. 9번 3.0293 대비 -0.079 (블록당 어텐션 3층 + MLP 3층으로 층 수를 3배로 늘렸는데 개선 폭은 작다.
#   1 epoch, 배치 1 학습이라 늘어난 층이 충분히 학습되지 않았을 수 있다)
# - ONNX: small_llm10_deep_prefill.onnx 74,210,116 B, small_llm10_deep_decode.onnx 73,321,277 B (약 18MB 증가)
#   어텐션 상태 캐시는 12쌍(텐서 24개)이다.
# - 검증: greedy 생성 토큰이 전체 재계산 / PyTorch / onnxruntime에서 일치
# - 학습 시간은 측정하지 않았다.
