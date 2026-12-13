"""SmallLLM 11 (dust2): 여러 층 동시 섭동.  실행: python small_llm11_dust2_multilayer.py [--steps N]

11번(small_llm11_dust.py)은 한 번에 한 층만 섭동했다. 이 버전은 **모든 층을 한 번에 섭동**한다:
  - 한 번의 순전파에서 5개 층 출력에 각각 독립 노이즈를 더한다 (섭동 1회 = 5층 동시 jitter).
  - K번 뽑은 뒤, 층마다 '자기 노이즈'와 loss 변화의 상관으로 그 층의 출력 기울기를 추정한다:
        g_l = sum_i (loss_i - mean(loss)) * n_{l,i} / ((K-1) * sigma)
  - 다른 층의 노이즈는 이 층 입장에서는 잡음이 된다 (층 간 간섭). 기댓값은 같지만 분산이 커진다.
  - 대신 연산이 줄어든다: 한 층씩이면 섭동 층부터 끝까지 다시 계산해 층 연산이 5+4+3+2+1=15번, 동시 섭동이면 5번
    (이론상 3배 절약). 실측 학습 시간은 5000스텝 기준 약 25초 -> 18초(1.4배)였다.
논문의 "간섭이 있어 층별로 따로 패스가 필요하다"는 지적을 직접 확인해 보는 실험이다.

비교: 한 층씩 섭동(11번) vs 여러 층 동시 섭동(이 파일) vs 역전파. 과제와 나머지 설정은 11번과 같다.
  과제(계산기): 입력 (a, b) -> 출력 (a+b, a-b, a*b),  a, b는 [-1, 1] 균등분포.
학습은 전부 torch.no_grad() 안에서 한다. autograd는 비교용(역전파 baseline, cosine 측정)에만 쓴다.
"""
import argparse  # 명령행 인자(--steps) 처리
import time  # 학습 시간 측정

import numpy as np  # onnxruntime 입출력 비교
import torch
import torch.nn as nn
import torch.nn.functional as F  # silu, cosine_similarity

DEVICE = torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu")
ONNX = "small_llm11_dust2_multilayer.onnx"   # 다층 동시 섭동으로 학습한 모델의 ONNX 이름

BATCH, K, SIGMA = 256, 256, 0.02    # 배치 크기, 섭동 횟수, 노이즈 크기 (층마다 같은 sigma)
LR, MOMENTUM = 0.05, 0.9            # 모든 방법이 똑같이 쓰는 SGD 설정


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


def clean_pass(model, x):
    """섭동 없는 순전파. 층마다 입력 h_i를 저장한다 (가중치 기울기 = 출력 기울기와 h_i의 외적)."""
    hs, h = [], x
    for i, layer in enumerate(model.layers):
        hs.append(h)
        h = model.activate(i, h, layer(h))
    return hs


def set_grads(model, hs, gs):
    """층별 출력 기울기 g_l [B,O]와 층 입력 h_l로 가중치/편향 기울기를 채운다 (외적, 배치 평균)."""
    for layer, h, g in zip(model.layers, hs, gs):
        layer.weight.grad = g.T @ h / len(h)
        layer.bias.grad = g.mean(0)


@torch.no_grad()   # 역전파 그래프를 아예 만들지 않는다
def dust_grads_single(model, x, y, k=K, sigma=SIGMA):
    """11번 방식: 한 번에 한 층만 섭동 (비교용)."""
    hs = clean_pass(model, x)
    gs = []
    for i, layer in enumerate(model.layers):
        z = layer(hs[i])
        noise = torch.randn(k, *z.shape, device=x.device)               # [K,B,O] 샘플마다 독립
        loss = sample_loss(model.forward_from(i, hs[i], z + sigma * noise), y)   # [K,B]
        gs.append(((loss - loss.mean(0)).unsqueeze(-1) * noise).sum(0) / ((k - 1) * sigma))
    set_grads(model, hs, gs)


@torch.no_grad()
def dust_grads_multi(model, x, y, k=K, sigma=SIGMA):
    """이 파일의 방식: 모든 층을 한 번에 섭동. 순전파 K번(전체 층 한 번씩)으로 5층 기울기를 모두 얻는다."""
    hs = clean_pass(model, x)
    h, noises = x.expand(k, *x.shape), []        # 입력은 K번 모두 같고, 층마다 노이즈가 다르다
    for i, layer in enumerate(model.layers):
        z = layer(h)                              # [K,B,O]: 앞 층의 섭동이 이미 섞여 들어온 입력으로 계산
        noises.append(torch.randn_like(z))        # 이 층의 독립 노이즈
        h = model.activate(i, h, z + sigma * noises[-1])
    loss = sample_loss(h, y)                      # [K,B]
    reward = (loss - loss.mean(0)).unsqueeze(-1)  # 평균 대비 loss 증감 (모든 층이 같은 값을 쓴다)
    set_grads(model, hs, [(reward * n).sum(0) / ((k - 1) * sigma) for n in noises])


def backprop_grads(model, x, y):
    """비교용: 일반적인 역전파 기울기."""
    model.zero_grad()
    sample_loss(model(x), y).mean().backward()


def cosines(model, x, y, grad_fn):
    """층별 가중치에 대해 grad_fn 추정과 역전파 기울기의 cosine 유사도 (1이면 같은 방향)."""
    backprop_grads(model, x, y)
    true = [layer.weight.grad.clone() for layer in model.layers]
    grad_fn(model, x, y)
    return [F.cosine_similarity(layer.weight.grad.flatten(), t.flatten(), dim=0).item()
            for layer, t in zip(model.layers, true)]


def train(seed, grad_fn, steps, log=False):
    """grad_fn으로 학습. 초기값과 데이터는 seed가 같으면 방법과 상관없이 동일."""
    torch.manual_seed(seed)
    model = Dense5().to(DEVICE)
    data = torch.Generator(DEVICE).manual_seed(seed + 1)       # 학습 데이터용 난수 (노이즈와 분리)
    x_test, y_test = make_batch(4096, torch.Generator(DEVICE).manual_seed(12345))  # 고정 평가셋
    opt = torch.optim.SGD(model.parameters(), lr=LR, momentum=MOMENTUM)

    def test_mse():
        with torch.no_grad():
            return sample_loss(model(x_test), y_test).mean().item()

    start, t0 = test_mse(), time.perf_counter()
    for step in range(1, steps + 1):
        x, y = make_batch(BATCH, data)
        grad_fn(model, x, y)
        opt.step()
        if log and step % max(steps // 10, 1) == 0:
            print(f"  step {step:5d}  test MSE {test_mse():.6f}", flush=True)
    if DEVICE.type == "cuda":
        torch.cuda.synchronize()
    return model, start, test_mse(), time.perf_counter() - t0


def export_onnx(model):
    """학습한 Dense를 정적 shape [1,2] ONNX로 내보내고 onnxruntime 결과를 PyTorch와 비교한다."""
    import onnxruntime as ort
    model = model.cpu().eval()
    x = torch.tensor([[0.3, -0.7]])
    torch.onnx.export(model, (x,), ONNX, input_names=["ab"], output_names=["sum_diff_prod"],
                      opset_version=17, dynamo=False)
    out = ort.InferenceSession(ONNX, providers=["CPUExecutionProvider"]).run(None, {"ab": x.numpy()})[0]
    with torch.no_grad():
        ref = model(x).numpy()
    assert np.allclose(out, ref, atol=1e-5), (out, ref)
    print(f"saved {ONNX}  (onnxruntime matches PyTorch)")
    print(f"  a=0.3, b=-0.7 -> 예측 {np.round(out[0], 3).tolist()}  정답 [-0.4, 1.0, -0.21]")


METHODS = {"dust 한 층씩": dust_grads_single, "dust 여러 층 동시": dust_grads_multi, "backprop": backprop_grads}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=5000)
    steps = ap.parse_args().steps

    # 자체 점검: 학습 전에 두 Dust 추정이 모든 층에서 역전파 기울기와 같은 방향인지 확인
    torch.manual_seed(0)
    probe = Dense5().to(DEVICE)
    x, y = make_batch(BATCH, torch.Generator(DEVICE).manual_seed(0))
    for name in ("dust 한 층씩", "dust 여러 층 동시"):
        cos = cosines(probe, x, y, METHODS[name])
        print(f"cosine({name}, backprop) at init, layers 1-5:", [round(c, 3) for c in cos])
        assert min(cos) > 0.3, f"{name} 기울기 추정이 역전파와 맞지 않습니다."

    results, times = {n: [] for n in METHODS}, {n: [] for n in METHODS}
    for seed in range(3):    # 논문처럼 seed 3개
        for name, fn in METHODS.items():
            print(f"[{name}, seed {seed}]")
            model, start, end, sec = train(seed, fn, steps, log=(seed == 0))
            print(f"  test MSE {start:.4f} -> {end:.6f}   ({sec:.1f}s)")
            results[name].append(end)
            times[name].append(sec)
            if name == "dust 여러 층 동시" and seed == 0:
                multi_model = model
    print()
    for name in METHODS:
        print(f"{name:14s} final test MSE: mean {np.mean(results[name]):.6f}  "
              f"seeds {[round(e, 6) for e in results[name]]}   평균 {np.mean(times[name]):.1f}s")

    x, y = make_batch(BATCH, torch.Generator(DEVICE).manual_seed(0))
    print("cosine(dust 여러 층 동시, backprop) after training:",
          [round(c, 3) for c in cosines(multi_model, x, y, dust_grads_multi)])
    export_onnx(multi_model)


if __name__ == "__main__":
    main()


# ===== 실험 결과 =====
# 과제와 설정은 11번과 같다 (5,000스텝, 배치 256, K=256, sigma=0.02, SGD lr 0.05, seed 3개).
# - 평가 MSE 평균: Dust 한 층씩 0.000008, Dust 여러 층 동시 0.000009, 역전파 0.000008 (seed별 값은 거의 같다: 1e-05 / 9e-06 / 7e-06)
# - 학습 시간(평균, 5,000스텝): 한 층씩 25.2초, 여러 층 동시 18.1초(1.4배 빠름), 역전파 7.8초
#   이론상 층 연산은 15번에서 5번으로 3배 줄지만, 모델이 작아 GPU 호출 오버헤드가 커서 1.4배만 빨라졌다.
# - 학습 전 cosine(층 1~5): 한 층씩 [0.999, 0.997, 0.996, 0.997, 1.0], 여러 층 동시 [0.983, 0.967, 0.958, 0.955, 1.0]
#   -> 다른 층의 노이즈가 섞여 방향이 조금 흐려지지만 이 과제에서는 최종 정확도 차이가 없다.
# - 학습 후 cosine(여러 층 동시, 층 1~5): [0.217, 0.394, 0.272, 0.34, 0.66]. 손실이 이미 거의 0이라 기울기가 작고 잡음이 큰 시점이다.
# - ONNX: small_llm11_dust2_multilayer.onnx 53,311 B. onnxruntime과 일치.
