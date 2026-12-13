"""SmallLLM 11: Dust 검증.  실행: python small_llm11_dust.py [--steps N]

역전파 없이 Dust 방식의 섭동(perturbation)만으로 5층 Dense가 학습되는지 확인하는 작은 실험.
논문: "Dust: Pretraining Transformers Without Backpropagation" (https://qlabs.sh/research/dust)

과제(계산기): 입력 (a, b) -> 출력 (a+b, a-b, a*b),  a, b는 [-1, 1] 균등분포.

논문에서 가져온 것
  - 가중치가 아니라 각 Linear의 '출력'에 가우시안 노이즈 sigma*n 을 더한다 (node perturbation).
  - 샘플(논문의 토큰)마다 독립 노이즈를 쓰고, K번 뽑아 본다.
  - 샘플별 loss에서 K번의 평균을 뺀 값으로 노이즈를 가중 평균해 출력의 기울기를 추정한다:
        g = sum_i (loss_i - mean(loss)) * n_i / ((K-1) * sigma)
  - 가중치 기울기는 g와 그 층 입력의 외적(outer product)으로 직접 계산한다.
  - 옵티마이저는 momentum SGD, 학습률 고정.
논문과 다른 것
  - 간섭을 피하려고 한 번에 한 층만 섭동한다. sigma는 모든 층이 같고 튜닝하지 않았다.
  - Transformer가 아니라 Dense이므로 어텐션 전용 규칙과 시간 감쇠(gamma)는 해당이 없다.

학습은 전부 torch.no_grad() 안에서 한다. autograd는 비교용(역전파 baseline, cosine 측정)에만 쓴다.
"""
import argparse  # 명령행 인자(--steps) 처리

import numpy as np  # onnxruntime 입출력 비교
import torch
import torch.nn as nn
import torch.nn.functional as F  # silu, cosine_similarity

DEVICE = torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu")
ONNX = "small_llm11_dust.onnx"      # 학습한 모델의 ONNX 출력 이름 (현재 디렉터리)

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


def backprop_grads(model, x, y):
    """비교용: 일반적인 역전파 기울기."""
    model.zero_grad()
    sample_loss(model(x), y).mean().backward()


def cosines(model, x, y):
    """층별 가중치에 대해 Dust 추정과 역전파 기울기의 cosine 유사도 (1이면 같은 방향)."""
    backprop_grads(model, x, y)
    true = [layer.weight.grad.clone() for layer in model.layers]
    dust_grads(model, x, y)
    return [F.cosine_similarity(layer.weight.grad.flatten(), t.flatten(), dim=0).item()
            for layer, t in zip(model.layers, true)]


def train(seed, grad_fn, steps, log=False):
    """grad_fn(dust_grads 또는 backprop_grads)으로 학습. 초기값과 데이터는 seed가 같으면 동일."""
    torch.manual_seed(seed)
    model = Dense5().to(DEVICE)
    data = torch.Generator(DEVICE).manual_seed(seed + 1)       # 학습 데이터용 난수 (노이즈와 분리)
    x_test, y_test = make_batch(4096, torch.Generator(DEVICE).manual_seed(12345))  # 고정 평가셋
    opt = torch.optim.SGD(model.parameters(), lr=LR, momentum=MOMENTUM)

    def test_mse():
        with torch.no_grad():
            return sample_loss(model(x_test), y_test).mean().item()

    start = test_mse()
    for step in range(1, steps + 1):
        x, y = make_batch(BATCH, data)
        grad_fn(model, x, y)
        opt.step()
        if log and step % max(steps // 10, 1) == 0:
            print(f"  step {step:5d}  test MSE {test_mse():.6f}", flush=True)
    return model, start, test_mse()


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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=5000)
    steps = ap.parse_args().steps

    # 자체 점검: 학습 전에 Dust 추정이 모든 층에서 역전파 기울기와 같은 방향인지 확인
    torch.manual_seed(0)
    probe = Dense5().to(DEVICE)
    x, y = make_batch(BATCH, torch.Generator(DEVICE).manual_seed(0))
    cos = cosines(probe, x, y)
    print("cosine(Dust, backprop) at init, layers 1-5:", [round(c, 3) for c in cos])
    assert min(cos) > 0.5, "Dust 기울기 추정이 역전파와 맞지 않습니다."

    # 정답 평균(0)만 예측할 때의 MSE: 이보다 낮아야 무언가 배운 것
    _, y = make_batch(100_000, torch.Generator(DEVICE).manual_seed(7))
    print(f"trivial baseline (always 0) MSE: {y.pow(2).mean().item():.4f}")

    results = {"dust": [], "backprop": []}
    for seed in range(3):    # 논문처럼 seed 3개
        for name, fn in (("dust", dust_grads), ("backprop", backprop_grads)):
            print(f"[{name}, seed {seed}]")
            model, start, end = train(seed, fn, steps, log=(seed == 0))
            print(f"  test MSE {start:.4f} -> {end:.6f}")
            results[name].append(end)
            if name == "dust" and seed == 0:
                dust_model = model
    for name, v in results.items():
        print(f"{name:8s} final test MSE: mean {np.mean(v):.6f}  (seeds: {[round(e, 6) for e in v]})")

    x, y = make_batch(BATCH, torch.Generator(DEVICE).manual_seed(0))
    print("cosine(Dust, backprop) after training:", [round(c, 3) for c in cosines(dust_model, x, y)])
    export_onnx(dust_model)


if __name__ == "__main__":
    main()


# ===== 실험 결과 =====
# 과제: (a,b) -> (a+b, a-b, a*b). 5,000스텝, 배치 256, 층당 섭동 K=256, sigma=0.02, SGD(lr 0.05, momentum 0.9), seed 3개.
# - 아무것도 배우지 않은 기준선(항상 0 예측) 평가 MSE 0.4818
# - 평가 MSE (seed 0 / 1 / 2): Dust 1.0e-05 / 9e-06 / 7e-06 (평균 0.000008), 역전파 1.0e-05 / 8e-06 / 7e-06 (평균 0.000008)
#   -> 같은 초기값과 데이터에서 Dust가 역전파와 사실상 같은 수준에 도달했다.
# - Dust와 역전파 기울기의 cosine 유사도, 층 1~5: 학습 전 [0.999, 0.997, 0.996, 0.997, 1.0], 학습 후 [0.668, 0.738, 0.832, 0.803, 0.851]
# - ONNX: small_llm11_dust.onnx 53,311 B. onnxruntime과 일치. a=0.3, b=-0.7 -> [-0.399, 1.001, -0.216] (정답 [-0.4, 1.0, -0.21])
# - 주의: 이 과제는 쉽고, 갱신 한 번에 층당 256 x 256 샘플의 섭동을 쓰는 유리한 조건이다. LLM 규모로 일반화할 수 없다.
# - 학습 시간(GPU, 5,000스텝)은 한 층씩 섭동 약 25초 (11번의 dust2에서 측정, 아래 참고).
