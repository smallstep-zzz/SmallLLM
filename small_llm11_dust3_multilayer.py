"""SmallLLM 11 (dust3): California Housing 회귀.  실행: python small_llm11_dust3_multilayer.py [--epochs N] [--k K]

dust2(여러 층 동시 섭동)의 Dust를 실제 데이터에 적용해 본다.
  과제: California Housing (sklearn) - 8개 특징으로 집값 중앙값(단위 10만 달러)을 예측하는 회귀.
  모델: Dense 10층, 층마다 크기가 다르다:  8 -> 128 -> 256 -> 256 -> 192 -> 128 -> 96 -> 64 -> 32 -> 16 -> 1
        입력/출력 폭이 같은 층(256->256)에만 residual을 둔다.
  학습: 모든 층을 한 번에 섭동하는 Dust (역전파 없음) vs 역전파. 초기값, 데이터, 옵티마이저(momentum SGD)는 같다.
  기준선: 선형 회귀(최소제곱). Dense가 이보다 나아야 의미가 있다.
  안정화(두 방법 공통): He 초기화, 기울기 norm 1.0 제한. 이게 없으면 역전파조차 평균만 예측하거나(기본 초기화) 발산했다.
학습은 전부 torch.no_grad() 안에서 한다. autograd는 비교용(역전파 baseline, cosine 측정)에만 쓴다.
(scikit-learn 필요: pip install scikit-learn. 데이터는 첫 실행 때 내려받아 ~/scikit_learn_data에 캐시된다.)
"""
import argparse  # 명령행 인자 처리
import time  # 학습 시간 측정

import numpy as np  # onnxruntime 입출력 비교
import torch
import torch.nn as nn
import torch.nn.functional as F  # silu, cosine_similarity
from sklearn.datasets import fetch_california_housing  # 20,640개 샘플, 특징 8개

DEVICE = torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu")
ONNX = "small_llm11_dust3_multilayer.onnx"   # Dust로 학습한 모델의 ONNX 이름 (입력은 표준화된 특징 [1,8])
SIZES = [8, 128, 256, 256, 192, 128, 96, 64, 32, 16, 1]   # Linear 10개의 입출력 폭
BATCH, SIGMA = 256, 0.02            # 배치 크기, 노이즈 크기 (층마다 같은 sigma)
# 두 방법이 똑같이 쓰는 SGD 설정. LR은 역전파로 학습셋의 검증 10%에서 골랐다: 0.003이 근소하게 최선(검증 MSE 0.237)이었지만
# 30 epoch 전체 학습에서 seed에 따라 발산(nan)해서, 거의 같은 성능(0.241)인 0.001을 쓴다. 0.01은 발산.
# 학습률을 역전파로 골랐으므로 Dust에는 유리하지 않을 수 있다.
LR, MOMENTUM = 0.001, 0.9


class DenseNet(nn.Module):
    """SIZES대로 쌓은 Linear 10개. SiLU 활성화, 입출력 폭이 같은 층만 residual."""

    def __init__(self, sizes=SIZES):
        super().__init__()
        self.layers = nn.ModuleList([nn.Linear(i, o) for i, o in zip(sizes[:-1], sizes[1:])])
        # He 초기화: PyTorch 기본 초기화는 층마다 신호가 약 1/3로 줄어 10층을 지나면 출력이 사실상 상수가 되고,
        # 역전파도 평균만 예측하는 상태에서 못 벗어난다(실험 결과 참고). 두 학습 방법 모두 같은 초기화를 쓴다.
        for layer in self.layers:
            nn.init.kaiming_normal_(layer.weight, nonlinearity="relu")
            nn.init.zeros_(layer.bias)

    def activate(self, i, h, z):
        """i번 층의 Linear 출력 z를 그 층의 최종 출력으로 만든다 (h: 그 층의 입력)."""
        if i == len(self.layers) - 1:   # 마지막 층은 활성화 없이 그대로 출력
            return z
        a = F.silu(z)
        return h + a if h.shape[-1] == a.shape[-1] else a   # shape는 trace 시점에 고정되는 값이라 ONNX에 안전

    def forward(self, x):
        h = x
        for i, layer in enumerate(self.layers):
            h = self.activate(i, h, layer(h))
        return h


def load_data():
    """학습/평가 분할(80/20)과 표준화. 표준화 통계는 학습 데이터에서만 구한다. 반환: (xtr, ytr, xte, yte, y_std)."""
    d = fetch_california_housing()
    x, y = torch.tensor(d.data, dtype=torch.float32), torch.tensor(d.target, dtype=torch.float32).unsqueeze(1)
    perm = torch.randperm(len(x), generator=torch.Generator().manual_seed(0))   # 고정 분할
    n_te = len(x) // 5
    te, tr = perm[:n_te], perm[n_te:]
    xm, xs, ym, ys = x[tr].mean(0), x[tr].std(0), y[tr].mean(), y[tr].std()
    z = lambda a, m, s: ((a - m) / s).to(DEVICE)
    return z(x[tr], xm, xs), z(y[tr], ym, ys), z(x[te], xm, xs), z(y[te], ym, ys), ys.item()


def sample_loss(pred, y):
    """샘플별 MSE. pred에 섭동 차원 K가 있어도([K,B,1]) 그대로 동작한다."""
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
def dust_grads(model, x, y, k, sigma=SIGMA):
    """모든 층을 한 번에 섭동하는 Dust. 순전파 K번(전체 층 한 번씩)으로 10층 기울기를 모두 얻는다.
    g_l = sum_i (loss_i - mean(loss)) * n_{l,i} / ((K-1) * sigma)"""
    hs = clean_pass(model, x)
    h, noises = x.expand(k, *x.shape), []        # 입력은 K번 모두 같고, 층마다 노이즈가 다르다
    for i, layer in enumerate(model.layers):
        z = layer(h)                              # [K,B,O]
        noises.append(torch.randn_like(z))        # 이 층의 독립 노이즈 (샘플마다 독립)
        h = model.activate(i, h, z + sigma * noises[-1])
    loss = sample_loss(h, y)                      # [K,B]
    reward = (loss - loss.mean(0)).unsqueeze(-1)  # 평균 대비 loss 증감 (모든 층이 같은 값을 쓴다)
    set_grads(model, hs, [(reward * n).sum(0) / ((k - 1) * sigma) for n in noises])


def backprop_grads(model, x, y, k=None):
    """비교용: 일반적인 역전파 기울기."""
    model.zero_grad()
    sample_loss(model(x), y).mean().backward()


def cosines(model, x, y, k):
    """층별 가중치에 대해 Dust 추정과 역전파 기울기의 cosine 유사도 (1이면 같은 방향)."""
    backprop_grads(model, x, y)
    true = [layer.weight.grad.clone() for layer in model.layers]
    dust_grads(model, x, y, k)
    return [F.cosine_similarity(layer.weight.grad.flatten(), t.flatten(), dim=0).item()
            for layer, t in zip(model.layers, true)]


def train(seed, grad_fn, data, epochs, k, log=False):
    """grad_fn으로 학습. 초기값과 배치 순서는 seed가 같으면 방법과 상관없이 동일. 반환: (model, 평가 MSE, 초 단위 시간)."""
    xtr, ytr, xte, yte, _ = data
    torch.manual_seed(seed)
    model = DenseNet().to(DEVICE)
    order = torch.Generator().manual_seed(seed + 1)             # 배치 순서용 난수 (노이즈와 분리)
    opt = torch.optim.SGD(model.parameters(), lr=LR, momentum=MOMENTUM)

    def test_mse():
        with torch.no_grad():
            return sample_loss(model(xte), yte).mean().item()

    t0 = time.perf_counter()
    for epoch in range(1, epochs + 1):
        perm = torch.randperm(len(xtr), generator=order).to(DEVICE)
        for i in range(0, len(perm) - BATCH + 1, BATCH):        # 마지막 남는 조각은 버린다
            idx = perm[i:i + BATCH]
            grad_fn(model, xtr[idx], ytr[idx], k)
            # 기울기 크기 제한(두 방법 공통). Dust의 잡음 섞인 기울기가 가끔 튀어 학습이 발산(nan)하는 것을 막는다.
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        if log and epoch % max(epochs // 6, 1) == 0:
            print(f"  epoch {epoch:3d}  test MSE {test_mse():.4f}", flush=True)
    if DEVICE.type == "cuda":
        torch.cuda.synchronize()
    return model, test_mse(), time.perf_counter() - t0


def linear_baseline(data):
    """기준선: 선형 회귀(최소제곱)의 평가 MSE (표준화된 단위). 아무것도 안 배웠으면 약 1.0."""
    xtr, ytr, xte, yte, _ = data
    A = lambda x: torch.cat([x, torch.ones(len(x), 1, device=DEVICE)], dim=1)
    w = torch.linalg.lstsq(A(xtr), ytr).solution
    return (A(xte) @ w - yte).pow(2).mean().item()


def export_onnx(model, data):
    """학습한 Dense를 정적 shape [1,8] ONNX로 내보내고 onnxruntime 결과를 PyTorch와 비교한다. 입력은 표준화된 특징."""
    import onnxruntime as ort
    model = model.cpu().eval()
    x = data[2][:1].cpu()
    torch.onnx.export(model, (x,), ONNX, input_names=["features_standardized"], output_names=["price_standardized"],
                      opset_version=17, dynamo=False)
    out = ort.InferenceSession(ONNX, providers=["CPUExecutionProvider"]).run(None, {"features_standardized": x.numpy()})[0]
    with torch.no_grad():
        ref = model(x).numpy()
    assert np.allclose(out, ref, atol=1e-4), (out, ref)
    print(f"saved {ONNX}  (onnxruntime matches PyTorch)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--k", type=int, default=256)   # Dust 섭동 횟수
    a = ap.parse_args()
    data = load_data()
    y_std = data[4]
    print(f"train {len(data[0])}, test {len(data[2])}, 층 크기 {SIZES}")
    print(f"선형 회귀 기준선 test MSE {linear_baseline(data):.4f} (표준화 단위, 1.0 = 평균만 예측)")

    # 학습 전 점검: Dust 추정이 층별로 역전파 기울기와 얼마나 같은 방향인지 (10개 층의 잡음이 섞인다)
    torch.manual_seed(0)
    probe = DenseNet().to(DEVICE)
    cos = cosines(probe, data[0][:BATCH], data[1][:BATCH], a.k)
    print(f"cosine(Dust, backprop) at init, K={a.k}, layers 1-10:", [round(c, 3) for c in cos])
    # 폭이 넓은 앞쪽 층은 cosine이 0에 가까울 수 있다(실험 결과 참고). 구현 점검은 출력 쪽 층으로만 한다.
    assert cos[-1] > 0.9, "Dust 기울기 추정이 역전파와 방향이 맞지 않습니다."

    methods = {"dust 여러 층 동시": dust_grads, "backprop": backprop_grads}
    mse, sec = {n: [] for n in methods}, {n: [] for n in methods}
    for seed in range(3):    # seed 3개
        for name, fn in methods.items():
            print(f"[{name}, seed {seed}]")
            model, m, s = train(seed, fn, data, a.epochs, a.k, log=(seed == 0))
            print(f"  test MSE {m:.4f}  RMSE ${np.sqrt(m) * y_std * 100_000:,.0f}  ({s:.1f}s)")
            mse[name].append(m)
            sec[name].append(s)
            if name.startswith("dust") and seed == 0:
                dust_model = model
    print()
    for name in methods:
        m = np.mean(mse[name])
        print(f"{name:14s} test MSE {m:.4f} (R2 {1 - m:.3f}), RMSE ${np.sqrt(m) * y_std * 100_000:,.0f}, "
              f"seeds {[round(v, 4) for v in mse[name]]}, 평균 {np.mean(sec[name]):.1f}s")
    export_onnx(dust_model, data)


if __name__ == "__main__":
    main()


# ===== 실험 결과 =====
# 과제: California Housing 회귀. 학습 16,512 / 평가 4,128, 층 크기 [8,128,256,256,192,128,96,64,32,16,1], 30 epoch, 배치 256,
# Dust 섭동 K=256, sigma=0.02, SGD(lr 0.001, momentum 0.9), He 초기화, 기울기 norm 1.0 제한(두 방법 공통), seed 3개.
# - 평가 MSE는 표준화한 타깃 기준(1.0 = 평균만 예측). RMSE는 달러(타깃 집값 중앙값의 단위는 10만 달러, 1990년 인구조사 기준).
#     선형 회귀 기준선        MSE 0.409  (R2 0.59)
#     Dust 여러 층 동시       MSE 0.319  (R2 0.68)  RMSE 약 $65,000  seed별 0.314 / 0.333 / 0.309  학습 59초
#     역전파                  MSE 0.263  (R2 0.74)  RMSE 약 $59,000  seed별 0.260 / 0.271 / 0.258  학습 19초
#   -> Dust는 선형 회귀보다 낫지만 같은 조건의 역전파에는 못 미친다. 학습 시간은 같은 GPU에서 다른 학습이 돌고 있어 실제와 다를 수 있다.
# - 학습 전 cosine(Dust vs 역전파, 층 1~10): [0.483, 0.342, 0.359, 0.334, 0.336, 0.438, 0.482, 0.633, 0.851, 0.995]
#   출력에 가까운 층일수록 추정이 정확하고, 앞쪽의 넓은 층은 잡음이 크다.
# - 시행착오(결과 해석에 중요):
#   1) PyTorch 기본 초기화로는 10층을 지나며 신호가 약 1/3씩 줄어, 역전파조차 평균만 예측했다(MSE 약 1.02, lr 0.0003~0.01 모두).
#      He 초기화로 바꾸자 역전파가 학습되었다.
#   2) lr 0.003(검증에서 근소하게 최선)은 seed에 따라 발산(nan). lr 0.001로 낮췄으나 Dust만 두 seed가 발산했다.
#   3) 기울기 norm 제한 1.0을 두 방법에 모두 넣자 안정되었다. 학습률을 역전파로 골랐으므로 Dust에는 유리하지 않은 설정일 수 있다.
# - ONNX: small_llm11_dust3_multilayer.onnx (입력은 표준화한 특징 [1,8]). onnxruntime과 일치.
