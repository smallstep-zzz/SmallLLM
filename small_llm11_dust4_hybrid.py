"""SmallLLM 11 (dust4): 섭동(Dust) + 역전파 혼합 학습.  실행: python small_llm11_dust4_hybrid.py

질문: 두 방식을 섞으면 역전파만 쓸 때보다 **정확도**가 좋아지는가? (속도는 관심 밖)
과제, 모델(10층), 데이터, 옵티마이저, 초기화, 기울기 제한은 dust3와 같고 거기서 가져다 쓴다.
모든 방식은 총 30 epoch이고, 같은 seed면 초기값과 배치 순서가 같아 seed별로 짝지어 비교할 수 있다.

  1) 역전파            : 30 epoch 모두 역전파 (기준)
  2) Dust              : 30 epoch 모두 Dust (모든 층 동시 섭동)
  3) 역전파20->Dust10  : 역전파로 학습한 뒤 Dust로 미세조정
  4) Dust10->역전파20  : Dust로 시작하고 역전파로 마무리
  5) 기울기 평균       : 매 스텝 (역전파 기울기 + Dust 기울기) / 2
  6) 층 분담           : 1~7층은 역전파, 출력 쪽 8~10층은 Dust (dust3에서 추정이 정확했던 층)
"""
import numpy as np
import torch
from torch import nn

import small_llm11_dust3_multilayer as m

EPOCHS, K, SEEDS = 30, 256, 5
BACK_LAYERS = (7, 8, 9)   # 6)에서 Dust가 담당하는 층 (0부터 센 번호)


def bp(model, x, y, epoch):
    m.backprop_grads(model, x, y)


def dust(model, x, y, epoch):
    m.dust_grads(model, x, y, K)


def mean_of_both(model, x, y, epoch):
    """역전파 기울기와 Dust 기울기의 평균."""
    bp(model, x, y, epoch)
    true = [p.grad.clone() for p in model.parameters()]
    dust(model, x, y, epoch)
    for p, g in zip(model.parameters(), true):
        p.grad = (p.grad + g) / 2


@torch.no_grad()
def dust_some(model, x, y, layers):
    """지정한 층의 출력만 동시에 섭동하고, 그 층의 기울기만 Dust 추정값으로 덮어쓴다."""
    hs = m.clean_pass(model, x)
    h, noises = x.expand(K, *x.shape), {}
    for i, layer in enumerate(model.layers):
        z = layer(h)
        if i in layers:
            noises[i] = torch.randn_like(z)
            z = z + m.SIGMA * noises[i]
        h = model.activate(i, h, z)
    loss = m.sample_loss(h, y)
    reward = (loss - loss.mean(0)).unsqueeze(-1)
    for i, n in noises.items():
        g = (reward * n).sum(0) / ((K - 1) * m.SIGMA)
        model.layers[i].weight.grad = g.T @ hs[i] / len(x)
        model.layers[i].bias.grad = g.mean(0)


def split_layers(model, x, y, epoch):
    """앞층은 역전파, BACK_LAYERS는 Dust."""
    bp(model, x, y, epoch)
    dust_some(model, x, y, BACK_LAYERS)


METHODS = {
    "역전파": bp,
    "Dust": dust,
    "역전파20->Dust10": lambda md, x, y, e: (bp if e <= 20 else dust)(md, x, y, e),
    "Dust10->역전파20": lambda md, x, y, e: (dust if e <= 10 else bp)(md, x, y, e),
    "기울기 평균": mean_of_both,
    "층 분담(8~10층 Dust)": split_layers,
}


def train(seed, grad_fn, data):
    """dust3의 train과 같은 루프에 epoch 번호만 추가. 반환: 평가 MSE."""
    xtr, ytr, xte, yte, _ = data
    torch.manual_seed(seed)
    model = m.DenseNet().to(m.DEVICE)
    order = torch.Generator().manual_seed(seed + 1)
    opt = torch.optim.SGD(model.parameters(), lr=m.LR, momentum=m.MOMENTUM)
    for epoch in range(1, EPOCHS + 1):
        perm = torch.randperm(len(xtr), generator=order).to(m.DEVICE)
        for i in range(0, len(perm) - m.BATCH + 1, m.BATCH):
            idx = perm[i:i + m.BATCH]
            grad_fn(model, xtr[idx], ytr[idx], epoch)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
    with torch.no_grad():
        return m.sample_loss(model(xte), yte).mean().item()


def check_dust_some(data):
    """자체 점검: 섭동하지 않은 층의 기울기는 역전파 값 그대로여야 한다."""
    torch.manual_seed(0)
    model = m.DenseNet().to(m.DEVICE)
    x, y = data[0][:m.BATCH], data[1][:m.BATCH]
    bp(model, x, y, 1)
    true = [layer.weight.grad.clone() for layer in model.layers]
    dust_some(model, x, y, BACK_LAYERS)
    same = [torch.equal(layer.weight.grad, t) for layer, t in zip(model.layers, true)]
    assert same == [i not in BACK_LAYERS for i in range(len(same))], same


def main():
    data = m.load_data()
    check_dust_some(data)
    results = {name: [] for name in METHODS}
    for seed in range(SEEDS):
        for name, fn in METHODS.items():
            results[name].append(train(seed, fn, data))
            print(f"seed {seed}  {name:18s} test MSE {results[name][-1]:.4f}", flush=True)

    base = np.array(results["역전파"])
    print(f"\n{'방식':18s} {'MSE 평균':>8s} {'표준편차':>8s} {'역전파 대비':>10s}  이긴 seed")
    for name, v in results.items():
        v = np.array(v)
        print(f"{name:18s} {v.mean():10.4f} {v.std(ddof=1):10.4f} {(v - base).mean():+12.4f}  {(v < base).sum()}/{SEEDS}")


if __name__ == "__main__":
    main()


# ===== 실험 결과 =====
# California Housing, 10층 Dense, 총 30 epoch, K=256, seed 5개. 평가 MSE(표준화 단위, 낮을수록 좋음).
#     방식                     MSE 평균   표준편차   역전파 대비   역전파를 이긴 seed
#     역전파                    0.2651    0.0058      -            -
#     층 분담(8~10층 Dust)       0.2641    0.0044    -0.0010        4/5
#     역전파20->Dust10          0.2723    0.0056    +0.0072        0/5
#     Dust10->역전파20          0.2760    0.0069    +0.0110        0/5
#     기울기 평균                0.2848    0.0061    +0.0197        0/5
#     Dust 단독                 0.3235    0.0111    +0.0584        0/5
# - 역전파보다 뚜렷하게 정확한 혼합 방식은 없었다. 층 분담의 -0.0010은 seed별 차이가 -0.0047 ~ +0.0025로 흩어져 있고
#   (짝비교 t 약 -0.9) seed 간 표준편차(0.006)보다 훨씬 작아 잡음으로 본다.
# - 나머지는 Dust의 비중이 클수록 나빠지는 경향이었다.
# - 한계: 데이터 1종, K 1가지, 학습률은 역전파로 고른 값(0.001). 더 큰 K, 적은 데이터(과적합 상황)는 시험하지 않았다.
