"""SmallLLM 13: 섭동으로 학습하는 이진 회로를 기존 망에 '덧붙이기'.  실행: python small_llm13_perturb_circuit.py [--seeds N] [--width W] [--smoke] [--tune-circuit-lr]

질문: 역전파를 쓰지 않는 섭동 학습 분기를 기존 망에 추가하면 역전파만 쓴 것보다 정확해지는가?

과제: Covertype (sklearn) - 특징 54개로 숲 피복 7종류 분류, 581,012개. 분할 train/val/test = 64/16/20%.
본류(역전파): 입력 -> Linear(256) -> residual 블록 2개 -> [합류] -> residual 블록 2개 -> 7클래스
분기(덧붙임) : 블록1 출력을 detach해서 받음 -> 회로 -> 출력 128개를 본류와 concat -> Linear -> residual로 합류
회로(미분 불가): z = W x + t  ->  bit = (z > 0)  ->  4비트가 16칸 조회표(LUT) 1개의 주소  ->  LUT 128개의 값
  계단 함수와 주소 조회는 기울기가 0이거나 없어서 역전파로 학습할 수 없다.

비교하는 5가지 (분기 말고는 초기값, 배치 순서, 옵티마이저가 같다):
  base   : 분기 없음
  dust   : 회로를 섭동(Dust)으로만 학습 (제안 방식). 회로에는 역전파가 전혀 들어가지 않는다(assert로 확인)
  frozen : 회로를 무작위 초기값에 고정 -> "학습이 아니라 무작위 특징 덕분"인지 가리는 대조군
  ste    : 같은 회로를 straight-through 역전파로 학습 -> 섭동 대신 쓸 수 있는 표준 방법
  mlp    : 회로 대신 미분 가능한 작은 MLP를 역전파로 학습 -> "파라미터가 늘어난 덕분"인지 가리는 대조군
두 가지 데이터 조건: full(학습 371,847개)과 small(학습 20,000개, 과적합되기 쉬운 조건).
보고하는 test 정확도는 val 정확도가 가장 높았던 epoch의 값이다.
"""
import argparse

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import stats
from sklearn.datasets import fetch_covtype

DEVICE = torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu")
WIDTH, LUTS, LUT_IN = 256, 128, 4        # 본류 폭, 조회표 개수, 조회표당 입력 비트 수
K, SIGMA_Z, SIGMA_O = 64, 0.3, 0.1       # 섭동 횟수, 문턱 전 값의 노이즈, 조회표 출력의 노이즈 (튜닝하지 않음)
LR, WD = 1e-3, 0.01                      # AdamW + cosine 감쇠 (모든 방식 공통)
SETTINGS = {"full": dict(n_train=None, batch=1024, epochs=30),
            "small": dict(n_train=20_000, batch=256, epochs=60)}
METHODS = ["base", "dust", "frozen", "ste", "mlp"]


class Circuit(nn.Module):
    """미분 불가 회로: 문턱 비트 -> 4입력 조회표. 출력 [..., LUTS]."""

    def __init__(self):
        super().__init__()
        self.lin = nn.Linear(WIDTH, LUTS * LUT_IN)
        self.table = nn.Parameter(torch.randn(LUTS, 2 ** LUT_IN))
        self.register_buffer("weight2", 2 ** torch.arange(LUT_IN))             # 비트 -> 주소
        self.register_buffer("index", torch.arange(LUTS))

    def address(self, z):
        return ((z > 0).long().unflatten(-1, (LUTS, LUT_IN)) * self.weight2).sum(-1)

    def lookup(self, address):
        return self.table[self.index, address]

    def forward(self, x):
        return self.lookup(self.address(self.lin(x)))

    def ste_forward(self, x):
        """ste 대조군: 순전파 값은 forward와 같고, 역전파는 계단 함수를 sigmoid처럼 취급한다."""
        z = self.lin(x)
        soft = torch.sigmoid(z)
        bit = ((z > 0).float() + soft - soft.detach()).unflatten(-1, (LUTS, LUT_IN))
        codes = ((torch.arange(2 ** LUT_IN, device=z.device).unsqueeze(1) // self.weight2) % 2).bool()  # [16,4]
        prob = torch.where(codes, bit.unsqueeze(-2), 1 - bit.unsqueeze(-2)).prod(-1)                    # [B,LUTS,16]
        return (prob * self.table).sum(-1)


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm, self.lin = nn.LayerNorm(WIDTH), nn.Linear(WIDTH, WIDTH)

    def forward(self, h):
        return h + F.silu(self.lin(self.norm(h)))


class Net(nn.Module):
    def __init__(self, method, seed):
        super().__init__()
        self.method = method
        torch.manual_seed(seed)                       # 본류 초기값은 방식과 무관하게 동일
        self.inp = nn.Linear(54, WIDTH)
        self.blocks = nn.ModuleList([Block() for _ in range(4)])
        self.head = nn.Linear(WIDTH, 7)
        if method == "base":
            return
        torch.manual_seed(seed + 1000)
        self.fuse = nn.Linear(WIDTH + LUTS, WIDTH)
        if method == "mlp":
            self.branch = nn.Sequential(nn.Linear(WIDTH, LUTS * LUT_IN), nn.SiLU(), nn.Linear(LUTS * LUT_IN, LUTS))
        else:
            self.branch = Circuit()
            if method == "frozen":
                self.branch.requires_grad_(False)

    def front(self, x):
        h = self.blocks[0](F.silu(self.inp(x)))
        # 분기 입력은 detach: 분기를 거쳐 본류 앞층으로 가는 기울기도 없다
        return self.blocks[1](h), F.layer_norm(h.detach(), (WIDTH,))

    def tail(self, h, o):
        """합류 이후. h에 섭동 차원 K가 없어도 o의 [K,B,LUTS]에 맞춰 늘린다."""
        if o is not None:
            h = h.expand(*o.shape[:-1], WIDTH)
            h = h + self.fuse(torch.cat([h, o], dim=-1))
        return self.head(self.blocks[3](self.blocks[2](h)))

    def forward(self, x):
        h, tap = self.front(x)
        if self.method == "base":
            o = None
        elif self.method == "mlp":
            o = self.branch(tap)
        elif self.method == "ste":
            o = self.branch.ste_forward(tap)
        else:                                         # dust, frozen: 회로는 autograd 밖에서 계산
            with torch.no_grad():
                o = self.branch(tap)
        return self.tail(h, o)


@torch.no_grad()
def dust_grads(net, x, y):
    """회로의 W, t, LUT 기울기를 섭동만으로 추정해 .grad에 채운다."""
    c = net.branch
    h, tap = net.front(x)
    z = c.lin(tap)                                              # [B, LUTS*4]
    nz = torch.randn(K, *z.shape, device=z.device)
    no = torch.randn(K, len(x), LUTS, device=z.device)
    o = c.lookup(c.address(z + SIGMA_Z * nz)) + SIGMA_O * no    # [K,B,LUTS]: 비트가 뒤집히고 출력이 흔들린다
    logits = net.tail(h, o)
    loss = F.cross_entropy(logits.flatten(0, 1), y.repeat(K), reduction="none").view(K, len(x))
    r = (loss - loss.mean(0)).unsqueeze(-1) / (K - 1)           # 샘플별 평균 대비 loss 증감
    gz = (r * nz).sum(0) / SIGMA_Z                              # [B, LUTS*4]
    go = (r * no).sum(0) / SIGMA_O                              # [B, LUTS]
    c.lin.weight.grad = gz.T @ tap / len(x)
    c.lin.bias.grad = gz.mean(0)
    cell = c.index * 2 ** LUT_IN + c.address(z)                 # 섭동 없는 주소에 해당하는 LUT 칸
    c.table.grad = torch.zeros(c.table.numel(), device=z.device).index_add_(
        0, cell.flatten(), go.flatten() / len(x)).view_as(c.table)


def load_data():
    d = fetch_covtype()
    x = torch.tensor(d.data, dtype=torch.float32)
    y = torch.tensor(d.target, dtype=torch.long) - 1
    perm = torch.randperm(len(x), generator=torch.Generator().manual_seed(0))
    n_te, n_va = len(x) // 5, len(x) * 16 // 100
    te, va, tr = perm[:n_te], perm[n_te:n_te + n_va], perm[n_te + n_va:]
    mean, std = x[tr, :10].mean(0), x[tr, :10].std(0)
    x[:, :10] = (x[:, :10] - mean) / std                       # 연속 특징 10개만 표준화, 나머지 44개는 0/1
    return [(x[i].to(DEVICE), y[i].to(DEVICE)) for i in (tr, va, te)]


@torch.no_grad()
def accuracy(net, x, y):
    return sum((net(x[i:i + 8192]).argmax(-1) == y[i:i + 8192]).sum().item() for i in range(0, len(x), 8192)) / len(x)


def train(method, seed, data, cfg, circuit_lr=LR):
    """반환: (val이 가장 좋았던 epoch의 test 정확도, 그때의 val 정확도)."""
    (xtr, ytr), va, te = data
    if cfg["n_train"]:
        xtr, ytr = xtr[:cfg["n_train"]], ytr[:cfg["n_train"]]
    net = Net(method, seed).to(DEVICE)
    circuit = set(net.branch.parameters()) if method == "dust" else set()   # dust 회로만 학습률을 따로 둔다
    groups = [{"params": [p for p in net.parameters() if p.requires_grad and p not in circuit]}]
    if circuit:
        groups.append({"params": list(net.branch.parameters()), "lr": circuit_lr})
    opt = torch.optim.AdamW(groups, lr=LR, weight_decay=WD)
    steps = len(xtr) // cfg["batch"]
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps * cfg["epochs"])
    order = torch.Generator().manual_seed(seed)
    torch.manual_seed(seed + 2000)                             # 섭동 노이즈
    best_val, best_test = 0.0, 0.0
    for epoch in range(cfg["epochs"]):
        perm = torch.randperm(len(xtr), generator=order).to(DEVICE)
        for i in range(steps):
            idx = perm[i * cfg["batch"]:(i + 1) * cfg["batch"]]
            x, y = xtr[idx], ytr[idx]
            opt.zero_grad()
            F.cross_entropy(net(x), y).backward()
            if method == "dust":
                if epoch == 0 and i == 0:                      # 섭동 영역에 역전파가 안 들어갔는지 확인
                    assert all(p.grad is None for p in net.branch.parameters())
                dust_grads(net, x, y)
            opt.step()
            sched.step()
        val = accuracy(net, *va)
        if val > best_val:
            best_val, best_test = val, accuracy(net, *te)
    return best_test, best_val


CIRCUIT_LRS = [3e-4, 1e-4, 3e-5, 1e-5]


def tune(data, seeds, smoke):
    """dust 회로 학습률을 val 정확도로만 고른 뒤(평가에 안 쓰는 seed 100), base/frozen/dust를 비교한다."""
    for name, cfg in SETTINGS.items():
        if smoke:
            cfg = {**cfg, "epochs": 1}
        val = {}
        for lr in CIRCUIT_LRS:
            val[lr] = train("dust", 100, data, cfg, lr)[1]          # test 값은 버린다
            print(f"[{name}] 선택용 circuit_lr {lr:g}: val {val[lr]:.4%}", flush=True)
        best = max(val, key=val.get)
        print(f"[{name}] 선택된 circuit_lr = {best:g}")
        acc = {m: [] for m in ("base", "frozen", "dust")}
        for seed in range(seeds):
            for m in acc:
                test, v = train(m, seed, data, cfg, best)
                acc[m].append(test)
                print(f"[{name}] seed {seed} {m:7s} test {test:.4%} (val {v:.4%})", flush=True)
        if seeds < 2:
            continue
        print(f"\n=== {name} 요약 (width {WIDTH}, circuit_lr {best:g}) ===")
        for m, v in acc.items():
            print(f"{m:7s} {np.mean(v):.4%} +- {np.std(v, ddof=1):.4%}")
        for other in ("base", "frozen"):
            d = np.array(acc["dust"]) - np.array(acc[other])
            p = stats.ttest_rel(acc["dust"], acc[other]).pvalue
            print(f"dust - {other:6s}: {d.mean() * 100:+.3f}%p, 이긴 seed {(d > 0).sum()}/{seeds}, p={p:.3g}")
        print(flush=True)


def main():
    global WIDTH
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--smoke", action="store_true")    # 1 epoch, seed 1개로 동작만 확인
    ap.add_argument("--tune-circuit-lr", action="store_true")  # dust 회로 학습률을 val로 골라 비교
    ap.add_argument("--width", type=int, default=WIDTH)  # 본류 폭. 좁히면 분기가 기여할 여지가 커진다
    a = ap.parse_args()
    WIDTH = a.width
    data = load_data()
    print(f"train/val/test = {[len(d[0]) for d in data]}, width {WIDTH}")

    # 자체 점검: ste의 순전파 값이 회로 값과 같아야 공정한 비교가 된다
    c = Circuit().to(DEVICE)
    probe = torch.randn(8, WIDTH, device=DEVICE)
    assert torch.allclose(c(probe), c.ste_forward(probe), atol=1e-4)

    if a.tune_circuit_lr:
        tune(data, 1 if a.smoke else a.seeds, a.smoke)
        return

    for name, cfg in SETTINGS.items():
        if a.smoke:
            cfg = {**cfg, "epochs": 1}
        seeds = 1 if a.smoke else a.seeds
        acc = {m: [] for m in METHODS}
        for seed in range(seeds):
            for m in METHODS:
                test, val = train(m, seed, data, cfg)
                acc[m].append(test)
                print(f"[{name}] seed {seed} {m:7s} test {test:.4%} (val {val:.4%})", flush=True)
        if seeds < 2:
            continue
        print(f"\n=== {name} 요약 (test 정확도) ===")
        for m in METHODS:
            v, b = np.array(acc[m]), np.array(acc["base"])
            line = f"{m:7s} {v.mean():.4%} +- {v.std(ddof=1):.4%}"
            if m != "base":
                line += f"  base 대비 {(v - b).mean() * 100:+.3f}%p, 이긴 seed {(v > b).sum()}/{seeds}, p={stats.ttest_rel(v, b).pvalue:.3g}"
            print(line)
        for other in ("frozen", "ste", "mlp"):
            d = np.array(acc["dust"]) - np.array(acc[other])
            print(f"dust - {other:6s}: {d.mean() * 100:+.3f}%p, p={stats.ttest_rel(acc['dust'], acc[other]).pvalue:.3g}")
        print(flush=True)


if __name__ == "__main__":
    main()


# ===== 실험 결과 (RTX 4060 Laptop, seed 5개, test 정확도 평균 +- 표준편차) =====
#            full (학습 371,849개, 30 epoch)          small (학습 20,000개, 60 epoch)
#   base     96.460 +- 0.028                          86.011 +- 0.075
#   dust     96.253 +- 0.016  (base 대비 -0.207%p)    85.582 +- 0.140  (-0.428%p)
#   frozen   96.276 +- 0.052  (-0.184%p)              85.815 +- 0.144  (-0.196%p)
#   ste      95.910 +- 0.069  (-0.550%p)              84.575 +- 0.068  (-1.436%p)
#   mlp      96.353 +- 0.076  (-0.107%p)              86.192 +- 0.129  (+0.181%p, p=0.073)
#   paired t-test: dust - frozen  full -0.023 (p=0.26),     small -0.233 (p=0.064)
#                  dust - ste     full +0.343 (p=0.0002),   small +1.008 (p=0.0001)
#
# 결론: 섭동 회로를 덧붙여도 base보다 나아지지 않았다 (두 조건 모두 이긴 seed 0/5).
#       섭동으로 학습한 회로는 무작위로 고정한 회로(frozen)보다도 낫지 않았다.
#       ste보다는 확실히 낫지만, 셋 다 base보다 낮아서 "성능 향상"의 근거는 아니다.
#
# 진단 (seed 0, 3 epoch 함께 학습한 뒤 본류를 고정하고 회로만 섭동으로 300 step, 학습 데이터 5만 개의 손실):
#   회로 출력을 샘플끼리 섞으면 손실 0.312 -> 0.739 : 본류는 회로 출력을 실제로 쓰고 있다
#   회로만 섭동 학습하면 손실 0.312 -> 0.273        : 섭동 추정 자체는 회로를 학습시킨다
#   즉 학습은 되지만, 본류가 함께 학습될 때는 무작위 회로 대비 최종 정확도 이득이 없다.
# 한계: 데이터셋 1개, K/sigma/LUT 크기는 튜닝하지 않음.


# ===== 실험 결과 2: 본류 폭을 32로 좁힘 (--width 32, 나머지 조건 동일) =====
#            full                                     small
#   base     85.964 +- 0.282                          78.827 +- 0.585
#   dust     84.998 +- 0.308  (base 대비 -0.966%p)    78.129 +- 0.153  (-0.697%p)
#   frozen   86.595 +- 0.564  (+0.631%p, p=0.075)     78.534 +- 0.300  (-0.293%p)
#   ste      86.896 +- 0.248  (+0.932%p, p=0.010)     78.716 +- 0.248  (-0.111%p)
#   mlp      86.876 +- 0.458  (+0.912%p, p=0.011)     78.915 +- 0.611  (+0.088%p)
#   paired t-test: dust - frozen  full -1.597 (p=0.004),    small -0.405 (p=0.11)
#                  dust - ste     full -1.898 (p=0.0001),   small -0.587 (p=0.026)
#
# 결론: 폭을 좁히자 full에서는 분기가 도움이 되는 조건이 됐다 (ste, mlp가 base를 5/5 seed에서 이김).
#       그런데 dust는 두 조건 모두 가장 낮았고, 회로를 무작위로 고정한 것보다도 나빴다.
#       즉 이 설정에서 섭동 학습은 회로를 도움이 되게 만들지 못하고 오히려 방해했다.
# 가설(미검증): 잡음 섞인 추정 기울기를 AdamW가 같은 크기의 걸음으로 바꿔 회로 출력이 계속 흔들리고,
#       본류가 그 움직이는 특징을 따라가느라 손해를 본다. 회로 학습률, K, sigma는 튜닝하지 않았다.


# ===== 실험 결과 3: 폭 32, dust 회로 학습률을 val로 선택 (--width 32 --tune-circuit-lr) =====
#   선택용 val (seed 100)    3e-4      1e-4      3e-5      1e-5
#     full                  85.547    86.625    86.832    87.061  -> 1e-5 선택 (격자의 가장 낮은 값)
#     small                 78.506    78.698    78.875    78.864  -> 3e-5 선택
#   test                   full                                   small
#   base     85.964 +- 0.282                          78.827 +- 0.585
#   frozen   86.595 +- 0.564                          78.534 +- 0.300
#   dust     86.575 +- 0.526                          78.500 +- 0.386
#   dust - base      +0.611 (4/5, p=0.077)                  -0.327 (0/5, p=0.027)
#   dust - frozen    -0.020 (1/5, p=0.68)                   -0.034 (3/5, p=0.65)
#
# 결론: 학습률을 낮추면 dust의 손해는 없어지지만 frozen과 같아진다. 회로를 적게 학습시킬수록 좋았으므로
#       full에서 base를 앞선 +0.6%p는 무작위 회로 특징의 효과이고, 섭동 학습이 더한 것은 없다.
