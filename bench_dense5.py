"""11번의 5층 Dense를 CPU와 GPU에서 돌려 시간을 비교한다.  실행: python bench_dense5.py [--repeat N]

측정 항목 (각각 1회 실행 시간의 중앙값, ms):
  - 추론(forward): 배치 1, 256, 65536
  - 학습 1스텝 (배치 256): 역전파 / Dust (층당 섭동 256번)
  - ONNX Runtime CPU 추론 (배치 1): 11번을 실행해 만든 ONNX가 있을 때만
GPU는 비동기로 실행되므로 시간을 잴 때마다 synchronize로 끝날 때까지 기다린다.
다른 프로그램이 CPU/GPU를 쓰고 있으면 숫자가 달라지므로 한가할 때 실행한다.
"""
import argparse
import time
from pathlib import Path

import numpy as np
import torch

import small_llm11_dust as m   # Dense5, 데이터 생성, Dust/역전파 기울기를 그대로 사용


def measure(fn, device, repeat, warmup=10):
    """fn 1회 실행 시간(ms)의 중앙값. 처음 warmup번은 초기화 비용이 섞이므로 버린다."""
    times = []
    for i in range(warmup + repeat):
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        fn()
        if device.type == "cuda":
            torch.cuda.synchronize()
        if i >= warmup:
            times.append((time.perf_counter() - t0) * 1000)
    return float(np.median(times))


def bench(device, repeat):
    """한 장치에서 모든 항목을 재서 {항목 이름: ms}로 돌려준다."""
    m.DEVICE = device                      # make_batch가 이 장치에 데이터를 만든다
    torch.manual_seed(0)
    model = m.Dense5().to(device)
    gen = torch.Generator(device).manual_seed(0)
    opt = torch.optim.SGD(model.parameters(), lr=m.LR, momentum=m.MOMENTUM)
    result = {}
    for n in (1, 256, 65536):
        x, _ = m.make_batch(n, gen)

        @torch.no_grad()
        def forward():
            model(x)
        result[f"forward, batch {n}"] = measure(forward, device, repeat)

    x, y = m.make_batch(m.BATCH, gen)
    for name, grad_fn in (("backprop", m.backprop_grads), ("Dust", m.dust_grads)):
        def step():
            grad_fn(model, x, y)
            opt.step()
        result[f"train step, {name}"] = measure(step, device, repeat)
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeat", type=int, default=200)
    repeat = ap.parse_args().repeat

    cpu = bench(torch.device("cpu"), repeat)
    print(f"CPU threads: {torch.get_num_threads()}")
    assert torch.cuda.is_available(), "CUDA GPU가 없어 비교할 수 없습니다."
    gpu = bench(torch.device("cuda:0"), repeat)
    print(f"GPU: {torch.cuda.get_device_name(0)}\n")

    print(f"{'item':24s} {'CPU ms':>10s} {'GPU ms':>10s} {'CPU/GPU':>8s}")
    for k in cpu:
        print(f"{k:24s} {cpu[k]:10.4f} {gpu[k]:10.4f} {cpu[k] / gpu[k]:8.2f}")

    onnx = Path(m.ONNX)
    if onnx.exists():
        import onnxruntime as ort
        sess = ort.InferenceSession(str(onnx), providers=["CPUExecutionProvider"])
        feed = {"ab": np.array([[0.3, -0.7]], dtype=np.float32)}
        ms = measure(lambda: sess.run(None, feed), torch.device("cpu"), repeat)
        print(f"{'onnxruntime, batch 1':24s} {ms:10.4f}")


if __name__ == "__main__":
    main()


# ===== 실험 결과 =====
# 11번의 5층 Dense(폭 64), RTX 4060 Laptop, CPU 스레드 10개, 200회 반복의 중앙값(ms), 다른 GPU 작업이 없는 상태에서 측정.
#     항목                        CPU       GPU     빠른 쪽
#     추론, 배치 1               0.055     0.501    CPU 약 9배
#     추론, 배치 256             0.382     0.356    비슷
#     추론, 배치 65536          15.52      1.68     GPU 약 9배
#     학습 1스텝, 역전파          1.23      1.66     CPU 약 1.4배
#     학습 1스텝, Dust          106.2      5.25     GPU 약 20배
#     onnxruntime(CPU), 배치 1   0.014
# - 작은 작업(배치 1, 역전파 1스텝)은 GPU 호출 오버헤드가 계산보다 커서 CPU가 빠르거나 비슷하다.
# - 작은 작업의 값은 실행마다 크게 흔들렸다(예비 측정에서는 GPU 추론 배치 1이 0.19ms, 역전파 학습은 GPU가 더 빨랐다).
#   노트북 GPU의 전원/클럭 상태 때문으로 추정하며 확인하지는 않았다. NPU 시간은 재지 않았다.
