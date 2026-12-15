# SmallLLM

Small GPT-style LLM (TinyStories, 1 epoch) for testing NPU porting via ONNX.

```
conda create -n small_llm python=3.11
pip install torch transformers datasets onnx onnxruntime onnxscript
python small_llm1_default.py [--samples N]   # one file per variant, each standalone
```

1. small_llm1_default.py: baseline (static `[1,128]` ONNX input)
2. small_llm2_kvcache.py: + KV-cache (`past_k_i`/`past_v_i` in, `present_k_i`/`present_v_i` out)
3. small_llm3_moe.py: + MoE FFN (4 experts, top-2, dense dispatch)
4. small_llm4_prefill.py: + prefill/decode split (two static-shape ONNX graphs, fixed cache buffer)
5. small_llm5_linear_attention.py: + linear attention (constant-size state instead of K/V cache)
6. small_llm6_gqa.py: + GQA (4 query heads, 2 KV heads)
7. small_llm7_rope.py: + RoPE
8. small_llm8_rmsnorm.py: + RMSNorm, pre-norm
9. small_llm9_swiglu.py: + SwiGLU
10. small_llm10_deep.py: + deeper blocks (3 attention + 3 MLP layers per block, each with a residual)
11. small_llm11_dust.py: standalone experiment (not the LLM): 5-layer dense net trained only with [Dust](https://qlabs.sh/research/dust) perturbations, compared with backprop (`--steps N`)
11b. small_llm11_dust2_multilayer.py: 11 with all layers perturbed at once (vs one layer at a time) and compared against both
11c. small_llm11_dust3_multilayer.py: all-layer Dust vs backprop on California Housing (10-layer dense net, needs `pip install scikit-learn`)
11d. small_llm11_dust4_hybrid.py: ways of mixing Dust and backprop on the same task; no clear gain over backprop alone
13. small_llm13_perturb_circuit.py: a threshold + lookup-table circuit trained only by perturbation, added as a side branch (Covertype); perturbation training gave no gain over a frozen random circuit (`--seeds N`, `--smoke`)

Each .py file ends with its experiment results (in Korean).
12. small_llm12_calculator.py: version 10 + calculator module (the Dust-trained net of 11, frozen): fed from block 1, concatenated back before block 4

bench_dense5.py: CPU vs GPU timing of the 5-layer dense net from 11

ONNX models: https://huggingface.co/softandsweet/SmallLLM
