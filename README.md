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

ONNX models (versions 1-5): https://huggingface.co/softandsweet/SmallLLM
