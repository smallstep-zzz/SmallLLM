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

ONNX models: https://huggingface.co/softandsweet/SmallLLM
