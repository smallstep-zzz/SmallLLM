# SmallLLM

Small GPT-style LLM (TinyStories, 1 epoch) for testing NPU porting via ONNX.

```
conda create -n small_llm python=3.11
pip install torch transformers datasets onnx onnxruntime onnxscript
python small_llm.py --variant {1,2,3}   # writes small_llm_v{N}.onnx
```

1. baseline (static `[1,128]` ONNX input)
2. + KV-cache (`past_k_i`/`past_v_i` in, `present_k_i`/`present_v_i` out)
3. + KV-cache + MoE FFN (4 experts, top-2, dense dispatch)

ONNX models: https://huggingface.co/softandsweet/SmallLLM
