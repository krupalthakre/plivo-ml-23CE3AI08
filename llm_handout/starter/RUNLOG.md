# Run Log

All runs are trained for 2,000 steps and evaluated on `dev_eval.txt` using CPU only.
The final configuration uses a batch size of 16 and a peak learning rate of 6e-4, matching the implementation in train.py.

## Run 0: Baseline Model

* **Hypothesis**: Baseline mediocre GPT. Uses raw byte-level tokenizer (vocab 256), standard Adam optimizer with constant LR 3e-4, no learning rate schedule/warmup/weight decay, absolute positional embeddings, and LayerNorm.
* **What changed**: N/A (Baseline)
* **Parameters**: 1,339,840
* **Training Loss (Final)**: 1.7315
* **Dev BPB (Bits Per Byte)**: 2.3718
* **Conclusion**: Baseline is extremely mediocre. The model uses 3 tokens per Hindi character, consuming the 128-token context window very quickly. Learning is slow due to constant LR and lack of weight decay.

## Run 1: Custom BPE Tokenizer + Weight Tying

* **Hypothesis**: Replacing the byte-level tokenizer with a custom BPE tokenizer (vocab size 2048) trained on `train_corpus.txt` will compress sequence lengths (representing ~3x more text in the same 128-token window). Weight tying will prevent parameter explosion from the larger vocabulary size.
* **What changed**:
  - Trained BPE tokenizer on `train_corpus.txt` with vocab size 2048.
  - Replaced `tokenizer.py` with custom BPE implementation containing word-level caching and byte fallback.
  - Set `tie_weights = True` in `model.py` Config class.
* **Parameters**: 1,585,600
* **Training Loss (Final)**: 4.3456 (note: loss is higher because vocab size is 2048 instead of 256, but total information predicted per token is higher).
* **Dev BPB (Bits Per Byte)**: 2.1067 (down from 2.3718)
* **Conclusion**: Major success! BPE compressed the dev set tokens by 3.0x (from 159,225 to 53,183 tokens), meaning the model sees a much wider context. Bpb dropped significantly. The training loss curve indicates the model is still learning and could benefit from a proper learning rate schedule and better optimization.

## Run 2: BPE + Weight Tying + AdamW & Cosine LR Schedule

* **Hypothesis**: Upgrading the training loop to AdamW with cosine decay, linear warmup, and gradient clipping will improve convergence and lower dev bpb.
* **What changed**:
  - Upgraded optimizer to `AdamW` (betas = 0.9, 0.95, weight decay = 0.1).
  - Implemented cosine learning rate decay with a 200-step warmup.
  - Set peak learning rate to `6e-4`.
  - Added gradient norm clipping at `1.0`.
* **Parameters**: 1,585,600
* **Training Loss (Final)**: 4.3531
* **Dev BPB (Bits Per Byte)**: 2.1087 (slightly higher than Run 1's 2.1067)
* **Conclusion**: The dev bpb is slightly higher than Run 1. This suggests that a learning rate of `6e-4` with a small batch size of 8 might be slightly unstable or that weight decay of `0.1` is too aggressive for a model of this size. We should try increasing the batch size to 16, lowering weight decay to `0.01`, and implementing modern model architecture improvements (RMSNorm, RoPE, no bias).

## Run 3: BPE + Weight Tying + Modern Architecture (RoPE, RMSNorm, No Bias, 5 Layers) + Improved Optimizer/Hyperparams

* **Hypothesis**: Scaling the model to 5 layers, implementing RMSNorm/RoPE/No Bias to save parameters, increasing the batch size to 16, and lowering weight decay to 0.01 will improve stability, optimization, and representational capacity, leading to a much lower dev bpb.
* **What changed**:
  - Replaced absolute positional embeddings with Rotary Position Embeddings (RoPE).
  - Replaced LayerNorm with RMSNorm.
  - Disabled all linear layer biases.
  - Scaled the model capacity: increased layers from 4 to 5 (`n_layer = 5`) and attention heads from 4 to 5 (`n_head = 5`).
  - Set batch size to 16 (`--batch 16`).
  - Reduced AdamW weight decay to `0.01`.
* **Parameters**: 1,865,440 (under 2,000,000 cap)
* **Training Loss (Final)**: 3.6482
* **Dev BPB (Bits Per Byte)**: 1.8596 (down from 2.1087)
* **Conclusion**: Major breakthrough! The modern architecture improvements and larger batch size allowed the model to train extremely efficiently on CPU. The dev bpb dropped significantly to 1.8596. Disabling biases and using RMSNorm kept parameters low enough to fit a 5-layer model, while BPE allowed the model to see much larger contexts. This is our final best model.



