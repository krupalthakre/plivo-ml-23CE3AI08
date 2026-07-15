# Notes on Best Configuration

1. Our best configuration uses a custom trained Byte-Pair Encoding (BPE) tokenizer with a vocabulary size of 2048, compressing the English + Hindi text by a factor of 3.07x compared to the raw byte baseline.
2. This compression allows the model's 128-token context window to see approximately 393 bytes of raw text, vastly increasing its historical context.
3. We tie the input embedding and output projection weights, saving 327,680 parameters and enabling us to increase model capacity.
4. Using these saved parameters, we scale the model up to 5 layers, 5 heads, and 160 embedding dimensions, yielding 1,865,440 total parameters (under the 2,000,000 cap).
5. We implement Rotary Position Embeddings (RoPE) to capture relative positional dependencies, saving additional parameters from learnable absolute positional embeddings.
6. We replace LayerNorm with RMSNorm and disable all linear layer biases, which speeds up training on CPU and prevents over-regularization.
7. For optimization, we use the AdamW optimizer with a cosine learning rate decay and linear warmup, peaking at 6e-4 and decaying to 6e-5.
8. We increase the batch size from 8 to 16 to stabilize gradients and apply gradient norm clipping at 1.0 to prevent gradient explosion.
9. The default training CLI in train.py now uses batch size 16 and learning rate 6e-4 to match the documented best configuration.
9. This combined recipe reduces the dev Bits Per Byte (bpb) from the baseline of 2.3718 down to 1.8596.
