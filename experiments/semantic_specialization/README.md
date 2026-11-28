# Semantic specialization

[Inspect model](inspect_model.ipynb) displays the TinyLlama hidden-state shapes for a sample PM message. Use the root Windows CUDA environment, then open the notebook or run the module from the repository root. [Shared environment setup](../README.md)

```powershell
uv run --locked --extra cuda python -m experiments.semantic_specialization.inspect_model
```

TinyLlama loads from the Hugging Face cache when available. Set `HF_HUB_OFFLINE=1` to require a cached model.

[SwiGLU interventions](interventions.ipynb) uses the shared CUDA notebook kernel and a pinned TinyLlama revision from the local cache. It captures activations, plots a heatmap, and compares next-token predictions and greedy output before and after ablating one neuron at one prompt token. The [PM SFT instructions](../pm_sft/README.md#reproduce) show how to cache the pinned revision. The standalone activation extraction, probing, and evaluation notebooks are placeholders.
