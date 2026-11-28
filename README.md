# speculative-decoding-engine

Exact speculative decoding verification, tree-structured causal masking, and paged KV-cache rollback implemented in pure, XLA-compilable JAX (`jax.jit`, `jax.vmap`, `jax.lax.scan`).

## Architecture
- **`src/speculative_engine/rejection_sampling.py`**: Multi-step Leviathan et al. verification with prefix-AND acceptance masks and normalized residual sampling $\text{norm}(\max(0, p - q))$ for exact distributional parity.
- **`src/speculative_engine/tree_attention.py`**: Transitive parent-pointer ancestor closures generating `[M, prefix_len + M]` tree causal masks and exact RoPE `position_ids`.
- **`src/speculative_engine/kv_rollback.py`**: Paged KV-pool compaction and $O(1)$ block-table reclamation resetting rejected trailing slots to `-1`.

## Quickstart & Verification
```powershell
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
.\.venv\Scripts\python.exe -m pytest -v
.\.venv\Scripts\python.exe benchmarks\bench_speculative_speedup.py