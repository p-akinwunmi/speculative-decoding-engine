# AGENTS.md — speculative-decoding-engine

## Invariants
- All core kernels in `src/speculative_engine/` must be pure, stateless functions compatible with `jax.jit` and `jax.vmap`.
- Token IDs, `parent_indices`, `block_tables`, and `context_lens` must strictly use `jnp.int32`.
- Probability distributions and KV tensors must use `jnp.float32`.
- Unused/padded slots in `block_tables` and `emitted_tokens` must use `-1`.

## Commands
- Run tests: `.\.venv\Scripts\python.exe -m pytest -v`
- Run benchmark: `.\.venv\Scripts\python.exe benchmarks\bench_speculative_speedup.py`