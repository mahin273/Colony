# Neural Network Engine

Implemented purely in NumPy (`backend/app/neural/`) without external autograd frameworks.

## Architecture (MVP)

- `obs_v2` (3D): `38 → 32 (tanh) → 16 (tanh) → 12 (tanh)` = `1,980` parameters (`1,248 + 528 + 204`).
- `obs_v1` (2D): `32` inputs (drops altitude, neighbor `rel_z`, resource `dz`, and memory `dz`).
- Outputs: indices `0–8` modulate the 9 discrete actions; `9` scales movement intensity; `10` gates pheromone deposit; `11` controls voluntary extra pool contribution.

## Batched Inference & Standalone Backprop

- Live agents run batched forward passes using stacked `(N, in, out)` tensors via `np.einsum("ni,nio->no", h, w) + b`.
- `backprop.py` and `pretrain.py` support standalone supervised verification (XOR, binary/multiclass classification, central-difference `numerical_gradient_check`) and behavior cloning (`N2_pure_nn_bc`).
