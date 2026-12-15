# Nori 1.5 weights (62M, v11.8.4)

`nori-1-5-62m-v11.8.4-tier3-299k.pt` is the released Nori 1.5 checkpoint: about 62.6M parameters, training run
v11.8.4, tier 3, optimizer step 299,000, slow 0.9999 EMA weights, with `model_v4_inference.json` stored inside.
It is stored with Git LFS; `git lfs pull` fetches it if the clone left a pointer file.

sha256 `f861d31cb9f67ca98e06b8016a8cfd9508de4cb02fcb965599056ae0976b4edb`

```python
from synthefy_nori import NoriRegressor
model = NoriRegressor(model_path="checkpoints/nori-1-5-62m-v11.8.4-tier3-299k.pt")
```

Needs `synthefy-nori>=0.26.0` (this branch is that release plus these files). This branch is for customers and is
not merged into `main`.
