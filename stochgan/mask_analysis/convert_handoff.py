"""StochGAN v4 handoff (G_flax.npz, HWIO; u64/u32 already in flax ConvTranspose form) -> the npz that
skydreamer/gan.py loads (conv{i}.w / conv{i}.b, PyTorch layouts), then a check against test_vectors.npz
through gan.py's own JAX forward.

    python convert_handoff.py <G_flax.npz> <test_vectors.npz> <out.npz>
"""
import pathlib; ROOT = next(p for p in pathlib.Path(__file__).resolve().parents if (p / "direct_motor_control").is_dir())
import sys
import numpy as np

src, vec, dst = sys.argv[1:4]
z = np.load(src, allow_pickle=False)
names = ["c7s1_32", "d64", "d128"] + [f"R{i}/conv{j}" for i in range(6) for j in (1, 2)] + ["u64", "u32", "c7s1_1"]
out = {}
for i, n in enumerate(names):
    k = z[f"{n}/kernel"].astype(np.float32)
    if n in ("u64", "u32"):      # flax kernel = torch ConvTranspose2d weight (in,out,kh,kw), spatially flipped, as HWIO
        w = k[::-1, ::-1].transpose(2, 3, 0, 1)
    else:                        # HWIO -> OIHW
        w = k.transpose(3, 2, 0, 1)
    out[f"conv{i}.w"] = np.ascontiguousarray(w)
    out[f"conv{i}.b"] = z[f"{n}/bias"].astype(np.float32)
np.savez(dst, **out)

sys.path.insert(0, f"{ROOT}/direct_motor_control")
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
from skydreamer import gan  # noqa: E402

params = gan.load(dst)
v = np.load(vec, allow_pickle=False)
m = (v["mask_in"] > 0).astype(np.float32)
x = jnp.stack([2 * jnp.asarray(m) - 1, jnp.asarray(v["noise"], jnp.float32)], 1)     # (N, 2, 64, 64)
y = np.asarray(jax.vmap(lambda a: gan.generator(params, a)[0])(x))
dy = float(np.abs(y - v["out_tanh"].reshape(y.shape)).max())
flip = int(((y > 0).astype(np.uint8) != v["out_binary"].reshape(y.shape)).sum())
print(f"{dst}: max |tanh diff| {dy:.2e}, flipped {flip} / {y.size}")
sys.exit(0 if flip == 0 else 1)
