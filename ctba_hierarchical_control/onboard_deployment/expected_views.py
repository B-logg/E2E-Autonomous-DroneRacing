#!/usr/bin/env python3
"""What the simulator's camera sees from a few known spots on the real track: the field
check for camera tilt, field of view, image orientation and the track layout.

Put the drone on the same spot, run GateNet, and compare its mask with these.  The gate
outline must be in the same place to within a few pixels at 64x64; a mirror image, an
upside-down image, a gate too high/low (tilt) or too big/small (field of view, distance)
must be fixed before flying.

    ../.venv/bin/python onboard_deployment/expected_views.py --out deploy_bundle/expected_views

Writes <name>_64.png (policy input, 64x64) and <name>_240x320.png (GateNet resolution) and
a contact sheet `expected_views.png`.  Spots (G1 = the start gate):
    launch      on the floor, 1.9 m before G1, centred, facing it        (where every flight starts)
    launch_l/r  the same, 0.15 m left / right                           (the start tolerance)
    g1_1m       1.0 m before G1, at its centre height (1.25 m), level    (hand-held check)
"""
from __future__ import annotations

import argparse
import pathlib
import struct
import sys
import zlib

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent.parent / "direct_motor_control"))


def write_png(path, img):
    img = np.ascontiguousarray(img.astype(np.uint8))
    h, w = img.shape
    raw = b"".join(b"\x00" + img[r].tobytes() for r in range(h))

    def chunk(t, d):
        c = struct.pack(">I", len(d)) + t + d
        return c + struct.pack(">I", zlib.crc32(t + d) & 0xFFFFFFFF)

    path.write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 0, 0, 0, 0))
                     + chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b""))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=pathlib.Path, default=pathlib.Path("expected_views"))
    ap.add_argument("--track", default="team44up")
    ap.add_argument("--tilt", type=float, default=30.0)
    args = ap.parse_args()

    import jax
    import jax.numpy as jnp
    from ctba import airframe as A, camera as CAM, tasks
    from skydreamer.dynamics import euler_to_quat, quat_to_matrix

    ccfg = tasks.make_config(f"ce_{args.track}")
    tr, spec = ccfg.base.track, ccfg.camera
    with jax.default_device(jax.devices("cpu")[0]), jax.transfer_guard("allow"):
        g_pos, g_yaw = np.asarray(tr.pos[0]), float(tr.yaw[0])
        fwd = np.array([np.cos(g_yaw), np.sin(g_yaw), 0.0])
        right = np.array([-np.sin(g_yaw), np.cos(g_yaw), 0.0])
        rest = A.rest_altitude()
        spots = {
            "launch": (g_pos - 1.9 * fwd, -rest),
            "launch_l": (g_pos - 1.9 * fwd - 0.15 * right, -rest),
            "launch_r": (g_pos - 1.9 * fwd + 0.15 * right, -rest),
            "g1_1m": (g_pos - 1.0 * fwd, float(g_pos[2])),
        }
        c_e = jnp.array([0.0, np.radians(args.tilt), 0.0])
        q = euler_to_quat(0.0, 0.0, g_yaw)
        args.out.mkdir(parents=True, exist_ok=True)
        tiles = []
        for name, (p, z) in spots.items():
            p = np.array([p[0], p[1], z])
            p_cam = jnp.asarray(p) + quat_to_matrix(q)[:, 0] * A.cam_offset()
            m64 = np.asarray(CAM.render_mask(p_cam, q, c_e, tr, spec, 64, 64, 0.0)) > 0.5
            m240 = np.asarray(CAM.render_mask(p_cam, q, c_e, tr, spec, 240, 320, 0.0)) > 0.5
            write_png(args.out / f"{name}_64.png", m64 * 255)
            write_png(args.out / f"{name}_240x320.png", m240 * 255)
            big = np.kron(m64, np.ones((4, 4))) * 255
            big[0, :] = big[-1, :] = big[:, 0] = big[:, -1] = 128
            tiles.append(big)
            print(f"{name:<9} camera at NED {np.round(np.asarray(p_cam), 2)}  gate pixels 64x64: {int(m64.sum())}")
        write_png(args.out / "expected_views.png", np.concatenate(tiles, 1))
    print(f"wrote {args.out}  (64x64 tiles left to right: {', '.join(spots)}; row 0 = top of the image)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
