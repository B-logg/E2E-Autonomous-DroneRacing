"""Failure GIFs from run_compare's dumped trajectories (no checkpoint needed).

Each flight's camera extrinsics are not in the dump; they are recovered by
replaying evaluate.py's reset with the same key (checked against the stored start).
"""
import pathlib; ROOT = next(p for p in pathlib.Path(__file__).resolve().parents if (p / "direct_motor_control").is_dir())
import json, sys, pathlib
import numpy as np

SD = pathlib.Path(f"{ROOT}/direct_motor_control")
sys.path[:0] = [str(SD), str(SD / 'evaluation'), str(SD / 'third_party/dreamerv3')]
import jax, jax.numpy as jnp
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image

from skydreamer import hardware as H, track as T
from skydreamer.dynamics import quat_to_matrix, CONTROL_DT
from skydreamer.env import reset
from skydreamer.render import render_mask
from skydreamer.embodied_env import SkyDreamer
import visualize as V

SRC = f"{ROOT}/local_only/training_runs/direct_motor_control/compare_7j/7f3M/evaluation_physical_3lap_s20000"
OUT = pathlib.Path(f"{ROOT}/local_only/training_runs/direct_motor_control/failure_gifs")
OUT.mkdir(exist_ok=True)
SEED, N, CHUNK = 20000, 400, 64
DT = CONTROL_DT
REACH = H.REACH
OPEN, WIN = 0.6, 0.6 - REACH

INK, MUTED, TRUE_C, DEC_C, BAD = '#1a1a1a', '#8a8a8a', '#1a1a1a', '#2d7dd2', '#d1495b'
BG = '#f7f7f4'

E = {e['index']: e for e in json.load(open(SRC + '_episodes.json'))}
Z = np.load(SRC + '_traj.npz')
env = SkyDreamer('hw_team', max_steps=3600, seed=SEED)
with jax.transfer_guard('allow'):
    cfg = env.cfg._replace(train_fraction=0.0)
    track = jax.tree.map(np.asarray, cfg.track)
GATES = [(np.asarray(track.pos[g]), float(track.yaw[g])) for g in range(4)]
PTS = H.footprint()
mask_fn = jax.jit(lambda p, q, c: render_mask(p, q, c, cfg.track, 64, 64, T.ERODE_PX['team']))


def camera_extrinsics(i):
    start = (i // CHUNK) * CHUNK
    b = min(CHUNK, N - start)
    with jax.transfer_guard('allow'):
        key = jax.random.split(jax.random.key(SEED + start), b)[i - start]
        st, _ = reset(key, cfg)
        p0, c_e = np.asarray(st.s.p), np.asarray(st.c_e)
    assert np.allclose(p0, E[i]['start']['p'], atol=1e-4), (i, p0, E[i]['start']['p'])
    return c_e


def world_points(p, q):
    R = np.asarray(quat_to_matrix(jnp.asarray(q)))
    return p[:, None, :] + np.einsum('tij,mj->tmi', R, PTS), R


def gates_at(e, n):
    t = np.array(e['gate_times'])
    return np.array([int((t <= (k + 1) * DT + 1e-9).sum()) for k in range(n)])


def to_gate(g, x):
    c, yaw = GATES[g]
    return (x - c) @ H.gate_axes(yaw).T


def make(i, kind, title, lo, hi, focus_gate=None, slow=2, stride=2):
    e = E[i]
    p, q, v, u, dp = (Z[f'{k}_{i}'] for k in ('p', 'q', 'v', 'u', 'dp'))
    n = len(p)
    hi = min(hi, n - 1)
    c_e = camera_extrinsics(i)
    wp, R = world_points(p, q)
    tipalt = -wp[..., 2].max(1)
    alt, dalt = -p[:, 2], -dp[:, 2]
    speed = np.linalg.norm(v, axis=1)
    tilt = np.degrees(np.arccos(np.clip(R[:, 2, 2], -1, 1)))
    gp = gates_at(e, n)
    t = np.arange(n) * DT
    ended = {2: 'hit the floor'}.get(e['cause'], None)

    frames = []
    for k in range(lo, hi + 1, stride):
        fig = plt.figure(figsize=(13.0, 7.6), facecolor=BG)
        gs = fig.add_gridspec(2, 3, height_ratios=[1, 1], width_ratios=[1, 1.25, 1.05])
        axm, axc, axt = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[0, 2])
        axp = fig.add_subplot(gs[1, 0:2]); axi = fig.add_subplot(gs[1, 2])

        # camera view, re-rendered (no noise, delay or GAN)
        pc = p[k] + R[k][:, 0] * H.CAM_FORWARD
        with jax.transfer_guard('allow'):
            m = np.asarray(mask_fn(jnp.asarray(pc, jnp.float32), jnp.asarray(q[k]), jnp.asarray(c_e)))
        axm.imshow(m, cmap='gray_r', vmin=0, vmax=1, interpolation='nearest')
        axm.set_title('camera mask 64x64 (re-rendered)', fontsize=9, color=INK)
        axm.set_xticks([]); axm.set_yticks([])

        img, uv = V.chase_view(p[k], q[k], track, res=256)
        axc.imshow(img, interpolation='nearest')
        if uv is not None and 0 <= uv[0] < 256 and 0 <= uv[1] < 256:
            axc.plot(uv[0], uv[1], 'o', ms=9, color=BAD, mec='white', mew=1.6)
        axc.set_title('chase camera', fontsize=9, color=INK); axc.set_xticks([]); axc.set_yticks([])

        # top-down with the whole flight so far
        V._setup(axt, 'Y [m]', 'X [m]', 'top-down')
        axt.plot(p[:k + 1, 1], p[:k + 1, 0], color=MUTED, lw=0.8)
        axt.plot(p[max(lo, 0):k + 1, 1], p[max(lo, 0):k + 1, 0], color=INK, lw=1.8)
        for g, (c, yaw) in enumerate(GATES):
            d = np.array([-np.sin(yaw), np.cos(yaw)]) * 0.75
            axt.plot([c[1] - d[1], c[1] + d[1]], [c[0] - d[0], c[0] + d[0]], color=INK, lw=3)
            axt.text(c[1] + 0.35, c[0] + 0.35, f'G{g + 1}', fontsize=8, color=INK)
        axt.plot(p[k, 1], p[k, 0], 'o', color=BAD, ms=6, mec='white')
        axt.set_xlim(-4.3, 4.3); axt.set_ylim(-4.3, 7.3); axt.set_aspect('equal')

        # problem-specific panel
        if kind in ('floor', 'launch'):
            V._setup(axp, 'time [s]', 'height [m]', 'height: true vs world-model estimate')
            s = slice(lo, k + 1)
            axp.plot(t[s], alt[s], color=TRUE_C, lw=2, label='true CoM altitude')
            if len(dp):
                axp.plot(t[s], dalt[s], color=DEC_C, lw=2, ls='--', label='world model estimate')
            axp.plot(t[s], tipalt[s], color=BAD, lw=1.4, label='lowest prop tip')
            line = 0.0 if kind == 'launch' else T.FLOOR['team']
            lab = 'floor (takeoff: a tip touching it is a crash)' if kind == 'launch' else f'in-flight crash line: lowest tip {line:.2f} m'
            axp.axhline(line, color=BAD, lw=1, ls=':')
            axp.text(t[lo], line + 0.01, lab, fontsize=7, color=BAD)
            axp.set_xlim(t[lo], t[hi]); top = max(alt[lo:hi + 1].max(), dalt[lo:hi + 1].max() if len(dp) else 0)
            axp.set_ylim(-0.05, top + 0.2); axp.legend(fontsize=8, loc='upper right', frameon=False)
        else:
            g = focus_gate
            V._setup(axp, 'lateral y [m]  (gate frame)', 'vertical [m]  (up)', f'G{g + 1} opening, seen along the flight direction')
            sq = lambda h, **kw: axp.plot([-h, h, h, -h, -h], [-h, -h, h, h, -h], **kw)
            sq(0.75, color=INK, lw=3); sq(OPEN, color=INK, lw=1.5)
            sq(WIN, color=MUTED, lw=1, ls='--')
            axp.text(-WIN + 0.02, WIN - 0.07, f'CoM must stay inside +-{WIN:.2f} m', fontsize=7, color=MUTED)
            lg = to_gate(g, p[lo:k + 1]); ld = to_gate(g, dp[lo:k + 1]) if len(dp) else None
            near = lg[:, 0] > -2.5
            axp.plot(lg[near, 1], -lg[near, 2], color=TRUE_C, lw=1.6, label='true CoM path')
            if ld is not None:
                axp.plot(ld[near, 1], -ld[near, 2], color=DEC_C, lw=1.4, ls='--', label='world model estimate')
            fp = to_gate(g, wp[k])
            if abs(to_gate(g, p[k:k + 1])[0, 0]) < 0.6:
                axp.plot(fp[:, 1], -fp[:, 2], '.', color=BAD, ms=3, label='airframe (props)')
            cg = to_gate(g, p[k:k + 1])[0]
            axp.plot(cg[1], -cg[2], 'o', color=TRUE_C, ms=7, mec='white', mew=1.4, zorder=6)
            axp.set_xlim(-1.0, 1.0); axp.set_ylim(-0.9, 0.9); axp.set_aspect('equal')
            axp.legend(fontsize=8, loc='upper left', bbox_to_anchor=(1.01, 1.0), frameon=False)
            axp.text(1.03, 0.35, f'distance to gate plane\n{-cg[0]:+.2f} m', transform=axp.transAxes, fontsize=8, color=INK)

        # facts
        axi.axis('off')
        lines = [
            f'flight #{i}   (7f 3M, 3 laps, seed 20000)',
            f'thrust-to-weight  {e["twr"]:.2f}',
            '',
            f't               {t[k]:6.2f} s',
            f'gates passed    {gp[k]:6d}',
            f'speed           {speed[k]:6.2f} m/s',
            f'altitude        {alt[k]:6.2f} m',
            f'estimate - true {(dalt[k] - alt[k]) if len(dp) else float("nan"):+6.2f} m',
            f'lowest prop tip {tipalt[k]:6.2f} m',
            f'tilt            {tilt[k]:6.1f} deg',
            f'motor command   {u[k].mean():6.2f}',
        ]
        axi.text(0.0, 1.0, '\n'.join(lines), va='top', family='monospace', fontsize=9.5, color=INK, transform=axi.transAxes)
        axi.text(0.0, 0.08, title, va='bottom', fontsize=9, color=BAD, wrap=True, transform=axi.transAxes)
        fig.suptitle(title.split('\n')[0], fontsize=12, color=INK, y=0.985)
        fig.tight_layout(rect=(0, 0, 1, 0.96))
        fig.canvas.draw()
        frames.append(Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3]).convert('P', palette=Image.ADAPTIVE))
        plt.close(fig)
    # 2 steps per frame at 90 Hz = 22.2 ms of flight; play at `slow`x slower
    dur = int(round(stride * DT * 1000 * slow / 10)) * 10
    durs = [dur] * (len(frames) - 1) + [1500]
    name = OUT / f'{kind}_flight{i}.gif'
    frames[0].save(name, save_all=True, append_images=frames[1:], duration=durs, loop=0, optimize=True)
    print('wrote', name, len(frames), 'frames')


def crossing_window(i, before=1.6, after=0.35):
    k = E[i]['phys_fail']['step']
    return k, max(0, k - int(before / DT)), k + int(after / DT)


def note(i, k):
    n = len(Z[f'p_{i}'])
    if n > k + 30:
        return 'The simulated flight went on; a prop crosses outside the real 1.2 m opening.'
    return 'The flight also ended here in the simulator.'


if __name__ == '__main__':
    which = sys.argv[1:] or ['floor', 'launch', 'vert', 'lat']
    if 'floor' in which:
        for i in (154, 182):
            n = len(Z[f'p_{i}'])
            make(i, 'floor', f'Floor crash on G3->G4 (flight #{i})\nThe world model thinks it is higher than it is.', n - int(2.4 / DT), n - 1)
    if 'launch' in which:
        for i in (3, 147):
            n = len(Z[f'p_{i}'])
            make(i, 'launch', f'Takeoff failure (flight #{i})\nA prop tip touches the floor before the airframe is clear.', 0, n - 1, slow=10, stride=1)
    if 'vert' in which:
        for i in (28, 44):
            k, lo, hi = crossing_window(i)
            g = E[i]['phys_fail']['gate']
            make(i, 'vertical', f'Gate miss, vertical: G{g + 1} (flight #{i})\n' + note(i, k), lo, hi, focus_gate=g)
    if 'lat' in which:
        for i in (20, 15):
            k, lo, hi = crossing_window(i)
            g = E[i]['phys_fail']['gate']
            make(i, 'lateral', f'Gate miss, lateral: G{g + 1} (flight #{i})\n' + note(i, k), lo, hi, focus_gate=g)
