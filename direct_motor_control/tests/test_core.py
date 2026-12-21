"""Checks that pin the transcription of the paper down.

Run: .venv/bin/python -m pytest tests -q
"""

import pathlib
import sys

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from skydreamer import augment, track as T
from skydreamer.dynamics import (
    Disturbance,
    State,
    euler_to_quat,
    derivative,
    motor_setpoint,
    quat_to_euler,
    quat_to_matrix,
    step,
)
from skydreamer.env import EnvConfig, batched, gates_passed, reset
from skydreamer.env import step as env_step  # dynamics.step shadows this name
from skydreamer.env import unpack_mask
from skydreamer.params import GRAVITY, NOMINAL, DynParams
from skydreamer.render import render_mask

ZERO = Disturbance(jnp.zeros(3), jnp.zeros(3), jnp.zeros(4))
P = DynParams.nominal()
W_HOVER = float(np.sqrt(GRAVITY / (4 * NOMINAL["k_w"])))


def hover_state():
    return State(
        p=jnp.zeros(3),
        v=jnp.zeros(3),
        q=jnp.array([1.0, 0, 0, 0]),
        omega_b=jnp.zeros(3),
        motor=jnp.full((4,), W_HOVER),
    )


def hover_command():
    lo, hi = 0.0, 1.0
    for _ in range(60):
        mid = (lo + hi) / 2
        w = float(motor_setpoint(jnp.full((4,), mid), jnp.zeros(4), P)[0])
        lo, hi = (mid, hi) if w < W_HOVER else (lo, mid)
    return (lo + hi) / 2


def test_thrust_to_weight_matches_paper():
    """Table II must give the ~6 g the paper reports in flight."""
    twr = NOMINAL["k_w"] * 4 * NOMINAL["w_max"] ** 2 / GRAVITY
    assert 5.9 < twr < 6.2, twr


def test_hover_is_an_equilibrium_in_translation():
    d = derivative(hover_state(), jnp.full((4,), hover_command()), ZERO, P)
    assert np.allclose(np.asarray(d.v), 0.0, atol=1e-4)


def test_uniform_command_leaves_a_residual_moment():
    """Not a bug: Table II's per-motor coefficients are asymmetric, so a
    uniform command produces a real trim moment the policy has to cancel.
    Pinned here so a future 'fix' to the moment signs gets caught."""
    d = derivative(hover_state(), jnp.full((4,), hover_command()), ZERO, P)
    assert abs(float(d.omega_b[0])) > 1.0
    assert abs(float(d.omega_b[1])) > 1.0
    assert float(d.omega_b[2]) == pytest.approx(0.0, abs=1e-6)


def test_climb_reduces_thrust_descent_increases_it():
    """Sign check on the angle-of-attack term: momentum theory says climbing
    at fixed RPM loses thrust.  Wrong sign here silently ruins sim-to-real."""
    u = jnp.full((4,), hover_command())
    climb = hover_state()._replace(v=jnp.array([0.0, 0.0, -5.0]))  # NED: up
    descend = hover_state()._replace(v=jnp.array([0.0, 0.0, 5.0]))
    a_climb = float(derivative(climb, u, ZERO, P).v[2])
    a_desc = float(derivative(descend, u, ZERO, P).v[2])
    assert a_climb > 0 > a_desc  # climbing sags (falls), descending is buoyed


def test_quaternion_stays_normalized():
    s = hover_state()._replace(omega_b=jnp.array([5.0, -3.0, 2.0]))
    for _ in range(200):
        s = step(s, jnp.full((4,), 0.4), ZERO, P)
    assert float(jnp.linalg.norm(s.q)) == pytest.approx(1.0, abs=1e-5)


def test_euler_roundtrip():
    ang = jnp.array([0.3, -0.5, 2.0])
    out = quat_to_euler(euler_to_quat(ang[0], ang[1], ang[2]))
    assert np.allclose(np.asarray(out), np.asarray(ang), atol=1e-5)


# --------------------------------------------------------------------------
# track
# --------------------------------------------------------------------------


def test_plane_pose_wraps_across_laps():
    """plane index is monotone across laps; without the modulo JAX clamps the
    gather and every lap after the first targets the final gate forever."""
    tr = T.inverted_loop()
    n = tr.n_gates
    for i in range(3 * n):
        a, ya, ga = T.plane_pose(tr, jnp.int32(i), 0.8)
        b, yb, gb = T.plane_pose(tr, jnp.int32(i + 3 * n), 0.8)
        assert np.allclose(np.asarray(a), np.asarray(b))
        assert float(ya) == float(yb)


def test_pre_and_post_gates_straddle_the_gate():
    tr = T.inverted_loop()
    t_g = 0.8
    pre, _, _ = T.plane_pose(tr, jnp.int32(0), t_g)
    mid, _, _ = T.plane_pose(tr, jnp.int32(1), t_g)
    post, _, _ = T.plane_pose(tr, jnp.int32(2), t_g)
    assert np.allclose(np.asarray(mid), np.asarray(tr.pos[0]))
    assert float(jnp.linalg.norm(post - pre)) == pytest.approx(t_g, abs=1e-5)


def test_flight_plan_shape_and_no_drone_state():
    tr = T.inverted_loop()
    f = T.flight_plan(tr, jnp.int32(0))
    assert f.shape == (T.FLIGHT_PLAN_DIM,)
    # the absolute half must be gates i..i+2 verbatim
    assert np.allclose(np.asarray(f[12:15]), np.asarray(tr.pos[0]))


def test_flight_plan_cycles():
    tr = T.inverted_loop()
    a = T.flight_plan(tr, jnp.int32(0))
    b = T.flight_plan(tr, jnp.int32(tr.n_gates))
    assert np.allclose(np.asarray(a), np.asarray(b))


def test_gate_reward_and_collision_agree_at_the_edge():
    d_g = 1.0
    edge = jnp.array([0.0, d_g, 0.0])
    assert float(T.gate_reward(edge, d_g)) == pytest.approx(0.0)
    assert not bool(T.gate_collision(edge, d_g))
    assert bool(T.gate_collision(jnp.array([0.0, d_g * 1.01, 0.0]), d_g))


def test_rate_penalty_is_negligible_until_it_bites():
    lo = float(T.rate_penalty(jnp.full((3,), 10.0 / 3)))
    hi = float(T.rate_penalty(jnp.full((3,), 17.0 / 3)))
    assert lo < 1e-2 < hi
    # clipped at 17, so it cannot explode
    assert float(T.rate_penalty(jnp.full((3,), 100.0))) == pytest.approx(hi)


# --------------------------------------------------------------------------
# rendering
# --------------------------------------------------------------------------


def _approach_gate_one(tr, back=4.0):
    """Sit `back` metres before gate 1 on its normal, pitched 50 deg forward so
    the 50 deg upward camera looks straight down the track."""
    g = np.asarray(tr.pos[0])
    yaw = float(tr.yaw[0])
    eye = jnp.array([g[0] - back * np.cos(yaw), g[1] - back * np.sin(yaw), g[2]])
    q = euler_to_quat(jnp.array(0.0), jnp.array(-np.deg2rad(50)), jnp.array(yaw))
    return eye, q


def test_gate_renders_centred_when_looked_at_straight_on():
    tr = T.inverted_loop()
    eye, q = _approach_gate_one(tr)
    ce = jnp.array([0.0, np.deg2rad(50.0), 0.0])
    m = np.asarray(render_mask(eye, q, ce, tr))
    assert m.sum() > 0
    # Gate 2 sits 5 m to the side and shows up at the frame edge, so measure
    # only the central half -- otherwise it drags the centroid off.
    ys, xs = np.nonzero(m[:, 16:48])
    assert abs((xs + 16).mean() - 32) < 3, (xs + 16).mean()
    assert abs(ys.mean() - 32) < 5, ys.mean()


def test_camera_extrinsics_actually_move_the_image():
    tr = T.inverted_loop()
    eye, q = _approach_gate_one(tr)
    a = np.asarray(render_mask(eye, q, jnp.array([0.0, np.deg2rad(50), 0.0]), tr))
    b = np.asarray(render_mask(eye, q, jnp.array([0.0, np.deg2rad(45), 0.0]), tr))
    assert not np.array_equal(a, b)


def test_invisible_gates_are_never_drawn():
    """Isolate one gate so nothing else can leak into the frame."""
    q = euler_to_quat(jnp.array(0.0), jnp.array(0.0), jnp.array(0.0))
    eye = jnp.array([-3.0, 0.0, -1.5])
    shown = T.make_track([(0.0, 0.0, -1.5, 0.0, True)])
    hidden = T.make_track([(0.0, 0.0, -1.5, 0.0, False)])
    assert float(render_mask(eye, q, jnp.zeros(3), shown).sum()) > 0.0
    assert float(render_mask(eye, q, jnp.zeros(3), hidden).sum()) == 0.0


def test_erosion_shrinks_the_mask():
    m = jnp.zeros((16, 16)).at[4:12, 4:12].set(1.0)
    assert float(augment.erode1(m).sum()) == 36.0  # 8x8 -> 6x6


def test_rolling_shutter_is_identity_at_zero_rate():
    m = jnp.zeros((16, 16)).at[4:12, 4:12].set(1.0)
    out = augment.rolling_shutter(m, jnp.array(0.0), jnp.array(0.0), jnp.array(0.01))
    assert np.array_equal(np.asarray(out), np.asarray(m))


# --------------------------------------------------------------------------
# environment
# --------------------------------------------------------------------------


def test_observation_split_matches_the_informed_pomdp():
    cfg = EnvConfig(track=T.inverted_loop())
    _, obs = reset(jax.random.key(0), cfg)
    # `log/*` is neither o_t nor i_t: embodied strips it before the agent and
    # before the replay buffer, so it is outside the POMDP entirely.
    o = {k for k in obs if not k.startswith(("info_", "log/"))}
    i = {k for k in obs if k.startswith("info_")}
    assert o == {"mask", "rates", "rpm", "flight_plan"}
    # i_t = {o_t, o_t^+} \ {X}: the image must NOT be a decoder target
    assert "info_mask" not in i
    assert {"info_p_w", "info_v_w", "info_cam", "info_dyn"} <= i


def test_batched_rollout_is_finite():
    cfg = EnvConfig(track=T.ladder_inverted_loop())
    reset_b, step_b = batched(cfg)
    st, obs = reset_b(jax.random.split(jax.random.key(0), 16))
    for _ in range(200):
        st, obs, r, term, trunc = step_b(st, jnp.full((16, 4), 0.35))
        for v in obs.values():
            assert bool(jnp.all(jnp.isfinite(v)))
        assert bool(jnp.all(jnp.isfinite(r)))


def test_episode_starts_before_the_first_plane():
    """If a reset ever lands past its target plane the drone banks a free gate
    reward on step 1, which quietly corrupts the return scale."""
    cfg = EnvConfig(track=T.inverted_loop())
    for seed in range(64):
        st, _ = reset(jax.random.key(seed), cfg)
        target, yaw, _ = T.plane_pose(cfg.track, st.plane, st.t_g)
        local = T.gate_rotation(yaw) @ (st.s.p - target)
        assert float(local[0]) < 0.0
        assert int(gates_passed(st)) == 0


# --------------------------------------------------------------------------
# regressions for bugs found in the verification pass
# --------------------------------------------------------------------------


def _delay_probe(cfg, n):
    """Fly a fixed action and record (true mask, observed mask) per step."""
    st, obs = reset(jax.random.key(7), cfg)
    truth, seen = [], []
    for _ in range(n):
        st, obs, *_ = env_step(st, jnp.full((4,), 0.45), cfg)
        truth.append(np.asarray(st.mask_buf[-1]))  # freshly rendered this step
        seen.append(np.asarray(unpack_mask(obs["mask"])))
    return truth, seen


def test_image_delay_is_exactly_three_steps():
    """33 ms at an 11.0 ms control period.  The buffer must hold D+1 frames:
    sizing it D silently gives a 22 ms delay instead."""
    from skydreamer.env import IMAGE_DELAY_STEPS

    cfg = EnvConfig(track=T.inverted_loop())
    truth, seen = _delay_probe(cfg, 40)
    # find the lag that lines the two sequences up
    lags = []
    for t in range(12, 40):
        matches = [d for d in range(0, 6) if np.array_equal(seen[t], truth[t - d])]
        assert matches, f"observed frame at step {t} matches no recent true frame"
        lags.append(min(matches))
    assert max(lags) == IMAGE_DELAY_STEPS == 3, (max(lags), IMAGE_DELAY_STEPS)


def test_action_delay_is_exactly_one_step():
    """The action leaving the policy at step t must reach the motors at t+1.

    Disturbances are zeroed for this test: eps_u alone can drive a motor the
    *opposite* way from a zero command, which is correct behaviour but makes
    the delay unobservable in the motor trace."""
    cfg = EnvConfig(track=T.inverted_loop())
    st, _ = reset(jax.random.key(11), cfg)
    st = st._replace(bounds=jnp.zeros(4))

    before = np.asarray(st.s.motor).copy()
    st, *_ = env_step(st, jnp.ones(4), cfg)  # commanded, not yet executed
    after_one = np.asarray(st.s.motor)
    st, *_ = env_step(st, jnp.ones(4), cfg)  # now the full-throttle one runs
    after_two = np.asarray(st.s.motor)

    # step 1 executes the buffered zero command -> motors decay toward w_min
    assert (after_one < before).all(), (before, after_one)
    # step 2 executes full throttle -> motors climb again
    assert (after_two > after_one).all(), (after_one, after_two)


def test_disturbance_and_flightplan_randomness_are_independent():
    """Every random draw in step() needs its own key.  Sharing one makes the
    draws identical, which coupled the flight-plan increment to the
    acceleration-disturbance resample."""
    cfg = EnvConfig(track=T.inverted_loop())
    st, _ = reset(jax.random.key(5), cfg)
    key, *k = jax.random.split(st.key, 9)
    draws = [float(jax.random.uniform(x)) for x in k]
    assert len(set(draws)) == len(draws), "duplicate key detected in step()"


def test_dyn_vector_normalizes_each_parameter_to_unit_range():
    """+-20% params and +-30% params must both map to +-1, or the decoder sees
    targets on two different scales."""
    from skydreamer.params import NOMINAL, TRAIN, PARAM_NAMES

    edge = {}
    for name in PARAM_NAMES:
        frac = 0.20 if name in ("w_min", "w_max") else TRAIN.param_frac
        edge[name] = jnp.asarray(NOMINAL[name] * (1.0 + frac))
    v = np.asarray(DynParams(**edge).as_vector())
    nonzero = [NOMINAL[n] != 0.0 for n in PARAM_NAMES]
    assert np.allclose(v[nonzero], 1.0, atol=1e-4), v[nonzero]
    assert np.allclose(v[[not x for x in nonzero]], 0.0)


def test_every_table_two_coefficient_is_transcribed():
    """Guard against a silent edit to Table II."""
    from skydreamer.params import NOMINAL

    expected = {
        "k_w": 1.55e-6, "k_x": 5.37e-5, "k_y": 5.37e-5,
        "k_x2": 4.10e-3, "k_y2": 1.51e-2, "k_v2": 0.0,
        "k_angle": 3.145, "k_hor": 7.245,
        "J_x": -0.89, "J_y": 0.96, "J_z": -0.34,
        "w_min": 341.75, "w_max": 3100.0, "k": 0.50, "tau": 0.03,
        "k_p1": 4.99e-5, "k_p2": 3.78e-5, "k_p3": 4.82e-5, "k_p4": 3.83e-5,
        "k_q1": 2.05e-5, "k_q2": 2.46e-5, "k_q3": 2.02e-5, "k_q4": 2.57e-5,
        "k_r1": 3.38e-3, "k_r2": 3.38e-3, "k_r3": 3.38e-3, "k_r4": 3.38e-3,
        "k_r5": 3.24e-4, "k_r6": 3.24e-4, "k_r7": 3.24e-4, "k_r8": 3.24e-4,
    }
    assert NOMINAL == expected


def test_divergence_guard_keeps_nan_out_of_observations():
    """The moment equation's gyroscopic coupling is quadratic in the body rates
    and the model has no rotational damping, so a spinning drone runs away:
    100 rad/s already gives 8900 rad/s^2, and RK4 at 2.2 ms eventually reaches
    NaN.  That killed a real run at 12k steps -- DreamerV3 asserts on
    non-finite observations, and by then the buffer is already polluted.

    Adversarial commands across many seeds must never produce a non-finite
    observation."""
    cfg = EnvConfig(track=T.inverted_loop())
    ended_by_spin = 0
    for seed in range(40):
        st, obs = reset(jax.random.key(seed), cfg)
        for t in range(400):
            u = jnp.array([1.0, 0.0, 1.0, 0.0]) if (t // 40) % 2 == 0 else jnp.array(
                [0.0, 1.0, 0.0, 1.0])
            st, obs, r, term, trunc = env_step(st, u, cfg)
            for v in obs.values():
                assert bool(jnp.all(jnp.isfinite(v))), (seed, t)
            assert bool(jnp.isfinite(r))
            if bool(term):
                if float(jnp.max(jnp.abs(st.s.omega_b))) > T.RATE_DIVERGENCE:
                    ended_by_spin += 1
                break
    assert ended_by_spin > 0, "the guard never fired; the stress test is too gentle"


def test_divergence_threshold_leaves_real_maneuvers_alone():
    """The paper's inverted loop is about 10 rad/s (13 m/s on a 1.35 m radius)
    and its rate penalty clips at ||Omega||_1 = 17, so the guard must sit well
    above both or it would cut off legitimate flight."""
    # RATE_CLIP is an L1 budget across three axes; RATE_DIVERGENCE is per axis.
    # Even if the whole L1 budget sat on one axis, the guard is well above it.
    assert T.RATE_DIVERGENCE > 2 * T.RATE_CLIP
    ok = jnp.array([15.0, 15.0, 15.0])          # harder than any paper maneuver
    assert not bool(T.diverged(ok, jnp.zeros(3), jnp.zeros(3)))
    assert bool(T.diverged(jnp.array([60.0, 0.0, 0.0]), jnp.zeros(3), jnp.zeros(3)))
    nan = jnp.array([jnp.nan, 0.0, 0.0])
    assert bool(T.diverged(nan, jnp.zeros(3), jnp.zeros(3)))


def test_exported_track_files_match_the_code():
    """`tracks/` is generated from `track.py`. A second hand-maintained copy of
    the same coordinates drifts from the first, and then nobody can say which
    layout the policy actually flew."""
    import subprocess

    root = pathlib.Path(__file__).resolve().parents[1]
    r = subprocess.run(
        [sys.executable, str(root / "tracks" / "export_tracks.py"), "--check"],
        capture_output=True,
        text=True,
        cwd=root,
    )
    assert r.returncode == 0, r.stdout + r.stderr


def _load_evaluate():
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "sd_evaluate", pathlib.Path(__file__).resolve().parents[1] / "evaluation" / "evaluate.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_eval_feeds_the_agent_the_mask_training_fed_it():
    """The evaluation harness builds its own observation dict instead of going
    through embodied_env.py, so the two can drift -- and they did.  The mask is
    bit-packed uint8; thresholding it (`(byte > 0.5) * 255`, left over from when
    the env emitted a float mask) turns every byte holding one gate pixel into
    eight lit pixels.  The policy then flies on a grossly dilated image, which
    scored the 17M checkpoint at 0% success on the track it was trained on.

    Pin the invariant: whatever the harness hands the agent must unpack to the
    same image the environment produced."""
    from skydreamer.env import PACK_MASK

    ev = _load_evaluate()
    cfg = EnvConfig(track=T.inverted_loop())

    # Find a frame with a partly-filled byte -- an all-or-nothing mask cannot
    # show the corruption, so an empty frame would make this test vacuous.
    for seed in range(40):
        st, obs = reset(jax.random.key(seed), cfg)
        raw = np.asarray(obs["mask"])
        if PACK_MASK and np.any((raw > 0) & (raw < 255)):
            break
    else:
        pytest.skip("no partly-filled mask byte found; cannot detect corruption")

    got = ev._agent_obs({k: np.asarray(v) for k, v in obs.items()})["mask"]
    assert got.dtype == np.uint8
    assert np.array_equal(got, raw), "the harness altered the packed mask"
    assert np.array_equal(
        np.asarray(unpack_mask(jnp.asarray(got))), np.asarray(unpack_mask(obs["mask"]))
    )

    # And the specific thing that was wrong really does destroy it.
    corrupted = (raw > 0.5).astype(np.uint8) * 255
    assert not np.array_equal(corrupted, raw)


def test_symlog_head_predictions_are_not_in_the_original_units():
    """The trap that made the decoded state look ten times worse than it is.

    `symlog_mse` builds `MSE(pred, symlog)`: the loss squashes the *target*, so
    the network's output lives in symlog space.  `MSE.pred()` returns it
    untouched -- correct for a loss, which never needs the inverse, and wrong
    for anything reading it as a state estimate.  A drone 3 m out decodes as
    1.39, which scores as a 1.6 m error that is purely the missing symexp.

    Measured on the finished 17M checkpoint, inverting it moved the reported
    position error from 2.219 m to 0.249 m.  Pinned here because it is a
    property of vendored DreamerV3, so an upgrade could silently change it."""
    pytest.importorskip("embodied")
    from embodied.jax import outs
    from embodied.jax.nets import symlog

    truth = 3.0
    squashed = float(symlog(jnp.array(truth)))
    assert squashed == pytest.approx(np.log(4.0), abs=1e-6)

    head = outs.MSE(jnp.array([squashed]), symlog)
    # A perfect prediction costs nothing ...
    assert float(head.loss(jnp.array([truth]))[0]) == pytest.approx(0.0, abs=1e-6)
    # ... and yet pred() is not the truth; it is still log-compressed.
    assert float(head.pred()[0]) == pytest.approx(squashed, abs=1e-6)
    assert abs(float(head.pred()[0]) - truth) > 1.5

    # symexp is the inverse the reader has to apply.
    p = head.pred()
    recovered = float((jnp.sign(p) * jnp.expm1(jnp.abs(p)))[0])
    assert recovered == pytest.approx(truth, abs=1e-5)


def test_patch_inverts_symlog_before_exposing_decoded_state():
    patch = (pathlib.Path(__file__).resolve().parents[1]
             / "dreamerv3_patch" / "informed_dreamer.patch").read_text()
    assert "expm1" in patch, "decoded state is exposed without undoing symlog"


def test_chase_view_renders_the_simulated_world():
    """The third-person panel used to be a matplotlib line drawing of recorded
    numbers.  This renders the scene with the simulator's own ray caster --
    gates from `render_mask`, floor from intersecting the same rays with the
    ground plane the dynamics terminate on -- so it is a picture of the
    environment rather than a plot of it."""
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "sd_visualize", pathlib.Path(__file__).resolve().parents[1] / "evaluation" / "visualize.py"
    )
    viz = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(viz)

    tr = T.inverted_loop()
    gate = np.asarray(tr.pos[0])
    yaw = float(tr.yaw[0])
    # Sit 5 m before gate 1, flying at it level.
    p = jnp.array([gate[0] - 5 * np.cos(yaw), gate[1] - 5 * np.sin(yaw), gate[2]])
    q = euler_to_quat(jnp.array(0.0), jnp.array(0.0), jnp.array(yaw))

    img, uv = viz.chase_view(p, q, tr, res=64)
    assert img.shape == (64, 64, 3)

    colours = {tuple(np.round(c, 3)) for c in img.reshape(-1, 3)}
    assert len(colours) >= 3, "expected at least sky, floor and gate"
    assert tuple(np.round(viz._rgb(viz.INK), 3)) in colours, "no gate in view"
    assert tuple(np.round(viz._rgb(viz.FLOOR), 3)) in colours, "no ground in view"

    # The chase camera sits behind the drone, so the drone must project into
    # the frame -- that is the whole point of the viewpoint.
    assert uv is not None
    assert 0 <= uv[0] < 64 and 0 <= uv[1] < 64, uv


def test_log_keys_are_diagnostics_the_agent_never_sees():
    """A 60-hour run should not be blind. embodied treats `log/*` as
    diagnostics: the driver strips it before the agent (core/driver.py), the
    replay buffer strips it again (core/replay.py), and run/train.py aggregates
    it per episode. So these cost nothing and make the failure mode visible
    while it happens instead of only at the evaluation afterwards."""
    from skydreamer.embodied_env import SkyDreamer

    env = SkyDreamer("inverted_loop", max_steps=50)
    obs = env.step({"action": np.zeros(4, np.float32), "reset": True})
    keys = {k for k in obs if k.startswith("log/")}
    assert keys == {
        "log/diverged", "log/hit_gate", "log/hit_ground", "log/rate_l1", "log/speed"
    }
    for k in keys:
        v = np.asarray(obs[k])
        # run/train.py asserts ndim == 0 on every log key it aggregates.
        assert v.ndim == 0 and v.dtype == np.float32, (k, v.shape, v.dtype)
    assert keys <= set(env.obs_space), "declared spaces and real output disagree"

    # They must not reach the model: the informed split would otherwise make
    # them decoder targets and encoder inputs.
    from skydreamer.env import PACK_MASK  # noqa: F401  (import guards the path)

    driver_src = (pathlib.Path(__file__).resolve().parents[1] / "third_party" /
                  "dreamerv3" / "embodied" / "core" / "driver.py")
    if driver_src.exists():
        assert "startswith('log/')" in driver_src.read_text(), (
            "embodied no longer strips log/ keys; they would reach the agent"
        )


def test_measured_and_true_rates_are_different_signals():
    """The paper carries Omega-hat and omega-hat in the observation and Omega
    and omega in the privileged information, and says outright that the latter
    "represent the ground-truth rates, not the measured ones".  Decoding both
    only means something if they differ.

    At zero noise they are the same array, and the 17M-step run showed it:
    info_rates and info_meas_rates agreed to two decimals throughout, so half
    the decoder was reconstructing the other half."""
    cfg = EnvConfig(track=T.inverted_loop())
    st, obs = reset(jax.random.key(0), cfg)
    for meas, true in (("rates", "info_rates"), ("rpm", "info_rpm")):
        assert not np.allclose(np.asarray(obs[meas]), np.asarray(obs[true])), (
            f"obs['{meas}'] is identical to obs['{true}']"
        )

    # Still exactly reproducible with the paper-literal setting.
    quiet = EnvConfig(track=T.inverted_loop(), gyro_noise_range=(0.0, 0.0), rpm_noise_frac=0.0)
    st, obs = reset(jax.random.key(0), quiet)
    for meas, true in (("rates", "info_rates"), ("rpm", "info_rpm")):
        assert np.allclose(np.asarray(obs[meas]), np.asarray(obs[true]))


def test_gyro_noise_level_is_drawn_per_airframe():
    """Vibration, not the MEMS floor, dominates gyro noise on a racing quad, and
    it varies with prop balance, frame stiffness and IMU mounting.  That is a
    per-airframe quantity, so it is randomized per episode exactly as Table III
    randomizes everything else that varies between drones."""
    from skydreamer.env import GYRO_NOISE_RANGE

    cfg = EnvConfig(track=T.inverted_loop())
    sig = np.array([float(reset(jax.random.key(s), cfg)[0].gyro_sigma) for s in range(200)])
    lo, hi = GYRO_NOISE_RANGE
    assert sig.min() >= lo and sig.max() <= hi
    assert sig.std() > 0.2 * (hi - lo), "not actually varying between episodes"
    # The lower bound is deliberately above zero.  This architecture identifies
    # episode-specific parameters for a living, so with zero in range the policy
    # could infer a quiet episode and revert to the high gain that fails.
    assert lo > 0.0, "every episode must carry some noise"
    # And the top has to be large enough to matter: at the measured policy gain
    # the spurious rate it injects only becomes comparable to Table III's own
    # disturbance around 0.5 rad/s.
    assert hi >= 0.4, "too small to affect the learned gain"
    # Held for the episode, not redrawn per step.
    st, _ = reset(jax.random.key(0), cfg)
    first = float(st.gyro_sigma)
    for _ in range(20):
        st, _, _, _, _ = env_step(st, jnp.full((4,), 0.3), cfg)
    assert float(st.gyro_sigma) == first


def test_big_track_gets_the_actuator_disturbance_the_paper_specifies():
    """III-D: "introduce disturbances of +-300 rad/s to w_max, randomly
    resampled every 10 timesteps".  The constants existed but were never wired
    to anything, so the big-track config claimed a setting it did not apply."""
    from skydreamer.embodied_env import SkyDreamer
    from skydreamer.params import BIG_TRACK_W_MAX_DISTURBANCE

    assert SkyDreamer("inverted_loop").cfg.w_max_disturbance == 0.0
    big = SkyDreamer("big").cfg
    assert big.w_max_disturbance == BIG_TRACK_W_MAX_DISTURBANCE == 300.0
    assert big.w_max_resample_every == 10

    st, _ = reset(jax.random.key(0), big)
    seen, step_of = [], []
    for t in range(40):
        st, _, _, _, _ = env_step(st, jnp.full((4,), 0.3), big)
        seen.append(float(st.w_max_offset))
        step_of.append(int(st.step_count))
    seen = np.array(seen)
    assert np.abs(seen).max() <= 300.0
    changes = np.nonzero(np.diff(seen))[0]
    assert len(changes) >= 2, "the disturbance never resampled"
    # Every change lands on a multiple of 10 environment steps.
    for i in changes:
        assert (step_of[i + 1] - 1) % 10 == 0, (step_of[i + 1], seen[i], seen[i + 1])


def test_env_records_why_the_episode_ended():
    """`done` is one bool, which is all the agent needs and useless for working
    out why a policy fails.  Flying into a gate, mushing into the floor and
    tumbling out of control want different fixes."""
    cfg = EnvConfig(track=T.inverted_loop())
    st, _ = reset(jax.random.key(0), cfg)
    assert int(st.term_cause) == 0, "a fresh episode has not ended"

    seen = set()
    for seed in range(30):
        st, _ = reset(jax.random.key(seed), cfg)
        # Alternating opposite motor pairs spins the drone up; a low uniform
        # command just drops it.  Between them both failure modes appear.
        spin = seed % 2 == 0
        for t in range(400):
            if spin:
                u = jnp.array([1.0, 0.0, 1.0, 0.0]) if (t // 40) % 2 == 0 else jnp.array(
                    [0.0, 1.0, 0.0, 1.0])
            else:
                u = jnp.full((4,), 0.05)
            st, _, _, term, _ = env_step(st, u, cfg)
            if bool(term):
                cause = int(st.term_cause)
                assert cause != 0, "terminated without a cause"
                seen.add(cause)
                break
    assert {2, 3} <= seen, f"expected ground and divergence among causes, saw {seen}"


def test_summary_still_describes_a_run_that_never_succeeds():
    """Every paper-comparison row is defined only over completed flights, so a
    0% run printed n/a on six of seven rows and said nothing about how it
    failed.  The diagnostic layer must describe those episodes anyway."""
    ev = _load_evaluate()
    records = [
        dict(success=False, cause=1, gates=1, duration=0.68, gate_times=[0.4],
             gate_err=[0.21], margin=0.05, vmax=10.6, amax=4.1),
        dict(success=False, cause=2, gates=0, duration=0.31, gate_times=[],
             gate_err=[], margin=None, vmax=9.2, amax=3.8),
        dict(success=False, cause=3, gates=1, duration=1.22, gate_times=[0.5],
             gate_err=[0.44], margin=0.02, vmax=17.0, amax=5.9),
    ]
    decode = {"p_w": 2.2, "v_w": 5.9, "early": {"p_w": 0.1, "v_w": 0.3}}
    s = ev.summarize(records, decode, n_gates=3, laps=5)

    assert s["success_rate"] == 0.0
    assert "lap1_s" not in s, "lap times need a completed lap; they must stay absent"

    d = s["diagnostics"]
    assert d["gates_passed"]["histogram"] == {0: 1, 1: 2}
    assert d["termination"] == {"hit a gate": 1, "hit the ground": 1, "diverged": 1}
    assert d["duration_s"]["max"] == pytest.approx(1.22)
    assert d["max_speed_ms_all"]["max"] == pytest.approx(17.0)
    assert d["gate_error_m_all"]["max"] == pytest.approx(0.44)
    assert d["min_gate_margin_m_all"] == pytest.approx(0.02)

    text = ev.report("inverted_loop", s)
    for want in ("gates passed", "ended by", "hit a gate", "flight time",
                 f"first {ev.EARLY_STEPS} steps", "whole flight"):
        assert want in text, want


def test_gate_estimate_separates_the_chosen_line_from_an_estimation_error():
    """Run 7f's G2 crossings sat +0.14 m to one side.  The summary must say
    whether the world model saw that offset (the policy chose the line) or did
    not (an estimation error): per gate, the true and decoded means and their
    difference, in the gate frame."""
    ev = _load_evaluate()

    def rec(cs):
        return dict(success=True, cause=0, gates=len(cs), duration=1.0, gate_times=[0.5] * len(cs),
                    gate_err=[0.1] * len(cs), margin=0.3, vmax=5.0, amax=2.0, crossings=cs)

    # G1: the policy flies +0.15 off-centre and knows it.  G2: it flies +0.15
    # off-centre while believing it is centred.
    chosen = [dict(gate=0, true_y=0.15, true_z=0.0, dec_y=0.15, dec_z=0.0),
              dict(gate=1, true_y=0.15, true_z=-0.1, dec_y=0.0, dec_z=-0.1)]
    s = ev.summarize([rec(chosen), rec(chosen)], {}, n_gates=2, laps=1)
    ge = s["gate_estimate"]
    assert ge[0]["n"] == 2
    assert ge[0]["err_mean"] == pytest.approx([0.0, 0.0])
    assert ge[1]["true_mean"] == pytest.approx([0.15, -0.1])
    assert ge[1]["dec_mean"] == pytest.approx([0.0, -0.1])
    assert ge[1]["err_mean"] == pytest.approx([-0.15, 0.0])
    assert "at the gate: true vs decoded CoM" in ev.report("team", s, "physical")

    # The worst-point percentiles cover every real gate.  They used to drop
    # gate index 1 (the inverted loop's invisible gate), i.e. G2 on `team`.
    ph = [dict(rec(chosen), sim_success=True, phys_fail=None,
               phys_events=[(0, 0.1, 0.2), (1, 0.5, 0.9)])]
    assert ev.summarize(ph, {}, n_gates=2, laps=1)["physical"][
        "real_gate_worst_point_offset_m"][99] > 0.85
    assert ev.summarize(ph, {}, n_gates=2, laps=1, virtual=[1])["physical"][
        "real_gate_worst_point_offset_m"][99] == pytest.approx(0.2)

    # Records from a run without the decoder (or an older dump) add nothing.
    old = [dict(gate=0, y=0.1, z=0.0), dict(gate=1, y=0.1, z=0.0)]
    assert "gate_estimate" not in ev.summarize([rec(old)], {}, n_gates=2, laps=1)


def test_eval_driver_stops_integrating_dead_episodes():
    """`evaluation/evaluate.py` drives the batched env itself instead of going
    through embodied's driver, and the driver is what normally resets an env on
    `is_last`.  Without an equivalent, a drone that crashes on step 100 keeps
    being flown for the remaining 1900 steps of the batch: the guard terminates
    it again every step to no effect while its rates grow without bound, until
    they overflow and DreamerV3's finiteness assert kills the evaluation.

    That is exactly what happened on the 17M checkpoint -- observed body rates
    of -2240 rad/s and a NaN row.  Every smoke test missed it because an untrained
    policy crashes every episode almost at once, so the batch ends before the
    runaway has time to grow.

    The fix is `_hold`: freeze the state of any episode that is no longer
    flying.  This pins both halves -- that the runaway is real, and that
    freezing stops it."""
    ev = _load_evaluate()

    cfg = EnvConfig(track=T.inverted_loop())
    reset_b, step_b = batched(cfg)
    b, horizon = 8, 2000

    def fly(freeze: bool) -> float:
        st, obs = reset_b(jax.random.split(jax.random.key(0), b))
        alive = np.ones(b, bool)
        worst = 0.0
        for t in range(horizon):
            u = jax.random.uniform(jax.random.key(1000 + t), (b, 4))
            st_next, obs_next, _, term, _ = step_b(st, u)
            if freeze:
                hold = jnp.asarray(~alive)
                st = ev._hold(hold, st, st_next)
                obs = ev._hold(hold, obs, obs_next)
            else:
                st, obs = st_next, obs_next
            alive &= ~(np.asarray(term) & alive)
            rates = np.asarray(obs["rates"])
            if not np.isfinite(rates).all():
                return float("inf")
            worst = max(worst, float(np.abs(rates).max()))
        return worst

    # Kept flying after death, the rates run away -- orders of magnitude past
    # anything physical, and on a longer batch all the way to NaN.
    assert fly(freeze=False) > 10 * T.RATE_DIVERGENCE
    # Frozen, they stay bounded.  Not *at* the threshold: the guard fires on
    # the step that crosses 50 rad/s, and that step's observation is recorded
    # before the freeze takes effect on the next one, so one step's worth of
    # overshoot is expected and correct.  What matters is that it stops there.
    assert fly(freeze=True) < 2 * T.RATE_DIVERGENCE


def test_big_track_matches_figure_nine():
    """The big track is measured off Figure 9's top-down and side views in the
    PDF (page 14 -- the arXiv HTML drops those panels because they are vector).
    These are the positions that measurement gave; they are pinned so a future
    edit cannot quietly drift away from the paper."""
    pos = np.asarray(T.big_track().pos)
    vis = np.asarray(T.big_track().visible)
    real = pos[vis]

    # two straights, two gates each, at X = +-6
    top = sorted(float(p[1]) for p in real if abs(p[0] - 6.0) < 0.3)
    bot = sorted(float(p[1]) for p in real if abs(p[0] + 6.0) < 0.3)
    assert len(top) == len(bot) == 2, (top, bot)
    assert top == pytest.approx([-3.4, 2.8], abs=0.1)
    assert bot == pytest.approx([-3.4, 2.8], abs=0.1)

    # the start gate at the left end, and the middle gate turned 90 degrees
    assert any(abs(p[0] - 3.7) < 0.2 and abs(p[1] + 9.5) < 0.2 for p in real)
    mid = [p for p in real if abs(p[0]) < 0.3 and abs(p[1] + 0.3) < 0.3]
    assert len(mid) == 1

    # gates sit on the floor: blocks span altitude 0.17-2.34 m in the figure
    assert float(-real[0][2]) == pytest.approx(1.25, abs=0.1)
    assert int(vis.sum()) == 8


def test_big_track_is_an_unseen_layout():
    """It only earns the name out-of-distribution if it really is one, while
    keeping the gates themselves identical so a failure cannot be blamed on a
    changed mask."""
    small, big = T.inverted_loop(), T.big_track()

    assert float(big.inner[0]) == float(small.inner[0])
    assert float(big.outer[0]) == float(small.outer[0])

    small_h = {round(float(np.degrees(y))) % 360 for y in small.yaw}
    big_h = {round(float(np.degrees(y))) % 360 for y in big.yaw}
    assert len(big_h) > 2 * len(small_h), (small_h, big_h)

    span = lambda t: float(np.ptp(np.asarray(t.pos)[:, 1]))
    assert span(big) > 3 * span(small), (span(small), span(big))


def test_big_track_gates_are_reachable_in_sequence():
    """No two gates coincident, and none so far apart that a lap is mostly
    empty space.  The measured layout's longest hop is the middle gate back to
    the start, about 10 m on a 21 m track."""
    pos = np.asarray(T.big_track().pos)
    gaps = np.linalg.norm(np.diff(np.vstack([pos, pos[:1]]), axis=0), axis=-1)
    assert gaps.min() > 1.0, gaps.min()
    assert gaps.max() < 12.0, gaps.max()


def test_evaluation_defaults_to_the_papers_protocol():
    """`EnvConfig` defaults to `train_fraction = 0.7`, which is how section III-A
    schedules *training* episodes: 70% from the training column starting in front
    of a random gate.  `evaluate.py` inherited that by accident, so every number
    it printed came from a mixture the paper never evaluates on -- 64% success
    where the paper's own protocol (evaluation column, start gate) gives 86% for
    the same weights.  The default has to be the paper's, and `mixed` has to
    still mean what it used to."""
    import re

    ev = _load_evaluate()
    assert ev.PROTOCOLS["paper"] == dict(train_fraction=0.0, d_g=None)
    assert ev.PROTOCOLS["strict"] == dict(train_fraction=0.0, d_g=0.8)
    assert ev.PROTOCOLS["mixed"]["train_fraction"] == pytest.approx(0.7)

    src = (pathlib.Path(__file__).resolve().parents[1] / "evaluation" / "evaluate.py").read_text()
    assert re.search(r'"--protocol".{0,80}default="paper"', src, re.S)

    keys = jax.random.split(jax.random.key(0), 96)
    base = EnvConfig(track=T.inverted_loop())

    cfg, forced = ev.protocol_config(base, "paper")
    assert forced is None
    st, _ = batched(cfg)[0](keys)
    assert (np.asarray(st.plane) // 3 == 0).all(), "paper protocol must always start at the start gate"
    assert np.allclose(np.asarray(st.d_g), 1.0), "Table III's evaluation column has d_g = 1.0"

    cfg, forced = ev.protocol_config(base, "mixed")
    st, _ = batched(cfg)[0](keys)
    assert (np.asarray(st.plane) // 3 != 0).any(), "mixed must still start in front of other gates"
    assert np.isclose(np.asarray(st.d_g), 0.8).any(), "mixed must still draw the training window"

    cfg, forced = ev.protocol_config(base, "strict")
    assert forced == pytest.approx(0.8)
    assert cfg.train_fraction == 0.0


def test_a_crash_on_the_final_gate_is_not_a_finished_run():
    """`gates` ticks to the target on the post plane of the last gate, which is
    also where a strike on it terminates the episode.  `finished` was set from
    `live` before `terminated` was consulted, so that crash scored as success --
    one episode in a hundred at a 0.8 m window.  Source check, because the loop
    needs a trained agent to run."""
    src = (pathlib.Path(__file__).resolve().parents[1] / "evaluation" / "evaluate.py").read_text()
    assert "finished |= live & ~terminated & (gates >= target_gates)" in src
    assert src.index("terminated = np.asarray(term) & live") < src.index("finished |= live & ~terminated")


def _flight(offset_y, yaw=0.0, n=60, dt=1 / 90):
    """A level flight along +x through a gate at the origin, `offset_y` m to the side,
    with the airframe yawed `yaw` rad against the flight direction."""
    import numpy as np

    x = np.linspace(-1.0, 1.0, n)
    pos = np.stack([x, np.full(n, offset_y), np.full(n, 0.0)], -1)
    q = np.tile([np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)], (n, 1))
    return pos, q, dt


def test_swept_footprint_check_uses_the_whole_airframe():
    import numpy as np

    from skydreamer.hardware import check_flight

    gates = [(np.zeros(3), 0.0, True)]
    # Aligned, the X frame reaches 0.088 + 0.0635 = 0.152 m sideways.
    pos, q, dt = _flight(0.55)
    assert check_flight(pos, q, gates, len(pos), dt)[0]
    pos, q, dt = _flight(0.65)
    assert not check_flight(pos, q, gates, len(pos), dt)[0]
    # A virtual gate only looks at the centre.
    assert check_flight(pos, q, [(np.zeros(3), 0.0, False)], len(pos), dt)[0]


def test_physical_protocol_cannot_count_a_gate_flown_past():
    """The swept check leaves a centre crossing more than `near` from a gate to
    another gate (G2 sits 1.5 m above G3 on our track), so it must never be the
    only judge of a crossing that far out: the sim's own window ends the flight
    first.  At the old 3 m window a flight 1.4-3 m beside a gate passed both."""
    import inspect

    import numpy as np

    from skydreamer.hardware import GATE_INNER, check_flight

    ev = _load_evaluate()
    near = inspect.signature(check_flight).parameters["near"].default
    ok, events = check_flight(*_flight(near + 0.1)[:2], [(np.zeros(3), 0.0, True)], 60, 1 / 90)
    assert ok and events == []                       # unseen by the swept check
    d_g = ev.PROTOCOLS["physical"]["d_g"]
    assert d_g <= near - 0.2                         # a step's drift short of `near`
    assert bool(T.gate_collision(jnp.array([0.1, near - 0.1, 0.0]), d_g))
    # and no flight a real opening passes is cut short by it
    assert d_g >= max(T.TEAM_INNER, GATE_INNER) / 2


def test_swept_footprint_check_depends_on_attitude():
    import numpy as np

    from skydreamer.hardware import check_flight

    gates = [(np.zeros(3), 0.0, True)]
    # Yawed 45 deg an arm points sideways: 0.125 + 0.0635 = 0.19 m reach.  The same
    # centre line that clears the opening aligned does not clear it yawed.
    pos, q, dt = _flight(0.58)
    assert check_flight(pos, q, gates, len(pos), dt)[0]
    pos, q, dt = _flight(0.58, yaw=np.pi / 4)
    assert not check_flight(pos, q, gates, len(pos), dt)[0]


def test_hw_task_is_our_drone_and_gate_and_does_not_leak():
    import jax

    from skydreamer import hardware
    from skydreamer.embodied_env import SkyDreamer
    from skydreamer.params import NOMINAL

    hw = SkyDreamer("hw_inverted_loop", max_steps=50, seed=1)
    cfg = hw.cfg
    assert abs(float(cfg.track.outer[0]) - hardware.GATE_OUTER) < 1e-5
    assert abs(float(cfg.track.inner[0]) - hardware.GATE_INNER) < 1e-5
    assert cfg.cam_offset == hardware.CAM_FORWARD
    assert cfg.d_g == hardware.HW_PROFILE["d_g"] and cfg.t_g == hardware.HW_PROFILE["t_g"]
    twr = NOMINAL["k_w"] * 4 * NOMINAL["w_max"] ** 2 / 9.81
    assert abs(twr - hardware.TWR_CENTRAL) < 1e-6
    # The window the episode draws is ours, not Table III's (0.8 / 1.0).
    with jax.transfer_guard("allow"):
        state, _ = hw._reset(jax.random.key(0))
    assert min(abs(float(state.d_g) - v) for v in (0.65, 0.60)) < 1e-6 and abs(float(state.t_g) - 0.40) < 1e-6

    # Building the paper's env afterwards in the same process restores the paper's thrust.
    paper = SkyDreamer("inverted_loop", max_steps=50, seed=1)
    assert paper.cfg.cam_offset == 0.0 and paper.cfg.d_g is None
    assert abs(float(paper.cfg.track.outer[0]) - 2.7) < 1e-5
    assert NOMINAL["k_w"] == hardware.PAPER_K_W


def test_finetune_stages_switch_our_conditions_on_in_order():
    from skydreamer import hardware
    from skydreamer.embodied_env import SkyDreamer
    from skydreamer.params import NOMINAL

    twr = lambda: NOMINAL["k_w"] * 4 * NOMINAL["w_max"] ** 2 / 9.81  # noqa: E731
    # stage: (frame outer, thrust-to-weight, our window?)
    want = {"hw1_": (2.4, hardware.NOMINAL_TWR, False), "hw2_": (2.1, hardware.NOMINAL_TWR, False),
            "hw3_": (2.1, hardware.TWR_CENTRAL, False), "hw_": (2.1, hardware.TWR_CENTRAL, True)}
    try:
        for prefix, (outer, thrust, ours) in want.items():
            cfg = SkyDreamer(prefix + "inverted_loop", max_steps=50, seed=1).cfg
            assert abs(float(cfg.track.outer[0]) - outer) < 1e-5, prefix
            assert cfg.cam_offset == hardware.CAM_FORWARD and cfg.fov == hardware.CAM_FOV, prefix
            assert abs(twr() - thrust) < 1e-6, prefix
            if ours:
                assert cfg.d_g == (0.65, 0.60) and cfg.t_g == 0.40
            else:   # the paper's: Table III's d_g, the track's own t_g
                assert cfg.d_g is None and cfg.t_g is None, prefix
    finally:
        hardware.apply_dynamics(None)

    # Every stage is scored on the full profile; a paper run keeps its track.
    assert hardware.full_hw("hw2_inverted_loop") == "hw_inverted_loop"
    assert hardware.full_hw("hw1_big") == "hw_big"
    assert hardware.full_hw("inverted_loop") == "inverted_loop"


def test_finetune_schedule_names_real_tasks():
    import importlib.util
    import pathlib

    from skydreamer.embodied_env import TRACKS

    path = pathlib.Path(__file__).resolve().parent.parent / "training" / "train.py"
    spec = importlib.util.spec_from_file_location("train_script", path)
    train = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(train)
    for name, sched in train.FINETUNE.items():
        steps = [s for s, _, _ in sched]
        assert steps == sorted(steps) and len(set(steps)) == len(steps), name
        for _, task, _ in sched:
            assert task in TRACKS, (name, task)
        # Every stage before the last explores at the default entropy; the last is
        # the paper's phase-3 fine-tune -- run 6's biggest gain came at that switch.
        assert all(over == train.PHASE_ARGS[2] for _, _, over in sched[:-1]), name
        assert sched[-1][2] == train.PHASE_ARGS[3], name
    # run 6 is unchanged; run 7 ends on our track with the real window
    assert [t for _, t, _ in train.FINETUNE["hw"]] == [
        "hw1_inverted_loop", "hw2_inverted_loop", "hw3_inverted_loop",
        "hw_inverted_loop", "hw_inverted_loop"]
    assert train.FINETUNE["hw"][-1][0] == 9e6
    assert [(s, t) for s, t, _ in train.FINETUNE["team"]] == [
        (1.5e6, "hwg_inverted_loop"), (4e6, "hwg_team"), (7e6, "hw_team"), (10e6, "hw_team")]
    # run 7b restarts run 7's 4M agent at the wider window, then run 7's last stages
    assert [(s, t) for s, t, _ in train.FINETUNE["team2"]] == [
        (3e6, "hwg_team"), (6e6, "hw_team"), (8e6, "hw_team")]
    # run 7c sharpens run 7b's 8M agent: one stage, phase 3 from the start
    assert [(s, t) for s, t, _ in train.FINETUNE["team3"]] == [(3e6, "hwp_team")]
    assert train.FINETUNE["team3"][0][2] == train.PHASE_ARGS[3]
    # run 7d: 7c's window, 7b's speed penalty, the real floor
    assert [(s, t) for s, t, _ in train.FINETUNE["team4"]] == [(2e6, "hwr_team")]
    assert train.FINETUNE["team4"][0][2] == train.PHASE_ARGS[3]
    assert [(s, t) for s, t, _ in train.FINETUNE["team5"]] == [(3e6, "hwf_team")]
    assert train.FINETUNE["team5"][0][2] == train.PHASE_ARGS[3]
    # run 7f: run 7e's 3M agent, airframe gate test and altitude margin, 5M
    assert [(s, t) for s, t, _ in train.FINETUNE["team6"]] == [(5e6, "hwa_team")]
    assert train.FINETUNE["team6"][0][2] == train.PHASE_ARGS[3]
    assert [(s, t) for s, t, _ in train.FINETUNE["team7"]] == [(3e6, "hwm_team")]
    assert train.FINETUNE["team7"][0][2] == train.PHASE_ARGS[3]
    # run 7h: run 7f's 3M agent again, no leaning before it is off the floor, 2M
    assert [(s, t) for s, t, _ in train.FINETUNE["team8"]] == [(2e6, "hwl_team")]
    assert train.FINETUNE["team8"][0][2] == train.PHASE_ARGS[3]
    # run 7i: run 7f's 3M agent again, each gate's approach line, 2M
    assert [(s, t) for s, t, _ in train.FINETUNE["team9"]] == [(2e6, "hwi_team")]
    assert train.FINETUNE["team9"][0][2] == train.PHASE_ARGS[3]
    # run 7j, a diagnostic: run 7f's 3M agent with the true state as an input, 2M
    assert [(s, t) for s, t, _ in train.FINETUNE["oracle"]] == [(2e6, "hwo_team")]
    assert train.FINETUNE["oracle"][0][2] == train.PHASE_ARGS[3]
    # run 7k: 7f's profile, only the track changes
    assert [(s, t) for s, t, _ in train.FINETUNE["team10"]] == [(3e6, "hwa_team44up")]
    assert train.FINETUNE["team10"][0][2] == train.PHASE_ARGS[3]


def test_forward_camera_moves_the_viewpoint():
    import jax
    import jax.numpy as jnp
    import numpy as np

    from skydreamer.env import _render_augmented
    from skydreamer.embodied_env import SkyDreamer

    from skydreamer import hardware

    env = SkyDreamer("hw_inverted_loop", max_steps=50, seed=1)
    try:
        cfg = env.cfg
        with jax.transfer_guard("allow"):
            state, _ = env._reset(jax.random.key(3))
            a = np.asarray(_render_augmented(state, cfg._replace(cam_offset=0.0)))
            b = np.asarray(_render_augmented(state, cfg._replace(cam_offset=0.5)))
    finally:
        hardware.apply_dynamics(None)   # NOMINAL is process-global
    assert a.shape == b.shape and not np.array_equal(a, b)


def test_hw_camera_field_of_view_blanks_the_rows_it_cannot_see():
    import numpy as np

    from skydreamer.hardware import CAM_FOV
    from skydreamer.render import fov_valid

    m = np.asarray(fov_valid(64, 64, CAM_FOV))
    assert m[:, :].sum(0).min() == 52 and m[6:58].all() and not m[:6].any() and not m[58:].any()
    # a camera at least as wide as the nominal K in both directions loses nothing
    assert np.asarray(fov_valid(64, 64, (120.0, 110.0))).all()


def test_team_track_is_the_plotted_room_not_its_mirror():
    """gate_map.yaml is right-handed with Z up; the simulator is NED.  Swapping
    x/y (not just flipping z) keeps the handedness, so the turns go the same way."""
    tr = T.team_track()
    pos, yaw = np.asarray(tr.pos), np.asarray(tr.yaw)
    plot = np.stack([pos[:, 1], pos[:, 0], -pos[:, 2]], 1)          # back to map X, Y, Z
    plot_yaw = (90.0 - np.degrees(yaw)) % 360.0
    np.testing.assert_allclose(plot, [[-2, -1, .75], [0, 4, 2.25], [0, 4, .75], [2, -1, .75]], atol=1e-6)
    np.testing.assert_allclose(plot_yaw, [90.0, 90.0, 270.0, 270.0], atol=1e-4)
    assert abs(float(tr.inner[0]) - 1.2) < 1e-6 and abs(float(tr.outer[0]) - 1.5) < 1e-6
    assert bool(np.asarray(tr.visible).all())
    # G2 stands exactly on G3; G1, G3, G4 stand on the floor
    assert abs(plot[1, 2] - plot[2, 2] - 1.5) < 1e-6 and np.allclose(plot[[0, 2, 3], 2], 0.75)
    # G1 is flown toward G2 and G3 toward G4 (plan view), as the map's arrows are
    for i in (0, 2):
        d = pos[(i + 1) % 4, :2] - pos[i, :2]
        assert d @ np.array([np.cos(yaw[i]), np.sin(yaw[i])]) > 0, i
    # and the whole track is inside the room
    x_lo, x_hi, y_lo, y_hi, ceiling = T.ROOMS["team"]
    assert (pos[:, 0] > x_lo).all() and (pos[:, 0] < x_hi).all()
    assert (pos[:, 1] > y_lo).all() and (pos[:, 1] < y_hi).all() and (-pos[:, 2] < ceiling).all()


def test_team4up_is_team_with_g4_half_a_metre_up_and_nothing_else():
    """The G4-on-a-stand what-if: one gate moved, every per-track setting shared,
    and the hw/oracle prefixes resolve on it as on `team`."""
    from skydreamer import hardware
    from skydreamer.embodied_env import SkyDreamer, TRACKS

    a, b = T.team_track(), T.team4up_track()
    dz = np.asarray(b.pos) - np.asarray(a.pos)
    np.testing.assert_allclose(dz[:3], 0, atol=1e-7)
    np.testing.assert_allclose(dz[3], [0, 0, -T.G4_RAISE], atol=1e-7)   # NED: up is -z
    np.testing.assert_allclose(np.asarray(b.yaw), np.asarray(a.yaw))
    for table in (T.APPROACH, T.ROOMS, T.V_CAP, T.FLOOR, T.LAUNCH, T.AIR_START, T.ERODE_PX,
                  hardware.OWN_GATE_D_G):
        assert table["team4up"] == table["team"]
    assert "hw_team4up" in TRACKS and "hwoe_team4up" in TRACKS
    # evaluate.py: run 7f (trained on hwa_team) asked for `--track team4up`
    assert hardware.full_hw("hw_team4up") == "hw_team4up"
    assert hardware.keep_oracle("hwo_team", "hw_team4up") == "hwoe_team4up"
    ea, eb = SkyDreamer("hw_team"), SkyDreamer("hw_team4up")
    ea._build(); eb._build()
    la, lb = (jax.tree.leaves(e.cfg._replace(track=None)) for e in (ea, eb))
    assert len(la) == len(lb) and all(np.array_equal(np.asarray(x), np.asarray(y)) for x, y in zip(la, lb))
    c = np.asarray(T.team14up_track().pos) - np.asarray(a.pos)
    np.testing.assert_allclose(c[1:3], 0, atol=1e-7)
    np.testing.assert_allclose(c[[0, 3], 2], [-T.G1_RAISE, -T.G4_RAISE], atol=1e-7)
    assert "hw_team14up" in TRACKS and hardware.OWN_GATE_D_G["team14up"] == hardware.OWN_GATE_D_G["team"]
    c = np.asarray(T.team44up_track().pos) - np.asarray(a.pos)
    np.testing.assert_allclose(c[1:3], 0, atol=1e-7)
    np.testing.assert_allclose(c[[0, 3], 2], [-0.5, -0.5], atol=1e-7)
    assert "hw_team44up" in TRACKS and hardware.OWN_GATE_D_G["team44up"] == hardware.OWN_GATE_D_G["team"]
    # run 7k trains on hwa_team44up: run 7f's profile, only the gates moved
    ea, eb = SkyDreamer("hwa_team"), SkyDreamer("hwa_team44up")
    la, lb = (jax.tree.leaves(e.cfg._replace(track=None)) for e in (ea, eb))
    assert len(la) == len(lb) and all(np.array_equal(np.asarray(x), np.asarray(y)) for x, y in zip(la, lb))
    assert hardware.full_hw("hwa_team44up") == "hw_team44up"
    # the raised G4's frame still clears the ceiling
    assert -float(np.asarray(b.pos)[3, 2]) + T.TEAM_OUTER / 2 < T.ROOMS["team"][4]


def test_hw_team_keeps_our_gate_and_window_and_the_room_walls():
    from skydreamer import hardware
    from skydreamer.embodied_env import SkyDreamer

    try:
        for task in ("hw1_team", "hw_team"):
            env = SkyDreamer(task, max_steps=50, seed=1)
            cfg = env.cfg
            # not swapped for gate_outer (2.4 / 2.1): this track is laid out with our gate
            assert abs(float(cfg.track.outer[0]) - 1.5) < 1e-6, task
            assert cfg.d_g == hardware.OWN_GATE_D_G["team"] and cfg.room == T.ROOMS["team"], task
            x_lo, x_hi, y_lo, y_hi, ceiling = cfg.room
            reset_b, _ = batched(cfg._replace(train_fraction=0.7))
            with jax.transfer_guard("allow"):
                st, _ = reset_b(jax.random.split(jax.random.key(0), 256))
                p = np.asarray(st.s.p)
            m = 0.3 - 1e-5
            assert (p[:, 0] >= x_lo + m).all() and (p[:, 0] <= x_hi - m).all(), task
            assert (p[:, 1] >= y_lo + m).all() and (p[:, 1] <= y_hi - m).all(), task
            # launched starts (track.LAUNCH) rest on the floor; the rest stay off it
            air = ~np.asarray(st.grounded)
            assert np.allclose(-p[~air, 2], T.LAUNCH["team"][4]), task
            assert (-p[air, 2] >= m).all() and (-p[:, 2] <= ceiling - m).all(), task
    finally:
        hardware.apply_dynamics(None)
    # the paper's tracks have no room
    assert SkyDreamer("inverted_loop", max_steps=50, seed=1).cfg.room is None


def test_leaving_the_room_ends_the_episode():
    cfg = EnvConfig(track=T.team_track(), room=T.ROOMS["team"], train_fraction=0.0)
    with jax.transfer_guard("allow"):
        state, _ = reset(jax.random.key(0), cfg)
        ceiling = T.ROOMS["team"][4]
        up = state._replace(s=state.s._replace(p=state.s.p.at[2].set(-(ceiling + 0.2)),
                                               v=jnp.zeros(3)))
        _, _, _, terminal, _ = env_step(up, jnp.full(4, 0.5), cfg)
        s2, *_ = env_step(up, jnp.full(4, 0.5), cfg)
        assert bool(terminal) and int(s2.term_cause) == 4
        # the same state without a room keeps flying
        _, _, _, terminal, _ = env_step(up, jnp.full(4, 0.5), cfg._replace(room=None))
        assert not bool(terminal)


def test_speed_over_the_cap_costs_more_than_the_progress_it_buys():
    cap = T.V_CAP["team"]
    v = lambda speed: jnp.array([speed, 0.0, 0.0])  # noqa: E731
    assert float(T.speed_penalty(v(cap), cap)) == 0.0
    assert float(T.speed_penalty(v(cap - 1.0), cap)) == 0.0
    # straight at the target, each m/s over the cap is a net loss
    over = 3.0
    gain = T.W_PROG * over / T.CONTROL_FREQ
    assert float(T.speed_penalty(v(cap + over), cap)) > gain

    cfg = EnvConfig(track=T.team_track(), room=T.ROOMS["team"], train_fraction=0.0)
    with jax.transfer_guard("allow"):
        state, _ = reset(jax.random.key(0), cfg)
        fast = state._replace(s=state.s._replace(v=jnp.array([0.0, 0.0, -9.0])))
        u = jnp.full(4, 0.5)
        _, _, r_free, *_ = env_step(fast, u, cfg)
        _, _, r_cap, *_ = env_step(fast, u, cfg._replace(v_cap=cap))
        _, _, r_slow_free, *_ = env_step(state, u, cfg)
        _, _, r_slow_cap, *_ = env_step(state, u, cfg._replace(v_cap=cap))
    assert float(r_cap) < float(r_free) - 0.1
    assert abs(float(r_slow_cap) - float(r_slow_free)) < 1e-6   # starts at rest: no cost


def test_only_our_room_track_has_a_speed_cap():
    from skydreamer import hardware
    from skydreamer.embodied_env import SkyDreamer

    try:
        for task in ("hwg_team", "hw_team"):
            assert SkyDreamer(task, max_steps=50, seed=1).cfg.v_cap == T.V_CAP["team"], task
        for task in ("inverted_loop", "hw_inverted_loop", "hwg_inverted_loop"):
            assert SkyDreamer(task, max_steps=50, seed=1).cfg.v_cap is None, task
    finally:
        hardware.apply_dynamics(None)


def test_run_7c_trains_at_the_real_window_under_a_steeper_speed_penalty():
    from skydreamer import hardware
    from skydreamer.embodied_env import SkyDreamer

    try:
        cfg = SkyDreamer("hwp_team", max_steps=50, seed=1).cfg
        ref = SkyDreamer("hw_team", max_steps=50, seed=1).cfg
    finally:
        hardware.apply_dynamics(None)
    # train window = eval window = the real 0.45; everything else is hw_team's
    assert cfg.d_g == (0.45, 0.45) and ref.d_g == (0.50, 0.45)
    assert cfg.w_speed == T.W_SPEED_STRICT and ref.w_speed == T.W_SPEED
    assert T.W_SPEED_STRICT > T.W_SPEED
    for f in ("v_cap", "room", "t_g", "cam_offset", "fov"):
        assert getattr(cfg, f) == getattr(ref, f), f
    assert np.allclose(np.asarray(cfg.track.inner), np.asarray(ref.track.inner))
    assert np.allclose(np.asarray(cfg.track.outer), np.asarray(ref.track.outer))
    # scored as hw_team, so its numbers line up with run 7b's
    assert hardware.full_hw("hwp_team") == "hw_team"
    # the steeper weight reaches the reward
    with jax.transfer_guard("allow"):
        state, _ = reset(jax.random.key(0), ref)
        fast = state._replace(s=state.s._replace(v=jnp.array([0.0, 0.0, -8.0])))   # climbing
        u = jnp.full(4, 0.5)
        _, _, r_old, *_ = env_step(fast, u, ref)
        _, _, r_new, *_ = env_step(fast, u, ref._replace(w_speed=T.W_SPEED_STRICT))
    # charged on the next state's speed, which gravity has just slowed a little
    over = (float(r_old) - float(r_new)) / (T.W_SPEED_STRICT - T.W_SPEED)
    assert 0.95 * (8.0 - T.V_CAP["team"]) < over <= 8.0 - T.V_CAP["team"]


def test_our_room_crashes_at_its_floor_not_half_a_metre_up():
    from skydreamer import hardware
    from skydreamer.embodied_env import SkyDreamer

    try:
        for task in ("hw_team", "hwr_team", "hwp_team"):
            cfg = SkyDreamer(task, max_steps=50, seed=1).cfg
            assert cfg.floor == (hardware.REACH, T.FLOOR["team"]), task
        assert SkyDreamer("hw_inverted_loop", max_steps=50, seed=1).cfg.floor is None
        r = SkyDreamer("hwr_team", max_steps=50, seed=1).cfg
    finally:
        hardware.apply_dynamics(None)
    assert r.d_g == (0.45, 0.45) and r.w_speed == T.W_SPEED
    assert hardware.full_hw("hwr_team") == "hw_team"

    reach, clear = hardware.REACH, T.FLOOR["team"]
    p = lambda alt: jnp.array([0.0, 0.0, -alt])                     # noqa: E731
    e = lambda deg: jnp.array([jnp.deg2rad(deg), 0.0, 0.0])         # noqa: E731
    down = jnp.array([0.0, 0.0, 3.0])
    # 0.45 m up, banked 70 deg and falling: II-C's test calls that the ground,
    # though the lowest prop tip is still 0.27 m above it
    assert bool(T.ground_collision(p(0.45), down, e(70.0)))
    assert not bool(T.floor_collision(p(0.45), e(70.0), reach, clear))
    # level just over the clearance flies; a prop tip at the clearance does not
    assert not bool(T.floor_collision(p(clear + 0.02), e(0.0), reach, clear))
    assert bool(T.floor_collision(p(clear - 0.02), e(0.0), reach, clear))
    assert bool(T.floor_collision(p(clear + reach - 0.02), e(90.0), reach, clear))


def _team_cfg(task):
    from skydreamer import hardware
    from skydreamer.embodied_env import SkyDreamer

    try:
        return SkyDreamer(task, max_steps=200, seed=1).cfg
    finally:
        hardware.apply_dynamics(None)


def _launched(cfg, n=64):
    """A batch of evaluation-column (launch) starts, under our drone's thrust."""
    with jax.transfer_guard("allow"):
        st, _ = jax.vmap(lambda k: reset(k, cfg._replace(train_fraction=0.0)))(
            jax.random.split(jax.random.key(3), n))
    return st


def test_run_7e_launches_from_the_floor_in_front_of_g1():
    from skydreamer import hardware

    cfg = _team_cfg("hw_team")
    d_lo, d_hi, y_half, yaw_half, rest = T.LAUNCH["team"]
    assert cfg.launch == T.LAUNCH["team"] and cfg.w_floor == 0.0
    assert cfg.air_start_alt == T.AIR_START["team"]
    assert _team_cfg("hw_inverted_loop").launch is None
    hardware.apply_dynamics(hardware.TWR_CENTRAL)
    try:
        st = _launched(cfg)
        g1, yaw = np.asarray(cfg.track.pos[0]), float(cfg.track.yaw[0])
        loc = (np.asarray(st.s.p) - g1) @ np.asarray(T.gate_rotation(yaw)).T
        assert np.all((-loc[:, 0] >= d_lo - 1e-5) & (-loc[:, 0] <= d_hi + 1e-5))
        assert np.all(np.abs(loc[:, 1]) <= y_half + 1e-5)
        assert np.allclose(-np.asarray(st.s.p)[:, 2], rest)
        eul = np.asarray(jax.vmap(quat_to_euler)(st.s.q))
        assert np.allclose(eul[:, :2], 0.0, atol=1e-6)
        assert np.all(np.abs(np.rad2deg(eul[:, 2] - yaw)) <= yaw_half + 1e-4)
        assert np.allclose(np.asarray(st.s.motor), np.asarray(st.params.w_min)[:, None])
        assert np.all(np.asarray(st.grounded)) and not np.any(np.asarray(st.airborne))

        # the training column still starts mid-air in front of any gate, never
        # lower than air_start_alt (Table III's range is under our floor)
        with jax.transfer_guard("allow"):
            tr, _ = jax.vmap(lambda k: reset(k, cfg._replace(train_fraction=1.0)))(
                jax.random.split(jax.random.key(4), 256))
        assert np.all(-np.asarray(tr.s.p)[:, 2] >= cfg.air_start_alt - 1e-5)
        assert not np.any(np.asarray(tr.grounded)) and np.all(np.asarray(tr.airborne))
    finally:
        hardware.apply_dynamics(None)


def test_the_floor_holds_a_launched_drone_until_it_climbs():
    from skydreamer import hardware

    cfg = _team_cfg("hw_team")
    hardware.apply_dynamics(hardware.TWR_CENTRAL)
    try:
        st = _launched(cfg, 16)
        p0 = np.asarray(st.s.p)
        step_b = jax.jit(jax.vmap(lambda s, u: env_step(s, u, cfg)))
        with jax.transfer_guard("allow"):
            idle = jnp.zeros((16, 4))
            for _ in range(60):                       # motors at idle: it stays put
                st, _, r, term, _ = step_b(st, idle)
                assert not np.any(np.asarray(term))
            assert np.allclose(np.asarray(st.s.p), p0, atol=1e-6)
            assert np.allclose(np.asarray(st.s.v), 0.0)
            assert np.all(np.asarray(st.grounded))
            full = jnp.ones((16, 4))
            for _ in range(7):                        # full throttle: it lifts off
                st, _, r, term, _ = step_b(st, full)
                assert not np.any(np.asarray(term))
        # (open loop the motors' moment imbalance rolls it ~25 deg by 0.1 s, and a
        # prop tip touches the floor -- holding it level is the policy's job)
        assert not np.any(np.asarray(st.grounded))
        assert np.all(-np.asarray(st.s.p)[:, 2] > T.LAUNCH["team"][4] + 0.001)
        assert np.all(np.asarray(st.s.v)[:, 2] < 0.0)
        assert not np.any(np.asarray(st.airborne))
        # clear of the floor's crash clearance at any tilt: the floor rule takes over
        one = jax.tree.map(lambda a: a[0], st)
        one = one._replace(s=one.s._replace(p=one.s.p.at[2].set(-0.30), v=jnp.array([0.0, 0.0, -1.0]),
                                            q=euler_to_quat(0.0, 0.0, cfg.track.yaw[0]),
                                            omega_b=jnp.zeros(3)))
        with jax.transfer_guard("allow"):
            one, _, _, term, _ = env_step(one, jnp.full(4, 0.6), cfg)
        assert bool(one.airborne) and not bool(term)
    finally:
        hardware.apply_dynamics(None)


def test_a_launched_drone_crashes_on_a_prop_tip_or_a_hard_touchdown():
    from skydreamer import hardware

    cfg = _team_cfg("hw_team")
    rest = T.LAUNCH["team"][4]
    hardware.apply_dynamics(hardware.TWR_CENTRAL)
    try:
        st = jax.tree.map(lambda a: a[0], _launched(cfg, 1))
        hover = jnp.full(4, 0.0)

        def after(alt, vz, roll_deg):
            s = st._replace(grounded=jnp.array(False), s=st.s._replace(
                p=st.s.p.at[2].set(-alt), v=jnp.array([0.0, 0.0, vz]),
                q=euler_to_quat(jnp.deg2rad(roll_deg), 0.0, 0.0)))
            with jax.transfer_guard("allow"):
                new, _, _, term, _ = env_step(s, hover, cfg)
            return new, bool(term), int(new.term_cause)

        # came back down gently: rests on the floor again
        new, term, _ = after(rest + 0.002, 0.5, 0.0)
        assert not term and bool(new.grounded) and float(new.s.v[2]) == 0.0
        # came down at 2 m/s: II-C's v_z > 1
        _, term, cause = after(rest + 0.002, 2.0, 0.0)
        assert term and cause == 2
        # banked 30 deg 8 cm up: a prop tip is on the floor
        _, term, cause = after(0.08, 0.0, 30.0)
        assert term and cause == 2
        # 8 cm up and level, climbing: below floor's 0.10 m clearance, but not yet
        # clear of the floor it took off from, so not a crash
        _, term, _ = after(0.08, -1.0, 0.0)
        assert not term
    finally:
        hardware.apply_dynamics(None)


def test_floor_penalty_charges_a_sink_it_could_not_stop_and_nothing_else():
    reach, clear = 0.19, T.FLOOR["team"]
    lvl = jnp.zeros(3)
    pen = lambda alt, vz: float(T.floor_penalty(                          # noqa: E731
        jnp.array([0.0, 0.0, -alt]), jnp.array([3.0, 0.0, vz]), lvl, reach, clear))
    # the fit it encodes: a sink at safe_descent(room) stops in exactly `room`
    for room in (0.05, 0.2, 0.6):
        v = float(T.safe_descent(jnp.asarray(room)))
        assert abs(v * T.FLOOR_LAG + v * v / (2 * T.FLOOR_DECEL) - room) < 1e-5
    # level or climbing is free at any height; high up a fast sink is free too
    assert pen(0.2, 0.0) == 0.0 and pen(0.2, -2.0) == 0.0 and pen(2.0, 3.0) == 0.0
    # run 7d's finishers crossed G3 at a 0.73 m prop tip sinking 2.0 m/s: free
    assert pen(0.73, 1.95) == 0.0
    # 0.4 m up and still sinking 2 m/s: it could no longer stop above the buffer
    assert pen(0.40, 2.0) > 0.0
    edge = clear + T.FLOOR_BUFFER
    assert pen(edge, 0.3) == pytest.approx(T.W_FLOOR * 0.3, rel=1e-4)
    # 5x the progress a m/s of sink buys, and only on the hwf_ stage
    assert T.W_FLOOR == pytest.approx(5 * T.W_PROG / T.CONTROL_FREQ)
    assert _team_cfg("hwf_team").w_floor == T.W_FLOOR
    assert _team_cfg("hwr_team").w_floor == 0.0
    from skydreamer import hardware
    assert hardware.full_hw("hwf_team") == "hw_team"
    # and it reaches the reward
    cfg = _team_cfg("hwf_team")
    hardware.apply_dynamics(hardware.TWR_CENTRAL)
    try:
        with jax.transfer_guard("allow"):
            st, _ = reset(jax.random.key(0), cfg._replace(train_fraction=1.0))
            sink = st._replace(s=st.s._replace(p=st.s.p.at[2].set(-0.35),
                                               v=jnp.array([0.0, 0.0, 2.5]),
                                               q=euler_to_quat(0.0, 0.0, cfg.track.yaw[0])))
            u = jnp.full(4, 0.3)
            _, _, r_on, *_ = env_step(sink, u, cfg)
            _, _, r_off, *_ = env_step(sink, u, cfg._replace(w_floor=0.0))
        assert float(r_off) - float(r_on) > 0.1
    finally:
        hardware.apply_dynamics(None)


def _g2_view():
    """Camera 2 m before G2, level, at its height: the frame there is ~2 px wide."""
    q = euler_to_quat(jnp.float32(0.0), jnp.float32(-10 * np.pi / 180), jnp.float32(15 * np.pi / 180))
    c_e = jnp.array([0.0, 50 * np.pi / 180, 0.0])
    return jnp.array([2.0, -0.5, -2.25]), q, c_e


def test_run_7f_erosion_thins_our_frame_instead_of_wiping_it():
    tr = T.team_track()
    p, q, c_e = _g2_view()
    with jax.transfer_guard("allow"):
        full = float(render_mask(p, q, c_e, tr).sum())
        thin = float(render_mask(p, q, c_e, tr, shrink_px=T.ERODE_PX["team"]).sum())
        wiped = float(augment.erode1(render_mask(p, q, c_e, tr)).sum())
    # the paper's 1-pixel erosion leaves almost nothing of a 0.15 m frame at 2 m;
    # a quarter pixel -- the same fraction of the frame -- thins it and keeps it
    assert full > 80 and wiped < 0.1 * full
    assert 0.5 * full < thin < full
    # our track's every stage, the evaluation one too, thins; the paper's erodes
    from skydreamer.embodied_env import SkyDreamer
    from skydreamer.env import _render_augmented
    for task in ("hw_team", "hwf_team", "hwa_team"):
        assert _team_cfg(task).erode_px == T.ERODE_PX["team"], task
    assert SkyDreamer("inverted_loop", max_steps=50, seed=1).cfg.erode_px is None
    # and the env applies it when the episode's erosion is on
    cfg = _team_cfg("hw_team")
    with jax.transfer_guard("allow"):
        st, _ = reset(jax.random.key(0), cfg)
        st = st._replace(s=st.s._replace(p=p, q=q, omega_b=jnp.zeros(3)), c_e=c_e,
                         rs_s=jnp.float32(0.0))
        on = float(_render_augmented(st._replace(erode=jnp.array(True)), cfg).sum())
        off = float(_render_augmented(st._replace(erode=jnp.array(False)), cfg).sum())
    assert off > 50 and 0.5 * off < on < off


def test_swept_offset_matches_the_physical_evaluation():
    from skydreamer import hardware
    tr = T.team_track()
    pts = hardware.footprint()
    rng = np.random.default_rng(0)
    for _ in range(40):
        g = int(rng.integers(4))
        yaw = float(tr.yaw[g])
        R_gw = np.asarray(T.gate_rotation(jnp.float32(yaw)))
        off = rng.uniform(-0.45, 0.45, 2)
        speed = rng.uniform(3.0, 8.0)
        v_g = np.array([speed, *rng.uniform(-1.5, 1.5, 2)])
        att = rng.uniform(-0.7, 0.7, 2)
        q = np.asarray(euler_to_quat(jnp.float32(att[0]), jnp.float32(att[1]), jnp.float32(yaw)))
        steps = np.arange(-30, 30)
        loc = np.array([0.0, *off]) + np.outer(steps / 90 + 0.004, v_g)
        pos = np.asarray(tr.pos[g]) + loc @ R_gw
        _, ev = hardware.check_flight(pos, np.tile(q, (len(steps), 1)), [(np.asarray(tr.pos[g]), yaw, True)],
                                      len(steps), 1 / 90)
        k = ev[0][0] + 1        # the first step past the plane, what env.step sees
        with jax.transfer_guard("allow"):
            w = float(T.swept_offset(jnp.asarray(pos[k]), jnp.asarray(v_g @ R_gw), quat_to_matrix(jnp.asarray(q)),
                                     jnp.asarray(pts, jnp.float32), tr.pos[g], tr.yaw[g]))
        assert abs(w - ev[0][3]) < 0.01


def _at_g1(cfg, y, dyaw, speed=5.0):
    """A mid-air state 2 cm before G1's real plane, `y` m right of centre, heading
    `dyaw` rad off the gate's normal (still flying along it)."""
    yaw = cfg.track.yaw[0]
    R_gw = T.gate_rotation(yaw)
    st, _ = reset(jax.random.key(0), cfg._replace(train_fraction=1.0))
    p = cfg.track.pos[0] + R_gw.T @ jnp.array([-0.02, y, 0.0])
    s = st.s._replace(p=p, v=R_gw.T @ jnp.array([speed, 0.0, 0.0]), q=euler_to_quat(0.0, 0.0, yaw + dyaw),
                      omega_b=jnp.zeros(3))
    return st._replace(s=s, plane=jnp.array(1, jnp.int32), plane0=jnp.array(0, jnp.int32),
                       armed=jnp.array(True), grounded=jnp.array(False), airborne=jnp.array(True))


def test_run_7f_tests_the_real_gate_on_the_airframe():
    from skydreamer import hardware
    new, old = _team_cfg("hwa_team"), _team_cfg("hwf_team")
    assert new.swept_points is not None and old.swept_points is None
    assert _team_cfg("hw_team").swept_points is None     # evaluation scores it itself
    hardware.apply_dynamics(hardware.TWR_CENTRAL)
    u = jnp.full(4, 0.5)
    try:
        with jax.transfer_guard("allow"):
            # centre 0.44 m out, turned 30 deg to the gate: inside d_g (0.45), but a
            # prop tip crosses past the 0.6 m opening
            for cfg, struck in ((new, True), (old, False)):
                st, _, r, term, _ = env_step(_at_g1(cfg, 0.44, 0.5), u, cfg)
                assert bool(term) == struck and (int(st.term_cause) == 1) == struck
            # through the middle, level: passes, and pays for the airframe's offset
            st, _, r, term, _ = env_step(_at_g1(new, 0.0, 0.0), u, new)
            assert not bool(term) and int(st.plane) == 2
            w = float(T.swept_offset(st.s.p, st.s.v, quat_to_matrix(st.s.q),
                                     jnp.asarray(new.swept_points, jnp.float32),
                                     new.track.pos[0], new.track.yaw[0]))
            assert 0.1 < w < 0.3
            assert float(r) > T.W_GATE * (1 - w / 0.6) - 1.0
    finally:
        hardware.apply_dynamics(None)


def test_run_7g_charges_the_airframe_beyond_the_gate_margin():
    """hwm_ = hwa_ plus track.gate_margin_penalty at the real plane: free inside
    0.45 m, one gate's worth (-30) at the 0.6 m opening, and nowhere else."""
    assert float(T.gate_margin_penalty(jnp.float32(0.40))) == 0.0
    assert float(T.gate_margin_penalty(jnp.float32(0.60))) == pytest.approx(T.W_GATE, rel=1e-4)
    new, old = _team_cfg("hwm_team"), _team_cfg("hwa_team")
    assert new.w_gate_margin == T.W_GATE_MARGIN and old.w_gate_margin == 0.0
    assert _team_cfg("hw_team").w_gate_margin == 0.0
    # everything 7f had is kept
    assert new.swept_points is not None and new.w_alt == old.w_alt and new.w_floor == old.w_floor
    from skydreamer import hardware
    assert hardware.full_hw("hwm_team") == "hw_team"
    hardware.apply_dynamics(hardware.TWR_CENTRAL)
    u = jnp.full(4, 0.5)
    try:
        with jax.transfer_guard("allow"):
            for y, dyaw in ((0.0, 0.0), (0.30, 0.0), (0.36, 0.3)):
                st_n, _, r_n, term_n, _ = env_step(_at_g1(new, y, dyaw), u, new)
                st_o, _, r_o, term_o, _ = env_step(_at_g1(old, y, dyaw), u, old)
                assert not bool(term_n) and not bool(term_o) and int(st_n.plane) == 2
                w = float(T.swept_offset(st_n.s.p, st_n.s.v, quat_to_matrix(st_n.s.q),
                                         jnp.asarray(new.swept_points, jnp.float32),
                                         new.track.pos[0], new.track.yaw[0]))
                want = float(T.gate_margin_penalty(jnp.float32(w)))
                assert float(r_o) - float(r_n) == pytest.approx(want, abs=1e-3), (y, w)
            assert want > 5.0, "the last case must sit beyond the margin"
    finally:
        hardware.apply_dynamics(None)


def test_run_7f_charges_low_flight_once_it_has_been_above_the_margin():
    assert float(T.altitude_penalty(jnp.float32(0.6))) == 0.0
    assert float(T.altitude_penalty(jnp.float32(0.35))) == pytest.approx(0.1 * T.W_ALT, rel=1e-4)
    cfg = _team_cfg("hwa_team")
    assert cfg.w_alt == T.W_ALT and cfg.w_floor == T.W_FLOOR_STRONG == 2 * T.W_FLOOR
    assert _team_cfg("hwf_team").w_alt == 0.0 and _team_cfg("hw_team").w_alt == 0.0
    from skydreamer import hardware
    assert hardware.full_hw("hwa_team") == "hw_team"
    hardware.apply_dynamics(hardware.TWR_CENTRAL)
    u = jnp.full(4, 0.45)
    try:
        with jax.transfer_guard("allow"):
            st, _ = reset(jax.random.key(0), cfg._replace(train_fraction=1.0))
            level = euler_to_quat(0.0, 0.0, cfg.track.yaw[0])

            def at(alt, ok):
                s = st.s._replace(p=st.s.p.at[2].set(-alt), v=jnp.zeros(3), q=level, omega_b=jnp.zeros(3))
                return st._replace(s=s, alt_ok=jnp.array(ok))

            def charge(alt, ok):
                n, _, r_on, *_ = env_step(at(alt, ok), u, cfg)
                _, _, r_off, *_ = env_step(at(alt, ok), u, cfg._replace(w_alt=0.0))
                return float(r_off) - float(r_on), bool(n.alt_ok)

            # 0.30 m up, having been above 0.45: charged ~(0.45 - 0.30) W_ALT
            c, _ = charge(0.30, True)
            assert c == pytest.approx(0.15 * T.W_ALT, abs=0.02)
            # the same height on the way up from the floor, never above yet: free
            c, ok = charge(0.30, False)
            assert c == 0.0 and not ok
            # above the margin: free, and from now on it counts
            c, ok = charge(0.60, False)
            assert c == 0.0 and ok
            # a launch starts below it and is not yet armed
            st_l, _ = reset(jax.random.key(0), cfg._replace(train_fraction=0.0))
            assert not bool(st_l.alt_ok) and bool(st_l.grounded)
    finally:
        hardware.apply_dynamics(None)


def test_team_finetune_stages_bring_our_gate_then_our_track():
    from skydreamer import hardware
    from skydreamer.embodied_env import SkyDreamer

    try:
        # task: (inner, outer, d_g, has room)
        want = {"hwg_inverted_loop": (1.2, 1.5, (0.60, 0.45), False),
                "hwg_team": (1.2, 1.5, (0.60, 0.45), True),
                "hw_team": (1.2, 1.5, (0.50, 0.45), True)}
        for task, (inner, outer, d_g, room) in want.items():
            cfg = SkyDreamer(task, max_steps=50, seed=1).cfg
            assert abs(float(cfg.track.inner[0]) - inner) < 1e-6, task
            assert abs(float(cfg.track.outer[0]) - outer) < 1e-6, task
            assert cfg.d_g == d_g and cfg.t_g == 0.40, task
            assert (cfg.room is not None) == room, task
            assert cfg.cam_offset == hardware.CAM_FORWARD and cfg.fov == hardware.CAM_FOV, task
        # the run 6 profile still has its 2.1 m gate
        cfg = SkyDreamer("hw_inverted_loop", max_steps=50, seed=1).cfg
        assert abs(float(cfg.track.outer[0]) - 2.1) < 1e-5 and cfg.d_g == (0.65, 0.60)
    finally:
        hardware.apply_dynamics(None)
    # `hwg_` already has the real gate and the real eval window, so it is scored as is
    assert hardware.full_hw("hwg_inverted_loop") == "hwg_inverted_loop"
    assert hardware.full_hw("hwg_team") == "hwg_team"
    assert hardware.full_hw("hw3_inverted_loop") == "hw_inverted_loop"


def test_milestone_snapshots_copy_each_million_once(tmp_path):
    import importlib.util
    import pickle

    path = pathlib.Path(__file__).resolve().parents[1] / "training" / "milestone_snapshots.py"
    spec = importlib.util.spec_from_file_location("milestone_snapshots", path)
    ms = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ms)

    run = tmp_path / "run"
    (run / "ckpt").mkdir(parents=True)
    (run / "config.yaml").write_text("jax:\n  prealloc: true\n")
    out = run / "snapshots"

    def save(step, name):
        d = run / "ckpt" / name
        d.mkdir()
        (d / "step.pkl").write_bytes(pickle.dumps(step))
        (d / "agent.pkl").write_bytes(b"x")
        (d / "done").write_text("")
        (run / "ckpt" / "latest").write_text(name)

    assert ms.poll(run, out, 1_000_000, 0) == 0          # no checkpoint yet
    save(900_000, "a")
    assert ms.poll(run, out, 1_000_000, 0) == 0 and not out.exists()
    save(1_050_000, "b")
    assert ms.poll(run, out, 1_000_000, 0) == 1
    snap = out / "step_000001050000"
    assert (snap / "ckpt" / "latest").read_text() == "b"
    assert "prealloc: false" in (snap / "config.yaml").read_text()
    save(1_400_000, "c")                                  # same milestone: no copy
    assert ms.poll(run, out, 1_000_000, 1) == 1 and len(list(out.glob("step_*"))) == 1
    save(2_100_000, "d")
    assert ms.poll(run, out, 1_000_000, 1) == 2 and len(list(out.glob("step_*"))) == 2
    # a resumed run picks up where the copies are
    assert ms.done_milestones(out, 1_000_000) == 2


def test_run_7h_charges_leaning_before_the_airframe_is_clear_of_the_floor():
    """hwl_ = hwa_ plus track.launch_tip_penalty: the lowest prop tip under 2 cm
    before the airframe is clear of the floor, and nothing once it is."""
    assert float(T.launch_tip_penalty(jnp.float32(0.05))) == 0.0
    assert float(T.launch_tip_penalty(jnp.float32(0.0))) == pytest.approx(
        T.W_LAUNCH_TIP * T.LAUNCH_TIP_BUFFER, rel=1e-4)
    new, old = _team_cfg("hwl_team"), _team_cfg("hwa_team")
    assert new.w_launch_tip == T.W_LAUNCH_TIP and old.w_launch_tip == 0.0
    assert _team_cfg("hw_team").w_launch_tip == 0.0      # evaluation: no shaping
    # everything 7f had is kept, and 7g's gate margin is not
    assert new.swept_points is not None and new.w_alt == old.w_alt and new.w_floor == old.w_floor
    assert new.w_gate_margin == 0.0 and new.launch == old.launch
    from skydreamer import hardware
    assert hardware.full_hw("hwl_team") == "hw_team"
    hardware.apply_dynamics(hardware.TWR_CENTRAL)
    u = jnp.full(4, 0.6)
    try:
        with jax.transfer_guard("allow"):
            st0 = jax.tree.map(lambda a: a[0], _launched(new, n=4))
            assert bool(st0.grounded) and not bool(st0.airborne)
            reach = new.floor[0]

            def lifted(alt, roll_deg, airborne):
                s = st0.s._replace(
                    p=st0.s.p.at[2].set(-alt), v=jnp.zeros(3), omega_b=jnp.zeros(3),
                    q=euler_to_quat(jnp.radians(roll_deg), 0.0, quat_to_euler(st0.s.q)[2]))
                return st0._replace(s=s, grounded=jnp.array(False), airborne=jnp.array(airborne))

            # 11 cm up, rolled 30 deg, below hover thrust: the tip under 2 cm --
            # charged, not crashed
            st = lifted(0.11, 30.0, False)
            st_n, _, r_n, term_n, _ = env_step(st, jnp.full(4, 0.3), new)
            st_o, _, r_o, term_o, _ = env_step(st, jnp.full(4, 0.3), old)
            assert not bool(term_n) and not bool(term_o) and not bool(st_n.airborne)
            tip = float(T.lowest_point(st_n.s.p, quat_to_euler(st_n.s.q), reach))
            assert 0.0 < tip < T.LAUNCH_TIP_BUFFER
            want = float(T.launch_tip_penalty(jnp.float32(tip)))
            assert want > 1.0
            assert float(r_o) - float(r_n) == pytest.approx(want, abs=1e-3)
            # in the air (airborne, at G1): the same reward as 7f's
            st = _at_g1(new, 0.1, 0.0)
            _, _, r_n, _, _ = env_step(st, u, new)
            _, _, r_o, _, _ = env_step(st, u, old)
            assert float(r_n) == pytest.approx(float(r_o), abs=1e-5)
            # level at the same height: the tip is 12 cm up, nothing to pay
            st = lifted(0.12, 0.0, False)
            _, _, r_n, _, _ = env_step(st, u, new)
            _, _, r_o, _, _ = env_step(st, u, old)
            assert float(r_n) == pytest.approx(float(r_o), abs=1e-5)
    finally:
        hardware.apply_dynamics(None)


def test_approach_distance_runs_along_the_gate_normal():
    """track.approach_distance: II-C's straight line at APPROACH = t_g / 2; else to
    the line's outer end, then along it -- continuous at both of its ends."""
    tr = T.team_track()
    t_g = jnp.float32(0.8)
    half = 0.4
    g = 1                                          # G2
    plane = jnp.array(g * T.PLANES_PER_GATE, jnp.int32)
    R = T.gate_rotation(tr.yaw[g])
    at = lambda x, y, z: tr.pos[g] + R.T @ jnp.array([x, y, z])   # noqa: E731
    pre = at(-half, 0.0, 0.0)
    short = jnp.full(4, half)
    a = 1.0
    long = jnp.array([0.4, a, 0.8, 1.2])
    with jax.transfer_guard("allow"):
        for p in (at(-2.0, 0.5, 0.3), at(-0.7, -0.2, 0.4), at(-0.1, 1.0, 0.0)):
            assert float(T.approach_distance(p, tr, plane, t_g, short)) == pytest.approx(
                float(jnp.linalg.norm(p - pre)), abs=1e-5)
        # behind the outer end: to it, then the line's length
        p = at(-2.0, 0.5, 0.3)
        want = float(jnp.linalg.norm(p - at(-a, 0.0, 0.0))) + (a - half)
        assert float(T.approach_distance(p, tr, plane, t_g, long)) == pytest.approx(want, abs=1e-5)
        # on the line's stretch: off it, plus what is left of it
        p = at(-0.7, -0.2, 0.4)
        want = float(jnp.hypot(0.2, 0.4)) + (0.7 - half)
        assert float(T.approach_distance(p, tr, plane, t_g, long)) == pytest.approx(want, abs=1e-5)
        # continuous at both ends, and the same as II-C at the pre-plane
        for x in (-a, -half):
            lo = float(T.approach_distance(at(x - 1e-4, 0.3, -0.2), tr, plane, t_g, long))
            hi = float(T.approach_distance(at(x + 1e-4, 0.3, -0.2), tr, plane, t_g, long))
            assert lo == pytest.approx(hi, abs=1e-3)
        p = at(-half, 0.3, -0.2)
        assert float(T.approach_distance(p, tr, plane, t_g, long)) == pytest.approx(
            float(jnp.linalg.norm(p - pre)), abs=1e-5)


def test_approach_crossing_is_forward_through_the_outer_end_only():
    tr = T.team_track()
    t_g = jnp.float32(0.8)
    g = 3                                          # G4, 1.2 m
    plane = jnp.array(g * T.PLANES_PER_GATE, jnp.int32)
    R = T.gate_rotation(tr.yaw[g])
    at = lambda x, y, z: tr.pos[g] + R.T @ jnp.array([x, y, z])   # noqa: E731
    long = jnp.asarray(T.APPROACH["team"], jnp.float32)
    with jax.transfer_guard("allow"):
        crossed, off = T.approach_crossing(at(-1.3, 0.1, -0.3), at(-1.1, 0.3, -0.1), tr, plane, t_g, long)
        assert bool(crossed) and float(off) == pytest.approx(0.2, abs=1e-5)   # halfway
        back, _ = T.approach_crossing(at(-1.1, 0.0, 0.0), at(-1.3, 0.0, 0.0), tr, plane, t_g, long)
        inside, _ = T.approach_crossing(at(-1.0, 0.0, 0.0), at(-0.9, 0.0, 0.0), tr, plane, t_g, long)
        assert not bool(back) and not bool(inside)
        # G1's line is its pre-plane already: no crossing of its own
        p1 = jnp.array(0, jnp.int32)
        R1 = T.gate_rotation(tr.yaw[0])
        g1 = lambda x: tr.pos[0] + R1.T @ jnp.array([x, 0.0, 0.0])   # noqa: E731
        none, _ = T.approach_crossing(g1(-0.5), g1(-0.3), tr, p1, t_g, long)
        assert not bool(none)
    assert float(T.approach_reward(jnp.float32(0.0), 0.45)) == pytest.approx(T.W_APPROACH)
    assert float(T.approach_reward(jnp.float32(0.45), 0.45)) == pytest.approx(0.0, abs=1e-5)
    assert float(T.approach_reward(jnp.float32(3.0), 0.45)) == pytest.approx(-T.W_APPROACH)


def test_run_7i_pays_progress_along_the_approach_line_and_being_on_it_once():
    """hwi_ = hwa_ plus track.APPROACH: everything else as 7f."""
    from skydreamer import env as E
    from skydreamer import hardware
    new, old = _team_cfg("hwi_team"), _team_cfg("hwa_team")
    assert new.approach == T.APPROACH["team"] and new.w_approach == T.W_APPROACH
    assert old.approach is None and old.w_approach == 0.0
    assert _team_cfg("hw_team").approach is None          # evaluation: no shaping
    assert new.swept_points is not None and new.w_alt == old.w_alt and new.w_floor == old.w_floor
    assert new.w_gate_margin == 0.0 and new.w_launch_tip == 0.0 and new.launch == old.launch
    assert hardware.full_hw("hwi_team") == "hw_team"
    hardware.apply_dynamics(hardware.TWR_CENTRAL)
    u = jnp.full(4, 0.5)
    g = 1                                                 # G2: its line starts 1.0 m out
    a = T.APPROACH["team"][g]
    try:
        with jax.transfer_guard("allow"):
            yaw = new.track.yaw[g]
            R = T.gate_rotation(yaw)
            st, _ = reset(jax.random.key(0), new._replace(train_fraction=1.0))
            assert not bool(st.approached)
            plane = jnp.array(g * T.PLANES_PER_GATE, jnp.int32)

            def flying(x, y, cfg):
                p = new.track.pos[g] + R.T @ jnp.array([x, y, 0.0])
                s = st.s._replace(p=p, v=R.T @ jnp.array([5.0, 0.0, 0.0]),
                                  q=euler_to_quat(0.0, 0.0, yaw), omega_b=jnp.zeros(3))
                return st._replace(s=s, plane=plane, plane0=plane, armed=jnp.array(True),
                                   grounded=jnp.array(False), airborne=jnp.array(True),
                                   approached=jnp.array(False),
                                   prev_dist=E._progress_distance(cfg, p, plane, st.t_g))

            def diff(x, y, approached=False):
                sn = flying(x, y, new)._replace(approached=jnp.array(approached))
                so = flying(x, y, old)
                st_n, _, r_n, term_n, _ = env_step(sn, u, new)
                st_o, _, r_o, term_o, _ = env_step(so, u, old)
                assert not bool(term_n) and not bool(term_o)
                assert jnp.allclose(st_n.s.p, st_o.s.p)
                prog = T.W_PROG * ((float(sn.prev_dist) - float(E._progress_distance(new, st_n.s.p, plane, st.t_g)))
                                   - (float(so.prev_dist) - float(jnp.linalg.norm(
                                       st_o.s.p - T.plane_pose(new.track, plane, st.t_g)[0]))))
                return float(r_n) - float(r_o) - prog, st_n

            # 2 cm behind the line's outer end at 5 m/s, 0.3 m right: crosses it this step
            extra, st_n = diff(-a - 0.02, 0.3)
            assert bool(st_n.approached)
            assert extra == pytest.approx(T.W_APPROACH * (1.0 - 0.3 / float(st.d_g)), abs=0.05)
            # already paid at this gate: nothing more
            extra, _ = diff(-a - 0.02, 0.3, approached=True)
            assert extra == pytest.approx(0.0, abs=1e-3)
            # inside the line, no crossing: progress only
            extra, st_n = diff(-0.7, 0.3)
            assert extra == pytest.approx(0.0, abs=1e-3) and not bool(st_n.approached)
            # the next gate starts unpaid: through G2's post-plane with the flag set
            post = jnp.array(g * T.PLANES_PER_GATE + 2, jnp.int32)
            sp = flying(0.38, 0.0, new)._replace(plane=post, approached=jnp.array(True))
            st_n, *_ = env_step(sp, u, new)
            assert int(st_n.plane) == post + 1 and not bool(st_n.approached)
    finally:
        hardware.apply_dynamics(None)


def test_run_7j_hands_the_encoder_the_true_state_and_nothing_else_changes():
    """hwo_ = hwa_ plus `true_state` (env.ORACLE_KEYS) as an input; scored as hw_
    with that input kept (hwoe_), since the policy cannot fly without it."""
    from skydreamer import env as E
    from skydreamer import hardware
    from skydreamer.embodied_env import SkyDreamer
    new, old = _team_cfg("hwo_team"), _team_cfg("hwa_team")
    assert new.oracle and not old.oracle and not _team_cfg("hw_team").oracle
    def same(a, b):     # every EnvConfig field, arrays and the track included
        la, lb = jax.tree.leaves(a._replace(oracle=False)), jax.tree.leaves(b._replace(oracle=False))
        return len(la) == len(lb) and all(np.array_equal(np.asarray(x), np.asarray(y))
                                          for x, y in zip(la, lb))
    assert same(new, old)
    ev = _team_cfg("hwoe_team")
    assert ev.oracle and same(ev, _team_cfg("hw_team"))
    assert not same(new, _team_cfg("hwi_team"))           # the comparison can fail
    assert hardware.full_hw("hwo_team") == "hwoe_team"
    assert hardware.keep_oracle("hwoe_team", "hw_team") == "hwoe_team"
    assert hardware.keep_oracle("hwoe_team", "hwoe_team") == "hwoe_team"
    assert hardware.keep_oracle("hw_team", "hw_team") == "hw_team"
    assert hardware.keep_oracle("hwa_team", "hw_team") == "hw_team"
    assert "true_state" in SkyDreamer("hwo_team").obs_space
    assert "true_state" in SkyDreamer("hwoe_team").obs_space
    assert "true_state" not in SkyDreamer("hwa_team").obs_space
    assert SkyDreamer("hwo_team").obs_space["true_state"].shape == (E.ORACLE_DIM,)
    hardware.apply_dynamics(hardware.TWR_CENTRAL)
    try:
        with jax.transfer_guard("allow"):
            st, obs = reset(jax.random.key(0), new)
            _, obs_old = reset(jax.random.key(0), old)
        assert sum(int(np.prod(obs[k].shape)) for k in E.ORACLE_KEYS) == E.ORACLE_DIM
        np.testing.assert_array_equal(
            np.asarray(obs["true_state"]),
            np.concatenate([np.asarray(obs[k]) for k in E.ORACLE_KEYS]))
        assert set(obs) - set(obs_old) == {"true_state"}
        # sorted after `rpm`, so training/oracle_ckpt.py's rows go last
        enc = sorted(k for k in obs if not k.startswith(("info_", "log/")) and k != "mask")
        assert enc[-1] == "true_state"
    finally:
        hardware.apply_dynamics(None)


def test_oracle_ckpt_appends_zero_rows_to_the_first_encoder_layer_only():
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "sd_oracle_ckpt", pathlib.Path(__file__).resolve().parents[1] / "training" / "oracle_ckpt.py")
    oc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(oc)
    rng = np.random.default_rng(0)
    w = rng.normal(size=(oc.BASE_ROWS, 8)).astype(np.float32)
    params = {"enc/mlp0/kernel": w.copy(), "opt/state/1/1/enc/mlp0/kernel": w.copy(),
              "opt/state/2/1/enc/mlp0/kernel": w.copy(), "enc/mlp0/bias": np.ones(8, np.float32),
              "enc/mlp1/kernel": np.ones((8, 8), np.float32)}
    hits = oc.widen(params, 19)
    assert len(hits) == 3
    for k in hits:
        assert params[k].shape == (oc.BASE_ROWS + 19, 8)
        np.testing.assert_array_equal(params[k][:oc.BASE_ROWS], w)
        assert not params[k][oc.BASE_ROWS:].any()
    assert params["enc/mlp1/kernel"].shape == (8, 8) and params["enc/mlp0/bias"].shape == (8,)
    with pytest.raises(SystemExit):        # converting twice
        oc.widen(params, 19)


def test_dist_scale_changes_only_the_disturbance_amplitudes():
    """--dist-scale (evaluation/evaluate.py) must fly the same flights: the airframe,
    start and camera draws stay, only Table III's disturbance bounds scale."""
    from skydreamer import hardware
    from skydreamer.embodied_env import SkyDreamer
    try:
        cfg = SkyDreamer("hw_team44up", max_steps=100, seed=0).cfg._replace(train_fraction=0.0)
        key = jax.random.key(20000)
        base, _ = reset(key, cfg)
        same, _ = reset(key, cfg._replace(dist_scale=(1.0, 1.0, 1.0, 1.0)))
        off, _ = reset(key, cfg._replace(dist_scale=(0.0, 1.0, 0.5, 0.0)))
    finally:
        hardware.apply_dynamics(None)   # NOMINAL is process-global
    for a, b in zip(jax.tree.leaves(base), jax.tree.leaves(same)):
        if jnp.issubdtype(a.dtype, jax.dtypes.prng_key):
            continue
        assert np.array_equal(np.asarray(a), np.asarray(b))
    for a, b in zip(jax.tree.leaves(base.params), jax.tree.leaves(off.params)):
        assert np.array_equal(np.asarray(a), np.asarray(b))
    assert np.array_equal(np.asarray(base.s.p), np.asarray(off.s.p))
    assert np.array_equal(np.asarray(base.c_e), np.asarray(off.c_e))
    bb, ob = np.asarray(base.bounds), np.asarray(off.bounds)
    np.testing.assert_allclose(ob, bb * np.array([0.0, 1.0, 0.5, 0.0]), rtol=1e-6)
    assert not np.asarray(off.eps_a).any() and np.asarray(base.eps_a).any()
