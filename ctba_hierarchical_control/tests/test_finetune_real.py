"""The real-flight fine-tune (2026-12-02, real_flight_tests/second_flight_20261202/analysis/FINETUNE_PLAN.md): thrust model,
sampling profiles, stages, reward terms, recent-failure starts, checkpoint widening, and the
2nd real flight replayed open loop."""
import pathlib
import sys

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from ctba import env as E, params as P, plant, tasks

DATA = pathlib.Path(__file__).resolve().parent / "fixtures" / "flight2_20261202.npz"
FT_STAGES = ("f1", "f2", "fe", "fs", "r1", "r2", "r3", "g1", "gs", "h1", "h2", "g1r", "h3", "g1rn", "gsn")


# ------------------------------------------------------------------ parameters and thrust
def test_legacy_profile_is_the_curriculum_plant():
    for i in range(5):
        p = P.sample(jax.random.key(i), "legacy")
        assert float(p.air_gain) == 0.0 and float(p.thrust_top) == 1.0
        assert float(p.thrust_tau_dn) == float(p.thrust_tau)
        assert 0.012 <= float(p.thrust_tau) <= 0.030 and 0.8 <= float(p.thrust_scale) <= 1.2
    # the original 30 parameters draw exactly as before the fields were appended
    p = P.sample(jax.random.key(3), "legacy")
    ks = jax.random.split(jax.random.key(3), 30)
    old = {n: float(jax.random.uniform(k, minval=lo, maxval=hi)) for k, n in zip(ks, P.PARAM_NAMES[:30])
           for lo, hi in [P.profile_ranges("legacy")[n]]}
    for n, v in old.items():
        assert float(getattr(p, n)) == pytest.approx(v, abs=1e-7), n


def test_profiles_draw_inside_their_ranges():
    for prof in P.PROFILES:
        rng = P.profile_ranges(prof)
        for i in range(4):
            p = P.sample(jax.random.key(10 + i), prof)
            for n in P.PARAM_NAMES:
                lo, hi = rng[n]
                if n == "thrust_tau_dn" and "_tie" in P.PROFILES[prof]:
                    continue
                assert lo - 1e-7 <= float(getattr(p, n)) <= hi + 1e-7, (prof, n)
    assert P.profile_ranges("ft_a")["air_gain"] == (0.0, 0.5)
    assert P.profile_ranges("full")["air_gain"] == (1.0, 1.0)
    assert P.profile_ranges("full")["thrust_tau"] == (0.017, 0.100)
    assert P.profile_ranges("full")["thrust_top"] == (0.7, 1.1)


def test_airmode_off_is_the_plain_map():
    p = P.nominal()._replace(air_gain=jnp.float32(0.0))
    for u in (0.0, 0.1, 0.3, 0.9):
        a = P.airmode_thrust(jnp.float32(u), jnp.array([300.0, -200.0, 5.0]), 23.4, p)
        assert float(a) == pytest.approx(float(P.thrust_static(u, 23.4, 1.0)), rel=1e-6)


def test_airmode_keeps_thrust_while_rolling_hard():
    p = P.nominal()
    plain = float(P.thrust_static(0.05, 23.4, 1.0)) / P.GRAVITY
    hard = float(P.airmode_thrust(jnp.float32(0.05), jnp.array([230.0, 120.0, 0.0]), 23.4, p)) / P.GRAVITY
    still = float(P.airmode_thrust(jnp.float32(0.05), jnp.zeros(3), 23.4, p)) / P.GRAVITY
    assert still == pytest.approx(plain, rel=1e-6)
    assert hard > 1.0 > plain, (hard, plain)     # >1 g at 5% throttle: the 2nd flight's mechanism


def test_throttle_for_inverts_the_top_end():
    for top in (0.7, 1.0, 1.1):
        for a in (0.5, 1.0, 2.0, 3.5):
            u = P.throttle_for(a * P.GRAVITY, 23.0, 1.0, top)
            assert float(P.thrust_static(u, 23.0, 1.0, top)) == pytest.approx(a * P.GRAVITY, rel=2e-3), (top, a)
    # the top end moves, the hover region barely does
    assert float(P.thrust_static(1.0, 23.0, 1.0, 0.7)) == pytest.approx(0.7 * float(P.thrust_static(1.0, 23.0, 1.0)), rel=1e-6)
    assert float(P.throttle_for(P.GRAVITY, 23.0, 1.0, 0.7)) - float(P.throttle_for(P.GRAVITY, 23.0, 1.0)) < 0.02


def test_falling_thrust_follows_tau_dn():
    p = P.nominal()._replace(air_gain=jnp.float32(0.0), thrust_tau=jnp.float32(0.017),
                             thrust_tau_dn=jnp.float32(0.100), thrust_delay=jnp.float32(0.0))
    d = plant.Disturbance(jnp.zeros(3), jnp.zeros(3))
    s = plant.initial(jnp.zeros(3), jnp.array([1.0, 0, 0, 0]), jnp.zeros(3), 3 * P.GRAVITY, 0.6)
    for _ in range(5):
        s = plant.step_rates(s, 0.0, jnp.zeros(3), p, d)[0]
    # after 50 ms at zero throttle a 100 ms lag keeps ~60% of the excess; a 17 ms one ~5%
    assert float(s.a_t) / P.GRAVITY > 1.6


# ------------------------------------------------------------------ stages and env
def test_finetune_stages_build_and_match_the_obs_space():
    from ctba.embodied import Ctba
    assert E.N_DYN == len(P.PARAM_NAMES) == 35
    for st in FT_STAGES:
        c = tasks.make_config(f"{st}_team44up")
        assert c.base.v_cap == tasks.V_CAP_FT
        assert c.shaping.w_da > 0 and c.shaping.w_hover > 0 and c.shaping.w_lalt > 0
        _, obs = E.reset(jax.random.key(0), c)
        space = Ctba(f"{st}_team44up").obs_space
        for k, v in obs.items():
            assert tuple(np.shape(v)) == tuple(space[k].shape), (st, k)
    f1, f2 = tasks.make_config("f1_team44up"), tasks.make_config("f2_team44up")
    assert f1.profile == "ft_a" and f2.profile == "full"
    assert f2.camera.tilt_range == tasks.TILT_FT and f2.base.launch[:4] == tasks.LAUNCH_FT
    assert f2.g3_frac > 0 and f2.fail_frac > 0 and f1.fail_frac == 0
    assert f2.shaping.w_da > f1.shaping.w_da
    fs = tasks.make_config("fs_team44up")
    assert fs.profile == "stress" and fs.base.launch[:4] == tasks.LAUNCH_STRESS
    # the curriculum's stages are untouched
    c4 = tasks.make_config("c4_team44up")
    assert c4.profile == "legacy" and c4.shaping == tasks.Shaping() and c4.fail_frac == 0.0


def test_g3_starts_are_more_frequent():
    c = tasks.make_config("f2_team44up")
    c = c._replace(base=c.base._replace(train_fraction=1.0))
    reset_b = jax.jit(jax.vmap(lambda k: E.reset(k, c)))
    st, _ = reset_b(jax.random.split(jax.random.key(0), 400))
    g = np.asarray(st.plane0) // 3
    share = (g == tasks.G3_INDEX).mean()
    assert 0.25 < share < 0.42, share     # 1/4 uniform + 10% forced -> ~0.325


def _run(c, key, actions):
    st, _ = E.reset(key, c)
    pens, rews = [], []
    for a in actions:
        st, o, r, term, _ = E.step(st, jnp.asarray(a, jnp.float32), c)
        pens.append(float(o["log/shaping"])); rews.append(float(r))
        if bool(term):
            break
    return np.array(pens), st


def test_shaping_penalizes_bang_bang():
    c = tasks.make_config("f2_team44up")
    c = c._replace(base=c.base._replace(train_fraction=1.0))
    key = jax.random.key(5)
    st0, _ = E.reset(key, c)
    hov = 2.0 * float(P.hover_throttle(st0.params)) - 1.0
    smooth = [[hov, 0.0, 0.0, 0.0]] * 20
    jitter = [[1.0 if i % 2 else -1.0, 1.0 if i % 2 else -1.0, 0.0, 0.0] for i in range(20)]
    p_s, _ = _run(c, key, smooth)
    p_j, _ = _run(c, key, jitter)
    n = min(len(p_s), len(p_j))
    assert p_j[1:n].mean() > 20 * max(p_s[1:n].mean(), 1e-4), (p_j[:n].mean(), p_s[:n].mean())
    # the same actions cost nothing in the curriculum's stage
    c4 = tasks.make_config("c4_team44up")._replace(base=c.base)
    c4 = c4._replace(shaping=tasks.Shaping())
    p_c4, _ = _run(c4, key, jitter)
    assert np.all(p_c4 == 0.0)


def test_launch_terms_punish_a_full_throttle_climb():
    c = tasks.make_config("fe_team44up")
    c = c._replace(base=c.base._replace(train_fraction=0.0))
    pens, st = _run(c, jax.random.key(1), [[1.0, 0.0, 0.0, 0.0]] * 60)
    assert bool(st.from_floor)
    assert pens.max() > 0.5, pens.max()          # climbing > 2 m/s, then above G1 + 0.2 m


def test_restart_begins_a_fresh_episode_mid_flight():
    c = tasks.make_config("f2_team44up")
    c = c._replace(base=c.base._replace(train_fraction=1.0))
    st, _ = E.reset(jax.random.key(2), c)
    for _ in range(30):
        st, *_ = E.step(st, jnp.array([0.0, 0.1, 0.0, 0.0]), c)
    st2, obs = E.restart(st, jax.random.key(9), c)
    assert int(st2.step_count) == 0 and int(st2.plane0) == int(st2.plane) and not bool(st2.from_floor)
    np.testing.assert_array_equal(np.asarray(st2.s.p), np.asarray(st.s.p))
    assert int(E.gates_passed(st2)) == 0
    assert set(obs) == set(E.observe(st, c))


def test_embodied_keeps_and_reuses_recent_failures(monkeypatch):
    from ctba import embodied
    monkeypatch.setattr(embodied, "RING_EVERY", 1)
    monkeypatch.setattr(embodied, "RING_LEN", 3)
    import functools
    env = embodied.Ctba("f2_team44up", seed=4)
    env._build()
    cfg = env._cfg._replace(base=env._cfg.base._replace(train_fraction=1.0))   # mid-air starts only
    env._cfg = cfg
    env._reset = jax.jit(functools.partial(E.reset, ccfg=cfg))
    env._step = jax.jit(functools.partial(E.step, ccfg=cfg))
    env._restart = jax.jit(functools.partial(E.restart, ccfg=cfg))
    env._ring = embodied.collections.deque(maxlen=3)
    obs = env.step({"reset": True, "action": np.zeros(4, np.float32)})
    for _ in range(400):                         # throttle off: it falls onto the floor
        obs = env.step({"reset": False, "action": np.array([-1.0, 0.0, 0.0, 0.0], np.float32)})
        if obs["is_last"]:
            break
    assert obs["is_terminal"] and int(env._state.term_cause) in (1, 2)
    assert len(env._fails) == 1
    stored = env._fails[0]
    env._cfg = env._cfg._replace(fail_frac=1.0)
    first = env.step({"reset": True, "action": np.zeros(4, np.float32)})
    assert first["is_first"]
    np.testing.assert_array_equal(np.asarray(env._state.s.p), np.asarray(stored.s.p))
    assert int(env._state.step_count) == 0


# ------------------------------------------------------------------ checkpoint widening
def test_widen_info_dyn_pads_and_resets_columns():
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "training"))
    from finetune_real import widen_info_dyn
    rng = np.random.default_rng(0)
    params = {"dec/vec/info_dyn/pred/kernel": rng.normal(size=(8, 30)).astype(np.float32),
              "dec/vec/info_dyn/pred/bias": rng.normal(size=(30,)).astype(np.float32),
              "opt/state/1/1/dec/vec/info_dyn/pred/kernel": rng.normal(size=(8, 30)).astype(np.float32),
              "dec/vec/info_p_g/pred/kernel": rng.normal(size=(8, 3)).astype(np.float32)}
    out, touched = widen_info_dyn(params, 35, [0, 1, 30])
    assert len(touched) == 3
    k = out["dec/vec/info_dyn/pred/kernel"]
    assert k.shape == (8, 35) and np.all(k[:, 30:] == 0) and np.all(k[:, :2] == 0)
    np.testing.assert_array_equal(k[:, 2:30], params["dec/vec/info_dyn/pred/kernel"][:, 2:30])
    assert out["dec/vec/info_dyn/pred/bias"].shape == (35,)
    assert out["opt/state/1/1/dec/vec/info_dyn/pred/kernel"].shape == (8, 35)
    np.testing.assert_array_equal(out["dec/vec/info_p_g/pred/kernel"], params["dec/vec/info_p_g/pred/kernel"])
    assert [P.PARAM_NAMES.index(n) for n in P.CHANGED_COLUMNS] == [0, 1, 30, 31, 32, 33, 34]


# ------------------------------------------------------------------ the 2nd real flight
def _flight2(params):
    """Logged actions open loop from the take-off pose fitted to the armed-on-floor masks
    (real_flight_tests/second_flight_20261202/sim_compare.py): body 2.15 m before G1, camera tilt 34.9 deg."""
    from ctba import airframe as AF
    from skydreamer import env as SE
    from skydreamer.dynamics import euler_to_quat, quat_to_matrix
    from ctba import camera as CAM
    z = np.load(DATA)
    d, y, yaw, tilt, croll, cyaw = [float(v) for v in z["pose"]]
    c = tasks.make_config("fe_team44up")
    c = c._replace(base=c.base._replace(train_fraction=0.0))
    cfg = c.base
    st, _ = E.reset(jax.random.key(0), c)
    deg = np.pi / 180
    q = euler_to_quat(0.0, 0.0, yaw * deg)
    g1 = np.asarray(cfg.track.pos[0])
    p_cam = np.array([g1[0] - d, g1[1] + y, 0.0])
    p_body = p_cam - np.asarray(quat_to_matrix(q))[:, 0] * AF.cam_offset()
    p_w = jnp.array([p_body[0], p_body[1], -AF.rest_altitude()], jnp.float32)
    thr0 = P.throttle_for(0.0, P.battery_voltage(params, 0.0), params.thrust_scale, params.thrust_top)
    s = plant.initial(p_w, q, jnp.zeros(3), 0.0, thr0, q_est=plant.converged_estimate(q, params, jnp.zeros(2)))
    s = s._replace(acc_f=jnp.array([0.0, 0.0, -1.0]))
    st = st._replace(s=s, params=params, c_e=jnp.array([croll * deg, tilt * deg, cyaw * deg], jnp.float32),
                     acc_bias=jnp.zeros(3), img_delay=jnp.array(5, jnp.int32), act_delay=jnp.array(1, jnp.int32),
                     eps_a=jnp.zeros(3), eps_m_slow=jnp.zeros(3),
                     prev_dist=SE._progress_distance(cfg, p_w, st.plane, st.t_g),
                     action_buf=jnp.broadcast_to(jnp.concatenate([thr0[None], jnp.zeros(3)]), st.action_buf.shape))
    step = jax.jit(lambda s, a: E.step(s, a, c))
    az, alt, end = [], [], len(z["actions"])
    for k, a in enumerate(z["actions"]):
        st, o, r, term, _ = step(st, jnp.asarray(a))
        az.append(-float(st.s.acc_f[2])); alt.append(-float(st.s.p[2]))
        if bool(term):
            end = k
            break
    return np.array(az), np.array(alt), end, z


@pytest.mark.skipif(not DATA.exists(), reason="flight-2 data missing")
def test_second_real_flight_is_reproduced():
    base = P.nominal()._replace(v_oc=jnp.float32(float(np.load(DATA)["v_bat"]) + 0.3))
    az0, alt0, e0, z = _flight2(base._replace(air_gain=jnp.float32(0.0)))      # the curriculum's plant
    az1, alt1, e1, _ = _flight2(base)                                          # airmode, 17 ms both ways
    az2, alt2, e2, _ = _flight2(base._replace(thrust_tau_dn=jnp.float32(0.06)))  # + slow spin-down
    real = float(z["az_g"][15:e1].mean())
    print(f"flight 2 open loop: real {real:.2f} g | old plant {az0[15:e0].mean():.2f} g, alt@0.72 s {alt0[71]:.2f} m"
          f" | airmode {az1[15:e1].mean():.2f} g, {alt1[71]:.2f} m | airmode + 60 ms down {az2[15:e2].mean():.2f} g,"
          f" {alt2[min(71, len(alt2) - 1)]:.2f} m, ended at step {e2}")
    assert az0[15:e0].mean() < 1.1                         # the old plant cannot explain 1.6 g
    assert 1.35 < az1[15:e1].mean() < real + 0.1
    assert az2[15:e2].mean() > 1.55                        # within the training ranges: the real level
    assert alt2[min(61, len(alt2) - 1)] > 1.6              # and the drone climbs to the top bar (~1.9 m)


# ------------------------------------------------------------------ delays (widened for the fine-tune)
def test_delay_ranges_per_stage():
    for st in ("c1", "c4", "ce"):
        c = tasks.make_config(f"{st}_team44up")
        assert c.act_delay == P.ACTION_DELAY == (1, 2) and c.img_delay == P.IMAGE_DELAY == (4, 7)
    for st in ("f1", "f2", "fe"):
        c = tasks.make_config(f"{st}_team44up")
        assert c.act_delay == P.ACTION_DELAY_FT == (1, 3) and c.img_delay == P.IMAGE_DELAY_FT == (4, 8)
    c = tasks.make_config("fs_team44up")
    assert c.act_delay == (2, 3) and c.img_delay == (6, 8)
    assert P.ACTION_DELAY_MAX == 3 and P.IMAGE_DELAY_MAX == 8
    for st, a_set, i_set in (("f2", {1, 2, 3}, {4, 5, 6, 7, 8}), ("c4", {1, 2}, {4, 5, 6, 7})):
        c = tasks.make_config(f"{st}_team44up")
        reset_b = jax.jit(jax.vmap(lambda k: E.reset(k, c)))
        s, _ = reset_b(jax.random.split(jax.random.key(1), 300))
        assert set(np.asarray(s.act_delay).tolist()) == a_set, st
        assert set(np.asarray(s.img_delay).tolist()) == i_set, st


def test_action_delay_of_three_steps_is_three_steps():
    c = tasks.make_config("f2_team44up")
    c = c._replace(base=c.base._replace(train_fraction=1.0))
    for d in (1, 2, 3):
        st, _ = E.reset(jax.random.key(4), c)
        st = st._replace(act_delay=jnp.array(d, jnp.int32))
        low, high = jnp.array([-1.0, 0, 0, 0]), jnp.array([1.0, 0, 0, 0])
        for _ in range(4):
            st, *_ = E.step(st, low, c)
        seen = []
        for _ in range(5):
            st, *_ = E.step(st, high, c)
            seen.append(float(st.s.thr_hist[-1]))     # the throttle the plant ran this period
        # commanded in period 0 of `seen`, run by the plant d periods later (as the curriculum's 1-2)
        assert seen.index(1.0) == d, (d, seen)


def test_image_delay_reads_the_right_frame_and_normalizes():
    c = tasks.make_config("f2_team44up")
    st, _ = E.reset(jax.random.key(6), c)
    marks = jnp.stack([jnp.full((64, 64), float(i % 2)) for i in range(P.IMAGE_DELAY_MAX + 1)])
    for d in (4, 8):
        s2 = st._replace(img_delay=jnp.array(d, jnp.int32), mask_buf=marks)
        o = E.observe(s2, c)
        got = np.asarray(SE_unpack(o["mask"]))
        want = float((P.IMAGE_DELAY_MAX - d) % 2)
        assert np.all(got == want), d
    for a, i, want in ((1, 4, (-1.0, -1.0)), (3, 8, (1.0, 1.0)), (2, 6, (0.0, 0.0))):
        o = E.observe(st._replace(act_delay=jnp.array(a, jnp.int32), img_delay=jnp.array(i, jnp.int32)), c)
        np.testing.assert_allclose(np.asarray(o["info_delay"])[1:], want, atol=1e-6)
    # the curriculum's normalization is unchanged: act 2 -> +1, img 7 -> +1
    c4 = tasks.make_config("c4_team44up")
    o = E.observe(st._replace(act_delay=jnp.array(2, jnp.int32), img_delay=jnp.array(7, jnp.int32)), c4)
    np.testing.assert_allclose(np.asarray(o["info_delay"])[1:], (1.0, 1.0), atol=1e-6)


def SE_unpack(m):
    from skydreamer import env as SE
    return SE.unpack_mask(jnp.asarray(m)) if E.PACK_MASK else jnp.asarray(m)[..., 0] / 255.0


def test_reset_columns_zeroes_only_the_delay_columns():
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "training"))
    from finetune_real import reset_columns, DELAY_COLUMNS_CHANGED
    rng = np.random.default_rng(1)
    params = {"dec/vec/info_delay/pred/kernel": rng.normal(size=(8, 3)).astype(np.float32),
              "dec/vec/info_delay/pred/bias": rng.normal(size=(3,)).astype(np.float32),
              "opt/state/2/1/dec/vec/info_delay/pred/kernel": rng.normal(size=(8, 3)).astype(np.float32),
              "dec/vec/info_p_g/pred/kernel": rng.normal(size=(8, 3)).astype(np.float32)}
    out, touched = reset_columns(params, "info_delay", DELAY_COLUMNS_CHANGED)
    assert DELAY_COLUMNS_CHANGED == [1, 2] and len(touched) == 3
    k = out["dec/vec/info_delay/pred/kernel"]
    assert np.all(k[:, 1:] == 0)
    np.testing.assert_array_equal(k[:, 0], params["dec/vec/info_delay/pred/kernel"][:, 0])
    np.testing.assert_array_equal(out["dec/vec/info_p_g/pred/kernel"], params["dec/vec/info_p_g/pred/kernel"])


# ------------------------------------------------------------------ the ramp (2026-12-04)
def test_ramp_moves_only_the_conditions_from_f1_to_fe():
    f1, fe = tasks.make_config("f1_team44up"), tasks.make_config("fe_team44up")
    r = [tasks.make_config(f"r{i}_team44up") for i in (1, 2, 3)]
    for c in r:
        # every training setting is f1's: shaping, no G3 / recent-failure starts, delays, window
        assert c.shaping == f1.shaping
        assert c.g3_frac == 0.0 and c.fail_frac == 0.0
        assert (c.act_delay, c.img_delay) == (f1.act_delay, f1.img_delay)
        assert c.base.d_g == f1.base.d_g and c.base.v_cap == f1.base.v_cap
    assert r[0].base.launch == f1.base.launch and r[0].camera.tilt_range == f1.camera.tilt_range
    assert r[2].base.launch == fe.base.launch and r[2].camera.tilt_range == fe.camera.tilt_range
    assert r[2].profile == fe.profile == "full"
    assert f1.base.launch[1] < r[1].base.launch[1] < fe.base.launch[1]
    assert f1.camera.tilt_range[1] < r[1].camera.tilt_range[1] < fe.camera.tilt_range[1]
    # the plant ranges widen monotonically ft_a -> ramp1 -> ramp2 -> full
    seq = [P.profile_ranges(p) for p in ("ft_a", "ramp1", "ramp2", "full")]
    for n in ("thrust_tau", "thrust_tau_dn", "thrust_top"):
        for a, b in zip(seq, seq[1:]):
            assert b[n][0] <= a[n][0] and b[n][1] >= a[n][1], n
    airs = [s["air_gain"] for s in seq]
    assert airs[0][1] < airs[1][1] < airs[2][1] == airs[3][1] == 1.0


def test_ramp_guard():
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "training"))
    import finetune_ramp as R
    assert R.guard_hit(0.6, [0.55]) is None
    assert R.guard_hit(0.6, [0.38]) is not None                 # 22 points down once
    assert R.guard_hit(0.6, [0.48]) is None                     # 12 down once: wait
    assert R.guard_hit(0.6, [0.48, 0.49]) is not None           # ... and again: stop
    assert R.guard_hit(0.6, [0.48, 0.55, 0.49]) is None
    assert R.guard_hit(None, [0.1]) is None and R.guard_hit(0.6, [None]) is None
    steps = [s for s, _ in R.POINTS]
    assert steps == sorted(steps) and steps[-1] == 4.2e6 and R.PREFILL < steps[0]
    assert [t for _, t in R.POINTS] == ["r1", "r1", "r2", "r2", "r3", "r3", "r3", "r3"]
    # the control repeats the restart with f1's conditions only
    assert [t for _, t in R.CONTROL_POINTS] == ["f1", "f1"] and R.CONTROL_POINTS[0] == R.POINTS[0][:1] + ("f1",)


def test_airoff_stages():
    """g1 = fe less airmode with f1's training settings; gs = fs less airmode."""
    g1, fe, f1, gs, fs = (tasks.STAGES[k] for k in ("g1", "fe", "f1", "gs", "fs"))
    assert g1["shaping"] == f1["shaping"]
    for k in ("launch", "tilt", "act_delay", "img_delay", "v_cap", "d_g"):
        assert g1[k] == fe[k], k
        assert gs[k] == fs[k], k
    assert g1.get("g3_frac", 0.0) == 0.0 and g1.get("fail_frac", 0.0) == 0.0
    off, full = P.profile_ranges("airoff"), P.profile_ranges("full")
    assert off["air_gain"] == (0.0, 0.0) and full["air_gain"] == (1.0, 1.0)
    assert {k: v for k, v in off.items() if k != "air_gain"} == {k: v for k, v in full.items() if k != "air_gain"}
    soff, stress = P.profile_ranges("stress_airoff"), P.profile_ranges("stress")
    assert soff["air_gain"] == (0.0, 0.0)
    assert {k: v for k, v in soff.items() if k != "air_gain"} == {k: v for k, v in stress.items() if k != "air_gain"}


def test_airoff_stop_rule():
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "training"))
    import finetune_airoff as F
    assert F.should_stop([0.2, 0.05, 0.04]) is None                  # too early to judge
    assert F.should_stop([0.3, 0.5, 0.3, 0.32]) is not None           # 18-20 below the best twice
    assert F.should_stop([0.3, 0.5, 0.3, 0.45]) is None
    assert F.should_stop([0.3, 0.5, 0.3, None]) is None
    assert F.POINTS[0] == 0.7e6 and F.POINTS[-1] == 4.2e6 and F.PREFILL < F.POINTS[0]


def test_floor_stage():
    """h1 = g1 with 60% floor launches; every other stage keeps the curriculum's 70% mid-air."""
    from skydreamer import env as SE
    h1, g1 = tasks.STAGES["h1"], tasks.STAGES["g1"]
    assert {k: v for k, v in h1.items() if k != "train_fraction"} == g1 and h1["train_fraction"] == 0.4
    assert tasks.make_config("h1_team44up").base.train_fraction == 0.4
    for st in ("g1", "f1", "fe"):
        assert tasks.make_config(f"{st}_team44up").base.train_fraction == SE.TRAIN_FRACTION == 0.7


def test_floor_points():
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "training"))
    import finetune_airoff as F
    assert F.points(2.7e6) == [0.7e6, 1.2e6, 1.7e6, 2.2e6, 2.7e6]
    assert F.points(F.POINTS[-1]) == F.POINTS


def test_delay_stages():
    """h2 / g1r = h1 / g1 with the image delay from the real camera's 5-7 steps."""
    h1, h2, g1, g1r = (tasks.STAGES[k] for k in ("h1", "h2", "g1", "g1r"))
    drop = lambda d: {k: v for k, v in d.items() if k != "img_delay"}  # noqa: E731
    assert drop(h2) == drop(h1) and h2["img_delay"] == (5, 7) and h1["img_delay"] == (4, 8)
    assert drop(g1r) == drop(g1) and g1r["img_delay"] == (5, 7)
    assert tasks.make_config("h2_team44up").img_delay == (5, 7)


def test_finish_points_and_stop_rule():
    """Stage C after a finished run: points every 0.25M, phase 3's lr / entropy, the same stop rule
    with the run's own best counted."""
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "training"))
    import finetune_airoff as F
    assert F.finish_points(2.7e6, 3.95e6) == [2.95e6, 3.2e6, 3.45e6, 3.7e6, 3.95e6]
    assert F.finish_points(2.7e6, 2.7e6) == []
    assert F.finish_should_stop([0.5], 0.7) is None                   # one point is not a trend
    assert F.finish_should_stop([0.5, 0.54], 0.72) is not None        # both 15+ below the run's best
    assert F.finish_should_stop([0.5, 0.6], 0.72) is None
    assert F.finish_should_stop([0.8, 0.6, 0.62], 0.7) is not None    # a new best counts too
    assert F.finish_should_stop([0.5, None], 0.72) is None
    c = F.FLAGS_C
    assert c[c.index("--agent.opt.lr") + 1] == "2e-6" and c[c.index("--agent.imag_loss.actent") + 1] == "3e-5"
    assert c[c.index("--agent.imag_loss.actsmooth") + 1] == "0.02"     # smoothness as the run (one change)


def test_finish_dry_run(tmp_path, monkeypatch):
    """--finish on a finished run: C segments scored, the best two re-flown against the run's winner,
    the run's own results left as they were."""
    import json
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "training"))
    import finetune_airoff as F
    run = tmp_path / "run"
    (run / "ckpt").mkdir(parents=True)
    (run / "ckpt" / "latest").write_text("x")
    win = str(run / "snapshots" / "step_000001700000")
    state = dict(done=["prefill"], evals={}, c=[], notes=[], train_stage="h2", argmax=True, score_stage="g1r",
                 points=[dict(snapshot=win, step=1700000, g1=dict(success=0.69)),
                         dict(snapshot="s27", step=2700000, g1=dict(success=0.72))],
                 final=dict(winner=win, winner_step=1700000, g1_final={win: dict(success=0.677, episodes=300)}))
    (run / "finetune_real.json").write_text(json.dumps(state))
    monkeypatch.setattr(sys, "argv", ["finetune_airoff.py", "--logdir", str(run), "--train-stage", "h2",
                                      "--score-stage", "g1r", "--argmax", "--finish", "--until", "3.2e6", "--dry-run"])
    assert F.main() == 0
    d = json.loads((run / "finetune_real.json").read_text())
    assert [p["step"] for p in d["finish"]["points"]] == [2950000, 3200000]
    assert d["finish"]["start"] == 2700000
    fin = d["finish"]["final"]
    assert fin["winner"] == win and fin["new"] is False               # dry scores (50%) lose to 67.7%
    assert (run / "FINISH_REPORT.md").exists()
    assert d["final"] == state["final"] and d["points"] == state["points"]
    # a different option than the run was started with is refused
    monkeypatch.setattr(sys, "argv", ["finetune_airoff.py", "--logdir", str(run), "--train-stage", "h1",
                                      "--score-stage", "g1r", "--argmax", "--finish", "--dry-run"])
    with pytest.raises(SystemExit):
        F.main()


def test_noair_stages():
    """h3 / g1rn / gsn = h2 / g1r / gs with Betaflight's AIRMODE-off mixer; nothing else changes."""
    for new, old in (("h3", "h2"), ("g1rn", "g1r"), ("gsn", "gs")):
        a, b = tasks.STAGES[new], tasks.STAGES[old]
        assert {k: v for k, v in a.items() if k != "noair_mix"} == b and a["noair_mix"] is True
        assert tasks.make_config(f"{new}_team44up").noair_mix is True
        assert tasks.make_config(f"{old}_team44up").noair_mix is False


def test_noair_dry_run(tmp_path, monkeypatch):
    """--noair: trained on h3 from where another continuation stopped, scored on g1rn; the run's winner is
    re-flown on g1rn in the final; --finish and --noair together are refused."""
    import json
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "training"))
    import finetune_airoff as F
    run = tmp_path / "run"
    (run / "ckpt").mkdir(parents=True)
    (run / "ckpt" / "latest").write_text("x")
    win = str(run / "snapshots" / "step_000001700000")
    state = dict(done=["prefill"], evals={}, c=[], notes=[], train_stage="h2", argmax=True, score_stage="g1r",
                 points=[dict(snapshot=win, step=1700000, g1=dict(success=0.69)),
                         dict(snapshot="s27", step=2700000, g1=dict(success=0.72))],
                 final=dict(winner=win, winner_step=1700000, g1_final={win: dict(success=0.677, episodes=300)}),
                 finish=dict(points=[dict(snapshot="c295", step=2950000, g1=dict(success=0.7))], start=2700000))
    (run / "finetune_real.json").write_text(json.dumps(state))
    calls = []
    monkeypatch.setattr(F, "train_segment", lambda a, e, l, task, steps, flags, first: calls.append((task, steps, flags)) or 0)
    monkeypatch.setattr(F, "evaluate", lambda a, t, stage, laps, n, tag="", argmax=False:
                        calls.append(("eval", stage, n)) or dict(success=0.5, episodes=n))
    base = ["finetune_airoff.py", "--logdir", str(run), "--train-stage", "h2", "--score-stage", "g1r", "--argmax"]
    monkeypatch.setattr(sys, "argv", base + ["--noair", "--until", "3.45e6", "--dry-run"])
    assert F.main() == 0
    d = json.loads((run / "finetune_real.json").read_text())
    assert d["noair"]["start"] == 2950000 and [p["step"] for p in d["noair"]["points"]] == [3200000, 3450000]
    trains = [c for c in calls if c[0] != "eval"]
    assert all(c[0] == "h3" and c[2] == F.FLAGS for c in trains)
    evals = [c for c in calls if c[0] == "eval"]
    assert evals[:2] == [("eval", "g1rn", 100)] * 2 and ("eval", "g1rn", 300) in evals   # the winner re-flown
    assert (run / "NOAIR_REPORT.md").exists() and d["final"] == state["final"] and d["finish"] == state["finish"]
    monkeypatch.setattr(sys, "argv", base + ["--noair", "--finish", "--dry-run"])
    with pytest.raises(SystemExit):
        F.main()
