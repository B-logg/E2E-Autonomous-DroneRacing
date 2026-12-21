"""evaluation/diag_noair.py: Betaflight's mixer with AIRMODE off, a plant used for evaluation only."""
import importlib.util
import pathlib

import jax.numpy as jnp
import numpy as np

from ctba import params as P, plant

HERE = pathlib.Path(__file__).resolve().parent.parent
_spec = importlib.util.spec_from_file_location("diag_noair", HERE / "evaluation" / "diag_noair.py")
D = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(D)
G = P.GRAVITY


def _p(**kw):
    return P.nominal()._replace(**{k: jnp.asarray(v, jnp.float32) for k, v in kw.items()})


def test_no_acceleration_is_the_static_map():
    p = _p(air_gain=0.0)
    for u in (0.0, 0.1, 0.31, 0.7):
        a, r = D.noair_mix(jnp.asarray(u), jnp.zeros(3), P.V_REF, p)
        assert np.isclose(float(a), float(P.thrust_static(u, P.V_REF, p.thrust_scale, p.thrust_top)), rtol=1e-5)
        assert np.allclose(np.asarray(r), 1.0)


def test_near_hover_nothing_clips():
    """Nothing clips near hover: the same thrust as the AIRMODE-on model (which then shifts nothing),
    a little above the static map because the thrust map is convex in the mixed motor commands."""
    p = _p(air_gain=0.0)
    alpha = jnp.array([114.0, 50.0, 0.0])
    a, r = D.noair_mix(jnp.asarray(0.31), alpha, P.V_REF, p)
    a_on = float(P.airmode_thrust(jnp.asarray(0.31), alpha, P.V_REF, _p(air_gain=1.0)))
    a0 = float(P.thrust_static(0.31, P.V_REF, p.thrust_scale, p.thrust_top))
    np.testing.assert_allclose(np.asarray(r), 1.0, atol=1e-3)
    assert np.isclose(float(a), a_on, rtol=1e-5) and 1.0 < float(a) / a0 < 1.12


def test_zero_throttle_keeps_thrust_while_rolling_hard():
    p = _p(air_gain=0.0)
    a1, r1 = D.noair_mix(jnp.asarray(0.0), jnp.array([114.0, 0.0, 0.0]), P.V_REF, p)   # flight 2 median
    a2, _ = D.noair_mix(jnp.asarray(0.0), jnp.array([227.0, 0.0, 0.0]), P.V_REF, p)    # and p90
    assert 0.25 * G < float(a1) < 0.6 * G
    assert 0.6 * G < float(a2) < 1.3 * G
    assert 0.6 < float(r1[0]) < 0.9                       # part of the asked torque is not produced
    a_air = P.airmode_thrust(jnp.asarray(0.0), jnp.array([114.0, 0.0, 0.0]), P.V_REF, _p(air_gain=1.0))
    assert float(a_air) > float(a1)                        # AIRMODE on keeps more (it lifts the throttle)


def test_substep_is_the_plant_when_nothing_clips():
    """Hover throttle, gentle rate command: nothing clips, so the patched substep equals the plant
    with the AIRMODE-on mixer (no shift needed); the air_gain-0 plant drops the mix altogether."""
    p = _p(air_gain=1.0)
    u = float(P.throttle_for(G, P.V_REF, p.thrust_scale, p.thrust_top))
    s = plant.initial(jnp.zeros(3), jnp.array([1.0, 0.0, 0.0, 0.0]), jnp.zeros(3), G, u)
    d = plant.Disturbance(jnp.zeros(3), jnp.zeros(3))
    cmd = jnp.array([0.3, -0.2, 0.1])
    a, b = s, s
    for i in range(10):
        a = plant._substep(a, i, cmd, p, d)
        b = D._substep_noair(b, i, cmd, p, d)
    for x, y in zip(a, b):
        np.testing.assert_allclose(np.asarray(x), np.asarray(y), rtol=1e-4, atol=1e-6)


def test_main_patches_only_its_own_process(monkeypatch):
    """Importing the script does not change the plant; the tag gets `_noair`."""
    assert plant._substep is not D._substep_noair
    seen = {}
    monkeypatch.setattr(D.hc_eval, "main", lambda: seen.setdefault("argv", list(D.sys.argv)) and 0)
    monkeypatch.setattr(D, "TRACED", [1])
    monkeypatch.setattr(D.sys, "argv", ["diag_noair.py", "--logdir", "x", "--tag", "_n300"])
    orig = plant._substep
    try:
        D.main()
        assert plant._substep is D._substep_noair
        assert seen["argv"][-2:] == ["--tag", "_noair_n300"]
    finally:
        plant._substep = orig


def test_main_fails_when_the_patch_is_not_used(monkeypatch):
    monkeypatch.setattr(D.hc_eval, "main", lambda: 0)
    monkeypatch.setattr(D, "TRACED", [0])
    monkeypatch.setattr(D.sys, "argv", ["diag_noair.py", "--logdir", "x"])
    orig = plant._substep
    try:
        assert D.main() == 1
    finally:
        plant._substep = orig


def test_stage_flag_reaches_the_plant():
    """plant._substep(noair=True) is the mixer: from zero throttle a hard roll keeps thrust there,
    none on the plain map; nothing changes for the default."""
    p = _p(air_gain=0.0)
    s = plant.initial(jnp.zeros(3), jnp.array([1.0, 0.0, 0.0, 0.0]), jnp.zeros(3), 0.0, 0.0)
    d = plant.Disturbance(jnp.zeros(3), jnp.zeros(3))
    cmd = jnp.array([8.0, 0.0, 0.0])                       # rad/s roll rate asked from rest
    a, b = s, s
    for i in range(10):
        a = plant._substep(a, i, cmd, p, d)
        b = plant._substep(b, i, cmd, p, d, True)
    assert float(a.a_t) == 0.0 and float(b.a_t) > 0.5
    assert float(b.omega_b[0]) < float(a.omega_b[0])       # part of the roll torque is lost
