"""Repo plant (no monkeypatch) vs the 2nd real flight: logged actions open loop from the fitted pose."""
import pathlib; ROOT = next(p for p in pathlib.Path(__file__).resolve().parents if (p / "direct_motor_control").is_dir())
import sys, numpy as np
sys.argv = ["x"]
exec(open(f"{ROOT}/real_flight_tests/second_flight_20261202/sim_compare.py").read().split("# ----------------------------------------------------------------- B:")[0].replace('print(f"[A]', '_=(f"[A]'))
real_az = np.interp(A_real[:, 0], I[:, 0], I[:, 7]) / G
out = {}
for lab, prm in [("legacy (air 0, tau 17)", params_nom._replace(air_gain=jnp.float32(0.0))),
                 ("nominal (air 1, J fit, tau 17/17)", params_nom),
                 ("air 1, tau 17 up / 60 dn", params_nom._replace(thrust_tau_dn=jnp.float32(0.06))),
                 ("air 1, tau 60/60", params_nom._replace(thrust_tau=jnp.float32(0.06), thrust_tau_dn=jnp.float32(0.06))),
                 ("air 1, J low (2e-3/3.5e-3), tau 17", params_nom._replace(j_roll=jnp.float32(2e-3), j_pitch=jnp.float32(3.5e-3)))]:
    st, o = start_state(jax.random.PRNGKey(0), prm); alt, az = [], []
    k_end = len(A_real)
    for k in range(len(A_real)):
        st, o, r, term, trunc = step_j(st, jnp.asarray(A_real[k, 1:5], jnp.float32))
        alt.append(-float(st.s.p[2])); az.append(-float(st.s.acc_f[2]))
        if bool(term): k_end = k; break
    print(f"{lab:38s} mean az steps 15-{k_end}: {np.mean(az[15:k_end]):.2f} g (real {real_az[15:k_end].mean():.2f}); "
          f"alt@0.72 s {alt[min(71, len(alt)-1)]:.2f} m; ended {k_end}")
