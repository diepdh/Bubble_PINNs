"""Check if longer integration gives meaningful radius variation."""
import numpy as np
from scipy.integrate import solve_ivp
from src.numerical.run_cases import load_case_config
from src.physics.dimensional_rp import rp_rhs, reference_time_scale

cfg = load_case_config("C1")
cfg["epsilon"] = 1.0
cfg["p0"] = cfg["p_atm"]
cfg["p_ref"] = cfg["p0"]
t_span = (0.0, 20.0 * reference_time_scale(cfg))
sol = solve_ivp(
    lambda t, y: rp_rhs(t, y, cfg),
    t_span, [cfg["R0"], -0.1],
    method="DOP853",
    max_step=reference_time_scale(cfg) / 50,
    rtol=1e-8, atol=1e-11,
)
R = sol.y[0]
print(f"R range: [{np.min(R):.6e}, {np.max(R):.6e}]")
print(f"R0 = {cfg['R0']:.6e}")
print(f"R_min/R0 = {np.min(R)/cfg['R0']:.6f}")
print(f"R_max/R0 = {np.max(R)/cfg['R0']:.6f}")
print(f"R variation: {np.max(R)/cfg['R0'] - np.min(R)/cfg['R0']:.4f}")
