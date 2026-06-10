import numpy as np
from scipy.integrate import solve_ivp

SIGMA =10.0
RHO=28.0
BETA=8.0/3.0

def lorenz(t, state):
    x, y, z = state
    dxdt = SIGMA * (y - x)
    dydt = x * (RHO - z) - y
    dzdt = x * y - BETA * z
    return [dxdt, dydt, dzdt]

dt=0.01
T_total=1000.0
t_span=(0,T_total)
t_eval=np.arange(0,T_total,dt)
ic=[1.0,0.0,0.0]
sol = solve_ivp(lorenz,t_span,ic,method='RK45',t_eval=t_eval,rtol=1e-9,atol=1e-9)
trajectory=sol.y.T
print("Trajectory shape",trajectory.shape)
np.save("lorenz_trajectory.npy",trajectory)