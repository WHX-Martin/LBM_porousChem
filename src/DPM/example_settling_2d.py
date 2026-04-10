"""
2D Particle Settling Example

This example demonstrates particle settling under gravity in a quiescent fluid.
Particles are released from the top of the domain and settle due to gravity,
experiencing drag force from the surrounding fluid.

Physical scenario:
- Domain: 10mm x 20mm (2D)
- Fluid: Air at 20°C (rho=1.205 kg/m³, mu=1.81e-5 Pa·s)
- Particles: Silica spheres (rho_p=2500 kg/m³), diameter=10-50 μm
- Gravity: 9.81 m/s²

Expected behavior:
- Particles reach terminal settling velocity
- Smaller particles settle slower (Stokes regime)
- Larger particles settle faster (transition regime)
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(__file__))))

import taichi as ti
import numpy as np
from LBM.LBM2D import LBM2DSolver
from DPM.DPM2D import DPM2D

ti.init(arch=ti.gpu)


def create_settling_simulation():
    X = 100
    Y = 200
    Z = 0.001
    dx = 1e-4
    dt = 1e-5

    lbm = LBM2DSolver(X=X, Y=Y)
    lbm.default_init()
    lbm.static_init_kernel()

    dpm = DPM2D(lbm, max_particles=1000)
    dpm.set_fluid_density(1.205)
    dpm.set_fluid_viscosity(1.81e-5)
    dpm.set_gravity(0, -9.81)
    dpm.set_wall_bc(0)
    dpm.set_restitution(0.5)

    return lbm, dpm


def inject_particles(dpm: DPM2D, n_particles=50):
    dpm.inject_random(
        n=n_particles,
        x_range=[0.002, 0.008],
        y_range=[0.015, 0.019],
        vel_mean=[0.0, 0.0],
        vel_std=0.001,
        diameter=30e-6,
        density=2500,
        diameter_std=10e-6
    )


def run_simulation(lbm: LBM2DSolver, dpm: DPM2D, n_steps=5000, save_interval=100):
    results = []

    for step in range(n_steps):
        lbm.step()
        dpm.step()

        if step % save_interval == 0:
            data = dpm.get_particle_data()
            n_active = dpm.get_n_active()
            results.append({
                'step': step,
                'n_active': n_active,
                'positions': data['position'].copy(),
                'velocities': data['velocity'].copy()
            })
            print(f"Step {step}: {n_active} active particles")

    return results


def compute_terminal_velocity(d_p, rho_p, rho_f, mu_f, g=9.81):
    tau_p = rho_p * d_p**2 / (18 * mu_f)
    v_terminal = tau_p * g * (1 - rho_f / rho_p)

    Re_p = rho_f * d_p * v_terminal / mu_f
    if Re_p > 1:
        C_D = 24 / Re_p * (1 + 0.15 * Re_p**0.687)
        v_terminal = np.sqrt(4 * (rho_p - rho_f) * g * d_p / (3 * rho_f * C_D))

    return v_terminal


def main():
    print("2D Particle Settling Simulation")
    print("=" * 40)

    lbm, dpm = create_settling_simulation()
    print(f"Domain: {lbm.nx} x {lbm.ny} cells")
    print(f"Grid spacing: {lbm.dx:.2e} m")
    print(f"Time step: {lbm.dt:.2e} s")

    inject_particles(dpm, n_particles=50)
    print(f"Injected {dpm.get_n_active()} particles")

    d_p = 30e-6
    v_term = compute_terminal_velocity(d_p, 2500, 1.205, 1.81e-5)
    print(f"Theoretical terminal velocity: {v_term:.4f} m/s")

    results = run_simulation(lbm, dpm, n_steps=5000, save_interval=500)

    print("\nSimulation complete!")
    print(f"Total snapshots: {len(results)}")


if __name__ == "__main__":
    main()
