"""
3D Particle Settling Example

This example demonstrates 3D particle settling under gravity in a quiescent fluid.
Multiple particle sizes are released to show differential settling behavior.

Physical scenario:
- Domain: 20mm x 20mm x 40mm (3D)
- Fluid: Water at 20°C (rho=998 kg/m³, mu=1.002e-3 Pa·s)
- Particles: Sand particles (rho_p=2650 kg/m³), diameter=50-200 μm
- Gravity: 9.81 m/s²

Expected behavior:
- Particles settle at different rates based on size
- Smaller particles remain suspended longer
- Vertical segregation by size develops over time
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(__file__))))

import taichi as ti
import numpy as np
from LBM.LBM3D import LBM3DSolver
from DPM.DPM3D import DPM3D

ti.init(arch=ti.cpu)


def create_3d_settling_simulation():
    X = 0.02
    Y = 0.02
    Z = 0.04
    dx = 5e-4
    dt = 2e-5

    lbm = LBM3DSolver(X=X, Y=Y, Z=Z, dx=dx, dt=dt)
    lbm.default_init()
    lbm.static_init_kernel()

    dpm = DPM3D(lbm, max_particles=500)
    dpm.set_fluid_density(998)
    dpm.set_fluid_viscosity(1.002e-3)
    dpm.set_gravity(0, 0, -9.81)
    dpm.set_wall_bc(0)
    dpm.set_restitution(0.3)

    return lbm, dpm


def inject_particles_multi_size(dpm: DPM3D, n_per_size=30):
    sizes = [50e-6, 100e-6, 150e-6, 200e-6]

    for d_p in sizes:
        dpm.inject_random(
            n=n_per_size,
            x_range=[0.005, 0.015],
            y_range=[0.005, 0.015],
            z_range=[0.030, 0.038],
            vel_mean=[0.0, 0.0, 0.0],
            vel_std=0.001,
            diameter=d_p,
            density=2650,
            diameter_std=d_p * 0.1
        )


def run_simulation(lbm: LBM3DSolver, dpm: DPM3D, n_steps=3000, save_interval=300):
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
                'velocities': data['velocity'].copy(),
                'diameters': data['diameter'].copy()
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


def analyze_results(results):
    print("\nAnalysis:")
    print("-" * 40)

    sizes = [50e-6, 100e-6, 150e-6, 200e-6]
    print("Theoretical terminal velocities:")
    for d_p in sizes:
        v_term = compute_terminal_velocity(d_p, 2650, 998, 1.002e-3)
        print(f"  d_p = {d_p*1e6:.0f} μm: v_t = {v_term*1000:.2f} mm/s")


def main():
    print("3D Particle Settling Simulation")
    print("=" * 40)

    lbm, dpm = create_3d_settling_simulation()
    print(f"Domain: {lbm.nx} x {lbm.ny} x {lbm.nz} cells")
    print(f"Grid spacing: {lbm.dx:.2e} m")
    print(f"Time step: {lbm.dt:.2e} s")

    inject_particles_multi_size(dpm, n_per_size=30)
    print(f"Injected {dpm.get_n_active()} particles")

    results = run_simulation(lbm, dpm, n_steps=3000, save_interval=300)

    analyze_results(results)

    print("\nSimulation complete!")
    print(f"Total snapshots: {len(results)}")


if __name__ == "__main__":
    main()
