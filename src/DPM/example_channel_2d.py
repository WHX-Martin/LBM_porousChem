"""
2D Channel Flow with Particle Transport Example

This example demonstrates particle transport in a 2D channel with pressure-driven flow.
Particles are injected from the inlet and transported by the fluid flow.

Physical scenario:
- Domain: 50mm x 10mm (2D channel)
- Fluid: Water at 20°C (rho=998 kg/m³, mu=1.002e-3 Pa·s)
- Flow: Pressure-driven, Re ~ 100
- Particles: Polymer spheres (rho_p=1050 kg/m³), diameter=100-500 μm
- Boundary: No-slip walls, periodic inlet/outlet

Expected behavior:
- Particles follow fluid streamlines
- Larger particles show inertial effects
- Particles may deposit on walls or exit through outlet
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(__file__))))

import taichi as ti
import numpy as np
from LBM.LBM2D import LBM2DSolver
from DPM.DPM2D import DPM2D

ti.init(arch=ti.cpu)


def create_channel_simulation():
    X = 0.05
    Y = 0.01
    Z = 0.001
    dx = 2e-4
    dt = 1e-5

    lbm = LBM2DSolver(X=X, Y=Y)
    lbm.default_init()
    lbm.static_init_kernel()

    dpm = DPM2D(lbm, max_particles=2000)
    dpm.set_fluid_density(998)
    dpm.set_fluid_viscosity(1.002e-3)
    dpm.set_gravity(0, 0)
    dpm.set_wall_bc(1)
    dpm.set_restitution(0.3)

    return lbm, dpm



def setup_pressure_driven_flow(lbm: LBM2DSolver, dp_dx=10.0):
    pass


def inject_particles_continuous(dpm: DPM2D, n_per_injection=10, diameter=200e-6, density=1050):
    dpm.inject_from_boundary(
        boundary=0,
        n_particles=n_per_injection,
        vel_normal=0.01,
        vel_std=0.002,
        diameter=diameter,
        density=density
    )


def run_simulation(lbm: LBM2DSolver, dpm: DPM2D, n_steps=10000, inject_interval=200, save_interval=500):
    results = []

    for step in range(n_steps):
        lbm.step()
        dpm.step()

        if step % inject_interval == 0 and step < n_steps * 0.8:
            inject_particles_continuous(dpm, n_per_injection=5)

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


def compute_stokes_number(d_p, rho_p, rho_f, mu_f, U, L):
    tau_p = rho_p * d_p**2 / (18 * mu_f)
    tau_f = L / U
    return tau_p / tau_f


def main():
    print("2D Channel Flow with Particle Transport")
    print("=" * 40)

    lbm, dpm = create_channel_simulation()
    print(f"Domain: {lbm.nx} x {lbm.ny} cells")
    print(f"Grid spacing: {lbm.dx:.2e} m")
    print(f"Time step: {lbm.dt:.2e} s")

    d_p = 200e-6
    U = 0.01
    L = 0.01
    St = compute_stokes_number(d_p, 1050, 998, 1.002e-3, U, L)
    print(f"Stokes number: {St:.4f}")
    if St < 0.1:
        print("Particles closely follow fluid streamlines")
    elif St < 1.0:
        print("Particles show moderate inertial effects")
    else:
        print("Particles show strong inertial effects")

    results = run_simulation(lbm, dpm, n_steps=10000, inject_interval=200, save_interval=1000)

    print("\nSimulation complete!")
    print(f"Total snapshots: {len(results)}")

    final_data = dpm.get_particle_data()
    print(f"Final active particles: {len(final_data['position'])}")


if __name__ == "__main__":
    main()
