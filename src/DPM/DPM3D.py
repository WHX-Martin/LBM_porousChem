from LBM.LBM3D import LBM3DSolver
import taichi as ti
import numpy as np
from LBM.util.constant import kB as BOLTZMANN


@ti.data_oriented
class DPM3D:
    """3D Discrete Phase Model for particle transport in LBM flow fields.

    Implements Eulerian-Lagrangian coupling:
    - Fluid phase: solved by LBM3DSolver (Eulerian, D3Q19)
    - Particle phase: tracked individually (Lagrangian)

    Supported forces:
    - Drag (Stokes / transition / Newton regimes)
    - Gravity and buoyancy
    - Brownian motion (sub-micron particles)
    - Turbulent dispersion (Discrete Random Walk model)

    Wall boundary conditions:
    - Reflect (elastic or inelastic bounce)
    - Escape (particle removed from domain)
    - Trap (particle sticks to wall)

    Coupling modes:
    - One-way: fluid affects particles only
    - Two-way: momentum source fed back to fluid
    """

    def __init__(self, lbm: LBM3DSolver, max_particles=10000):
        self.lbm = lbm
        self.max_particles = max_particles

        self.nx = lbm.nx
        self.ny = lbm.ny
        self.nz = lbm.nz
        self.dx = lbm.dx
        self.dt = lbm.dt

        self.pos = ti.Vector.field(3, float, shape=(max_particles))
        self.vel = ti.Vector.field(3, float, shape=(max_particles))
        self.diameter = ti.field(float, shape=(max_particles))
        self.density_p = ti.field(float, shape=(max_particles))
        self.active = ti.field(ti.i32, shape=(max_particles))
        self.n_active = ti.field(ti.i32, shape=())

        self.rho_f = ti.field(float, shape=())
        self.mu_f = ti.field(float, shape=())
        self.gravity = ti.Vector.field(3, float, shape=())

        self.use_gravity = ti.field(ti.i32, shape=())
        self.use_brownian = ti.field(ti.i32, shape=())
        self.use_drw = ti.field(ti.i32, shape=())

        self.turb_intensity = ti.field(float, shape=())
        self.T_ref = ti.field(float, shape=())

        self.wall_bc_type = ti.field(ti.i32, shape=())
        self.restitution = ti.field(float, shape=())

        self.momentum_src = ti.Vector.field(3, float,
                                            shape=(self.nx, self.ny, self.nz))
        self.coupling_mode = ti.field(ti.i32, shape=())

        self.mfp = ti.field(float, shape=())

        self._default_init()

    def _default_init(self):
        self.n_active[None] = 0
        self.rho_f[None] = 1.225
        self.mu_f[None] = 1.8e-5
        self.gravity[None] = [0.0, 0.0, -9.81]
        self.use_gravity[None] = 1
        self.use_brownian[None] = 0
        self.use_drw[None] = 0
        self.turb_intensity[None] = 0.1
        self.T_ref[None] = 300.0
        self.wall_bc_type[None] = 0
        self.restitution[None] = 1.0
        self.coupling_mode[None] = 0
        self.mfp[None] = 6.5e-8
        self._reset_kernel()

    @ti.kernel
    def _reset_kernel(self):
        for i in range(self.max_particles):
            self.active[i] = 0
            self.pos[i] = [0.0, 0.0, 0.0]
            self.vel[i] = [0.0, 0.0, 0.0]
            self.diameter[i] = 0.0
            self.density_p[i] = 0.0
        for I in ti.grouped(self.momentum_src):
            self.momentum_src[I] = [0.0, 0.0, 0.0]

    def set_fluid_density(self, rho):
        self.rho_f[None] = rho

    def set_fluid_viscosity(self, mu):
        self.mu_f[None] = mu

    def set_gravity(self, gx, gy, gz):
        self.gravity[None] = [gx, gy, gz]
        self.use_gravity[None] = 1

    def set_mean_free_path(self, lam):
        self.mfp[None] = lam

    def enable_brownian(self, T_ref=300.0):
        self.use_brownian[None] = 1
        self.T_ref[None] = T_ref

    def enable_drw(self, turb_intensity=0.1):
        self.use_drw[None] = 1
        self.turb_intensity[None] = turb_intensity

    def set_wall_bc(self, bc_type):
        self.wall_bc_type[None] = bc_type

    def set_restitution(self, e):
        self.restitution[None] = e

    def set_coupling(self, mode):
        self.coupling_mode[None] = mode

    def inject_particles(self, positions, velocities, diameters, densities):
        n = len(positions)
        start = self.n_active[None]
        actual_n = min(n, self.max_particles - start)

        if actual_n <= 0:
            return

        pos_lu = (np.array(positions[:actual_n]) / self.dx).astype(np.float32)
        vel_lu = (np.array(velocities[:actual_n]) * self.dt / self.dx).astype(np.float32)
        diam = np.array(diameters[:actual_n], dtype=np.float32)
        dens = np.array(densities[:actual_n], dtype=np.float32)

        self._inject_kernel(start, actual_n, pos_lu, vel_lu, diam, dens)
        self.n_active[None] = start + actual_n

    @ti.kernel
    def _inject_kernel(self, start: ti.i32, n: ti.i32,# type: ignore
                       pos: ti.types.ndarray(), vel: ti.types.ndarray(),# type: ignore
                       diam: ti.types.ndarray(), dens: ti.types.ndarray()):# type: ignore
        for i in range(n):
            idx = start + i
            if idx < self.max_particles:
                self.pos[idx] = [pos[i, 0], pos[i, 1], pos[i, 2]]
                self.vel[idx] = [vel[i, 0], vel[i, 1], vel[i, 2]]
                self.diameter[idx] = diam[i]
                self.density_p[idx] = dens[i]
                self.active[idx] = 1

    def inject_random(self, n, x_range, y_range, z_range, vel_mean, vel_std,
                      diameter, density, diameter_std=0.0):
        positions = np.random.uniform(
            [x_range[0], y_range[0], z_range[0]],
            [x_range[1], y_range[1], z_range[1]], (n, 3))
        vel_mean = np.array(vel_mean, dtype=np.float64)
        velocities = np.random.normal(vel_mean, vel_std, (n, 3))
        if diameter_std > 0:
            diameters = np.maximum(
                np.random.normal(diameter, diameter_std, n).astype(np.float32),
                1e-9)
        else:
            diameters = np.full(n, diameter, dtype=np.float32)
        densities_arr = np.full(n, density, dtype=np.float32)
        self.inject_particles(positions.astype(np.float32),
                              velocities.astype(np.float32),
                              diameters, densities_arr)

    def inject_from_boundary(self, boundary, n_particles, vel_normal,
                             vel_std, diameter, density):
        if boundary == 0:
            x = np.full(n_particles, 1.5 * self.dx, dtype=np.float32)
            y = np.linspace(1.5 * self.dx, (self.ny - 2.5) * self.dx,
                            n_particles).astype(np.float32)
            z = np.linspace(1.5 * self.dx, (self.nz - 2.5) * self.dx,
                            n_particles).astype(np.float32)
            yy, zz = np.meshgrid(y, z, indexing='ij')
            x = np.full_like(yy.ravel(), 1.5 * self.dx)
            y = yy.ravel()
            z = zz.ravel()
            n_actual = len(x)
            vx = np.abs(np.random.normal(vel_normal, vel_std,
                                         n_actual)).astype(np.float32)
            vy = np.random.normal(0, vel_std, n_actual).astype(np.float32)
            vz = np.random.normal(0, vel_std, n_actual).astype(np.float32)
        elif boundary == 1:
            y = np.linspace(1.5 * self.dx, (self.ny - 2.5) * self.dx,
                            n_particles).astype(np.float32)
            z = np.linspace(1.5 * self.dx, (self.nz - 2.5) * self.dx,
                            n_particles).astype(np.float32)
            yy, zz = np.meshgrid(y, z, indexing='ij')
            x = np.full_like(yy.ravel(), (self.nx - 2.5) * self.dx)
            y = yy.ravel()
            z = zz.ravel()
            n_actual = len(x)
            vx = -np.abs(np.random.normal(vel_normal, vel_std,
                                          n_actual)).astype(np.float32)
            vy = np.random.normal(0, vel_std, n_actual).astype(np.float32)
            vz = np.random.normal(0, vel_std, n_actual).astype(np.float32)
        elif boundary == 2:
            x = np.linspace(1.5 * self.dx, (self.nx - 2.5) * self.dx,
                            n_particles).astype(np.float32)
            z = np.linspace(1.5 * self.dx, (self.nz - 2.5) * self.dx,
                            n_particles).astype(np.float32)
            xx, zz = np.meshgrid(x, z, indexing='ij')
            x = xx.ravel()
            y = np.full_like(xx.ravel(), 1.5 * self.dx)
            z = zz.ravel()
            n_actual = len(x)
            vx = np.random.normal(0, vel_std, n_actual).astype(np.float32)
            vy = np.abs(np.random.normal(vel_normal, vel_std,
                                         n_actual)).astype(np.float32)
            vz = np.random.normal(0, vel_std, n_actual).astype(np.float32)
        elif boundary == 3:
            x = np.linspace(1.5 * self.dx, (self.nx - 2.5) * self.dx,
                            n_particles).astype(np.float32)
            z = np.linspace(1.5 * self.dx, (self.nz - 2.5) * self.dx,
                            n_particles).astype(np.float32)
            xx, zz = np.meshgrid(x, z, indexing='ij')
            x = xx.ravel()
            y = np.full_like(xx.ravel(), (self.ny - 2.5) * self.dx)
            z = zz.ravel()
            n_actual = len(x)
            vx = np.random.normal(0, vel_std, n_actual).astype(np.float32)
            vy = -np.abs(np.random.normal(vel_normal, vel_std,
                                          n_actual)).astype(np.float32)
            vz = np.random.normal(0, vel_std, n_actual).astype(np.float32)
        elif boundary == 4:
            x = np.linspace(1.5 * self.dx, (self.nx - 2.5) * self.dx,
                            n_particles).astype(np.float32)
            y = np.linspace(1.5 * self.dx, (self.ny - 2.5) * self.dx,
                            n_particles).astype(np.float32)
            xx, yy = np.meshgrid(x, y, indexing='ij')
            x = xx.ravel()
            y = yy.ravel()
            z = np.full_like(xx.ravel(), 1.5 * self.dx)
            n_actual = len(x)
            vx = np.random.normal(0, vel_std, n_actual).astype(np.float32)
            vy = np.random.normal(0, vel_std, n_actual).astype(np.float32)
            vz = np.abs(np.random.normal(vel_normal, vel_std,
                                         n_actual)).astype(np.float32)
        elif boundary == 5:
            x = np.linspace(1.5 * self.dx, (self.nx - 2.5) * self.dx,
                            n_particles).astype(np.float32)
            y = np.linspace(1.5 * self.dx, (self.ny - 2.5) * self.dx,
                            n_particles).astype(np.float32)
            xx, yy = np.meshgrid(x, y, indexing='ij')
            x = xx.ravel()
            y = yy.ravel()
            z = np.full_like(xx.ravel(), (self.nz - 2.5) * self.dx)
            n_actual = len(x)
            vx = np.random.normal(0, vel_std, n_actual).astype(np.float32)
            vy = np.random.normal(0, vel_std, n_actual).astype(np.float32)
            vz = -np.abs(np.random.normal(vel_normal, vel_std,
                                          n_actual)).astype(np.float32)
        else:
            return

        positions = np.stack([x, y, z], axis=1)
        velocities = np.stack([vx, vy, vz], axis=1)
        diameters = np.full(n_actual, diameter, dtype=np.float32)
        densities_arr = np.full(n_actual, density, dtype=np.float32)
        self.inject_particles(positions, velocities, diameters, densities_arr)

    def clear_particles(self):
        self.n_active[None] = 0
        self._reset_kernel()

    @ti.func
    def _interpolate_velocity(self, px, py, pz):
        px_c = ti.max(0.5, ti.min(px, self.nx - 1.5))
        py_c = ti.max(0.5, ti.min(py, self.ny - 1.5))
        pz_c = ti.max(0.5, ti.min(pz, self.nz - 1.5))

        i = ti.cast(ti.floor(px_c), ti.i32)
        j = ti.cast(ti.floor(py_c), ti.i32)
        k = ti.cast(ti.floor(pz_c), ti.i32)
        i = ti.max(0, ti.min(i, self.nx - 2))
        j = ti.max(0, ti.min(j, self.ny - 2))
        k = ti.max(0, ti.min(k, self.nz - 2))

        fx = px_c - i
        fy = py_c - j
        fz = pz_c - k

        v000 = self.lbm.v[i, j, k]
        v100 = self.lbm.v[i + 1, j, k]
        v010 = self.lbm.v[i, j + 1, k]
        v110 = self.lbm.v[i + 1, j + 1, k]
        v001 = self.lbm.v[i, j, k + 1]
        v101 = self.lbm.v[i + 1, j, k + 1]
        v011 = self.lbm.v[i, j + 1, k + 1]
        v111 = self.lbm.v[i + 1, j + 1, k + 1]

        c00 = (1 - fx) * v000 + fx * v100
        c01 = (1 - fx) * v001 + fx * v101
        c10 = (1 - fx) * v010 + fx * v110
        c11 = (1 - fx) * v011 + fx * v111

        c0 = (1 - fy) * c00 + fy * c10
        c1 = (1 - fy) * c01 + fy * c11

        return (1 - fz) * c0 + fz * c1

    @ti.func
    def _drag_coefficient(self, Re_p):
        C_D = 24.0 / (Re_p + 1e-10)
        if Re_p >= 1.0 and Re_p < 1000.0:
            C_D = 24.0 / Re_p * (1.0 + 0.15 * ti.pow(Re_p, 0.687))
        elif Re_p >= 1000.0:
            C_D = 0.44
        return C_D

    @ti.func
    def _cunningham_slip(self, d_p):
        lam = self.mfp[None]
        ratio = 2.0 * lam / (d_p + 1e-30)
        return 1.0 + ratio * (1.257 + 0.4 * ti.exp(-1.1 * d_p / (2.0 * lam + 1e-30)))

    @ti.func
    def _is_in_solid(self, px, py, pz):
        i = ti.cast(ti.round(px), ti.i32)
        j = ti.cast(ti.round(py), ti.i32)
        k = ti.cast(ti.round(pz), ti.i32)
        i = ti.max(0, ti.min(i, self.nx - 1))
        j = ti.max(0, ti.min(j, self.ny - 1))
        k = ti.max(0, ti.min(k, self.nz - 1))
        return self.lbm.solid[i, j, k] >= 1.0

    def step(self):
        self._step_kernel()
        self._boundary_kernel()
        if self.coupling_mode[None] == 1:
            self._compute_momentum_source()

    @ti.kernel
    def _step_kernel(self):
        dx = self.dx
        dt = self.dt
        rho_f = self.rho_f[None]
        mu_f = self.mu_f[None]
        grav = self.gravity[None]

        for p in range(self.max_particles):
            if self.active[p] == 0:
                continue

            d_p = self.diameter[p]
            rho_p = self.density_p[p]
            pos_p = self.pos[p]
            vel_p = self.vel[p]

            v_f_lu = self._interpolate_velocity(pos_p[0], pos_p[1], pos_p[2])
            v_f_phys = v_f_lu * dx / dt
            v_p_phys = vel_p * dx / dt

            v_rel = v_f_phys - v_p_phys
            v_rel_mag = ti.max(v_rel.norm(), 1e-12) # type: ignore

            Re_p = rho_f * d_p * v_rel_mag / mu_f
            C_D = self._drag_coefficient(Re_p)

            tau_p = rho_p * d_p * d_p / (18.0 * mu_f + 1e-30)
            tau_p_eff = tau_p * 24.0 / (C_D * Re_p + 1e-10)

            exp_factor = ti.exp(-dt / (tau_p_eff + 1e-30))

            a_non_drag = ti.Vector([0.0, 0.0, 0.0])

            if self.use_gravity[None] == 1:
                a_non_drag += grav * (1.0 - rho_f / rho_p)

            if self.use_brownian[None] == 1:
                C_c = self._cunningham_slip(d_p)
                nu_f = mu_f / (rho_f + 1e-30)
                T = self.T_ref[None]
                S_0 = 216.0 * nu_f * BOLTZMANN * T / (
                    ti.math.pi ** 2 * rho_f * ti.pow(d_p, 5) *
                    ti.pow(rho_p / (rho_f + 1e-30), 2) * C_c + 1e-30)
                sigma = ti.sqrt(ti.math.pi * S_0 / (dt + 1e-30))
                m_p = rho_p * ti.math.pi * d_p ** 3 / 6.0
                a_brown = ti.Vector([ti.randn() * sigma,
                                     ti.randn() * sigma,
                                     ti.randn() * sigma]) / (m_p + 1e-30)
                a_non_drag += a_brown

            if self.use_drw[None] == 1:
                u_prime = self.turb_intensity[None] * v_rel_mag
                a_drw = ti.Vector([ti.randn() * u_prime,
                                   ti.randn() * u_prime,
                                   ti.randn() * u_prime]) / (dt + 1e-30)
                a_non_drag += a_drw

            v_p_new_phys = v_f_phys + (v_p_phys - v_f_phys) * exp_factor
            v_p_new_phys += a_non_drag * dt

            vel_p_new = v_p_new_phys * dt / dx
            pos_p_new = pos_p + vel_p_new

            self.vel[p] = vel_p_new
            self.pos[p] = pos_p_new

# pyright: reportIndexIssue=false
    @ti.kernel
    def _boundary_kernel(self):
        bc_type = self.wall_bc_type[None]
        e_rest = self.restitution[None]

        for p in range(self.max_particles):
            if self.active[p] == 0:
                continue

            pos_p = self.pos[p]
            vel_p = self.vel[p]
            escaped = 0

            if self._is_in_solid(pos_p[0], pos_p[1], pos_p[2]):
                pos_p_new = pos_p - vel_p
                if self._is_in_solid(pos_p_new[0], pos_p_new[1],
                                     pos_p_new[2]):
                    self.active[p] = 0
                    continue
                pos_p = pos_p_new
                vel_p = -vel_p * e_rest

            if pos_p[0] < 0.5:
                if bc_type == 0:
                    pos_p[0] = 1.0 - pos_p[0]
                    vel_p[0] = abs(vel_p[0]) * e_rest
                elif bc_type == 1:
                    escaped = 1
                elif bc_type == 2:
                    pos_p[0] = 0.5
                    vel_p = ti.Vector([0.0, 0.0, 0.0])

            if pos_p[0] > self.nx - 1.5:
                if bc_type == 0:
                    pos_p[0] = 2.0 * (self.nx - 1.5) - pos_p[0]
                    vel_p[0] = -abs(vel_p[0]) * e_rest
                elif bc_type == 1:
                    escaped = 1
                elif bc_type == 2:
                    pos_p[0] = self.nx - 1.5
                    vel_p = ti.Vector([0.0, 0.0, 0.0])

            if pos_p[1] < 0.5:
                if bc_type == 0:
                    pos_p[1] = 1.0 - pos_p[1]
                    vel_p[1] = abs(vel_p[1]) * e_rest
                elif bc_type == 1:
                    escaped = 1
                elif bc_type == 2:
                    pos_p[1] = 0.5
                    vel_p = ti.Vector([0.0, 0.0, 0.0])

            if pos_p[1] > self.ny - 1.5:
                if bc_type == 0:
                    pos_p[1] = 2.0 * (self.ny - 1.5) - pos_p[1]
                    vel_p[1] = -abs(vel_p[1]) * e_rest
                elif bc_type == 1:
                    escaped = 1
                elif bc_type == 2:
                    pos_p[1] = self.ny - 1.5
                    vel_p = ti.Vector([0.0, 0.0, 0.0])

            if pos_p[2] < 0.5:
                if bc_type == 0:
                    pos_p[2] = 1.0 - pos_p[2]
                    vel_p[2] = abs(vel_p[2]) * e_rest
                elif bc_type == 1:
                    escaped = 1
                elif bc_type == 2:
                    pos_p[2] = 0.5
                    vel_p = ti.Vector([0.0, 0.0, 0.0])

            if pos_p[2] > self.nz - 1.5:
                if bc_type == 0:
                    pos_p[2] = 2.0 * (self.nz - 1.5) - pos_p[2]
                    vel_p[2] = -abs(vel_p[2]) * e_rest
                elif bc_type == 1:
                    escaped = 1
                elif bc_type == 2:
                    pos_p[2] = self.nz - 1.5
                    vel_p = ti.Vector([0.0, 0.0, 0.0])

            if escaped:
                self.active[p] = 0
            else:
                self.pos[p] = pos_p
                self.vel[p] = vel_p

    @ti.kernel
    def _compute_momentum_source(self):
        for I in ti.grouped(self.momentum_src):
            self.momentum_src[I] = [0.0, 0.0, 0.0]

        dx = self.dx
        dt = self.dt
        rho_f = self.rho_f[None]
        mu_f = self.mu_f[None]

        for p in range(self.max_particles):
            if self.active[p] == 0:
                continue

            d_p = self.diameter[p]
            rho_p = self.density_p[p]
            pos_p = self.pos[p]
            vel_p = self.vel[p]

            v_f_lu = self._interpolate_velocity(pos_p[0], pos_p[1], pos_p[2])
            v_f_phys = v_f_lu * dx / dt
            v_p_phys = vel_p * dx / dt

            v_rel = v_f_phys - v_p_phys
            v_rel_mag = ti.max(v_rel.norm(), 1e-12) # type: ignore

            Re_p = rho_f * d_p * v_rel_mag / mu_f
            C_D = self._drag_coefficient(Re_p)

            A_p = ti.math.pi * d_p * d_p / 4.0
            F_drag = 0.5 * C_D * rho_f * A_p * v_rel_mag * v_rel
            F_reaction = -F_drag

            i = ti.cast(ti.floor(pos_p[0]), ti.i32)
            j = ti.cast(ti.floor(pos_p[1]), ti.i32)
            k = ti.cast(ti.floor(pos_p[2]), ti.i32)
            i = ti.max(0, ti.min(i, self.nx - 1))
            j = ti.max(0, ti.min(j, self.ny - 1))
            k = ti.max(0, ti.min(k, self.nz - 1))

            cell_volume = dx * dx * dx
            src = F_reaction / cell_volume * dt
            self.momentum_src[i, j, k] += src

    def get_particle_data(self):
        n = self.n_active[None]
        if n == 0:
            return {
                'position': np.zeros((0, 3), dtype=np.float32),
                'velocity': np.zeros((0, 3), dtype=np.float32),
                'diameter': np.zeros(0, dtype=np.float32),
                'density': np.zeros(0, dtype=np.float32),
                'active': np.zeros(0, dtype=np.int32),
            }

        pos = self.pos.to_numpy()[:n]
        vel = self.vel.to_numpy()[:n]
        diam = self.diameter.to_numpy()[:n]
        dens = self.density_p.to_numpy()[:n]
        active = self.active.to_numpy()[:n]

        pos_phys = pos * self.dx
        vel_phys = vel * self.dx / self.dt

        return {
            'position': pos_phys,
            'velocity': vel_phys,
            'diameter': diam,
            'density': dens,
            'active': active,
        }

    def get_n_active(self):
        count = 0
        active = self.active.to_numpy()
        for i in range(self.max_particles):
            if active[i] == 1:
                count += 1
        return count

    def get_momentum_source(self):
        return self.momentum_src

    def compact(self):
        active_mask = self.active.to_numpy()
        active_indices = np.where(active_mask == 1)[0]
        n = len(active_indices)

        if n == 0:
            self.n_active[None] = 0
            self._reset_kernel()
            return

        pos = self.pos.to_numpy()[active_indices].astype(np.float32)
        vel = self.vel.to_numpy()[active_indices].astype(np.float32)
        diam = self.diameter.to_numpy()[active_indices].astype(np.float32)
        dens = self.density_p.to_numpy()[active_indices].astype(np.float32)

        self._reset_kernel()
        self._inject_kernel(0, n, pos, vel, diam, dens)
        self.n_active[None] = n
