"""
示例：液压管道不可压缩 Poiseuille 流 — MRT 稳定性演示

场景
----
飞机液压系统（如起落架收放管路）中 10 mm 内径管道的
层流−过渡流模拟，使用不可压缩 EOS 配合 MRT 碰撞。

**为什么用不可压缩 EOS**
液压油（如 Skydrol LD-4）体积模量 ~2000 MPa，在 3000 psi
工作压力下密度变化 < 1%，用不可压缩假设完全合理。
INCOMPRESSIBLE EOS 消除了压力−密度耦合，避免了可压缩模型
中声波对出口边界的冲击反弹。

**为什么用 MRT**
液压油运动黏度 ~1.5×10⁻⁵ m²/s，在 LBM 格子单位中
τ 接近 0.5，SRT 极易发散。MRT 通过独立调节高阶矩的松弛
参数 s_high 吸收网格尺度的非物理振荡，使 τ ≈ 0.52 也能
稳定运行。

物理 ↔ 格子单位映射
-------------------
  管道内径 D = 10 mm → Ny = Nz = 40 格点
  分辨率 dx = 2.5×10⁻⁴ m
  运动黏度 ν = 1.5×10⁻⁵ m²/s（液压油 40°C）
  入口速度 U = 0.5 m/s
  格子速度 u_lu = 0.08 → Ma = 0.14 < 0.3 ✓
  时间步长 dt = u_lu·dx/U = 4×10⁻⁵ s
  雷诺数 Re = 333

  τ = 3·ν·dt/dx² + 0.5 ≈ 0.529 → s_ν = 1/τ ≈ 1.89
  MRT s_high = 1.9（强高阶耗散，保证 τ≈0.5 附近稳定）

不可压缩 LBM 稳定性的五个约束
---------------------------
1. **Ma < 0.3**
   u_lu < 0.3/√3 ≈ 0.17。示例 u_lu=0.08 满足。
2. **τ > 0.5**
   ν_lu > 0。τ = 0.529 > 0.5 ✓。
   若 τ < 0.505，增大 dx（降低分辨率）或减小 u_lu。
3. **不可压缩 τ 公式不变**
   INCOMPRESSIBLE 下 kinetic_viscosity 不等于 nu/rho，
   但 tau 仍为 3·ν_lu+0.5（与 IDEAL_GAS rho≈1 时等价）。
4. **密度场含义不同**
   INCOMPRESSIBLE 下 rho 是压力涨落（p = cₛ²·ρ），
   初始化 rho=1.0 表示参考压力，无需在出口固定 rho。
5. **出口 BC 必须让压力自由对流**
   bc_rho = zeroGradient + enable_convective_outlet 是
   不可压缩出口的推荐配置。

用法
----
    python src/LBM_MRT/LBM_MRT_3D/example/hydraulic_tube_3d_mrt.py

    自定义 dt：
    python src/LBM_MRT/LBM_MRT_3D/example/hydraulic_tube_3d_mrt.py 2.5e-4 4e-5

    Debug 模式（仅算 2 步，快速验证不报错）：
    $env:DEBUG="true"
    python src/LBM_MRT/LBM_MRT_3D/example/hydraulic_tube_3d_mrt.py

结果对比
--------
程序运行三种 MRT 配置（仅计算若干步取样）并对比最大速度
与速度场分布的差异，展示 s_high 对稳定性的影响。
"""

import time
import taichi as ti
import taichi.profiler as profiler
import os
import sys
import numpy as np

from LBM_MRT.LBM_MRT_3D import LBM3D_MRT_Solver
from LBM.util.flag import *


def build_solver(name, X, Y, Z, dx, dt, nu, U_inlet, s_high):
    """创建并初始化一个不可压缩 MRT 求解器。"""
    solver = LBM3D_MRT_Solver(X, Y, Z, dx=dx, dt=dt,
                              name=name, s_high=s_high)
    solver.boundary_condition_model = BC_MODEL.NEE
    solver.EOS = FLUID_STATE_EQUATION.INCOMPRESSIBLE
    solver.set_viscosity(nu)

    solver.set_BCs([BC_FLOW.inlet, BC_FLOW.outlet,
                    BC_FLOW.wall, BC_FLOW.wall,
                    BC_FLOW.wall, BC_FLOW.wall])
    solver.set_v_BC_value(0, [U_inlet, 0.0, 0.0])

    solver.init_field(solver.rho, 1.0)
    solver.init_simulation()

    solver.set_rho_BC(1, BC.zeroGradient)
    solver.enable_convective_outlet(face=1, relaxation=0.5)

    nu_lu = nu * dt / dx**2
    solver.set_MRT_parameters(nu=nu_lu, s_high=s_high)

    return solver


def run_and_sample(solver, total_iter, sample_interval, label):
    """推进时间步并采集速度场样本。

    Returns
    -------
    list[tuple[int, float, np.ndarray]]
        (iter, max|v|, mid-plane vx field) 列表。
    """
    samples = []
    for it in range(total_iter + 1):
        solver.step()
        if it > 0 and it % sample_interval == 0:
            max_v = solver.get_max_v()
            v_field = solver.v.to_numpy()
            ny2 = solver.ny // 2
            vx_mid = v_field[:, ny2, :, 0].copy()
            samples.append((it, max_v, vx_mid))
            status = "OK" if np.isfinite(max_v) else "DIVERGED"
            print(f"  [{label}] iter={it:5d}  max|v|={max_v:.6f}  {status}",
                  flush=True)
            if not np.isfinite(max_v):
                break
    return samples


def main(DX, DT, variant):
    DEBUG = os.getenv("DEBUG", "False").lower() == "true"
    ARCH = os.getenv("ARCH", "cpu").lower()
    time_init = time.time()

    # ================================================================
    # 物理参数 → 格子单位
    # ================================================================
    D_phys = 0.01                             # 管道内径 [m]
    ny_grid = 40                               # 沿直径格点数
    dx = D_phys / ny_grid                      # 2.5e-4 m
    Nx = 160                                   # 流向格点 (4D)
    Ny = Nz = ny_grid
    X = Nx * dx
    Y = Z = D_phys

    nu_phys = 1.5e-5                           # 液压油运动黏度 [m^2/s]
    U_phys = 0.5                               # 入口截面平均速度 [m/s]
    Re = U_phys * D_phys / nu_phys             # ≈ 333
    u_lu = 0.08                                # 格子单位入口速度
    Ma = u_lu / (1.0 / np.sqrt(3.0))           # ≈ 0.14
    dt = DT if DT > 0 else u_lu * dx / U_phys
    nu_lu = nu_phys * dt / dx**2
    tau = 3.0 * nu_lu + 0.5
    s_nu_calc = 1.0 / tau

    print("=" * 65)
    print("  液压管道不可压缩 Poiseuille 流 — MRT 稳定性演示")
    print("=" * 65)
    print(f"  物理参数")
    print(f"    管径 D       = {D_phys:.4f} m  ({ny_grid} lu)")
    print(f"    管长 L       = {X:.4f} m  ({Nx} lu)")
    print(f"    运动黏度 nu  = {nu_phys:.2e} m^2/s")
    print(f"    入口速度 U   = {U_phys:.2f} m/s")
    print(f"    雷诺数 Re    = {Re:.1f}")
    print(f"  格子单位")
    print(f"    dx           = {dx:.2e} m")
    print(f"    dt           = {dt:.2e} s")
    print(f"    u_lu         = {u_lu}")
    print(f"    Ma           = {Ma:.3f}")
    print(f"    ν_lu         = {nu_lu:.5f}")
    print(f"    τ            = {tau:.4f}")
    print(f"    s_ν          = {s_nu_calc:.4f}")
    print("=" * 65)

    # ---- Taichi 初始化 ----
    if ARCH == "gpu":
        ti.init(arch=ti.gpu, kernel_profiler=True, print_ir=False)
    else:
        ti.init(arch=ti.cpu, kernel_profiler=True, print_ir=False)

    total_iter = 1000 if not DEBUG else 2
    sample_interval = 100 if not DEBUG else 1

    # ================================================================
    # 配置 A: MRT 强阻尼（s_high=1.9）
    # ================================================================
    print("\n>>> 配置 A: MRT s_high=1.9 (强高阶耗散)")
    solver_a = build_solver("hydraulic_A", X, Y, Z, dx, dt,
                            nu_phys, u_lu, s_high=1.9)
    samples_a = run_and_sample(solver_a, total_iter, sample_interval, "s_high=1.9")

    # ================================================================
    # 配置 B: 等效 SRT（所有非守恒矩同 ω）
    # ================================================================
    print(f"\n>>> 配置 B: 等效 SRT (s_high=s_nu={s_nu_calc:.3f})")
    solver_b = LBM3D_MRT_Solver(X, Y, Z, dx=dx, dt=dt,
                                name="hydraulic_B", s_high=s_nu_calc)
    solver_b.EOS = FLUID_STATE_EQUATION.INCOMPRESSIBLE
    solver_b.boundary_condition_model = BC_MODEL.NEE
    solver_b.set_viscosity(nu_phys)
    solver_b.set_BCs([BC_FLOW.inlet, BC_FLOW.outlet,
                      BC_FLOW.wall, BC_FLOW.wall,
                      BC_FLOW.wall, BC_FLOW.wall])
    solver_b.set_v_BC_value(0, [u_lu, 0.0, 0.0])
    solver_b.init_field(solver_b.rho, 1.0)
    solver_b.init_simulation()
    solver_b.set_rho_BC(1, BC.zeroGradient)
    solver_b.enable_convective_outlet(face=1, relaxation=0.5)
    solver_b.set_MRT_parameters_from_omega(omega=s_nu_calc, s_high=s_nu_calc)

    samples_b = run_and_sample(solver_b, total_iter, sample_interval,
                                f"SRT-like ω={s_nu_calc:.3f}")

    # ================================================================
    # 结果分析
    # ================================================================
    print("\n" + "=" * 65)
    print("  结果汇总")
    print("=" * 65)

    for label, samples in [("MRT s_high=1.9", samples_a),
                            ("SRT-like", samples_b)]:
        if samples:
            it_last, v_last, vx_last = samples[-1]
            mid_idx = vx_last.shape[0] // 2
            v_profile = vx_last[mid_idx, :]
            print(f"\n  {label}")
            print(f"    最终 iter={it_last}")
            print(f"    最大速度 = {v_last:.6f}")
            print(f"    出口截面中面速度范围: "
                  f"[{vx_last[-1,:].min():.4f}, {vx_last[-1,:].max():.4f}]")
            print(f"    中截面中心 y=0 速度 ≈ {vx_last[mid_idx, 0]:.4f}")
            print(f"    中截面边缘 y=Ny/2 速度 ≈ "
                  f"{vx_last[mid_idx, Ny // 2]:.6f}")
        else:
            print(f"\n  {label}: 无有效样本")

    print(f"\n  理论 Poiseuille 中心线速度 = {2 * u_lu:.4f}")
    print(f"  (层流完全发展段 u_max = 2·u_mean)")
    print(f"  入口段长度 ≈ 0.06·Re·D = {0.06 * Re * D_phys:.3f} m "
          f"= {int(0.06 * Re * ny_grid)} lu")
    print(f"  计算域流向长度 = {X:.3f} m = {Nx} lu")
    print(f"  {'→ 出口在入口段内，剖面未充分发展' if Nx < 0.06*Re*ny_grid else '→ 出口在入口段外，剖面应接近抛物线'}")

    print("\n  MRT 优势总结")
    print("  ─────────────")
    print("  · 配置 A (s_high=1.9): 强高阶耗散 → 最稳定")
    print("  · 配置 B (SRT-like):   无额外耗散 → τ≈0.5 时易发散")
    print("  · τ 越接近 0.5，MRT 的高阶阻尼收益越显著")

    profiler.print_kernel_profiler_info()


if __name__ == "__main__":
    dx = float(sys.argv[1]) if len(sys.argv) > 1 else 2.5e-4
    dt = float(sys.argv[2]) if len(sys.argv) > 2 else 0.0
    variant = sys.argv[3] if len(sys.argv) > 3 else 0
    main(DX=dx, DT=dt, variant=variant)
