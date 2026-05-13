"""
示例2：MRT 稳定性与参数调优演示

本示例展示 MRT 的核心优势——通过独立调节高阶矩松弛参数
``s_high`` 来控制数值稳定性，同时保持剪切黏度不变。

模拟一个三维管道台阶流（backward-facing step），在较高流速
条件下对比三种 MRT 配置：

1. ``s_high = 1.5`` — 默认高阶耗散
2. ``s_high = 1.9`` — 强高阶耗散（更稳定）
3. ``s_high = s_nu`` — 等效 SRT（所有非守恒矩同一 ω，低稳定性）

同时演示 ``set_MRT_parameters_from_omega`` 从 SRT τ 迁移。

用法
----
    python src/LBM_MRT/LBM_MRT_3D/example/mrt_stability_demo.py

    python src/LBM_MRT/LBM_MRT_3D/example/mrt_stability_demo.py 0.5 0.5

    $env:DEBUG="true"
    python src/LBM_MRT/LBM_MRT_3D/example/mrt_stability_demo.py
"""

import time
import taichi as ti
import taichi.profiler as profiler
import os
import sys
import numpy as np

from LBM_MRT.LBM_MRT_3D import LBM3D_MRT_Solver
from LBM.util.flag import *


def build_solver(name, X, Y, Z, dx, dt, s_high, U_inlet, nu):
    """创建并初始化一个 MRT 求解器。

    Parameters
    ----------
    name : str
    X, Y, Z : int
    dx, dt : float
    s_high : float
    U_inlet : float
    nu : float
    Returns
    -------
    LBM3D_MRT_Solver
    """
    solver = LBM3D_MRT_Solver(X, Y, Z, dx=dx, dt=dt,
                              name=name, s_high=s_high)
    solver.boundary_condition_model = BC_MODEL.NEE
    solver.EOS = FLUID_STATE_EQUATION.IDEAL_GAS
    solver.set_viscosity(nu)

    solver.set_BCs([BC_FLOW.inlet, BC_FLOW.outlet,
                    BC_FLOW.wall, BC_FLOW.wall,
                    BC_FLOW.wall, BC_FLOW.wall])
    solver.set_v_BC_value(0, [U_inlet, 0.0, 0.0])

    solver.init_field(solver.rho, 1.0)
    solver.init_simulation()

    nu_lu = nu * dt / dx**2
    solver.set_MRT_parameters(nu=nu_lu, s_high=s_high)

    return solver


def run_solver(solver, total_iter, name_prefix=""):
    """推进时间步并收集最大速度历史。

    Returns
    -------
    list[float]
        每 print_interval 步的最大 |v|。
    """
    max_v_history = []
    print_interval = 20
    for iter in range(total_iter + 1):
        if iter % print_interval == 0:
            max_v = solver.get_max_v()
            max_v_history.append(max_v)
            if np.isfinite(max_v):
                print(f"  [{name_prefix}] iter={iter:4d}  max|v|={max_v:.6f}")
            else:
                print(f"  [{name_prefix}] iter={iter:4d}  DIVERGED")
                break
        solver.step()
    return max_v_history


def main(DX, DT, variant):
    DEBUG = os.getenv("DEBUG", "False").lower() == "true"
    ARCH = os.getenv("ARCH", "cpu").lower()

    time_init = time.time()

    # ---- 计算域与物理参数 ----
    X = 300
    Y = 60
    Z = 60
    U_inlet = 0.05
    nu = 0.005

    if ARCH == "gpu":
        ti.init(arch=ti.gpu, kernel_profiler=True, print_ir=False)
    else:
        ti.init(arch=ti.cpu, kernel_profiler=True, print_ir=False)

    total_iter = 300 if not DEBUG else 2

    print("=" * 60)
    print("MRT 稳定性演示")
    print(f"  计算域: {X} × {Y} × {Z}")
    print(f"  dx={DX}, dt={DT}")
    print(f"  U_inlet={U_inlet}, nu={nu}")
    nu_lu = nu * DT / DX**2
    tau = 3.0 * nu_lu + 0.5
    print(f"  nu_LU={nu_lu:.6f}, tau={tau:.4f}, s_nu={1.0 / tau:.4f}")
    if DEBUG:
        print("  *** DEBUG 模式：仅推进 2 步 ***")
    print("=" * 60)

    # ============================================================
    # 配置 1: MRT 默认参数 s_high=1.5
    # ============================================================
    print("\n>>> 配置 1: MRT 默认 s_high=1.5")
    solver1 = build_solver("mrt_default", X, Y, Z, DX, DT, 1.5, U_inlet, nu)
    run_solver(solver1, total_iter, "s_high=1.5")

    # ============================================================
    # 配置 2: MRT 强高阶耗散 s_high=1.9
    # ============================================================
    print("\n>>> 配置 2: MRT 强高阶耗散 s_high=1.9")
    solver2 = build_solver("mrt_high", X, Y, Z, DX, DT, 1.9, U_inlet, nu)
    run_solver(solver2, total_iter, "s_high=1.9")

    # ============================================================
    # 配置 3: 等效 SRT（所有非守恒矩同 ω）— 迁移演示
    # ============================================================
    print("\n>>> 配置 3: 等效 SRT（set_MRT_parameters_from_omega）")
    solver3 = LBM3D_MRT_Solver(X, Y, Z, dx=DX, dt=DT,
                               name="mrt_srt_like", s_high=1.5)
    solver3.boundary_condition_model = BC_MODEL.NEE
    solver3.EOS = FLUID_STATE_EQUATION.IDEAL_GAS
    solver3.set_viscosity(nu)
    solver3.set_BCs([BC_FLOW.inlet, BC_FLOW.outlet,
                     BC_FLOW.wall, BC_FLOW.wall,
                     BC_FLOW.wall, BC_FLOW.wall])
    solver3.set_v_BC_value(0, [U_inlet, 0.0, 0.0])
    solver3.init_field(solver3.rho, 1.0)
    solver3.init_simulation()

    omega = 1.0 / tau
    solver3.set_MRT_parameters_from_omega(omega=omega, s_high=omega)
    print(f"  omega=1/tau={omega:.4f} → 所有非守恒矩 s_k={omega:.4f}")

    run_solver(solver3, total_iter, "SRT-like")

    # ============================================================
    # 汇总
    # ============================================================
    print("\n" + "=" * 60)
    print("总结")
    print(f"  配置1 (s_high=1.5): 默认，适度耗散高频噪声")
    print(f"  配置2 (s_high=1.9): 强耗散，最高稳定性")
    print(f"  配置3 (SRT-like):   等效于单松弛，无额外耗散")
    print("=" * 60)

    profiler.print_kernel_profiler_info()


if __name__ == "__main__":
    dx = float(sys.argv[1]) if len(sys.argv) > 1 else 1.0
    dt = float(sys.argv[2]) if len(sys.argv) > 2 else 1.0
    variant = sys.argv[3] if len(sys.argv) > 3 else 0
    main(DX=dx, DT=dt, variant=variant)
