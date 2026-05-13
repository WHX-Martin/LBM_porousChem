"""
示例1：三维 Poiseuille 管道流 — MRT 基本用法

本示例演示用 D3Q19-MRT 求解三维压力驱动管道流。
模拟域为 ``X × Y × Z`` 的长直管道，y/z 方向无滑移壁面，
x 方向入口施加固定速度，出口使用对流边界条件消除反射。

.. note::

   **出口反弹问题与对策**

   标准 NEE 出口（``bc_v=zeroGradient`` + ``bc_rho=fixedValue``）在
   可压缩 LBM 中会导致压力波反射。根因在于：

   1. 出口密度被固定为 ``rho_BC``（默认 1.0），而可压缩模型中
      ``p = ρ·c_s² = ρ/3``，固定密度等价于固定压力。
   2. 当流动离开域时，压力波撞上"刚性"密度边界，无法逃逸，
      导致非物理的速度振荡和反射。

   **两种改进策略**：

   - **快速修复**：将出口 ``bc_rho`` 改为 ``zeroGradient``，
     密度/压力可自由对流离开域，NEE 出口副作用大幅减小。
   - **对流出口（本示例采用）**：在 NEE 后叠加一步
     ``φ_b ← φ_b + α·(φ_i − φ_b)`` 松弛，模拟
     ``∂φ/∂t + U_c·∂φ/∂n = 0`` 的对流条件，
     通过 ``solver.enable_convective_outlet(face=1, relaxation=0.5)`` 启用。

计算结果按 ``export_interval`` 步导出 pyvista .vts 文件，
可在 ParaView 中打开 ``example/poiseuille_3d_mrt.pvd`` 查看
时变速度场与密度场。

用法
----
    # 默认参数（dx=1, dt=1）
    python src/LBM_MRT/LBM_MRT_3D/example/poiseuille_3d_mrt.py

    # 自定义网格与时间步长
    python src/LBM_MRT/LBM_MRT_3D/example/poiseuille_3d_mrt.py 0.5 0.5

    # Debug 模式（仅算 2 步）
    $env:DEBUG="true"
    python src/LBM_MRT/LBM_MRT_3D/example/poiseuille_3d_mrt.py
"""

import time
import taichi as ti
import taichi.profiler as profiler
import os
import sys
import numpy as np

from LBM_MRT.LBM_MRT_3D import LBM3D_MRT_Solver
from LBM.util.flag import *


def main(DX, DT, variant):
    DEBUG = os.getenv("DEBUG", "False").lower() == "true"
    ARCH = os.getenv("ARCH", "cpu").lower()

    time_init = time.time()
    time_now = time.time()
    time_pre = time.time()

    # ---- 计算域与物理参数 ----
    X = 200
    Y = 60
    Z = 60
    U_inlet = 0.02
    nu = 0.02

    name = f"poiseuille_3d_mrt"

    # ---- 初始化 Taichi ----
    if ARCH == "gpu":
        ti.init(arch=ti.gpu, kernel_profiler=True, print_ir=False)
    else:
        ti.init(arch=ti.cpu, kernel_profiler=True, print_ir=False)

    # ---- 初始化 MRT 求解器 ----
    solver = LBM3D_MRT_Solver(X, Y, Z, dx=DX, dt=DT,
                              name=name, s_high=1.5)
    solver.boundary_condition_model = BC_MODEL.NEE
    solver.EOS = FLUID_STATE_EQUATION.INCOMPRESSIBLE
    solver.set_viscosity(nu)

    # ---- 边界条件 ----
    solver.set_BCs([BC_FLOW.inlet, BC_FLOW.outlet,
                    BC_FLOW.wall, BC_FLOW.wall,
                    BC_FLOW.wall, BC_FLOW.wall])
    solver.set_v_BCs_value([[U_inlet, 0, 0], [0, 0, 0],
                            [0, 0, 0], [0, 0, 0],
                            [0, 0, 0], [0, 0, 0]])
    solver.set_rho_BCs_value([1.0, 1.0, 1.0, 1.0, 1.0, 1.0])

    # ---- 初始化场 ----
    solver.init_field(solver.rho, 1.0)

    solver.init_simulation()

    # ---- 出口反弹修复 ----
    # 1) 将出口密度 BC 从 fixedValue 改为 zeroGradient，
    #    消除固定密度（等价于固定压力）造成的波反射。
    # solver.set_rho_BC(1, BC.zeroGradient)
    # 2) 启用对流出口：在 NEE 基础上叠加对流松弛，
    #    φ_b ← φ_b + α·(φ_i − φ_b)，使边界量随流动向下游迁移。
    # solver.enable_convective_outlet(face=1, relaxation=0.5)
    # print("对流出口已启用 (face=1, α=0.5)")

    # ---- 配置 VTK 可视化输出 ----
    vtk_dir = os.path.join(os.path.dirname(__file__), "poiseuille_3d_mrt")
    os.makedirs(vtk_dir, exist_ok=True)
    solver.set_vtk_path(vtk_dir)

    # ---- 配置 MRT 松弛参数 ----
    nu_lu = nu * DT / DX**2
    solver.set_MRT_parameters(nu=nu_lu, s_high=1.5)

    print(f"nu_LU = {nu_lu:.6f}")
    print(f"tau = {3.0 * nu_lu + 0.5:.4f}")
    print(solver)
    solver.log_info()

    # ---- 时间步推进 ----
    total_iteration = 2000 if not DEBUG else 2
    export_interval = 200
    print_interval = 50 if not DEBUG else 1

    for iter in range(int(total_iteration / DT) + 1):
        if iter == 1:
            print("init, compile and execute once time:", time.time() - time_init)

        if iter % int(print_interval / DT) == 0:
            time_pre = time_now
            time_now = time.time()
            diff_time = int(time_now - time_pre)
            elap_time = int(time_now - time_init)
            m_diff, s_diff = divmod(diff_time, 60)
            h_diff, m_diff = divmod(m_diff, 60)
            m_elap, s_elap = divmod(elap_time, 60)
            h_elap, m_elap = divmod(m_elap, 60)
            max_v = solver.get_max_v()
            print(f"[{name}] iter={iter:5d}  "
                  f"max|v|={max_v:.6f}  "
                  f"elapsed={h_elap:02d}h{m_elap:02d}m{s_elap:02d}s  "
                  f"step={h_diff:02d}h{m_diff:02d}m{s_diff:02d}s",
                  flush=True)

        if iter > 0 and iter % int(export_interval / DT) == 0:
            solver.export_VTK_pyvista()
            print(f"  -> exported .vts to {vtk_dir}", flush=True)

        solver.step()

    # ---- 输出中心线速度剖面（验证用）----
    nx, ny, nz = solver.nx, solver.ny, solver.nz
    v_field = solver.v.to_numpy()
    v_centerline = v_field[:, ny // 2, nz // 2, 0]
    y_mid = np.arange(ny)
    v_profile = v_field[nx // 2, :, nz // 2, 0]

    print(f"\n中心线速度范围: [{v_centerline.min():.6f}, {v_centerline.max():.6f}]")
    print(f"出口截面最大速度: {v_field[-1, :, :, 0].max():.6f}")
    print(f"出口截面平均速度: {v_field[-1, :, :, 0].mean():.6f}")

    profiler.print_kernel_profiler_info()


if __name__ == "__main__":
    dx = float(sys.argv[1]) if len(sys.argv) > 1 else 1.0
    dt = float(sys.argv[2]) if len(sys.argv) > 2 else 1.0
    variant = sys.argv[3] if len(sys.argv) > 3 else 0
    main(DX=dx, DT=dt, variant=variant)
