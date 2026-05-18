"""
3D 颗粒沉降 DPM 示例 — 基于 MRT-LBM 求解器

本示例演示用 D3Q19-MRT 求解器驱动 DPM（离散颗粒模型）的三维沉降过程。
多粒径颗粒在静止流体中受重力作用沉降，展示差异沉降行为。

物理场景
--------
- 计算域：20mm × 20mm × 40mm（3D）
- 流体：20°C 水（rho=998 kg/m³, mu=1.002e-3 Pa·s）
- 颗粒：砂粒（rho_p=2650 kg/m³），粒径 50–200 μm
- 重力：9.81 m/s²，沿 -z 方向
- 壁面：反弹（restitution=0.3）

预期行为
--------
- 颗粒按粒径大小以不同速率沉降
- 小颗粒悬浮时间更长
- 随时间发展出现垂直方向的按粒径分层

用法
----
    # 默认参数
    python src/LBM_MRT/LBM_MRT_3D/example/dpm_settling_3d_mrt.py

    # 自定义网格与时间步长
    python src/LBM_MRT/LBM_MRT_3D/example/dpm_settling_3d_mrt.py 5e-4 2e-5
"""

import time
import sys
import os
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(__file__)))))

import taichi as ti
import pyvista as pv
from LBM_MRT.LBM_MRT_3D import LBM3D_MRT_Solver
from DPM.DPM3D import DPM3D
from LBM.util.flag import *


def create_mrt_settling_simulation(DX=5e-4, DT=2e-5):
    """创建基于 MRT 求解器的 3D 沉降模拟。

    Parameters
    ----------
    DX : float
        空间步长（m）。
    DT : float
        时间步长（s）。

    Returns
    -------
    lbm : LBM3D_MRT_Solver
        MRT-LBM 求解器。
    dpm : DPM3D
        离散颗粒模型。
    """
    X = 0.02   # 20 mm
    Y = 0.02   # 20 mm
    Z = 0.04   # 40 mm

    # ---- 初始化 MRT 求解器 ----
    lbm = LBM3D_MRT_Solver(X, Y, Z, dx=DX, dt=DT,
                           name="dpm_settling_3d_mrt",
                           s_high=1.5)
    lbm.boundary_condition_model = BC_MODEL.NEE

    # 设置物理黏度
    nu = 1.002e-3 / 998  # ~1.004e-6 m²/s
    lbm.set_viscosity(nu)

    # ---- 边界条件 ----
    # lbm.set_BCs([BC_FLOW.wall, BC_FLOW.wall,
    #              BC_FLOW.wall, BC_FLOW.wall,
    #              BC_FLOW.outlet, BC_FLOW.inlet]) # 顶部为inlet，底部为 outlet
    lbm.set_v_BCs_value([[0, 0, 0], [0, 0, 0],
                         [0, 0, 0], [0, 0, 0],
                         [0, 0, 0], [0, 0, 0]])
    lbm.set_rho_BCs_value([1.0, 1.0, 1.0, 1.0, 1.0, 1.0])

    # ---- 初始化场 ----
    lbm.init_field(lbm.rho, 1.0)
    lbm.init_simulation()

    # ---- 配置 MRT 松弛参数 ----
    nu_lu = nu * DT / DX**2
    lbm.set_MRT_parameters(nu=nu_lu, s_high=1.5)

    print(f"nu_LU = {nu_lu:.6f}")
    print(f"tau = {3.0 * nu_lu + 0.5:.4f}")
    print(lbm)

    # ---- 配置 VTK 可视化输出路径 ----
    vtk_dir = os.path.join(os.path.dirname(__file__), "dpm_settling_3d_mrt")
    os.makedirs(vtk_dir, exist_ok=True)
    lbm.set_vtk_path(vtk_dir)
    print(f"VTK 输出目录: {vtk_dir}")

    # ---- 初始化 DPM ----
    dpm = DPM3D(lbm, max_particles=500)
    dpm.set_fluid_density(998)          # 水密度 kg/m³
    dpm.set_fluid_viscosity(1.002e-3)   # 水动力黏度 Pa·s
    dpm.set_gravity(0, 0, -9.81)        # 重力沿 -z
    dpm.set_wall_bc(0)                  # 反弹边界
    dpm.set_restitution(0.3)            # 恢复系数

    return lbm, dpm, vtk_dir


def inject_particles_multi_size(dpm: DPM3D, n_per_size=30):
    """注入多种粒径的颗粒。

    Parameters
    ----------
    dpm : DPM3D
        离散颗粒模型。
    n_per_size : int
        每种粒径的颗粒数。
    """
    sizes = [50e-6, 100e-6, 150e-6, 200e-6]  # 粒径 50-200 μm

    for d_p in sizes:
        dpm.inject_random(
            n=n_per_size,
            x_range=[0.005, 0.015],    # x: 5–15 mm
            y_range=[0.005, 0.015],    # y: 5–15 mm
            z_range=[0.030, 0.038],    # z: 30–38 mm（靠近顶部）
            vel_mean=[0.0, 0.0, 0.0],
            vel_std=0.001,
            diameter=d_p,
            density=2650,               # 砂粒密度 kg/m³
            diameter_std=d_p * 0.1      # 10% 粒径分布宽度
        )

    print(f"已注入 {dpm.get_n_active()} 颗粒")


def compute_terminal_velocity(d_p, rho_p, rho_f, mu_f, g=9.81):
    """计算球形颗粒在静止流体中的终端沉降速度。

    Parameters
    ----------
    d_p : float
        颗粒直径（m）。
    rho_p : float
        颗粒密度（kg/m³）。
    rho_f : float
        流体密度（kg/m³）。
    mu_f : float
        流体动力黏度（Pa·s）。
    g : float
        重力加速度（m/s²）。

    Returns
    -------
    v_terminal : float
        终端沉降速度（m/s）。
    """
    # Stokes 沉降速度（初步估计）
    tau_p = rho_p * d_p**2 / (18 * mu_f)
    v_terminal = tau_p * g * (1 - rho_f / rho_p)

    # 若颗粒雷诺数 > 1，使用过渡区曳力修正
    Re_p = rho_f * d_p * v_terminal / mu_f
    if Re_p > 1:
        C_D = 24 / Re_p * (1 + 0.15 * Re_p**0.687)
        v_terminal = np.sqrt(4 * (rho_p - rho_f) * g * d_p / (3 * rho_f * C_D))

    return v_terminal


def export_particles_vtp(positions, velocities, diameters, densities,
                         filename, time_value=0.0):
    """将颗粒数据导出为 VTK PolyData (.vtp) 文件。

    Parameters
    ----------
    positions : np.ndarray
        颗粒位置 (n, 3)，物理单位 m。
    velocities : np.ndarray
        颗粒速度 (n, 3)，物理单位 m/s。
    diameters : np.ndarray
        颗粒直径 (n,)，物理单位 m。
    densities : np.ndarray
        颗粒密度 (n,)，kg/m³。
    filename : str
        输出 .vtp 文件路径。
    time_value : float
        当前物理时间（s），写入 field data。
    """
    n = len(positions)
    if n == 0:
        return

    # 用球体半径缩放因子表示颗粒（在 ParaView 中用 Glyph 渲染）
    radii = diameters / 2.0
    speeds = np.linalg.norm(velocities, axis=1)

    pdata = pv.PolyData(positions)
    pdata["radius"] = radii
    pdata["diameter"] = diameters
    pdata["density"] = densities
    pdata["velocity"] = velocities
    pdata["speed"] = speeds
    pdata.field_data["TimeValue"] = [time_value]

    pdata.save(filename)


class ParticlePVDWriter:
    """颗粒时间序列 PVD 文件写入器。

    生成 .pvd 文件，将多个 .vtp 快照串联为时间序列，
    可在 ParaView 中以动画方式查看。
    """

    def __init__(self, pvd_path):
        """初始化 PVD 写入器。

        Parameters
        ----------
        pvd_path : str
            .pvd 文件的完整输出路径。
        """
        self.pvd_path = pvd_path
        self.datasets = []

    def add_vtp(self, time_value, vtp_filename):
        """添加一个 .vtp 快照。

        Parameters
        ----------
        time_value : float
            当前物理时间（s）。
        vtp_filename : str
            .vtp 文件名（相对于 .pvd 文件所在目录）。
        """
        self.datasets.append((time_value, vtp_filename))

    def write(self):
        """将累积的快照写入 .pvd XML 文件。"""
        if not self.datasets:
            return
        with open(self.pvd_path, 'w', encoding='utf-8') as f:
            f.write('<?xml version="1.0"?>\n')
            f.write('<VTKFile type="Collection" version="0.1" '
                    'byte_order="LittleEndian">\n')
            f.write('  <Collection>\n')
            for t, fn in self.datasets:
                f.write(f'    <DataSet timestep="{t}" part="0" file="{fn}"/>\n')
            f.write('  </Collection>\n')
            f.write('</VTKFile>\n')


def run_simulation(lbm: LBM3D_MRT_Solver, dpm: DPM3D,
                   vtk_dir: str,
                   n_steps=3000, save_interval=300):
    """运行 DPM 沉降模拟并导出可视化结果。

    每 ``save_interval`` 步导出：
    - 流体场 .vts 文件（速度、密度）
    - 颗粒 .vtp 文件（位置、速度、粒径、密度）

    Parameters
    ----------
    lbm : LBM3D_MRT_Solver
        MRT-LBM 求解器。
    dpm : DPM3D
        离散颗粒模型。
    vtk_dir : str
        VTK 输出目录。
    n_steps : int
        总时间步数。
    save_interval : int
        结果保存间隔（步）。

    Returns
    -------
    results : list[dict]
        各快照的颗粒数据列表。
    """
    results = []
    time_init = time.time()

    # 初始化颗粒 PVD 写入器
    pvd_writer = ParticlePVDWriter(
        os.path.join(vtk_dir, "particles.pvd")
    )

    for step in range(n_steps):
        lbm.step()
        dpm.step()

        if step > 0 and step % save_interval == 0:
            # ---- 导出流体场 .vts ----
            lbm.export_VTK_pyvista()

            # ---- 导出颗粒 .vtp ----
            data = dpm.get_particle_data()
            n_active = dpm.get_n_active()

            if n_active > 0:
                vtp_name = f"particles_{step:06d}.vtp"
                vtp_path = os.path.join(vtk_dir, vtp_name)
                export_particles_vtp(
                    data['position'], data['velocity'],
                    data['diameter'], data['density'],
                    vtp_path, time_value=step * lbm.dt
                )
                pvd_writer.add_vtp(step * lbm.dt, vtp_name)

            results.append({
                'step': step,
                'n_active': n_active,
                'positions': data['position'].copy(),
                'velocities': data['velocity'].copy(),
                'diameters': data['diameter'].copy()
            })

            elap = time.time() - time_init
            print(f"Step {step:5d}: {n_active} active particles  "
                  f"elapsed={elap:.0f}s  "
                  f"→ exported .vts + .vtp", flush=True)

    # 写入颗粒 .pvd 文件
    pvd_writer.write()
    print(f"\n颗粒 PVD 已写入: {pvd_writer.pvd_path}")

    return results


def analyze_results(results):
    """分析模拟结果并输出理论对比。

    Parameters
    ----------
    results : list[dict]
        模拟结果快照列表。
    """
    print("\n" + "=" * 50)
    print("结果分析")
    print("-" * 50)

    sizes = [50e-6, 100e-6, 150e-6, 200e-6]
    rho_f = 998
    mu_f = 1.002e-3
    rho_p = 2650

    print("理论终端沉降速度：")
    for d_p in sizes:
        v_term = compute_terminal_velocity(d_p, rho_p, rho_f, mu_f)
        Re_p = rho_f * d_p * v_term / mu_f
        print(f"  d_p = {d_p*1e6:3.0f} μm: "
              f"v_t = {v_term*1000:.3f} mm/s, "
              f"Re_p = {Re_p:.3f}")

    # 输出最后快照的颗粒统计
    final = results[-1]
    positions = final['positions']
    if len(positions) > 0:
        z_positions = positions[:, 2]
        print(f"\n最终快照 (step={final['step']}):")
        print(f"  活跃颗粒数: {final['n_active']}")
        print(f"  颗粒 z 范围: [{z_positions.min()*1000:.1f}, "
              f"{z_positions.max()*1000:.1f}] mm")
        print(f"  颗粒 z 均值: {z_positions.mean()*1000:.1f} mm")


def main(DX=5e-4, DT=2e-5):
    """主函数。

    Parameters
    ----------
    DX : float
        空间步长（m）。
    DT : float
        时间步长（s）。
    """
    ti.init(arch=ti.cpu)

    print("3D 颗粒沉降模拟 — MRT-LBM + DPM")
    print("=" * 50)

    lbm, dpm, vtk_dir = create_mrt_settling_simulation(DX, DT)
    print(f"计算域: {lbm.nx} × {lbm.ny} × {lbm.nz} 网格")
    print(f"网格间距: {lbm.dx:.2e} m")
    print(f"时间步长: {lbm.dt:.2e} s")

    # 注入颗粒
    inject_particles_multi_size(dpm, n_per_size=30)

    # 运行模拟
    results = run_simulation(lbm, dpm, vtk_dir, n_steps=3000, save_interval=300)

    # 分析结果
    analyze_results(results)

    print(f"\n模拟完成！共 {len(results)} 个快照")
    print(f"最终活跃颗粒数: {dpm.get_n_active()}")
    print(f"\n可视化文件位于: {vtk_dir}")
    print(f"  - 流体场: {lbm.name}_*.vts + {lbm.name}.pvd")
    print(f"  - 颗粒:   particles_*.vtp + particles.pvd")
    print(f"  用 ParaView 打开 .pvd 文件即可查看时变结果。")


if __name__ == "__main__":
    dx = float(sys.argv[1]) if len(sys.argv) > 1 else 5e-4
    dt = float(sys.argv[2]) if len(sys.argv) > 2 else 2e-5
    main(DX=dx, DT=dt)
