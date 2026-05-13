"""
测试用例2：MRT 碰撞与 SRT (BGK) 碰撞的一致性验证

核心原理：
  当 MRT 的所有非守恒矩使用相同的松弛参数 ω 时，由于 M 是正交矩阵
  且守恒矩满足 m_k = m_eq_k，MRT 碰撞退化为 SRT (BGK) 碰撞：
    f_post = M^T [ m - ω·(m - m_eq) ] = f - ω·(f - f_eq)

覆盖：
- 均匀 ω 下 MRT 与 SRT 单步结果一致
- init_simulation + step 完整流程可运行
- 基本宏观量守恒（无源项时质量守恒）
"""

import pytest
import numpy as np
import taichi as ti

ti.init(arch=ti.cpu)

from LBM.LBM3D import LBM3DSolver
from LBM_MRT.LBM_MRT_3D import LBM3D_MRT_Solver


def _build_srt_solver():
    """构建一个最小 SRT 求解器（用 inlet/outlet 避免全周期边界退化）。"""
    solver = LBM3DSolver(X=0.004, Y=0.004, Z=0.004, dx=0.001,
                         dt=1e-6, name="srt_test")
    solver.set_BC(0, "inlet")
    solver.set_BC(1, "outlet")
    solver.set_v_BC_value(0, [0.01, 0.0, 0.0])
    solver.set_viscosity(1e-5)
    solver.init_simulation()
    return solver


def _build_mrt_solver(s_high=None):
    """构建一个最小 MRT 求解器，配置与 SRT 一致。"""
    solver = LBM3D_MRT_Solver(X=0.004, Y=0.004, Z=0.004, dx=0.001,
                               dt=1e-6, name="mrt_test",
                               s_high=1.5 if s_high is None else s_high)
    solver.set_BC(0, "inlet")
    solver.set_BC(1, "outlet")
    solver.set_v_BC_value(0, [0.01, 0.0, 0.0])
    solver.set_viscosity(1e-5)
    solver.init_simulation()
    return solver


def test_mrt_vs_srt_uniform_omega_single_step():
    """均匀 ω 下 MRT 单步结果应与 SRT 一致。

    将 MRT 的所有非守恒矩松弛参数统一设为 tau 对应的 ω，
    此时 MRT 碰撞数学上等价于 BGK 碰撞（因 M 正交且守恒矩相等）。
    """
    srt = _build_srt_solver()
    mrt = _build_mrt_solver()

    nu_lu = srt.visco * srt.dt / srt.dx**2
    tau = 3.0 * nu_lu + 0.5
    omega = 1.0 / tau

    mrt.set_MRT_parameters(nu=nu_lu)
    S = mrt.S.to_numpy()
    S[4:] = omega
    mrt.S.from_numpy(S.astype(np.float32))

    srt.step()
    mrt.step()

    rho_srt = srt.rho.to_numpy()
    rho_mrt = mrt.rho.to_numpy()
    v_srt = srt.v.to_numpy()
    v_mrt = mrt.v.to_numpy()

    rho_diff = np.max(np.abs(rho_srt - rho_mrt))
    v_diff = np.max(np.abs(v_srt - v_mrt))

    assert rho_diff < 1e-5, f"rho 最大差异 {rho_diff:.2e}"
    assert v_diff < 1e-5, f"v 最大差异 {v_diff:.2e}"


def test_mrt_mass_conservation():
    """无源项周期边界下，总质量应守恒。"""
    solver = LBM3D_MRT_Solver(X=0.005, Y=0.005, Z=0.005, dx=0.001,
                               dt=1e-6, name="mass_test")
    solver.set_viscosity(1e-5)
    solver.init_simulation()
    solver.set_MRT_parameters(nu=solver.visco * solver.dt / solver.dx**2)

    rho0 = np.sum(solver.rho.to_numpy())
    for _ in range(5):
        solver.step()
    rho1 = np.sum(solver.rho.to_numpy())

    assert abs(rho1 - rho0) / rho0 < 1e-6, (
        f"质量不守恒：初始 {rho0:.6f}，5步后 {rho1:.6f}"
    )


def test_mrt_multi_step_stable():
    """50 步内速度不应发散，验证 MRT 稳定性。"""
    solver = LBM3D_MRT_Solver(X=0.005, Y=0.005, Z=0.005, dx=0.001,
                               dt=1e-6, name="stab_test")
    solver.set_viscosity(1e-5)
    solver.set_BC(0, "inlet")
    solver.set_BC(1, "outlet")
    solver.set_v_BC_value(0, [0.01, 0.0, 0.0])
    solver.init_simulation()
    solver.set_MRT_parameters(nu=solver.visco * solver.dt / solver.dx**2)

    max_v = solver.get_max_v()
    assert np.isfinite(max_v), f"初始速度异常: {max_v}"

    for _ in range(50):
        solver.step()

    max_v = solver.get_max_v()
    assert np.isfinite(max_v), f"50步后速度非有限: {max_v}"
    assert max_v < 1.0, f"50步后速度过大({max_v:.3f})，可能发散"


def test_mrt_solver_string_representation():
    """__str__ 和 __repr__ 应包含关键信息。"""
    solver = LBM3D_MRT_Solver(X=0.1, Y=0.1, Z=0.1, dx=0.001, dt=0.001,
                              name="repr_test", s_high=1.7)
    s = str(solver)
    assert "LBM3D_MRT_Solver" in s
    assert "repr_test" in s
    assert "s_high: 1.7" in s
    assert repr(solver) == s
