"""
测试用例1：MRT 正交变换矩阵 M 与松弛参数 S 的正确性

覆盖：
- M 矩阵 QR 构建成功且严格正交 (M @ M^T ≈ I)
- set_MRT_parameters 正确分配守恒/体积/剪切/高阶松弛参数
- set_MRT_parameters_from_omega 与 SRT 松弛频率一致
"""

import pytest
import numpy as np
import taichi as ti

ti.init(arch=ti.cpu)

from LBM_MRT.LBM_MRT_3D import LBM3D_MRT_Solver


def test_mrt_matrix_orthogonality():
    """验证 M 矩阵为正交矩阵：M @ M^T 应接近单位阵。"""
    solver = LBM3D_MRT_Solver(X=1.0, Y=1.0, Z=1.0, dx=0.1, dt=0.01,
                              name="test_ortho")
    M = solver.M.to_numpy()
    I_approx = M @ M.T
    err = np.max(np.abs(I_approx - np.eye(19)))
    assert err < 1e-5, f"M 正交性误差 {err:.2e} 超出容限"


def test_mrt_matrix_rank():
    """验证 M 矩阵满秩（秩为19）。"""
    solver = LBM3D_MRT_Solver(X=1.0, Y=1.0, Z=1.0, dx=0.1, dt=0.01,
                              name="test_rank")
    M = solver.M.to_numpy()
    assert np.linalg.matrix_rank(M) == 19, f"M 矩阵秩为 {np.linalg.matrix_rank(M)}，应为 19"


def test_mrt_default_params():
    """默认构造时前4个松弛参数（守恒矩）应为0，其余为 s_high。"""
    solver = LBM3D_MRT_Solver(X=1.0, Y=1.0, Z=1.0, dx=0.1, dt=0.01,
                              name="test_default", s_high=1.5)
    S = solver.S.to_numpy()
    assert np.all(S[0:4] == 0.0), f"守恒矩松弛参数应为0，实际 {S[0:4]}"
    assert np.all(S[4:] == 1.5), f"非守恒矩松弛参数应为1.5"


def test_set_mrt_parameters():
    """set_MRT_parameters 应正确分配各矩的松弛参数。"""
    solver = LBM3D_MRT_Solver(X=1.0, Y=1.0, Z=1.0, dx=0.1, dt=0.01,
                              name="test_set")
    nu = 0.02
    nu_b = 0.03
    solver.set_MRT_parameters(nu=nu, nu_b=nu_b, s_high=1.8)

    S = solver.S.to_numpy()
    s_nu_expected = 1.0 / (3.0 * nu + 0.5)
    s_b_expected = 1.0 / (3.0 * nu_b + 0.5)

    assert S[0] == 0.0 and S[1] == 0.0 and S[2] == 0.0 and S[3] == 0.0
    assert abs(S[4] - s_b_expected) < 1e-7
    assert np.all(np.abs(S[5:10] - s_nu_expected) < 1e-7)
    assert np.all(np.abs(S[10:19] - 1.8) < 1e-7)


def test_set_mrt_parameters_nu_b_default():
    """nu_b 未指定时应等同于 nu。"""
    solver = LBM3D_MRT_Solver(X=1.0, Y=1.0, Z=1.0, dx=0.1, dt=0.01,
                              name="test_nub_default")
    nu = 0.05
    solver.set_MRT_parameters(nu=nu, s_high=1.2)

    S = solver.S.to_numpy()
    s_expected = 1.0 / (3.0 * nu + 0.5)
    assert abs(S[4] - s_expected) < 1e-7


def test_set_mrt_parameters_ranges():
    """剪切黏度松弛参数应在有效范围 (0, 2] 内。"""
    solver = LBM3D_MRT_Solver(X=1.0, Y=1.0, Z=1.0, dx=0.1, dt=0.01,
                              name="test_range")
    for nu in [1e-6, 0.001, 0.01, 0.1, 0.5]:
        solver.set_MRT_parameters(nu=nu)
        S = solver.S.to_numpy()
        assert np.all(S[4:10] > 0), f"nu={nu} 时剪切松弛参数应>0，实际 {S[4:10]}"
        assert np.all(S[4:10] <= 2.0), f"nu={nu} 时剪切松弛参数应<=2，实际 {S[4:10]}"


def test_set_mrt_parameters_from_omega():
    """set_MRT_parameters_from_omega 应正确迁移 SRT 松弛频率。"""
    solver = LBM3D_MRT_Solver(X=1.0, Y=1.0, Z=1.0, dx=0.1, dt=0.01,
                              name="test_omega")
    omega = 0.8
    solver.set_MRT_parameters_from_omega(omega=omega, s_high=1.6)

    S = solver.S.to_numpy()
    assert np.all(S[0:4] == 0.0)
    assert np.all(np.abs(S[4:10] - omega) < 1e-7)
    assert np.all(np.abs(S[10:19] - 1.6) < 1e-7)


def test_field_shapes_after_init():
    """init_simulation 后各物理场形状应与网格匹配。"""
    solver = LBM3D_MRT_Solver(X=0.1, Y=0.1, Z=0.1, dx=0.001, dt=1e-6,
                              name="test_shape")
    solver.set_viscosity(1e-5)
    solver.init_simulation()

    nx, ny, nz = solver.nx, solver.ny, solver.nz
    assert solver.rho.shape == (nx, ny, nz)
    assert solver.v.shape == (nx, ny, nz)
    assert solver.f.shape == (nx, ny, nz)
    assert solver.M.shape == (19, 19)
    assert solver.S.shape == (19,)
