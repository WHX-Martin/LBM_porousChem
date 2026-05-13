"""LBM_MRT_3D module
=====================

基于 D3Q19 速度集的多弛豫时间（MRT）LBM 三维求解器。

通过正交变换矩阵将碰撞过程从速度空间映射到矩空间，
对不同阶矩施加独立的松弛参数，解耦剪切黏度、体积黏度
以及高阶矩耗散，显著提升高雷诺数/复杂几何下的数值稳定性。

该模块继承自 SRT 版本的 ``LBM3DSolver``，除流场碰撞外
的其余部分（边界条件、标量输运、I/O、初始化）完全复用。

典型用法
--------

>>> from LBM_MRT.LBM_MRT_3D import LBM3D_MRT_Solver
>>> solver = LBM3D_MRT_Solver(X=0.1, Y=0.1, Z=0.1, dx=0.001, dt=0.001)
>>> solver.set_viscosity(1e-5)
>>> solver.set_BCs(["inlet", "outlet", "wall", "wall", "wall", "wall"])
>>> solver.init_simulation()
>>> solver.set_MRT_parameters(nu=solver.visco * solver.dt / solver.dx**2)
>>> for _ in range(1000):
>>>     solver.step()

Notes
-----
- ``set_MRT_parameters`` 需要在 ``init_simulation`` 之后调用，
  因为它依赖已初始化的黏度值。
- 高阶矩松弛参数 ``s_high`` 建议范围 1.0~1.95，默认 1.5。
  遇到数值振荡时可适当增大。
"""

import taichi as ti
import numpy as np

from LBM.LBM3D._core import LBM3D_BASE
from LBM.LBM3D._io import LBM3D_INPUT, LBM3D_OUTPUT
from LBM.LBM3D._initialize import LBM3D_INITIALIZATION
from LBM.LBM3D._boundary import LBM3D_BOUNDARY
from LBM.LBM3D._info import LBM3D_INFO
from LBM.util.flag import *

from ._mrt import LBM3D_MRT_EVOLUTION


@ti.data_oriented
class LBM3D_MRT_Solver(LBM3D_MRT_EVOLUTION, LBM3D_BOUNDARY,
                        LBM3D_INPUT, LBM3D_OUTPUT,
                        LBM3D_INITIALIZATION, LBM3D_INFO,
                        LBM3D_BASE):
    """三维 MRT-LBM 求解器组合类。

    汇集 MRT 演化模块、边界条件、输入/输出与初始化功能，
    提供统一的 3D MRT-LBM 使用入口。

    典型流程
    --------
    1. 构造求解器（配置网格与功能开关）
    2. 初始化物理场与边界条件
    3. 配置 MRT 松弛参数
    4. 时间步推进与周期性导出
    """

    def __init__(self, X, Y, Z, dx=0.001, dt=0.001,
                 name="default_LBM_MRT",
                 isThermal=False, isChemical=False,
                 isPoro=False, isRadiation=False,
                 s_high=1.5):
        """构造三维 MRT-LBM 求解器。

        Parameters
        ----------
        X, Y, Z : int | list | numpy.ndarray
            网格轴定义。传入整数时生成等距网格，传入数组时按给定坐标构造。
        dx : float, default 0.001
            空间步长（物理单位）。
        dt : float, default 0.001
            时间步长（物理单位）。
        name : str, default "default_LBM_MRT"
            求解器名称，用于输出文件命名。
        isThermal : bool, default False
            是否启用温度/热传导模块。
        isChemical : bool, default False
            是否启用化学反应/物种输运模块。
        isPoro : bool, default False
            是否启用多孔介质阻力模型。
        isRadiation : bool, default False
            是否启用辐射模型。
        s_high : float, default 1.5
            高阶矩（k >= 10）的初始松弛参数，范围推荐 1.0~1.95。
        """
        super().__init__(X, Y, Z, dx, dt, name,
                         isThermal, isChemical, isPoro, isRadiation,
                         s_high=s_high)

    def set_MRT_parameters_from_omega(self, omega, s_high=None):
        """从 SRT 的松弛频率 ω = 1/τ 直接设置 MRT 参数。

        适用于从已有 SRT 模拟平滑迁移到 MRT 的场景。

        Parameters
        ----------
        omega : float
            SRT 的松弛频率（= 1/tau）。
        s_high : float, optional
            高阶矩松弛参数。未提供时沿用已有的 ``s_high``。
        """
        if s_high is not None:
            self.s_high = s_high

        S_np = np.ones(19, dtype=np.float32) * self.s_high
        S_np[0:4] = 0.0
        S_np[4:10] = omega
        self.S.from_numpy(S_np.astype(np.float32))

    def __str__(self):
        return (f"LBM3D_MRT_Solver: {self.name}, "
                f"Size: {self.nx} x {self.ny} x {self.nz}, "
                f"dx: {self.dx}, dt: {self.dt}, "
                f"Thermal: {self.TEMPERATURE}, Chemical: {self.CHEMISTRY}, "
                f"Poro: {self.PORO}, Radiation: {self.RADIATION}, "
                f"s_high: {self.s_high}")

    def __repr__(self):
        return self.__str__()
