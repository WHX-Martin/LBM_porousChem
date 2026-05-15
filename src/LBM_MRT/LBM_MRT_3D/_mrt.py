import taichi as ti
import numpy as np
from LBM.LBM3D._core import LBM3D_BASE
from LBM.LBM3D._evolution import LBM3D_EVOLUTION
from LBM.util.flag import *


@ti.data_oriented
class LBM3D_MRT_EVOLUTION(LBM3D_EVOLUTION):
    """MRT 碰撞演化模块。

    继承自 SRT 的 ``LBM3D_EVOLUTION``，将 BGK 碰撞替换为多弛豫时间（MRT）碰撞。
    变换矩阵 M 与松弛参数 S 在初始化时构建并存储为 Taichi field，
    供 kernel 内 ``collide_mrt`` 使用。

    Notes
    -----
    - 流步（AA pattern）完全复用 SRT 的实现。
    - 标量场（温度/浓度）沿用 D3Q7 SRT 碰撞，不受 MRT 影响。
    - ``step_AA_kernel`` 被覆盖以调用 MRT 碰撞核。
    """

    def __init__(self, X, Y, Z, dx=0.001, dt=0.001, name="LBM_MRT",
                 isThermal=False, isChemical=False, isPoro=False, isRadiation=False,
                 s_high=1.5):
        LBM3D_EVOLUTION.__init__(self, X, Y, Z, dx, dt, name,
                                  isThermal, isChemical, isPoro, isRadiation)
        self.M = ti.field(float, shape=(19, 19))
        self.S = ti.field(float, shape=(19,))
        self.s_high = s_high
        self._convective_outlet = False
        self._conv_outlet_face = 1
        self._conv_outlet_alpha = 0.0
        self._build_mrt_matrix()
        self._init_mrt_params()

    def enable_convective_outlet(self, face=1, relaxation=0.5):
        """启用对流出口边界条件以消除 NEE 出口的反射现象。

        在标准 NEE 出口后叠加一步对流松弛：
        ``φ_b(t+dt) = φ_b(t) + α·(φ_i(t) − φ_b(t))``，
        使边界量随特征速度向下游对流而去，而非被固定密度"反弹"回域内。

        Parameters
        ----------
        face : int, default 1
            出口面索引（0=左, 1=右, 2=前, 3=后, 4=下, 5=上）。
        relaxation : float, default 0.5
            松弛因子 α，范围 (0, 1]。α 越大出口越"透明"，
            但过大会降低稳定性，推荐从 0.3~0.6 开始调试。
        """
        self._convective_outlet = True
        self._conv_outlet_face = face
        self._conv_outlet_alpha = relaxation

    def _build_mrt_matrix(self):
        """使用 QR 分解构建 19×19 正交变换矩阵 M。

        先用 D3Q19 速度集上 13 个物理多项式基向量张成子空间，
        再通过 QR 分解补全正交补空间，得到完整的 19×19 正交矩阵。
        前 13 行对应物理矩（密度、动量、能量、应力、热流），
        后 6 行为高阶矩补全。

        ``M @ M^T = I`` 严格成立，该矩阵仅在初始化时计算一次。
        """
        c = np.zeros((19, 3))
        c[0] = [0, 0, 0]
        c[1] = [1, 0, 0]; c[2] = [-1, 0, 0]
        c[3] = [0, 1, 0]; c[4] = [0, -1, 0]
        c[5] = [0, 0, 1]; c[6] = [0, 0, -1]
        c[7] = [1, 1, 0]; c[8] = [-1, 1, 0]
        c[9] = [1, -1, 0]; c[10] = [-1, -1, 0]
        c[11] = [1, 0, 1]; c[12] = [-1, 0, 1]
        c[13] = [1, 0, -1]; c[14] = [-1, 0, -1]
        c[15] = [0, 1, 1]; c[16] = [0, -1, 1]
        c[17] = [0, 1, -1]; c[18] = [0, -1, -1]

        cx, cy, cz = c[:, 0], c[:, 1], c[:, 2]
        c2 = cx**2 + cy**2 + cz**2
        Q = 19

        V = np.zeros((13, Q))
        V[0, :] = 1
        V[1, :] = cx; V[2, :] = cy; V[3, :] = cz
        V[4, :] = c2
        V[5, :] = cx**2 - cy**2
        V[6, :] = cy**2 - cz**2
        V[7, :] = cx * cy
        V[8, :] = cy * cz
        V[9, :] = cz * cx
        V[10, :] = cx * c2
        V[11, :] = cy * c2
        V[12, :] = cz * c2

        Q_full, _ = np.linalg.qr(V.T, mode='complete')
        M_np = Q_full.T.astype(np.float32)
        self.M.from_numpy(M_np)

    def _init_mrt_params(self):
        """初始化松弛参数 S，守恒矩置零，其余预设为 s_high。"""
        S_np = np.ones(19, dtype=np.float32) * self.s_high
        S_np[0:4] = 0.0
        self.S.from_numpy(S_np)

    def set_MRT_parameters(self, nu, nu_b=None, s_high=None):
        """根据物理黏度配置 MRT 松弛参数。

        Parameters
        ----------
        nu : float
            剪切黏度（格子单位）。
        nu_b : float, optional
            体积黏度（格子单位）。默认为与 nu 相同。
        s_high : float, optional
            高阶矩（k >= 10）的松弛参数，范围推荐 1.0~1.95。
            未提供时沿用构造时的 ``s_high``。
        """
        if nu_b is None:
            nu_b = nu
        if s_high is not None:
            self.s_high = s_high

        s_nu = 1.0 / (3.0 * nu + 0.5)
        s_b = 1.0 / (3.0 * nu_b + 0.5)

        S_np = np.ones(19, dtype=np.float32) * self.s_high
        S_np[0:4] = 0.0
        S_np[4] = s_b
        S_np[5:10] = s_nu

        self.S.from_numpy(S_np.astype(np.float32))

    @ti.func
    def collide_mrt(self, f_local, rho, idx):
        """MRT 碰撞：f → f_post。

        执行步骤：
        1. 计算平衡态分布 f_eq
        2. 变换到矩空间：m = M @ f, m_eq = M @ f_eq
        3. 各矩独立松弛：m_post = m - S * (m - m_eq)
        4. 逆变换回速度空间：f_post = M^T @ m_post
        """
        f_eq = ti.Vector([0.0] * 19)
        for q in ti.static(range(19)):
            f_eq[q] = self.feq19(q, rho, idx[0], idx[1], idx[2])

        m = ti.Vector([0.0] * 19)
        m_eq = ti.Vector([0.0] * 19)
        for k in ti.static(range(19)):
            mk = 0.0
            mk_eq = 0.0
            for q in ti.static(range(19)):
                mk += self.M[k, q] * f_local[q]
                mk_eq += self.M[k, q] * f_eq[q]
            m[k] = mk
            m_eq[k] = mk_eq

        m_post = ti.Vector([0.0] * 19)
        for k in ti.static(range(19)):
            m_post[k] = m[k] - self.S[k] * (m[k] - m_eq[k])

        f_post = ti.Vector([0.0] * 19)
        for q in ti.static(range(19)):
            fq = 0.0
            for k in ti.static(range(19)):
                fq += self.M[k, q] * m_post[k]
            f_post[q] = fq

        return f_post

    @ti.func
    def _convective_outlet_update_macro(self, b_idx, i_idx, alpha):
        """对单一边界格点：松弛宏观量并同步分布函数。

        宏观量更新后必须同步更新分布函数，否则 f 与 ρ/v 不一致会导致
        下一时间步的宏观量计算错误，在不可压缩 EOS 下尤易发散。
        """
        rho_b = self.rho[b_idx]
        rho_i = self.rho[i_idx]
        rho_new = rho_b + alpha * (rho_i - rho_b)
        v_old = self.v[b_idx]
        v_new = v_old + alpha * (self.v[i_idx] - v_old)

        # 保存修改前的宏观量用于保持非平衡部分
        for q in ti.static(range(19)):
            feq_old = self.feq19(q, rho_b, b_idx[0], b_idx[1], b_idx[2])
            f_noneq = self.f[b_idx][q] - feq_old
            self.rho[b_idx] = rho_new
            self.v[b_idx] = v_new
            feq_new = self.feq19(q, rho_new, b_idx[0], b_idx[1], b_idx[2])
            self.f[b_idx][q] = feq_new + f_noneq
            # 恢复待下次迭代
            self.rho[b_idx] = rho_b
            self.v[b_idx] = v_old
        # 最终写入修改后的值
        self.rho[b_idx] = rho_new
        self.v[b_idx] = v_new

    @ti.func
    def convective_outlet_face(self, face: ti.template()):
        """对流出口：对指定面施加 φ_b ← φ_b + α·(φ_i − φ_b) 松弛。

        在 NEE 边界处理后调用，使密度与速度以对流方式向域外迁移，
        消除固定密度出口造成的压力波反射。
        修改宏观量后同步更新分布函数以保持一致性，防止不可压缩
        EOS 下发散。

        方向列表（出口面 → 进入域的速度分量索引 → 邻格偏移）：
        - face=0 (x=0)       : interior=x+1
        - face=1 (x=nx-1)    : interior=x-1
        - face=2 (y=0)       : interior=y+1
        - face=3 (y=ny-1)    : interior=y-1
        - face=4 (z=0)       : interior=z+1
        - face=5 (z=nz-1)    : interior=z-1
        """
        alpha = self._conv_outlet_alpha
        if ti.static(face == 0):
            for j, k in ti.ndrange(self.ny, self.nz):
                self._convective_outlet_update_macro(
                    ti.Vector([0, j, k]), ti.Vector([1, j, k]), alpha)
        elif ti.static(face == 1):
            for j, k in ti.ndrange(self.ny, self.nz):
                self._convective_outlet_update_macro(
                    ti.Vector([self.nx - 1, j, k]),
                    ti.Vector([self.nx - 2, j, k]), alpha)
        elif ti.static(face == 2):
            for i, k in ti.ndrange(self.nx, self.nz):
                self._convective_outlet_update_macro(
                    ti.Vector([i, 0, k]), ti.Vector([i, 1, k]), alpha)
        elif ti.static(face == 3):
            for i, k in ti.ndrange(self.nx, self.nz):
                self._convective_outlet_update_macro(
                    ti.Vector([i, self.ny - 1, k]),
                    ti.Vector([i, self.ny - 2, k]), alpha)
        elif ti.static(face == 4):
            for i, j in ti.ndrange(self.nx, self.ny):
                self._convective_outlet_update_macro(
                    ti.Vector([i, j, 0]), ti.Vector([i, j, 1]), alpha)
        elif ti.static(face == 5):
            for i, j in ti.ndrange(self.nx, self.ny):
                self._convective_outlet_update_macro(
                    ti.Vector([i, j, self.nz - 1]),
                    ti.Vector([i, j, self.nz - 2]), alpha)

    @ti.kernel
    def step_AA_kernel(self):
        """覆盖 SRT 的 step_AA_kernel，使用 MRT 碰撞替代 BGK 碰撞。

        流场碰撞改用 ``collide_mrt``，标量场（温度/浓度）碰撞保持 SRT 不变。
        """
        even = self.even_step[None]
        # ========== 1. AA 碰撞 + 迁移（单数组 self.f） ==========
        for idx in ti.grouped(self.solid):
            # ---流场更新---#
            if self.solid[idx] < 1.0:
                # ----- 1.1 读取阶段：偶数步从邻居读，奇数步从本格读 -----
                f_local = ti.Vector([0.0] * 19)
                for q in ti.static(range(19)):
                    e = self.e19[q]
                    opp_q = self.LR[q]
                    if even == 0:  # 偶数步：从邻居读取
                        ip = self.periodic_index(idx - e)
                        f_local[q] = self.f[ip][q]
                    else:  # 奇数步：从本格读取
                        f_local[q] = self.f[idx][opp_q]

                # 计算宏观量
                rho = 0.0
                v = ti.Vector([0.0, 0.0, 0.0])
                for q in ti.static(range(19)):
                    fi = f_local[q]
                    rho += fi
                    v += self.e19[q] * fi
                self.rho[idx] = rho
                if self.EOS == FLUID_STATE_EQUATION.IDEAL_GAS:
                    self.v[idx] = v / (rho + 1e-12)
                else:
                    self.v[idx] = v

                # 多孔介质区域速度修正
                if ti.static(self.PORO):
                    if self.solid[idx] > 0.0:
                        Dc, Fc = 0.0, 0.0
                        eps = 1 - self.solid[idx]
                        if ti.static(self.poro_model == PORO_MODEL.SPHERICAL):
                            Dc = 1.0 / self.perm(eps)
                            Fc = 1.75 / ti.sqrt(150 * ti.pow(eps, 3))
                            c0 = 0.5 * (1 + eps * self.kinetic_viscosity(idx) / 2 * Dc)
                            c1 = 0.5 * eps * Fc
                            v_mag = ti.math.length(v)
                            v /= (c0 + ti.sqrt(c0**2 + c1 * v_mag))
                        elif ti.static(self.poro_model == PORO_MODEL.DARCY):
                            Dc = self.coefDarcy[idx]
                            c = 1 + eps * self.kinetic_viscosity(idx) * Dc / 2
                            v /= c
                        elif ti.static(self.poro_model == PORO_MODEL.DARCYFORCHHEIMER):
                            Dc = self.coefDarcy[idx]
                            Fc = self.coefForchheimer[idx]
                            c0 = 0.5 * (1 + eps * self.kinetic_viscosity(idx) / 2 * Dc)
                            c1 = 0.5 * eps * Fc
                            v_mag = ti.math.length(v)
                            v /= (c0 + ti.sqrt(c0**2 + c1 * v_mag))

                # ----- 1.2 MRT 碰撞 + 体力源项（GUO） -----
                f_post = self.collide_mrt(f_local, rho, idx)

                f_collided = ti.Vector([0.0] * 19)
                F = self.force(idx)
                drho = self.drho[idx]
                self.drho[idx] = 0.0
                for q in ti.static(range(19)):
                    fq = f_post[q]
                    fq += self.forceTermGuo(q, idx, F)  # 力源项
                    if self.EOS == FLUID_STATE_EQUATION.IDEAL_GAS:  # 只有理想气体才需要考虑密度源项导致的非平衡修正
                        fq += self.feq19(q, drho, idx[0], idx[1], idx[2])  # 密度源项
                    f_collided[q] = fq

                # ----- 1.3 写入阶段（AA 迁移，写回 self.f） -----
                for q in ti.static(range(19)):
                    e = self.e19[q]
                    opp_q = self.LR[q]
                    if even == 0:  # 偶数步：写邻居
                        ip = self.periodic_index(idx + e)
                        self.f[ip][opp_q] = f_collided[q]
                    else:  # 奇数步：写本地
                        self.f[idx][q] = f_collided[q]

            # ---标量场更新---#
            g_local = ti.Vector([0.0] * 7)
            g_collided = ti.Vector([0.0] * 7)
            S_local = 0.0
            dS_local = 0.0
            tau_local = 0.0
            # 温度场更新
            ## 流体温度场
            if ti.static(self.TEMPERATURE):
                if self.t[None] > self.TF_delay[None]:
                    if self.solid[idx] < 1:
                        # 读取离散速度分量
                        for q in ti.static(range(7)):
                            e = self.e7[q]
                            opp_q = self.LR[q]
                            if even == 0:  # 偶数步：从邻居读取
                                ip = self.periodic_index(idx - e)
                                g_local[q] = self.TF.g[ip][q]
                            else:  # 奇数步：从本格读取
                                g_local[q] = self.TF.g[idx][opp_q]
                        # 计算宏观量
                        S_local = 0.0
                        for q in ti.static(range(7)):
                            S_local += g_local[q]
                        self.TF.S[idx] = S_local
                        # 碰撞
                        tau_local = self.TF.tau(idx)
                        dS_local = self.TF.dS[idx]
                        for q in ti.static(range(7)):
                            geq = self.TF.geq7(q, S_local, idx[0], idx[1], idx[2])
                            gq = g_local[q] - (g_local[q] - geq) / tau_local  # 碰撞项
                            gq += self.TF.geq7(q, dS_local, idx[0], idx[1], idx[2])  # 微观源项
                            g_collided[q] = gq
                        # 更新场
                        for q in ti.static(range(7)):
                            e = self.e7[q]
                            opp_q = self.LR[q]
                            if even == 0:  # 偶数步：写邻居
                                ip = self.periodic_index(idx + e)
                                self.TF.g[ip][opp_q] = g_collided[q]
                            else:  # 奇数步：写本地
                                self.TF.g[idx][q] = g_collided[q]

            ## 固体温度场
            if ti.static(self.TEMPERATURE):
                if self.t[None] > self.TS_delay[None]:
                    if self.solid[idx] > 0:
                        # 读取离散速度分量
                        for q in ti.static(range(7)):
                            e = self.e7[q]
                            opp_q = self.LR[q]
                            if even == 0:  # 偶数步：从邻居读取
                                ip = self.periodic_index(idx - e)
                                g_local[q] = self.TS.g[ip][q]
                            else:  # 奇数步：从本格读取
                                g_local[q] = self.TS.g[idx][opp_q]
                        # 计算宏观量
                        S_local = 0.0
                        for q in ti.static(range(7)):
                            S_local += g_local[q]
                        self.TS.S[idx] = S_local
                        # 碰撞
                        tau_local = self.TS.tau(idx)
                        dS_local = self.TS.dS[idx]
                        for q in ti.static(range(7)):
                            geq = self.TS.geq7(q, S_local, idx[0], idx[1], idx[2])
                            gq = g_local[q] - (g_local[q] - geq) / tau_local  # 碰撞项
                            gq += self.TS.geq7(q, dS_local, idx[0], idx[1], idx[2])  # 微观源项
                            g_collided[q] = gq
                        # 更新场
                        for q in ti.static(range(7)):
                            e = self.e7[q]
                            opp_q = self.LR[q]
                            if even == 0:  # 偶数步：写邻居
                                ip = self.periodic_index(idx + e)
                                self.TS.g[ip][opp_q] = g_collided[q]
                            else:  # 奇数步：写本地
                                self.TS.g[idx][q] = g_collided[q]

            # 浓度场更新
            if ti.static(self.CHEMISTRY):
                if self.t[None] > self.chemistry_field_delay[None]:
                    self.rhos[idx] = 0.0  # 更新固相密度场
                    Yall = 0.0
                    for specie in ti.static(list(self.species)):
                        if ti.static(not specie.FIX):
                            # 流体组分更新
                            if self.solid[idx] < 1:
                                # 读取离散速度分量
                                for q in ti.static(range(7)):
                                    e = self.e7[q]
                                    opp_q = self.LR[q]
                                    if even == 0:  # 偶数步：从邻居读取
                                        ip = self.periodic_index(idx - e)
                                        g_local[q] = specie.g[ip][q]
                                    else:  # 奇数步：从本格读取
                                        g_local[q] = specie.g[idx][opp_q]
                                # 计算宏观量
                                S_local = 0.0
                                for q in ti.static(range(7)):
                                    S_local += g_local[q]
                                if S_local < -self.tol:  # 数值误差可能导致负值，强制修正为0
                                    S_local = -self.tol
                                specie.S[idx] = S_local
                                Yall += specie.S[idx]
                                # 碰撞
                                tau_local = specie.tau(idx)
                                dS_local = specie.dS[idx] / self.rho[idx]  # 转化为质量分数的微观源项
                                for q in ti.static(range(7)):
                                    geq = specie.geq7(q, S_local, idx[0], idx[1], idx[2])
                                    gq = g_local[q] - (g_local[q] - geq) / tau_local  # 碰撞项
                                    gq += specie.geq7(q, dS_local, idx[0], idx[1], idx[2])  # 添加下一帧的微观源项
                                    g_collided[q] = gq
                                # 更新场 下一帧的分布函数
                                for q in ti.static(range(7)):
                                    e = self.e7[q]
                                    opp_q = self.LR[q]
                                    if even == 0:  # 偶数步：写邻居
                                        ip = self.periodic_index(idx + e)
                                        specie.g[ip][opp_q] = g_collided[q]
                                    else:  # 奇数步：写本地
                                        specie.g[idx][q] = g_collided[q]
                            else:
                                # 固体组分更新（仅源项，假设固体物种不迁移）
                                dS_local = specie.dS[idx]
                                specie.S[idx] += dS_local
                                self.rhos[idx] += specie.S[idx]  # 更新固相密度场
                    for specie in ti.static(list(self.species)):
                        if ti.static(not specie.FIX):
                            specie.S[idx] /= Yall  # 归一化处理
                    self.solid[idx] = self.rhos[idx] / self.rhos0[idx] if self.rhos0[idx] > 0 else 0.0

            # 更新源项场
            ## 温度场源项
            if ti.static(self.TEMPERATURE):
                if self.t[None] > self.TF_delay[None] and self.t[None] > self.TS_delay[None]:
                    self.TS.dS[idx] = 0.0
                    self.TF.dS[idx] = 0.0
                    if self.solid[idx] > 0:  # 有固体
                        # 流固热交换
                        if self.solid[idx] < 1:  # 有流体
                            dH = self.TS.exchangeCoef[idx] * self.TS.exchangeSurface[idx] * (
                                self.TF.physical_value(self.TF.S[idx]) - self.TS.physical_value(self.TS.S[idx])
                            ) * self.dt
                            self.TS.dS[idx] += dH / self.TS.capacity_m(idx) / self.rhos[idx] / self.TS.v_scale  # 归一化温度变化
                            self.TF.dS[idx] += -dH / self.TF.capacity_m(idx) / self.rho[idx] / self.TF.v_scale  # 归一化温度变化
                        # 辐射
                        if ti.static(self.RADIATION):
                            self.TS.dS[idx] += self.TS.radiation(idx) * self.dt / self.TS.capacity_m(idx) / self.rhos[idx] / self.TS.v_scale  # 归一化温度变化

            ## 化学反应源项
            if ti.static(self.CHEMISTRY):
                if self.t[None] > self.chemistry_field_delay[None]:
                    self.reactions.update_dS(idx)  # 根据当前状态计算下一帧的源项

        # ========== 2. 边界条件（仅 NEE） ==========
        if ti.static(self.boundary_condition_model == BC_MODEL.NEE):
            self.Boundary_condition_NEE_AA()

        # ========== 3. 对流出口松弛 ==========
        if self._convective_outlet:
            self.convective_outlet_face(ti.static(self._conv_outlet_face))

        # ========== 4. 更新 ET 奇偶步标记 ==========
        self.even_step[None] = 1 - self.even_step[None]
