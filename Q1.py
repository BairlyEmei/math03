import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt
import os
from tqdm import tqdm
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing as mp

plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

# 常量
G = 6.67430e-11  # 万有引力常数 (m^3/kg/s^2)

# 月球参数
M_MOON = 7.3477e22  # 月球质量 (kg)
R_AVERAGE = 1737013  # 月球平均半径 (m)
mu = G * M_MOON  # 月球引力常数

# 嫦娥三号参数
MASS_INITIAL = 2400  # 初始质量 (kg)
ISP = 2940  # 比冲 (m/s)
THRUST_MAX = 7500  # 最大推力 (N)

# 轨道参数
PERILUNE_ALT = 15000  # 近月点高度 (m)
APOLUNE_ALT = 100000  # 远月点高度 (m)

# 着陆点参数
LANDING_LAT = 44.12  # 纬度 (度)
LANDING_LON = -19.51  # 经度 (度)
LANDING_ALT = -2641  # 着陆点海拔 (m)

# 动力下降段参数
H_SEC = 3000  # 快速调整段开始高度 (m)
V_END = 57  # 主减速段结束总速度 (m/s)

# 创建保存图片的文件夹
if not os.path.exists('Figures'):
    os.makedirs('Figures')


# 动力学方程
def dynamics(t, state, F, psi_points, tf):
    r, v, theta, omega, m = state

    # 计算当前时间对应的推力方向角 (线性插值)
    # 将时间分为9段，有10个点
    time_segments = np.linspace(0, tf, 10)

    # 找到当前时间所在的时间段
    idx = np.searchsorted(time_segments, t) - 1
    idx = max(0, min(idx, 8))  # 确保索引在0-8之间

    # 计算插值权重
    if idx < 9:
        t1 = time_segments[idx]
        t2 = time_segments[idx + 1]
        weight = (t - t1) / (t2 - t1) if t2 > t1 else 0
        psi = psi_points[idx] * (1 - weight) + psi_points[idx + 1] * weight
    else:
        psi = psi_points[9]

    # 动力学方程
    drdt = v
    dvdt = (F / m) * np.sin(psi) - mu / r ** 2 + r * omega ** 2
    dthetadt = omega
    domegadt = -((F / m) * np.cos(psi) + 2 * v * omega) / r
    dmdt = -F / ISP

    return [drdt, dvdt, dthetadt, domegadt, dmdt]


# 改进的终端约束函数 - 更关注径向速度精度
def terminal_constraint(state, target_r, target_v_total, target_omega):
    r, v, _, omega, _ = state

    # 检查是否撞月
    if r < R_AVERAGE:
        return float('inf')

    r_error = r - target_r

    # 计算总速度
    tangential_velocity = r * omega
    v_total = np.sqrt(v ** 2 + tangential_velocity ** 2)
    v_total_error = v_total - target_v_total

    omega_error = omega - target_omega

    # 增加径向速度的权重，提高精度
    v_radial_weight = 10.0  # 增加径向速度的权重

    # 使用加权误差
    error = (r_error / 100) ** 2 + (v_total_error / 1) ** 2 + \
            (v_radial_weight * v / 100) ** 2 +(omega_error / 0.1) ** 2

    return np.sqrt(error)


# 并行评估函数
def evaluate_ant(params, initial_state, target_r, target_v_total, target_omega, F):
    # 前10个参数是推力方向角，第11个参数是终端时刻
    psi_points = params[:10]
    tf = params[10]
    try:
        sol = solve_ivp(
            lambda t, y: dynamics(t, y, F, psi_points, tf),
            [0, tf],
            initial_state,
            method='RK45',
            rtol=1e-6,
            atol=1e-9,
            dense_output=True
        )
        if sol.status == 0:
            final_state = sol.y[:, -1]
            fitness = terminal_constraint(final_state, target_r, target_v_total, target_omega)
            return params, fitness, sol
    except Exception as e:
        print(f"求解失败: {e}")
    return params, float('inf'), None


# 改进的十进制蚁群算法
class AntColonyOptimizer:
    def __init__(self, n_ants=1000, n_iter=50, evaporation=0.2, alpha=1, beta=2,
                 Q=0.5, K=5, tau0=5,
                 psi_range=(0, np.pi / 2), tf_range=(500, 700)):
        self.n_ants = n_ants
        self.n_iter = n_iter
        self.evaporation = evaporation
        self.alpha = alpha
        self.beta = beta
        self.psi_range = psi_range
        self.tf_range = tf_range
        self.Q = Q
        self.K = K
        self.tau0 = tau0

        # 使用tau0初始化信息素 (11个参数：10个角度 + 1个时间)
        self.pheromone = np.ones((n_ants, 11)) * self.tau0
        self.best_solution = None
        self.best_fitness = float('inf')
        self.best_sol = None
        self.convergence_history = []

    def run(self, initial_state, target_r, target_v_total, target_omega, F):
        """基于图3和表2参数的完整蚁群算法实现"""
        # 初始化所有蚂蚁的位置（随机参数）
        ants_params = np.zeros((self.n_ants, 11))
        for i in range(self.n_ants):
            # 前10个参数是推力方向角 (0到π/2)
            ants_params[i, :10] = np.random.uniform(
                self.psi_range[0], self.psi_range[1], 10
            )
            # 第11个参数是终端时间 (500到700)
            ants_params[i, 10] = np.random.uniform(*self.tf_range)

        # 使用多进程并行计算
        num_cores = min(mp.cpu_count() - 1, 4)  # 限制核心数量，避免过多进程
        print(f"使用 {num_cores} 个CPU核心进行并行计算")

        # 主循环
        for iteration in tqdm(range(self.n_iter), desc="蚁群优化进度"):
            # 并行评估所有蚂蚁
            with ProcessPoolExecutor(max_workers=num_cores) as executor:
                futures = []
                for ant_idx in range(self.n_ants):
                    futures.append(
                        executor.submit(
                            evaluate_ant,
                            ants_params[ant_idx],
                            initial_state,
                            target_r,
                            target_v_total,
                            target_omega,
                            F
                        )
                    )

                # 收集结果
                solutions = []
                fitnesses = []
                sols = []

                for future in as_completed(futures):
                    params, fitness, sol = future.result()
                    solutions.append(params)
                    fitnesses.append(fitness)
                    sols.append(sol)

                    # 更新最佳解
                    if fitness < self.best_fitness:
                        self.best_fitness = fitness
                        self.best_solution = params
                        self.best_sol = sol
                        print(f"迭代 {iteration + 1}: 发现新最优解，适应度 = {fitness:.6f}")

            # 更新信息素
            self.update_pheromone(solutions, fitnesses)

            # 应用局部搜索策略
            if self.best_solution is not None and iteration % 5 == 0:  # 每5次迭代进行一次局部搜索
                self.local_search(initial_state, target_r, target_v_total, target_omega, F)

            # 记录收敛历史
            self.convergence_history.append(self.best_fitness)

            # 更新蚂蚁位置（基于信息素和启发式信息）
            ants_params = self.update_ant_positions(ants_params, fitnesses)

            # 检查终止条件
            if self.check_termination():
                print(f"提前终止于迭代 {iteration + 1}/{self.n_iter}")
                break

        return self.best_solution, self.best_fitness, self.best_sol

    def update_pheromone(self, solutions, fitnesses):
        """更新信息素"""
        # 信息素挥发
        self.pheromone *= (1 - self.evaporation)

        # 找出最好的前20%的蚂蚁
        sorted_indices = np.argsort(fitnesses)
        top_count = max(1, int(0.2 * self.n_ants))
        top_indices = sorted_indices[:top_count]

        # 只更新前20%蚂蚁的路径
        for idx in top_indices:
            if fitnesses[idx] < float('inf'):
                # Δτ = Q/fitness
                delta_tau = self.Q / (fitnesses[idx] + 1e-6)
                # τ = (1-ρ)τ + Δτ
                self.pheromone[idx] += delta_tau

    def update_ant_positions(self, ants_params, fitnesses):
        """更新蚂蚁位置"""
        new_positions = np.zeros_like(ants_params)

        # 计算每个蚂蚁的选择概率
        probabilities = self.calculate_probabilities(fitnesses)

        for i in range(self.n_ants):
            if np.random.rand() < 0.2:  # 20%的概率进行探索
                # 随机探索新区域
                new_positions[i, :10] = np.random.uniform(
                    self.psi_range[0], self.psi_range[1], 10
                )
                new_positions[i, 10] = np.random.uniform(*self.tf_range)
            else:
                # 基于概率选择优秀蚂蚁进行跟随
                leader_idx = np.random.choice(self.n_ants, p=probabilities)
                # 在优秀蚂蚁附近搜索
                new_positions[i] = ants_params[leader_idx] + np.random.normal(0, 0.05, size=11)  # 减小扰动幅度

                # 确保参数在范围内
                new_positions[i, :10] = np.clip(
                    new_positions[i, :10], self.psi_range[0], self.psi_range[1]
                )
                new_positions[i, 10] = np.clip(
                    new_positions[i, 10], self.tf_range[0], self.tf_range[1]
                )

        return new_positions

    def calculate_probabilities(self, fitnesses):
        """计算选择概率"""
        # 将适应度转换为概率（适应度越小，概率越大）
        inv_fitness = 1.0 / (np.array(fitnesses) + 1e-6)
        probabilities = inv_fitness / np.sum(inv_fitness)
        return probabilities

    def local_search(self, initial_state, target_r, target_v_total, target_omega, F):
        """局部搜索策略 - 改进版本"""
        best_params = self.best_solution.copy()
        best_fitness = self.best_fitness

        # 在最优解邻域生成更多候选解
        for _ in range(50):  # 减少到50个邻域解以提高效率
            # 在当前最优解附近随机扰动
            neighbor = best_params + np.random.normal(0, 0.01, size=11)  # 进一步减小扰动幅度

            # 确保参数在范围内
            neighbor[:10] = np.clip(
                neighbor[:10], self.psi_range[0], self.psi_range[1]
            )
            neighbor[10] = np.clip(
                neighbor[10], self.tf_range[0], self.tf_range[1]
            )

            # 评估候选解
            _, neighbor_fitness, neighbor_sol = evaluate_ant(
                neighbor, initial_state, target_r, target_v_total, target_omega, F
            )

            # 如果找到更好的解则更新
            if neighbor_fitness < best_fitness:
                best_params = neighbor
                best_fitness = neighbor_fitness
                self.best_solution = neighbor
                self.best_fitness = neighbor_fitness
                self.best_sol = neighbor_sol
                print(f"局部搜索: 发现新最优解，适应度 = {neighbor_fitness:.6f}")

    def check_termination(self):
        """检查终止条件"""
        if len(self.convergence_history) < 10:
            return False

        # 检查最近20次迭代的改进程度
        last_twenty = self.convergence_history[-10:]
        improvements = [last_twenty[i - 1] - last_twenty[i] for i in range(1, 10)]
        avg_improvement = np.mean(improvements)

        # 如果平均改进小于阈值的0.01%则终止
        if avg_improvement < 0.0001 * self.convergence_history[0]:
            return True

        # 如果适应度足够小则终止
        if self.convergence_history[-1] < 1e-4:
            return True

        return False


if __name__ == '__main__':
    # ====================== 第一步：计算准备轨道近月点速度 ======================
    print("第一步：计算准备轨道近月点速度...")
    # 计算近月点和远月点的月心距
    r_p = R_AVERAGE + PERILUNE_ALT
    r_a = R_AVERAGE + APOLUNE_ALT

    # 计算轨道半长轴
    a = (r_p + r_a) / 2

    # 计算近月点速度
    v_p = np.sqrt(mu * (2 / r_p - 1 / a))  # 近月点速度
    v_ap = np.sqrt(mu * (2 / r_a - 1 / a))

    print(f"准备轨道近月点速度: {v_p:.2f} m/s (水平切向)")
    print(f"准备轨道远月点速度大小: {v_ap:.2f} m/s, 方向: 水平切向")

    # ====================== 第二步：主减速段优化 ======================
    print("\n第二步：优化主减速段...")

    # 设置初始和终端条件
    omega0 = v_p / r_p

    initial_state = [
        r_p,  # 初始半径 (近月点高度)
        0,  # 初始径向速度
        0,  # 初始角度 (设为0参考点)
        omega0,  # 初始角速度
        MASS_INITIAL  # 初始质量
    ]

    target_r = R_AVERAGE + H_SEC  # 目标半径 (3km高度)
    target_v_total = V_END  # 目标总速度大小
    target_omega = 0  # 目标角速度 (切向速度为0)

    # 运行优化 - 使用改进的参数设置
    optimizer = AntColonyOptimizer(
        n_ants=1000,  # 蚂蚁数量
        n_iter=100,  # 增加迭代次数
        evaporation=0.1,  # 减小挥发系数
        Q=1.0,  # 增加信息素增量系数
        K=3,  # 调整转移概率调节系数
        tau0=10,  # 增加初始信息素浓度
        psi_range=(0, np.pi / 2),  # 推力方向角范围 (0到90度)
        tf_range=(400, 600)  # 调整终端时间范围
    )

    # 运行优化 - 传递所有必要的参数
    best_params, best_fitness, best_sol = optimizer.run(
        initial_state, target_r, target_v_total, target_omega, THRUST_MAX
    )

    # 检查优化结果
    if best_sol is None:
        raise RuntimeError("优化失败，未找到有效解")

    # 提取优化结果
    psi_points = best_params[:10]
    tf = best_params[10]
    final_mass = best_sol.y[4, -1]
    fuel_consumed = MASS_INITIAL - final_mass

    print(f"\n优化结果:")
    print(f"最优喷气时间: {tf:.2f} s")
    print(f"最优燃料消耗: {fuel_consumed:.2f} kg")
    print(f"终端约束满足度: {best_fitness:.6f}")
    print(f"推力方向角点: {np.degrees(psi_points)}")

    # 绘制结果
    t = best_sol.t
    r, v, theta, omega, m = best_sol.y

    # 计算推力方向角随时间变化
    time_segments = np.linspace(0, tf, 10)
    psi_interp = np.interp(t, time_segments, psi_points)

    plt.figure(figsize=(10, 12))

    # 状态变化曲线
    plt.subplot(3, 1, 1)
    plt.plot(t, r - R_AVERAGE, 'b-')
    plt.xlabel('时间 (s)')
    plt.ylabel('高度 (m)')
    plt.title('高度随时间变化')
    plt.grid(True)

    plt.subplot(3, 1, 2)
    plt.plot(t, v, 'r-')
    plt.xlabel('时间 (s)')
    plt.ylabel('径向速度 (m/s)')
    plt.title('径向速度随时间变化')
    plt.grid(True)

    plt.subplot(3, 1, 3)
    plt.plot(t, np.degrees(psi_interp), 'g-')
    plt.xlabel('时间 (s)')
    plt.ylabel('推力方向角 (度)')
    plt.title('推力方向角随时间变化')
    plt.grid(True)

    plt.tight_layout()
    plt.savefig('Figures/main_deceleration_states.png')
    plt.close()

    # 极坐标轨迹
    plt.figure(figsize=(8, 8))
    ax = plt.subplot(111, projection='polar')
    ax.plot(theta, r - R_AVERAGE, 'b-')
    ax.set_theta_zero_location('S')
    ax.set_title('主减速段轨迹 (极坐标)')
    plt.savefig('Figures/polar_trajectory.png')
    plt.close()

    # 质量变化曲线
    plt.figure(figsize=(8, 5))
    plt.plot(t, m, 'm-')
    plt.xlabel('时间 (s)')
    plt.ylabel('质量 (kg)')
    plt.title('探测器质量随时间变化')
    plt.grid(True)
    plt.savefig('Figures/mass_variation.png')
    plt.close()

    # 收敛曲线
    plt.figure(figsize=(8, 5))
    plt.plot(optimizer.convergence_history, 'b-')
    plt.yscale('log')
    plt.xlabel('迭代次数')
    plt.ylabel('适应度值 (对数尺度)')
    plt.title('收敛曲线')
    plt.grid(True)
    plt.savefig('Figures/convergence.png')
    plt.close()

    # 推力方向角点
    plt.figure(figsize=(8, 5))
    plt.plot(time_segments, np.degrees(psi_points), 'ro-')
    plt.xlabel('时间 (s)')
    plt.ylabel('推力方向角 (度)')
    plt.title('推力方向角控制点')
    plt.grid(True)
    plt.savefig('Figures/psi_points.png')
    plt.close()

    # ====================== 第三步：确定准备轨道参数 ======================
    print("\n第三步：确定准备轨道参数...")

    # 从主减速段起点状态确定准备轨道近月点位置
    r_start = r[0]
    theta_start = theta[0]
    print(f"初始高度: {r_start - R_AVERAGE} m")
    print(f"初始角度: {np.degrees(theta_start)} 度")
    print(f"初始径向速度: {v[0]} m/s")

    # 计算主减速段末端位置和速度
    r_end = r[-1]  # 末端月心距
    theta_end = theta[-1]  # 末端极角
    v_end = v[-1]  # 末端径向速度
    omega_end = omega[-1]  # 末端角速度

    # 计算末端高度
    end_altitude = r_end - R_AVERAGE

    # 计算末端纬度 (假设为极轨道)
    end_lat = LANDING_LAT

    # 经度保持不变（极轨道特性）
    end_lon = LANDING_LON

    # 计算末端速度大小（合成速度）
    tangential_velocity = r_end * omega_end
    v_end_magnitude = np.sqrt(v_end ** 2 + tangential_velocity ** 2)

    # 计算速度方向角（相对于当地水平方向）
    velocity_direction = np.degrees(np.arctan2(v_end, tangential_velocity))

    # 计算近月点纬度 (假设为极轨道)
    lat_start = LANDING_LAT + np.degrees(theta_end)  # 使用终端极角 θ_f

    # 经度保持不变（极轨道特性）
    lon_start = LANDING_LON

    # 计算远月点位置（相对近月点180度）
    lat_apolune = -lat_start
    lon_apolune = lon_start + 180
    if lon_apolune > 180:
        lon_apolune -= 360
    elif lon_apolune < -180:
        lon_apolune += 360

    # 输出最终结果
    print("\n最终结果:")
    print(f"着陆准备轨道近月点位置: 纬度={lat_start:.6f}°, 经度={lon_start:.6f}°, 高度={PERILUNE_ALT / 1000}km")
    print(f"近月点速度大小: {v_p:.2f} m/s, 方向: 水平切向")
    print(f"着陆准备轨道远月点位置: 纬度={lat_apolune:.6f}°, 经度={lon_apolune:.6f}°, 高度={APOLUNE_ALT / 1000}km")
    print(f"着陆准备轨道远月点速度大小: {v_ap:.2f} m/s, 方向: 水平切向")
    print(f"主减速段末端位置: 纬度={end_lat:.6f}°, 经度={end_lon:.6f}°, 高度={end_altitude / 1000:.3f}km")
    print(f'主减速段末端速度大小: {v_end_magnitude:.2f} m/s')
    print(f'主减速段末端径向速度: {v_end:.2f} m/s')
    print(f'主减速段末端切向速度: {tangential_velocity:.2f} m/s')
    print(f'主减速段末端角速度: {omega_end:.6f} rad/s')
    print(f'主减速段末端速度方向: {velocity_direction:.2f} 度 (相对于当地水平方向)')

    # 检查是否满足终端约束
    target_altitude = H_SEC  # 目标高度
    target_v_total = V_END  # 目标总速度
    target_angular_velocity = 0  # 目标角速度

    print(f"\n终端约束检查:")
    print(
        f"目标高度: {target_altitude / 1000:.3f} km, 实际高度: {end_altitude / 1000:.3f} km, 误差: {end_altitude - target_altitude:.2f} m")
    print(
        f"目标总速度: {target_v_total} m/s, 实际总速度: {v_end_magnitude:.2f} m/s, 误差: {v_end_magnitude - target_v_total:.2f} m/s")
    print(
        f"目标角速度: {target_angular_velocity} rad/s, 实际角速度: {omega_end:.6f} rad/s, 误差: {omega_end - target_angular_velocity:.6f} rad/s")

    # 保存优化参数
    np.savetxt('Figures/optimized_params.txt', best_params)
    print("\n优化参数已保存到 Figures/optimized_params.txt")
    print("所有图表已保存到 Figures 文件夹")