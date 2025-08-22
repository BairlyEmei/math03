import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import minimize
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import os

# ===== 文档参数配置 =====
# 设置中文显示
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False
os.makedirs('Figures', exist_ok=True)

# 月球参数 (文档1)
MOON_RADIUS = 1737.013e3  # 月球平均半径 (m)
MU = 4.9048695e12  # 月球引力常数 (m³/s²)

# 轨道参数 (文档3)
NEAR_POINT_ALT = 15e3  # 近月点高度 (m)
FAR_POINT_ALT = 100e3  # 远月点高度 (m)
LANDING_ALT = -2641  # 着陆点海拔 (m)

# 嫦娥三号参数 (文档3)
INIT_MASS = 2400  # 初始质量 (kg)
ISP = 2940  # 比冲 (m/s)
THRUST_MIN = 1500  # 最小推力 (N)
THRUST_MAX = 7500  # 最大推力 (N)

# 着陆点参数 (文档3)
LANDING_LON = -19.51  # 西经19.51°
LANDING_LAT = 44.12  # 北纬44.12°


# ===== 轨道力学计算 =====
def calculate_orbit_parameters():
    """计算开普勒轨道参数（文档1）"""
    # 近月点和远月点半径
    r_peri = MOON_RADIUS + NEAR_POINT_ALT
    r_apo = MOON_RADIUS + FAR_POINT_ALT

    # 轨道半长轴
    a = (r_peri + r_apo) / 2

    # 轨道偏心率
    e = (r_apo - r_peri) / (r_apo + r_peri)

    # 近月点速度（文档1）
    v_peri = np.sqrt(MU * (2 / r_peri - 1 / a))

    return {
        'semi_major': a,
        'eccentricity': e,
        'peri_velocity': v_peri,
        'apo_velocity': np.sqrt(MU * (2 / r_apo - 1 / a))
    }


# ===== 动力学模型 =====
def lander_dynamics(t, state, thrust, psi):
    """嫦娥三号软着陆动力学模型（文档4）"""
    r, v_r, theta, omega, m = state

    # 推力约束（文档3）
    F = np.clip(thrust, THRUST_MIN, THRUST_MAX)

    # 动力学方程组（文档4）
    drdt = v_r
    dvdt = (F / m) * np.sin(psi) - MU / r ** 2 - r * omega ** 2  # 离心力项修正
    dthetadt = omega
    domegadt = -((F / m) * np.cos(psi) + 2 * v_r * omega) / r
    dmdt = -F / ISP

    # 着陆保护
    if r < MOON_RADIUS + 100:
        return [0, 0, 0, 0, 0]

    return [drdt, dvdt, dthetadt, domegadt, dmdt]


# ===== 轨道模拟 =====
def simulate_landing(psi_coeffs, thrust=6000):
    """软着陆过程模拟（文档2）"""
    # 计算初始轨道参数
    orbit_params = calculate_orbit_parameters()

    # 初始状态（近月点）
    initial_state = [
        MOON_RADIUS + NEAR_POINT_ALT,  # 半径
        0,  # 径向速度
        0,  # 角度
        orbit_params['peri_velocity'] / (MOON_RADIUS + NEAR_POINT_ALT),  # 角速度
        INIT_MASS  # 质量
    ]

    # 时间参数（文档1的"黑色750秒"）
    t_span = (0, 750)
    t_eval = np.linspace(*t_span, 1000)

    # 求解ODE
    sol = solve_ivp(
        fun=lambda t, y: lander_dynamics(t, y, thrust, np.polyval(psi_coeffs, t)),
        t_span=t_span,
        y0=initial_state,
        t_eval=t_eval,
        method='DOP853',
        rtol=1e-8,
        atol=1e-10
    )

    return sol


# ===== 结果可视化 =====
def visualize_results(sol, psi_coeffs):
    """结果可视化（参考文档1-4）"""
    t = sol.t
    r = sol.y[0]
    v_r = sol.y[1]
    theta = sol.y[2]
    omega = sol.y[3]
    mass = sol.y[4]

    # 1. 高度变化曲线（文档2阶段划分）
    plt.figure(figsize=(10, 6))
    plt.plot(t, (r - MOON_RADIUS) / 1000, 'b-')

    # 标注着陆阶段（文档2）
    stages = {
        15: '主减速段开始',
        3: '快速调整段开始',
        2.4: '粗避障段开始',
        0.1: '精避障段开始',
        0.03: '缓速下降段开始',
        0.004: '着陆'
    }
    for height, label in stages.items():
        idx = np.argmin(np.abs((r - MOON_RADIUS) / 1000 - height))
        plt.axvline(t[idx], color='r', linestyle='--', alpha=0.5)
        plt.text(t[idx], height, label, rotation=90, verticalalignment='bottom')

    plt.xlabel('时间 (s)')
    plt.ylabel('高度 (km)')
    plt.title('嫦娥三号软着陆高度变化（六阶段）')
    plt.grid(True)
    plt.savefig('Figures/landing_height.png')

    # 2. 三维轨道投影
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')

    # 月球表面
    u = np.linspace(0, 2 * np.pi, 100)
    v = np.linspace(0, np.pi, 100)
    x = MOON_RADIUS * np.outer(np.cos(u), np.sin(v))
    y = MOON_RADIUS * np.outer(np.sin(u), np.sin(v))
    z = MOON_RADIUS * np.outer(np.ones(np.size(u)), np.cos(v))
    ax.plot_surface(x, y, z, color='gray', alpha=0.3)

    # 着陆轨迹
    x_traj = r * np.cos(theta)
    y_traj = r * np.sin(theta)
    z_traj = np.zeros_like(x_traj)
    ax.plot(x_traj, y_traj, z_traj, 'r-', linewidth=2)

    # 标注关键点
    ax.scatter(x_traj[0], y_traj[0], 0, c='blue', s=50, label='近月点')
    ax.scatter(x_traj[-1], y_traj[-1], 0, c='green', s=50, label='着陆点')

    ax.set_xlabel('X (m)')
    ax.set_ylabel('Y (m)')
    ax.set_zlabel('Z (m)')
    ax.set_title('嫦娥三号软着陆轨道')
    ax.legend()
    plt.savefig('Figures/3d_trajectory.png')

    # 3. 推力方向变化
    plt.figure(figsize=(10, 6))
    psi = [np.polyval(psi_coeffs, ti) for ti in t]
    plt.plot(t, np.degrees(psi), 'm-')
    plt.xlabel('时间 (s)')
    plt.ylabel('推力方向角 (°)')
    plt.title('发动机推力方向变化')
    plt.grid(True)
    plt.savefig('Figures/thrust_angle.png')


# ===== 主程序 =====
if __name__ == "__main__":
    print("=== 嫦娥三号软着陆轨道设计 ===")
    print(f"预定着陆点: 经度 {abs(LANDING_LON)}°W, 纬度 {LANDING_LAT}°N")

    # 1. 计算开普勒轨道参数
    orbit_params = calculate_orbit_parameters()
    print(f"\n轨道参数:")
    print(f"半长轴: {orbit_params['semi_major'] / 1000:.2f} km")
    print(f"偏心率: {orbit_params['eccentricity']:.4f}")
    print(f"近月点速度: {orbit_params['peri_velocity'] / 1000:.3f} km/s")
    print(f"远月点速度: {orbit_params['apo_velocity'] / 1000:.3f} km/s")

    # 2. 简化推力方向（实际应用需优化）
    # 文档4建议使用多项式参数化
    psi_coeffs = np.poly1d([0.001, -0.01, 0.05, 0])  # 简化参数

    # 3. 模拟着陆过程
    print("\n模拟着陆过程...")
    sol = simulate_landing(psi_coeffs)

    if not sol.success:
        print("模拟失败! 检查参数设置")
    else:
        # 4. 提取关键结果
        r = sol.y[0]
        v_r = sol.y[1]
        omega = sol.y[3]
        mass = sol.y[4]

        # 近月点状态
        near_point_vel = np.sqrt(v_r[0] ** 2 + (r[0] * omega[0]) ** 2)

        # 远月点状态
        far_point_idx = np.argmax(r)
        far_point_vel = np.sqrt(v_r[far_point_idx] ** 2 + (r[far_point_idx] * omega[far_point_idx]) ** 2)

        # 着陆点状态
        landing_height = r[-1] - MOON_RADIUS
        landing_vel = np.sqrt(v_r[-1] ** 2 + (r[-1] * omega[-1]) ** 2)

        print("\n关键点状态:")
        print(f"近月点: 高度={(r[0] - MOON_RADIUS) / 1000:.3f} km, 速度={near_point_vel:.1f} m/s")
        print(f"远月点: 高度={(r[far_point_idx] - MOON_RADIUS) / 1000:.3f} km, 速度={far_point_vel:.1f} m/s")
        print(f"着陆点: 高度={landing_height:.1f} m, 速度={landing_vel:.4f} m/s, 剩余质量={mass[-1]:.1f} kg")

        # 5. 可视化结果
        print("\n生成可视化图表...")
        visualize_results(sol, psi_coeffs)
        print("图表已保存至 Figures/ 目录")

        # 6. 输出着陆点位置（文档3）
        print("\n预定着陆点位置:")
        print(f"经度: {abs(LANDING_LON)}°W")
        print(f"纬度: {LANDING_LAT}°N")
        print(f"海拔: {LANDING_ALT} m")