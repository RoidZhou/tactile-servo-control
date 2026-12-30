"""Draw the discussed offline linear-loss candidate; this script uses no hardware."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
import numpy as np
from scipy.spatial.transform import Rotation

from .estimator import load_sdf


HERE = Path(__file__).resolve().parent
ROOT = HERE / "runs/multiframe_servo_calibration"
# Candidate from diagnostic_live_20261230_133921.npz, loss="linear".
# Translation is in metres; O is the nut's bottom-axis origin.
T_FO = np.array([
    [-0.999063113722637, -0.035598105431357246, -0.024610357342535284, 0.0012338689213127277],
    [-0.03789027848653266, 0.994266832589739, 0.09998896143165487, -0.0017857463080729397],
    [0.02090984445284822, 0.10082777643916352, -0.9946841397666356, 0.006620067808618889],
    [0, 0, 0, 1],
])
COLORS = ["#d34b4b", "#199769", "#3979cf"]


def nut_surfaces(field):
    """Sample the inner and outer zero crossings of the nut's radial SDF slices."""
    theta = np.linspace(0, 2*np.pi, 121)
    radial = np.linspace(0, 0.019, 201)
    z = np.linspace(0.0005, 0.0175, 35)
    zz, aa, rr = np.meshgrid(z, theta, radial, indexing="ij")
    q = np.stack([rr*np.cos(aa), rr*np.sin(aa), zz], axis=-1)
    values = field(q)
    negative = values < 0
    if not negative.any(axis=-1).all():
        raise ValueError("Expected a complete annular nut cross-section at each sampled angle")
    first = negative.argmax(axis=-1)
    last = len(radial)-1-negative[..., ::-1].argmax(axis=-1)
    rows, cols = np.indices(first.shape)
    surfaces = []
    for a, b in ((first-1, first), (last, last+1)):
        va, vb = values[rows, cols, a], values[rows, cols, b]
        radius = radial[a] + (radial[b]-radial[a])*va/(va-vb)
        angles = np.broadcast_to(theta, radius.shape)
        heights = np.broadcast_to(z[:, None], radius.shape)
        surfaces.append(np.stack([radius*np.cos(angles), radius*np.sin(angles), heights], axis=-1))
    inner, outer = surfaces
    # Approximate top/bottom annular surfaces connect the sampled SDF sections.
    caps = [np.stack([inner[k], outer[k]]) for k in (0, -1)]
    return [outer, inner, *caps]


def transform(points, rotation, offset):
    return (points @ rotation.T + offset)*1000


def triad(ax, origin, rotation, length, label, dashed=False):
    for i, (axis, color) in enumerate(zip("XYZ", COLORS)):
        tip = origin + length*rotation[:, i]
        if dashed:
            ax.plot(*np.stack([origin, tip]).T, color="#9ca6b3", lw=2.2, ls="--")
        else:
            ax.quiver(*origin, *(tip-origin), color=color, linewidth=2.4,
                      arrow_length_ratio=0.13)
        if not dashed:
            ax.text(*(origin + 1.13*(tip-origin)), f"{label}-{axis}",
                    color=color, fontsize=11, weight="bold")


def style_axes(ax, low, high):
    ax.set(xlim=(low, high), ylim=(low, high), zlim=(low, high))
    ax.set_box_aspect([1, 1, 1])
    ax.set_xlabel("F-X / mm", labelpad=5)
    ax.set_ylabel("F-Y / mm", labelpad=5)
    ax.set_zlabel("F-Z / mm", labelpad=4)
    ax.view_init(elev=23, azim=-54)
    ax.tick_params(labelsize=8, colors="#69788c")
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.pane.set_facecolor("#f6f8fc")
        axis._axinfo["grid"]["color"] = (0.84, 0.87, 0.91, 0.65)


def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    stem = ROOT / "pose_schematic_linear_xyz"
    version = 1
    while any(stem.with_suffix(ext).exists() for ext in (".png", ".svg", ".html", ".json")):
        version += 1
        stem = ROOT / f"pose_schematic_linear_xyz_v{version}"
    rotation = T_FO[:3, :3]
    offset = T_FO[:3, 3]
    initial = np.diag([-1., 1., -1.])
    absolute = Rotation.from_matrix(rotation).as_euler("xyz", degrees=True)
    relative = Rotation.from_matrix(rotation @ initial.T).as_euler("xyz", degrees=True)
    np.testing.assert_allclose(Rotation.from_euler("xyz", absolute, degrees=True).as_matrix(),
                               rotation, atol=1e-12)
    np.testing.assert_allclose(Rotation.from_euler("xyz", relative, degrees=True).as_matrix() @ initial,
                               rotation, atol=1e-12)
    field, _ = load_sdf(HERE / "nut_sdf.npz")
    surfaces = nut_surfaces(field)

    font_path = Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
    font_manager.fontManager.addfont(str(font_path))
    chinese_family = font_manager.FontProperties(fname=str(font_path)).get_name()
    plt.rcParams.update({"font.family": [chinese_family, "DejaVu Sans"],
                         "axes.unicode_minus": False, "font.size": 11,
                         "svg.fonttype": "path"})
    fig = plt.figure(figsize=(15.6, 9.2), facecolor="#f5f7fb")
    fig.text(.05, .95, "螺母位姿示意：共同指尖坐标系 F 与物体坐标系 O",
             fontsize=21, weight="bold", color="#1d3048")
    fig.text(.05, .913, "基于已保存快照的普通最小二乘候选位姿 · 坐标单位 mm · 非实时测量画面",
             fontsize=11, color="#65758a")
    ax = fig.add_axes([.015, .265, .53, .61], projection="3d", facecolor="#f5f7fb")
    for surface in surfaces:
        p = transform(surface, rotation, offset)
        ax.plot_surface(p[..., 0], p[..., 1], p[..., 2], color="#c3cdd9", alpha=.2,
                        linewidth=.1, edgecolor=(.43, .51, .60, .2), rcount=35, ccount=60)
    triad(ax, np.zeros(3), np.eye(3), 21, "F")
    triad(ax, offset*1000, rotation, 12, "O")
    ax.scatter(0, 0, 0, color="#1d3048", s=28, depthshade=False)
    ax.scatter(*(offset*1000), color="#6c3ab2", s=30, depthshade=False)
    ax.quiver(0, 0, 0, *(offset*1000), color="#6c3ab2", linewidth=2.2,
              arrow_length_ratio=.16)
    ax.text(*(offset*1000 + [1, -2, 1]), "O：底面轴心", color="#6c3ab2", fontsize=10)
    ax.text(1, 1, -2.5, "F：夹持参考中心", fontsize=10, color="#1d3048")
    ax.text2D(.06, .98, "① 绝对位姿  T_FO", transform=ax.transAxes,
              fontsize=15, weight="bold", color="#243952")
    fig.text(.08, .246, "紫色箭头：O 原点在 F 中的位置；浅灰：SDF 近似几何",
             fontsize=10, color="#65758a")
    style_axes(ax, -23, 23)

    ax2 = fig.add_axes([.53, .265, .445, .61], projection="3d", facecolor="#f5f7fb")
    triad(ax2, np.zeros(3), initial, 15, "O₀", dashed=True)
    triad(ax2, np.zeros(3), rotation, 15, "O")
    ax2.scatter(0, 0, 0, color="#243952", s=30)
    ax2.text2D(.01, .98, "② 相对初始姿态的旋转变化", transform=ax2.transAxes,
               fontsize=15, weight="bold", color="#243952")
    fig.text(.576, .246, "移除平移，将两组 O 轴置于同一原点比较朝向",
             fontsize=10, color="#65758a")
    ax2.legend(handles=[Line2D([0], [0], color="#9ca6b3", ls="--", label="配置初始朝向 O₀"),
                        Line2D([0], [0], color="#3979cf", lw=2, label="当前候选朝向 O")],
               loc="upper right", bbox_to_anchor=(1.04, .95), frameon=False, fontsize=9)
    style_axes(ax2, -18, 18)
    cards = [
        ("原点位置 · XYZ / mm", "[ 1.234,  −1.786,  6.620 ]", "螺母 O 原点在 F 中的位置"),
        ("绝对旋转 · XYZ 欧拉角 / °", "[ 174.212,  −1.198,  −177.828 ]", "对应 R_FO；角度接近 180° 与坐标轴方向有关"),
        ("相对初始旋转 · XYZ 欧拉角 / °", "[ 5.788,  1.198,  2.172 ]", "对应 ΔR = R_FO · R_FO₀ᵀ"),
    ]
    for i, (title, value, note) in enumerate(cards):
        card = fig.add_axes([.045+i*.317, .105, .302, .13])
        card.set_facecolor("white")
        card.set_xticks([])
        card.set_yticks([])
        for spine in card.spines.values():
            spine.set_color("#dfe5ee")
        card.text(.045, .77, title, fontsize=11, color="#65758a")
        card.text(.045, .41, value, fontsize=13, weight="bold", color="#243952")
        card.text(.045, .12, note, fontsize=8.6, color="#65758a")
    fig.text(.05, .056, "欧拉角约定：固定轴 XYZ（roll, pitch, yaw）；R = Rz(yaw) · Ry(pitch) · Rx(roll)。相对角度由旋转矩阵计算。",
             fontsize=10, color="#65758a")
    fig.savefig(stem.with_suffix(".png"), dpi=180, facecolor=fig.get_facecolor())
    fig.savefig(stem.with_suffix(".svg"), facecolor=fig.get_facecolor())
    plt.close(fig)

    import plotly.graph_objects as go
    view = go.Figure()
    for i, surface in enumerate(surfaces):
        p = transform(surface, rotation, offset)
        view.add_trace(go.Surface(x=p[..., 0], y=p[..., 1], z=p[..., 2],
                                  colorscale=[[0, "#b7c5d5"], [1, "#b7c5d5"]],
                                  showscale=False, opacity=.24, name="螺母 SDF 近似几何",
                                  hoverinfo="skip"))
    for label, origin, axes, length in [("F", np.zeros(3), np.eye(3), 21),
                                        ("O", offset*1000, rotation, 12)]:
        for j, (axis, color) in enumerate(zip("XYZ", COLORS)):
            tip = origin + length*axes[:, j]
            view.add_trace(go.Scatter3d(x=[origin[0], tip[0]], y=[origin[1], tip[1]],
                                        z=[origin[2], tip[2]], mode="lines+text", text=["", f"{label}-{axis}"],
                                        line=dict(color=color, width=7), name=f"{label}-{axis}"))
            vec = axes[:, j]
            view.add_trace(go.Cone(x=[tip[0]], y=[tip[1]], z=[tip[2]],
                                   u=[vec[0]], v=[vec[1]], w=[vec[2]], anchor="tip",
                                   sizemode="absolute", sizeref=1.8,
                                   colorscale=[[0, color], [1, color]], showscale=False,
                                   showlegend=False, hoverinfo="skip"))
    view.add_trace(go.Scatter3d(x=[0, offset[0]*1000], y=[0, offset[1]*1000],
                                z=[0, offset[2]*1000], mode="lines+markers", name="t_FO",
                                line=dict(color="#6c3ab2", width=6),
                                marker=dict(color="#6c3ab2", size=4)))
    view.update_layout(title="T_FO 离线候选位姿 · 拖动旋转 / 滚轮缩放",
                       scene=dict(xaxis_title="F-X / mm", yaxis_title="F-Y / mm", zaxis_title="F-Z / mm",
                                  aspectmode="data"),
                       annotations=[dict(x=.01, y=.01, xref="paper", yref="paper", showarrow=False,
                                         text="XYZ 固定轴欧拉角 / °：[174.212, −1.198, −177.828]<br>t_FO / mm：[1.234, −1.786, 6.620]")],
                       margin=dict(l=0, r=0, t=60, b=70))
    view.write_html(str(stem.with_suffix(".html")), include_plotlyjs=True)
    metadata = dict(source="diagnostic_live_20261230_133921.npz", solver_loss="linear",
                    candidate_rms_mm=1.5636315284215965, T_FO=T_FO.tolist(),
                    translation_mm=(offset*1000).tolist(), extrinsic_xyz_euler_deg=absolute.tolist(),
                    relative_to_initial_extrinsic_xyz_euler_deg=relative.tolist(),
                    note="Offline candidate, not ground truth. O is the nut bottom-axis origin.")
    stem.with_suffix(".json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    for suffix in (".png", ".svg", ".html", ".json"):
        print(stem.with_suffix(suffix))


if __name__ == "__main__":
    main()
