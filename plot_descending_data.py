# -*- coding: utf-8 -*-
"""
脚本功能：
1. 自动搜索 data/20260618 目录下 820 到 829 的所有数据文件。
2. 从对应 metadata 文件（.txt）解析 stat_pos_yali, stat_pos_yinpin 及采样率。
3. 从对应数据文件（_1.txt 和 _b.txt）中截取从下降端开始的压力和压电数据。
4. 将所有切片数据绘制在同一张图上进行对比（子图1：压力，子图2：压电）。
5. 同时生成并保存每组数据独立的切片对比图，便于单独分析。
"""

import os
import re
import glob
import numpy as np
import matplotlib
# matplotlib.use('Agg')  # 注释掉以使用交互式后端，支持弹窗拖拽
import matplotlib.pyplot as plt
from matplotlib import font_manager

# ==================== 1. 字体与样式配置 ====================
# 设置中文字体支持，避免图表中的中文乱码
for fn in ["Microsoft YaHei", "SimHei", "SimSun"]:
    try:
        font_manager.findfont(fn, fallback_to_default=False)
        plt.rcParams["font.sans-serif"] = [fn]
        break
    except Exception:
        continue
plt.rcParams["axes.unicode_minus"] = False

# 使用现代高对比度配色方案（Tableau 10 配色）
PREMIUM_COLORS = [
    '#4E79A7', '#F28E2B', '#E15759', '#76B7B2', '#59A14F',
    '#EDC948', '#B07AA1', '#FF9DA7', '#9C755F', '#BAB0AC'
]

# ==================== 2. 数据读取与解析函数 ====================
def parse_metadata(txt_path):
    """
    解析 metadata 文件以提取起始位置、采样率以及高低压数值。
    """
    yali_pos = None
    yinpin_pos = None
    yali_rate = 638.98    # 默认值 fallback
    yinpin_rate = 661.03  # 默认值 fallback
    hp = 110              # 默认值 fallback
    lp = 80               # 默认值 fallback
    
    with open(txt_path, 'r', encoding='utf-8', errors='ignore') as f:
        content = f.read()
        
    # 用正则提取数值
    m_yali = re.search(r"stat_pos_yali\s*=\s*([\d.]+)", content)
    if m_yali:
        yali_pos = int(float(m_yali.group(1)))
        
    m_yinpin = re.search(r"stat_pos_yinpin\s*=\s*([\d.]+)", content)
    if m_yinpin:
        yinpin_pos = int(float(m_yinpin.group(1)))
        
    m_yrate = re.search(r"cs1237_press\].CS1237_rate\s*=\s*([\d.]+)", content)
    if m_yrate:
        yali_rate = float(m_yrate.group(1))
        
    m_zrate = re.search(r"cs1237_pzt\].CS1237_rate\s*=\s*([\d.]+)", content)
    if m_zrate:
        yinpin_rate = float(m_zrate.group(1))
        
    # 提取 hp_audio 和 lp_audio (优先使用 audio 版，其次标准版)
    m_hp = re.search(r"my_flash_struct\.hp_audio\s*=\s*([\d.]+)", content)
    if not m_hp:
        m_hp = re.search(r"my_flash_struct\.hp\s*=\s*([\d.]+)", content)
    if m_hp:
        hp = int(float(m_hp.group(1)))
        
    m_lp = re.search(r"my_flash_struct\.lp_audio\s*=\s*([\d.]+)", content)
    if not m_lp:
        m_lp = re.search(r"my_flash_struct\.lp\s*=\s*([\d.]+)", content)
    if m_lp:
        lp = int(float(m_lp.group(1)))
        
    # 用正则提取 pd5 和 pd6
    pd5 = None
    pd6 = None
    m_pd5 = re.search(r"pd5\s*=\s*([\d.]+)", content)
    if m_pd5:
        pd5 = int(float(m_pd5.group(1)))
        
    m_pd6 = re.search(r"pd6\s*=\s*([\d.]+)", content)
    if m_pd6:
        pd6 = int(float(m_pd6.group(1)))
        
    return yali_pos, yinpin_pos, yali_rate, yinpin_rate, hp, lp, pd5, pd6

def load_data_file(path):
    """
    快速加载单列浮点数数据文件。
    """
    with open(path, 'r', encoding='utf-8', errors='ignore') as f:
        return np.array([float(line.strip()) for line in f if line.strip()])

# ==================== 3. 主处理流程 ====================
def main():
    base_dir = os.path.join("data", "20260618")
    out_dir = os.path.join(base_dir, "切片波形")
    os.makedirs(out_dir, exist_ok=True)
    
    print(f"开始处理 820 到 829 的压力与压电数据...")
    print(f"数据目录: {base_dir}")
    print(f"输出目录: {out_dir}")
    
    all_data = {}
    
    for idx in range(820, 830):
        # 匹配对应编号的文件
        meta_pattern = os.path.join(base_dir, f"*_{idx}.txt")
        meta_files = glob.glob(meta_pattern)
        if not meta_files:
            print(f"[警告] 未找到编号为 {idx} 的 metadata 文件。")
            continue
            
        meta_path = meta_files[0]
        # 推导数据文件路径
        press_path = meta_path.replace(".txt", "_1.txt")
        pzt_path = meta_path.replace(".txt", "_b.txt")
        
        if not (os.path.exists(press_path) and os.path.exists(pzt_path)):
            print(f"[警告] 编号 {idx} 的数据文件 (_1.txt 或 _b.txt) 不完整，跳过。")
            continue
            
        try:
            # 1. 解析参数
            y_pos, z_pos, y_rate, z_rate, hp, lp, pd5, pd6 = parse_metadata(meta_path)
            
            if y_pos is None or z_pos is None:
                print(f"[错误] 无法从 {os.path.basename(meta_path)} 中解析出开始位置，跳过。")
                continue
                
            # 2. 读取数据
            prs = load_data_file(press_path)
            pzt = load_data_file(pzt_path)
            
            # 3. 切片数据（从下降段开始到数据结束）
            prs_sliced = prs[y_pos:]
            pzt_sliced = pzt[z_pos:]
            
            # 4. 生成时间轴（秒）
            t_prs = np.arange(len(prs_sliced)) / y_rate
            t_pzt = np.arange(len(pzt_sliced)) / z_rate
            
            all_data[idx] = {
                't_prs': t_prs,
                'prs': prs_sliced,
                't_pzt': t_pzt,
                'pzt': pzt_sliced,
                'hp': hp,
                'lp': lp,
                'pd5': pd5,
                'pd6': pd6,
                'y_pos': y_pos,
                'z_pos': z_pos,
                'y_rate': y_rate,
                'z_rate': z_rate,
                'meta_name': os.path.basename(meta_path)
            }
            print(f"[成功] 编号 {idx}: 压力切片长度={len(prs_sliced)}, 压电切片长度={len(pzt_sliced)}，血压={hp}/{lp}，pd5={pd5}，pd6={pd6}")
            
        except Exception as e:
            print(f"[错误] 处理编号 {idx} 时发生异常: {e}")
            
    if not all_data:
        print("未成功加载任何数据，退出。")
        return
        
    # ==================== 4. 绘制合并的对比图（压力全部叠在子图1，压电全部叠在子图2） ====================
    print("\n正在生成合并的对比图 (压力叠在子图1，压电叠在子图2，并以827的pd5为基准对齐)...")
    fig, axes = plt.subplots(2, 1, figsize=(13, 8), sharex=False)
    
    # 查找参考数据 827 的压力曲线，作为对齐基准
    ref_idx = 827
    ref_prs = None
    ref_t_prs = None
    if ref_idx in all_data:
        ref_data = all_data[ref_idx]
        ref_prs = ref_data['prs']
        ref_t_prs = ref_data['t_prs']
        print(f"找到参考样本 {ref_idx}，其起始压力为 {ref_prs[0]:.4f} mmHg。将以此压力曲线对齐其它样本的起始点。")
    else:
        print(f"[警告] 未在加载的数据中找到参考样本 {ref_idx}，无法进行对齐！")
        
    lines_prs = []
    lines_pzt = []
    lines_pd5 = []
    lines_pd6 = []
    labels = []
    
    # 绘制曲线
    for i, (idx, data) in enumerate(sorted(all_data.items())):
        color = PREMIUM_COLORS[i % len(PREMIUM_COLORS)]
        hp, lp = data['hp'], data['lp']
        pd5, pd6 = data['pd5'], data['pd6']
        z_pos, z_rate = data['z_pos'], data['z_rate']
        label_text = f"编号 {idx} ({hp}/{lp})"
        
        # 计算该样本需要平移的时间（X轴位移量）
        # 目标：将本样本的第一个压力点对齐到 827 压力曲线中对应相同压力值的时间位置
        shift = 0.0
        if ref_prs is not None and ref_t_prs is not None:
            p_start = data['prs'][0]
            # 自变量为升序才能用于 np.interp，因为 ref_prs 是降温/降压段单调下降，故需升序排列
            sort_idx = np.argsort(ref_prs)
            shift = np.interp(p_start, ref_prs[sort_idx], ref_t_prs[sort_idx])
            print(f"  编号 {idx}: 起始压力={p_start:.4f} mmHg，对齐位移量={shift:.4f} 秒")
            
        t_prs_aligned = data['t_prs'] + shift
        t_pzt_aligned = data['t_pzt'] + shift
        
        # 子图 1: 压力数据重叠
        l_prs, = axes[0].plot(t_prs_aligned, data['prs'], color=color, alpha=0.85, lw=1.8, label=label_text)
        lines_prs.append(l_prs)
        
        # 子图 2: 压电数据重叠
        l_pzt, = axes[1].plot(t_pzt_aligned, data['pzt'], color=color, alpha=0.85, lw=1.2, label=label_text)
        lines_pzt.append(l_pzt)
        
        # 绘制对齐后的 pd5, pd6 指示竖线
        l_pd5 = None
        if pd5 is not None:
            t_pd5_aligned = (pd5 / z_rate) + shift
            l_pd5 = axes[1].axvline(t_pd5_aligned, color=color, linestyle=':', alpha=0.5, lw=1.2)
        lines_pd5.append(l_pd5)
        
        l_pd6 = None
        if pd6 is not None:
            t_pd6_aligned = (pd6 / z_rate) + shift
            l_pd6 = axes[1].axvline(t_pd6_aligned, color=color, linestyle='-.', alpha=0.5, lw=1.2)
        lines_pd6.append(l_pd6)
        
        labels.append(label_text)
        
    # 子图 1 (压力) 美化
    axes[0].set_title(f"820-829 所有样本压力数据对比 (子图 1, 以 {ref_idx} 的压力曲线为对齐基准)", fontsize=13, fontweight='bold')
    axes[0].set_ylabel("压力幅值 (Arbitrary Units)", fontsize=11)
    axes[0].grid(True, linestyle='--', alpha=0.4)
    
    # 子图 2 (压电) 美化
    axes[1].set_title(f"820-829 所有样本压电数据对比 (子图 2, 以 {ref_idx} 的压力曲线为对齐基准)", fontsize=13, fontweight='bold')
    axes[1].set_xlabel("时间 (秒)", fontsize=12)
    axes[1].set_ylabel("压电幅值 (Arbitrary Units)", fontsize=11)
    axes[1].grid(True, linestyle='--', alpha=0.4)
    axes[1].text(0.02, 0.95, "点线 (:): pd5 | 点划线 (-.): pd6", transform=axes[1].transAxes,
                 fontsize=10, fontweight='bold', color='black',
                 bbox=dict(facecolor='white', alpha=0.85, edgecolor='gray', boxstyle='round,pad=0.3'))
    
    # 调整布局，右侧留出空间给勾选框
    plt.tight_layout()
    fig.subplots_adjust(right=0.83)
    
    # 添加 Matplotlib CheckButtons 控件
    from matplotlib.widgets import CheckButtons
    rax = plt.axes([0.85, 0.35, 0.13, 0.35])  # [左, 下, 宽, 高]
    visibility = [True] * len(labels)
    check = CheckButtons(rax, labels, visibility)
    
    # 彩色化复选框文字，使之与波形颜色一致，方便识别
    for i, label_text in enumerate(check.labels):
        color = PREMIUM_COLORS[i % len(PREMIUM_COLORS)]
        label_text.set_color(color)
        label_text.set_fontweight('bold')
        
    # 定义复选框回调函数
    def toggle_visibility(label):
        index = labels.index(label)
        visible = not lines_prs[index].get_visible()
        lines_prs[index].set_visible(visible)
        lines_pzt[index].set_visible(visible)
        if lines_pd5[index] is not None:
            lines_pd5[index].set_visible(visible)
        if lines_pd6[index] is not None:
            lines_pd6[index].set_visible(visible)
        fig.canvas.draw_idle()
        
    check.on_clicked(toggle_visibility)
    
    combined_out = os.path.join(base_dir, "sliced_820_829_combined.png")
    plt.savefig(combined_out, dpi=150)
    print(f"已保存合并对比图至：{combined_out}")
    print("正在打开交互式窗口，您可以在右侧勾选控制每条数据的显示/隐藏，拖拽和缩放查看波形...")
    plt.show()  # 弹出窗口进行交互
    plt.close()
    print("\n所有处理已完成！")

if __name__ == "__main__":
    main()
