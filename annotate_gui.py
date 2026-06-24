# -*- coding: utf-8 -*-
"""
脉搏波中心位置 手动标注 GUI（高压 / 最大波峰 / 低压）

用法:
    python annotate_gui.py [base目录] [xlsx路径]
    例: python annotate_gui.py "D:\\blood_pressure\\8128_650\\data\\20260609"
    默认 base = FT9/20260605

界面:
    左侧   记录列表(点选跳转)、标注点单选、吸附开关、导航/重置/保存按钮
    右上   完整波形(点击设当前选中点)
    右下   选中点附近放大视图(点击精确定位)、matplotlib 工具栏可缩放
快捷键: 1/2/3 选点  , . 微调  n/p 翻页  s 保存  r 重置
输出:   <base>/切片波形/人工标注位置.csv
"""
import os, sys, re, numpy as np, pandas as pd
from scipy import signal
import osc_lib
import matplotlib
CHECK = bool(os.environ.get("ANNOTATE_CHECK"))
matplotlib.use("Agg" if CHECK else "TkAgg")
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from matplotlib import font_manager

for fn in ["Microsoft YaHei", "SimHei", "SimSun"]:
    try:
        font_manager.findfont(fn, fallback_to_default=False)
        plt.rcParams["font.sans-serif"] = [fn]; break
    except Exception:
        continue
plt.rcParams["axes.unicode_minus"] = False

base = sys.argv[1] if len(sys.argv) > 1 else r"D:\blood_pressure\FT9\20260605"
xlsx = sys.argv[2] if len(sys.argv) > 2 else os.path.join(base, "血压数据汇总_含位置.xlsx")
outdir = os.path.join(base, "切片波形"); os.makedirs(outdir, exist_ok=True)
out_csv = os.path.join(outdir, "人工标注位置.csv")

LABELS = ["高压", "最大波峰", "低压"]
MODES = ["高压", "最大波峰", "低压", "高压谷", "高压峰"]
COLOR = {"高压": "#d62728", "最大波峰": "#2ca02c", "低压": "#1f77b4"}
def MAIN_OF(m):
    return "高压" if m in ("高压", "高压谷", "高压峰") else m
ZHALF = 400          # 放大视图半宽(样本)
SNAP_R = 20          # 吸附搜索半径(样本)

df = pd.read_excel(xlsx)
def col(*ks):
    for c in df.columns:
        if all(k in str(c) for k in ks): return c

def load_wave(path):
    return np.array([float(x) for x in open(path, encoding="utf-8", errors="ignore").read().split()])

RATE_DEFAULT = 610.306091308594
def get_pzt_rate(main_path):
    try:
        for line in open(main_path, encoding="utf-8", errors="ignore"):
            m = re.search(r"cs1237_pzt\].CS1237_rate\s*=\s*([\d.]+)", line)
            if m: return float(m.group(1))
    except Exception:
        pass
    return RATE_DEFAULT

def _smooth(y, w):
    return np.convolve(y, np.ones(w)/w, mode="same") if w >= 3 else y

def upstroke_k(off, seg, half):
    """以选点(off=0)为基准：附近最深谷 -> 其后第一个峰 的上升沿斜率，返回(谷idx,峰idx,k)"""
    n = len(seg)
    if n < 5: return None
    ci = int(np.argmin(np.abs(off)))            # 选点(中心)索引
    r = max(8, int(half * 0.2))                 # 选点附近窗口
    lo = max(0, ci - r); hi = min(n - 1, ci + r)
    tr = lo + int(np.argmin(seg[lo:hi+1]))      # 谷：原始数据最深点(精确)
    sm = _smooth(seg, 5)                         # 轻平滑只用于判断上升方向
    i = tr
    while i + 1 < n and sm[i+1] >= sm[i]: i += 1
    a = max(tr + 1, i - 3); b = min(n, i + 4)   # 峰：回到原始数据精确定位
    pk = a + int(np.argmax(seg[a:b]))
    if pk <= tr: return None
    return tr, pk, (seg[pk]-seg[tr])/(off[pk]-off[tr])

def _fnum(v, d=np.nan):
    try: return float(v)
    except (TypeError, ValueError): return d

def parse_txt_file(path):
    hp, lp, hp_audio, lp_audio, pulse_audio = 100, 50, np.nan, np.nan, 75
    try:
        for line in open(path, encoding="utf-8", errors="ignore"):
            m_hp = re.search(r"my_flash_struct\.hp\s*=\s*([\d.]+)", line)
            if m_hp: hp = int(float(m_hp.group(1)))
            m_lp = re.search(r"my_flash_struct\.lp\s*=\s*([\d.]+)", line)
            if m_lp: lp = int(float(m_lp.group(1)))
            m_hpa = re.search(r"my_flash_struct\.hp_audio\s*=\s*([\d.]+)", line)
            if m_hpa: hp_audio = float(m_hpa.group(1))
            m_lpa = re.search(r"my_flash_struct\.lp_audio\s*=\s*([\d.]+)", line)
            if m_lpa: lp_audio = float(m_lpa.group(1))
            m_pls = re.search(r"my_flash_struct\.pulse_audio\s*=\s*([\d.]+)", line)
            if m_pls: pulse_audio = float(m_pls.group(1))
    except Exception:
        pass
    return hp, lp, hp_audio, lp_audio, pulse_audio

# Check which format we are using
is_new_format = False
if len(df) > 0 and any("波形id" in str(x) for x in df.iloc[0]):
    df.columns = [str(x).strip() for x in df.iloc[0]]
    df = df.iloc[1:].reset_index(drop=True)
    is_new_format = True
elif any("波形id" in str(c) for c in df.columns):
    is_new_format = True

records = []
if is_new_format:
    import glob
    file_map = {}
    for p in glob.glob(os.path.join(base, "*.txt")):
        basename = os.path.basename(p)
        m = re.match(r"^(.+)_(\d+)\.txt$", basename)
        if m:
            prefix, fid = m.group(1), int(m.group(2))
            b_file = f"{prefix}_{fid}_b.txt"
            w_file = f"{prefix}_{fid}_1.txt"
            if os.path.exists(os.path.join(base, b_file)) and os.path.exists(os.path.join(base, w_file)):
                file_map[fid] = {
                    "file": basename,
                    "bpath": os.path.join(base, b_file),
                    "wpath": os.path.join(base, w_file),
                }
    
    for fid in sorted(file_map.keys()):
        info = file_map[fid]
        fn = info["file"]
        bpath = info["bpath"]
        
        hp, lp, hp_audio, lp_audio, pulse_audio = parse_txt_file(os.path.join(base, fn))
        
        name = "未知"
        age = ""
        for _, row in df.iterrows():
            id_str = str(row.get("波形id号", ""))
            ids = [int(x) for x in re.findall(r"\d+", id_str)]
            if fid in ids:
                name = str(row.get("姓名", "未知"))
                age = row.get("年龄", "")
                break
                
        rate = get_pzt_rate(os.path.join(base, fn))
        pulse = abs(_fnum(pulse_audio, 0)) or 75
        half = int(round(rate * 60 / pulse)) if pulse else 500
        hpv = _fnum(hp_audio)
        lpv = _fnum(lp_audio)
        pp = hpv - lpv if not (np.isnan(hpv) or np.isnan(lpv)) else np.nan
        
        records.append(dict(num=fid, name=name, file=fn,
                            bpath=bpath, hp=hp, lp=lp,
                            age=age, pulse=pulse, rate=rate, half=half,
                            hpv=hpv, lpv=lpv, pp=pp))
else:
    C_NUM, C_NAME = col("编号"), col("人名")
    C_HP, C_LP, C_FILE = col("高压", "位置"), col("低压", "位置"), col("文件名")
    C_PULSE, C_AGE = col("脉搏"), col("年龄")
    C_HPV = col("高压", "收缩") or col("高压", "压")
    C_LPV = col("低压", "舒张") or col("低压", "压")
    
    for _, r in df.iterrows():
        fn = str(r[C_FILE]); bpath = os.path.join(base, fn.replace(".txt", "_b.txt"))
        if not os.path.exists(bpath):
            continue
        pulse = abs(_fnum(r[C_PULSE], 0)) if C_PULSE else 0
        rate = get_pzt_rate(os.path.join(base, fn))
        half = int(round(rate * 60 / pulse)) if pulse else 500
        age = r[C_AGE] if C_AGE is not None else ""
        hpv = _fnum(r[C_HPV]) if C_HPV is not None else np.nan
        lpv = _fnum(r[C_LPV]) if C_LPV is not None else np.nan
        pp = hpv - lpv if not (np.isnan(hpv) or np.isnan(lpv)) else np.nan
        records.append(dict(num=int(r[C_NUM]), name=str(r[C_NAME]), file=fn,
                            bpath=bpath, hp=int(r[C_HP]), lp=int(r[C_LP]),
                            age=age, pulse=pulse, rate=rate, half=half,
                            hpv=hpv, lpv=lpv, pp=pp))

wave_cache = {}
def get_wave(rec):
    if rec["bpath"] not in wave_cache:
        wave_cache[rec["bpath"]] = load_wave(rec["bpath"])
    return wave_cache[rec["bpath"]]

def map_peak_pos(rec):
    """最大波峰默认位置 = 规范示波法MAP在_1.txt的位置，按长度比例换算到_b.txt"""
    p1 = os.path.join(base, rec["file"].replace(".txt", "_1.txt"))
    main = os.path.join(base, rec["file"])
    if not os.path.exists(p1):
        return None
    try:
        prs = load_wave(p1)
        yali, prate = 0, 639.0
        for line in open(main, encoding="utf-8", errors="ignore"):
            m = re.search(r"stat_pos_yali\s*=\s*([\d.]+)", line)
            if m: yali = int(float(m.group(1)))
            m2 = re.search(r"cs1237_press\].CS1237_rate\s*=\s*([\d.]+)", line)
            if m2: prate = float(m2.group(1))
        bp = osc_lib.beat_peaks(prs, yali, prate, rec.get("pulse", 75) or 75)
        if bp is None:
            return None
        p1_idx = int(bp["cpos"][bp["imax"]])               # 最大振幅那一拍的峰位置
        lenb = len(get_wave(rec))
        b_idx = int(round(p1_idx*(lenb-1)/(len(prs)-1)))   # 按长度比例换算到_b
        return max(0, min(lenb-1, b_idx))
    except Exception:
        return None

def pressure_osc(rec):
    """返回(x_in_b样本, 压力震荡mmHg)：_1放气段去基线的振荡，横轴换算到_b样本坐标"""
    p1 = os.path.join(base, rec["file"].replace(".txt", "_1.txt"))
    main = os.path.join(base, rec["file"])
    if not os.path.exists(p1):
        return None
    try:
        prs = load_wave(p1)
        yali, prate = 0, 639.0
        for line in open(main, encoding="utf-8", errors="ignore"):
            m = re.search(r"stat_pos_yali\s*=\s*([\d.]+)", line)
            if m: yali = int(float(m.group(1)))
            m2 = re.search(r"cs1237_press\].CS1237_rate\s*=\s*([\d.]+)", line)
            if m2: prate = float(m2.group(1))
        pulse = rec.get("pulse", 75) or 75; beat = int(prate*60/max(pulse, 30))
        defl = prs[yali:]
        if len(defl) < beat*3:
            return None
        basep = signal.medfilt(defl, beat*2 | 1); osc = defl-basep
        lenb = len(get_wave(rec))
        x_b = (yali+np.arange(len(defl)))*(lenb-1)/(len(prs)-1)
        return x_b, osc
    except Exception:
        return None

def beat_peaks_b(rec):
    """每拍压力振荡峰: 返回(x_in_b样本, 峰处振荡值mmHg, 最大振幅峰的下标)"""
    p1 = os.path.join(base, rec["file"].replace(".txt", "_1.txt"))
    main = os.path.join(base, rec["file"])
    if not os.path.exists(p1):
        return None
    try:
        prs = load_wave(p1)
        yali, prate = 0, 639.0
        for line in open(main, encoding="utf-8", errors="ignore"):
            m = re.search(r"stat_pos_yali\s*=\s*([\d.]+)", line)
            if m: yali = int(float(m.group(1)))
            m2 = re.search(r"cs1237_press\].CS1237_rate\s*=\s*([\d.]+)", line)
            if m2: prate = float(m2.group(1))
        bp = osc_lib.beat_peaks(prs, yali, prate, rec.get("pulse", 75) or 75)
        if bp is None:
            return None
        lenb = len(get_wave(rec)); ratio = (lenb-1)/(len(prs)-1)
        bp["xc"] = bp["cpos"]*ratio        # 峰 x(_b坐标)
        bp["xt"] = bp["tpos"]*ratio        # 谷 x(_b坐标)
        return bp
    except Exception:
        return None

def default_ann(rec):
    w = get_wave(rec)
    mp = map_peak_pos(rec)                          # 最大波峰 = 示波法MAP位置
    if mp is None:                                  # 缺 _1 时回退到原 argmax
        slo, shi = sorted((rec["hp"], rec["lp"]))
        slo = max(0, slo); shi = min(len(w)-1, shi)
        mp = slo + int(np.argmax(w[slo:shi+1]))
    return {"高压": rec["hp"], "最大波峰": mp, "低压": rec["lp"]}

ann = {}
if os.path.exists(out_csv):
    pdf = pd.read_csv(out_csv)
    pmap = {int(r["编号"]): r for _, r in pdf.iterrows()}
else:
    pmap = {}
def _cell(row, *names):
    """从一行里按多个候选列名取值(兼容新旧 csv 格式)，取不到返回 None"""
    for nm in names:
        if nm in row.index and pd.notna(row[nm]):
            return int(row[nm])
    return None

for rec in records:
    n = rec["num"]; row = pmap.get(n)
    hp = mid = lp = None
    if row is not None:
        hp = _cell(row, "高压位置_手动", "高压位置")
        mid = _cell(row, "最大波峰位置_手动", "最大波峰位置")
        lp = _cell(row, "低压位置_手动", "低压位置")
    if None not in (hp, mid, lp):
        ann[n] = {"高压": hp, "最大波峰": mid, "低压": lp}
    else:
        ann[n] = default_ann(rec)

def _agenum(rec):
    age = rec.get("age", "")
    try:
        a = float(age)
        return None if np.isnan(a) else a
    except (TypeError, ValueError):
        return None

# 高压 k 的谷/峰手动覆盖(None=自动)
man_hp = {rec["num"]: {"谷": None, "峰": None} for rec in records}
for rec in records:
    n = rec["num"]
    if n in pmap:
        for kk, cc in [("谷", "高压谷_手动"), ("峰", "高压峰_手动")]:
            if cc in pmap[n].index:
                v = pmap[n][cc]
                if pd.notna(v): man_hp[n][kk] = int(v)

def kpoints(rec, lab):
    """返回(谷绝对idx, 峰绝对idx, k)。高压可被 man_hp 手动覆盖。"""
    w = get_wave(rec); pos = ann[rec["num"]][lab]; half = rec["half"]
    lo = max(0, pos-half); hi = min(len(w), pos+half+1)
    uk = upstroke_k(np.arange(lo, hi)-pos, w[lo:hi], half)
    atr = lo+uk[0] if uk else None
    apk = lo+uk[1] if uk else None
    if lab == "高压":
        m = man_hp[rec["num"]]
        tr = m["谷"] if m["谷"] is not None else atr
        pk = m["峰"] if m["峰"] is not None else apk
    else:
        tr, pk = atr, apk
    if tr is None or pk is None or pk == tr:
        return None
    return tr, pk, (w[pk]-w[tr])/(pk-tr)

def hp_k(rec):
    r = kpoints(rec, "高压")
    return r[2] if r else None

def list_label(rec):
    age = rec.get("age", "")
    age_s = ("--" if age in ("", None) or (isinstance(age, float) and np.isnan(age))
             else f"{int(float(age))}")
    bp = "--/--"; pp = "--"
    if not np.isnan(rec.get("hpv", np.nan)) and not np.isnan(rec.get("lpv", np.nan)):
        bp = f"{int(rec['hpv'])}/{int(rec['lpv'])}"; pp = f"{int(rec['pp'])}"
    k = hp_k(rec); ks = f"{k:.3g}" if k is not None else "--"
    # 编号 人名 年龄 高压/低压 压差 k
    return f"{rec['num']} {rec['name']:<3s} {age_s}岁 {bp:>7s} Δ{pp:>3s} k={ks}"

def save():
    rows = []
    for r in records:
        n = r["num"]; kp = kpoints(r, "高压")
        rows.append({"编号": n, "人名": r["name"], "文件名": r["file"],
                     "高压位置_手动": ann[n]["高压"],
                     "最大波峰位置_手动": ann[n]["最大波峰"],
                     "低压位置_手动": ann[n]["低压"],
                     "高压谷_手动": man_hp[n]["谷"], "高压峰_手动": man_hp[n]["峰"],
                     "高压谷_用": kp[0] if kp else "", "高压峰_用": kp[1] if kp else "",
                     "高压k": round(kp[2], 6) if kp else ""})
    pd.DataFrame(rows).to_csv(out_csv, index=False, encoding="utf-8-sig")


def snap(w, pos, r=SNAP_R):
    lo = max(0, pos-r); hi = min(len(w), pos+r+1)
    seg = w[lo:hi]; mu = seg.mean()
    i_mx = lo + int(np.argmax(seg)); i_mn = lo + int(np.argmin(seg))
    return i_mx if abs(w[i_mx]-mu) >= abs(w[i_mn]-mu) else i_mn


class FigPart:
    """与 Tk 无关的绘图部分，便于无界面自检。"""
    def __init__(self):
        self.fig = Figure(figsize=(12, 7.2))
        self.ax = self.fig.add_subplot(2, 1, 1)
        self.axz = self.fig.add_subplot(2, 1, 2)
        self.idx = 0; self.mode = "高压"; self.snap_on = False
        self.fig.canvas_draw = lambda: None

    def rec(self): return records[self.idx]

    def redraw(self):
        rec = self.rec(); w = get_wave(rec); a = ann[rec["num"]]
        main = MAIN_OF(self.mode)
        self.ax.clear(); self.axz.clear()
        self.ax.plot(np.arange(len(w)), w, color="0.55", lw=0.6)
        for lab in LABELS:
            pos = a[lab]; sel = (lab == main)
            self.ax.axvline(pos, color=COLOR[lab], lw=2.2 if sel else 1.1,
                            ls="-" if sel else "--")
            if 0 <= pos < len(w):
                self.ax.plot(pos, w[pos], "o", color=COLOR[lab], ms=6)
            self.ax.text(pos, self.ax.get_ylim()[1], f" {lab}={pos}",
                         color=COLOR[lab], fontsize=8, va="top", rotation=90)
        age = rec.get("age", "")
        age_s = ("" if age in ("", None) or (isinstance(age, float) and np.isnan(age))
                 else f" {int(float(age))}岁")
        self.ax.set_title(f"[{self.idx+1}/{len(records)}] 编号{rec['num']} {rec['name']}{age_s}"
                          f"   选中:【{self.mode}】", fontsize=11)
        self.ax.set_ylabel("幅值"); self.ax.grid(alpha=0.3)
        # 主点的 K 值谷/峰(高压可手动覆盖)
        kp = kpoints(rec, main); ktri = kpki = kval = None
        man = man_hp[rec["num"]]
        if kp:
            ktri, kpki, kval = kp
            self.ax.plot([ktri, kpki], [w[ktri], w[kpki]], color="k", lw=1.6)
        # 编辑目标(放大视图中心)
        if self.mode == "高压谷" and ktri is not None: etarget = ktri
        elif self.mode == "高压峰" and kpki is not None: etarget = kpki
        else: etarget = a[main]
        lo = max(0, etarget-ZHALF); hi = min(len(w), etarget+ZHALF)
        self.axz.plot(np.arange(lo, hi), w[lo:hi], color=COLOR[main], lw=1.0)
        self.axz.axvline(etarget, color="0.4", ls=":", lw=1.0)
        ktxt = ""
        if kp:
            tcol = "red" if main == "高压" and man["谷"] is not None else "k"
            pcol = "red" if main == "高压" and man["峰"] is not None else "k"
            self.axz.plot([ktri, kpki], [w[ktri], w[kpki]], color="k", lw=1.6)
            self.axz.plot(ktri, w[ktri], "v", color=tcol,
                          ms=12 if self.mode == "高压谷" else 9)
            self.axz.plot(kpki, w[kpki], "^", color=pcol,
                          ms=12 if self.mode == "高压峰" else 9)
            self.axz.annotate(f"谷={w[ktri]:.4f}\n@{ktri}"
                              + ("(手动)" if tcol == "red" else ""),
                              (ktri, w[ktri]), textcoords="offset points",
                              xytext=(-4, -28), fontsize=8, ha="center", color=tcol)
            self.axz.annotate(f"峰={w[kpki]:.4f}\n@{kpki}"
                              + ("(手动)" if pcol == "red" else ""),
                              (kpki, w[kpki]), textcoords="offset points",
                              xytext=(4, 10), fontsize=8, ha="center", color=pcol)
            self.axz.text(0.02, 0.95, f"k = {kval:.4g}", transform=self.axz.transAxes,
                          ha="left", va="top", fontsize=13, fontweight="bold", color="k",
                          bbox=dict(boxstyle="round,pad=0.3", fc="#fff7cc", ec="0.4"))
        self.axz.set_title(f"放大: 选中【{self.mode}】  (谷{ktri}→峰{kpki})", fontsize=10)
        self.axz.set_xlabel("样本索引 (_b)"); self.axz.set_ylabel("幅值")
        self.axz.grid(alpha=0.3)
        self.fig.tight_layout()
        self.fig.canvas.draw_idle()

    def set_pos(self, x, which_ax):
        w = get_wave(self.rec()); pos = int(round(x))
        pos = max(0, min(len(w)-1, pos))
        if self.snap_on:
            pos = snap(w, pos)
        n = self.rec()["num"]
        if self.mode in LABELS:
            ann[n][self.mode] = pos
        elif self.mode == "高压谷":
            man_hp[n]["谷"] = pos
        elif self.mode == "高压峰":
            man_hp[n]["峰"] = pos


if CHECK:
    fp = FigPart(); fp.redraw(); save()
    fp.fig.savefig(os.path.join(outdir, "_gui_preview.png"), dpi=90)
    print(f"自检OK: {len(records)} 条, 预览+csv 已生成")
    sys.exit(0)


# ===================== Tkinter 界面 =====================
import tkinter as tk
from tkinter import ttk
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk


class App(FigPart):
    def __init__(self, root):
        super().__init__()
        self.root = root
        root.title("脉搏波中心位置标注工具")
        root.geometry("1480x860")

        left = ttk.Frame(root, padding=8, width=440)
        left.pack(side="left", fill="y"); left.pack_propagate(False)
        right = ttk.Frame(root); right.pack(side="right", fill="both", expand=True)

        ttk.Label(left, text="记录列表  (编号 人名 年龄 高/低压 压差Δ k)",
                  font=("", 10, "bold")).pack(anchor="w")
        self.lb = tk.Listbox(left, width=46, height=20, exportselection=False,
                             font=("Consolas", 10))
        for i, r in enumerate(records):
            self.lb.insert("end", list_label(r))
        self.lb.pack(fill="x")
        self.lb.bind("<<ListboxSelect>>", self.on_pick)

        ttk.Separator(left).pack(fill="x", pady=6)
        ttk.Label(left, text="标注点 (1~5)", font=("", 10, "bold")).pack(anchor="w")
        self.modevar = tk.StringVar(value="高压")
        labtext = {"高压": "1. 高压", "最大波峰": "2. 最大波峰", "低压": "3. 低压",
                   "高压谷": "4. 高压-谷值(手动)", "高压峰": "5. 高压-峰值(手动)"}
        for lab in MODES:
            ttk.Radiobutton(left, text=labtext[lab], value=lab,
                            variable=self.modevar, command=self.on_mode).pack(anchor="w")

        self.snapvar = tk.BooleanVar(value=False)
        ttk.Checkbutton(left, text="吸附到局部极值", variable=self.snapvar,
                        command=self.on_snap).pack(anchor="w", pady=4)

        self.lockvar = tk.BooleanVar(value=False)
        ttk.Checkbutton(left, text="🔒 锁定(只看不改)", variable=self.lockvar,
                        command=self.refresh).pack(anchor="w", pady=2)

        ttk.Separator(left).pack(fill="x", pady=6)
        nav = ttk.Frame(left); nav.pack(fill="x")
        ttk.Button(nav, text="◀ 上一条(p)", command=self.prev).pack(side="left", expand=True, fill="x")
        ttk.Button(nav, text="下一条(n) ▶", command=self.next).pack(side="left", expand=True, fill="x")
        und = ttk.Frame(left); und.pack(fill="x")
        ttk.Button(und, text="↶ 撤销(Ctrl+Z)", command=self.undo).pack(side="left", expand=True, fill="x")
        ttk.Button(und, text="重做(Ctrl+Y) ↷", command=self.redo).pack(side="left", expand=True, fill="x")
        ttk.Button(left, text="重置为默认(r)", command=self.reset).pack(fill="x", pady=2)
        ttk.Button(left, text="保存 CSV (s)", command=self.do_save).pack(fill="x", pady=2)
        self.status = ttk.Label(left, text="", foreground="green", wraplength=180)
        self.status.pack(anchor="w", pady=6)
        ttk.Label(left, text="左键: 在上图或下图点击\n设置当前选中点位置",
                  foreground="#555").pack(anchor="w")

        kframe = ttk.LabelFrame(left, text="散点关系图")
        kframe.pack(fill="both", expand=True, pady=6)
        selrow = ttk.Frame(kframe); selrow.pack(fill="x")
        ttk.Label(selrow, text="纵轴:").pack(side="left")
        self.plotvar = tk.StringVar(value="高压k")
        ttk.Combobox(selrow, textvariable=self.plotvar, width=14, state="readonly",
                     values=["高压k", "压差"]).pack(side="left", padx=4)
        self.plotvar.trace_add("write", lambda *a: self.update_kplot())
        self.kfig = Figure(figsize=(3.6, 3.0))
        self.kax = self.kfig.add_subplot(111)
        self.kcanvas = FigureCanvasTkAgg(self.kfig, master=kframe)
        self.kcanvas.get_tk_widget().pack(fill="both", expand=True)

        self.canvas = FigureCanvasTkAgg(self.fig, master=right)
        self.canvas.get_tk_widget().pack(fill="both", expand=True)
        NavigationToolbar2Tk(self.canvas, right)
        self.canvas.mpl_connect("button_press_event", self.on_click)
        self.canvas.mpl_connect("key_press_event", self.on_key)

        # 撤销/重做
        self.undo_stack = []; self.redo_stack = []
        self.num2idx = {r["num"]: i for i, r in enumerate(records)}
        root.bind_all("<Control-z>", lambda e: self.undo())
        root.bind_all("<Control-y>", lambda e: self.redo())
        root.bind_all("<Control-Z>", lambda e: self.redo())   # Ctrl+Shift+Z

        self.lb.selection_set(0)
        self.refresh()

    def push_undo(self):
        """改动前记录当前记录的中心点 + 高压谷/峰覆盖 状态"""
        num = self.rec()["num"]
        self.undo_stack.append((num, dict(ann[num]), dict(man_hp[num])))
        if len(self.undo_stack) > 200:
            self.undo_stack.pop(0)
        self.redo_stack.clear()

    def _restore(self, src, dst):
        if not src:
            return
        num, state, mstate = src.pop()
        dst.append((num, dict(ann[num]), dict(man_hp[num])))
        ann[num] = state; man_hp[num] = mstate
        self.idx = self.num2idx[num]
        self.lb.selection_clear(0, "end"); self.lb.selection_set(self.idx); self.lb.see(self.idx)
        self.refresh(); save()

    def undo(self): self._restore(self.undo_stack, self.redo_stack)
    def redo(self): self._restore(self.redo_stack, self.undo_stack)

    # ---- 事件 ----
    def refresh(self):
        self.snap_on = self.snapvar.get()
        self.mode = self.modevar.get()
        self.redraw()
        # 更新当前行的列表标签(高压 k 可能变化)
        i = self.idx
        if self.lb.get(i) != list_label(self.rec()):
            self.lb.delete(i); self.lb.insert(i, list_label(self.rec()))
            self.lb.selection_clear(0, "end"); self.lb.selection_set(i)
        a = ann[self.rec()["num"]]
        kp = kpoints(self.rec(), "高压")
        kinfo = f"\n高压k={kp[2]:.4g} (谷{kp[0]}→峰{kp[1]})" if kp else ""
        lock = "  🔒只看不改" if self.lockvar.get() else ""
        self.status.config(
            text=f"高压={a['高压']}  最大波峰={a['最大波峰']}  低压={a['低压']}{lock}{kinfo}",
            foreground="gray" if self.lockvar.get() else "green")
        self.update_kplot()

    def _yval(self, r):
        metric = self.plotvar.get()
        if metric == "压差":
            v = r.get("pp", np.nan)
            return None if (v is None or np.isnan(v)) else float(v)
        return hp_k(r)

    def update_kplot(self):
        self.kax.clear()
        metric = self.plotvar.get()
        xs, ys = [], []
        for r in records:
            ag = _agenum(r); yv = self._yval(r)
            if ag is not None and yv is not None:
                xs.append(ag); ys.append(yv)
        if xs:
            self.kax.scatter(xs, ys, s=18, c="#888", edgecolors="none")
        cr = self.rec(); ca = _agenum(cr); cy = self._yval(cr)
        if ca is not None and cy is not None:
            self.kax.scatter([ca], [cy], s=60, c="red", zorder=3)
        self.kax.set_xlabel("年龄", fontsize=9)
        self.kax.set_ylabel("压差 (mmHg)" if metric == "压差" else "高压 k", fontsize=9)
        self.kax.set_title(f"{metric} – 年龄", fontsize=9)
        self.kax.tick_params(labelsize=8); self.kax.grid(alpha=0.3)
        self.kfig.tight_layout()
        self.kcanvas.draw_idle()

    def on_pick(self, e):
        sel = self.lb.curselection()
        if sel:
            self.idx = sel[0]; self.refresh()

    def on_mode(self): self.refresh()
    def on_snap(self): self.snap_on = self.snapvar.get()

    def on_click(self, e):
        if e.button != 1 or e.xdata is None: return
        if self.lockvar.get(): return                       # 锁定：只看不改
        tb = getattr(self.canvas, "toolbar", None)
        if tb is not None and getattr(tb, "mode", ""): return  # 缩放/平移时不改标记
        if e.inaxes in (self.ax, self.axz):
            self.push_undo(); self.set_pos(e.xdata, e.inaxes); self.refresh()

    def on_key(self, e):
        k = e.key
        if k in ("1", "2", "3", "4", "5"):
            self.modevar.set(MODES[int(k)-1]); self.refresh()
        elif k == ".": self.nudge(1)
        elif k == ",": self.nudge(-1)
        elif k == "n": self.next()
        elif k == "p": self.prev()
        elif k == "r": self.reset()
        elif k == "s": self.do_save()

    def nudge(self, d):
        n = self.rec()["num"]; w = get_wave(self.rec())
        kp = kpoints(self.rec(), MAIN_OF(self.mode))
        self.push_undo()
        if self.mode == "高压谷":
            cur = man_hp[n]["谷"] if man_hp[n]["谷"] is not None else (kp[0] if kp else None)
            if cur is not None: man_hp[n]["谷"] = max(0, min(len(w)-1, cur+d))
        elif self.mode == "高压峰":
            cur = man_hp[n]["峰"] if man_hp[n]["峰"] is not None else (kp[1] if kp else None)
            if cur is not None: man_hp[n]["峰"] = max(0, min(len(w)-1, cur+d))
        else:
            ann[n][self.mode] = max(0, min(len(w)-1, ann[n][self.mode]+d))
        self.refresh()

    def _goto(self, i):
        save(); self.idx = i
        self.lb.selection_clear(0, "end"); self.lb.selection_set(i); self.lb.see(i)
        self.refresh()

    def next(self): self._goto(min(len(records)-1, self.idx+1))
    def prev(self): self._goto(max(0, self.idx-1))
    def reset(self):
        self.push_undo()
        n = self.rec()["num"]
        ann[n] = default_ann(self.rec())
        man_hp[n] = {"谷": None, "峰": None}     # 谷/峰恢复自动
        self.refresh()
    def do_save(self):
        save(); self.status.config(text=f"已保存 -> {out_csv}")


if __name__ == "__main__":
    root = tk.Tk()
    app = App(root)
    root.mainloop()
