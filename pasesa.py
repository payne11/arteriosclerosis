# -*- coding: utf-8 -*-
"""
PASESA 类指标 API / AVI 的算法复现(相对值;绝对标定为厂商私有,不强求一致)。
  API: 减压段 容积V vs 袖带压P 用 arctan 拟合, API = 1/B
  AVI: 袖带压>SBP 段的脉搏波求导(速度波), AVI = (反射峰Vr/前向峰Vf)*20
仅用袖带压 _1.txt。
"""
import numpy as np
from scipy import signal
from scipy.signal import find_peaks
from scipy.optimize import curve_fit
import osc_lib


def compute_api(prs, yali, prate, pulse):
    """返回 dict(api, P, V, Vfit, popt, r2) 或 None"""
    yali = int(yali)
    e = osc_lib.omwe(prs, yali, prate, pulse)
    if e is None:
        return None
    P, A = e
    o = np.argsort(-P)                     # 袖带压由高到低
    Ps, As = P[o], A[o]
    V = np.cumsum(As)                      # 累积容积(压力降低 -> 容积增大)
    # 归一化便于拟合
    Pn = (Ps - Ps.mean()) / (Ps.std() + 1e-9)
    Vn = (V - V.min()) / (V.ptp() + 1e-9)

    def model(x, a, b, c, d):
        return a * np.arctan(b * x + c) + d

    p0 = [Vn.ptp() / np.pi * 2, -1.0, 0.0, Vn.mean()]
    try:
        popt, _ = curve_fit(model, Pn, Vn, p0=p0, maxfev=20000)
    except Exception:
        return None
    a, b, c, d = popt
    # 还原到原始压力单位: b_real = b / std(P)
    b_real = b / (Ps.std() + 1e-9)
    api = float(1.0 / abs(b_real)) if b_real != 0 else np.nan
    fit = model(Pn, *popt) * (V.ptp() + 1e-9) + V.min()
    ss_res = np.sum((V - fit) ** 2); ss_tot = np.sum((V - V.mean()) ** 2)
    r2 = float(1 - ss_res / ss_tot) if ss_tot > 0 else np.nan
    return dict(api=api, P=Ps, V=V, Vfit=fit, popt=popt, r2=r2)


def compute_asi(prs, yali, prate, pulse, flat_tol=0.05, beat_ma=3, smooth_mmHg=12.0):
    """ASI(梯形平坦部宽度法): 包络顶 ±flat_tol 内的袖带压跨度 × 10
       beat_ma: 按拍序"移动加算"窗(拍数); smooth_mmHg: 包络压力域平滑窗
       返回 dict(asi, width, grid, Ai, lo, hi, ip, amax, p_lo, p_hi) 或 None"""
    yali = int(yali)
    e = osc_lib.omwe(prs, yali, prate, pulse)          # 逐拍波幅-压力包络
    if e is None:
        return None
    P, A = e
    if beat_ma >= 2 and len(A) >= beat_ma:             # 移动加算(按拍序滑动平均)
        A = np.convolve(A, np.ones(beat_ma) / beat_ma, mode="same")
    g = osc_lib.envelope_grid(P, A, smooth_mmHg=smooth_mmHg)   # 插值+压力域平滑
    if g is None:
        return None
    grid, Ai = g
    amax = float(Ai.max()); ip = int(np.argmax(Ai))
    thr = (1.0 - flat_tol) * amax                       # 峰值的 95%(±5%)
    lo = ip
    while lo - 1 >= 0 and Ai[lo - 1] >= thr:            # 含峰的连续平坦段
        lo -= 1
    hi = ip
    while hi + 1 < len(Ai) and Ai[hi + 1] >= thr:
        hi += 1

    def cross(i_in, i_out):                             # 阈值交叉点线性插值(亚mmHg)
        if i_out < 0 or i_out >= len(Ai) or Ai[i_out] == Ai[i_in]:
            return float(grid[i_in])
        f = (thr - Ai[i_in]) / (Ai[i_out] - Ai[i_in])
        return float(grid[i_in] + f * (grid[i_out] - grid[i_in]))

    p_lo = cross(lo, lo - 1); p_hi = cross(hi, hi + 1)
    width = float(abs(p_hi - p_lo))
    return dict(asi=width * 10, width=width, grid=grid, Ai=Ai,
                lo=lo, hi=hi, ip=ip, amax=amax, p_lo=p_lo, p_hi=p_hi)


def asi_signals(prs, yali, prate, pulse):
    """ASI 时间域视图: 放气段 原始压力 + 滤波后压力震荡 + 平坦部对应时间段"""
    yali = int(yali); beat = int(prate * 60 / max(pulse, 30))
    defl = np.asarray(prs[yali:], float)
    if len(defl) < beat * 2:
        return None
    base = signal.medfilt(defl, beat * 2 | 1); osc = defl - base
    t = np.arange(len(defl)) / prate
    a = compute_asi(prs, yali, prate, pulse)
    t_lo = t_hi = None
    if a:
        def tof(p):                                   # 放气压力单调下降, 首次≤p 的时间
            idx = np.where(base <= p)[0]
            return float(t[idx[0]]) if len(idx) else None
        t_hi = tof(a["p_hi"]); t_lo = tof(a["p_lo"])
    # 示波包络: 逐拍峰=上包络, 逐拍谷=下包络(时间域)
    bp = osc_lib.beat_peaks(prs, yali, prate, pulse)
    env = None
    if bp is not None:
        env = dict(tc=(bp["cpos"] - yali) / prate, up=bp["cval"],
                   tt=(bp["tpos"] - yali) / prate, lo=bp["tval"])
    return dict(t=t, raw=defl, osc=osc, t_hi=t_hi, t_lo=t_lo, asi=a, env=env)


def compute_avi(prs, yali, prate, pulse, sbp, n_near=5):
    """取刚好在SBP之上、最靠近SBP的 n_near 拍(最强最干净)平均, 返回 dict 或 None"""
    yali = int(yali)
    beat = int(prate * 60 / max(pulse, 30))
    defl = np.asarray(prs[yali:], float)
    if len(defl) < beat * 3:
        return None
    base = signal.medfilt(defl, beat * 2 | 1); osc = defl - base
    pk, _ = find_peaks(osc, distance=int(beat * 0.6),
                       prominence=max(osc.std() * 0.3, 1e-9))
    above = [p for p in pk if p > beat and base[p] > sbp]
    pk = sorted(above, key=lambda p: base[p])[:n_near]        # 最靠近SBP的 n_near 拍
    if len(pk) < 2:
        allpk, _ = find_peaks(osc, distance=int(beat * 0.6))
        pk = sorted([p for p in allpk if p > beat], key=lambda p: -base[p])[:4]
    # 逐拍 脚点->下一脚点 自适应切片(避免固定长度切进下一拍), 再重采样到统一长度
    segs = []; sel_pk = []; sel_foot = []; sel_end = []
    for p in sorted(pk):
        f0 = max(0, p - beat // 2) + int(np.argmin(osc[max(0, p - beat // 2):p + 1]))   # 峰前脚点
        f1 = p + int(np.argmin(osc[p:min(len(osc), p + beat)]))                          # 峰后(下一)脚点
        if f1 - f0 >= beat // 3:
            segs.append(osc[f0:f1]); sel_pk.append(int(p)); sel_foot.append(int(f0)); sel_end.append(int(f1))
    if len(segs) < 1:
        return None
    L = int(np.median([len(s) for s in segs]))                # 公共长度=各拍中位长
    waves = [np.interp(np.linspace(0, len(s) - 1, L), np.arange(len(s)), s) for s in segs]
    rep = np.mean(waves, axis=0); rep = rep - rep.min()       # 代表脉搏波
    beat = L                                                  # 后续按重采样长度
    vel = np.gradient(signal.savgol_filter(rep, max(5, beat // 20) | 1, 2))
    ivf = int(np.argmax(vel))                          # 前向峰 Vf = 速度正峰(上升沿)
    hi = min(len(vel), ivf + int(beat * 0.5))          # Vr = 其后负向最深谷(峰底)
    if hi - ivf < 2:
        return None
    ivr = ivf + int(np.argmin(vel[ivf:hi]))
    vf = float(vel[ivf]); vr = float(abs(vel[ivr]))    # Vr 取谷深(绝对值)
    avi = float((vr / vf) * 20) if vf > 0 else np.nan
    t_ms = np.arange(len(rep)) / prate * 1000
    return dict(avi=avi, t_ms=t_ms, wave=rep, vel=vel, vf=vf, vr=vr,
                ivf=ivf, ivr=ivr, nbeat=len(waves), waves=waves,
                sel_pk=np.array(sel_pk), sel_foot=np.array(sel_foot),
                sel_end=np.array(sel_end), sbp=float(sbp))


# ---------- 验证: 784 ----------
if __name__ == "__main__":
    import os, re, sys
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    for fn in ["Microsoft YaHei", "SimHei", "SimSun"]:
        try:
            font_manager.findfont(fn, fallback_to_default=False)
            plt.rcParams["font.sans-serif"] = [fn]; break
        except Exception:
            pass
    plt.rcParams["axes.unicode_minus"] = False
    base = r"D:\blood_pressure\8128_650\data\20260609"
    main = os.path.join(base, "6008926030010014_20260608164106_784.txt")
    d = {}
    for line in open(main, encoding="utf-8", errors="ignore"):
        m = re.match(r"\s*my_flash_struct\.(\w+)\s*=\s*([-\d.]+)", line)
        if m: d[m.group(1)] = float(m.group(2))
        for k, pat in [("prate", r"cs1237_press\].CS1237_rate\s*=\s*([\d.]+)"),
                       ("yali", r"stat_pos_yali\s*=\s*([\d.]+)")]:
            mm = re.search(pat, line)
            if mm: d[k] = float(mm.group(1))
    prs = np.array([float(x) for x in open(main[:-4] + "_1.txt", encoding="utf-8", errors="ignore").read().split()])
    pulse = abs(d.get("pulse_audio", 75)); sbp = d.get("hp_audio", 109)
    api = compute_api(prs, d["yali"], d["prate"], pulse)
    avi = compute_avi(prs, d["yali"], d["prate"], pulse, sbp)
    fig, ax = plt.subplots(1, 2, figsize=(13, 5))
    if api:
        ax[0].plot(api["P"], api["V"], "o", ms=3, label="容积V(累积包络)")
        ax[0].plot(api["P"], api["Vfit"], "r-", lw=2, label="arctan拟合")
        ax[0].invert_xaxis()
        ax[0].set_title(f"API={api['api']:.1f}  (拟合R²={api['r2']:.3f})")
        ax[0].set_xlabel("袖带压 (mmHg)"); ax[0].set_ylabel("累积容积(任意单位)")
        ax[0].legend(); ax[0].grid(alpha=0.3)
    if avi:
        a2 = ax[1]; a2.plot(avi["t_ms"], avi["wave"], "b-", label="脉搏波(>SBP)")
        a3 = a2.twinx(); a3.plot(avi["t_ms"], avi["vel"], "g-", alpha=0.7, label="速度波dP/dt")
        a3.plot(avi["t_ms"][avi["ivf"]], avi["vel"][avi["ivf"]], "v", color="k", ms=10)
        a3.plot(avi["t_ms"][avi["ivr"]], avi["vel"][avi["ivr"]], "^", color="r", ms=10)
        a3.annotate(f"Vf={avi['vf']:.3f}", (avi["t_ms"][avi["ivf"]], avi["vel"][avi["ivf"]]),
                    textcoords="offset points", xytext=(0, -20))
        a3.annotate(f"Vr={avi['vr']:.3f}", (avi["t_ms"][avi["ivr"]], avi["vel"][avi["ivr"]]),
                    textcoords="offset points", xytext=(0, 10), color="r")
        a2.set_title(f"AVI=(Vr/Vf)*20={avi['avi']:.1f}  (用{avi['nbeat']}拍平均)")
        a2.set_xlabel("时间 (ms)"); a2.set_ylabel("脉搏波"); a3.set_ylabel("速度 dP/dt", color="g")
        a2.grid(alpha=0.3)
    fig.tight_layout()
    out = os.path.join(base, "切片波形", "_pasesa_784.png")
    fig.savefig(out, dpi=120)
    print(f"API={api['api'] if api else None}  AVI={avi['avi'] if avi else None}")
    print("saved:", out)
