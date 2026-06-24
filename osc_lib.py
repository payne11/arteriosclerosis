# -*- coding: utf-8 -*-
"""
示波法(oscillometric)MAP/SBP/DBP 规范提取。
流程贴近教科书:
  1) 放气段去基线得压力振荡;
  2) 逐拍取峰峰值 -> 示波包络 OMWE(振幅 vs 袖带压);
  3) 包络插值+平滑,峰值处袖带压 = MAP(亚 mmHg);
  4) 升/降侧达到 rs/rd*峰幅 处的压力 = SBP/DBP(比率可标定)。
"""
import numpy as np
from scipy import signal
from scipy.signal import find_peaks


def deflation(prs, yali, prate, pulse):
    beat = int(prate * 60 / max(pulse, 30))
    defl = np.asarray(prs[yali:], float)
    if len(defl) < beat * 3:
        return None
    base = signal.medfilt(defl, beat * 2 | 1)   # 缓降斜坡
    return base, defl - base, beat


def omwe(prs, yali, prate, pulse):
    """逐拍峰峰值包络: 返回 (袖带压数组, 振幅数组)"""
    r = deflation(prs, yali, prate, pulse)
    if r is None:
        return None
    base, osc, beat = r
    pk, _ = find_peaks(osc, distance=int(beat * 0.6),
                       prominence=max(osc.std() * 0.3, 1e-9))
    pk = pk[pk > beat]                            # 跳过放气起始瞬态
    P, A = [], []
    for p in pk:
        a0, b0 = max(0, p - beat // 2), min(len(osc), p + beat // 2)
        seg = osc[a0:b0]
        P.append(float(base[p])); A.append(float(seg.max() - seg.min()))
    if len(P) < 5:
        return None
    return np.array(P), np.array(A)


def beat_peaks(prs, yali, prate, pulse):
    """每拍峰/谷: 返回 dict(峰位置 峰值 谷位置 谷值 峰谷振幅 最大振幅下标)，位置为_1样本"""
    r = deflation(prs, yali, prate, pulse)
    if r is None:
        return None
    base, osc, beat = r
    pk, _ = find_peaks(osc, distance=int(beat * 0.6),
                       prominence=max(osc.std() * 0.3, 1e-9))
    pk = pk[pk > beat]
    if len(pk) < 3:
        return None
    cpos, cval, tpos, tval = [], [], [], []
    for p in pk:
        w0, w1 = max(0, p - beat // 2), min(len(osc), p + beat // 2)
        seg = osc[w0:w1]
        ci = p; ti = w0 + int(np.argmin(seg))      # 峰=检测点, 谷=拍内最小
        cpos.append(ci); cval.append(osc[ci]); tpos.append(ti); tval.append(osc[ti])
    cval = np.array(cval); tval = np.array(tval); amp = cval - tval
    return dict(cpos=yali + np.array(cpos), cval=cval,
                tpos=yali + np.array(tpos), tval=tval,
                amp=amp, imax=int(np.argmax(amp)))


def envelope_grid(P, A, step=0.5, smooth_mmHg=6.0):
    """把散点包络插值到等距压力网格并平滑"""
    o = np.argsort(P); Pa, Aa = P[o], A[o]
    # 同压力多拍取均值
    uP, idx = np.unique(np.round(Pa / step) * step, return_inverse=True)
    uA = np.array([Aa[idx == i].mean() for i in range(len(uP))])
    if len(uP) < 5:
        return None
    grid = np.arange(uP.min(), uP.max() + step, step)
    Ai = np.interp(grid, uP, uA)
    w = max(3, int(smooth_mmHg / step)) | 1
    if len(Ai) > w:
        Ai = signal.savgol_filter(Ai, w, 2)
    return grid, Ai


def analyze(prs, yali, prate, pulse, rs=0.55, rd=0.85):
    """返回 dict: map/amax/sbp/dbp/grid/Ai, 失败返回 None"""
    e = omwe(prs, yali, prate, pulse)
    if e is None:
        return None
    g = envelope_grid(*e)
    if g is None:
        return None
    grid, Ai = g
    ip = int(np.argmax(Ai)); amax = float(Ai[ip]); map_p = float(grid[ip])

    def cross(side, ratio):
        tgt = ratio * amax
        rng = range(ip, len(grid)) if side == "sys" else range(ip, -1, -1)
        prev = ip
        for i in rng:
            if Ai[i] <= tgt:
                if Ai[i] != Ai[prev]:
                    f = (tgt - Ai[prev]) / (Ai[i] - Ai[prev])
                    return float(grid[prev] + f * (grid[i] - grid[prev]))
                return float(grid[i])
            prev = i
        return np.nan

    return dict(map=map_p, amax=amax, sbp=cross("sys", rs), dbp=cross("dia", rd),
                grid=grid, Ai=Ai, env_p=e[0], env_a=e[1])


def map_canonical(prs, yali, prate, pulse):
    """规范MAP(与可视化/最大波峰一致): 最大振幅那一拍 -> (袖带压, _1样本位置)"""
    r = deflation(prs, yali, prate, pulse)
    bp = beat_peaks(prs, yali, prate, pulse)
    if r is None or bp is None:
        return None
    base = r[0]
    p1 = int(bp["cpos"][bp["imax"]])
    j = min(len(base) - 1, max(0, p1 - int(yali)))
    return float(base[j]), p1


def map_position(prs, yali, prate, pulse):
    """返回 (MAP压力, MAP在_1.txt的样本位置)"""
    a = analyze(prs, yali, prate, pulse)
    r = deflation(prs, yali, prate, pulse)
    if a is None or r is None:
        return None
    base = r[0]
    idxs = np.where(base <= a["map"])[0]          # 放气段压力首次≤MAP处
    if len(idxs) == 0:
        return None
    return a["map"], int(yali) + int(idxs[0])


def envelope_shape(a):
    """从规范示波包络(grid, Ai)算形状特征: 宽度/偏度/峰度/面积/不对称等"""
    grid, Ai, amax, map_p = a["grid"], a["Ai"], a["amax"], a["map"]
    w = Ai - Ai.min(); s = w.sum()
    f = {}
    f["示波包络_峰幅"] = float(amax)
    _trapz = getattr(np, "trapezoid", np.trapz)
    f["示波包络_面积"] = float(_trapz(Ai, grid)) if len(grid) > 1 else np.nan
    half = Ai >= 0.5 * amax
    f["示波包络_半高宽"] = float(grid[half].max() - grid[half].min()) if half.sum() >= 2 else np.nan
    if s > 0:
        mu = float((grid * w).sum() / s)
        var = float(((grid - mu) ** 2 * w).sum() / s)
        sd = np.sqrt(var) if var > 0 else np.nan
        f["示波包络_质心压力"] = mu
        f["示波包络_标准差"] = float(sd) if np.isfinite(sd) else np.nan
        f["示波包络_偏度"] = float(((grid - mu) ** 3 * w).sum() / s / sd ** 3) if sd and sd > 0 else np.nan
        f["示波包络_峰度"] = float(((grid - mu) ** 4 * w).sum() / s / sd ** 4 - 3) if sd and sd > 0 else np.nan
    else:
        f.update({k: np.nan for k in ["示波包络_质心压力", "示波包络_标准差", "示波包络_偏度", "示波包络_峰度"]})
    # 不对称: 半高处 高压侧宽 / 低压侧宽 (MAP 两侧)
    if half.sum() >= 2:
        hp_side = grid[half].max() - map_p; lp_side = map_p - grid[half].min()
        f["示波包络_不对称比"] = float(hp_side / lp_side) if lp_side > 0 else np.nan
    else:
        f["示波包络_不对称比"] = np.nan
    return f


def ratio_at(grid, Ai, amax, map_p, pressure, side):
    """给定一个袖带压, 返回该处幅值/峰幅 (用于标定比率)"""
    if not np.isfinite(pressure):
        return np.nan
    a = float(np.interp(pressure, grid, Ai))
    return a / amax if amax > 0 else np.nan
