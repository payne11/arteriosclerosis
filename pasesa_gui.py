# -*- coding: utf-8 -*-
"""
PASESA 指标(API / AVI)可视化界面 —— 独立工具，不影响 annotate_pg。
左: 记录列表(编号 人名 年龄 API AVI) + API/AVI–年龄散点
右上: API 拟合(容积V vs 袖带压 + arctan)
右下: AVI(脉搏波 + 速度波 + Vf/Vr)
用法: python pasesa_gui.py [base目录] [xlsx路径]
"""
import sys, os, re, numpy as np
import annotate_gui as core
import pasesa
import pyqtgraph as pg
from PySide6 import QtWidgets, QtGui, QtCore

records, base = core.records, core.base
pg.setConfigOptions(antialias=True, background="w", foreground="k")


def parse_yp(rec):
    yali, prate = 0, 639.0
    for line in open(os.path.join(base, rec["file"]), encoding="utf-8", errors="ignore"):
        m = re.search(r"stat_pos_yali\s*=\s*([\d.]+)", line)
        if m: yali = int(float(m.group(1)))
        m2 = re.search(r"cs1237_press\].CS1237_rate\s*=\s*([\d.]+)", line)
        if m2: prate = float(m2.group(1))
    return yali, prate

_cache = {}
def compute(rec):
    n = rec["num"]
    if n in _cache:
        return _cache[n]
    ap = av = asi = None
    try:
        prs = core.load_wave(os.path.join(base, rec["file"].replace(".txt", "_1.txt")))
        yali, prate = parse_yp(rec); pulse = rec.get("pulse") or 75
        ap = pasesa.compute_api(prs, yali, prate, pulse)
        av = pasesa.compute_avi(prs, yali, prate, pulse, rec.get("hpv") or 110)
        asi = pasesa.compute_asi(prs, yali, prate, pulse)
    except Exception:
        pass
    _cache[n] = (ap, av, asi)
    return ap, av, asi

_sigcache = {}
def signals(rec):
    n = rec["num"]
    if n in _sigcache:
        return _sigcache[n]
    s = None
    try:
        prs = core.load_wave(os.path.join(base, rec["file"].replace(".txt", "_1.txt")))
        yali, prate = parse_yp(rec)
        s = pasesa.asi_signals(prs, yali, prate, rec.get("pulse") or 75)
    except Exception:
        pass
    _sigcache[n] = s
    return s

def agev(rec):
    return core._agenum(rec)

def listlabel(rec):
    ap, av, asi = compute(rec)
    a = agev(rec); ag = "--" if a is None else f"{int(a)}"
    api = f"{ap['api']:.0f}" if ap else "--"
    avi = f"{av['avi']:.1f}" if av else "--"
    asv = f"{asi['asi']:.0f}" if asi else "--"
    return f"{rec['num']} {rec['name']:<3s} {ag}岁 ASI={asv:>4s} API={api:>4s} AVI={avi:>5s}"


class Main(QtWidgets.QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("PASESA 指标 (API / AVI) 可视化")
        self.resize(1440, 860)
        self.idx = 0
        self._build()
        self.compute_ranges()
        self.load()

    def rec(self): return records[self.idx]

    def compute_ranges(self):
        """扫全部记录, 算 压力震荡/累积容积/脉搏波/速度 的全局上下限, 固定坐标轴"""
        o, V, w, vv = [], [], [], []
        for r in records:
            ap, av, asi = compute(r); s = signals(r)
            if s is not None:
                o += [float(s["osc"].min()), float(s["osc"].max())]
            if ap:
                V += [float(ap["V"].min()), float(ap["V"].max())]
            if av:
                w += [0.0, float(av["wave"].max())]
                for bw in av.get("waves", []):
                    w.append(float((bw - bw.min()).max()))
                vv += [float(av["vel"].min()), float(av["vel"].max())]
        def rng(x, pad=0.08):
            if not x: return (0.0, 1.0)
            lo, hi = min(x), max(x); m = (hi - lo) * pad or 0.01
            return lo - m, hi + m
        self.rng = dict(osc=rng(o), V=rng(V), wave=rng(w), vel=rng(vv))

    def _build(self):
        cw = QtWidgets.QWidget(); self.setCentralWidget(cw)
        h = QtWidgets.QHBoxLayout(cw)
        left = QtWidgets.QWidget(); left.setFixedWidth(430)
        lv = QtWidgets.QVBoxLayout(left); h.addWidget(left)
        lv.addWidget(QtWidgets.QLabel("记录列表  (编号 人名 年龄 API AVI)"))
        self.lst = QtWidgets.QListWidget(); self.lst.setFont(QtGui.QFont("Consolas", 10))
        for r in records:
            self.lst.addItem(listlabel(r))
        self.lst.currentRowChanged.connect(self.on_pick)
        lv.addWidget(self.lst, 3)
        nav = QtWidgets.QHBoxLayout(); lv.addLayout(nav)
        for t, f in [("◀ 上一条", self.prev), ("下一条 ▶", self.next)]:
            b = QtWidgets.QPushButton(t); b.clicked.connect(f); nav.addWidget(b)
        self.status = QtWidgets.QLabel(""); self.status.setWordWrap(True)
        self.status.setStyleSheet("color:#063;"); lv.addWidget(self.status)
        srow = QtWidgets.QHBoxLayout(); lv.addLayout(srow)
        srow.addWidget(QtWidgets.QLabel("散点纵轴:"))
        self.metric_cb = QtWidgets.QComboBox(); self.metric_cb.addItems(["ASI", "API", "AVI"])
        self.metric_cb.currentTextChanged.connect(lambda *_: self.draw_scatter())
        srow.addWidget(self.metric_cb); srow.addStretch(1)
        self.sc = pg.PlotWidget(); self.sc.setMinimumHeight(250)
        self.sc.showGrid(x=True, y=True, alpha=0.3)
        self.sc_all = pg.ScatterPlotItem(size=9, brush=pg.mkBrush(140, 140, 140, 180), pen=None)
        self.sc_cur = pg.ScatterPlotItem(size=15, brush=pg.mkBrush(220, 30, 30), pen=None)
        self.sc.addItem(self.sc_all); self.sc.addItem(self.sc_cur)
        lv.addWidget(self.sc, 2)

        gl = pg.GraphicsLayoutWidget(); h.addWidget(gl, 1)
        # ASI 时间域: 原始压力(左轴) + 滤波后压力震荡(右轴) + 平坦部时间段(黄)
        self.ps = gl.addPlot(row=0, col=0); self.ps.showGrid(x=True, y=True, alpha=0.25)
        self.ps.setLabel("bottom", "时间 (s)"); self.ps.setLabel("left", "原始压力 (mmHg)")
        self.raw_c = self.ps.plot(pen=pg.mkPen((30, 100, 220), width=1.5))
        self.asi_region = pg.LinearRegionItem(brush=(255, 190, 0, 70), pen=pg.mkPen((230, 150, 0), width=1),
                                              movable=False)
        self.ps.addItem(self.asi_region)
        self.ps.showAxis("right"); self.ps.getAxis("right").setLabel("压力震荡 (mmHg)", color="#e69500")
        self.osc_vb2 = pg.ViewBox(); self.ps.scene().addItem(self.osc_vb2)
        self.ps.getAxis("right").linkToView(self.osc_vb2); self.osc_vb2.setXLink(self.ps)
        self.osc_c2 = pg.PlotDataItem(pen=pg.mkPen(230, 150, 0, 90, width=1))  # 整条震荡(淡, 背景)
        self.osc_vb2.addItem(self.osc_c2)
        # 示波包络(上/下)
        self.env_up = pg.PlotDataItem(pen=pg.mkPen((180, 0, 0), width=2))
        self.env_lo = pg.PlotDataItem(pen=pg.mkPen((180, 0, 0), width=2, style=QtCore.Qt.DashLine))
        self.osc_vb2.addItem(self.env_up); self.osc_vb2.addItem(self.env_lo)
        self.slice_curves = []                                # AVI 各选中切片(不同颜色)
        self.ps.getViewBox().sigResized.connect(
            lambda: self.osc_vb2.setGeometry(self.ps.getViewBox().sceneBoundingRect()))
        # SBP 线 + AVI 选中拍的位置(绿色区/竖线)在原始压力图上标出
        self.sbp_line = pg.InfiniteLine(angle=0, pen=pg.mkPen((20, 150, 20), width=1, style=QtCore.Qt.DashLine),
                                        label="SBP", labelOpts={"color": "#149014"})
        self.ps.addItem(self.sbp_line)
        self.sel_marks = pg.ScatterPlotItem(size=10, symbol="d", brush=pg.mkBrush(20, 150, 20),
                                            pen=pg.mkPen("k"))
        self.ps.addItem(self.sel_marks)

        self.pa = gl.addPlot(row=1, col=0); self.pa.showGrid(x=True, y=True, alpha=0.25)
        self.pa.setLabel("bottom", "袖带压 (mmHg)"); self.pa.setLabel("left", "累积容积")
        self.pa.getViewBox().invertX(True)
        self.api_pts = pg.ScatterPlotItem(size=5, brush=pg.mkBrush(30, 100, 220), pen=None)
        self.api_fit = self.pa.plot(pen=pg.mkPen((220, 30, 30), width=2))
        self.pa.addItem(self.api_pts)

        self.pv = gl.addPlot(row=2, col=0); self.pv.showGrid(x=True, y=True, alpha=0.25)
        self.pv.setLabel("bottom", "时间 (ms)"); self.pv.setLabel("left", "脉搏波")
        self.pv.showAxis("right"); self.pv.getAxis("right").setLabel("速度 dP/dt", color="#2a8")
        self.vel_vb = pg.ViewBox(); self.pv.scene().addItem(self.vel_vb)
        self.pv.getAxis("right").linkToView(self.vel_vb); self.vel_vb.setXLink(self.pv)
        self.beats_c = self.pv.plot(pen=pg.mkPen((150, 150, 150, 120), width=1), connect="finite")  # 各选中拍(淡)
        self.wave_c = self.pv.plot(pen=pg.mkPen((30, 100, 220), width=2.2))                          # 平均波(粗)
        self.vel_c = pg.PlotDataItem(pen=pg.mkPen((40, 170, 130), width=1.5))
        self.vf_pt = pg.ScatterPlotItem(size=14, symbol="t", brush=pg.mkBrush("k"))
        self.vr_pt = pg.ScatterPlotItem(size=14, symbol="t1", brush=pg.mkBrush(220, 30, 30))
        for it in (self.vel_c, self.vf_pt, self.vr_pt):
            self.vel_vb.addItem(it)
        self.pv.getViewBox().sigResized.connect(
            lambda: self.vel_vb.setGeometry(self.pv.getViewBox().sceneBoundingRect()))

    def load(self):
        rec = self.rec(); ap, av, asi = compute(rec); sig = signals(rec)
        if sig is not None:
            self.raw_c.setData(sig["t"], sig["raw"]); self.osc_c2.setData(sig["t"], sig["osc"])
            self.osc_vb2.setGeometry(self.ps.getViewBox().sceneBoundingRect())
            self.osc_vb2.setYRange(*self.rng["osc"], padding=0)   # 固定全局上下限
            if sig.get("env"):                          # 示波包络 上/下
                e = sig["env"]
                self.env_up.setData(e["tc"], e["up"]); self.env_lo.setData(e["tt"], e["lo"])
            else:
                self.env_up.setData([], []); self.env_lo.setData([], [])
            if sig["t_lo"] is not None and sig["t_hi"] is not None:
                self.asi_region.setRegion([sig["t_hi"], sig["t_lo"]])  # 平坦部对应时间段
                self.asi_region.show()
            else:
                self.asi_region.hide()
            self.ps.setTitle(f"ASI = 平坦部宽度×10 = {asi['asi']:.0f}   "
                             f"(平坦部 {asi['width']:.1f} mmHg → 黄色时间段)" if asi else "ASI: 无法计算")
            # AVI 选中拍标注: SBP 线 + 绿色菱形(选中拍峰在原始压力上的位置)
            # 清除旧的切片曲线
            for c in self.slice_curves:
                self.osc_vb2.removeItem(c)
            self.slice_curves = []
            if av is not None and "sel_pk" in av and len(av["sel_pk"]):
                self.sbp_line.setValue(av["sbp"]); self.sbp_line.show()
                ts = av["sel_pk"] * (sig["t"][1] - sig["t"][0])     # 索引×采样间隔=秒
                ys = sig["raw"][av["sel_pk"]]
                self.sel_marks.setData(ts, ys); self.sel_marks.show()
                # 每个选中切片(脚点->下一脚点)在震荡波上用不同颜色画出
                n = len(av["sel_foot"])
                for i in range(n):
                    a0 = int(av["sel_foot"][i]); b0 = int(av["sel_end"][i])
                    idx = np.arange(a0, min(b0, len(sig["t"])))
                    col = pg.intColor(i, hues=max(n, 6))
                    c = pg.PlotDataItem(sig["t"][idx], sig["osc"][idx], pen=pg.mkPen(col, width=2))
                    self.osc_vb2.addItem(c); self.slice_curves.append(c)
            else:
                self.sbp_line.hide(); self.sel_marks.setData([], [])
        else:
            self.raw_c.setData([], []); self.osc_c2.setData([], []); self.ps.setTitle("ASI: 无信号")
            self.sbp_line.hide(); self.sel_marks.setData([], [])
        if ap:
            self.api_pts.setData(ap["P"], ap["V"]); self.api_fit.setData(ap["P"], ap["Vfit"])
            self.pa.setYRange(*self.rng["V"], padding=0)          # 固定全局上下限
            self.pa.setTitle(f"API = {ap['api']:.1f}   (arctan拟合 R²={ap['r2']:.3f})")
        else:
            self.api_pts.setData([], []); self.api_fit.setData([], []); self.pa.setTitle("API: 无法计算")
        if av:
            # 各选中拍(淡灰, 用 NaN 分隔连成一条)
            bx, by = [], []
            for w in av.get("waves", []):
                bx += list(av["t_ms"]) + [np.nan]; by += list(w - w.min()) + [np.nan]
            self.beats_c.setData(bx, by)
            self.wave_c.setData(av["t_ms"], av["wave"]); self.vel_c.setData(av["t_ms"], av["vel"])
            self.pv.setYRange(*self.rng["wave"], padding=0)       # 脉搏波 固定上下限
            self.vf_pt.setData([av["t_ms"][av["ivf"]]], [av["vel"][av["ivf"]]])
            self.vr_pt.setData([av["t_ms"][av["ivr"]]], [av["vel"][av["ivr"]]])
            self.vel_vb.setGeometry(self.pv.getViewBox().sceneBoundingRect())
            self.vel_vb.setYRange(*self.rng["vel"], padding=0)    # 速度 固定上下限
            self.pv.setTitle(f"AVI = (Vr/Vf)×20 = {av['avi']:.1f}   "
                             f"Vf={av['vf']:.3f}  Vr={av['vr']:.3f}  ({av['nbeat']}拍)")
        else:
            for c in (self.wave_c, self.vel_c, self.beats_c): c.setData([], [])
            self.vf_pt.setData([], []); self.vr_pt.setData([], []); self.pv.setTitle("AVI: 无法计算")
        a = agev(rec)
        self.status.setText(f"[{self.idx+1}/{len(records)}] 编号{rec['num']} {rec['name']} "
                            f"{'' if a is None else str(int(a))+'岁'}  "
                            f"血压 {rec.get('hpv','?'):.0f}/{rec.get('lpv','?'):.0f}")
        self.lst.blockSignals(True); self.lst.setCurrentRow(self.idx); self.lst.blockSignals(False)
        self.draw_scatter()

    def _yval(self, ap, av, asi, key):
        if key == "ASI": return asi["asi"] if asi else None
        if key == "API": return ap["api"] if ap else None
        return av["avi"] if av else None

    def draw_scatter(self):
        key = self.metric_cb.currentText()
        xs, ys = [], []
        for r in records:
            ap, av, asi = compute(r); a = agev(r)
            v = self._yval(ap, av, asi, key)
            if a is not None and v is not None and np.isfinite(v):
                xs.append(a); ys.append(v)
        self.sc_all.setData(xs, ys)
        ap, av, asi = compute(self.rec()); a = agev(self.rec())
        cv = self._yval(ap, av, asi, key)
        self.sc_cur.setData([a] if (a is not None and cv is not None) else [],
                            [cv] if (a is not None and cv is not None) else [])
        self.sc.setLabel("bottom", "年龄"); self.sc.setLabel("left", key)

    def on_pick(self, row):
        if row >= 0: self.idx = row; self.load()
    def prev(self): self.idx = max(0, self.idx-1); self.load()
    def next(self): self.idx = min(len(records)-1, self.idx+1); self.load()


if __name__ == "__main__":
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv)
    w = Main(); w.show(); app.exec()
