import os
import itertools
import matplotlib as mpl
import matplotlib._mathtext as _mathtext
import matplotlib.pyplot as plt
import numpy as np

MM = 1 / 25.4
W1, W2 = 89 * MM, 183 * MM
W_TEXT = 160 * MM
FS, FS_PANEL = 8, 9
NPJ = os.environ.get("ET_FIG_TARGET", "grl") == "npj"
W_DESIGN_MM = 160.0
W_FIG_MM = 170.0 if NPJ else 160.0
XS = W_FIG_MM / W_DESIGN_MM
LW_MIN = 1.0 if NPJ else 0.0
if NPJ:
    W_TEXT = W_FIG_MM * MM

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "Nimbus Sans", "DejaVu Sans"],
    "svg.fonttype": "none", "pdf.fonttype": 42,
    "mathtext.default": "regular",
    "font.size": FS, "axes.titlesize": FS, "axes.labelsize": FS,
    "xtick.labelsize": FS, "ytick.labelsize": FS, "legend.fontsize": FS, "legend.title_fontsize": FS,
    "axes.spines.right": False, "axes.spines.top": False,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5, "xtick.major.pad": 2.0, "ytick.major.pad": 2.0,
    "axes.titlepad": 3.0, "axes.labelpad": 2.0,
    "lines.linewidth": 1.0, "legend.frameon": False,
    "savefig.dpi": 600,
})
if NPJ:
    mpl.rcParams.update({"axes.linewidth": 1.0, "xtick.major.width": 1.0, "ytick.major.width": 1.0,
                         "xtick.minor.width": 1.0, "ytick.minor.width": 1.0, "patch.linewidth": 1.0,
                         "hatch.linewidth": 1.0, "grid.linewidth": 1.0, "lines.linewidth": 1.0,
                         "lines.markeredgewidth": 1.0})
_mathtext.SHRINK_FACTOR = 7 / 8

REG_ORDER = ["SAS", "EAS", "WNP", "NAF", "NAM", "SAM", "SAF", "AUS"]
REG_LABELS = {
    "short": {"SAS": "S Asia", "EAS": "E Asia", "WNP": "WN Pacific", "NAF": "N Africa", "NAM": "N America",
              "SAM": "S America", "SAF": "S Africa", "AUS": "Australia"},
    "code": {r: r for r in REG_ORDER},
    "full": {"SAS": "South Asia", "EAS": "East Asia", "WNP": "Western North Pacific", "NAF": "North Africa",
             "NAM": "North America", "SAM": "South America", "SAF": "Southern Africa", "AUS": "Australia"},
}
REG_LABEL_MODE = os.environ.get("ET_REGION_LABELS", "short")
REG_NAME = REG_LABELS[REG_LABEL_MODE]


def reg_label(r, mode=None):
    return REG_LABELS[mode or REG_LABEL_MODE][r]


REG_COL = {"SAS": "#9E1B32", "EAS": "#D95F02", "WNP": "#C9A227", "NAF": "#7F4F24", "NAM": "#D6457A",
           "SAM": "#1B7F79", "SAF": "#6A5ACD", "AUS": "#2C7FB8"}
GREY = "#7f7f7f"
EVENT82 = (1608, 1682)


def mm_rect(fig, x, y, w, h):
    W, H = fig.get_size_inches() / MM
    W = W / XS
    return [x / W, 1 - (y + h) / H, w / W, h / H]


def mm_cell(fig, x, y, w, h):
    l, b, ww, hh = mm_rect(fig, x, y, w, h)
    return fig.add_gridspec(1, 1, left=l, right=l + ww, bottom=b, top=b + hh)[0]


def ka(my):
    return (9800 - np.asarray(my)) / 1000.0


def split_axes(fig, gs_cell, ratio=(2.2, 1.0), wspace=0.06, sharey=True):
    sub = gs_cell.subgridspec(1, 2, width_ratios=ratio, wspace=wspace)
    ah = fig.add_subplot(sub[0]); af = fig.add_subplot(sub[1], sharey=ah if sharey else None)
    ah.set_xlim(8.35, -0.05); af.set_xlim(1945, 2102)
    ah.set_xticks([8, 6, 4, 2, 0]); af.set_xticks([2000, 2100]); af.set_xticks([1950, 2050], minor=True)
    if sharey:
        af.spines["left"].set_visible(False); af.tick_params(axis="y", left=False, labelleft=False)
    for a, side in ((ah, 1), (af, 0)):
        d = 0.012
        kw = dict(transform=a.transAxes, color="k", clip_on=False, lw=0.6)
        if side:
            a.plot((1 - d, 1 + d), (-0.02, 0.02), **kw)
        else:
            a.plot((-d * 2.2, d * 2.2), (-0.02, 0.02), **kw)
    ah.axvspan(ka(EVENT82[0]), ka(EVENT82[1]), color="0.88", lw=0, zorder=0)
    af.axvspan(1951, 1952.99, color="0.88", lw=0, zorder=0)
    return ah, af


def panel_label(ax, s, x=-0.02, y=1.02, **kw):
    return ax.text(x, y, s, transform=ax.transAxes, fontsize=FS_PANEL, fontweight="bold", ha="right", va="bottom", **kw)


def enforce_min_lw(fig, lw_min=None):
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    from matplotlib.collections import Collection
    lw_min = LW_MIN if lw_min is None else lw_min
    if lw_min <= 0:
        return 0
    fig.canvas.draw()
    n = 0
    for a in fig.findobj():
        if isinstance(a, Line2D):
            if a.get_linestyle() not in ("None", "", " ") and 0 < a.get_linewidth() < lw_min:
                a.set_linewidth(lw_min); n += 1
            if a.get_marker() not in (None, "None", "", " ") and 0 < a.get_markeredgewidth() < lw_min:
                a.set_markeredgewidth(lw_min); n += 1
        elif isinstance(a, Patch):
            if a.get_edgecolor()[3] > 0 and 0 < a.get_linewidth() < lw_min:
                a.set_linewidth(lw_min); n += 1
        elif isinstance(a, Collection):
            lws = np.atleast_1d(np.asarray(a.get_linewidths(), float))
            ec = np.atleast_2d(np.asarray(a.get_edgecolor(), float))
            if ec.size and np.any(ec[:, 3] > 0) and np.any((lws > 0) & (lws < lw_min)):
                a.set_linewidths(np.where((lws > 0) & (lws < lw_min), lw_min, lws)); n += 1
        elif hasattr(a, "_kwargs") and "linewidth" in getattr(a, "_kwargs", {}):
            if 0 < a._kwargs["linewidth"] < lw_min:
                a._kwargs["linewidth"] = lw_min; n += 1
    return n


def min_lw(fig):
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    from matplotlib.collections import Collection
    m = np.inf
    for a in fig.findobj():
        if isinstance(a, Line2D) and a.get_visible():
            if a.get_linestyle() not in ("None", "", " ") and a.get_linewidth() > 0:
                m = min(m, a.get_linewidth())
            if a.get_marker() not in (None, "None", "", " ") and a.get_markeredgewidth() > 0:
                m = min(m, a.get_markeredgewidth())
        elif isinstance(a, Patch) and a.get_visible() and a.get_edgecolor()[3] > 0 and a.get_linewidth() > 0:
            m = min(m, a.get_linewidth())
        elif isinstance(a, Collection) and a.get_visible():
            lws = np.atleast_1d(np.asarray(a.get_linewidths(), float))
            ec = np.atleast_2d(np.asarray(a.get_edgecolor(), float))
            if ec.size and np.any(ec[:, 3] > 0) and np.any(lws > 0):
                m = min(m, lws[lws > 0].min())
    return m


def _npj_stem(stem):
    return f"{stem}_npj" if NPJ else f"{stem}"


def save(fig, stem):
    if NPJ:
        enforce_min_lw(fig); stem = _npj_stem(stem)
    for ext in ("pdf", "svg"):
        fig.savefig(f"{stem}.{ext}", bbox_inches="tight")
    fig.savefig(f"{stem}.png", dpi=300, bbox_inches="tight")


def save_exact(fig, stem, check=True):
    if NPJ:
        nch = enforce_min_lw(fig); stem = _npj_stem(stem)
        print(f"[npj {stem}] {nch} artists raised to {LW_MIN} pt; smallest drawn line now {min_lw(fig):.2f} pt")
    if check:
        check_layout(fig, stem)
    for ext in ("pdf", "svg"):
        fig.savefig(f"{stem}.{ext}")
    fig.savefig(f"{stem}.png", dpi=300)


def _drawn_texts(fig):
    drawn = []
    orig = mpl.text.Text.draw

    def rec(self, renderer):
        orig(self, renderer)
        if self.get_visible() and self.get_text().strip():
            try:
                bb = self.get_window_extent(renderer)
            except Exception:
                return
            if bb.width > 0 and bb.height > 0:
                drawn.append((self, bb))
    mpl.text.Text.draw = rec
    try:
        fig.canvas.draw()
    finally:
        mpl.text.Text.draw = orig
    return drawn


def check_layout(fig, name="", tol_px=0.5):
    W, H = fig.bbox.width, fig.bbox.height
    boxes = _drawn_texts(fig)
    sizes = sorted({round(t.get_fontsize(), 2) for t, _ in boxes})
    print(f"[check {name}] {len(boxes)} texts, font sizes {sizes} pt, canvas {W / fig.dpi * 25.4:.1f} x "
          f"{H / fig.dpi * 25.4:.1f} mm")
    bad = 0
    for t, bb in boxes:
        if bb.x0 < -tol_px or bb.y0 < -tol_px or bb.x1 > W + tol_px or bb.y1 > H + tol_px:
            print(f"  OUTSIDE: {t.get_text()!r} {bb.x0:.0f},{bb.y0:.0f},{bb.x1:.0f},{bb.y1:.0f}")
            bad += 1
    for (t1, b1), (t2, b2) in itertools.combinations(boxes, 2):
        ox = min(b1.x1, b2.x1) - max(b1.x0, b2.x0); oy = min(b1.y1, b2.y1) - max(b1.y0, b2.y0)
        if ox > tol_px and oy > tol_px:
            print(f"  OVERLAP: {t1.get_text()!r} / {t2.get_text()!r} ({ox:.1f} x {oy:.1f} px)")
            bad += 1
    print(f"[check {name}] {bad} problems")
    return bad
