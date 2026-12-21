"""Generate the five-page research note from checked local study records."""

from pathlib import Path
import math
import json
import io

import argparse

import matplotlib
from pypdf import PdfReader
from reportlab.pdfgen import canvas
from reportlab.pdfbase import pdfmetrics as fm
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.colors import HexColor

HERE = Path(__file__).resolve().parent
BASE = HERE.parent


def read(name):
    return json.loads((BASE / name).read_bytes())


import numpy as np

Q = read("trial/scores.json")
D = read("later/scores.json")
A = Q["summary"]
B = D["results"]["timing"]
C = D["results"]["eligible"]
assert A["decision"]["timing"] == "pass" and A["decision"]["machine"] == "fail"
assert B["decision"]["timing"] == "insufficient" and C["decision"] == "fail"
assert A["apart"]["n"] == 54 and B["apart"]["n"] == 25
assert C["best"] == "broad_snr" and sum(C["criteria"].values()) == 3
assert round(A["apart"]["loss"]["timed_vs"]["blind"]["relative"], 4) == 0.1049
assert round(B["apart"]["loss"]["timed_vs"]["blind"]["relative"], 4) == 0.0694
assert round(C["methods"]["weighted"]["rho"], 3) == 0.542
fonts = Path(matplotlib.get_data_path()) / "fonts/ttf"
for a, b in {
    "sans": "DejaVuSans",
    "mono": "DejaVuSansMono",
    "bold": "DejaVuSans-Bold",
    "book": "STIXGeneral",
    "title": "STIXGeneralBol",
    "italic": "STIXGeneralItalic",
}.items():
    fm.registerFont(TTFont(a, str(fonts / (b + ".ttf"))))
W, H = 612, 792
L, R = 46, 566
ink = "#112532"
light = "#476069"
brand = "#00675E"
gold = "#B34526"
blue = "#3B6688"
line = "#CEDCD7"
pale = "#E9F5EF"
sand = "#FCF2E9"
white = "#FFFFFF"
fog = "#F1F4F4"
graph = "#B9CAC4"
dest = io.BytesIO()
c = canvas.Canvas(dest, pagesize=(W, H), pageCompression=1, invariant=1, lang="en")
c.setAuthor("EchoBounds")
c.setTitle("EchoBounds | What survives between clock ticks?")
c.setSubject("A held test of sampling offsets using CHIME fast radio bursts")
c.setCreator("EchoBounds / note/build.py")
ISSUES = set()


def rect(x, y, w, h, color, roundness=0):
    c.setFillColor(HexColor(color))
    c.roundRect(x, H - y - h, w, h, roundness, stroke=0, fill=1)


def dot(x, y, r, color):
    c.setFillColor(HexColor(color))
    c.circle(x, H - y, r, fill=1, stroke=0)


def rule(x, y, u, v, col=line, s=0.6, dash=None):
    c.setLineWidth(s)
    c.setStrokeColor(HexColor(col))
    if dash:
        c.setDash(dash)
    c.line(x, H - y, u, H - v)
    if dash:
        c.setDash()


def path(coords, col, s=1.6):
    it = iter(coords)
    x, y = next(it)
    p = c.beginPath()
    p.moveTo(x, H - y)
    for x, y in it:
        p.lineTo(x, H - y)
    c.setLineWidth(s)
    c.setStrokeColor(HexColor(col))
    c.drawPath(p, fill=0, stroke=1)


def width(t, f, size):
    return sum(
        fm.stringWidth(ch, "sans" if f == "book" and ch in "₂⁻¹" else f, size)
        for ch in str(t)
    )


def at(x, y, t, size=10, f="sans", col=ink, anchor="left", limit=None):
    t = str(t)
    w = width(t, f, size)
    px = x - w * (1 if anchor == "right" else 0.5 if anchor == "center" else 0)
    if px < 12 or px + w > W - 12 or (limit and w > limit + 0.1):
        raise ValueError((t, round(w, 1), x, y, limit))
    if f == "book" and any(ch in t for ch in "₂⁻¹"):
        import re

        for seg in re.split("([₂⁻¹]+)", t):
            if seg:
                px += at(px, y, seg, size, "sans" if seg[0] in "₂⁻¹" else "book", col)
        return w
    for ch in t:
        if ord(ch) > 127 and ord(ch) not in fm.getFont(f).face.charWidths:
            ISSUES.add((f, ch))
    c.setFillColor(HexColor(col))
    c.setFont(f, size)
    c.drawString(px, H - y, t)
    return w


def para(x, y, t, w, sz=13.0, step=16.3, f="book", col=ink, bottom=738):
    acc = ""
    for v in t.split():
        trial = acc + " " + v if acc else v
        if acc and width(trial, f, sz) > w:
            at(x, y, acc, sz, f, col, limit=w)
            acc = v
            y += step
        else:
            acc = trial
    if acc:
        at(x, y, acc, sz, f, col, limit=w)
    if y > bottom:
        raise ValueError(("text extent", t[:22], y, bottom))
    return y


def caption(x, y, t, w=520, bottom=739):
    return para(x, y, t, w, 8.7, 12.4, "sans", light, bottom)


def tag(x, y, t, col=brand):
    at(x, y, t.upper(), 8, "bold", col)


def title(y, t, sz=28):
    at(L, y, t, sz, "title", limit=520)


def link(x, y, label, url, size=9):
    w = at(x, y, label, size, "sans", brand, limit=R - x)
    rule(x, y + 2, x + w, y + 2, brand, 0.45)
    c.linkURL(url, (x, H - y - 3, x + w, H - y + size), relative=0, thickness=0)


def start(n, topic):
    c.bookmarkPage(str(n))
    c.addOutlineEntry(topic, str(n))
    rect(L, 26, 10, 10, brand, 1)
    rect(L + 6, 30, 10, 10, "#6BC3A0", 1)
    at(L + 23, 37, "EchoBounds", 11, "bold")
    at(R, 37, topic.upper(), 8.2, "mono", brand, "right")
    rule(L, 51, R, 51, ink, 1)
    rule(L, 750, R, 750)
    at(L, 766, "TIME DOMAIN ASTRONOMY    /    MEASUREMENT NOTE", 8, "mono", light)
    at(R, 766, f"{n:02d}   /   05", 8.5, "mono", ink, "right")


def finish():
    c.showPage()


def head(y, t):
    at(L, y, t, 16, "title", ink, limit=520)


def cover():
    start(1, "Results at a glance")
    tag(L, 82, "CHIME/FRB   /   92 held records   /   one receiver")
    title(129, "Between two clock ticks", 39)
    para(
        L,
        161,
        "A radio receiver averages a burst for almost a millisecond at a time. Can neighboring frequency channels, sampled at slightly different phases of the pulse, preserve faster detail?",
        508,
        16,
        20,
        bottom=214,
    )
    rect(L, 230, 520, 192, ink, 9)
    at(
        63,
        254,
        "PAIRED LOSS REDUCTION   /   GUARDED FREQUENCY SPLIT",
        8,
        "bold",
        "#B5EDDB",
    )
    for x, label in [(63, "First confirmation"), (304, "Later time block")]:
        early = x == 63
        r = A if early else B
        q = r["apart"]["loss"]["timed_vs"]["blind"]
        at(x, 294, f"{100 * q['relative']:.2f}%", 32, "title", white)
        at(x, 315, label, 10, "bold", white)
        at(
            x,
            333,
            f"{q['wins']} of {r['apart']['n']} lower errors",
            9,
            "sans",
            "#C6D9DF",
        )
        a, b = q["relative_boot"][::2]
        at(
            x,
            352,
            f"95% interval   {a * 100:.2f}% to {b * 100:.2f}%",
            9,
            "sans",
            "#C6D9DF",
        )
    rule(279, 272, 279, 357, "#405960")
    rule(63, 370, 548, 370, "#405960")
    para(
        63,
        387,
        "Both estimates compare the same neural network with and without within-tick timing. A stronger, conventional estimator had lower mean error than the timed network in both blocks.",
        477,
        9.3,
        12.4,
        "sans",
        "#D6E4E5",
        413,
    )
    for y, k, t, d in [
        (
            461,
            "01",
            "Timing contained useful information",
            "The first comparison met all prespecified timing conditions. The gain barely cleared the 10% floor. A direct spectral test also detected timing information without using the neural forecast.",
        ),
        (
            550,
            "02",
            "Learning did not earn a superiority claim",
            "On shared frequencies the timed network narrowly beat the best conventional combination in the first block. The resampled interval included zero. On separate frequencies conventional methods won.",
        ),
        (
            639,
            "03",
            "The follow-up ranking failed",
            "A later test tried to predict which slow records would be most informative. Simple signal strength chose a better top group. The new ranking missed four of seven criteria.",
        ),
    ]:
        at(L, y, k, 11, "mono", brand)
        at(82, y, t, 16, "title", ink)
        para(82, y + 21, d, 472, 12.4, 15.2, bottom=y + 66)
    caption(
        L,
        724,
        "Scope • Smoothed agreement with a faster recording. No inference of an individual echo or a source timescale.",
    )
    finish()


def test():
    start(2, "A falsifiable timing test")
    title(97, "One pulse, several starting phases", 28)
    para(
        L,
        128,
        "As the burst crosses interstellar plasma, its arrival time changes with observing frequency. Integer shifts bring the channels close to alignment. Their remaining fractions of a tick place the integration windows at different positions on the same underlying pulse.",
        520,
        13.4,
        16.3,
        bottom=183,
    )
    rect(L, 199, 520, 230, fog, 7)
    tag(62, 222, "Idealized sampling   /   synthetic, no observations")

    def wave(t):
        return np.exp(-0.5 * ((t + 1.05) / 0.32) ** 2) + 0.78 * np.exp(
            -0.5 * ((t - 0.52) / 0.26) ** 2
        )

    def x(t):
        return 323 + 51 * t

    for v in range(-4, 5):
        rule(x(v), 236, x(v), 383, "#D8E0E2", 0.5)
    ts = np.linspace(-4.2, 4.2, 400)
    path([(x(t), 284 - 45 * wave(t)) for t in ts], ink, 1.3)
    at(61, 273, "Pulse", 8.5, "bold")
    for i, phase in enumerate([0, 0.27, 0.54]):
        y = 310 + 26 * i
        at(61, y + 3, "Band " + str(i + 1), 8.5, "sans", light)
        for k in range(-4, 4):
            t = k + phase
            p = wave(np.linspace(t, t + 1, 60)).mean()
            color = brand if p > 0.2 else "#91B5AD" if p > 0.04 else "#D3E0DD"
            rect(x(t), y - 6, 49, 12, color, 1.7)
            rule(x(t + 0.5), y - 3, x(t + 0.5), y + 3, white, 1)
    rule(x(-2), 387, x(-1), 387, gold, 1.2)
    at(x(-2), 402, "One tick = 0.98304 ms", 9, "bold", gold)
    caption(
        62,
        418,
        "Darker blocks capture more energy. Each reported value averages a complete interval.",
        490,
    )
    head(461, "Predict first, measure second")
    para(
        L,
        484,
        "We used the first 35 one-off records for development. The next 60 formed the first confirmation. The last 32 supplied a new test of prioritization. Thirteen linked repeaters were set aside. Each burst contributes one comparison, regardless of its brightness or the number of usable channels.",
        519,
        12.9,
        15.9,
        bottom=541,
    )
    head(570, "Reduce the chance of mistaking shared noise for signal")
    para(
        L,
        593,
        "The guarded comparison uses three channels out of each group of eight for input, three for the fast reference and two for guard gaps. Swap the roles and average the two directions. An alternate comparison uses the whole band. Hardware clock counters provide the registration.",
        519,
        12.9,
        15.9,
        bottom=650,
    )
    rect(L, 672, 520, 60, pale, 6)
    para(
        61,
        691,
        "Apply equal 0.10 ms Gaussian smoothing, then fit one nonnegative amplitude. Loss is squared residual energy divided by reference energy. Zero means agreement. No estimated shift is fitted against the reference.",
        489,
        9.3,
        12.3,
        "sans",
        ink,
        726,
    )
    finish()


def timing():
    start(3, "Evidence across two time blocks")
    title(96, "What the controls changed")
    para(
        L,
        129,
        "Positive percentages below mean lower mean error for the timing-aware network. Intervals use 20,000 paired burst resamples. A conventional rival is chosen again within each draw. The earliest 35 records do not enter these comparisons.",
        515,
        13.2,
        16.3,
        bottom=178,
    )
    rect(L, 193, 520, 246, fog, 7)
    tag(60, 215, "Loss reduction   /   disjoint frequencies")

    def x(v):
        return 210 + (v + 0.20) * 690

    for v in [-0.20, -0.10, 0, 0.10, 0.20]:
        rule(x(v), 235, x(v), 406, ink if v == 0 else graph, 1 if v == 0 else 0.5)
        at(x(v), 426, f"{100 * v:.0f}%", 8.2, "mono", light, "center")
    for j, z in enumerate([A["apart"], B["apart"]]):
        val = z["loss"]["timed_vs"]["blind"]
        alt = z["loss"]["conventional"]
        y0 = 248 + j * 85
        at(61, y0 - 7, ["FIRST 54", "LATER 25"][j], 8, "bold", light)
        for k, (label, pt, lims) in enumerate(
            [
                ("Matched blind", val["relative"], val["relative_boot"]),
                ("Conventional", alt["gain"], alt["reselect"]),
            ]
        ):
            y = y0 + 14 + k * 27
            col = brand if pt > 0 else gold
            at(61, y + 3, label, 9, "sans", ink)
            lo, hi = lims[::2]
            rule(x(lo), y, x(hi), y, col, 2)
            for a in (lo, hi):
                rule(x(a), y - 3, x(a), y + 3, col, 1)
            dot(x(pt), y, 4, col)
            at(552, y + 3, f"{100 * pt:+.2f}%", 9, "mono", col, "right")
    head(471, "An independent measurement of the faster variation")
    para(
        L,
        493,
        "A separate linear calculation removes lower-frequency components that could alias into the signal. It compares 19 upper-frequency coefficients with their counterparts in the faster recording on different channels. The normalized real inner product is larger when the directions agree.",
        520,
        12.6,
        15.4,
        bottom=548,
    )
    cols = [48, 206, 288, 370, 463]
    for j, t in enumerate(
        ["Sample", "Aligned", "Shuffled", "Difference", "95% interval"]
    ):
        at(cols[j], 575, t, 8.5, "bold", light)
    rule(L, 583, R, 583)
    for i, source in enumerate([A, B]):
        a = source["apart"]["alias"]
        diff = a["contrast"]
        lo, hi = diff["bootstrap"][::2]
        row = [
            ["First 54", "Later 25"][i],
            f"{a['correct']['mean']:.4f}",
            f"{a['shuffled']['mean']:.4f}",
            f"{diff['mean']:.4f}",
            f"{lo:.3f} to {hi:.3f}",
        ]
        for x0, t in zip(cols, row):
            at(
                x0,
                602 + i * 23,
                t,
                9.3,
                "mono" if x0 > 48 else "sans",
                brand if x0 == 370 else ink,
            )
    rule(L, 636, R, 636)
    para(
        L,
        663,
        "The first result cleared the preregistered timing criteria. The later sample showed a positive but smaller gain against the blind network. Its spectral contrast interval crossed zero. Only 26 later bursts had usable whole-band scores, below the original minimum of 30 for a repeated decision.",
        518,
        12.6,
        16,
        bottom=730,
    )
    finish()


def priority():
    start(4, "A prospective follow-up test")
    title(96, "Which bursts should come first?")
    para(
        L,
        129,
        "On the final 32 arrivals, we first ranked the slow data. Even the fast files’ metadata remained unavailable to the ranker. One slow record had an incompatible grid. We locked the rankings and then the predictions before measuring power.",
        517,
        13.3,
        16.6,
        bottom=185,
    )
    rect(L, 201, 520, 238, fog, 7)
    tag(60, 224, "Observed agreement   /   higher priority at left")
    q = C["methods"]["weighted"]
    rows = read("later/receipts.json")["events"]
    ks = sorted(C["events"], key=lambda k: -rows[k]["priority"]["ranks"]["weighted"])
    assert ks[:8] == q["top"]

    def x(i):
        return 101 + i * 18

    def y(v):
        return 333 - v * 101

    rect(92, 238, 144, 148, pale, 2)
    for u in (-0.5, 0, 0.5, 1.0):
        at(82, y(u) + 3, f"{u:+.1f}", 8, "mono", light, "right")
        rule(92, y(u), 543, y(u), light if u == 0 else graph, 0.6)
    for a, b, v, col in [
        (92, 236, q["selected"]["correct"], brand),
        (237, 543, q["rest"], blue),
    ]:
        rule(a, y(v), b, y(v), col, 1.6)
    for i, k in enumerate(ks):
        t = D["results"]["marks"][k]["correct"]
        assert -0.94 < t < 1.0
        dot(x(i), y(t), 3.7, brand if i < 8 else blue)
    at(96, 412, "First 8     0.200", 9, "bold", brand)
    at(262, 412, "Remaining 17     0.044", 9, "bold", blue)
    caption(
        L,
        459,
        "Each dot is one of 25 eligible outcomes. Horizontal lines mark group means. The separation is 0.156, with a 95% resampling interval from −0.041 to +0.450. High apparent yield in this sample can coexist with uncertainty.",
    )
    head(520, "A near tie on rank, a loss on the selection task")
    para(
        L,
        543,
        "The intensity-weighted upper-frequency energy score reached a Spearman correlation of 0.542. A simple strength score reached 0.536, leaving only 0.005 of advantage against a required 0.05. Its top group actually had stronger agreement, 0.240. The weighted score missed four of seven criteria.",
        516,
        12.9,
        15.6,
        bottom=605,
    )
    head(632, "What would happen before any exclusions?")
    para(
        L,
        655,
        "Among 31 rankable arrivals, all ten of the highest weighted scores yielded eligible measurements. Fifteen of the remaining 21 qualified. Counting unusable measurements as zero gave 0.187 versus 0.023. This secondary check cannot rescue the registered decision.",
        516,
        12.9,
        16,
        bottom=724,
    )
    finish()


def scope():
    start(5, "Audit, limitations and sources")
    title(96, "What the checks can establish")
    head(137, "An acquisition mistake, then a clean reconstruction")
    para(
        L,
        161,
        "The first confirmation queried metadata in aligned 128 KiB blocks. Although no power samples were decoded for forecasting, 118 requests intersected the power array before prediction lock. The intersections totaled 7,334,808 bytes. On 23 bursts, some of the requested bytes fell inside a strip later used for measurement.",
        517,
        13.2,
        16.3,
        bottom=226,
    )
    rect(L, 249, 520, 86, pale, 6)
    at(63, 277, "6,300 forecast arrays reproduced exactly", 18, "title", brand)
    para(
        63,
        299,
        "Repeating the calculations with exact reads that excluded every power byte recovered all original forecasts. The later 32 used guarded reads from the start. The rerun does not change the original ordering violation.",
        486,
        9.3,
        12.4,
        "sans",
        ink,
        327,
    )
    head(373, "What survives independent scrutiny")
    para(
        L,
        398,
        "A separate scoring implementation matched 31,008 numerical checks. Direct remeasurement on eight earlier cases reproduced the valid reduced detector arrays. Reanalyzing the first cohort with the five weak events included reduced the timing gain to 8.22%, below its original 10% target.",
        519,
        12.8,
        15.8,
        bottom=463,
    )
    head(489, "What remains open")
    para(
        L,
        513,
        "The same instrument underlies both measurements. Pulse morphology varies across frequency. Estimated dispersion and selection may influence the comparisons. The results cannot establish an intrinsic emission timescale, gravitational lens or the number of components in a particular burst. The later cohort also weakens the case for broad transfer.",
        519,
        12.8,
        15.8,
        bottom=594,
    )
    tag(L, 617, "Trace the measurement")
    rule(L, 628, R, 628)
    link(L, 648, "CHIME/FRB intensity products", "https://doi.org/10.11570/25.0066")
    link(314, 648, "Beamformed release", "https://doi.org/10.11570/23.0029")
    link(L, 671, "Catalog 2", "https://doi.org/10.3847/1538-4365/ae3828")
    link(314, 671, "Morphology analysis", "https://doi.org/10.3847/1538-4357/ad9b11")
    link(L, 694, "Parametric pulse model", "https://arxiv.org/abs/2311.05829")
    link(
        314,
        694,
        "Software, protocols and audit",
        "https://github.com/Toolbloxindex/EchoBounds",
    )
    caption(
        L,
        724,
        "All figures are derived comparisons or illustrations. The original radio observations remain with their custodians.",
    )
    finish()


def build():
    if not __debug__:
        raise SystemExit("enable assertions")
    cli = argparse.ArgumentParser()
    cli.add_argument("--check", action="store_true")
    args = cli.parse_args()
    for fn in (cover, test, timing, priority, scope):
        fn()
    c.save()
    if ISSUES:
        raise RuntimeError(sorted(ISSUES))
    v = dest.getvalue()
    doc = PdfReader(io.BytesIO(v))
    assert len(doc.pages) == len(doc.outline) == 5
    pages = [page.extract_text() for page in doc.pages]
    for j, k in enumerate(("10.49%", "0.98304", "0.2136", "0.542", "6,300")):
        assert k in pages[j], (k, pages[j][:120])
    print("pages", list(map(len, pages)), "bytes", len(v))
    p = HERE / "EchoBounds.pdf"
    if args.check:
        assert p.read_bytes() == v
    else:
        p.write_bytes(v)


if __name__ == "__main__":
    build()
