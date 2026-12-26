# SPDX-License-Identifier: MIT
"""Write docs/_static/workflow.svg, the figure of the choices: from two clouds to a distance or a transport plan.

The pictures show one real example: seven points per cloud, one direction and the optimal matching of its projections.

Usage: python scripts/make_workflow_figure.py [--pdf FILE ...]

With --pdf, Edge or Chrome also prints the figure to these files.
"""

import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

INK, GRAY, SOFT = "#2f4358", "#4d5b6e", "#7d8ca1"
RED, BLUE = "#a3283c", "#1f6fb4"
SMALL = 13.6
out = []

X = np.array([[-0.95, 0.1], [-0.72, 0.62], [-0.6, -0.15], [-0.4, 0.3], [-0.28, 0.85], [-0.05, 0.5], [-0.86, -0.42]])
Y = np.array([[0.02, -0.62], [0.3, -0.18], [0.42, -0.85], [0.6, 0.22], [0.68, -0.45], [0.95, -0.1], [0.92, -0.72]])
theta = np.array([np.cos(0.42), np.sin(0.42)])
u, v = X @ theta, Y @ theta
i, j = np.argsort(u), np.argsort(v)


def text(x, y, body, size, color, weight=400, anchor="middle"):
    out.append(f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" font-weight="{weight}" fill="{color}" '
               f'text-anchor="{anchor}">{body}</text>')


def line(p, q, color, width=1.2, dash="", opacity=1.0):
    dash = f' stroke-dasharray="{dash}"' if dash else ""
    out.append(f'<line x1="{p[0]:.1f}" y1="{p[1]:.1f}" x2="{q[0]:.1f}" y2="{q[1]:.1f}" stroke="{color}" '
               f'stroke-width="{width}" stroke-linecap="round" opacity="{opacity}"{dash}/>')


def dot(p, color, r=3.6):
    out.append(f'<circle cx="{p[0]:.1f}" cy="{p[1]:.1f}" r="{r}" fill="{color}" stroke="#ffffff" stroke-width="1"/>')


def card(x, y, w, h, title, captions, tint="#eef2f7", color=INK, note=None):
    """A white card with a tinted header; returns the center of the picture."""
    out.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="11" fill="#ffffff" filter="url(#shadow)"/>'
               f'<path d="M{x} {y + 28} v-17 a11 11 0 0 1 11 -11 h{w - 22} a11 11 0 0 1 11 11 v17 z" fill="{tint}"/>'
               f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="11" fill="none" stroke="{color}" '
               f'stroke-opacity="0.28"/>')
    if note:
        text(x + w / 2, y - 8, note, SMALL, GRAY)
    text(x + w / 2, y + 19.5, title, 15, color, 700)
    foot = 16 * len(captions) + 11
    line((x + 12, y + h - foot), (x + w - 12, y + h - foot), color, 0.8, opacity=0.16)
    for k, caption in enumerate(captions):
        text(x + w / 2, y + h - foot + 17.5 + 16 * k, caption, SMALL, GRAY)
    return np.array([x + w / 2, y + 28 + (h - 28 - foot) / 2])


def arrow(p, q, color=SOFT):
    m = (p[0] + q[0]) / 2
    out.append(f'<path d="M{p[0]} {p[1]} C{m} {p[1]} {m} {q[1]} {q[0]} {q[1]}" fill="none" stroke="{color}" '
               f'stroke-width="2.2" stroke-linecap="round" marker-end="url(#m{color[1:]})"/>')


def place(points, center, scale):
    return center + np.asarray(points) * [scale, -scale]


WIDTH, HEIGHT, MID = 760, 312, 156
arrow((94, MID), (112, MID))
arrow((240, MID), (258, MID))
arrow((386, MID), (408, 80), BLUE)
arrow((386, MID), (408, 232), RED)
arrow((540, 80), (562, 130), BLUE)
arrow((540, 232), (562, 182), RED)
arrow((646, 130), (668, 80), BLUE)
arrow((646, 182), (668, 232), RED)
out.append(f'<path d="M714 162 V147" fill="none" stroke="{RED}" stroke-width="2.2" stroke-linecap="round" '
           f'stroke-dasharray="1 5" marker-end="url(#m{RED[1:]})"/>')

c = card(4, 88, 90, 136, "Your data", ["two clouds"])
for P, color in ((X, BLUE), (Y, RED)):
    for p in place(P, c, 38):
        dot(p, color)

c = card(118, 72, 122, 168, "Projection", ["linear, sphere,", "images..."])
a, b = place([-1.25 * theta, 1.25 * theta], c, 38)
for P, s, color in ((X, u, BLUE), (Y, v, RED)):
    for p, q in zip(place(P, c, 38), place(s[:, None] * theta, c, 38)):
        line(p, q, color, 0.9, "2 2.5", 0.6)
line(a, b, INK, 1.6)
for P, s, color in ((X, u, BLUE), (Y, v, RED)):
    for p, q in zip(place(P, c, 38), place(s[:, None] * theta, c, 38)):
        dot(p, color)
        dot(q, color, 2.4)

c = card(264, 72, 122, 168, "1D solver", ["standard, partial,", "unbalanced..."], note="optional")
scale = 50 / np.abs(np.r_[u, v]).max()
line(c + [-56, 14], c + [56, 14], INK, 1.6)
for s, t in zip(u[i], v[j]):
    p, q = c + [s * scale, 14], c + [t * scale, 14]
    out.append(f'<path d="M{p[0]:.1f} {p[1]:.1f} Q{(p[0] + q[0]) / 2:.1f} {p[1] - 16 - 0.75 * abs(q[0] - p[0]):.1f} '
               f'{q[0]:.1f} {q[1]:.1f}" fill="none" stroke="{SOFT}" stroke-width="1.4"/>')
for s, color in ((u, BLUE), (v, RED)):
    for p in s:
        dot(c + [p * scale, 14], color)

c = card(412, 8, 128, 144, "Sliced", ["cost on the line"], "#e6f1fa", BLUE)
for k, (s, t) in enumerate(zip(u[i], v[j])):
    y = c[1] - 30 + 10 * k
    line((c[0] + s * scale, y), (c[0] + t * scale, y), INK, 2.2, opacity=0.3)
    dot((c[0] + s * scale, y), BLUE, 3.1)
    dot((c[0] + t * scale, y), RED, 3.1)

c = card(412, 160, 128, 144, "Lifted", ["cost of the pairs"], "#f8e9ec", RED)
for p, q in zip(place(X[i], c, 38), place(Y[j], c, 38)):
    line(p, q, INK, 1.2, opacity=0.45)
for P, color in ((X, BLUE), (Y, RED)):
    for p in place(P, c, 38):
        dot(p, color)

c = card(566, 72, 80, 168, "Reducer", ["mean, max,", "softmax..."])
heights = [26, 44, 18, 36, 30]
for k, h in enumerate(heights):
    x = c[0] - 27 + 11.5 * k
    out.append(f'<rect x="{x:.1f}" y="{c[1] + 24 - h:.1f}" width="8" height="{h}" rx="2" fill="{INK}" opacity="0.3"/>')
line((c[0] - 31, c[1] + 24 - np.mean(heights)), (c[0] + 31, c[1] + 24 - np.mean(heights)), RED, 1.8, "4 3")

c = card(672, 22, 84, 116, "Distance", ["one number"], "#e6f1fa", BLUE)
text(c[0], c[1] + 9, f"{np.sqrt(np.mean((np.sort(u) - np.sort(v)) ** 2)):.2f}", 26, BLUE, 700)

c = card(672, 168, 84, 128, "Plan", ["the pairs"], "#f8e9ec", RED)
match = dict(zip(i.tolist(), j.tolist()))
for r in range(7):
    for k in range(7):
        color, opacity = (RED, 0.85) if match[r] == k else (INK, 0.07)
        out.append(f'<rect x="{c[0] - 28 + 8 * k:.1f}" y="{c[1] - 28 + 8 * r:.1f}" width="7" height="7" rx="1.5" '
                   f'fill="{color}" opacity="{opacity}"/>')

markers = "".join(f'<marker id="m{color[1:]}" viewBox="0 0 8 8" refX="5" refY="4" markerWidth="4.2" markerHeight="4.2" '
                  f'orient="auto"><path d="M0.5 0.5 L7 4 L0.5 7.5 z" fill="{color}"/></marker>'
                  for color in (SOFT, RED, BLUE))
svg = f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {WIDTH} {HEIGHT}" role="img"
 font-family="Lato, 'Segoe UI', Helvetica, Arial, sans-serif">
<title>From two clouds to a distance or a transport plan</title>
<defs>{markers}<filter id="shadow" x="-10%" y="-10%" width="120%" height="125%">
<feDropShadow dx="0" dy="1.5" stdDeviation="2.5" flood-color="{INK}" flood-opacity="0.16"/></filter></defs>
{chr(10).join(out)}
</svg>
'''
ROOT = Path(__file__).resolve().parents[1]
path = ROOT / "docs" / "_static" / "workflow.svg"
path.write_text(svg, encoding="utf-8", newline="\n")
print(f"wrote {path}")

if "--pdf" in sys.argv:
    programs = [shutil.which(name) for name in ("msedge", "google-chrome", "chromium", "chrome")]
    programs.append("C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe")
    browser = next(p for p in programs if p and Path(p).exists())
    page = (f"<style>@page{{size:{WIDTH}px {HEIGHT}px;margin:0}} body{{margin:0}} "
            f"svg{{display:block;width:{WIDTH}px;height:{HEIGHT - 1}px}}</style>"
            + svg.replace(' filter="url(#shadow)"', ""))
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        html, pdf = Path(tmp) / "workflow.html", Path(tmp) / "workflow.pdf"
        html.write_text(page, encoding="utf-8")
        subprocess.run([browser, "--headless", "--disable-gpu", "--no-pdf-header-footer", f"--user-data-dir={tmp}/user",
                        f"--print-to-pdf={pdf}", html.as_uri()], check=True, capture_output=True, timeout=60)
        for _ in range(100):
            if pdf.exists() and pdf.stat().st_size:
                break
            time.sleep(0.2)
        time.sleep(0.5)
        for target in sys.argv[sys.argv.index("--pdf") + 1:]:
            shutil.copy(pdf, target)
            print(f"wrote {target}")
