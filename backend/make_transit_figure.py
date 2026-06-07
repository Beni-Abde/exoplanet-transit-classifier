"""
Generate a publication-style diagram of the transit method.

Top panel : the planet crossing the stellar disc at the four contact points.
Bottom panel : the resulting light curve, annotated with the observables that
become the model's features (transit depth, transit duration, orbital period).

Output: backend/models/figures/transit_method.png
"""

import os
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Circle

# ----------------------------------------------------------------------
# Style
# ----------------------------------------------------------------------
STAR_COLOR = "#f4b400"      # warm yellow
PLANET_COLOR = "#1a1a2e"    # near-black
CURVE_COLOR = "#2563eb"     # blue
ANNOT_COLOR = "#334155"     # slate

fig = plt.figure(figsize=(8, 6))
gs = fig.add_gridspec(2, 1, height_ratios=[1, 1.25], hspace=0.05)

ax_geo = fig.add_subplot(gs[0])
ax_lc = fig.add_subplot(gs[1])

# ----------------------------------------------------------------------
# Top panel : star + planet at four contact positions
# ----------------------------------------------------------------------
star_r = 1.0
planet_r = 0.18
# planet path slightly below the star's center (non-zero impact parameter b)
b = 0.25
# x positions of the planet across the figure
planet_xs = [-3.0, -1.0, 0.0, 1.0, 3.0]

ax_geo.add_patch(Circle((0, 0), star_r, color=STAR_COLOR, zorder=1))
# subtle limb-darkening hint
ax_geo.add_patch(Circle((0, 0), star_r, color="white", alpha=0.12, zorder=2))

for i, x in enumerate(planet_xs):
    alpha = 1.0 if abs(x) <= 1.0 else 0.35
    ax_geo.add_patch(
        Circle((x, b), planet_r, color=PLANET_COLOR, alpha=alpha, zorder=3)
    )

# dashed orbital path
ax_geo.plot([-3.4, 3.4], [b, b], "--", color=ANNOT_COLOR, lw=0.8, zorder=0)

ax_geo.set_xlim(-3.6, 3.6)
ax_geo.set_ylim(-1.6, 1.6)
ax_geo.set_aspect("equal")
ax_geo.axis("off")
ax_geo.text(0, 1.35, "A planet crosses the stellar disc",
            ha="center", va="bottom", fontsize=11, color=ANNOT_COLOR)
ax_geo.text(-3.0, -0.55, "star radius $R_\\star$", ha="center",
            fontsize=8, color=ANNOT_COLOR)

# ----------------------------------------------------------------------
# Bottom panel : light curve
# ----------------------------------------------------------------------
t = np.linspace(-3.6, 3.6, 2000)
flux = np.ones_like(t)

# transit between -1 (contact 1) and +1 (contact 4), flat bottom -0.6..0.6
ingress, egress = -1.0, 1.0
depth = 0.985
inner_l, inner_r = -0.6, 0.6

in_transit = (t >= ingress) & (t <= egress)
# build a trapezoidal (U-ish) dip with rounded bottom for limb darkening
for i, ti in enumerate(t):
    if ti < ingress or ti > egress:
        flux[i] = 1.0
    elif ingress <= ti < inner_l:        # ingress slope
        frac = (ti - ingress) / (inner_l - ingress)
        flux[i] = 1.0 - (1.0 - depth) * frac
    elif inner_l <= ti <= inner_r:       # flat (rounded) bottom
        # slight curvature = limb darkening
        center = (inner_l + inner_r) / 2
        curve = 0.002 * (1 - ((ti - center) / (inner_r - center)) ** 2)
        flux[i] = depth - curve
    else:                                # egress slope
        frac = (ti - inner_r) / (egress - inner_r)
        flux[i] = depth + (1.0 - depth) * frac

ax_lc.plot(t, flux, color=CURVE_COLOR, lw=2.2, zorder=3)

# baseline (out-of-transit flux)
ax_lc.axhline(1.0, color=ANNOT_COLOR, ls=":", lw=0.9, zorder=1)

# --- transit depth annotation (vertical double arrow) ---
ax_lc.annotate("", xy=(0, 1.0), xytext=(0, depth),
               arrowprops=dict(arrowstyle="<->", color=ANNOT_COLOR, lw=1.3))
ax_lc.text(0.12, (1.0 + depth) / 2,
           "transit depth\n$\\Delta F \\propto (R_p/R_\\star)^2$",
           va="center", ha="left", fontsize=9, color=ANNOT_COLOR)

# --- transit duration annotation (horizontal double arrow) ---
y_dur = depth - 0.006
ax_lc.annotate("", xy=(ingress, y_dur), xytext=(egress, y_dur),
               arrowprops=dict(arrowstyle="<->", color=ANNOT_COLOR, lw=1.3))
ax_lc.text(0, y_dur - 0.004, "transit duration",
           va="top", ha="center", fontsize=9, color=ANNOT_COLOR)

# --- contact points ---
for x in [ingress, egress]:
    ax_lc.plot([x, x], [depth - 0.012, 1.002], color=ANNOT_COLOR,
               ls="-", lw=0.6, alpha=0.5, zorder=2)

ax_lc.set_xlim(-3.6, 3.6)
ax_lc.set_ylim(depth - 0.02, 1.008)
ax_lc.set_xlabel("Time  ( successive dips spaced by the orbital period )",
                 fontsize=9, color=ANNOT_COLOR)
ax_lc.set_ylabel("Relative brightness", fontsize=9, color=ANNOT_COLOR)
ax_lc.set_yticks([depth, 1.0])
ax_lc.set_yticklabels(["dip", "1.0"])
ax_lc.set_xticks([])
for spine in ["top", "right"]:
    ax_lc.spines[spine].set_visible(False)
ax_lc.spines["left"].set_color(ANNOT_COLOR)
ax_lc.spines["bottom"].set_color(ANNOT_COLOR)

fig.suptitle("The transit method", fontsize=14, fontweight="bold",
             color="#1a1a2e", y=0.96)

# ----------------------------------------------------------------------
# Save
# ----------------------------------------------------------------------
out_dir = Path(__file__).resolve().parent / "models" / "figures"
out_dir.mkdir(parents=True, exist_ok=True)
out_path = out_dir / "transit_method.png"
fig.savefig(out_path, dpi=140, bbox_inches="tight", facecolor="white")
print(f"saved -> {out_path}")
