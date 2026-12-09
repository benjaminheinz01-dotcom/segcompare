"""Render deviation maps (PLY) to a PNG preview with matplotlib (no GPU needed).

Usage: python scripts/render_map.py out.png map1.ply [map2.ply ...]
"""
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import trimesh
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

out, paths = sys.argv[1], sys.argv[2:]
views = [(0, -90, "von vorn"), (0, 90, "von hinten")]
fig = plt.figure(figsize=(4.2 * len(views), 4.2 * len(paths)), dpi=110)
for row, path in enumerate(paths):
    mesh = trimesh.load(path, process=False)
    colors = mesh.visual.vertex_colors[mesh.faces].mean(axis=1)[:, :3] / 255.0
    tris = mesh.vertices[mesh.faces]
    for col, (elev, azim, label) in enumerate(views):
        ax = fig.add_subplot(len(paths), len(views), row * len(views) + col + 1, projection="3d")
        ax.add_collection3d(Poly3DCollection(tris, facecolors=colors, edgecolor="none"))
        lo, hi = mesh.bounds
        mid, r = (lo + hi) / 2, (hi - lo).max() / 2
        ax.set_xlim(mid[0] - r, mid[0] + r); ax.set_ylim(mid[1] - r, mid[1] + r); ax.set_zlim(mid[2] - r, mid[2] + r)
        ax.view_init(elev=elev, azim=azim)
        ax.set_axis_off()
        ax.set_title(f"{path.split('/')[-1].replace('_abweichung.ply', '')} – {label}", fontsize=9)
fig.text(0.5, 0.01, "blau = KI zu klein · weiß = übereinstimmend · rot = KI zu groß (Skala ±2 mm)",
         ha="center", fontsize=10)
fig.tight_layout(rect=(0, 0.03, 1, 1))
fig.savefig(out)
print("gespeichert:", out)
