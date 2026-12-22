"""Check whether motion-capture truth stays inside the estimated sets (Alanwar et al. 2023).

Usage: python experiments/alanwar_check_bounds.py PATH_TO_CLONE
where PATH_TO_CLONE is a local clone of github.com/aalanwar/Encrypted-set-based-estimation.
Reads that repo's data only. Copies none of it. Needs numpy and scipy.
"""
import sys
from pathlib import Path

import numpy as np
from scipy.io import loadmat

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import zonotope_estimator as ze  # noqa: E402

repo = Path(sys.argv[1])
z = np.loadtxt(repo / "zvector.csv").reshape(-1, 3)[:, [2, 0, 1]]     # stored y, z, x
t = loadmat(repo / "MATLAB/cache/paper/matZS.mat", variable_names=["t_history"])["t_history"].ravel()
mocap = np.genfromtxt(repo / "MATLAB/logs/ped01/mocap.csv", delimiter=",")
mt, mx = mocap[:, 0], mocap[:, 2:5]

truth = np.column_stack([np.interp(t, mt, mx[:, k]) for k in range(3)])
j = np.clip(np.searchsorted(mt, t), 1, len(mt) - 1)
ok = (mt[j] - mt[j - 1]) < 0.05                                       # skip motion-capture dropouts

BOUNDS = {                                                            # x, y, z in meters
    "C++ Protocol 1 zonotope": (0.1, 0.4, 0.1),
    "MATLAB Protocol 1 zonotope": (0.2, 0.4, 0.2),
    "Protocol 1 constrained": (0.2, 0.8, 0.2),
    "C++ Protocol 2 zonotope": (0.15, 0.78, 0.15),
    "Protocol 2 constrained": (0.2, 0.92, 0.2),
    "Fitted to this log": (0.8, 0.5, 0.4),
}
I = np.eye(3)
print(f"{len(t)} steps, {ok.sum()} with usable truth")
for name, r in BOUNDS.items():
    c, hc, cp, hp = ze.run(z, I, r, I, 0.1 * I, np.zeros(3), 7.5 * I)
    for label, cen, h in (("plotted", cp, hp), ("corrected", c, hc)):
        excess = np.maximum(np.abs(truth - cen) - h, 0)[ok]
        out = (excess > 1e-9).any(1)
        print(f"{name:28s} {label:9s} outside {out.sum():5d} ({100 * out.mean():5.2f}%)"
              f"  worst {excess.max():.2f} m  half-width {h[-1].round(2)}")
