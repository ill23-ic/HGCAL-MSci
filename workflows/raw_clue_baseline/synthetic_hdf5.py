"""Independent, deterministic SYNTHETIC fixtures; never physics performance data."""

import argparse
from pathlib import Path

import h5py
import numpy as np


def write_fixture(directory):
    """Write four 12-LC events: separated, merged geometry, fragmented, shared."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "synthetic.h5"
    if path.exists():
        raise FileExistsError(path)
    all_lc, all_cp, all_frac, all_hard, all_dom = [], [], [], [], []
    xyz, energies, cp_energies, pdgs, ncp, co = [], [], [], [], [], [0]
    base = np.array([0, 0.15, 0.3, 0.7, 1.1, 1.4], dtype=np.float32)
    for ev in range(4):
        x = np.r_[10 + base, (11 if ev == 1 else 30) + base]
        y = np.tile(np.array([0, 0.1, -0.1, 0.2, -0.2, 0.05], np.float32), 2)
        z = np.tile(np.array([325, 326, 327, 328, 329, 330], np.float32), 2)
        xyz.append(np.column_stack([x, y, z]))
        energies.append(np.tile(np.array([1, 2, 5, 3, 2, 1], np.float32), 2))
        nc = 1 if ev == 2 else 2
        ncp.append(nc)
        hard = (
            np.zeros(12, np.int32) if nc == 1 else np.repeat([0, 1], 6).astype(np.int32)
        )
        l, c, f = list(range(12)), hard.tolist(), [1.0] * 12
        dom = np.ones(12, np.float32)
        if ev == 3:
            f[2], dom[2] = 0.6, 0.6
            l.append(2)
            c.append(1)
            f.append(0.4)
        all_lc.extend(l)
        all_cp.extend(c)
        all_frac.extend(f)
        co.append(len(all_lc))
        all_hard.extend(hard)
        all_dom.extend(dom)
        cp_energies.extend([28.0] if nc == 1 else [14.0, 14.0])
        pdgs.extend([211] if nc == 1 else [11, 211])
    xyz = np.concatenate(xyz).astype(np.float32)
    r = np.linalg.norm(xyz, axis=1)
    eta = np.arctanh(xyz[:, 2] / r).astype(np.float32)
    with h5py.File(path, "w") as h:
        h.attrs["data_kind"] = "SYNTHETIC"
        h.attrs["cases"] = "separated,merged_geometry,fragmented_geometry,shared_60_40"
        data = {
            **{f"lc/{k}": xyz[:, i] for i, k in enumerate(("x", "y", "z"))},
            "lc/energy": np.concatenate(energies),
            "lc/eta": eta,
            "lc/phi": np.arctan2(xyz[:, 1], xyz[:, 0]).astype(np.float32),
            "lc/offsets": np.arange(0, 49, 12, dtype=np.int64),
            "truth/argmax_cp_idx": np.array(all_hard, np.int32),
            "truth/argmax_fraction": np.array(all_dom, np.float32),
            "truth/coo_lc_idx": np.array(all_lc, np.int32),
            "truth/coo_cp_idx": np.array(all_cp, np.int32),
            "truth/coo_fraction": np.array(all_frac, np.float32),
            "truth/coo_offsets": np.array(co, np.int64),
            "event/n_lc": np.full(4, 12, np.int32),
            "event/n_cp": np.array(ncp, np.int32),
            "event/n_noise_lc": np.zeros(4, np.int32),
            "event/cp_offsets": np.r_[0, np.cumsum(ncp)].astype(np.int64),
            "event/cp_raw_energy": np.array(cp_energies, np.float32),
            "event/cp_pdg_id": np.array(pdgs, np.int32),
        }
        for key, value in data.items():
            h.create_dataset(key, data=value)
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory")
    print(write_fixture(parser.parse_args().directory))
