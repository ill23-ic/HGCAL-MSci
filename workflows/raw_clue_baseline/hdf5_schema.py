"""Strict checks for Max's flattened HDF5 schema, including sparse LC/CP truth.

Indices refer to compact rows in an HDF5 event. ROOT LC indices and CMS event
numbers are absent from this schema and cannot be recovered by this adapter.
"""

import numpy as np


def require(condition, message):
    if not condition:
        raise ValueError(message)


def array(h, key, *, integer=False):
    require(key in h, f"missing {key}")
    a = h[key][:]
    require(a.ndim == 1, f"{key}: expected one-dimensional array")
    require(np.isfinite(a).all(), f"{key}: non-finite values")
    if integer:
        require(a.dtype.kind in "iu", f"{key}: expected integer identities/counts")
    return a


def offsets(h, key, total):
    a = array(h, key, integer=True)
    require(
        len(a) >= 2 and a[0] == 0 and a[-1] == total and (a[1:] >= a[:-1]).all(),
        f"{key}: invalid event boundaries",
    )
    return a


def validate_file(path, *, synthetic):
    """Validate all events in a selected file; return LC counts and data-kind flag.

    LC features (N,), CP features (C,), edges (M,), and their E+1 offsets must
    agree. Each LC has >=1 positive association, total fraction <=1 (1e-5
    tolerance), and its stored argmax must agree with COO (lower CP wins ties).
    Real inputs additionally require detector |z| in [300,550] cm.
    """
    import h5py

    with h5py.File(path, "r") as h:
        marked = h.attrs.get("data_kind", "") == "SYNTHETIC"
        require(
            marked == synthetic, f"{path}: synthetic flag disagrees with HDF5 data_kind"
        )
        x = {k: array(h, f"lc/{k}") for k in ("x", "y", "z", "energy", "eta", "phi")}
        n = len(x["x"])
        require(
            n > 0 and all(len(a) == n for a in x.values()),
            "LC feature lengths disagree",
        )
        require(
            all(a.dtype.kind == "f" and a.dtype.itemsize == 4 for a in x.values()),
            "LC features must be float32 for lossless existing prediction-store replay",
        )
        require((x["energy"] > 0).all(), "LC energies must be positive")
        require((np.abs(x["phi"]) <= np.pi + 1e-5).all(), "phi outside [-pi,pi]")
        require((np.sign(x["eta"]) == np.sign(x["z"])).all(), "eta/z signs disagree")
        if not synthetic:
            require(
                ((np.abs(x["z"]) >= 300) & (np.abs(x["z"]) <= 550)).all(),
                "z outside configured HGCAL envelope [300,550] cm",
            )
        energy = array(h, "event/cp_raw_energy")
        pdg = array(h, "event/cp_pdg_id", integer=True)
        require(
            len(energy) == len(pdg) and (energy > 0).all(),
            "invalid CP energies/identities",
        )
        lc = offsets(h, "lc/offsets", n)
        cp = offsets(h, "event/cp_offsets", len(energy))
        counts = {
            k: array(h, f"event/{k}", integer=True)
            for k in ("n_lc", "n_cp", "n_noise_lc")
        }
        ne = len(lc) - 1
        require(
            len(cp) == ne + 1 and all(len(a) == ne for a in counts.values()),
            "event counts disagree",
        )
        require(
            np.array_equal(counts["n_lc"], np.diff(lc)) and (counts["n_lc"] > 0).all(),
            "n_lc/offsets disagree",
        )
        require(
            np.array_equal(counts["n_cp"], np.diff(cp)) and (counts["n_cp"] > 0).all(),
            "n_cp/offsets disagree",
        )
        require((counts["n_noise_lc"] >= 0).all(), "negative dropped-LC count")
        hard = array(h, "truth/argmax_cp_idx", integer=True)
        frac = array(h, "truth/argmax_fraction")
        require(len(hard) == n and len(frac) == n, "LC truth lengths disagree")
        li = array(h, "truth/coo_lc_idx", integer=True)
        ci = array(h, "truth/coo_cp_idx", integer=True)
        f = array(h, "truth/coo_fraction")
        require(len(li) == len(ci) == len(f), "COO lengths disagree")
        coo = offsets(h, "truth/coo_offsets", len(f))
        require(len(coo) == ne + 1, "COO event boundaries disagree")
        require(((f > 0) & (f <= 1)).all(), "fractions must be in (0,1]")
        for e in range(ne):
            s = slice(int(lc[e]), int(lc[e + 1]))
            t = slice(int(coo[e]), int(coo[e + 1]))
            nl, nc = int(counts["n_lc"][e]), int(counts["n_cp"][e])
            l, c, v = li[t], ci[t], f[t]
            require(
                ((l >= 0) & (l < nl)).all() and ((c >= 0) & (c < nc)).all(),
                "COO LC/CP identity outside event",
            )
            require(
                len(np.unique(l.astype(np.int64) * nc + c)) == len(l),
                "duplicate LC/CP association",
            )
            sums = np.bincount(l, weights=v, minlength=nl)
            require(
                ((sums > 0) & (sums <= 1 + 1e-5)).all(),
                "unassociated LC or fraction sum >1",
            )
            # Sort by LC, descending fraction, then ascending CP for deterministic ties.
            order = np.lexsort((c, -v, l))
            first = np.r_[True, l[order][1:] != l[order][:-1]]
            winners = order[first]
            require(
                np.array_equal(hard[s], c[winners]),
                "argmax CP disagrees with sparse associations",
            )
            require(
                np.allclose(frac[s], v[winners], rtol=1e-6, atol=1e-7),
                "argmax fraction disagrees with COO",
            )
        return counts["n_lc"].tolist()


def associations(path, event_idx):
    """Return event-local sparse fractions, dominant fractions and dropped count."""
    import h5py

    with h5py.File(path, "r") as h:
        a, b = h["truth/coo_offsets"][event_idx : event_idx + 2]
        s, t = h["lc/offsets"][event_idx : event_idx + 2]
        return {
            **{
                k: h[f"truth/{k}"][a:b]
                for k in ("coo_lc_idx", "coo_cp_idx", "coo_fraction")
            },
            "argmax_fraction": h["truth/argmax_fraction"][s:t],
            "n_noise_lc": int(h["event/n_noise_lc"][event_idx]),
        }
