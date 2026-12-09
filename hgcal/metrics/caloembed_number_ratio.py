"""CaloEmbed reco/sim number ratio.

ratio = qualifying reco clusters (>= min_lc LCs) / CaloParticles in the full
list; 0.0 when there are no CaloParticles.
Output keys: "caloembed_reco_sim_ratio", "caloembed_n_reco", "caloembed_n_sim".
Not the same as "benchmark_reco_truth_ratio" or "reco multiplicity ratio".
"""


def compute_number_ratio(purity_result, n_cp):
    if n_cp < 0:
        raise ValueError("n_cp must be nonnegative")
    n_reco = len(purity_result["reco_id"])
    return dict(n_reco=n_reco, n_sim=n_cp, ratio=float(n_reco / n_cp) if n_cp else 0.0)
