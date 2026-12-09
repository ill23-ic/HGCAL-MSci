METRICS_VERSION = "1.0.1"


def evaluate_event(
    truth,
    reco,
    lc_energy,
    *,
    truth_cut,
    reco_cut,
    ari_rejected="singletons",
    undefined="none",
    embeddings=None,
    k=16,
    cp_energies=None,
    min_lc=3,
    purity_threshold=0.2,
    efficiency_threshold=0.5,
    fragment_cut=0.05,
):
    from . import caloembed, embedding, energy, matching, partition

    truth, reco, lc_energy = matching.validate_event(truth, reco, lc_energy)
    values = matching.event_metrics(reco, truth, lc_energy, truth_cut, reco_cut)
    values["ari"] = partition.adjusted_rand_index(
        truth, reco, rejected=ari_rejected, undefined=undefined
    )
    values.update(partition.pair_metrics(truth, reco, undefined=undefined))
    values["rejected_energy_fraction_all_lcs"] = energy.rejected_energy_fraction(
        truth, reco, lc_energy, denominator="all", undefined=undefined
    )
    values["rejected_energy_fraction_labelled_lcs"] = energy.rejected_energy_fraction(
        truth, reco, lc_energy, denominator="labelled", undefined=undefined
    )
    values.update(energy.energy_completeness_contamination(truth, reco, lc_energy))
    values = {
        (
            "benchmark_" + key
            if key.startswith("matching_") or key.startswith("legacy_")
            else key
        ): value
        for key, value in values.items()
    }
    tables = {}
    tables["truth_fragmentation"], tables["reco_mixing"] = energy.fragmentation(
        truth, reco, lc_energy, fragment_cut
    )
    protocol = dict(
        name="hgcal-event",
        truth_cut=truth_cut,
        reco_cut=reco_cut,
        ari_rejected=ari_rejected,
        pair_rejected="never-positive",
        unknown_truth="exclude-from-partition-and-matching",
        partition_undefined=undefined,
        energy_proxy_undefined="nan",
        benchmark_ratio_undefined="none",
        benchmark_matching_energy="labelled-lcs-only",
        benchmark_matching_objective="maximum-eligible-cardinality-then-shared-energy",
        legacy_truth_fraction=0.7,
        legacy_squared_energy_score_threshold=0.2,
        energy_proxy_denominator="retained-labelled-lcs",
        energy_proxy_averaging="equal-truth-groups",
        fragment_cut=fragment_cut,
        effective_fragments_denominator="assigned-truth-energy",
        aggregation="per-event-only",
    )
    if embeddings is not None:
        values["cosine_knn_purity"] = embedding.knn_purity(embeddings, truth, k)
        protocol.update(
            knn_k=k,
            knn_metric="cosine",
            knn_unknown="exclude-query-and-neighbours",
            knn_cosine_norm_floor=None,
            knn_undefined="nan",
        )
    if cp_energies is not None:
        purity = caloembed.compute_purity(
            reco, lc_energy, truth, cp_energies, min_lc, purity_threshold
        )
        efficiency = caloembed.compute_efficiency(
            reco, lc_energy, truth, cp_energies, purity, efficiency_threshold
        )
        tables.update(caloembed_reco=purity, caloembed_cp=efficiency)
        ratio = caloembed.compute_number_ratio(purity, len(cp_energies))
        values.update(
            caloembed_purity=float(purity["is_pure"].mean())
            if len(purity["is_pure"])
            else None,
            caloembed_efficiency=float(efficiency["is_efficient"].mean())
            if len(cp_energies)
            else None,
            caloembed_reco_sim_ratio=ratio["ratio"],
            caloembed_n_reco=ratio["n_reco"],
            caloembed_n_sim=ratio["n_sim"],
        )
        protocol["caloembed"] = dict(
            reference_commit=caloembed.REFERENCE_COMMIT,
            min_lc=min_lc,
            purity_score_threshold=purity_threshold,
            purity_comparison="strict-less-than",
            efficiency_threshold=efficiency_threshold,
            efficiency_comparison="greater-or-equal",
            efficiency_denominator="all-retained-lc-energy-of-each-cp",
            efficiency_aggregation="combine-all-reco-pointing-to-cp",
            population="explicit-full-cp-list",
            absent_cp_efficiency=0.0,
            empty_population_fraction=None,
            empty_number_ratio=0.0,
        )
    return dict(
        metrics_version=METRICS_VERSION,
        protocol=protocol,
        metrics=values,
        tables=tables,
    )
