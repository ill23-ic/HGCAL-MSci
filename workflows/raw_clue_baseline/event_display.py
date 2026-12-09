"""Event display in physical centimetres with sparse truth sharing visible."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def draw(event, labels, truth, path, title):
    """Plot (N,3) raw LCs and (N,) labels; annotate each multi-CP LC."""
    xyz, energy = event.coords, event.weights
    size = 15 + 12 * np.sqrt(energy)
    fig, axes = plt.subplots(2, 3, figsize=(13, 8), constrained_layout=True)
    for row, (a, b) in enumerate(((0, 1), (2, 0))):
        for col, (colour, caption) in enumerate(
            (
                (energy, "Original LC energy [GeV]"),
                (labels, "CLUEstering label (-1 = outlier)"),
                (event.lc_cp_idx, "Truth CP + fractional sharing"),
            )
        ):
            ax = axes[row, col]
            im = ax.scatter(
                xyz[:, a],
                xyz[:, b],
                c=colour,
                s=size,
                cmap="viridis" if col == 0 else "tab10",
                edgecolors="black",
                linewidths=0.4,
            )
            if col == 0:
                fig.colorbar(im, ax=ax, label="GeV")
            else:
                for label in np.unique(colour):
                    # Separate legend handles ensure discrete labels are legible.
                    ix = np.flatnonzero(colour == label)[0]
                    ax.scatter(
                        [],
                        [],
                        color=im.cmap(im.norm(colour[ix])),
                        label=str(int(label)),
                    )
                ax.legend(title="label", fontsize=8)
            if col == 2:
                li = truth["coo_lc_idx"]
                for i in np.unique(li):
                    mask = li == i
                    if mask.sum() > 1:
                        text = ", ".join(
                            f"CP{c}:{f:.2f}"
                            for c, f in zip(
                                truth["coo_cp_idx"][mask], truth["coo_fraction"][mask]
                            )
                        )
                        ax.scatter(
                            xyz[i, a],
                            xyz[i, b],
                            s=size[i] + 80,
                            facecolors="none",
                            edgecolors="red",
                        )
                        ax.annotate(
                            text,
                            (xyz[i, a], xyz[i, b]),
                            xytext=(4, 12),
                            textcoords="offset points",
                            fontsize=8,
                        )
            ax.set(xlabel=f"{'xyz'[a]} [cm]", ylabel=f"{'xyz'[b]} [cm]", title=caption)
            ax.grid(alpha=0.2)
    fig.suptitle(title, fontsize=11)
    fig.savefig(path, dpi=150)
    plt.close(fig)
