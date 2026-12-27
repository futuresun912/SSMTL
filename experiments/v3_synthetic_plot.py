"""Display coefficient magnitudes alongside unthresholded support errors."""
import argparse
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from .synthetic import SIZES, generate
from .v3_synthetic import SEEDS, train


def draw(path):
    from matplotlib import pyplot as plt
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch

    seed = SEEDS["fresh"][0]
    fig, axes = plt.subplots(len(SIZES), 3, figsize=(10, 10), layout="constrained")
    fig.suptitle(f"Direct Table 1 fit   /   first independent seed {seed}", fontsize=15)
    colors = ["#f7f8fa", "#c04420", "#dca31c", "#184e78"]
    labels = ["True zero", "False positive", "Missed entry", "True nonzero"]
    for (scenario, _), panel in zip(SIZES.items(), axes):
        x, y, truth, _ = generate(scenario, seed)
        w, _ = train(x, y, "full")
        for ax, data in zip(panel[:2], (truth, w)):
            image = ax.imshow(abs(data), cmap="Greys", vmin=0, vmax=3,
                              aspect="auto", interpolation="nearest")
        states = 2*(truth != 0) + (w != 0)
        panel[2].imshow(states, cmap=ListedColormap(colors), vmin=0, vmax=3,
                        aspect="auto", interpolation="nearest")
        panel[0].set_ylabel(f"{scenario}\nFeature index")
        for ax in panel:
            ax.locator_params(axis="x", integer=True, nbins=5)
    for ax, title in zip(axes[0], ("Ground truth", "SSMTLm", "Exact support")):
        ax.set_title(title)
    for ax in axes[-1]:
        ax.set_xlabel("Task index")
    fig.colorbar(image, ax=axes[:, :2], location="bottom", fraction=.06, pad=.06,
                 label="Absolute coefficient (clipped at 3)")
    axes[-1, -1].legend([Patch(facecolor=c) for c in colors], labels,
                        bbox_to_anchor=(.5, -.21), loc="upper center",
                        ncols=2, fontsize=8, frameon=False, columnspacing=.8)
    path.parent.mkdir(exist_ok=True, parents=True)
    fig.savefig(path, dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--plot", type=Path, default=Path("results/v3_synthetic_recovery.png"))
    with threadpool_limits(limits=1):
        draw(p.parse_args().plot)
