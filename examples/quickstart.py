"""Download-free synthetic walkthrough of the public scRareBench API.

The PCA baseline is deliberately not a batch-correction algorithm. This toy
example exercises the evaluation and report pipeline, not the paper results.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

from scrarebench import benchmark_latent, register_dataset


def run_demo(output_dir: str | Path):
    """Run a deterministic CPU-only example and return the benchmark result."""
    output_dir = Path(output_dir)
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"Choose an empty output directory: {output_dir}")

    rng = np.random.default_rng(42)
    labels = np.repeat(["Common A", "Common B", "Rare"], [56, 56, 8])
    batches = np.tile(["batch1", "batch2"], len(labels) // 2)
    rates = np.full((len(labels), 40), 2.0)
    for i, label in enumerate(["Common A", "Common B", "Rare"]):
        rates[labels == label, 8 * i : 8 * (i + 1)] += 5.0
    rates[batches == "batch2", 24:32] += 2.0
    counts = rng.poisson(rates).astype(np.float32)
    obs = pd.DataFrame(
        {"cell_type": labels, "batch": batches},
        index=[f"cell_{i:03d}" for i in range(len(labels))],
    )
    var = pd.DataFrame(index=[f"gene_{i:02d}" for i in range(counts.shape[1])])
    adata = ad.AnnData(X=counts.copy(), obs=obs, var=var)
    adata.layers["counts"] = counts.copy()
    register_dataset(
        adata, name="Synthetic quickstart", label_key="cell_type",
        batch_key="batch", count_layer="counts", rare_types=["Rare"],
    )

    normalized = counts / np.maximum(counts.sum(axis=1, keepdims=True), 1)
    latent = PCA(n_components=8, svd_solver="full").fit_transform(
        np.log1p(normalized * 10_000)
    )
    return benchmark_latent(
        adata, latent, method="Uncorrected PCA",
        barcodes=adata.obs_names, output_dir=output_dir,
        config={"random_state": 42, "run_scib": False,
                "write_interactive_report": True, "write_pdf_report": True,
                "create_bundle": True, "include_cell_ids": False},
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("scrarebench_quickstart"))
    args = parser.parse_args()
    result = run_demo(args.output_dir)
    print(result.summary().to_string(index=False))
    print(f"Interactive report: {result.interactive_report_path}")
    print(f"PDF report: {result.pdf_path}")
    print(f"Result bundle: {result.bundle_path}")


if __name__ == "__main__":
    main()
