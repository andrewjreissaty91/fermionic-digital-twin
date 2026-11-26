"""Refit the polynomial maps connecting PCA and observable phase space.

Run from the repository root with:
    python -m training.fit_regression_maps

Requires the original experimental PNG images and their associated CSV file.

By default, uses the fitted PCA model and manifest provided in
fermionic_digital_twin_tool/artifacts/ and saves the newly fitted
regression maps to a separate directory without overwriting existing files.

Only the unscaled PCA representation used by the final digital twin
(i.e., use_standard_scaler=False) is supported.
"""

import argparse
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from training.utils import (
    build_experiment_dict,
    train_test_split_keys,
    split_train_validation_keys,
    get_keys_for_pca_fit,
    apply_vertical_shift_to_experiment_dict,
    transform_experiment_dict_to_pca,
)
from fermionic_digital_twin_tool.simulation_engine import (
    RankTruncatedPolynomialRegression,
    RegressionUnpickler,
)


ARTIFACT_DIR = (
    Path(__file__).resolve().parents[1]
    / "fermionic_digital_twin_tool" / "artifacts"
)


def load_physics_dataframe(csv_path):
    df = pd.read_csv(csv_path)
    df["delta_N"] = df["relative_number_imbalance"]
    df["delta_S_over_NkB"] = df["relative_entropy_imbalance"]
    return df


def build_regression_dataset_for_keys_from_pca(
    experiment_dict_pca_np, df, selected_keys
):
    """Match PCA vectors to experimental observables using the original rule."""
    X_list = []
    delta_N_list = []
    delta_S_list = []
    missing = []

    for key in selected_keys:
        if key not in experiment_dict_pca_np:
            continue

        grad, iclyevap, width = key
        times = np.asarray(experiment_dict_pca_np[key]["times"])
        images_pca = np.asarray(experiment_dict_pca_np[key]["images_pca"])

        for t, z_pca in zip(times, images_pca):
            match = df[
                (np.isclose(df["I_CloverleafY_Separate"], grad, atol=1e-5))
                & (np.isclose(df["I_CLY_Evap"], iclyevap, atol=1e-5))
                & (np.isclose(df["DMD_channel_width"], width, atol=1e-3))
                & (np.isclose(df["Transport_Time"], t, atol=1e-3))
            ]
            if match.empty:
                missing.append((key, float(t)))
                continue

            # Preserve the original analysis convention: use the first match.
            X_list.append(z_pca)
            delta_N_list.append(match["delta_N"].values[0])
            delta_S_list.append(match["delta_S_over_NkB"].values[0])

    X = np.asarray(X_list, dtype=np.float64)
    Y = np.column_stack([delta_N_list, delta_S_list]).astype(np.float64)
    return X, Y, missing


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path,
                        default=ARTIFACT_DIR / "manifest.json")
    parser.add_argument("--image-dir", type=Path, default=None)
    parser.add_argument("--csv-path", type=Path, default=None)
    parser.add_argument("--pca-model", type=Path, default=None,
                        help="Fitted PCA model; defaults to the distributed PCA.")
    parser.add_argument("--output-dir", type=Path,
                        default=Path("refitted_regression_maps"))
    parser.add_argument("--compare-to-published", action="store_true",
                        help="Compare predictions with the distributed maps; "
                             "requires the distributed PCA and manifest.")
    args = parser.parse_args()

    manifest = json.loads(args.manifest.read_text())
    config = manifest["model_config"]
    image_dir = args.image_dir or Path(config["image_dir"])
    csv_path = args.csv_path or Path(config["csv_path"])
    pca_path = args.pca_model or ARTIFACT_DIR / "pca_model.pkl"

    if str(config["use_standard_scaler"]).lower() in ("true", "yes", "1"):
        raise ValueError("This script supports unscaled PCA coordinates only.")
    if args.compare_to_published and (
        pca_path.resolve() != (ARTIFACT_DIR / "pca_model.pkl").resolve()
        or args.manifest.resolve() != (ARTIFACT_DIR / "manifest.json").resolve()
    ):
        raise ValueError("Comparison requires the distributed PCA and manifest.")

    forward_path = args.output_dir / "forward_regression.pkl"
    inverse_path = args.output_dir / "inverse_regression.pkl"
    if args.output_dir.resolve() == ARTIFACT_DIR.resolve() or any(
        p.exists() for p in (forward_path, inverse_path)
    ):
        raise FileExistsError("Choose a separate output directory with no existing maps.")

    if not image_dir.is_dir():
        raise FileNotFoundError(f"Experimental image directory not found: {image_dir}")
    if not csv_path.is_file():
        raise FileNotFoundError(f"Experimental CSV not found: {csv_path}")

    # Use the same preprocessing and split as the neural ODE training pipeline.
    experiments, _ = build_experiment_dict(
        str(image_dir), config["N_crop_top"], config["N_crop_bottom"],
        config["N_crop_left"], config["N_crop_right"],
    )
    if not experiments:
        raise ValueError("No experimental trajectories loaded.")

    all_keys, train_keys, test_keys = train_test_split_keys(
        config["test_fraction"], config["split_seed"], experiments
    )
    pure_train_keys, _ = split_train_validation_keys(
        train_keys, config["validation_fraction"], config["split_seed_validation"]
    )
    pca_fit_keys = get_keys_for_pca_fit(
        config["fit_PCA_on"], pure_train_keys, train_keys, all_keys
    )
    experiments, _, _ = apply_vertical_shift_to_experiment_dict(
        experiment_dict_np=experiments,
        reference_keys=pca_fit_keys,
        img_h_crop=config["img_h"] - config["N_crop_top"] - config["N_crop_bottom"],
        img_w_crop=config["img_w"] - config["N_crop_left"] - config["N_crop_right"],
        shift_mode=config["pca_shift_mode"],
    )

    # Never refit PCA here: the maps must use the same latent coordinates as
    # the corresponding neural ODE. Only load trusted local pickle files.
    with pca_path.open("rb") as f:
        pca = pickle.load(f)
    if pca.n_components_ != config["N_PCA"]:
        raise ValueError("PCA dimension does not match the manifest.")
    experiments_pca, _ = transform_experiment_dict_to_pca(experiments, pca)

    # Preserve the regression-fit population AND ordering of the analysis code.
    # For all_data it used train_keys followed by test_keys, not sorted all_keys.
    fit_mode = str(config["fit_PCA_on"]).lower()
    if fit_mode == "all_data":
        regression_fit_keys = list(train_keys) + list(test_keys)
    else:
        regression_fit_keys = pca_fit_keys

    df = load_physics_dataframe(csv_path)
    Z, R, missing = build_regression_dataset_for_keys_from_pca(
        experiments_pca, df, regression_fit_keys
    )
    if len(Z) == 0:
        raise ValueError("No matched PCA/observable states found.")
    if not (np.isfinite(Z).all() and np.isfinite(R).all()):
        raise ValueError("Non-finite values found in the matched regression dataset.")

    print(f"PCA model: {pca_path}")
    print(f"Fit experiments: {len(regression_fit_keys)}")
    print(f"Matched snapshots: {len(Z)}; unmatched snapshots: {len(missing)}")
    if missing:
        print("Warning: unmatched snapshots were excluded, as in the original analysis.")

    # Read the post-training regression settings at the TOP LEVEL of the
    # manifest, not the legacy regression fields within model_config.
    degree = int(manifest["regression_degree"])
    forward_rank = int(manifest["forward_rank"])
    inverse_rank = int(manifest["inverse_rank"])
    forward = RankTruncatedPolynomialRegression(degree, forward_rank).fit(Z, R)
    inverse = RankTruncatedPolynomialRegression(degree, inverse_rank).fit(R, Z)

    print(f"Polynomial degree: {degree}; forward/inverse ranks: "
          f"{forward.rank_}/{inverse.rank_}")
    print(f"Forward fit RMSE: {np.sqrt(np.mean((forward.predict(Z) - R)**2)):.8g}")
    print(f"Inverse fit RMSE: {np.sqrt(np.mean((inverse.predict(R) - Z)**2)):.8g}")

    if args.compare_to_published:
        for name, fitted, inputs in (
            ("forward", forward, Z), ("inverse", inverse, R)
        ):
            with (ARTIFACT_DIR / f"{name}_regression.pkl").open("rb") as f:
                published = RegressionUnpickler(f).load()
            delta = fitted.predict(inputs) - published.predict(inputs)
            print(f"{name} vs published: max absolute prediction difference = "
                  f"{np.max(np.abs(delta)):.8g}; RMS difference = "
                  f"{np.sqrt(np.mean(delta**2)):.8g}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    # Exclusive creation prevents accidental overwrites.
    for path, model in ((forward_path, forward), (inverse_path, inverse)):
        with path.open("xb") as f:
            pickle.dump(model, f)
        print(f"Saved {path}")


if __name__ == "__main__":
    main()
