
"""
Digital Twin — Single Experiment Simulation Engine

Uses the pretrained neural ODE and exported regression maps.

Fixed scientific settings:
    PCA dimension: 15
    Forward regression: cubic, truncated rank 109
    Inverse regression: cubic, truncated rank 8
    ODE solver: Diffrax Tsit5

User-adjustable settings:
    Initial particle imbalance
    Initial entropy imbalance
    Channel width in micrometers
    Final evolution time

The numerical integration follows the Plot95 analysis code.
"""

import json
import pickle
import sys
from pathlib import Path

import numpy as np
import jax
jax.config.update("jax_enable_x64", True)
import equinox as eqx

import jax.numpy as jnp
from diffrax import ODETerm, Tsit5, SaveAt, diffeqsolve
from sklearn.preprocessing import PolynomialFeatures

# ------------------------------------------------------------
# Paths
# ------------------------------------------------------------

DIGITAL_TWIN_DIR = Path(__file__).resolve().parent
PROJECT_DIR = DIGITAL_TWIN_DIR.parent
ARTIFACT_DIR = DIGITAL_TWIN_DIR / "artifacts"

# Existing research modules must be importable.
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from training.utils_neurODE import DynamicsNN

# Helper Functions and Class, imported from analysis file.
def integrate_from_pca_initial(
    z0,
    model_trained,
    width_scaled,
    t_start,
    t_end,
    dt_saveat=0.01,
    dt_solve=1e-3,
):
    z0_jax = jnp.array(z0)
    ts = np.arange(t_start, t_end + 1e-9, dt_saveat)

    term = ODETerm(model_trained)
    solver = Tsit5()
    saveat = SaveAt(ts=ts)

    sol = diffeqsolve(
        term,
        solver,
        t0=t_start,
        t1=t_end,
        dt0=dt_solve,
        y0=z0_jax,
        args=width_scaled,
        saveat=saveat,
    )

    Z_pred = np.array(sol.ys)
    return ts, Z_pred

class RankTruncatedPolynomialRegression:

    def __init__(
        self,
        degree,
        rank,
    ):
        self.degree = degree
        self.rank_requested = rank


    def fit(
        self,
        X,
        Y,
    ):
        # Always use float64
        X = np.asarray(
            X,
            dtype=np.float64,
        )

        Y = np.asarray(
            Y,
            dtype=np.float64,
        )

        # Polynomial features
        self.poly_ = PolynomialFeatures(
            degree=self.degree,
            include_bias=False,
        )

        X_poly = self.poly_.fit_transform(
            X
        )

        # Center features and targets.
        # This matches the fit_intercept=True convention.
        self.X_mean_ = np.mean(
            X_poly,
            axis=0,
        )

        self.Y_mean_ = np.mean(
            Y,
            axis=0,
        )

        X_centered = (
            X_poly
            - self.X_mean_
        )

        Y_centered = (
            Y
            - self.Y_mean_
        )

        # Full SVD of the centered polynomial design matrix
        U, singular_values, Vt = np.linalg.svd(
            X_centered,
            full_matrices=False,
        )

        max_rank = min(
            X_centered.shape
        )

        if (
            self.rank_requested < 1
            or self.rank_requested > max_rank
        ):
            raise ValueError(
                "Requested truncated rank must satisfy "
                f"1 <= rank <= {max_rank}. "
                f"Received {self.rank_requested}."
            )

        rank = int(
            self.rank_requested
        )

        # Keep only the requested singular directions
        U_r = U[:, :rank]

        singular_values_r = (
            singular_values[:rank]
        )

        Vt_r = Vt[:rank, :]

        # Truncated-SVD least-squares solution
        projected_targets = (
            U_r.T
            @ Y_centered
        )

        projected_targets = (
            projected_targets
            / singular_values_r[:, None]
        )

        coef_feature_output = (
            Vt_r.T
            @ projected_targets
        )

        # Match sklearn coefficient convention:
        # shape = (n_outputs, n_features)
        self.coef_ = (
            coef_feature_output.T
        )

        self.intercept_ = (
            self.Y_mean_
            - self.X_mean_
            @ coef_feature_output
        )

        # Diagnostics
        self.rank_ = rank
        self.singular_ = singular_values

        # Keep the same access style used by our diagnostics
        self.named_steps = {
            "poly": self.poly_,
            "linreg": self,
        }

        return self


    def predict(
        self,
        X,
    ):
        X = np.asarray(
            X,
            dtype=np.float64,
        )

        X_poly = self.poly_.transform(
            X
        )

        Y_pred = (
            X_poly
            @ self.coef_.T
            + self.intercept_
        )

        return Y_pred

class RegressionUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if (
            module == "analysis_posttraining_PCA_SSAFLN"
            and name == "RankTruncatedPolynomialRegression"
        ):
            return RankTruncatedPolynomialRegression

        return super().find_class(module, name)




# ------------------------------------------------------------
# Load all exported artifacts
# ------------------------------------------------------------

class DigitalTwinSimulator:

    def __init__(self, artifact_dir=ARTIFACT_DIR):

        self.artifact_dir = Path(artifact_dir)

        manifest_path = self.artifact_dir / "manifest.json"

        if not manifest_path.is_file():
            raise FileNotFoundError(
                f"Artifact manifest not found: {manifest_path}\n"
                "Ensure the pretrained artifacts are included in the artifacts/ folder."
            )

        with open(manifest_path, "r") as f:
            self.manifest = json.load(f)

        config = self.manifest["model_config"]

        # ----------------------------------------------------
        # Load regression maps
        # ----------------------------------------------------

        with open(
            self.artifact_dir / "forward_regression.pkl", "rb"
        ) as f:
            self.forward_regression = RegressionUnpickler(f).load()

        with open(
            self.artifact_dir / "inverse_regression.pkl", "rb"
        ) as f:
            self.inverse_regression = RegressionUnpickler(f).load()

        # ----------------------------------------------------
        # Load PCA information
        # ----------------------------------------------------

        with open(
            self.artifact_dir / "pca_model.pkl", "rb"
        ) as f:
            self.pca = pickle.load(f)

        scaler_path = (
            self.artifact_dir / "pca_state_scaler.pkl"
        )

        if scaler_path.is_file():
            with open(scaler_path, "rb") as f:
                self.pca_state_scaler = pickle.load(f)
        else:
            self.pca_state_scaler = None

        # ----------------------------------------------------
        # Load trained neural ODE
        # ----------------------------------------------------

        use_layer_norm = (
            str(config.get("use_layer_norm", "False")).lower()
            in ("true", "yes", "1")
        )

        model_template = DynamicsNN(
            int(config["N_PCA"]),
            width=int(config["width_NN"]),
            depth=int(config["depth"]),
            activation_function=str(
                config["activation_function"]
            ),
            use_layer_norm=use_layer_norm,
            weight_init=str(config["weight_init"]),
            key=jax.random.PRNGKey(
                int(config["seed_NN"])
            ),
        )

        self.model = eqx.tree_deserialise_leaves(
            str(self.artifact_dir / "model.eqx"),
            like=model_template,
        )

        # ----------------------------------------------------
        # Width normalization
        # ----------------------------------------------------

        self.width_mean_raw = float(
            self.manifest["width_mean_raw"]
        )

        self.width_std_raw = float(
            self.manifest["width_std_raw"]
        )

        if self.width_std_raw <= 0:
            raise ValueError(
                "Saved width standard deviation must be positive."
            )

        # Conversion used by Plot95:
        # physical width (um) = 0.18 * raw width
        self.width_conversion = 0.18

        # ----------------------------------------------------
        # Empirical ranges for extrapolation warnings
        # ----------------------------------------------------

        self.width_range_um = tuple(
            self.manifest["empirical_width_um"]
        )

        self.time_range_s = tuple(
            self.manifest["empirical_times_s"]
        )

        print("Digital Twin simulator loaded successfully.")

    # --------------------------------------------------------
    # Run one synthetic experiment
    # --------------------------------------------------------

    def run_experiment(
        self,
        delta_N_initial,
        delta_S_initial,
        width_um,
        t_final,
        dt_saveat=0.01,
        dt_solve=0.001,
        consistency_threshold=0.1,
    ):

        values = np.array(
            [
                delta_N_initial,
                delta_S_initial,
                width_um,
                t_final,
                dt_saveat,
                dt_solve,
                consistency_threshold,
            ],
            dtype=float,
        )

        if not np.all(np.isfinite(values)):
            raise ValueError(
                "All experiment parameters must be finite."
            )

        if width_um <= 0:
            raise ValueError(
                "Channel width must be positive."
            )

        if t_final <= 0:
            raise ValueError(
                "Final evolution time must be positive."
            )

        if dt_saveat <= 0 or dt_solve <= 0:
            raise ValueError(
                "Integration time steps must be positive."
            )

        if consistency_threshold < 0:
            raise ValueError(
                "Consistency threshold cannot be negative."
            )

        # ----------------------------------------------------
        # 1. User-specified physical initial state
        # ----------------------------------------------------

        target_initial = np.array(
            [[delta_N_initial, delta_S_initial]],
            dtype=np.float64,
        )

        # ----------------------------------------------------
        # 2. Inverse map: physics -> PCA
        # ----------------------------------------------------

        z0 = self.inverse_regression.predict(
            target_initial
        )[0]

        # ----------------------------------------------------
        # 3. Forward map: PCA -> realized initial state
        # ----------------------------------------------------

        realized_initial = (
            self.forward_regression.predict(
                z0.reshape(1, -1)
            )[0]
        )

        initial_distance = float(
            np.linalg.norm(
                target_initial[0] - realized_initial
            )
        )

        initial_state_admissible = (
            initial_distance <= consistency_threshold
        )

        # ----------------------------------------------------
        # 4. Normalize channel width
        # ----------------------------------------------------

        width_raw = (
            float(width_um) / self.width_conversion
        )

        width_scaled = (
            width_raw - self.width_mean_raw
        ) / self.width_std_raw

        # ----------------------------------------------------
        # 5. Integrate the trained neural ODE
        #
        # This is the same helper used by Plot95.
        # ----------------------------------------------------

        """
        times, latent_trajectory = (
            integrate_from_pca_initial(
                z0=z0,
                model_trained=self.model,
                width_scaled=width_scaled,
                t_start=0.0,
                t_end=float(t_final),
                dt_saveat=float(dt_saveat),
                dt_solve=float(dt_solve),
            )
        )
        """


        # ----------------------------------------------------
        # Integrate neural ODE with an explicit solver budget
        # ----------------------------------------------------

        # Save at intervals of dt_saveat, and always include
        # the exact final time requested by the user.

        times = np.arange(
            0.0,
            float(t_final),
            float(dt_saveat),
            dtype=float,
        )

        if len(times) == 0 or not np.isclose(
            times[-1], float(t_final), rtol=0, atol=1e-10
        ):
            times = np.append(times, float(t_final))

        # Protect the website against integrations requiring
        # an excessive number of steps.
        max_solver_steps = 20000

        try:
            solution = diffeqsolve(
                ODETerm(self.model),
                Tsit5(),
                t0=0.0,
                t1=float(t_final),
                dt0=float(dt_solve),
                y0=jnp.asarray(z0),
                args=float(width_scaled),
                saveat=SaveAt(ts=jnp.asarray(times)),
                max_steps=max_solver_steps,
                throw=True,
            )

        except Exception as exc:
            if "maximum number of solver steps" in str(exc).lower():
                raise RuntimeError(
                    "The ODE solver exhausted its step budget "
                    f"({max_solver_steps} steps). This may reflect "
                    "a long evolution time or numerically difficult "
                    "extrapolated dynamics. The trajectory could "
                    "not be completed reliably."
                ) from exc

            raise

        latent_trajectory = np.asarray(solution.ys)

        if not np.all(np.isfinite(latent_trajectory)):
            raise RuntimeError(
                "The neural ODE produced non-finite latent states. "
                "The prediction is numerically unreliable."
            )


        times = np.asarray(times, dtype=float)

        latent_trajectory = np.asarray(
            latent_trajectory
        )

        # ----------------------------------------------------
        # 6. Forward map: PCA trajectory -> physical trajectory
        # ----------------------------------------------------

        physical_trajectory = (
            self.forward_regression.predict(
                latent_trajectory
            )
        )

        delta_N = physical_trajectory[:, 0]
        delta_S = physical_trajectory[:, 1]

        # ----------------------------------------------------
        # 7. Check extrapolation
        # ----------------------------------------------------

        width_extrapolation = not (
            self.width_range_um[0]
            <= width_um
            <= self.width_range_um[1]
        )

        time_extrapolation = (
            t_final > self.time_range_s[1]
        )

        # ----------------------------------------------------
        # 8. Return numerical results
        # ----------------------------------------------------

        result = {
            "target_initial_state": target_initial[0],
            "realized_initial_state": realized_initial,

            "initial_state_distance": initial_distance,
            "initial_state_admissible": (
                initial_state_admissible
            ),

            "width_um": float(width_um),
            "width_raw": float(width_raw),
            "width_scaled": float(width_scaled),

            "t_final_requested": float(t_final),
            "times": times,

            "delta_N": delta_N,
            "delta_S": delta_S,

            "latent_trajectory": latent_trajectory,

            "width_extrapolation": width_extrapolation,
            "time_extrapolation": time_extrapolation,

            "empirical_width_range_um": self.width_range_um,
            "empirical_time_range_s": self.time_range_s,
        }

        return result


# ------------------------------------------------------------
# First test
# ------------------------------------------------------------

if __name__ == "__main__":

    simulator = DigitalTwinSimulator()

    print("\nRunning first synthetic experiment...")

    result = simulator.run_experiment(
        delta_N_initial=-0.1,
        delta_S_initial=0.5,
        width_um=6.0,
        t_final=1.0,
    )

    print("\n--------------------------------")
    print("EXPERIMENT RESULTS")
    print("--------------------------------")

    print(
        "Target initial state:",
        result["target_initial_state"],
    )

    print(
        "Realized initial state:",
        result["realized_initial_state"],
    )

    print(
        "Initial state distance:",
        result["initial_state_distance"],
    )

    print(
        "Initial state admissible:",
        result["initial_state_admissible"],
    )

    print(
        "Width extrapolation:",
        result["width_extrapolation"],
    )

    print(
        "Time extrapolation:",
        result["time_extrapolation"],
    )

    print(
        "Number of time points:",
        len(result["times"]),
    )

    print(
        "Final time:",
        result["times"][-1],
    )

    print(
        "Final physical state:",
        result["delta_N"][-1],
        result["delta_S"][-1],
    )

    print("--------------------------------")
