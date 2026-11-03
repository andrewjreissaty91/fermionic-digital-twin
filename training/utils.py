from collections import defaultdict
import os
import pickle
import numpy as np
from skimage.io import imread
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler # New

from scipy.ndimage import shift # needed for vertical shift of images for PCA mean/median centering
import copy


def parse_filename(filename):
    """
    Parse a filename of the form: 'grad_iclyevap_width_time_spin1or2.png'

    Returns:
    ++++++++++++
    tuple --> (grad, iclyevap, width, time, spin1or2)
    """
    base = filename.replace(".png", "")
    parts = base.split("_")
    if len(parts) != 5:
        raise ValueError(f"Unexpected filename format: {filename}")

    grad = float(parts[0])
    iclyevap = float(parts[1])
    width = float(parts[2])
    time = float(parts[3])
    spin1or2 = int(parts[4])

    return grad, iclyevap, width, time, spin1or2


def crop_image(img, N_top=0, N_bottom=0, N_left=0, N_right=0):
    """
    crop a numpy image array by removing pixels from each side- the right thing to do for us.
    """
    h, w = img.shape[:2]

    top = N_top
    bottom = h - N_bottom
    left = N_left
    right = w - N_right

    if top >= bottom or left >= right:
        raise ValueError("Cropping values too large — resulting image would be empty!")

    return img[top:bottom, left:right]


def build_experiment_dict(image_dir, N_crop_top, N_crop_bottom, N_crop_left, N_crop_right):
    """
    Build experiment trajectories in image space.

    Returns
    +++++++++++
    experiment_dict_np --> dict
        experiment_dict_np[key] = {
            "times": np.ndarray shape (T,),
            "images": np.ndarray shape (T, n_pixels)
        }

    experiment_dict_np_notimes --> dict
        experiment_dict_np_notimes[key] = np.ndarray shape (T, n_pixels)
    """
    experiment_dict = defaultdict(lambda: {"times": [], "images": []})
    # defaultdict automatically initializes missing keys with a default value,
    # preventing KeyError exceptions

    for filename in os.listdir(image_dir):
        if not filename.endswith(".png"):
            continue

        try:
            grad, iclyevap, width, time, spin1or2 = parse_filename(filename)
        except ValueError:
            print(f"Skipping bad filename: {filename}")
            continue

        key = (grad, iclyevap, width)

        path = os.path.join(image_dir, filename)
        img = np.array(imread(path))
        img = np.rot90(img)
        img_cropped = crop_image(
            img,
            N_top=N_crop_top,
            N_bottom=N_crop_bottom,
            N_left=N_crop_left,
            N_right=N_crop_right,
        )
        img_cropped = img_cropped.astype(np.float64) / 255.0

        experiment_dict[key]["times"].append(time)
        experiment_dict[key]["images"].append(img_cropped.ravel())

    for key in experiment_dict:
        t_list = experiment_dict[key]["times"]
        im_list = experiment_dict[key]["images"]
        order = np.argsort(t_list)

        experiment_dict[key]["times"] = [t_list[i] for i in order]
        experiment_dict[key]["images"] = [im_list[i] for i in order]

    experiment_dict_np = {}
    experiment_dict_np_notimes = {}

    for key, data in experiment_dict.items():
        times_exp = np.array(data["times"], dtype=np.float64)
        imgs_exp = np.array(data["images"], dtype=np.float64)

        experiment_dict_np[key] = {
            "times": times_exp,
            "images": imgs_exp,
        }
        experiment_dict_np_notimes[key] = imgs_exp

    return experiment_dict_np, experiment_dict_np_notimes


def train_test_split_keys(test_fraction, split_seed, experiment_dict_np):
    """
    Split experiment keys into train and test sets.
    """
    all_keys = sorted(experiment_dict_np.keys())

    train_keys, test_keys = train_test_split(
        all_keys,
        test_size=test_fraction,
        random_state=split_seed,
        shuffle=True,
    )

    return all_keys, list(train_keys), list(test_keys)


# Helper functions for validation-train split of training set
def split_train_validation_keys(
    train_keys,
    validation_fraction=0.0,
    split_seed_validation=2222,
):
    """
    Split the original train_keys pool into:
        pure_train_keys
        validation_keys

    The actual Neural ODE optimization population is selected
    later according to fit_PCA_on:

        pure_train_only
            optimize on pure_train_keys and monitor validation_keys

        pure_train_validation
            optimize on all train_keys

        all_data
            optimize on all_keys
    """
    validation_fraction = float(validation_fraction)

    if validation_fraction < 0.0 or validation_fraction >= 1.0:
        raise ValueError("validation_fraction must satisfy 0 <= validation_fraction < 1.")

    train_keys = list(train_keys)

    if validation_fraction == 0.0:
        return train_keys, []

    pure_train_keys, validation_keys = train_test_split(
        train_keys,
        test_size=validation_fraction,
        random_state=split_seed_validation,
        shuffle=True,
    )

    return list(pure_train_keys), list(validation_keys)
# End of Helper functions for validation-train split of training set



# Helper functions for vertical re-centering of images for PCA mean/median centering
def compute_y_com(img):
    img = np.asarray(img, dtype=np.float64)
    total = img.sum()

    if total <= 0:
        return np.nan

    y_idx = np.arange(img.shape[0])
    vertical_profile = img.sum(axis=1)

    return np.sum(y_idx * vertical_profile) / total


def get_y_centers_for_keys(
    experiment_dict_np,
    selected_keys,
    img_h_crop,
    img_w_crop,
):
    y_vals = []

    for key in selected_keys:
        images = np.asarray(
            experiment_dict_np[key]["images"],
            dtype=np.float64,
        )

        for img_flat in images:
            img = img_flat.reshape(
                img_h_crop,
                img_w_crop,
            )
            y_vals.append(compute_y_com(img))

    return np.asarray(
        y_vals,
        dtype=np.float64,
    )


def apply_vertical_shift_to_experiment_dict(
    experiment_dict_np,
    reference_keys,
    img_h_crop,
    img_w_crop,
    shift_mode="unshifted",
):
    shifted_dict = copy.deepcopy(experiment_dict_np)

    if shift_mode == "unshifted":
        shifted_dict_notimes = {
            key: np.asarray(data["images"], dtype=np.float64)
            for key, data in shifted_dict.items()
        }
        return shifted_dict, shifted_dict_notimes, None

    y_reference = get_y_centers_for_keys(
        experiment_dict_np=experiment_dict_np,
        selected_keys=reference_keys,
        img_h_crop=img_h_crop,
        img_w_crop=img_w_crop,
    )

    if shift_mode == "median_train":
        target_y = np.nanmedian(y_reference)
    elif shift_mode == "mean_train":
        target_y = np.nanmean(y_reference)
    elif shift_mode == "image_center":
        target_y = 0.5 * (img_h_crop - 1)
    else:
        raise ValueError(
            "pca_shift_mode must be 'unshifted', 'median_train', "
            "'mean_train', or 'image_center'."
        )

    shifted_dict_notimes = {}

    for key in shifted_dict:
        times_exp = np.asarray(shifted_dict[key]["times"], dtype=np.float64)
        images = np.asarray(shifted_dict[key]["images"], dtype=np.float64)

        shifted_images = []

        for img_flat in images:
            img = img_flat.reshape(img_h_crop, img_w_crop)

            y_before = compute_y_com(img)
            dy = target_y - y_before

            img_shifted = shift(
                img,
                shift=(dy, 0.0),
                order=1,
                mode="nearest",
            )

            shifted_images.append(img_shifted.ravel())

        shifted_images = np.asarray(shifted_images, dtype=np.float64)

        shifted_dict[key] = {
            "times": times_exp,
            "images": shifted_images,
        }
        shifted_dict_notimes[key] = shifted_images

    return shifted_dict, shifted_dict_notimes, float(target_y)
# End of Helper functions for vertical re-centering of images for PCA mean/median centering


def stack_images_for_selected_keys(experiment_dict_np, selected_keys):
    """
    Stack all image vectors from the selected experiment keys into one 2D array.

    Returns
    ++++++++++
    X --> np.ndarray, shape (n_total_images, n_pixels). Nice
    """
    image_blocks = []

    for key in selected_keys:
        if key not in experiment_dict_np:
            continue
        image_blocks.append(np.asarray(experiment_dict_np[key]["images"], dtype=np.float64))

    if not image_blocks:
        raise ValueError("No image trajectories found for the selected keys.")

    return np.vstack(image_blocks)


def get_pca_fit_label(fit_PCA_on):
    """
    Convert PCA fit mode into a short label for filenames/checkpoints.
    """
    mode = str(fit_PCA_on).lower()

    if mode == "pure_train_only":
        return "PCApuretrainonly"

    elif mode == "pure_train_validation":
        return "PCApuretrainvalidation"

    elif mode == "all_data":
        return "PCAalldata"

    else:
        raise ValueError(
            "fit_PCA_on must be 'pure_train_only', "
            "'pure_train_validation', or 'all_data'."
        )

def get_keys_for_pca_fit(
    fit_PCA_on,
    pure_train_keys,
    train_keys,
    all_keys,
):
    """
    Choose which experiment keys define the PCA preprocessing fit population.

    Modes:
    ---------------------------------------------
    pure_train_only
        Pure-training experiments only.

    pure_train_validation
        Full original training pool:
        pure training + validation.

    all_data
        Pure training + validation + test.
    """
    mode = str(fit_PCA_on).lower()

    if mode == "pure_train_only":
        return list(pure_train_keys)

    elif mode == "pure_train_validation":
        return list(train_keys)

    elif mode == "all_data":
        return list(all_keys)

    else:
        raise ValueError(
            "fit_PCA_on must be 'pure_train_only', "
            "'pure_train_validation', or 'all_data'."
        )


def fit_pca_for_pipeline(
    experiment_dict_np,
    pure_train_keys,
    train_keys,
    all_keys,
    N_PCA,
    fit_PCA_on="pure_train_only",
):
    """
    Fit PCA on the experiment population selected by fit_PCA_on.
    """
    keys_used_for_pca_fit = get_keys_for_pca_fit(
        fit_PCA_on=fit_PCA_on,
        pure_train_keys=pure_train_keys,
        train_keys=train_keys,
        all_keys=all_keys,
    )

    X_fit = stack_images_for_selected_keys(
        experiment_dict_np=experiment_dict_np,
        selected_keys=keys_used_for_pca_fit,
    )

    pca = PCA(n_components=N_PCA)
    pca.fit(X_fit)

    print("PCA fit completed.")
    print("fit_PCA_on =", fit_PCA_on)
    print(
        "Number of experiment keys used for PCA fit =",
        len(keys_used_for_pca_fit),
    )
    print("X_fit shape =", X_fit.shape)
    print(
        "Explained variance ratio =",
        pca.explained_variance_ratio_,
    )
    print(
        "Cumulative explained variance =",
        np.cumsum(pca.explained_variance_ratio_),
    )

    return pca, X_fit, keys_used_for_pca_fit


def transform_experiment_dict_to_pca(experiment_dict_np, pca):
    """
    Transform image trajectories to PCA trajectories.

    Returns
    +++++++++++++
    experiment_dict_pca_np --> dict
        experiment_dict_pca_np[key] = {
            "times": np.ndarray shape (T,),
            "images_pca": np.ndarray shape (T, N_PCA)
        }

    experiment_dict_pca_np_notimes --> dict
        experiment_dict_pca_np_notimes[key] = np.ndarray shape (T, N_PCA)
    """
    experiment_dict_pca_np = {}
    experiment_dict_pca_np_notimes = {}

    for key, data in experiment_dict_np.items():
        times_exp = np.asarray(data["times"], dtype=np.float64)
        imgs_exp = np.asarray(data["images"], dtype=np.float64)

        imgs_pca_exp = pca.transform(imgs_exp).astype(np.float64)

        experiment_dict_pca_np[key] = {
            "times": times_exp,
            "images_pca": imgs_pca_exp,
        }
        experiment_dict_pca_np_notimes[key] = imgs_pca_exp

    return experiment_dict_pca_np, experiment_dict_pca_np_notimes


def save_pca_model(pca, ckpt_path, filename="pca_model.pkl"):
    """
    Save fitted PCA model to disk.
    """
    pca_path = os.path.join(ckpt_path, filename)
    with open(pca_path, "wb") as f:
        pickle.dump(pca, f)
    return pca_path


def load_pca_model(ckpt_path, filename="pca_model.pkl"):
    """
    Load fitted PCA model from disk.
    """
    pca_path = os.path.join(ckpt_path, filename)
    with open(pca_path, "rb") as f:
        pca = pickle.load(f)
    return pca


# Standard Scaler Helper Functions
def use_scaler_from_config(use_standard_scaler):
    """
    Convert the config value for use_standard_scaler into a real boolean.

    This lets the run file pass values like:
        True / False
        "True" / "False"
        "yes" / "no"
        "1" / "0"

    Returns:
    ++++++++++++++
    bool
        True if StandardScaler should be used after PCA.
        False otherwise.
    """
    if isinstance(use_standard_scaler, bool):
        return use_standard_scaler

    value = str(use_standard_scaler).lower()

    if value in ["true", "yes", "1"]:
        return True
    elif value in ["false", "no", "0"]:
        return False
    else:
        raise ValueError(
            "use_standard_scaler must be True/False, yes/no, or 1/0."
        )
    
# Use Weighted Loss Helper Function
def use_weighted_loss_from_config(use_weighted_loss):
    """
    Convert use_weighted_loss into a real boolean.
    """
    if isinstance(use_weighted_loss, bool):
        return use_weighted_loss

    value = str(use_weighted_loss).lower()

    if value in ["true", "yes", "1"]:
        return True

    elif value in ["false", "no", "0"]:
        return False

    else:
        raise ValueError(
            "use_weighted_loss must be True/False, yes/no, or 1/0."
        )
    
def fit_pca_state_scaler(experiment_dict_pca_np, train_keys):
    """
    Fit a StandardScaler on PCA-space states from the TRAIN set only.

    Each key has:
        experiment_dict_pca_np[key]["images_pca"].shape = (T_key, N_PCA)

    This function stacks all TRAIN PCA states into one array:
        Z_train.shape = (total_train_timepoints, N_PCA)

    Then it fits:
        z_scaled[:, i] = (z[:, i] - mean_i) / std_i

    The scaler should later be reused for:
        - train trajectories
        - test trajectories
        - posttraining analysis
        - synthetic initial states if needed
        - inverse-scaling before image reconstruction
    """
    Z_train = np.vstack([
        np.asarray(experiment_dict_pca_np[key]["images_pca"], dtype=np.float64)
        for key in train_keys
    ])

    # Pretty sure experiment_dict_pca_np[key]["images_pca"] has shape
    # (number of time data points for that key, N_PCA)

    scaler = StandardScaler()
    scaler.fit(Z_train)

    print("PCA-state StandardScaler fit completed.")
    print("Scaler mean =", scaler.mean_)
    print("Scaler scale =", scaler.scale_)

    return scaler

def transform_experiment_dict_with_pca_state_scaler(experiment_dict_pca_np, scaler):
    """
    Apply a fitted PCA-state StandardScaler to every trajectory.

    Input trajectories contain raw PCA states:
        images_pca = z_raw

    Output trajectories contain scaled PCA states:
        images_pca = z_scaled

    The dictionary structure is intentionally kept the same so the rest of
    the Neural ODE training code does not need to change.
    """
    experiment_dict_scaled = {}
    experiment_dict_scaled_notimes = {}

    for key, data in experiment_dict_pca_np.items():
        times_exp = np.asarray(data["times"], dtype=np.float64)
        Z_raw = np.asarray(data["images_pca"], dtype=np.float64)

        Z_scaled = scaler.transform(Z_raw).astype(np.float64)

        experiment_dict_scaled[key] = {
            "times": times_exp,
            "images_pca": Z_scaled,
        }
        experiment_dict_scaled_notimes[key] = Z_scaled

    return experiment_dict_scaled, experiment_dict_scaled_notimes

def save_pca_state_scaler(scaler, ckpt_path, filename="pca_state_scaler.pkl"):
    """
    Save the fitted PCA-state StandardScaler to the checkpoint directory.

    This is necessary because the Neural ODE is trained in the scaled PCA
    coordinate system. Later analysis must use exactly the same mean/std.
    """
    scaler_path = os.path.join(ckpt_path, filename)

    with open(scaler_path, "wb") as f:
        pickle.dump(scaler, f)

    return scaler_path

def load_pca_state_scaler(ckpt_path, filename="pca_state_scaler.pkl"):
    """
    Load the fitted PCA-state StandardScaler from the checkpoint directory.

    This is used when resuming training or when reconstructing the exact
    preprocessing pipeline during analysis.
    """
    scaler_path = os.path.join(ckpt_path, filename)

    with open(scaler_path, "rb") as f:
        scaler = pickle.load(f)

    return scaler

# PCA Statistics Helper Functions
def compute_pca_coefficient_stats(
    experiment_dict_pca_np,
    selected_keys,
):
    """
    Compute per-PCA-component mean and standard deviation
    over all PCA states/time points belonging to selected_keys.

    Returns
    +++++++++
    mean : np.ndarray, shape (N_PCA,)
    std : np.ndarray, shape (N_PCA,)
    """
    Z = np.vstack([
        np.asarray(
            experiment_dict_pca_np[key]["images_pca"],
            dtype=np.float64,
        )
        for key in selected_keys
    ])

    mean = Z.mean(axis=0)
    std = Z.std(axis=0)

    if np.any(std <= 0.0):
        bad = np.where(std <= 0.0)[0].tolist()

        raise ValueError(
            "Cannot use weighted PCA loss because one or more "
            "PCA coefficient standard deviations are zero. "
            f"Problematic component indices: {bad}"
        )

    return mean, std

# PCA Statistics Save Helper Function
def save_pca_coefficient_stats(
    ckpt_path,
    mean,
    std,
    selected_keys,
    filename="pca_coefficient_stats.npz",
):
    """
    Save PCA coefficient statistics and the keys used
    to compute them.
    """
    path = os.path.join(ckpt_path,filename,)

    selected_keys_array = np.empty(len(selected_keys),dtype=object,)

    selected_keys_array[:] = [tuple(key) for key in selected_keys]

    np.savez(
        path,
        mean=np.asarray(mean,dtype=np.float64,),
        std=np.asarray(std,dtype=np.float64,),
        selected_keys=selected_keys_array,
    )

    return path

# Loading stats function
def load_pca_coefficient_stats(
    ckpt_path,
    filename="pca_coefficient_stats.npz",
):
    """
    Load saved PCA coefficient statistics.
    """
    path = os.path.join(ckpt_path,filename,)

    with np.load(path,allow_pickle=True) as data:
        mean = np.asarray(data["mean"],dtype=np.float64,)

        std = np.asarray(data["std"],dtype=np.float64,)

        selected_keys = [tuple(key) for key in data["selected_keys"].tolist()]

    return mean, std, selected_keys

# Activation Function Helper Functions
def get_activation_label(activation_function):
    """
    Convert activation function name into a short checkpoint label.
    """
    act = str(activation_function).lower()

    if act == "relu":
        return "actRELU"
    elif act == "gelu":
        return "actGELU"
    elif act == "tanh":
        return "actTANH"
    else:
        raise ValueError(
            "activation_function must be 'relu', 'gelu', or 'tanh'."
        )
    
# Layer Normalization Helper Functions
def use_layer_norm_from_config(use_layer_norm):
    if isinstance(use_layer_norm, bool):
        return use_layer_norm

    value = str(use_layer_norm).lower()

    if value in ["true", "yes", "1"]:
        return True
    elif value in ["false", "no", "0"]:
        return False
    else:
        raise ValueError(
            "use_layer_norm must be True/False, yes/no, or 1/0."
        )
    
# ---------------------------------------------------------------------
# Build checkpoint path
# ---------------------------------------------------------------------
def make_ckpt_path(config):
    """
    Build the checkpoint path for PCA Neural ODE training runs.

    For depth=0, the model is an affine-linear ODE:

        dz/dt = W [z, width_scaled] + b

    Therefore the depth-zero run name deliberately omits:
        - width_NN
        - activation_function
        - use_layer_norm

    Those settings do not affect a depth-zero model.
    """

    img_h = int(config["img_h"])
    img_w = int(config["img_w"])
    N_crop_top = int(config["N_crop_top"])
    N_crop_bottom = int(config["N_crop_bottom"])
    N_crop_left = int(config["N_crop_left"])
    N_crop_right = int(config["N_crop_right"])
    test_fraction = float(config["test_fraction"])
    split_seed = int(config["split_seed"])

    # -------------------------------------------------------------
    # Train-validation split
    # -------------------------------------------------------------
    validation_fraction = float(config["validation_fraction"])

    split_seed_validation = int(config["split_seed_validation"])

    val_label = (
        "valNO"
        if validation_fraction == 0.0
        else (f"val{validation_fraction:.3f}_"
              f"sv{split_seed_validation}")
    )

    # -------------------------------------------------------------
    # PCA configuration
    # -------------------------------------------------------------
    N_PCA = int(config["N_PCA"])
    fit_PCA_on = config["fit_PCA_on"]
    pca_fit_label = get_pca_fit_label(fit_PCA_on)
    pca_shift_mode = config["pca_shift_mode"]
    pca_shift_label = (f"shift{str(pca_shift_mode).upper()}")

    # -------------------------------------------------------------
    # PCA-coordinate scaler
    # -------------------------------------------------------------
    use_standard_scaler = config["use_standard_scaler"]

    scaler_label = (
        "scalerYES" if use_scaler_from_config(use_standard_scaler) else "scalerNO")

    # -------------------------------------------------------------
    # Weighted loss
    # -------------------------------------------------------------
    use_weighted_loss = config["use_weighted_loss"]

    weighted_loss_label = ("weightedlossYES"
        if use_weighted_loss_from_config(use_weighted_loss) else "weightedlossNO"
    )

    # -------------------------------------------------------------
    # General optimization settings
    # -------------------------------------------------------------
    depth = int(config["depth"])
    if depth < 0:
        raise ValueError("depth must be >= 0.")
    lr = float(config["lr"])
    batch_size = int(config["batch_size"])
    seed_NN = int(config["seed_NN"])

    # -------------------------------------------------------------
    # Weight initialization
    # -------------------------------------------------------------
    weight_init = config.get("weight_init","default",)

    weight_init_mode = str(weight_init).lower()

    if weight_init_mode in ["default","equinox",]:
        weight_init_label = ("initDEFAULT")

    elif weight_init_mode in ["xg","xavier","glorot","xavier_glorot"]:
        weight_init_label = ("initXG")

    else:
        raise ValueError("weight_init must be "
                         "'default' or 'XG'.")

    # -------------------------------------------------------------
    # Saving/evaluation frequency
    # -------------------------------------------------------------
    save_every = int(config["save_every"])

    eval_loss_every = int(config["eval_loss_every"])

    save_eval_label = (f"save{save_every}_"f"eval{eval_loss_every}")

    # -------------------------------------------------------------
    # Parts shared by all architectures
    # -------------------------------------------------------------
    common_prefix = (
        f"img{img_h}x{img_w}"
        f"_T{N_crop_top}"
        f"B{N_crop_bottom}"
        f"L{N_crop_left}"
        f"R{N_crop_right}"
        f"_tf{test_fraction:.3f}"
        f"_ss{split_seed}"
        f"_{val_label}"
        f"_NPCA{N_PCA}"
        f"_{pca_fit_label}"
        f"_{pca_shift_label}"
        f"_{scaler_label}"
        f"_{weighted_loss_label}"
    )

    common_suffix = (
        f"_{weight_init_label}"
        f"_lr{lr:.3e}"
        f"_bs{batch_size}"
        f"_sNN{seed_NN}"
        f"_{save_eval_label}"
    )

    # -------------------------------------------------------------
    # Architecture-specific section
    # -------------------------------------------------------------
    if depth == 0:
        # No width_NN, activation or LayerNorm labels.
        architecture_label = ("linearODE_d0")

    else:
        width_NN = int(config["width_NN"])

        if width_NN < 1:
            raise ValueError(
                "width_NN must be >= 1 "
                "when depth > 0."
            )

        activation_function = config["activation_function"]
        activation_label = get_activation_label(activation_function)
        
        use_layer_norm = config.get("use_layer_norm","False",)

        layer_norm_label = (
            "layernormYES"
            if use_layer_norm_from_config(use_layer_norm) else "layernormNO"
        )

        architecture_label = (
            f"w{width_NN}_d{depth}"
            f"_{activation_label}"
            f"_{layer_norm_label}"
        )

    run_name = (
        f"{common_prefix}"
        f"_{architecture_label}"
        f"{common_suffix}"
    )

    base_dir = "./Training_Runs_PCA_SSAFLN_killarney"
    #base_dir = "./Training_Runs_PCA_SSAFLN"

    ckpt_path = os.path.join(
        base_dir,
        run_name,
    )

    return ckpt_path