# Neural ODE packages
import os
import random
import numpy as np

import jax
import jax.numpy as jnp
import equinox as eqx
import optax
import diffrax
from diffrax import ODETerm, Tsit5, SaveAt, diffeqsolve
from tqdm import tqdm

import json # needed for saving/loading model checkpoints before the model is fully trained

import csv

print(jax.__version__)

# Helper function for weight initialization
def apply_weight_init_to_linear(linear, key, weight_init):
    """
    Optionally replace Equinox Linear weights with Xavier/Glorot initialization.

    LayerNorm parameters are not handled here.
    """
    mode = str(weight_init).lower()

    if mode in ["default", "equinox"]:
        return linear

    if mode in ["xg", "xavier", "glorot", "xavier_glorot"]:
        initializer = jax.nn.initializers.glorot_uniform()
        new_weight = initializer(key,linear.weight.shape,linear.weight.dtype,)
        new_bias = jnp.zeros_like(linear.bias) if linear.bias is not None else None

        return eqx.tree_at(
            lambda l: (l.weight, l.bias),
            linear,
            (new_weight, new_bias))

    raise ValueError("weight_init must be 'default' or 'XG'.")

# New model (version) with Layer Norm option AND depth = 0 ALLOWED
class DynamicsNN(eqx.Module):
    """
    Neural ODE vector field in PCA space.

    Input
    +++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++
    [z, width_scaled]

    where:
        z            : PCA state, shape (dim,)
        width_scaled : scalar experimental conditioning variable

    Architectures
    +++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++
    depth = 0:
        Direct affine-linear map

            dz/dt = W [z, width_scaled] + b

        There are:
            - no hidden layers
            - no hidden width
            - no activation function
            - no LayerNorm

    depth >= 1:
        Hidden Linear -> optional LayerNorm -> activation blocks,
        followed by a final linear output layer.

    Here, depth means the number of hidden layers.
    """

    hidden_layers: tuple
    layer_norms: tuple
    output_layer: eqx.nn.Linear
    activation_function: str
    use_layer_norm: bool

    def __init__(
        self,
        dim,
        width=64,
        depth=1,
        activation_function="relu",
        use_layer_norm=False,
        weight_init="default",
        key=None
        ):

        if key is None:
            key = jax.random.PRNGKey(0)

        dim = int(dim)
        depth = int(depth)
        width = int(width)

        if depth < 0:
            raise ValueError(
                "depth must be >= 0, where depth is the "
                "number of hidden layers.")

        if depth > 0 and width < 1:
            raise ValueError("width must be >= 1 when depth > 0.")

        activation_function = str(activation_function).lower()

        if isinstance(use_layer_norm, bool):
            requested_layer_norm = use_layer_norm
        else:
            layer_norm_value = str(use_layer_norm).lower()

            if layer_norm_value in ["true","yes","1",]:
                requested_layer_norm = True

            elif layer_norm_value in ["false","no","0",]:
                requested_layer_norm = False

            else:
                raise ValueError(
                    "use_layer_norm must be "
                    "True/False, yes/no, or 1/0.")

        # PCA coordinates plus one scalar width-conditioning variable.
        input_size = dim + 1

        # One PRNG key per hidden layer, plus one for the output layer.
        keys = jax.random.split(key,depth + 1,)

        hidden_layers = []
        layer_norms = []

        for i in range(depth):
            layer_in_size = (input_size if i == 0 else width)

            linear = eqx.nn.Linear(
                in_features=layer_in_size,
                out_features=width,
                key=keys[i],)

            linear = apply_weight_init_to_linear(
                linear=linear,
                key=keys[i],
                weight_init=weight_init,)

            hidden_layers.append(linear)

            if requested_layer_norm:
                layer_norms.append(eqx.nn.LayerNorm(width))
            else:
                layer_norms.append(None)

        self.hidden_layers = tuple(hidden_layers)
        self.layer_norms = tuple(layer_norms)

        # depth=0:
        #     output layer receives [z, width_scaled] directly.
        #
        # depth>=1:
        #     output layer receives the final hidden representation.
        output_in_size = (
            input_size
            if depth == 0
            else width
        )

        output_layer = eqx.nn.Linear(
            in_features=output_in_size,
            out_features=dim,
            key=keys[-1],
        )

        self.output_layer = apply_weight_init_to_linear(
            linear=output_layer,
            key=keys[-1],
            weight_init=weight_init,
        )

        self.activation_function = (activation_function)

        # LayerNorm is automatically inactive at depth zero.
        self.use_layer_norm = (requested_layer_norm and depth > 0)

    def __call__(self,t,z,args=None,):
        width_scaled = args

        x = jnp.concatenate([z,jnp.atleast_1d(width_scaled),])

        # With depth=0, hidden_layers is empty, so x is sent
        # directly to output_layer without normalization or activation.
        if len(self.hidden_layers) > 0:
            activation_fn = get_activation_function(
                self.activation_function)

            for linear, norm in zip(self.hidden_layers,self.layer_norms):
                x = linear(x)

                if norm is not None:
                    x = norm(x)

                x = activation_fn(x)

        return self.output_layer(x)



def solve_one(model, t_eval, Z_true_pca, width_scaled):
    '''
    Solve one PCA-space trajectory using the trained/fitted Neural ODE.
    '''
    term = diffrax.ODETerm(model)
    sol = diffrax.diffeqsolve(
        term,
        diffrax.Tsit5(),
        t0=t_eval[0],
        t1=t_eval[-1],
        dt0=1e-3,
        y0=Z_true_pca[0],
        args=width_scaled,
        saveat=diffrax.SaveAt(ts=t_eval),
        stepsize_controller=diffrax.PIDController(rtol=1e-5, atol=1e-7), # PIDController: Adapts the step size to produce a solution accurate to a given tolerance
        adjoint=diffrax.RecursiveCheckpointAdjoint(), # "adjoint" is explained in the Neural ODE paper. There is a diff eq for the adjoint.
        max_steps=200000,
    )
    return sol.ys


# Loss function now taking use weighted loss into account
def loss_fn(
    model,
    trajectories,
    batch_keys,
    use_weighted_loss=False,
    pca_coefficient_std=None,
):
    """
    Mean trajectory loss over a batch of experiment keys.

    If use_weighted_loss=False:
        ordinary MSE in raw PCA coordinates.

    If use_weighted_loss=True:
        each PCA-component squared error is divided
        by sigma_j^2.
    """
    if (use_weighted_loss and pca_coefficient_std is None):
        raise ValueError(
            "pca_coefficient_std must be provided "
            "when use_weighted_loss=True."
        )

    if pca_coefficient_std is not None:
        pca_coefficient_std = jnp.asarray(pca_coefficient_std)

    loss = 0.0
    n = 0

    for key in batch_keys:
        data = trajectories[key]

        t_eval = data["times"]
        Z_true_pca = data["images_pca"]
        width_scaled = data["width_scaled"]

        Z_pred_pca = solve_one(model,t_eval,Z_true_pca,width_scaled)

        squared_error = (Z_pred_pca - Z_true_pca) ** 2

        if use_weighted_loss:
            squared_error = squared_error / (pca_coefficient_std ** 2)

        loss += jnp.mean(squared_error)

        n += 1

    return loss / n



def make_step(
    model,
    opt_state,
    opt,
    trajectories,
    batch_keys,
    use_weighted_loss=False,
    pca_coefficient_std=None,
):
    '''
    One optimization step.
    '''
    loss, grads = eqx.filter_value_and_grad(loss_fn)(
        model,
        trajectories,
        batch_keys,
        use_weighted_loss,
        pca_coefficient_std,
    )
    grads = eqx.filter(grads, eqx.is_array)
    updates, opt_state = opt.update(grads, opt_state)
    model = eqx.apply_updates(model, updates)
    return model, opt_state, loss




def set_all_seeds(seed):
    '''
    Let's set python/numpy/jax seeds consistently, this was good advice from the past.
    '''
    random.seed(seed)
    np.random.seed(seed)
    key = jax.random.PRNGKey(seed)
    return key

# Helper Function for train_neural_ode_multi
def save_training_checkpoint(model, opt_state, ckpt_path, completed_epochs, status):
    """
    Save model, optimizer state, and metadata.

    completed_epochs should mean:
        number of epochs fully completed.
    """

    model_path = os.path.join(ckpt_path, "model.eqx")
    opt_state_path = os.path.join(ckpt_path, "opt_state.eqx")
    metadata_path = os.path.join(ckpt_path, "metadata.json")

    # Temporary paths reduce the chance of leaving a corrupted checkpoint
    # if the job is killed during writing.
    model_tmp_path = os.path.join(ckpt_path, "model_tmp.eqx")
    opt_state_tmp_path = os.path.join(ckpt_path, "opt_state_tmp.eqx")
    metadata_tmp_path = os.path.join(ckpt_path, "metadata_tmp.json")

    eqx.tree_serialise_leaves(model_tmp_path, model)
    eqx.tree_serialise_leaves(opt_state_tmp_path, opt_state)

    metadata = {"completed_epochs": int(completed_epochs),"status": status,}

    with open(metadata_tmp_path, "w") as f:
        json.dump(metadata, f, indent=2)

    os.replace(model_tmp_path, model_path)
    os.replace(opt_state_tmp_path, opt_state_path)
    os.replace(metadata_tmp_path, metadata_path)

    print(
        f"Saved checkpoint at completed_epochs={completed_epochs}, "
        f"status={status}"
    )

# Helper functions for loss evaluation during training
def evaluate_full_loss(
    model,
    trajectories,
    use_weighted_loss=False,
    pca_coefficient_std=None,
):
    """
    Full mean trajectory loss over all keys in trajectories.
    No batching/random sampling.
    """
    trajectory_keys = sorted(trajectories.keys())

    if len(trajectory_keys) == 0:
        return None

    return float(loss_fn(
        model,
        trajectories,
        trajectory_keys,
        use_weighted_loss=use_weighted_loss,
        pca_coefficient_std=pca_coefficient_std))


def append_loss_history(
    ckpt_path,
    epoch,
    training_loss,
    validation_loss=None,
):
    """
    Append one row to loss_history.csv.
    """
    loss_history_path = os.path.join(ckpt_path, "loss_history.csv")
    file_exists = os.path.exists(loss_history_path)

    with open(loss_history_path, "a", newline="") as f:
        writer = csv.writer(f)

        if not file_exists:
            writer.writerow([
                "epoch",
                "training_loss",
                "validation_loss",
            ])

        writer.writerow([
            int(epoch),
            float(training_loss),
            (
                ""
                if validation_loss is None
                else float(validation_loss)
            ),
        ])

# Helper Function to trim the loss history if a job is killed etc.
def trim_loss_history_after_epoch(
    ckpt_path,
    completed_epochs,
):
    """
    Remove all rows whose epoch exceeds the last completed checkpoint.
    """
    print("------------------")
    print("Checking loss_history.csv")

    loss_history_path = os.path.join(
        ckpt_path,
        "loss_history.csv",
    )

    if not os.path.exists(loss_history_path):
        return

    with open(loss_history_path, "r", newline="") as f:
        rows = list(csv.reader(f))

    if len(rows) == 0:
        return

    kept_rows = [rows[0]]

    for row in rows[1:]:
        if len(row) == 0:
            continue

        epoch = int(row[0])

        if epoch <= completed_epochs:
            kept_rows.append(row)

    with open(loss_history_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerows(kept_rows)
    
    # Print statements just to check
    before = len(rows) - 1
    after = len(kept_rows) - 1
    if before == after:
        print("loss_history.csv already consistent.")
    else:
        print(
            f"Trimmed loss_history.csv "
            f"from {before} to {after} saved evaluations."
        )
# End of Helper Function to trim the loss history if a job is killed etc.

# Function to verify that a resumed run is consistent with the existing checkpoint
def check_resume_settings(
    ckpt_path,
    validation_fraction,
    split_seed_validation,
    save_every,
    eval_loss_every,
    fit_PCA_on,
    N_PCA,
    pca_shift_mode,
    use_standard_scaler,
    use_weighted_loss,
):
    '''
    Verify that a resumed run is compatible with the
    preprocessing and training settings of the existing run.
    '''

    config_path = os.path.join(
        ckpt_path,
        "config.json",
    )

    if not os.path.exists(config_path):
        print("------------------")
        print("No config.json found.")
        print("Skipping resume compatibility check.")
        print("------------------")
        return

    with open(config_path, "r") as f:
        saved_config = json.load(f)

    current_scaler = str(
        use_standard_scaler
    ).lower()

    saved_scaler = str(saved_config["use_standard_scaler"]).lower()
    current_weighted_loss = str(use_weighted_loss).lower()
    saved_weighted_loss = str(saved_config.get("use_weighted_loss","False",)).lower()

    comparisons = {
        "validation_fraction": (
            float(validation_fraction),
            float(saved_config["validation_fraction"]),
        ),

        "split_seed_validation": (
            int(split_seed_validation),
            int(saved_config["split_seed_validation"]),
        ),

        "save_every": (
            int(save_every),
            int(saved_config["save_every"]),
        ),

        "eval_loss_every": (
            int(eval_loss_every),
            int(saved_config["eval_loss_every"]),
        ),

        "fit_PCA_on": (
            str(fit_PCA_on).lower(),
            str(saved_config["fit_PCA_on"]).lower(),
        ),

        "N_PCA": (
            int(N_PCA),
            int(saved_config["N_PCA"]),
        ),

        "pca_shift_mode": (
            str(pca_shift_mode).lower(),
            str(saved_config["pca_shift_mode"]).lower(),
        ),

        "use_standard_scaler": (
            current_scaler,
            saved_scaler,
        ),

        "use_weighted_loss": (
            current_weighted_loss,
            saved_weighted_loss,
        ),
    }

    for name, (current, saved) in comparisons.items():
        if current != saved:
            raise ValueError(
                f"Cannot resume run because '{name}' changed.\n"
                f"Current value    : {current}\n"
                f"Checkpoint value : {saved}")

    print("Resume compatibility check passed.")
# End of Function to verify that a resumed run is consistent with the existing checkpoint

def save_loss_summary(
    ckpt_path,
    final_epoch,
    final_training_loss,
    final_validation_loss=None,
    validation_fraction=0.0,
    split_seed_validation=0,
    save_every=0,
    eval_loss_every=0,
):
    """
    Save final loss values for model-complexity comparisons.
    """
    summary = {
        "final_epoch": int(final_epoch),
        "final_training_loss": float(final_training_loss),
        "final_validation_loss":
            None if final_validation_loss is None
            else float(final_validation_loss),
        "validation_fraction": float(validation_fraction),
        "split_seed_validation": int(split_seed_validation),
        "save_every": int(save_every),
        "eval_loss_every": int(eval_loss_every),
    }

    summary_path = os.path.join(ckpt_path, "loss_summary.json")
    tmp_path = os.path.join(ckpt_path, "loss_summary_tmp.json")

    with open(tmp_path, "w") as f:
        json.dump(summary, f, indent=2)

    os.replace(tmp_path, summary_path)
# End of Helper functions for train_neural_ode_multi

def train_neural_ode_multi(
    trajectories,
    validation_trajectories=None,
    validation_fraction=0.0,
    split_seed_validation=0,    
    n_epochs=1500,
    lr=1e-3,
    width=64,
    depth=1,
    activation_function="relu",
    use_layer_norm=False,
    weight_init="default",
    seed=0,
    batch_size=32,
    start_epoch=0,
    model=None,
    opt_state=None,
    ckpt_path=None,
    save_every=0,
    eval_loss_every=0,
    use_weighted_loss=False,
    pca_coefficient_std=None,
):
    '''
    Train the Neural ODE on PCA-space trajectories.

    Arguments
    -----------------
    trajectories is a dict that looks like
        trajectories[key] = {
            "times": ...,
            "images_pca": ...,
            "width_scaled": ...
        }

    And the rest
    '''
    key = set_all_seeds(seed)

    trajectory_keys = sorted(trajectories.keys())
    validation_enabled = (
        validation_trajectories is not None
        and len(validation_trajectories) > 0
    )

    if validation_enabled:
        print("Validation enabled.")
        print("Number of validation trajectories =", len(validation_trajectories))
    else:
        print("Validation disabled.")
        print("No validation losses will be computed.")

    if batch_size > len(trajectory_keys):
        raise ValueError(
            f"batch_size={batch_size} is larger than number of trajectories={len(trajectory_keys)}"
        )

    first_key = trajectory_keys[0]
    dim = jnp.asarray(trajectories[first_key]["images_pca"]).shape[1]

    if model is None:
        model = DynamicsNN(
            dim,
            width=width,
            depth=depth,
            activation_function=activation_function,
            use_layer_norm=use_layer_norm,
            weight_init=weight_init,
            key=key,
        )

        params = eqx.filter(model, eqx.is_array)
        leaves = jax.tree_util.tree_leaves(params)
        print("PARAM CHECKSUMS:", [float(jnp.sum(x)) for x in leaves[:5]])

        

    opt = optax.adam(lr)

    if opt_state is None:
        params = eqx.filter(model, eqx.is_array)
        opt_state = opt.init(params)

    for epoch in tqdm(range(start_epoch, n_epochs)):
        epoch_rng = random.Random(seed + epoch)
        batch_keys = epoch_rng.sample(trajectory_keys, batch_size)

        '''
        if epoch == 0:
            print("EPOCH 0 BATCH KEYS:", batch_keys)
        
        if epoch == 0:
            first_key = batch_keys[0]
            data = trajectories[first_key]
            print("FIRST KEY:", first_key)
            print("times checksum:", float(jnp.sum(data["times"])))
            print("images_pca checksum:", float(jnp.sum(data["images_pca"])))
            print("images_pca abs checksum:", float(jnp.sum(jnp.abs(data["images_pca"]))))
            print("width_scaled:", float(data["width_scaled"]))
        '''

        model, opt_state, loss = make_step(
            model,
            opt_state,
            opt,
            trajectories,
            batch_keys,
            use_weighted_loss=use_weighted_loss,
            pca_coefficient_std=pca_coefficient_std,
        )

        completed_epochs = epoch + 1

        # Evaluate and save loss history if requested
        if (ckpt_path is not None
            and eval_loss_every is not None
            and int(eval_loss_every) > 0
            and completed_epochs % int(eval_loss_every) == 0
        ):
            training_loss = evaluate_full_loss(
                model,
                trajectories,
                use_weighted_loss=use_weighted_loss,
                pca_coefficient_std=pca_coefficient_std,
            )

            if validation_enabled:
                validation_loss = evaluate_full_loss(
                    model,
                    validation_trajectories,
                    use_weighted_loss=use_weighted_loss,
                    pca_coefficient_std=pca_coefficient_std,
                )
            else:
                validation_loss = None

            append_loss_history(
                ckpt_path=ckpt_path,
                epoch=completed_epochs,
                training_loss=training_loss,
                validation_loss=validation_loss,
            )

            print(
                f"Eval epoch {completed_epochs}: "
                f"training_loss = {training_loss}"
                + ("" if validation_loss is None
                    else f", validation_loss = {validation_loss}")
            )

        # Save checkpoint if requested
        if (ckpt_path is not None
            and save_every is not None
            and int(save_every) > 0
            and completed_epochs % int(save_every) == 0):
            save_training_checkpoint(
                model=model,
                opt_state=opt_state,
                ckpt_path=ckpt_path,
                completed_epochs=completed_epochs,
                status="in_progress",
            )
            #print("Saved checkpoint during training at epoch", completed_epochs)

        '''
        # This is the minibatch loss, which is not the same as the
        # full loss over all trajectories.
        if epoch % 50 == 0:
            print(f"Epoch {epoch}: minibatch training loss = {loss:.6f}")
        '''

    # Save final checkpoint and losses
    if ckpt_path is not None:
        final_training_loss = evaluate_full_loss(
            model,
            trajectories,
            use_weighted_loss=use_weighted_loss,
            pca_coefficient_std=pca_coefficient_std,
        )

        if validation_enabled:
            final_validation_loss = evaluate_full_loss(
                model,
                validation_trajectories,
                use_weighted_loss=use_weighted_loss,
                pca_coefficient_std=pca_coefficient_std,
            )
        else:
            final_validation_loss = None

        save_loss_summary(
            ckpt_path=ckpt_path,
            final_epoch=n_epochs,
            final_training_loss=final_training_loss,
            final_validation_loss=final_validation_loss,
            validation_fraction=validation_fraction,
            split_seed_validation=split_seed_validation,
            save_every=save_every,
            eval_loss_every=eval_loss_every,
        )

        # Also make sure final epoch appears in loss_history.csv
        if (eval_loss_every <= 0 or n_epochs % eval_loss_every != 0):
            append_loss_history(
                ckpt_path=ckpt_path,
                epoch=n_epochs,
                training_loss=final_training_loss,
                validation_loss=final_validation_loss,
            )

    return model, opt_state

# Helper functions for activation function
def get_activation_function(activation_function):
    """
    Map a string name to a JAX activation function.
    """
    act = str(activation_function).lower()

    if act == "relu":
        return jax.nn.relu
    elif act == "gelu":
        return jax.nn.gelu
    elif act == "tanh":
        return jnp.tanh
    else:
        raise ValueError(
            "activation_function must be 'relu', 'gelu', or 'tanh'."
        )