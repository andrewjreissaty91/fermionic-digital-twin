import os
import json
import numpy as np
os.environ["XLA_FLAGS"] = (
    "--xla_cpu_multi_thread_eigen=false "
    "intra_op_parallelism_threads=1"
)
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import equinox as eqx
import optax



from utils import (
    build_experiment_dict,
    train_test_split_keys,
    split_train_validation_keys,
    fit_pca_for_pipeline,
    transform_experiment_dict_to_pca,
    save_pca_model,
    load_pca_model,
    make_ckpt_path,
    use_scaler_from_config,
    fit_pca_state_scaler,
    transform_experiment_dict_with_pca_state_scaler,
    save_pca_state_scaler,
    load_pca_state_scaler,
    use_layer_norm_from_config,
    apply_vertical_shift_to_experiment_dict,
    get_keys_for_pca_fit,
    use_weighted_loss_from_config,
    compute_pca_coefficient_stats,
    save_pca_coefficient_stats,
    load_pca_coefficient_stats,
)

from utils_neurODE import (
    train_neural_ode_multi,
    DynamicsNN,
    save_training_checkpoint,
    trim_loss_history_after_epoch,
    check_resume_settings,
)

def keys_to_object_array(keys):
    """
    Convert experiment tuple keys into a one-dimensional
    NumPy object array.
    """
    array = np.empty(len(keys),dtype=object,)

    array[:] = [tuple(key) for key in keys]

    return array


def main(config):
    DEVICE = jax.devices()[-1].device_kind
    print("DEVICE (Roeland's way) =", DEVICE)
    print("jax.devices()[0].platform =", jax.devices()[0].platform)
    print("jax.devices() =", jax.devices())

    # Paths
    image_dir = config["image_dir"]
    csv_path = config["csv_path"] 

    # Image params
    img_h = config["img_h"]
    img_w = config["img_w"]
    N_crop_top = config["N_crop_top"]
    N_crop_bottom = config["N_crop_bottom"]
    N_crop_left = config["N_crop_left"]
    N_crop_right = config["N_crop_right"]

    # PCA params
    fit_PCA_on = config["fit_PCA_on"]
    N_PCA = config["N_PCA"]
    pca_shift_mode = config["pca_shift_mode"] # options: 'unshifted', 'median_train', 'mean_train', 'image_center'
    
    # Standard scaler
    use_standard_scaler = config["use_standard_scaler"]
    use_standard_scaler_bool = use_scaler_from_config(use_standard_scaler)

    # Weighted loss in the case of no Standard Scaler
    use_weighted_loss = config["use_weighted_loss"]
    use_weighted_loss_bool = use_weighted_loss_from_config(use_weighted_loss)

    if (use_standard_scaler_bool and use_weighted_loss_bool):
        raise ValueError(
            "use_weighted_loss=True is currently only "
            "supported when use_standard_scaler=False."
        )

    # Data split
    test_fraction = config["test_fraction"]
    split_seed = config["split_seed"]

    # Validation split
    validation_fraction = config["validation_fraction"]
    split_seed_validation = config["split_seed_validation"]

    # Neural ODE arguments
    n_epochs = config["n_epochs"]
    save_every = config["save_every"]
    lr = config["lr"]
    width_NN = config["width_NN"]
    depth = config["depth"]
    seed_NN = config["seed_NN"]
    batch_size = config["batch_size"]
    activation_function = config["activation_function"]

    # How often to evaluate the training and validation loss during training
    eval_loss_every = config["eval_loss_every"]

    # Layer Normalization
    use_layer_norm = config["use_layer_norm"]
    use_layer_norm_bool = use_layer_norm_from_config(use_layer_norm)

    # Neural Network parameter initialization
    weight_init = config["weight_init"]

    # Make checkpoint path
    ckpt_path = make_ckpt_path(config)
    os.makedirs(ckpt_path, exist_ok=True)

    metadata_path = os.path.join(ckpt_path, "metadata.json")
    pca_model_path = os.path.join(ckpt_path, "pca_model.pkl")
    pca_info_path = os.path.join(ckpt_path, "pca_info.npz")
    width_stats_path = os.path.join(ckpt_path, "width_stats.npz")
    split_keys_path = os.path.join(ckpt_path, "split_keys.npz")
    # Standard scaler path
    pca_state_scaler_path = os.path.join(ckpt_path, "pca_state_scaler.pkl")
    pca_coefficient_stats_path = os.path.join(ckpt_path,
                    "pca_coefficient_stats.npz",)

    # Save config / input arguments in a JSON file
    config_path = os.path.join(ckpt_path,"config.json",)

    if not os.path.exists(config_path):
        with open(config_path, "w") as f:
            json.dump(config, f, indent=2)

        print("Saved new config.json.")

    else:
        print("Existing config.json found. "
              "Preserving it for resume compatibility checking.")

    # +++++++++++++++++++++++++++++++++++++++++++++++++++++++
    # Build experiment trajectories in image space
    # +++++++++++++++++++++++++++++++++++++++++++++++++++++++
    experiment_dict_np, experiment_dict_np_notimes = build_experiment_dict(
        image_dir,
        N_crop_top,
        N_crop_bottom,
        N_crop_left,
        N_crop_right,
    )

    print(f"Built trajectories for {len(experiment_dict_np_notimes)} experiments.")

    # +++++++++++++++++++++++++++++++++++++++++++++++++++++++
    # Split into train/test by experiment key
    # +++++++++++++++++++++++++++++++++++++++++++++++++++++++
    all_keys, train_keys, test_keys = train_test_split_keys(
        test_fraction,
        split_seed,
        experiment_dict_np,
    )

    pure_train_keys, validation_keys = split_train_validation_keys(
        train_keys,
        validation_fraction,
        split_seed_validation,
    )

    pca_fit_keys = get_keys_for_pca_fit(
        fit_PCA_on=fit_PCA_on,
        pure_train_keys=pure_train_keys,
        train_keys=train_keys,
        all_keys=all_keys,
    )

    # The same population selected by fit_PCA_on
    # is used for Neural ODE optimization.
    neural_ode_train_keys = list(
        pca_fit_keys
    )

    if str(fit_PCA_on).lower() == "pure_train_only":
        monitoring_validation_keys = list(validation_keys)

    else:
        monitoring_validation_keys = []
    
    print("------------------")
    print("Neural ODE training population")
    print("fit_PCA_on =", fit_PCA_on)
    print("Number of PCA reference keys =", len(pca_fit_keys))
    print("Number of Neural ODE training trajectories =",
        len(neural_ode_train_keys),)
    print("Number of held-out validation trajectories =",
        len(monitoring_validation_keys),)
    print("------------------")


    print("-----------------OLD PRINT STATEMENTS---------------")
    print("Train pool experiments =", len(train_keys))
    print("Pure train experiments =", len(pure_train_keys))
    print("Validation experiments =", len(validation_keys))
    print("Test experiments       =", len(test_keys))
    print("-----------END OF OLD PRINT STATEMENTS--------------")

    np.savez(
    split_keys_path,
    train_keys=keys_to_object_array(train_keys),
    pure_train_keys=keys_to_object_array(pure_train_keys),
    validation_keys=keys_to_object_array(validation_keys),
    test_keys=keys_to_object_array(test_keys),
    neural_ode_train_keys=keys_to_object_array(neural_ode_train_keys),
    monitoring_validation_keys=keys_to_object_array(monitoring_validation_keys),
    )

    # +++++++++++++++++++++++++++++++++++++++++++++++++++++++
    # Apply vertical shift to PCA trajectories if specified
    # +++++++++++++++++++++++++++++++++++++++++++++++++++++++
    img_h_crop = img_h - N_crop_top - N_crop_bottom
    img_w_crop = img_w - N_crop_left - N_crop_right

    experiment_dict_np, experiment_dict_np_notimes, pca_shift_target_y = (
        apply_vertical_shift_to_experiment_dict(
            experiment_dict_np=experiment_dict_np,
            reference_keys=pca_fit_keys,
            img_h_crop=img_h_crop,
            img_w_crop=img_w_crop,
            shift_mode=pca_shift_mode,
        )
    )

    print("pca_shift_mode =", pca_shift_mode)
    print("pca_shift_target_y =", pca_shift_target_y)

    np.savez(
        os.path.join(ckpt_path, "pca_shift_info.npz"),
        pca_shift_mode=np.array(pca_shift_mode),
        pca_shift_target_y=np.array(
            np.nan if pca_shift_target_y is None else pca_shift_target_y))

    # +++++++++++++++++++++++++++++++++++++++++++++++++++++++
    # Decide whether this is a fresh run or a run we resume from a checkpoint
    # +++++++++++++++++++++++++++++++++++++++++++++++++++++++
    start_epoch = 0
    model = None
    opt_state = None

    resuming_run = False
    if os.path.exists(metadata_path):
        with open(metadata_path, "r") as f:
            metadata = json.load(f)

        completed_epochs = metadata["completed_epochs"]
        print("------------------")
        print("past run exists")
        print("completed_epochs =", completed_epochs)

        if completed_epochs >= n_epochs:
            print("completed_epochs >= n_epochs clearly. Thus:")
            print("Training already completed. Skipping this run.")
            return True

        print(f"Resuming from epoch {completed_epochs}")
        start_epoch = completed_epochs
        check_resume_settings(
            ckpt_path=ckpt_path,
            validation_fraction=validation_fraction,
            split_seed_validation=split_seed_validation,
            save_every=save_every,
            eval_loss_every=eval_loss_every,
            fit_PCA_on=fit_PCA_on,
            N_PCA=N_PCA,
            pca_shift_mode=pca_shift_mode,
            use_standard_scaler=use_standard_scaler,
            use_weighted_loss=use_weighted_loss,
        )

        trim_loss_history_after_epoch(ckpt_path=ckpt_path,
                                      completed_epochs=completed_epochs,)

        resuming_run = True
        print("------------------")
    else:
        print("------------------")
        print("No past run exists. Starting Fresh")
        print("------------------")

    # +++++++++++++++++++++++++++++++++++++++++++++++++++++++
    # PCA block. Let's go...
    # +++++++++++++++++++++++++++++++++++++++++++++++++++++++
    print("------------------")
    print("Start of PCA block")
    print("------------------")

    if os.path.exists(pca_model_path):
        pca = load_pca_model(ckpt_path)
        print("Loaded existing PCA model from:", pca_model_path)

    else:
        print("No saved PCA model found. Fitting PCA from scratch.")
        pca, X_fit, keys_used_for_pca_fit = fit_pca_for_pipeline(
            experiment_dict_np=experiment_dict_np,
            pure_train_keys=pure_train_keys,
            train_keys=train_keys,
            all_keys=all_keys,
            N_PCA=N_PCA,
            fit_PCA_on=fit_PCA_on,
        )

        save_pca_model(pca, ckpt_path)

        np.savez(
            pca_info_path,
            N_PCA=N_PCA,
            fit_PCA_on=np.array(fit_PCA_on),
            explained_variance_ratio=pca.explained_variance_ratio_,
            cumulative_explained_variance=np.cumsum(pca.explained_variance_ratio_),
            keys_used_for_pca_fit=keys_to_object_array(keys_used_for_pca_fit),
        )

        print("Saved PCA model to:", pca_model_path)
        print("Saved PCA info to:", pca_info_path)
    
    # +++++++++++++++++++++++++++++++++++++++++++++++++++++++
    # Quick diagnostic: visualize first PCA components
    # after current preprocessing / vertical shift
    # +++++++++++++++++++++++++++++++++++++++++++++++++++++++
    '''
    if True:  # set to False when you are done testing
        import matplotlib.pyplot as plt

        K_plot = min(8, N_PCA)

        fig, axes = plt.subplots(K_plot,1,figsize=(8, 1.15 * K_plot),)

        if K_plot == 1:
            axes = [axes]

        for i in range(K_plot):
            component_img = pca.components_[i].reshape(img_h_crop, img_w_crop)

            axes[i].imshow(
                component_img,
                cmap="viridis",
                vmin=component_img.min(),
                vmax=component_img.max(),
                aspect="auto",
            )

            axes[i].axis("off")
            axes[i].text(
                -0.035,
                0.5,
                rf"$\mathbf{{v}}_{{{i + 1}}}$",
                transform=axes[i].transAxes,
                ha="center",
                va="center",
                fontsize=18,
                bbox=dict(
                    boxstyle="square,pad=0.35",
                    facecolor="#EAF4FF",
                    edgecolor="black",
                    linewidth=1.5,
                ),
            )

        fig.suptitle(f"PCA components: shift_mode={pca_shift_mode}, N_PCA={N_PCA}",
                     fontsize=16)

        plt.tight_layout()
        plt.savefig('TEST_unshifted.jpg', bbox_inches="tight")
        plt.show()
    '''
    # +++++++++++++++++++++++++++++++++++++++++++++++++++++++
    # End of quick diagnostic
    # +++++++++++++++++++++++++++++++++++++++++++++++++++++++

    experiment_dict_pca_np, experiment_dict_pca_np_notimes = transform_experiment_dict_to_pca(
        experiment_dict_np=experiment_dict_np,
        pca=pca,
    )

    # +++++++++++++++++++++++++++++++++++++++++++++++++++++++
    # PCA coefficient statistics
    # +++++++++++++++++++++++++++++++++++++++++++++++++++++++

    if os.path.exists(pca_coefficient_stats_path):
        (pca_coefficient_mean,
         pca_coefficient_std,
         stats_selected_keys,
        ) = load_pca_coefficient_stats(ckpt_path)

        expected_keys = sorted(neural_ode_train_keys)

        loaded_keys = sorted(stats_selected_keys)

        if loaded_keys != expected_keys:
            raise ValueError(
                "Loaded PCA coefficient statistics were computed "
                "using a different training-key population.\n"
                f"Expected keys: {expected_keys}\n"
                f"Loaded keys:   {loaded_keys}"
            )

        print(
            "Loaded existing PCA coefficient statistics from:",
            pca_coefficient_stats_path,
        )

        print("PCA coefficient-statistics key check passed.")

    else:
        (pca_coefficient_mean,
         pca_coefficient_std,
        ) = compute_pca_coefficient_stats(
            experiment_dict_pca_np=experiment_dict_pca_np,
            selected_keys=neural_ode_train_keys,)

        save_pca_coefficient_stats(
            ckpt_path=ckpt_path,
            mean=pca_coefficient_mean,
            std=pca_coefficient_std,
            selected_keys=neural_ode_train_keys,
        )

        print("Saved PCA coefficient statistics to:",pca_coefficient_stats_path,)
    
    pca_coefficient_mean = np.asarray(pca_coefficient_mean,dtype=np.float64,)
    pca_coefficient_std = np.asarray(pca_coefficient_std,dtype=np.float64,)

    if pca_coefficient_mean.shape != (N_PCA,):
        raise ValueError(
            "PCA coefficient mean has the wrong shape. "
            f"Expected {(N_PCA,)}, got "
            f"{pca_coefficient_mean.shape}.")

    if pca_coefficient_std.shape != (N_PCA,):
        raise ValueError(
            "PCA coefficient std has the wrong shape. "
            f"Expected {(N_PCA,)}, got "
            f"{pca_coefficient_std.shape}.")

    if not np.all(np.isfinite(pca_coefficient_mean)):
        raise ValueError("PCA coefficient means contain non-finite values.")

    if not np.all(np.isfinite(pca_coefficient_std)):
        raise ValueError(
            "PCA coefficient standard deviations contain "
            "non-finite values.")

    if np.any(pca_coefficient_std <= 0.0):
        raise ValueError(
            "All PCA coefficient standard deviations must "
            "be strictly positive.")



    # Some print statements.
    print("PCA coefficient mean =",pca_coefficient_mean,)
    print("PCA coefficient std =",pca_coefficient_std,)



    if use_standard_scaler_bool:
        print("------------------")
        print("Applying StandardScaler after PCA")
        print("------------------")

        if os.path.exists(pca_state_scaler_path):
            pca_state_scaler = load_pca_state_scaler(ckpt_path)
            print("Loaded existing PCA-state scaler from:", pca_state_scaler_path)

        else:
            print("No saved PCA-state scaler found. Fitting scaler from scratch.")
            pca_state_scaler = fit_pca_state_scaler(
                experiment_dict_pca_np=experiment_dict_pca_np,
                train_keys=neural_ode_train_keys)

            save_pca_state_scaler(pca_state_scaler, ckpt_path)
            print("Saved PCA-state scaler to:", pca_state_scaler_path)

        experiment_dict_pca_np, experiment_dict_pca_np_notimes = (
            transform_experiment_dict_with_pca_state_scaler(
                experiment_dict_pca_np=experiment_dict_pca_np,
                scaler=pca_state_scaler,))

        print("PCA trajectories replaced by scaled PCA trajectories.")

    else:
        print("use_standard_scaler=False: using raw PCA trajectories.")







    print("Built PCA trajectories for all experiments.")
    if len(all_keys) == 0:
        raise ValueError("No experiment keys found after building experiment dictionary.")
    first_key_for_print = all_keys[0]
    print("Example PCA trajectory shape =",
          experiment_dict_pca_np[first_key_for_print]["images_pca"].shape,)

    # +++++++++++++++++++++++++++++++++++++++++++++++++++++++
    # Neural ODE training preparation
    # +++++++++++++++++++++++++++++++++++++++++++++++++++++++
    print("------------------")
    print("Start of Neural ODE Training Block")
    print("------------------")

    # Width statistics from TRAIN set only (we can change to Train and Test if we want
    # ACTUALLY: # Width statistics from the selected Neural ODE training population.
    train_widths = np.array([key[2] for key in neural_ode_train_keys],dtype=float)
    width_mean = train_widths.mean()
    width_std = train_widths.std()
    if width_std == 0:
        raise ValueError("width_std is zero; width scaling is undefined.")

    print("width_mean =", width_mean)
    print("width_std =", width_std)

    np.savez(
        width_stats_path,
        width_mean=width_mean,
        width_std=width_std,
    )

    # Convert PCA trajectories to jax.numpy arrays and add width rescaling to the dict
    experiment_dict_pca_jax = {}
    for key in experiment_dict_pca_np:
        experiment_dict_pca_jax[key] = {
            "times": jnp.asarray(experiment_dict_pca_np[key]["times"]),
            "images_pca": jnp.asarray(experiment_dict_pca_np[key]["images_pca"]),
            "width_scaled": jnp.asarray((key[2] - width_mean) / width_std),
        }

    training_trajectories = {k: experiment_dict_pca_jax[k]for k in neural_ode_train_keys}
    validation_trajectories = {k: experiment_dict_pca_jax[k] for k in monitoring_validation_keys}
    test_trajectories = {k: experiment_dict_pca_jax[k] for k in test_keys}

    # +++++++++++++++++++++++++++++++++++++++++++++++++++++++
    # Resume model / optimizer logic
    # +++++++++++++++++++++++++++++++++++++++++++++++++++++++
    if resuming_run:
        first_key = neural_ode_train_keys[0]
        dim = experiment_dict_pca_jax[first_key]["images_pca"].shape[1]

        key = jax.random.PRNGKey(seed_NN)
        model_template = DynamicsNN(
            dim,
            width=width_NN,
            depth=depth,
            activation_function=activation_function,
            use_layer_norm=use_layer_norm_bool,
            weight_init=weight_init,
            key=key,
        )

        model = eqx.tree_deserialise_leaves(
            os.path.join(ckpt_path, "model.eqx"),
            like=model_template,)
        print("model loaded")

        opt = optax.adam(lr)
        params = eqx.filter(model, eqx.is_array)
        opt_state_template = opt.init(params)

        opt_state = eqx.tree_deserialise_leaves(
            os.path.join(ckpt_path, "opt_state.eqx"),
            like=opt_state_template,
        )
        print("optimizer rebuilt, and state loaded")
        print("------------------")

    # +++++++++++++++++++++++++++++++++++++++++++++++++++++++
    # Train Neural ODE in PCA space
    # +++++++++++++++++++++++++++++++++++++++++++++++++++++++
    if depth == 0:
        print("----------------------------------------")
        print("MODEL ARCHITECTURE")
        print("Type: affine-linear conditional ODE")
        print(f"Input dimension: {N_PCA + 1} "
              f"({N_PCA} PCA components + width)")
        print(f"Output dimension: {N_PCA}")
        print("Hidden layers: 0")
        print("LayerNorm: not applicable")
        print("Activation: not applicable")
        print("----------------------------------------")
    else:
        print("----------------------------------------")
        print("MODEL ARCHITECTURE")
        print("Type: MLP Neural ODE")
        print(f"Hidden layers: {depth}")
        print(f"Hidden width: {width_NN}")
        print(f"Activation: {activation_function}")
        print(f"LayerNorm: {use_layer_norm_bool}")
        print("----------------------------------------")

        
    model_trained, opt_state = train_neural_ode_multi(
        trajectories=training_trajectories,
        validation_trajectories=validation_trajectories,
        validation_fraction=validation_fraction,
        split_seed_validation=split_seed_validation,
        n_epochs=n_epochs,
        lr=lr,
        width=width_NN,
        depth=depth,
        activation_function=activation_function,
        use_layer_norm=use_layer_norm_bool,
        weight_init=weight_init,
        seed=seed_NN,
        batch_size=batch_size,
        start_epoch=start_epoch,
        model=model,
        opt_state=opt_state,
        ckpt_path=ckpt_path,
        save_every=save_every,
        eval_loss_every=eval_loss_every,
        use_weighted_loss=use_weighted_loss_bool,
        pca_coefficient_std=(jnp.asarray(pca_coefficient_std)
                             if use_weighted_loss_bool else None)
    )

    print("------------------------")
    print("Training completed")
    print("------------------------")

    # +++++++++++++++++++++++++++++++++++++++++++++++++++++++
    # Save results
    # +++++++++++++++++++++++++++++++++++++++++++++++++++++++
    save_training_checkpoint(
        model=model_trained,
        opt_state=opt_state,
        ckpt_path=ckpt_path,
        completed_epochs=n_epochs,
        status="finished",
    )

    return True