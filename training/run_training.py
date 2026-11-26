import time
from training import main
import jax

print("JAX devices:", jax.devices())
print("Default backend:", jax.default_backend())


if __name__ == '__main__':
    from argparse import ArgumentParser

    # Let's keep track of the execution time
    start_time = time.time()
    
    parser = ArgumentParser(description='Set parameters')
    # Paths
    parser.add_argument('--image_dir',default='./Carrasquilla_Esslinger_Colab/Juan_Data_Raw/')
    parser.add_argument('--csv_path',default='./Carrasquilla_Esslinger_Colab/Juan_Data_image_parameters.csv')

    # Image height, width, cropping info
    parser.add_argument('--img_h',default=76) 
    parser.add_argument('--img_w',default=240) 
    parser.add_argument('--N_crop_top',default=30) 
    parser.add_argument('--N_crop_bottom',default=30) 
    parser.add_argument('--N_crop_left',default=77) 
    parser.add_argument('--N_crop_right',default=77)

    # PCA: number of components
    parser.add_argument('--fit_PCA_on', default='all_data') # 'pure_train_only' or 'pure_train_validation' or 'all_data'
    # 'pure_train_only' = split dataset into Train-Validate-Test and train only on Training Set which we call "Pure Training Set" here, or PureTrain for shorthand.
    # 'pure_train_validation' = long-winded way of saying actually only do a Train-Test split, no need to further split Training Set into PureTrain and Validate.
    # 'all_data' = train on full dataset, we use this for the final simulator to run synthetix experiments.
    parser.add_argument('--N_PCA', default=15)
    parser.add_argument('--pca_shift_mode', default='image_center')
    # options: 'unshifted', 'median_train', 'mean_train', 'image_center'

    # Standard Scaler: new argument
    parser.add_argument('--use_standard_scaler', default='False') # 'True' or 'False'

    # Weighted Loss in the case of no Standard Scaler: new argument
    parser.add_argument('--use_weighted_loss',default='True')  # 'True'/'False' or 1/0

    # # Train/test split, regression info
    parser.add_argument('--test_fraction',default=0.20)
    parser.add_argument('--split_seed',default=1111)
    
    # Legacy regression parameters retained for compatibility with the original neural ODE training configuration.
    # These do not control the polynomial regression maps of the digital twin, which are fitted separately after neural ODE training.
    # The actual regression settings are specified at the top level of manifest.json.
    parser.add_argument('--linear_or_polynomial',default='linear') # 'Polynomial' is other option
    parser.add_argument('--regression_degree',default=1) # only use in case of polynomial regression... actually may use the degree for filenaming purposes, so keep correct even for LinReg

    # Split of training set into "pure training" (i.e. training subset) and validation sets
    parser.add_argument('--validation_fraction', default=0.0) # 'We set to 0.0 when no need for a validation set, e.g. when training on the full dataset
    parser.add_argument('--split_seed_validation', default=2222)

    # Neural ODE arguments
    parser.add_argument('--n_epochs',default=15000)
    parser.add_argument('--save_every', default=100) # new argument to checkpoint during model saving
    parser.add_argument('--lr',default=1e-3)
    parser.add_argument('--width_NN',default=64)
    parser.add_argument('--depth',default=1)
    parser.add_argument('--seed_NN',default=1234)
    parser.add_argument('--batch_size',default=32)
    parser.add_argument('--activation_function', default='relu') # 'relu', 'gelu', or 'tanh' for now.
    
    # New argument to control how often to evaluate the training and validation loss during training
    parser.add_argument('--eval_loss_every', default=20)

    # Layer Normalization: new argument
    parser.add_argument('--use_layer_norm', default='False') #'True' or 'False'

    # Neural Network parameter initialization
    parser.add_argument('--weight_init', default='XG')  # 'default' or 'XG'

    # Pixel and deltaN/deltaS Evolution Plot
    parser.add_argument('--t_end_pixelNS_evPlot',default=2.0)
    parser.add_argument('--dt_saveat_pixelNS_evPlot',default=0.01)
    parser.add_argument('--dt_solve_pixelNS_evPlot',default=0.001)
    parser.add_argument('--n_subplots_pixelNS_evPlot',default=4)

    # Train/Test Set Grid Plots
    parser.add_argument('--n_experiments_train_GridPlot',default=32)
    parser.add_argument('--n_experiments_test_GridPlot',default=32)
    parser.add_argument('--n_experiments_train_combinedGridPlot',default=32)
    parser.add_argument('--n_experiments_test_combinedGridPlot',default=32)
    parser.add_argument('--dt_saveat_trainTestGridPlots',default=0.01)
    parser.add_argument('--dt_solve_trainTestGridPlots',default=0.001)

    '''
    Unpack Arguments
    '''
    args = parser.parse_args()

    # Paths
    image_dir = str(args.image_dir)
    csv_path = str(args.csv_path)

    # Image height, width, cropping info
    img_h = int(args.img_h)
    img_w = int(args.img_w)
    N_crop_top = int(args.N_crop_top)
    N_crop_bottom = int(args.N_crop_bottom)
    N_crop_left = int(args.N_crop_left)
    N_crop_right = int(args.N_crop_right)

    # PCA components
    fit_PCA_on = str(args.fit_PCA_on)
    N_PCA = int(args.N_PCA)
    pca_shift_mode = str(args.pca_shift_mode)

    # Standard Scaler
    use_standard_scaler = str(args.use_standard_scaler)

    # Weighted Loss in the case of no Standard Scaler
    use_weighted_loss = str(args.use_weighted_loss)

    # Train/test split, regression info
    test_fraction = float(args.test_fraction)
    split_seed = int(args.split_seed)
    linear_or_polynomial = str(args.linear_or_polynomial)
    regression_degree = int(args.regression_degree)

    # Validation split
    validation_fraction = float(args.validation_fraction)
    split_seed_validation = int(args.split_seed_validation)

    # Neural ODE arguments
    n_epochs = int(args.n_epochs)
    save_every = int(args.save_every)
    lr = float(args.lr)
    width_NN = int(args.width_NN)
    depth = int(args.depth)
    seed_NN = int(args.seed_NN)
    batch_size = int(args.batch_size)
    activation_function = str(args.activation_function)

    # How often to evaluate the training and validation loss during training
    eval_loss_every = int(args.eval_loss_every)

    # Layer Normalization
    use_layer_norm = str(args.use_layer_norm)

    # Neural Network parameter initialization
    weight_init = str(args.weight_init)
    

    # Pixel and deltaN/deltaS Evolution Plot
    t_end_pixelNS_evPlot = float(args.t_end_pixelNS_evPlot)
    dt_saveat_pixelNS_evPlot = float(args.dt_saveat_pixelNS_evPlot)
    dt_solve_pixelNS_evPlot = float(args.dt_solve_pixelNS_evPlot)
    n_subplots_pixelNS_evPlot = int(args.n_subplots_pixelNS_evPlot)

    # Train/Test Set Grid Plots
    n_experiments_train_GridPlot = int(args.n_experiments_train_GridPlot)
    n_experiments_test_GridPlot = int(args.n_experiments_test_GridPlot)
    n_experiments_train_combinedGridPlot = int(args.n_experiments_train_combinedGridPlot)
    n_experiments_test_combinedGridPlot = int(args.n_experiments_test_combinedGridPlot)
    dt_saveat_trainTestGridPlots = float(args.dt_saveat_trainTestGridPlots)
    dt_solve_trainTestGridPlots = float(args.dt_solve_trainTestGridPlots)

    print("-------------------------------")
    print("CONFIGURATION")
    for key, value in vars(args).items():
        print(f"{key}: {value}")
    print("-------------------------------")

    config = {
        # Paths
        'image_dir': image_dir,
        'csv_path': csv_path,

        # Image params
        'img_h': img_h,
        'img_w': img_w,
        'N_crop_top': N_crop_top,
        'N_crop_bottom': N_crop_bottom,
        'N_crop_left': N_crop_left,
        'N_crop_right': N_crop_right,

        # PCA
        'fit_PCA_on': fit_PCA_on,
        'N_PCA': N_PCA,
        'pca_shift_mode': pca_shift_mode, # image_center

        # Standard Scaler
        'use_standard_scaler': use_standard_scaler,

        # Weighted loss in the case of no Standard Scaler
        'use_weighted_loss': use_weighted_loss,


        # Data split / regression
        'test_fraction': test_fraction,
        'split_seed': split_seed,
        'linear_or_polynomial': linear_or_polynomial,
        'regression_degree': regression_degree,

        # Validation split
        'validation_fraction': validation_fraction,
        'split_seed_validation': split_seed_validation,

        # Neural ODE arguments
        'n_epochs': n_epochs,
        'save_every': save_every,
        'lr': lr,
        'width_NN': width_NN,
        'depth': depth,
        'seed_NN': seed_NN,
        'batch_size': batch_size,
        'activation_function': activation_function,

        # How often to evaluate the training and validation loss during training
        'eval_loss_every': eval_loss_every,

        # Layer Normalization
        'use_layer_norm': use_layer_norm,

        # Neural Network parameter initialization
        'weight_init': weight_init,
        

        # Pixel and deltaN/deltaS Evolution Plot
        't_end_pixelNS_evPlot': t_end_pixelNS_evPlot,
        'dt_saveat_pixelNS_evPlot': dt_saveat_pixelNS_evPlot,
        'dt_solve_pixelNS_evPlot': dt_solve_pixelNS_evPlot,
        'n_subplots_pixelNS_evPlot': n_subplots_pixelNS_evPlot,

        # Train/Test Set Grid Plots
        'n_experiments_train_GridPlot': n_experiments_train_GridPlot,
        'n_experiments_test_GridPlot': n_experiments_test_GridPlot,
        'n_experiments_train_combinedGridPlot': n_experiments_train_combinedGridPlot,
        'n_experiments_test_combinedGridPlot': n_experiments_test_combinedGridPlot,
        'dt_saveat_trainTestGridPlots': dt_saveat_trainTestGridPlots,
        'dt_solve_trainTestGridPlots': dt_solve_trainTestGridPlots,
        }
    
    
    main(config)
    
    print("------------")
    print("Execution time = --- %s seconds ---" % (time.time() - start_time))
