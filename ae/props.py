import socket
from ae import input_preparation

project = "ae_bp"


def fit_props_ae():
    fit_props = default_fit_props()
    name_databank = "ad_all"  #ad_human
    fit_props["name_databank"] = name_databank
    train_props = default_train_props()
    model_props = default_model_props()
    input_props = input_preparation.default_input_props()

    train_props["epochs"] = 30
    fit_props["name"] = "test"

    input_props["used_features"] = ["coords", "seqs", "plddts"]  # features used by the model
    train_props["loss_weights"] = [0.5, 0.4, 0.1]  # weights for the different losses
    #train_props["loss_functions"] = ["mse", "categorical_crossentropy", "mse"]
    train_props["loss_functions"] = ["mse", "categorical_crossentropy",
                                     "mse"]  # loss functions for the different losses

    train_props["learnrate_exp"] = -3.2
    train_props["batch_size"] = 24

    model_props["conv_n_filters"] = 150  # default filter count
    model_props["conv_s_kernel"] = 2  # default kernel size
    model_props["conv_n_cutbacks"] = 1
    model_props["conv_n_convolutions_per_stage"] = 3
    model_props["conv_kernel_increase_after_cutback"] = 0  # -2,0,+2 etc
    model_props["conv_filter_increase_after_cutback"] = 30
    model_props["conv_first_stage_filter_multiplier"] = 3

    model_props["variational"] = False

    fit_props["seed"] = 0

    if (fit_props["machine"] == "helios"):
        input_props["training_data_cap"] = 20000  #25000 for sweeps
    if ("hpc" in fit_props["machine"]):
        input_props["training_data_cap"] = 100000

    fit_props["train_props"] = train_props
    fit_props["model_props"] = model_props
    fit_props["input_props"] = input_props
    return fit_props

def fit_props_ae_optimized_final():
    fit_props = fit_props_ae()
    train_props = fit_props["train_props"]
    model_props = fit_props["model_props"]
    input_props = fit_props["input_props"]
    name_databank = "ad_all"
    fit_props["name_databank"] = name_databank

    train_props["epochs"] = 30
    fit_props["name"] = "hand_tuning"
    train_props["learnrate_exp"] = -3.129
    train_props["batch_size"] = 12

    model_props["conv_n_filters"] = 165  # default filter count
    model_props["conv_s_kernel"] = 5  # default kernel size
    model_props["conv_n_cutbacks"] = 1
    model_props["conv_n_convolutions_per_stage"] = 2
    model_props["conv_kernel_increase_after_cutback"] = 0  # -2,0,+2 etc
    model_props["conv_filter_increase_after_cutback"] = -3
    model_props["conv_first_stage_filter_multiplier"] = 3
    model_props["complexity"] = 14

    model_props["variational"] = False

    fit_props["seed"] = 0
    
    return fit_props
    
    


def fit_props_vae():
    fit_props = fit_props_ae()

    fit_props["name"] = "test"
    train_props = fit_props["train_props"]
    model_props = fit_props["model_props"]

    model_props["variational"] = True
    model_props["n_cutbacks"] = 0

    return fit_props


def default_fit_props():
    """
    Returns the default fitting properties.
    
    Returns
    -------
    dict
        Dictionary containing the default fitting properties.
    """
    fit_props = {}
    fit_props["frac_train"] = 0.8
    fit_props["frac_val"] = 0.1
    fit_props["frac_test"] = 0.1
    fit_props["machine"] = socket.gethostname()
    fit_props["helios"] = fit_props["machine"] == "helios"
    fit_props["model_name"] = "AE_Conv"
    fit_props["project"] = project
    fit_props["problems"] = []

    return fit_props


def default_model_props(model_props=None):
    if (model_props is None):
        model_props = {}

    model_props["conv_n_filters"] = 100  # default filter count
    model_props["conv_s_kernel"] = 5  # default kernel size
    # count of stride2 or max pooling layers that reduce dimensionality (cutbacks)
    model_props["conv_n_cutbacks"] = 1
    # number of convolution layers in each cutback (stage)
    model_props["conv_n_convolutions_per_stage"] = 3
    model_props["conv_kernel_increase_after_cutback"] = 0  # -2,0,+2 etc
    model_props["conv_filter_increase_after_cutback"] = 100
    # first stage filter multiplier to decrease the high one-hot-encoding dimensinality
    model_props["conv_first_stage_filter_multiplier"] = 2
    # factor used to scale the number of neurons/filters in the network
    model_props["complexity"] = 10

    model_props["latent_depth"] = 8

    model_props["final_act"] = {"seqs": "softmax"}

    return model_props


def default_train_props(train_props=None):
    if (train_props is None):
        train_props = {}
    train_props["loss_weights"] = [0.1, 0.9]
    train_props["epochs"] = 25
    train_props["learnrate_exp"] = -3.3
    train_props["batch_size"] = 32

    train_props["optimizer"] = "Adam"
    train_props["reduce_lr_factor"] = 0.5
    train_props["reduce_lr_patience"] = 5

    return train_props


def update_with_new_props(fit_props, new_props):
    """
    Updates the fit_props training properties with new properties, for example from a random search.
    Since the properties are nested, the function is recursive and updates sub-properties train, model, input_props
     if the key is found.
    """
    sub_props_name = ["train_props", "model_props", "input_props"]
    for key in fit_props:
        if key in new_props:
            fit_props[key] = new_props[key]
        if key in sub_props_name:
            update_with_new_props(fit_props[key], new_props)
