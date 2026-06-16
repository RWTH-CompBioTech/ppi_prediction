import socket

"""
Experiences:
ninput = 2000 did not train, ninput = 100, 
ninput=50  nlayers = 5 trained 0.4944 
ninput = 50, nlayers = 3: loss: 0.4674

4x aai
batch32:  0.4772
batch128: 0.5005

"""




def default_model_props(model_props=None):
    """
    Default model architecture properties.
    """
    if (model_props is None):
        model_props = {}

    model_props["p_dropout"] = 0.25
    model_props["n_layers"] = 6
    model_props["n_input"] = 2000
    model_props["descending_exp"] = 1.5
    model_props["n_output"] = 10
    model_props["complexity"] = 10
    return model_props

def reduced_model_props(model_props=None):
    """
    Default model architecture properties.
    """
    if (model_props is None):
        model_props = {}
    model_props["n_layers"] = 4
    model_props["n_input"] = 100
    model_props["descending_exp"] = 1.5
    model_props["n_output"] = 10
    model_props["complexity"] = 10
    return model_props
    


def default_train_props(train_props=None):
    """
    Default options for training (batch size, epochs, loss function, etc.)
    
    Parameters
    ----------
    train_props : dict, optional
        If not None, the default values are updated with the values of this dict.
        The default is None.
    
    Returns
    -------
    dict
        The training options.
    
    """
    if (train_props is None):
        train_props = {}
    train_props["batch_size"] = 32
    train_props["epochs"] = 15
    train_props["optimizer"] = "Adam"
    train_props["reduce_lr_factor"] = 0.5
    train_props["reduce_lr_patience"] = 4
    train_props["learnrate_exp"] = -3.2
    train_props["loss_function"] = 'mse'
    return train_props


def default_input_props(input_props=None):
    """
    Default options for loading individual data points and features.
    
    Parameters
    ----------
    input_props : dict, optional
        If not None, the default values are updated with the values of this dict.
        The default is None.
    
    Returns
    -------
    dict
        The input options.
    
    """
    if (input_props is None):
        input_props = {}
    input_props["feature_names"] = ["ae"]  # "unirep", "seq", "aai_sum""binseq"
    input_props["feature_props"] = {
        "ae": {
            "path": "",
            "chkpt_name": "",
        },
        "unirep": {
            "size": 256,
            "variants": ["avg_hidden", "final_hidden", "final_cell"],
        },
        "charac": {  
        }
    }
    input_props["shuffle_seed"] = 42
    input_props["sdb_minimum_score"] = 0.7
    input_props["negative_ratio"] = 10
    return input_props


def default_siam_props(siam_props=None):
    """
    Default properties for the siamese model.
    
    Parameters
    ----------
    siam_props : dict, optional
        If not None, the default values are updated with the values of this dict.
        The default is None.
    
    Returns
    -------
    dict
        The siamese model options.
    """
    if (siam_props is None):
        siam_props = {}
    siam_props.setdefault("model_props", default_model_props())
    siam_props.setdefault("train_props", default_train_props())
    siam_props.setdefault("input_props", default_input_props())

    siam_props["tuning_group"] = "none"
    #fit_props["model_name"] +'_' + fit_props["name_database"] + '_' + str(fit_props["n_data"]) + '_' + cluster_name_part
    siam_props["machine"] = socket.gethostname()
    siam_props["name"] = "unnamed"
    siam_props["problems"] = []

    return siam_props


def optimized_for_dip_tops_siam_props(siam_props):
    model_props = siam_props["model_props"]
    train_props = siam_props["train_props"]
    model_props["n_input"] = 121
    model_props["n_layers"] = 2
    model_props["n_output"] = 9
    model_props["p_dropout"] = 0.24
    model_props["descending_exp"] = 1.17
    train_props["batch_size"] = 128
    train_props["learnrate_exp"] = -3.64
    train_props["reduce_lr_factor"] = 0.4
    train_props["reduce_lr_patience"] = 5
    