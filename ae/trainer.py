import socket

import numpy as np
import bp_utils
import paths
import time
import ast
import os
import sys
import traceback

import wandb
import tensorflow as tf

from ae import fit, input_preparation
from ae.props import fit_props_vae, fit_props_ae, update_with_new_props

project = "ae_bp_final"




default_sweep_config = {
    "method": "random",
    "name": "bp_sweep",

    "metric": {
        "goal": "minimize",
        "name": "loss"
    },

    "parameters": {
        "conv_n_filters": {"min": 100, "max": 300
                           },
        "conv_s_kernel": {
            "values": [3, 5]
        },
        "conv_n_convolutions_per_stage": {
            "min": 2, "max": 4
        },
        "conv_kernel_increase_after_cutback": {
            "values": [-1, 0, 1]
        },
        "conv_filter_increase_after_cutback": {"min": -30, "max": 30},
        "conv_first_stage_filter_multiplier": {"min": 2, "max": 3},
        "complexity": {"min": 8, "max": 15},
        "learnrate_exp": {"min": -3.9, "max": -2.9},
        "batch_size": {"values": [24, 32, 48, 64]},
        "optimizer": {"values": ["Adam"]},
        "reduce_lr_factor": {"values": [0.5]},
        "reduce_lr_patience": {"values": [5]}
    }
}


def reset_gpu():
    tf.keras.backend.clear_session()


# fit_props = default_fit_props()
# opt_props = default_opt_props()
# generate_random_fit_props(fit_props, opt_props)
# print(fit_props)

def wandb_config_to_fit_props(wandb_config):
    print("###############wandb_config")
    dict_string = str(wandb_config)
    fit_props = ast.literal_eval(dict_string)
    print("dict_string ", dict_string)
    print(" to ")
    print("fit_props ", fit_props)
    return fit_props


def sweep_main():
    wandb.init(project=project)
    wandb_props = wandb_config_to_fit_props(wandb.config)

    variational = False
    if (variational):
        fit_props = fit_props_vae()
    else:
        fit_props = fit_props_ae()


    #fit_props["name"] = "final_seq_35000"
    #fit_props["model_name"] = "AE_Conv"

    #fit_props["input_props"]["used_features"] = ["seqs"]
    #fit_props["train_props"]["loss_weights"] = [1.0]

    update_with_new_props(fit_props, wandb_props)
    fit_props["sweep_id"] = sweep_id
    sweep_mod(fit_props)
    model, dataset_split, fit_props, fit_returns, save_folder = fit.train_with_parameters(fit_props)

    del model
    score = fit_props["loss"]

    wandb.log({"score": score})
    print("wandb score ", score)
    reset_gpu()


def sweep_mod(fit_props):
    #fit_props["epochs"] = 1
    if ("-cpu" in str(sys.argv)):
        fit_props["use_gpu"] = False


if __name__ == '__main__':  # and False:
    os.environ["TF_GPU_ALLOCATOR"] = "cuda_malloc_async"

    sweep_config = default_sweep_config

    global sweep_id
    sweep_id = None
    sweep_id = "..."
    if (sweep_id is None):
        sweep_id = wandb.sweep(sweep=sweep_config, project=project)
    wandb.agent(sweep_id, project=project, function=sweep_main, count=100)
