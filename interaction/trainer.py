#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Feb 12 18:43:08 2024

@author: david
"""
import os
import sys
import numpy as np
import tensorflow as tf
import ast
import gc

import bp_utils
from interaction import fit
import fit

project = "..."

use_wandb = True
if ("-nowandb" in str(sys.argv)):
    use_wandb = False
if (use_wandb):
    import wandb


def reset_gpu():
    tf.keras.backend.clear_session()
    gc.collect()


def wandb_config_to_dict(wandb_config):
    #print("###############wandb_config")
    dict_string = str(wandb_config)
    wandb_dict = ast.literal_eval(dict_string)
    print("dict_string ", dict_string)
    print(" to ")
    print("wandb_dict ", wandb_dict)
    wandb_dict["sweep_id"] = sweep_id
    return wandb_dict


#def unirep_objective_props():
#    siam_props = unirep_siam_props()
#    siam_props["db_organism"] = 'human_v12'
#    siam_props["epochs"] = 20
#    siam_props["testrun"] = "False"
#    siam_props["embedding"] = embedding
#    siam_props["training_cap"] = 50000
#    return siam_props


def ae_objective_props():
    siam_props = fit.siam_props_ae_human()
    siam_props["train_props"]["epochs"] = 25
    siam_props["name"] = "sweep_07_sdb"
    input_props = siam_props["input_props"]
    input_props["sdb_minimum_score"] = 0.7
    input_props["negative_ratio"] = 1
    siam_props["binary"] = True

    return siam_props


def add_hyperpareters(siam_props, wandb_dict):
    siam_props_location = {
        "n_input": "model_props",
        "n_layers": "model_props",
        "n_output": "model_props",
        "p_dropout": "model_props",
        "descending_exp": "model_props",
        "batch_size": "train_props",
        "learnrate_exp": "train_props",
    }
    for hyperparameter, location in siam_props_location.items():
        if (hyperparameter in wandb_dict):
            siam_props[location][hyperparameter] = wandb_dict[hyperparameter]


def objective(config):
    wandb_dict = wandb_config_to_dict(config)
    siam_props = ae_objective_props()
    siam_props["name"] = "..."
    siam_props["sweep_id"] = sweep_id

    # hyperparameters have a location in the siam_props dict, so we need to add them to the right location
    # otherwise they will be ignored and the default values will be used
    # to check if the hyperparameters are added correctly, we count the elements before and after
    elements_before = bp_utils.count_elements(siam_props)
    add_hyperpareters(siam_props, wandb_dict)
    elements_after = bp_utils.count_elements(siam_props)
    assert elements_before == elements_after

    model, siam_props = fit.train(siam_props)

    siam_props["score"] = siam_props["min_val_loss"]
    return siam_props["score"]


def sweep_main():
    reset_gpu()
    wandb.init(project=project)
    try:
        score = objective(wandb.config)
    except Exception as err:
        import traceback
        print(traceback.format_exc())
        raise err
    wandb.log({"score": score})


def get_sweep_configuration_stringprots():
    sweep_configuration = {
        "method": "random",
        "metric": {"goal": "minimize", "name": "score"},
        "parameters": {
            'batch_size': {'values': [64, 128, 256, 512]},
            #            'batch_size': {'values': [8, 16, 32, 64, 128, 256]},
            'optimizer': {'values': ['Adam']},
            'learnrate_exp': {'min': -3.8, 'max': -2.9},
            'p_dropout': {'min': 0.2, 'max': 0.4},
            'n_layers': {'min': 2, 'max': 6},
            'n_input': {'min': 25, 'max': 250},
            'n_output': {'min': 2, 'max': 10},
            'descending_exp': {'min': 0.8, 'max': 3.0},
            "reduce_lr_factor": {"values": [0.5]},
            "reduce_lr_patience": {"values": [5]},
        },
    }
    return sweep_configuration


def get_sweep_configuration_recreation():
    sweep_configuration = {
        "method": "random",
        "metric": {"goal": "minimize", "name": "score"},
        "parameters": {
            'batch_size': {'values': [8, 16, 32, 64, 128, 256]},
            #            'batch_size': {'values': [8, 16, 32, 64, 128, 256]},
            'optimizer': {'values': ['Adam']},
            'learnrate_exp': {'min': -3.8, 'max': -2.7},
            'p_dropout': {'min': 0.2, 'max': 0.4},
            'n_layers': {'min': 2, 'max': 6},
            'n_input': {'min': 25, 'max': 200},
            'n_output': {'min': 2, 'max': 10},
            'descending_exp': {'min': 0.8, 'max': 4.0},
            "reduce_lr_factor": {"values": [0.5]},
            "reduce_lr_patience": {"values": [5]},
        },
    }
    return sweep_configuration


def get_dip_sweep_configuration():
    sweep_configuration = {
        "method": "random",
        "metric": {"goal": "minimize", "name": "score"},
        "parameters": {
            'batch_size': {'values': [4, 8, 16, 32, 64, 128, 256]},
            'optimizer': {'values': ['Adam']},
            'learnrate_exp': {'min': -3.9, 'max': -2.6},
            'reduce_lr_factor': {'min': 0.4, 'max': 0.6},
            'reduce_lr_patience': {'min': 4, 'max': 6},
            'p_dropout': {'min': 0.2, 'max': 0.4},
            'n_layers': {'min': 2, 'max': 6},
            'n_input': {'min': 10, 'max': 130},
            'n_output': {'min': 2, 'max': 10},
            'descending_exp': {'min': 1.0, 'max': 3.0},
        },
    }
    return sweep_configuration



if __name__ == '__main__':  # and False:
    os.environ["TF_GPU_ALLOCATOR"] = "cuda_malloc_async"
    sweep_configuration = get_sweep_configuration_stringprots()
    sweep_configuration = get_sweep_configuration_recreation()

    sweep = True
    if (sweep):
        sweep_id = None
        #sweep_id = "..."
        count = 100
        if (sweep_id is None):
            sweep_id = wandb.sweep(sweep=sweep_configuration, project=project)
        wandb.agent(sweep_id, project=project, function=sweep_main, count=count)
