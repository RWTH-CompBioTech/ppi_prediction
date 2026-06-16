import time
import os
import socket
import json
from datetime import datetime

import numpy as np
import tensorflow as tf
from setuptools import glob
from tensorflow import keras
from tensorflow.data import Dataset
from tensorflow.keras.utils import Sequence

from keras.callbacks import CSVLogger
from tensorflow.python.framework.ops import disable_eager_execution
from tensorflow.python.keras.saving.saved_model.load import metrics

# import tensorflow.compat.v1 as tf
# tf.disable_v2_behavior()

# os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import trainer
import bp_utils
import paths
import models
from ae import evaluation, input_preparation as input_preparation, props

split_names = ["train", "val", "test"]

use_wandb = True

if (use_wandb):
    import wandb
    from wandb.integration.keras import WandbMetricsLogger


def shuffle_dataset(dataset_dict, fit_props, **kwargs):
    """
    Shuffles the dataset and splits it into training, validation and test sets.
    Changes dataset_dict in place to save memory.
    
    Parameters
    ----------
    dataset_dict : dict
        Dictionary containing the training data. The dictionary must contain the keys "seqs".
    fit_props : dict
        Dictionary containing the fitting properties. The dictionary must contain the keys "train_frac" and "val_frac".
    """
    if ("seed" not in fit_props):
        seed = kwargs.setdefault("seed", int(time.time()))
        fit_props["seed"] = seed
    else:
        seed = fit_props["seed"]

    data_len = next(iter(dataset_dict.values())).shape[0]
    np.random.seed(seed)
    data_permutation = np.random.permutation(data_len)

    global global_dataset_dict
    global_dataset_dict = dataset_dict

    for key in dataset_dict.keys():
        dataset_dict[key] = dataset_dict[key][data_permutation]


def split_dataset(dataset_dict, fit_props, **kwargs):
    """
    Splits the dataset into training, validation and test sets.
    Deletes dataset_dict in place to save memory.
    
    Parameters
    ----------
    dataset_dict : dict
        Dictionary containing the training data.
    fit_props : dict
        Dictionary containing the fitting properties. The dictionary must contain the keys "train_frac" and "val_frac".
    """
    data_len = dataset_dict[list(dataset_dict.keys())[0]].shape[0]
    fractions = [fit_props["frac_train"], fit_props["frac_val"], fit_props["frac_test"]]
    fractions = np.array(fractions) / np.sum(fractions)
    split_sizes = (fractions * data_len).astype(int)
    indices = np.cumsum(split_sizes)[0:-1]
    input_props = fit_props["input_props"]

    for key in dataset_dict.keys():
        dataset_dict[key] = np.split(dataset_dict[key], indices)

    print("dataset_dict", dataset_dict.keys())
    global global_dataset_dict
    global_dataset_dict = dataset_dict

    dataset_split = {}
    dataset_dict_keys = list(dataset_dict.keys())

    for i_split, split_name in enumerate(split_names):
        if (False):
            dataset_split[split_name] = []
            for i_feature in fit_props["input_props"]["used_features"]:
                dataset_split[split_name].append(dataset_dict[i_feature][i_split])
        else:
            dataset_split[split_name] = {}
            for i_feature, feature_name in enumerate(input_props["used_features"]):
                dataset_split[split_name][feature_name] = dataset_dict[feature_name][i_split]

    build_shape = {key: value.shape[1:] for key, value in dataset_split["train"].items()}
    shapes = np.array(list(build_shape.values()), dtype=int)
    tensor_shape = [int(shapes[0][0]), int(np.sum(shapes[:, 1]))]
    print("loaded training data with shape", build_shape)
    input_props["input_dict_shape"] = build_shape
    input_props["input_tensor_shape"] = tensor_shape

    batch_size = fit_props["train_props"]["batch_size"]
    fit_props["train_props"]["split_sizes"] = split_sizes.tolist()
    fit_props["train_props"]["split_batches"] = [int(np.ceil(size / batch_size)) for size in split_sizes]

    return dataset_split


def prepare_model(model, fit_props):
    """
    Compiles the model based on fitting properties in fit_props.
    """
    train_props = fit_props["train_props"]
    input_props = fit_props["input_props"]
    learnrate = 10 ** train_props["learnrate_exp"]
    if (train_props["optimizer"] == "SGD"):
        optimizer = tf.keras.optimizers.SGD(learning_rate=tf.keras.optimizers.schedules.ExponentialDecay(
            learnrate,
            decay_steps=100000,
            decay_rate=0.96,
            staircase=True))
    elif (train_props["optimizer"] == "Adam"):
        optimizer = keras.optimizers.Adam(learning_rate=learnrate)
    elif (train_props["optimizer"] == "RMSprop"):
        optimizer = keras.optimizers.RMSprop(learning_rate=learnrate)
    elif (train_props["optimizer"] == "None" or train_props["optimizer"] is None):
        optimizer = None
    else:
        raise ValueError("Unknown optimizer: " + train_props["optimizer"])

    loss_names = [input_prop for input_prop in input_props["used_features"]]
    losses = dict(zip(loss_names, train_props["loss_functions"]))
    loss_weights = dict(zip(loss_names, train_props["loss_weights"]))

    model.compile(
        loss=losses,
        loss_weights=loss_weights,
        optimizer=optimizer
    )

    fit_props["n_trainable"] = bp_utils.count_trainable_params(model)

    slurm_job_id = os.system("$SLURM_JOB_ID")
    if (isinstance(slurm_job_id, int)):
        slurm_job_id = None
    fit_props["slurm_job_id"] = slurm_job_id

    # name of a group where fits belongs to the same hyperparameter optimization random search group:
    # same model, same data
    fit_props["tuning_group"] = fit_props["model_name"] + '_' + fit_props["name_databank"] + '_' + str(
        fit_props["input_props"]["size_dataset"])

    if ("checkpoint_path" in fit_props.keys()):
        os.system("rm -r " + paths.folder_loaded_checkpoints)
        os.system("mkdir " + paths.folder_loaded_checkpoints)
        os.system("cp " + fit_props["checkpoint_path"] + "/* " + paths.folder_loaded_checkpoints)
        checkpoint = tf.train.Checkpoint(model)
        checkpoint_file = tf.train.latest_checkpoint(paths.folder_loaded_checkpoints)
        print("restoring checkpoint from ", checkpoint_file)
        checkpoint.restore(checkpoint_file)

    return model


def complete_fit_props(fit_props):
    """
    Completes the fitting properties by calculating values that depend on other properties.
    
    Parameters
    ----------
    fit_props : dict
        Dictionary containing the fitting properties. The dictionary must contain the keys "input_props", "train_props" and "model_props".
    
    Returns
    -------
    dict
        Dictionary containing the fitting properties.
    """
    input_props = fit_props["input_props"]
    latent_w = input_props["max_chain_len"] // (2 ** fit_props["model_props"]["conv_n_cutbacks"])
    fit_props["model_props"]["latent_w"] = latent_w
    latent_dim = fit_props["model_props"]["latent_depth"] * latent_w
    fit_props["model_props"]["latent_dim"] = latent_dim
    fit_props["reduction_factor"] = (input_props["n_channels"] * input_props["max_chain_len"]) / latent_dim


# TO DO: review this class
class TestLossCallback(tf.keras.callbacks.Callback):
    def __init__(self, test_data, fit_props):
        self.test_data = test_data
        self.is_vae = "VAE" in fit_props["model_name"]

    def on_epoch_end(self, epoch, logs):
        if (not self.is_vae):
            x = self.test_data
            loss, acc = self.model.evaluate(x, verbose=0)
        else:
            loss, acc, kl_loss = self.model.evaluate(self.test_data, self.test_data, verbose=0)
            logs['test_kl_loss'] = kl_loss
        logs['test_loss'] = loss
        logs['test_accuracy'] = acc


class PrintAllCallback(tf.keras.callbacks.Callback):
    def on_epoch_end(self, epoch, logs=None):
        keys = list(logs.keys())
        print("Log keys: {}".format(keys))


def prepare_fit_folders():
    paths_to_create = [paths.folder_checkpoints,
                       paths.folder_run,
                       paths.folder_last_checkpoints,
                       paths.folder_loaded_checkpoints]
    for path in paths_to_create:
        if (not os.path.exists(path)):
            print("create path for model saving: ", path)
            os.makedirs(path)

    os.system("rm -r " + paths.folder_last_checkpoints)
    os.system("mv " + paths.folder_checkpoints + " " + paths.folder_last_checkpoints)
    os.system("rm -r " + paths.folder_run + "/*")


def update_fit_props_after_fit(fit_props):
    try:
        data = bp_utils.dict_from_csv(paths.folder_run + 'model_history_log.csv')
        epoch_min_val_loss = np.argmin(data["val_loss"])
        fit_props["epoch_min_val_loss"] = epoch_min_val_loss + 1
        fit_props["min_val_loss"] = data["val_loss"][epoch_min_val_loss]
    except Exception as e:
        print("could not calculate min val loss!")
        print(e)

    fit_props["loss"] = fit_props["min_val_loss"]
    #siam_props["valid"] = siam_props["epochs"] >= 5 and siam_props["testrun"]

    #unique name of the fit that can be used as a foldername
    features_abbrevations = {"coords": "c", "seqs": "s", "plddts": "p", "props": "a"}
    features_short = "".join([features_abbrevations[feature] for feature in fit_props["input_props"]["used_features"]])

    #unique name of the fit that can be used as a foldername
    dir_name = fit_props["date"] + "_" + fit_props["name"] + "_{:.3f}loss_{:d}kP_{:d}ep_" + features_short
    dir_name = dir_name.format(fit_props["min_val_loss"], fit_props["n_trainable"] // 1000,
                               fit_props["train_props"]["epochs"])
    fit_props["dir_name"] = dir_name


def train_model(model, fit_props, gens_split):
    train_props = fit_props["train_props"]

    prepare_fit_folders()
    bp_utils.save_dict(fit_props, paths.folder_run, "fit_props")
    print("saved fit_props to", paths.folder_run)

    gen_train, gen_val, gen_test = gens_split["train"], gens_split["val"], gens_split["test"]

    if (use_wandb and "sweep_id" not in fit_props):
        wandb.init(
            # set the wandb project where this run will be logged
            project="bp_" + fit_props["tuning_group"],
            # track hyperparameters and run metadata
            config=fit_props.copy()
        )

    # gather callbacks

    filepath_model_checkpoint = paths.folder_checkpoints + "/best-{epoch:02d}-{val_loss:.4f}.weights.h5"
    # if(fit_props["model_name"] == "AE_Conv1"):
    # elif(fit_props["model_name"] == "VAE_Conv1"):
    #     filepath_model_checkpoint = folder_checkpoints + "/best-{epoch:02d}-{loss:.4f}"

    csv_logger = CSVLogger(paths.folder_run + "model_history_log.csv", append=True)

    reduce_lr = tf.keras.callbacks.ReduceLROnPlateau(monitor='loss', factor=train_props["reduce_lr_factor"],
                                                     patience=train_props["reduce_lr_patience"], min_lr=0.00005)
    model_checkpoint_callback = tf.keras.callbacks.ModelCheckpoint(
        filepath=filepath_model_checkpoint,
        save_weights_only=True,
        save_best_only=True,
        monitor='val_loss',
        mode='min')

    #test_loss_eval = TestLossCallback(x_test, fit_props)

    callbacks = [reduce_lr, csv_logger]  # test_loss_eval,
    #callbacks.append(PrintAllCallback())
    callbacks.append(model_checkpoint_callback)
    if (use_wandb):
        callbacks.append(WandbMetricsLogger(log_freq=5))
        #callbacks.append(WandbModelCheckpoint("models"))

    print("Fit with fit_props:")
    print(json.dumps(fit_props, indent=2))
    model.build([None] + fit_props["input_props"]["input_tensor_shape"])
    print("Summary:")
    model.summary()

    # fit
    # x_train_array = [x_train[key] for key in x_train.keys()]
    # x_train_single = tf.convert_to_tensor(x_train["coords"])
    # x_valid_array = [x_valid[key] for key in x_valid.keys()]
    # x_valid_single = tf.convert_to_tensor(x_valid["coords"])
    fit_returns = model.fit(
        gen_train,
        epochs=train_props["epochs"],
        shuffle=True,
        batch_size=train_props["batch_size"],
        validation_data=gen_val,
        callbacks=callbacks,
        steps_per_epoch=fit_props["train_props"]["split_batches"][0],
        validation_steps=fit_props["train_props"]["split_batches"][1],
    )

    fit_props["date"] = datetime.now().strftime("%y%m%d_%Hh%M")
    if (use_wandb and "sweep_id" not in fit_props):
        print("sweep_id not in fit_props -> finish")
        wandb.finish()

    fit_name = fit_props.setdefault("fit_name", "unnamed")

    update_fit_props_after_fit(fit_props)

    fit_props["save_folder_name"] = fit_props["dir_name"]

    return fit_returns


def save_fit_results(fit_props, model):
    run_folder = paths.folder_run
    save_folder = paths.folder_results_ae + fit_props["save_folder_name"] + "/"
    while (os.path.exists(save_folder)):
        print("save folder already exists: ", save_folder)
        save_folder = save_folder + "_"
    os.makedirs(save_folder)
    os.makedirs(save_folder + paths.foldername_checkpoints)
    print("saving to ", save_folder)
    #print(model.save(save_folder + paths.foldername_model))
    os.system("cp *.py " + save_folder)
    os.system("mv " + paths.folder_checkpoints + "/* " + save_folder + paths.foldername_checkpoints)
    os.system("mv " + paths.folder_run + "/* " + save_folder)

    AE_text_file = save_folder + 'AE.txt'

    def print_to_file(s):
        with open(AE_text_file, 'a') as f:
            print(s, file=f)

    model.summary(print_fn=print_to_file)
    bp_utils.save_dict(fit_props, save_folder, "fit_props")
    return save_folder


def load_best_fit(model, fit_props, weights_folder):
    try:
        i_epoch = fit_props["epoch_min_val_loss"]
        weights_file_name_format = "best-{epoch:02d}*.h5".format(epoch=i_epoch)

        best_fit_filename = glob.glob(weights_folder + "/" + weights_file_name_format)
        if(len(best_fit_filename) != 1):
            fit_props["problems"] += ["found " + str(len(best_fit_filename)) + " best fit files"]
        filepath = best_fit_filename[0]
        print("load best fit from", filepath)
        fit_props["best_fit_filename"] = best_fit_filename
        model.load_weights(filepath)
    except Exception as e:
        print("could not load best fit")
        print(e)
        fit_props["problems"] += ["could not load best fit: " + str(e)]



def load_data_and_model(fit_props):
    dataset_dict = input_preparation.load_dataset(fit_props["input_props"])
    shuffle_dataset(dataset_dict, fit_props)
    dataset_split = split_dataset(dataset_dict, fit_props)
    # tensorflow datasets as generators because the data is too big to fit into memory
    gens_split = create_gens(dataset_split, fit_props)
    # global global_gens_split
    # global_gens_split = gens_split
    complete_fit_props(fit_props)
    model = models.create_model(fit_props)
    prepare_model(model, fit_props)
    return dataset_split, gens_split, model


def train_with_parameters(fit_props):
    dataset_split, gens_split, model = load_data_and_model(fit_props)

    fit_returns = train_model(model, fit_props, gens_split)
    load_best_fit(model, fit_props, paths.folder_checkpoints)

    xs = dataset_split["test"]
    ys = model.predict(xs)
    evaluation.evaluate_all(xs, ys, fit_props)

    save_folder = save_fit_results(fit_props, model)

    return model, dataset_split, fit_props, fit_returns, save_folder


def prot_gen(*args):
    features = args[:-1]
    feature_names = ["coords", "seqs", "plddts"]
    #feature_names = ["seqs"]
    size = features[0].shape[0]
    epoch = 0
    while (True):
        print("epoch", epoch)
        np.random.seed(epoch)
        shuffled_indices = np.random.permutation(size)
        i = 0
        while i < size:
            j = shuffled_indices[i]
            datapoint = {key: d[j] for key, d in zip(feature_names, features)}
            yield datapoint, datapoint
            i += 1
        epoch += 1

    #yield {key: d for key, d in zip(features_names, data)}


def create_gens(dataset_split, fit_props):
    split_gens = {}
    input_dict_shape = fit_props["input_props"]["input_dict_shape"]
    datapoint_shape = {
        "seqs": tf.TensorSpec(shape=[600, 22], dtype=tf.float32),
    }
    datapoint_shape = {
        key: tf.TensorSpec(shape=list(value), dtype=tf.float32) for key, value in input_dict_shape.items()
    }
    #god knows why this is necessary but tensorflow makes this
    # ({'seqs': tf.float32}, {'seqs': tf.float32}) for no reason
    output_sign = (datapoint_shape, datapoint_shape)
    print("datapoint_shape ", datapoint_shape)
    
    features_names = fit_props["input_props"]["used_features"]

    def prot_gen_wrapper(*features):
        return prot_gen(*features, features_names)

    for split, split_name in enumerate(dataset_split.keys()):
        dataset = dataset_split[split_name]
        dataset_tuple = tuple([dataset[key] for key in features_names])
        split_gen = Dataset.from_generator(
            prot_gen_wrapper,  # features: prot_gen(features, features_names),
            args=dataset_tuple,
            output_signature=output_sign)
        split_gen = split_gen.batch(fit_props["train_props"]["batch_size"])
        split_gens[split_name] = split_gen
    return split_gens


if __name__ == '__main__':
    #tf.config.set_visible_devices([], 'GPU')
    fit_props = props.fit_props_ae_optimized_final()

    fit_props["input_props"]["training_data_cap"] = 35000
    fit_props["train_props"]["epochs"] = 1
    #fit_props["train_props"]["batch_size"] = 16
    fit_props["name"] = "final_seq_35000"
    fit_props["model_name"] = "AE_Conv"
    fit_props["learnrate_exp"] = -3.6


    model_props_new =  {
        "conv_n_filters": 165,
        "conv_s_kernel": 5,
        "conv_n_cutbacks": 1,
        "conv_n_convolutions_per_stage": 2,
        "conv_kernel_increase_after_cutback": 0,
        "conv_filter_increase_after_cutback": -3,
        "conv_first_stage_filter_multiplier": 3,
        "complexity": 14,
        "latent_depth": 8,
        "final_act": {
            "seqs": "softmax"
        },
        "latent_w": 300,
        "latent_dim": 2400
    }

    train_props_new = {
        "epochs": 30,
        "learnrate_exp": -3.129,
        "batch_size": 12,
        "optimizer": "Adam",
        "reduce_lr_factor": 0.5,
        "reduce_lr_patience": 5,
    }
    fit_props["model_props"].update(model_props_new)
    fit_props["train_props"].update(train_props_new)

    feature_names = ["coords", "seqs", "plddts"]
    
    train_again = True
    if(train_again):
        model, dataset_split, fit_props, fit_returns, save_folder = train_with_parameters(fit_props)
    else:
        dataset_split, gens_split, model = load_data_and_model(fit_props)

    
    xs = dataset_split["test"]
    ys = model.predict(xs)
    
    if ("seqs" in xs.keys()):
        evaluation.evaluate_on_sequences(xs, ys, fit_props)
    for i in range(3):
        if ("seqs" in xs.keys()):
            evaluation.plot_sequence_similarity_sample(xs, ys, i + 10, fit_props)
        if ("coords" in xs.keys()):
            evaluation.plot_coords_3d_similarity_sample(xs, ys, i + 10, fit_props)
            evaluation.plot_coords_similarity_hist_sample(xs, ys, i + 10, fit_props)
        if ("plddts" in xs.keys()):
            evaluation.plot_plddts_similarity_sample(xs, ys, i + 10, fit_props)

    bp_utils.save_dict(fit_props, save_folder, "fit_props")
    print("fit finished")
