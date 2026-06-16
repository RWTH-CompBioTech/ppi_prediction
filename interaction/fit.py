#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Aug 29 23:23:38 2023

@author: david
"""

import os
import sys
import time
import glob
import pickle
import json
from datetime import datetime

import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from aaindex import aaindex1
from matplotlib.pyplot import legend
from tensorflow import keras
from keras.callbacks import CSVLogger
from tensorflow.data import Dataset

import bp_utils
import paths
from interaction import trainer, models, dataset_loader, props
from interaction.props import reduced_model_props

layers = keras.layers

plt.rcParams["font.family"] = "serif"

use_wandb = True
if ("-nowandb" in str(sys.argv)):
    use_wandb = False
if (use_wandb):
    import wandb
    #from wandb.keras import WandbMetricsLogger, WandbModelCheckpoint
    from wandb.integration.keras import WandbMetricsLogger

#def concatinate_from_features(features, pair_indices, index):

weights_file_name = "best-{epoch:02d}-{val_loss:.4f}.weights.h5"


def pairs_gen_no_shuffle(*args):
    object_pair_indicies = args[0]
    scores = args[1]
    features = args[2:]
    assert (len(object_pair_indicies) == len(scores))
    epoch = 0
    size = len(object_pair_indicies)
    for i in range(size):
        index1 = object_pair_indicies[i][0]
        index2 = object_pair_indicies[i][1]
        label = scores[i]
        if (index1 == -1 or index2 == -1):
            raise Exception("index -1 in object_pair_indicies")
        concat1 = np.concatenate([feature[index1] for feature in features])
        concat2 = np.concatenate([feature[index2] for feature in features])
        this_pair = [concat1, concat2]
        yield this_pair, label


def pairs_gen(*args):
    object_pair_indicies = args[0]
    scores = args[1]
    features = args[2:]
    assert (len(object_pair_indicies) == len(scores))
    epoch = 0
    size = len(object_pair_indicies)
    n_features = len(features)

    while True:
        #np.random.seed(epoch)
        #shuffled_indices = np.random.permutation(size)
        for i in range(size):
            #j = shuffled_indices[i]
            j = i
            index1 = object_pair_indicies[j][0]
            index2 = object_pair_indicies[j][1]
            label = scores[j]
            if (index1 == -1 or index2 == -1):
                raise Exception("index -1 in object_pair_indicies")

            protein_pairs_features = {}
            for i_feature in range(n_features):
                protein_pairs_features[str(i_feature)] = features[i_feature][index1]
            for i_feature in range(n_features):
                protein_pairs_features[str(i_feature + n_features)] = features[i_feature][index2]

            #old: concat1 = np.concatenate([feature[index1] for feature in features])
            yield protein_pairs_features, label
        #print("epoch {} done".format(epoch))
        #epoch += 1
        return


#def output_sign_from_input_size(input_size):
#    return (tf.TensorSpec(shape=(2, input_size), dtype=tf.float32), tf.TensorSpec(shape=(), dtype=tf.float32))


def gens_from_dataset(inter_prots_indices, inter_scores, inter_prots, siam_props):
    n_total = len(inter_prots_indices)
    n_train = int(0.8 * n_total)
    n_val = int(0.1 * n_total)
    n_test = n_total - n_train - n_val
    pair_ind_split = np.split(inter_prots_indices, [n_train, n_train + n_val])
    labels_split = np.split(inter_scores, [n_train, n_train + n_val])
    
    if(siam_props.get("add_aug", False)):
        i = 0
        pair_indices_split_swapped = np.array([pair_ind_split[i][:, 1], pair_ind_split[i][:, 0]]).T
        pair_ind_split[i] = np.concatenate([pair_ind_split[i], pair_indices_split_swapped])
        labels_split[i] = np.concatenate([labels_split[i], labels_split[i]])
        siam_props["n_data"] = siam_props["n_data"] + len(pair_indices_split_swapped)

    batch_size = siam_props["train_props"]["batch_size"]
    input_props = siam_props["input_props"]
    feature_names = input_props["feature_names"]
    input_props["first_pair_indices"] = {}  # save the first pair indices for each split for checking the data

    feature_list = [inter_prots[feature] for feature in feature_names]

    split_names = ["train", "val", "test"]

    # complete pair training data for all splits
    splits = {}

    # tensorflow datasets as generators because the data is too big to fit into gpu memory
    split_gens = {}

    # okay cursed TensorSpec, but there is no better way with tensorflow
    # The proteins are dictionaries with keys for each feature, but the network input are two proteins.
    # So we would need a list of two dictionaries of features, but TensorSpec does not support this.
    # So we create a dictionary which contains both protein features,
    # named feature_names + "1" for the first protein, feature_names "2" for the second.
    #d = {"a":3, "b":4}

    output_sign = input_tensorspec(input_props)
    n_data = siam_props["n_data"]
    for i in range(3):
        input_props["first_pair_indices"][split_names[i]] = pair_ind_split[i][:2].tolist()
        gen_args = (pair_ind_split[i], labels_split[i], *feature_list)
        splits[split_names[i]] = gen_args
        generator = Dataset.from_generator(pairs_gen, args=gen_args, output_signature=output_sign)

        if(not siam_props.get("norm_scores_to_1", True)):
            generator = generator.shuffle(buffer_size=batch_size, seed=input_props["shuffle_seed"])
            print("shufflebuffer b")
        else:
            generator = generator.shuffle(buffer_size=n_data // 2, seed=input_props["shuffle_seed"])
            print("shufflebuffer 2")
        generator = generator.batch(batch_size, drop_remainder=True)
        generator = generator.repeat()
        split_gens[split_names[i]] = generator

    siam_props["n_training"] = len(pair_ind_split[0])
    #siam_props["x_shape"] = np.array([inter_prots["ae"][0], inter_prots["ae"][1]]).shape

    split_sizes = [n_train, n_val, n_test]
    siam_props["split_sizes"] = dict(zip(split_names, split_sizes))
    siam_props["split_batches"] = {split: size // batch_size for split, size in zip(split_names, split_sizes)}

    return split_gens, splits, inter_prots


def input_tensorspec(input_props):
    feature_shape = input_props["feature_shape"]
    feature_shape_two_proteins = []
    for i in [0, 1]:
        for key, value in feature_shape.items():
            feature_shape_two_proteins.append(value)
    proteins_shape = {
        str(i): tf.TensorSpec(shape=list(value), dtype=tf.float32) for i, value in enumerate(feature_shape_two_proteins)
    }
    output_sign = (proteins_shape, tf.TensorSpec(shape=(), dtype=tf.float32))
    return output_sign


def prepare_model(siam_props):
    model = models.create_model(siam_props)  #create_siamese_model(siam_props["input_dim"])
    input_props = siam_props["input_props"]
    feature_shape = input_props["feature_shape"]
    feature_names = input_props["feature_names"]
    input_shape = []
    for i_protein in [0, 1]:
        for feature_name in feature_names:
            input_shape.append([None] + feature_shape[feature_name])

    #feature_names_p0 = [feature_name + "0" for feature_name in feature_names]
    #feature_names_p1 = [feature_name + "1" for feature_name in feature_names]
    #input_shape = [2, None, siam_props["input_props"]["input_size"]]

    print("input_shape", input_shape)
    model.build(input_shape)

    n_trainable = int(np.sum([np.prod(v.shape) for v in model.trainable_variables]))
    train_props = siam_props["train_props"]
    siam_props["n_trainable"] = n_trainable

    if (siam_props["train_props"]["optimizer"] == "Adam"):
        optimizer = keras.optimizers.Adam(learning_rate=10 ** train_props["learnrate_exp"])
    model.compile(optimizer=optimizer, loss=train_props["loss_function"], metrics=['accuracy'])
    print("model compiled. Summary:")
    model.summary()
    return model


def train_with_parameters(model, siam_props, gens_split):
    os.system("rm -r " + paths.folder_last_checkpoints)
    os.system("rm -r " + paths.folder_run)
    os.system("mv " + paths.folder_checkpoints + " " + paths.folder_last_checkpoints)
    os.system("mkdir " + paths.folder_checkpoints)
    os.system("mkdir " + paths.folder_run)

    train_props = siam_props["train_props"]

    bp_utils.save_dict(siam_props, paths.folder_run, "siam_props")
    print("save_fit_props to", paths.folder_run)

    if (use_wandb and "sweep_id" not in siam_props):
        wandb.init(
            # set the wandb project where this run will be logged
            project="bsp_siam_" + siam_props["tuning_group"],
            # track hyperparameters and run metadata
            config=siam_props.copy()
        )

    if (siam_props["machine"] == "cluster"):
        siam_props["slurm_job_id"] = os.system("$SLURM_JOB_ID")
        cluster_name_part = "cluster"
    else:
        cluster_name_part = "local"

    input_dim = siam_props["input_props"]["input_dim"]
    # discription that is always the same for all fits of one random search
    siam_props["tuning_group"] = siam_props["model_name"] + '_' + siam_props["interact_database"] + '_N' + str(
        siam_props["n_data"]) + '_D' + str(input_dim) + "_" + cluster_name_part

    # gather callbacks
    csv_logger = CSVLogger(paths.folder_run + "model_history_log.csv", append=True)

    reduce_lr = tf.keras.callbacks.ReduceLROnPlateau(monitor='val_loss', factor=train_props["reduce_lr_factor"],
                                                     patience=train_props["reduce_lr_patience"], min_lr=0.0001)
    model_checkpoint_callback = tf.keras.callbacks.ModelCheckpoint(
        filepath=paths.folder_checkpoints + weights_file_name,
        save_weights_only=True,
        save_best_only=False,
        monitor='val_loss',
        mode='max', )
    logdir = paths.folder_run + datetime.now().strftime("%Y%m%d-%H%M%S")
    tensorboard_callback = keras.callbacks.TensorBoard(log_dir=logdir)

    callbacks = [reduce_lr, csv_logger, tensorboard_callback, model_checkpoint_callback]
    
    if (use_wandb):
        callbacks.append(WandbMetricsLogger(log_freq=5))

    fit_return = model.fit(gens_split["train"],
                           validation_data=gens_split["val"],
                           steps_per_epoch=siam_props["split_batches"]["train"],
                           validation_steps=siam_props["split_batches"]["val"],
                           epochs=train_props["epochs"],
                           batch_size=train_props["batch_size"],
                           callbacks=callbacks)
    siam_props["date"] = datetime.now().strftime("%y%m%d_%Hh%M")
    # Evaluate the model on the test set
    test_loss, test_accuracy = model.evaluate(gens_split["test"], steps=siam_props["split_batches"]["test"])
    siam_props["test_loss"] = test_loss
    siam_props["test_accuracy"] = test_accuracy
    if (use_wandb and "sweep_id" not in siam_props):
        print("sweep_id not in fit_props -> finish")
        wandb.finish()
    return fit_return


def update_siam_props_after_fit(siam_props, model, gens_split):
    try:
        data = bp_utils.dict_from_csv(paths.folder_run + 'model_history_log.csv')
        i_epoch_min_val_loss = np.argmin(data["val_loss"])
        siam_props["min_val_loss"] = data["val_loss"][i_epoch_min_val_loss]
        siam_props["epoch_min_val_loss"] = i_epoch_min_val_loss + 1  # +1 because epochs start at 1

        #np.genfromtxt('model_history_log.csv', delimiter=',', skip_header=1)
        #data = np.transpose(data)
        #min_loss = min(data[4])
        #fit_props["min_val_loss"] = min_loss
        #fit_props["val_loss"] = min_loss

    except Exception as e:
        import traceback
        print(traceback.format_exc())
        print("could not calculate min val loss!")
        print(e)
        siam_props["min_val_loss"] = -1
        siam_props["epoch_min_val_loss"] = -1
        siam_props["problems"] += ["could not calculate min val loss"]

    siam_props["loss"] = siam_props["min_val_loss"]
    #siam_props["valid"] = siam_props["epochs"] >= 5 and siam_props["testrun"]

    experiment_name = siam_props["date"] + "_" + siam_props["name"] + "_{:.3f}loss_{:d}kP_{:d}epochs"
    #unique name of the fit that can be used as a foldername
    fit_name = experiment_name.format(siam_props["min_val_loss"], siam_props["n_trainable"] // 1000,
                                      siam_props["train_props"]["epochs"])
    #if(siam_props["testrun"]):
    #    experiment_name += "_TEST"
    siam_props["fit_name"] = fit_name


# save all results of a fit
def save_fit_results(siam_props, model):
    print("### saving fit results...")
    run_folder = paths.folder_results_siam + siam_props["fit_name"] + '/'
    siam_props["run_folder"] = run_folder
    print(os.system("mkdir " + run_folder))
    os.system("mkdir " + run_folder + "checkpoints")

    print("save model...")
    try:
        print(model.save(run_folder + paths.foldername_model + ".keras"))
    except Exception as e:
        print("could not save model")
        print(e)
        siam_props["problems"] += ["could not save model"]
    print(os.system("cp *.py " + run_folder))

    os.system("mv output*.txt " + run_folder)

    os.system("mv " + paths.folder_checkpoints + "/* " + run_folder + "/checkpoints/")
    os.system("mv " + paths.folder_run + "/* " + run_folder)

    #AE_image_filename = 'AE.png'
    #tf.keras.utils.plot_model(model, to_file=run_folder + AE_image_filename, show_shapes=True)

    AE_text_filename = 'SIAM.txt'

    def print_to_file(s):
        with open(run_folder + AE_text_filename, 'a') as f:
            print(s, file=f)

    model.summary(print_fn=print_to_file)

    bp_utils.save_dict(siam_props, run_folder, "siam_props")

    print("### saved fit results.")


def evaluate_scores(model, splits, siam_props, inter_prots, plot=True, savefolder=None):
    #pair_ind_split, labels_split, *inter_prots_features = splits["test"]
    #pairs, labels = dataset_loader.create_pairs_and_labels(pair_ind_split, labels_split, inter_prots_features)
    #dataset = tf.data.Dataset.from_tensor_slices((pairs, labels)).batch(siam_props["train_props"]["batch_size"])
    #pred_labels = model.predict(dataset)[:, 0]

    if (savefolder is None):
        savefolder = paths.folder_run

    gen_args_val = splits["test"]
    pair_ind_split = gen_args_val[0]
    labels = gen_args_val[1]
    output_sign = input_tensorspec(siam_props["input_props"])

    generator_test = Dataset.from_generator(pairs_gen, args=gen_args_val, output_signature=output_sign)
    generator_test = generator_test.batch(siam_props["train_props"]["batch_size"])
    pred_labels = model.predict(generator_test, steps=siam_props["split_batches"]["test"])[:, 0]
    labels = labels[:len(pred_labels)]

    if (not siam_props["binary"]):
        y_norm_mean = siam_props["y_norm_mean"]
        y_norm_std = siam_props["y_norm_std"]

        true_labels = labels * y_norm_std + y_norm_mean
        pred_labels = pred_labels * y_norm_std + y_norm_mean
    else:
        true_labels = labels
        pred_labels = pred_labels

    if (siam_props["binary"]):
        max_score = 1
    else:
        max_score = 1000
    
    true_labels /= max_score
    pred_labels /= max_score

    file_tops = open(paths.folder_run + "tops.txt", "w")
    pred_scores_sorted = np.argsort(pred_labels)
    n_top = min(len(pred_scores_sorted), 100)
    for i in range(n_top):
        file_tops.write(str(i) + ".:\n")
        j = pred_scores_sorted[-i - 1]
        i_prot1, i_prot2 = pair_ind_split[j]
        file_tops.write("pred score: {: 4.2f}, true score: {: 4.2f}\n".format(pred_labels[j], true_labels[j]))
        file_tops.write("prot1: " + inter_prots["cifpaths"][i_prot1] + "\n")
        file_tops.write("prot2: " + inter_prots["cifpaths"][i_prot2] + "\n")
        file_tops.write("plddt1: {: 2.1f}, plddt2: {: 2.1f}\n".format(np.mean(inter_prots["plddts"][i_prot1]),
                                                                      np.mean(inter_prots["plddts"][i_prot2])))
    file_tops.write("\n")
    file_tops.close()

    true_interacting = true_labels > max_score / 2
    pred_interacting = pred_labels > max_score / 2
    is_tp = np.logical_and(true_interacting, pred_interacting)
    is_tn = np.logical_and(np.logical_not(true_interacting), np.logical_not(pred_interacting))
    is_fp = np.logical_and(np.logical_not(true_interacting), pred_interacting)
    is_fn = np.logical_and(true_interacting, np.logical_not(pred_interacting))

    tp = np.sum(is_tp)
    tn = np.sum(is_tn)
    fp = np.sum(is_fp)
    fn = np.sum(is_fn)

    accuracy = (tp + tn) / (tp + tn + fp + fn)
    precision = tp / (tp + fp)
    sensitivity = tp / (tp + fn)
    specificity = tn / (tn + fp)
    f1_score = 2 * tp / (2 * tp + fp + fn)
    mcc = (tp * tn - fp * fn) / np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))

    if ("results_props" not in siam_props):
        siam_props["results_props"] = {}
    results_props = siam_props["results_props"]

    results_props["tp"] = tp
    results_props["tn"] = tn
    results_props["fp"] = fp
    results_props["fn"] = fn

    results_props["accuracy"] = accuracy
    results_props["precision"] = precision
    results_props["sensitivity"] = sensitivity
    results_props["specificity"] = specificity
    results_props["f1_score"] = f1_score
    results_props["mcc"] = mcc

    if (plot):
        fig, ax = plt.subplots()
        categories = [is_tp, is_tn, is_fp, is_fn]
        colors = ["green", "blue", "red", "orange"]
        names = ["true positive", "true negative", "false positive", "false negative"]
        counts = [tp, tn, fp, fn]
        if (not siam_props["binary"]):
            x = np.arange(0, 1.0, 0.001)
            ax.plot(x, x, color='green')
            s = 5
            shift = 0
            print("plotting line")
        else:
            s = 4
            shift = 0.06
        for i_category in range(len(categories)):
            category = categories[i_category]
            color = "blue"
            name = names[i_category]
            counts = np.sum(category)
            points_true = true_labels[np.where(category)[0]]
            points_pred = pred_labels[np.where(category)[0]]
            # + np.random.uniform(-shift, shift, len(points_true)),
            ax.scatter(points_true,
                       points_pred, marker=".", color=color,
                       label=str(counts) + " " + name + "s", s=s)
            print(len(points_true))
        #only 1 and 0 for binary
        if (siam_props["binary"]):
            labels = ["interacting", "non-interacting"]
            # replace 0 and 1 with "non-interacting" and "interacting"
            ax.set_xticks([0, 1])
            ax.set_xticklabels(labels)
            ax.grid(axis='x')
            ax.set_xlabel("interaction label")
            ax.set_ylabel("interaction prediction")
            
        ax.grid()
        ax.set_xlabel("score label")
        ax.set_ylabel("score prediction")
        # tp={:d} tn={:d} fp={:d} fn={:d}", tp, tn, fp, fn
        title = "Interaction Prediction Results"
        #title = title + "\n\n Loss={:.4f}".format(siam_props["loss"])
        #title = title + "\nprec={:.2f} acc={:.2f} sens={:.2f} spec={:.2f}\n f1-score={:.2f} mcc={:.2f}".format(
        #    accuracy, precision, sensitivity, specificity, f1_score, mcc)
        #ax.set_title(title, fontsize=12)
        
        #label top center
        #ax.legend(loc='upper center', shadow=True, framealpha=0.5)
        # if (not siam_props["binary"]):
        #     ax.set_xlim([-20, 1020])
        #     ax.set_ylim([-20, 1020])
        # else:
        #     ax.set_xlim([-0.1, 1.1])
        #     ax.set_ylim([-0.1, 1.1])
        # size of the plot


        ax.set_xlim([-0.03, 1.02])
        ax.set_ylim([-0.05, 1.2])
        
        fig.set_size_inches(5, 5)
        plt.show()
        # dont cut title
        # plt.tight_layout()
        #plt.subplots_adjust(top=1.5)  # Add space at top
        savename = "/ip_" + siam_props["fit_name"] + "_" + siam_props["interact_database"]

        fig.savefig(savefolder + savename + "_scatter.png", dpi=400, bbox_inches='tight')  #

        #difference histogram
        fig, ax = plt.subplots()
        diff = pred_labels - true_labels
        mean = np.mean(diff)
        std = np.std(diff)
        ax.hist(diff, bins=100, color="blue", edgecolor="black")
        #ax.set_title("Differences between predicted and true score")
        ax.set_xlabel("predicted score - true score")
        ax.set_ylabel("count")
        #scientific notation
        ax.ticklabel_format(axis="y", style="sci", scilimits=(0, 0))
        ax.grid()
        #mark mean and std
        ax.axvline(mean, color='red', linestyle='dashed', linewidth=2, label="mean={:.2e}".format(mean))
        ax.axvline(mean + std, color='green', linestyle='dashed', linewidth=2, label="standard\ndeviation={:.2f}".format(std))
        ax.axvline(mean - std, color='green', linestyle='dashed', linewidth=2)
        ax.legend(loc='upper right', shadow=True)
        ax.set_xlim([-0.3, 0.3])
        fig.set_size_inches(6, 4)
        fig.savefig(savefolder + savename + "_diff_hist.png", dpi=400)
        fig.show()
        
        













        #create two bar plots of predicted labels, for true labels 0 and 1
        # share y axis
        fig, axes = plt.subplots(1, 2, sharey=True)
        
        n_bins = 20
        axes[0].hist(pred_labels[is_tn], bins=n_bins, color="blue",
                     label=str(tn) + " true negatives", edgecolor="black")
        axes[0].hist(pred_labels[is_fp], bins=n_bins, color="orange",
                     label=str(fp) + " false positives", edgecolor="black")
        axes[0].set_title("labeled as non-interacting")
        axes[1].hist(pred_labels[is_fn], bins=n_bins, color="red",
                     label=str(fn) + " false negatives", edgecolor="black")
        axes[1].hist(pred_labels[is_tp], bins=n_bins, color="green",
                     label=str(tp) + " true positives", edgecolor="black")
        axes[1].set_title("labeled as interacting")
        for ax in axes:
            ax.legend(loc="upper center", shadow=True)
            ax.set_xlabel("predicted score")
            #log scale
            ax.set_yscale("log")
            ax.grid()
        axes[0].set_ylabel("count")
        fig.set_size_inches(10, 4)
        fig.savefig(savefolder + savename + "_hist.png", dpi=400)
        fig.show()

        #categories = [is_tp, is_fp, is_tn,  is_fn]
        #for i in [0, 1]:


def train(siam_props):
    inter_prots_indices, inter_scores, interaction_identifiers, inter_prots = dataset_loader.create_datapoints(siam_props)
    split_gens, splits, inter_prots = gens_from_dataset(inter_prots_indices, inter_scores, inter_prots, siam_props)

    if (True):
        model = prepare_model(siam_props)
        fit_returns = train_with_parameters(model, siam_props, split_gens)
        update_siam_props_after_fit(siam_props, model, split_gens)
        load_best_fit(model, siam_props, paths.folder_checkpoints)
        try:
            evaluate_scores(model, splits, siam_props, inter_prots)
        except Exception as e:
            print("could not evaluate scores")
            print(e)
        save_fit_results(siam_props, model)

    return model, siam_props


def evaluate(path):
    model, siam_props = bsp_util.load_siam_model_rebuild(path)
    training_set = create_training_set(siam_props)
    evaluate_scores(model, training_set, siam_props, inter_prots, plot=True)


def find_best(model, splits, split_gens, siam_props):
    #gen_args_val = splits["val"]
    #output_sign = output_sign_from_prot_shape(siam_props["prot_shape"])
    #generator_val = Dataset.from_generator(pairs_gen_no_shuffle, args=gen_args_val, output_signature=output_sign)
    #generator_val = generator_val.batch(siam_props["train_props"]["batch_size"])
    #val_scores = model.predict(generator_val, steps=siam_props["split_batches"][1])[:, 0]

    pair_ind_split, labels_split, *inter_prots_features = splits["val"]
    pairs, labels = dataset_loader.create_pairs_and_labels(pair_ind_split, labels_split, inter_prots_features)
    dataset = tf.data.Dataset.from_tensor_slices((pairs, labels)).batch(siam_props["train_props"]["batch_size"])
    pred_labels = model.predict(dataset)[:, 0]
    true_labels = labels


def cif_to_name(cifpath):
    from Bio import PDB
    cif_dict = PDB.MMCIF2Dict.MMCIF2Dict(cifpath)
    return cif_dict["_entity.pdbx_description"]


def siam_props_ae_human():
    siam_props = props.default_siam_props()
    siam_props["train_props"]["batch_size"] = 32
    siam_props["organism"] = 'human'
    siam_props["train_props"]["epochs"] = 15
    siam_props["testrun"] = True
    siam_props["binary"] = False
    siam_props["interact_database"] = "sdb"
    input_props = siam_props["input_props"]
    input_props["feature_props"]["ae"]["path"] = ("/...")
    input_props["feature_props"]["ae"]["ckpt_name"] = "best-25-0.0005.weights.h5"

    return siam_props


def siam_props_dip():
    siam_props = siam_props_ae_human()
    reduced_model_props(siam_props["model_props"])
    siam_props["train_props"]["epochs"] = 25
    siam_props["organism"] = "yeast"
    siam_props["binary"] = True
    siam_props["loss_function"] = "binary_crossentropy"
    siam_props["name"] = "test"
    siam_props["interact_database"] = "dip"
    siam_props["model_props"]["n_layers"] = 3
    siam_props["model_props"]["n_input"] = 30
    return siam_props

def top_recreation(siam_props):
    siam_props["remove_swapped"] = False
    siam_props["train_props"]["epochs"] = 25
    siam_props["testrun"] = False
    siam_props["binary"] = False
    siam_props["add_aug"] = False
    siam_props["norm_scores_to_1"] = False

    siam_props["train_props"]["batch_size"] = 128
    siam_props["learnrate_exp"] = -3.64
    siam_props["model_props"]["n_layers"] = 2
    siam_props["model_props"]["n_input"] = 121
    siam_props["model_props"]["complexity"] = 10
    siam_props["model_props"]["descending_exp"] = 1.17
    siam_props["model_props"]["n_output"] = 9
    siam_props["train_props"]["reduce_lr_factor"] = 0.4
    siam_props["train_props"]["reduce_lr_patience"] = 5


def load_best_fit(model, siam_props, weights_folder):
    try:
        i_epoch = siam_props["epoch_min_val_loss"]
        weights_file_name_format = "best-{epoch:02d}*.h5".format(epoch=i_epoch)

        best_fit_filename = glob.glob(weights_folder + "/" + weights_file_name_format)
        if (len(best_fit_filename) != 1):
            siam_props["problems"] += ["found " + str(len(best_fit_filename)) + " best fit files"]
        filepath = best_fit_filename[0]
        print("load best fit from", filepath)
        siam_props["best_fit_filename"] = best_fit_filename
        model.load_weights(filepath)
    except Exception as e:
        print("could not load best fit")
        print(e)
        siam_props["problems"] += ["could not load best fit: " + str(e)]


def load_siam_model_rebuild(model_path, checkpoint_name):
    siam_props = bp_utils.load_dict(model_path, "siam_props")
    model = prepare_model(siam_props)
    model.load_weights(model_path + "/checkpoints/" + checkpoint_name)
    
    return model, siam_props


if __name__ == '__main__':  #:#
    siam_props = siam_props_ae_human()
    siam_props["train_props"]["epochs"] = 20
    siam_props["name"] = "dip_test"
    input_props = siam_props["input_props"]
    input_props["sdb_minimum_score"] = 0.7
    input_props["negative_ratio"] = 1
    props.reduced_model_props(siam_props["model_props"])  # 0.43
    siam_props["testrun"] = False
    siam_props["testrun"] = True
    siam_props["plot_dataset"] = True
    siam_props["binary"] = True
    siam_props["add_aug"] = True
    to_test = ["cpos", "cneg", "interact", "donors", "hydrophob"]
    feature_names = ["aai_" + bp_utils.aai_names[feature] for feature in to_test]
    input_props = siam_props["input_props"]
    input_props["feature_names"] = feature_names
    input_props["feature_names"] = ["ae"]
    props.optimized_for_dip_tops_siam_props(siam_props)

    inter_prots_indices, inter_scores, interaction_identifiers, inter_prots = dataset_loader.create_datapoints(siam_props)
    split_gens, splits, inter_prots = gens_from_dataset(inter_prots_indices, inter_scores, inter_prots, siam_props)

    
    if(True):
        load = True
        if (load):

            model_path = "/..."
            checkpoint_name = "best-24-0.2725.weights.h5"
            model, siam_props = load_siam_model_rebuild(model_path, checkpoint_name)
            evaluate_scores(model, splits, siam_props, inter_prots)
    
        else:
            model = prepare_model(siam_props)
            fit_returns = train_with_parameters(model, siam_props, split_gens)
            update_siam_props_after_fit(siam_props, model, split_gens)
            load_best_fit(model, siam_props, paths.folder_checkpoints)
            try:
                evaluate_scores(model, splits, siam_props, inter_prots)
            except Exception as e:
                print("could not evaluate scores")
                print(e)
            save_fit_results(siam_props, model)