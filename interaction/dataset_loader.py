import os
import sys
import time
import glob
import pickle
import json
from datetime import datetime
import tqdm

from aaindex import aaindex1
from matplotlib import pyplot as plt
from tqdm import tqdm

import numpy as np
import tensorflow as tf
from sklearn.utils import shuffle
from tensorflow.data import Dataset
from wandb.plot import histogram

from ae import reloading, input_preparation

import bp_utils
import paths
from feature_building import feature_building

# a lot of similar functions to ae/input_preparation.py, probably could be merged into one file that loads and preopares
# protein data


all_feature_names = ["ae", "unirep", "seq", "aaind", "charac"]


def create_ae_feature(interaction_proteins, feature_props):
    ae, protein_usable = apply_encoder(interaction_proteins, feature_props)
    return ae, protein_usable


def build_feature_from_loaded_proteins(interaction_proteins, feature_name, siam_props):
    feature_build_functions = {
        "ae": create_ae_feature,
        "unirep": feature_building.create_unirep_feature,
        "seq": feature_building.create_seq_feature,
        #"aai": feature_building.create_aai_feature,
        #"aai_sum": feature_building.create_aai_sum_feature,
        "binseq": feature_building.create_binseq_feature,
        "char": feature_building.create_char_feature,
        "rog": feature_building.create_rog_feature,
        "mass": feature_building.create_mass_feature,
        "mrad": feature_building.create_mrad_feature,
        "pol": feature_building.create_pol_feature,
        "unpol": feature_building.create_unpol_feature
    }
    feature_props = siam_props["input_props"]["feature_props"]
    feature_props_for_feature = feature_props.setdefault(feature_name, None)
    print("building feature", feature_name)
    if ("aai_sum" in feature_name):
        feature, feature_succ = feature_building.create_aai_sum_feature(interaction_proteins, feature_props_for_feature,
                                                                        feature_name)
    elif ("aai" in feature_name):
        feature, feature_succ = feature_building.create_aai_feature(interaction_proteins, feature_props_for_feature,
                                                                    feature_name)
    else:
        feature, feature_succ = feature_build_functions[feature_name](interaction_proteins, feature_props_for_feature)
    return feature, feature_succ


def apply_encoder(dataset, feature_props, **kwargs):
    ae_path = feature_props["path"]
    ckpt_name = feature_props["ckpt_name"]

    ae_model, ae_props = reloading.recreate_model(ae_path)
    checkpoint_path = ae_path + paths.foldername_checkpoints + "/" + ckpt_name
    print("loading weights from", checkpoint_path)
    ae_model.load_weights(checkpoint_path)
    ae_input_props = ae_props["input_props"]
    ae_model_props = ae_props["model_props"]

    proteins_prepared, protein_usable = input_preparation.prepare_input_from_dict(ae_input_props, dataset,
                                                                                  keep_order=True)
    assert (bp_utils.dict_len(proteins_prepared) == len(dataset["seqs"])), (bp_utils.dict_len(proteins_prepared),
                                                                            len(dataset["seqs"]))

    feature_props["ae_input_props"] = ae_input_props

    # proteins_prepared contains now also proteins bigger than max_chain_len, but cut back.
    z = bp_utils.predict_step_by_step(proteins_prepared, ae_model.encode, ae_props["train_props"]["batch_size"])

    if (False):  #check
        decoded = bsp_util.predict_step_by_step(z, ae_model.decode, fit_props["batch_size"])

        # decoded = ae_model.decode(z)
        #import bsp_AE_evaluation
        #for i in range(3):
        #    bsp_AE_evaluation.evaluate_ae_model(proteins[20+i] ,decoded[20 + i] ,fit_props, 20 + i)
    assert (len(z) == len(dataset["seqs"])), (len(z), len(dataset["seqs"]))

    latent_w = ae_model_props["latent_w"]
    latent_depth = ae_model_props["latent_depth"]
    z = z.reshape((len(z), latent_w, latent_depth))

    #self.decode_layers += [layers.Reshape(target_shape=(model_props["latent_w"],
    #                                                    model_props["latent_depth"])

    return z, protein_usable


def create_pairs_and_labels(object_pair_indicies, scores, features):
    pairs = []
    labels = []
    for i in tqdm(range(len(object_pair_indicies))):
        index1 = object_pair_indicies[i][0]
        index2 = object_pair_indicies[i][1]
        if (index1 == -1 or index2 == -1):
            raise Exception("index -1 in object_pair_indicies")
        if (index1 == -1 or index2 == -1):
            raise Exception("index -1 in object_pair_indicies")
        concat1 = np.concatenate([feature[index1] for feature in features])
        concat2 = np.concatenate([feature[index2] for feature in features])
        this_pair = [concat1, concat2]
        pairs.append(this_pair)
        labels.append(scores[i])
    pairs = np.array(pairs)
    labels = np.array(labels)

    return pairs, labels


#unnused
def encode_proteins(protein_data, prep_subfolder, siam_props):
    # create proteins features not in siam props
    # if proteins are not present in their encoded form, encode and save them

    ae_path = siam_props["input_props"]["feature_props"]["ae"]["path"]

    if ("ae" not in protein_data):
        print("ae not in protein_data")
        ae, protein_usable = apply_encoder(protein_data, siam_props)
        protein_data["ae"] = ae
        protein_data["protein_usable"] = protein_usable
        bp_utils.load_or_reload_dict(
            protein_data,
            "afdb_interaction_proteins_" + siam_props["organism"],
            loc=paths.folder_preprocessed_data,
            subfolder=prep_subfolder + "/proteins")


def load_proteins(siam_props, prep_subfolder):
    print("load_proteins()")
    if (siam_props["interact_database"] == "sdb"):
        protein_data = bp_utils.load_or_reload_dict(
            None,
            "afdb_interaction_proteins_" + siam_props["organism"],
            loc=paths.folder_preprocessed_data,
            subfolder=prep_subfolder + "/proteins")
    if (siam_props["interact_database"] == "dip"):
        protein_data = bp_utils.load_or_reload_dict(
            None,
            "cif_features_ad_" + siam_props["organism"],
            loc=paths.folder_preprocessed_data)

    # filter by protein_size

    return protein_data


def load_interactions_dip(siam_props):
    print("load_interactions_dip()")
    path_tsv = (paths.databank_basefolder + "/dip/dip_tagppi/yeast/actions/"
                + "protein.actions.tsv")
    with open(path_tsv, "r") as f:
        lines = f.readlines()
    scores = np.full(len(lines), -1)
    dips = []
    print("loading interactions from tsv...")
    for i_line, line in tqdm(enumerate(lines)):
        if line[0] == "#":
            continue
        words = line.split("\t")
        words = [word.strip() for word in words]
        scores[i_line] = float(words[2])
        dips.append([words[0], words[1]])

    path_seq_map = (paths.databank_basefolder + "/dip/dip_tagppi/yeast/dictionary/" +
                    "protein.dictionary.tsv")

    with open(path_seq_map, "r") as f:
        lines = f.readlines()
    dip_to_seq = {}
    for line in lines:
        words = line.split("\t")
        words = [word.strip() for word in words]
        dip_to_seq[words[0]] = words[1]

    interaction_pair_seqs = []
    for dip in dips:
        index1 = dip_to_seq[dip[0]]
        index2 = dip_to_seq[dip[1]]
        interaction_pair_seqs.append([index1, index2])

    scores = np.array(scores)
    interaction_pair_seqs = np.array(interaction_pair_seqs)
    interactions = {"scores": scores, "pair_seqs": interaction_pair_seqs}
    return interactions


def load_interactions(siam_props, prep_subfolder):
    print("load_interactions()")
    organism = siam_props["organism"]
    if (siam_props["interact_database"] == "dip"):
        interactions = load_interactions_dip(siam_props)
        return interactions["scores"], interactions["pair_seqs"]
    elif (siam_props["interact_database"] == "sdb"):
        interactions = bp_utils.load_or_reload_dict(
            None,
            "sdb_interactions_" + organism,
            loc=paths.folder_preprocessed_data,
            prefix="sdb_interactions_" + organism,
            subfolder=prep_subfolder,
            organism=organism)
        if( siam_props.get("norm_scores_to_1", True)):
            interactions["scores"] = interactions["scores"] / 1000
        return interactions["scores"], interactions["sids"]


def find_indices_for_proteins(interaction_identifiers, interaction_proteins, siam_props, prep_subfolder):
    print("find_indices_for_proteins()")
    if (siam_props["interact_database"] == "dip"):
        protein_identifiers = interaction_proteins["seqs_str"]
    if (siam_props["interact_database"] == "sdb"):
        protein_identifiers = interaction_proteins["sids_afdb"]

    interaction_protein_indices = bp_utils.load_or_reload(
        "indicies_of_elements_" + siam_props["interact_database"],
        lambda **kwargs: bp_utils.find_indicies_of_elements(interaction_identifiers, protein_identifiers, **kwargs),
        location=paths.folder_preprocessed_data,
        subfolder=prep_subfolder + "/training_set_creation",
        reload=False
    )
    return np.array(interaction_protein_indices)


def normalize_scores(labels, siam_props):
    print("normalize_scores()")
    y_norm_mean = np.mean(labels)
    y_norm_std = np.std(labels)
    labels = (labels - y_norm_mean) / y_norm_std
    siam_props["y_norm_mean"] = y_norm_mean
    siam_props["y_norm_std"] = y_norm_std
    return labels


def normalize_feature(feature, siam_props):
    print("normalize_feature()")
    x_norm_mean = float(np.mean(feature))
    x_norm_std = float(np.std(feature))
    feature = (feature - x_norm_mean) / x_norm_std
    return feature, x_norm_mean, x_norm_std


def normalize_features(features, siam_props):
    print("normalize_features()")
    input_props = siam_props["input_props"]
    assert not ("norm_means" in input_props), "normalize_features() already called"
    input_props["norm_means"] = {}
    input_props["norm_stds"] = {}
    feature_names = input_props["feature_names"]
    for feature_name in feature_names:
        feature = features[feature_name]
        feature_normed, norm_mean, norm_std = normalize_feature(feature, siam_props)
        input_props["norm_means"][feature_name] = norm_mean
        input_props["norm_stds"][feature_name] = norm_std
        features[feature_name] = feature_normed


#unused?
def split_training_data(pairs, labels, siam_props):
    print("split_training_data()")
    num_train = int(0.8 * len(pairs))
    num_val = int(0.1 * len(pairs))
    pairs_train, pairs_val, pairs_test = np.split(pairs, [num_train, num_train + num_val])
    labels_train, labels_val, labels_test = np.split(labels, [num_train, num_train + num_val])

    siam_props["n_training"] = len(pairs_train)
    siam_props["x_shape"] = pairs_train.shape

    return (pairs_train, pairs_val, pairs_test, labels_train, labels_val, labels_test)


def plot_dataset(inter_prots_indices, inter_scores, inter_prots, siam_props):
    # plddt histogram
    plddts = np.mean(inter_prots["plddts"], axis=1)
    fig, ax = plt.subplots()
    bins = np.linspace(0, 100, 101)
    ax.hist(plddts, bins=bins, alpha=0.5, label="all proteins")
    database = siam_props["interact_database"]
    ax.set_xlim(-1, 101)
    ax.set_title("pLDDT distribution of proteins in the database " + bp_utils.database_names[database])
    ax.set_xlabel("mean pLDDT")
    ax.set_ylabel("count")
    ax.grid(True)
    plt.legend()
    plt.savefig(paths.folder_plots + "/plddt_prot_hist_" + database + ".png", dpi=200)
    plt.show()
    #print("save to", paths.folder_plots + "/plddt_prot_hist_" + database + ".png")
    #print("files: " + str(glob.glob(paths.folder_plots + "/*")))

    fig, ax = plt.subplots()
    if (siam_props["binary"] == False):
        min = np.min(inter_scores)
        max = np.max(inter_scores)
        bins = np.linspace(min, max, 100)
        ax.hist(inter_scores, bins=bins, alpha=0.8)
        ax.set_xlim(min, max)
        ax.set_title("interaction score distribution in database " + bp_utils.database_names[database])
        ax.set_xlabel("interacting score")
    else:
        ax.hist(inter_scores, bins=2, alpha=0.8)
        ax.set_xlim(-1, 2)
        ax.set_title("interaction distribution in database " + bp_utils.database_names[database])
        ax.set_xlabel("interacting")
    ax.set_ylabel("count")
    ax.grid(True)
    plt.savefig(paths.folder_plots + "/interaction_score_hist_" + database + ".png", dpi=200)
    plt.show()


def plot_loaded_scores(inter_scores, siam_props):
    fig, ax = plt.subplots()
    n_scores = len(inter_scores)
    if (siam_props["binary"] == False):
        min = np.min(inter_scores)
        max = np.max(inter_scores)
        bins = np.linspace(min, max, 100)
        ax.hist(inter_scores, bins=bins, alpha=0.8)
        ax.set_xlim(min, max)
        ax.set_title("interaction score distribution in database "
                     + bp_utils.database_names[siam_props["interact_database"]]
                     + " with " + str(n_scores) + " scores"
                     )
        ax.set_xlabel("interacting score")
    else:
        ax.hist(inter_scores, bins=2, alpha=0.8)
        ax.set_xlim(-1, 2)
        ax.set_title("interaction distribution in database " +
                     bp_utils.database_names[siam_props["interact_database"] +
                                             " with " + str(n_scores) + " scores"
                                             ])
        ax.set_xlabel("interacting")
    ax.set_ylabel("count")
    ax.grid(True)
    plt.savefig(paths.folder_plots + "/interaction_score_hist_" + siam_props["interact_database"] + ".png", dpi=200)
    plt.show()


def create_datapoints(siam_props, normalize=True):
    print("create_datapoints()")
    #############################################################
    #proteins_encoded, proteins usable, identifier, proteins_raw(dict) = ...
    #scores, score_proteins = ...
    #pairs = f(indices, proteins_encoded, proteins_useable)

    plot = siam_props.setdefault("plot_dataset", False)

    organism = siam_props["organism"]
    prep_subfolder = "/interactions_" + organism
    #assert ("ae" in siam_props["embedding"])
    siam_props["db_organism"] = organism

    # lists of protein properties, each index in all proteins corresponds to a protein
    inter_prots = load_proteins(siam_props, prep_subfolder)
    build_features(inter_prots, prep_subfolder, siam_props)

    # maybe save build features

    # normalize features
    if (normalize):
        normalize_features(inter_prots, siam_props)

    # scores of the interactions, each index corresponds to an interaction
    inter_scores, interaction_identifiers = load_interactions(siam_props, prep_subfolder)

    # find the indices of the proteins in inter_prots for each interaction
    inter_prots_indices = find_indices_for_proteins(interaction_identifiers, inter_prots, siam_props, prep_subfolder)

    # find pairs with missing proteins or proteins that are not usable
    protein_usable = inter_prots["protein_usable"]
    missing_proteins_indices = np.logical_or(inter_prots_indices[:, 0] == -1, inter_prots_indices[:, 1] == -1)
    using_not_useable_proteins = np.logical_or(np.logical_not(protein_usable[inter_prots_indices[:, 0]]),
                                               np.logical_not(protein_usable[inter_prots_indices[:, 1]]))
    excl_prots = np.where(np.logical_or(missing_proteins_indices, using_not_useable_proteins))

    # remove these pairs
    inter_prots_indices = np.delete(inter_prots_indices, excl_prots, axis=0)
    inter_scores = np.delete(inter_scores, excl_prots)
    interaction_identifiers = np.delete(interaction_identifiers, excl_prots, axis=0)
    
    if(siam_props.get("remove_swapped", True)):
        unique_pairs_set = set()
        n_all = len(inter_prots_indices)
        for i in range(len(inter_prots_indices)):
            pair = tuple(inter_prots_indices[i])
            if (pair[0] > pair[1]):
                pair = (pair[1], pair[0])
            if(pair not in unique_pairs_set):
                unique_pairs_set.add(pair)
        print("unique pairs", len(unique_pairs_set))
        print("all pairs", n_all)
    
        # remove doubled pairs
        is_unique = np.array([tuple(a) in unique_pairs_set for a in inter_prots_indices])
        inter_prots_indices = inter_prots_indices[is_unique]
        inter_scores = inter_scores[is_unique]
        interaction_identifiers = interaction_identifiers[is_unique]
        print("reduced pairs from {} to {}".format(n_all, np.sum(is_unique)))
        
        protein_used = np.full(len(inter_prots["seqs_str"]), False)
        for pair in inter_prots_indices:
            protein_used[pair[0]] = True
            protein_used[pair[1]] = True
        print("used proteins", np.sum(protein_used))
        inter_prots["protein_used"] = protein_used
    
    #len(set(inter_prots_indices.flatten())))
    #print("unique proteins", n_unique_proteins)


    if (siam_props["interact_database"] == "sdb" and siam_props["binary"]):
        input_props = siam_props["input_props"]
        threshold = input_props["sdb_minimum_score"]
        indices_higher_than_threshold = np.where(inter_scores > threshold)
        print("removing interactions with score lower than", threshold)
        print("before", len(inter_prots_indices))
        print("after", len(indices_higher_than_threshold[0]))
        inter_prots_indices = inter_prots_indices[indices_higher_than_threshold]
        inter_scores = inter_scores[indices_higher_than_threshold]
        interaction_identifiers = interaction_identifiers[indices_higher_than_threshold]
        # set scores to 1
        inter_scores = np.ones(len(inter_scores))

        n_negative = len(inter_prots_indices) * input_props["negative_ratio"]
        inter_prots_indices_negative = create_positives(n_negative, protein_used, inter_prots_indices)

        inter_scores_negative = np.zeros(len(inter_prots_indices_negative))
        inter_prots_indices = np.concatenate([inter_prots_indices, inter_prots_indices_negative])
        inter_scores = np.concatenate([inter_scores, inter_scores_negative])
        interaction_identifiers = np.concatenate([interaction_identifiers, np.full((n_negative, 2), "random")])

    if (plot):
        plot_loaded_scores(inter_scores, siam_props)

    # shuffle with seed
    n_points = len(inter_prots_indices)
    np.random.seed(siam_props["input_props"]["shuffle_seed"])
    shuffled_indices = np.random.permutation(n_points)
    inter_prots_indices = inter_prots_indices[shuffled_indices]
    inter_scores = inter_scores[shuffled_indices]
    interaction_identifiers = interaction_identifiers[shuffled_indices]

    # cap the number of data points
    cap = siam_props.setdefault("cap", -1)
    if (cap != -1):
        inter_scores = inter_scores[:cap]
        interaction_identifiers = interaction_identifiers[:cap]
        inter_prots_indices = inter_prots_indices[:cap]
        
    siam_props["n_data"] = len(inter_prots_indices)

    #todo: comment
    if (not siam_props["binary"]):
        inter_scores = normalize_scores(inter_scores, siam_props)
    # else:
    #     assert (np.all(np.logical_or(inter_scores == 0, inter_scores == 1)))

    if (plot):
        try:
            plot_dataset(inter_prots_indices, inter_scores, inter_prots, siam_props)
        except Exception as e:
            print("plotting failed", e)
            import traceback
            print(traceback.format_exc())
            siam_props["problems"] += ["plotting failed"]


    return inter_prots_indices, inter_scores, interaction_identifiers, inter_prots


def create_positives(n_negative, protein_usable, inter_prots_indices):
    n_negative = int(n_negative)

    i_useable_proteins = np.where(protein_usable)[0]
    n_useable_proteins = len(i_useable_proteins)
    inter_prots_indices_negative = []
    print("adding {} random negative pairs".format(n_negative))
    pbar = tqdm(total=n_negative)
    n_tries = 0
    n_same = 0
    n_randomly_positive = 0

    # make inter_prots_indices to a set
    p1, p2 = np.transpose(inter_prots_indices)
    inter_prots_indices_set = set()
    for i in range(len(p1)):
        if (p1[i] > p2[i]):
            inter_prots_indices_set.add((p2[i], p1[i]))
        else:
            inter_prots_indices_set.add((p1[i], p2[i]))

    while (len(inter_prots_indices_negative) < n_negative):
        n_tries += 1
        pair = np.random.randint(0, n_useable_proteins, 2)
        if (pair[0] == pair[1]):
            n_same += 1
            continue
        pair = tuple(i_useable_proteins[pair])

        if (pair[0] > pair[1]):
            pair = (pair[1], pair[0])

        if (pair in inter_prots_indices_set):
            n_randomly_positive += 1
            continue
        inter_prots_indices_set.add(pair)

        inter_prots_indices_negative.append(pair)
        pbar.update(1)
    print("Needed {} tries, {} same, {} randomly positive".format(n_tries, n_same, n_randomly_positive))
    return inter_prots_indices_negative


def build_features(inter_prots, prep_subfolder, siam_props):
    # maybe create ae similar to other features
    input_props = siam_props["input_props"]
    feature_names = input_props["feature_names"]
    for feature_name in tqdm(feature_names):
        print("building feature", feature_name)
        if (feature_name not in inter_prots):
            feature, succ = build_feature_from_loaded_proteins(inter_prots, feature_name, siam_props)
            inter_prots[feature_name] = feature
            if ("protein_usable" not in inter_prots):
                inter_prots["protein_usable"] = succ
            else:
                inter_prots["protein_usable"] = np.logical_and(inter_prots["protein_usable"], succ)

    input_props["n_prots"] = len(inter_prots["seqs_str"])
    input_props["n_usable"] = np.sum(inter_prots["protein_usable"])

    input_props["feature_size"] = {feature_name: int(inter_prots[feature_name].shape[1]) for feature_name in
                                   feature_names}
    input_props["input_size"] = int(np.sum(list(input_props["feature_size"].values())))

    input_props.setdefault("feature_shape", {})
    input_props.setdefault("feature_size", {})
    for feature_name in feature_names:
        feature_shape = inter_prots[feature_name].shape[1:]
        input_props["feature_shape"][feature_name] = list(feature_shape)
        input_props["feature_size"][feature_name] = np.prod(feature_shape)
        print("using feature", feature_name, "with shape", feature_shape)

    input_props["input_dim"] = int(
        np.sum([input_props["feature_size"][feature_name] for feature_name in feature_names]))
