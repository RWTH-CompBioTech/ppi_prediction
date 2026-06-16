#!/usr/bin/env python3
"""
Preprocesses the loaded raw features from the cif files and extracts the features needed for the model.
"""

import os.path
from typing import Dict, List
import json

import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm

import bp_utils
import paths

from aaindex import aaindex1


def one_hot(seqs):
    """
    Preprocesses the sequences by one-hot encoding them.
    :param seqs: numpy array containing the sequences
    :return: one-hot encoded sequences
    """
    # one hot encode sequences
    #todo skip maybe for ip
    if(seqs.shape[-1] != 1 and False):
        print("### can only one-hot encode sequences with one dimension ###")
        print("shape of seqs", seqs.shape)
        print("skipping one-hot encoding")
        return seqs

    import tensorflow as tf
    output = np.empty(np.append(seqs.shape, bp_utils.N_KINDS_RESIDUES), dtype=int)
    for i in range(len(seqs)):
        output[i] = tf.keras.utils.to_categorical(seqs[i], num_classes=bp_utils.N_KINDS_RESIDUES)
    return output


# not tested
def shift_to_center(coords):
    """
    Shifts the coordinates to the center of the protein.
    :param coords: numpy array containing the coordinates
    :return: shifted coordinates
    """
    coords2 = np.swapaxes(coords, 1, 2)
    means = np.mean(coords2, axis=2)
    coords_corrected = coords2 - means[:, :, np.newaxis]
    return np.swapaxes(coords_corrected, 1, 2)


preprocessing_function_table = {"seqs": {"one_hot": one_hot}, "coords": {"shift_to_center": shift_to_center}}

# features that are sequences and need to be cut to the same length
sequenced_features = ["seqs", "coords", "plddts", "props"]  


def default_input_props() -> object:
    """
    Returns a dictionary with the default description of the features used by the model.
    """
    input_props = {}

    input_props["used_features"] = ["coords", "seqs", "plddts"]  # features used by the model
    input_props["preprocessing"] = {"seqs": "one_hot", 'coords': 'shift_to_center'}  # preprocessing of the features
    input_props["max_chain_len"] = 600
    input_props["min_chain_len"] = 16
    input_props["training_data_cap"] = 0  # 0 means no cap   #35000#39000 crash
    input_props["concatenate_features"] = False  # True if features are not concatenated
    input_props["features_without_normalization"] = ["seqs"]
    input_props["name_databank"] = "ad_all"
    # features that are not normalized, for example one-hot encoded sequences for categorical data

    # input_props["norm_means"] = None  # means for normalization for each used feature
    # input_props["norm_stds"] = None  # standard deviations for normalization for each used feature
    # -1 means no  normalization

    return input_props


def aaindex_input_props():
    input_props = default_input_props()
    input_props["used_features"] = ["coords", "plddts", "props"]
    input_props["feature_props"] = {"props": [
        "FAUJ880111", "FAUJ880112", "CHAM830107", "KRIW790101", "JANJ780103"]}#, "CHAM830108", "JOND750101"
    return input_props

def vae_input_props():
    input_props = default_input_props()
    input_props["used_features"] = ["coords", "seqs"]
    input_props["preprocessing"] = {"seqs": "one_hot", 'coords': 'shift_to_center'}
    return input_props


def trim_length_of_seqs(feature_dict, min_chain_len, max_chain_len, keep_order=False):
    """
    Cuts the length of the sequences in the feature_dict to the range [min_chain_len, max_chain_len].
    Modifies the feature_dict in place to save RAM.
    :param feature_dict: dictionary containing the features
    :param min_chain_len: minimal length of the sequences
    :param max_chain_len: maximal length of the sequences
    """
    # sort out proteins longer than input_props["max_chain_len"]
    lens = feature_dict["lens"]
    is_selection = np.where((lens < max_chain_len) & (lens >= min_chain_len))
    print("selected", len(is_selection[0]), "out of", len(feature_dict["seqs"]),
          "with a chain length in accepted range.")

    if(not keep_order):
        for key in feature_dict.keys():
            feature_dict[key] = feature_dict[key][is_selection]

    # reduce length of sequences
    for name in feature_dict.keys():
        if (name in sequenced_features):
            feature_dict[name] = feature_dict[name][:, :max_chain_len]
    
    if (keep_order):
        in_bounds = np.zeros(len(lens), dtype=bool)
        in_bounds[is_selection] = True
        return in_bounds

def limit_datapoints(feature_dict, limit):
    """
    Reduces the length of the feature_dict to the limit.
    Modifies the feature_dict in place to save RAM.
    
    :param feature_dict: dictionary containing the features
    :param limit: maximal length of the feature_dict
    """

    # length of the first feature because all features have the same length
    n_data = next(iter(feature_dict.values())).shape[0]
    if (n_data > limit):
        for feature_name in feature_dict.keys():
            feature_dict[feature_name] = feature_dict[feature_name][:limit]
            print("reduced length of", feature_name, "to", limit)


def preprocess_features(feature_dict, preprocessing):
    """
    Preprocesses the features in the feature_dict according to the input_props.
    Modifies the feature_dict in place to save RAM.
    
    :param preprocessing: dictionary defining the preprocessing steps for each feature
    :param feature_dict: dictionary containing the features
    """
    for preprocessed_feature in preprocessing.keys():
        assert (preprocessed_feature in feature_dict.keys()), (
                "Feature to preprocess " + preprocessed_feature + ("not found in feature_dict."))
        preprocessing_steps = preprocessing[preprocessed_feature]
        if (isinstance(preprocessing_steps, str)):
            preprocessing_steps = [preprocessing_steps]
        for preprocessing_step in preprocessing_steps:
            print("preprocessing", preprocessed_feature, "with", preprocessing_step)
            feature = feature_dict[preprocessed_feature]
            preprocessing_function = preprocessing_function_table[preprocessed_feature][preprocessing_step]
            feature_dict[preprocessed_feature] = preprocessing_function(feature)


def expand_dims_for_sequenced_features(feature_dict):
    """
    Expands the dimensions of the sequenced features in the feature_dict.
    Modifies the feature_dict in place to save RAM.
    
    :param feature_dict: dictionary containing the features
    """
    for name in feature_dict.keys():
        if (name in sequenced_features):
            feature_dict[name] = np.expand_dims(feature_dict[name], axis=2)


def concatenate_features(input_props, feature_dict):
    """
    Creates a 3-dimensional matrix of training points (first dimension)
    The training points are 2D matrices with the features for convolutional neural networks.
    
    Alternates feature_dict to save memory.
    
    :param input_props: dictionary defining the used features and their properties
    :param feature_dict: dictionary containing the features
    :return: 3-dimensional matrix (1D list of 2D training points)
    
    
    :Example:
    input_props = default_input_props()
    feature_dict = {"seqs": np.array([[1, 2, 3, 4], [5, 6, 7, 8]]), "coords": np.array([[1, 2, 3], [4, 5, 6]])}
    training_data = concatenate_features(input_props, feature_dict)
    part_train, part_test = split_data(training_data)
    """

    features_without_normalization = input_props["features_without_normalization"]
    #concatinate features depending on fit_props
    concatenate_features = input_props["concatenate_features"]
    if (concatenate_features):
        x_train = None
    else:
        x_train = {}
    norm_means = {}
    norm_stds = {}
    feature_size = {}

    for used_feature in input_props["used_features"]:
        assert (used_feature in feature_dict.keys()), "Feature " + used_feature + ' not found in feature_dict.'
        assert (used_feature in sequenced_features), "Feature " + used_feature + ('not found in sequenced_features. '
                                                                                  'Only sequenced features can be '
                                                                                  'concatenated for now.')
        feature = feature_dict[used_feature]
        feature_size[used_feature] = feature.shape[2]

        if (used_feature in features_without_normalization):
            norm_means[used_feature] = 0
            norm_stds[used_feature] = -1
            feature_normalized = feature
        else:
            print("normalizing " + used_feature)
            norm_mean = np.mean(feature)
            norm_std = np.std(feature)
            norm_means[used_feature] = norm_mean
            norm_stds[used_feature] = norm_std
            feature_normalized = (feature - norm_mean) / norm_std

        if (concatenate_features):
            if (x_train is not None):
                print("concatenating " + x_train.shape.__str__() + " with " + feature_normalized.shape.__str__())
                x_train = np.concatenate([x_train, feature_normalized], axis=2)
            else:
                x_train = feature_normalized
        else:
            x_train[used_feature] = feature_normalized

    if (not concatenate_features):
        x_train["lens"] = feature_dict["lens"]
        x_train["names"] = feature_dict["names"]

    input_props["norm_means"] = norm_means
    input_props["norm_stds"] = norm_stds
    input_props["feature_size"] = feature_size
    input_props["n_channels"] = int(np.sum(list(feature_size.values())))
    return x_train


"""norm_means[used_feature] = 0
norm_stds[used_feature] = -1
norm_means[used_feature] = [norm_mean]
norm_stds[used_feature] = [norm_std]
input_props["n_channels"] = int(np.sum(list(feature_size.values())))"""

def prepare_input(input_props):
    name_databank = input_props["name_databank"]
    dataset = bp_utils.load_or_reload_dict(
        None,
        "cif_features_" + name_databank,
        loc=paths.folder_preprocessed_data,
        reload=False)
    return prepare_input_from_dict(input_props, dataset)


def build_dependent_feature(feature, input_props, feature_dict):
    if (feature == "props"):
        print("building dependent feature", feature)
        feature_props = input_props["feature_props"]["props"]
        max_chain_len = input_props["max_chain_len"]
        n_props = len(feature_props)
        n_data = bp_utils.dict_len(feature_dict)
        props = np.zeros((n_data, max_chain_len, n_props), dtype=float)
        for i_prop in tqdm(range(len(feature_props))):
            prop = feature_props[i_prop]
            prop_dict_values = aaindex1[prop].values
            for i_data in range(n_data):
                seq = feature_dict["seqs_str"][i_data]
                if(len(seq) > max_chain_len):
                    seq = seq[:max_chain_len]
                for i_res, res in enumerate(seq):
                    try:
                        props[i_data, i_res, i_prop] = prop_dict_values[res]
                    except KeyError:
                        print(i_data, i_res, i_prop)
                        print(props.shape)
                        props[i_data, i_res, i_prop] = 0
                        print("residue", res, "not found in aaindex1")
                        print("prop", prop)
                        print("prop_dict", prop_dict_values)
                        raise ValueError
        return props
                
    else:
        raise ValueError("Feature " + feature + " not implemented.")
        
        


def add_dependent_features(input_props, feature_dict):
    """
    Adds features that are dependent on other features to the feature_dict.
    Modifies the feature_dict in place to save RAM.
    
    :param input_props: dictionary defining the used features and their properties
    :param feature_dict: dictionary containing the features
    """
    used_features = input_props["used_features"]
    for feature in used_features:
        if(feature not in feature_dict.keys()):
            feature_dict[feature] = build_dependent_feature(feature, input_props, feature_dict)


def prepare_input_from_dict(input_props, feature_dict, keep_order=False):
    """
    Applies feature preprocessing, normalization and creates a training set from raw datapoints
    
    Alternates feature_dict to save memory.
    
    :param input_props: dictionary defining the used features and their properties
    :param feature_dict: dictionary containing the features
    :param keep_order: if True, the size of the dataset is not reduced,
        an additional array containing the usable indices is returned
    :return: 3-dimensional matrix (1D list of 2D training points)
    
    :Example:
    input_props = default_input_props()
    feature_dict = {"seqs": np.array([[1, 2, 3, 4], [5, 6, 7, 8]]), "coords": np.array([[1, 2, 3], [4, 5, 6]])}
    training_data = concatenate_features(input_props, feature_dict)
    part_train, part_test = split_data(training_data)
    """
    
    add_dependent_features(input_props, feature_dict)
    
    data_length = [len(feature_dict[feature]) for feature in feature_dict.keys()]
    assert len(set(data_length)) == 1, "Datapoints of features have different lengths."

    in_bounds = trim_length_of_seqs(feature_dict, input_props["min_chain_len"], input_props["max_chain_len"], keep_order)

    if (not keep_order):
        # cut away data if memory is limited
        cap = input_props["training_data_cap"]
        if (cap > 0):
            limit_datapoints(feature_dict, cap)
            print("reduced length to ", input_props["training_data_cap"])

    # preprocess features
    preprocess_features(feature_dict, input_props["preprocessing"])

    # expand dimensions for sequenced features
    for name in feature_dict.keys():
        if (name in sequenced_features):
            print("expanding dimensions for", name)
            print(feature_dict[name].shape)
            if (len(feature_dict[name].shape) == 2):
                feature_dict[name] = np.expand_dims(feature_dict[name], axis=2)
            print(feature_dict[name].shape)
            assert len(feature_dict[name].shape) == 3, "Feature " + name + " has wrong dimensions."

    data_len = next(iter(feature_dict.values())).shape[0]
    input_props["size_dataset"] = data_len

    #combine available features and their size
    x_train = concatenate_features(input_props, feature_dict)
    
    if (keep_order):
        assert bp_utils.dict_len(feature_dict) == in_bounds.shape[0] == bp_utils.dict_len(x_train), (
            "feature_dict and in_bounds have different lengths.")
        return x_train, in_bounds
    else:
        return x_train


def plot_lens(input_props, feature_dict):
    lens = feature_dict["lens"]
    fig, ax = plt.subplots()
    ax.hist(lens, bins=100)
    ax.set_title("Chain length distribution")
    ax.set_xlabel("Chain length")
    ax.set_ylabel("Frequency")
    ax.grid()
    plt.show()


def plot_protein_centers(input_props, feature_dict):
    coords = feature_dict["coords"]
    fig, ax = plt.subplots(1, 1)
    means = np.mean(np.swapaxes(coords, 1, 2), axis=2)
    means = np.swapaxes(means, 0, 1)
    for i in range(1):
        axes = [ax]
        axes[i].hist(means[i], bins=20)
        axes[i].set_title("Center coordinate " + str(i))
        axes[i].set_xlabel("Coordinate")
        axes[i].set_ylabel("Frequency")
        axes[i].grid()
    fig.set_size_inches(15, 2)

    plt.show()


def plot_data(input_props, feature_dict):
    plot_lens(input_props, feature_dict)
    plot_protein_centers(input_props, feature_dict)


def load_dataset(input_props):
    name_databank = input_props["name_databank"]
    dataset_subfolder_name = "training_data_" + name_databank
    dataset_subfolder = paths.folder_preprocessed_data + dataset_subfolder_name
    input_props_file_name = "training_data_" + name_databank
    loaded_input_props = bp_utils.load_dict(dataset_subfolder, input_props_file_name)
    
    if (loaded_input_props is None):
        print("No preprocessed data found in " + dataset_subfolder)
        reload = True
    else:
        reload = False
        for key in input_props.keys():
            if (input_props[key] != loaded_input_props[key]):
                reload = True
                print("input_props not matching input_props of preprocessed data with key", key)
                print("input_props", json.dumps(input_props, indent=4))
                print("loaded_input_props", json.dumps(loaded_input_props, indent=4))
                print("reloading data.")
                break
                
        if(not reload):
            print("input_props match input_props of preprocessed data.")
    
    #todo
    #reload = True
    
    training_data, loaded_input_props = bp_utils.load_or_reload_dict(
        lambda **kwargs: prepare_input(input_props),
        "training_data_" + name_databank,
        subfolder=dataset_subfolder_name,
        loc=paths.folder_preprocessed_data,
        info_dict=input_props,
        load_info_dict=True,
        reload=reload)
    input_props["dataset_location"] = paths.folder_preprocessed_data + dataset_subfolder
    
    # check if input_props match the loaded input_props
    
    input_props.update(loaded_input_props)


    
    return training_data


if __name__ == '__main__':
    #input_props = aaindex_input_props()
    input_props = default_input_props()
    feature_dict = load_dataset(input_props)
    plot_data(input_props, feature_dict)
    print("done")
