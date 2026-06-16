#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sat Jun  1 17:41:23 2024

@author: david
"""

import numpy as np
import tensorflow as tf
from tensorflow import keras
import tensorflow.keras.layers
from tensorflow.keras.models import Model
from tensorflow.keras import layers, losses
from tensorflow.keras.optimizers import Adam

import bp_utils

class Siam_model(Model):
    def __init__(self, siam_props):
        super(Siam_model, self).__init__()
        self._name = "siam"
        self.binary = siam_props["binary"]
        input_props = siam_props["input_props"]

        model_props = siam_props["model_props"]
        p_dropout = model_props["p_dropout"]
        n_layers = model_props["n_layers"]
        n_input = model_props["n_input"]
        #prot_shape = siam_props["prot_shape"]
        descending_exp = model_props["descending_exp"]
        n_output = model_props["n_output"]
        self.feature_names = input_props["feature_names"]
        self.feature_shape = input_props["feature_shape"]

        self.n_features = len(self.feature_names)
        
        #n_conv = model_props["n_conv"]
        #n_filters_out = model_props["n_filters_out"]
        self.convolutional = False

        self.shared_layer = tf.keras.Sequential([
            layers.Flatten(name="flatten"),
        ], name="shared_sequential")

        siam_layers = []
        #self.siam_layers.append(layers.InputLayer(input_shape=np.append(2, prot_shape)))

        for i_layer in range(n_layers):
            factor = (n_input - n_output) / (n_layers - 1) ** descending_exp
            n_perceptrons = int(np.ceil(factor * ((n_layers - 1 - i_layer) ** descending_exp) + n_output))
            if (i_layer != 0):
                siam_layers.append(layers.BatchNormalization(name="batch_normalization_" + str(i_layer)))
            siam_layers.append(layers.Dense(n_perceptrons, activation='relu', name="dense_" + str(i_layer)))
            siam_layers.append(layers.Dropout(p_dropout, name="dropout_" + str(i_layer), seed=0))

        siam_layers.append(layers.BatchNormalization(name="batch_normalization"))
        siam_layers.append(layers.Dense(1, name="dense"))
        #Todo activation function?

        if (self.binary):
            siam_layers.append(layers.Activation('sigmoid', name="activation"))
        
        self.siam_sequential = tf.keras.Sequential(siam_layers, name="siam_layers")
        self.siam_layers = siam_layers

    def call(self, proteins_feature_dict):
        #prot_repr_1 = np.concatenate([inputs[0].values], axis=1)
        #prot_repr_2 = np.concatenate([inputs[1].values], axis=1)
        #concat1 = np.concatenate([inputs.values])
        #encoded_a = self.shared_layer(inputs[:, 0])
        proteins_feature_list = [proteins_feature_dict[str(i)] for i in range(2 * self.n_features)]
        
        # proteins_feature_list contains the features of the two proteins, first the features of protein 0, then the features of protein 1
        p0 = [tf.cast(proteins_feature_list[i], tf.float32) for i in range(self.n_features)]
        p1 = [tf.cast(proteins_feature_list[i + self.n_features], tf.float32) for i in range(self.n_features)]
        

        p0_concat = tf.concat(p0, axis=2)
        p1_concat = tf.concat(p1, axis=2)

        p0_encoded = self.shared_layer(p0_concat)
        p1_encoded = self.shared_layer(p1_concat)
        
        concatenated = layers.Concatenate(name="concatination")([p0_encoded, p1_encoded])
        result = self.siam_sequential(concatenated)
        return result

    def build(self, proteins_features_list):
        # proteins_feature_list contains the features of the two proteins, first the features of protein 0, then the features of protein 1

        protein_input_shape = proteins_features_list[:self.n_features]
        print("protein_input_shape", protein_input_shape)
        if (self.convolutional):
            protein_concat_shape = bp_utils.concat_shapes(protein_input_shape, 2)
        else:
            protein_concat_shape = bp_utils.concat_shapes(protein_input_shape, 1)
        print("protein_concat_shape", protein_concat_shape)
        #tf.cast(protein_concat_shape, tf.float32)
        
        self.shared_layer.build(protein_concat_shape)
        shared_layer_output_shape = self.shared_layer.compute_output_shape(protein_concat_shape)
        
        print("shared_layer_output_shape", shared_layer_output_shape)
        concatenated_shape = bp_utils.concat_shapes([shared_layer_output_shape, shared_layer_output_shape], 1)
        print("concatenated_shape", concatenated_shape)
        self.siam_sequential.build(concatenated_shape)
        siam_layers_output_shape = self.siam_sequential.compute_output_shape(concatenated_shape)
        return siam_layers_output_shape


def create_model(siam_props):
    siam_props["model_name"] = "siam"
    model = Siam_model(siam_props)
    return model
