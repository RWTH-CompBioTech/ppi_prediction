from pickle import encode_long

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, losses, Input
from tensorflow.keras.models import Model
import numpy as np
from tensorflow.python.distribute.combinations import tf_function

import bp_utils


#vae: 


class Sampling(layers.Layer):
    """Uses (z_mean, z_log_var) to sample z, the vector encoding a digit."""

    @tf_function
    def call(self, inputs):
        """
        :param inputs: list of two tensors (z_mean, z_log_var)
        :return: sampled tensor
        """
        z_mean, z_log_var = inputs
        batch = tf.shape(z_mean)[0]
        dim = tf.shape(z_mean)[1]
        epsilon = tf.random.normal(shape=(batch, dim))
        return z_mean + tf.exp(0.5 * z_log_var) * epsilon


class AE_Conv(Model):
    def __init__(self, fit_props):
        super(AE_Conv, self).__init__()
        self._name = "AE_Conv"

        model_props = fit_props["model_props"]
        input_props = fit_props["input_props"]
        self.feature_names = input_props["used_features"]
        self.feature_size = input_props["feature_size"]
        self.feature_size_list = [self.feature_size[feature] for feature in self.feature_names]
        self.output_names = [input_prop for input_prop in input_props["used_features"]]
        self.final_act = model_props["final_act"]
        self.input_dict_shape = input_props["input_dict_shape"]
        self.input_tensor_shape = input_props["input_tensor_shape"]

        self.variational = model_props.setdefault("variational", False)

        
        #for feature in self.features_without_normalization: # without normalization???????
        #    if (feature in self.feature_names):
        #        self.input_normalizations[feature] = layers.Normalization()
        
        self.encode_layers = []
        for i_cutback in range(model_props["conv_n_cutbacks"]):
            for i_conv in range(model_props["conv_n_convolutions_per_stage"]):
                AE_depth = i_cutback
                if (i_conv == model_props["conv_n_convolutions_per_stage"] - 1):
                    stride = 2
                else:
                    stride = 1
                n_filters = model_props["conv_n_filters"] + AE_depth * model_props["conv_filter_increase_after_cutback"]
                n_filters = int(n_filters * model_props["complexity"] / 10)
                s_kernel = model_props["conv_s_kernel"] + AE_depth * model_props["conv_kernel_increase_after_cutback"]
                if (AE_depth == 0):
                    n_filters = int(n_filters * model_props["conv_first_stage_filter_multiplier"])
                print("n_filters: ", n_filters)
                self.encode_layers += [layers.BatchNormalization()]
                self.encode_layers += [layers.Conv1D(n_filters,
                                                     s_kernel,
                                                     stride, activation='relu', padding='same')]
        self.encode_layers += [layers.BatchNormalization()]
        self.encode_layers += [layers.Conv1D(model_props["latent_depth"], 3, 1, padding='same')]
        self.encode_layers += [layers.Flatten(name="encoder_flatten")]

        if (self.variational):
            self.sampling = Sampling()

        self.decode_layers = []
        if (self.variational):
            # Double the latent depth, because we split it in half for mu and log_var and
            # combined it into a single tensor
            #self.decode_layers += [layers.InputLayer(input_shape=(model_props["latent_dim"]//2), name="vae_decoder_input")]
            self.decode_layers += [layers.Reshape(target_shape=(model_props["latent_w"],
                                                                model_props["latent_depth"] // 2),
                                                  name="vae_decoder_reshape_to_conv")]
            #s_kernel = model_props["conv_s_kernel"] + (model_props["conv_n_cutbacks"] - 1) * model_props["conv_kernel_increase_after_cutback"]
            #self.decode_layers += [layers.Conv1DTranspose(model_props["latent_depth"], s_kernel, 2, padding='same', activation='relu')]
            #self.decode_layers += [layers.BatchNormalization()]
        else:
            #self.decode_layers += [layers.InputLayer(input_shape=(model_props["latent_dim"],))]
            self.decode_layers += [layers.Reshape(target_shape=(model_props["latent_w"],
                                                                model_props["latent_depth"]),
                                                  name="decoder_reshape_to_conv")]

        for i_cutback in range(model_props["conv_n_cutbacks"]):
            for i_conv in range(model_props["conv_n_convolutions_per_stage"]):
                AE_depth = model_props["conv_n_cutbacks"] - 1 - i_cutback
                if (i_conv == 0):
                    stride = 2
                else:
                    stride = 1
                n_filters = model_props["conv_n_filters"] + AE_depth * model_props["conv_filter_increase_after_cutback"]
                n_filters = int(n_filters * model_props["complexity"] / 10)
                s_kernel = model_props["conv_s_kernel"] + AE_depth * model_props["conv_kernel_increase_after_cutback"]
                if (AE_depth == 0):
                    n_filters = int(n_filters * model_props["conv_first_stage_filter_multiplier"])
                print("n_filters: ", n_filters)
                self.decode_layers += [layers.BatchNormalization()]
                self.decode_layers += [
                    layers.Conv1DTranspose(n_filters, kernel_size=s_kernel, strides=stride, padding='same',
                                           activation='relu')]
        self.decode_layers += [layers.Conv1D(filters=input_props["n_channels"], kernel_size=1, strides=1)]

        self.activations = {}
        for output_name, activation in self.final_act.items():
            if (output_name in self.output_names):
                self.activations[output_name] = layers.Activation(activation)

        #self.loss_tracker = keras.metrics.Mean(name="loss")
        if (self.variational):
            self.reconstruction_loss_tracker = keras.metrics.Mean(name="reconstruction_loss")
            self.kl_loss_tracker = keras.metrics.Mean(name="kl_loss")
            
        self.encoder = tf.keras.Sequential(self.encode_layers)
        self.decoder = tf.keras.Sequential(self.decode_layers)

    def encode_from_tensor(self, x):
        return self.encoder(x)

    def encode(self, x):
        y = x # .copy()
        #for feature in self.input_normalizations:
        #    y[feature] = self.input_normalizations[feature](x[feature])

        #concatinate x
        y = [tf.cast(y[feature_name], tf.float32) for feature_name in self.feature_names]
        
        
        y = tf.concat(y, axis=2)

        #layers.InputLayer(input_shape=(MAX_CHAIN_LEN, n_channels),),
        #tf.keras.layers.Reshape(target_shape=(4000,)),
        return self.encode_from_tensor(y)

    def decode(self, encoded):
        x = self.decoder(encoded)

        x = tf.split(x, num_or_size_splits=self.feature_size_list, axis=2)

        output_dict = dict(zip(self.output_names, x))

        for output_name, activation in self.activations.items():
            output_dict[output_name] = activation(output_dict[output_name])

        return output_dict

    def decode_to_tensor(self, x):
        return self.decoder(x)

    def call_training(self, x, **kwargs):
        encoded = self.encode(x)

        if (self.variational):
            # Split the encoder output into mu and log_var,
            # split on last axis because to make mu/log_var depend on specivic sequence position
            z_mean, z_log_var = tf.split(encoded, num_or_size_splits=2, axis=-1)
            z = self.sampling((z_mean, z_log_var))
            decoded = self.decode(z)
            return decoded, z_mean, z_log_var
        else:
            decoded = self.decode(encoded)
            return decoded

    def call(self, x):
        if (self.variational):
            decoded, _, _ = self.call_training(x)
            return decoded
        else:
            return self.call_training(x)
    
    # def build(self, input_shape):
    #     #     print("input_shape: ", input_shape)
    #     self.encoder.build(input_shape)
    #     encoder_output_shape = self.encoder.compute_output_shape(input_shape)
    #     self.decoder.build(encoder_output_shape)


"""    def build_graph(self):
        assert not self.variational, "Only variational models can build a graph for now"
        x = tf.keras.layers.Input(self.input_tensor_shape)
        y = self.decode_to_tensor(self.encode_from_tensor(x))
        return tf.keras.Model(inputs=x, outputs=y)"""

"""@property
    def metrics(self):
        if (self.variational):
            return [self.loss_tracker, self.reconstruction_loss_tracker, self.kl_loss_tracker]
        else:
            return [self.loss_tracker]
        
    


    def train_step(self, data):
        if len(data) == 3:
            x, y, sample_weight = data
        else:
            #raise ValueError("Data must be a tuple of three elements: (x, y, sample_weight).")
            sample_weight = None
            x, y = data
        # Run forward pass.
        with tf.GradientTape() as tape:
            if (not self.variational):
                y_pred = self(x, training=True)
                loss = self.compute_loss(x, y, y_pred, sample_weight)
            else:
                #encoded = self.encode(x)
                #z, z_mean, z_log_var = encoded
                y_pred, z_mean, z_log_var = self.call_training(x, training=True)
                print("y_pred shape: ", str([value.shape for value in y_pred.values()]))
                print(" y shape: ", str([value.shape for value in y.values()]))
                reconstruction_loss = self.compute_loss(x, y, y_pred, sample_weight)
                kl_loss = -0.5 * (1 + z_log_var - tf.square(z_mean) - tf.exp(z_log_var))
                kl_loss = tf.reduce_mean(tf.reduce_sum(kl_loss, axis=1))
                loss = reconstruction_loss + kl_loss
                
        
        self._validate_target_and_loss(y, loss)
        # Run backwards pass.
        self.optimizer.minimize(loss, self.trainable_variables, tape=tape)
        
        self.loss_tracker.update_state(loss)
        if (self.variational):
            self.reconstruction_loss_tracker.update_state(reconstruction_loss)
            self.kl_loss_tracker.update_state(kl_loss)
            
        if (self.variational):
            return {"loss": self.loss_tracker.result(),
                    "reconstruction_loss": self.reconstruction_loss_tracker.result(),
                    "kl_loss": self.kl_loss_tracker.result()}
        else:
            return {"loss": self.loss_tracker.result()}

    def summary_from_shape(self, input_shape):
        x = Input(shape=input_shape)
        model = Model(inputs=[x], outputs=self.call(x))
        return model.summary()"""


class DummyModel(Model):
    def __init__(self, fit_props):
        super(DummyModel, self).__init__()
        self._name = "DummyModel"

        model_props = fit_props["model_props"]
        input_props = fit_props["input_props"]

        self.used_features = input_props["used_features"]

        #self.encode_layers = []
        #self.encode_layers = [layers.BatchNormalization()]

        # self.decode_layers = []
        self.encode_layer1 = layers.Dense(100, activation='relu', name="en1")
        self.encode_layer2 = layers.Dense(100, activation='relu', name="en1")
        self.encode_layer3 = layers.Dense(100, activation='relu', name="en1")

        self.decode_layer1 = layers.Dense(input_props["feature_size"][input_props["used_features"][0]],
                                          activation='relu', name="de1")
        self.decode_layer2 = layers.Dense(input_props["feature_size"][input_props["used_features"][1]],
                                          activation='relu', name="de1")
        self.decode_layer3 = layers.Dense(input_props["feature_size"][input_props["used_features"][2]],
                                          activation='relu', name="de1")

    @tf_function
    def encode(self, x):
        y1 = self.encode_layer1(x[self.used_features[0]])
        y2 = self.encode_layer2(x[self.used_features[1]])
        y3 = self.encode_layer3(x[self.used_features[2]])
        return tf.concat([y1, y2, y3], axis=1)

    @tf_function
    def decode(self, encoded):
        y1, y2, y3 = tf.split(encoded, num_or_size_splits=3, axis=1)
        return {self.used_features[0]: self.decode_layer1(y1),
                self.used_features[1]: self.decode_layer2(y2),
                self.used_features[2]: self.decode_layer3(y3)}

    @tf_function
    def call(self, x):
        """
        x = input.copy()
        x[self.used_features[0]] = self.decode_layer1(self.encode_layer1(x[self.used_features[0]]))
        x[self.used_features[1]] = self.decode_layer2(self.encode_layer2(x[self.used_features[1]]))
        x[self.used_features[2]] = self.decode_layer3(self.encode_layer3(x[self.used_features[2]]))
        """
        encoded = self.encode(x)
        return self.decode(encoded)


class DummyModel2(Model):
    def __init__(self, fit_props):
        super(DummyModel2, self).__init__()
        self._name = "DummyModel2"

        model_props = fit_props["model_props"]
        input_props = fit_props["input_props"]

        self.used_features = input_props["used_features"]

        #self.encode_layers = []
        #self.encode_layers = [layers.BatchNormalization()]

        # self.decode_layers = []
        self.encode_layer1 = layers.Dense(100, activation='relu', name="en1")
        self.encode_layer2 = layers.Dense(100, activation='relu', name="en1")
        self.encode_layer3 = layers.Dense(100, activation='relu', name="en1")

        self.decode_layer1 = layers.Dense(input_props["feature_size"][input_props["used_features"][0]],
                                          activation='relu', name="de1")
        self.decode_layer2 = layers.Dense(input_props["feature_size"][input_props["used_features"][1]],
                                          activation='relu', name="de1")
        self.decode_layer3 = layers.Dense(input_props["feature_size"][input_props["used_features"][2]],
                                          activation='relu', name="de1")

    @tf_function
    def encode(self, x):
        y1 = self.encode_layer1(x[0])
        y2 = self.encode_layer2(x[1])
        y3 = self.encode_layer3(x[2])
        return tf.concat([y1, y2, y3], axis=1)

    @tf_function
    def decode(self, encoded):
        y1, y2, y3 = tf.split(encoded, num_or_size_splits=3, axis=1)
        return [self.decode_layer1(y1),
                self.decode_layer2(y2),
                self.decode_layer3(y3)]

    @tf_function
    def call(self, x):
        """
        x = input.copy()
        x[self.used_features[0]] = self.decode_layer1(self.encode_layer1(x[self.used_features[0]]))
        x[self.used_features[1]] = self.decode_layer2(self.encode_layer2(x[self.used_features[1]]))
        x[self.used_features[2]] = self.decode_layer3(self.encode_layer3(x[self.used_features[2]]))
        """
        encoded = self.encode(x)
        return self.decode(encoded)


class DummyModel3(Model):
    def __init__(self, fit_props):
        super(DummyModel3, self).__init__()
        self._name = "DummyModel3"

        model_props = fit_props["model_props"]
        input_props = fit_props["input_props"]

        self.used_features = input_props["used_features"]


        self.encoder = tf.keras.Sequential([layers.Dense(100, activation='relu', name="en1")])
        self.decoder = tf.keras.Sequential([layers.Dense(input_props["feature_size"][input_props["used_features"][0]],
                                                         activation='relu', name="de1")])



    def encode(self, x):
        return self.encoder(x)

    def decode(self, x):
        return self.decoder(x)

    def call(self, x):
        decoded = self.decoder(self.encoder(x))
        return decoded


def create_model(fit_props):
    model = None
    if (fit_props["model_name"] == "AE_Conv"):
        model = AE_Conv(fit_props)
    elif (fit_props["model_name"] == "DummyModel"):
        model = DummyModel(fit_props)
    elif (fit_props["model_name"] == "DummyModel2"):
        model = DummyModel2(fit_props)
    elif (fit_props["model_name"] == "DummyModel3"):
        model = DummyModel3(fit_props)
    elif (fit_props["model_name"] == "DummyModel4"):
        model = tf.keras.Sequential([
            layers.Flatten(),
            layers.Dense(100, activation='relu'),
            layers.Dense(3 * 600, activation='relu'),
            layers.Reshape((600, 3)),
        ])

    return model
