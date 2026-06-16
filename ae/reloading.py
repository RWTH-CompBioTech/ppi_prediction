import paths
import json
import os
import tensorflow as tf

import importlib.util
import sys


# This script is used to load a model from a given save folder created by the "fit" script.
# The model is created by importing the "models.py" file from the save folder and
# instantiating the model with the saved fit_props.
#
# This allows to create models more flexibly from the original code
# without having to deal with tensorflow's model saving/loading.



def import_model_by_path(module_path):
    """
    import a "models.py" file from a given path.
    The working directory is temporarily changed to the module_path.
    
    :param module_path: path to the "models.py" file
    :return: imported module
    """
    print('Original working directory:', os.getcwd())
    original_path = os.getcwd()
    os.chdir(module_path)
    print('Updated working directory:', os.getcwd())
    import models as imported_model
    print('Imported model:', imported_model, imported_model.__file__)
    os.chdir(original_path)
    return imported_model

def import_model_by_path2(module_path):
    #spec = importlib.util.spec_from_file_location("models.py", module_path)
    #module = importlib.util.module_from_spec(spec)
    #sys.modules["models"] = module
    #spec.loader.exec_module(module)
    #print('Imported model:', module, module.__file__)

    #spec = importlib.util.spec_from_file_location("models", module_path + "models.py")
    #module = importlib.util.module_from_spec(spec)
    
    module = importlib.machinery.SourceFileLoader("models", module_path + "models.py").load_module()
    return module

def recreate_model(save_folder):
    """
    Load model and fit_props from path_model.
    The model object is created by the imported model from the path_model.
    """
    import tensorflow as tf
    f = open(save_folder + 'fit_props.json')
    fit_props = json.load(f)
    f.close()
    model_file = save_folder + "models.py"
    print("importing old ae_model from " + model_file)
    imported_model = import_model_by_path2(save_folder)
    recreated_model = imported_model.create_model(fit_props)
    return recreated_model, fit_props


# not working anymore, lastest checkpoint is never found
# def load_lastest_checkpoint(model, save_folder):
#     """
#     Load the latest checkpoint from a given save_folder.
#     """
#     print("loading latest checkpoint from " + save_folder)
#     path_checkpoints = save_folder + paths.foldername_checkpoints + "/"
#     latest = tf.train.latest_checkpoint(path_checkpoints)
#     if (latest is None):
#         raise Exception("No checkpoint found in " + path_checkpoints)
#     print("loading latest checkpoint from " + latest)
#     model.load_weights(latest)


if __name__ == "__main__":
    #fit_props, model = bsp_util.loadLastModel()
    save_folder_name = "..."
    save_folder = save_folder_name#paths.folder_results_ae + 
    model, fit_props = recreate_model(save_folder)
    path = "..."
    ckpt_name = "best-30-0.0003.weights.h5"
    model.load_weights(path + ckpt_name)
    
    
    
    #load_lastest_checkpoint(model, save_folder)
