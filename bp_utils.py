#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""

@author: david
"""
import os
import numpy as np
import json
import importlib
import time
import glob
import json
from tqdm import tqdm

import paths

N_DIM = 3
N_KINDS_RESIDUES = 22


path_datacache = paths.folder_datacache

aai_names = {
    "cpos": "FAUJ880111",
    "cneg": "FAUJ880112",
    "ctrans": "CHAM830107",
    "interact": "KRIW790101",  # Local interactions as structure determinant for globular proteins
    "donors": "FAUJ880109",  # "Number of hydrogen bond donors"
    "hydrophob": "PRAM900101",  # Hydrophobicity
}

aai_codes = dict(zip(aai_names.values(), aai_names.keys()))

database_names = {
    "sdb": "StringDB",
    "rcsb": "RCSB",
    "afdb": "AlphaFold Database",
    "dip": "DIP"
}


def load_or_reload(array_names, recreate_function, **kwargs):
    """
    Cache the output of a time-consuming function that returns one or multiple arrays.
    When the function is called again, the cached data is loaded instead of recomputing the data.
    It saves the arrays with numpy, each one saved individually using [array_name] depending on the given data.
    It behaves like a cache if a python script has to run multiple times.
    If array_names is just a single name string, it expects recreate function to return just one array and just saves one.
    If array_names is a tuple of strings and recreate_function returns a tuple of arrays,
    It saves one file for every tuple element.
    Data is stored in a subfolder called datacache/ by default.
    
    Parameters
    ----------
    array_names : str or tuple of str
        name of the array(s) to save and load
    recreate_function : function
        function that creates the data to save, should return a tuple of arrays if array_names is a tuple
    **kwargs : dict
        subfolder : str, optional
            subfolder in path_preprocessed_data, default is ""
        location : str, optional
            path to save the data, default is "datacache/"
        reload : bool, optional
            force reload, default is False
        prefix : str, optional
            prefix for the filename, default is "part"

    """
    subfolder = kwargs.setdefault("subfolder", "")
    location = kwargs.setdefault("location", path_datacache)
    if (subfolder != ""):
        location = location + subfolder + "/"
    reload = kwargs.setdefault("reload", False)
    filename_prefix = kwargs.setdefault('prefix', 'part') + '_'
    if (reload):
        print("force reloading", array_names)
    locals_dict = globals()
    if (isinstance(array_names, str)):
        file_path = location + filename_prefix + array_names + ".npz"
        if (not reload):
            if (array_names in locals_dict):
                print(array_names + " in locals, skip reload")
                return locals_dict[array_names]
            if (os.path.isfile(file_path) and os.access(file_path, os.R_OK)):
                print("loading single file for ", array_names)
                loaded = np.load(file_path, allow_pickle=True)
                key0 = list(loaded.keys())[0]
                return loaded[key0]
        if (reload):
            print("Recreating", array_names)
        else:
            print(file_path + " does not exist, recreating.")
        data = recreate_function(**kwargs)
        if (not os.path.exists(location)):
            print("directory does not exist, create directory")
            os.makedirs(location, exist_ok=True)
        np.savez_compressed(file_path, data)
    else:  # multiple names an arrays
        if (not reload):
            if (set(array_names).issubset(locals_dict)):
                print(str(array_names) + " in locals, skip reload")
                return [locals_dict[array_name] for array_name in array_names]
            files_complete = True
            for array_name in array_names:
                file_path = location + filename_prefix + array_name + ".npz"
                if (not os.path.isfile(file_path) or not os.access(file_path, os.R_OK)):
                    files_complete = False
                    break
            if (files_complete):
                arrays = []
                print("loading multiple files for ", array_names)
                for array_name in array_names:
                    file_path = location + filename_prefix + array_name + ".npz"
                    loaded = np.load(file_path, allow_pickle=True)
                    key0 = list(loaded.keys())[0]
                    arrays += [loaded[key0]]  #'arr_0'
                return arrays
        if (reload):
            print("Recreating", array_names)
        else:
            file_path = location + filename_prefix + array_name + ".npz"
            print(file_path + " does not exist, recreating.")
        data = recreate_function(**kwargs)
        if (len(data) != len(array_names)):
            raise ValueError("data and array_names have different lengths")
        if (not os.path.exists(location) and len(location) != 0):
            print(location + " folder does not exist, creating")
            os.makedirs(location, exist_ok=True)
        i_data = 0
        for array_name in array_names:
            file_path = location + filename_prefix + array_name + ".npz"
            np.savez_compressed(file_path, data[i_data])
            i_data += 1
    return data


def load_or_reload_to_dict(array_names, recreate_function, **kwargs):
    """
    Cache the output of a time-consuming function that returns one or multiple arrays.
    Similar to load_or_reload, but returns a dictionary with the array names as keys.
    v1.0 240418 dict version
    #v1.3 240708 better documentation
    """
    # 
    assert (not isinstance(array_names, str))
    a = load_or_reload(array_names, recreate_function, **kwargs)
    dictionary = dict(zip(array_names, a))
    return dictionary


def load_or_reload_dict(recreation_source, name='', log=True, **kwargs):
    """
    Cache the output of a time-consuming function that returns a dictionary.
    Similar to load_or_reload, but expects a dictionary as output and saves the dictionary in one file per key.
    It behaves like a cache if a python script has to run multiple times.
    Data is stored in a subfolder called datacache/ by default.
    If the same dictionary still exists in global variables, it is not reloaded but returned.
    Can also save an existing dictionary in a similar way to files if recreation_source is a dictionary or
    load an existing dictionary from files if recreation_source is None.
    
    Parameters
    ----------
    recreation_source : function, dict or None
        function that creates the data to save, must return a dictionary of arrays or
        a dictionary of arrays to save an existing dictionary or
        None if the dictionary is already exists in the specified location or in the global variables
    name : str, optional
        name of the dictionary, as default the name of the "recreation_source" is used
    log : bool, optional
        print log messages, default is True
    **kwargs : dict
        location : str, optional
            path to save the data, default is "datacache/"
        subfolder : str, optional
            subfolder in the location, default is ""
        reload : bool, optional
            force recompute the function and save its output, default is False
        folder_as_name : bool, optional
            use the name as a folder name, default is False
        info_dict : dict, optional
            dictionary to save as a json file, saved as "name".json in the same location
    
    Returns
    -------
    array-dictionary
        dictionary with the arrays
    array-dictionary, dictionary
        dictionary with the arrays and the info_dict if it was given or loaded

    """
    if (name == ''):
        name: str = kwargs.setdefault("name", recreation_source.__name__ + "_key")
    subfolder: str = kwargs.setdefault("subfolder", "")
    location: str = kwargs.setdefault("loc", "datacache/")
    info_dict: dict = kwargs.setdefault("info_dict", None)
    print(location, kwargs['loc'])
    folder_as_name: bool = kwargs.setdefault("folder_as_name", False)
    if (subfolder != ""):
        location = location + subfolder + "/"
    if (folder_as_name):
        location = location + name + "/"
        name = "part"
    reload: bool = kwargs.setdefault("reload", False)
    if (recreation_source is not None and not callable(recreation_source)):  # just save the dictionary
        reload = True

    def get_keys_from_files():
        wildcard = location + name + "_*.npz"
        found_files = glob.glob(wildcard)
        if (found_files == []):
            if (log):
                print("no files found in " + wildcard)
            return None
        keys_from_files = [key.split('/')[-1].split(name)[-1].strip('_').split(".")[0] for key in found_files]
        return keys_from_files

    def save_to_files(dict_to_save, prefix):
        for key in dict_to_save.keys():
            file_path_key = location + prefix + '_' + key + ".npz"
            np.savez_compressed(file_path_key, dict_to_save[key])

    def load_from_files(keys_from_files2):
        output_dict = {}
        for key in keys_from_files2:
            file_path = location + name + '_' + key + ".npz"
            print("loading from ", file_path)
            loaded = np.load(file_path, allow_pickle=True)
            key0 = list(loaded.keys())[0]
            output_dict[key] = loaded[key0]
        return output_dict

    if (not reload):
        keys_from_files = get_keys_from_files()
        if (keys_from_files is not None):
            if (name in globals()):
                if (log):
                    print(name + " in globals, skip reload")
                return globals()[name]
            else:
                if (log):
                    print(name + " not in globals")
            if (log):
                print("loading dictionary from files")
            loaded_dict = load_from_files(keys_from_files)

            dict_path = location + name + ".json"
            if (log):
                print("loading dictionary from files: ", dict_path)
            if (os.path.exists(dict_path)):
                with open(dict_path, 'r') as f:
                    import json
                    info_dict = json.load(f)
                if (log):
                    print("loaded info_dict from ", dict_path)
                return loaded_dict, info_dict
            else:
                if (log):
                    print("no info_dict found at ", dict_path)
                return loaded_dict
    elif (log):
        print("force reloading dictionary")

    if (recreation_source is None):
        raise ValueError("no recreate function given")
    else:
        if (isinstance(recreation_source, dict)):
            dictionary = recreation_source
        else:
            if (log):
                print("recreating dictionary inside load_or_reload...")
            dictionary = recreation_source(**kwargs)
        if (not os.path.exists(location) and len(location) != 0):
            if (log):
                print(location + " folder does not exist, creating")
            os.makedirs(location, exist_ok=True)
        if (log):
            print("recreating dictionary...")
        save_to_files(dictionary, name)
        if (info_dict is not None):
            import json
            with open(location + name + ".json", 'w') as f:
                json.dump(info_dict, f, indent=4)
            if (log):
                print("saved info_dict to ", location + name + ".json and returned it")
            return dictionary, info_dict
        else:
            if (log):
                print("recreated dictionary and returned it")
            return dictionary
    return None


def on_cluster():
    import socket
    return socket.gethostname() != 'helios'


def test(**kwargs):
    return np.array([1, 2, 3, 4, 5]), np.array([3, 4, 5, 6])


def test2(**kwargs):
    return np.array([1, 2, 3, 4, 5])


def dict_test(**kwargs):
    return {'a': np.array([1, 2, 3, 4, 5]), 'b': np.array([3, 4, 5, 6])}


# loop timing prediction
def time_to_string(pred):
    """
    Convert seconds to a string in the format "h:mm:ss" for runtime prediction.
    """
    return str(int((pred // 60) // 60)) + ":" + str(int((pred // 60) % 60)) + ":" + str(int(pred % 60))


def loop(i_cif_paths, n_cif_paths, seqs):
    starttime = time.time()
    if (i_cif_paths % 100 == 0):
        delta = time.time() - starttime
        pred = n_cif_paths * (delta / (i_cif_paths + 1)) - delta
        print("### at", i_cif_paths, "of", n_cif_paths, " elapsed=" +
              str(int(delta)) + " seqs=", len(seqs), " pred.:", time_to_string(pred))


def count_trainable_params(model):
    return int(np.sum([np.prod(v.shape) for v in model.trainable_variables]))


def main():
    # test
    #print(load_or_reload(('a', 'b'), test))

    #print(load_or_reload('c', test2))
    dict_test_output = load_or_reload_dict(dict_test)
    print(dict_test_output)


def save_dict(dictionary, path, name):
    """
    Save a dictionary to a json file. Extended to save numpy integers as integers.
    
    Parameters
    ----------
    dictionary : dict
        dictionary to save
    path : str
        path to save the file
    name : str
        name of the file
    """

    class NpEncoder(json.JSONEncoder):
        def default(self, obj):
            if isinstance(obj, np.integer):
                return int(obj)
            return super(NpEncoder, self).default(obj)

    with open(path + '/' + name + '.json', 'w') as fp:
        json.dump(dictionary, fp, cls=NpEncoder, indent=4)


def load_dict(path, name):
    """
    Load a dictionary from a json file. Extended to load numpy integers as integers.
    
    Parameters
    ----------
    path : str
        path to the file
    name : str
        name of the file, without the .json extension
        
    Returns
    -------
    dict
    """

    class NpEncoder(json.JSONEncoder):
        def default(self, obj):
            if isinstance(obj, np.integer):
                return int(obj)
            return super(NpEncoder, self).default(obj)

    filepath = path + '/' + name + '.json'
    if (not os.path.exists(filepath)):
        return None
    f = open(filepath)
    loaded_dict = json.load(f)  #, cls=NpEncoder)
    f.close()
    return loaded_dict


def predict_step_by_step(x, funct, batchsize):
    """
    Predict step by step in batches.
    
    Parameters
    ----------
    :param x: complete input data to predict, can be a dictionary of arrays or a single array
    :param funct: function to predict the data like model.predict(...)
    :param batchsize: size of the batch
    :return: predicted data
    """
    print("predicting step by step")
    if (type(x) is dict):
        n_data = dict_len(x)
    else:
        n_data = len(x)

    for i in tqdm(range(0, n_data, batchsize)):
        end = min(i + batchsize, n_data)

        if (type(x) is dict):
            batch = {}
            for key in x.keys():
                batch[key] = x[key][i:end]
        else:
            batch = x[i:end]
        predicted_batch = funct(batch)
        if (i == 0):
            y_pred = predicted_batch
        else:
            y_pred = np.append(y_pred, predicted_batch, axis=0)
    y_pred = np.array(y_pred)
    assert (y_pred.shape[0] == n_data), str(y_pred.shape[0]) + "!=" + str(n_data)
    return y_pred


def index_of(element, search_table):
    """
    Find the index of an element in a search table.
    -1 if not found or multiple found.

    Parameters
    ----------
    element : any
        element to search
    search_table : np.array
        array to search in
    
    Returns
    -------
    int
        index of the element in the search table, -1 if not found or multiple found
    """
    ids = np.where(search_table == element)[0]
    if (len(ids) != 1):
        return -1
    return ids[0]


def find_indicies_of_elements(a, search_table, **kwargs):
    """
    Find the indices of elements in a search table.
    Places -1 if not found or multiple found.
    
    Parameters
    ----------
    a : np.array, one-dimensional
        array with elements to search
    search_table : np.array, any shape
        array to search in
    **kwargs : dict
        cutoff : int, optional
            maximum number of elements to search, default is len(a)
    
    Returns
    -------
    np.array of ints, shape like a
        array with the indices of the elements in the search table
    """
    shape = a.shape
    a_list_flat = np.ndarray.flatten(a)
    index_list_flat = np.zeros(a_list_flat.shape).astype(int)
    index_len = kwargs.setdefault("cutoff", len(index_list_flat))
    for i in tqdm(range(index_len)):
        found_index = index_of(a_list_flat[i], search_table)
        index_list_flat[i] = found_index

    output = np.reshape(index_list_flat, shape)
    return output


def dict_len(dictionary):
    for key in dictionary.keys():
        return len(dictionary[key])


def dict_from_csv(path):
    import csv
    result_dict = {}
    with open(path, 'r') as csv_file:
        csv_reader = csv.DictReader(csv_file)

        for row in csv_reader:
            for column, value in row.items():
                # Convert the value to float and update the dictionary
                result_dict.setdefault(column, []).append(float(value))

    return result_dict


def get_shape(data, indent=0):
    """
    Recursively determine the shape of a data structure as a string.
    
    Args:
        data: The data structure (list, numpy array, dictionary, tuple, etc.)
        indent: The current indentation level for multi-line output.
    
    Returns:
        str: A string representing the shape of the data structure.
    """
    indent_str = "  " * indent
    if isinstance(data, np.ndarray):  # Handle numpy arrays
        return f"{indent_str}Array{data.shape}"
    elif isinstance(data, list):  # Handle lists
        if len(data) == 0:
            return f"{indent_str}[]"
        inner_shape = get_shape(data[0], indent + 1) if indent > 0 else get_shape(data[0], indent)
        return f"{indent_str}[{inner_shape}]"
    elif isinstance(data, tuple):  # Handle tuples
        if len(data) == 0:
            return f"{indent_str}()"
        inner_shapes = [get_shape(item, indent + 1) for item in data]
        if indent > 0:
            return f"{indent_str}(\n" + ",\n".join(inner_shapes) + f"\n{indent_str})"
        else:
            return f"({', '.join(inner_shapes)})"
    elif isinstance(data, dict):  # Handle dictionaries
        if len(data) == 0:
            return f"{indent_str}{{}}"
        inner_shapes = [
            f"{indent_str}  {key}: {get_shape(value, indent + 1)}" for key, value in data.items()
        ]
        return f"{indent_str}{{\n" + ",\n".join(inner_shapes) + f"\n{indent_str}}}"
    elif isinstance(data, (int, float, str)):  # Handle numbers or strings
        return f"{indent_str}{type(data).__name__}"
    else:  # Handle other unexpected types
        return f"{indent_str}{type(data).__name__}"


def get_shape(data, multiline=True, level=0):
    """
    Recursively determine the shape of a data structure as a string.
    
    Args:
        data: The data structure (list, numpy array, dictionary, tuple, etc.)
        multiline: A boolean indicating if the output should be multi-line with indentation.
        level: Internal parameter to track the current indentation level (used for multiline).
    
    Returns:
        str: A string representing the shape of the data structure.
    """
    indent_str = "  " * level if multiline else ""
    newline = "\n" if multiline else ""
    separator = f",{newline}" if multiline else ", "

    if isinstance(data, np.ndarray):  # Handle numpy arrays
        return f"{indent_str}{data.shape}"
    elif isinstance(data, list):  # Handle lists
        if len(data) == 0:
            return f"{indent_str}[]"
        inner_shape = get_shape(data[0], multiline, level + 1)
        return f"{indent_str}[{newline}{inner_shape}{newline if multiline else ''}{indent_str}]"
    elif isinstance(data, tuple):  # Handle tuples
        if len(data) == 0:
            return f"{indent_str}()"
        inner_shapes = [get_shape(item, multiline, level + 1) for item in data]
        return f"{indent_str}({newline}{separator.join(inner_shapes)}{newline if multiline else ''}{indent_str})"
    elif isinstance(data, dict):  # Handle dictionaries
        if len(data) == 0:
            return f"{indent_str}{{}}"
        inner_shapes = [
            f"{indent_str}  {key}: {get_shape(value, multiline, level + 1)}" for key, value in data.items()
        ]
        return f"{indent_str}{{{newline}{separator.join(inner_shapes)}{newline if multiline else ''}{indent_str}}}"
    elif isinstance(data, (int, float, str)):  # Handle numbers or strings
        return f"{indent_str}{type(data).__name__}"
    else:  # Handle other unexpected types
        return f"{indent_str}{type(data).__name__}"


def find_object_of_type_in_dict(obj, target_type):
    if isinstance(obj, target_type):
        return str(obj)
    if isinstance(obj, dict):
        for key, value in obj.items():
            result = find_object_of_type_in_dict(value, target_type)
            if result is not None:
                return f"['{key}']" + result
    if isinstance(obj, (list, tuple)):
        for i, item in enumerate(obj):
            result = find_object_of_type_in_dict(item, target_type)
            if result is not None:
                return f"[{i}]" + result
    return None


def count_elements(dict_to_count):
    count = 0
    for key, value in dict_to_count.items():
        count += 1
        if isinstance(value, dict):
            count += count_elements(value)
        if isinstance(value, (list, tuple)):
            for item in value:
                count += 1
                if isinstance(item, dict):
                    count += count_elements(item)
    return count



def concat_shapes(shapes, axis):
    """
    Calculate the shape that two or more shapes of arrays would have if these arrays were concatenated along a given axis.
    The length of the axis must be the same for all arrays.
    The other dimensions must be the same except the concatenation axis.
    """
    print(shapes)
    assert axis < len(shapes[0]), "axis must be smaller than the length of the shapes"
    for shape in shapes:
        assert len(shape) == len(shapes[0]), "all shapes must have the same length"
        for i in range(len(shapes[0])):
            if (i == axis):
                continue
            assert shape[i] == shapes[0][i], "shapes must have the same length except the concatenation axis"
    new_shape = list(shapes[0])
    new_shape[axis] = int(np.sum([shape[axis] for shape in shapes]))
    return new_shape
