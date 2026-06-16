import paths
import os
import glob
import numpy as np
import matplotlib.pyplot as plt

from ae import reloading, input_preparation
from ae import fit


# copy from bp_utils
def load_or_reload_dict(recreation_source, name='', log=True, **kwargs):
    # v1.6 240813 automatically return info dict if it exists, better documentation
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


def load_sample(save_folder):
    model, fit_props = reloading.recreate_model(save_folder)
    reloading.load_lastest_checkpoint(model, save_folder)
    input_props = fit_props["input_props"]

    dataset_dict = input_preparation.load_dataset(input_props)
    fit.shuffle_dataset(dataset_dict, fit_props)
    dataset_split = fit.split_dataset(dataset_dict, fit_props)

    xs = dataset_split["test"]
    ys = model.predict(xs)
    load_or_reload_dict(xs, "xs",
                        loc=paths.folder_preprocessed_data,
                        info_dict=fit_props,
                        subfolder="evaluation")
    load_or_reload_dict(ys, "ys",
                        loc=paths.folder_preprocessed_data,
                        subfolder="evaluation")


def add_to_results(fit_props, key, value):
    if "results" not in fit_props:
        fit_props["results"] = {}
    fit_props["results"][key] = value


def seq_len(seq):
    """
    Finds the residue length from "seqs".
    Find the first residue index beginning from the end that is is a residue and not a 0
    
    :param seq: sequence array
    :return: residue length
    """
    assert (len(seq.shape) == 2)
    seq_max = np.argmax(seq, axis=1)
    max_seq_len = len(seq)
    i_residue = max_seq_len - 1
    while (i_residue >= 0 and seq_max[i_residue] == 0):
        i_residue -= 1
    return i_residue + 1


def evaluate_on_plddts(xs, ys, fit_props, plot=False, **kwargs):
    plddts_x = xs["plddts"]
    plddts_y = ys["plddts"]
    plddts_x = np.array(plddts_x)
    plddts_y = np.array(plddts_y)
    differences = plddts_x - plddts_y
    diffrences_flattend = differences.flatten()
    std = np.std(diffrences_flattend)
    mean = np.mean(diffrences_flattend)
    add_to_results(fit_props, "plddt_std", std)
    add_to_results(fit_props, "plddt_mean", mean)
    if plot:
        fig, ax = plt.subplots()
        ax.hist(diffrences_flattend, bins=100)
        ax.set_title("plddt deviation")
        ax.set_xlabel("deviation")
        ax.set_ylabel("number of residues")
        ax.grid()
        ax.axvline(mean, color="red", linewidth=2, label="mean")
        ax.axvline(mean + std, color="green", linewidth=2, label="std")
        ax.axvline(mean - std, color="green", linewidth=2)
        ax.set_xlim(mean - 3 * std, mean + 3 * std)
        ax.legend()
        plt.savefig(paths.folder_plots + "protein_plddt_deviation_hist.png", dpi=150, bbox_inches="tight")

    return std


def evaluate_on_sequences(xs, ys, fit_props, **kwargs):
    n_total = 0
    n_wrong = 0
    seqs_x = xs["seqs"]
    seqs_y = ys["seqs"]
    xs_max = np.argmax(seqs_x, axis=2)
    ys_max = np.argmax(seqs_y, axis=2)
    max_chain_len = fit_props["input_props"]["max_chain_len"]
    for i in range(len(seqs_x)):
        x_max = xs_max[i]
        y_max = ys_max[i]

        #n_residues = seq_len(seqs_x[i])
        is_diff = np.where(x_max != y_max)[0]
        #is_diff = np.delete(np.array(range(n_residues)), is_same)

        n_total += max_chain_len
        n_wrong += len(is_diff)

    add_to_results(fit_props, "n_residues", n_total)
    add_to_results(fit_props, "n_residues_missmatch", n_wrong)
    add_to_results(fit_props, "sequence_accuracy", (n_total - n_wrong) / n_total)


def evaluate_on_coords(xs, ys, fit_props, plot=False, **kwargs):
    coords_x = xs["coords"]
    coords_y = ys["coords"]


    coord_norm_mean = fit_props["input_props"]["norm_means"]["coords"]
    coord_norm_std = fit_props["input_props"]["norm_stds"]["coords"]

    coords_x = coords_x * coord_norm_std + coord_norm_mean
    coords_y = coords_y * coord_norm_std + coord_norm_mean
    
    differences = coords_x - coords_y
    axes_names = ["x", "y", "z"]
    differences_by_axis = np.swapaxes(differences, 0, -1)
    assert (differences_by_axis.shape[0] == 3)  # x, y, z
    differences_by_axis_flattend = differences_by_axis.reshape(3, -1)

    if plot:
        fig, axes = plt.subplots(1, 3)
    stds = []
    for i, axis_name in enumerate(axes_names):
        axis_diff = differences_by_axis_flattend[i]
        axis_diff_mean = np.mean(axis_diff)
        axis_diff_std = np.std(axis_diff)
        stds.append(axis_diff_std)
        if plot:
            axes[i].hist(axis_diff, bins=100)
            axes[i].set_title(
                axis_name + "-deviation\nmean: {:.2f}nm\nstd: {:.2f}nm".format(axis_diff_mean, axis_diff_std))
            axes[i].axvline(0.2, color="yellow", linewidth=2)#, label="Protein Residue RMSF as reference (0.2nm)"
            axes[i].axvline(-0.2, color="yellow", linewidth=2)
            axes[i].axvline(axis_diff_mean, color="red", linewidth=2, label="mean")
            axes[i].axvline(axis_diff_mean + axis_diff_std, color="green", linewidth=2, label="std")
            axes[i].axvline(axis_diff_mean - axis_diff_std, color="green", linewidth=2)
            axes[i].set_xlabel("deviation [nm]")
            axes[i].set_ylabel("number of residues")
            axes[i].set_xlim(axis_diff_mean - 3 * axis_diff_std, axis_diff_mean + 3 * axis_diff_std)
            axes[i].grid()
            axes[i].legend()
            
    add_to_results(fit_props, "coords_stds", stds)
    if (plot):
        fig.set_size_inches(16, 5)
        plt.savefig(paths.folder_plots + "protein_coords_deviation_hist.png", dpi=150, bbox_inches="tight")


def plot_coords_similarity_hist_sample(xs, ys, i_example, fit_props):
    fig, axes = plt.subplots(3, 3)
    axes_names = ["x", "y", "z"]

    coord_x = xs["coords"][i_example]
    coord_y = ys["coords"][i_example]
    seqs_x = xs["seqs"][i_example]
    n_residues = seq_len(seqs_x)
    
    coord_norm_mean = fit_props["input_props"]["norm_means"]["coords"]
    coord_norm_std = fit_props["input_props"]["norm_stds"]["coords"]

    x_coord_by_axis = np.swapaxes(coord_x, 0, 1) * coord_norm_std + coord_norm_mean
    y_coord_by_axis = np.swapaxes(coord_y, 0, 1) * coord_norm_std + coord_norm_mean

    n_trainable = fit_props["n_trainable"]
    #    title = ('protein structual reconstruction\n with ' + fit_props["model_name"] + ' and ' + str(
    #        (n_trainable // 1000) / 1000) + 'm trainable parameters\nLoss={:.2f}\n' + str(
    #        fit_props["input_dim"]) + " to " + str(fit_props["latent_dim"]) + " features").format(fit_props["loss"])
    title = ('protein structual reconstruction')
    #axes[0, 1].set_title(title)

    #find the first residue index beginning from the end that is is a residue and not a 0
    for i in range(3):
        x_onedim = x_coord_by_axis[i]
        y_onedim = y_coord_by_axis[i]
        axes[i, 0].plot(x_onedim, label="original", color="black")
        axes[i, 0].plot(y_onedim, label="reconstruction", color="blue")
        diff_onedim = y_onedim - x_onedim

        axes[i, 1].plot(diff_onedim, marker=".", linewidth=0, label="reconstruction", color="blue")
        axes[i, 1].axhline(y=0, label="original", color="black")
        axes[i, 1].axvline(x=n_residues, label="last residue", color="red")

        axes[i, 2].hist(diff_onedim[:n_residues], bins=20, color="blue")
        mean = np.mean(diff_onedim[:n_residues])
        std = np.std(diff_onedim[:n_residues])
        #axes[i, 2].axvline(mean, color="red", linewidth=2, label="mean={:.2e}nm".format(mean))
        #axes[i, 2].axvline(mean + std, color="green", linewidth=2, label="std={:.2e}nm".format(std))
        #axes[i, 2].axvline(mean - std, color="green", linewidth=2)
        #axes[i, 2].axvline(0.2, color="yellow", linewidth=2)#, label="Protein Residue RMSF as reference (0.2nm)")
        #axes[i, 2].axvline(-0.2, color="yellow", linewidth=2)
        axes[i, 2].legend()

        axes[i, 2].set_xlabel(axes_names[i] + "-deviation [nm]")
        axes[i, 2].set_ylabel("number of residues")
        axes[i, 2].grid()

        for j in range(2):
            axes[i, j].grid()
            axes[i, j].set_axisbelow(True)
            axes[i, j].set_xlabel("sequence index")
            if (j == 0):
                axes[i, j].set_ylabel(axes_names[i] + "-coordinate [nm]")
            else:
                pass
                #axes[i, j].set_ylabel(axes_names[i] + "-deviation [nm]")
            axes[i, j].legend()
    # tight layout
    #fig.tight_layout()
    fig.set_size_inches(12, 12)
    plt.savefig(paths.folder_plots + "protein_testpoint" + str(i_example) + ".png", dpi=150, bbox_inches="tight")
    plt.show()


def plot_coords_3d_similarity_sample(xs, ys, i_example, fit_props):
    coord_x = xs["coords"][i_example]
    coord_y = ys["coords"][i_example]
    x_coord_by_axis = np.swapaxes(coord_x, 0, 1)
    y_coord_by_axis = np.swapaxes(coord_y, 0, 1)

    fig = plt.figure()
    ax = fig.add_subplot(111, projection='3d')
    fig.set_size_inches(6, 6)
    ax.plot(x_coord_by_axis[0], x_coord_by_axis[1], x_coord_by_axis[2], c='black', marker='.', label="original")
    ax.plot(y_coord_by_axis[0], y_coord_by_axis[1], y_coord_by_axis[2], c='blue', marker='.', label="prediction")
    ax.set_xlabel('X-axis [nm]')
    ax.set_ylabel('Y-axis [nm]')
    ax.set_zlabel('Z-axis [nm]')
    ax.legend()
    plt.savefig(paths.folder_plots + "protein_3d_" + str(i_example) + ".png", dpi=150, bbox_inches="tight")
    plt.show()


def plot_sequence_similarity_sample(xs, ys, i_example, fit_props):
    seq_x = xs["seqs"][i_example]
    seq_y = ys["seqs"][i_example]
    xs_imax = np.argmax(seq_x, axis=1)
    ys_imax = np.argmax(seq_y, axis=1)
    max_chain_len = fit_props["input_props"]["max_chain_len"]

    is_diff = np.where(xs_imax != ys_imax)[0]
    fig, ax = plt.subplots()
    #for i in is_same[0]:
    #    ax.axvline(x=i, color='g')
    #for i in is_diff:
    #    ax.axvline(x=i, color='r')

    n_wrong = len(is_diff)

    ax.plot(range(len(xs_imax)), xs_imax, label="original", color="black")
    ax.plot(range(len(ys_imax)), ys_imax, label="reconstruction", color="blue")
    ax.set_xlabel("sequence index")
    ax.set_ylabel("residue index")
    ax.set_title(str(n_wrong) + " wrong residues of " + str(max_chain_len) + " total")
    
    ax.grid()
    ax.legend()
    
    fig.set_size_inches(6, 5)
    plt.savefig(paths.folder_plots + "protein_residue_matching_" + str(i_example) + ".png", dpi=150,
                bbox_inches="tight")
    plt.show()


def plot_plddts_similarity_sample(xs, ys, i_example, fit_props):

    norm_mean = fit_props["input_props"]["norm_means"]["plddts"]
    norm_std = fit_props["input_props"]["norm_stds"]["plddts"]
    
    plddt_x = xs["plddts"][i_example]
    plddt_y = ys["plddts"][i_example]
    
    plddt_x = plddt_x * norm_std + norm_mean
    plddt_y = plddt_y * norm_std + norm_mean
    
    fig, ax = plt.subplots()
    ax.plot(plddt_x, label="original", color="black")
    ax.plot(plddt_y, label="reconstruction", color="blue")
    ax.set_xlabel("sequence index")
    ax.set_ylabel("pLDDT")
    #ax.set_title("protein plddt matching")
    ax.legend()
    ax.grid()
    fig.set_size_inches(6, 5)
    plt.savefig(paths.folder_plots + "protein_plddt_matching_" + str(i_example) + ".png", dpi=150,
                bbox_inches="tight")
    plt.show()


def plot_sample(xs, ys, i_example, fit_props):
    if ("coords" in xs):
        plot_coords_3d_similarity_sample(xs, ys, i_example, fit_props)
        plot_coords_similarity_hist_sample(xs, ys, i_example, fit_props)
    if ("seqs" in xs):
        plot_sequence_similarity_sample(xs, ys, i_example, fit_props)
    if ("plddts" in xs):
        plot_plddts_similarity_sample(xs, ys, i_example, fit_props)


def evaluate_all(xs, ys, fit_props, plot=False):
    if ("coords" in xs):
        evaluate_on_coords(xs, ys, fit_props, plot=plot)
    if ("seqs" in xs):
        evaluate_on_sequences(xs, ys, fit_props, plot=plot)
    if ("plddts" in xs):
        evaluate_on_plddts(xs, ys, fit_props, plot=plot)


def evaluate(xs, ys, fit_props, i_examples, plot=False):
    if (type(i_examples) == int):
        i_examples = [i_examples]
    for i in i_examples:
        plot_sample(xs, ys, i, fit_props)
    evaluate_all(xs, ys, fit_props, plot=plot)

def unnormalize(feature_dicts, input_props):
    norm_stds = input_props["norm_stds"]
    norm_means = input_props["norm_means"]
    if(type(feature_dicts) == dict):
        feature_dicts = [feature_dicts]
    for feature_dict in feature_dicts:
        for i_key, key in enumerate(feature_dict.keys()):
            feature_dict[key] = feature_dict[key] * norm_stds[i_key] + norm_means[i_key]


if __name__ == "__main__":
    save_folder = max(glob.glob(os.path.join(paths.folder_results_ae, '*/')), key=os.path.getmtime)
    #save_folder_name = "240815_12h02_test_AE_Conv_0.000loss_0kP_10epochs_6.5reduc/"
    #save_folder = paths.folder_results_ae + save_folder_name
    load_sample(save_folder)
    xs, fit_props = load_or_reload_dict(None, "xs",
                                        loc=paths.folder_preprocessed_data,
                                        subfolder="evaluation")
    ys = load_or_reload_dict(None, "ys",
                             loc=paths.folder_preprocessed_data,
                             subfolder="evaluation")

    unnormalize([xs, ys], fit_props["input_props"])
    evaluate(xs, ys, fit_props, [2], plot=True)

    #plot_sequence_similarity(xs, ys, 10, fit_props)
    #plot_coords_similarity(xs, ys, 10, fit_props)
    #plot_coords_similarity_hist(xs, ys, 10, fit_props)
