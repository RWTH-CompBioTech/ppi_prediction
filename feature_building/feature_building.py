from tqdm import tqdm
import numpy as np
from aaindex import aaindex1

from feature_building import characteristics
from interaction.db_reader import seqs_from_cif





def create_unirep_feature(interaction_proteins, feature_props):
    pass


def create_seq_feature(interaction_proteins, feature_props):
    pass


def create_aai_feature(interaction_proteins, feature_props, feature_name):
    seqs_str = interaction_proteins["seqs_str"]
    seqs = interaction_proteins["seqs"]
    max_chain_len = seqs.shape[1]
    n_data = seqs.shape[0]
    print("create_aai_feature with n_data", n_data, "and max_chain_len", max_chain_len, "for feature", feature_name)
    prop = feature_name[4:]
    aaindices = np.zeros((n_data, max_chain_len), dtype=float)
    success = np.full(n_data, True)
    prop_dict_values = aaindex1[prop].values
    for i_data in range(n_data):
        seq = seqs_str[i_data]
        if (len(seq) > max_chain_len):
            seq = seq[:max_chain_len]
        for i_res, res in enumerate(seq):
            try:
                aaindices[i_data, i_res] = prop_dict_values[res]
            except KeyError:
                aaindices[i_data, i_res] = 0
                success[i_data] = False
    aaindices = aaindices.reshape((n_data, max_chain_len))
    return aaindices, success


def create_aai_sum_feature(interaction_proteins, feature_props, feature_name):
    aaindices, feature_succ = create_aai_feature(interaction_proteins, feature_name, feature_name.replace("_sum", ""))
    return np.sum(aaindices, axis=1).reshape(-1, 1), feature_succ


def create_char_feature(interaction_proteins, feature_props):
    pass


def create_binseq_feature(interaction_proteins, feature_props):
    # encode sequences as binary vectors
    seqs = interaction_proteins["seqs"]
    ids = np.max(seqs, axis=2)
    n_data = len(ids)
    max_chain_len = ids.shape[1]
    binseqs = []
    for i_data in range(n_data):
        binseq = np.zeros((max_chain_len, 5), dtype=float)
        for i_res in range(max_chain_len):
            res_id = ids[i_data, i_res]
            binseq[i_res] = np.array(list(np.binary_repr(res_id, width=5)), dtype=float)
        binseqs.append(binseq)
    binseqs = np.reshape(binseqs, (n_data, -1))
    success = np.full(n_data, True)
    return np.array(binseqs), success


##################### Characteristic features #####################

def create_rog_feature(interaction_proteins, feature_props):
    coords = interaction_proteins["coords"]
    seqs_str = interaction_proteins["seqs_str"]
    n_data = len(coords)
    rogs = np.zeros((n_data, 1), dtype=float)
    for i_data in tqdm(range(n_data)):
        coord = coords[i_data]
        seq = seqs_str[i_data]
        rogs[i_data, 0] = characteristics.rog(seq, coord)
    success = np.full(n_data, True)
    return rogs, success


def create_mass_feature(interaction_proteins, feature_props):
    seqs_str = interaction_proteins["seqs_str"]
    n_data = len(seqs_str)
    masses = np.zeros((n_data, 1), dtype=float)
    for i_data in tqdm(range(n_data)):
        seq = seqs_str[i_data]
        masses[i_data, 0] = characteristics.total_mass(seq)
    success = np.full(n_data, True)
    return masses, success


def create_mrad_feature(interaction_proteins, feature_props):
    coords = interaction_proteins["coords"]
    seq_str = interaction_proteins["seqs_str"]
    n_data = len(coords)
    mrads = np.zeros((n_data, 1), dtype=float)
    for i_data in tqdm(range(n_data)):
        coord = coords[i_data]
        seq = seq_str[i_data]
        mrads[i_data, 0] = characteristics.mean_radius(seq, coord)
    success = np.full(n_data, True)
    return mrads, success


def create_pol_feature(interaction_proteins, feature_props):
    seqs_str = interaction_proteins["seqs_str"]
    n_data = len(seqs_str)
    polfracs = np.zeros((n_data, 1), dtype=float)
    for i_data in tqdm(range(n_data)):
        seq = seqs_str[i_data]
        polfracs[i_data, 0] = characteristics.polar_fraction(seq)
    success = np.full(n_data, True)
    return polfracs, success


def create_unpol_feature(interaction_proteins, feature_props):
    seqs_str = interaction_proteins["seqs_str"]
    n_data = len(seqs_str)
    unpolfracs = np.zeros((n_data, 1), dtype=float)
    for i_data in tqdm(range(n_data)):
        seq = seqs_str[i_data]
        unpolfracs[i_data, 0] = characteristics.unpolar_fraction(seq)
    success = np.full(n_data, True)
    return unpolfracs, success
