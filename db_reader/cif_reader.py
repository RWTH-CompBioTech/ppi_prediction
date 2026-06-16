import math
from functools import partial
from typing import List, Any
from tqdm.contrib.concurrent import process_map

import numpy as np
import glob
import multiprocessing as mp
from Bio.PDB import MMCIFParser
from Bio.PDB import PPBuilder


import time
import bp_utils
import Bio
import warnings
from dataclasses import dataclass

from Bio.SeqUtils.ProtParam import ProteinAnalysis

import paths
from tqdm import tqdm

from Bio import BiopythonWarning
from Bio.PDB.PDBExceptions import PDBConstructionWarning

with warnings.catch_warnings():
    warnings.simplefilter('ignore', PDBConstructionWarning)

with warnings.catch_warnings():
    warnings.simplefilter("ignore")


def extract_features_from_database(name_databank, **kwargs) -> dict:
    return extract_features_from_folders(paths.cifs[name_databank], **kwargs)


def cifs_from_folders(cif_folders, **kwargs) -> dict:
    cif_paths = []
    for cif_folder in cif_folders:
        cif_paths += glob.glob(cif_folder + '*.cif')
    return cif_paths


def extract_features_from_folders(paths, **kwargs) -> dict:
    cif_paths = cifs_from_folders(paths)
    return read_cifs(cif_paths, **kwargs)


def read_cifs(cif_paths, **kwargs) -> dict:
    """
    Extracts features from cif files
    :param cif_paths: list of cif file paths
    :param kwargs: 
    :return: dictionary with features
    """
    n_structs = len(cif_paths)
    min_chain_len = kwargs.setdefault("min_chain_len", 0)
    max_chain_len = kwargs.setdefault("max_chain_len", 2000)

    disable_tqdm = False
    disable_tqdm = kwargs.setdefault("disable_tqdm", False)

    silent = kwargs.setdefault("silent", False)

    if (not silent):
        print("load ", n_structs, " structures")
    seqs = []  # np.zeros([0,MAX_CHAIN_LEN],dtype = int)
    seqs_str = []
    coords = []  # np.zeros([0,MAX_CHAIN_LEN,3],dtype = float)
    names = []  # np.empty([],dtype = str)
    was_loaded = []
    lens = []
    cifpaths = []  # file path
    plddts = []
    confs = []

    sort_out = kwargs.setdefault("sort_out", True)
    single_polypeptide = kwargs.setdefault("single_polypeptide", False)

    ppb = PPBuilder()

    cif_parser = Bio.PDB.FastMMCIFParser(QUIET=True)
    starttime = time.time()
    n_cif_paths = len(cif_paths)

    n_incompatible_length = 0
    n_loading_error = 0
    n_no_path = 0

    if ('limit' in kwargs):
        if (kwargs['limit'] > 0):
            n_cif_paths = kwargs['limit']
            if (not silent):
                print("set limit to", kwargs['limit'])

    for i_cif_paths in tqdm(range(n_cif_paths), disable=disable_tqdm):
        cif_file = cif_paths[i_cif_paths]

        use_cif = True
        prot_id = "None"
        if (cif_file is None):
            use_cif = False
            n_no_path += 1
        else:
            prot_id = cif_file.split("/")[-1].split(".")[0]
            try:
                structure = cif_parser.get_structure(prot_id, cif_file)
                polypeptide_list = ppb.build_peptides(structure)
                cif_dict = Bio.PDB.MMCIF2Dict.MMCIF2Dict(cif_file)
                n_polypeptides = len(polypeptide_list)

                if ('_ma_qa_metric_local.metric_value' in cif_dict):
                    if (n_polypeptides > 1):
                        if (not silent):
                            print("pLDDT is available, however it has multiple polypeptides!"
                                  "This seems to be an Alphafold cif file, but it contains multiple polypeptides."
                                  "It is not supported. ", cif_file)
                        use_cif = False
                    plddt = np.array(cif_dict['_ma_qa_metric_local.metric_value'], float)
                    plddt_len = len(plddt)
                    if (plddt_len < max_chain_len):
                        plddt = np.append(plddt, np.zeros(max_chain_len - plddt_len))
                        conf = float(cif_dict['_ma_qa_metric_global.metric_value'][0])
                    else:
                        use_cif = False
                else:
                    plddt = - np.ones([max_chain_len])
                    conf = -1
            except Exception as e:
                n_loading_error += 1
                import traceback
                if (not silent):
                    print(traceback.format_exc())
                    print("error with file", cif_file)
                    print("building structure from cif failed: ", e)
                use_cif = False

        if (use_cif):
            for i_polypeptide, polypeptide in enumerate(polypeptide_list):
                skip_polypeptide = False
                seq = np.zeros([max_chain_len])
                coord = np.zeros([max_chain_len, 3])
                seq_str = ""

                chain = polypeptide[0].get_parent()
                try:
                    seq_str = str(polypeptide.get_sequence())
                    if (len(polypeptide) > max_chain_len or len(polypeptide) < min_chain_len):
                        skip_polypeptide = True
                        n_incompatible_length += 1
                    else:
                        for i_res in range(len(polypeptide)):
                            res = polypeptide[i_res]
                            try:
                                coord[i_res] = res["CA"].get_vector().get_array()
                                seq[i_res] = Bio.PDB.Polypeptide.three_to_index(
                                    res.get_resname()) + 1
                            except KeyError:
                                n_loading_error += 1
                                if (not silent):
                                    print("unknown residue or CA not present:", res.get_resname(
                                    ), ". skip:" + prot_id + "_" + chain.id + " i_res=" + str(i_res))
                                skip_polypeptide = True
                except Exception as err:
                    import traceback
                    print(traceback.format_exc())
                    print("Unexpected", str(err))
                    print("error with file", cif_file)
                    print(prot_id + "_" + chain.id + " i_res=" +
                          str(i_res), "len=", len(polypeptide))
                    return None

                seqs.append(seq)
                coords.append(coord)
                seqs_str.append(seq_str)
                cifpaths.append(cif_file)
                lens.append(len(seq_str))

                plddts.append(plddt)
                confs.append(conf)
                if (single_polypeptide):
                    if (n_polypeptides > 1):
                        if (not silent):
                            print("multiple polypeptide while in single loading mode! " + prot_id + "_" + chain.id)
                    names.append(prot_id)
                    was_loaded.append(not skip_polypeptide and n_polypeptides == 1)
                    break
                else:
                    names.append(prot_id + "_" + chain.id)
                    was_loaded.append(not skip_polypeptide)

        if (not use_cif):  # No cif loaded
            was_loaded.append(use_cif)
            seqs_str.append("")
            seqs.append(np.zeros([max_chain_len]))
            coords.append(np.zeros([max_chain_len, 3]))
            names.append(prot_id)
            cifpaths.append(cif_file)
            lens.append(-1)
            seq = coord = prot_id = None
            confs.append(-1)
            plddts.append(- np.ones([max_chain_len]))

    if (single_polypeptide):
        assert (len(cif_paths) == len(seqs) == len(coords) == len(names) == len(cifpaths) == len(seqs_str))
    seqs = np.array(seqs)
    seqs_str = np.array(seqs_str)
    coords = np.array(coords)
    names = np.array(names)
    cifpaths = np.array(cifpaths)
    lens = np.array(lens)

    confs = np.array(confs)
    plddts = np.array(plddts)

    if (not silent):
        print("load_features_from_cifs done, n_incompatible_length=", n_incompatible_length, "n_loading_error=",
              n_loading_error, "n_no_path=", n_no_path)

    returns = {}

    if (sort_out):
        names = names[was_loaded]
        seqs = seqs[was_loaded]
        seqs_str = seqs_str[was_loaded]
        coords = coords[was_loaded]
        cifpaths = cifpaths[was_loaded]
        confs = confs[was_loaded]
        plddts = plddts[was_loaded]
        lens = lens[was_loaded]
    else:
        returns["was_loaded"] = was_loaded
    returns["seqs"] = seqs
    returns["seqs_str"] = seqs_str
    returns["coords"] = coords
    returns["names"] = names
    returns["cifpaths"] = cifpaths
    returns["lens"] = lens
    if (max(confs) > -1):
        if (not silent):
            print("confidence values were present in cifs.")
        returns["confs"] = confs
        returns["plddts"] = plddts

    if (sort_out and single_polypeptide):
        assert len(names) == len(seqs) == len(coords) == len(cifpaths) == len(seqs_str) == n_cif_paths

    if ("return_dict" in kwargs):
        kwargs["return_dict"].update(returns)
    return returns


def read_cifs_map(cif_paths, **kwargs) -> dict:
    print("read_cifs_map", len(cif_paths), " starttime", time.time())
    results = read_cifs(cif_paths, **kwargs)
    return results


def read_cifs_parallel(cif_paths, **kwargs) -> dict:
    """
    Extracts features from cif files in parallel using multiple threads for I/O better efficiency
    Same as extract_features_from_cifs, but multithreaded
    :param cif_paths: list of cif file paths
    :param kwargs:
        Same as extract_features_from_cifs
    :return: dictionary with features
    """
    chunk_size = kwargs.setdefault("chunk_size", 100)
    n_cif_paths = len(cif_paths)
    chunk_size = min(100, chunk_size)
    n_chunks = n_cif_paths // chunk_size
    chunks = []
    for i in range(n_chunks):
        chunks.append(cif_paths[i * chunk_size:(i + 1) * chunk_size])
    if (n_cif_paths % chunk_size > 0):
        chunks.append(cif_paths[n_chunks * chunk_size:])

    def read_cif_to_dict(chunk, i_chunk, return_dict, **kwargs):
        output = read_cifs(chunk, silent=True, disable_tqdm=True, sort_out=False, **kwargs)
        print("read_cif_to_dict", len(chunk), len(output["seqs"]))
        return_dict[i_chunk] = output
        #for key in output.keys():
        #    return_dict[key] = output[key]

    #def read_cif_map(chunk, i_chunk, **kwargs):
    #    return read_cifs(chunk, silent=True, disable_tqdm=True, sort_out=False, **kwargs)
    kwargs["silent"] = True
    kwargs["disable_tqdm"] = True

    n_cpus = mp.cpu_count()
    n_free_cpus = math.ceil(n_cpus / 8)  # reserve some cpus for other tasks and not freeze the system...
    n_processes = max(1, n_cpus - n_free_cpus)
    print("read_cifs_parallel with ", n_processes, " threads, ", len(cif_paths), "cif files")
    pool = mp.Pool(n_processes)
    args = [(chunk, kwargs) for chunk in chunks]
    return_dicts = process_map(partial(read_cifs, **kwargs), chunks, max_workers=n_processes)
    pool.close()
    pool.join()
    result = {}
    for key in return_dicts[0].keys():
        result[key] = np.concatenate([result_dict[key] for result_dict in return_dicts])

    if kwargs.setdefault("sort_out", False):
        cifpaths = result["cifpaths"]
        assert len(cifpaths) == len(cif_paths)
        for i, cifpath in enumerate(cifpaths):
            assert cifpath == cif_paths[i]
    return result

    # for i_chunk in tqdm(range(n_chunks), desc="start cif extraction processes"):
    #     p = mp.Process(target=read_cif_to_dict, args=(chunks[i_chunk], i, return_dict), name="readcif" + str(i_chunk))
    #     p.daemon = True
    #     p.start()
    #     processes.append(p)
    #     while (len(processes) >= n_processes):
    #         for p in processes:
    #             if (not p.is_alive()):
    #                 p.join()
    #                 processes.remove(p)
    # for p in tqdm(processes, desc="end cif extraction processes"):
    #     p.join()


def load_structure_from_cif(cif_file, **kwargs):
    ppb = PPBuilder()
    cif_parser = MMCIFParser()
    try:
        structure = cif_parser.get_structure("None", cif_file)
    except Exception as e:
        print("error with file", cif_file)
        print("building structure from cif failed: ", e)
        return None
    return structure


def load_random_structure_from_databank(name_databank, **kwargs):
    cif_paths = cifs_from_folders(paths.cifs[name_databank])
    n_cif_paths = len(cif_paths)
    i_cif_paths = np.random.randint(n_cif_paths)
    cif_file = cif_paths[i_cif_paths]
    print("load random cif file", cif_file)
    return cif.read_file(
        cif_file), 0  #load_structure_from_cif(cif_file, **kwargs), Bio.PDB.MMCIF2Dict.MMCIF2Dict(cif_file)


def is_duplicate(seqs):
    output = np.full(len(seqs), False)
    for i in range(len(seqs)):
        for j in range(0, i):
            if (np.array_equal(seqs[i], seqs[j])):
                output[j] = True
    return output


def load_features_human():
    name_databank = "ad_human"
    features = bp_utils.load_or_reload_dict(
        lambda **kwargs: extract_features_from_database(name_databank, sort_out=False, **kwargs),
        "cif_features_" + name_databank,
        loc=paths.folder_preprocessed_data,
        reload=False)

    if (False):
        lens = features["lens"]
        import matplotlib.pyplot as plt
        plt.hist(lens, bins=100)

    return features


def load_features(**kwargs):
    organism = kwargs["organism"]
    cif_paths = cifs_from_folders(paths.cif_paths["afdb"][organism])
    return read_cifs_parallel(cif_paths, **kwargs)


def test_parallel():
    cif_paths = cifs_from_folders(paths.cif_paths["afdb"]["yeast"])
    #cif_paths = cif_paths[:1000]
    #start = time.time()
    #test1 = extract_features_from_cifs(cif_paths)
    #print("time", time.time() - start)
    start = time.time()
    test2 = read_cifs_parallel(cif_paths, chunk_size=50, sort_out=False)
    print("time", time.time() - start)


if __name__ == "__main__":
    organism = "all"
    bp_utils.load_or_reload_dict(
        load_features,
        "cif_features_ad_" + organism,
        loc=paths.folder_preprocessed_data,
        organism=organism,
        reload=False)
