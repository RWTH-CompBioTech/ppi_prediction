# This file contains the functions to prepare the dataset for the interaction module
import glob
import os
import numpy as np
import Bio
from tqdm import tqdm
from Bio.PDB import MMCIFParser
from Bio.PDB import PPBuilder

import bp_utils
from bp_utils import load_or_reload_dict
import paths

import db_reader
#from db_reader.cif_reader import read_cifs_parallel

column_name_experimental_data = "experiments_transferred"



def load_sdb_interactions(**kwargs):
    file_interaction = paths.stringdb[kwargs['organism']]['interactions']
    with open(file_interaction) as f:

        # load header
        for line in f:
            header = line.split(" ")
            break
        column_indicies = dict(zip(header, range(len(header))))
        i_column_experimental_data = column_indicies[column_name_experimental_data]

    #     #count experimental interactions
    #     i_line = 0
    #     for line in f:
    #         if(i_line == 0):
    #             i_line += 1
    #             continue
    #         words = line.split()
    #         if(int(words[i_column_experimental_data]) > 0):
    #             n_interactions += 1

    #     sids = np.zeros([n_interactions,2],int)
    #     scores = np.zeros(n_interactions,float)

    #     #load experimental interactions into array
    #     i_line = 0
    #     i_interaction = 0
    #     print(n_interactions)
    scores = []
    sids = []

    i_line = 0
    with open(file_interaction) as f:
        for line in f:
            if (i_line == 0):
                i_line += 1
                continue
            words = line.split()
            score = int(words[i_column_experimental_data])
            if (score > 0):
                sid1 = words[0].split(".")[1]
                sid2 = words[1].split(".")[1]
                sid_pair = [sid1, sid2]
                scores.append(score)
                sids.append(sid_pair)

            i_line += 1

    """
    file_save = "interactions.npy"
    np.save(file_save, interactions);
    
    with open('file_save', 'rb') as f:
        interactions = np.load(f)"""
    return {"sids": np.array(sids), "scores": np.array(scores)}


def load_sdb_seqs(**kwargs):
    sids_for_seqs = []
    sequence = ''
    sdb_seqs = []
    prot_id = -1
    with open(paths.stringdb[kwargs['organism']]['sequences']) as f:
        lines = f.readlines()
        for i_line in range(len(lines)):
            line = lines[i_line]
            if (line[0] == '>'):
                if (i_line > 0):
                    sdb_seqs += [sequence.replace("\n", "")]
                    sids_for_seqs += [prot_id]
                    sequence = ''
                prot_id = line.split('.')[1][:-1]
            else:
                sequence += line
    sids_for_seqs = np.array(sids_for_seqs)
    sdb_seqs = np.array(sdb_seqs)
    return sids_for_seqs, sdb_seqs
    #return {"sids:": prot_ids, "seqs": prot_seqs}


def load_aliases(**kwargs):
    print("load_aliases()")
    file_aliases = paths.stringdb[kwargs['organism']]['aliases']
    aliases = []
    sids = []
    n_matched = 0
    n_proteins = 0
    current_sid = ""
    firstline = True

    """
    human v12:
    9606.ENSP00000493166	Q8NGG0	Ensembl_HGNC_uniprot_ids
    9606.ENSP00000493166	Q8NGG0	Ensembl_UniProt
    9606.ENSP00000493166	Q8NGG0	UniProt_AC
    
    
    9606.ENSP00000493332	A0A286YFK9	Ensembl_HGNC_uniprot_ids
    9606.ENSP00000493332	A0A286YFK9	Ensembl_UniProt
    9606.ENSP00000493332	A0A286YFK9	UniProt_AC
    """

    if ("v12" in kwargs['organism']):
        alias_name = "UniProt_DR_neXtProt"
    else:
        alias_name = "BLAST_UniProt_AC"
    alias_name = "UniProt_AC"
    alias_name = "Ensembl_UniProt"
    alias_name = "UniProt_DR_neXtProt"
    # v12: UniProt_DR_neXtProt Ensembl_UniProt
    # v11: BLAST_UniProt_AC BLAST_UniProt_DR_PDB BLAST_UniProt_DR_PDB Ensembl_PDB P84085

    with open(file_aliases) as f:
        for line in f:
            if (firstline):
                firstline = False
                continue
            # words = line[:-1].split("\t")
            words = line[:-1].split("\t")
            sid = words[0].split('.')[1]
            if (sid != current_sid):
                sids.append(sid)
                aliases.append(None)
                current_sid = sid
                n_proteins += 1
            #                print(words[0])

            # print(words[2])
            if (words[2] == alias_name):
                alias_id = words[1]
                if (alias_name == "UniProt_DR_neXtProt"):
                    alias_id = alias_id.split("_")[1]
                if (aliases[-1] == None):
                    aliases[-1] = alias_id
                    n_matched += 1
                else:
                    aliases[-1] += " " + alias_id
                    # aliases[-1].append(alias_id)

    print("done.")
    print(n_matched, " aliases found ", "for", n_proteins, "proteins found")
    return np.array(sids), np.array(aliases)


def seqs_from_cif_old(cif_paths):
    n_cif_paths = len(cif_paths)
    print("seqs_from_cif(): load ", n_cif_paths, " sequences from cif path")
    seqs = []
    cif_parser = Bio.PDB.FastMMCIFParser(QUIET=True)
    ppb = PPBuilder()
    for i_cif_paths in tqdm(range(n_cif_paths)):
        cif_file = cif_paths[i_cif_paths]
        if (cif_file == None):
            seqs.append('')
            continue
        prot_id = cif_file.split("/")[-1].split(".")[0]
        valid_sequence = True
        try:
            structure = cif_parser.get_structure(prot_id, cif_file)
            polypeptide_list = ppb.build_peptides(structure)
        except Exception as e:
            print("error with file", cif_file)
            print("building structure from cif failed: ", e)
            continue

        sequences = []
        for polypeptide in polypeptide_list:
            string_sequence = str(polypeptide.get_sequence())
            sequences.append(string_sequence)
        if (len(sequences) > 1):
            valid_sequence = False

        if (valid_sequence):
            seqs.append(sequences[0])
        else:
            seqs.append('')
    assert len(seqs) == n_cif_paths
    seqs = np.array(seqs)
    return seqs


def seqs_from_cif(cif_paths):
    features = db_reader.cif_reader.read_cifs_parallel(cif_paths, sort_output=False)
    seqs = features["sequences"]
    return seqs



def afdb_cifs_for_sids(sids_afdb, aliases, vebose=False, **kwargs):
    print("load_cif_paths_and_sids()")
    organism = kwargs["organism"]
    #if (aliases is None):
    #    aliases, sids = load_aliases(**kwargs)

    cif_paths_all = []
    for cif_folder in paths.cif_paths["afdb"][organism]:
        cif_paths_all.append(glob.glob(cif_folder + '*.cif'))
    cif_paths_all = cif_paths_all[0]

    print("find files for aliases")
    cifs_afdb_for_sid = np.empty_like(aliases)

    n_multiple_cifs_counted = 0

    for i_sid in tqdm(range(len(sids_afdb))):
        alias_list = aliases[i_sid]
        if (alias_list is not None):
            alias_split = alias_list.split(" ")
            for alias in alias_split:
                for path_cif in cif_paths_all:
                    if (alias in path_cif):
                        if (cifs_afdb_for_sid[i_sid] is None):
                            cifs_afdb_for_sid[i_sid] = path_cif
                        else:
                            cifs_afdb_for_sid[i_sid] = "m"
                            n_multiple_cifs_counted += 1
                            if (vebose):
                                problem = ">=2 files found for alias " + alias + \
                                          ": " + cifs_afdb_for_sid[i_sid] + " and " + path_cif
                                print(alias_list)
                                print(problem)

    sids_afdb = np.array(sids_afdb)
    cifs_afdb_for_sid = np.array(cifs_afdb_for_sid)
    n_no_cif = np.sum([x is None for x in cifs_afdb_for_sid])
    n_multiple_cifs = np.sum([';' in x for x in cifs_afdb_for_sid if x is not None])
    print("done.")
    print("found cif paths for", len(sids_afdb), "sids")
    print(n_no_cif, "sids without cif file")
    print(n_multiple_cifs, "sids with multiple cif files")

    for i_path in range(len(cifs_afdb_for_sid)):
        if (cifs_afdb_for_sid[i_path] == "m"):
            cifs_afdb_for_sid[i_path] = None
    return sids_afdb, cifs_afdb_for_sid


def load_sdb_interaction_dataset(**kwargs):
    organism = kwargs["organism"]
    reload = kwargs["reload"]
    subfolder = "interactions_sdb_" + organism
    subfolder_proteins = subfolder + "/proteins/"
    sdb_interactions = load_or_reload_dict(load_sdb_interactions,
                                           "sdb_interactions_" + organism,
                                           loc=paths.folder_preprocessed_data,
                                           subfolder=subfolder,
                                           organism=organism,
                                           reload=reload)
    alias_sids, aliases = load_aliases(**kwargs)
    sids_afdb, cifs_afdb_for_sid = afdb_cifs_for_sids(alias_sids, aliases, organism=organism)
    
    
    interaction_proteins = bp_utils.load_or_reload_dict(
                            lambda **kwargs2: db_reader.cif_reader.read_cifs_parallel(cifs_afdb_for_sid, sort_out=False, **kwargs2),
                            "afdb_interaction_proteins_" + organism,
                            loc=paths.folder_preprocessed_data,
                            subfolder=subfolder_proteins
    )
    
    
    sids_for_seqs, sdb_seqs = load_sdb_seqs(organism=organism)
    afdb_seqs = interaction_proteins["seqs_str"]
    seqs_match = np.full(len(afdb_seqs), False)
    n_not_found = 0
    n_multiple_matches = 0
    for i_seq, sid_afdb in enumerate(sids_afdb):
        sdb_ids_with_same_sids = np.where(sid_afdb == sids_for_seqs)[0]
        if (len(sdb_ids_with_same_sids) != 1):
            if (len(sdb_ids_with_same_sids) < 1):
                n_not_found += 1
            else:
                n_multiple_matches += 1
            seqs_match[i_seq] = False
            continue
        sdb_id_with_same_sids = sdb_ids_with_same_sids[0]
        # print("compairing",afdb_seqs[i_seq][:10], sdb_seqs[sdb_id_with_same_sids][:10])
        if (afdb_seqs[i_seq] == sdb_seqs[sdb_id_with_same_sids]):
            seqs_match[i_seq] = True
    n_matches = np.sum(seqs_match)
    n_total = len(seqs_match)
    print("afdb stringdb sequence matches:", n_matches, "out of", n_total, ", not found:", n_not_found,
          "multiple matches:", n_multiple_matches)
    was_loaded = interaction_proteins["was_loaded"]
    usable_for_interaction = np.logical_and(was_loaded, seqs_match)
    interaction_proteins["usable_for_interaction"] = usable_for_interaction
    interaction_proteins["cifs_afdb_for_sid"] = cifs_afdb_for_sid
    interaction_proteins["sids_afdb"] = sids_afdb

    interaction_proteins = bp_utils.load_or_reload_dict(
                                                interaction_proteins,
                                                "afdb_interaction_proteins_" + organism,
                                                loc=paths.folder_preprocessed_data,
                                                subfolder=subfolder_proteins
    )

    

if __name__ == "__main__":
    organism = "human"
    reload = False
    load_sdb_interaction_dataset(organism=organism, reload=reload)
    
