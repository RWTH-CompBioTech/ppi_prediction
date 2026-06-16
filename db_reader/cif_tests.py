from Bio.PDB import MMCIFParser
from Bio.PDB import PPBuilder
import Bio

from gemmi import cif
from CifFile import ReadCif
import numpy as np

import cif_reader
import paths
import time


# time for 100000 files (hours) 19.759920570585464
def PYCIFRW_load(cif_file):
    output = ReadCif(cif_file)
    return output


# 
def BioPDB_load(cif_file):
    parser = MMCIFParser()
    structure = parser.get_structure("name", cif_file)
    return structure


def BioPDB_builder_load(cif_file):
    parser = MMCIFParser()
    structure = parser.get_structure("name", cif_file)
    ppb = PPBuilder()
    polypeptide_list = ppb.build_peptides(structure)
    return structure, polypeptide_list


def BioPDB_fast_load(cif_file):
    parser = Bio.PDB.FastMMCIFParser()
    structure = parser.get_structure("name", cif_file)
    return structure


# time for 100000 files (hours) 23.11992777718438
def Gemmi_load(cif_file):
    output = cif.read_file(cif_file)
    return output


def MMCIF2Dict_load(cif_file):
    output = Bio.PDB.MMCIF2Dict.MMCIF2Dict(cif_file)
    return output


def get_string_location_in_dict(d, substring):
    if (not isinstance(d, dict)):
        return None
    for value in d.values():
        if (isinstance(value, str)):
            if substring in value:
                return value
    for key in d.keys():
        if (isinstance(key, str)):
            if substring in key:
                return key
    for k, v in d.items():
        if isinstance(v, dict):
            output = get_string_location_in_dict(v, substring)
            if (output is not None):
                return "[" + k + "]" + output
    return None


def load_random_structure_from_databank(name_databank, load_function, **kwargs):
    cif_paths = cif_reader.cifs_from_folders(paths.cifs[name_databank])
    n_cif_paths = len(cif_paths)
    i_cif_paths = np.random.randint(n_cif_paths)
    cif_file = cif_paths[i_cif_paths]

    cif_files_indices = np.random.randint(n_cif_paths, size=10)
    cif_files = [cif_paths[i] for i in cif_files_indices]
    start = time.time()
    for cif_file in cif_files:
        print("load random cif file", cif_file)
        load_function(cif_file)
    elapsed = time.time() - start
    time_for_100000 = elapsed * 100000 / 10
    print("time for 1 files", elapsed)
    print("time for 100000 files (hours)", time_for_100000 / 3600)
    print("load random cif file", cif_file)
    return load_function(cif_file)
    #return cif.read_file(cif_file), 0#load_structure_from_cif(cif_file, **kwargs), Bio.PDB.MMCIF2Dict.MMCIF2Dict(cif_file)

def load_structure_from_cif(cif_file, **kwargs):
    ppb = PPBuilder()
    cif_parser = MMCIFParser()
    try:
        structure = cif_parser.get_structure("None", cif_file)
        polypeptide_list = ppb.build_peptides(structure)
    except Exception as e:
        print("error with file", cif_file)
        print("building structure from cif failed: ", e)
        return None
    return structure, polypeptide_list 


#a = load_random_structure_from_databank("ad_all", MMCIF2Dict_load)
#print("location", get_string_location_in_dict(a, "metric_value"))

a = load_structure_from_cif("/.../....cif")