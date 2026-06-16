#!/usr/bin/env python3

import os
import socket



machine = socket.gethostname()
cwd = os.getcwd() + "/"



databank_basefolder = cwd.split("programme")[0] + "programme/datenbanken/"
folder_datacache = cwd.split("programme")[0] + "programme/datacache/"

# paths of the cif files cif_paths[databank][organism]
# databank: rcsb, afdb
# organism: ecoli, soybean, human, all
cif_paths = {
    "rcsb": {
        "all": [databank_basefolder + "rcsb_cifs/"]},
    "afdb": {
        "ecoli": [databank_basefolder + "af_db/cifs_ecoli/"],
        "soybean": [databank_basefolder + "af_db/cifs_soybean/"],
        "human": [databank_basefolder + "af_db/cifs_human/"],
        "yeast": [databank_basefolder + "af_db/cifs_yeast/"],
        "all": [databank_basefolder + "af_db/cifs_all/"],
        }
}
stringdb = databank_basefolder + "StringDB/"
stringdb_coli = stringdb + "coli/"
stringdb_drosophila = stringdb + "drosophila/"
stringdb_human = stringdb + "human/"
stringdb_human_v12 = stringdb + "human_v12/"
stringdb_ecoli_v12 = stringdb + "ecoli_v12/"

stringdb = {
    "ecoli": {
        "aliases": stringdb_coli + "511145.protein.aliases.v11.5.txt",
        "sequences": stringdb_coli + "511145.protein.sequences.v11.5.fa",
        "interactions": stringdb_coli + "511145.protein.links.full.v11.5.txt"
    },
    "ecoli_v12": {
        "aliases": stringdb_ecoli_v12 + "511145.protein.aliases.v12.0.txt",
        "sequences": stringdb_ecoli_v12 + "511145.protein.sequences.v12.0.fa",
        "interactions": stringdb_ecoli_v12 + "511145.protein.links.full.v12.0.txt"
    },
    "drosophila_v12": {
        "aliases": stringdb_drosophila + "7227.protein.aliases.v12.0.txt",
        "sequences": stringdb_drosophila + "7227.protein.sequences.v12.0.fa",
        "interactions": stringdb_drosophila + "7227.protein.links.full.v12.0.txt"
    },
    "human_v11": {
        "aliases": stringdb_human + "9606.protein.aliases.v11.5.txt",
        "sequences": stringdb_human + "9606.protein.sequences.v11.5.fa",
        "interactions": stringdb_human + "9606.protein.links.full.v11.5.txt"
    },
    "human": {
        "aliases": stringdb_human_v12 + "9606.protein.aliases.v12.0.txt",
        "sequences": stringdb_human_v12 + "9606.protein.sequences.v12.0.fa",
        "interactions": stringdb_human_v12 + "9606.protein.links.full.v12.0.txt"
    }
}
#access = stringdb["human"]["aliases]

afdb = databank_basefolder + "af_db/"
afdb_aliases = afdb + "accession_ids.csv"

resultsfolder = cwd.split("programme")[0] + "programme/"

# folder where all fits are stored
fitfolder = resultsfolder + "fits/"
imagefolder = resultsfolder + "images/"

# folder where the checkpoints of the current run are stored
folder_checkpoints = fitfolder + 'checkpoints/'

# folder where the checkpoints of the last run are stored
folder_last_checkpoints = fitfolder + 'checkpoints_last/'

# folder where the checkpoints of the loaded model are stored
folder_loaded_checkpoints = fitfolder + 'checkpoints_loaded/'

# folder where data of the current run is stored
folder_run = fitfolder + 'current_run/'

# folder where the results of the last runs are stored
folder_results_ae = fitfolder + "results_ae/"
folder_results_siam = fitfolder + "results_siam/"

folder_plots = resultsfolder + "plots/"
folder_preprocessed_data = folder_datacache

foldername_model = "model"
foldername_plots = "plots"
foldername_checkpoints = "checkpoints"