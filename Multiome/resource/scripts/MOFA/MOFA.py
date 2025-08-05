import numpy as np
import pandas as pd
import scanpy as sc
import anndata as ad
import muon as mu
from scipy.io import mmread
from scipy.sparse import csr_matrix
import os, sys, time
from muon import MuData
import importlib
# sys.path.append(".")
# sys.path.append("./mofapy2/")
import mofapy2

# from LoadData import load_data

# import psutil
# import time

import warnings
warnings.filterwarnings("ignore")

# groups = ["10p", "20p", "30p", "40p", "50p", "60p", "70p", "80p", "90p", "100p"]
# res_df = pd.DataFrame(np.zeros(shape = [10, 4]), 
#                       index = groups, 
#                       columns = ["rss", "vms", "data", "time"])

def run_mofa(dataset):
    print(dataset)
    save_path = "./%s_"%dataset
    # if not os.path.isdir(save_path):
    #     os.mkdir(save_path)
    print("Load %s"%dataset)
    rna = sc.read_h5ad("../../datasets/Dataset2/%s/obj_arna.h5ad"%dataset)
    atac = sc.read_h5ad("../../datasets/Dataset2/%s/obj_atac.h5ad"%dataset)
    # print(atac.X.shape)
    ### rna processing
    rna.layers['counts'] = rna.X.copy()
    sc.pp.normalize_total(rna, target_sum=1e4)
    sc.pp.log1p(rna)
    rna.layers['lognorm'] = rna.X.copy()
    sc.pp.highly_variable_genes(rna, min_mean=0.02, max_mean=4, min_disp=0.5)
    sc.pp.scale(rna, max_value=10)
    ### atac processing
    atac.layers["counts"] = atac.X.copy()
    sc.pp.normalize_total(atac, target_sum=1e4)
    sc.pp.log1p(atac)
    atac.layers["lognorm"] = atac.X.copy()
    sc.pp.highly_variable_genes(atac, min_mean=0.05, max_mean=1.5, min_disp=.5)
    sc.pp.scale(atac, max_value=10)
    ### Model part
    mdata = MuData({'rna': rna, 'atac': atac})
    mdata.obs['batch'] = rna.obs['batch'].copy()
    del rna, atac
    mu.tl.mofa(mdata, use_var=None, groups_label="batch", gpu_mode=False, save_data=False)    
    res_df = pd.DataFrame(mdata.obsm['X_mofa'])
    res_df.index = mdata.obs.index
    res_df.to_csv(save_path + "latent_MOFA.csv")
# run_mofa("10p")

dataset = sys.argv[1]
run_mofa(dataset)