from scipy.io import mmread
from scipy.sparse import csr_matrix
import scarches as sca
import scanpy as sc
import anndata as ad
import numpy as np
import pandas as pd
import muon
import gdown
import os, sys, time
# import importlib
# importlib.reload(sca)
# import psutil
# import time
# import gc

import warnings
warnings.filterwarnings("ignore")

# groups = ["10p", "20p", "30p", "40p", "50p", "60p", "70p", "80p", "90p", "100p"]
# res_df = pd.DataFrame(np.zeros(shape = [10, 4]), 
#                       index = groups, 
#                       columns = ["rss", "vms", "data", "time"])
# res_df = pd.read_csv("./results/Dataset2/Multigrate_result.csv", index_col = 0)
# # groups[5:]
# groups = res_df.index[res_df["rss"]==0].to_list()
# groups

def run_multigrate(dataset, batch_size = 128):
    print(dataset)
    save_path = "./%s_"%dataset
    # if not os.path.isdir(save_path):
    #     os.mkdir(save_path)
    print("Load %s"%dataset)
    rna = sc.read_h5ad("../../datasets/Dataset2/%s/obj_arna.h5ad"%dataset)
    atac = sc.read_h5ad("../../datasets/Dataset2/%s/obj_atac.h5ad"%dataset)
    # print(atac.X.shape)    
    # print(rna.X[0:10, 0:10].toarray())
    # print(atac.X[0:10, 0:10].toarray())
    ### process RNA
    print("Load %s RNA"%dataset)
    rna.layers['counts'] = rna.X.copy()
    sc.pp.highly_variable_genes(
        rna,
        batch_key="batch",
        flavor="seurat_v3",
        n_top_genes=4000,
        subset=True
    )
    rna = rna[:, rna.var.highly_variable].copy()
    # sc.pp.normalize_total(rna, target_sum=1e4)
    # sc.pp.log1p(rna)
    # rna.layers['log-norm'] = rna.X.copy()
    rna_list = [rna[rna.obs['batch'] == i].copy() for i in rna.obs['batch'].unique()]
    del rna
    ### process ATAC
    print("Load %s ATAC"%dataset)
    atac.layers['counts'] = atac.X.copy()
    sc.pp.normalize_total(atac, target_sum=1e4)
    sc.pp.log1p(atac)
    atac.layers['log-norm'] = atac.X.copy()
    atac_list = [atac[atac.obs['batch'] == i].copy() for i in atac.obs['batch'].unique()]
    del atac
    ### process model
    adata = sca.models.organize_multiome_anndatas(
    adatas = [rna_list, atac_list],    # a list of anndata objects per modality, RNA-seq always goes first
    layers = [['counts']*len(rna_list), ['log-norm']*len(atac_list)], # if need to use data from .layers, if None use .X
    )
    print(adata)
    print("Train %s model"%dataset)
    sca.models.MultiVAE.setup_anndata(
        adata,
        categorical_covariate_keys=['batch'],
        rna_indices_end=4000,
    )
    
    model = sca.models.MultiVAE(
        adata,
        losses=['nb', 'mse'],
        loss_coefs={'kl': 1e-1,
                   'integ': 3000,},
        integrate_on='batch',
        mmd='marginal',
        # batch_size = batch_size
    )
    model.train(batch_size = batch_size)
    ### get result
    print("Get %s result"%dataset)
    model.get_latent_representation()
    latent = adata.obsm['latent'].copy()
    res_df = pd.DataFrame(latent)
    res_df.index = adata.obs.index
    res_df.to_csv(save_path + "latent_Multigrate.csv")
# run_multigrate("20p")

dataset = sys.argv[1]
if dataset == "10p":
    batch_size = 64
else:
    batch_size = 128
run_multigrate(dataset, batch_size)
