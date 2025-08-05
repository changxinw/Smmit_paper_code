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

import warnings
warnings.filterwarnings("ignore")


def run_multigrate(dataset):
    save_path = "./%s_"%dataset
    print("Load %s"%dataset)
    rna = sc.read_h5ad("../../datasets/%s/obj_vrna.h5ad"%dataset)
    adt = sc.read_h5ad("../../datasets/%s/obj_adt.h5ad"%dataset)
    # print(adt.X.shape)    
    # print(rna.X[0:10, 0:10].toarray())
    # print(adt.X[0:10, 0:10].toarray())
    ### process RNA
    print("Load %s RNA"%dataset)
    rna.layers['counts'] = rna.X.copy()
    sc.pp.normalize_total(rna, target_sum=1e4)
    sc.pp.log1p(rna)
    rna.layers['log-norm'] = rna.X.copy()
    rna_list = [rna[rna.obs['batch'] == i].copy() for i in rna.obs['batch'].unique()]
    del rna
    ### process ADT
    print("Load %s ADT"%dataset)
    adt.layers['counts'] = adt.X.copy()
    muon.prot.pp.clr(adt)
    adt.layers['clr'] = adt.X.copy()
    adt_list = [adt[adt.obs['batch'] == i].copy() for i in adt.obs['batch'].unique()]
    del adt
    ### process model
    adata = sca.models.organize_multiome_anndatas(
    adatas = [rna_list, adt_list],    # a list of anndata objects per modality, RNA-seq always goes first
    layers = [['counts']*len(rna_list), ['clr']*len(adt_list)], # if need to use data from .layers, if None use .X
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
        # losses=['nb', 'mse', 'mse'],
        losses=['nb', 'mse'],
    
        loss_coefs={'kl': 1e-1,
                   'integ': 3000,
                   },
        integrate_on='batch',
        mmd='marginal',
    )
    model.train()
    ### get result
    print("Get %s result"%dataset)
    model.get_latent_representation()
    latent = adata.obsm['latent'].copy()
    res_df = pd.DataFrame(latent)
    res_df.index = adata.obs.index
    res_df.to_csv(save_path + "latent_Multigrate.csv")
# run_multigrate("Dataset5")

dataset = sys.argv[1]
# if dataset == "10p":
#     batch_size = 64
# else:
#     batch_size = 128
run_multigrate(dataset) #, batch_size = 256