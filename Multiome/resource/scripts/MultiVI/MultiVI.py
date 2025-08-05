from scipy.io import mmread
from scipy.sparse import csr_matrix
import anndata as ad
import pandas as pd
import scvi
import numpy as np
import scanpy as sc
scvi.settings.seed = 420
import os, sys, time

# import psutil
import warnings
warnings.filterwarnings("ignore")

# groups = ["10p", "20p", "30p", "40p", "50p", "60p", "70p", "80p", "90p", "100p"]
# res_df = pd.DataFrame(np.zeros(shape = [10, 4]), 
#                       index = groups, 
#                       columns = ["rss", "vms", "data", "time"])

# res_df = pd.read_csv("./results/Dataset2/MultiVI_result.csv", index_col = 0)
# groups = res_df.index[res_df["rss"]==0].to_list()
# groups
# groups[5:]


def run_MultiVI(dataset):
    save_path = "./%s_"%dataset
    # batch_size = 256
    rna = sc.read_h5ad("../../datasets/Dataset2/%s/obj_arna.h5ad"%dataset)
    sc.pp.highly_variable_genes(
        rna,
        batch_key="batch",
        flavor="seurat_v3",
        n_top_genes=4000,
        subset=True
    )
    atac = sc.read_h5ad("../../datasets/Dataset2/%s/obj_atac.h5ad"%dataset)
    cells = rna.obs.index
    n_genes = len(rna.var_names)
    n_regions = len(atac.var_names)
    ### merge data
    adata_paired = ad.concat([rna.copy().T, atac.copy().T]).T
    adata_paired.obs = adata_paired.obs.join(rna.obs[["batch"]])
    adata_paired.obs["modality"] = "paired"
    adata_mvi = scvi.data.organize_multiome_anndatas(adata_paired)
    adata_mvi.layers["counts"] = adata_mvi.X.copy()
    del rna, atac, adata_paired 
    ### model
    scvi.model.MULTIVI.setup_anndata(
        adata_mvi,
        batch_key="modality",
        categorical_covariate_keys=["batch"],
        layer="counts",
    )
    mvi = scvi.model.MULTIVI(
        adata_mvi,
        n_genes=n_genes,
        n_regions=n_regions,
    )
    ### The setting is enough for A5000
    mvi.train() #batch_size = batch_size
    ### get result
    latent = mvi.get_latent_representation()
    res_df = pd.DataFrame(latent)
    res_df.index = cells
    res_df.to_csv(save_path + "latent_MultiVI.csv")
    # return(False)

dataset = sys.argv[1]
run_MultiVI(dataset)