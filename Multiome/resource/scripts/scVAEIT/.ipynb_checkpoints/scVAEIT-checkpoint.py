import os
import sys
sys.path.append("/hpc/group/jilab/changxin/project/fundation_model_multiome/clip/MultiomeBenchmarking/code/Integration/pipeline/scVAEIT/")
from VAEIT import scVAEIT
import anndata as ad
import numpy as np
import pandas as pd
import scipy as sp
import scipy.sparse
import h5py
import tensorflow as tf
import tensorflow_probability as tfp
import scanpy as sc

from tensorflow.keras.layers import Layer, Dense, BatchNormalization, LeakyReLU
from tensorflow.keras.utils import Progbar

tfd = tfp.distributions

import matplotlib.pyplot as plt
from types import SimpleNamespace
from sklearn.model_selection import train_test_split

from types import SimpleNamespace

from scipy.sparse import csr_matrix, coo_matrix, csc_matrix,lil_matrix
from scipy.io import mmread, mmwrite
# sys.path.append("../")

# from scVAEIT.VAEIT import scVAEIT
import time


def run_scVAEIT(dataset, batch_size):
    save_path = "./%s_"%dataset
    adata_RNA = sc.read_h5ad("../../datasets/Dataset2/%s/obj_arna.h5ad"%dataset)
    adata_ATAC = sc.read_h5ad("../../datasets/Dataset2/%s/obj_atac.h5ad"%dataset)
    cell_index = adata_RNA.obs.index
    batch_id = adata_RNA.obs['batch'].unique()
    batches = []
    for i in range(len(batch_id)):
        batches = batches + [i]*adata_RNA[adata_RNA.obs["batch"] == batch_id[i]].shape[0]
    batches = np.array(batches)
    batches = batches.reshape((batches.shape[0], 1))
    ### get rna data
    sc.pp.highly_variable_genes(
        adata_RNA,
        batch_key="batch",
        flavor="seurat_v3",
        n_top_genes=4000,
        subset=False )
    sc.pp.normalize_total(adata_RNA, target_sum=1e4)
    sc.pp.log1p(adata_RNA)
    adata_RNA = adata_RNA[:, adata_RNA.var.highly_variable].copy()
    X = adata_RNA.X.toarray()
    ### get atac data
    id_peak_XY = ~(np.char.startswith(adata_ATAC.var_names.tolist(), 'chrX') | np.char.startswith(adata_ATAC.var_names.tolist(), 'chrY'))
    id_peak_chr = np.char.startswith(adata_ATAC.var_names.tolist(), 'chr')
    adata_ATAC = adata_ATAC[:,id_peak_XY&id_peak_chr]
    chunk_atac = np.array([
        np.sum(np.char.startswith(adata_ATAC.var_names.tolist(), 'chr%d-'%i)) for i in range(1, 23) #people is 23 and mouse is 20
        ], dtype=np.int32)
    gene_names = adata_RNA.var_names
    dim_input_arr = np.array([4000, adata_ATAC.shape[1]])
    print(dim_input_arr)
    print(chunk_atac)
    Z = adata_ATAC.X
    Z[Z>0.] = 1.
    Z = Z.toarray()
    data = np.c_[X, Z]
    del adata_ATAC, adata_RNA, X, Z
    ### get model prepared
    config = {
        'dim_input_arr': dim_input_arr,
        'dimensions':[256],
        'dim_latent':32,
        'dim_block': np.append([len(gene_names)], chunk_atac),
        'dist_block':['NB'] + ['Bernoulli' for _ in chunk_atac],
        'dim_block_enc':np.array([256] + [16 for _ in chunk_atac]),
        'dim_block_dec':np.array([256] + [16 for _ in chunk_atac]),
        'block_names':np.array(['rna'] + ['atac' for _ in range(len(chunk_atac))]),
        'uni_block_names':np.array(['rna','atac']),
        'dim_block_embed':np.array([32] + [2 for _ in range(len(chunk_atac))]),
        'beta_kl':1.,
        'beta_unobs':2./3.,
        'beta_modal':np.array([0.88, 0.12]),
        'beta_reverse':0.,
        "p_feat" : 0.2,
        "p_modal" : np.ones(2)/2
    }
    config = SimpleNamespace(**config)
    model = scVAEIT(config, data, None, batches)
    model.train(valid=False, verbose=True, batch_size = batch_size, checkpoint_dir='./checkpoint/')
    ### latent
    latent =  model.get_latent_z()
    res_df = pd.DataFrame(latent)
    res_df.index = cell_index
    res_df.to_csv(save_path + "latent_scVAEIT.csv")

dataset = sys.argv[1]
run_scVAEIT(dataset, 32)
