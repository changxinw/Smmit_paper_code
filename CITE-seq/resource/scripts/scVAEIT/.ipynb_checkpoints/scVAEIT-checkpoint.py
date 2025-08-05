import os
import sys, time
import numpy as np
import pandas as pd
import scipy as sp
import scipy.sparse
import h5py
import tensorflow as tf
import tensorflow_probability as tfp
import scanpy as sc
# sys.path.append("/hpc/group/jilab/changxin/project/fundation_model_multiome/clip/MultiomeBenchmarking/code/Integration/pipeline/") #scVAEIT
sys.path.append("/hpc/group/jilab/changxin/project/fundation_model_multiome/clip/MultiomeBenchmarking/code/Integration/pipeline/scVAEIT/") #scVAEIT

from VAEIT import scVAEIT #scVAEIT

from tensorflow.keras.layers import Layer, Dense, BatchNormalization, LeakyReLU
from tensorflow.keras.utils import Progbar

tfd = tfp.distributions

import matplotlib.pyplot as plt
from types import SimpleNamespace
from sklearn.model_selection import train_test_split

from types import SimpleNamespace

from scipy.sparse import csr_matrix, coo_matrix, csc_matrix,lil_matrix
from scipy.io import mmread, mmwrite


def run_scvaeit(dataset):
    save_path = "./%s_"%dataset  ## path to save results
    # if not os.path.isdir(save_path):
    #     os.mkdir(save_path)
    # print("Load %s"%dataset)
    data_path = "../../datasets/%s/"%dataset ## path to data
    ### RNA
    print("Process RNA")
    adata = sc.read_h5ad("%s/obj_arna.h5ad"%data_path)
    sc.pp.highly_variable_genes(
        adata,
        batch_key="batch",
        flavor="seurat_v3",
        n_top_genes=4000,
        subset=False
    )
    sc.pp.normalize_total(adata, target_sum=1e4)
    sc.pp.log1p(adata)
    adata = adata[:, adata.var.highly_variable].copy()
    print(adata)
    X = adata.X.toarray()
    cells = adata.obs.index
    ### batch information
    batch_id = adata.obs['batch'].unique()
    batches = []
    for i in range(len(batch_id)):
        batches = batches + [i]*adata[adata.obs["batch"] == batch_id[i]].shape[0]
    batches = np.array(batches)
    batches = batches.reshape((batches.shape[0], 1))
    ### ADT
    print("Process ADT")
    adt = sc.read_h5ad("%s/obj_adt.h5ad"%data_path)
    print(adt)
    sc.pp.normalize_total(adt, target_sum=1e4)
    sc.pp.log1p(adt)
    ### Prepare input data
    ADT_names = adt.var_names
    gene_names = adata.var_names
    dim_input_arr = np.array([len(gene_names),len(ADT_names)])
    print(dim_input_arr)
    Y = adt.X.toarray()
    print("Shape of X: ", X.shape)
    print("Shape of Y: ", Y.shape)
    del adata, adt
    data = np.c_[X, Y]
    del X, Y
    ### model    
    config = {
        'dim_input_arr': dim_input_arr,
        'dimensions':[256],
        'dim_latent':32,
        'dim_block': np.append([len(gene_names)], len(ADT_names)),
        'dist_block':['NB','NB'],
        'dim_block_enc':np.array([256, 128]),
        'dim_block_dec':np.array([256, 128]),
        'block_names':np.array(['rna', 'adt']),
        'uni_block_names':np.array(['rna','adt']),
        'dim_block_embed':np.array([32, 16]),
    
        'beta_kl':1.,
        'beta_unobs':2./3.,
        'beta_modal':np.array([0.15,0.85]),
        'beta_reverse':0.,
    
        "p_feat" : 0.2,
        "p_modal" : np.ones(2)/2,
    }
    config = SimpleNamespace(**config)
    model = scVAEIT(config, data, None, batches)
    del data
    model.train(valid=False, num_epoch=200, batch_size=64, save_every_epoch=5,
                verbose=True, checkpoint_dir='./checkpoint/'+dataset+'/')
    ### get result
    latent =  model.get_latent_z()
    res_df = pd.DataFrame(latent)
    res_df.index = cells
    res_df.to_csv(save_path + "latent_scVAEIT.csv")
# run_scvaeit("Dataset5")

dataset = sys.argv[1]
run_scvaeit(dataset)