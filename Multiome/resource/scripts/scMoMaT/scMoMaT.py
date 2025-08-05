from scipy.io import mmread
from scipy.sparse import csr_matrix
import anndata as ad
import pandas as pd
import numpy as np
import scanpy as sc
import time
import torch
import scmomat
import sys, os
# from LoadData import load_data

def run_scMoMaT(dataset, batch_size = 0.1):
    save_path = "./%s_"%dataset  ## path to raw data
    adata_RNA = sc.read_h5ad("../../datasets/Dataset2/%s/obj_arna.h5ad"%dataset)
    adata_ATAC = sc.read_h5ad("../../datasets/Dataset2/%s/obj_atac.h5ad"%dataset)
    cells = adata_RNA.obs.index
    feats_name = {"rna": adata_RNA.var_names, "atac": adata_ATAC.var_names}
    subsample = 10
    batches = adata_RNA.obs['batch'].unique()
    rna_list = [adata_RNA[adata_RNA.obs['batch'] == i].copy() for i in batches]
    atac_list = [adata_ATAC[adata_ATAC.obs['batch'] == i].copy() for i in batches]
    del adata_ATAC, adata_RNA
    counts_rna = [scmomat.preprocess(i.X.toarray(), modality = "RNA", log = False) for i in rna_list]
    counts_atac = [scmomat.preprocess(i.X.toarray(), modality = "ATAC") for i in atac_list]
    del rna_list, atac_list
    # CREATE THE COUNTS OBJECT
    counts = {"feats_name": feats_name, "nbatches": len(batches), "rna":counts_rna, "atac": counts_atac}
    del counts_rna, counts_atac
    ### Model part
    ## Step 2: training scMoMaT
    #------------------------------------------------------------------------------------------------------------------------------------
    # NOTE: Number of latent dimensions, key hyper-parameter, 20~30 works for most of the cases.
    K = 30
    #------------------------------------------------------------------------------------------------------------------------------------
    # NOTE: Here we list other parameters in the function for illustration purpose, most of these parameters are set as default value.
    # weight on regularization term, default value
    lamb = 0.001
    # number of total iterations, default value
    T = 4000
    # print the result after each ``interval'' iterations, default value
    interval = 1000
    # batch size for each iteraction, default value
    # batch_size = 0.2
    # learning rate, default value
    lr = 1e-2
    # random seed, default value
    seed = 0
    # running device, can be CPU or GPU
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    
    #------------------------------------------------------------------------------------------------------------------------------------
    # batch_size = 128 / len(cells)
    model = scmomat.scmomat_model(counts = counts, K = K, batch_size = batch_size, interval = interval, lr = lr, lamb = lamb, seed = seed, device = device)
    losses = model.train_func(T = T)
    zs = model.extract_cell_factors() #this is a list
    # end_time = time.time()
    # print("running time: " + str(end_time - start_time) + ' s')
    latent = np.vstack(zs)
    # print(latent.shape)
    res_df = pd.DataFrame(latent)
    res_df.index = cells
    res_df.to_csv(save_path + "latent_scMoMaT.csv")

dataset = sys.argv[1]
# batch_size = sys.argv[2]
run_scMoMaT(dataset, 0.1)
    