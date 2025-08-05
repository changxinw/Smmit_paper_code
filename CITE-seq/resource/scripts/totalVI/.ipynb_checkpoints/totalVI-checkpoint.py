import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import anndata as ad
from scipy.io import mmread
from scipy.sparse import csr_matrix
import scanpy as sc
import scvi
import os,sys

def run_totalvi(dataset, lr = 0.004, batch_size=4096):
    save_path = "./%s_"%dataset  ## path to save results
    # if not os.path.isdir(save_path):
    #     os.mkdir(save_path)
    print("Load %s"%dataset)
    data_path = "../../datasets/%s/"%dataset ## path to data
    adata = sc.read_h5ad("%s/obj_arna.h5ad"%data_path)
    # sc.pp.filter_genes(adata, min_cells=adata.obs.shape[0]*0.01)
    print(adata)
    # sc.pp.filter_cells(adata, min_counts=500)
    # sc.pp.filter_cells(adata, max_counts=10000)
    adt = sc.read_h5ad("%s/obj_adt.h5ad"%data_path)
    # sc.pp.filter_cells(adt, min_counts= 35)
    # sc.pp.filter_cells(adt, max_counts = 75)
    # sc.pp.filter_genes(adt, min_cells=adt.obs.shape[0]*0.01)
    # adt = adt[:, adt.X.toarray().sum(axis = 0) > 10]
    cells = np.intersect1d(adata.obs.index, adt.obs.index)
    print(len(cells))
    adata = adata[cells, :].copy()
    adt = adt[cells, :].copy()
    # print(adt.X.sum(axis = 0))
    # print(adt.X.shape)
    # print(adata.X[0:10, 0:10].toarray())
    # print(adt.X[0:10, 0:10].toarray())
    print("Merge RNA and ADT data")
    adata.obsm['protein_expression'] = adt.to_df()
    del adt
    # batch = np.array(adata.obs['batch'])
    # print("setup TotalVI model")
    print(adata)
    print("Train %s model"%dataset)
    sc.pp.highly_variable_genes(
        adata,
        batch_key="batch",
        flavor="seurat_v3",
        n_top_genes=4000,
        subset=True
    )
    scvi.model.TOTALVI.setup_anndata(adata, batch_key="batch", protein_expression_obsm_key="protein_expression")
    model = scvi.model.TOTALVI(
        adata,
        override_missing_proteins=True,
        latent_distribution="normal",
        n_layers_decoder=2
    )
    model.train(batch_size=batch_size, lr=lr)#, adversarial_mixing = False, accelerator="cuda"
    ### get result
    print("Get %s result"%dataset)
    # model.get_latent_representation()
    latent = model.get_latent_representation()
    res_df = pd.DataFrame(latent)
    res_df.index = adata.obs.index
    res_df.to_csv(save_path + "latent_totalVI.csv")
# run_totalvi("Dataset5", batch_size=4096)


dataset = sys.argv[1]
run_totalvi(dataset)