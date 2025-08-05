library(GenomicRanges)
# library(rliger)
library(Seurat)
library(stringr)
library(Matrix)
library(Signac)
library(harmony)
# library(profvis)
# library(htmlwidgets)
# library(pandoc)

# source("/hpc/group/jilab/changxin/project/fundation_model_multiome/clip.r")
source("/hpc/group/jilab/changxin/project/fundation_model_multiome/Smmit.r")

run_smmit = function(dataset){
    save_path = paste0("./", dataset, "_")
    data_path = paste0("../../datasets/Dataset2/", dataset, "/")
    
    obj_all = readRDS(paste0(data_path, "/obj_arna.rds"))
    obj_atac = readRDS(paste0(data_path, "/obj_atac.rds"))
    obj_all[['ATAC']] = obj_atac[["ATAC"]]
    rm(obj_atac)
    obj_all = smmit(obj_all, "RNA_ATAC")
}

options(echo=TRUE) # if you want see commands in output file
args <- commandArgs(trailingOnly = TRUE)
print(args)

run_smmit(args[1])