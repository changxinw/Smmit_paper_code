library(GenomicRanges)
# library(rliger)
library(Seurat)
library(stringr)
library(Matrix)
library(Signac)
library(harmony)

source("/hpc/group/jilab/changxin/project/fundation_model_multiome/Smmit.r")



run_smmit = function(dataset){
    save_path = paste0("./", dataset)
    data_path = paste0("../../datasets/", dataset, "/")
    obj_all = readRDS(paste0(data_path, "/obj_vrna.rds"))
    obj_adt = readRDS(paste0(data_path, "/obj_adt.rds"))
    obj_all[["ADT"]] = obj_adt[["ADT"]]
    rm(obj_adt)
    obj_smmit = smmit(obj_all, "RNA_ADT")
}

options(echo=TRUE) # if you want see commands in output file
args <- commandArgs(trailingOnly = TRUE)
print(args)

run_smmit(args[1])