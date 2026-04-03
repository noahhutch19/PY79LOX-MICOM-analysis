#!/usr/bin/env Rscript
# Assign taxonomy to seqtab ASVs using Greengenes2 reference
# ===========================================================
# Usage:
#   Rscript assign_taxonomy_gg2.R <path/to/2022.10.backbone.v4.DADA2.RData>
#
# Output:
#   data/16s/lox-taxa-gg2.rds

suppressPackageStartupMessages({
  library(dada2)
})

args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 1) {
  stop("Usage: Rscript assign_taxonomy_gg2.R <path/to/GG2_DADA2.RData>\n")
}
gg2_ref <- args[1]
if (!file.exists(gg2_ref)) stop("GG2 reference not found: ", gg2_ref)

script_dir <- dirname(normalizePath(sub("--file=", "",
  commandArgs(trailingOnly=FALSE)[grep("--file=", commandArgs(trailingOnly=FALSE))]
)))
if (length(script_dir) == 0 || script_dir == "") script_dir <- getwd()

seqtab_file <- file.path(script_dir, "lox-seqtab.rds")
out_file    <- file.path(script_dir, "lox-taxa-gg2.rds")

cat("Loading seqtab...\n")
seqtab <- readRDS(seqtab_file)
cat(sprintf("  %d samples x %d ASVs\n", nrow(seqtab), ncol(seqtab)))

cat("Assigning taxonomy with Greengenes2 (this takes 10-30 min)...\n")
taxa_gg2 <- assignTaxonomy(
  seqtab,
  gg2_ref,
  multithread = TRUE,
  verbose     = TRUE
)

cat(sprintf("Done. Taxonomy ranks: %s\n", paste(colnames(taxa_gg2), collapse=", ")))

# Quick completeness check
genus_col <- intersect(c("Genus", "genus"), colnames(taxa_gg2))[1]
has_genus <- !is.na(taxa_gg2[, genus_col])
cat(sprintf("ASVs with genus assignment: %d / %d (%.1f%%)\n",
            sum(has_genus), nrow(taxa_gg2),
            sum(has_genus) / nrow(taxa_gg2) * 100))

saveRDS(taxa_gg2, out_file)
cat("Saved:", out_file, "\n")
