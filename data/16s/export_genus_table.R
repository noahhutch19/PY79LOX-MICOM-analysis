#!/usr/bin/env Rscript
# Export genus-level abundance table for MICOM
# =============================================
# Loads DADA2 seqtab + taxa RDS files, builds phyloseq object,
# reports taxonomy completeness, removes contaminants and unassigned genera,
# applies family-level fallback to AGORA2 catch-all models where possible,
# agglomerates to genus level, exports relative abundance CSV.
#
# Family-level fallback strategy:
#   - Muribaculaceae (dominant mouse family, ~27% reads) → Muribaculum
#     (type genus of Muribaculaceae; AGORA2 RefSeq name)
#   - Lachnospiraceae, Ruminococcaceae, Erysipelotrichaceae, Enterobacteriaceae
#     → unclassified_<Family> (AGORA2 catch-all models)
#   - All other unassigned-genus ASVs → dropped (reported)
#
# Input:
#   data/16s/lox-seqtab.rds
#   data/16s/lox-taxa.rds
#
# Output:
#   data/16s/genus_abundance_table.csv   (samples x genera, relative abundance)
#   data/16s/genus_export_report.txt

suppressPackageStartupMessages({
  library(phyloseq)
  library(dplyr)
  library(tibble)
  library(readr)
})

# =============================================================================
# PATHS
# =============================================================================
args       <- commandArgs(trailingOnly = FALSE)
file_arg   <- sub("--file=", "", args[grep("--file=", args)])
script_dir <- if (length(file_arg) > 0 && nchar(file_arg) > 0) {
  dirname(normalizePath(file_arg))
} else {
  getwd()
}

seqtab_file <- file.path(script_dir, "lox-seqtab.rds")
taxa_file   <- file.path(script_dir, "lox-taxa-gg2.rds")
out_table   <- file.path(script_dir, "genus_abundance_table.csv")
out_report  <- file.path(script_dir, "genus_export_report.txt")

# =============================================================================
# FAMILY → AGORA2 GENUS FALLBACK MAP
# =============================================================================
# Keys: SILVA family names; Values: AGORA2 genus model names
FAMILY_TO_AGORA <- list(
  "Muribaculaceae"    = "Muribaculum",                  # type genus; covers ~27% reads
  "Lachnospiraceae"   = "unclassified_Lachnospiraceae", # AGORA2 catch-all
  "Ruminococcaceae"   = "unclassified_Ruminococcaceae", # AGORA2 catch-all
  "Erysipelotrichaceae" = "unclassified_Erysipelotrichaceae",
  "Enterobacteriaceae"  = "unclassified_Enterobacteriaceae"
)

cat(strrep("=", 70), "\n")
cat("16S: Export Genus-Level Abundance Table for MICOM\n")
cat(strrep("=", 70), "\n\n")

for (f in c(seqtab_file, taxa_file)) {
  if (!file.exists(f)) stop("File not found: ", f)
}

# =============================================================================
# LOAD & BUILD PHYLOSEQ
# =============================================================================
cat("[1] Loading RDS files...\n")
seqtab <- readRDS(seqtab_file)
taxa   <- readRDS(taxa_file)

cat(sprintf("  seqtab: %d samples x %d ASVs\n", nrow(seqtab), ncol(seqtab)))
cat(sprintf("  taxa:   %d ASVs x %d ranks (%s)\n",
            nrow(taxa), ncol(taxa), paste(colnames(taxa), collapse=", ")))

# Strip GTDB-style prefixes (g__, f__, o__, c__, p__, d__) if present
if (any(grepl("^g__", taxa[, "Genus"], ignore.case = FALSE), na.rm = TRUE)) {
  cat("  Detected GG2/GTDB taxonomy — stripping rank prefixes (g__, f__, etc.)\n")
  for (col in colnames(taxa)) {
    taxa[, col] <- sub("^[a-z]__", "", taxa[, col])
  }
}

ps <- phyloseq(
  otu_table(seqtab, taxa_are_rows = FALSE),
  tax_table(taxa)
)

# =============================================================================
# REMOVE CONTAMINANTS
# =============================================================================
cat("\n[2] Removing contaminants (Mitochondria, Chloroplast)...\n")
tax_df <- as.data.frame(tax_table(ps))
contam_mask <- apply(tax_df, 1, function(row) {
  any(grepl("Mitochondria|Chloroplast", row, ignore.case = TRUE), na.rm = TRUE)
})
n_contam     <- sum(contam_mask)
contam_abund <- sum(taxa_sums(ps)[contam_mask]) / sum(taxa_sums(ps)) * 100
cat(sprintf("  Removed %d contaminant ASVs (%.2f%% of total reads)\n",
            n_contam, contam_abund))
ps <- prune_taxa(!contam_mask, ps)

total_reads <- sum(taxa_sums(ps))
tax_df      <- as.data.frame(tax_table(ps))

# =============================================================================
# TAXONOMY COMPLETENESS REPORT
# =============================================================================
cat("\n[3] Taxonomy completeness...\n")

has_genus  <- !is.na(tax_df$Genus) & tax_df$Genus != ""
n_with     <- sum(has_genus)
n_without  <- sum(!has_genus)
reads_with    <- sum(taxa_sums(ps)[has_genus])
reads_without <- sum(taxa_sums(ps)[!has_genus])

cat(sprintf("  ASVs with genus:    %d / %d (%.1f%%)\n",
            n_with, ntaxa(ps), n_with / ntaxa(ps) * 100))
cat(sprintf("  ASVs without genus: %d / %d (%.1f%%)\n",
            n_without, ntaxa(ps), n_without / ntaxa(ps) * 100))
cat(sprintf("  Reads with genus:    %.1f%%\n", reads_with / total_reads * 100))
cat(sprintf("  Reads without genus: %.1f%%\n", reads_without / total_reads * 100))

# Family breakdown for unassigned ASVs
no_genus_tax    <- tax_df[!has_genus, ]
no_genus_reads  <- taxa_sums(ps)[!has_genus]
family_summary  <- data.frame(
  Family = no_genus_tax$Family,
  reads  = as.numeric(no_genus_reads),
  stringsAsFactors = FALSE
) %>%
  group_by(Family) %>%
  summarise(n_asvs = n(), reads = sum(reads), .groups = "drop") %>%
  mutate(pct_total = reads / total_reads * 100) %>%
  arrange(desc(reads))

cat("\n  Unassigned-genus families (top 15):\n")
cat(sprintf("  %-40s %5s %8s %8s %s\n",
            "Family", "ASVs", "Reads", "% total", "AGORA2 mapping"))
for (i in seq_len(min(15, nrow(family_summary)))) {
  fam   <- family_summary$Family[i]
  fam_d <- ifelse(is.na(fam), "<NA>", fam)
  amap  <- if (!is.na(fam) && fam %in% names(FAMILY_TO_AGORA)) {
    FAMILY_TO_AGORA[[fam]]
  } else { "— dropped" }
  cat(sprintf("  %-40s %5d %8d %7.2f%%  %s\n",
              fam_d, family_summary$n_asvs[i],
              family_summary$reads[i], family_summary$pct_total[i], amap))
}

# =============================================================================
# APPLY FAMILY FALLBACK: inject AGORA genus into tax table
# =============================================================================
cat("\n[4] Applying family-level fallback mappings...\n")

# Make a mutable copy of the tax table
new_tax <- tax_df
n_mapped      <- 0
reads_mapped  <- 0
map_details   <- list()

for (fam in names(FAMILY_TO_AGORA)) {
  agora_genus  <- FAMILY_TO_AGORA[[fam]]
  target_asvs  <- !has_genus & !is.na(new_tax$Family) & new_tax$Family == fam
  n_asvs_fam   <- sum(target_asvs)
  reads_fam    <- sum(taxa_sums(ps)[target_asvs])
  if (n_asvs_fam == 0) next

  new_tax$Genus[target_asvs] <- agora_genus
  n_mapped     <- n_mapped + n_asvs_fam
  reads_mapped <- reads_mapped + reads_fam
  map_details[[fam]] <- list(n = n_asvs_fam, reads = reads_fam,
                              agora = agora_genus)
  cat(sprintf("  %-40s → %-40s (%d ASVs, %.1f%% reads)\n",
              fam, agora_genus, n_asvs_fam, reads_fam / total_reads * 100))
}

cat(sprintf("  Total mapped via fallback: %d ASVs (%.1f%% of total reads)\n",
            n_mapped, reads_mapped / total_reads * 100))

# Update tax table in phyloseq
tax_table(ps) <- tax_table(as.matrix(new_tax))
tax_df_new <- as.data.frame(tax_table(ps))

# Final genus assignment counts
has_genus_final  <- !is.na(tax_df_new$Genus) & tax_df_new$Genus != ""
reads_final_with <- sum(taxa_sums(ps)[has_genus_final])
reads_final_drop <- sum(taxa_sums(ps)[!has_genus_final])

cat(sprintf("\n  After fallback:\n"))
cat(sprintf("  Reads retained (genus assigned): %.1f%%\n",
            reads_final_with / total_reads * 100))
cat(sprintf("  Reads dropped (no genus/fallback): %.1f%%\n",
            reads_final_drop / total_reads * 100))

if (reads_final_drop / total_reads > 0.10) {
  cat("  *** WARNING: >10% reads still unassigned after fallback ***\n")
}

# =============================================================================
# AGGLOMERATE TO GENUS
# =============================================================================
cat("\n[5] Agglomerating to genus level...\n")
ps_genus <- prune_taxa(has_genus_final, ps)
ps_genus <- tax_glom(ps_genus, taxrank = "Genus", NArm = TRUE)
cat(sprintf("  %d genus-level taxa\n", ntaxa(ps_genus)))

# =============================================================================
# EXPORT RELATIVE ABUNDANCE TABLE
# =============================================================================
cat("\n[6] Exporting relative abundance table...\n")
ps_rel   <- transform_sample_counts(ps_genus, function(x) x / sum(x))
otu_rel  <- as.data.frame(otu_table(ps_rel))
tax_out  <- as.data.frame(tax_table(ps_genus))
genus_names <- tax_out$Genus

# Handle any remaining duplicates
if (any(duplicated(genus_names))) {
  cat("  NOTE: Disambiguating duplicate genus names with family prefix\n")
  dups <- duplicated(genus_names) | duplicated(genus_names, fromLast = TRUE)
  genus_names[dups] <- paste0(tax_out$Family[dups], "_", genus_names[dups])
}

colnames(otu_rel) <- genus_names
out_df <- otu_rel %>% rownames_to_column("sample_id")

write_csv(out_df, out_table)
cat(sprintf("  Saved: %s\n", out_table))
cat(sprintf("  Dimensions: %d samples x %d genera\n",
            nrow(out_df), ncol(out_df) - 1))

# =============================================================================
# WRITE REPORT
# =============================================================================
map_lines <- character(0)
for (fam in names(map_details)) {
  d <- map_details[[fam]]
  map_lines <- c(map_lines,
    sprintf("  %-40s → %-40s (%d ASVs, %.1f%% reads)",
            fam, d$agora, d$n, d$reads / total_reads * 100))
}

report <- c(
  strrep("=", 70),
  "16S Genus-Level Export Report for MICOM",
  strrep("=", 70),
  "",
  sprintf("Input: %d samples x %d ASVs (after contaminant removal)", nsamples(ps), ntaxa(ps)),
  "",
  "--- Taxonomy Completeness (before fallback) ---",
  sprintf("  ASVs with genus:    %d (%.1f%%)", n_with, n_with / ntaxa(ps) * 100),
  sprintf("  ASVs without genus: %d (%.1f%%)", n_without, n_without / ntaxa(ps) * 100),
  sprintf("  Reads with genus:   %.1f%%", reads_with / total_reads * 100),
  sprintf("  Reads without genus: %.1f%%", reads_without / total_reads * 100),
  "",
  "--- Family-Level Fallback Mappings Applied ---",
  map_lines,
  sprintf("  Total recovered: %.1f%% of reads", reads_mapped / total_reads * 100),
  "",
  "--- Final Output ---",
  sprintf("  Reads retained: %.1f%%", reads_final_with / total_reads * 100),
  sprintf("  Reads dropped:  %.1f%%", reads_final_drop / total_reads * 100),
  sprintf("  Genera in table: %d", ncol(out_df) - 1),
  sprintf("  Samples in table: %d", nrow(out_df)),
  "",
  "NOTE: Muribaculaceae ASVs mapped to Muribaculum (AGORA2 RefSeq name for",
  "  the type genus of Muribaculaceae, formerly S24-7 family). Family-level",
  "  Lachnospiraceae/Ruminococcaceae mapped to AGORA2 unclassified_ catch-alls.",
  "  Acknowledge in methods: genus-level 16S assignment was incomplete;",
  "  family-level fallback used for dominant unresolved families."
)
writeLines(report, out_report)
cat(sprintf("  Report: %s\n", out_report))
cat("\n[DONE]\n")
