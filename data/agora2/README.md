# AGORA2 Database Files

This directory must contain two files before running the pipeline:

## 1. AGORA2 genus-level models

**File:** `agora201_refseq216_genus_1.qza`

Download from the MICOM documentation or the VMH database:
- https://micom.readthedocs.io/en/latest/agora.html

This study used AGORA2 v2.01 with RefSeq r216 genus-level models (504 genera).

## 2. EU Average Diet

**File:** `vmh_eu_average_agora.qza`

Download from the micom-dev media repository:
- https://github.com/micom-dev/media

This is the dietary medium used for all community growth simulations. No mouse-specific
or rodent chow diet file is publicly available in the MICOM ecosystem; the EU average
diet was used as the best available proxy and is acknowledged as a limitation in the methods.
