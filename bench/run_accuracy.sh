#!/bin/bash
# Accuracy against known truth (replicated simulations). Writes a table to stdout.
# usage: run_accuracy.sh [nrep]   (default 40)
R=$(dirname $0)/replicates.sh
n=${1:-40}
base="--n 2000 --m 5000"
echo "== A. correctly specified single-trait model (targets known exactly; h2 = 0.5) =="
$R A_krylov  $n "$base --h2 0.5 --causal 1 --exact-model" "--fit --engine krylov" "" h2_target_tr1
$R A_pcg  $n "$base --h2 0.5 --causal 1 --exact-model" "--fit --engine pcg" "" h2_target_tr1
$R A_he   $n "$base --h2 0.5 --causal 1 --exact-model" "--moments" "" h2_target_tr1
echo "== B. bivariate model: genetic correlation (target 0.6), 20% / 30% missing phenotypes handled by PCG =="
$R B_rg_krylov $n "$base --traits 2 --h2 0.5 0.4 --rg 0.6 --re 0.2 --causal 1 --exact-model" "--trait 1,2 --fit --engine krylov" '^rG' rg_target_tr12
$R B_rg_pcg_missing $n "$base --traits 2 --h2 0.5 0.4 --rg 0.6 --re 0.2 --causal 1 --exact-model --pheno-miss 0.2 0.3" "--trait 1,2 --fit --engine pcg" '^rG' rg_target_tr12
$R B_rg_he  $n "$base --traits 2 --h2 0.5 0.4 --rg 0.6 --re 0.2 --causal 1 --exact-model" "--trait 1,2 --moments" '^rG' rg_target_tr12
echo "== C. binary trait, prevalence 0.2, liability-scale h2 (target 0.5) =="
$R C_binary $n "--n 4000 --m 5000 --h2 0.5 --causal 1 --exact-model --prevalence 0.2" "--fit --pop-prevalence 0.2" 'Vp_L' h2_target_tr1
echo "== D. LD- and MAF-dependent architecture (alpha=-0.25, causal variants depleted in high-LD blocks) =="
arch="--n 3000 --m 8000 --h2 0.5 --alpha -0.25 --ld-dep -0.9 --causal 0.4"
$R D_single_grm $n "$arch" "--fit" "" h2_realized_tr1
$R D_ldms       $n "$arch" "--fit --strata-ld 4 --strata-maf 0.1,0.25" '^Sum of' h2_realized_tr1
$R D_ldak_alpha $n "$arch" "--fit --ld-weights --alpha -0.25" "" h2_realized_tr1
echo "== E. population structure (3 populations, Fst 0.05, phenotype mean differs by population) =="
pop="$base --h2 0.4 --npop 3 --fst 0.05 --pop-effect 0.6"
$R E_no_pcs $n "$pop" "--fit" "" h2_realized_tr1
$R E_pcs    $n "$pop" "--fit --adjust-pcs 4" "" h2_realized_tr1
echo "== F. genotype-by-environment interaction (GxE variance 0.2) =="
$R F_gxe $n "$base --h2 0.4 --gxe 0.2" "--fit --test-component 2" '^V\(G2\)/Vp' h2gxe_realized_tr1
echo "== G. 5% missing genotypes (phenotypes generated from the true genotypes; target h2 = 0.5) =="
$R G_missing_pairwise $n "$base --h2 0.5 --causal 1 --exact-model --miss 0.05" "--fit --engine krylov" "" h2_target_tr1
$R G_missing_mean $n "$base --h2 0.5 --causal 1 --exact-model --miss 0.05" "--fit --missing mean" "" h2_target_tr1
$R G_missing_mean-fixdiag $n "$base --h2 0.5 --causal 1 --exact-model --miss 0.05" "--fit --missing mean-fixdiag" "" h2_target_tr1
$R G_strongLD_pairwise $n "$base --h2 0.5 --causal 1 --exact-model --miss 0.05 --ld-block 400" "--fit" "" h2_target_tr1
$R G_strongLD_mean $n "$base --h2 0.5 --causal 1 --exact-model --miss 0.05 --ld-block 400" "--fit --missing mean" "" h2_target_tr1
echo "== H. rare-variant panel (80% of variants with MAF 0.2-1%, stored as carrier lists) =="
$R H_rare $n "--n 3000 --m 12000 --h2 0.5 --rare-frac 0.8 --causal 1 --exact-model" "--fit" "" h2_target_tr1
