#!/bin/bash
# streml integration tests: file formats, filters, method agreement, out-of-core, checkpoint/resume, GRM round trip.
# usage: integration.sh <build-dir> [work-dir]
B=${1:-build}
B=$(cd "$B" && pwd)
W=${2:-$(mktemp -d /tmp/streml_it.XXXXXX)}
mkdir -p "$W"; cd "$W" || exit 1
fails=0; n=0
ok()   { n=$((n+1)); echo "  [ OK ] $1"; }
bad()  { n=$((n+1)); fails=$((fails+1)); echo "  [FAIL] $1"; }
check() { if eval "$2"; then ok "$1"; else bad "$1"; fi; }
run()  { "$B/streml" "$@" > last.stdout 2>&1; }
h2()   { grep -E "^V\(G\)/Vp[[:space:]]" "$1" | cut -f2; }
# |a-b| <= tol
near() { awk -v a="$1" -v b="$2" -v t="$3" 'BEGIN{d=a-b; if(d<0)d=-d; exit !(d<=t)}'; }

echo "streml integration tests in $W"
"$B/streml-sim" --out d --n 1003 --m 3000 --traits 2 --h2 0.5 0.3 --rg 0.5 --seed 41 --rare-frac 0.4 --miss 0.01 --ld-block 100 --covar 1 > /dev/null || exit 1

# ---------- formats ----------
"$B/streml-convert" --bed d --out d_pv --to pgen > conv.log || exit 1
"$B/streml-convert" --bed d --out d_pf --to pgen-fixed >> conv.log || exit 1
"$B/streml-convert" --bed d --out d_b8 --to bgen --comp zlib --bits 8 >> conv.log || exit 1
"$B/streml-convert" --bed d --out d_b16 --to bgen --comp zstd --bits 16 --phased --bgi >> conv.log || exit 1
"$B/streml-convert" --bed d --out d_b11 --to bgen --comp none --bits 11 >> conv.log || exit 1
check "pgen writer exercised difflist, 1-bit and LD-compressed record types" "grep -q 'type1' conv.log && grep -q 'type2' conv.log && grep -q 'type3' conv.log && grep -q 'type4' conv.log && grep -q 'type6' conv.log"
run --bed d --write-freq --traits-file d.phen --fit --out f_bed;                              cut -f1-6 f_bed.frq > ref.frq
for spec in "pv:--pgen d_pv" "pf:--pgen d_pf" "b8:--bgen d_b8.bgen --bgen-sample d_b8.sample" "b16:--bgen d_b16.bgen --bgen-sample d_b16.sample" "b11:--bgen d_b11.bgen --bgen-sample d_b11.sample"; do
  tag=${spec%%:*}; args=${spec#*:}
  run $args --write-freq --traits-file d.phen --fit --out f_$tag
  check "format $tag: identical genotypes/frequencies as .bed" "cut -f1-6 f_$tag.frq | cmp -s - ref.frq"
  check "format $tag: identical REML estimate as .bed" "cmp -s f_$tag.hsq f_bed.hsq"
done
check "BGEN .bgi index was used" "grep -q 'using index' last.stdout || (run --bgen d_b16.bgen --bgen-sample d_b16.sample --write-freq --out tmp && grep -q 'using index' last.stdout)"
# dosages / INFO against the converter's independently computed expectations
"$B/streml-convert" --bed d --out d_d8 --to bgen --comp zlib --bits 8 --dosage-noise 0.4 >> conv.log
"$B/streml-convert" --bed d --out d_d16 --to bgen --comp zstd --bits 16 --phased --dosage-noise 0.3 >> conv.log
"$B/streml-convert" --bed d --out d_pd --to pgen --dosage-noise 0.6 >> conv.log
"$B/streml-convert" --bed d --out d_pfd --to pgen-fixed --dosage-noise 0.6 >> conv.log
for spec in "d8:--bgen d_d8.bgen --bgen-sample d_d8.sample" "d16:--bgen d_d16.bgen --bgen-sample d_d16.sample" "pd:--pgen d_pd" "pfd:--pgen d_pfd"; do
  tag=${spec%%:*}; args=${spec#*:}
  run $args --write-freq --keep-dosage --out g_$tag
  # join on variant id: |freq - dsum/(2n)| < 2e-3 (8-bit dosage quantisation), |info - expected| < 1e-3
  res=$(awk 'NR==FNR{e[$1]=$2/(2*$3); i[$1]=$4; next} FNR>1{d=$5-e[$2]; if(d<0)d=-d; if(d>mx)mx=d; if($7!="nan" && i[$2]!=""){q=$7-i[$2]; if(q<0)q=-q; if(q>mi)mi=q}; c++} END{printf "%d %.6f %.6f", c, mx, mi}' d_$tag.expect g_$tag.frq)
  set -- $res
  check "dosage $tag: $1 variants, max freq error $2, max INFO error $3" "[ \"$1\" -ge 2990 ] && near $2 0 0.002 && near $3 0 0.001"
done
run --bgen d_d8.bgen --bgen-sample d_d8.sample --write-freq --min-info 0.8 --out g_info
check "--min-info removes poorly imputed variants" "grep -q ' [1-9][0-9]* INFO' last.stdout"

# ---------- filters ----------
head -500 d.fam | cut -f1,2 > keep.txt; tail -100 d.fam | cut -f1,2 > rem.txt
awk 'NR%3==0{print $2}' d.bim > ext.txt; awk 'NR%2==0{print $2}' d.bim > exc.txt
run --bed d --keep-samples keep.txt --write-freq --out k1;     check "--keep-samples" "grep -q '500 individuals in the analysis' last.stdout"
run --bed d --drop-samples rem.txt --write-freq --out k2;    check "--drop-samples" "grep -q '903 individuals in the analysis' last.stdout"
run --bed d --keep-variants ext.txt --drop-variants exc.txt --write-freq --out k3;  check "--keep-variants/--drop-variants" "grep -q '500 after list/chromosome filters' last.stdout"
run --bed d --chrom 2 --min-maf 0.05 --max-missing 0.012 --min-mac 30 --write-freq --out k4
check "--chrom/--min-maf/--max-missing/--min-mac" "awk 'NR>1{m=\$5<0.5?\$5:1-\$5; if(\$1!=2||m<0.05||\$6>0.012)bad=1} END{exit bad}' k4.frq && [ \$(wc -l < k4.frq) -gt 100 ]"
run --bed d --foo 1 --out k5;                     check "unknown options are rejected before any work" "grep -q 'unknown option --foo' last.stdout"

# ---------- method agreement on the same data ----------
run --bed d --traits-file d.phen --num-covar d.qcovar --fit --engine dense --out m_exact
run --bed d --traits-file d.phen --num-covar d.qcovar --fit --engine krylov --probes 60 --out m_slq
run --bed d --traits-file d.phen --num-covar d.qcovar --fit --engine pcg --probes 60 --test-component 1 --out m_pcg
run --bed d --traits-file d.phen --num-covar d.qcovar --fit --engine pcg --trace-estimator hutchpp --probes 60 --out m_hpp
se=$(grep -E "^V\(G\)/Vp" m_exact.hsq | cut -f3)
for m in slq pcg hpp; do check "h2 ($m) within 0.35 SE of exact dense REML: $(h2 m_$m.hsq) vs $(h2 m_exact.hsq) (SE $se)" "near $(h2 m_$m.hsq) $(h2 m_exact.hsq) $(awk -v s=$se 'BEGIN{print 0.35*s}')"; done
check "LRT statistics agree (exact vs slq)" "near $(grep ^LRT m_slq.hsq | cut -f2) $(grep ^LRT m_exact.hsq | cut -f2) 3"
check "LRT statistics agree (exact vs pcg)" "near $(grep ^LRT m_pcg.hsq | cut -f2) $(grep ^LRT m_exact.hsq | cut -f2) 3"
run --bed d --traits-file d.phen --num-covar d.qcovar --trait 1,2 --fit --engine dense --test-rg 1,2,0 --out b_exact
run --bed d --traits-file d.phen --num-covar d.qcovar --trait 1,2 --fit --probes 60 --test-rg 1,2,0 --out b_slq
run --bed d --traits-file d.phen --num-covar d.qcovar --trait 1,2 --fit --engine pcg --probes 60 --out b_pcg
rgx=$(grep ^rG b_exact.hsq | cut -f2); rgse=$(grep ^rG b_exact.hsq | cut -f3)
check "bivariate rG (slq) vs exact: $(grep ^rG b_slq.hsq | cut -f2) vs $rgx (SE $rgse)" "near $(grep ^rG b_slq.hsq | cut -f2) $rgx $(awk -v s=$rgse 'BEGIN{print 0.35*s}')"
check "bivariate rG (pcg) vs exact: $(grep ^rG b_pcg.hsq | cut -f2) vs $rgx" "near $(grep ^rG b_pcg.hsq | cut -f2) $rgx $(awk -v s=$rgse 'BEGIN{print 0.35*s}')"
check "bivariate LRT(rG=0) agrees" "near $(grep '^LRT' b_slq.hsq | cut -f2) $(grep '^LRT' b_exact.hsq | cut -f2) 2"
check "GCTA-style bivariate .hsq rows" "grep -q '^V(G)_tr1' b_slq.hsq && grep -q '^C(G)_tr12' b_slq.hsq && grep -q '^C(e)_tr12' b_slq.hsq && grep -q '^rG' b_slq.hsq && grep -q '^n_tr1' b_slq.hsq"
check "GCTA-style univariate .hsq rows" "grep -q '^Source.Variance.SE' m_slq.hsq && grep -q '^V(G)' m_slq.hsq && grep -q '^V(e)' m_slq.hsq && grep -q '^Vp' m_slq.hsq && grep -q '^logL0' m_slq.hsq && grep -q '^Pval' m_slq.hsq && grep -q '^n' m_slq.hsq"

# ---------- carrier-list storage of rare variants, missing-genotype handling ----------
check "rare variants were stored as carrier lists" "grep -q 'rare variants stored as carrier lists' last.stdout || (run --bed d --write-freq --out tmp2 && grep -q 'rare variants stored as carrier lists' last.stdout)"
run --bed d --traits-file d.phen --num-covar d.qcovar --fit --engine krylov --probes 60 --carrier-threshold 0 --out m_slq_dense
check "all-dense storage (--carrier-threshold 0) gives the same estimate: $(h2 m_slq_dense.hsq) vs $(h2 m_slq.hsq)" "near $(h2 m_slq_dense.hsq) $(h2 m_slq.hsq) 0.00001"
check "missing genotypes are not mean-imputed (call-rate scaling reported and checked on random pairs)" "grep -q 'not mean-imputed' last.stdout && grep -q 'exact pairwise-complete divisor within' last.stdout"

# ---------- out-of-core, checkpoint/resume, GRM round trip, baselines ----------
run --bed d --traits-file d.phen --num-covar d.qcovar --fit --engine pcg --probes 60 --test-component 1 --out-of-core --out m_ooc
check "out-of-core PCG run is identical to the in-memory run" "cmp -s m_ooc.hsq m_pcg.hsq"
check "out-of-core cache is removed afterwards" "! ls m_ooc.geno.cache* > /dev/null 2>&1"
run --bed d --traits-file d.phen --trait 1,2 --fit --engine pcg --no-moment-start --checkpoint --max-iter 2 --out ck
run --bed d --traits-file d.phen --trait 1,2 --fit --engine pcg --no-moment-start --resume --out ck
check "PCG checkpoint is resumed" "grep -q 'Resumed from checkpoint' last.stdout"
run --bed d --traits-file d.phen --trait 1,2 --fit --engine pcg --no-moment-start --out nock
check "resumed PCG run reproduces the uninterrupted estimate" "near $(grep ^rG ck.hsq | cut -f2) $(grep ^rG nock.hsq | cut -f2) 0.002"
run --bed d --traits-file d.phen --fit --checkpoint --krylov-max-steps 12 --out sck
run --bed d --traits-file d.phen --fit --resume --out sck
check "Lanczos (SLQ) checkpoint is resumed" "grep -q 'resumed Lanczos state' last.stdout"
run --bed d --write-grm --out grm
check "--write-grm writes GCTA binary files of the right size" "[ \$(stat -c %s grm.grm.bin) -eq $((1003*1004/2*4)) ] && [ \$(stat -c %s grm.grm.N.bin) -eq $((1003*1004/2*4)) ] && [ \$(wc -l < grm.grm.id) -eq 1003 ]"
nuniq=$(od -An -f -v grm.grm.N.bin | tr -s ' ' '\n' | grep -c . ); ndist=$(od -An -f -v grm.grm.N.bin | tr -s ' ' '\n' | grep . | sort -u | wc -l)
check ".grm.N.bin holds per-pair counts of jointly observed variants ($ndist distinct values)" "[ $nuniq -eq $((1003*1004/2)) ] && [ $ndist -gt 10 ]"
run --dense-grm grm --traits-file d.phen --num-covar d.qcovar --fit --probes 60 --out m_grm
check "REML on the exact pairwise-complete GRM (GCTA format) equals genotype-streamed REML: $(h2 m_grm.hsq) vs $(h2 m_slq.hsq)" "near $(h2 m_grm.hsq) $(h2 m_slq.hsq) 0.0005"
run --bed d --traits-file d.phen --num-covar d.qcovar --trait 1,2 --moments --ldsc --out base
check "HE regression report" "grep -q '^rG' base.he.hsq && grep -q '^V(G)/Vp_tr1' base.he.hsq"
check "LD score regression report" "grep -q 'rg$' base.ldsc && grep -q 'h2$' base.ldsc"
run --bed d --traits-file d.phen --adjust-pcs 3 --strata-ld 2 --strata-maf 0.1 --fit --out ldms
check "LDMS + PCA covariates: 4 components, PCs written" "grep -q 'V(G4)/Vp' ldms.hsq && [ \$(wc -l < ldms.eigenvec) -eq 1003 ] && grep -q 'Sum of V(G)/Vp' ldms.hsq"

# ---------- command line: one flag table ----------
run --bfile d --write-freq --out k6;                check "GCTA/PLINK flag names are rejected with a pointer to the new name" "grep -q -- '--bfile is not a streml option; the corresponding option is --bed' last.stdout"
run --bed d --min-mat 0.1 --out k7;                 check "typos get a suggestion" "grep -q 'did you mean --min-maf' last.stdout"
run --bed d --fit yes --out k8;                     check "argument counts are validated" "grep -q 'option --fit takes no value' last.stdout"
nflag=$("$B/streml" --list-flags | wc -l); nhelp=$("$B/streml" --help | grep -c '^  --')
check "--help and --list-flags come from the same table ($nflag flags)" "[ $nflag -gt 90 ] && [ $nflag -eq $nhelp ]"

# ---------- summary statistics ----------
run --bed d --traits-file d.phen --trait 1,2 --num-covar d.qcovar --write-sumstats --out ss
check "--write-sumstats: one table per trait with all variants" "[ \$(wc -l < ss.trait1.sumstats.tsv) -gt 2900 ] && [ \$(wc -l < ss.trait2.sumstats.tsv) -gt 2900 ] && head -1 ss.trait1.sumstats.tsv | grep -q 'SNP.*A1.*A2.*FREQ.*N.*BETA.*SE.*Z.*P'"
run --bed d --traits-file d.phen --num-covar d.qcovar --fit --missing mean --probes 60 --out ss_ind
run --bed d --sumstats ss.trait1.sumstats.tsv --num-covar d.qcovar --fit --probes 60 --out ss_fit
check "REML from summary statistics + in-sample genotypes equals REML from phenotypes: $(h2 ss_fit.hsq) vs $(h2 ss_ind.hsq)" "near $(h2 ss_fit.hsq) $(h2 ss_ind.hsq) 0.0005"
check "... and so does its likelihood-ratio test" "near $(grep ^LRT ss_fit.hsq | cut -f2) $(grep ^LRT ss_ind.hsq | cut -f2) 0.05"
# flipped alleles and BETA/SE instead of Z must give the same answer
awk 'BEGIN{OFS="\t"} NR==1{print "ID","EA","NEA","BETA","SE","OBS_CT"; next} {if(NR%2){print $2,$5,$4,-$8,$9,$7}else{print $2,$4,$5,$8,$9,$7}}' ss.trait1.sumstats.tsv > ss_alt.tsv
run --bed d --sumstats ss_alt.tsv --num-covar d.qcovar --fit --probes 60 --out ss_fit2
check "other column names, BETA/SE and swapped effect alleles are handled: $(h2 ss_fit2.hsq)" "near $(h2 ss_fit2.hsq) $(h2 ss_fit.hsq) 0.0005 && grep -q 'with the other allele as effect allele' last.stdout"
run --bed d --sumstats ss.trait1.sumstats.tsv --num-covar d.qcovar --moments --out ss_he
run --bed d --traits-file d.phen --num-covar d.qcovar --moments --missing mean --out ss_he_ind
check "moment estimator from summary statistics equals the one from phenotypes" "near $(h2 ss_he.he.hsq) $(h2 ss_he_ind.he.hsq) 0.0005"
run --bed d --sumstats ss.trait1.sumstats.tsv --ldsc --out ss_ldsc
check "LD score regression accepts summary statistics" "grep -q 'h2\$' ss_ldsc.ldsc"
head -400 d.fam | cut -f1,2 > panel.txt
run --bed d --sumstats ss.trait1.sumstats.tsv --keep-samples panel.txt --fit --out ss_bad
check "REML from summary statistics refuses a panel that is not the GWAS sample" "grep -q 'needs the genotypes of the GWAS individuals themselves' last.stdout && [ ! -f ss_bad.hsq ]"
run --bed d --sumstats ss.trait1.sumstats.tsv --keep-samples panel.txt --ldsc --out ss_ref
check "... while LD score regression works with a reference panel" "grep -q 'h2\$' ss_ref.ldsc"
run --bed d --traits-file d.phen --fit --profile --out prof
check "--profile reports time inside and outside genotype passes" "grep -q 'Time profile' last.stdout && grep -q 'in passes' last.stdout && grep -q 'busy inside passes' last.stdout"

# ---------- pairwise REML, exact mode, .bed read in place, LD-matrix analysis ----------
run --bed d --traits-file d.phen --num-covar d.qcovar --trait 1,2 --fit --pairwise --exact --out pw
check "pairwise --exact: h2 equals exact dense REML: $(awk 'NR==2{print $3}' pw.h2.tsv) vs $(h2 m_exact.hsq)" "near $(awk 'NR==2{print $3}' pw.h2.tsv) $(h2 m_exact.hsq) 0.0005"
check "pairwise --exact: rG equals exact dense REML: $(awk 'NR==2{print $3}' pw.rg.tsv) vs $rgx" "near $(awk 'NR==2{print $3}' pw.rg.tsv) $rgx 0.001"
check "pairwise --exact: LRT of rG = 0 agrees" "near $(awk 'NR==2{print $5}' pw.rg.tsv) $(grep '^LRT' b_exact.hsq | cut -f2) 0.05"
run --bed d --traits-file d.phen --num-covar d.qcovar --trait 1,2 --fit --pairwise --probes 60 --out-of-core --out pw_ooc
check "pairwise with probes, .bed read in place: rG within 0.35 SE of exact" "near $(awk 'NR==2{print $3}' pw_ooc.rg.tsv) $rgx $(awk -v s=$rgse 'BEGIN{print 0.35*s}') && grep -q 'read from the .bed in every pass' last.stdout"
# traits with different missing values: nobody is dropped, each trait and each pair uses all its observations
awk '{ if ($1 != "FID" && NR % 7 == 0) $4 = "NA"; if ($1 != "FID" && NR % 11 == 0) $3 = "NA"; print }' d.phen > d_na.phen
run --dense-grm grm --traits-file d_na.phen --num-covar d.qcovar --trait 2 --fit --engine dense --out na_u
run --dense-grm grm --traits-file d_na.phen --num-covar d.qcovar --trait 1,2 --fit --pairwise --out pw_nag
cp pw_nag.h2.tsv pw_nag_h2.keep
run --bed d --traits-file d_na.phen --num-covar d.qcovar --trait 1,2 --fit --engine dense --test-rg 1,2,0 --out na_b
run --bed d --traits-file d_na.phen --num-covar d.qcovar --trait 1,2 --fit --pairwise --out pw_na
check "pairwise with missing values keeps every observation: n = $(awk 'NR==2{print $2}' pw_na.h2.tsv) and $(awk 'NR==3{print $2}' pw_na.h2.tsv), $(awk 'NR==2{print $14}' pw_na.rg.tsv) with both" "[ $(awk 'NR==3{print $2}' pw_na.h2.tsv) = $(awk '$1 != "FID" && $4 != "NA"' d_na.phen | wc -l) ] && grep -q 'indicator covariate' last.stdout"
check "... h2 on one relationship matrix equals dense REML of the trait on its own individuals: $(awk 'NR==3{print $3}' pw_nag_h2.keep) vs $(h2 na_u.hsq)" "near $(awk 'NR==3{print $3}' pw_nag_h2.keep) $(h2 na_u.hsq) 0.0005"
check "... rG equals dense bivariate REML with missing values: $(awk 'NR==2{print $3}' pw_na.rg.tsv) vs $(grep ^rG na_b.hsq | cut -f2)" "near $(awk 'NR==2{print $3}' pw_na.rg.tsv) $(grep ^rG na_b.hsq | cut -f2) 0.001"
check "... and so does the LRT of rG = 0" "near $(awk 'NR==2{print $5}' pw_na.rg.tsv) $(grep '^LRT' na_b.hsq | cut -f2) 0.05"
run --bed d --traits-file d_na.phen --num-covar d.qcovar --trait 1,2 --fit --pairwise --complete-cases --out pw_cc
check "--complete-cases keeps the individuals with every trait only" "[ $(awk 'NR==2{print $2}' pw_cc.h2.tsv) = $(awk '$1 != "FID" && $3 != "NA" && $4 != "NA"' d_na.phen | wc -l) ]"
run --bed d --traits-file d.phen --num-covar d.qcovar --missing mean --chrom 1 --write-sumstats --write-ld-matrix --out reg
run --bed d --traits-file d.phen --num-covar d.qcovar --missing mean --chrom 1 --fit --engine dense --out reg_exact
run --sumstats reg.sumstats.tsv --ld-matrix reg --fit --out reg_ld
check "REML from statistics + LD matrix equals exact REML from the genotypes of the region: $(h2 reg_ld.hsq) vs $(h2 reg_exact.hsq)" "near $(h2 reg_ld.hsq) $(h2 reg_exact.hsq) 0.0005"
check "... and so does its likelihood-ratio test" "near $(grep ^LRT reg_ld.hsq | cut -f2) $(grep ^LRT reg_exact.hsq | cut -f2) 0.05"

echo "$n checks, $fails failures"
[ $fails -eq 0 ]
