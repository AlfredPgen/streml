#!/bin/bash
# Scaling benchmarks (wall time, peak memory, streaming passes). Everything is simulated on the fly.
# usage: run_scaling.sh [work-dir] [quick]
S=${STREML_BIN:-$(cd $(dirname $0)/../build && pwd)}
W=${1:-/tmp/streml_scaling}; mkdir -p $W; cd $W
quick=${2:-}
line() {  # tag, stdout-file
  local t=$(grep -E "Total wall time" $2 | sed -E 's/.*Total wall time: ([0-9.]+) s.*/\1/')
  local m=$(grep -E "Peak memory" $2 | sed -E 's/.*Peak memory: ([0-9.]+ [A-Z]+).*/\1/')
  local p=$(grep -E "Genotype engine" $2 | sed -E 's/.*engine: ([0-9]+) streaming passes, ([0-9.]+) s, ([0-9.]+) GFLOPS.*/\1 passes, \3 GFLOPS/')
  local h=$(grep -E "^(V\(G\)/Vp|V\(G\)/Vp_tr1|Sum of V\(G\)/Vp|Sum of V\(G\)/Vp_tr1)[[:space:]]" $2 | head -1 | awk '{printf "%s +- %s", $(NF-1), $NF}')
  printf "%-34s wall %8s s   peak %-10s  %-28s h2(tr1) %s\n" "$1" "$t" "$m" "$p" "$h"
}
echo "== 1. kernel throughput: one GRM-times-block product, N=100,000 x M=8,192 (2-bit, in memory) =="
for th in 1 2 4; do for b in 1 4 16 64; do $S/streml --bench 100000 8192 $b --threads $th --out $W/k | grep -E "s per GRM" | sed "s/^/  threads=$th /"; done; done
echo "== 2. biobank-sized sample axis: N=500,000 x M=4,096 synthetic (one product with 16 / 31 vectors) =="
$S/streml --bench 500000 4096 16 --out $W/k | grep -E "s per GRM"
$S/streml --bench 500000 4096 31 --out $W/k | grep -E "s per GRM"
$S/streml --bench 500000 4096 31 --out-of-core --out $W/k | grep -E "s per GRM" | sed 's/$/  [out-of-core]/'

sim() { [ -f $1.bed ] || $S/streml-sim --out $1 --n $2 --m $3 --chr 22 --traits 8 --h2 0.5 0.3 0.4 0.6 0.2 0.5 0.3 0.4 --rg 0.5 --re 0.2 --seed 7 --covar 2 --bp-step 20000 > /dev/null; }
echo "== 3. sample-size scaling, M=20,000, single trait, krylov engine (15 probes) =="
for n in 10000 20000 40000 80000; do sim n$n $n 20000; $S/streml --bed n$n --traits-file n$n.phen --num-covar n$n.qcovar --fit --out r > r.out 2>&1; line "N=$n M=20000 T=1 krylov" r.out; done
echo "== 4. variant-count scaling, N=20,000, single trait, Krylov/SLQ REML =="
for m in 12500 25000 50000 100000; do sim m$m 20000 $m; $S/streml --bed m$m --traits-file m$m.phen --num-covar m$m.qcovar --fit --out r > r.out 2>&1; line "N=20000 M=$m T=1 krylov" r.out; done
echo "== 5. trait-count scaling, N=20,000 x M=50,000 =="
for t in 1 2 4 8; do $S/streml --bed m50000 --traits-file m50000.phen --num-covar m50000.qcovar --trait $(seq -s, 1 $t) --fit --engine krylov --out r > r.out 2>&1; line "T=$t krylov (single GRM)" r.out; done
for t in 1 2 4; do $S/streml --bed m50000 --traits-file m50000.phen --num-covar m50000.qcovar --trait $(seq -s, 1 $t) --fit --engine pcg --out r > r.out 2>&1; line "T=$t pcg (general path)" r.out; done
$S/streml --bed m50000 --traits-file m50000.phen --num-covar m50000.qcovar --trait all --moments --out r > r.out 2>&1; line "T=8 randomized HE (all 36 pairs)" r.out
echo "== 6. multi-component models (stochastic PCG AI-REML), N=20,000 x M=50,000 =="
$S/streml --bed m50000 --traits-file m50000.phen --num-covar m50000.qcovar --fit --strata-ld 4 --strata-maf 0.1,0.3 --out r > r.out 2>&1; line "LDMS 12 components, T=1" r.out
$S/streml --bed m50000 --traits-file m50000.phen --num-covar m50000.qcovar --fit --strata-ld 2 --strata-maf 0.2 --trait 1,2 --out r > r.out 2>&1; line "LDMS 4 components, T=2" r.out
echo "== 7. out-of-core and threads, N=20,000 x M=50,000, T=1 krylov =="
$S/streml --bed m50000 --traits-file m50000.phen --num-covar m50000.qcovar --fit --out-of-core --out r > r.out 2>&1; line "out-of-core cache" r.out
for th in 1 2; do $S/streml --bed m50000 --traits-file m50000.phen --num-covar m50000.qcovar --fit --threads $th --out r > r.out 2>&1; line "threads=$th" r.out; done
if [ -z "$quick" ]; then
  echo "== 8. largest run in this sandbox: N=100,000 x M=100,000 (10^10 genotypes, 2.5 GB packed) =="
  sim big 100000 100000
  $S/streml --bed big --traits-file big.phen --num-covar big.qcovar --fit --out r > r.out 2>&1; line "N=100000 M=100000 T=1 krylov" r.out
  $S/streml --bed big --traits-file big.phen --num-covar big.qcovar --trait 1,2,3,4 --fit --out r > r.out 2>&1; line "N=100000 M=100000 T=4 krylov" r.out
  $S/streml --bed big --traits-file big.phen --num-covar big.qcovar --fit --engine pcg --out r > r.out 2>&1; line "N=100000 M=100000 T=1 pcg" r.out
  $S/streml --bed big --traits-file big.phen --num-covar big.qcovar --moments --out r > r.out 2>&1; line "N=100000 M=100000 T=1 HE" r.out
fi
