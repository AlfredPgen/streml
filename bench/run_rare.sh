#!/bin/bash
# Rare-variant benchmark: carrier-list storage versus all-dense storage.
# usage: run_rare.sh [work-dir] [N] [M]
S=${STREML_BIN:-$(cd $(dirname $0)/../build && pwd)}
W=${1:-/tmp/streml_rare}; N=${2:-50000}; M=${3:-400000}
mkdir -p $W; cd $W
[ -f rare.bed ] || $S/streml-sim --out rare --n $N --m $M --chr 22 --rare-frac 0.9 --rare-min 0.0005 --rare-max 0.005 --h2 0.5 --seed 9 --bp-step 5000 > /dev/null
row() { echo "$1: $(grep -E 'variants loaded' $2 | sed -E 's/.*loaded in ([0-9.]+) s \(([^)]*)\).*/load \1 s, store \2/') | $(grep -E 'Genotype engine' $2 | sed -E 's/Genotype engine: ([0-9]+) streaming passes, ([0-9.]+) s.*/\1 passes, \2 s in passes/') | $(grep -E 'Peak' $2) | $(grep -E '^V\(G\)/Vp' $2)"; }
$S/streml --bed rare --traits-file rare.phen --fit --out a > a.out 2>&1;                       row "carrier lists (default)   " a.out
$S/streml --bed rare --traits-file rare.phen --fit --carrier-threshold 0 --out b > b.out 2>&1;  row "all dense (--carrier-threshold 0)" b.out
$S/streml --bed rare --traits-file rare.phen --fit --out-of-core --out c > c.out 2>&1;         row "carrier lists, out-of-core" c.out
echo "== one product with 31 vectors, N=500,000 synthetic, by minor allele frequency =="
for maf in 0.005 0.02 0.03 0.05; do for thr in 0 0.25; do echo "MAF=$maf carrier-threshold=$thr: $($S/streml --bench 500000 4096 31 $maf --carrier-threshold $thr --out k | grep 's per GRM' | sed -E 's/.*threads: //')"; done; done
