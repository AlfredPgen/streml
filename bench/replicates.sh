#!/bin/bash
# Replicated simulation study: bias and standard-error calibration of one reported quantity.
# usage: replicates.sh <tag> <nrep> "<streml-sim args>" "<streml args>" [hsq-row-regex] [truth-key]
#   hsq-row-regex : row of the .hsq (or .he.hsq) file to evaluate (default: SNP heritability of trait 1)
#   truth-key     : key in the simulator's .truth file (default h2_realized_tr1); a number is used verbatim
S=${STREML_BIN:-$(dirname $0)/../build}
tag=$1; nrep=$2; simargs=$3; runargs=$4
row=${5:-'^(V\(G\)/Vp|Sum of V\(G\)/Vp|V\(G\)/Vp_tr1)[[:space:]]'}
key=${6:-h2_realized_tr1}
D=${TMPDIR:-/tmp}/streml_rep_$tag; mkdir -p $D
rm -f $D/res.txt
for i in $(seq 1 $nrep); do
  $S/streml-sim --out $D/s --seed $((1000+i)) $simargs > /dev/null || exit 1
  extra=""
  [ -f $D/s.qcovar ] && extra="$extra --num-covar $D/s.qcovar"
  [ -f $D/s.gxe ] && extra="$extra --env $D/s.gxe"
  rm -f $D/r.hsq $D/r.he.hsq
  $S/streml --bed $D/s --traits-file $D/s.phen $extra $runargs --out $D/r --seed $i > $D/r.stdout 2>&1 || { tail -3 $D/r.stdout; exit 1; }
  hsq=$D/r.hsq; [ -f $D/r.he.hsq ] && [ ! -f $D/r.hsq ] && hsq=$D/r.he.hsq
  if [[ $key =~ ^[0-9.+-]+$ ]]; then t=$key; else t=$(grep -E "^$key[[:space:]]" $D/s.truth | cut -f2); fi
  e=$(grep -E "$row" $hsq | tail -1 | cut -f2,3)
  echo "$t $e" >> $D/res.txt
done
awk -v tag="$tag" '{d=$2-$1; n++; st+=$1; se+=$2; sd+=d; sdd+=d*d; ss+=$3; z=d/$3; sz+=z; szz+=z*z}
  END{mb=sd/n; v=(sdd-n*mb*mb)/(n-1); zs=sqrt((szz-sz*sz/n)/(n-1));
      printf "%-22s reps=%d truth=%.4f mean_est=%.4f bias=%+.4f (+-%.4f) empirical_SD=%.4f mean_reported_SE=%.4f sd(z)=%.2f\n", tag, n, st/n, se/n, mb, sqrt(v/n), sqrt(v), ss/n, zs}' $D/res.txt
