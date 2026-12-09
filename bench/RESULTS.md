# Recorded benchmark output

Sections 1 to 7 are from revision 3 (version 0.10.0) on the machine described next; section 8 is version 0.11.0 on real genotypes.

Machine: 4 vCPU Intel Xeon (AVX-512), 15 GB RAM, shared virtual machine; timings vary by 15–30 % between runs.
All data simulated with `streml-sim`. Scripts: `bench/run_accuracy.sh`, `bench/run_scaling.sh`, `bench/run_rare.sh`.
The "threads busy" figures were measured with `OMP_WAIT_POLICY=passive` (waiting threads sleep and are not counted).

## 1. Accuracy against simulated truth (bench/run_accuracy.sh 40)

~~~
== A. correctly specified single-trait model (targets known exactly; h2 = 0.5) ==
A_krylov               reps=40 truth=0.5000 mean_est=0.4937 bias=-0.0063 (+-0.0053) empirical_SD=0.0334 mean_reported_SE=0.0396 sd(z)=0.84
A_pcg                  reps=40 truth=0.5000 mean_est=0.4938 bias=-0.0062 (+-0.0052) empirical_SD=0.0330 mean_reported_SE=0.0396 sd(z)=0.83
A_he                   reps=40 truth=0.5000 mean_est=0.4933 bias=-0.0067 (+-0.0186) empirical_SD=0.1173 mean_reported_SE=0.0998 sd(z)=1.20
== B. bivariate model: genetic correlation (target 0.6), 20% / 30% missing phenotypes handled by PCG ==
B_rg_krylov            reps=40 truth=0.6000 mean_est=0.6117 bias=+0.0117 (+-0.0100) empirical_SD=0.0633 mean_reported_SE=0.0577 sd(z)=1.08
B_rg_pcg_missing       reps=40 truth=0.6000 mean_est=0.6069 bias=+0.0069 (+-0.0116) empirical_SD=0.0735 mean_reported_SE=0.0751 sd(z)=0.98
B_rg_he                reps=40 truth=0.6000 mean_est=0.5677 bias=-0.0323 (+-0.0169) empirical_SD=0.1067 mean_reported_SE=0.1143 sd(z)=1.16
== C. binary trait, prevalence 0.2, liability-scale h2 (target 0.5) ==
C_binary               reps=40 truth=0.5000 mean_est=0.5018 bias=+0.0018 (+-0.0072) empirical_SD=0.0454 mean_reported_SE=0.0492 sd(z)=0.92
== D. LD- and MAF-dependent architecture (alpha=-0.25, causal variants depleted in high-LD blocks) ==
D_single_grm           reps=40 truth=0.4991 mean_est=0.4614 bias=-0.0377 (+-0.0055) empirical_SD=0.0345 mean_reported_SE=0.0359 sd(z)=0.95
D_ldms                 reps=40 truth=0.4991 mean_est=0.5003 bias=+0.0013 (+-0.0038) empirical_SD=0.0242 mean_reported_SE=0.0317 sd(z)=0.77
D_ldak_alpha           reps=40 truth=0.4991 mean_est=0.5104 bias=+0.0113 (+-0.0032) empirical_SD=0.0202 mean_reported_SE=0.0305 sd(z)=0.66
== E. population structure (3 populations, Fst 0.05, phenotype mean differs by population) ==
E_no_pcs               reps=40 truth=0.3995 mean_est=0.4329 bias=+0.0334 (+-0.0051) empirical_SD=0.0326 mean_reported_SE=0.0410 sd(z)=0.80
E_pcs                  reps=40 truth=0.3995 mean_est=0.3932 bias=-0.0063 (+-0.0062) empirical_SD=0.0390 mean_reported_SE=0.0430 sd(z)=0.91
== F. genotype-by-environment interaction (GxE variance 0.2) ==
F_gxe                  reps=40 truth=0.2002 mean_est=0.2110 bias=+0.0108 (+-0.0084) empirical_SD=0.0529 mean_reported_SE=0.0598 sd(z)=0.89
== G. 5% missing genotypes (phenotypes generated from the true genotypes; target h2 = 0.5) ==
G_missing_pairwise     reps=40 truth=0.5000 mean_est=0.4617 bias=-0.0383 (+-0.0049) empirical_SD=0.0313 mean_reported_SE=0.0382 sd(z)=0.80
G_missing_mean         reps=40 truth=0.5000 mean_est=0.4987 bias=-0.0013 (+-0.0052) empirical_SD=0.0329 mean_reported_SE=0.0402 sd(z)=0.82
G_missing_mean-fixdiag reps=40 truth=0.5000 mean_est=0.5114 bias=+0.0114 (+-0.0055) empirical_SD=0.0346 mean_reported_SE=0.0423 sd(z)=0.82
G_strongLD_pairwise    reps=40 truth=0.5000 mean_est=0.4737 bias=-0.0263 (+-0.0056) empirical_SD=0.0354 mean_reported_SE=0.0385 sd(z)=0.91
G_strongLD_mean        reps=40 truth=0.5000 mean_est=0.5113 bias=+0.0113 (+-0.0059) empirical_SD=0.0371 mean_reported_SE=0.0405 sd(z)=0.93
== H. rare-variant panel (80% of variants with MAF 0.2-1%, stored as carrier lists) ==
H_rare                 reps=40 truth=0.5000 mean_est=0.5052 bias=+0.0052 (+-0.0051) empirical_SD=0.0321 mean_reported_SE=0.0377 sd(z)=0.85
~~~

## 2. Scaling (bench/run_scaling.sh)

~~~
== 1. kernel throughput: one GRM-times-block product, N=100,000 x M=8,192 (2-bit, in memory) ==
  threads=1   AVX-512, 1 threads: 0.213 s per GRM-times-block product (1 vectors); 15.4 GFLOPS; 0.2601 ns per genotype per vector; threads 100% busy; store 195.38 MB (8192 dense + 0 carrier-list variants)
  threads=1   AVX-512, 1 threads: 0.269 s per GRM-times-block product (4 vectors); 48.8 GFLOPS; 0.0820 ns per genotype per vector; threads 100% busy; store 195.38 MB (8192 dense + 0 carrier-list variants)
  threads=1   AVX-512, 1 threads: 0.619 s per GRM-times-block product (16 vectors); 84.7 GFLOPS; 0.0472 ns per genotype per vector; threads 99% busy; store 195.38 MB (8192 dense + 0 carrier-list variants)
  threads=1   AVX-512, 1 threads: 2.037 s per GRM-times-block product (64 vectors); 102.9 GFLOPS; 0.0389 ns per genotype per vector; threads 100% busy; store 195.38 MB (8192 dense + 0 carrier-list variants)
  threads=2   AVX-512, 2 threads: 0.109 s per GRM-times-block product (1 vectors); 30.1 GFLOPS; 0.1327 ns per genotype per vector; threads 99% busy; store 195.38 MB (8192 dense + 0 carrier-list variants)
  threads=2   AVX-512, 2 threads: 0.137 s per GRM-times-block product (4 vectors); 95.5 GFLOPS; 0.0419 ns per genotype per vector; threads 99% busy; store 195.38 MB (8192 dense + 0 carrier-list variants)
  threads=2   AVX-512, 2 threads: 0.320 s per GRM-times-block product (16 vectors); 163.6 GFLOPS; 0.0245 ns per genotype per vector; threads 99% busy; store 195.38 MB (8192 dense + 0 carrier-list variants)
  threads=2   AVX-512, 2 threads: 1.045 s per GRM-times-block product (64 vectors); 200.6 GFLOPS; 0.0199 ns per genotype per vector; threads 98% busy; store 195.38 MB (8192 dense + 0 carrier-list variants)
  threads=4   AVX-512, 4 threads: 0.061 s per GRM-times-block product (1 vectors); 53.5 GFLOPS; 0.0747 ns per genotype per vector; threads 93% busy; store 195.38 MB (8192 dense + 0 carrier-list variants)
  threads=4   AVX-512, 4 threads: 0.070 s per GRM-times-block product (4 vectors); 187.5 GFLOPS; 0.0213 ns per genotype per vector; threads 98% busy; store 195.38 MB (8192 dense + 0 carrier-list variants)
  threads=4   AVX-512, 4 threads: 0.162 s per GRM-times-block product (16 vectors); 323.2 GFLOPS; 0.0124 ns per genotype per vector; threads 95% busy; store 195.38 MB (8192 dense + 0 carrier-list variants)
  threads=4   AVX-512, 4 threads: 0.519 s per GRM-times-block product (64 vectors); 403.8 GFLOPS; 0.0099 ns per genotype per vector; threads 95% busy; store 195.38 MB (8192 dense + 0 carrier-list variants)
== 2. biobank-sized sample axis: N=500,000 x M=4,096 synthetic (one product with 16 / 31 vectors) ==
  AVX-512, 4 threads: 0.445 s per GRM-times-block product (16 vectors); 294.8 GFLOPS; 0.0136 ns per genotype per vector; threads 90% busy; store 488.31 MB (4096 dense + 0 carrier-list variants)
  AVX-512, 4 threads: 0.695 s per GRM-times-block product (31 vectors); 365.2 GFLOPS; 0.0110 ns per genotype per vector; threads 97% busy; store 488.31 MB (4096 dense + 0 carrier-list variants)
  AVX-512, 4 threads: 0.755 s per GRM-times-block product (31 vectors); 336.2 GFLOPS; 0.0119 ns per genotype per vector; threads 94% busy; store 488.31 MB (4096 dense + 0 carrier-list variants)  [out-of-core]
== 3. sample-size scaling, M=20,000, single trait, krylov engine (15 probes) ==
N=10000 M=20000 T=1 krylov         wall      0.9 s   peak 81.52 MB    21 passes, 326.0 GFLOPS      h2(tr1) 0.500372 +- 0.016711
N=20000 M=20000 T=1 krylov         wall      2.2 s   peak 151.09 MB   27 passes, 325.6 GFLOPS      h2(tr1) 0.501701 +- 0.009454
N=40000 M=20000 T=1 krylov         wall      6.2 s   peak 296.54 MB   37 passes, 312.3 GFLOPS      h2(tr1) 0.497499 +- 0.005990
N=80000 M=20000 T=1 krylov         wall     30.4 s   peak 621.21 MB   93 passes, 319.4 GFLOPS      h2(tr1) 0.504060 +- 0.004306
== 4. variant-count scaling, N=20,000, single trait, Krylov/SLQ REML ==
N=20000 M=12500 T=1 krylov         wall      1.9 s   peak 115.79 MB   35 passes, 315.1 GFLOPS      h2(tr1) 0.519910 +- 0.008519
N=20000 M=25000 T=1 krylov         wall      2.7 s   peak 175.45 MB   27 passes, 328.1 GFLOPS      h2(tr1) 0.514386 +- 0.010003
N=20000 M=50000 T=1 krylov         wall      3.7 s   peak 299.05 MB   19 passes, 336.3 GFLOPS      h2(tr1) 0.517845 +- 0.012511
N=20000 M=100000 T=1 krylov        wall      5.9 s   peak 545.27 MB   15 passes, 331.8 GFLOPS      h2(tr1) 0.494601 +- 0.015794
== 5. trait-count scaling, N=20,000 x M=50,000 ==
T=1 krylov (single GRM)            wall      4.1 s   peak 299.00 MB   19 passes, 300.5 GFLOPS      h2(tr1) 0.517845 +- 0.012511
T=2 krylov (single GRM)            wall      4.4 s   peak 311.23 MB   19 passes, 298.8 GFLOPS      h2(tr1) 0.517673 +- 0.012485
T=4 krylov (single GRM)            wall      5.0 s   peak 324.96 MB   21 passes, 324.5 GFLOPS      h2(tr1) 0.518790 +- 0.012387
T=8 krylov (single GRM)            wall      5.8 s   peak 352.03 MB   21 passes, 352.2 GFLOPS      h2(tr1) 0.517803 +- 0.012353
T=1 pcg (general path)             wall      8.2 s   peak 314.51 MB   60 passes, 268.0 GFLOPS      h2(tr1) 0.521194 +- 0.012360
T=2 pcg (general path)             wall     20.1 s   peak 353.37 MB   83 passes, 342.2 GFLOPS      h2(tr1) 0.522111 +- 0.012259
T=4 pcg (general path)             wall     81.7 s   peak 517.02 MB   110 passes, 414.6 GFLOPS     h2(tr1) 0.523310 +- 0.012176
T=8 randomized HE (all 36 pairs)   wall      0.9 s   peak 305.40 MB   3 passes, 338.9 GFLOPS       h2(tr1) 0.514794 +- 0.033555
== 6. multi-component models (stochastic PCG AI-REML), N=20,000 x M=50,000 ==
LDMS 12 components, T=1            wall     18.1 s   peak 346.18 MB   97 passes, 312.4 GFLOPS      h2(tr1) 0.521097 +- 0.012458
LDMS 4 components, T=2             wall     30.6 s   peak 371.04 MB   93 passes, 368.9 GFLOPS      h2(tr1) 0.522379 +- 0.012406
== 7. out-of-core and threads, N=20,000 x M=50,000, T=1 krylov ==
out-of-core cache                  wall      3.9 s   peak 77.67 MB    19 passes, 314.4 GFLOPS      h2(tr1) 0.517845 +- 0.012511
threads=1                          wall     14.4 s   peak 294.22 MB   19 passes, 83.1 GFLOPS       h2(tr1) 0.517845 +- 0.012511
threads=2                          wall      7.2 s   peak 295.23 MB   19 passes, 167.0 GFLOPS      h2(tr1) 0.517845 +- 0.012511
== 8. largest run in this sandbox: N=100,000 x M=100,000 (10^10 genotypes, 2.5 GB packed) ==
N=100000 M=100000 T=1 krylov       wall     54.7 s   peak 2.55 GB     29 passes, 335.8 GFLOPS      h2(tr1) 0.500939 +- 0.004290
N=100000 M=100000 T=4 krylov       wall     77.4 s   peak 2.74 GB     33 passes, 320.0 GFLOPS      h2(tr1) 0.500897 +- 0.004243
N=100000 M=100000 T=1 pcg          wall    174.9 s   peak 2.60 GB     131 passes, 261.0 GFLOPS     h2(tr1) 0.499288 +- 0.004244
N=100000 M=100000 T=1 HE           wall      8.0 s   peak 2.53 GB     3 passes, 305.1 GFLOPS       h2(tr1) 0.505296 +- 0.020846
~~~

## 3. Rare-variant panel and carrier lists (bench/run_rare.sh; N=50,000 x M=400,000, 90 % of variants MAF 0.05-0.5 %)

~~~
carrier lists (default)   : load 3.3 s, store 844.85 MB | 11 passes, 7.3 s in passes | Peak memory: 1.03 GB. Total wall time: 11.3 s (CPU time 41.5 s = 92% of 4 threads) | V(G)/Vp	0.501446	0.011920
all dense (--carrier-threshold 0): load 4.7 s, store 4.66 GB | 11 passes, 40.6 s in passes | Peak memory: 4.83 GB. Total wall time: 47.2 s (CPU time 177.6 s = 94% of 4 threads) | V(G)/Vp	0.501446	0.011920
carrier lists, out-of-core: load 3.2 s, store 844.85 MB | 11 passes, 6.6 s in passes | Peak memory: 193.37 MB. Total wall time: 10.4 s (CPU time 38.9 s = 93% of 4 threads) | V(G)/Vp	0.501446	0.011920
== one product with 31 vectors, N=500,000 synthetic, by minor allele frequency ==
MAF=0.005 carrier-threshold=0: 0.741 s per GRM-times-block product (31 vectors); 342.8 GFLOPS; 0.0117 ns per genotype per vector; threads 94% busy; store 488.31 MB (4096 dense + 0 carrier-list variants)
MAF=0.005 carrier-threshold=0.25: 0.154 s per GRM-times-block product (31 vectors); 0.0 GFLOPS; 0.0024 ns per genotype per vector; threads 91% busy; store 78.03 MB (0 dense + 4096 carrier-list variants)
MAF=0.02 carrier-threshold=0: 0.749 s per GRM-times-block product (31 vectors); 339.0 GFLOPS; 0.0118 ns per genotype per vector; threads 94% busy; store 488.31 MB (4096 dense + 0 carrier-list variants)
MAF=0.02 carrier-threshold=0.25: 0.451 s per GRM-times-block product (31 vectors); 0.0 GFLOPS; 0.0071 ns per genotype per vector; threads 94% busy; store 309.77 MB (0 dense + 4096 carrier-list variants)
MAF=0.03 carrier-threshold=0: 0.737 s per GRM-times-block product (31 vectors); 344.6 GFLOPS; 0.0116 ns per genotype per vector; threads 95% busy; store 488.31 MB (4096 dense + 0 carrier-list variants)
MAF=0.03 carrier-threshold=0.25: 0.617 s per GRM-times-block product (31 vectors); 0.0 GFLOPS; 0.0097 ns per genotype per vector; threads 97% busy; store 462.39 MB (0 dense + 4096 carrier-list variants)
MAF=0.05 carrier-threshold=0: 0.743 s per GRM-times-block product (31 vectors); 341.8 GFLOPS; 0.0117 ns per genotype per vector; threads 96% busy; store 488.31 MB (4096 dense + 0 carrier-list variants)
MAF=0.05 carrier-threshold=0.25: 0.990 s per GRM-times-block product (31 vectors); 0.0 GFLOPS; 0.0156 ns per genotype per vector; threads 97% busy; store 762.35 MB (0 dense + 4096 carrier-list variants)
~~~

## 4. 100,000 x 300,000 (all variants MAF 1-50 %)

~~~
single trait, in memory, genotype file in page cache / fast storage:
  300000 variants loaded in 4.9 s (6.89 GB); excluded: 0 monomorphic/all-missing, 0 MAF, 0 MAC, 0 missingness, 0 INFO, 0 unsupported
V(G)/Vp	0.499344	0.005930
  read genotypes                          4.91    71% |      0.00      - |      4.91    71%
  REML                                   99.84    99% |     99.66    99% |      0.18    57%
  TOTAL                                 105.05    98% |     99.66    99% |      5.39    68%
Genotype engine: 19 streaming passes, 97.4 s, 345.7 GFLOPS (FP32 FMA) average, threads 99% busy inside passes
Peak memory: 7.17 GB. Total wall time: 105.1 s (CPU time 410.3 s = 98% of 4 threads)

single trait, genotype file fetched at ~55 MB/s right after the VM was restored (same binary, earlier run):
  300000 variants loaded in 135.2 s (6.89 GB)
  read genotypes 135.19 s 3% busy | REML 100.47 s 99% busy | TOTAL 235.99 s 44% busy; Peak memory: 7.17 GB

two traits:
  300000 variants loaded in 4.4 s (6.89 GB); excluded: 0 monomorphic/all-missing, 0 MAF, 0 MAC, 0 missingness, 0 INFO, 0 unsupported
V(G)/Vp_tr1	0.499145	0.005926
V(G)/Vp_tr2	0.296394	0.005987
rG	0.486574	0.010733
  TOTAL                                 101.83    98% |     96.90    99% |      4.94    71%
Genotype engine: 17 streaming passes, 94.9 s, 335.4 GFLOPS (FP32 FMA) average, threads 99% busy inside passes
Peak memory: 7.23 GB. Total wall time: 101.8 s (CPU time 399.4 s = 98% of 4 threads)

single trait, --out-of-core:
  300000 variants loaded in 7.4 s (6.89 GB); excluded: 0 monomorphic/all-missing, 0 MAF, 0 MAC, 0 missingness, 0 INFO, 0 unsupported
V(G)/Vp	0.499344	0.005930
  read genotypes                          7.42    42% |      0.00      - |      7.42    42%
  TOTAL                                 114.20    94% |    106.31    97% |      7.88    42%
Genotype engine: 19 streaming passes, 101.3 s, 332.4 GFLOPS (FP32 FMA) average, threads 99% busy inside passes
Peak memory: 484.04 MB. Total wall time: 114.2 s (CPU time 427.8 s = 94% of 4 threads)

--write-sumstats:
Association statistics of trait1 for 300000 variants (linear regression, 3 covariate column(s) incl. intercept; mean chi2 1.738) saved to x300_ss.sumstats.tsv
Summary statistics written in 2.7 s
  TOTAL                                   7.69    77% |      2.40    98% |      5.29    68%
Genotype engine: 2 streaming passes, 2.4 s, 121.4 GFLOPS (FP32 FMA) average, threads 98% busy inside passes
Peak memory: 7.11 GB. Total wall time: 7.7 s (CPU time 23.8 s = 77% of 4 threads)

--sumstats ... --fit (REML from summary statistics, in-sample LD):
Summary-statistics mode: 300000 variants with statistics, mean chi2 = 1.738, mean GWAS N = 100000; genotype panel N = 100000 (median N ratio 1.000)
  phenotype component inside the span of the genotypes reconstructed by CG: 43 iterations, relative residual 9.0e-05
  share of the phenotypic sum of squares inside the span: 1.0000 (y'Ky from the statistics 173776.09, from the reconstruction 173776.09)
  pseudo-phenotype ready in 96.9 s; variance components are reported for a trait standardised to unit variance
V(G)/Vp	0.499343	0.005930
LRT	10077.398 (df=1, logL0=-50015.772)  Pval = 0.0000e+00
  summary statistics -> pseudo-phenotype     96.93    99% |     96.88    99% |      0.05    32%
  REML                                  100.22    99% |    100.05    99% |      0.18    59%
  TOTAL                                 202.20    98% |    196.93    99% |      5.27    70%
Genotype engine: 66 streaming passes, 194.8 s, 200.7 GFLOPS (FP32 FMA) average, threads 99% busy inside passes
Peak memory: 7.16 GB. Total wall time: 202.2 s (CPU time 795.2 s = 98% of 4 threads)

simulated truth:
h2_realized_tr1	0.501167
h2_realized_tr2	0.299994
rg_realized_tr12	0.506179
re_realized_tr12	0.198584
~~~

## 5. Thread utilisation of whole runs (util_all.sh; share of busy threads, waiting threads asleep)

~~~
revision 2 (before the threading changes):
  load 38 %, krylov T=1 80 %, krylov T=8 80 %, pcg 82-84 %, 6 strata pcg 82 %, moments 71 %, LD scores + weights 69 %, rare-variant panel 82 %
revision 3:
load + write-freq 20k x 50k              wall     0.2 s  cpu     0.6 s  utilisation  66.7% of 4 threads
krylov T=1                               wall     3.9 s  cpu    14.5 s  utilisation  94.1% of 4 threads
krylov T=8                               wall     5.6 s  cpu    20.9 s  utilisation  93.2% of 4 threads
pcg T=1                                  wall     8.3 s  cpu    31.6 s  utilisation  95.2% of 4 threads
pcg T=2                                  wall    19.5 s  cpu    75.2 s  utilisation  96.6% of 4 threads
6 strata (LDMS) pcg                      wall    15.5 s  cpu    59.0 s  utilisation  95.4% of 4 threads
moments T=8                              wall     0.9 s  cpu     2.9 s  utilisation  83.9% of 4 threads
LD scores + LD weights                   wall     3.5 s  cpu    12.6 s  utilisation  91.0% of 4 threads
rare400 krylov (50k x 400k)              wall     9.9 s  cpu    36.6 s  utilisation  92.4% of 4 threads
100k x 100k krylov T=1                   wall    55.3 s  cpu   215.1 s  utilisation  97.0% of 4 threads   (98 % inside passes)
100k x 100k krylov T=8                   wall    87.2 s  cpu   336.5 s  utilisation  96.0% of 4 threads   (99 % inside passes)
100k x 300k krylov T=1                   wall   105.1 s  cpu   410.3 s  utilisation  98.0% of 4 threads   (99 % inside passes)
100k x 300k krylov T=1, out-of-core      wall   114.2 s  cpu   427.8 s  utilisation  94.0% of 4 threads   (99 % inside passes)
~~~

## 6. Revision 2 vs revision 3 (before_after3.sh; best of 2, same machine state, default OpenMP wait policy)

~~~
rev2 krylov T=1 20kx50k                4.9 s   320.25 MB
rev3 krylov T=1 20kx50k                3.7 s   298.97 MB
rev2 krylov T=8 20kx50k                7.2 s   374.20 MB
rev3 krylov T=8 20kx50k                5.7 s   352.27 MB
rev2 pcg T=1 20kx50k                  10.9 s   343.82 MB
rev3 pcg T=1 20kx50k                   8.4 s   315.02 MB
rev2 moments T=8 20kx50k               1.2 s   328.27 MB
rev3 moments T=8 20kx50k               0.9 s   305.50 MB
rev2 LD scores+weights                 3.9 s   307.06 MB
rev3 LD scores+weights                 3.5 s   298.42 MB
rev2 pcg T=2 20kx50k                  25.1 s   381.66 MB
rev3 pcg T=2 20kx50k                  20.0 s   354.11 MB
rev2 6 strata pcg 20kx50k             19.8 s   356.43 MB
rev3 6 strata pcg 20kx50k             15.5 s   327.13 MB
rev2 rare400 50kx400k                 12.0 s   1.09 GB
rev3 rare400 50kx400k                 10.0 s   1.03 GB
rev2 rare400, all-dense storage       52.9 s   4.92 GB
rev3 rare400, all-dense storage       47.2 s   4.83 GB
rev2 krylov T=1 100kx100k             62.3 s   2.58 GB
rev3 krylov T=1 100kx100k             56.1 s   2.55 GB
~~~

## 7. Summary statistics: agreement with individual-level analyses

~~~
REML / moments from summary statistics (--sumstats, genotypes of the same individuals) vs from phenotypes

20,000 x 50,000 (rank of genotypes > N: the whole phenotype is recovered)
  krylov  phenotypes : V(G)/Vp 0.517845 +- 0.012511   LRT 2351.042
  krylov  sumstats   : V(G)/Vp 0.517841 +- 0.012511   LRT 2351.023   (CG 50 iterations)

12,000 x 4,000 (40 % of the phenotypic sum of squares lies outside the span of the genotypes)
  krylov  phenotypes : 0.405913 +- 0.011651   LRT 2692.192
  krylov  sumstats   : 0.405905 +- 0.011650   LRT 2692.168   (CG 97 iterations)
  pcg     phenotypes : 0.412801 +- 0.011547        sumstats: 0.412796 +- 0.011547
  moments phenotypes : 0.298123 +- 0.057989        sumstats: 0.298122 +- 0.057989
  pcg, 4 LD x MAF strata, sum of V(G)/Vp: phenotypes 0.408606 +- 0.011889, sumstats 0.408593 +- 0.011888

100,000 x 300,000
  krylov  phenotypes : 0.499344 +- 0.005930   LRT 10077.412
  krylov  sumstats   : 0.499343 +- 0.005930   LRT 10077.398   (CG 43 iterations, 97 s; REML 100 s)

Effect of the reconstruction tolerance (--sumstats-cg-tol) on h2:
  20,000 x 50,000 : 1e-1 0.2688 | 3e-2 0.4247 | 1e-2 0.5008 | 1e-3 0.517636 | 1e-4 0.517841 | 1e-5 0.517845   (phenotypes: 0.517845)
  12,000 x 4,000  : 1e-1 0.1850 |              1e-2 0.3837 | 1e-3 0.405393 | 1e-4 0.405906 | 1e-5 0.405912   (phenotypes: 0.405913)

Panel that is NOT the GWAS sample (GWAS on 20,000; check disabled for this experiment only):
  panel = 10,000 of the GWAS individuals : V(G)/Vp -> 0.000001 (y'Ky from the statistics 9406 vs 7587 from the reconstruction)
  panel =  5,000 of the GWAS individuals : V(G)/Vp -> 0.000001
  => REML / moments from summary statistics are refused unless the panel is the GWAS sample (N within 5 %).

LD score regression with the loaded genotypes as reference panel (--ldsc --sumstats), same GWAS:
  panel 20,000 : h2 = 0.5175 (SE 0.0457), intercept 0.9877
  panel 10,000 : h2 = 0.5171 (SE 0.0461), intercept 0.9883
  panel  5,000 : h2 = 0.5163 (SE 0.0461), intercept 0.9886
~~~

## 8. Version 0.11.0 on real genotypes

Machine: Intel Core i7-14700T (35 W, AVX2), 16 GB RAM, Windows 11, MinGW-w64 build, `--threads 8`. The CPU is
power-limited: the same run varies by up to 50 % with the thermal state of the machine. Data: array genotypes of
100,706 individuals x 295,631 variants (7.4 GB .bed); traits simulated on them with `--simulate` (3 shared genetic and
3 shared residual factors, h2 between 0.05 and 0.6).

~~~
3,977 individuals, 100 traits (4,950 pairs), default (15 probes)
  Lanczos: 12 passes, 18.8 s in passes, 1.1 s orthogonalising, 0.6 s in 3 convergence check(s); basis 19.72 MB
  time            Lanczos 20.6 s, 100 univariate fits 0.01 s, 4950 bivariate fits 0.95 s; total 21.8 s
  Peak memory: 482.92 MB. Total wall time: 26.8 s (CPU time 188.6 s = 88% of 8 threads)
3,977 individuals, 100 traits, --exact
  Lanczos: 40 passes, 43.1 s in passes, 6.0 s orthogonalising, 2.7 s in 1 convergence check(s); basis 60.32 MB
  time            Lanczos 51.8 s, 100 univariate fits 0.01 s, 4950 bivariate fits 1.33 s; total 53.3 s
  Peak memory: 566.35 MB. Total wall time: 57.3 s (CPU time 406.5 s = 89% of 8 threads)
3,977 individuals, 1 trait, --exact (block padded to 64 columns)
  Lanczos: 63 passes, 51.8 s in passes, 9.9 s orthogonalising, 1.5 s in 1 convergence check(s); basis 60.32 MB
  Peak memory: 436.46 MB. Total wall time: 69.0 s
100,706 individuals, 100 traits, --out-of-core (final build)
  Lanczos: 18 passes, 875.0 s in passes, 9.9 s orthogonalising, 1.9 s in 6 convergence check(s); basis 729.91 MB
  time            Lanczos 886.9 s, 100 univariate fits 0.01 s, 4950 bivariate fits 0.66 s; total 901.7 s
  Genotype engine: 19 streaming passes, 879.1 s, 249.8 GFLOPS (FP32 FMA) average, threads 98% busy inside passes
  Peak memory: 1.69 GB. Total wall time: 915.8 s (CPU time 7093.7 s = 97% of 8 threads)
the same three hours earlier, before the orthogonalisation moved to the FP32 kernels and the phenotype text was released
  Lanczos: 18 passes, 717.2 s in passes, 25.4 s orthogonalising, 2.1 s in 6 convergence check(s); basis 729.91 MB
  Peak memory: 2.07 GB. Total wall time: 776.3 s (CPU time 5633.3 s = 91% of 8 threads)
100,706 individuals, 1 trait, --out-of-core: version 0.11 (reads the .bed in place) | version 0.10 code (cache file), run back to back
  0.11:  18 passes, 166.1 s; V(G)/Vp 0.506935 0.005548; Peak memory: 439.77 MB. Total wall time: 171.9 s
  0.10:  18 passes, 155.1 s; V(G)/Vp 0.506935 0.005548; Peak memory: 843.56 MB. Total wall time: 173.7 s (17.8 s of it writing the 6.6 GB cache)
passes against N (1 trait, h2 = 0.5)
  N = 12,500: 10 passes | 25,000: 12 | 50,000: 14 | 100,706: 18
~~~

Calibration against the simulated truth (estimate minus realised value, z = difference / reported SE):

~~~
3,977 individuals, --exact
  h2: n=100  mean(est-true)=+0.0105 (SE of mean 0.0118)  sd(est-true)=0.1180  mean z=+0.053  sd z=0.963
  rg (true h2 of both >= 0.30): n=2117  mean(est-true)=-0.0014  sd=0.2098  median SE=0.1999  mean z=-0.006  sd z=0.924
  rg (true h2 of both >= 0.45): n=495   mean(est-true)=-0.0010  sd=0.1625  median SE=0.1600  mean z=-0.001  sd z=0.960
100,706 individuals, default
  h2: n=100  mean(est-true)=-0.0021 (SE of mean 0.0005)  sd(est-true)=0.0053  mean z=-0.373  sd z=0.952
  rg (all pairs):               n=4950  mean(est-true)=+0.0000  sd=0.0266  median SE=0.0189  mean z=-0.003  sd z=0.921
  rg (true h2 of both >= 0.30): n=1540  mean(est-true)=-0.0003  sd=0.0096  median SE=0.0106  mean z=-0.027  sd z=0.871
~~~

The h2 shortfall of 0.002 at 100,706 is the known effect of the default pairwise normalisation of missing genotypes
(missing rate 0.27 %) on traits simulated from mean-imputed genotypes; see the missing-genotype rows of section 1.

GCTA 1.94.1 on the 3,977 individuals (same PC, 8 threads): relationship matrix 35.6 s; `--reml` 5.4 to 6.2 s per trait;
`--reml-bivar` 111.8, 119.3 and 145.6 s for three pairs. Estimates next to streml `--exact`:

~~~
                 GCTA                                  streml --exact
h2 t4            0.332974 0.119586  logL -2016.329     0.332974 0.119583  logL -2016.329
h2 t5            0.567908 0.128658  logL -1981.047     0.567905 0.128658  logL -1981.047
h2 t6            0.562719 0.128235  logL -1996.793     0.562717 0.128235  logL -1996.793
rG t5,t6         -0.136182 0.165227  LRT 0.691         -0.136186 0.165227  LRT 0.691
rG t4,t6          0.306926 0.188209  LRT 2.366          0.306938 0.188212  LRT 2.366
rG t3,t5         -0.100514 0.222719  LRT 0.187         -0.100524 0.222719  LRT 0.187
~~~

Regions, 100,706 individuals, trait t6, `--missing mean`:

~~~
chromosome 22, 5,734 variants
  genotypes, 15 probes            V(G)/Vp 0.012837 0.001179  LRT 210.285   2.5 s
  --write-ld-matrix               44.0 s, peak 805 MB
  statistics + LD matrix (exact)  V(G)/Vp 0.012831 0.001178  LRT 210.244   14.8 s (products 1.5 s, orthogonalising 7.4 s, eigenvalues 5.7 s)
first 9,220 variants of chromosome 1
  genotypes, 15 probes, seeds 1 2 3   V(G)/Vp 0.018767 | 0.019053 | 0.019160 (SE 0.00144)   2.4 s each
  genotypes, 100 probes, seeds 1 2    V(G)/Vp 0.019124 | 0.019018
  genotypes, 400 probes               V(G)/Vp 0.019063 0.001447  LRT 300.204
  genotypes, default (82 probes chosen by the program)   V(G)/Vp 0.019159 0.001451  LRT 301.483   19.6 s
  statistics + LD matrix (exact)      V(G)/Vp 0.019054 0.001447  LRT 300.134   60.3 s (products 11.5 s, orthogonalising 32.1 s, eigenvalues 16.1 s)
  --write-ld-matrix                   274.6 s with other jobs running, peak 1.42 GB
chromosome 22 on 12,500 of the individuals: the two exact routes
  genotypes, --exact (space closed at dimension 5,959 of 12,499)   V(G)/Vp 0.010374 0.006097  LRT 3.275  P 3.5177e-02   28.8 s
  statistics + LD matrix                                           V(G)/Vp 0.010374 0.006097  LRT 3.275  P 3.5177e-02   15.9 s
~~~

In a region the 15-probe default carries a Monte-Carlo error of about 0.14 standard errors, because the relationship
matrix of a few thousand variants has low rank; the LD-matrix analysis has none.

1,000 traits on the 3,977 individuals (499,500 pairs; the run switches to exact mode by itself):

~~~
block of 64 random vectors (version 0.11.0)
  Lanczos: 63 passes, 88.6 s in passes, 4.0 s orthogonalising, 19.1 s in 1 convergence check(s); basis 60.32 MB
  time            Lanczos 111.7 s, 1000 univariate fits 0.09 s, 499500 bivariate fits 155.98 s; total 278.1 s
  Peak memory: 1.27 GB. Total wall time: 287.9 s
block of the 1,000 traits (tried first: band matrix 1,000 wide)
  Lanczos: 4 passes, 86.9 s in passes, 54.7 s orthogonalising, 208.5 s in 1 convergence check(s); basis 60.32 MB
  time            Lanczos 350.2 s, 1000 univariate fits 0.09 s, 499500 bivariate fits 149.13 s; total 515.1 s
difference between the two: h2 at most 0.00002 SE; rG at most 0.0011 SE (rms 0.00001 SE) over 440,032 pairs with SE < 1
~~~

Memory cap of the Lanczos basis (`--krylov-basis-gb 0.03`: latest three blocks kept) against the full basis, 25,000
individuals, 100 traits, 12 passes: every h2 and every rG equal to four decimals of a standard error (basis 28.6 MB
instead of 124 MB).

Out-of-core reading, one trait, 100,706 individuals, 18 passes. Helper threads that read ahead (`--read-ahead`) made
the run slower on this fully loaded, power-limited PC, so they are off by default:

~~~
workers read their own rows (default)   172.5 s, threads 95 % busy inside passes, 187.8 GFLOPS
--read-ahead 2                          197.7 s, 166.2 GFLOPS
--read-ahead 6                          198.6 s, 165.3 GFLOPS
rows read one stretch per variant run, one file handle (before the fix)   213.9 s, threads 54 % busy
~~~

Size of a work item out-of-core, 100 traits (115 vectors), 100,706 individuals: with one kernel block of 256 variants
per item every block streams all vectors through memory again, and a pass took 800 CPU-seconds instead of 296 with
four blocks per item. The engine therefore keeps at least four blocks per item when a pass carries 64 vectors or more.

Low-rank region with many traits (2,000 variants of chromosome 22, 3,977 individuals, `--exact`): 100 traits started
from the block of traits and 200 traits started from 64 random vectors (trait coordinates from the finished basis,
the part outside it as nodes at zero) agree on the 100 common traits: h2 within 0.0001 SE, LRT within 0.001, rG
within 0.0001 SE. The 200-trait run with its 19,900 pairs took 5.2 s.

## 9. Version 0.12.0: missing phenotypes, GCTA and HEELS on the same inputs (2026-12-09)

Same PC and genotypes as section 8 (3,977 individuals with proteomic measurements, 295,631 variants; 8 threads).
100 simulated traits (`--simulate 100 --sim-h2 0.1 0.2 0.3 0.4 0.5 0.6 --seed 11`), then a share of the values of
traits 2 to 100 set to NA at random. Nobody is dropped: every missing value gets an indicator covariate (exact mode).

| values missing | individuals with a missing value | n per trait | Lanczos (of which eigen step and first fits) | 4,950 bivariate fits | total | peak memory |
|---|---|---|---|---|---|---|
| none | 0 | 3,977 | | | 57 s (section 8) | 0.57 GB |
| 1 % (4,001 values) | 2,577 | 3,921 to 3,977 | 81 s (23 s) | 70 s | 152 s | 0.62 GB |
| 3 % (11,807 values) | 3,795 | 3,833 to 3,977 | 110 s | 451 s | 562 s (machine shared) | 0.69 GB |

GCTA 1.95.1 (`--reml`, `--reml-bivar a b --reml-bivar-lrt-rg 0`, GRM of the 3,977, the 1 % file) against streml:

| quantity | GCTA | streml |
|---|---|---|
| h2 t4 (n 3,939) | 0.350453 (0.121565), logL -1995.667, LRT 17.891 | 0.350452 (0.121564), logL -1995.667, LRT 17.891 |
| h2 t7 (n 3,934), estimate at zero | V(e) 0.992894, logL -1956.711 | ve 0.992894, logL -1956.711 after the boundary fix below |
| rG t5,t6 (7,869 observations) | -0.101766 (0.169117), LRT 0.366, h2 0.544561 / 0.563788 | -0.101771 (0.169117), LRT 0.366, h2 0.544557 / 0.563786 |
| rG t1,t9 (7,907 observations) | -0.421346 (0.537129), LRT 1.029 | -0.421340 (0.537225), LRT 1.029 |
| rG t20,t33 (7,876 observations) | 0.216164 (0.425056), LRT 0.321 | 0.216191 (0.425076), LRT 0.321 |

GCTA took 23 to 25 s per univariate fit (4 threads) and 8.4 to 10.3 min per bivariate fit (3 threads, three at once).

Boundary fix: the AI-REML loop could declare convergence in the iteration in which a variance was moved back to
zero, with the residual variance still at the value of the unbounded step (2 to 5 % too high for traits with an
estimate of h2 = 0; logL up to 2 units too low). The loop now goes on until that variance is held fixed. On the
small test data a trait at the boundary gave ve 0.262094 / logL 156.408 before and 0.256942 / 156.495 after, the
values of the dense engine.

HEELS (github.com/huilisabrina/HEELS, cloned 2026-12-09, Python 3.12, numpy 2.2.6, scipy 1.18.1; the import of
pandas-plink replaced by a stub because the package does not build on Windows and the summary-statistics route
does not call it) and streml on the same inputs: chromosome 22, 5,734 variants, z-scores and LD matrix of 100,706
individuals written by streml (`--missing mean --write-sumstats --write-ld-matrix`), trait t3 of
`--chrom 22 --simulate 6 --sim-h2 0.01 0.02 0.05 --seed 77` (true h2 0.05).

HEELS command: `run_HEELS.py --sumstats_fp h22_t3.txt --ld_fp h22.npz --ld_snp_fp h22 --init_values 0.1,0.9 --N 100706 --tol 1e-4 --calc_var`

| | HEELS | streml `--sumstats --ld-matrix --fit` |
|---|---|---|
| sigma_g^2 | 0.052340 (0.002217) | 0.051879 (0.002216) |
| sigma_e^2 | 0.948204 (0.004325) | 0.948552 (0.004321) |
| h2 | 0.052312 (0.002135) | 0.051857 (0.002135) |
| time | 37 min 34 s for 20 iterations with the machine shared; 143 s for 2 iterations when quiet (72 s each) | 8.3 s quiet (20.6 s with 4 threads while shared) |

The last HEELS steps changed sigma_g^2 by -0.000176, -0.000143, ... (ratio 0.81), so the iteration stopped about
0.0005 above its limit, which is streml's estimate. The other five traits from statistics and LD matrix (streml):
t1 0.008123 (0.001026), t2 0.021888 (0.001425), t4 0.009645 (0.001063), t5 0.019600 (0.001366), t6 0.052874 (0.002124);
true values 0.01, 0.02, 0.01, 0.02, 0.05.

Tests of this version: 33 unit-test groups, 1,174 checks; tests/integration.sh 70 checks.
