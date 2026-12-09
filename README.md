# streml

streml estimates SNP heritability and genetic correlations by REML straight from genotype files. It never builds
the N × N relationship matrix: it only multiplies the genotype matrix by blocks of vectors, so time grows with
N × M and memory stays small.

It is one C++17 program for Linux and Windows. Phenotype, covariate, `.hsq` and GRM files follow the GCTA formats,
so existing inputs and downstream scripts work. The code is written from the published methods and shares none
with GCTA or HEELS.

## Why use it

- It gives the REML answer. In exact mode the estimates, standard errors and log-likelihoods match GCTA to five
  or six digits, with or without missing phenotypes.
- It handles cohorts GCTA cannot. One trait on 100,706 individuals and 295,631 variants takes 2.9 min and 0.44 GB
  on an 8-core desktop. GCTA would first need a 20 GB relationship matrix.
- It fits many traits in one run. A single run returns the heritability of every trait and the genetic correlation
  of every pair. For 100 traits (4,950 pairs) that takes 27 s on 3,977 individuals and about 15 min on 100,706.
  GCTA needs about 2 min per pair on the 3,977, which is a week for the 4,950 pairs.
- It keeps every observation. A missing value removes that value only. A heritability uses everyone with the
  trait, and a genetic correlation uses every observation of the two traits, as GCTA's bivariate REML does.
- It runs REML from summary statistics. Given z-scores and the in-sample LD matrix of a region, the input HEELS
  takes, it returns the exact REML estimate. On the same inputs (5,734 variants, 100,706 individuals) streml took
  8 s and HEELS about 24 min.
- It reads PLINK `.bed`, PLINK 2 and BGEN files directly, and with `--out-of-core` a 7.4 GB `.bed` stays on disk.

## Build

```
make                 # Linux (g++) or Windows (Rtools / MinGW-w64): build/streml, streml-sim, streml-convert, unit_tests
make test            # unit tests, then tests/integration.sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j
```

The SIMD level is fixed at compile time. Use `make ARCH=-march=native` on the machine that will run it, or
`ARCH=-march=skylake-avx512` for AVX-512 nodes. The default is `-march=haswell` (AVX2 and FMA).
`cross/build_linux.py` cross-builds Linux binaries from Windows with Zig. They need glibc 2.17 or later.

## Quick start

```
# heritability of one trait
streml --bed geno --traits-file pheno.txt --trait 1 --num-covar covar.txt --fit --out h2

# 100 traits: every heritability and all 4,950 genetic correlations (many.h2.tsv, many.rg.tsv)
streml --bed geno --traits-file pheno.txt --trait all --num-covar covar.txt --fit --out many

# the same as exact REML, for up to about 30,000 individuals
streml --bed geno --keep-samples ids.txt --traits-file pheno.txt --trait all --fit --exact --out many_exact

# a large cohort on little memory: the .bed is read in place in every pass
streml --bed geno --traits-file pheno.txt --trait all --fit --out-of-core --out big

# a region without genotypes: write the statistics and the LD matrix once, then fit from those two files
streml --bed geno --chrom 22 --traits-file pheno.txt --num-covar covar.txt --missing mean --write-sumstats --write-ld-matrix --out chr22
streml --sumstats chr22.sumstats.tsv --ld-matrix chr22 --fit --out chr22_from_ld

# traits with known heritabilities and correlations, simulated on your own genotypes
streml --bed geno --simulate 100 --sim-h2 0.1 0.3 0.5 --out sim
```

Phenotype and covariate tables are `FID IID value ...`. A header line that starts with `FID IID` names the
columns. `NA` and `-9` mark missing values. An intercept is always fitted. `streml --help` lists every option, and
`streml --list-renamed` maps GCTA option names to streml's.

## Many traits

With more than 8 traits, or with `--pairwise`, `--fit` returns two tables. `<out>.h2.tsv` has one row per trait
with n, h2, its SE, the variance components, the log-likelihood and the likelihood-ratio test of h2 = 0.
`<out>.rg.tsv` has one row per pair with rg, its SE, the likelihood-ratio test of rg = 0 (two-sided P), the
genetic and residual covariances, the residual and phenotypic correlations and the number of individuals with
both traits. With 200,000 pairs or more the table is written as `.rg.tsv.gz`.

The model needs one genetic component and the same covariates for all traits.

### How it works

streml runs one block-Lanczos recursion on the relationship matrix K, starting from all T trait vectors. Fifteen
random probe vectors run alongside for the log-determinant. The recursion reduces K to a band matrix. Its
eigenvalues t_j and the coordinates c_j of the traits in its eigenvectors turn the REML likelihood of any one
trait or pair of traits into a sum over a few hundred nodes:

```
logL(G, R) = -1/2 [ sum_n w_n log|k_n G + R|  +  sum_j c_j' (t_j G + R)^-1 c_j ] + constant
```

Each trait and each pair is then fitted by AI-REML on that sum, with its own standard errors and likelihood-ratio
test. No further pass over the genotypes is needed, and a bivariate fit takes about 2 ms.

### Exact mode

`--exact` runs the recursion until the basis spans the whole space. The band matrix then holds the full spectrum
of K, no probes are needed and the fits are exact REML. The work equals that of building the relationship matrix,
so this suits up to about 30,000 individuals. streml switches to it by itself when there are many traits for few
individuals (more than one trait per eight individuals), because the traits alone would span the space.

### Missing phenotypes

Nobody is dropped for a missing value.

Up to 30,000 individuals, streml analyses everyone with at least one trait and gives every missing value its own
indicator covariate. That is the REML likelihood of the observed values alone. A heritability therefore rests on
everyone with the trait, and a genetic correlation on every observation of the two traits, including people with
only one of them. This is the model GCTA fits with `NA` phenotypes, and the results agree (table below). The fits
are exact. A pair costs more as its traits miss more values, in proportion to the square of that number: 100
traits on 3,977 individuals took 1 min with complete data, 2.6 min with 1 % missing and about 9 min with 3 % missing.

When whole groups of traits are missing in the same people (two panels measured in different subcohorts), add
`--by-pattern`. streml then makes one run per set of individuals and one per pair of sets, on the people in both.
Above 30,000 individuals that is the only route, and it stops with a message when the traits fall into more than
five different sets (`--max-pattern-runs`). `--complete-cases` keeps only the individuals with every trait.

## A region from summary statistics and its LD matrix

For a region with p variants, the REML likelihood needs the phenotype only through the z-scores and the genotypes
only through the p × p LD matrix of the same individuals. `--ld-matrix` fits that likelihood from the two files.
It takes the full spectrum of the LD matrix, so the result is exact REML for the region, the same number the
genotypes would give, in O(p³) operations.

`--write-ld-matrix` writes `<out>.ld.bin` (p × p correlations, FP32), `<out>.ld.snps` and `<out>.ld.info`. Run it
together with `--write-sumstats` so that both files come from the same individuals. A plain correlation matrix
with a `SNP A1 A2` list from another tool also works; the fit then assumes standardised genotypes and an intercept
as the only covariate.

The LD must come from the GWAS individuals themselves. A reference panel is not a substitute. HEELS has the same
condition. The limit is 30,000 variants per region.

## Other analyses

streml also fits joint multi-trait REML for up to 8 traits (`--trait 1,2,3 --fit`, with `--test-rg` and
`--fix-rg`), several genetic components (`--strata-ld`, `--strata-maf`, `--strata-file`, `--strata-chrom`,
`--env`, `--sparse-grm`, `--dense-grm`), moment estimates (`--moments`), LD score regression (`--ldsc`),
association statistics (`--write-sumstats`) and principal components (`--pcs`, `--adjust-pcs`).

Two conventions differ from other programs. Missing genotypes are not imputed by default: every pair of
individuals is normalised by the variants observed in both, as in GCTA (`--missing mean` imputes the mean). The
P-value of rg = 0 is two-sided; GCTA prints half of it.

## Cost

N is the number of individuals, M the number of variants, T the number of traits, B the number of probes (15),
s the number of passes over the genotypes and n = T·s the size of the band matrix.

| step | time | memory |
|---|---|---|
| read the genotypes once | O(N·M) | N·M/4 bytes in memory, or 8 to 32 MB per thread with `--out-of-core` |
| one pass, K × (T + B) vectors | O(N·M·(T + B)) | 24·N·(T + B) bytes |
| orthogonalise the new block, pass j | O(N·T²·j) | 4·N·T bytes per pass for the basis |
| eigenvalues of the band matrix | O(T³·s²) | O(n·T) |
| T univariate and T(T−1)/2 bivariate fits | O(T³·s) per likelihood evaluation | O(n·T) |
| whole run | O(N·M·(T + B)·s + N·T²·s² + T³·s²) | 4·N·T·s + 24·N·(T + B) bytes plus the genotypes |

The passes dominate: 96 % of the time for 100 traits on 100,706 individuals. The number of passes s does not
depend on T. It grows with the heritability and slowly with N. For one trait with h2 = 0.5 and 295,631 variants:

| N | 3,977 | 12,500 | 25,000 | 50,000 | 100,706 |
|---|---|---|---|---|---|
| passes | 10 | 10 | 12 | 14 | 18 |

Exact mode costs O(N²·M) for the products, O(N³) for the orthogonalisation and 4·N² bytes for the basis. With
fewer variants than individuals these become O(N·M²) and 4·N·M bytes. With missing values, one likelihood
evaluation of a pair costs O(m²·N), where m is the number of missing values of its two traits. `--ld-matrix`
costs O(p³) time and 8·p² bytes, and writing the LD matrix from genotypes costs O(N·p²).

For comparison, GCTA builds the relationship matrix in O(N²·M) time and O(N²) memory, and every REML iteration
costs O(N³) for one trait and eight times that for a pair. HEELS costs O(p³) per iteration and O(p²) memory.

### Measured

100,706 individuals × 295,631 array variants (7.4 GB `.bed`), traits simulated on them with `--simulate`. Intel
Core i7-14700T (35 W), 16 GB RAM, Windows 11, `--threads 8`. This CPU is power-limited, so the same run varies by
up to 50 % with the temperature of the machine. The table gives single runs.

| analysis | individuals | traits | passes | wall time | peak memory |
|---|---|---|---|---|---|
| every h2 and rg (4,950 pairs) | 3,977 | 100 | 12 | 27 s | 0.48 GB |
| the same with `--exact` | 3,977 | 100 | 40 | 57 s | 0.57 GB |
| the same with 1 % of the values missing | 3,977 | 100 | 40 | 2.6 min | 0.62 GB |
| the same with 3 % of the values missing | 3,977 | 100 | 40 | about 9 min | 0.69 GB |
| every h2 and rg (499,500 pairs) | 3,977 | 1,000 | 63 | 4.8 min | 1.3 GB |
| every h2 and rg, `--out-of-core` | 100,706 | 100 | 18 | 13 to 15 min | 1.7 GB |
| one trait, `--out-of-core` | 100,706 | 1 | 18 | 2.9 min | 0.44 GB and a 0.46 GB file of carrier lists |
| one trait, in memory | 50,000 | 1 | 14 | 56 s | 3.4 GB |
| chromosome 22 (5,734 variants), from genotypes | 100,706 | 1 | 10 | 2.5 s | 0.39 GB |
| chromosome 22, from statistics and LD matrix | LD of 100,706 | 1 | | 8 to 15 s | 0.31 GB |

### One million individuals

Nothing this large was run. This is the cost model applied to the measurements above, for M = 295,631.

The pass counts fit s² ≈ 75 + 0.0025·N, which gives about 50 passes at N = 10⁶ for h2 = 0.5, and fewer for less
heritable traits. A pass costs ten times what it costs at 100,706.

| N = 1,000,000, M = 295,631, 8 threads of this PC | one trait | 100 traits, all 4,950 pairs |
|---|---|---|
| time per pass | about 1.5 min | about 7 min |
| passes | about 50 | about 50 |
| total time | about 1.3 h | about 6 h |
| memory | about 1.5 GB | about 7 GB, plus 0.4 GB per pass for the basis (20 GB, or the `--krylov-basis-gb` cap) |
| genotypes | 74 GB, read from disk in every pass with `--out-of-core` | the same |

A 32- or 64-core server with AVX-512 shortens the passes roughly in proportion to its floating-point throughput.
GCTA's relationship matrix for the same cohort would take 2 TB in single precision.

## Agreement with GCTA

GCTA and streml on the same 3,977 individuals and 295,631 variants, traits simulated on these genotypes.

| complete data (GCTA 1.94.1) | GCTA | streml `--exact` | streml default (15 probes) |
|---|---|---|---|
| h2, trait 4 | 0.332974 ± 0.119586 | 0.332974 ± 0.119583 | 0.332129 ± 0.120448 |
| h2, trait 5 | 0.567908 ± 0.128658 | 0.567905 ± 0.128658 | 0.566264 ± 0.130062 |
| logL, trait 4 / 5 | −2016.329 / −1981.047 | −2016.329 / −1981.047 | −2016.347 / −1981.084 |
| rg, traits 5 and 6 | −0.136182 ± 0.165227, LRT 0.691 | −0.136186 ± 0.165227, LRT 0.691 | −0.136191 ± 0.165748, LRT 0.690 |
| rg, traits 4 and 6 | 0.306926 ± 0.188209, LRT 2.366 | 0.306938 ± 0.188212, LRT 2.366 | 0.306620 ± 0.188660, LRT 2.355 |

The default mode differs from exact REML by about 0.01 standard errors, and its standard errors include that
Monte-Carlo part.

| 1 % of the values missing (GCTA 1.95.1) | GCTA | streml |
|---|---|---|
| h2, trait 4 (n = 3,939) | 0.350453 ± 0.121565, logL −1995.667, LRT 17.891 | 0.350452 ± 0.121564, logL −1995.667, LRT 17.891 |
| rg, traits 5 and 6 (7,869 observations) | −0.101766 ± 0.169117, LRT 0.366 | −0.101771 ± 0.169117, LRT 0.366 |
| rg, traits 1 and 9 (7,907 observations) | −0.421346 ± 0.537129, LRT 1.029 | −0.421340 ± 0.537225, LRT 1.029 |
| rg, traits 20 and 33 (7,876 observations) | 0.216164 ± 0.425056, LRT 0.321 | 0.216191 ± 0.425076, LRT 0.321 |

| task, 3,977 individuals, 8 threads | GCTA | streml |
|---|---|---|
| relationship matrix | 36 s | not built |
| one heritability | 5.5 s | part of the run below |
| one genetic correlation | 112 to 146 s | 2 ms after the run below |
| 100 heritabilities and 4,950 genetic correlations | about 7 days (extrapolated from the rows above) | 27 s default, 57 s exact |

## Against HEELS

HEELS (Li, Mazumder and Lin, Nat Commun 2023) estimates the heritability of a region from z-scores and the
in-sample LD matrix. It iterates on the REML score equations and solves a p × p system in every iteration.

Both programs were run here on the same files: chromosome 22, 5,734 variants, z-scores and LD matrix of 100,706
individuals written by streml, a simulated trait with a true heritability of 0.05 on that chromosome. HEELS ran
with the exact LD matrix and the settings of its demo (`--tol 1e-4 --calc_var`).

| | HEELS | streml `--ld-matrix` |
|---|---|---|
| genetic variance | 0.052340 ± 0.002217 | 0.051879 ± 0.002216 |
| residual variance | 0.948204 ± 0.004325 | 0.948552 ± 0.004321 |
| h2 | 0.052312 ± 0.002135 | 0.051857 ± 0.002135 |
| run time | about 24 min: 20 iterations at 72 s each on a quiet machine (the full run took 37.6 min while the machine was shared) | 8.3 s |

The standard errors are the same because both use the REML information. The estimates differ by 0.2 standard
errors because HEELS stopped early. Its steps were still shrinking the genetic variance by about 20 % each when
they fell under the tolerance, which leaves it about 0.0005 above the value it was heading for. That value is
streml's, the maximum of the REML likelihood.

| | HEELS | streml |
|---|---|---|
| input | z-scores, in-sample LD matrix | the same, or genotypes |
| result | iterative solution of the REML score equations | the REML maximum from the full spectrum of the LD matrix |
| whole genome | not feasible, the cost grows as p³ | 295,631 variants × 100,706 individuals in 2.9 min for one trait, from genotypes |
| several traits | no | every heritability and every genetic correlation in one run, from genotypes |
| compact LD for sharing (banded plus low rank) | yes | no, the full matrix is used, 4·p² bytes |

HEELS's banded and low-rank approximations of the LD are faster than its exact route (44 to 63 s against 235 s
for 9,220 variants in the paper) at 92 to 99.5 % of the efficiency of REML. They were not run here.

From genotypes, streml fits the same region in 2.5 s with 15 probes (h2 = 0.012837 ± 0.001179 against the exact
0.012831 ± 0.001178 for another trait). In a region the default probes leave a Monte-Carlo error of about 0.1
standard errors, so streml raises their number by itself when there are fewer than half as many variants as
individuals.

## Limits and what was checked

Checked on this PC (Windows 11, MinGW-w64 build):

- 33 unit-test groups with 1,174 checks. They compare the many-trait engine (exact, with probes, with missing
  values, by pattern) and the LD-matrix fit with a dense REML reference.
- `tests/integration.sh`, 70 checks.
- Exact mode against GCTA on real genotypes, with complete traits and with missing values (tables above).
- The two exact routes against each other on a region (genotypes and LD matrix, 12,500 individuals): identical
  digits.
- HEELS on the same inputs as streml, one region and one trait (table above).
- Calibration against simulated truth. With 3,977 individuals and `--exact`, the mean error of 100 heritabilities
  is +0.011 (SE 0.012) and their z-scores have SD 0.96. With 100,706 individuals the mean error of 4,950 genetic
  correlations is 0.000 and the SD of z is 0.92.

Limits:

- Nothing above 100,706 individuals was run. The figures for one million are extrapolations.
- The Linux binaries were cross-compiled and linked but not run. The AVX-512, MPI and CUDA code paths were not run.
- Above 30,000 individuals, traits with scattered missing values (a different set of people for every trait) have
  no fast route. Use `--complete-cases`, or analyse traits with the same missing values together.
- With many missing values per trait the exact route slows down (3 % missing on 3,977 individuals: about 9 min for
  4,950 pairs). `--no-test` skips the likelihood-ratio tests, which are a second fit for every pair.
- The many-trait mode takes one genetic component and one set of covariates. Other models go through the joint
  fit of up to 8 traits.
- `--ld-matrix` fits one trait at a time and needs the full LD matrix of the GWAS individuals.
- A heritability estimated at zero is reported with a standard error of zero.
- The Monte-Carlo error of the default mode is 0.01 to 0.1 standard errors and is included in the reported SE.
  For a likelihood-ratio test near a threshold, use `--exact` where N allows it.

`bench/RESULTS.md` holds the recorded output. `docs/streml_manual.pdf` describes the options and methods of the
older analyses in detail.

## References

Yang et al. 2010, 2011 (GREML, GCTA) · Gilmour, Thompson and Cullis 1995 (AI-REML) · Lee et al. 2012 (bivariate
GREML) · Golub and Underwood 1977 (block Lanczos) · Golub and Meurant 2010 (matrices, moments and quadrature) ·
Ubaru, Chen and Saad 2017 (stochastic Lanczos quadrature) · Border and Becker 2019 (stochastic Lanczos REML) ·
Loh et al. 2015 (BOLT-REML) · Li, Mazumder and Lin 2023 (HEELS) · Schwarz 1968 (tridiagonalisation of band
matrices).
