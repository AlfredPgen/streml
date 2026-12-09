#include <ctime>
#include "app.hpp"
#include "geno_io.hpp"
#include "he.hpp"
#include "kernels.hpp"
#include "ld.hpp"
#include "pca.hpp"
#include "reml_eval.hpp"
#include "sumstats.hpp"
#include <algorithm>
#include <fstream>
#include <map>
#include <set>
#include <omp.h>

namespace streml {

static const char* VERSION = "0.12.0";

// ------------------------------------------------------------------------------------------------------------
// The command line is defined by ONE table. --help, argument validation, "did you mean" hints and the flag
// reference of the manual (--list-flags) are all generated from it.
struct FlagDef {
  const char* name;   // without the leading "--"
  const char* args;   // argument synopsis ("" for a switch)
  int amin, amax;     // allowed number of values (amax < 0: any number)
  const char* def;    // default, as text ("" if there is none)
  const char* cat;    // section of the help text
  const char* help;
};
static const char* C_IN = "Genotype input";
static const char* C_FILT = "Sample and variant filters";
static const char* C_STORE = "Genotype storage";
static const char* C_TRAIT = "Traits and covariates";
static const char* C_MODEL = "Genetic model";
static const char* C_RUN = "Analyses";
static const char* C_SS = "Summary statistics";
static const char* C_REML = "REML model and tests";
static const char* C_NUM = "REML numerics";
static const char* C_MOM = "Moment estimators";
static const char* C_SIM = "Simulation";
static const char* C_PERF = "Performance and runtime";
static const char* C_OUT = "Output and help";

static const FlagDef FLAGS[] = {
    // ---- genotype input
    {"bed", "PREFIX", 1, 1, "", C_IN, "PLINK 1 binary genotypes: PREFIX.bed, PREFIX.bim, PREFIX.fam."},
    {"bed-list", "FILE", 1, 1, "", C_IN, "Text file with one PLINK 1 prefix per line (for example one per chromosome); all files must list the same samples in the same order."},
    {"pgen", "PREFIX", 1, 1, "", C_IN, "PLINK 2 genotypes: PREFIX.pgen with PREFIX.pvar and PREFIX.psam."},
    {"pgen-bimfam", "PREFIX", 1, 1, "", C_IN, "PLINK 2 PREFIX.pgen accompanied by PLINK 1 style PREFIX.bim and PREFIX.fam."},
    {"pgen-list", "FILE", 1, 1, "", C_IN, "Text file with one PLINK 2 prefix per line."},
    {"bgen", "FILE", 1, 1, "", C_IN, "BGEN v1.2 / v1.3 file (zlib or zstd compressed, 8-bit or 16-bit probabilities). FILE.bgi is used when present."},
    {"bgen-sample", "FILE", 1, 1, "", C_IN, "Oxford .sample file that names the samples of the BGEN file(s). Needed when the BGEN file has no sample identifier block."},
    {"bgen-list", "FILE", 1, 1, "", C_IN, "Text file with one BGEN path per line."},
    {"dense-grm", "PREFIX", 1, 1, "", C_IN, "Pre-computed relationship matrix in GCTA binary format (PREFIX.grm.bin, .grm.N.bin, .grm.id), used as a dense component. Memory is N x N x 4 bytes, so this is for small N only."},
    {"dense-grm-list", "FILE", 1, 1, "", C_IN, "Text file with one binary GRM prefix per line; each becomes its own variance component."},
    {"sparse-grm", "PREFIX", 1, 1, "", C_IN, "Sparse relationship matrix (PREFIX.grm.sp with rows 'i j value', PREFIX.grm.id) added as an extra component, e.g. a thresholded family GRM."},
    // ---- filters
    {"keep-samples", "FILE", 1, 1, "", C_FILT, "Analyse only the individuals listed in FILE (family ID and individual ID per line)."},
    {"drop-samples", "FILE", 1, 1, "", C_FILT, "Exclude the individuals listed in FILE."},
    {"keep-variants", "FILE", 1, 1, "", C_FILT, "Use only the variants whose identifiers are listed in FILE (first column)."},
    {"drop-variants", "FILE", 1, 1, "", C_FILT, "Exclude the variants whose identifiers are listed in FILE."},
    {"chrom", "NAME", 1, 1, "", C_FILT, "Use only variants on this chromosome."},
    {"autosomes", "", 0, 0, "", C_FILT, "Use only autosomal variants (chromosomes 1 to --n-autosomes)."},
    {"n-autosomes", "N", 1, 1, "22", C_FILT, "Number of autosomes of the species."},
    {"min-maf", "X", 1, 1, "0", C_FILT, "Drop variants whose minor allele frequency in the analysed sample is below X."},
    {"max-maf", "X", 1, 1, "0.5", C_FILT, "Drop variants whose minor allele frequency is above X (useful to build rare-variant components)."},
    {"min-mac", "X", 1, 1, "0", C_FILT, "Drop variants whose minor allele count is below X."},
    {"max-missing", "X", 1, 1, "1", C_FILT, "Drop variants whose fraction of missing genotypes exceeds X."},
    {"min-info", "X", 1, 1, "0", C_FILT, "Drop imputed variants whose IMPUTE-style INFO score, computed from the genotype probabilities or dosages, is below X."},
    // ---- storage
    {"keep-dosage", "", 0, 0, "", C_STORE, "Store imputed dosages with 8 bits per genotype instead of 2-bit hard calls (4 times the memory; carrier lists are not used)."},
    {"call-threshold", "X", 1, 1, "0.5", C_STORE, "When dosages are converted to hard calls, a genotype further than X from the nearest integer becomes missing (0.5 = always call)."},
    {"carrier-threshold", "X", 1, 1, "0.05", C_STORE, "Variants whose share of non-reference (or missing) calls is below X are stored as lists of carriers instead of 2 bits per sample; time and memory then scale with the number of carriers. 0 turns this off."},
    {"missing", "MODE", 1, 1, "pairwise", C_STORE, "Treatment of missing genotypes: 'pairwise' normalises every pair of individuals by the variants observed in both (no imputation); 'mean' imputes the allele frequency; 'mean-fixdiag' imputes off-diagonal terms but keeps each individual's exact diagonal."},
    {"out-of-core", "[FILE]", 0, 1, "", C_STORE, "Keep the packed genotypes in a cache file on disk and stream them from there in every pass, so that memory no longer grows with the number of variants. FILE names the cache (default: <out>.geno.cache.<rank>, removed at exit)."},
    // ---- traits
    {"traits-file", "FILE", 1, 1, "", C_TRAIT, "Phenotype table: family ID, individual ID, then one column per trait; NA or -9 mark missing values. A header line starting with FID or #IID supplies trait names."},
    {"trait", "K[,K..]|all", 1, -1, "1", C_TRAIT, "Trait column(s) to analyse, counted from 1. More than one column requests a multivariate model with genetic and residual covariance matrices; 'all' takes every column."},
    {"num-covar", "FILE", 1, 1, "", C_TRAIT, "Numeric covariates (family ID, individual ID, values...). An intercept is always included."},
    {"cat-covar", "FILE", 1, 1, "", C_TRAIT, "Categorical covariates; every column is expanded into indicator variables."},
    {"num-covar-for", "K FILE [K FILE..]", 2, -1, "", C_TRAIT, "Numeric covariates that apply to trait K only (repeat the pair for several traits)."},
    {"cat-covar-for", "K FILE [K FILE..]", 2, -1, "", C_TRAIT, "Categorical covariates that apply to trait K only."},
    {"adjust-pcs", "K", 1, 1, "0", C_TRAIT, "Compute the top K principal components of the genotypes by streaming randomized PCA and add them as covariates."},
    {"pcs", "K", 1, 1, "0", C_TRAIT, "Compute and write the top K principal components (<out>.eigenvec, <out>.eigenval) without adding them to the model."},
    {"pc-oversample", "N", 1, 1, "10", C_TRAIT, "Extra random vectors carried by the randomized PCA."},
    {"pc-iters", "N", 1, 1, "4", C_TRAIT, "Power iterations of the randomized PCA."},
    {"env", "FILE", 1, 1, "", C_TRAIT, "Environmental factor(s) for genotype-by-environment components (family ID, individual ID, factor levels...). Main effects enter as fixed effects, the interaction as a random component."},
    {"env-numeric", "", 0, 0, "", C_TRAIT, "Treat the --env columns as quantitative exposures (standardised) instead of categorical factors."},
    {"pop-prevalence", "K1 [K2..]", 1, -1, "", C_TRAIT, "Population prevalence of each binary trait; estimates are then also reported on the liability scale (Lee et al. 2011 transformation)."},
    {"residual-weights", "FILE", 1, 1, "", C_TRAIT, "Per-individual residual variance multipliers (family ID, individual ID, positive weight) for heteroscedastic residuals."},
    // ---- genetic model
    {"alpha", "A", 1, 1, "-1", C_MODEL, "Frequency dependence of effect sizes: Var(per-allele effect) proportional to [2p(1-p)]^A. -1 is the standard GCTA model (every standardised variant contributes equally); -0.25 is a common alternative."},
    {"variant-weights", "FILE", 1, 1, "", C_MODEL, "User-supplied non-negative weight per variant (identifier, weight). Variants without a weight are dropped."},
    {"ld-weights", "", 0, 0, "", C_MODEL, "Compute LDAK-style weights that down-weight variants in regions of strong linkage disequilibrium (local non-negative least squares within --ld-window-kb)."},
    {"strata-ld", "N", 1, 1, "0", C_MODEL, "GREML-LDMS: split the variants into N LD-score quantile bins within every MAF bin and fit one variance component per stratum."},
    {"strata-maf", "X1,X2,..", 1, -1, "0.05,0.1,0.2,0.3,0.4", C_MODEL, "Interior MAF boundaries of the strata used with --strata-ld."},
    {"strata-file", "FILE", 1, 1, "", C_MODEL, "Variant annotation (identifier, label): one variance component per label."},
    {"strata-chrom", "", 0, 0, "", C_MODEL, "One variance component per chromosome."},
    {"ld-window-kb", "KB", 1, 1, "1000", C_MODEL, "Window (each side, in kb) for LD scores and LD weights."},
    {"ld-subsample", "N", 1, 1, "4000", C_MODEL, "Number of randomly chosen individuals used to estimate LD."},
    // ---- analyses
    {"fit", "", 0, 0, "", C_RUN, "Estimate variance components (and, with several traits, genetic and residual covariance matrices) by restricted maximum likelihood."},
    {"moments", "", 0, 0, "", C_RUN, "Method-of-moments (randomized Haseman-Elston) estimates of the same quantities; one or two passes over the genotypes."},
    {"ldsc", "", 0, 0, "", C_RUN, "LD score regression, from the loaded data or from --sumstats with the loaded genotypes as LD reference."},
    {"write-sumstats", "", 0, 0, "", C_RUN, "Write per-variant association statistics (linear regression with the model's covariates) for every selected trait to <out>.sumstats.tsv."},
    {"write-ld-matrix", "", 0, 0, "", C_RUN, "Write the LD matrix of the loaded variants among the analysed individuals, adjusted for the covariates of the model (at most 30000 variants: select a region). Together with --write-sumstats it yields everything --ld-matrix needs."},
    {"write-grm", "", 0, 0, "", C_RUN, "Write the dense relationship matrix in GCTA binary format (N <= 60000; streml itself never needs it)."},
    {"write-freq", "", 0, 0, "", C_RUN, "Write allele frequencies, missingness and INFO per variant to <out>.frq."},
    {"write-ld", "", 0, 0, "", C_RUN, "Write LD scores (and the weights in use) per variant to <out>.score.ld."},
    {"bench", "N M B [MAF]", 0, 4, "100000 8192 16", C_RUN, "Time the genotype kernels on synthetic data: N samples, M variants, B vectors, optionally all variants at one MAF."},
    // ---- summary statistics
    {"sumstats", "FILE", 1, 1, "", C_SS, "Use GWAS summary statistics in place of a phenotype file (single trait). With --fit or --moments the loaded genotypes must be those of the GWAS individuals themselves (in-sample LD); with --ldsc they serve as a reference panel. Columns are recognised by name: SNP, A1, A2, Z or BETA+SE or BETA+P, N."},
    {"ld-matrix", "PREFIX", 1, 1, "", C_SS, "With --sumstats and --fit, and no genotype file: REML heritability of a region from its association statistics and the LD matrix of the same individuals (PREFIX.ld.bin, PREFIX.ld.snps, PREFIX.ld.info as written by --write-ld-matrix; a plain correlation matrix with a SNP / A1 / A2 list also works)."},
    {"sumstats-n", "N", 1, 1, "", C_SS, "GWAS sample size, when the file has no N column (or to override it)."},
    {"sumstats-cg-iter", "N", 1, 1, "200", C_SS, "Maximum conjugate-gradient iterations for reconstructing the phenotype component that lies in the span of the genotypes."},
    {"sumstats-cg-tol", "X", 1, 1, "1e-4", C_SS, "Relative residual at which that reconstruction stops."},
    // ---- REML model / tests
    {"engine", "NAME", 1, 1, "auto", C_REML, "REML algorithm: 'krylov' (one block-Lanczos run, then all iterations and tests on a reduced model; needs a single genetic component and the same samples and covariates for all traits), 'pcg' (stochastic AI-REML with preconditioned conjugate gradients; any model), 'dense' (exact reference, small N), or 'auto'."},
    {"max-iter", "N", 1, 1, "30 (pcg) / 100", C_REML, "Maximum number of REML iterations."},
    {"tol", "X", 1, 1, "1e-4", C_REML, "Convergence threshold on the largest change of any (co)variance parameter, in units of phenotypic variance."},
    {"allow-negative", "", 0, 0, "", C_REML, "Do not constrain variance components to be non-negative (covariance matrices to be positive semi-definite)."},
    {"start", "V1 V2 ..", 1, -1, "", C_REML, "Starting values for the variance components of a single-trait model (one per genetic component, then the residual), as proportions of phenotypic variance."},
    {"test-component", "I [J..]", 1, -1, "1", C_REML, "Likelihood-ratio test for dropping the listed genetic component(s) of a single-trait model."},
    {"test-rg", "S,T,R", 1, -1, "", C_REML, "Likelihood-ratio test of the hypothesis that the genetic correlation between traits S and T equals R (typically 0 or 1). May be given several times."},
    {"no-test", "", 0, 0, "", C_REML, "Skip likelihood-ratio tests."},
    {"fix-rg", "S,T,R", 1, -1, "", C_REML, "Fit the model with the genetic correlation between traits S and T held at R."},
    {"no-residual-cov", "", 0, 0, "", C_REML, "Fix all residual covariances between traits at zero (traits measured on different individuals)."},
    {"loglik", "", 0, 0, "", C_REML, "Report the REML log-likelihood also when the pcg engine is used (costs an extra stochastic log-determinant)."},
    {"max-fit-traits", "N", 1, 1, "8", C_REML, "With more traits than this, --fit no longer fits one joint model: it fits every trait alone and every pair of traits (see --pairwise). Models the pairwise engine cannot take fall back to moment estimates."},
    {"pairwise", "", 0, 0, "", C_REML, "With --fit: REML heritability of every trait and REML genetic correlation of every pair of traits, all from one block-Lanczos run (tables <out>.h2.tsv and <out>.rg.tsv). Needs a single genetic component and the same covariates for all traits. Nobody is dropped for a missing value: a heritability uses everyone with the trait and a genetic correlation every observation of the two traits (see --complete-cases)."},
    {"complete-cases", "", 0, 0, "", C_REML, "With --pairwise: keep only the individuals who have a value for every trait."},
    {"by-pattern", "", 0, 0, "", C_REML, "With --pairwise and traits observed in different sets of individuals: one Lanczos run per set and one per pair of sets (on the individuals of both) also below 30000 individuals, where the default gives every missing value an indicator covariate. Faster when whole groups of traits are missing in the same individuals."},
    {"max-pattern-runs", "N", 1, 1, "15", C_REML, "With --pairwise above 30000 individuals and traits observed in different sets of individuals: the number of Lanczos runs allowed (one per set and one per pair of sets)."},
    {"exact", "", 0, 0, "", C_REML, "With --fit (implies --pairwise): run the Lanczos recursion until it spans the whole space, which gives exact REML without random probes, to the digits GCTA prints. The cost is that of building the relationship matrix, so this is for up to about 30000 individuals."},
    // ---- numerics
    {"probes", "B", 1, 1, "15", C_NUM, "Number of random probe vectors for stochastic traces and log-determinants. More probes reduce Monte-Carlo noise (reported as part of the standard errors) at proportional cost. With fewer than half as many variants as individuals the krylov and pairwise engines raise the default in proportion, up to 120."},
    {"seed", "S", 1, 1, "1", C_NUM, "Random seed. Results are reproducible for a given seed, thread count and build."},
    {"cg-tol", "X", 1, 1, "1e-4", C_NUM, "Relative residual at which conjugate-gradient solves stop (pcg engine); tightened automatically near convergence."},
    {"cg-max-iter", "N", 1, 1, "300", C_NUM, "Maximum conjugate-gradient iterations per solve."},
    {"trace-estimator", "NAME", 1, 1, "hutch", C_NUM, "Trace estimator of the pcg engine: 'hutch' (Hutchinson with control variates) or 'hutchpp' (Hutch++)."},
    {"no-control-variate", "", 0, 0, "", C_NUM, "Do not calibrate probe weights against exactly known traces."},
    {"no-moment-start", "", 0, 0, "", C_NUM, "Do not start the pcg engine from moment estimates."},
    {"krylov-max-steps", "N", 1, 1, "120", C_NUM, "Upper limit on Lanczos steps (genotype passes) of the krylov engine; it normally stops much earlier, when the estimates no longer change."},
    {"krylov-basis-gb", "X", 1, 1, "0", C_NUM, "Memory allowed for the Lanczos basis of the pairwise engine, in GB (4 bytes x individuals x traits per pass). Beyond it the oldest blocks are released; 0 = no limit."},
    {"krylov-tol", "X", 1, 1, "2e-5", C_NUM, "The krylov engine stops when the estimates from the reduced model change by less than X between checks."},
    {"logdet-steps", "N", 1, 1, "50", C_NUM, "Lanczos steps for the stochastic log-determinant of the pcg engine."},
    // ---- moments
    {"moment-probes", "B", 1, 1, "20", C_MOM, "Random probes for the trace terms of the moment estimator."},
    {"moment-se", "MODE", 1, 1, "auto", C_MOM, "Standard errors of the moment estimator: 'analytic', 'jackknife' (over blocks of variants) or 'auto'."},
    {"jackknife-blocks", "N", 1, 1, "100", C_MOM, "Number of contiguous variant blocks of the jackknife."},
    {"no-jackknife", "", 0, 0, "", C_MOM, "Skip standard errors of the moment estimator."},
    {"jackknife-rhs-only", "", 0, 0, "", C_MOM, "Cheaper jackknife that leaves the trace terms fixed."},
    {"ldsc-blocks", "N", 1, 1, "200", C_MOM, "Jackknife blocks for LD score regression."},
    {"ldsc-no-intercept", "", 0, 0, "", C_MOM, "Constrain the LD score regression intercept to 1 (0 for cross-trait)."},
    // ---- simulation
    {"simulate", "T", 1, 1, "", C_SIM, "Simulate T traits from the loaded genotypes and write them to <out>.sim.phen (true parameters in <out>.sim.truth.tsv); no analysis is run."},
    {"sim-h2", "H [H..]", 1, -1, "0.5", C_SIM, "Heritability of the simulated traits; a shorter list is repeated."},
    {"sim-factors", "K", 1, 1, "3", C_SIM, "Shared genetic factors and shared residual factors behind the correlations between simulated traits (0 = uncorrelated traits)."},
    {"sim-causal", "X", 1, 1, "1", C_SIM, "Fraction of variants with an effect on the simulated traits."},
    // ---- performance
    {"threads", "N", 1, 1, "all cores", C_PERF, "Number of OpenMP threads."},
    {"read-ahead", "N", 1, 1, "0", C_PERF, "With --out-of-core: helper threads read the genotypes of the next N work items while the workers compute. Worth trying on a slow file system with idle cores; on a fully loaded machine it slows the run down."},
    {"tile-samples", "N", 1, 1, "512", C_PERF, "Samples per cache tile of the genotype kernels (multiple of 64)."},
    {"gpu", "", 0, 0, "", C_PERF, "Run the dense genotype kernels on a CUDA device (only in builds configured with -DENABLE_CUDA=ON; otherwise the CPU path is used)."},
    {"checkpoint", "", 0, 0, "", C_PERF, "Save the state of the REML run after every iteration (and the Lanczos basis of the krylov engine) to <out>.ckpt*."},
    {"resume", "", 0, 0, "", C_PERF, "Continue from the checkpoint written by an earlier run with the same options."},
    {"profile", "", 0, 0, "", C_PERF, "Print where wall-clock and CPU time went, split into time inside genotype passes and everything else."},
    // ---- output
    {"out", "PREFIX", 1, 1, "streml", C_OUT, "Prefix of all output files (<out>.log, <out>.hsq, ...)."},
    {"quiet", "", 0, 0, "", C_OUT, "Do not print the log to the terminal."},
    {"help", "", 0, 0, "", C_OUT, "Print this help."},
    {"version", "", 0, 0, "", C_OUT, "Print the version."},
    {"list-flags", "", 0, 0, "", C_OUT, "Print the flag table as tab-separated text (category, flag, arguments, default, description)."},
    {"list-renamed", "", 0, 0, "", C_OUT, "Print the option names of GCTA / PLINK (and of streml before version 0.10) next to the streml option that replaces each of them."},
};
static const size_t NFLAGS = sizeof(FLAGS) / sizeof(FLAGS[0]);

// Names used by GCTA / PLINK / earlier streml versions: not accepted, but the error message points to the new name.
static const char* const RENAMED[][2] = {
    {"bfile", "bed"}, {"mbfile", "bed-list"}, {"pfile", "pgen"}, {"bpfile", "pgen-bimfam"}, {"mpfile", "pgen-list"}, {"sample", "bgen-sample"},
    {"mbgen", "bgen-list"}, {"grm", "dense-grm"}, {"grm-bin", "dense-grm"}, {"mgrm", "dense-grm-list"}, {"mgrm-bin", "dense-grm-list"},
    {"keep", "keep-samples"}, {"remove", "drop-samples"}, {"extract", "keep-variants"}, {"exclude", "drop-variants"}, {"chr", "chrom"},
    {"autosome", "autosomes"}, {"autosome-num", "n-autosomes"}, {"maf", "min-maf"}, {"geno", "max-missing"}, {"info", "min-info"}, {"imput-rsq", "min-info"},
    {"dosage", "keep-dosage"}, {"hard-call-threshold", "call-threshold"}, {"sparse-threshold", "carrier-threshold"}, {"missing-model", "missing"},
    {"pheno", "traits-file"}, {"mpheno", "trait"}, {"traits", "trait"}, {"reml-bivar", "trait K1,K2"}, {"covar", "cat-covar"}, {"qcovar", "num-covar"},
    {"covar-trait", "cat-covar-for"}, {"qcovar-trait", "num-covar-for"}, {"pc-covar", "adjust-pcs"}, {"pca", "pcs"}, {"pca-oversample", "pc-oversample"},
    {"pca-iters", "pc-iters"}, {"gxe", "env"}, {"gxe-quant", "env-numeric"}, {"prevalence", "pop-prevalence"}, {"reml-bivar-prevalence", "pop-prevalence"},
    {"reml-res-diag", "residual-weights"}, {"weights", "variant-weights"}, {"ldak-weights", "ld-weights"}, {"ldms", "strata-ld"}, {"maf-bins", "strata-maf"},
    {"annot", "strata-file"}, {"partition-chr", "strata-chrom"}, {"ld-wind", "ld-window-kb"}, {"ld-sample", "ld-subsample"}, {"reml", "fit"}, {"he", "moments"},
    {"HEreg", "moments"}, {"pairwise-he", "moments"}, {"make-grm", "write-grm"}, {"make-grm-bin", "write-grm"}, {"freq", "write-freq"}, {"ld-score", "write-ld"},
    {"bench-kernel", "bench"}, {"reml-method", "engine"}, {"reml-alg", "engine"}, {"reml-maxit", "max-iter"}, {"reml-tol", "tol"},
    {"reml-no-constrain", "allow-negative"}, {"reml-priors", "start"}, {"reml-lrt", "test-component"}, {"reml-no-lrt", "no-test"},
    {"reml-bivar-lrt-rg", "test-rg S,T,R"}, {"lrt-rg", "test-rg"}, {"no-rescov", "no-residual-cov"}, {"reml-bivar-nocove", "no-residual-cov"},
    {"reml-logl", "loglik"}, {"cg-maxit", "cg-max-iter"}, {"trace", "trace-estimator"}, {"no-cv", "no-control-variate"}, {"no-he-init", "no-moment-start"},
    {"slq-steps", "krylov-max-steps"}, {"slq-tol", "krylov-tol"}, {"lanczos-steps", "logdet-steps"}, {"max-reml-traits", "max-fit-traits"},
    {"he-probes", "moment-probes"}, {"he-se", "moment-se"}, {"he-fast-jk", "jackknife-rhs-only"}, {"tile", "tile-samples"}, {"thread-num", "threads"},
};

static const FlagDef* find_flag(const std::string& name) {
  for (size_t i = 0; i < NFLAGS; i++) if (name == FLAGS[i].name) return &FLAGS[i];
  return nullptr;
}
static size_t edit_distance(const std::string& a, const std::string& b) {
  std::vector<size_t> prev(b.size() + 1), cur(b.size() + 1);
  for (size_t j = 0; j <= b.size(); j++) prev[j] = j;
  for (size_t i = 1; i <= a.size(); i++) {
    cur[0] = i;
    for (size_t j = 1; j <= b.size(); j++) cur[j] = std::min({prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (a[i - 1] != b[j - 1])});
    prev.swap(cur);
  }
  return prev[b.size()];
}
[[noreturn]] static void unknown_flag(const std::string& name) {
  for (const auto& r : RENAMED)
    if (name == r[0]) fail("--%s is not a streml option; the corresponding option is --%s (see --help)", name.c_str(), r[1]);
  size_t best = 1000;
  const char* bn = nullptr;
  for (size_t i = 0; i < NFLAGS; i++) { size_t d = edit_distance(name, FLAGS[i].name); if (d < best) { best = d; bn = FLAGS[i].name; } }
  if (bn && best <= std::max<size_t>(2, name.size() / 3)) fail("unknown option --%s (did you mean --%s? see --help)", name.c_str(), bn);
  fail("unknown option --%s (see --help)", name.c_str());
}

struct Args {
  std::map<std::string, std::vector<std::string>> m;
  std::vector<std::string> order;
  void parse(int argc, char** argv) {
    std::string cur;
    for (int i = 1; i < argc; i++) {
      std::string a = argv[i];
      const bool is_flag = a.size() > 2 && a[0] == '-' && a[1] == '-' && !(a[2] >= '0' && a[2] <= '9');
      if (is_flag) {
        cur = a.substr(2);
        if (!find_flag(cur)) unknown_flag(cur);
        if (!m.count(cur)) order.push_back(cur);
        m[cur];
      } else {
        if (cur.empty()) fail("unexpected argument '%s' (options start with --; see --help)", a.c_str());
        m[cur].push_back(a);
      }
    }
    for (const auto& kv : m) {
      const FlagDef* f = find_flag(kv.first);
      const int n = (int)kv.second.size();
      if (n < f->amin || (f->amax >= 0 && n > f->amax)) {
        if (f->amax == 0) fail("option --%s takes no value (got '%s')", f->name, kv.second[0].c_str());
        fail("option --%s expects %s%s: --%s %s", f->name, f->amin == f->amax ? strprintf("%d value%s", f->amin, f->amin == 1 ? "" : "s").c_str() : "different arguments",
             n == 0 ? " but none was given" : "", f->name, f->args);
      }
    }
  }
  bool has(const std::string& k) const {
    if (!find_flag(k)) fail("internal error: option --%s is not in the flag table", k.c_str());
    return m.count(k) > 0;
  }
  const std::vector<std::string>& list(const std::string& k) const { static const std::vector<std::string> empty; if (!has(k)) return empty; return m.at(k); }
  std::string str(const std::string& k, const std::string& def = "") const { return has(k) && !m.at(k).empty() ? m.at(k)[0] : def; }
  double num(const std::string& k, double def) const {
    if (!has(k) || m.at(k).empty()) return def;
    double v;
    if (!parse_double(m.at(k)[0], v)) fail("option --%s: '%s' is not a number", k.c_str(), m.at(k)[0].c_str());
    return v;
  }
  long integer(const std::string& k, long def) const { return (long)std::llround(num(k, (double)def)); }
};

static void print_wrapped(const std::string& text, size_t indent, size_t width) {
  size_t col = indent;
  std::string word;
  auto flush = [&]() {
    if (word.empty()) return;
    if (col + word.size() + (col > indent ? 1 : 0) > width && col > indent) { printf("\n%*s", (int)indent, ""); col = indent; }
    if (col > indent) { putchar(' '); col++; }
    fputs(word.c_str(), stdout);
    col += word.size();
    word.clear();
  };
  for (char ch : text) { if (ch == ' ') flush(); else word += ch; }
  flush();
  putchar('\n');
}
static void print_help() {
  printf("streml %s - streaming stochastic REML for SNP heritability and genetic covariance\n\n"
         "Usage: streml <genotype input> [--traits-file FILE | --sumstats FILE] <analysis> [options] --out PREFIX\n"
         "Example: streml --bed data --traits-file data.phen --trait 1,2 --num-covar data.cov --fit --out result\n",
         VERSION);
  const char* cat = nullptr;
  for (size_t i = 0; i < NFLAGS; i++) {
    const FlagDef& f = FLAGS[i];
    if (cat != f.cat) { cat = f.cat; printf("\n%s:\n", cat); }
    std::string head = std::string("  --") + f.name + (f.args[0] ? std::string(" ") + f.args : "");
    printf("%s\n", head.c_str());
    printf("        ");
    print_wrapped(std::string(f.help) + (f.def[0] ? std::string(" [default: ") + f.def + "]" : ""), 8, 100);
  }
  printf("\nThe complete manual (methods, file formats, accuracy and performance notes) is docs/streml_manual.pdf.\n");
}
static void print_renamed_table() {
  for (const auto& r : RENAMED) printf("--%s\t--%s\n", r[0], r[1]);
}
static void print_flag_table() {
  for (size_t i = 0; i < NFLAGS; i++) printf("%s\t--%s\t%s\t%s\t%s\n", FLAGS[i].cat, FLAGS[i].name, FLAGS[i].args, FLAGS[i].def, FLAGS[i].help);
}

static std::vector<std::string> read_file_list(const std::string& path) {
  std::ifstream in(path);
  if (!in) fail("cannot open %s", path.c_str());
  std::vector<std::string> v, tok;
  std::string line;
  while (std::getline(in, line)) { split_ws(line, tok); if (!tok.empty()) v.push_back(tok[0]); }
  return v;
}
static std::vector<double> parse_num_list(const std::vector<std::string>& toks) {
  std::vector<double> v;
  for (const std::string& t : toks) {
    size_t a = 0;
    while (a <= t.size()) {
      size_t b = t.find(',', a);
      if (b == std::string::npos) b = t.size();
      if (b > a) { double x; if (!parse_double(t.substr(a, b - a), x)) fail("'%s' is not a number", t.substr(a, b - a).c_str()); v.push_back(x); }
      a = b + 1;
    }
  }
  return v;
}

static int bench_kernel(const Args& A, size_t tile, bool on_disk, const std::string& cache) {
  const std::vector<std::string>& v = A.list("bench");
  size_t N = v.size() > 0 ? (size_t)atol(v[0].c_str()) : 100000, M = v.size() > 1 ? (size_t)atol(v[1].c_str()) : 8192;
  int B = v.size() > 2 ? atoi(v[2].c_str()) : 16;
  const double fixed_maf = v.size() > 3 ? atof(v[3].c_str()) : 0.0;   // optional: all variants at this MAF
  const double sthr = A.num("carrier-threshold", 0.05);
  LOG.info("Kernel benchmark: N=%zu M=%zu B=%d (synthetic genotypes%s, %s)", N, M, B, fixed_maf > 0 ? strprintf(", MAF %.4g", fixed_maf).c_str() : "", on_disk ? "out-of-core" : "in memory");
  GenoData g;
  g.N = N;
  g.store.init(N, false, on_disk, cache);
  Xoshiro rng(1);
  const int NP = 64;
  std::vector<std::vector<uint8_t>> pool((size_t)NP, std::vector<uint8_t>(g.store.bpv, 0xFF));
  std::vector<double> pf((size_t)NP);
  std::vector<uint8_t> psp((size_t)NP, 0);
  for (int p = 0; p < NP; p++) {
    double f = fixed_maf > 0 ? fixed_maf : 0.05 + 0.45 * rng.uniform(), sum = 0;
    size_t nz = 0;
    for (size_t i = 0; i < N; i++) {
      uint64_t u = rng.next();
      int c = ((u & 0xFFFF) < f * 65536) + (((u >> 16) & 0xFFFF) < f * 65536);
      pool[(size_t)p][i >> 2] = (uint8_t)((pool[(size_t)p][i >> 2] & ~(3 << (2 * (i & 3)))) | (c << (2 * (i & 3))));
      sum += c;
      nz += c != 0;
    }
    pf[(size_t)p] = sum / (2.0 * N);
    psp[(size_t)p] = (double)nz <= sthr * (double)N;
  }
  for (size_t j = 0; j < M; j++) {
    int p = (int)(j % NP);
    g.add_variant(pool[(size_t)p].data(), psp[(size_t)p] != 0);
    double f = pf[(size_t)p];
    g.freq.push_back((float)f); g.mu.push_back((float)(2 * f)); g.scale.push_back((float)(1 / std::sqrt(2 * f * (1 - f))));
  }
  g.store.finalize();
  g.weight.assign(M, 1.0);
  g.miss.assign(M, 0.f);
  g.set_single_group();
  g.finalize_groups();
  Engine eng(g);
  eng.tile = tile;
  std::vector<double> V(N * (size_t)B), O(N * (size_t)B);
  fill_normal(V.data(), V.size(), 3, 1);
  PassSpec sp;
  sp.n_in = B; sp.n_out = B;
  sp.mix.resize(1);
  for (int b = 0; b < B; b++) sp.mix[0].push_back({b, b, 1.0 / g.S[0]});
  eng.run(sp, V.data(), N, O.data(), N, nullptr);  // warm-up
  eng.colvar1 = eng.colvar2 = eng.sec_total = eng.cpu_total = 0;
  int reps = 3;
  double t0 = wall_time();
  for (int r = 0; r < reps; r++) eng.run(sp, V.data(), N, O.data(), N, nullptr);
  double dt = (wall_time() - t0) / reps;
  LOG.info("  %s, %d threads: %.3f s per GRM-times-block product (%d vectors); %.1f GFLOPS; %.4f ns per genotype per vector; threads %.0f%% busy; store %s (%zu dense + %zu carrier-list variants)",
           kern::isa_name(), omp_get_max_threads(), dt, B, eng.gflops(), dt / ((double)N * M * B) * 1e9,
           100.0 * eng.cpu_total / (eng.sec_total * omp_get_max_threads()), fmt_bytes((double)g.store.bytes()).c_str(), g.store.M, g.store.Ms);
  return 0;
}

// Traits with known genetic and residual covariance from the loaded genotypes: y = Z B + e, missing genotypes count as the mean.
static void simulate_traits(const Args& A, GenoData& g, Engine& eng, const std::vector<SampleId>& ids, const std::string& out, uint64_t seed) {
  const int T = (int)A.integer("simulate", 1), nf = (int)A.integer("sim-factors", 3);
  const double causal = A.num("sim-causal", 1.0);
  if (T < 1 || nf < 0 || !(causal > 0 && causal <= 1)) fail("--simulate needs T >= 1, --sim-factors >= 0 and --sim-causal in (0, 1]");
  std::vector<double> h2l = parse_num_list(A.list("sim-h2"));
  if (h2l.empty()) h2l.push_back(0.5);
  for (double h : h2l) if (!(h >= 0 && h < 1)) fail("--sim-h2 values must be in [0, 1)");
  const size_t N = g.N, M = g.M();
  const double t0 = wall_time();
  // loadings on the shared factors: row sums of squares stay below 0.8 so that every trait keeps a part of its own
  Xoshiro rng(seed * 7919 + 17);
  auto loadings = [&](Mat& L, VecD& own) {
    L.assign((size_t)T, (size_t)std::max(nf, 1));
    own.assign((size_t)T, 1.0);
    for (int t = 0; t < T && nf > 0; t++) {
      double ss = 0;
      for (int f = 0; f < nf; f++) { L((size_t)t, (size_t)f) = 2 * rng.uniform() - 1; ss += L((size_t)t, (size_t)f) * L((size_t)t, (size_t)f); }
      const double target = 0.8 * rng.uniform(), sc = ss > 0 ? std::sqrt(target / ss) : 0.0;
      for (int f = 0; f < nf; f++) L((size_t)t, (size_t)f) *= sc;
      own[(size_t)t] = std::sqrt(1.0 - target);
    }
  };
  Mat Lg, Le;
  VecD og, oe;
  loadings(Lg, og);
  loadings(Le, oe);
  std::vector<double> Gv(N * (size_t)T, 0.0), Y(N * (size_t)T, 0.0);
  const int CH = 16;
  std::vector<double> B(M * (size_t)CH), Vz(N * (size_t)CH, 0.0), fac((size_t)std::max(nf, 1));
  for (int t0c = 0; t0c < T; t0c += CH) {
    const int nc = std::min(CH, T - t0c);
    // the same factor draws for every chunk of traits: the generator is re-seeded per variant
    for (size_t j = 0; j < M; j++) {
      double* b = &B[j * (size_t)nc];
      Xoshiro rv(hash3(seed, 9001, j));
      if (rv.uniform() >= causal) { for (int c = 0; c < nc; c++) b[c] = 0; continue; }
      for (int f = 0; f < nf; f++) fac[(size_t)f] = rv.normal();
      Xoshiro ro(hash3(seed, 9002 + (uint64_t)t0c, j));
      for (int c = 0; c < nc; c++) {
        const int t = t0c + c;
        double v = og[(size_t)t] * ro.normal();
        for (int f = 0; f < nf; f++) v += Lg((size_t)t, (size_t)f) * fac[(size_t)f];
        b[c] = v;
      }
    }
    PassSpec sp;
    sp.raw = true;
    sp.n_in = nc; sp.n_out = nc;
    sp.mix.assign((size_t)g.n_groups, std::vector<MixEntry>());
    for (int k = 0; k < g.n_groups; k++) for (int c = 0; c < nc; c++) sp.mix[(size_t)k].push_back({c, c, 1.0});
    sp.ext_T = B.data();
    eng.run(sp, Vz.data(), N, &Gv[(size_t)t0c * N], N, nullptr);
  }
  // genetic values scaled to the requested heritability, residuals from the residual factor model
  std::vector<double> E(N * (size_t)T);
#pragma omp parallel for schedule(static)
  for (size_t i = 0; i < N; i++) {
    Xoshiro ri(hash3(seed, 9100, i));
    double f[64];
    for (int q = 0; q < nf && q < 64; q++) f[q] = ri.normal();
    for (int t = 0; t < T; t++) {
      double v = oe[(size_t)t] * ri.normal();
      for (int q = 0; q < nf && q < 64; q++) v += Le((size_t)t, (size_t)q) * f[q];
      E[(size_t)t * N + i] = v;
    }
  }
  VecD h2((size_t)T);
  for (int t = 0; t < T; t++) {
    h2[(size_t)t] = h2l[(size_t)t % h2l.size()];
    double* gv = &Gv[(size_t)t * N];
    double* e = &E[(size_t)t * N];
    double mg = 0, vg = 0, me = 0, ve = 0;
    for (size_t i = 0; i < N; i++) { mg += gv[i]; me += e[i]; }
    mg /= (double)N; me /= (double)N;
    for (size_t i = 0; i < N; i++) { gv[i] -= mg; e[i] -= me; vg += gv[i] * gv[i]; ve += e[i] * e[i]; }
    const double sg = vg > 0 ? std::sqrt(h2[(size_t)t] * (double)(N - 1) / vg) : 0.0, se = std::sqrt((1 - h2[(size_t)t]) * (double)(N - 1) / ve);
    for (size_t i = 0; i < N; i++) { gv[i] *= sg; e[i] *= se; Y[(size_t)t * N + i] = gv[i] + e[i]; }
  }
  Mat cg, ce;
  tall_gram(Gv.data(), N, N, T, cg);
  tall_gram(E.data(), N, N, T, ce);
  FILE* f = fopen((out + ".sim.phen").c_str(), "w");
  if (!f) fail("cannot write %s.sim.phen", out.c_str());
  fprintf(f, "FID IID");
  for (int t = 0; t < T; t++) fprintf(f, " t%d", t + 1);
  fprintf(f, "\n");
  for (size_t i = 0; i < N; i++) {
    fprintf(f, "%s %s", ids[i].fid.c_str(), ids[i].iid.c_str());
    for (int t = 0; t < T; t++) fprintf(f, " %.6g", Y[(size_t)t * N + i]);
    fprintf(f, "\n");
  }
  fclose(f);
  f = fopen((out + ".sim.truth.tsv").c_str(), "w");
  if (!f) fail("cannot write %s.sim.truth.tsv", out.c_str());
  fprintf(f, "trait1\ttrait2\th2_1\th2_2\trg\tre\n");
  for (int s2 = 0; s2 < T; s2++)
    for (int t = 0; t <= s2; t++) {
      const double rg = cg((size_t)s2, (size_t)t) / std::sqrt(cg((size_t)s2, (size_t)s2) * cg((size_t)t, (size_t)t));
      const double re = ce((size_t)s2, (size_t)t) / std::sqrt(ce((size_t)s2, (size_t)s2) * ce((size_t)t, (size_t)t));
      fprintf(f, "t%d\tt%d\t%.6g\t%.6g\t%.6g\t%.6g\n", t + 1, s2 + 1, h2[(size_t)t], h2[(size_t)s2], cg((size_t)s2, (size_t)s2) > 0 && cg((size_t)t, (size_t)t) > 0 ? rg : 0.0, re);
    }
  fclose(f);
  LOG.info("Simulated %d trait(s) for %zu individuals from %zu variants (%d shared factors, causal fraction %g) in %.1f s", T, N, M, nf, causal, wall_time() - t0);
  LOG.info("  phenotypes: %s.sim.phen; realised heritabilities and correlations: %s.sim.truth.tsv", out.c_str(), out.c_str());
}

struct CatCoder {  // categorical covariate -> dummy columns (first level is the reference)
  std::vector<std::string> levels;
  int code(const std::string& s) { for (size_t i = 0; i < levels.size(); i++) if (levels[i] == s) return (int)i; levels.push_back(s); return (int)levels.size() - 1; }
};

int run_app(int argc, char** argv) {
  LOG.is_root = par::rank() == 0;
  Args A;
  A.parse(argc, argv);
  if (argc < 2 || A.has("help")) { if (LOG.is_root) print_help(); return 0; }
  if (A.has("version")) { if (LOG.is_root) printf("streml %s\n", VERSION); return 0; }
  if (A.has("list-flags")) { if (LOG.is_root) print_flag_table(); return 0; }
  if (A.has("list-renamed")) { if (LOG.is_root) print_renamed_table(); return 0; }
  const std::string out = A.str("out", "streml");
  LOG.quiet = A.has("quiet");
  const bool resume = A.has("resume");
  LOG.open(out + ".log", resume);
  int threads = (int)A.integer("threads", 0);
  if (threads > 0) omp_set_num_threads(threads);
  double t_start = wall_time();
  {
    const time_t now = time(nullptr);
    char stamp[32];
    strftime(stamp, sizeof stamp, "%Y-%m-%d %H:%M:%S", localtime(&now));
    LOG.info("streml %s", VERSION);
    LOG.info("  started         %s", stamp);
    LOG.info("  build           %s, %d threads%s%s", kern::isa_name(), omp_get_max_threads(), par::enabled() ? strprintf(", %d MPI ranks", par::size()).c_str() : "",
#ifdef STREML_CUDA
             ", CUDA"
#else
             ""
#endif
    );
  }
  LOG.info("Command");
  for (const std::string& k : A.order) {
    std::string s = "  --" + k;
    for (const std::string& v : A.m.at(k)) s += " " + v;
    LOG.info("%s", s.c_str());
  }
  const size_t tile = (size_t)A.integer("tile-samples", 512);
  const bool use_gpu = A.has("gpu");
  bool on_disk = A.has("out-of-core");
  std::string cache_path = out + strprintf(".geno.cache.%d", par::rank());
  if (on_disk && !A.list("out-of-core").empty()) cache_path = A.list("out-of-core")[0] + (par::size() > 1 ? strprintf(".%d", par::rank()) : "");
  if (use_gpu && !gpu_available()) LOG.warn("--gpu requested but no usable CUDA device/build; using the CPU path");
  if (A.has("bench")) return bench_kernel(A, tile, on_disk, cache_path);
  // a region from summary statistics and its LD matrix: no genotypes, no phenotypes
  if (A.has("ld-matrix")) {
    if (!A.has("sumstats") || !A.has("fit")) fail("--ld-matrix needs --sumstats FILE and --fit");
    for (const char* k : {"bed", "bed-list", "pgen", "pgen-bimfam", "pgen-list", "bgen", "bgen-list", "dense-grm", "dense-grm-list", "traits-file"})
      if (A.has(k)) fail("--ld-matrix replaces the genotypes: it cannot be combined with --%s", k);
    PairwiseOptions po;
    po.seed = (uint64_t)A.integer("seed", 1);
    po.lrt = !A.has("no-test");
    po.constrain = !A.has("allow-negative");
    po.fit_tol = A.num("tol", 1e-4);
    po.fit_maxit = (int)A.integer("max-iter", 100);
    run_ld_reml(A.str("sumstats"), A.str("ld-matrix"), po, A.num("sumstats-n", 0.0), out);
    LOG.info("\nRun\n  peak memory     %s\n  wall time       %.1f s", fmt_bytes((double)peak_rss_bytes()).c_str(), wall_time() - t_start);
    LOG.close();
    return 0;
  }

  const uint64_t seed = (uint64_t)A.integer("seed", 1);
  const bool do_reml = A.has("fit");
  const bool do_he = A.has("moments");
  const bool do_ldsc = A.has("ldsc");
  const bool do_grm = A.has("write-grm");
  const bool do_freq = A.has("write-freq");
  const bool do_ldout = A.has("write-ld");
  const bool do_ssout = A.has("write-sumstats");
  const bool ss_mode = A.has("sumstats");
  const int pca_k = (int)A.integer("pcs", 0), pc_covar = (int)A.integer("adjust-pcs", 0);
  const bool want_model = do_reml || do_he || do_ldsc || do_ssout;
  const bool need_pheno = want_model && !ss_mode;   // traits come from a phenotype file
  const bool need_design = want_model;              // covariates / projections are needed
  if (ss_mode) {
    if (A.has("traits-file")) fail("--sumstats replaces --traits-file: give one or the other");
    if (do_ssout) fail("--write-sumstats needs individual-level phenotypes (--traits-file), not --sumstats");
    if (!(do_reml || do_he || do_ldsc)) fail("--sumstats needs an analysis: --fit, --moments or --ldsc");
    if (par::size() > 1) fail("--sumstats is not supported under MPI");
  }

  // ------------------------------------------------------------------ genotype readers
  std::vector<std::unique_ptr<GenoReader>> readers;
  if (A.has("bed")) readers.push_back(open_bed(A.str("bed")));
  if (A.has("bed-list")) for (const std::string& p : read_file_list(A.str("bed-list"))) readers.push_back(open_bed(p));
  if (A.has("pgen")) readers.push_back(open_pgen(A.str("pgen"), false));
  if (A.has("pgen-bimfam")) readers.push_back(open_pgen(A.str("pgen-bimfam"), true));
  if (A.has("pgen-list")) for (const std::string& p : read_file_list(A.str("pgen-list"))) readers.push_back(open_pgen(p, false));
  if (A.has("bgen")) readers.push_back(open_bgen(A.str("bgen"), A.str("bgen-sample", "")));
  if (A.has("bgen-list")) { std::string smp = A.str("bgen-sample", ""); for (const std::string& p : read_file_list(A.str("bgen-list"))) readers.push_back(open_bgen(p, smp)); }
  const bool have_geno = !readers.empty();
  std::vector<std::string> grm_prefixes;
  if (A.has("dense-grm")) grm_prefixes.push_back(A.str("dense-grm"));
  if (A.has("dense-grm-list")) for (const std::string& p : read_file_list(A.str("dense-grm-list"))) grm_prefixes.push_back(p);
  const std::string sparse_prefix = A.str("sparse-grm", "");
  if (!have_geno && grm_prefixes.empty()) fail("no genotype input (--bed / --pgen / --bgen ...) and no --dense-grm given (see --help)");
  if (par::size() > 1 && !grm_prefixes.empty()) fail("--dense-grm / --dense-grm-list are not supported under MPI");
  if (ss_mode && !have_geno) fail("--sumstats needs genotype data (--bed / --pgen / --bgen)");

  // ------------------------------------------------------------------ base sample list
  Phase ph_tab("read sample / trait / covariate tables");
  std::vector<SampleId> base;
  if (have_geno) base = readers[0]->samples;
  else read_grm_ids(grm_prefixes[0], base);
  const size_t nbase = base.size();
  std::vector<uint8_t> ok(nbase, 1);
  if (A.has("keep-samples")) {
    IdTable t; t.load(A.str("keep-samples"), 0);
    for (size_t i = 0; i < nbase; i++) if (t.find(base[i]) < 0) ok[i] = 0;
  }
  if (A.has("drop-samples")) {
    IdTable t; t.load(A.str("drop-samples"), 0);
    for (size_t i = 0; i < nbase; i++) if (t.find(base[i]) >= 0) ok[i] = 0;
  }
  // GRM ids restrict the sample
  std::vector<std::vector<SampleId>> grm_ids(grm_prefixes.size());
  for (size_t q = 0; q < grm_prefixes.size(); q++) {
    read_grm_ids(grm_prefixes[q], grm_ids[q]);
    std::unordered_set<std::string> s;
    for (const SampleId& id : grm_ids[q]) s.insert(id_key(id));
    for (size_t i = 0; i < nbase; i++) if (!s.count(id_key(base[i]))) ok[i] = 0;
  }

  // ------------------------------------------------------------------ phenotypes & covariates (per base sample)
  std::vector<int> trait_cols;
  IdTable ph;
  int T = 0;
  if (need_pheno) {
    if (!A.has("traits-file")) fail("--traits-file (or --sumstats) is required for --fit / --moments / --ldsc / --write-sumstats");
    ph.load(A.str("traits-file"), 1);
    const std::vector<std::string>& tl = A.list("trait");
    if (tl.empty()) trait_cols.push_back(0);
    else if (tl.size() == 1 && tl[0] == "all") for (size_t c = 0; c < ph.ncol; c++) trait_cols.push_back((int)c);
    else for (double v : parse_num_list(tl)) trait_cols.push_back((int)v - 1);
    for (int c : trait_cols) if (c < 0 || (size_t)c >= ph.ncol) fail("trait column %d does not exist in the phenotype file (%zu trait columns)", c + 1, ph.ncol);
    T = (int)trait_cols.size();
  } else if (ss_mode) {
    T = 1;
  }
  IdTable cov_c, cov_q, gxe_t, resd_t;
  const bool has_cc = A.has("cat-covar"), has_qc = A.has("num-covar"), has_gxe = A.has("env"), has_rd = A.has("residual-weights");
  if (ss_mode && (has_gxe || has_rd || !sparse_prefix.empty() || !grm_prefixes.empty()))
    fail("--sumstats supports genotype-derived components only (no --env, --residual-weights, --sparse-grm or --dense-grm)");
  if (has_cc) cov_c.load(A.str("cat-covar"), 1);
  if (has_qc) cov_q.load(A.str("num-covar"), 1);
  if (has_gxe) gxe_t.load(A.str("env"), 1);
  if (has_rd) resd_t.load(A.str("residual-weights"), 1);
  const bool gxe_quant = A.has("env-numeric");
  // per-trait covariate files: K FILE pairs
  std::vector<std::pair<int, IdTable>> tcov_c, tcov_q;
  auto load_tcov = [&](const std::string& key, std::vector<std::pair<int, IdTable>>& dst) {
    const std::vector<std::string>& v = A.list(key);
    if (v.size() % 2) fail("--%s expects pairs: <trait index> <file>", key.c_str());
    for (size_t q = 0; q + 1 < v.size(); q += 2) {
      int k = atoi(v[q].c_str());
      if (k < 1 || k > std::max(T, 1)) fail("--%s: trait index %d out of range (it counts the traits selected with --trait)", key.c_str(), k);
      dst.emplace_back(k - 1, IdTable());
      dst.back().second.load(v[q + 1], 1);
    }
  };
  load_tcov("cat-covar-for", tcov_c);
  load_tcov("num-covar-for", tcov_q);
  auto is_missing = [](const std::string& s) { return s == "-9" || s == "NA" || s == "na" || s == "nan" || s == "NaN" || s == "."; };
  auto row_complete = [&](const IdTable& t, const SampleId& id) {
    long r = t.find(id);
    if (r < 0) return false;
    for (const std::string& s : t.rows[(size_t)r]) if (is_missing(s)) return false;
    return true;
  };
  // common completeness
  for (size_t i = 0; i < nbase; i++) {
    if (!ok[i]) continue;
    if (need_design) {
      if (has_cc && !row_complete(cov_c, base[i])) ok[i] = 0;
      if (has_qc && !row_complete(cov_q, base[i])) ok[i] = 0;
      if (has_gxe && !row_complete(gxe_t, base[i])) ok[i] = 0;
      if (has_rd && !row_complete(resd_t, base[i])) ok[i] = 0;
    }
  }
  // per-trait availability
  std::vector<std::vector<uint8_t>> avail((size_t)T, std::vector<uint8_t>(nbase, 0));
  std::vector<std::vector<double>> yraw((size_t)T, std::vector<double>(nbase, NAN));
  // one look-up of every individual's row serves all traits
  std::vector<long> ph_row;
  if (!ss_mode && T > 0) { ph_row.assign(nbase, -1); for (size_t i = 0; i < nbase; i++) if (ok[i]) ph_row[i] = ph.find(base[i]); }
  for (int t = 0; t < T; t++)
    for (size_t i = 0; i < nbase; i++) {
      if (!ok[i]) continue;
      double v = 0;
      if (!ss_mode) {
        const long r = ph_row[i];
        if (r < 0) continue;
        const std::string& s = ph.rows[(size_t)r][(size_t)trait_cols[(size_t)t]];
        if (is_missing(s) || !parse_double(s, v)) continue;
      }
      bool good = true;
      for (auto& tc : tcov_c) if (tc.first == t && !row_complete(tc.second, base[i])) good = false;
      for (auto& tc : tcov_q) if (tc.first == t && !row_complete(tc.second, base[i])) good = false;
      if (!good) continue;
      avail[(size_t)t][i] = 1;
      yraw[(size_t)t][i] = v;
    }
  // the text of the phenotype table is no longer needed (its column names are)
  std::vector<std::vector<std::string>>().swap(ph.rows);
  std::vector<long>().swap(ph_row);
  // pairwise REML (every trait and every pair from one Lanczos run) takes one genetic component and one set of covariates
  bool pair_mode = false;
  if (do_reml && T >= 1 && !ss_mode && (A.has("pairwise") || A.has("exact") || T > (int)A.integer("max-fit-traits", 8))) {
    const char* why = nullptr;
    if (A.integer("strata-ld", 0) > 0 || A.has("strata-file") || A.has("strata-chrom")) why = "several genetic components (strata)";
    else if (has_gxe) why = "a genotype-by-environment component (--env)";
    else if (!sparse_prefix.empty() || grm_prefixes.size() > 1 || (have_geno && !grm_prefixes.empty())) why = "more than one relationship matrix";
    else if (has_rd) why = "--residual-weights";
    else if (!tcov_c.empty() || !tcov_q.empty()) why = "trait-specific covariates";
    else if (par::size() > 1) why = "MPI";
    if (!why) pair_mode = true;
    else if (A.has("pairwise") || A.has("exact")) fail("--pairwise / --exact cannot be combined with %s", why);
  }
  if (A.has("exact") && !pair_mode) fail("--exact needs --fit with traits from a phenotype file");
  std::vector<uint32_t> keep;
  size_t n_incomplete = 0;
  const bool complete_cases = pair_mode && A.has("complete-cases");
  for (size_t i = 0; i < nbase; i++) {
    if (!ok[i]) continue;
    bool any = !want_model, all = true;
    for (int t = 0; t < T; t++) { any = any || avail[(size_t)t][i]; all = all && avail[(size_t)t][i]; }
    if (complete_cases && any && !all) { n_incomplete++; continue; }
    if (any) keep.push_back((uint32_t)i);
  }
  if (complete_cases && n_incomplete) {
    LOG.info("--complete-cases: %zu individuals with a missing value in one of the %d traits are left out", n_incomplete, T);
    for (int t = 0; t < T; t++) for (size_t i = 0; i < nbase; i++) avail[(size_t)t][i] = 0;
    for (uint32_t i : keep) for (int t = 0; t < T; t++) avail[(size_t)t][i] = 1;
  }
  const size_t N = keep.size();
  if (N < 3) fail("fewer than 3 individuals remain after matching IDs / removing missing data");
  LOG.info("%zu individuals in the analysis (of %zu in the %s)", N, nbase, have_geno ? "genotype file" : "GRM");
  ph_tab.stop();

  // ------------------------------------------------------------------ genotypes
  GenoData g;
  std::unique_ptr<Engine> eng;
  std::vector<double> ss_z, ss_n;
  if (have_geno) {
    LoadOptions lo;
    lo.filter.min_maf = A.num("min-maf", 0.0);
    lo.filter.max_maf = A.num("max-maf", 0.5);
    lo.filter.min_mac = A.num("min-mac", 0.0);
    lo.filter.max_miss = A.num("max-missing", 1.0);
    lo.filter.min_info = A.num("min-info", 0.0);
    if (A.has("keep-variants")) { lo.filter.has_extract = true; read_list(A.str("keep-variants"), lo.filter.extract); }
    if (A.has("drop-variants")) read_list(A.str("drop-variants"), lo.filter.exclude);
    lo.filter.chr = A.str("chrom", "");
    lo.filter.autosome = A.has("autosomes");
    lo.filter.autosome_num = (int)A.integer("n-autosomes", 22);
    lo.keep_dosage = A.has("keep-dosage");
    lo.hard_call_threshold = A.num("call-threshold", 0.5);
    lo.sparse_threshold = A.num("carrier-threshold", lo.sparse_threshold);
    lo.on_disk = on_disk;
    lo.cache_path = cache_path;
    { Phase ph_load("read genotypes"); load_genotypes(readers, keep, lo, g); }
    readers.clear();
    Phase ph_ld("LD scores / weights / strata");
    // ---- weights / LD / stratification ----
    if (A.has("variant-weights")) {
      std::ifstream in(A.str("variant-weights"));
      if (!in) fail("cannot open %s", A.str("variant-weights").c_str());
      std::unordered_map<std::string, double> wm;
      std::string line; std::vector<std::string> tok;
      while (std::getline(in, line)) { split_ws(line, tok); double v; if (tok.size() >= 2 && parse_double(tok[1], v)) wm[tok[0]] = v; }
      size_t miss = 0;
      for (size_t j = 0; j < g.M(); j++) { auto it = wm.find(g.id[j]); if (it == wm.end()) { g.weight[j] = 0; miss++; } else g.weight[j] = std::max(0.0, it->second); }
      LOG.info("Variant weights read from %s (%zu variants without a weight are dropped)", A.str("variant-weights").c_str(), miss);
    }
    if (ss_mode) {
      // variants without a usable statistic leave the model (weight 0); LD scores are still computed from all loaded variants
      SumstatsInfo si = read_sumstats(A.str("sumstats"), g, A.num("sumstats-n", 0.0), ss_z, ss_n);
      size_t dropped = 0;
      for (size_t j = 0; j < g.M(); j++) if (!(ss_z[j] == ss_z[j])) { if (g.weight[j] > 0) dropped++; g.weight[j] = 0; }
      if (dropped) LOG.info("  %zu loaded variants have no usable summary statistic and are left out of the model", dropped);
      (void)si;
    }
    const int ldms = (int)A.integer("strata-ld", 0);
    const bool ldak = A.has("ld-weights");
    LdOptions ldo;
    ldo.window_kb = A.num("ld-window-kb", 1000);
    ldo.max_sample = (size_t)A.integer("ld-subsample", 4000);
    ldo.seed = seed;
    ldo.ldak = ldak;
    if (ldms > 0 || ldak || do_ldsc || do_ldout) {
      std::vector<double> lw;
      compute_ld_scores(g, ldo, ldak ? &lw : nullptr);
      if (ldak) for (size_t j = 0; j < g.M(); j++) g.weight[j] *= lw[j];
    }
    double alpha = A.num("alpha", -1.0);
    apply_alpha(g, alpha);
    if (alpha != -1.0) LOG.info("Alpha model: variant weights proportional to [2p(1-p)]^(1+alpha), alpha = %g", alpha);
    if (ldms > 0) {
      std::vector<double> mb = A.has("strata-maf") ? parse_num_list(A.list("strata-maf")) : std::vector<double>{0.05, 0.1, 0.2, 0.3, 0.4};
      assign_ldms_groups(g, ldms, mb);
    } else if (A.has("strata-file")) { assign_annot_groups(g, A.str("strata-file")); drop_empty_groups(g); }
    else if (A.has("strata-chrom")) { assign_chr_groups(g); drop_empty_groups(g); }
    else drop_empty_groups(g);
    if (do_freq && LOG.is_root) {
      FILE* f = fopen((out + ".frq").c_str(), "w");
      if (!f) fail("cannot write %s.frq", out.c_str());
      fprintf(f, "CHR\tSNP\tA1\tA2\tFREQ_A1\tMISS\tINFO\n");
      for (size_t j = 0; j < g.M(); j++) fprintf(f, "%s\t%s\t%s\t%s\t%.6g\t%.6g\t%.4g\n", g.chr[j].c_str(), g.id[j].c_str(), g.a1[j].c_str(), g.a2[j].c_str(), g.freq[j], g.miss[j], g.info[j]);
      fclose(f);
      LOG.info("Allele frequencies saved to %s.frq", out.c_str());
    }
    if (do_ldout && LOG.is_root) {
      FILE* f = fopen((out + ".score.ld").c_str(), "w");
      if (!f) fail("cannot write %s.score.ld", out.c_str());
      fprintf(f, "SNP\tchr\tbp\tfreq\tldscore_SNP\tweight\tgroup\n");
      for (size_t j = 0; j < g.M(); j++) fprintf(f, "%s\t%s\t%u\t%.6g\t%.6g\t%.6g\t%d\n", g.id[j].c_str(), g.chr[j].c_str(), g.pos[j], g.freq[j], g.ldscore[j], g.weight[j], g.group[j] + 1);
      fclose(f);
      LOG.info("LD scores saved to %s.score.ld", out.c_str());
    }
    {
      std::string mm = A.str("missing", "pairwise");
      if (mm == "pairwise") g.miss_model = 0;
      else if (mm == "mean") g.miss_model = 1;
      else if (mm == "mean-fixdiag") g.miss_model = 2;
      else fail("--missing must be pairwise (default), mean or mean-fixdiag");
      if (ss_mode && (do_reml || do_he)) {
        // association statistics are computed with mean-imputed genotypes; the model must use the same convention
        if (A.has("missing") && g.miss_model != 1) fail("--sumstats requires --missing mean (association statistics correspond to mean-imputed genotypes)");
        g.miss_model = 1;
      }
    }
    ph_ld.stop();
    eng.reset(new Engine(g));
    eng->tile = tile;
    eng->read_ahead = (size_t)std::max(0L, A.integer("read-ahead", 0));
    eng->use_gpu = use_gpu;
  }
  if (A.has("simulate")) {
    if (!have_geno) fail("--simulate needs genotype data");
    std::vector<SampleId> sid(N);
    for (size_t i = 0; i < N; i++) sid[i] = base[keep[i]];
    simulate_traits(A, g, *eng, sid, out, seed);
    LOG.close();
    return 0;
  }

  // ------------------------------------------------------------------ PCA
  PcaResult pca;
  if (pca_k > 0 || pc_covar > 0) {
    Phase ph_pca("principal components");
    if (!have_geno) fail("--pcs / --adjust-pcs require genotype data");
    randomized_pca(g, *eng, std::max(pca_k, pc_covar), (int)A.integer("pc-oversample", 10), (int)A.integer("pc-iters", 4), seed, pca);
    write_pca(out, g, pca);
  }

  // ------------------------------------------------------------------ problem definition
  Phase ph_prob("design matrices / projections");
  Problem P;
  P.N = N;
  P.T = std::max(T, 1);
  P.geno = have_geno ? &g : nullptr;
  P.eng = eng.get();
  P.use_geno = have_geno;
  std::vector<SampleId> ids(N);
  for (size_t i = 0; i < N; i++) ids[i] = base[keep[i]];
  if (!want_model) {
    P.mask.assign(1, std::vector<uint8_t>(N, 1));
    P.nobs.assign(1, N);
    P.yscale.assign(1, 1.0);
    P.trait_names.assign(1, "none");
    P.proj.N = N; P.proj.T = 1; P.proj.rank.assign(1, 0); P.proj.Q.assign(1, std::vector<double>()); P.proj.logdet_xtx.assign(1, 0.0); P.proj.mask = &P.mask;
    P.Y.assign(N, 0.0);
  } else {
    P.mask.assign((size_t)T, std::vector<uint8_t>(N, 0));
    P.nobs.assign((size_t)T, 0);
    for (int t = 0; t < T; t++) {
      for (size_t i = 0; i < N; i++) { P.mask[(size_t)t][i] = avail[(size_t)t][keep[i]]; P.nobs[(size_t)t] += P.mask[(size_t)t][i]; }
      if (ss_mode) P.trait_names.push_back("sumstats");
      else P.trait_names.push_back(ph.colnames.empty() ? strprintf("trait%d", trait_cols[(size_t)t] + 1) : ph.colnames[(size_t)trait_cols[(size_t)t]]);
      if (P.nobs[(size_t)t] < 3) fail("trait %s has fewer than 3 observations", P.trait_names.back().c_str());
    }
    P.common_mask = true;
    for (int t = 1; t < T; t++) if (P.mask[(size_t)t] != P.mask[0]) P.common_mask = false;
    P.common_proj = P.common_mask && tcov_c.empty() && tcov_q.empty();
    // ---- design matrices ----
    std::vector<std::vector<double>> Xc;  // common columns
    Xc.emplace_back(N, 1.0);
    auto add_q = [&](IdTable& tb, std::vector<std::vector<double>>& dst) {
      for (size_t c = 0; c < tb.ncol; c++) {
        std::vector<double> col(N, 0.0);
        for (size_t i = 0; i < N; i++) { long r = tb.find(ids[i]); double v = 0; if (r >= 0) parse_double(tb.rows[(size_t)r][c], v); col[i] = v; }
        dst.push_back(col);
      }
    };
    auto add_c = [&](IdTable& tb, std::vector<std::vector<double>>& dst) {
      for (size_t c = 0; c < tb.ncol; c++) {
        CatCoder cc;
        std::vector<int> code(N, -1);
        for (size_t i = 0; i < N; i++) { long r = tb.find(ids[i]); if (r >= 0 && !is_missing(tb.rows[(size_t)r][c])) code[i] = cc.code(tb.rows[(size_t)r][c]); }
        for (size_t l = 1; l < cc.levels.size(); l++) { std::vector<double> col(N, 0.0); for (size_t i = 0; i < N; i++) col[i] = code[i] == (int)l ? 1.0 : 0.0; dst.push_back(col); }
      }
    };
    if (has_qc) add_q(cov_q, Xc);
    if (has_cc) add_c(cov_c, Xc);
    for (int k = 0; k < pc_covar; k++) Xc.emplace_back(pca.U.begin() + (long)((size_t)k * N), pca.U.begin() + (long)((size_t)(k + 1) * N));
    // GxE factors: main effects are fixed, interaction is a random component
    if (has_gxe) {
      if (!have_geno) fail("--env requires genotype data");
      for (size_t c = 0; c < gxe_t.ncol; c++) {
        GxeFactor gf;
        gf.name = strprintf("E%zu", c + 1);
        if (gxe_quant) {
          std::vector<double> e(N, 0.0);
          double m = 0, s2 = 0;
          for (size_t i = 0; i < N; i++) { long r = gxe_t.find(ids[i]); double v = 0; if (r >= 0) parse_double(gxe_t.rows[(size_t)r][c], v); e[i] = v; m += v / N; }
          for (size_t i = 0; i < N; i++) { e[i] -= m; s2 += e[i] * e[i] / N; }
          for (size_t i = 0; i < N; i++) e[i] /= std::sqrt(s2 > 0 ? s2 : 1.0);
          gf.D.push_back(e);
          Xc.push_back(e);
        } else {
          CatCoder cc;
          std::vector<int> code(N, -1);
          for (size_t i = 0; i < N; i++) { long r = gxe_t.find(ids[i]); if (r >= 0) code[i] = cc.code(gxe_t.rows[(size_t)r][c]); }
          for (size_t l = 0; l < cc.levels.size(); l++) {
            std::vector<double> col(N, 0.0);
            for (size_t i = 0; i < N; i++) col[i] = code[i] == (int)l ? 1.0 : 0.0;
            gf.D.push_back(col);
            if (l > 0) Xc.push_back(col);
          }
          LOG.info("GxE factor %zu: %zu levels", c + 1, cc.levels.size());
        }
        P.gxe.push_back(gf);
      }
    }
    std::vector<std::vector<double>> Xt((size_t)T);
    std::vector<int> nct((size_t)T, 0);
    for (int t = 0; t < T; t++) {
      std::vector<std::vector<double>> cols = Xc;
      for (auto& tc : tcov_q) if (tc.first == t) add_q(tc.second, cols);
      for (auto& tc : tcov_c) if (tc.first == t) add_c(tc.second, cols);
      nct[(size_t)t] = (int)cols.size();
      Xt[(size_t)t].resize(cols.size() * N);
      for (size_t c = 0; c < cols.size(); c++) memcpy(&Xt[(size_t)t][c * N], cols[c].data(), N * sizeof(double));
    }
    P.proj.build(N, P.mask, Xt, nct);
    if (pair_mode) { P.Xraw = Xt[0]; P.ncov_raw = nct[0]; }
    // ---- phenotypes: binary detection, projection, scaling ----
    P.Y.assign((size_t)T * N, 0.0);
    P.yscale.assign((size_t)T, 1.0);
    P.binary.assign((size_t)T, 0);
    P.case_frac.assign((size_t)T, 0.0);
    P.prevalence.assign((size_t)T, 0.0);
    std::vector<double> prev = parse_num_list(A.list("pop-prevalence"));
    for (int t = 0; t < T && !ss_mode; t++) {
      double* y = &P.Y[(size_t)t * N];
      bool b01 = true, b12 = true;
      for (size_t i = 0; i < N; i++) {
        if (!P.mask[(size_t)t][i]) continue;
        double v = yraw[(size_t)t][keep[i]];
        y[i] = v;
        if (v != 0 && v != 1) b01 = false;
        if (v != 1 && v != 2) b12 = false;
      }
      if (b01 || b12) {
        size_t nc = 0;
        for (size_t i = 0; i < N; i++) if (P.mask[(size_t)t][i]) { if (b12 && !b01) y[i] -= 1; nc += y[i] == 1; }
        P.binary[(size_t)t] = 1;
        P.case_frac[(size_t)t] = (double)nc / P.nobs[(size_t)t];
        if ((size_t)t < prev.size()) P.prevalence[(size_t)t] = prev[(size_t)t];
        if (T <= 10) LOG.info("Trait %s: case-control phenotype, %zu cases and %zu controls%s", P.trait_names[(size_t)t].c_str(), nc, P.nobs[(size_t)t] - nc,
                 P.prevalence[(size_t)t] > 0 ? strprintf(" (prevalence %.4g: liability-scale transformation enabled)", P.prevalence[(size_t)t]).c_str() : "");
      }
      P.proj.apply_trait(t, y);
      double dof = (double)P.nobs[(size_t)t] - P.proj.rank[(size_t)t];
      if (dof < 2) fail("trait %s: too few observations for the number of fixed effects", P.trait_names[(size_t)t].c_str());
      double ss = dot(y, y, N);
      if (!(ss > 0)) fail("trait %s has zero variance after adjusting for fixed effects", P.trait_names[(size_t)t].c_str());
      double sc = std::sqrt(ss / dof);
      P.yscale[(size_t)t] = sc;
      for (size_t i = 0; i < N; i++) y[i] /= sc;
      if (T <= 10) LOG.info("Trait %-12s n = %zu, fixed effects = %d, residual SD after fixed effects = %.5g", P.trait_names[(size_t)t].c_str(), P.nobs[(size_t)t], P.proj.rank[(size_t)t], sc);
    }
    // many traits: one line for all of them
    if (T > 10 && !ss_mode) {
      size_t nlo = P.nobs[0], nhi = P.nobs[0], nbin = 0;
      double slo = P.yscale[0], shi = P.yscale[0];
      for (int t = 0; t < T; t++) {
        nlo = std::min(nlo, P.nobs[(size_t)t]); nhi = std::max(nhi, P.nobs[(size_t)t]);
        slo = std::min(slo, P.yscale[(size_t)t]); shi = std::max(shi, P.yscale[(size_t)t]);
        nbin += P.binary[(size_t)t] != 0;
      }
      LOG.info("Traits: %d (%s ... %s), n = %s, fixed effects = %d, residual SD after fixed effects %.4g to %.4g%s", T, P.trait_names[0].c_str(), P.trait_names[(size_t)T - 1].c_str(),
               nlo == nhi ? strprintf("%zu", nlo).c_str() : strprintf("%zu to %zu", nlo, nhi).c_str(), P.proj.rank[0], slo, shi, nbin ? strprintf(", %zu case-control", nbin).c_str() : "");
    }
    std::vector<std::vector<double>>().swap(yraw);
    std::vector<std::vector<uint8_t>>().swap(avail);
    if (ss_mode) {
      P.sumstat_z = ss_z;
      P.sumstat_n = ss_n;
      LOG.info("Trait from summary statistics: genotype panel n = %zu, fixed effects = %d", N, P.proj.rank[0]);
    }
    if (has_rd) {
      P.res_diag.assign(N, 1.0);
      for (size_t i = 0; i < N; i++) { long r = resd_t.find(ids[i]); double v = 1; if (r >= 0) parse_double(resd_t.rows[(size_t)r][0], v); if (!(v > 0)) fail("--residual-weights values must be positive"); P.res_diag[i] = v; }
    }
  }
  // ---- extra GRM components ----
  if (!sparse_prefix.empty()) {
    std::vector<SampleId> sid;
    read_grm_ids(sparse_prefix, sid);
    std::unordered_map<std::string, uint32_t> where;
    for (size_t i = 0; i < N; i++) where[id_key(ids[i])] = (uint32_t)i;
    std::vector<long> map(sid.size(), -1);
    for (size_t q = 0; q < sid.size(); q++) { auto it = where.find(id_key(sid[q])); if (it != where.end()) map[q] = it->second; }
    std::ifstream in(sparse_prefix + ".grm.sp");
    if (!in) fail("cannot open %s.grm.sp", sparse_prefix.c_str());
    std::vector<std::vector<std::pair<uint32_t, float>>> rows(N);
    size_t a, b; double v;
    size_t nnz = 0;
    while (in >> a >> b >> v) {
      if (a >= sid.size() || b >= sid.size()) fail("%s.grm.sp: index out of range", sparse_prefix.c_str());
      long ia = map[a], ib = map[b];
      if (ia < 0 || ib < 0) continue;
      rows[(size_t)ia].push_back({(uint32_t)ib, (float)v});
      if (ia != ib) rows[(size_t)ib].push_back({(uint32_t)ia, (float)v});
      nnz++;
    }
    SparseGrm sg;
    sg.n = N;
    sg.name = "sparseGRM";
    sg.rowptr.assign(N + 1, 0);
    for (size_t i = 0; i < N; i++) {
      std::sort(rows[i].begin(), rows[i].end());
      for (auto& e : rows[i]) { sg.col.push_back(e.first); sg.val.push_back(e.second); }
      sg.rowptr[i + 1] = sg.col.size();
    }
    P.sparse.push_back(std::move(sg));
    LOG.info("Sparse GRM %s: %zu stored pairs among the analysis individuals", sparse_prefix.c_str(), nnz);
  }
  for (size_t q = 0; q < grm_prefixes.size(); q++) {
    std::vector<SampleId> gid;
    std::vector<float> lower;
    read_grm_bin(grm_prefixes[q], gid, lower);
    std::unordered_map<std::string, size_t> where;
    for (size_t i = 0; i < gid.size(); i++) where[id_key(gid[i])] = i;
    std::vector<size_t> map(N);
    for (size_t i = 0; i < N; i++) { auto it = where.find(id_key(ids[i])); if (it == where.end()) fail("individual %s missing from GRM %s", ids[i].iid.c_str(), grm_prefixes[q].c_str()); map[i] = it->second; }
    DenseGrm dg;
    dg.init(N);
    dg.name = grm_prefixes.size() == 1 ? "GRM" : strprintf("GRM%zu", q + 1);
    for (size_t i = 0; i < N; i++)
      for (size_t j = 0; j <= i; j++) {
        size_t a = std::max(map[i], map[j]), b = std::min(map[i], map[j]);
        float v = lower[a * (a + 1) / 2 + b];
        dg.at(i, j) = v; dg.at(j, i) = v;
      }
    P.dense.push_back(std::move(dg));
    LOG.info("GRM %s: %zu individuals read, %zu used (dense FP32, %s)", grm_prefixes[q].c_str(), gid.size(), N, fmt_bytes((double)N * N * 4).c_str());
  }
  KOps K(P);
  ph_prob.stop();

  // ------------------------------------------------------------------ --write-grm
  if (do_grm) {
    Phase ph_grm("write dense GRM");
    if (!have_geno) fail("--write-grm requires genotype data");
    if (par::size() > 1) fail("--write-grm is not supported under MPI");
    if (N > 60000) fail("--write-grm builds a dense N x N matrix and is limited to N <= 60000; streml's own analyses never need it");
    // Exact pairwise-complete GRM: A_ik / N_ik with A = sum_j d_j z_ij z_kj over variants observed in both
    // and N_ik = S - u_i - u_k + b_ik the (weighted) number of such variants. Two raw passes per block of individuals:
    // one with standardised genotypes, one with missing-indicators (for b_ik).
    double t0 = wall_time();
    std::vector<float> lower(N * (N + 1) / 2), lowerN(N * (N + 1) / 2);
    std::vector<double> um;
    eng->missing_weight(um);
    std::vector<double> U(N, 0.0);
    for (int k = 0; k < g.n_groups; k++) for (size_t i = 0; i < N; i++) U[i] += um[(size_t)k * N + i];
    const int CH = 128;
    std::vector<double> E((size_t)CH * N), O((size_t)CH * N), Bq((size_t)CH * N);
    PassSpec sp;
    sp.raw = true;
    sp.mix.assign((size_t)g.n_groups, std::vector<MixEntry>());
    for (size_t i0 = 0; i0 < N; i0 += CH) {
      int m = (int)std::min<size_t>(CH, N - i0);
      std::fill(E.begin(), E.end(), 0.0);
      for (int q = 0; q < m; q++) E[(size_t)q * N + i0 + q] = 1.0;
      sp.n_in = m; sp.n_out = m;
      for (int k = 0; k < g.n_groups; k++) { sp.mix[(size_t)k].clear(); for (int q = 0; q < m; q++) sp.mix[(size_t)k].push_back({q, q, 1.0}); }
      sp.lut_mode = 0;
      eng->run(sp, E.data(), N, O.data(), N, nullptr);
      sp.lut_mode = 2;
      eng->run(sp, E.data(), N, Bq.data(), N, nullptr);
      for (int q = 0; q < m; q++) {
        size_t i = i0 + q;
        for (size_t j = 0; j <= i; j++) {
          double nij = i == j ? K.S_all - U[i] : K.S_all - U[i] - U[j] + Bq[(size_t)q * N + j];
          lower[i * (i + 1) / 2 + j] = nij > 0 ? (float)(O[(size_t)q * N + j] / nij) : 0.f;
          lowerN[i * (i + 1) / 2 + j] = (float)(nij * (double)g.M_global / K.S_all);
        }
      }
    }
    write_grm_bin(out, ids, lower, lowerN);
    LOG.info("GRM (%zu x %zu, exact pairwise-complete normalisation, GCTA binary format) written to %s.grm.bin / .grm.N.bin / .grm.id in %.1f s", N, N, out.c_str(), wall_time() - t0);
  }
  if (do_ssout) { Phase ph_ss("association statistics"); write_sumstats(P, out); }
  if (A.has("write-ld-matrix")) { Phase ph_ldm("LD matrix"); if (!have_geno) fail("--write-ld-matrix requires genotype data"); write_ld_matrix(P, out); }

  // ------------------------------------------------------------------ analyses
  const int C = K.C;
  // A relationship matrix built from few variants has low rank, and random probes then see less of it: the default of
  // 15 probes is raised in proportion (measured: 0.14 standard errors of Monte-Carlo error with 15 probes at N/M = 11).
  auto krylov_probes = [&](int base) {
    if (A.has("probes")) return (int)A.integer("probes", base);
    if (!have_geno || K.C != 1) return base;
    size_t mm = 0;
    for (size_t j = 0; j < g.M(); j++) mm += g.group[j] >= 0;
    if (mm == 0 || 2 * mm >= N) return base;
    const int b = (int)std::min<double>(120.0, std::ceil(base * (double)N / (2.0 * (double)mm)));
    LOG.info("Probes: %d instead of %d, because the model has %zu variants for %zu individuals", b, base, mm, N);
    return b;
  };
  HeOptions heo;
  heo.n_probes = (int)A.integer("moment-probes", 20);
  heo.jk_blocks = (int)A.integer("jackknife-blocks", 100);
  heo.seed = seed;
  heo.jackknife = !A.has("no-jackknife");
  heo.lhs_jackknife = !A.has("jackknife-rhs-only");
  {
    std::string hs = A.str("moment-se", "auto");
    if (hs != "auto" && hs != "analytic" && hs != "jackknife") fail("--moment-se must be auto, analytic or jackknife");
    heo.se_method = hs == "auto" ? 0 : (hs == "analytic" ? 1 : 2);
  }
  const int max_reml_traits = (int)A.integer("max-fit-traits", 8);
  bool reml_now = do_reml, he_now = do_he;
  if (do_reml && T > max_reml_traits && !pair_mode) {
    LOG.info("\n%d traits exceed --max-fit-traits %d and the model does not suit pairwise REML: falling back to pairwise moment (Haseman-Elston) estimation with PSD bending", T, max_reml_traits);
    reml_now = false; he_now = true;
  }
  if (ss_mode && (reml_now || he_now)) {
    Phase ph_ps("summary statistics -> pseudo-phenotype");
    PseudoOptions pso;
    pso.cg_max_iter = (int)A.integer("sumstats-cg-iter", 200);
    pso.cg_tol = A.num("sumstats-cg-tol", 1e-4);
    sumstats_pseudo_phenotype(P, K, pso);
  }
  if (he_now) { Phase ph_he("moment (HE) estimation"); run_he(P, K, heo, out); }
  if (do_ldsc) {
    Phase ph_ldsc("LD score regression");
    LdscOptions lso;
    lso.jk_blocks = (int)A.integer("ldsc-blocks", 200);
    lso.free_intercept = !A.has("ldsc-no-intercept");
    run_ldsc(P, K, lso, out);
  }

  if (reml_now && pair_mode) {
    Phase ph_pair("pairwise REML");
    PairwiseOptions po;
    po.n_probes = krylov_probes(15);
    po.max_steps = (int)A.integer("krylov-max-steps", 120);
    po.tol = A.num("krylov-tol", 2e-5);
    po.seed = seed;
    po.control_variate = !A.has("no-control-variate");
    po.lrt = !A.has("no-test");
    po.constrain = !A.has("allow-negative");
    po.fit_tol = A.num("tol", 1e-4);
    po.fit_maxit = (int)A.integer("max-iter", 100);
    po.basis_gb = A.num("krylov-basis-gb", 0.0);
    po.exact = A.has("exact");
    po.max_runs = (int)A.integer("max-pattern-runs", 15);
    po.by_pattern = A.has("by-pattern");
    LOG.info("%s", "");
    run_pairwise_reml(P, K, po, out);
    reml_now = false;
  }
  if (reml_now) {
    Phase ph_reml("REML");
    if (C == 0) fail("--fit: the model has no random-effect component");
    ModelSpec spec;
    spec.init(T, C);
    // residual covariances that are not identifiable (no overlap) or not wanted
    const bool no_rescov = A.has("no-residual-cov");
    for (int s = 1; s < T; s++)
      for (int t = 0; t < s; t++) {
        size_t ov = 0;
        for (size_t i = 0; i < N; i++) ov += P.mask[(size_t)s][i] && P.mask[(size_t)t][i];
        if (no_rescov || ov < 10) {
          spec.fix(C, s, t, 0.0);
          if (!no_rescov) LOG.info("Traits %d and %d share only %zu individuals: residual covariance dropped from the model", s + 1, t + 1, ov);
        }
      }
    for (const std::string& tok : A.list("fix-rg")) {
      std::vector<double> v = parse_num_list({tok});
      if (v.size() != 3) fail("--fix-rg expects S,T,R");
      int s = (int)v[0] - 1, t = (int)v[1] - 1;
      if (s < 0 || t < 0 || s >= T || t >= T || s == t) fail("--fix-rg: bad trait indices");
      for (int c = 0; c < C; c++) { if (v[2] == 0) spec.fix(c, s, t, 0.0); else spec.rgcon.push_back({c, std::max(s, t), std::min(s, t), v[2]}); }
    }
    // starting values
    Mat pc((size_t)T, (size_t)T);
    for (int s = 0; s < T; s++)
      for (int t = 0; t <= s; t++) {
        double d = dot(&P.Y[(size_t)s * N], &P.Y[(size_t)t * N], N) + (s == t ? P.ghost : 0.0);
        double den = std::sqrt(((double)P.nobs[(size_t)s] - P.proj.rank[(size_t)s]) * ((double)P.nobs[(size_t)t] - P.proj.rank[(size_t)t]));
        pc((size_t)s, (size_t)t) = pc((size_t)t, (size_t)s) = d / den;
      }
    VecD theta0 = default_start(spec, pc);
    if (A.has("start")) {
      std::vector<double> pr = parse_num_list(A.list("start"));
      if (T != 1 || (int)pr.size() < C + 1) fail("--start needs %d values and a single trait", C + 1);
      double s = 0;
      for (int c = 0; c <= C; c++) s += pr[(size_t)c];
      for (int c = 0; c <= C; c++) theta0[(size_t)spec.idx(c, 0, 0)] = pr[(size_t)c] / s;
    }
    std::string method = A.str("engine", "auto");
    if (method == "auto") {
      std::string why;
      if (SlqEvaluator::applicable(P, &why)) method = "krylov";
      else { method = "pcg"; LOG.info("REML engine: pcg (the krylov shortcut is not applicable: %s)", why.c_str()); }
    }
    if (method != "krylov" && method != "pcg" && method != "dense") fail("unknown --engine %s (auto, krylov, pcg, dense)", method.c_str());
    FitOptions fo;
    fo.maxit = (int)A.integer("max-iter", method == "pcg" ? 30 : 100);
    fo.tol = A.num("tol", 1e-4);
    fo.constrain = !A.has("allow-negative");
    if (A.has("checkpoint") || resume) { fo.checkpoint = out + ".ckpt"; fo.resume = resume; }
    std::unique_ptr<Evaluator> ev;
    // pcg: every base probe costs one stacked solve per trait, so fewer base probes are used for multi-trait models
    // krylov: 15 probes with calibrated weights leave a Monte-Carlo SD of ~0.1 sampling SE (measured), i.e. < 1% on the SE
    const int probes_default = method == "krylov" ? 15 : (T == 1 ? 15 : std::max(6, (int)std::ceil(16.0 / T)));
    const int nprobes = method == "krylov" ? krylov_probes(probes_default) : (int)A.integer("probes", probes_default);
    const bool lrt_explicit = A.has("test-component") || A.has("test-rg");
    const bool no_lrt = A.has("no-test");
    LOG.info("\nREML: %d trait(s), %d random component(s) + residual, %d (co)variance parameters; engine = %s", T, C, (int)spec.free_idx().size(), method.c_str());
    if (method == "dense") {
      ev.reset(new DenseEvaluator(P, K));
    } else if (method == "krylov") {
      SlqOptions so;
      so.n_probes = nprobes;
      so.max_steps = (int)A.integer("krylov-max-steps", 120);
      so.tol = A.num("krylov-tol", 2e-5);
      so.seed = seed;
      so.control_variate = !A.has("no-control-variate");
      if (!fo.checkpoint.empty()) { so.checkpoint = fo.checkpoint; so.resume = resume; }
      SlqEvaluator* se = new SlqEvaluator(P, K, so);
      ev.reset(se);
      ModelSpec fs;
      fs.init(T, C);
      se->prepare(fs, default_start(fs, pc));
    } else {
      PcgOptions po;
      po.n_probes = nprobes;
      po.cg_tol = A.num("cg-tol", 1e-4);
      po.cg_maxit = (int)A.integer("cg-max-iter", 300);
      po.seed = seed;
      std::string tm = A.str("trace-estimator", "hutch");
      if (tm != "hutch" && tm != "hutchpp") fail("--trace-estimator must be hutch or hutchpp");
      po.hutchpp = tm == "hutchpp";
      po.control_variate = !A.has("no-control-variate");
      po.lanczos_steps = (int)A.integer("logdet-steps", 50);
      po.verbose = true;
      // moment-based starting values (one extra pass) unless disabled or not applicable
      if (!A.has("no-moment-start") && !A.has("start") && K.C == K.Cg && !(resume && file_exists(out + ".ckpt"))) {
        HeOptions h2 = heo;
        h2.jackknife = false;
        h2.n_probes = std::min(heo.n_probes, 10);
        FitResult hr = run_he(P, K, h2, out, false);
        std::vector<Mat> G; Mat R;
        ModelSpec fs;
        fs.init(T, C);
        fs.unpack(hr.theta, G, R);
        // pull the moment estimates into the interior of the parameter space
        bool sane = true;
        for (int t = 0; t < T; t++) {
          double tot = R((size_t)t, (size_t)t);
          for (int c = 0; c < C; c++) tot += G[(size_t)c]((size_t)t, (size_t)t);
          if (!(tot > 0.2 && tot < 5)) sane = false;
        }
        if (sane) {
          for (int c = 0; c < C; c++) { for (int t = 0; t < T; t++) G[(size_t)c]((size_t)t, (size_t)t) = std::max(G[(size_t)c]((size_t)t, (size_t)t), 0.02 / C); bend_psd(G[(size_t)c], 1e-2); }
          for (int t = 0; t < T; t++) R((size_t)t, (size_t)t) = std::max(R((size_t)t, (size_t)t), 0.05);
          bend_psd(R, 5e-2);
          theta0 = fs.pack(G, R);
          spec.apply_constraints(theta0);
          LOG.info("Starting values taken from moment estimates");
        }
      }
      ev.reset(new PcgEvaluator(P, K, po));
    }

    const bool want_lrt_default = (method != "pcg");
    fo.want_logl = (method != "pcg") || lrt_explicit || A.has("loglik");
    FitResult fit = reml_fit(spec, *ev, theta0, fo);
    std::vector<LrtResult> lrts;
    if (!no_lrt && (want_lrt_default || lrt_explicit)) {
      FitOptions f0 = fo;
      f0.verbose = false; f0.checkpoint.clear(); f0.resume = false; f0.want_logl = true;
      auto run_null = [&](ModelSpec s0, VecD start, int df, const std::string& label, bool boundary) {
        s0.apply_constraints(start);
        FitResult r0 = reml_fit(s0, *ev, start, f0);
        LrtResult l;
        l.done = std::isfinite(r0.logl) && std::isfinite(fit.logl);
        l.logl0 = r0.logl;
        l.lrt = std::max(0.0, 2 * (fit.logl - r0.logl));
        l.df = df;
        l.boundary = boundary;
        l.pval = boundary ? 0.5 * chi2_sf(l.lrt, df) : chi2_sf(l.lrt, df);
        l.label = label;
        lrts.push_back(l);
      };
      if (T == 1) {
        std::vector<double> which = parse_num_list(A.list("test-component"));
        if (which.empty()) which.push_back(1);
        ModelSpec s0 = spec;
        VecD st = fit.theta;
        int df = 0;
        std::string label;
        for (double w : which) {
          int c = (int)w - 1;
          if (c < 0 || c >= C) fail("--test-component: component %d does not exist", c + 1);
          st[(size_t)spec.idx(C, 0, 0)] += std::max(0.0, st[(size_t)spec.idx(c, 0, 0)]);
          s0.fix(c, 0, 0, 0.0);
          df++;
          label += (label.empty() ? "" : "+") + (C == 1 ? std::string("G") : strprintf("G%d", c + 1));
        }
        run_null(s0, st, df, which.size() == 1 && C == 1 ? "" : label, true);
      } else {
        for (const std::string& tok : A.list("test-rg")) {
          std::vector<double> v = parse_num_list({tok});
          if (v.size() != 3) fail("--test-rg expects S,T,R (for example 1,2,0)");
          int s = (int)v[0] - 1, t = (int)v[1] - 1;
          if (s < 0 || t < 0 || s >= T || t >= T || s == t) fail("--test-rg: bad trait indices");
          if (s < t) std::swap(s, t);
          ModelSpec s0 = spec;
          VecD st = fit.theta;
          if (v[2] == 0) { s0.fix(0, s, t, 0.0); }
          else {
            s0.rgcon.push_back({0, s, t, v[2]});
            // shrink other correlations slightly so the constrained start is inside the PSD cone
            for (int a = 1; a < T; a++) for (int b = 0; b < a; b++) st[(size_t)spec.idx(0, a, b)] *= 0.9;
          }
          run_null(s0, st, 1, strprintf("rG_tr%d%d=%g", t + 1, s + 1, v[2]), std::fabs(v[2]) == 1.0);
        }
      }
    }
    write_reml_report(out, P, spec, fit, lrts, ev->name());
    if (PcgEvaluator* pe = dynamic_cast<PcgEvaluator*>(ev.get()))
      LOG.info("PCG totals: %llu CG iterations, %llu vector-columns through the GRM operator", (unsigned long long)pe->total_cg_iters, (unsigned long long)pe->total_cg_cols);
    if (ss_mode) LOG.info("Note: estimated from summary statistics with in-sample LD; variances are on the scale of a unit-variance trait.");
  }

  if (A.has("profile")) phase_report(omp_get_max_threads(), wall_time() - t_start, cpu_time());
  if (eng && eng->n_pass > 0)
    LOG.info("\nRun\n  genotype passes %llu streaming passes, %.1f s, %.1f GFLOPS (FP32 FMA) average, threads %.0f%% busy inside passes", (unsigned long long)eng->n_pass,
             eng->sec_total, eng->gflops(), eng->sec_total > 0 ? 100.0 * eng->cpu_total / (eng->sec_total * omp_get_max_threads()) : 0.0);
  {
    double wall = wall_time() - t_start, cpu = cpu_time();
    if (!(eng && eng->n_pass > 0)) LOG.info("\nRun");
    LOG.info("  peak memory     %s\n  wall time       %.1f s (CPU %.1f s, %.0f%% of %d threads)", fmt_bytes((double)peak_rss_bytes()).c_str(), wall, cpu,
             100.0 * cpu / (wall * omp_get_max_threads()), omp_get_max_threads());
  }
  LOG.close();
  return 0;
}

}  // namespace streml
