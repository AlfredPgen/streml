#!/usr/bin/env python3
"""Builds docs/streml_manual.pdf.

usage: python3 docs/make_manual.py [path-to-streml-binary] [output.pdf]

The flag reference (chapter 9) and the table of renamed options are read from the binary itself
(streml --list-flags / --list-renamed), so the manual cannot drift from the command line.
Requires reportlab and the DejaVu fonts (falls back to the built-in fonts, with plain-ASCII symbols, if missing).
"""
import os
import subprocess
import sys
import datetime

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (BaseDocTemplate, Frame, PageBreak, PageTemplate, Paragraph, Preformatted, Spacer, Table,
                                TableStyle, KeepTogether)
from reportlab.platypus.tableofcontents import TableOfContents

HERE = os.path.dirname(os.path.abspath(__file__))
BIN = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "..", "build", "streml")
OUT = sys.argv[2] if len(sys.argv) > 2 else os.path.join(HERE, "streml_manual.pdf")

# ---------------------------------------------------------------- fonts
FONT, FONTB, FONTI, MONO = "Helvetica", "Helvetica-Bold", "Helvetica-Oblique", "Courier"
UNICODE = False
DJ = "/usr/share/fonts/truetype/dejavu/"
WF = "C:/Windows/Fonts/"
# DejaVu where it is installed, else Arial and Consolas (Windows); symbols a font lacks are written in ASCII
FONTSETS = [(DJ + "DejaVuSans.ttf", DJ + "DejaVuSans-Bold.ttf", DJ + "DejaVuSans-Oblique.ttf", DJ + "DejaVuSans-BoldOblique.ttf", DJ + "DejaVuSansMono.ttf"),
            (WF + "arial.ttf", WF + "arialbd.ttf", WF + "ariali.ttf", WF + "arialbi.ttf", WF + "consola.ttf")]
for fs in FONTSETS:
    if not all(os.path.exists(f) for f in fs):
        continue
    for name, f in zip(("DJ", "DJ-B", "DJ-I", "DJ-BI", "DJM"), fs):
        pdfmetrics.registerFont(TTFont(name, f))
    pdfmetrics.registerFontFamily("DJ", normal="DJ", bold="DJ-B", italic="DJ-I", boldItalic="DJ-BI")
    FONT, FONTB, FONTI, MONO = "DJ", "DJ-B", "DJ-I", "DJM"
    UNICODE = True
    break
if not UNICODE:  # pragma: no cover
    print("note: no Unicode font found; using built-in fonts")

ASCII = {"σ": "sigma", "λ": "lambda", "κ": "kappa", "α": "alpha", "β": "beta", "θ": "theta", "χ": "chi", "Σ": "Sum", "≈": "~", "≤": "<=", "≥": ">=",
         "×": "x", "·": ".", "−": "-", "–": "-", "—": "-", "√": "sqrt", "⊗": "(x)", "→": "->", "∈": "in", "⊥": "perp", "∥": "par", "′": "'",
         "’": "'", "“": '"', "”": '"', "…": "...", "½": "1/2", "²": "^2", "³": "^3", "⁺": "^+", "⁻": "^-", "¹": "1", "±": "+-", "µ": "u", "ℓ": "l",
         "δ": "delta", "τ": "tau", "ρ": "rho", "∞": "inf", "≪": "<<", "≫": ">>", "∝": "~", "∂": "d", "ŷ": "y^", "•": "*"}


if UNICODE:
    have = [pdfmetrics.getFont(n).face.charToGlyph for n in ("DJ", "DJ-B", "DJ-I", "DJM")]
    LACKING = [k for k in ASCII if any(ord(k) not in h for h in have)]
else:
    LACKING = list(ASCII)


def U(s):
    for k in LACKING:
        s = s.replace(k, ASCII[k])
    return s if UNICODE else s.encode("latin-1", "replace").decode("latin-1")


# ---------------------------------------------------------------- styles
S_BODY = ParagraphStyle("body", fontName=FONT, fontSize=9.4, leading=13.2, spaceAfter=5)
S_SMALL = ParagraphStyle("small", parent=S_BODY, fontSize=8.2, leading=11)
S_H1 = ParagraphStyle("h1", fontName=FONTB, fontSize=15, leading=19, spaceBefore=10, spaceAfter=7, textColor=colors.HexColor("#1b3a57"))
S_H2 = ParagraphStyle("h2", fontName=FONTB, fontSize=11.2, leading=14, spaceBefore=8, spaceAfter=4, textColor=colors.HexColor("#1b3a57"))
S_BUL = ParagraphStyle("bul", parent=S_BODY, leftIndent=12, bulletIndent=2, spaceAfter=2.5)
S_CODE = ParagraphStyle("code", fontName=MONO, fontSize=7.9, leading=10.2, leftIndent=6, spaceAfter=6, backColor=colors.HexColor("#f3f5f7"),
                        borderPadding=(4, 4, 4, 4))
S_CELL = ParagraphStyle("cell", fontName=FONT, fontSize=8, leading=10.2)
S_CELLB = ParagraphStyle("cellb", parent=S_CELL, fontName=FONTB)
S_CELLM = ParagraphStyle("cellm", parent=S_CELL, fontName=MONO, fontSize=7.6)
S_TITLE = ParagraphStyle("title", fontName=FONTB, fontSize=26, leading=32, alignment=TA_CENTER, textColor=colors.HexColor("#1b3a57"))
S_SUB = ParagraphStyle("sub", fontName=FONT, fontSize=12, leading=16, alignment=TA_CENTER)
S_TOC1 = ParagraphStyle("toc1", fontName=FONT, fontSize=10, leading=15)
S_TOC2 = ParagraphStyle("toc2", fontName=FONT, fontSize=9, leading=12.5, leftIndent=14)

story = []
_h1 = [0]
_h2 = [0]


def H1(t):
    _h1[0] += 1
    _h2[0] = 0
    p = Paragraph(U("%d&nbsp;&nbsp;%s" % (_h1[0], t)), S_H1)
    p._toc = (0, U("%d  %s" % (_h1[0], t)))
    story.append(p)


def H2(t):
    _h2[0] += 1
    p = Paragraph(U("%d.%d&nbsp;&nbsp;%s" % (_h1[0], _h2[0], t)), S_H2)
    p._toc = (1, U("%d.%d  %s" % (_h1[0], _h2[0], t)))
    story.append(p)


def P(t, style=S_BODY):
    story.append(Paragraph(U(t), style))


def BL(items):
    for it in items:
        story.append(Paragraph(U(it), S_BUL, bulletText=U("•")))
    story.append(Spacer(1, 3))


def CODE(t):
    story.append(Preformatted(U(t.strip("\n")), S_CODE))


def TAB(rows, widths, header=True, mono_cols=(), small=False):
    data = []
    for i, r in enumerate(rows):
        line = []
        for j, c in enumerate(r):
            st = S_CELLB if (header and i == 0) else (S_CELLM if j in mono_cols else S_CELL)
            line.append(Paragraph(U(str(c).replace("[[", '<font face="%s">' % MONO).replace("]]", "</font>")), st))
        data.append(line)
    t = Table(data, colWidths=[w * mm for w in widths], repeatRows=1 if header else 0)
    style = [("VALIGN", (0, 0), (-1, -1), "TOP"), ("GRID", (0, 0), (-1, -1), 0.25, colors.HexColor("#b8c2cc")),
             ("LEFTPADDING", (0, 0), (-1, -1), 3), ("RIGHTPADDING", (0, 0), (-1, -1), 3), ("TOPPADDING", (0, 0), (-1, -1), 2),
             ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5)]
    if header:
        style.append(("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#dfe7ee")))
    t.setStyle(TableStyle(style))
    story.append(t)
    story.append(Spacer(1, 7))


class Doc(BaseDocTemplate):
    def __init__(self, fn):
        BaseDocTemplate.__init__(self, fn, pagesize=A4, leftMargin=20 * mm, rightMargin=20 * mm, topMargin=18 * mm, bottomMargin=18 * mm,
                                 title="streml manual", author="streml")
        fr = Frame(self.leftMargin, self.bottomMargin, self.width, self.height, id="f")
        self.addPageTemplates([PageTemplate(id="p", frames=[fr], onPage=self.footer)])

    def footer(self, canvas, doc):
        canvas.saveState()
        canvas.setFont(FONT, 7.5)
        canvas.setFillColor(colors.HexColor("#607080"))
        canvas.drawString(20 * mm, 10 * mm, "streml %s manual" % VERSION)
        canvas.drawRightString(A4[0] - 20 * mm, 10 * mm, "page %d" % doc.page)
        canvas.restoreState()

    def afterFlowable(self, fl):
        if hasattr(fl, "_toc"):
            lvl, text = fl._toc
            self.notify("TOCEntry", (lvl, text, self.page))


def run(args):
    return subprocess.run([BIN] + args, capture_output=True, text=True, check=True).stdout


VERSION = run(["--version"]).split()[-1]
flags = [l.split("\t") for l in run(["--list-flags"]).splitlines() if l.strip()]
renamed = [l.split("\t") for l in run(["--list-renamed"]).splitlines() if l.strip()]


def fmt(t):
    return t.replace("[[", '<font face="%s" size="8.3">' % MONO).replace("]]", "</font>")


_P, _BL = P, BL


def P(t, style=S_BODY):  # noqa: F811
    _P(fmt(t), style)


def BL(items):  # noqa: F811
    _BL([fmt(i) for i in items])


# ================================================================ title page
story.append(Spacer(1, 55 * mm))
story.append(Paragraph("streml", S_TITLE))
story.append(Spacer(1, 6 * mm))
story.append(Paragraph(U("Streaming stochastic REML for SNP heritability and genetic covariance"), S_SUB))
story.append(Spacer(1, 4 * mm))
story.append(Paragraph(U("User manual and method description — version %s" % VERSION), S_SUB))
story.append(Spacer(1, 30 * mm))
P("This manual explains what the program estimates, how the computation is organised, what has been measured and what "
  "has not, and documents every command-line option. Chapter 9 is generated from the program's own option table "
  "([[streml --list-flags]]), so it always matches the binary it was built from.", S_SUB)
story.append(Spacer(1, 40 * mm))
P("Generated on %s from binary version %s." % (datetime.date.today().isoformat(), VERSION), ParagraphStyle("c", parent=S_SMALL, alignment=TA_CENTER))
story.append(PageBreak())
story.append(Paragraph("Contents", S_H1))
toc = TableOfContents()
toc.levelStyles = [S_TOC1, S_TOC2]
story.append(toc)
story.append(PageBreak())

# ================================================================ 1
H1("What streml is")
P("streml estimates how much of the variation of one or several traits is explained by genome-wide variants, and how "
  "strongly traits are genetically correlated. In the usual vocabulary: SNP heritability, variance components for "
  "groups of variants, and genetic and residual covariance matrices between traits, all by restricted maximum "
  "likelihood (REML) in a linear mixed model. This is the analysis known as GREML.")
P("The standard way to do this builds the N × N genomic relationship matrix (GRM) of the N individuals and then "
  "inverts an N × N matrix in every REML iteration. Memory grows with N², time with N³, and the approach stops being "
  "practical beyond a few tens of thousands of individuals. <b>streml never forms the GRM.</b> Every quantity REML "
  "needs is obtained from products of the genotype matrix with small blocks of vectors, computed while streaming over "
  "the packed genotypes. Memory is then about 2 bits per genotype (or a few hundred megabytes when the genotypes stay "
  "on disk), and each pass over the data costs time proportional to N × M (individuals × variants).")
P("What the program offers:")
BL(["<b>Inputs</b>: PLINK 1 (.bed), PLINK 2 (.pgen) and BGEN v1.2/v1.3 genotypes, phenotype and covariate tables, "
    "optional pre-computed dense or sparse GRMs, and GWAS summary statistics.",
    "<b>Three REML engines</b>: a Krylov-subspace engine for the common case of one genetic component (cost almost "
    "independent of the number of traits), a stochastic average-information engine with preconditioned conjugate "
    "gradients for arbitrary models, and an exact dense engine for small data and for checking the other two.",
    "<b>Models</b>: frequency-dependent effect sizes (alpha model), LD weights, MAF/LD strata (GREML-LDMS), per-"
    "chromosome or annotation components, genotype-by-environment components, sparse GRMs for relatives, covariates "
    "and principal components, binary traits on the liability scale, any number of traits with different missing "
    "phenotypes and trait-specific covariates, constraints and likelihood-ratio tests on genetic correlations.",
    "<b>Fast baselines</b>: randomized Haseman-Elston (method of moments) and LD score regression.",
    "<b>Summary statistics</b>: writing association statistics, REML from summary statistics when the genotypes of "
    "the GWAS individuals are available, LD score regression with the loaded genotypes as a reference panel.",
    "<b>Engineering</b>: OpenMP and AVX-512/AVX2 kernels, carrier-list storage of rare variants, out-of-core "
    "genotypes, checkpoints, optional MPI, optional (untested) CUDA backend."])
P("streml is an independent implementation written from the published methods (chapter 12). It shares no code with "
  "GCTA or any other package. Its option names are its own; the file formats it reads and writes for phenotypes, "
  "covariates, [[.hsq]] reports and binary GRMs follow the GCTA conventions so that existing files and scripts that "
  "parse results keep working. Chapter 10 maps GCTA option names to streml's. Chapter 11 describes what versions 0.11 and 0.12 added: every heritability and genetic correlation of many traits in one run, exact REML, missing phenotypes and REML from z-scores with an LD matrix. It also holds the comparisons with GCTA and HEELS, which postdate the statements about them in chapters 1 and 8.")
P("<b>Read chapter 8 before relying on a feature.</b> The program was developed and measured on a 4-core, 15 GB "
  "virtual machine. Results could not be compared with the GCTA or PLINK 2 binaries, the GPU backend has never been "
  "compiled, and nothing larger than 100,000 individuals × 300,000 variants was run.")

# ================================================================ 2
H1("Quick start")
H2("Building")
CODE(r"""
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release     # CPU only (default)
cmake --build build -j
ctest --test-dir build --output-on-failure         # unit and integration tests, about one minute
python3 docs/make_manual.py build/streml           # regenerates this manual (needs reportlab)
""")
P("Requirements: a C++17 compiler with OpenMP, and zlib. libzstd (BGEN v1.3) and sqlite3 (BGEN index files) are used "
  "when found. No BLAS or LAPACK is needed. CMake options: [[-DENABLE_NATIVE=OFF]] builds portable code instead of "
  "tuning for the build machine; [[-DENABLE_MPI=ON]] adds distributed passes; [[-DENABLE_CUDA=ON]] compiles the GPU "
  "backend (see 5.10).")
H2("Typical commands")
CODE(r"""
# simulate 20,000 individuals x 50,000 variants with two traits (tool shipped with streml)
build/streml-sim --out demo --n 20000 --m 50000 --traits 2 --h2 0.5 0.3 --rg 0.5 --covar 2

# SNP heritability of trait 1
build/streml --bed demo --traits-file demo.phen --num-covar demo.qcovar --fit --out h2

# two traits: heritabilities, genetic correlation, and a test of rG = 0
build/streml --bed demo --traits-file demo.phen --trait 1,2 --num-covar demo.qcovar \
             --fit --test-rg 1,2,0 --out rg

# 12 variance components by LD and MAF strata, 10 principal components as covariates
build/streml --bed demo --traits-file demo.phen --adjust-pcs 10 \
             --strata-ld 4 --strata-maf 0.1,0.3 --fit --out strata

# case-control trait on the liability scale from imputed BGEN data, genotypes kept on disk
build/streml --bgen chr.bgen --bgen-sample chr.sample --min-info 0.8 --min-maf 0.01 \
             --traits-file cc.phen --pop-prevalence 0.05 --fit --out-of-core --out cc

# association statistics, then REML from those statistics and the same genotypes
build/streml --bed demo --traits-file demo.phen --num-covar demo.qcovar --write-sumstats --out gwas
build/streml --bed demo --sumstats gwas.sumstats.tsv --num-covar demo.qcovar --fit --out from_ss

# many traits: all pairwise genetic correlations by the method of moments
build/streml --bed demo --traits-file many.phen --trait all --moments --out many
""")
P("[[streml --help]] prints all options with their defaults. Misspelled options are rejected before any work starts, "
  "with a suggestion; GCTA-style names produce a pointer to the streml name.")

# ================================================================ 3
H1("Input and output files")
H2("Genotypes")
BL(["<b>PLINK 1</b> ([[--bed]]): variant-major .bed with .bim and .fam. The counted allele is A1 of the .bim file.",
    "<b>PLINK 2</b> ([[--pgen]], [[--pgen-bimfam]]): hard-call record types including difflist and LD-compressed "
    "records, and dosage tracks. The counted allele is ALT.",
    "<b>BGEN</b> v1.2/v1.3 ([[--bgen]]): zlib or zstd compression, any probability bit depth, phased or unphased; "
    "sample names from the file or from [[--bgen-sample]]; a .bgi index is used when present. Multi-allelic variants "
    "are skipped.",
    "Several files (one per chromosome) are given through the [[-list]] variants of these options.",
    "Variants are standardised as (g − 2p)/√(2p(1−p)) with p estimated from the analysed individuals. Imputed "
    "dosages are converted to best-guess genotypes unless [[--keep-dosage]] is given.",
    "For a rare variant whose counted allele is the common one, streml counts the other allele instead, so that the "
    "variant can be stored as a carrier list. The relationship matrix does not depend on this choice; "
    "[[--write-freq]] and [[--write-sumstats]] report the allele that was actually counted as A1."])
H2("Traits and covariates")
P("Plain text tables: family ID, individual ID, then values; no header is required (a header line starting with FID "
  "or #IID is used for trait names). Missing values are NA or -9. Individuals are matched by the two IDs; files need "
  "not be sorted or complete. A trait coded 0/1 or 1/2 is treated as case-control. [[--num-covar]] columns enter as "
  "they are, [[--cat-covar]] columns are expanded to indicators, and an intercept is always fitted. "
  "[[--num-covar-for K FILE]] and [[--cat-covar-for K FILE]] add covariates for the K-th selected trait only.")
H2("Summary statistics")
P("A whitespace-delimited table with a header line. Columns are found by name, case-insensitively: the variant "
  "identifier (SNP, ID, RSID, MARKERNAME, VARIANT_ID), the effect allele (A1, EA, EFFECT_ALLELE, ALLELE1), the other "
  "allele (A2, NEA, OTHER_ALLELE, ALLELE0; or REF and ALT next to A1 as written by PLINK 2), the test statistic (Z or "
  "T_STAT; otherwise BETA or OR with SE; otherwise BETA or OR with P), and the sample size (N, NOBS, OBS_CT, NEFF). "
  "Variants are matched to the loaded genotypes by identifier and alleles; the sign is flipped when the effect allele "
  "is the other allele; variants whose alleles do not match are dropped. Compressed files must be decompressed first.")
H2("Outputs")
TAB([["file", "content"],
     ["OUT.hsq", "REML results in the GCTA layout: rows V(G), V(e), Vp, V(G)/Vp, logL, logL0, LRT, df, Pval, n. Several components give "
      "V(G1)..V(Gk) and their sum; several traits give V(G)_tr1, C(G)_tr12, rG and so on."],
     ["OUT.mt.txt", "Genetic and residual covariance and correlation matrices with standard errors (several traits)."],
     ["OUT.he.hsq, OUT.he.mt.txt, OUT.he.bent.txt", "Moment estimates, and covariance matrices bent to be positive semi-definite."],
     ["OUT.ldsc", "LD score regression: heritability, intercept, genetic covariance and correlation."],
     ["OUT.sumstats.tsv", "CHR SNP BP A1 A2 FREQ N BETA SE Z P per variant (OUT.TRAIT.sumstats.tsv for several traits)."],
     ["OUT.frq, OUT.score.ld, OUT.eigenvec, OUT.eigenval", "Allele frequencies; LD scores and weights; principal components."],
     ["OUT.grm.bin, .grm.N.bin, .grm.id", "Dense GRM in GCTA binary format ([[--write-grm]])."],
     ["OUT.log, OUT.ckpt*", "Log of the run; checkpoints."]], [48, 122])

# ================================================================ 4
H1("The statistical model")
H2("Model and parameters")
P("For one trait, y = Xb + g<sub>1</sub> + … + g<sub>C</sub> + e, where X holds the covariates, each g<sub>k</sub> is a "
  "random genetic effect with covariance σ<super>2</super><sub>k</sub> K<sub>k</sub>, and e is residual noise with variance "
  "σ<super>2</super><sub>e</sub>. The relationship matrix of component k is K<sub>k</sub> = Z<sub>k</sub> D<sub>k</sub> "
  "Z<sub>k</sub><super>T</super> / S<sub>k</sub>: Z<sub>k</sub> are the standardised genotypes of the variants in "
  "group k, D<sub>k</sub> is a diagonal matrix of variant weights d<sub>j</sub>, and S<sub>k</sub> is their sum. With "
  "equal weights this is the usual GRM. The SNP heritability is the sum of the genetic variances divided by the "
  "total variance.")
P("Variant weights encode assumptions about genetic architecture. [[--alpha A]] sets d<sub>j</sub> ∝ "
  "[2p(1−p)]<super>1+A</super>, i.e. the variance of per-allele effects is proportional to [2p(1−p)]<super>A</super>; "
  "A = −1 is the classical assumption. [[--ld-weights]] multiplies by weights that are small where neighbouring "
  "variants are highly correlated. [[--variant-weights]] reads weights from a file. Groups of variants "
  "(components) come from [[--strata-ld]]/[[--strata-maf]], [[--strata-file]] or [[--strata-chrom]].")
P("For T traits the model is the same for the stacked vector of all traits with covariance "
  "V = Σ<sub>k</sub> G<sub>k</sub> ⊗ K<sub>k</sub> + R ⊗ I, where G<sub>k</sub> and R are T × T genetic and residual "
  "covariance matrices. The genetic correlation between traits s and t is G[s,t]/√(G[s,s] G[t,t]). Traits may be "
  "observed on different individuals; rows of missing phenotypes are simply left out of the stacked system.")
H2("Estimation")
P("Parameters are estimated by REML with the average-information (AI) algorithm. The gradient of the restricted "
  "log-likelihood with respect to a parameter θ<sub>i</sub> is −½[tr(P ∂V/∂θ<sub>i</sub>) − y<super>T</super>P "
  "(∂V/∂θ<sub>i</sub>) P y], where P = V<super>−1</super> − V<super>−1</super>X(X<super>T</super>V<super>−1</super>X)"
  "<super>−1</super>X<super>T</super>V<super>−1</super>. Fixed effects are handled by projection: with M the projector "
  "onto the orthogonal complement of the covariates (per trait, on the observed rows), P = M (M V M)<super>+</super> M, "
  "so no linear system involving covariate columns has to be solved. The three engines differ only in how they obtain "
  "the trace terms, the products P y, and the log-determinant (chapter 5).")
P("Variance components are kept non-negative and covariance matrices positive semi-definite unless "
  "[[--allow-negative]] is given. A component that reaches zero is fixed at a tiny positive value, as in GCTA.")
H2("Binary traits")
P("A case-control trait is analysed on the observed 0/1 scale. With [[--pop-prevalence K]] the heritability is also "
  "reported on the liability scale using the transformation of Lee et al. (2011), which depends on K and on the "
  "proportion of cases in the sample.")
H2("Missing genotypes")
P("By default missing genotypes are not imputed. The GRM entry of a pair of individuals is the sum over the variants "
  "observed in both, divided by the (weighted) number of such variants; this is the GCTA convention. An exact per-pair "
  "divisor cannot be applied without the N × N matrix, but it is very nearly separable: if q<sub>i</sub> is the "
  "(weighted) call rate of individual i, the number of jointly observed variants is S q<sub>i</sub> q<sub>k</sub> up "
  "to the covariance between the two individuals' missingness patterns. streml therefore scales each individual's "
  "standardised genotypes by 1/q<sub>i</sub> inside every pass and corrects the diagonal exactly. At start-up it "
  "computes the exact divisor for 2,016 random pairs and reports the largest deviation (typically 10<super>−3</super> "
  "or less; a warning is printed above 0.5 %, which happens when missingness is structured by genotyping batch).")
P("[[--missing mean]] instead imputes the allele frequency (a standardised value of zero), and "
  "[[--missing mean-fixdiag]] does so for off-diagonal terms only. In simulations where phenotypes were generated "
  "from complete genotypes and 5 % of the calls were then removed at random, the pairwise convention underestimated "
  "h² by 5–8 % while mean imputation was close to unbiased (table in 8.2). The effect is proportional to the missing "
  "rate and depends on how well missing genotypes are tagged by observed ones; with the ≤ 1 % missingness of quality-"
  "controlled arrays it is about 1 % of h² or less. Analyses from summary statistics always use mean imputation, "
  "because association statistics are computed that way.")

# ================================================================ 5
H1("How the computation works")
H2("Passes instead of a relationship matrix")
P("Everything is built on one operation, called a <i>pass</i>. A pass streams once over the packed genotypes and "
  "computes, for a block of n vectors V (one column per trait, probe or right-hand side):")
BL(["<b>first half</b>: T = Z<super>T</super> V, one row of n numbers per variant;",
    "<b>mixing</b>: every row is multiplied by the variant's weight and by a small matrix that depends only on the "
    "variant's group. This step encodes the model: variance components, the T × T covariance matrices of a "
    "multi-trait model, genotype-by-environment terms, or simply 'keep the groups apart';",
    "<b>second half</b>: Out = Z T′, accumulated over variants."])
P("The result is the product of (a combination of) relationship matrices with all n vectors at once, at a cost of "
  "N × M × n multiply-adds per half. Bilinear forms v<sub>a</sub><super>T</super>K<sub>k</sub>v<sub>b</sub> are sums of "
  "products of rows of T and come for free. Because all vectors share the decoding of the genotypes and the memory "
  "traffic, a pass with 16 vectors costs only about four times as much as a pass with one.")
H2("Genotype storage and kernels")
BL(["<b>Dense variants</b> are stored with 2 bits per genotype, variant by variant. Inside a pass, a block of 256 "
    "variants × 512 individuals is decoded to single-precision values with a SIMD table lookup (the table holds the "
    "four standardised values of each variant, so standardisation costs nothing), then multiplied with the vector "
    "block by AVX-512 or AVX2 fused multiply-add kernels. Partial sums are accumulated in double precision; all "
    "solves and all REML algebra are in double precision.",
    "<b>Rare variants</b> (fewer than 5 % non-reference or missing calls, [[--carrier-threshold]]) are stored as "
    "sorted lists of carriers, 4 bytes per entry. Since every unlisted individual has genotype 0, both halves of a "
    "pass reduce to a constant plus a sum over carriers, so time and memory scale with the number of carriers. On "
    "the test machine the lists are faster than the dense kernels up to about 6 % non-zero calls.",
    "<b>Dosages</b> ([[--keep-dosage]]) use 8 bits per genotype and a 256-entry table per variant.",
    "<b>Out-of-core</b> ([[--out-of-core]]): the filtered, packed genotypes are written once to a cache file; in every "
    "pass each thread reads the pieces it works on with positioned reads, and asks the operating system to read "
    "ahead. Memory then no longer depends on the number of variants. Results are identical to in-memory runs."])
H2("Threads")
P("A pass is one parallel loop over <i>work items</i>: groups of consecutive dense variants (up to 16 blocks of 256) "
  "and pieces of 1,024 carrier lists. A thread takes an item through both halves and the mixing step by itself, "
  "keeping T private. Writes into the shared output are protected by one try-lock per tile of 512 individuals (per "
  "stripe of individuals for carrier lists): a thread that finds a tile busy works on another tile and returns "
  "later, so threads do not wait for each other. Items are sized so that every thread receives many of them, which "
  "keeps the idle time at the end of a pass small. Reading genotype files uses the same idea: every thread reads and "
  "decodes its own run of 32 variants, and only the bookkeeping that fixes the order of variants is serialised.")
P("With waiting threads put to sleep (so that they are not counted as busy), the measured share of busy threads on "
  "4 cores is 97–99 % inside passes and 93–98 % for whole runs of realistic size (table in 7.1). [[--profile]] prints "
  "this breakdown for any run. What remains serial is the parsing of text files, the small dense algebra between "
  "passes, and waiting for storage when the genotype file is not yet in memory.")
H2("The krylov engine (one genetic component)")
P("With a single relationship matrix K, V = G ⊗ K + R ⊗ I, and every REML quantity is a sum over the eigenvalues of "
  "the covariate-projected K. The engine never computes those eigenvalues. It runs a block Lanczos iteration started "
  "from the T trait vectors (with full re-orthogonalisation), and scalar Lanczos iterations started from B random "
  "probe vectors, all sharing the same passes. From these it obtains (i) a small projected matrix whose eigen-"
  "decomposition reproduces the quadratic forms y<super>T</super> f(K) y, and (ii) Gauss quadrature rules for the "
  "traces and for log|V| (stochastic Lanczos quadrature). The restricted likelihood, its gradient and the AI matrix "
  "are then explicit functions of G and R on a <i>reduced model</i> of a few dozen numbers. All REML iterations, "
  "constrained fits and likelihood-ratio tests run on the reduced model without touching the genotypes again.")
P("The Lanczos iteration stops when the estimates from the reduced model no longer change (checked every two steps, "
  "[[--krylov-tol]]). Total cost: about 15–40 passes with T + B vectors; adding traits adds columns, not passes, which "
  "is why eight traits cost only about 1.5 times as much as one. The engine requires one genetic component and the "
  "same individuals and covariates for all traits; [[--engine auto]] falls back to pcg otherwise.")
H2("The pcg engine (any model)")
P("For general models each REML iteration solves linear systems with V by a block conjugate-gradient method: all "
  "right-hand sides advance together and share each pass. The preconditioner is the exact T × T block diagonal of V "
  "per individual. The traces tr(P ∂V/∂θ) are estimated with random probe vectors (Hutchinson's estimator); the same "
  "probes are used in every iteration, which makes the iteration deterministic and smooth. Two measures reduce the "
  "noise: each probe is used once per trait block so that cross-trait traces are 'same vector on both sides' forms, "
  "and the probe weights are calibrated so that the probes reproduce traces that are known exactly (control "
  "variates; about five-fold variance reduction in tests). The AI matrix costs one more block solve per iteration. "
  "Solutions are warm-started from the previous iteration, the solver tolerance is tightened as REML converges, and "
  "starting values come from the moment estimator, so that 2–5 REML iterations are typical. Hutch++ is available "
  "([[--trace-estimator hutchpp]]) but was worse than the default in tests, as expected for a flat spectrum.")
P("Cost grows quickly with the number of traits (roughly T² to T³ vectors per iteration), which is why --fit switches "
  "to pairwise moment estimates beyond [[--max-fit-traits]] traits.")
H2("The dense engine")
P("[[--engine dense]] builds the relationship matrices explicitly (through passes with unit vectors) and computes "
  "exact REML with dense factorizations. It is limited to N ≤ 30,000 and exists as a reference: the unit tests compare "
  "the other engines with it.")
H2("Standard errors and tests")
P("Standard errors come from the inverse AI matrix. For the stochastic engines the Monte-Carlo variance of the "
  "gradient, estimated from the variation between probes, is added, so reported errors include the noise of the "
  "algorithm. Functions such as h² and rG use the delta method. Likelihood-ratio tests refit the constrained model "
  "with the same probes (common random numbers); p-values use the ½χ² mixture when the null value is on the boundary "
  "(a variance of zero, a correlation of ±1). With 15 probes, estimates from different seeds differ by about 0.1 "
  "standard errors; raise [[--probes]] to reduce this.")
H2("Moment estimators and LD score regression")
P("[[--moments]] solves the Haseman-Elston moment equations E[y y<super>T</super>] = Σ σ²<sub>k</sub>K<sub>k</sub> + "
  "σ²<sub>e</sub>I. The traces of products of relationship matrices are estimated with random probes in one or two "
  "passes; all traits and trait pairs are handled together. Standard errors are analytic (normal theory) when all "
  "traits share individuals and covariates and there are at most four components, otherwise from a block jackknife "
  "over variants. The estimator is unbiased but several times less precise than REML, and its standard errors were "
  "15–40 % too small in small simulations.")
P("[[--ldsc]] regresses χ² statistics on LD scores with a free intercept and block-jackknife errors. The LD scores "
  "come from the loaded genotypes; the statistics from the loaded phenotypes or from [[--sumstats]].")
H2("LD scores, weights, strata, principal components, GxE")
BL(["LD scores are sums of bias-adjusted r² within [[--ld-window-kb]], estimated from a random subsample of "
    "individuals ([[--ld-subsample]]).",
    "[[--ld-weights]] solves, window by window, a non-negative least-squares problem asking the weighted LD scores "
    "to be equal. This follows the idea of the LDAK weights; it is not LDAK's algorithm.",
    "[[--strata-ld N]] forms N LD-score quantile bins within each MAF bin (GREML-LDMS).",
    "[[--adjust-pcs K]] computes principal components by randomized subspace iteration (a few passes) and adds them "
    "as covariates.",
    "[[--env FILE]] adds one genotype-by-environment component per factor; the main effect of the environment is "
    "fitted as a fixed effect."])
H2("MPI and GPU")
P("With [[-DENABLE_MPI=ON]] every rank loads a contiguous slice of the variants and runs the same deterministic "
  "driver; only pass outputs are summed across ranks. Start hybrid runs with thread binding disabled, e.g. "
  "[[mpirun --bind-to none -np R streml ... --threads t]]; otherwise all threads of a rank share one core. Tested "
  "with up to 3 ranks on one machine (same estimates as a single process); not available under MPI: dense GRM input "
  "and output, label-based strata, summary statistics. No multi-node run was possible.")
P("With [[-DENABLE_CUDA=ON]] and [[--gpu]] the dense kernels run through cuBLAS. <b>This backend has never been "
  "compiled or run</b> (no CUDA toolkit or GPU was available) and must be considered a draft. The default build does "
  "not contain it.")

# ================================================================ 6
H1("Working with summary statistics")
H2("Writing association statistics")
P("[[--write-sumstats]] performs, for every variant and every selected trait, a linear regression of the trait on the "
  "genotype with the model's covariates projected out of both. It needs two passes (three with missing genotypes) "
  "whatever the number of variants: 300,000 variants × 100,000 individuals took 2.7 s. Missing genotypes are "
  "mean-imputed; N is the number of individuals with an observed genotype. BETA and SE are per allele on the "
  "original trait scale.")
H2("REML from summary statistics and the genotypes of the same individuals")
P("If the genotypes of the GWAS individuals are available, the phenotype file is not needed: the REML likelihood "
  "depends on the phenotype y only through Z<super>T</super>y and y<super>T</super>y. Split y = y<sub>∥</sub> + "
  "y<sub>⊥</sub> into the part inside the span of the genotypes and the rest. Every genetic covariance component "
  "vanishes on y<sub>⊥</sub>, so y<sub>⊥</sub> only meets the residual variance:")
P("y<super>T</super>P y = y<sub>∥</sub><super>T</super>P y<sub>∥</sub> + |y<sub>⊥</sub>|² / σ²<sub>e</sub>.", ParagraphStyle("eq", parent=S_BODY, alignment=TA_CENTER))
P("streml recovers Z<super>T</super>y from the z-scores (a regression t statistic determines the cross-product once "
  "the variant's sum of squares, computed from the genotypes, is known), reconstructs y<sub>∥</sub> as the minimum-"
  "norm solution of Z<super>T</super>y<sub>∥</sub> = Z<super>T</super>y by conjugate gradients on the system "
  "K y<sub>∥</sub> = Z D Z<super>T</super>y / S, and carries |y<sub>⊥</sub>|² = y<super>T</super>y − |y<sub>∥</sub>|² "
  "as an extra term of the likelihood, its gradient and its AI matrix. The reconstructed vector is then analysed by "
  "any engine, with any set of genotype-derived components. The trait is taken to have unit variance, so variance "
  "components are reported on that scale; h² and tests are unaffected.")
P("Measured agreement with the analysis of the phenotypes themselves:")
TAB([["data", "analysis", "from phenotypes", "from summary statistics"],
     ["20,000 × 50,000", "krylov, h²", "0.517845 ± 0.012511", "0.517841 ± 0.012511"],
     ["", "likelihood-ratio statistic", "2351.04", "2351.02"],
     ["12,000 × 4,000 (40 % of y outside the span)", "krylov, h²", "0.405913 ± 0.011651", "0.405905 ± 0.011650"],
     ["", "pcg, h²", "0.412801 ± 0.011547", "0.412796 ± 0.011547"],
     ["", "pcg, 4 strata, total h²", "0.408606", "0.408593"],
     ["", "moments, h²", "0.298123", "0.298122"],
     ["100,000 × 300,000", "krylov, h²", "0.499344 ± 0.005930", "0.499343 ± 0.005930"],
     ["", "likelihood-ratio statistic", "10077.41", "10077.40"]], [50, 42, 39, 39])
P("Requirements and checks:")
BL(["The statistics must come from <b>linear regression</b> (marginal, per variant), with the same covariates that "
    "are given to streml. Statistics from mixed-model association tools are calibrated differently and are not "
    "suitable. Statistics from logistic regression are an approximation.",
    "The genotypes must be those of the GWAS individuals. streml compares the sample sizes and stops if they differ "
    "by more than 5 % (it warns above 0.5 %).",
    "One trait per run. Genetic correlations from summary statistics are not implemented (they need the phenotypic "
    "correlation whenever part of the traits lies outside the span of the genotypes).",
    "The reconstruction needs 40–100 single-vector passes ([[--sumstats-cg-tol]], default 10<super>−4</super>). The "
    "tolerance matters: at 10<super>−2</super> the estimate was off by more than one standard error, at "
    "10<super>−3</super> by 0.02–0.04 standard errors, at 10<super>−4</super> by less than 0.001. For 100,000 × 300,000 "
    "the reconstruction took 97 s and the REML fit 100 s."])
H2("Why REML is refused with a reference panel, and what to use instead")
P("If the genotypes are a different sample, or a subset of the GWAS sample, the construction above is not valid: "
  "the sample LD of a panel with fewer individuals than (effective) variants is too noisy to stand in for the LD of "
  "the GWAS sample inside a likelihood. In a test with a GWAS of 20,000 individuals, forcing the analysis with a "
  "panel of 10,000 or 5,000 of those same individuals drove the estimate to zero (the truth was 0.52). Methods that "
  "do this properly regularise the LD matrix (banding, eigenvalue truncation); streml does not implement them and "
  "therefore refuses.")
P("For a reference panel use [[--ldsc --sumstats FILE]]: LD scores are computed from the loaded genotypes and the "
  "χ² statistics are regressed on them. With the same GWAS, panels of 20,000, 10,000 and 5,000 individuals gave "
  "h² = 0.518, 0.517 and 0.516 (standard error 0.046; REML on the phenotypes: 0.518 ± 0.013). LD score regression is "
  "much less precise than REML but robust to the choice of panel.")

# ================================================================ 7
H1("Performance and resource planning")
P("All numbers in this chapter were measured on one machine: 4 virtual cores of a Xeon with AVX-512, 15 GB of memory, "
  "a shared virtual machine whose timings vary by 15–30 % between runs. Data were simulated with the bundled "
  "simulator. Nothing here was measured on other hardware, and the last section is an extrapolation.")
H2("Measured runs")
TAB([["data (individuals × variants)", "analysis", "wall time", "passes", "peak memory"],
     ["20,000 × 50,000", "krylov, 1 trait", "3.7 s", "19", "0.30 GB"],
     ["", "krylov, 8 traits (72 parameters)", "5.8 s", "21", "0.35 GB"],
     ["", "pcg, 1 / 2 / 4 traits", "8.2 / 20.1 / 81.7 s", "60 / 83 / 110", "0.31–0.52 GB"],
     ["", "pcg, 12 LD × MAF strata", "18.1 s", "97", "0.35 GB"],
     ["", "moments, 8 traits (36 pairs)", "0.9 s", "3", "0.31 GB"],
     ["", "krylov, out-of-core", "3.9 s", "19", "0.08 GB"],
     ["100,000 × 100,000", "krylov, 1 trait", "54.7 s", "29", "2.55 GB"],
     ["", "krylov, 4 / 8 traits", "77.4 / 87.2 s", "33", "2.74 / 2.97 GB"],
     ["", "pcg, 1 trait", "174.9 s", "131", "2.60 GB"],
     ["", "moments", "8.0 s", "3", "2.53 GB"],
     ["100,000 × 300,000, all variants MAF 1–50 %", "krylov, 1 trait", "105 s", "19", "<b>7.17 GB</b>"],
     ["", "krylov, 2 traits", "102 s", "17", "7.23 GB"],
     ["", "krylov, 1 trait, out-of-core", "114 s", "19", "<b>0.48 GB</b>"],
     ["", "association statistics", "7.7 s", "2", "7.11 GB"],
     ["", "REML from summary statistics", "202 s", "66", "7.16 GB"],
     ["50,000 × 400,000, 90 % of variants MAF 0.05–0.5 %", "krylov, 1 trait", "9–11 s", "11", "1.03 GB"],
     ["", "same, all variants stored densely", "47.2 s", "11", "4.83 GB"],
     ["", "same, out-of-core", "10.4 s", "11", "0.19 GB"]], [46, 44, 32, 21, 27])
P("These times include reading the genotype file from the operating system's page cache or from fast storage (see 7.3). "
  "Estimates in the three large data sets: h² = 0.5009 ± 0.0043 (simulated 0.4993), 0.4993 ± 0.0059 (0.5012) with a second "
  "trait at 0.2964 ± 0.0060 (0.3000) and rG = 0.487 ± 0.011 (0.506), and 0.5014 ± 0.0119 (0.4973).")
P("<b>About the 50,000 × 400,000 run.</b> Its short run time is a property of the data, not of 2·10<super>10</super> "
  "genotypes in general: 362,000 of the 400,000 variants have fewer than 5 % carriers and are processed as carrier "
  "lists, so the work is that of about 38,000 common variants plus 10<super>8</super> carrier entries, and the "
  "well-conditioned problem needs only 11 passes. Stored densely the same data take 47 s, and a panel of the same "
  "size made of common variants would take about a minute (compare the 100,000 × 300,000 row, which has 1.5 times as "
  "many genotypes, all common, and takes 105 s).")
H2("Kernel throughput and threads")
P("One product of the relationship matrix with a block of vectors costs 0.012 ns per genotype and vector on 4 cores "
  "with 16 vectors (0.047 ns on one core, i.e. about 85 GFLOPS per core in single precision), and 0.010 ns with 64 "
  "vectors. N = 500,000 behaves like N = 100,000. Carrier lists cost about 0.7–1.0 core-ns per carrier and vector. "
  "A krylov fit of 20,000 × 50,000 takes 14.4, 7.2 and 3.7 s on 1, 2 and 4 threads.")
TAB([["run", "threads busy, whole run", "threads busy inside passes"],
     ["20,000 × 50,000: krylov, 1 trait / 8 traits", "94 % / 93 %", "98 %"],
     ["20,000 × 50,000: pcg, 1 trait / 2 traits / 6 strata", "95 % / 97 % / 95 %", "97 %"],
     ["20,000 × 50,000: LD scores and LD weights", "91 %", "—"],
     ["50,000 × 400,000 rare-variant panel", "92 %", "99 %"],
     ["100,000 × 100,000: krylov, 1 trait / 8 traits", "97 % / 96 %", "98–99 %"],
     ["100,000 × 300,000: krylov, in memory / out-of-core", "98 % / 94 %", "99 % / 97–99 %"]], [80, 45, 45])
P("These shares were measured with OMP_WAIT_POLICY=passive, so that a thread waiting for work sleeps instead of "
  "spinning and is not counted as busy. Before the threading model of section 5.3 the same runs were at 80–84 %.")
H2("Storage speed")
P("Genotype files are read once at start-up, by all threads in parallel. Reading the 7.5 GB .bed of the "
  "100,000 × 300,000 data set took 4.9 s when the file was in the page cache or came from fast storage (1.5 GB/s). "
  "Right after the virtual machine had been restored, when the file had to be fetched at about 55 MB/s, the same "
  "step took 135 s and the whole run 236 s instead of 105 s; during that time the threads wait for the disk and the "
  "reported share of busy threads drops to 44 %. No program can avoid this cost; converting to a smaller format, "
  "or keeping data on local SSD, is the remedy.")
P("With [[--out-of-core]] the packed genotypes are re-read in every pass. This is as fast as the in-memory mode as "
  "long as the cache file fits in the page cache or the storage delivers N × M / 4 bytes in the time of a pass "
  "(for 100,000 × 300,000: 7 GB every 5 s). On slower storage the passes become I/O bound.")
H2("Planning a run")
BL(["<b>Time</b> ≈ passes × vectors × (N × M<sub>dense</sub> × 0.05 core-ns + carrier entries × 1 core-ns). Vectors: "
    "T + 15 for the krylov engine. Passes: 15–40 in most cases; the number falls when there are many more variants "
    "than individuals and rises when N is much larger than the effective number of variants (93 passes for 80,000 "
    "× 20,000).",
    "<b>Memory</b> ≈ N × M<sub>dense</sub> / 4 bytes + 4 bytes per carrier entry + about 0.3 GB per 100,000 individuals "
    "for vectors. With [[--out-of-core]] only the last term remains, plus about 32 MB of read buffer per thread.",
    "The pcg engine needs 3–5 times more passes for one trait and grows steeply with the number of traits."])
H2("Larger data (extrapolated, not measured)")
P("For 500,000 individuals × 1,000,000 common variants, one trait, krylov engine: 5·10<super>11</super> genotypes × 16 "
  "vectors × 0.05 core-ns ≈ 400 core-seconds per pass, hence 3–6 core-hours for 30–50 passes, with 125 GB of memory "
  "or out-of-core. For imputed or sequence data most variants are rare and are stored as carrier lists, so cost grows "
  "with the number of carriers rather than with N × M. These figures assume that the measured per-core throughput "
  "holds on machines with many cores and large memory, which was not tested.")

# ================================================================ 8
H1("Validation and limitations")
H2("Tests")
P("[[ctest]] runs 26 groups of unit tests (958 checks) and 59 integration checks. They cover: the kernels against "
  "naive products for every storage mode; identical results for carrier-list and dense storage, for in-memory and "
  "out-of-core runs, and for different thread counts; the streamed treatment of missing genotypes against the exact "
  "pairwise-complete matrix; each stochastic engine against the exact dense engine (gradients, AI matrices, traces, "
  "estimates, standard errors, likelihood-ratio tests) for 1–3 traits, 1–3 components, missing phenotypes, "
  "trait-specific covariates, GxE, sparse GRM and residual weights; the moment estimator against a dense solution; "
  "association statistics against explicit regressions; REML from summary statistics against REML from phenotypes; "
  "file-format round trips (bed, pgen, bgen); filters; checkpoints; and the command-line table.")
H2("Accuracy against simulated truth")
P("40 replicates per row, N = 2,000–4,000, M = 5,000–12,000 ([[bench/run_accuracy.sh]]). 'sd(z)' is the standard "
  "deviation of (estimate − truth) / reported SE and should be near 1.")
TAB([["scenario", "method", "truth", "mean estimate", "bias ± its SE", "empirical SD", "mean reported SE", "sd(z)"],
     ["correct model, h²", "krylov", "0.500", "0.494", "−0.006 ± 0.005", "0.033", "0.040", "0.84"],
     ["", "pcg", "0.500", "0.494", "−0.006 ± 0.005", "0.033", "0.040", "0.83"],
     ["", "moments", "0.500", "0.493", "−0.007 ± 0.019", "0.117", "0.100", "1.20"],
     ["two traits, rG", "krylov", "0.600", "0.612", "+0.012 ± 0.010", "0.063", "0.058", "1.08"],
     ["rG, 20 % / 30 % missing phenotypes", "pcg", "0.600", "0.607", "+0.007 ± 0.012", "0.074", "0.075", "0.98"],
     ["", "moments", "0.600", "0.568", "−0.032 ± 0.017", "0.107", "0.114", "1.16"],
     ["binary trait, liability h²", "krylov", "0.500", "0.502", "+0.002 ± 0.007", "0.045", "0.049", "0.92"],
     ["LD- and MAF-dependent effects", "one component", "0.499", "0.461", "<b>−0.038 ± 0.006</b>", "0.035", "0.036", "0.95"],
     ["", "12 LD × MAF strata", "0.499", "0.500", "+0.001 ± 0.004", "0.024", "0.032", "0.77"],
     ["", "LD weights, alpha −0.25", "0.499", "0.510", "+0.011 ± 0.003", "0.020", "0.031", "0.66"],
     ["population structure", "no PCs", "0.400", "0.433", "<b>+0.033 ± 0.005</b>", "0.033", "0.041", "0.80"],
     ["", "4 PCs", "0.400", "0.393", "−0.006 ± 0.006", "0.039", "0.043", "0.91"],
     ["GxE variance", "pcg", "0.200", "0.211", "+0.011 ± 0.008", "0.053", "0.060", "0.89"],
     ["rare-variant panel", "krylov", "0.500", "0.505", "+0.005 ± 0.005", "0.032", "0.038", "0.85"],
     ["5 % missing genotypes", "pairwise (default)", "0.500", "0.462", "<b>−0.038 ± 0.005</b>", "0.031", "0.038", "0.80"],
     ["", "mean", "0.500", "0.499", "−0.001 ± 0.005", "0.033", "0.040", "0.82"],
     ["", "mean-fixdiag", "0.500", "0.511", "+0.011 ± 0.006", "0.035", "0.042", "0.82"],
     ["5 % missing, long LD blocks", "pairwise (default)", "0.500", "0.474", "<b>−0.026 ± 0.006</b>", "0.035", "0.039", "0.91"],
     ["", "mean", "0.500", "0.511", "+0.011 ± 0.006", "0.037", "0.041", "0.93"]],
    [34, 25, 12, 17, 27, 18, 21, 12], small=True)
P("REML is unbiased where the model is right and shows the expected biases where it is not (and strata or principal "
  "components remove them). REML standard errors for h² are somewhat conservative in these small simulations; those "
  "for rG are well calibrated. The moment estimator is unbiased but about three times less precise.")
H2("What was not verified, and known limitations")
BL(["<b>No comparison with GCTA or PLINK 2 output.</b> Neither binary could be run in the development environment. "
    "Results were validated against streml's own exact dense engine and against simulated truth. The [[.hsq]] and "
    "GRM layouts follow the published format descriptions, but no file produced by GCTA was read.",
    "<b>PGEN and BGEN readers</b> were tested only on files written by the bundled converter. Compare "
    "[[--write-freq]] output with your usual tool the first time you use them. Not supported: multi-allelic BGEN "
    "variants, compressed .pvar files, BGEN layout 1, sample-major .bed.",
    "<b>GPU backend</b>: never compiled. <b>MPI</b>: one machine only. <b>Scale</b>: nothing beyond "
    "100,000 × 300,000 was run.",
    "<b>Summary statistics</b>: REML requires the genotypes of the GWAS individuals and linear-regression statistics "
    "with the same covariates; one trait; plain-text input. With a reference panel only LD score regression is "
    "offered.",
    "<b>Missing genotypes</b>: the streamed pairwise normalisation is exact only up to the covariance of missingness "
    "between individuals (reported at start-up) and is not suitable for batch-structured missingness. The pairwise "
    "convention itself attenuates h² when missing genotypes are poorly tagged (8.2).",
    "<b>Monte-Carlo error</b>: estimates of the stochastic engines depend on the seed at the level of about 0.1 "
    "standard errors with the default 15 probes; this is included in the reported standard errors. Stochastic "
    "log-likelihoods are suitable for clear signals, not for borderline p-values. Results are reproducible for a "
    "given seed, thread count and build, but not bit-for-bit across thread counts.",
    "<b>Moment estimator</b>: standard errors are approximate (too small by 15–40 % in small simulations).",
    "<b>LD weights and LD scores</b> are simplified re-implementations of published ideas, not replicas of LDAK or "
    "LDSC.",
    "<b>Not implemented</b>: prediction of random effects (BLUP), fixed-effect estimates, dominance and "
    "X-chromosome models, building a sparse GRM from genotypes, a jackknife for REML, genetic correlations from "
    "summary statistics, regularised reference-panel likelihoods."])

# ================================================================ 9
H1("Option reference")
P("Generated from the binary ([[streml --list-flags]]). Options start with two dashes; values follow separated by "
  "spaces. A switch takes no value.")
cats = []
for f in flags:
    if f[0] not in cats:
        cats.append(f[0])
for cat in cats:
    H2(cat)
    rows = [["option", "default", "description"]]
    for f in flags:
        if f[0] != cat:
            continue
        name = f[1] + ((" " + f[2]) if f[2] else "")
        rows.append([name.replace("<", "&lt;"), f[3].replace("<", "&lt;") if f[3] else "—", f[4].replace("&", "&amp;").replace("<", "&lt;")])
    TAB(rows, [52, 24, 94], mono_cols=(0,))

# ================================================================ 10
H1("Option names of GCTA and PLINK")
P("streml uses its own option names. The names below are not accepted; giving one of them stops the run with a "
  "message that names the replacement. (Generated from [[streml --list-renamed]].)")
half = (len(renamed) + 1) // 2
rows = [["GCTA / PLINK / earlier streml", "streml", "GCTA / PLINK / earlier streml", "streml"]]
for i in range(half):
    a = renamed[i]
    b = renamed[i + half] if i + half < len(renamed) else ["", ""]
    rows.append([a[0], a[1], b[0], b[1]])
TAB(rows, [44, 41, 44, 41], mono_cols=(0, 1, 2, 3))

# ================================================================ 11
H1("Many traits, exact REML and LD matrices (versions 0.11 and 0.12)")
P("This chapter describes what was added after version 0.10. The numbers in it were measured on a different machine "
  "from those of chapters 7 and 8: an 8-core desktop (Intel Core i7-14700T, 16 GB, Windows 11) with real array "
  "genotypes of 100,706 individuals and 295,631 variants, traits simulated on them with [[--simulate]].")
H2("Every heritability and every genetic correlation in one run")
P("With more than 8 traits, or with [[--pairwise]], [[--fit]] writes two tables: [[OUT.h2.tsv]] with one row per trait "
  "and [[OUT.rg.tsv]] with one row per pair of traits. The model needs one genetic component and the same covariates "
  "for all traits.")
P("One block-Lanczos recursion on the relationship matrix starts from all trait vectors, with 15 random probe vectors "
  "alongside for the log-determinant. It reduces the matrix to a band matrix. The eigenvalues of that matrix and the "
  "coordinates of the traits in its eigenvectors turn the REML likelihood of any one trait or pair of traits into a "
  "sum over a few hundred nodes. Each trait and each pair is then fitted by AI-REML on that sum, with its own "
  "standard errors and likelihood-ratio test, without another pass over the genotypes. A bivariate fit takes about "
  "2 ms.")
H2("Exact mode")
P("[[--exact]] runs the recursion until the basis spans the whole space. The band matrix then holds the full spectrum "
  "of the relationship matrix, no probes are needed and the fits are exact REML. The work equals that of building "
  "the relationship matrix, so this suits up to about 30,000 individuals. streml switches to it by itself when there "
  "is more than one trait per eight individuals.")
H2("Missing phenotypes")
P("Nobody is dropped for a missing value. Up to 30,000 individuals, streml analyses everyone with at least one trait "
  "and gives every missing value its own indicator covariate, which is the REML likelihood of the observed values "
  "alone. A heritability rests on everyone with the trait and a genetic correlation on every observation of the two "
  "traits, the model GCTA fits with NA phenotypes. One likelihood evaluation of a pair costs the square of the number "
  "of missing values of its two traits times the number of individuals.")
P("[[--by-pattern]] makes one run per set of individuals and one per pair of sets on the people in both. It is the "
  "faster choice when whole groups of traits are missing in the same people, and the only route above 30,000 "
  "individuals. [[--complete-cases]] keeps only the individuals with every trait.")
H2("A region from z-scores and its LD matrix")
P("[[--write-ld-matrix]] stores the in-sample LD matrix of the loaded variants, and [[--ld-matrix]] with [[--sumstats]] "
  "fits the REML model of the region from that matrix and the z-scores, without genotypes. The fit takes the full "
  "spectrum of the LD matrix, so it equals REML from the genotypes with [[--missing mean]]. The LD must come from the "
  "GWAS individuals themselves; the limit is 30,000 variants.")
H2("Measured")
TAB([["analysis", "individuals", "traits", "wall time", "peak memory"],
     ["every h2 and rg (4,950 pairs)", "3,977", "100", "27 s", "0.48 GB"],
     ["the same with [[--exact]]", "3,977", "100", "57 s", "0.57 GB"],
     ["the same with 1 % of the values missing", "3,977", "100", "2.6 min", "0.62 GB"],
     ["the same with 3 % of the values missing", "3,977", "100", "about 9 min", "0.69 GB"],
     ["every h2 and rg (499,500 pairs)", "3,977", "1,000", "4.8 min", "1.3 GB"],
     ["every h2 and rg, [[--out-of-core]]", "100,706", "100", "13 to 15 min", "1.7 GB"],
     ["one trait, [[--out-of-core]]", "100,706", "1", "2.9 min", "0.44 GB"],
     ["chromosome 22 from z-scores and LD matrix", "LD of 100,706", "1", "8 to 15 s", "0.31 GB"]], [70, 28, 16, 28, 28])
H2("Agreement with GCTA and HEELS")
P("GCTA and streml on the same 3,977 individuals; the last three rows have 1 % of the values missing.")
TAB([["quantity", "GCTA", "streml (exact)"],
     ["h2, trait 4", "0.332974 ± 0.119586", "0.332974 ± 0.119583"],
     ["rg, traits 5 and 6", "−0.136182 ± 0.165227", "−0.136186 ± 0.165227"],
     ["h2, trait 4, missing values", "0.350453 ± 0.121565", "0.350452 ± 0.121564"],
     ["rg, traits 5 and 6, missing values", "−0.101766 ± 0.169117", "−0.101771 ± 0.169117"],
     ["rg, traits 20 and 33, missing values", "0.216164 ± 0.425056", "0.216191 ± 0.425076"]], [70, 50, 50])
P("HEELS and streml on the same z-scores and in-sample LD matrix (chromosome 22, 5,734 variants, 100,706 individuals, "
  "true heritability 0.05). HEELS ran with its exact LD route and the settings of its demo.")
TAB([["", "HEELS", "streml [[--ld-matrix]]"],
     ["h2", "0.052312 ± 0.002135", "0.051857 ± 0.002135"],
     ["run time", "about 24 min: 20 iterations at 72 s each on a quiet machine (the full run took 37.6 min while the machine was shared)", "8.3 s"]], [40, 65, 65])
P("The standard errors agree because both use the REML information. HEELS stopped 0.2 standard errors above the REML "
  "maximum: its steps were still shrinking the genetic variance by about 20 % each when they fell under its tolerance.")

# ================================================================ 12
H1("References")
P("Methods implemented or used as the basis of an implementation:")
BL(["Yang J. et al. (2010) Nature Genetics 42:565; Yang J. et al. (2011) Am. J. Hum. Genet. 88:76 — GREML, GCTA.",
    "Gilmour A., Thompson R., Cullis B. (1995) Biometrics 51:1440 — average-information REML.",
    "Lee S.H. et al. (2011) Am. J. Hum. Genet. 88:294 — liability scale; Lee S.H. et al. (2012) Bioinformatics 28:2540 — bivariate GREML.",
    "Yang J. et al. (2015) Nature Genetics 47:1114; Evans L. et al. (2018) Nature Genetics 50:737 — GREML-LDMS.",
    "Speed D. et al. (2012) Am. J. Hum. Genet. 91:1011; Speed D. et al. (2017) Nature Genetics 49:986 — LD weights, alpha model.",
    "Loh P.-R. et al. (2015) Nature Genetics 47:1385 — stochastic REML with conjugate gradients (BOLT-REML).",
    "Border R., Becker S. (2019) BMC Bioinformatics 20:411 — stochastic Lanczos REML.",
    "Ubaru S., Chen J., Saad Y. (2017) SIAM J. Matrix Anal. Appl. 38:1075 — stochastic Lanczos quadrature.",
    "Hutchinson M. (1990) Commun. Stat. Simul. Comput. 19:433; Meyer R. et al. (2021) SOSA — trace estimation, Hutch++.",
    "Halko N., Martinsson P.-G., Tropp J. (2011) SIAM Review 53:217 — randomized PCA.",
    "Haseman J., Elston R. (1972) Behav. Genet. 2:3; Wu Y., Sankararaman S. (2018) Bioinformatics 34:i187; "
    "Pazokitoroudi A. et al. (2020) Nature Communications 11:4020 — moment estimators.",
    "Bulik-Sullivan B. et al. (2015) Nature Genetics 47:291 — LD score regression.",
    "Hayes J., Hill W. (1981) Biometrics 37:483 — bending of covariance matrices.",
    "PLINK 2 .pgen and BGEN v1.2/v1.3 format specifications."])

doc = Doc(OUT)
doc.multiBuild(story)
print("wrote %s (%d flags, %d renamed options)" % (OUT, len(flags), len(renamed)))
