// streml - packed genotype store (RAM or out-of-core), variant metadata, sequential block streaming
#pragma once
#include "util.hpp"
#include <future>

namespace streml {

struct SampleId {
  std::string fid, iid;
};

// Rare variants are stored as sorted carrier lists: entry = (code << 30) | sample, code in {1,2,3(missing)};
// every sample not listed has code 0. Chunks of SCH variants; kept in RAM or streamed from a second cache file.
struct SparseChunk {
  std::vector<uint32_t> off;  // nvar + 1 offsets into ent
  std::vector<uint32_t> ent;
  size_t nvar() const { return off.empty() ? 0 : off.size() - 1; }
};

// Variant-major packed genotypes. 2-bit mode: codes 0/1/2 = count of the counted allele, 3 = missing;
// sample i lives in byte i/4, bits 2*(i%4).  8-bit dosage mode: code c in [0,254] = dosage c/127, 255 = missing.
// Rows are padded to a multiple of 64 samples with "missing" so SIMD kernels never need remainder loops.
struct GenoStore {
  static constexpr size_t KB = 256;   // kernel block (dense variants); slabs are multiples of KB
  static constexpr size_t SCH = 8192; // sparse variants per chunk
  size_t N = 0, Npad = 0, M = 0, bpv = 0;  // M = number of DENSE variants
  // sparse part
  size_t Ms = 0;
  uint64_t n_ent = 0;
  std::vector<SparseChunk> sch;           // RAM: all chunks; disk: only the chunk currently being filled
  std::vector<uint64_t> sch_pos, sch_ne;  // disk index
  std::vector<uint32_t> sch_nv;
  std::string spath;
  int sfd = -1;
  FILE* swfp = nullptr;
  uint64_t swpos = 0;
  bool dosage8 = false, on_disk = false, keep_file = false;
  size_t slab_vars = 0;
  std::vector<ABuf<uint8_t>> slabs;
  std::string path;
  int fd = -1;
  // Direct mode (out-of-core, PLINK .bed input with every sample kept): dense rows are not copied into a cache file but
  // read from the .bed itself and translated to the internal codes on the way in.
  bool direct = false;
  size_t dbpv = 0;
  static constexpr size_t DH = 8;  // handles per .bed file, so that several threads can read at the same time
  std::vector<int> dfd;
  std::vector<uint8_t> dfile;
  std::vector<uint64_t> dpos;

  GenoStore() {}
  GenoStore(const GenoStore&) = delete;
  GenoStore& operator=(const GenoStore&) = delete;
  ~GenoStore();
  void init(size_t N_, bool dosage8_, bool on_disk_, const std::string& path_);
  // switches an out-of-core store to direct mode; beds = the .bed files the dense rows will come from
  void init_direct(const std::vector<std::string>& beds);
  void set_row_source(size_t j, int file, uint64_t pos) { dfile[j] = (uint8_t)file; dpos[j] = pos; }
  void append(const uint8_t* rec);  // bpv bytes (dense variant)
  // Makes room for 'count' more dense variants and returns the index of the first (call from one thread at a time);
  // the rows are then filled with write_row(), which may be called from several threads at once.
  size_t reserve_dense(size_t count);
  void write_row(size_t j, const uint8_t* rec);
  uint8_t* ram_ptr_mut(size_t j) { return slabs[j / slab_vars].p + (j % slab_vars) * bpv; }
  void append_sparse(const uint32_t* ent, size_t n);  // entries sorted by sample
  void finalize();
  size_t n_chunks() const { return on_disk ? sch_nv.size() : sch.size(); }
  // returns the chunk (RAM: direct pointer; disk: loaded into tmp)
  const SparseChunk* chunk(size_t c, SparseChunk& tmp) const;
  // out-of-core: loads only the carrier lists [a, b) of chunk c into tmp (offsets rebased to 0); thread-safe
  void chunk_part(size_t c, size_t a, size_t b, SparseChunk& tmp) const;
  size_t sparse_bytes() const { return (size_t)n_ent * 4 + Ms * 4; }
  const uint8_t* ram_ptr(size_t j) const { return slabs[j / slab_vars].p + (j % slab_vars) * bpv; }
  void read_variants(size_t j0, size_t m, uint8_t* buf) const;  // thread-safe (pread)
  void advise(size_t j0, size_t m) const;  // out-of-core: asks the OS to start reading dense rows [j0, j0+m)
  size_t bytes() const { return M * bpv + sparse_bytes(); }

 private:
  void flush_sparse_chunk();
};

// Sequential access to sparse chunks [c0, c1) with read-ahead in out-of-core mode.
class SparseStream {
 public:
  SparseStream(const GenoStore& st, size_t c0, size_t c1);
  ~SparseStream();
  const SparseChunk* next(size_t& c);

 private:
  const GenoStore& st_;
  size_t cur_, end_;
  SparseChunk buf_[2];
  int which_ = 0;
  std::future<void> fut_;
  size_t pre_c_ = 0;
  void launch();
};

// carriers / missing entries of a packed 2-bit record (samples < N only)
void extract_entries(const uint8_t* packed, size_t N, std::vector<uint32_t>& ent);

// Sequential access to variants [j0, j1) in contiguous pieces. RAM: zero-copy slab pointers.
// Disk: double-buffered - a background task reads the next piece while the caller processes the current one.
class BlockStream {
 public:
  BlockStream(const GenoStore& st, size_t j0, size_t j1, size_t io_vars = 4096);
  ~BlockStream();
  bool next(const uint8_t*& base, size_t& j0, size_t& m);

 private:
  const GenoStore& st_;
  size_t cur_, end_, io_vars_;
  std::vector<uint8_t> buf_[2];
  int which_ = 0;
  std::future<void> fut_;
  size_t pre_j0_ = 0, pre_m_ = 0;
  void launch();
};

struct GenoData {
  GenoStore store;
  size_t N = 0;
  std::vector<SampleId> samples;
  // per (rank-local) variant
  std::vector<std::string> chr, id, a1, a2;
  std::vector<uint32_t> pos;
  std::vector<float> freq, info, miss;  // freq = frequency of counted allele
  std::vector<float> mu, scale;         // standardisation: z = (g - mu) * scale, missing -> 0
  std::vector<double> weight;           // d_j (un-normalised contribution weight of standardised variant)
  std::vector<double> ldscore;
  std::vector<int32_t> group, jk;
  int n_groups = 1, n_jk = 0;
  std::vector<double> S;                // per-group sum of weights (global over MPI ranks)
  std::vector<uint64_t> Mk;             // per-group variant count (global)
  std::vector<std::string> group_names;
  uint64_t M_global = 0;
  std::vector<std::pair<size_t, size_t>> jk_range;  // local [lo,hi) of each jackknife block
  // storage location of every variant (dense slab row or sparse list); both index maps are increasing
  std::vector<uint8_t> vsparse;
  std::vector<uint32_t> vloc, dense_gidx, sparse_gidx;
  // Missing genotypes are NOT mean-imputed: each individual's standardised genotypes are scaled by the inverse of
  // its (weighted) call rate, sscale[i], and the diagonal is corrected so that K_ii = sum_j d_j z_ij^2 / m_i, i.e. the
  // GRM is normalised per pair by the variants observed in both individuals (see Engine::prepare_missing).
  // miss_model: 0 = pairwise-complete normalisation (default, GCTA convention);
  //             1 = mean imputation (missing standardised genotypes are 0; diagonal shrinks with the call rate);
  //             2 = mean imputation for the off-diagonals but with the exact per-individual diagonal
  int miss_model = 0;
  bool miss_ready = false, has_missing = false;
  std::vector<float> sscale;                       // N
  std::vector<std::vector<double>> diagn, dcorr;   // per group: exact diagonal of K_k, diagonal correction delta_k

  size_t M() const { return vloc.size(); }
  // appends the genotype data of one variant (callers push the per-variant metadata themselves)
  void add_variant(const uint8_t* packed, bool as_sparse);
  void note_dense(size_t dense_idx);  // bookkeeping for a dense row that was written through reserve_dense()
  void add_variant_sparse(const uint32_t* ent, size_t n);
  double maf(size_t j) const { double f = freq[j]; return f < 0.5 ? f : 1 - f; }
  // value tables per genotype code. mode 0: standardised genotype (missing -> 0); 1: its square; 2: missing indicator
  void lut4(size_t j, float* lut, int mode = 0) const {
    if (mode == 2) { lut[0] = lut[1] = lut[2] = 0.f; lut[3] = 1.f; return; }
    float m = mu[j], s = scale[j];
    lut[0] = (0.f - m) * s; lut[1] = (1.f - m) * s; lut[2] = (2.f - m) * s; lut[3] = 0.f;
    if (mode == 1) for (int k = 0; k < 4; k++) lut[k] *= lut[k];
  }
  void lut256(size_t j, float* lut, int mode = 0) const {
    if (mode == 2) { for (int c = 0; c < 255; c++) lut[c] = 0.f; lut[255] = 1.f; return; }
    float m = mu[j], s = scale[j];
    for (int c = 0; c < 255; c++) { float v = ((float)c * (2.0f / 254.0f) - m) * s; lut[c] = mode == 1 ? v * v : v; }
    lut[255] = 0.f;
  }
  void set_single_group();
  void finalize_groups();                 // computes S, Mk (MPI-reduced); requires group/weight filled
  void make_jackknife_blocks(int n_blocks);  // contiguous blocks of (global) variants
  // Random access: standardised genotypes of variant j for the samples idx[0..n) (missing -> 0; returns the number
  // of missing entries). 'where' maps sample -> position in idx (or -1) and is needed for sparse variants.
  struct Fetch {
    std::vector<uint8_t> rec;
    SparseChunk tmp;
    size_t chunk_id = (size_t)-1;
    const SparseChunk* ch = nullptr;
  };
  size_t fetch_subset(size_t j, const uint32_t* idx, size_t n, const int32_t* where, float* out, Fetch& f) const;
  // genotype codes (0,1,2,3=missing; dosage mode: 0..254, 255) of variant j for the samples idx[0..n)
  void fetch_codes(size_t j, const uint32_t* idx, size_t n, const int32_t* where, uint8_t* out, Fetch& f) const;
};

}  // namespace streml
