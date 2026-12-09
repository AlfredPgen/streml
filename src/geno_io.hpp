// streml - genotype file readers (PLINK1 .bed, PLINK2 .pgen, BGEN v1.2/v1.3) and the streaming loader
#pragma once
#include "geno.hpp"
#include <memory>
#include <unordered_set>

namespace streml {

struct VariantRec {
  std::string chr, id, a1, a2;  // a1 = counted allele
  uint32_t pos = 0;
};

struct RawBlock {
  std::vector<size_t> vidx;      // file-order variant indices in this block
  std::vector<uint8_t> data;     // concatenated raw records
  std::vector<size_t> off;       // record offsets into data (size vidx.size()+1)
  std::vector<long> base;        // pgen: index of the LD-base record in xoff (or -1)
  std::vector<uint8_t> xdata;    // pgen: extra records (LD bases)
  std::vector<size_t> xoff;
  std::vector<uint8_t> xtype;
};
struct DecodeScratch {
  std::vector<uint8_t> codes, buf;
  std::vector<float> dos;
  std::vector<uint32_t> ids;
  std::vector<uint8_t> vals;
};

class GenoReader {
 public:
  virtual ~GenoReader() {}
  std::string kind, path;
  std::vector<SampleId> samples;
  std::vector<VariantRec> variants;
  bool has_dosage = false;
  // Sequential I/O for a block of variants (ascending file order). Called from the read-ahead thread.
  virtual void read_raw(const std::vector<size_t>& vidx, RawBlock& rb) = 0;
  // Decode variant k of the block for all file samples: codes[i] in {0,1,2,3=missing} (count of a1).
  // If dosage != nullptr and the record carries dosages/probabilities: dosage[i] in [0,2] or NaN, *info = IMPUTE info.
  // Returns false if the variant cannot be used (e.g. multi-allelic BGEN record).
  virtual bool decode(const RawBlock& rb, size_t k, uint8_t* codes, float* dosage, float* info, DecodeScratch& sc) const = 0;
  // Optional fast path: directly produce the packed internal 2-bit record for all samples (in file order).
  virtual bool decode_packed(const RawBlock& rb, size_t k, uint8_t* packed, size_t nbytes) const { return false; }
};

std::unique_ptr<GenoReader> open_bed(const std::string& prefix);
std::unique_ptr<GenoReader> open_pgen(const std::string& prefix, bool bim_fam);
std::unique_ptr<GenoReader> open_bgen(const std::string& bgen_path, const std::string& sample_path);

struct GenoFilter {
  double min_maf = 0, max_maf = 0.5, min_mac = 0, max_miss = 1.0, min_info = 0;
  bool has_extract = false;
  std::unordered_set<std::string> extract, exclude;
  std::string chr;        // empty = all
  bool autosome = false;
  int autosome_num = 22;
};
struct LoadOptions {
  GenoFilter filter;
  bool keep_dosage = false;        // store 8-bit dosages (BGEN / PGEN dosage) instead of 2-bit hard calls
  double hard_call_threshold = 0.5;  // |dosage - round(dosage)| above this => missing (0.5 = always call)
  double sparse_threshold = 0.05;      // variants with fewer non-zero (carrier or missing) calls than this fraction
                                       // of the sample are stored as carrier lists; 0 disables. Measured break-even
                                       // against the dense kernels (time and memory) is at about 6%.
  bool on_disk = false;
  std::string cache_path;
  size_t block_vars = 1024;
};
// keep: ascending file-sample indices to retain (identical sample order required across readers).
void load_genotypes(std::vector<std::unique_ptr<GenoReader>>& readers, const std::vector<uint32_t>& keep,
                    const LoadOptions& opt, GenoData& out);

// text helpers shared with tools
void read_fam(const std::string& path, std::vector<SampleId>& s);
void read_bim(const std::string& path, std::vector<VariantRec>& v);
void read_list(const std::string& path, std::unordered_set<std::string>& s);  // first token per line

}  // namespace streml
