// streml - phenotype / covariate text tables, design matrices, per-trait projections
#pragma once
#include "linalg.hpp"
#include "geno.hpp"
#include <unordered_map>

namespace streml {

inline std::string id_key(const std::string& fid, const std::string& iid) { return fid + "\t" + iid; }
inline std::string id_key(const SampleId& s) { return id_key(s.fid, s.iid); }

// Whitespace-delimited table keyed by (FID, IID); GCTA convention: no header line (a header starting with
// FID / #FID / #IID is tolerated and used for column names).
struct IdTable {
  std::vector<std::string> colnames;                 // names of value columns (may be empty)
  std::vector<SampleId> ids;
  std::vector<std::vector<std::string>> rows;        // value columns per row
  std::unordered_map<std::string, size_t> index;
  size_t ncol = 0;
  bool load(const std::string& path, size_t min_value_cols);
  long find(const SampleId& s) const { auto it = index.find(id_key(s)); return it == index.end() ? -1 : (long)it->second; }
};

// Per-trait fixed-effect projection M_t = I - Q_t Q_t^T on the observed rows of trait t.
struct Projector {
  size_t N = 0;
  int T = 0;
  std::vector<int> rank;                      // c_t
  std::vector<std::vector<double>> Q;         // per trait: N x c_t column-major, zero outside the trait mask
  std::vector<double> logdet_xtx;             // log|X_t' X_t| on observed rows
  const std::vector<std::vector<uint8_t>>* mask = nullptr;
  // x: one stacked vector (N x T column-major). Applies mask then projection.
  void apply(double* x) const;
  void apply_trait(int t, double* x) const;   // single column of trait t
  // builds Q_t from design columns X (N x c column-major, common) restricted to mask_t
  void build(size_t N_, const std::vector<std::vector<uint8_t>>& masks, const std::vector<std::vector<double>>& X_per_trait,
             const std::vector<int>& ncol_per_trait);
};

}  // namespace streml
