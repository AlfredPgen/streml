// streml - streaming randomized PCA of the (pooled) GRM
#pragma once
#include "engine.hpp"

namespace streml {

struct PcaResult {
  int k = 0;
  std::vector<double> U;  // N x k column-major, orthonormal
  VecD evals;
};
// Randomized subspace iteration (Halko et al.): (2 + power_iters) streaming passes with k + oversample vectors.
void randomized_pca(GenoData& g, Engine& eng, int k, int oversample, int power_iters, uint64_t seed, PcaResult& res);
void write_pca(const std::string& prefix, const GenoData& g, const PcaResult& res);

}  // namespace streml
