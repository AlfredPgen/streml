// streml - utilities: logging, timing, RNG, aligned buffers, MPI wrappers
#pragma once
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <string>
#include <vector>
#include <stdexcept>
#include "port.hpp"

// MinGW checks printf formats against the old Microsoft rules unless told that the C99 ones apply
#if defined(__MINGW32__) && !defined(__clang__)
#define STREML_PRINTF(a, b) __attribute__((format(gnu_printf, a, b)))
#else
#define STREML_PRINTF(a, b) __attribute__((format(printf, a, b)))
#endif

namespace streml {

typedef std::vector<double> VecD;

struct Error : std::runtime_error {
  using std::runtime_error::runtime_error;
};
[[noreturn]] void fail(const char* fmt, ...) STREML_PRINTF(1, 2);
std::string strprintf(const char* fmt, ...) STREML_PRINTF(1, 2);

struct Logger {
  FILE* fp = nullptr;
  bool quiet = false;
  bool is_root = true;
  void open(const std::string& path, bool append);
  void info(const char* fmt, ...) STREML_PRINTF(2, 3);
  void warn(const char* fmt, ...) STREML_PRINTF(2, 3);
  void close();
};
extern Logger LOG;

double wall_time();
double cpu_time();  // user + system CPU seconds of the whole process (all threads)
// Coarse accounting of where time goes (reported by --profile): top-level phases must not overlap. For every phase the
// report splits wall and CPU time into "inside genotype passes" (reported by the engine through pass_clock) and the rest,
// which is where serial sections would show up as idle threads.
struct PassClock { double wall = 0, cpu = 0; };
extern PassClock pass_clock;
struct Phase {
  explicit Phase(const char* name);
  ~Phase() { stop(); }
  void stop();
 private:
  const char* name_;
  double w0_, c0_, pw0_, pc0_;
  bool on_;
};
void phase_report(int nthreads, double total_wall, double total_cpu);
size_t peak_rss_bytes();
size_t current_rss_bytes();
std::string fmt_bytes(double b);

// Text file that is gzip-compressed when its name ends in .gz (builds without zlib cannot write those: see gz_output()).
bool gz_output();
struct TextOut {
  TextOut() {}
  TextOut(const TextOut&) = delete;
  TextOut& operator=(const TextOut&) = delete;
  ~TextOut() { close(); }
  bool open(const std::string& path);
  void printf(const char* fmt, ...) STREML_PRINTF(2, 3);
  void close();

 private:
  FILE* fp_ = nullptr;
  void* gz_ = nullptr;
};

void split_ws(const std::string& line, std::vector<std::string>& out);
bool file_exists(const std::string& p);
size_t file_size(const std::string& p);
bool parse_double(const std::string& s, double& v);  // false for NA / non-numeric

// 64-byte aligned POD buffer
template <class T>
struct ABuf {
  T* p = nullptr;
  size_t n = 0;
  ABuf() {}
  explicit ABuf(size_t n_) { resize(n_); }
  ABuf(const ABuf&) = delete;
  ABuf& operator=(const ABuf&) = delete;
  ABuf(ABuf&& o) noexcept : p(o.p), n(o.n) { o.p = nullptr; o.n = 0; }
  ABuf& operator=(ABuf&& o) noexcept {
    if (this != &o) { port::free64(p); p = o.p; n = o.n; o.p = nullptr; o.n = 0; }
    return *this;
  }
  ~ABuf() { port::free64(p); }
  void resize(size_t n_) {  // contents are zeroed
    port::free64(p); p = nullptr; n = n_;
    if (!n) return;
    size_t bytes = ((n * sizeof(T) + 63) / 64) * 64;
    p = (T*)port::alloc64(bytes);
    if (!p) fail("out of memory allocating %s", fmt_bytes((double)bytes).c_str());
    memset((void*)p, 0, bytes);
  }
  void alloc_noinit(size_t n_) {  // contents are NOT initialised (for buffers that are fully overwritten)
    port::free64(p); p = nullptr; n = n_;
    if (!n) return;
    size_t bytes = ((n * sizeof(T) + 63) / 64) * 64;
    p = (T*)port::alloc64(bytes);
    if (!p) fail("out of memory allocating %s", fmt_bytes((double)bytes).c_str());
  }
  void zero() { if (n) memset((void*)p, 0, n * sizeof(T)); }
  T& operator[](size_t i) { return p[i]; }
  const T& operator[](size_t i) const { return p[i]; }
  T* data() { return p; }
  const T* data() const { return p; }
  size_t size() const { return n; }
};

// ---- random numbers ----
inline uint64_t mix64(uint64_t z) {
  z += 0x9E3779B97F4A7C15ULL;
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
  return z ^ (z >> 31);
}
inline uint64_t hash3(uint64_t seed, uint64_t stream, uint64_t i) {
  return mix64(mix64(mix64(seed) ^ (stream * 0xD6E8FEB86659FD93ULL)) ^ (i * 0xCA5A826395121157ULL));
}
struct Xoshiro {
  uint64_t s[4];
  explicit Xoshiro(uint64_t seed = 1) { reseed(seed); }
  void reseed(uint64_t seed) { for (int i = 0; i < 4; i++) { seed = mix64(seed + i); s[i] = seed; } }
  static inline uint64_t rotl(uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }
  inline uint64_t next() {
    uint64_t r = rotl(s[1] * 5, 7) * 9, t = s[1] << 17;
    s[2] ^= s[0]; s[3] ^= s[1]; s[1] ^= s[2]; s[0] ^= s[3]; s[2] ^= t; s[3] = rotl(s[3], 45);
    return r;
  }
  inline double uniform() { return (double)(next() >> 11) * (1.0 / 9007199254740992.0); }
  double normal();
  double gamma(double shape);
  double beta(double a, double b);
};
// deterministic fills that do not depend on thread count or MPI rank
void fill_rademacher(double* v, size_t n, uint64_t seed, uint64_t stream);
void fill_normal(double* v, size_t n, uint64_t seed, uint64_t stream);

// ---- MPI wrappers (no-ops without ENABLE_MPI) ----
namespace par {
void init(int* argc, char*** argv);
void finalize();
bool enabled();
int rank();
int size();
void sum(double* x, size_t n);          // in-place Allreduce(SUM)
void sum_u64(uint64_t* x, size_t n);
void gather(std::vector<double>& v);    // concatenate rank-local vectors in rank order (result on all ranks)
void abort_all();
}  // namespace par

}  // namespace streml
