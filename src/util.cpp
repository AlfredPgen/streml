#include "util.hpp"
#include <cstdarg>
#include <chrono>
#include <fstream>
#ifdef STREML_MPI
#include <mpi.h>
#endif
#ifdef STREML_ZLIB
#include <zlib.h>
#endif

namespace streml {

Logger LOG;

static std::string vstrprintf(const char* fmt, va_list ap) {
  va_list ap2;
  va_copy(ap2, ap);
  int n = vsnprintf(nullptr, 0, fmt, ap2);
  va_end(ap2);
  std::string s((size_t)(n > 0 ? n : 0), '\0');
  if (n > 0) vsnprintf(&s[0], (size_t)n + 1, fmt, ap);
  return s;
}
std::string strprintf(const char* fmt, ...) {
  va_list ap; va_start(ap, fmt);
  std::string s = vstrprintf(fmt, ap);
  va_end(ap);
  return s;
}
void fail(const char* fmt, ...) {
  va_list ap; va_start(ap, fmt);
  std::string s = vstrprintf(fmt, ap);
  va_end(ap);
  throw Error(s);
}
void Logger::open(const std::string& path, bool append) {
  if (!is_root) return;
  fp = fopen(path.c_str(), append ? "a" : "w");
  if (!fp) fprintf(stderr, "Warning: cannot open log file %s\n", path.c_str());
}
void Logger::close() { if (fp) fclose(fp); fp = nullptr; }
void Logger::info(const char* fmt, ...) {
  if (!is_root) return;
  va_list ap; va_start(ap, fmt);
  std::string s = vstrprintf(fmt, ap);
  va_end(ap);
  if (!quiet) { fputs(s.c_str(), stdout); fputc('\n', stdout); fflush(stdout); }
  if (fp) { fputs(s.c_str(), fp); fputc('\n', fp); fflush(fp); }
}
void Logger::warn(const char* fmt, ...) {
  if (!is_root) return;
  va_list ap; va_start(ap, fmt);
  std::string s = "Warning: " + vstrprintf(fmt, ap);
  va_end(ap);
  fputs(s.c_str(), stderr); fputc('\n', stderr);
  if (fp) { fputs(s.c_str(), fp); fputc('\n', fp); fflush(fp); }
}

double wall_time() {
  using namespace std::chrono;
  return duration<double>(steady_clock::now().time_since_epoch()).count();
}
double cpu_time() { return port::cpu_seconds(); }
PassClock pass_clock;
namespace {
struct PhaseRec { std::string name; double wall = 0, cpu = 0, pwall = 0, pcpu = 0; };
std::vector<PhaseRec>& phase_recs() { static std::vector<PhaseRec> v; return v; }
}  // namespace
Phase::Phase(const char* name) : name_(name), w0_(wall_time()), c0_(cpu_time()), pw0_(pass_clock.wall), pc0_(pass_clock.cpu), on_(true) {}
void Phase::stop() {
  if (!on_) return;
  on_ = false;
  std::vector<PhaseRec>& v = phase_recs();
  PhaseRec* r = nullptr;
  for (PhaseRec& x : v) if (x.name == name_) r = &x;
  if (!r) { v.emplace_back(); r = &v.back(); r->name = name_; }
  r->wall += wall_time() - w0_;
  r->cpu += cpu_time() - c0_;
  r->pwall += pass_clock.wall - pw0_;
  r->pcpu += pass_clock.cpu - pc0_;
}
void phase_report(int nt, double total_wall, double total_cpu) {
  std::vector<PhaseRec> v = phase_recs();
  PhaseRec other;
  other.name = "(everything else)";
  other.wall = total_wall; other.cpu = total_cpu; other.pwall = pass_clock.wall; other.pcpu = pass_clock.cpu;
  for (const PhaseRec& r : v) { other.wall -= r.wall; other.cpu -= r.cpu; other.pwall -= r.pwall; other.pcpu -= r.pcpu; }
  v.push_back(other);
  PhaseRec tot;
  tot.name = "TOTAL";
  tot.wall = total_wall; tot.cpu = total_cpu; tot.pwall = pass_clock.wall; tot.pcpu = pass_clock.cpu;
  v.push_back(tot);
  LOG.info("\nTime profile (%d threads; 'busy' = CPU time / (wall time x threads)):", nt);
  LOG.info("  %-34s %9s %6s | %9s %6s | %9s %6s", "phase", "wall s", "busy", "in passes", "busy", "elsewhere", "busy");
  for (const PhaseRec& r : v) {
    double ow = std::max(0.0, r.wall - r.pwall), oc = std::max(0.0, r.cpu - r.pcpu);
    auto pct = [nt](double c, double w) { return w > 5e-3 ? strprintf("%5.0f%%", 100.0 * c / (w * nt)) : std::string("     -"); };
    LOG.info("  %-34s %9.2f %s | %9.2f %s | %9.2f %s", r.name.c_str(), r.wall, pct(r.cpu, r.wall).c_str(), r.pwall, pct(r.pcpu, r.pwall).c_str(), ow, pct(oc, ow).c_str());
  }
}
size_t peak_rss_bytes() { return port::peak_rss(); }
size_t current_rss_bytes() { return port::current_rss(); }
std::string fmt_bytes(double b) {
  const char* u[] = {"B", "KB", "MB", "GB", "TB", "PB"};
  int i = 0;
  while (b >= 1024 && i < 5) { b /= 1024; i++; }
  return strprintf("%.2f %s", b, u[i]);
}
bool gz_output() {
#ifdef STREML_ZLIB
  return true;
#else
  return false;
#endif
}
bool TextOut::open(const std::string& path) {
  close();
  const bool gz = path.size() > 3 && path.compare(path.size() - 3, 3, ".gz") == 0;
  if (gz) {
#ifdef STREML_ZLIB
    gz_ = (void*)gzopen(path.c_str(), "wb6");
    if (gz_) gzbuffer((gzFile)gz_, 1 << 20);
    return gz_ != nullptr;
#else
    return false;
#endif
  }
  fp_ = fopen(path.c_str(), "w");
  return fp_ != nullptr;
}
void TextOut::printf(const char* fmt, ...) {
  va_list ap; va_start(ap, fmt);
  std::string s = vstrprintf(fmt, ap);
  va_end(ap);
  if (fp_) fputs(s.c_str(), fp_);
#ifdef STREML_ZLIB
  if (gz_ && !s.empty()) gzwrite((gzFile)gz_, s.data(), (unsigned)s.size());
#endif
}
void TextOut::close() {
  if (fp_) fclose(fp_);
#ifdef STREML_ZLIB
  if (gz_) gzclose((gzFile)gz_);
#endif
  fp_ = nullptr; gz_ = nullptr;
}
void split_ws(const std::string& line, std::vector<std::string>& out) {
  out.clear();
  size_t i = 0, n = line.size();
  while (i < n) {
    while (i < n && (line[i] == ' ' || line[i] == '\t' || line[i] == '\r' || line[i] == '\n')) i++;
    if (i >= n) break;
    size_t j = i;
    while (j < n && !(line[j] == ' ' || line[j] == '\t' || line[j] == '\r' || line[j] == '\n')) j++;
    out.emplace_back(line, i, j - i);
    i = j;
  }
}
bool file_exists(const std::string& p) { return port::file_exists(p); }
size_t file_size(const std::string& p) {
  uint64_t b = 0;
  if (!port::file_size(p, b)) fail("cannot stat file %s", p.c_str());
  return (size_t)b;
}
bool parse_double(const std::string& s, double& v) {
  if (s.empty() || s == "NA" || s == "na" || s == "NaN" || s == "nan" || s == "." ) return false;
  char* end = nullptr;
  v = strtod(s.c_str(), &end);
  if (end == s.c_str() || *end != '\0') return false;
  return std::isfinite(v);
}

double Xoshiro::normal() {
  double u1 = uniform(), u2 = uniform();
  if (u1 < 1e-300) u1 = 1e-300;
  return std::sqrt(-2.0 * std::log(u1)) * std::cos(6.283185307179586 * u2);
}
double Xoshiro::gamma(double a) {  // Marsaglia & Tsang
  if (a < 1.0) { double u = uniform(); if (u < 1e-300) u = 1e-300; return gamma(a + 1.0) * std::pow(u, 1.0 / a); }
  double d = a - 1.0 / 3.0, c = 1.0 / std::sqrt(9.0 * d);
  for (;;) {
    double x = normal(), v = 1.0 + c * x;
    if (v <= 0) continue;
    v = v * v * v;
    double u = uniform();
    if (u < 1 - 0.0331 * x * x * x * x) return d * v;
    if (std::log(u > 1e-300 ? u : 1e-300) < 0.5 * x * x + d * (1 - v + std::log(v))) return d * v;
  }
}
double Xoshiro::beta(double a, double b) { double x = gamma(a), y = gamma(b); return x / (x + y); }

void fill_rademacher(double* v, size_t n, uint64_t seed, uint64_t stream) {
#pragma omp parallel for schedule(static)
  for (size_t w = 0; w < (n + 63) / 64; w++) {
    uint64_t h = hash3(seed, stream, w);
    size_t i0 = w * 64, i1 = i0 + 64 < n ? i0 + 64 : n;
    for (size_t i = i0; i < i1; i++) v[i] = ((h >> (i - i0)) & 1) ? 1.0 : -1.0;
  }
}
void fill_normal(double* v, size_t n, uint64_t seed, uint64_t stream) {
#pragma omp parallel for schedule(static)
  for (size_t i = 0; i < n; i++) {
    uint64_t a = hash3(seed, stream, 2 * i), b = hash3(seed, stream, 2 * i + 1);
    double u1 = ((double)(a >> 11) + 0.5) * (1.0 / 9007199254740992.0);
    double u2 = (double)(b >> 11) * (1.0 / 9007199254740992.0);
    v[i] = std::sqrt(-2.0 * std::log(u1)) * std::cos(6.283185307179586 * u2);
  }
}

namespace par {
#ifdef STREML_MPI
static int g_rank = 0, g_size = 1;
void init(int* argc, char*** argv) {
  int prov;
  MPI_Init_thread(argc, argv, MPI_THREAD_FUNNELED, &prov);
  MPI_Comm_rank(MPI_COMM_WORLD, &g_rank);
  MPI_Comm_size(MPI_COMM_WORLD, &g_size);
}
void finalize() { MPI_Finalize(); }
bool enabled() { return true; }
int rank() { return g_rank; }
int size() { return g_size; }
void sum(double* x, size_t n) {
  if (g_size == 1) return;
  const size_t CH = (size_t)1 << 27;
  for (size_t o = 0; o < n; o += CH) {
    int c = (int)(n - o < CH ? n - o : CH);
    MPI_Allreduce(MPI_IN_PLACE, x + o, c, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
  }
}
void sum_u64(uint64_t* x, size_t n) {
  if (g_size == 1) return;
  MPI_Allreduce(MPI_IN_PLACE, x, (int)n, MPI_UINT64_T, MPI_SUM, MPI_COMM_WORLD);
}
void gather(std::vector<double>& v) {
  if (g_size == 1) return;
  std::vector<int> cnt(g_size), off(g_size);
  int me = (int)v.size();
  MPI_Allgather(&me, 1, MPI_INT, cnt.data(), 1, MPI_INT, MPI_COMM_WORLD);
  int tot = 0;
  for (int r = 0; r < g_size; r++) { off[r] = tot; tot += cnt[r]; }
  std::vector<double> all((size_t)tot);
  MPI_Allgatherv(v.data(), me, MPI_DOUBLE, all.data(), cnt.data(), off.data(), MPI_DOUBLE, MPI_COMM_WORLD);
  v.swap(all);
}
void abort_all() { MPI_Abort(MPI_COMM_WORLD, 1); }
#else
void init(int*, char***) {}
void finalize() {}
bool enabled() { return false; }
int rank() { return 0; }
int size() { return 1; }
void sum(double*, size_t) {}
void sum_u64(uint64_t*, size_t) {}
void gather(std::vector<double>&) {}
void abort_all() {}
#endif
}  // namespace par

}  // namespace streml
