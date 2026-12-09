#include "port.hpp"
#include <cstdio>
#include <cstdlib>
#include <fcntl.h>
#include <sys/stat.h>
#ifdef _WIN32
#undef _WIN32_WINNT
#define _WIN32_WINNT 0x0A00
#define WIN32_LEAN_AND_MEAN
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <io.h>
#include <malloc.h>
#include <process.h>
#include <psapi.h>
#else
#include <sys/mman.h>
#include <sys/resource.h>
#include <unistd.h>
#endif

namespace streml {
namespace port {

#ifdef _WIN32

int open_read(const std::string& path) { return _open(path.c_str(), _O_RDONLY | _O_BINARY | _O_SEQUENTIAL); }
int open_rw_new(const std::string& path) { return _open(path.c_str(), _O_RDWR | _O_CREAT | _O_TRUNC | _O_BINARY, _S_IREAD | _S_IWRITE); }
void close_fd(int fd) { if (fd >= 0) _close(fd); }
// A synchronous handle accepts an explicit offset through OVERLAPPED, which makes the call safe from several threads.
long long pread(int fd, void* buf, size_t n, uint64_t off) {
  HANDLE h = (HANDLE)_get_osfhandle(fd);
  if (h == INVALID_HANDLE_VALUE) return -1;
  OVERLAPPED ov;
  ZeroMemory(&ov, sizeof(ov));
  ov.Offset = (DWORD)(off & 0xFFFFFFFFu);
  ov.OffsetHigh = (DWORD)(off >> 32);
  DWORD got = 0;
  const DWORD want = n > ((size_t)1 << 30) ? (DWORD)1 << 30 : (DWORD)n;
  if (!ReadFile(h, buf, want, &got, &ov)) return GetLastError() == ERROR_HANDLE_EOF ? 0 : -1;
  return (long long)got;
}
long long pwrite(int fd, const void* buf, size_t n, uint64_t off) {
  HANDLE h = (HANDLE)_get_osfhandle(fd);
  if (h == INVALID_HANDLE_VALUE) return -1;
  OVERLAPPED ov;
  ZeroMemory(&ov, sizeof(ov));
  ov.Offset = (DWORD)(off & 0xFFFFFFFFu);
  ov.OffsetHigh = (DWORD)(off >> 32);
  DWORD put = 0;
  const DWORD want = n > ((size_t)1 << 30) ? (DWORD)1 << 30 : (DWORD)n;
  if (!WriteFile(h, buf, want, &put, &ov)) return -1;
  return (long long)put;
}
void will_need(int, uint64_t, uint64_t) {}
bool file_exists(const std::string& path) { return GetFileAttributesA(path.c_str()) != INVALID_FILE_ATTRIBUTES; }
bool file_size(const std::string& path, uint64_t& bytes) {
  WIN32_FILE_ATTRIBUTE_DATA d;
  if (!GetFileAttributesExA(path.c_str(), GetFileExInfoStandard, &d)) return false;
  bytes = ((uint64_t)d.nFileSizeHigh << 32) | (uint64_t)d.nFileSizeLow;
  return true;
}
void remove_file(const std::string& path) { DeleteFileA(path.c_str()); }
bool replace_file(const std::string& from, const std::string& to) { return MoveFileExA(from.c_str(), to.c_str(), MOVEFILE_REPLACE_EXISTING) != 0; }
std::string temp_dir() {
  char buf[MAX_PATH + 2];
  DWORD n = GetTempPathA(MAX_PATH + 1, buf);
  std::string s(buf, n);
  while (!s.empty() && (s.back() == '\\' || s.back() == '/')) s.pop_back();
  return s.empty() ? "." : s;
}
int process_id() { return (int)_getpid(); }
void* alloc64(size_t bytes) { return _aligned_malloc(bytes, 64); }
void free64(void* p) { _aligned_free(p); }
double cpu_seconds() {
  FILETIME c, e, k, u;
  if (!GetProcessTimes(GetCurrentProcess(), &c, &e, &k, &u)) return 0;
  const uint64_t kk = ((uint64_t)k.dwHighDateTime << 32) | k.dwLowDateTime, uu = ((uint64_t)u.dwHighDateTime << 32) | u.dwLowDateTime;
  return 1e-7 * (double)(kk + uu);
}
size_t peak_rss() {
  PROCESS_MEMORY_COUNTERS pmc;
  if (!GetProcessMemoryInfo(GetCurrentProcess(), &pmc, sizeof(pmc))) return 0;
  return (size_t)pmc.PeakWorkingSetSize;
}
size_t current_rss() {
  PROCESS_MEMORY_COUNTERS pmc;
  if (!GetProcessMemoryInfo(GetCurrentProcess(), &pmc, sizeof(pmc))) return 0;
  return (size_t)pmc.WorkingSetSize;
}
void binary_stdio() { _set_fmode(_O_BINARY); }

bool MapFile::open(const std::string& path) {
  close();
  HANDLE f = CreateFileA(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_FLAG_SEQUENTIAL_SCAN, nullptr);
  if (f == INVALID_HANDLE_VALUE) return false;
  LARGE_INTEGER sz;
  if (!GetFileSizeEx(f, &sz) || sz.QuadPart == 0) { CloseHandle(f); return false; }
  HANDLE m = CreateFileMappingA(f, nullptr, PAGE_READONLY, 0, 0, nullptr);
  if (!m) { CloseHandle(f); return false; }
  void* v = MapViewOfFile(m, FILE_MAP_READ, 0, 0, 0);
  if (!v) { CloseHandle(m); CloseHandle(f); return false; }
  p = (const uint8_t*)v;
  n = (uint64_t)sz.QuadPart;
  h1_ = f;
  h2_ = m;
  return true;
}
void MapFile::close() {
  if (p) UnmapViewOfFile(p);
  if (h2_) CloseHandle((HANDLE)h2_);
  if (h1_) CloseHandle((HANDLE)h1_);
  p = nullptr; n = 0; h1_ = h2_ = nullptr;
}
void MapFile::will_need(uint64_t off, uint64_t len) const {
  if (!p || off >= n) return;
  WIN32_MEMORY_RANGE_ENTRY r;
  r.VirtualAddress = (PVOID)(p + off);
  r.NumberOfBytes = (SIZE_T)(len > n - off ? n - off : len);
  PrefetchVirtualMemory(GetCurrentProcess(), 1, &r, 0);
}
void MapFile::dont_need(uint64_t, uint64_t) const {}

#else

int open_read(const std::string& path) { return ::open(path.c_str(), O_RDONLY); }
int open_rw_new(const std::string& path) { return ::open(path.c_str(), O_RDWR | O_CREAT | O_TRUNC, 0600); }
void close_fd(int fd) { if (fd >= 0) ::close(fd); }
long long pread(int fd, void* buf, size_t n, uint64_t off) { return (long long)::pread(fd, buf, n, (off_t)off); }
long long pwrite(int fd, const void* buf, size_t n, uint64_t off) { return (long long)::pwrite(fd, buf, n, (off_t)off); }
void will_need(int fd, uint64_t off, uint64_t len) {
#ifdef POSIX_FADV_WILLNEED
  if (fd >= 0) (void)posix_fadvise(fd, (off_t)off, (off_t)len, POSIX_FADV_WILLNEED);
#else
  (void)fd; (void)off; (void)len;
#endif
}
bool file_exists(const std::string& path) { struct stat st; return stat(path.c_str(), &st) == 0; }
bool file_size(const std::string& path, uint64_t& bytes) {
  struct stat st;
  if (stat(path.c_str(), &st) != 0) return false;
  bytes = (uint64_t)st.st_size;
  return true;
}
void remove_file(const std::string& path) { ::unlink(path.c_str()); }
bool replace_file(const std::string& from, const std::string& to) { return ::rename(from.c_str(), to.c_str()) == 0; }
std::string temp_dir() {
  const char* t = getenv("TMPDIR");
  return (t && *t) ? std::string(t) : std::string("/tmp");
}
int process_id() { return (int)getpid(); }
void* alloc64(size_t bytes) { return aligned_alloc(64, bytes); }
void free64(void* p) { free(p); }
double cpu_seconds() {
  struct rusage ru;
  getrusage(RUSAGE_SELF, &ru);
  return (double)ru.ru_utime.tv_sec + 1e-6 * (double)ru.ru_utime.tv_usec + (double)ru.ru_stime.tv_sec + 1e-6 * (double)ru.ru_stime.tv_usec;
}
size_t peak_rss() {
  struct rusage ru;
  getrusage(RUSAGE_SELF, &ru);
  return (size_t)ru.ru_maxrss * 1024;
}
size_t current_rss() {
  FILE* f = fopen("/proc/self/statm", "r");
  if (!f) return 0;
  long a = 0, b = 0;
  if (fscanf(f, "%ld %ld", &a, &b) != 2) b = 0;
  fclose(f);
  return (size_t)b * (size_t)sysconf(_SC_PAGESIZE);
}
void binary_stdio() {}

bool MapFile::open(const std::string& path) {
  close();
  int fd = ::open(path.c_str(), O_RDONLY);
  if (fd < 0) return false;
  struct stat st;
  if (fstat(fd, &st) != 0 || st.st_size == 0) { ::close(fd); return false; }
  void* v = mmap(nullptr, (size_t)st.st_size, PROT_READ, MAP_SHARED, fd, 0);
  ::close(fd);
  if (v == MAP_FAILED) return false;
  p = (const uint8_t*)v;
  n = (uint64_t)st.st_size;
  return true;
}
void MapFile::close() {
  if (p) munmap((void*)p, (size_t)n);
  p = nullptr; n = 0;
}
// madvise wants page-aligned starts
static inline void advise_range(const uint8_t* p, uint64_t n, uint64_t off, uint64_t len, int advice) {
  if (!p || off >= n) return;
  const uint64_t pg = (uint64_t)sysconf(_SC_PAGESIZE), a = off / pg * pg, b = off + len > n ? n : off + len;
  if (b > a) (void)madvise((void*)(p + a), (size_t)(b - a), advice);
}
void MapFile::will_need(uint64_t off, uint64_t len) const { advise_range(p, n, off, len, MADV_WILLNEED); }
void MapFile::dont_need(uint64_t off, uint64_t len) const { advise_range(p, n, off, len, MADV_DONTNEED); }

#endif

}  // namespace port
}  // namespace streml
