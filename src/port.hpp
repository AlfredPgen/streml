// streml - file, memory and process primitives that differ between POSIX and Windows
#pragma once
#include <cstddef>
#include <cstdint>
#include <string>

namespace streml {
namespace port {

int open_read(const std::string& path);
int open_rw_new(const std::string& path);
void close_fd(int fd);
long long pread(int fd, void* buf, size_t n, uint64_t off);
long long pwrite(int fd, const void* buf, size_t n, uint64_t off);
void will_need(int fd, uint64_t off, uint64_t len);
bool file_exists(const std::string& path);
bool file_size(const std::string& path, uint64_t& bytes);
void remove_file(const std::string& path);
bool replace_file(const std::string& from, const std::string& to);
std::string temp_dir();
int process_id();
void* alloc64(size_t bytes);
void free64(void* p);
double cpu_seconds();
size_t peak_rss();
size_t current_rss();
void binary_stdio();

// Read-only memory map of a whole file; data() stays valid until the object is destroyed.
struct MapFile {
  const uint8_t* p = nullptr;
  uint64_t n = 0;
  MapFile() {}
  MapFile(const MapFile&) = delete;
  MapFile& operator=(const MapFile&) = delete;
  ~MapFile() { close(); }
  bool open(const std::string& path);
  void close();
  void will_need(uint64_t off, uint64_t len) const;
  void dont_need(uint64_t off, uint64_t len) const;

 private:
  void* h1_ = nullptr;
  void* h2_ = nullptr;
};

}  // namespace port
}  // namespace streml
