#include "geno.hpp"
#include <algorithm>

namespace streml {

static void pwrite_all(int fd, const uint8_t* buf, size_t bytes, uint64_t pos, const std::string& path) {
  size_t done = 0;
  while (done < bytes) {
    long long r = port::pwrite(fd, buf + done, bytes - done, pos + done);
    if (r <= 0) fail("write error on genotype cache %s (disk full?)", path.c_str());
    done += (size_t)r;
  }
}
GenoStore::~GenoStore() {
  port::close_fd(fd);
  for (int d : dfd) port::close_fd(d);
  if (swfp) fclose(swfp);
  port::close_fd(sfd);
  if (on_disk && !keep_file && !path.empty()) { if (!direct) port::remove_file(path); port::remove_file(spath); }
}
void GenoStore::init_direct(const std::vector<std::string>& beds) {
  if (!on_disk || dosage8) fail("direct genotype access needs an out-of-core 2-bit store");
  if (beds.size() > 255) fail("direct genotype access is limited to 255 .bed files");
  // the cache file opened by init() is not needed
  port::close_fd(fd);
  fd = -1;
  port::remove_file(path);
  direct = true;
  dbpv = (N + 3) / 4;
  for (const std::string& b : beds)
    for (size_t h = 0; h < DH; h++) {
      const int d = port::open_read(b);
      if (d < 0) fail("cannot open %s", b.c_str());
      dfd.push_back(d);
    }
}
// PLINK .bed codes (00 hom A1, 01 missing, 10 het, 11 hom A2) -> count of A1 with 3 = missing, eight bytes at a time:
// high bit = not(high bit), low bit = high bit xor low bit
static inline void bed_to_internal(const uint8_t* src, uint8_t* dst, size_t n) {
  size_t i = 0;
  for (; i + 8 <= n; i += 8) {
    uint64_t x;
    memcpy(&x, src + i, 8);
    x = (~x & 0xAAAAAAAAAAAAAAAAULL) | ((x ^ (x >> 1)) & 0x5555555555555555ULL);
    memcpy(dst + i, &x, 8);
  }
  for (; i < n; i++) { const uint8_t x = src[i]; dst[i] = (uint8_t)((~x & 0xAA) | ((x ^ (x >> 1)) & 0x55)); }
}
void extract_entries(const uint8_t* packed, size_t N, std::vector<uint32_t>& ent) {
  ent.clear();
  size_t nb = (N + 3) / 4;
  for (size_t b = 0; b < nb; b++) {
    uint8_t x = packed[b];
    if (!x) continue;
    for (int q = 0; q < 4; q++) {
      uint32_t c = (x >> (2 * q)) & 3;
      size_t i = 4 * b + (size_t)q;
      if (c && i < N) ent.push_back((c << 30) | (uint32_t)i);
    }
  }
}
void GenoStore::flush_sparse_chunk() {
  if (!on_disk || sch.empty() || sch.back().nvar() == 0) return;
  SparseChunk& c = sch.back();
  sch_pos.push_back(swpos);
  sch_nv.push_back((uint32_t)c.nvar());
  sch_ne.push_back(c.ent.size());
  if (fwrite(c.off.data(), 4, c.off.size(), swfp) != c.off.size() || (c.ent.size() && fwrite(c.ent.data(), 4, c.ent.size(), swfp) != c.ent.size()))
    fail("write error on sparse genotype cache %s (disk full?)", spath.c_str());
  swpos += 4 * (uint64_t)(c.off.size() + c.ent.size());
  c.off.clear();
  c.ent.clear();
}
void GenoStore::append_sparse(const uint32_t* ent, size_t n) {
  if (sch.empty() || sch.back().nvar() >= SCH) {
    if (on_disk) { flush_sparse_chunk(); if (sch.empty()) sch.emplace_back(); }
    else sch.emplace_back();
  }
  SparseChunk& c = sch.back();
  if (c.off.empty()) c.off.push_back(0);
  c.ent.insert(c.ent.end(), ent, ent + n);
  c.off.push_back((uint32_t)c.ent.size());
  Ms++;
  n_ent += n;
}
const SparseChunk* GenoStore::chunk(size_t c, SparseChunk& tmp) const {
  if (!on_disk) return &sch[c];
  tmp.off.resize((size_t)sch_nv[c] + 1);
  tmp.ent.resize((size_t)sch_ne[c]);
  size_t b0 = tmp.off.size() * 4, b1 = tmp.ent.size() * 4;
  if (port::pread(sfd, tmp.off.data(), b0, sch_pos[c]) != (long long)b0) fail("read error on sparse genotype cache %s", spath.c_str());
  size_t got = 0;
  while (got < b1) {
    long long r = port::pread(sfd, (char*)tmp.ent.data() + got, b1 - got, sch_pos[c] + b0 + got);
    if (r <= 0) fail("read error on sparse genotype cache %s", spath.c_str());
    got += (size_t)r;
  }
  return &tmp;
}
void GenoStore::chunk_part(size_t c, size_t a, size_t b, SparseChunk& tmp) const {
  if (!on_disk) fail("chunk_part: out-of-core stores only");
  const size_t nv = b - a;
  tmp.off.resize(nv + 1);
  auto rd = [&](void* dst, size_t bytes, uint64_t pos) {
    size_t got = 0;
    while (got < bytes) {
      long long r = port::pread(sfd, (char*)dst + got, bytes - got, pos + got);
      if (r <= 0) fail("read error on sparse genotype cache %s", spath.c_str());
      got += (size_t)r;
    }
  };
  rd(tmp.off.data(), (nv + 1) * 4, sch_pos[c] + 4 * (uint64_t)a);
  const uint32_t e0 = tmp.off[0], e1 = tmp.off[nv];
  tmp.ent.resize((size_t)(e1 - e0));
  if (e1 > e0) rd(tmp.ent.data(), (size_t)(e1 - e0) * 4, sch_pos[c] + 4 * ((uint64_t)sch_nv[c] + 1) + 4 * (uint64_t)e0);
  for (size_t v = 0; v <= nv; v++) tmp.off[v] -= e0;
}
SparseStream::SparseStream(const GenoStore& st, size_t c0, size_t c1) : st_(st), cur_(c0), end_(c1) {
  if (st_.on_disk && cur_ < end_) launch();
}
SparseStream::~SparseStream() { if (fut_.valid()) fut_.wait(); }
void SparseStream::launch() {
  pre_c_ = cur_++;
  int w = 1 - which_;
  const GenoStore* s = &st_;
  SparseChunk* dst = &buf_[w];
  size_t c = pre_c_;
  fut_ = std::async(std::launch::async, [s, dst, c]() { s->chunk(c, *dst); });
}
const SparseChunk* SparseStream::next(size_t& c) {
  if (!st_.on_disk) {
    if (cur_ >= end_) return nullptr;
    c = cur_++;
    return &st_.sch[c];
  }
  if (!fut_.valid()) return nullptr;
  fut_.get();
  which_ = 1 - which_;
  c = pre_c_;
  if (cur_ < end_) launch();
  return &buf_[which_];
}
void GenoStore::init(size_t N_, bool dosage8_, bool on_disk_, const std::string& path_) {
  N = N_;
  Npad = ((N + 63) / 64) * 64;
  dosage8 = dosage8_;
  bpv = dosage8 ? Npad : Npad / 4;
  on_disk = on_disk_;
  path = path_;
  M = 0;
  size_t target = (size_t)64 << 20;
  slab_vars = std::max<size_t>(1, target / std::max<size_t>(bpv, 1) / KB) * KB;
  Ms = 0; n_ent = 0;
  sch.clear(); sch_pos.clear(); sch_ne.clear(); sch_nv.clear();
  if (on_disk) {
    // dense rows have a fixed size, so they are written (and later read) with positioned I/O from any thread
    fd = port::open_rw_new(path);
    if (fd < 0) fail("cannot create out-of-core genotype cache %s", path.c_str());
    spath = path + ".sparse";
    swfp = fopen(spath.c_str(), "wb");
    swpos = 0;
    if (!swfp) fail("cannot create out-of-core genotype cache %s", spath.c_str());
    setvbuf(swfp, nullptr, _IOFBF, (size_t)8 << 20);
  }
}
void GenoStore::append(const uint8_t* rec) {
  size_t j = reserve_dense(1);
  write_row(j, rec);
}
size_t GenoStore::reserve_dense(size_t count) {
  size_t first = M;
  if (!on_disk) while (slabs.size() * slab_vars < M + count) { slabs.emplace_back(); slabs.back().alloc_noinit(slab_vars * bpv); }
  M += count;
  if (direct) { dfile.resize(M); dpos.resize(M); }
  return first;
}
void GenoStore::write_row(size_t j, const uint8_t* rec) {
  if (direct) return;
  if (on_disk) pwrite_all(fd, rec, bpv, (uint64_t)j * bpv, path);
  else memcpy(ram_ptr_mut(j), rec, bpv);
}
void GenoStore::finalize() {
  if (on_disk) {
    flush_sparse_chunk();
    sch.clear();
    if (swfp) { if (fclose(swfp) != 0) fail("error closing sparse genotype cache"); swfp = nullptr; }
    sfd = port::open_read(spath);
    if (sfd < 0) fail("cannot reopen genotype cache %s", spath.c_str());
  }
}
void GenoStore::read_variants(size_t j0, size_t m, uint8_t* buf) const {
  if (!on_disk) {
    for (size_t j = 0; j < m; j++) memcpy(buf + j * bpv, ram_ptr(j0 + j), bpv);
    return;
  }
  if (direct) {
    // One read per stretch of the file: rows of the same file are fetched together with the few rows between them
    // (variants kept as carrier lists) as long as those are less than a quarter of what is read.
    static thread_local std::vector<uint8_t> raw;
    for (size_t a = 0; a < m;) {
      size_t b = a + 1;
      while (b < m && dfile[j0 + b] == dfile[j0 + a] && dpos[j0 + b] > dpos[j0 + b - 1]) {
        const uint64_t span = dpos[j0 + b] - dpos[j0 + a] + dbpv;
        if (span > ((uint64_t)16 << 20) || span * 3 > (uint64_t)(b - a + 1) * dbpv * 4) break;
        b++;
      }
      const size_t want = (size_t)(dpos[j0 + b - 1] - dpos[j0 + a]) + dbpv;
      if (raw.size() < want) raw.resize(want);
      const int fd0 = dfd[(size_t)dfile[j0 + a] * DH + (j0 / KB) % DH];
      size_t got = 0;
      while (got < want) {
        long long r = port::pread(fd0, raw.data() + got, want - got, dpos[j0 + a] + got);
        if (r <= 0) fail("read error on a .bed file in direct mode");
        got += (size_t)r;
      }
      for (size_t k = a; k < b; k++) {
        uint8_t* d = buf + k * bpv;
        bed_to_internal(raw.data() + (size_t)(dpos[j0 + k] - dpos[j0 + a]), d, dbpv);
        for (size_t i = N; i < 4 * dbpv; i++) d[i >> 2] |= (uint8_t)(3 << (2 * (i & 3)));
        if (bpv > dbpv) memset(d + dbpv, 0xFF, bpv - dbpv);
      }
      a = b;
    }
    return;
  }
  size_t want = m * bpv, got = 0;
  const uint64_t off = (uint64_t)j0 * bpv;
  while (got < want) {
    long long r = port::pread(fd, buf + got, want - got, off + got);
    if (r <= 0) fail("read error on genotype cache %s", path.c_str());
    got += (size_t)r;
  }
}

void GenoStore::advise(size_t j0, size_t m) const {
  if (direct && m > 0 && j0 + m <= M) {
    if (dfile[j0] == dfile[j0 + m - 1] && dpos[j0 + m - 1] >= dpos[j0]) port::will_need(dfd[(size_t)dfile[j0] * DH], dpos[j0], dpos[j0 + m - 1] - dpos[j0] + dbpv);
    return;
  }
  if (on_disk && fd >= 0) port::will_need(fd, (uint64_t)j0 * bpv, (uint64_t)m * bpv);
}

BlockStream::BlockStream(const GenoStore& st, size_t j0, size_t j1, size_t io_vars)
    : st_(st), cur_(j0), end_(j1), io_vars_(std::max<size_t>(GenoStore::KB, (io_vars / GenoStore::KB) * GenoStore::KB)) {
  if (st_.on_disk && cur_ < end_) launch();
}
BlockStream::~BlockStream() {
  if (fut_.valid()) fut_.wait();
}
void BlockStream::launch() {
  pre_j0_ = cur_;
  pre_m_ = std::min(io_vars_, end_ - cur_);
  cur_ += pre_m_;
  int w = 1 - which_;
  buf_[w].resize(pre_m_ * st_.bpv);
  const GenoStore* s = &st_;
  uint8_t* p = buf_[w].data();
  size_t j0 = pre_j0_, m = pre_m_;
  fut_ = std::async(std::launch::async, [s, p, j0, m]() { s->read_variants(j0, m, p); });
}
bool BlockStream::next(const uint8_t*& base, size_t& j0, size_t& m) {
  if (!st_.on_disk) {
    if (cur_ >= end_) return false;
    size_t slab_end = (cur_ / st_.slab_vars + 1) * st_.slab_vars;
    j0 = cur_;
    m = std::min(end_, slab_end) - cur_;
    base = st_.ram_ptr(cur_);
    cur_ += m;
    return true;
  }
  if (!fut_.valid()) return false;
  fut_.get();  // rethrows I/O errors
  which_ = 1 - which_;
  base = buf_[which_].data();
  j0 = pre_j0_;
  m = pre_m_;
  if (cur_ < end_) launch();
  return true;
}

void GenoData::add_variant(const uint8_t* packed, bool as_sparse) {
  if (as_sparse && !store.dosage8) {
    std::vector<uint32_t> ent;
    extract_entries(packed, N, ent);
    add_variant_sparse(ent.data(), ent.size());
    return;
  }
  note_dense(store.M);
  store.append(packed);
}
void GenoData::note_dense(size_t dense_idx) {
  vsparse.push_back(0);
  vloc.push_back((uint32_t)dense_idx);
  dense_gidx.push_back((uint32_t)(vloc.size() - 1));
}
void GenoData::add_variant_sparse(const uint32_t* ent, size_t n) {
  vsparse.push_back(1);
  vloc.push_back((uint32_t)store.Ms);
  sparse_gidx.push_back((uint32_t)(vloc.size() - 1));
  store.append_sparse(ent, n);
}
void GenoData::set_single_group() {
  group.assign(M(), 0);
  n_groups = 1;
  group_names.assign(1, "G");
  if (weight.size() != M()) weight.assign(M(), 1.0);
}
void GenoData::finalize_groups() {
  S.assign((size_t)n_groups, 0.0);
  Mk.assign((size_t)n_groups, 0);
  for (size_t j = 0; j < M(); j++) {
    int k = group[j];
    if (k < 0) continue;
    S[k] += weight[j];
    Mk[k]++;
  }
  par::sum(S.data(), S.size());
  par::sum_u64(Mk.data(), Mk.size());
  miss_ready = false;  // weights / groups changed: call-rate scaling must be recomputed
}
void GenoData::make_jackknife_blocks(int n_blocks) {
  // blocks are contiguous in rank-local variant order; block ids are global when MPI slices are contiguous
  size_t m = M();
  n_jk = n_blocks;
  jk.assign(m, 0);
  jk_range.assign((size_t)n_blocks, std::make_pair((size_t)0, (size_t)0));
  int nr = par::size(), r = par::rank();
  // each rank owns a contiguous share of block ids proportional to its share of ranks
  int b0 = (int)((long long)n_blocks * r / nr), b1 = (int)((long long)n_blocks * (r + 1) / nr);
  int nb = std::max(1, b1 - b0);
  for (int b = 0; b < nb; b++) {
    size_t lo = m * (size_t)b / nb, hi = m * (size_t)(b + 1) / nb;
    int id = std::min(n_blocks - 1, b0 + b);
    for (size_t j = lo; j < hi; j++) jk[j] = id;
    if (jk_range[id].second == 0) jk_range[id] = std::make_pair(lo, hi);
    else jk_range[id].second = hi;
  }
}
void GenoData::fetch_codes(size_t j, const uint32_t* idx, size_t n, const int32_t* where, uint8_t* out, Fetch& f) const {
  if (!vsparse[j]) {
    const uint8_t* rec;
    if (store.on_disk) { f.rec.resize(store.bpv); store.read_variants(vloc[j], 1, f.rec.data()); rec = f.rec.data(); }
    else rec = store.ram_ptr(vloc[j]);
    if (store.dosage8) for (size_t k = 0; k < n; k++) out[k] = rec[idx[k]];
    else for (size_t k = 0; k < n; k++) { uint32_t i = idx[k]; out[k] = (rec[i >> 2] >> (2 * (i & 3))) & 3; }
    return;
  }
  size_t sidx = vloc[j], c = sidx / GenoStore::SCH, v = sidx % GenoStore::SCH;
  if (f.chunk_id != c || !f.ch) { f.ch = store.chunk(c, f.tmp); f.chunk_id = c; }
  memset(out, 0, n);
  for (uint32_t e = f.ch->off[v]; e < f.ch->off[v + 1]; e++) {
    uint32_t x = f.ch->ent[e];
    int32_t pos = where[x & 0x3FFFFFFFu];
    if (pos >= 0) out[pos] = (uint8_t)(x >> 30);
  }
}
size_t GenoData::fetch_subset(size_t j, const uint32_t* idx, size_t n, const int32_t* where, float* out, Fetch& f) const {
  std::vector<uint8_t> codes(n);
  fetch_codes(j, idx, n, where, codes.data(), f);
  size_t nmiss = 0;
  if (store.dosage8) {
    float m = mu[j], sc = scale[j];
    for (size_t k = 0; k < n; k++) { uint8_t c = codes[k]; if (c == 255) { out[k] = 0.f; nmiss++; } else out[k] = ((float)c * (2.0f / 254.0f) - m) * sc; }
  } else {
    float lut[4];
    lut4(j, lut);
    for (size_t k = 0; k < n; k++) { out[k] = lut[codes[k]]; nmiss += codes[k] == 3; }
  }
  return nmiss;
}

}  // namespace streml
