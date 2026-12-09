#include "geno_io.hpp"
#include <algorithm>
#include <fstream>
#include <future>
#include <omp.h>
#include <sys/types.h>
#ifdef STREML_ZLIB
#include <zlib.h>
#elif defined(STREML_LIBDEFLATE)
#include <libdeflate.h>
#endif
#ifdef STREML_ZSTD
#include <zstd.h>
#endif
#ifdef STREML_SQLITE
#include <sqlite3.h>
#endif

namespace streml {

static void pread_full(int fd, void* buf, size_t n, uint64_t off, const std::string& what) {
  size_t got = 0;
  while (got < n) {
    long long r = port::pread(fd, (char*)buf + got, n - got, off + got);
    if (r <= 0) fail("read error / unexpected end of file in %s", what.c_str());
    got += (size_t)r;
  }
}

void read_fam(const std::string& path, std::vector<SampleId>& s) {
  std::ifstream in(path);
  if (!in) fail("cannot open %s", path.c_str());
  std::string line;
  std::vector<std::string> tok;
  s.clear();
  while (std::getline(in, line)) {
    split_ws(line, tok);
    if (tok.empty()) continue;
    if (tok.size() < 2) fail("%s: malformed line", path.c_str());
    s.push_back({tok[0], tok[1]});
  }
}
void read_bim(const std::string& path, std::vector<VariantRec>& v) {
  std::ifstream in(path);
  if (!in) fail("cannot open %s", path.c_str());
  std::string line;
  std::vector<std::string> tok;
  v.clear();
  while (std::getline(in, line)) {
    split_ws(line, tok);
    if (tok.empty()) continue;
    if (tok.size() < 6) fail("%s: expected 6 columns", path.c_str());
    VariantRec r;
    r.chr = tok[0]; r.id = tok[1]; r.pos = (uint32_t)strtoul(tok[3].c_str(), nullptr, 10); r.a1 = tok[4]; r.a2 = tok[5];
    v.push_back(std::move(r));
  }
}
void read_list(const std::string& path, std::unordered_set<std::string>& s) {
  std::ifstream in(path);
  if (!in) fail("cannot open %s", path.c_str());
  std::string line;
  std::vector<std::string> tok;
  while (std::getline(in, line)) {
    split_ws(line, tok);
    if (!tok.empty()) s.insert(tok[0]);
  }
}
static void read_psam(const std::string& path, std::vector<SampleId>& s) {
  std::ifstream in(path);
  if (!in) fail("cannot open %s", path.c_str());
  std::string line;
  std::vector<std::string> tok;
  int fid_col = -1, iid_col = -1;
  bool header_seen = false;
  s.clear();
  while (std::getline(in, line)) {
    split_ws(line, tok);
    if (tok.empty()) continue;
    if (tok[0].size() >= 2 && tok[0][0] == '#' && tok[0][1] == '#') continue;
    if (!header_seen && tok[0][0] == '#') {
      header_seen = true;
      for (size_t k = 0; k < tok.size(); k++) {
        std::string h = k == 0 ? tok[k].substr(1) : tok[k];
        if (h == "FID") fid_col = (int)k;
        if (h == "IID") iid_col = (int)k;
      }
      if (iid_col < 0) fail("%s: header has no IID column", path.c_str());
      continue;
    }
    if (!header_seen) {  // .fam-like
      if (tok.size() < 2) fail("%s: malformed line", path.c_str());
      s.push_back({tok[0], tok[1]});
    } else {
      if ((int)tok.size() <= iid_col) fail("%s: malformed line", path.c_str());
      s.push_back({fid_col >= 0 ? tok[fid_col] : std::string("0"), tok[iid_col]});
    }
  }
}
static void read_pvar(const std::string& path, std::vector<VariantRec>& v) {
  std::ifstream in(path);
  if (!in) fail("cannot open %s (compressed .pvar.zst is not supported; decompress it first)", path.c_str());
  std::string line;
  std::vector<std::string> tok;
  int c_chr = -1, c_pos = -1, c_id = -1, c_ref = -1, c_alt = -1;
  bool header_seen = false;
  v.clear();
  while (std::getline(in, line)) {
    if (line.size() >= 2 && line[0] == '#' && line[1] == '#') continue;
    split_ws(line, tok);
    if (tok.empty()) continue;
    if (!header_seen && tok[0][0] == '#') {
      header_seen = true;
      for (size_t k = 0; k < tok.size(); k++) {
        std::string h = k == 0 ? tok[k].substr(1) : tok[k];
        if (h == "CHROM") c_chr = (int)k;
        else if (h == "POS") c_pos = (int)k;
        else if (h == "ID") c_id = (int)k;
        else if (h == "REF") c_ref = (int)k;
        else if (h == "ALT") c_alt = (int)k;
      }
      if (c_chr < 0 || c_pos < 0 || c_id < 0 || c_ref < 0 || c_alt < 0) fail("%s: header must contain CHROM POS ID REF ALT", path.c_str());
      continue;
    }
    VariantRec r;
    if (!header_seen) {  // .bim-like: chr id [cm] pos alt ref
      if (tok.size() < 5) fail("%s: malformed line", path.c_str());
      size_t o = tok.size() >= 6 ? 1 : 0;
      r.chr = tok[0]; r.id = tok[1]; r.pos = (uint32_t)strtoul(tok[2 + o].c_str(), nullptr, 10); r.a1 = tok[3 + o]; r.a2 = tok[4 + o];
    } else {
      int mx = std::max(std::max(c_chr, c_pos), std::max(c_id, std::max(c_ref, c_alt)));
      if ((int)tok.size() <= mx) fail("%s: malformed line", path.c_str());
      r.chr = tok[c_chr]; r.id = tok[c_id]; r.pos = (uint32_t)strtoul(tok[c_pos].c_str(), nullptr, 10);
      r.a1 = tok[c_alt]; r.a2 = tok[c_ref];  // .pgen counts ALT alleles
    }
    v.push_back(std::move(r));
  }
}

// ============================== PLINK1 BED ==============================
class BedReader : public GenoReader {
 public:
  int fd = -1;
  size_t bpv = 0;
  uint8_t tr[256];  // bed byte -> internal byte
  ~BedReader() override { port::close_fd(fd); }
  void open(const std::string& prefix) {
    kind = "bed";
    path = prefix + ".bed";
    read_fam(prefix + ".fam", samples);
    read_bim(prefix + ".bim", variants);
    fd = port::open_read(path);
    if (fd < 0) fail("cannot open %s", path.c_str());
    uint8_t magic[3];
    pread_full(fd, magic, 3, 0, path);
    if (magic[0] != 0x6c || magic[1] != 0x1b) fail("%s is not a PLINK .bed file", path.c_str());
    if (magic[2] != 0x01) fail("%s: sample-major .bed files are not supported", path.c_str());
    bpv = (samples.size() + 3) / 4;
    if (file_size(path) != 3 + bpv * variants.size())
      fail("%s: file size inconsistent with %zu samples x %zu variants", path.c_str(), samples.size(), variants.size());
    static const uint8_t map4[4] = {2, 3, 1, 0};  // bed: 00 hom A1, 01 missing, 10 het, 11 hom A2  -> count of A1
    for (int b = 0; b < 256; b++) {
      uint8_t o = 0;
      for (int q = 0; q < 4; q++) o |= (uint8_t)(map4[(b >> (2 * q)) & 3] << (2 * q));
      tr[b] = o;
    }
  }
  void read_raw(const std::vector<size_t>& vidx, RawBlock& rb) override {
    size_t m = vidx.size();
    rb.vidx = vidx;
    rb.data.resize(m * bpv);
    rb.off.resize(m + 1);
    for (size_t k = 0; k <= m; k++) rb.off[k] = k * bpv;
    if (m == 0) return;
    if (vidx.back() - vidx.front() + 1 == m) pread_full(fd, rb.data.data(), m * bpv, 3 + (uint64_t)vidx.front() * bpv, path);
    else for (size_t k = 0; k < m; k++) pread_full(fd, rb.data.data() + k * bpv, bpv, 3 + (uint64_t)vidx[k] * bpv, path);
  }
  bool decode(const RawBlock& rb, size_t k, uint8_t* codes, float* dosage, float* info, DecodeScratch&) const override {
    static const uint8_t map4[4] = {2, 3, 1, 0};
    const uint8_t* rec = rb.data.data() + rb.off[k];
    size_t n = samples.size();
    for (size_t i = 0; i < n; i++) codes[i] = map4[(rec[i >> 2] >> (2 * (i & 3))) & 3];
    if (dosage) for (size_t i = 0; i < n; i++) dosage[i] = codes[i] == 3 ? NAN : (float)codes[i];
    if (info) *info = NAN;
    return true;
  }
  bool decode_packed(const RawBlock& rb, size_t k, uint8_t* packed, size_t nbytes) const override {
    const uint8_t* rec = rb.data.data() + rb.off[k];
    size_t n = samples.size();
    for (size_t b = 0; b < bpv; b++) packed[b] = tr[rec[b]];
    for (size_t i = n; i < 4 * bpv; i++) packed[i >> 2] |= (uint8_t)(3 << (2 * (i & 3)));
    return true;
  }
};
std::unique_ptr<GenoReader> open_bed(const std::string& prefix) {
  std::unique_ptr<BedReader> r(new BedReader());
  r->open(prefix);
  return r;
}

// ============================== PLINK2 PGEN ==============================
static inline const uint8_t* get_varint(const uint8_t* p, const uint8_t* end, uint32_t& v) {
  v = 0;
  int shift = 0;
  for (;;) {
    if (p >= end || shift > 28) fail("pgen: malformed varint");
    uint8_t b = *p++;
    v |= (uint32_t)(b & 0x7F) << shift;
    if (!(b & 0x80)) break;
    shift += 7;
  }
  return p;
}
static inline uint32_t bytes_to_represent(uint32_t x) { return x < (1u << 8) ? 1 : x < (1u << 16) ? 2 : x < (1u << 24) ? 3 : 4; }
// difflist / deltalist parser (see the published .pgen specification)
static const uint8_t* parse_difflist(const uint8_t* p, const uint8_t* end, uint32_t N, bool has_geno,
                                     std::vector<uint32_t>& ids, std::vector<uint8_t>& vals) {
  uint32_t len;
  p = get_varint(p, end, len);
  ids.resize(len);
  vals.resize(len);
  if (!len) return p;
  if (len > N) fail("pgen: difflist longer than the sample count");
  uint32_t sb = bytes_to_represent(N), ng = (len + 63) / 64;
  const uint8_t* gids = p;
  p += (size_t)ng * sb + (ng - 1);
  if (p > end) fail("pgen: truncated difflist");
  if (has_geno) {
    const uint8_t* gp = p;
    p += (len + 3) / 4;
    if (p > end) fail("pgen: truncated difflist");
    for (uint32_t k = 0; k < len; k++) vals[k] = (gp[k >> 2] >> (2 * (k & 3))) & 3;
  }
  for (uint32_t g = 0; g < ng; g++) {
    uint32_t id = 0;
    for (uint32_t b = 0; b < sb; b++) id |= (uint32_t)gids[(size_t)g * sb + b] << (8 * b);
    uint32_t cnt = std::min<uint32_t>(64, len - g * 64);
    ids[(size_t)g * 64] = id;
    for (uint32_t k = 1; k < cnt; k++) {
      uint32_t d;
      p = get_varint(p, end, d);
      id += d;
      ids[(size_t)g * 64 + k] = id;
    }
  }
  for (uint32_t k = 0; k < len; k++) if (ids[k] >= N) fail("pgen: difflist sample index out of range");
  return p;
}

class PgenReader : public GenoReader {
 public:
  int fd = -1;
  uint32_t M = 0, N = 0;
  uint8_t mode = 0;
  std::vector<uint64_t> fpos;   // M+1
  std::vector<uint8_t> vrtype;  // M
  ~PgenReader() override { port::close_fd(fd); }
  void open(const std::string& prefix, bool bim_fam) {
    kind = "pgen";
    path = prefix + ".pgen";
    if (bim_fam) { read_fam(prefix + ".fam", samples); read_bim(prefix + ".bim", variants); }
    else { read_psam(prefix + ".psam", samples); read_pvar(prefix + ".pvar", variants); }
    fd = port::open_read(path);
    if (fd < 0) fail("cannot open %s", path.c_str());
    uint64_t fsz = file_size(path);
    uint8_t h[12];
    pread_full(fd, h, 3, 0, path);
    if (h[0] != 0x6c || h[1] != 0x1b) fail("%s is not a .pgen file", path.c_str());
    mode = h[2];
    if (mode == 0x01) fail("%s is a PLINK1 .bed file with a .pgen extension; load it with --bed", path.c_str());
    if (mode != 0x02 && mode != 0x03 && mode != 0x10) fail("%s: unsupported .pgen storage mode 0x%02x", path.c_str(), mode);
    pread_full(fd, h, 12, 0, path);
    memcpy(&M, h + 3, 4);
    memcpy(&N, h + 7, 4);
    uint8_t ctrl = h[11];
    if (N != samples.size()) fail("%s: %u samples in .pgen but %zu in the sample file", path.c_str(), N, samples.size());
    if (M != variants.size()) fail("%s: %u variants in .pgen but %zu in the variant file", path.c_str(), M, variants.size());
    fpos.resize((size_t)M + 1);
    vrtype.resize(M);
    has_dosage = false;
    if (mode == 0x02 || mode == 0x03) {
      uint64_t start = 12;
      if ((ctrl >> 6) == 3) start += ((uint64_t)M + 7) / 8;
      uint64_t w = ((uint64_t)N + 3) / 4 + (mode == 0x03 ? 2 * (uint64_t)N : 0);
      for (size_t j = 0; j <= M; j++) fpos[j] = start + j * w;
      std::fill(vrtype.begin(), vrtype.end(), mode == 0x03 ? 0x40 : 0x00);
      has_dosage = (mode == 0x03);
    } else {
      if (ctrl & 8) fail("%s: this specialised .pgen header encoding (ctrl bits 1000/1001) is not supported", path.c_str());
      uint32_t len_bytes = (ctrl & 3) + 1;
      bool type8 = (ctrl & 4) != 0;
      uint32_t ac_bytes = (ctrl >> 4) & 3;
      bool nonref = (ctrl >> 6) == 3;
      const uint32_t VB = 65536;
      uint64_t nblk = ((uint64_t)M + VB - 1) / VB;
      std::vector<uint64_t> bpos(nblk);
      if (nblk) pread_full(fd, bpos.data(), nblk * 8, 12, path);
      uint64_t hp = 12 + nblk * 8;
      std::vector<uint8_t> buf;
      for (uint64_t b = 0; b < nblk; b++) {
        uint32_t n = (uint32_t)std::min<uint64_t>(VB, M - b * VB);
        size_t tbytes = type8 ? n : (n + 1) / 2;
        size_t tot = tbytes + (size_t)n * len_bytes + (size_t)n * ac_bytes + (nonref ? (n + 7) / 8 : 0);
        buf.resize(tot);
        pread_full(fd, buf.data(), tot, hp, path);
        hp += tot;
        uint64_t pos = bpos[b];
        for (uint32_t k = 0; k < n; k++) {
          uint8_t t = type8 ? buf[k] : (uint8_t)((buf[k >> 1] >> (4 * (k & 1))) & 15);
          uint32_t len = 0;
          for (uint32_t q = 0; q < len_bytes; q++) len |= (uint32_t)buf[tbytes + (size_t)k * len_bytes + q] << (8 * q);
          size_t j = (size_t)b * VB + k;
          vrtype[j] = t;
          fpos[j] = pos;
          pos += len;
          if (t & 0x60) has_dosage = true;
        }
        fpos[std::min<size_t>((size_t)(b + 1) * VB, M)] = pos;
      }
    }
    if (fpos[M] > fsz) fail("%s: file is truncated", path.c_str());
  }
  size_t ld_base(size_t j) const {
    size_t b = j;
    while (b > 0 && ((vrtype[b] & 6) == 2)) b--;
    if ((vrtype[b] & 6) == 2) fail("pgen: LD-compressed variant without a base");
    return b;
  }
  void read_raw(const std::vector<size_t>& vidx, RawBlock& rb) override {
    size_t m = vidx.size();
    rb.vidx = vidx;
    rb.off.assign(m + 1, 0);
    rb.base.assign(m, -1);
    rb.xdata.clear(); rb.xoff.assign(1, 0); rb.xtype.clear();
    for (size_t k = 0; k < m; k++) rb.off[k + 1] = rb.off[k] + (size_t)(fpos[vidx[k] + 1] - fpos[vidx[k]]);
    rb.data.resize(rb.off[m]);
    if (m == 0) return;
    if (vidx.back() - vidx.front() + 1 == m) pread_full(fd, rb.data.data(), rb.off[m], fpos[vidx.front()], path);
    else for (size_t k = 0; k < m; k++) pread_full(fd, rb.data.data() + rb.off[k], rb.off[k + 1] - rb.off[k], fpos[vidx[k]], path);
    size_t last_base = (size_t)-1;
    for (size_t k = 0; k < m; k++) {
      size_t j = vidx[k];
      if ((vrtype[j] & 6) != 2) continue;
      size_t b = ld_base(j);
      if (b != last_base) {
        size_t len = (size_t)(fpos[b + 1] - fpos[b]);
        size_t o = rb.xdata.size();
        rb.xdata.resize(o + len);
        pread_full(fd, rb.xdata.data() + o, len, fpos[b], path);
        rb.xoff.push_back(o + len);
        rb.xtype.push_back(vrtype[b]);
        last_base = b;
      }
      rb.base[k] = (long)rb.xtype.size() - 1;
    }
  }
  // decodes the main (hard-call) track; returns pointer just past it
  const uint8_t* decode_main(uint8_t type, const uint8_t* p, const uint8_t* end, uint8_t* codes, const uint8_t* basecodes,
                             DecodeScratch& sc) const {
    uint8_t t = type & 7;
    if (t == 0) {
      size_t nb = ((size_t)N + 3) / 4;
      if (p + nb > end) fail("pgen: truncated record");
      for (size_t i = 0; i < N; i++) codes[i] = (p[i >> 2] >> (2 * (i & 3))) & 3;
      return p + nb;
    }
    if (t == 1) {
      if (p >= end) fail("pgen: truncated record");
      uint8_t b = *p++;
      uint8_t lo = (b >> 2) & 3, hi = (uint8_t)(lo + (b & 3));
      size_t nb = ((size_t)N + 7) / 8;
      if (p + nb > end) fail("pgen: truncated record");
      for (size_t i = 0; i < N; i++) codes[i] = ((p[i >> 3] >> (i & 7)) & 1) ? hi : lo;
      p += nb;
      p = parse_difflist(p, end, N, true, sc.ids, sc.vals);
      for (size_t k = 0; k < sc.ids.size(); k++) codes[sc.ids[k]] = sc.vals[k];
      return p;
    }
    if (t == 2 || t == 3) {
      if (!basecodes) fail("pgen: LD-compressed record without base");
      memcpy(codes, basecodes, N);
      p = parse_difflist(p, end, N, true, sc.ids, sc.vals);
      for (size_t k = 0; k < sc.ids.size(); k++) codes[sc.ids[k]] = sc.vals[k];
      if (t == 3) for (size_t i = 0; i < N; i++) { uint8_t c = codes[i]; codes[i] = c == 0 ? 2 : (c == 2 ? 0 : c); }
      return p;
    }
    if (t == 5) fail("pgen: reserved variant record type 5");
    memset(codes, t & 3, N);
    p = parse_difflist(p, end, N, true, sc.ids, sc.vals);
    for (size_t k = 0; k < sc.ids.size(); k++) codes[sc.ids[k]] = sc.vals[k];
    return p;
  }
  bool decode(const RawBlock& rb, size_t k, uint8_t* codes, float* dosage, float* info, DecodeScratch& sc) const override {
    size_t j = rb.vidx[k];
    uint8_t type = vrtype[j];
    const uint8_t* p = rb.data.data() + rb.off[k];
    const uint8_t* end = rb.data.data() + rb.off[k + 1];
    const uint8_t* basecodes = nullptr;
    if ((type & 6) == 2) {
      long b = rb.base[k];
      sc.buf.resize(N);
      const uint8_t* bp = rb.xdata.data() + rb.xoff[b];
      const uint8_t* be = rb.xdata.data() + rb.xoff[b + 1];
      std::vector<uint32_t> ids2; std::vector<uint8_t> vals2;
      DecodeScratch s2;
      decode_main(rb.xtype[b], bp, be, sc.buf.data(), nullptr, s2);
      basecodes = sc.buf.data();
    }
    p = decode_main(type, p, end, codes, basecodes, sc);
    if (info) *info = NAN;
    bool extra = (type & 0xF8) != 0;
    if (!extra && p != end) fail("pgen: variant %zu: record length mismatch (file is corrupt or uses an unsupported encoding)", j);
    if (dosage) {
      for (size_t i = 0; i < N; i++) dosage[i] = codes[i] == 3 ? NAN : (float)codes[i];
      if ((type & 0x60) && !(type & 0x08)) {
        if (type & 0x10) {  // skip hard-call phase track
          size_t het = 0;
          for (size_t i = 0; i < N; i++) het += codes[i] == 1;
          size_t first = 1 + het / 8;
          if (p + first > end) fail("pgen: truncated phase track");
          if (p[0] & 1) {
            size_t pc = 0;
            for (size_t q = 1; q <= het; q++) pc += (p[q >> 3] >> (q & 7)) & 1;
            p += first + (pc + 7) / 8;
          } else p += first;
        }
        uint8_t dt = type & 0x60;
        if (dt == 0x40) {
          if (p + 2 * (size_t)N > end) fail("pgen: truncated dosage track");
          for (size_t i = 0; i < N; i++) { uint16_t v; memcpy(&v, p + 2 * i, 2); dosage[i] = v == 65535 ? NAN : (float)v * (1.0f / 16384.0f); }
          p += 2 * (size_t)N;
        } else if (dt == 0x20) {
          p = parse_difflist(p, end, N, false, sc.ids, sc.vals);
          if (p + 2 * sc.ids.size() > end) fail("pgen: truncated dosage track");
          for (size_t q = 0; q < sc.ids.size(); q++) { uint16_t v; memcpy(&v, p + 2 * q, 2); dosage[sc.ids[q]] = v == 65535 ? NAN : (float)v * (1.0f / 16384.0f); }
          p += 2 * sc.ids.size();
        } else {
          size_t nb = ((size_t)N + 7) / 8;
          if (p + nb > end) fail("pgen: truncated dosage track");
          const uint8_t* bits = p;
          p += nb;
          for (size_t i = 0; i < N; i++)
            if ((bits[i >> 3] >> (i & 7)) & 1) {
              if (p + 2 > end) fail("pgen: truncated dosage track");
              uint16_t v; memcpy(&v, p, 2); p += 2;
              dosage[i] = v == 65535 ? NAN : (float)v * (1.0f / 16384.0f);
            }
        }
        if (!(type & 0x80) && p != end) fail("pgen: variant %zu: dosage track length mismatch (unsupported encoding)", j);
      }
    }
    return true;
  }
  bool decode_packed(const RawBlock& rb, size_t k, uint8_t* packed, size_t nbytes) const override {
    size_t j = rb.vidx[k];
    if (vrtype[j] != 0) return false;  // plain 2-bit records only: codes already match the internal encoding
    size_t nb = ((size_t)N + 3) / 4;
    if (rb.off[k + 1] - rb.off[k] != nb) fail("pgen: variant %zu: record length mismatch", j);
    memcpy(packed, rb.data.data() + rb.off[k], nb);
    for (size_t i = N; i < 4 * nb; i++) packed[i >> 2] |= (uint8_t)(3 << (2 * (i & 3)));
    return true;
  }
};
std::unique_ptr<GenoReader> open_pgen(const std::string& prefix, bool bim_fam) {
  std::unique_ptr<PgenReader> r(new PgenReader());
  r->open(prefix, bim_fam);
  return r;
}

// ============================== BGEN v1.2 / v1.3 (layout 2) ==============================
class BgenReader : public GenoReader {
 public:
  int fd = -1;
  uint32_t M = 0, N = 0, compression = 0, layout = 0;
  std::vector<uint64_t> start, size;
  ~BgenReader() override { port::close_fd(fd); }

  static uint16_t rd16(const uint8_t* p) { uint16_t v; memcpy(&v, p, 2); return v; }
  static uint32_t rd32(const uint8_t* p) { uint32_t v; memcpy(&v, p, 4); return v; }

  void open(const std::string& bgen_path, const std::string& sample_path) {
    kind = "bgen";
    path = bgen_path;
    has_dosage = true;
    fd = port::open_read(path);
    if (fd < 0) fail("cannot open %s", path.c_str());
    uint64_t fsz = file_size(path);
    uint8_t h[24];
    pread_full(fd, h, 20, 0, path);
    uint32_t offset = rd32(h), LH = rd32(h + 4);
    M = rd32(h + 8);
    N = rd32(h + 12);
    if (memcmp(h + 16, "bgen", 4) != 0 && rd32(h + 16) != 0) fail("%s is not a BGEN file", path.c_str());
    if (LH < 20 || 4 + (uint64_t)LH > fsz) fail("%s: bad BGEN header", path.c_str());
    uint8_t fl[4];
    pread_full(fd, fl, 4, 4 + (uint64_t)LH - 4, path);
    uint32_t flags = rd32(fl);
    compression = flags & 3;
    layout = (flags >> 2) & 15;
    bool has_ids = (flags >> 31) & 1;
    if (layout != 2) fail("%s: only BGEN layout 2 (v1.2/v1.3) is supported; this file uses layout %u", path.c_str(), layout);
    if (compression > 2) fail("%s: unknown BGEN compression flag", path.c_str());
#ifndef STREML_ZSTD
    if (compression == 2) fail("%s uses zstd compression (BGEN v1.3) but streml was built without libzstd", path.c_str());
#endif
    if (!sample_path.empty()) {
      std::ifstream in(sample_path);
      if (!in) fail("cannot open %s", sample_path.c_str());
      std::string line;
      std::vector<std::string> tok;
      size_t ln = 0;
      while (std::getline(in, line)) {
        split_ws(line, tok);
        if (tok.empty()) continue;
        ln++;
        if (ln <= 2) continue;  // header + type line
        if (tok.size() < 2) fail("%s: malformed line", sample_path.c_str());
        samples.push_back({tok[0], tok[1]});
      }
    } else if (has_ids) {
      uint8_t sh[8];
      pread_full(fd, sh, 8, 4 + (uint64_t)LH, path);
      uint32_t LS = rd32(sh), ns = rd32(sh + 4);
      if (ns != N) fail("%s: sample identifier block is inconsistent", path.c_str());
      std::vector<uint8_t> buf(LS);
      pread_full(fd, buf.data(), LS, 4 + (uint64_t)LH, path);
      size_t p = 8;
      for (uint32_t i = 0; i < N; i++) {
        if (p + 2 > LS) fail("%s: truncated sample identifier block", path.c_str());
        uint16_t l = rd16(&buf[p]); p += 2;
        if (p + l > LS) fail("%s: truncated sample identifier block", path.c_str());
        std::string id((const char*)&buf[p], l); p += l;
        samples.push_back({id, id});
      }
    } else fail("%s has no embedded sample identifiers; please supply a .sample file with --bgen-sample", path.c_str());
    if (samples.size() != N) fail("%s: %u samples in BGEN but %zu in the sample file", path.c_str(), N, samples.size());

    variants.reserve(M);
    start.reserve(M);
    size.reserve(M);
    bool indexed = false;
#ifdef STREML_SQLITE
    std::string bgi = path + ".bgi";
    if (file_exists(bgi)) {
      sqlite3* db = nullptr;
      if (sqlite3_open_v2(bgi.c_str(), &db, SQLITE_OPEN_READONLY, nullptr) == SQLITE_OK) {
        sqlite3_stmt* st = nullptr;
        const char* q = "SELECT chromosome, position, rsid, number_of_alleles, allele1, allele2, file_start_position, size_in_bytes "
                        "FROM Variant ORDER BY file_start_position";
        if (sqlite3_prepare_v2(db, q, -1, &st, nullptr) == SQLITE_OK) {
          while (sqlite3_step(st) == SQLITE_ROW) {
            VariantRec r;
            const unsigned char* s0 = sqlite3_column_text(st, 0);
            const unsigned char* s2 = sqlite3_column_text(st, 2);
            const unsigned char* s4 = sqlite3_column_text(st, 4);
            const unsigned char* s5 = sqlite3_column_text(st, 5);
            r.chr = s0 ? (const char*)s0 : "";
            r.pos = (uint32_t)sqlite3_column_int64(st, 1);
            r.id = s2 ? (const char*)s2 : "";
            r.a2 = s4 ? (const char*)s4 : "";
            r.a1 = s5 ? (const char*)s5 : "";
            variants.push_back(std::move(r));
            start.push_back((uint64_t)sqlite3_column_int64(st, 6));
            size.push_back((uint64_t)sqlite3_column_int64(st, 7));
          }
          sqlite3_finalize(st);
          if (variants.size() == M) indexed = true;
          else { LOG.warn("%s lists %zu variants but the BGEN header says %u; ignoring the index", bgi.c_str(), variants.size(), M); variants.clear(); start.clear(); size.clear(); }
        }
        sqlite3_close(db);
      }
      if (indexed) LOG.info("  using index %s", bgi.c_str());
    }
#endif
    if (!indexed) {
      FILE* f = fopen(path.c_str(), "rb");
      if (!f) fail("cannot open %s", path.c_str());
      uint64_t pos = 4 + (uint64_t)offset;
      std::vector<uint8_t> b;
      auto need = [&](size_t n) { b.resize(n); if (n && fread(b.data(), 1, n, f) != n) fail("%s: unexpected end of file while scanning variants", path.c_str()); };
      for (uint32_t j = 0; j < M; j++) {
        if (fseeko(f, (off_t)pos, SEEK_SET) != 0) fail("%s: seek error", path.c_str());
        uint64_t s0 = pos;
        VariantRec r;
        need(2); uint16_t l = rd16(b.data()); need(l); std::string vid((const char*)b.data(), l);
        need(2); l = rd16(b.data()); need(l); r.id.assign((const char*)b.data(), l);
        if (r.id.empty()) r.id = vid;
        need(2); l = rd16(b.data()); need(l); r.chr.assign((const char*)b.data(), l);
        need(4); r.pos = rd32(b.data());
        need(2); uint16_t K = rd16(b.data());
        uint64_t hl = 2 + vid.size() + 2 + (b.size() ? 0 : 0);
        (void)hl;
        std::vector<std::string> al;
        uint64_t consumed = 0;
        for (uint16_t a = 0; a < K; a++) { need(4); uint32_t la = rd32(b.data()); need(la); al.emplace_back((const char*)b.data(), la); consumed += 4 + la; }
        need(4);
        uint32_t C = rd32(b.data());
        uint64_t here = (uint64_t)ftello(f);
        r.a2 = K > 0 ? al[0] : "";
        r.a1 = K > 1 ? al[1] : "";
        for (uint16_t a = 2; a < K; a++) r.a1 += "," + al[a];
        variants.push_back(std::move(r));
        start.push_back(s0);
        size.push_back(here + C - s0);
        pos = here + C;
        if (pos > fsz) fail("%s: file is truncated", path.c_str());
      }
      fclose(f);
    }
  }
  void read_raw(const std::vector<size_t>& vidx, RawBlock& rb) override {
    size_t m = vidx.size();
    rb.vidx = vidx;
    rb.off.assign(m + 1, 0);
    for (size_t k = 0; k < m; k++) rb.off[k + 1] = rb.off[k] + (size_t)size[vidx[k]];
    rb.data.resize(rb.off[m]);
    if (m == 0) return;
    bool contig = true;
    for (size_t k = 0; k + 1 < m && contig; k++) contig = (start[vidx[k]] + size[vidx[k]] == start[vidx[k + 1]]);
    if (contig) pread_full(fd, rb.data.data(), rb.off[m], start[vidx[0]], path);
    else for (size_t k = 0; k < m; k++) pread_full(fd, rb.data.data() + rb.off[k], (size_t)size[vidx[k]], start[vidx[k]], path);
  }
  double hard_thr = 0.5;
  bool decode(const RawBlock& rb, size_t k, uint8_t* codes, float* dosage, float* info, DecodeScratch& sc) const override {
    const uint8_t* p = rb.data.data() + rb.off[k];
    const uint8_t* end = rb.data.data() + rb.off[k + 1];
    auto chk = [&](size_t n) { if (p + n > end) fail("bgen: truncated variant record"); };
    chk(2); p += 2 + rd16(p);
    chk(2); p += 2 + rd16(p);
    chk(2); p += 2 + rd16(p);
    chk(6); p += 4;
    uint16_t K = rd16(p); p += 2;
    for (uint16_t a = 0; a < K; a++) { chk(4); uint32_t la = rd32(p); p += 4; chk(la); p += la; }
    chk(4);
    uint32_t C = rd32(p); p += 4;
    chk(C);
    const uint8_t* d;
    size_t dl;
    if (compression == 0) { d = p; dl = C; }
    else {
      if (C < 4) fail("bgen: bad compressed block");
      uint32_t D = rd32(p);
      sc.buf.resize(D);
      if (compression == 1) {
#ifdef STREML_ZLIB
        uLongf out = D;
        if (uncompress(sc.buf.data(), &out, p + 4, C - 4) != Z_OK || out != D) fail("bgen: zlib decompression failed");
#elif defined(STREML_LIBDEFLATE)
        // one decompressor per thread, kept for the life of the thread
        static thread_local libdeflate_decompressor* dc = libdeflate_alloc_decompressor();
        size_t out = 0;
        if (!dc || libdeflate_zlib_decompress(dc, p + 4, C - 4, sc.buf.data(), D, &out) != LIBDEFLATE_SUCCESS || out != D) fail("bgen: zlib decompression failed");
#else
        fail("bgen: zlib support not compiled in");
#endif
      } else {
#ifdef STREML_ZSTD
        size_t out = ZSTD_decompress(sc.buf.data(), D, p + 4, C - 4);
        if (ZSTD_isError(out) || out != D) fail("bgen: zstd decompression failed");
#else
        fail("bgen: zstd support not compiled in");
#endif
      }
      d = sc.buf.data(); dl = D;
    }
    if (dl < 10) fail("bgen: truncated probability block");
    uint32_t n = rd32(d);
    uint16_t Kp = rd16(d + 4);
    if (n != N) fail("bgen: per-variant sample count mismatch");
    if (Kp != 2) return false;  // multi-allelic variants are skipped
    const uint8_t* pl = d + 8;
    if (dl < 10 + (size_t)N) fail("bgen: truncated probability block");
    uint8_t phased = d[8 + N], B = d[9 + N];
    if (B < 1 || B > 32 || phased > 1) fail("bgen: unsupported probability encoding");
    const uint8_t* q = d + 10 + N;
    size_t nbits = (size_t)2 * N * B;
    if (dl < 10 + (size_t)N + (nbits + 7) / 8) fail("bgen: truncated probability block");
    double sum = 0, sume2 = 0, sumd2 = 0;
    size_t nn = 0;
    const double inv = 1.0 / (double)(((uint64_t)1 << B) - 1);
    const uint64_t maskB = ((uint64_t)1 << B) - 1;
    for (size_t i = 0; i < N; i++) {
      double a, b;
      if (B == 8) { a = q[2 * i] * inv; b = q[2 * i + 1] * inv; }
      else {
        size_t bit = 2 * i * (size_t)B;
        uint64_t w = 0;
        size_t byte = bit >> 3, avail = (nbits + 7) / 8 - byte;
        memcpy(&w, q + byte, avail < 8 ? avail : 8);
        uint64_t va = (w >> (bit & 7)) & maskB;
        bit += B; byte = bit >> 3; avail = (nbits + 7) / 8 - byte; w = 0;
        memcpy(&w, q + byte, avail < 8 ? avail : 8);
        uint64_t vb = (w >> (bit & 7)) & maskB;
        a = (double)va * inv; b = (double)vb * inv;
      }
      uint8_t plb = pl[i];
      if ((plb & 0x80) || (plb & 0x3F) != 2) {
        codes[i] = 3;
        if (dosage) dosage[i] = NAN;
        continue;
      }
      double dos, e2;
      if (phased) { dos = (1 - a) + (1 - b); e2 = a * (1 - a) + b * (1 - b) + dos * dos; }
      else { double p2 = 1 - a - b; if (p2 < 0) p2 = 0; dos = b + 2 * p2; e2 = b + 4 * p2; }
      sum += dos; sume2 += e2; sumd2 += dos * dos; nn++;
      double r = std::floor(dos + 0.5);
      codes[i] = std::fabs(dos - r) > hard_thr ? 3 : (uint8_t)r;
      if (dosage) dosage[i] = (float)dos;
    }
    if (info) {
      if (nn == 0) *info = NAN;
      else {
        double th = sum / (2.0 * nn);
        *info = (th <= 0 || th >= 1) ? 1.0f : (float)(1.0 - (sume2 - sumd2) / (2.0 * nn * th * (1 - th)));
      }
    }
    return true;
  }
};
std::unique_ptr<GenoReader> open_bgen(const std::string& bgen_path, const std::string& sample_path) {
  std::unique_ptr<BgenReader> r(new BgenReader());
  r->open(bgen_path, sample_path);
  return r;
}

// ============================== loader ==============================
static bool chr_is_autosome(const std::string& c, int nauto) {
  std::string s = c;
  if (s.size() > 3 && (s.compare(0, 3, "chr") == 0 || s.compare(0, 3, "Chr") == 0)) s = s.substr(3);
  char* e = nullptr;
  long v = strtol(s.c_str(), &e, 10);
  return e != s.c_str() && *e == '\0' && v >= 1 && v <= nauto;
}

void load_genotypes(std::vector<std::unique_ptr<GenoReader>>& readers, const std::vector<uint32_t>& keep,
                    const LoadOptions& opt, GenoData& out) {
  double t0 = wall_time();
  if (readers.empty()) fail("no genotype input");
  const size_t nfile = readers[0]->samples.size(), nkeep = keep.size();
  for (auto& r : readers) {
    if (r->samples.size() != nfile) fail("genotype files have different numbers of samples");
    for (size_t i = 0; i < nfile; i += std::max<size_t>(1, nfile / 64))
      if (r->samples[i].iid != readers[0]->samples[i].iid) fail("genotype files have different sample orders");
  }
  bool any_dosage = false;
  for (auto& r : readers) {
    any_dosage = any_dosage || r->has_dosage;
    if (BgenReader* b = dynamic_cast<BgenReader*>(r.get())) b->hard_thr = opt.hard_call_threshold;
  }
  const bool dosage8 = opt.keep_dosage && any_dosage;
  bool keep_all = (nkeep == nfile);
  for (size_t i = 0; i < nkeep && keep_all; i++) keep_all = (keep[i] == i);
  out.N = nkeep;
  out.samples.resize(nkeep);
  for (size_t i = 0; i < nkeep; i++) out.samples[i] = readers[0]->samples[keep[i]];
  out.store.init(nkeep, dosage8, opt.on_disk, opt.cache_path);
  const size_t bpv = out.store.bpv;
  // out-of-core with PLINK .bed input and every sample kept: the .bed files themselves serve as the store
  bool direct = opt.on_disk && !dosage8 && keep_all && par::size() == 1 && readers.size() <= 255;
  for (auto& r : readers) direct = direct && r->kind == "bed";
  if (direct) {
    std::vector<std::string> beds;
    for (auto& r : readers) beds.push_back(r->path);
    out.store.init_direct(beds);
  }
  const size_t bed_bpv = (nfile + 3) / 4;

  // candidate variants after static filters
  struct Cand { int rd; size_t v; };
  std::vector<Cand> cands;
  const GenoFilter& F = opt.filter;
  size_t n_total = 0;
  for (size_t r = 0; r < readers.size(); r++) {
    const std::vector<VariantRec>& vs = readers[r]->variants;
    n_total += vs.size();
    for (size_t j = 0; j < vs.size(); j++) {
      const VariantRec& v = vs[j];
      if (F.has_extract && !F.extract.count(v.id)) continue;
      if (!F.exclude.empty() && F.exclude.count(v.id)) continue;
      if (!F.chr.empty() && v.chr != F.chr) continue;
      if (F.autosome && !chr_is_autosome(v.chr, F.autosome_num)) continue;
      cands.push_back({(int)r, j});
    }
  }
  size_t n_cand_global = cands.size();
  if (par::size() > 1) {
    size_t lo = cands.size() * (size_t)par::rank() / (size_t)par::size(), hi = cands.size() * (size_t)(par::rank() + 1) / (size_t)par::size();
    cands = std::vector<Cand>(cands.begin() + (long)lo, cands.begin() + (long)hi);
  }
  LOG.info("Genotypes: %zu samples in file, %zu kept; %zu variants in file(s), %zu after list/chromosome filters", nfile, nkeep, n_total, n_cand_global);
  LOG.info("  storage: %s, %s (%s per variant)", dosage8 ? "8-bit dosages" : "2-bit hard calls",
           direct ? "out-of-core, common variants read from the .bed in every pass (no copy; only carrier lists are cached)" : (opt.on_disk ? "out-of-core cache" : "in memory"), fmt_bytes((double)bpv).c_str());

  // blocks
  struct Blk { int rd; std::vector<size_t> v; };
  std::vector<Blk> blocks;
  for (size_t c = 0; c < cands.size();) {
    Blk b;
    b.rd = cands[c].rd;
    while (c < cands.size() && cands[c].rd == b.rd && b.v.size() < opt.block_vars) b.v.push_back(cands[c++].v);
    blocks.push_back(std::move(b));
  }

  struct VStat { float freq, miss, info; uint8_t pass, reason, sparse, flip; };
  uint8_t flip_tab[256];  // swaps genotype codes 0 <-> 2 (count the other allele)
  for (int b = 0; b < 256; b++) {
    uint8_t o = 0;
    for (int q = 0; q < 4; q++) { int c = (b >> (2 * q)) & 3; c = c == 0 ? 2 : (c == 2 ? 0 : c); o |= (uint8_t)(c << (2 * q)); }
    flip_tab[b] = o;
  }
  const bool allow_sparse = !dosage8 && opt.sparse_threshold > 0 && nkeep < ((size_t)1 << 30);
  uint64_t why[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  uint32_t cnt_tab[256];
  for (int b = 0; b < 256; b++) {
    uint32_t c[4] = {0, 0, 0, 0};
    for (int q = 0; q < 4; q++) c[(b >> (2 * q)) & 3]++;
    cnt_tab[b] = c[0] | (c[1] << 8) | (c[2] << 16) | (c[3] << 24);
  }
  // One parallel loop over small runs of consecutive variants. Every thread reads AND decodes its own run (pread is
  // thread-safe) into private buffers; the bookkeeping that fixes the order of the variants (index assignment,
  // metadata, carrier lists) is an "ordered" section, so it overlaps with the decoding done by the other threads;
  // the dense rows are copied into the store after that section, again concurrently.
  const size_t SUB = 32;
  struct Run { int rd; size_t blk, c0, n; };
  std::vector<Run> runs;
  for (size_t bi = 0; bi < blocks.size(); bi++)
    for (size_t c0 = 0; c0 < blocks[bi].v.size(); c0 += SUB) runs.push_back({blocks[bi].rd, bi, c0, std::min(SUB, blocks[bi].v.size() - c0)});
  if (!opt.on_disk) out.store.slabs.reserve(cands.size() / std::max<size_t>(out.store.slab_vars, 1) + 2);  // rows are filled while later slabs are added
  std::string err;
#pragma omp parallel
  {
    RawBlock rb;
    DecodeScratch sc;
    std::vector<float> dosb;
    std::vector<uint8_t> buf(SUB * bpv);
    std::vector<VStat> vst(SUB);
    std::vector<std::vector<uint32_t>> ents(SUB);
    std::vector<size_t> dense_k;
#pragma omp for schedule(dynamic, 1) ordered
    for (size_t ri = 0; ri < runs.size(); ri++) {
      const Run& run = runs[ri];
      GenoReader& rd = *readers[(size_t)run.rd];
      const std::vector<size_t>& vlist = blocks[run.blk].v;
      const size_t m = run.n;
      bool good = true;
      try {
        std::vector<size_t> sub(vlist.begin() + (long)run.c0, vlist.begin() + (long)(run.c0 + m));
        rd.read_raw(sub, rb);
        for (size_t k = 0; k < m; k++) {
          uint8_t* pk = buf.data() + k * bpv;
          memset(pk, 0xFF, bpv);
          double nobs = 0, alt = 0;
          float info = NAN;
          bool ok = true;
          if (!dosage8 && keep_all && rd.decode_packed(rb, k, pk, bpv)) {
            uint64_t c0 = 0, c1 = 0, c2 = 0;
            size_t nb = (nkeep + 3) / 4;
            for (size_t b = 0; b < nb; b++) { uint32_t c = cnt_tab[pk[b]]; c0 += c & 255; c1 += (c >> 8) & 255; c2 += (c >> 16) & 255; }
            nobs = (double)(c0 + c1 + c2);
            alt = (double)(c1 + 2 * c2);
          } else {
            sc.codes.resize(nfile);
            float* dos = nullptr;
            if (dosage8) { dosb.resize(nfile); dos = dosb.data(); }
            ok = rd.decode(rb, k, sc.codes.data(), dos, &info, sc);
            if (ok) {
              if (dosage8) {
                for (size_t i = 0; i < nkeep; i++) {
                  float d = dos[keep[i]];
                  if (d != d) { pk[i] = 255; continue; }
                  int c = (int)std::lround((double)d * 127.0);
                  c = c < 0 ? 0 : (c > 254 ? 254 : c);
                  pk[i] = (uint8_t)c;
                  nobs += 1; alt += c * (1.0 / 127.0);
                }
              } else {
                uint64_t cc[4] = {0, 0, 0, 0};
                memset(pk, 0, (nkeep + 3) / 4);
                for (size_t i = 0; i < nkeep; i++) {
                  uint8_t c = sc.codes[keep[i]];
                  cc[c]++;
                  pk[i >> 2] |= (uint8_t)(c << (2 * (i & 3)));
                }
                for (size_t i = nkeep; i < 4 * ((nkeep + 3) / 4); i++) pk[i >> 2] |= (uint8_t)(3 << (2 * (i & 3)));
                nobs = (double)(cc[0] + cc[1] + cc[2]);
                alt = (double)(cc[1] + 2 * cc[2]);
              }
            }
          }
          VStat& s = vst[k];
          s = VStat{0, 0, 0, 0, 0, 0, 0};
          if (!ok) { s.reason = 1; continue; }
          if (nobs <= 0) { s.reason = 2; continue; }
          double f = alt / (2.0 * nobs), maf = f < 0.5 ? f : 1 - f, mac = std::min(alt, 2.0 * nobs - alt), miss = 1.0 - nobs / (double)nkeep;
          s.freq = (float)f; s.miss = (float)miss; s.info = info;
          if (!(maf > 0) || mac < 0.5) s.reason = 3;                    // monomorphic
          else if (maf < F.min_maf || maf > F.max_maf) s.reason = 4;
          else if (mac < F.min_mac) s.reason = 5;
          else if (miss > F.max_miss) s.reason = 6;
          else if (F.min_info > 0 && info == info && info < F.min_info) s.reason = 7;
          else s.pass = 1;
          // rare variants: store only the carriers (non-zero codes) when that is smaller and faster than 2 bits per sample
          if (s.pass && allow_sparse) {
            const double lim = opt.sparse_threshold * (double)nkeep, nmiss = (double)nkeep - nobs;
            if (f > 0.5 && (2.0 * nobs - alt) + nmiss <= lim) {
              // the counted allele is the common one: count the other allele instead (the GRM is invariant to this)
              for (size_t b = 0; b < (nkeep + 3) / 4; b++) pk[b] = flip_tab[pk[b]];
              for (size_t i = nkeep; i < 4 * ((nkeep + 3) / 4); i++) pk[i >> 2] |= (uint8_t)(3 << (2 * (i & 3)));
              s.flip = 1;
              s.freq = (float)(1.0 - f);
              alt = 2.0 * nobs - alt;
            }
            if ((alt <= nobs ? alt : 2.0 * nobs) + nmiss <= 2 * lim) {  // cheap bound first, exact count after extraction
              extract_entries(pk, nkeep, ents[k]);
              if ((double)ents[k].size() <= lim) s.sparse = 1;
            }
          }
        }
      } catch (const std::exception& e) {
        good = false;
#pragma omp critical(streml_load_err)
        if (err.empty()) err = e.what();
      }
      dense_k.clear();
      size_t dense_base = 0;
#pragma omp ordered
      {
        if (good && err.empty()) {
          try {
            {
              size_t nd = 0;
              for (size_t k = 0; k < m; k++) if (vst[k].pass && !vst[k].sparse) nd++;
              dense_base = out.store.reserve_dense(nd);
            }
            for (size_t k = 0; k < m; k++) {
              const VStat& s = vst[k];
              if (!s.pass) { why[s.reason]++; continue; }
              if (s.sparse) out.add_variant_sparse(ents[k].data(), ents[k].size());
              else {
                if (direct) out.store.set_row_source(dense_base + dense_k.size(), run.rd, 3 + (uint64_t)vlist[run.c0 + k] * bed_bpv);
                out.note_dense(dense_base + dense_k.size());
                dense_k.push_back(k);
              }
              const VariantRec& v = rd.variants[vlist[run.c0 + k]];
              out.chr.push_back(v.chr); out.id.push_back(v.id); out.pos.push_back(v.pos);
              out.a1.push_back(s.flip ? v.a2 : v.a1); out.a2.push_back(s.flip ? v.a1 : v.a2);
              out.freq.push_back(s.freq); out.miss.push_back(s.miss); out.info.push_back(s.info);
              double f = s.freq;
              out.mu.push_back((float)(2 * f));
              out.scale.push_back((float)(1.0 / std::sqrt(2 * f * (1 - f))));
            }
          } catch (const std::exception& e) {
#pragma omp critical(streml_load_err)
            if (err.empty()) err = e.what();
            dense_k.clear();
          }
        }
      }
      try {
        for (size_t r = 0; r < dense_k.size(); r++) out.store.write_row(dense_base + r, buf.data() + dense_k[r] * bpv);
      } catch (const std::exception& e) {
#pragma omp critical(streml_load_err)
        if (err.empty()) err = e.what();
      }
    }
  }
  if (!err.empty()) fail("%s", err.c_str());
  out.store.finalize();
  out.weight.assign(out.M(), 1.0);
  out.ldscore.assign(out.M(), 0.0);
  out.set_single_group();
  uint64_t mg = out.M();
  par::sum_u64(&mg, 1);
  par::sum_u64(why, 8);
  out.M_global = mg;
  out.finalize_groups();
  uint64_t st_cnt[3] = {out.store.M, out.store.Ms, (uint64_t)out.store.bytes()};
  par::sum_u64(st_cnt, 3);
  if (st_cnt[1] > 0)
    LOG.info("  %llu common variants stored densely (2 bits per genotype), %llu rare variants stored as carrier lists (%.1f%% of the memory "
             "an all-dense store would need)", (unsigned long long)st_cnt[0], (unsigned long long)st_cnt[1], 100.0 * (double)st_cnt[2] / ((double)mg * (double)bpv));
  LOG.info("  %llu variants loaded in %.1f s (%s); excluded: %llu monomorphic/all-missing, %llu MAF, %llu MAC, %llu missingness, %llu INFO, %llu unsupported",
           (unsigned long long)mg, wall_time() - t0, fmt_bytes((double)st_cnt[2]).c_str(), (unsigned long long)(why[2] + why[3]),
           (unsigned long long)why[4], (unsigned long long)why[5], (unsigned long long)why[6], (unsigned long long)why[7], (unsigned long long)why[1]);
  if (mg == 0) fail("no variants remain after filtering");
}

}  // namespace streml
