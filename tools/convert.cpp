// streml-convert: test utility that re-encodes a PLINK1 fileset as PLINK2 .pgen or BGEN v1.2/v1.3.
// The writers are implemented independently of streml's readers (straight from the published format
// specifications) and deliberately exercise many encodings: all pgen hard-call record types (plain 2-bit, 1-bit,
// difflists, LD-compressed / inverted), pgen dosage tracks, BGEN with zlib / zstd / no compression, arbitrary
// bit depths, phased and unphased probabilities, plus a bgenix-style .bgi index.
#include "geno_io.hpp"
#include <algorithm>
#include <map>
#include <zlib.h>
#ifdef STREML_ZSTD
#include <zstd.h>
#endif
#ifdef STREML_SQLITE
#include <sqlite3.h>
#endif

using namespace streml;

static void put_varint(std::vector<uint8_t>& o, uint32_t v) {
  while (v >= 128) { o.push_back((uint8_t)(v | 128)); v >>= 7; }
  o.push_back((uint8_t)v);
}
static void put_le(std::vector<uint8_t>& o, uint64_t v, int nbytes) { for (int b = 0; b < nbytes; b++) o.push_back((uint8_t)(v >> (8 * b))); }
static uint32_t id_bytes(uint32_t n) { return n < 256 ? 1 : n < 65536 ? 2 : n < 16777216 ? 3 : 4; }

// difflist per the .pgen specification: count, group-start ids, group byte lengths (minus 63), 2-bit payload, deltas
static void put_difflist(std::vector<uint8_t>& o, uint32_t N, const std::vector<uint32_t>& ids, const std::vector<uint8_t>* vals) {
  uint32_t len = (uint32_t)ids.size();
  put_varint(o, len);
  if (!len) return;
  uint32_t sb = id_bytes(N), ng = (len + 63) / 64;
  for (uint32_t g = 0; g < ng; g++) put_le(o, ids[(size_t)g * 64], (int)sb);
  std::vector<std::vector<uint8_t>> deltas(ng);
  for (uint32_t g = 0; g < ng; g++) {
    uint32_t cnt = std::min<uint32_t>(64, len - g * 64);
    for (uint32_t k = 1; k < cnt; k++) put_varint(deltas[g], ids[(size_t)g * 64 + k] - ids[(size_t)g * 64 + k - 1]);
  }
  for (uint32_t g = 0; g + 1 < ng; g++) o.push_back((uint8_t)(deltas[g].size() - 63));
  if (vals) {
    std::vector<uint8_t> pk((len + 3) / 4, 0);
    for (uint32_t k = 0; k < len; k++) pk[k >> 2] |= (uint8_t)((*vals)[k] << (2 * (k & 3)));
    o.insert(o.end(), pk.begin(), pk.end());
  }
  for (uint32_t g = 0; g < ng; g++) o.insert(o.end(), deltas[g].begin(), deltas[g].end());
}

int main(int argc, char** argv) {
  streml::port::binary_stdio();
  try {
    std::map<std::string, std::string> o;
    for (int i = 1; i < argc; i++) {
      std::string a = argv[i];
      if (a.rfind("--", 0) == 0) { std::string k = a.substr(2); if (i + 1 < argc && std::string(argv[i + 1]).rfind("--", 0) != 0) o[k] = argv[++i]; else o[k] = "1"; }
    }
    if (!o.count("bed") || !o.count("out") || !o.count("to")) {
      printf("streml-convert --bed P --out Q --to pgen|pgen-fixed|bgen [--dosage-noise x] [--comp zlib|zstd|none] [--bits 8] [--phased] [--bgi] [--seed s]\n");
      return 1;
    }
    std::unique_ptr<GenoReader> rd = open_bed(o["bed"]);
    const std::string out = o["out"], to = o["to"];
    const uint32_t N = (uint32_t)rd->samples.size(), M = (uint32_t)rd->variants.size();
    const double noise = o.count("dosage-noise") ? atof(o["dosage-noise"].c_str()) : 0.0;
    Xoshiro rng(o.count("seed") ? (uint64_t)atol(o["seed"].c_str()) : 5);
    std::vector<uint8_t> codes(N);
    DecodeScratch sc;
    RawBlock rb;
    // expected dosage per variant (for validation): written to <out>.expect  (id, sum of dosages, n non-missing)
    FILE* fe = fopen((out + ".expect").c_str(), "w");
    if (to == "pgen" || to == "pgen-fixed") {
      FILE* f = fopen((out + ".pvar").c_str(), "w");
      fprintf(f, "##fileformat=VCFv4.2\n#CHROM\tPOS\tID\tREF\tALT\n");
      for (const VariantRec& v : rd->variants) fprintf(f, "%s\t%u\t%s\t%s\t%s\n", v.chr.c_str(), v.pos, v.id.c_str(), v.a2.c_str(), v.a1.c_str());
      fclose(f);
      f = fopen((out + ".psam").c_str(), "w");
      fprintf(f, "#FID\tIID\tSEX\n");
      for (const SampleId& s : rd->samples) fprintf(f, "%s\t%s\tNA\n", s.fid.c_str(), s.iid.c_str());
      fclose(f);
      const bool fixed = to == "pgen-fixed";
      const bool with_dosage = noise > 0;
      std::vector<std::vector<uint8_t>> recs(M);
      std::vector<uint8_t> types(M, 0), base;
      std::map<int, int> type_count;
      for (uint32_t j = 0; j < M; j++) {
        rd->read_raw({j}, rb);
        rd->decode(rb, 0, codes.data(), nullptr, nullptr, sc);
        std::vector<uint8_t>& r = recs[j];
        uint32_t cnt[4] = {0, 0, 0, 0};
        for (uint32_t i = 0; i < N; i++) cnt[codes[i]]++;
        auto plain = [&]() { r.assign((N + 3) / 4, 0); for (uint32_t i = 0; i < N; i++) r[i >> 2] |= (uint8_t)(codes[i] << (2 * (i & 3))); };
        uint8_t type = 0;
        if (fixed) plain();
        else {
          const uint32_t maxdl = N / 8;
          int want = (int)(j % 5);  // rotate preferred encodings
          bool done = false;
          // LD-compressed against the most recent non-LD record
          if (!done && (want == 0 || want == 1) && !base.empty() && (j % 65536) != 0) {
            for (int inv = 0; inv < 2 && !done; inv++) {
              std::vector<uint32_t> ids; std::vector<uint8_t> vals;
              for (uint32_t i = 0; i < N; i++) {
                uint8_t target = codes[i];
                if (inv) target = target == 0 ? 2 : (target == 2 ? 0 : target);  // value before the final flip
                if (base[i] != target) { ids.push_back(i); vals.push_back(target); }
              }
              if (ids.size() <= maxdl && (int)(want == 1) == inv) { put_difflist(r, N, ids, &vals); type = inv ? 3 : 2; done = true; }
            }
          }
          // simple difflist against the most common value
          if (!done && want != 4) {
            int common = 0;
            for (int c = 1; c < 4; c++) if (cnt[c] > cnt[common]) common = c;
            if (common != 1 && N - cnt[common] <= maxdl) {
              std::vector<uint32_t> ids; std::vector<uint8_t> vals;
              for (uint32_t i = 0; i < N; i++) if (codes[i] != common) { ids.push_back(i); vals.push_back(codes[i]); }
              put_difflist(r, N, ids, &vals);
              type = (uint8_t)(4 + common);
              done = true;
            }
          }
          // 1-bit + difflist: two most common values
          if (!done && want != 3) {
            int a = 0;
            for (int c = 1; c < 4; c++) if (cnt[c] > cnt[a]) a = c;
            int b = a == 0 ? 1 : 0;
            for (int c = 0; c < 4; c++) if (c != a && cnt[c] > cnt[b]) b = c;
            int lo = std::min(a, b), hi = std::max(a, b);
            if (N - cnt[lo] - cnt[hi] <= maxdl) {
              r.push_back((uint8_t)(lo * 4 + (hi - lo)));
              std::vector<uint8_t> bits((N + 7) / 8, 0);
              std::vector<uint32_t> ids; std::vector<uint8_t> vals;
              for (uint32_t i = 0; i < N; i++) {
                if (codes[i] == hi) bits[i >> 3] |= (uint8_t)(1 << (i & 7));
                else if (codes[i] != lo) { ids.push_back(i); vals.push_back(codes[i]); }
              }
              r.insert(r.end(), bits.begin(), bits.end());
              put_difflist(r, N, ids, &vals);
              type = 1;
              done = true;
            }
          }
          if (!done) { plain(); type = 0; }
          if ((type & 6) != 2) base = codes;
        }
        type_count[type]++;
        // optional dosage track
        double dsum = 0; uint32_t dn = 0;
        if (with_dosage) {
          std::vector<uint16_t> dv(N);
          std::vector<uint8_t> has(N, 0);
          for (uint32_t i = 0; i < N; i++) {
            if (codes[i] == 3) { dv[i] = 65535; continue; }
            double d = codes[i];
            if (rng.uniform() < 0.5) { d += noise * (rng.uniform() - 0.5); d = std::min(2.0, std::max(0.0, d)); has[i] = 1; }
            dv[i] = (uint16_t)std::lround(d * 16384.0);
            dsum += dv[i] / 16384.0; dn++;
          }
          int dmode = fixed ? 2 : (int)(j % 3);
          if (dmode == 0) {  // dosage list
            std::vector<uint32_t> ids;
            for (uint32_t i = 0; i < N; i++) if (has[i]) ids.push_back(i);
            put_difflist(r, N, ids, nullptr);
            for (uint32_t i : ids) put_le(r, dv[i], 2);
            type |= 0x20;
          } else if (dmode == 2) {  // unconditional
            for (uint32_t i = 0; i < N; i++) put_le(r, dv[i], 2);
            type |= 0x40;
          } else {  // bitarray
            std::vector<uint8_t> bits((N + 7) / 8, 0);
            for (uint32_t i = 0; i < N; i++) if (has[i]) bits[i >> 3] |= (uint8_t)(1 << (i & 7));
            r.insert(r.end(), bits.begin(), bits.end());
            for (uint32_t i = 0; i < N; i++) if (has[i]) put_le(r, dv[i], 2);
            type |= 0x60;
          }
        } else {
          for (uint32_t i = 0; i < N; i++) if (codes[i] != 3) { dsum += codes[i]; dn++; }
        }
        types[j] = type;
        fprintf(fe, "%s\t%.6f\t%u\n", rd->variants[j].id.c_str(), dsum, dn);
      }
      f = fopen((out + ".pgen").c_str(), "wb");
      std::vector<uint8_t> h;
      h.push_back(0x6c); h.push_back(0x1b);
      if (fixed) {
        h.push_back(with_dosage ? 0x03 : 0x02);
        put_le(h, M, 4); put_le(h, N, 4);
        h.push_back(0x40);
        fwrite(h.data(), 1, h.size(), f);
      } else {
        h.push_back(0x10);
        put_le(h, M, 4); put_le(h, N, 4);
        const int len_bytes = 4;
        const bool type8 = with_dosage;
        h.push_back((uint8_t)((len_bytes - 1) | (type8 ? 4 : 0) | 0x40));
        uint64_t nblk = ((uint64_t)M + 65535) / 65536;
        uint64_t hsize = 12 + nblk * 8;
        for (uint64_t b = 0; b < nblk; b++) { uint32_t n = (uint32_t)std::min<uint64_t>(65536, M - b * 65536); hsize += (type8 ? n : (n + 1) / 2) + (uint64_t)n * len_bytes; }
        uint64_t pos = hsize;
        for (uint64_t b = 0; b < nblk; b++) { put_le(h, pos, 8); uint32_t n = (uint32_t)std::min<uint64_t>(65536, M - b * 65536); for (uint32_t k = 0; k < n; k++) pos += recs[b * 65536 + k].size(); }
        for (uint64_t b = 0; b < nblk; b++) {
          uint32_t n = (uint32_t)std::min<uint64_t>(65536, M - b * 65536);
          if (type8) for (uint32_t k = 0; k < n; k++) h.push_back(types[b * 65536 + k]);
          else { std::vector<uint8_t> t4((n + 1) / 2, 0); for (uint32_t k = 0; k < n; k++) t4[k >> 1] |= (uint8_t)(types[b * 65536 + k] << (4 * (k & 1))); h.insert(h.end(), t4.begin(), t4.end()); }
          for (uint32_t k = 0; k < n; k++) put_le(h, recs[b * 65536 + k].size(), len_bytes);
        }
        if (h.size() != hsize) fail("internal: pgen header size mismatch");
        fwrite(h.data(), 1, h.size(), f);
      }
      for (uint32_t j = 0; j < M; j++) fwrite(recs[j].data(), 1, recs[j].size(), f);
      fclose(f);
      std::string tc;
      for (auto& kv : type_count) tc += strprintf(" type%d:%d", kv.first, kv.second);
      printf("streml-convert: wrote %s.pgen (%s%s; main-track record types:%s)\n", out.c_str(), fixed ? "fixed-width" : "variable-width", with_dosage ? ", with dosage tracks" : "", tc.c_str());
    } else if (to == "bgen") {
      const std::string comp = o.count("comp") ? o["comp"] : "zlib";
      const int bits = o.count("bits") ? atoi(o["bits"].c_str()) : 8;
      const bool phased = o.count("phased") > 0;
      const uint32_t cflag = comp == "none" ? 0 : (comp == "zlib" ? 1 : 2);
#ifndef STREML_ZSTD
      if (cflag == 2) fail("built without zstd");
#endif
      FILE* f = fopen((out + ".sample").c_str(), "w");
      fprintf(f, "ID_1 ID_2 missing\n0 0 0\n");
      for (const SampleId& s : rd->samples) fprintf(f, "%s %s 0\n", s.fid.c_str(), s.iid.c_str());
      fclose(f);
      f = fopen((out + ".bgen").c_str(), "wb");
      std::vector<uint8_t> h;
      const uint32_t LH = 20;
      put_le(h, LH, 4);            // offset: header only, no sample identifier block
      put_le(h, LH, 4); put_le(h, M, 4); put_le(h, N, 4);
      h.push_back('b'); h.push_back('g'); h.push_back('e'); h.push_back('n');
      put_le(h, cflag | (2u << 2), 4);
      fwrite(h.data(), 1, h.size(), f);
      uint64_t fpos = h.size();
      struct Ix { uint64_t start, size; };
      std::vector<Ix> index(M);
      const uint64_t maxv = (bits == 32) ? 0xFFFFFFFFull : (((uint64_t)1 << bits) - 1);
      for (uint32_t j = 0; j < M; j++) {
        rd->read_raw({j}, rb);
        rd->decode(rb, 0, codes.data(), nullptr, nullptr, sc);
        const VariantRec& v = rd->variants[j];
        std::vector<uint8_t> rec;
        auto put_str16 = [&](const std::string& s) { put_le(rec, s.size(), 2); rec.insert(rec.end(), s.begin(), s.end()); };
        put_str16(v.id + "_vid"); put_str16(v.id); put_str16(v.chr);
        put_le(rec, v.pos, 4); put_le(rec, 2, 2);
        put_le(rec, v.a2.size(), 4); rec.insert(rec.end(), v.a2.begin(), v.a2.end());  // allele 1 (not counted)
        put_le(rec, v.a1.size(), 4); rec.insert(rec.end(), v.a1.begin(), v.a1.end());  // allele 2 (counted)
        std::vector<uint8_t> d;
        put_le(d, N, 4); put_le(d, 2, 2); d.push_back(2); d.push_back(2);
        for (uint32_t i = 0; i < N; i++) d.push_back(codes[i] == 3 ? 0x82 : 0x02);
        d.push_back(phased ? 1 : 0); d.push_back((uint8_t)bits);
        // probabilities, packed little-endian with 'bits' bits each
        std::vector<uint8_t> pb(((size_t)2 * N * bits + 7) / 8, 0);
        size_t bitpos = 0;
        auto put_bits = [&](uint64_t val) { for (int b = 0; b < bits; b++, bitpos++) if ((val >> b) & 1) pb[bitpos >> 3] |= (uint8_t)(1 << (bitpos & 7)); };
        double dsum = 0, e2sum = 0, d2sum = 0; uint32_t dn = 0;
        for (uint32_t i = 0; i < N; i++) {
          if (codes[i] == 3) { put_bits(0); put_bits(0); continue; }
          int gcount = codes[i];  // count of allele 2
          double dos, e2;
          if (!phased) {
            // probabilities (AA, AB, BB) with A = allele 1: genotype with gcount copies of allele 2 gets most mass
            double e = noise > 0 ? noise * rng.uniform() : 0.0;
            double p[3] = {e / 2, e / 2, e / 2};
            p[gcount] = 1 - e;
            uint64_t q0 = (uint64_t)std::llround(p[0] * (double)maxv), q1 = (uint64_t)std::llround(p[1] * (double)maxv);
            if (q0 + q1 > maxv) q1 = maxv - q0;
            put_bits(q0); put_bits(q1);
            double a = (double)q0 / (double)maxv, b = (double)q1 / (double)maxv, c = 1 - a - b;
            dos = b + 2 * c; e2 = b + 4 * c;
          } else {
            // haplotype probabilities of allele 1
            int h1 = gcount >= 1 ? 1 : 0, h2 = gcount == 2 ? 1 : 0;  // allele-2 indicators
            double e1 = noise > 0 ? noise * rng.uniform() : 0.0, e2n = noise > 0 ? noise * rng.uniform() : 0.0;
            double a1 = h1 ? e1 : 1 - e1, a2 = h2 ? e2n : 1 - e2n;  // P(allele 1) per haplotype
            uint64_t q0 = (uint64_t)std::llround(a1 * (double)maxv), q1 = (uint64_t)std::llround(a2 * (double)maxv);
            put_bits(q0); put_bits(q1);
            double a = (double)q0 / (double)maxv, b = (double)q1 / (double)maxv;
            dos = (1 - a) + (1 - b); e2 = a * (1 - a) + b * (1 - b) + dos * dos;
          }
          dsum += dos; e2sum += e2; d2sum += dos * dos; dn++;
        }
        d.insert(d.end(), pb.begin(), pb.end());
        if (cflag == 0) { put_le(rec, d.size(), 4); rec.insert(rec.end(), d.begin(), d.end()); }
        else {
          std::vector<uint8_t> cb;
          if (cflag == 1) { uLongf cl = compressBound(d.size()); cb.resize(cl); if (compress2(cb.data(), &cl, d.data(), d.size(), 6) != Z_OK) fail("zlib"); cb.resize(cl); }
          else {
#ifdef STREML_ZSTD
            size_t cl = ZSTD_compressBound(d.size()); cb.resize(cl); cl = ZSTD_compress(cb.data(), cl, d.data(), d.size(), 3); if (ZSTD_isError(cl)) fail("zstd"); cb.resize(cl);
#endif
          }
          put_le(rec, cb.size() + 4, 4); put_le(rec, d.size(), 4);
          rec.insert(rec.end(), cb.begin(), cb.end());
        }
        fwrite(rec.data(), 1, rec.size(), f);
        index[j] = {fpos, rec.size()};
        fpos += rec.size();
        double th = dn ? dsum / (2.0 * dn) : 0, info = (dn && th > 0 && th < 1) ? 1.0 - (e2sum - d2sum) / (2.0 * dn * th * (1 - th)) : 1.0;
        fprintf(fe, "%s\t%.6f\t%u\t%.6f\n", v.id.c_str(), dsum, dn, info);
      }
      fclose(f);
      if (o.count("bgi")) {
#ifdef STREML_SQLITE
        std::string bgi = out + ".bgen.bgi";
        remove(bgi.c_str());
        sqlite3* db = nullptr;
        if (sqlite3_open(bgi.c_str(), &db) != SQLITE_OK) fail("cannot create %s", bgi.c_str());
        sqlite3_exec(db, "CREATE TABLE Variant (chromosome TEXT NOT NULL, position INT NOT NULL, rsid TEXT NOT NULL, number_of_alleles INT NOT NULL, "
                         "allele1 TEXT NOT NULL, allele2 TEXT NULL, file_start_position INT NOT NULL, size_in_bytes INT NOT NULL, "
                         "PRIMARY KEY (chromosome, position, rsid, allele1, allele2, file_start_position)) WITHOUT ROWID;", nullptr, nullptr, nullptr);
        sqlite3_exec(db, "BEGIN", nullptr, nullptr, nullptr);
        sqlite3_stmt* st = nullptr;
        sqlite3_prepare_v2(db, "INSERT INTO Variant VALUES (?,?,?,?,?,?,?,?)", -1, &st, nullptr);
        for (uint32_t j = 0; j < M; j++) {
          const VariantRec& v = rd->variants[j];
          sqlite3_bind_text(st, 1, v.chr.c_str(), -1, SQLITE_TRANSIENT);
          sqlite3_bind_int64(st, 2, v.pos);
          sqlite3_bind_text(st, 3, v.id.c_str(), -1, SQLITE_TRANSIENT);
          sqlite3_bind_int(st, 4, 2);
          sqlite3_bind_text(st, 5, v.a2.c_str(), -1, SQLITE_TRANSIENT);
          sqlite3_bind_text(st, 6, v.a1.c_str(), -1, SQLITE_TRANSIENT);
          sqlite3_bind_int64(st, 7, (sqlite3_int64)index[j].start);
          sqlite3_bind_int64(st, 8, (sqlite3_int64)index[j].size);
          sqlite3_step(st);
          sqlite3_reset(st);
        }
        sqlite3_finalize(st);
        sqlite3_exec(db, "COMMIT", nullptr, nullptr, nullptr);
        sqlite3_close(db);
#else
        fail("built without sqlite3");
#endif
      }
      printf("streml-convert: wrote %s.bgen (layout 2, %s, %d bits, %s%s)\n", out.c_str(), comp.c_str(), bits, phased ? "phased" : "unphased", o.count("bgi") ? ", with .bgi" : "");
    } else fail("unknown --to %s", to.c_str());
    fclose(fe);
  } catch (const std::exception& e) {
    fprintf(stderr, "Error: %s\n", e.what());
    return 1;
  }
  return 0;
}
