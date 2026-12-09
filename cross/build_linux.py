"""streml for x86_64 Linux (glibc 2.17 or later), cross-built on a Windows PC with Zig's clang. A development tool.

    python -P cross/build_linux.py ZIG THIRD_PARTY LIBOMP_DIR [avx512]

ZIG          path of zig.exe
THIRD_PARTY  folder holding the sources of libdeflate/, zstd/ and sqlite/ (BGEN decompression and .bgi indexes)
LIBOMP_DIR   folder holding libomp.a for the target and include/omp.h
avx512       build cross/out/streml_avx512 (-march=skylake-avx512) instead of cross/out/streml (-march=haswell)

The C++ standard library, libomp, libdeflate, zstd and SQLite are linked in; the program needs only the C library of
the node. zlib is replaced by libdeflate (STREML_LIBDEFLATE), so compressed text output is not available in this build.
"""
import glob
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

if len(sys.argv) < 4:
    sys.exit(__doc__)
ZIG, TP, OMP = sys.argv[1], sys.argv[2], sys.argv[3]
AVX512 = len(sys.argv) > 4 and sys.argv[4] == "avx512"
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT = os.path.join(HERE, "out")
NAME = "streml_avx512" if AVX512 else "streml"
OBJ = os.path.join(OUT, "obj_" + NAME)
TARGET = "x86_64-linux-gnu.2.17"
ARCH = ["-march=skylake_avx512"] if AVX512 else ["-march=haswell"]


def main():
    os.makedirs(OBJ, exist_ok=True)
    inc = ["-I", os.path.join(ROOT, "src"), "-I", os.path.join(TP, "libdeflate"), "-I", os.path.join(TP, "zstd", "lib"),
           "-I", os.path.join(TP, "sqlite"), "-I", os.path.join(OMP, "include")]
    defs = ["-D_FILE_OFFSET_BITS=64", "-DNDEBUG", "-DSTREML_LIBDEFLATE", "-DSTREML_ZSTD", "-DSTREML_SQLITE"]
    jobs = []
    for s in sorted(glob.glob(os.path.join(ROOT, "src", "*.cpp"))):
        fast = ["-ffast-math", "-funroll-loops"] if os.path.basename(s) == "kernels.cpp" else []
        jobs.append((s, ["c++", "-target", TARGET, "-O3"] + ARCH + fast + ["-std=c++17", "-fopenmp", "-Wno-unused-result"] + defs + inc))
    c3 = ["cc", "-target", TARGET, "-O2"] + ARCH
    for s in sorted(glob.glob(os.path.join(TP, "libdeflate", "lib", "*.c"))) + [os.path.join(TP, "libdeflate", "lib", "x86", "cpu_features.c")]:
        jobs.append((s, c3 + ["-I", os.path.join(TP, "libdeflate")]))
    for d in ("common", "decompress", "compress"):
        for s in sorted(glob.glob(os.path.join(TP, "zstd", "lib", d, "*.c"))):
            jobs.append((s, c3 + ["-DZSTD_DISABLE_ASM"]))
    jobs.append((os.path.join(TP, "sqlite", "sqlite3.c"), c3 + ["-DSQLITE_THREADSAFE=0", "-DSQLITE_OMIT_LOAD_EXTENSION", "-DSQLITE_DEFAULT_MEMSTATUS=0"]))

    def compile_one(job):
        s, fl = job
        own = s.startswith(ROOT)
        rel = (os.path.relpath(s, ROOT) if own else "tp_" + os.path.relpath(s, TP)).replace(os.sep, "_").rsplit(".", 1)[0]
        o = os.path.join(OBJ, rel + ".o")
        if not own and os.path.exists(o) and os.path.getmtime(o) > os.path.getmtime(s):
            return s, 0, "", o   # third-party objects are kept; streml's own sources are always rebuilt
        p = subprocess.run([ZIG] + fl + ["-c", s, "-o", o], capture_output=True, text=True)
        return s, p.returncode, (p.stderr or "")[-4000:], o

    with ThreadPoolExecutor(max_workers=6) as ex:
        res = list(ex.map(compile_one, jobs))
    bad = [r for r in res if r[1] != 0]
    for s, rc, err, _ in bad:
        print(f"FAILED {s}:\n{err}")
    if bad:
        sys.exit(1)
    exe = os.path.join(OUT, NAME)
    cmd = [ZIG, "c++", "-target", TARGET] + ARCH + ["-fopenmp", "-s", "-o", exe] + [r[3] for r in res] + [os.path.join(OMP, "libomp.a"), "-lpthread", "-ldl", "-lm"]
    p = subprocess.run(cmd, capture_output=True, text=True)
    if p.returncode != 0:
        sys.exit("link failed:\n" + p.stderr[-4000:])
    print(f"{exe}: {os.path.getsize(exe):,} bytes")


if __name__ == "__main__":
    main()
