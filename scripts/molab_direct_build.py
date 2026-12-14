"""Reviewed molab-only SM120 build + correctness script (runs INSIDE a paired molab kernel; never on the laptop).

Edit SHA/TAG below for a new attempt (a unique scratch directory per attempt, never reused). It: downloads the pinned source
tarball from GitHub, builds with ONE nvcc process (explicit sm_120, no autodetect, no installs), inspects the ELF with readelf/nm
(cuobjdump is recorded NOT_RUN when absent), hashes the library after build / before smoke / before correctness / at the end
(must all match: nothing rebuilds in between) and prints one RECORD json line. Pin its sha256 with `atalla_pair.py exec`.
"""
import subprocess,os,hashlib,json,tarfile,urllib.request,sys,shutil,time,base64
SHA="c898fe2b941861bbc565a72f295822bc5262953a"
TAG="attempt1"
W=f"/tmp/atalla-sm120-{TAG}"; assert not os.path.exists(W), "scratch directory must be new"; os.makedirs(W)
def sh(c,t=900,env=None):
    r=subprocess.run(c,shell=True,capture_output=True,text=True,timeout=t,cwd=W,env=env); return r.returncode,(r.stdout+r.stderr)
def h(p): return hashlib.sha256(open(p,"rb").read()).hexdigest()
rec={"commit":SHA,"scratch":W}
rec["nvcc_version"]=sh("nvcc --version | tail -2")[1]; rec["gxx"]=sh("g++ --version | head -1")[1].strip()
tgz=f"{W}/src.tgz"; urllib.request.urlretrieve(f"https://codeload.github.com/Atalla-AI/atalla-cuda/tar.gz/{SHA}",tgz)
rec["source_tarball_sha256"]=h(tgz); rec["source_tarball_bytes"]=os.path.getsize(tgz)
with tarfile.open(tgz) as t:
    for m in t.getmembers():
        assert not m.name.startswith("/") and ".." not in m.name.split("/") and not m.issym() and not m.islnk(), m.name
    t.extractall(W,filter="data")
root=f"{W}/atalla-cuda-{SHA}"; assert os.path.isdir(root)
rec["source_files_sha256"]={p:h(f"{root}/{p}") for p in ("src/runtime/runtime.cu","src/kernels/row_fingerprint.cu","src/kernels/numeric_quality_scan.cu","include/atalla/atalla_cuda.h") if os.path.exists(f"{root}/{p}")}
b=f"{W}/build"; os.makedirs(b)
cmd=(f"nvcc -std=c++17 -gencode arch=compute_120,code=sm_120 -cudart static -Xcompiler -fPIC -shared -I {root}/include "
     f"-Xcompiler -ffile-prefix-map={root}=. {root}/src/runtime/runtime.cu {root}/src/kernels/row_fingerprint.cu {root}/src/kernels/numeric_quality_scan.cu -o {b}/libatalla_cuda.so")
rec["build_command"]=cmd; t0=time.time(); rc,out=sh(cmd); rec["build_rc"]=rc; rec["build_seconds"]=round(time.time()-t0,1); rec["build_output_tail"]=out[-600:]
lib=f"{b}/libatalla_cuda.so"
if rc==0:
    rec["bytes"]=os.path.getsize(lib); rec["sha256_after_build"]=h(lib)
    ins={}
    ins["file"]=sh(f"file {lib} 2>&1 | head -1")[1].strip()
    ins["readelf_header"]=sh(f"readelf -h {lib} | grep -E 'Class|Machine|Type'")[1]
    ins["dynamic"]=sh(f"readelf -d {lib} | grep -E 'NEEDED|SONAME|RPATH|RUNPATH'")[1]
    ins["glibc_max"]=sh(f"readelf -V {lib} | grep -o 'GLIBC_[0-9.]*' | sort -uV | tail -1")[1].strip()
    ins["glibcxx_max"]=sh(f"readelf -V {lib} | grep -o 'GLIBCXX_[0-9.]*' | sort -uV | tail -1")[1].strip()
    ins["exports"]=sh(f"nm -D --defined-only {lib} | grep ' atalla_'")[1]
    ins["cuobjdump"]="NOT_RUN: cuobjdump not installed in this molab session"
    ins["sm_target_evidence"]="compile flag only: -gencode arch=compute_120,code=sm_120 (no embedded-arch inspection)"
    rec["inspect"]=ins
    env=dict(os.environ,ATALLA_CUDA_LIBRARY=lib,ATALLA_GPU_TESTS="1",PYTHONPATH=f"{root}/python:{root}/tests",PYTHONDONTWRITEBYTECODE="1")
    rc1,o1=sh(f"python -m pytest -q -p no:cacheprovider {root}/tests/test_loader.py {root}/tests/test_reference.py",env=env,t=600); rec["cpu_tests_rc"]=rc1; rec["cpu_tests_tail"]=o1[-200:]
    rec["sha256_before_smoke"]=h(lib)
    rc2,o2=sh(f"python -m pytest -q -p no:cacheprovider {root}/tests/test_gpu.py -k 'special_values'",env=env,t=600); rec["smoke_rc"]=rc2; rec["smoke_tail"]=o2[-200:]
    rec["sha256_before_correctness"]=h(lib)
    rc3,o3=sh(f"python -m pytest -q -p no:cacheprovider {root}/tests/test_gpu.py",env=env,t=900); rec["correctness_rc"]=rc3; rec["correctness_tail"]=o3[-300:]
    rec["sha256_final"]=h(lib)
    rec["same_binary"]=len({rec[k] for k in ("sha256_after_build","sha256_before_smoke","sha256_before_correctness","sha256_final")})==1
    rec["gpu_mem_after"]=sh("nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader")[1].strip()
    open(f"{W}/record.json","w").write(json.dumps(rec,indent=1))
print("RECORD",json.dumps(rec))
if rc==0:
    print("LIB", lib)  # retrieve in <=200 KB chunks; the console truncates very large output
