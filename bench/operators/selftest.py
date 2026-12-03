"""CPU self-test of the profiling/validation chain (no GPU or ncu needed).

Feeds recorded-format fixtures through the real parsers and the real
validator, including one deliberate disagreement, and checks the classifier's
thresholds directly. Run: ``python -m train.bench.operators selftest``.
"""

from __future__ import annotations

from .classify import classify_stage
from .ncu_parse import parse_details
from .spec import HardwarePeaks
from .validate import compare, render

NCU_DETAILS_CSV = '''"ID","Process ID","Process Name","Host Name","Kernel Name","Kernel Time","Context","Stream","Section Name","Metric Name","Metric Unit","Metric Value"
"0","1234","python","host","void chunk_fwd_kernel",,"0","7","GPU Speed Of Light Throughput","Duration","us","410.5"
"0","1234","python","host","void chunk_fwd_kernel",,"0","7","GPU Speed Of Light Throughput","Compute (SM) Throughput","%","12.4"
"0","1234","python","host","void chunk_fwd_kernel",,"0","7","GPU Speed Of Light Throughput","Memory Throughput","%","86.2"
"0","1234","python","host","void chunk_fwd_kernel",,"0","7","GPU Speed Of Light Throughput","DRAM Throughput","%","81.7"
"0","1234","python","host","void chunk_fwd_kernel",,"0","7","Memory Workload Analysis","Memory Throughput","Gbyte/s","1,464.9"
"0","1234","python","host","void chunk_fwd_kernel",,"0","7","Rule: High Overall Memory Latency","Description","","This kernel exhibits high memory latency"
"1","1234","python","host","void gemm_bf16_nn",,"0","7","GPU Speed Of Light Throughput","Duration","us","95.2"
"1","1234","python","host","void gemm_bf16_nn",,"0","7","GPU Speed Of Light Throughput","Compute (SM) Throughput","%","78.9"
"1","1234","python","host","void gemm_bf16_nn",,"0","7","GPU Speed Of Light Throughput","Memory Throughput","%","31.0"
"1","1234","python","host","void gemm_bf16_nn",,"0","7","GPU Speed Of Light Throughput","DRAM Throughput","%","28.4"
"1","1234","python","host","void gemm_bf16_nn",,"0","7","Memory Workload Analysis","Memory Throughput","Gbyte/s","510.1"
'''

NSYS_NVTX_CSV = '''"ID","Range","Instances","Total Time (ns)","Avg Time (ns)","Min Time (ns)","Max Time (ns)"
"0","bench:gdn2:module","5","2,700,000","540,000","530,000","560,000"
"1","bench:gdn2:core","5","2,052,500","410,500","400,000","425,000"
"2","bench:gdn2:qkv_proj","5","476,000","95,200","93,000","98,000"
'''

PEAKS = HardwarePeaks(flops=209.5e12, mem_bw=1792e9, source="fixture")


def run_selftest() -> bool:
    ok = True

    def check(name, cond, detail=""):
        nonlocal ok
        print(f"[{'PASS' if cond else 'FAIL'}] {name}" + (f" | {detail}" if detail else ""))
        ok = ok and cond

    # ---- classifier thresholds -------------------------------------------
    mem = classify_stage(flops=10**9, nbytes=10**9 * 50, seconds=1e-3, peaks=PEAKS)
    check("classify: high-AI/short → memory", mem.bound == "memory", mem.bound)
    comp = classify_stage(flops=10**12, nbytes=10**9, seconds=1e-3, peaks=PEAKS)
    check("classify: high-FLOP/low-bytes → compute", comp.bound == "compute", comp.bound)
    bal = classify_stage(flops=10**11, nbytes=8.55e8, seconds=1e-3, peaks=PEAKS)
    check("classify: mid ratio → balanced", bal.bound == "balanced",
          f"compute_frac={bal.compute_frac:.3f} mem_frac={bal.mem_frac:.3f}")
    tiny = classify_stage(flops=10**6, nbytes=10**6, seconds=1e-8, peaks=PEAKS)
    check("classify: sub-launch → launch-latency", tiny.bound == "launch-latency", tiny.bound)

    # ---- ncu parser -------------------------------------------------------
    records = parse_details(NCU_DETAILS_CSV, None)
    check("ncu: 2 kernels parsed", len(records) == 2, str([r.kernel for r in records]))
    if len(records) == 2:
        fwd, gemm = records
        check("ncu: memory-bound kernel fields",
              (fwd.compute_pct, fwd.memory_pct, fwd.dram_gbps) == (12.4, 86.2, 1464.9)
              and abs(fwd.duration_us - 410.5) < 1e-9,
              f"sm={fwd.compute_pct}% mem={fwd.memory_pct}% dram={fwd.dram_gbps}GB/s")
        check("ncu: fwd kernel verdict = memory", fwd.ncu_bound() == "memory", fwd.ncu_bound())
        check("ncu: gemm verdict = compute", gemm.ncu_bound() == "compute", gemm.ncu_bound())
        check("ncu: comma-number + rule note parsed",
              bool(fwd.rule_notes), str(fwd.rule_notes[:1]))

    # ---- validator: agreement + deliberate disagreement --------------------
    baseline = {"results": [{
        "case": "gdn2", "impl": "reference",
        "stages": [
            {"stage": "core", "bound": "memory", "p50": 4.5e-4, "p99": 4.7e-4,
             "gbps": 1400.0, "tflops": 3.0, "ai": 2},
            {"stage": "qkv_proj", "bound": "memory", "p50": 1.2e-4, "p99": 1.3e-4,
             "gbps": 900.0, "tflops": 40.0, "ai": 45},   # intentionally wrong
        ],
    }]}
    from .ncu_parse import StageNCU

    ncu_stages = {
        "core": StageNCU(stage="core", kernels=[r for r in records if "chunk_fwd" in r.kernel]),
        "qkv_proj": StageNCU(stage="qkv_proj", kernels=[r for r in records if "gemm" in r.kernel]),
    }
    verdicts = compare(baseline, ncu_stages)
    by_stage = {v.stage: v for v in verdicts}
    check("validate: core AGREEs with ncu (memory)",
          by_stage["core"].verdict == "AGREE", by_stage["core"].verdict)
    check("validate: wrong qkv_proj verdict is caught",
          by_stage["qkv_proj"].verdict == "DISAGREE", by_stage["qkv_proj"].verdict)
    check("validate: missing stage marked no-ncu-data",
          compare({"results": [{"stages": baseline["results"][0]["stages"][0:1]}]}, {})
          .pop().ncu_bound == "no-ncu-data")

    text = render(verdicts)
    check("validate: report has agreement line", "agreement: 1/2" in text,
          text.splitlines()[-1])

    # ---- nsys parser ------------------------------------------------------
    from .nsys_parse import parse_nvtx_csv, stage_ranges

    ranges = stage_ranges(parse_nvtx_csv(NSYS_NVTX_CSV), "gdn2")
    check("nsys: 2 stage ranges kept", set(ranges) == {"module", "core", "qkv_proj"},
          str(sorted(ranges)))
    check("nsys: comma numbers parsed",
          abs(ranges["core"].total_us - 2052.5) < 1e-6, f"{ranges['core'].total_us}us")

    print("\nSELFTEST " + ("PASSED" if ok else "FAILED"))
    return ok
