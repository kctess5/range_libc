"""Smoke test and micro-benchmark for the range_libc Python wrapper.

Checks, for each ray casting method:
  * calc_range_many (batched, numpy) agrees with calc_range (one ray at a time)
  * no returned range exceeds max_range
  * results roughly agree with Bresenham's line (the exact reference)
and, if the module was built with CUDA, that RayMarchingGPU agrees with RayMarching.

Exits with a non-zero status if any check fails.

    uv run pywrapper/test.py                # or: python test.py
    uv run pywrapper/test.py --map maps/basement_hallways_5cm.png -n 200000
    uv run pywrapper/test.py --map maps/huge_map.png --methods rm,cddt

Coordinate conventions: calc_range takes (x, y, heading) in range_libc's native
grid coordinates. The batched calc_range_many* functions apply the ROS world-to-grid
conversion (ROS_WORLD_TO_GRID_CONVERSION, on by default), which with the default
identity map transform means swapping x/y and mapping heading -> -heading - 3pi/2.
The comparison below accounts for that.
"""
import argparse
import os
import sys
import time

import numpy as np
import range_libc

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_MAP = os.path.join(HERE, "..", "maps", "synthetic.map.png")

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--map", default=DEFAULT_MAP, help="occupancy grid png")
parser.add_argument("-n", "--num", type=int, default=100000, help="rays per benchmark")
parser.add_argument("--max-range", type=float, default=500.0)
parser.add_argument("--theta-disc", type=int, default=108, help="theta discretization for CDDT/GLT")
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--methods", default="bl,rm,cddt,pcddt,glt",
                    help="comma separated methods to test; bl and rm are always included "
                         "(skip glt on very large maps, its table is |width|*|height|*theta_disc)")
args = parser.parse_args()
selected = set(args.methods.split(",")) | {"bl", "rm"}

failures = []


def check(ok, msg):
    print("    [%s] %s" % ("ok" if ok else "FAIL", msg))
    if not ok:
        failures.append(msg)


omap = range_libc.PyOMap(args.map, 1)
if omap.error():
    sys.exit("Failed to load map: %s" % args.map)
print("map: %s (%d x %d)" % (args.map, omap.width(), omap.height()))
print("CUDA support:", bool(range_libc.SHOULD_USE_CUDA))

mr = args.max_range
methods = {}
for name, ctor in [
    ("bl", lambda: range_libc.PyBresenhamsLine(omap, mr)),
    ("rm", lambda: range_libc.PyRayMarching(omap, mr)),
    ("cddt", lambda: range_libc.PyCDDTCast(omap, mr, args.theta_disc)),
    ("pcddt", lambda: range_libc.PyCDDTCast(omap, mr, args.theta_disc)),
    ("glt", lambda: range_libc.PyGiantLUTCast(omap, mr, args.theta_disc)),
]:
    if name not in selected:
        continue
    t = time.perf_counter()
    methods[name] = ctor()
    if name == "pcddt":
        methods[name].prune()
    print("init %-5s %.3fs" % (name, time.perf_counter() - t))

# random queries, one (x, y, theta) per row
rng = np.random.default_rng(args.seed)
ins = rng.random((args.num, 3), dtype=np.float32)
ins[:, 0] *= omap.width() - 2.0
ins[:, 1] *= omap.height() - 2.0
ins[:, 2] *= 2.0 * np.pi

results = {}
num_single = min(args.num, 5000)
for name, obj in methods.items():
    print("%s:" % name)
    outs = np.zeros(args.num, dtype=np.float32)
    t = time.perf_counter()
    obj.calc_range_many(ins, outs)
    dur_many = time.perf_counter() - t
    results[name] = outs

    # single-ray calls, with the same world->grid conversion the batched call applies
    t = time.perf_counter()
    single = np.array([obj.calc_range(y, x, -th - 1.5 * np.pi) for x, y, th in ins[:num_single]], dtype=np.float32)
    dur_single = (time.perf_counter() - t) * args.num / num_single

    print("    calc_range_many: %d rays in %.4fs (%.1f ns/ray)" % (args.num, dur_many, 1e9 * dur_many / args.num))
    print("    calc_range:      ~%.1f ns/ray (%.0fx slower)" % (1e9 * dur_single / args.num, dur_single / dur_many))
    check(np.allclose(single, outs[:num_single], atol=1e-3), "calc_range_many matches calc_range")
    # bl/rm step in whole pixels and may overshoot max_range slightly
    check(outs.max() <= mr + 3.0 and outs.min() >= 0, "ranges within [0, max_range] (max %.2f)" % outs.max())

# Approximate methods: most rays should closely match Bresenham's line. CDDT/GLT
# discretize theta, so long rays can hit a different obstacle; the error shrinks
# with larger --theta-disc. These bounds catch gross breakage, not small regressions.
print("agreement with bl:")
for name in [n for n in ["rm", "cddt", "pcddt", "glt"] if n in methods]:
    diff = np.abs(results[name] - results["bl"])
    frac = np.mean(diff > 5.0)
    check(np.median(diff) < 1.0 and frac < 0.2,
          "%-5s median diff %.3f, %.2f%% of rays off by > 5px" % (name, np.median(diff), 100 * frac))

# An occupied start cell is a range of 0. CDDT used to return max_range when the
# cell's edges fell in other lookup bins, because that check ran after the
# empty-bin returns.
print("occupied starts:")
occupied = []
for x, y in zip(rng.integers(0, omap.width(), size=20000), rng.integers(0, omap.height(), size=20000)):
    if omap.isOccupied(int(x), int(y)):
        occupied.append((int(x), int(y)))
        if len(occupied) == 40:
            break
headings = np.linspace(0.0, 2.0 * np.pi, 8, endpoint=False)
for name in [n for n in ("cddt", "pcddt") if n in methods]:
    misses = 0
    for x, y in occupied:
        for th in headings:
            # cell center, so the query is strictly inside this cell
            if methods[name].calc_range(x + 0.5, y + 0.5, float(th)) != 0.0:
                misses += 1
                break
    check(len(occupied) > 0 and misses == 0,
          "%s returns 0 for %d occupied cells x %d headings (%d cells failed)"
          % (name, len(occupied), len(headings), misses))

if range_libc.SHOULD_USE_CUDA:
    print("rmgpu:")
    gpu = range_libc.PyRayMarchingGPU(omap, mr)
    outs = np.zeros(args.num, dtype=np.float32)
    gpu.calc_range_many(ins, outs)  # warm up
    t = time.perf_counter()
    gpu.calc_range_many(ins, outs)
    dur = time.perf_counter() - t
    print("    calc_range_many: %d rays in %.4fs (%.1f ns/ray)" % (args.num, dur, 1e9 * dur / args.num))
    diff = np.abs(outs - results["rm"])
    check(np.mean(diff > 1.0) < 0.01, "rmgpu matches rm (%.3f%% of rays differ by > 1px)" % (100 * np.mean(diff > 1.0)))

    # many particles x beams, so the GPU has to split the work across several chunks
    num_particles, num_angles = 6000, 61
    poses = np.ascontiguousarray(ins[:num_particles]) if args.num >= num_particles else ins
    num_particles = poses.shape[0]
    angles = np.linspace(-np.pi / 2, np.pi / 2, num_angles, dtype=np.float32)
    cpu_ranges = np.zeros(num_particles * num_angles, dtype=np.float32)
    gpu_ranges = np.zeros_like(cpu_ranges)
    methods["rm"].calc_range_repeat_angles(poses, angles, cpu_ranges)
    gpu.calc_range_repeat_angles(poses, angles, gpu_ranges)
    frac = np.mean(np.abs(cpu_ranges - gpu_ranges) > 1.0)
    check(frac < 0.001, "rmgpu calc_range_repeat_angles matches rm (%d rays, %.3f%% differ by > 1px)"
          % (cpu_ranges.size, 100 * frac))

    table = 0.5 + 0.5 * rng.random((int(mr) + 1, int(mr) + 1))
    methods["rm"].set_sensor_model(table)
    gpu.set_sensor_model(table)
    obs = np.ascontiguousarray(cpu_ranges[:num_angles])
    w_cpu = np.zeros(num_particles)
    w_gpu = np.zeros(num_particles)
    methods["rm"].eval_sensor_model(obs, cpu_ranges, w_cpu, num_angles, num_particles)
    gpu.eval_sensor_model(obs, cpu_ranges, w_gpu, num_angles, num_particles)
    check(np.allclose(w_cpu, w_gpu, rtol=1e-6), "rmgpu eval_sensor_model matches rm")

print()
if failures:
    print("%d check(s) FAILED" % len(failures))
    sys.exit(1)
print("all checks passed")
