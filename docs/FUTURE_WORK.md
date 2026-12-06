# Future work

Ideas that came up while reviewing open issues, PRs and forks (December 2026), but
were left out of the Python 3 / build cleanup because they change behavior, need
benchmarking, or are larger projects. None of these are commitments; they're notes
on what might be worth doing or at least considering.

## CUDA verification

Tested on 2026-12-06 on an AWS instance with an NVIDIA L4 vGPU slice (Ada, `sm_89`,
3 GB), driver 580 (CUDA 13.0), CUDA toolkit 13.2, gcc 13, Ubuntu 24.04:

- [x] `WITH_CUDA=ON uv sync` builds with the default `-arch=native`; nvcc gets only
      nvcc flags (#17's failure mode can't happen any more).
- [x] `pywrapper/test.py` passes, including `RayMarchingGPU` vs `RayMarching` for
      `calc_range_many`, multi-chunk `calc_range_repeat_angles` and `eval_sensor_model`,
      on the synthetic, basement, huge (4128x10976) and gigantic (10976x10976) maps.
      GPU throughput ~3 ns/ray vs ~150-1600 ns/ray for CPU ray marching.
- [x] CMake `-DWITH_CUDA=ON` builds and runs the benchmark with `CUDA_ARCH` native or 89.
- [x] Fixed along the way: GPU `calc_range_repeat_angles` returned wrong ranges for
      batches over `CHUNK_SIZE` rays; CUDA errors were printed and ignored; CMake built
      PTX only, which failed when the toolkit was newer than the driver.

Still open:

- [ ] A Jetson build (`CUDA_ARCH=sm_72` Xavier / `sm_87` Orin), since many users run
      on Jetsons (#9), and an older CUDA 11.x/12.x toolkit. Couldn't test this since I don't have a Jetson - open to PRs if anyone has problem.
- [ ] GPU `calc_range_repeat_angles_eval_sensor_model` was never implemented (now raises
      instead of returning zeros). Implementing it would save a device-to-host copy of
      every range in particle filters.
- [ ] Re-allocating the sensor table on the GPU (`set_sensor_table`) leaks the previous one.
- [ ] Replace `FindCUDA` (see Packaging below).

## Performance

- **Store the grid as bytes instead of `std::vector<bool>`** (from
  [xymeng/range_libc@d8e224a](https://github.com/xymeng/range_libc/commit/d8e224a)).
  `vector<bool>` is bit-packed, so every `isOccupied` lookup in Bresenham's line,
  CDDT construction and GLT construction does shift/mask work. Bytes cost 8x the
  memory but may be noticeably faster. A single contiguous allocation
  (`width * height`) instead of `vector<vector<...>>` would also help locality and
  make numpy interop zero-copy. Benchmark with `main.cpp` and `pywrapper/test.py`
  on the basement and huge maps before deciding.
- **Release the GIL in the batched Python calls** (`with nogil:` around
  `numpy_calc_range` etc.) so particle filters can use threads.
- **Multithreaded CPU batches** (e.g. OpenMP over rays in `numpy_calc_range`).
- **Revisit `-ffast-math`** and confirm it isn't changing results in edge cases.

## Accuracy and behavior

- **Sub-pixel ray marching as an option**
  ([danieldugas/range_libc@37cc3ad](https://github.com/danieldugas/range_libc/commit/37cc3ad)).
  Computes the exact intersection with the occupied cell's boundary instead of
  returning the distance to the cell's corner, and fixes diagonal "jumps". Changes
  results, so it should be opt-in (constructor flag or a separate method), and the
  GPU kernel would need the same change for parity.
- **CDDT root cause for #11.** CDDT is now clamped to `max_range`, but the lookup
  itself still returns ranges past `max_range`; the early-return logic in
  `CDDTCast::calc_range_unclamped` deserves a look.
- **Residual CDDT/GLT disagreement with Bresenham.** On `basement_hallways_5cm.png`,
  ~11% of random rays differ by more than 5px at `theta_discretization=108`, falling
  to ~5% at 360 and ~3.8% at 1080. Most of this is angular discretization, but the
  residual at 1080 bins seems high. Worth checking whether some of it is a bug
  (e.g. rays starting inside obstacles or grazing corners). On `gigantic_map.png` the
  numbers are 25.5% / 14.8% / 10.9%, but even ray marching differs from Bresenham on
  17.5% of rays there, so that map mostly shows that ">5px from Bresenham" is a crude
  metric for long rays past thin features. `test.py`'s agreement thresholds are tuned
  for the smaller maps and fail on it.
- **Bresenham and ray marching can overshoot `max_range`** by a couple of pixels
  (they step in whole pixels). Harmless for the sensor model, which clamps, but it
  might be nicer if every method guaranteed `range <= max_range`.
- **`OMap::save` returns lodepng's error code**, so `PyOMap.save()` returns `False` on
  success. Fixing it flips the meaning for anyone checking the result, so it would
  need a note in the changelog.
- **Coordinate conventions.** `calc_range` uses native grid coordinates while the
  batched `calc_range_many*` functions apply the ROS world-to-grid conversion
  (now documented in the README). droemer7 refactored this so `calc_range` also
  converts ([droemer7/range_libc@a0611e5](https://github.com/droemer7/range_libc/commit/a0611e5)).
  That's cleaner, but a breaking change. Could be done with new method names or a
  major version bump.
- **Out-of-bounds `isOccupied`** returns false today; droemer7 changed it to return
  true ([9a68ee0](https://github.com/droemer7/range_libc/commit/9a68ee0)), which is
  arguably more useful for localization. Also behavior-changing.

## API and features

- Expose `calc_range_pair` (the radial-symmetry optimization) and add docstrings /
  type stubs to the Python wrapper.
- felrock's fork adds per-pose scan simulation (fov + number of rays); this looks
  mostly covered by `calc_range_repeat_angles`, but worth a doc example.
- The old `develop2` branch has an online (incrementally updated) CDDT and a CDDT GPU
  implementation. Stale, but potentially interesting for SLAM. Review, then delete
  `develop`/`develop2` if nothing is worth keeping.

## Packaging and build

- **PyPI wheels** via cibuildwheel (CPU-only, built with `MARCH_NATIVE=OFF`), so most
  users can just `pip install range_libc`. CUDA wheels are a much bigger project.
- **One build system.** Move the Python build to scikit-build-core driving CMake, so
  the C++ and Python builds share one set of flags and CUDA logic.
- **Modern CMake CUDA support.** Replace `find_package(CUDA)`/`cuda_add_executable`
  with `enable_language(CUDA)` and `CMAKE_CUDA_ARCHITECTURES`. The top-level
  `cmake_minimum_required` is pinned at 3.5 partly because newer policies remove
  `FindCUDA`.
- **CMake install/export targets** so C++ users can `find_package(range_libc)`
  (see [damanikjosh/range_libc@9d02348](https://github.com/damanikjosh/range_libc/commit/9d02348)).
  Probably an `INTERFACE` (header-only) target plus lodepng.
- **ROS packaging.** At least four forks (droemer7, nanli42, f1tenth,
  2025-AILAB-Internship-F1TheBeast) turned the repo into a catkin/colcon package.
  The Python side now works with ROS1 and ROS2 without changes; a `package.xml`
  might remove the remaining reason to fork, if it can be added without making the
  repo ROS-specific.
- Fix the remaining compiler warnings: variable-length arrays in `RangeLib.h`, and
  the signedness / maybe-uninitialized warnings droemer7 fixed in
  [7f165b1](https://github.com/droemer7/range_libc/commit/7f165b1) and
  [a5294ce](https://github.com/droemer7/range_libc/commit/a5294ce).
- C++ unit tests (ctest) alongside the Python smoke test.

## Forks reviewed

| Fork | Notable changes | Status |
| --- | --- | --- |
| droemer7 | Python 3 (PR #10), inline utils, destructor fix, warnings, coordinate refactor, ROS package | Python 3, inline and destructor fixes taken; refactor listed above |
| pmusau17 | Python 3 (PR #13) | Taken |
| f1tenth | Python 3, ROS2 messages, `transforms3d` yaw, nvcc arch | Superseded (optional ROS import, `CUDA_ARCH`) |
| xymeng | Byte grid, fast numpy map load, no `-march=native` | Fast load and `-march=native` handling taken; byte grid listed above |
| danieldugas | Sub-pixel ray marching, CMap2D agent rendering | Sub-pixel listed above; agent rendering is out of scope |
| damanikjosh | CMake install/config package | Listed above |
| SamiBotLLC, chachmu, saihv, shineyruan, jostosh, SmitRajguru, CAI23sbP, rogeriobonatti | Python 3 ports, CUDA paths | Superseded |
| nanli42, F1TheBeast | ROS packaging | Listed above |
| felrock | Per-pose scan simulation | See API section |
| tianyilim | Directory restructure, formatting | Not taken (restructure only) |
| ICRA-2018 | Docker/ROSLab setup | Not taken (use-case specific) |
