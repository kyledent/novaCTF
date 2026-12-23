# Apptainer images: novaCTF, 2026 version

This branch is upstream commit `eaf5912` (December 2026) with this folder added. The source is not
changed. The 2018 version is on the `benchmark-2018` branch.

```bash
apptainer/build.sh cpu  novactf-2026-cpu.sif
apptainer/build.sh cuda novactf-2026-cuda.sif

apptainer run --env OMP_NUM_THREADS=8 novactf-2026-cpu.sif -param run.com
apptainer run --nv --env OMP_NUM_THREADS=8 novactf-2026-cuda.sif -param run.com -UseGPU 1
```

The GPU is off unless `UseGPU 1` is set. The CUDA image is compiled for architectures 70, 75, 80, 86,
89 and 90, upstream's default. To add newer GPUs, pass
`--build-arg "CUDA_ARCHS=75;80;86;89;90;120"`. Its build downloads a CUDA image of about 5 GB.

## What is held constant

All three images use the same Ubuntu 24.04 base for the program to run in, the same FFTW
package, and the same CPU target (`MARCH`, default `x86-64`). The compiler is `g++` 13.3 in all three; the CUDA
image can have an older Ubuntu revision of it, because NVIDIA's base image already contains one. Each version keeps its own build
system and optimisation level (`-O3` in both). Build the images you want to compare on the same day,
because Ubuntu can update packages; `/opt/novactf/BUILD_INFO` in each image records the source
commit, compiler, FFTW version and flags, and `apptainer test IMAGE.sif` prints it.

## Comparing the two versions fairly

- **Count every step of the 2018 workflow.** It runs `defocus`, then `ctfCorrection` and
  `filterProjections` once per defocus plane, then `3dctf`. Between them the stacks must be aligned
  and flipped with other software. The 2026 version does all of this in one run.
- **Match the CPU threads.** The 2018 version uses one thread. The 2026 version uses OpenMP, so
  report it with `OMP_NUM_THREADS=1` as well as with more threads.
- **Set `MemoryLimit` on purpose.** Its default is 0 in both versions. In the 2026 version that
  means one slice per chunk, so measure the default and a tuned value. It also changes the 2026
  volume slightly, so compare the volumes for each value.
- **Use the same geometry, defocus step, filter and correction type**, and compare the output
  volumes before the times.
- **Record disk speed.** The 2018 version writes and reads one stack per defocus plane.

GNU `time` is in the images: `apptainer exec IMAGE.sif /usr/bin/time -v novaCTF -param run.com`.
