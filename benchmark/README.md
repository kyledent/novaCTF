# Benchmark: novaCTF 2018 against 2026

`run_benchmark.py` runs both versions on the same input, times them and compares the volumes. It needs
Python 3.8 or later with numpy, Apptainer, and the images from the `apptainer/` folders of the
`benchmark-2018` and `benchmark-2026` branches.

```bash
python3 benchmark/run_benchmark.py --workdir /fast/disk/run1 \
    --image-2018 novactf-2018.sif --image-2026-cpu novactf-2026-cpu.sif \
    --image-2026-cuda novactf-2026-cuda.sif \
    --size 1024 --tilts 41 --thickness 300 --pixel-size 0.54 \
    --threads 1,8 --memory-limits 0,8000 --repeats 3
```

For real data, add `--stack aligned.mrc --tilt-file angles.tlt --defocus-file defocus.txt`. The stack must
already be aligned, with the tilt axis along y, because the 2018 version cannot align it. The defocus file is
in CTFFIND4 format. Without these options the script makes a synthetic series of noise.

The results are in `summary.md` and `results.json` in the work folder, with the image checksums, source
commits, compiler versions, settings and processor. The logs and parameter files of every step are kept there too.

## What is timed

- Times and peak memory come from GNU `time` inside the container, so container start-up is left out.
- The 2018 time is the sum of its steps, run one after the other. It includes swapping y and z between the
  steps, which this script does; that is also listed on its own.
- Alignment of the stack is not timed for either version.
- Repeats go round all the runs in turn, so a slow period of the machine does not affect only one of them.

## Before you use the numbers

- **Correlation.** This compares each volume with the first run, in the central half of the volume.
  The two versions do not give identical volumes: they pad the images differently, and the 2026 version corrects
  a strip of each image instead of the whole image.
- **`MemoryLimit` changes the 2026 result as well as its speed.** With the default of 0 it processes one slice at
  a time, from narrow strips. On synthetic noise at high defocus this lowers the correlation with the
  2018 volume. Noise is a hard case, because it fills all frequencies up to Nyquist.
- **Defocus planes.** Both versions have to use the same number; the script warns if they do not.
- **Other busy cores.** This is the average number of cores that other programs used during a run. It
  misses programs that ended during the run. The script warns above 0.5; repeat those runs on a quiet machine.
- **Disk.** The 2018 version writes one stack per defocus plane. The files may stay in the memory cache of the
  operating system, so the times do not show the speed of the disk for small inputs.
