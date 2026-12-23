#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Kyle Dent
"""Run the 2018 and 2026 versions of novaCTF on the same input, time them and compare the volumes.

Both versions get the same aligned tilt series, tilt angles, defocus file, geometry, defocus step and
CTF settings. The 2018 version runs as its separate steps:

    defocus -> [ctfCorrection -> swap y and z -> filterProjections] for each defocus plane -> 3dctf

This script does the swap of y and z, which novaCTF 2018 leaves to other software; its time is
reported on its own. The 2026 version runs once for each combination of image, thread count and
MemoryLimit.

Needs Python 3.8 or later, numpy and apptainer. See README.md.
"""
import argparse
import hashlib
import json
import os
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

MRC_TYPES = {0: np.int8, 1: np.int16, 2: np.float32, 6: np.uint16}
CLOCK_TICKS = os.sysconf("SC_CLK_TCK")


# ---------------------------------------------------------------- MRC files

def open_mrc(path):
    """Memory map of an MRC file (sections, rows, columns)."""
    header = np.fromfile(path, dtype="<i4", count=24)
    nx, ny, nz, mode = (int(v) for v in header[:4])
    if mode not in MRC_TYPES or min(nx, ny, nz) < 1:
        sys.exit(f"{path}: not a little-endian MRC file of mode 0, 1, 2 or 6")
    return np.memmap(path, dtype=MRC_TYPES[mode], mode="r", offset=1024 + int(header[23]), shape=(nz, ny, nx))


def create_mrc(path, shape, pixel_size):
    """Writable float32 memory map of a new MRC file; pixel_size in Angstroms."""
    nz, ny, nx = shape
    header = np.zeros(256, dtype="<i4")
    reals = header.view("<f4")
    header[0:4] = nx, ny, nz, 2
    header[7:10] = nx, ny, nz
    reals[10:13] = nx * pixel_size, ny * pixel_size, nz * pixel_size
    reals[13:16] = 90.0
    header[16:19] = 1, 2, 3
    header[52] = int.from_bytes(b"MAP ", "little")
    header[53] = 0x00004444
    header.tofile(path)
    with open(path, "r+b") as f:
        f.truncate(1024 + 4 * nx * ny * nz)
    return np.memmap(path, dtype="<f4", mode="r+", offset=1024, shape=shape)


def swap_yz(source, target, pixel_size):
    """Rows become sections: (tilt, y, x) -> (y, tilt, x), without a change of handedness correction."""
    data = open_mrc(source)
    nt, ny, nx = data.shape
    out = create_mrc(target, (ny, nt, nx), pixel_size)
    for tilt in range(nt):
        out[:, tilt, :] = data[tilt]
    out.flush()


# ---------------------------------------------------------------- input

def make_synthetic(folder, args):
    """Noise tilt series. Noise fills all frequencies, so the comparison of the volumes is sensitive to
    differences in geometry, defocus planes and filters. It is not a test of image quality."""
    angles = np.arange(args.tilts) * args.tilt_step
    angles -= angles.mean()
    rng = np.random.default_rng(args.seed)
    stack = create_mrc(folder / "stack.mrc", (args.tilts, args.height or args.size, args.size), args.pixel_size * 10)
    for tilt in range(args.tilts):
        stack[tilt] = rng.standard_normal(stack.shape[1:], dtype=np.float32)
    stack.flush()
    (folder / "angles.tlt").write_text("".join(f"{a:.2f}\n" for a in angles))
    defocus = args.defocus * 1e4
    (folder / "defocus.txt").write_text("".join(
        f"{i + 1} {defocus:.1f} {defocus:.1f} 0.0 0.0 0.1 5.0\n" for i in range(args.tilts)))


def link_input(folder, args):
    for source, name in ((args.stack, "stack.mrc"), (args.tilt_file, "angles.tlt"), (args.defocus_file, "defocus.txt")):
        shutil.copyfile(source, folder / name)


def check_input(folder):
    tilts = open_mrc(folder / "stack.mrc").shape[0]
    angles = len((folder / "angles.tlt").read_text().split())
    rows = [l for l in (folder / "defocus.txt").read_text().splitlines() if l.strip() and not l.startswith("#")]
    if angles != tilts or len(rows) != tilts:
        sys.exit(f"The stack has {tilts} projections, the tilt file {angles} angles and the defocus file {len(rows)} rows.")
    if any(len(r.split()) != 7 for r in rows):
        sys.exit("The defocus file must be in CTFFIND4 format, with 7 columns.")


# ---------------------------------------------------------------- running

def other_processes():
    """CPU seconds of every process except this one, by process id and start time."""
    times = {}
    for stat in Path("/proc").glob("[0-9]*/stat"):
        try:
            text = stat.read_text()
        except OSError:                         # the process has ended
            continue
        fields = text[text.rindex(")") + 2:].split()
        if int(stat.parent.name) != os.getpid():
            times[stat.parent.name, fields[19]] = (int(fields[11]) + int(fields[12])) / CLOCK_TICKS
    return times


class Quiet:
    """Average number of cores that other programs kept busy while the block ran.

    The programs started in the block have ended when it closes, so all processes found then are
    others. Other programs that ended during the block are missed. An idle desktop can read high,
    because light programs use more CPU time while the processor runs at a low clock speed.
    """

    def __enter__(self):
        self.start = time.perf_counter(), other_processes()
        return self

    def __exit__(self, *_):
        now = other_processes()
        wall = time.perf_counter() - self.start[0]
        self.other_cores = round(sum(t - self.start[1].get(p, 0.0) for p, t in now.items()) / wall, 2)


def nova(image, work, inputs, name, parameters, threads=1, gpu=False):
    """One novaCTF run. Times are from GNU time inside the container, so they leave out its start-up."""
    (work / f"{name}.com").write_text("".join(f"{k} {v}\n" for k, v in parameters.items()))
    command = ["apptainer", "exec", "--containall", "--bind", f"{work}:/work", "--bind", f"{inputs}:/input:ro",
               "--pwd", "/work", "--env", f"OMP_NUM_THREADS={threads}"]
    if gpu:
        command.append("--nv")
    command += [str(image), "/usr/bin/time", "-o", f"/work/{name}.time", "-f", "%e %U %S %M",
                "novaCTF", "-param", f"/work/{name}.com"]
    with open(work / f"{name}.log", "w") as log:
        code = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT).returncode
    if code != 0:
        tail = "\n".join((work / f"{name}.log").read_text(errors="replace").splitlines()[-15:])
        sys.exit(f"novaCTF failed (exit code {code}), see {work / (name + '.log')}:\n{tail}")
    wall, user, system, memory = (work / f"{name}.time").read_text().split()[-4:]
    return {"wall": float(wall), "cpu": float(user) + float(system), "memory_mb": int(memory) / 1024}


def ctf_parameters(args):
    return {"CorrectionType": args.correction, "DefocusFileFormat": "ctffind4", "PixelSize": args.pixel_size,
            "AmplitudeContrast": args.amplitude, "Cs": args.cs, "Volt": args.voltage,
            "CorrectAstigmatism": int(args.astigmatism)}


def check_volume(path, shape):
    if not path.is_file() or open_mrc(path).shape != shape:
        sys.exit(f"{path}: missing, or not the expected size {shape}")


def run_2018(image, work, inputs, shape, memory_limit, args):
    tilts, height, width = shape
    geometry = {"FULLIMAGE": f"{width} {height}", "THICKNESS": args.thickness, "TILTFILE": "/input/angles.tlt",
                "SHIFT": "0.0 0.0", "PixelSize": args.pixel_size}
    # The defocus step writes its files next to the defocus file
    shutil.copyfile(inputs / "defocus.txt", work / "defocus.txt")
    steps = {}

    def add(step, result):
        total = steps.setdefault(step, {"wall": 0.0, "cpu": 0.0, "memory_mb": 0.0})
        total["wall"] += result["wall"]
        total["cpu"] += result["cpu"]
        total["memory_mb"] = max(total["memory_mb"], result["memory_mb"])

    add("defocus", nova(image, work, inputs, "defocus", {
        "Algorithm": "defocus", "InputProjections": "/input/stack.mrc", "DefocusFile": "/work/defocus.txt",
        **geometry, **ctf_parameters(args), "DefocusStep": args.defocus_step}))
    planes = len(list(work.glob("defocus.txt_*")))
    if planes == 0:
        sys.exit(f"The defocus step wrote no files, see {work / 'defocus.log'}")

    stack_bytes = 4 * tilts * height * width
    needed = (planes + 2) * stack_bytes + 4 * height * width * args.thickness
    if shutil.disk_usage(work).free < 1.1 * needed:
        sys.exit(f"The 2018 version needs about {needed / 1e9:.1f} GB in {work} for {planes} defocus planes.")

    for plane in range(planes):
        corrected, swapped = work / f"corrected_{plane}", work / f"swapped_{plane}"
        add("ctfCorrection", nova(image, work, inputs, f"ctf_{plane}", {
            "Algorithm": "ctfCorrection", "InputProjections": "/input/stack.mrc",
            "DefocusFile": f"/work/defocus.txt_{plane}", "OutputFile": f"/work/{corrected.name}",
            "TILTFILE": "/input/angles.tlt", **ctf_parameters(args)}))
        start = time.perf_counter(), time.process_time()
        swap_yz(corrected, swapped, args.pixel_size * 10)
        add("swap", {"wall": time.perf_counter() - start[0], "cpu": time.process_time() - start[1], "memory_mb": 0.0})
        corrected.unlink()
        add("filterProjections", nova(image, work, inputs, f"filter_{plane}", {
            "Algorithm": "filterProjections", "InputProjections": f"/work/{swapped.name}",
            "OutputFile": f"/work/filtered_{plane}", "TILTFILE": "/input/angles.tlt", "StackOrientation": "xz"}))
        swapped.unlink()

    add("3dctf", nova(image, work, inputs, "reconstruction", {
        "Algorithm": "3dctf", "InputProjections": "/work/filtered", "OutputFile": "/work/volume.rec", **geometry,
        "NumberOfInputStacks": planes, "Use3DCTF": 1, "MemoryLimit": memory_limit}))
    for plane in range(planes):
        (work / f"filtered_{plane}").unlink()
    check_volume(work / "volume.rec", (height, args.thickness, width))
    return steps, planes


def run_2026(image, work, inputs, shape, memory_limit, threads, gpu, args):
    tilts, height, width = shape
    result = nova(image, work, inputs, "reconstruction", {
        "InputMode": "imod", "InputProjections": "/input/stack.mrc", "OutputFile": "/work/volume.rec",
        "TILTFILE": "/input/angles.tlt", "DefocusFile": "/input/defocus.txt", "FULLIMAGE": f"{width} {height}",
        "THICKNESS": args.thickness, "SHIFT": "0.0 0.0", **ctf_parameters(args), "DefocusStep": args.defocus_step,
        "Use3DCTF": 1, "MemoryLimit": memory_limit, "UseGPU": int(gpu)}, threads, gpu)
    check_volume(work / "volume.rec", (args.thickness, height, width))
    planes = [l.rsplit(":", 1)[1] for l in (work / "reconstruction.log").read_text().splitlines()
              if l.startswith("Number of defocus planes:")]
    return {"reconstruction": result}, int(planes[0])


# ---------------------------------------------------------------- comparison

def as_slices(volume, version):
    """Function that gives the (z, x) slice at y in the frame of the 2018 output."""
    if version == "2018":                      # sections along y
        return lambda y: volume[y]
    return lambda y: volume[::-1, y, :]        # sections along z, in the opposite direction


def correlation(first, second, rows, columns):
    """Pearson correlation and least-squares scale (second = scale * first + offset)."""
    n = sa = sb = saa = sbb = sab = 0.0
    for y in rows:
        a = np.asarray(first(y)[:, columns], dtype=np.float64)
        b = np.asarray(second(y)[:, columns], dtype=np.float64)
        n += a.size
        sa, sb = sa + a.sum(), sb + b.sum()
        saa, sbb, sab = saa + (a * a).sum(), sbb + (b * b).sum(), sab + (a * b).sum()
    va, vb, cov = saa - sa * sa / n, sbb - sb * sb / n, sab - sa * sb / n
    if va <= 0 or vb <= 0:
        return 0.0, 0.0
    return cov / np.sqrt(va * vb), cov / va


def compare(reference, other):
    a = as_slices(open_mrc(reference["volume"]), reference["version"])
    b = as_slices(open_mrc(other["volume"]), other["version"])
    height, width = reference["shape"][1:]
    centre = range(height // 4, height - height // 4), slice(width // 4, width - width // 4)
    cc, scale = correlation(a, b, *centre)
    full, _ = correlation(a, b, range(height), slice(None))
    # The same comparison with z upside down has to fail, otherwise a high value would mean nothing
    control, _ = correlation(a, lambda y: b(y)[::-1], *centre)
    return {"centre": round(float(cc), 5), "scale": round(float(scale), 5), "full": round(float(full), 5),
            "control_z_flipped": round(float(control), 5)}


# ---------------------------------------------------------------- main

def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            digest.update(block)
    return digest.hexdigest()


def describe_image(path):
    info = subprocess.run(["apptainer", "exec", "--containall", str(path), "cat", "/opt/novactf/BUILD_INFO"],
                          capture_output=True, text=True)
    if info.returncode != 0:
        sys.exit(f"{path}: no /opt/novactf/BUILD_INFO\n{info.stderr}")
    return {"sha256": sha256(path), **dict(l.split("=", 1) for l in info.stdout.splitlines() if "=" in l)}


def cpu_model():
    for line in Path("/proc/cpuinfo").read_text().splitlines():
        if line.startswith("model name"):
            return line.split(":", 1)[1].strip()
    return "unknown"


def gpu_model():
    try:
        return subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
                              capture_output=True, text=True).stdout.strip().splitlines()
    except FileNotFoundError:
        return []


def int_list(text):
    return [int(v) for v in text.split(",")]


def parse_arguments():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--workdir", type=Path, required=True, help="new or empty folder on the disk to benchmark")
    images = p.add_argument_group("images (at least one)")
    images.add_argument("--image-2018", type=Path)
    images.add_argument("--image-2026-cpu", type=Path)
    images.add_argument("--image-2026-cuda", type=Path, help="runs with UseGPU 1")
    runs = p.add_argument_group("runs")
    runs.add_argument("--repeats", type=int, default=3)
    runs.add_argument("--threads", type=int_list, default=[1], help="2026 version, for example 1,8 (default 1)")
    runs.add_argument("--memory-limits", type=int_list, default=[0],
                      help="MemoryLimit in MB, for example 0,4000 (default 0, the default of novaCTF)")
    runs.add_argument("--keep-volumes", action="store_true", help="keep the volumes after the comparison")
    data = p.add_argument_group("real input (all three), otherwise a synthetic series is made")
    data.add_argument("--stack", type=Path, help="aligned tilt series, tilt axis along y")
    data.add_argument("--tilt-file", type=Path, help="one angle per projection")
    data.add_argument("--defocus-file", type=Path, help="CTFFIND4 format")
    synthetic = p.add_argument_group("synthetic input")
    synthetic.add_argument("--size", type=int, default=512, help="image width in pixels")
    synthetic.add_argument("--height", type=int, help="image height, the default is the width")
    synthetic.add_argument("--tilts", type=int, default=41)
    synthetic.add_argument("--tilt-step", type=float, default=3.0)
    synthetic.add_argument("--defocus", type=float, default=3.0, help="micrometres")
    synthetic.add_argument("--seed", type=int, default=1)
    settings = p.add_argument_group("reconstruction")
    settings.add_argument("--thickness", type=int, default=128, help="voxels, even")
    settings.add_argument("--pixel-size", type=float, default=0.54, help="nm")
    settings.add_argument("--defocus-step", type=float, default=15.0, help="nm")
    settings.add_argument("--correction", choices=["phaseflip", "multiplication"], default="phaseflip")
    settings.add_argument("--astigmatism", action="store_true")
    settings.add_argument("--amplitude", type=float, default=0.07)
    settings.add_argument("--cs", type=float, default=2.7, help="mm")
    settings.add_argument("--voltage", type=float, default=300.0, help="kV")
    args = p.parse_args()

    if not (args.image_2018 or args.image_2026_cpu or args.image_2026_cuda):
        p.error("give at least one image")
    real = [args.stack, args.tilt_file, args.defocus_file]
    if any(real) and not all(real):
        p.error("--stack, --tilt-file and --defocus-file belong together")
    if args.thickness % 2 or args.thickness < 2:
        p.error("--thickness has to be even")
    if args.repeats < 1 or min(args.threads) < 1 or min(args.memory_limits) < 0:
        p.error("--repeats and --threads start at 1, --memory-limits at 0")
    args.workdir = args.workdir.resolve()
    if args.workdir.exists() and any(args.workdir.iterdir()):
        p.error(f"{args.workdir} is not empty")
    return args


def configurations(args):
    configs = []
    for limit in args.memory_limits:
        if args.image_2018:
            configs.append({"name": f"2018-cpu-t1-m{limit}", "version": "2018", "image": args.image_2018,
                            "threads": 1, "memory_limit": limit, "gpu": False})
        for image, label, gpu in ((args.image_2026_cpu, "cpu", False), (args.image_2026_cuda, "cuda", True)):
            for threads in args.threads if image else []:
                configs.append({"name": f"2026-{label}-t{threads}-m{limit}", "version": "2026", "image": image,
                                "threads": threads, "memory_limit": limit, "gpu": gpu})
    return configs


def summarise(results):
    lines = ["| Run | Planes | Wall time, median (range), s | CPU time, s | Peak memory, MB | Other busy cores | Correlation |",
             "|---|---|---|---|---|---|---|"]
    for c in results["configurations"]:
        walls = [r["wall"] for r in c["runs"]]
        match = c.get("comparison")
        agreement = "reference" if c.get("reference") else f"{match['centre']:.4f}" if match else "-"
        lines.append(f"| {c['name']} | {c['planes']} | {statistics.median(walls):.2f} ({min(walls):.2f}-{max(walls):.2f}) "
                     f"| {statistics.median(r['cpu'] for r in c['runs']):.2f} | {max(r['memory_mb'] for r in c['runs']):.0f} "
                     f"| {max(r['other_cores'] for r in c['runs']):.2f} | {agreement} |")
    for c in results["configurations"]:
        if c["version"] == "2018":
            lines += ["", f"Steps of {c['name']}, median wall time in s:", ""]
            for step in c["runs"][0]["steps"]:
                lines.append(f"- {step}: {statistics.median(r['steps'][step]['wall'] for r in c['runs']):.2f}")
    return "\n".join(lines) + "\n"


def main():
    args = parse_arguments()
    inputs = args.workdir / "input"
    inputs.mkdir(parents=True)
    if args.stack:
        link_input(inputs, args)
    else:
        make_synthetic(inputs, args)
    check_input(inputs)
    shape = open_mrc(inputs / "stack.mrc").shape
    print(f"Input: {shape[2]} x {shape[1]} pixels, {shape[0]} projections, volume thickness {args.thickness}")

    configs = configurations(args)
    images = {str(c["image"]): c["image"] for c in configs}
    results = {"settings": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
               "input_shape": shape, "synthetic": args.stack is None, "cpu": cpu_model(),
               "cpu_count": os.cpu_count(), "gpu": gpu_model() if args.image_2026_cuda else [],
               "images": {name: describe_image(path) for name, path in images.items()}, "configurations": configs}
    for c in configs:
        c.update(image=str(c["image"]), runs=[], shape=shape)

    # Repeats go round all configurations, so a slow period of the machine does not hit only one of them
    for repeat in range(1, args.repeats + 1):
        for c in configs:
            work = args.workdir / f"{c['name']}-r{repeat}"
            work.mkdir()
            with Quiet() as quiet:
                if c["version"] == "2018":
                    steps, planes = run_2018(images[c["image"]], work, inputs, shape, c["memory_limit"], args)
                else:
                    steps, planes = run_2026(images[c["image"]], work, inputs, shape, c["memory_limit"],
                                             c["threads"], c["gpu"], args)
            c["planes"] = planes
            c["runs"].append({"wall": sum(s["wall"] for s in steps.values()), "cpu": sum(s["cpu"] for s in steps.values()),
                              "memory_mb": max(s["memory_mb"] for s in steps.values()),
                              "other_cores": quiet.other_cores, "steps": steps})
            print(f"{c['name']} repeat {repeat}: {c['runs'][-1]['wall']:.2f} s", flush=True)
            if repeat == 1:
                c["volume"] = str(work / "volume.rec")
            elif not args.keep_volumes:
                (work / "volume.rec").unlink()

    reference = configs[0]
    reference["reference"] = True
    for c in configs[1:]:
        c["comparison"] = compare(reference, c)
    if not args.keep_volumes:
        for c in configs:
            Path(c.pop("volume")).unlink()

    (args.workdir / "results.json").write_text(json.dumps(results, indent=2) + "\n")
    summary = summarise(results)
    (args.workdir / "summary.md").write_text(summary)
    print("\n" + summary)

    if len({c["planes"] for c in configs}) > 1:
        print("WARNING: the versions used different numbers of defocus planes, the times are not comparable.")
    for c in configs:
        if max(r["other_cores"] for r in c["runs"]) > 0.5:
            print(f"WARNING: other programs were busy during {c['name']}, repeat it on a quiet machine.")
    for c in configs[1:]:
        if c["comparison"]["centre"] < 0.9:
            print(f"WARNING: the volume of {c['name']} differs from {reference['name']} "
                  f"(correlation {c['comparison']['centre']}), check it before using the times.")


if __name__ == "__main__":
    main()
