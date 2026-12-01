#!/usr/bin/env python3
"""Choose an NPT frame at the mean sampled density for the AgI NVT stage.

For the archived 400 K protocol the first 5,000 matched frames are discarded.
The script reads uncompressed LAMMPS custom dumps and a matching thermo log.
Selected positions are wrapped into the instantaneous periodic cell, with image
flags, atom IDs, atom types and velocities retained in the LAMMPS data file.
"""

import argparse
import math
import sys
from collections import Counter
from pathlib import Path

AMU_PER_A3_TO_G_PER_CM3 = 1.66053906660


def strip_comment(line):
    return line.split("#", 1)[0].strip()


def parse_float(token):
    try:
        return float(token)
    except ValueError as exc:
        raise ValueError(f"Cannot parse numeric value: {token!r}") from exc


def parse_int_token(token):
    value = parse_float(token)
    if not value.is_integer():
        raise ValueError(f"Expected an integer timestep/id/type, got {token!r}")
    return int(value)


def parse_mass_override(mass_map):
    masses = {}
    if not mass_map:
        return masses
    for item in mass_map.split(","):
        item = item.strip()
        if not item:
            continue
        if ":" not in item:
            raise ValueError("Mass map must look like '1:107.868,2:126.904'")
        atom_type, mass = item.split(":", 1)
        masses[int(atom_type)] = float(mass)
    return masses


def nonnegative_int(value):
    try:
        n = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be a non-negative integer") from exc
    if n < 0:
        raise argparse.ArgumentTypeError("must be a non-negative integer")
    return n


def parse_log(log_path):
    masses = {}
    target_temps = []
    thermo = {}
    units = None
    thermo_header = None
    step_idx = temp_idx = volume_idx = None

    with open(log_path, "r", encoding="utf-8", errors="replace") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            clean = strip_comment(raw_line)
            tokens = clean.split()

            if tokens:
                key = tokens[0].lower()
                if key == "units" and len(tokens) >= 2:
                    units = tokens[1]

                if key == "mass" and len(tokens) >= 3:
                    masses[int(tokens[1])] = float(tokens[2])

                if key == "fix" and len(tokens) >= 5:
                    style = tokens[3].split("/", 1)[0].lower()
                    if style == "npt" and "temp" in [t.lower() for t in tokens[4:]]:
                        lowered = [t.lower() for t in tokens]
                        temp_pos = lowered.index("temp")
                        if temp_pos + 2 >= len(tokens):
                            raise ValueError(f"Malformed NPT temp setting in log line: {line}")
                        t_start = parse_float(tokens[temp_pos + 1])
                        t_stop = parse_float(tokens[temp_pos + 2])
                        if abs(t_start - t_stop) > 1.0e-8:
                            raise ValueError(
                                "NPT target temperature is ramped in the log. "
                                f"Got temp {t_start:g} {t_stop:g}; use --target-temp to override."
                            )
                        target_temps.append(t_start)

            words = line.split()
            if "Step" in words and "Temp" in words and ("Volume" in words or "Vol" in words):
                thermo_header = words
                step_idx = words.index("Step")
                temp_idx = words.index("Temp")
                volume_idx = words.index("Volume") if "Volume" in words else words.index("Vol")
                continue

            if thermo_header is not None:
                values = words
                max_idx = max(step_idx, temp_idx, volume_idx)
                if len(values) <= max_idx:
                    thermo_header = None
                    continue
                try:
                    step = parse_int_token(values[step_idx])
                    temp = parse_float(values[temp_idx])
                    volume = parse_float(values[volume_idx])
                except ValueError:
                    thermo_header = None
                    continue
                thermo[step] = {"temp": temp, "volume": volume}

    return {
        "masses": masses,
        "target_temps": target_temps,
        "thermo": thermo,
        "units": units,
    }


def choose_target_temp(parsed_log, override):
    if override is not None:
        return override

    target_temps = parsed_log["target_temps"]
    if not target_temps:
        raise ValueError("No 'fix ... npt ... temp T T ...' target temperature found in the log.")

    first = target_temps[0]
    for value in target_temps[1:]:
        if abs(value - first) > 1.0e-8:
            raise ValueError(
                "Multiple different NPT target temperatures were found in the log; "
                "use --target-temp to choose one."
            )
    return first


def expect_line_starts(line, prefix):
    if not line or not line.startswith(prefix):
        raise ValueError(f"Malformed dump: expected {prefix!r}, got {line.strip()!r}")


def parse_box(handle, header):
    header_tokens = header.split()
    triclinic = any(token in header_tokens for token in ("xy", "xz", "yz"))
    lines = [handle.readline().split() for _ in range(3)]

    if triclinic or any(len(parts) == 3 for parts in lines):
        triclinic = True
        if any(len(parts) != 3 for parts in lines):
            raise ValueError("Malformed triclinic BOX BOUNDS; expected three values per line.")

        xlo_bound, xhi_bound, xy = map(float, lines[0])
        ylo_bound, yhi_bound, xz = map(float, lines[1])
        zlo, zhi, yz = map(float, lines[2])

        xlo = xlo_bound - min(0.0, xy, xz, xy + xz)
        xhi = xhi_bound - max(0.0, xy, xz, xy + xz)
        ylo = ylo_bound - min(0.0, yz)
        yhi = yhi_bound - max(0.0, yz)
    else:
        if any(len(parts) != 2 for parts in lines):
            raise ValueError("Malformed orthogonal BOX BOUNDS; expected two values per line.")

        xlo, xhi = map(float, lines[0])
        ylo, yhi = map(float, lines[1])
        zlo, zhi = map(float, lines[2])
        xy = xz = yz = 0.0

    if xhi <= xlo or yhi <= ylo or zhi <= zlo:
        raise ValueError("Dump frame has non-positive box length.")
    return {
        "triclinic": triclinic,
        "xlo": xlo,
        "xhi": xhi,
        "ylo": ylo,
        "yhi": yhi,
        "zlo": zlo,
        "zhi": zhi,
        "xy": xy,
        "xz": xz,
        "yz": yz,
    }


def wrap_unwrapped(value, lo, hi):
    length = hi - lo
    image = math.floor((value - lo) / length)
    wrapped = value - image * length

    if wrapped < lo:
        wrapped += length
        image -= 1
    elif wrapped >= hi:
        wrapped -= length
        image += 1

    return wrapped, int(image)


def wrap_unwrapped_position(x, y, z, box):
    if not box["triclinic"]:
        wrapped = [wrap_unwrapped(v, box[a + "lo"], box[a + "hi"])
                   for v, a in zip((x, y, z), "xyz")]
        return tuple(value for value, image in wrapped) + tuple(image for value, image in wrapped)

    lx = box["xhi"] - box["xlo"]
    ly = box["yhi"] - box["ylo"]
    lz = box["zhi"] - box["zlo"]
    xy = box["xy"]
    xz = box["xz"]
    yz = box["yz"]

    sz = (z - box["zlo"]) / lz
    sy = (y - box["ylo"] - sz * yz) / ly
    sx = (x - box["xlo"] - sy * xy - sz * xz) / lx

    ix = math.floor(sx)
    iy = math.floor(sy)
    iz = math.floor(sz)

    sx -= ix
    sy -= iy
    sz -= iz

    wrapped_x = box["xlo"] + sx * lx + sy * xy + sz * xz
    wrapped_y = box["ylo"] + sy * ly + sz * yz
    wrapped_z = box["zlo"] + sz * lz

    return wrapped_x, wrapped_y, wrapped_z, int(ix), int(iy), int(iz)


def coordinate_columns(col_to_idx):
    if all(name in col_to_idx for name in ("x", "y", "z")):
        return ("x", "y", "z"), False
    if all(name in col_to_idx for name in ("xu", "yu", "zu")):
        return ("xu", "yu", "zu"), True
    raise ValueError("Dump ATOMS columns must include either x/y/z or xu/yu/zu coordinates.")


def read_dump_frames(dump_path, offset=0):
    with open(dump_path, "r", encoding="utf-8", errors="replace") as handle:
        handle.seek(offset)
        while True:
            line = handle.readline()
            if not line:
                break
            if not line.startswith("ITEM: TIMESTEP"):
                continue

            step_line = handle.readline()
            if not step_line:
                break
            step = parse_int_token(step_line.strip())

            line = handle.readline()
            expect_line_starts(line, "ITEM: NUMBER OF ATOMS")
            n_atoms = int(handle.readline().strip())

            box_header = handle.readline()
            expect_line_starts(box_header, "ITEM: BOX BOUNDS")
            box = parse_box(handle, box_header)

            atoms_header = handle.readline()
            expect_line_starts(atoms_header, "ITEM: ATOMS")
            cols = atoms_header.strip().split()[2:]
            col_to_idx = {name: i for i, name in enumerate(cols)}

            required = ("id", "type", "vx", "vy", "vz")
            missing = [name for name in required if name not in col_to_idx]
            if missing:
                raise ValueError(f"Dump ATOMS columns are missing required fields: {', '.join(missing)}")

            coord_names, unwrapped = coordinate_columns(col_to_idx)
            has_images = all(name in col_to_idx for name in ("ix", "iy", "iz"))
            atoms = []

            for _ in range(n_atoms):
                parts = handle.readline().split()
                if len(parts) < len(cols):
                    raise ValueError("Atom line has fewer fields than the ATOMS header.")

                atom_id = int(parts[col_to_idx["id"]])
                atom_type = int(parts[col_to_idx["type"]])
                raw_x = float(parts[col_to_idx[coord_names[0]]])
                raw_y = float(parts[col_to_idx[coord_names[1]]])
                raw_z = float(parts[col_to_idx[coord_names[2]]])

                if unwrapped:
                    x, y, z, ix, iy, iz = wrap_unwrapped_position(raw_x, raw_y, raw_z, box)
                else:
                    x, y, z = raw_x, raw_y, raw_z
                    if has_images:
                        ix = int(parts[col_to_idx["ix"]])
                        iy = int(parts[col_to_idx["iy"]])
                        iz = int(parts[col_to_idx["iz"]])
                    else:
                        ix = iy = iz = 0

                atoms.append({
                    "id": atom_id,
                    "type": atom_type,
                    "x": x,
                    "y": y,
                    "z": z,
                    "ix": ix,
                    "iy": iy,
                    "iz": iz,
                    "vx": float(parts[col_to_idx["vx"]]),
                    "vy": float(parts[col_to_idx["vy"]]),
                    "vz": float(parts[col_to_idx["vz"]]),
                })

            yield {"step": step, "n_atoms": n_atoms, "box": box, "atoms": atoms}


def total_mass_from_counts(type_counts, masses):
    missing = sorted(atom_type for atom_type in type_counts if atom_type not in masses)
    if missing:
        raise ValueError(
            "Missing mass entries for atom types: "
            + ", ".join(str(atom_type) for atom_type in missing)
        )
    return sum(type_counts[atom_type] * masses[atom_type] for atom_type in type_counts)


def indexed_frame_counts(dump_path):
    """Index frame offsets and atom populations without decoding every coordinate."""
    with open(dump_path, "rb") as handle:
        while True:
            offset = handle.tell()
            line = handle.readline()
            if not line:
                return
            if line.strip() != b"ITEM: TIMESTEP":
                raise ValueError(f"Expected a timestep header at byte {offset}.")
            step = int(handle.readline())
            if handle.readline().strip() != b"ITEM: NUMBER OF ATOMS":
                raise ValueError(f"Missing atom-count header at step {step}.")
            n_atoms = int(handle.readline())
            if not handle.readline().startswith(b"ITEM: BOX BOUNDS"):
                raise ValueError(f"Missing box bounds at step {step}.")
            for _ in range(3):
                handle.readline()
            columns = handle.readline().split()
            if columns[:2] != [b"ITEM:", b"ATOMS"] or b"type" not in columns[2:]:
                raise ValueError(f"Missing atom-type column at step {step}.")
            atom_type_column = columns[2:].index(b"type")
            counts = Counter()
            for _ in range(n_atoms):
                fields = handle.readline().split(None, atom_type_column + 1)
                if len(fields) <= atom_type_column:
                    raise ValueError(f"Truncated atom record at step {step}.")
                counts[int(fields[atom_type_column])] += 1
            yield step, offset, counts


def select_frame_metadata(dump_path, thermo, masses, target_temp, skip_frames=5000):
    matched = []
    type_counts = None

    for step, offset, counts in indexed_frame_counts(dump_path):
        if step not in thermo:
            continue

        if type_counts is None:
            type_counts = counts
        elif counts != type_counts:
            raise ValueError("Atom counts or atom types changed between matched dump frames.")

        matched.append({
            "offset": offset,
            "step": step,
            "temp": thermo[step]["temp"],
            "volume": thermo[step]["volume"],
        })

    if not matched:
        raise ValueError("No common timestep was found between dump frames and log thermo output.")
    total_matched = len(matched)
    if skip_frames >= total_matched:
        raise ValueError(
            f"--skip-frames {skip_frames} leaves no frames to select from "
            f"({total_matched} matched frames total)."
        )
    used_records = matched[skip_frames:]

    total_mass = total_mass_from_counts(type_counts, masses)
    for record in used_records:
        record["density"] = total_mass / record["volume"]

    mean_density = sum(record["density"] for record in used_records) / len(used_records)
    selected = min(
        used_records,
        key=lambda record: (
            abs(record["density"] - mean_density),
            abs(record["temp"] - target_temp),
            -record["step"],
        ),
    )

    return {
        "matched": used_records,
        "total_matched": total_matched,
        "skip_frames": skip_frames,
        "selected": selected,
        "mean_density": mean_density,
        "total_mass": total_mass,
        "type_counts": type_counts,
    }


def load_selected_frame(dump_path, selected_step, offset):
    for frame in read_dump_frames(dump_path, offset):
        if frame["step"] == selected_step:
            return frame
    raise ValueError(f"Selected timestep {selected_step} was not found in the second dump pass.")


def fmt(value):
    return f"{value:.16g}"


def write_lammps_data(output_path, frame, masses, units):
    atoms = sorted(frame["atoms"], key=lambda atom: atom["id"])
    atom_types = sorted({atom["type"] for atom in atoms})
    box = frame["box"]

    with open(output_path, "w", encoding="utf-8") as handle:
        handle.write(
            "LAMMPS data file via select_equilibrium_frame.py, "
            f"timestep = {frame['step']}, units = {units or 'unknown'}\n\n"
        )
        handle.write(f"{len(atoms)} atoms\n")
        handle.write(f"{len(atom_types)} atom types\n\n")
        handle.write(f"{fmt(box['xlo'])} {fmt(box['xhi'])} xlo xhi\n")
        handle.write(f"{fmt(box['ylo'])} {fmt(box['yhi'])} ylo yhi\n")
        handle.write(f"{fmt(box['zlo'])} {fmt(box['zhi'])} zlo zhi\n")
        if box["triclinic"]:
            handle.write(f"{fmt(box['xy'])} {fmt(box['xz'])} {fmt(box['yz'])} xy xz yz\n")
        handle.write("\n")

        handle.write("Masses\n\n")
        for atom_type in atom_types:
            handle.write(f"{atom_type} {fmt(masses[atom_type])}\n")

        handle.write("\nAtoms # atomic\n\n")
        for atom in atoms:
            handle.write(
                f"{atom['id']} {atom['type']} "
                f"{fmt(atom['x'])} {fmt(atom['y'])} {fmt(atom['z'])} "
                f"{atom['ix']} {atom['iy']} {atom['iz']}\n"
            )

        handle.write("\nVelocities\n\n")
        for atom in atoms:
            handle.write(
                f"{atom['id']} {fmt(atom['vx'])} {fmt(atom['vy'])} {fmt(atom['vz'])}\n"
            )


def print_summary(selection, selected_frame, target_temp, output_path):
    selected = selection["selected"]
    mean_density = selection["mean_density"]
    matched = selection["matched"]

    print(f"Matched frames: {selection['total_matched']}")
    print(f"Skipped initial matched frames: {selection['skip_frames']}")
    print(f"Frames used for selection: {len(matched)}")
    print(f"Target temperature: {target_temp:.6g} K")
    print(
        "Mean density: "
        f"{mean_density:.10g} amu/A^3 "
        f"({mean_density * AMU_PER_A3_TO_G_PER_CM3:.10g} g/cm^3)"
    )
    print(f"Selected timestep: {selected['step']}")
    print(f"Selected atoms: {selected_frame['n_atoms']}")
    print(f"Selected Temp: {selected['temp']:.10g} K")
    print(f"Selected Volume: {selected['volume']:.10g} A^3")
    print(
        "Selected density: "
        f"{selected['density']:.10g} amu/A^3 "
        f"({selected['density'] * AMU_PER_A3_TO_G_PER_CM3:.10g} g/cm^3)"
    )
    print(f"|density - mean|: {abs(selected['density'] - mean_density):.10g} amu/A^3")
    print(f"|Temp - target|: {abs(selected['temp'] - target_temp):.10g} K")
    print(f"Saved: {output_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Select an equilibrated NPT dump frame and write a LAMMPS data file."
    )
    parser.add_argument("dump", help="LAMMPS custom dump with id/type/coordinates/velocities")
    parser.add_argument("log", help="LAMMPS log containing thermo Step/Temp/Volume and NPT settings")
    parser.add_argument("--out", default="selected.data", help="Output LAMMPS data file")
    parser.add_argument("--target-temp", type=float, default=None, help="Override target temperature in K")
    parser.add_argument("--mass", default=None, help="Override or add masses, e.g. '1:107.868,2:126.904'")
    parser.add_argument("--skip-frames", type=nonnegative_int, default=5000, help="Discard the first N matched frames (400 K protocol: 5,000)")
    args = parser.parse_args()

    try:
        parsed_log = parse_log(args.log)
        masses = dict(parsed_log["masses"])
        masses.update(parse_mass_override(args.mass))
        if not masses:
            raise ValueError("No mass entries found in the log; provide --mass, e.g. --mass 1:107.868")

        target_temp = choose_target_temp(parsed_log, args.target_temp)
        selection = select_frame_metadata(
            args.dump,
            parsed_log["thermo"],
            masses,
            target_temp,
            skip_frames=args.skip_frames,
        )
        selected_frame = load_selected_frame(args.dump, selection["selected"]["step"], selection["selected"]["offset"])
        write_lammps_data(args.out, selected_frame, masses, parsed_log["units"])
        print_summary(selection, selected_frame, target_temp, Path(args.out))
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
