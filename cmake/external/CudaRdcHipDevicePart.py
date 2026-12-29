#!/usr/bin/env python3
"""Write the device part of a HIP relocatable object (clang new offload driver) as assembly.

The output keeps the embedded device code (.llvm.offloading), the registration entries (llvm_offload_entries or
hip_offloading_entries) and their names (in .llvm.rodata.offloading or ordinary rodata). The host symbols the entries
point to (kernel handles, host shadows of device variables) become undefined references, so an object assembled from
the output carries the device code and its registration without any host code: linked into a shared library with
`-fgpu-rdc --hip-link`, it registers the kernels of host code living in another shared library.

This is a workaround for the missing nvcc-like separate device link in clang/ROCm; replace it once one exists.

Usage:
  CudaRdcHipDevicePart.py <object.o> <output.s>
      writes the device part of one object as assembly (no file if the object has no device code)
  CudaRdcHipDevicePart.py --archive <in.a> <out.a> <compiler> <ar>
      writes an archive of the device parts of the members of a static archive

Requires Python 3.6 or later.
"""

import argparse
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

# Version of the CudaRdcUtils bundle this helper belongs to: CudaRdcUtils.cmake requires its own _CUDA_RDC_VERSION.
# Provisional until the HIP support is merged in the upstream CudaRdcUtils.
CUDA_RDC_VERSION = 15

NAMES = ".llvm.rodata.offloading"
ENTRIES = "llvm_offload_entries"
HIP_ENTRIES = "hip_offloading_entries"
OFFLOADING = ".llvm.offloading"
# Host architecture: the registration entries are read with the x86-64 relocations
EM_X86_64 = 62
R_X86_64_64 = 1
# (Entry section, dedicated names section): (stride, address, name, size offsets, version/kind).
# ROCm 6.4 uses __tgt_offload_entry, with the name in ordinary rodata. ROCm 7.0 uses EntryTy v1
# with HIP kind 3. ROCm 7.2 and later use kind 4 in the shared entry section.
ENTRY_LAYOUTS = {
    (HIP_ENTRIES, None): (32, 0, 8, 16, None),
    (HIP_ENTRIES, NAMES): (56, 16, 24, 32, (1, 3)),
    (ENTRIES, NAMES): (56, 16, 24, 32, (1, 4)),
}


def unsupported(path, what):
    sys.exit(
        f"{path}: {what}. CudaRdcHipDevicePart.py supports the clang new offload driver with HIP registration "
        "entries in hip_offloading_entries (legacy or version 1, kind 3) or llvm_offload_entries (version 1, kind 4)"
    )


def main(path, out):
    data = Path(path).read_bytes()
    if data[:4] != b"\x7fELF" or data[4] != 2 or data[5] != 1:
        sys.exit(f"{path}: not a little-endian ELF64 object")
    (machine,) = struct.unpack_from("<H", data, 0x12)
    if machine != EM_X86_64:
        sys.exit(
            f"{path}: ELF machine {machine} is not x86-64, the only supported host"
        )
    (shoff,) = struct.unpack_from("<Q", data, 0x28)
    shentsize, shnum, shstrndx = struct.unpack_from("<HHH", data, 0x3A)
    if shnum == 0 or shstrndx == 0xFFFF:
        sys.exit(
            f"{path}: ELF extended section numbering (65280 sections or more) is not supported"
        )
    sections = []
    for i in range(shnum):
        name, stype, flags, addr, off, size, link, info, align, entsize = (
            struct.unpack_from("<IIQQQQIIQQ", data, shoff + i * shentsize)
        )
        sections.append(
            dict(
                name=name,
                type=stype,
                flags=flags,
                off=off,
                size=size,
                link=link,
                info=info,
                align=align,
                entsize=entsize,
            )
        )
    shstr = sections[shstrndx]

    def cstr(off):
        return data[off : data.index(b"\0", off)].decode()

    for s in sections:
        s["label"] = cstr(shstr["off"] + s["name"])
    index = {s["label"]: i for i, s in enumerate(sections)}
    if any(label.startswith("__CLANG_OFFLOAD_BUNDLE__") for label in index):
        unsupported(
            path,
            "object compiled with the old offload driver (offload bundles); compile with "
            "--offload-new-driver",
        )
    if OFFLOADING not in index:
        return  # host-only object
    entry_sections = [
        label
        for label in index
        if "offload" in label and "entries" in label and not label.startswith(".rela")
    ]
    other_entries = [
        label for label in entry_sections if label not in (ENTRIES, HIP_ENTRIES)
    ]
    if other_entries:
        unsupported(path, f"unknown registration entry sections {other_entries}")
    if len(entry_sections) > 1:
        unsupported(path, f"multiple registration entry sections {entry_sections}")
    # The section is absent when the object has no kernels or device variables.
    entries = next(iter(entry_sections), None)
    symtab = next(s for s in sections if s["type"] == 2)
    strtab = sections[symtab["link"]]
    symbols = []
    for i in range(symtab["size"] // 24):
        name, info, other, shndx, value, size = struct.unpack_from(
            "<IBBHQQ", data, symtab["off"] + 24 * i
        )
        symbols.append(
            dict(
                name=cstr(strtab["off"] + name),
                bind=info >> 4,
                type=info & 0xF,
                shndx=shndx,
                value=value,
            )
        )
    rela = next(
        (
            s
            for s in sections
            if entries and s["type"] == 4 and s["info"] == index[entries]
        ),
        None,
    )
    relocs = {}
    if rela:
        for i in range(rela["size"] // 24):
            off, info, addend = struct.unpack_from("<QQq", data, rela["off"] + 24 * i)
            if info & 0xFFFFFFFF != R_X86_64_64:
                sys.exit(
                    f"{path}: unexpected relocation type {info & 0xFFFFFFFF} in {entries}"
                )
            relocs[off] = (symbols[info >> 32], addend)

    dev_sec = sections[index[OFFLOADING]]
    tag = "dp_" + str(abs(hash(path)) % 10**12)

    lines = [f"# Device part of {path}", ""]
    if entries and (sections[index[entries]]["size"] or NAMES in index):
        lines += entry_lines(path, data, sections, index, symbols, relocs, tag, entries)
    devfile = Path(f"{out}.offloading.bin")
    devfile.write_bytes(data[dev_sec["off"] : dev_sec["off"] + dev_sec["size"]])
    lines += [
        "",
        f'.section {OFFLOADING},"e",@llvm_offloading',
        f".p2align {max(dev_sec['align'], 1).bit_length() - 1}",
        f'.incbin "{devfile}"',
        "",
    ]
    Path(out).write_text("\n".join(lines))


def entry_lines(path, data, sections, index, symbols, relocs, tag, entries):
    names = NAMES if NAMES in index else None
    layout = ENTRY_LAYOUTS.get((entries, names))
    if layout is None:
        unsupported(path, f"missing {NAMES} for {entries}")
    stride, addr_field, name_field, size_field, version_kind = layout
    entries_sec = sections[index[entries]]
    lines = [
        "",
        f'.section {entries},"aw",@progbits',
        f".p2align {max(entries_sec['align'], 1).bit_length() - 1}",
    ]
    weak = {
        s["value"]: s["name"]
        for s in symbols
        if s["shndx"] == index[entries] and s["bind"] == 2
    }
    blob = data[entries_sec["off"] : entries_sec["off"] + entries_sec["size"]]
    if len(blob) % stride:
        unsupported(path, f"{entries} size {len(blob)} is not a multiple of {stride}")
    # EntryTy can also carry a relocation for the auxiliary address at +48.
    pointer_fields = (
        (addr_field, name_field, 48) if version_kind else (addr_field, name_field)
    )
    if any(pos >= len(blob) or pos % stride not in pointer_fields for pos in relocs):
        unsupported(path, f"unexpected relocation offsets in {entries}")
    name_refs = {}
    for start in range(0, len(blob), stride):
        if version_kind:
            reserved, version, kind = struct.unpack_from("<QHH", blob, start)
            if reserved or (version, kind) != version_kind:
                unsupported(
                    path,
                    f"{entries} entry has reserved {reserved}, version {version}, kind {kind}",
                )
        addr_pos, name_pos = start + addr_field, start + name_field
        if addr_pos not in relocs or name_pos not in relocs:
            unsupported(
                path,
                f"{entries} entry at offset {start} is missing address or name relocation",
            )
        # A host symbol with internal linkage is invisible outside its host library: a kernel launched through it
        # cannot be registered from a separate final library; a variable's entry only serves host symbol access
        sym, addend = relocs[addr_pos]
        if sym["bind"] == 0:
            name = local_name(symbols, sym, addend)
            (size,) = struct.unpack_from("<Q", blob, start + size_field)
            if size == 0:
                sys.exit(
                    f"{path}: kernel {name} has internal linkage (static or in an anonymous namespace); "
                    "give it external linkage (e.g. inline) to launch it from a shared library"
                )
            print(
                f"{path}: warning: device variable {name} has internal linkage; its host-side symbol access is "
                "not registered",
                file=sys.stderr,
            )
            continue
        # Label the string itself so the relocation follows it when the linker merges strings.
        sym, addend = relocs[name_pos]
        shndx, offset = sym["shndx"], sym["value"] + addend
        if (
            sym["bind"] != 0
            or not 0 < shndx < len(sections)
            or (names and shndx != index[names])
        ):
            unsupported(
                path, f"unexpected name relocation in {entries} at offset {name_pos}"
            )
        suffix = str(offset) if names else f"{shndx}_{offset}"
        name_label = f".L{tag}_name{suffix}"
        name_refs.setdefault(shndx, {})[offset] = name_label
        for pos in range(start, start + stride):
            if pos in weak:
                lines += [f".weak {weak[pos]}", f"{weak[pos]}:"]
        pos = start
        while pos < start + stride:
            if pos in relocs:
                sym, addend = relocs[pos]
                target = sym["name"] + (f"{addend:+}" if addend else "")
                lines.append(".quad " + (name_label if pos == name_pos else target))
                pos += 8
            else:
                lines.append(f".byte {blob[pos]}")
                pos += 1
    if names:
        name_refs.setdefault(index[names], {})
    return name_lines(path, data, sections, name_refs, tag) + lines


def name_lines(path, data, sections, name_refs, tag):
    lines = []
    for shndx, labels in sorted(name_refs.items()):
        sec = sections[shndx]
        section = sec["label"]
        # ELF PROGBITS with ALLOC, optionally with MERGE and STRINGS for byte strings.
        if sec["type"] != 1 or (sec["flags"], sec["entsize"]) not in (
            (0x2, 0),
            (0x32, 1),
        ):
            unsupported(path, f"unexpected registration name section {section}")
        blob = data[sec["off"] : sec["off"] + sec["size"]]
        if section == NAMES:
            # Keep the dedicated names section as emitted by clang, including unreferenced names.
            offsets = [0] + [i + 1 for i, byte in enumerate(blob[:-1]) if byte == 0]
            if set(labels).difference(offsets):
                unsupported(
                    path,
                    f"registration name relocation does not point to a string in {section}",
                )
            labels = (
                {offset: f".L{tag}_name{offset}" for offset in offsets} if blob else {}
            )
        attrs = '"aMS",@progbits,1' if sec["flags"] == 0x32 else '"a",@progbits'
        lines.append(f".section {section},{attrs}")
        for offset, label in sorted(labels.items()):
            end = blob.find(b"\0", offset) if 0 <= offset < len(blob) else -1
            if end < 0:
                unsupported(
                    path, f"invalid registration name at offset {offset} in {section}"
                )
            if sec["align"] > 1:
                lines.append(f".p2align {sec['align'].bit_length() - 1}")
            lines += [f"{label}:", '.asciz "' + blob[offset:end].decode() + '"']
    return lines


def local_name(symbols, sym, addend):
    """Name of the local symbol a relocation points to (section symbol + addend, or the symbol itself)"""
    if sym["type"] != 3:
        return sym["name"]
    match = [
        s["name"]
        for s in symbols
        if s["shndx"] == sym["shndx"] and s["value"] == addend and s["type"] != 3
    ]
    return match[0] if match else f"<section {sym['shndx']} + {addend}>"


def archive_members(path):
    """(name, bytes) of the members of a System V / GNU ar archive"""
    data = Path(path).read_bytes()
    if data[:8] != b"!<arch>\n":
        sys.exit(f"{path}: not an ar archive")
    pos, longnames, members = 8, b"", []
    while pos + 60 <= len(data):
        header = data[pos : pos + 60]
        name, size = header[:16].decode().rstrip(), int(header[48:58].decode())
        body = data[pos + 60 : pos + 60 + size]
        pos += 60 + size + (size & 1)
        if name == "//":
            longnames = body
        elif name in ("/", "/SYM64/"):
            continue
        else:
            if name.startswith("/") and name[1:].isdigit():
                off = int(name[1:])
                name = longnames[off : longnames.index(b"\n", off)].decode()
            members.append((name.rstrip("/"), body))
    return members


def archive(src, out, compiler, ar):
    out = Path(out)
    with tempfile.TemporaryDirectory(prefix="hipdev_") as work:
        objects = []
        for i, (name, body) in enumerate(archive_members(src)):
            obj = Path(work) / f"{i}_{Path(name).name}"
            obj.write_bytes(body)
            asm = obj.with_name(obj.name + ".dev.s")
            main(obj, asm)
            if asm.exists():
                dev = obj.with_name(obj.name + ".dev.o")
                subprocess.run([compiler, "-c", str(asm), "-o", str(dev)], check=True)
                objects.append(str(dev))
        if out.exists():
            out.unlink()
        # An empty archive is valid: the library had no device code
        subprocess.run([ar, "qcs", str(out)] + objects, check=True)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--archive",
        nargs=4,
        metavar=("IN", "OUT", "COMPILER", "AR"),
        help="write an archive of the device parts of the members of static archive IN",
    )
    parser.add_argument("object", nargs="?", help="relocatable object to read")
    parser.add_argument("output", nargs="?", help="assembly file to write")
    args = parser.parse_args()
    positionals = [p for p in (args.object, args.output) if p is not None]
    if len(positionals) != (0 if args.archive else 2):
        parser.error("give either --archive IN OUT COMPILER AR or OBJECT OUTPUT")
    return args


if __name__ == "__main__":
    args = parse_args()
    if args.archive:
        archive(*args.archive)
    else:
        main(args.object, args.output)
