#!/usr/bin/env python3
# Copyright Celeritas contributors: see top-level COPYRIGHT file for details
# SPDX-License-Identifier: (Apache-2.0 OR MIT)
"""Generate hardcoded C++ import data for the unit test harness.

Reads a full-precision JSON dump of \\c celeritas::ImportData (see
\\c dump_import_data.C) and replaces the region between the
\\c BEGIN GENERATED and \\c END GENERATED markers of a C++ file with functions
\\c processes(), \\c msc_models(), \\c mu_pair_production_model(), and the
material/particle/parameter helpers.

Grids are trimmed here (not in C++) so that the policy is visible and easy to
change:

- Cross section grids (lambda, lambda_prim, micro xs) are resampled to about
  1/4 as many points (minimum 12) by linear interpolation.
- Energy loss (dedx) grids are NOT resampled by default. The range is
  integrated from dedx with cubic splines when physics is loaded, and the
  spline oscillates (negative dedx) on coarse grids. --thin-dedx resamples
  them anyway, which only works if range integration uses the grid's linear
  interpolation (see the test-import-data skill).
  TODO: replace the uniform dedx grids with nonuniform grids.
- MSC tables are not resampled. Muon Wentzel VI tables span the full energy
  range, but WentzelVIMscParams requires identical energy bounds for every
  particle, so they are clipped (exactly, at a grid node) to the bounds of
  the e-/e+ tables.
- The muon pair production (MuPPET) table (which is 21 x 1001 points) is
  subsampled at evenly spaced nodes to MUPP_NX x MUPP_NY points.
"""

import argparse
import json
import math
import re
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[2] / "src" / "celeritas"
MUPP_NX = 11  # points kept in the MuPPET table energy axis
MUPP_NY = 9  # points kept in the MuPPET table fraction axis
BEGIN = "// BEGIN GENERATED"
END = "// END GENERATED"
PDG_NAMES = {
    -11: "positron",
    11: "electron",
    22: "gamma",
    -13: "mu_plus",
    13: "mu_minus",
}


def parse_enum(header, name):
    """Return the list of enumerator names (without size_) from a header."""
    text = (SRC / header).read_text()
    m = re.search(r"enum class %s\b[^{]*\{(.*?)\};" % name, text, re.S)
    if not m:
        raise RuntimeError("enum %s not found in %s" % (name, header))
    body = re.sub(r"//[^\n]*|/\*.*?\*/", "", m.group(1), flags=re.S)
    names = [x.split("=")[0].strip() for x in body.split(",")]
    return [x for x in names if x and x != "size_"]


class Enums:
    """Enumerator tables, parsed from the headers so they cannot drift."""

    def __init__(self):
        self.proc_class = parse_enum("io/ImportProcess.hh", "ImportProcessClass")
        self.proc_type = parse_enum("io/ImportProcess.hh", "ImportProcessType")
        self.model = parse_enum("io/ImportModel.hh", "ImportModelClass")
        self.units = parse_enum("io/ImportUnits.hh", "ImportUnits")
        self.state = parse_enum("io/ImportMaterial.hh", "ImportMaterialState")
        self.msc_step = parse_enum("Types.hh", "MscStepLimitAlgorithm")
        self.form = parse_enum("Types.hh", "NuclearFormFactorType")


class Exact(float):
    """A value emitted at full precision.

    Used for grid bounds (log energies), which msc parameters compare exactly
    across particles, and for the lambda continuity fix in join_lambda.
    """


def rnd(x):
    """Round to the precision that num() will emit."""
    return float("%.5e" % x)


def num(x):
    """Format a number as a C++ literal."""
    if isinstance(x, Exact):
        return repr(float(x))
    if isinstance(x, bool):
        return "true" if x else "false"
    if isinstance(x, int) and abs(x) < 2**31:
        return str(x)
    x = float(x)
    if x == float("inf"):
        return "std::numeric_limits<double>::infinity()"
    # Six significant digits: test data need not reproduce Geant4 exactly
    mant, exp = ("%.5e" % x).split("e")
    if "." in mant:
        mant = mant.rstrip("0").rstrip(".")
    return mant + "e" + exp if int(exp) else mant


def wrap(values, indent):
    """Format a comma-separated list wrapped at 78 columns."""
    lines, cur = [], ""
    for v in values:
        piece = num(v) + ", "
        if len(indent) + len(cur) + len(piece) > 78:
            lines.append(cur.rstrip())
            cur = ""
        cur += piece
    lines.append(cur.rstrip().rstrip(","))
    return ("\n" + indent).join(lines)


def pick(n, m):
    """Return m indices evenly spread over range(n), including both ends."""
    return [round(j * (n - 1) / (m - 1)) for j in range(m)]


def resample(y, min_points=12, factor=4, skip_below=0):
    r"""Linearly resample a uniform-in-log-x grid to fewer points.

    Grids with at most \c skip_below points are returned unchanged.
    """
    n = len(y)
    if n <= max(min_points, skip_below):
        return y
    m = max(min_points, round(n / factor))
    out = []
    for j in range(m):
        t = j * (n - 1) / (m - 1)
        i = int(t)
        f = t - i
        out.append(y[i] if i >= n - 1 or f == 0 else y[i] * (1 - f) + y[i + 1] * f)
    return out


class Generator:
    def __init__(self, data, thin_dedx):
        self.d = data
        self.e = Enums()
        self.thin_dedx = thin_dedx
        self.names = []

    # GRIDS
    def ugrid(self, g, ind, thin=True, skip_below=0):
        lo, hi = g["x"]["data_"]
        y = resample(g["y"], skip_below=skip_below) if thin else g["y"]
        return "ugrid(%s, %s, {\n%s    %s})" % (
            num(Exact(lo)),
            num(Exact(hi)),
            ind,
            wrap(y, ind + "    "),
        )

    def table(self, t, ind, thin=True, skip_below=0):
        if not t["grids"]:
            return "ImportPhysicsTable{}"
        inner = (",\n" + ind + "    ").join(
            self.ugrid(g, ind + "    ", thin, skip_below) for g in t["grids"]
        )
        return "table(ImportUnits::%s, ImportUnits::%s, {\n%s    %s})" % (
            self.e.units[t["x_units"]],
            self.e.units[t["y_units"]],
            ind,
            inner,
        )

    def model_material(self, m, ind):
        lo, hi = m["energy"]["data_"]
        if not m["micro_xs"]:
            return "model_material(%s, %s, {})" % (num(lo), num(hi))
        inner = (",\n" + ind + "    ").join(
            self.ugrid(g, ind + "    ") for g in m["micro_xs"]
        )
        return "model_material(%s, %s, {\n%s    %s})" % (num(lo), num(hi), ind, inner)

    # PROCESSES
    def join_lambda(self, p):
        """Keep lambda and lambda_prim continuous after rounding.

        ImportedProcessAdapter asserts that the first value of the upper
        (lambda_prim) grid equals the last of the lower grid times the
        exponential of the junction energy, to 1e-12. Rounded data would
        violate that, so recompute the one upper value at full precision.
        """
        lo, up = p["lambda"]["grids"], p["lambda_prim"]["grids"]
        for gl, gu in zip(lo, up):
            if not gl["y"] or not gu["y"]:
                continue
            xlo = float(gu["x"]["data_"][0])
            gu["y"][0] = Exact(rnd(gl["y"][-1]) * math.exp(xlo))

    def process(self, p):
        e = self.e
        self.join_lambda(p)
        name = "%s_%s" % (
            PDG_NAMES[p["particle_pdg"]],
            e.proc_class[p["process_class"]],
        )
        self.names.append(name)
        out = [
            "ImportProcess %s()\n{\n    ImportProcess p;" % name,
            "    p.particle_pdg = %d;\n    p.secondary_pdg = %d;"
            % (p["particle_pdg"], p["secondary_pdg"]),
            "    p.process_type = ImportProcessType::%s;"
            % e.proc_type[p["process_type"]],
            "    p.process_class = ImportProcessClass::%s;"
            % e.proc_class[p["process_class"]],
        ]
        for m in p["models"]:
            mats = ",\n        ".join(
                self.model_material(x, "        ") for x in m["materials"]
            )
            out.append(
                "    p.models.push_back(model(ImportModelClass::%s, %s, %s, {\n"
                "        %s}));"
                % (
                    e.model[m["model_class"]],
                    num(m["low_energy_limit"]),
                    num(m["high_energy_limit"]),
                    mats,
                )
            )
        for key in ("lambda", "lambda_prim", "dedx"):
            if p[key]["grids"]:
                thin = self.thin_dedx or key != "dedx"
                out.append("    p.%s = %s;" % (key, self.table(p[key], "    ", thin)))
        if p["applies_at_rest"]:
            out.append("    p.applies_at_rest = true;")
        out.append("    return p;\n}\n")
        return "\n".join(out)

    def clip_wentzel(self, model):
        """Return the xs table, clipped to the e-/e+ Wentzel VI energy bounds."""
        table = model["xs_table"]
        wvi = self.e.model.index("wentzel_vi_uni")
        if model["model_class"] != wvi:
            return table
        ref = next(
            m
            for m in self.d["msc_models"]
            if m["model_class"] == wvi and abs(m["particle_pdg"]) == 11
        )
        lo, hi = ref["xs_table"]["grids"][0]["x"]["data_"]
        grids = []
        for g in table["grids"]:
            glo, ghi = g["x"]["data_"]
            n = len(g["y"])
            step = (ghi - glo) / (n - 1)
            first, last = (lo - glo) / step, (hi - glo) / step
            if abs(first - round(first)) > 1e-6 or abs(last - round(last)) > 1e-6:
                raise RuntimeError("cannot clip grid exactly at a node")
            g = dict(g)
            g["x"] = dict(g["x"], data_=[lo, hi])
            g["y"] = g["y"][round(first) : round(last) + 1]
            grids.append(g)
        return dict(table, grids=grids)

    def msc_models(self):
        out, names = [], []
        for i, m in enumerate(self.d["msc_models"]):
            name = "msc_%s_%s" % (
                PDG_NAMES.get(m["particle_pdg"], str(m["particle_pdg"])),
                self.e.model[m["model_class"]],
            )
            names.append(name)
            out.append(
                "ImportMscModel %s()\n{\n    ImportMscModel m;\n"
                "    m.particle_pdg = %d;\n    m.model_class = ImportModelClass::%s;\n"
                "    m.xs_table = %s;\n    return m;\n}\n"
                % (
                    name,
                    m["particle_pdg"],
                    self.e.model[m["model_class"]],
                    self.table(self.clip_wentzel(m), "    ", thin=False),
                )
            )
        return "\n".join(out), names

    def mupp(self):
        mt = self.d["mu_production"]["muppet_table"]
        out = [
            "inp::MuPairProductionModel mu_pair_production_model()\n{\n"
            "    inp::MuPairProductionModel m;\n    auto& t = m.muppet_table;"
        ]
        for z, g in zip(mt["atomic_number"], mt["grids"]):
            nx, ny = len(g["x"]), len(g["y"])
            ix_keep = pick(nx, min(nx, MUPP_NX))
            iy_keep = pick(ny, min(ny, MUPP_NY))
            xs = [g["x"][i] for i in ix_keep]
            ys = [g["y"][i] for i in iy_keep]
            val = [g["value"][ix * ny + iy] for ix in ix_keep for iy in iy_keep]
            out.append("    t.atomic_number.push_back(AtomicNumber{%d});" % z["value_"])
            out.append(
                "    t.grids.push_back(twod_grid(\n        {%s},\n        {%s},\n"
                "        {%s}));"
                % (wrap(xs, "         "), wrap(ys, "         "), wrap(val, "         "))
            )
        out.append("    return m;\n}\n")
        return "\n".join(out)

    # SMALL DATA
    def small(self):
        d, e = self.d, self.e
        out = []
        out.append(
            "std::vector<ImportIsotope> isotopes()\n{\n    return {\n"
            + ",\n".join(
                '        {"%s", %d, %d, %s, %s, %s, %s}'
                % (
                    i["name"],
                    i["atomic_number"],
                    i["atomic_mass_number"],
                    num(i["binding_energy"]),
                    num(i["proton_loss_energy"]),
                    num(i["neutron_loss_energy"]),
                    num(i["nuclear_mass"]),
                )
                for i in d["isotopes"]
            )
            + "\n    };\n}\n"
        )
        out.append(
            "std::vector<ImportElement> elements()\n{\n    return {\n"
            + ",\n".join(
                '        {"%s", %d, %s, {%s}}'
                % (
                    x["name"],
                    x["atomic_number"],
                    num(x["atomic_mass"]),
                    ", ".join(
                        "{%d, %s}" % (f["first"], num(f["second"]))
                        for f in x["isotopes_fractions"]
                    ),
                )
                for x in d["elements"]
            )
            + "\n    };\n}\n"
        )
        out.append(
            "std::vector<ImportGeoMaterial> geo_materials()\n{\n    return {\n"
            + ",\n".join(
                '        {"%s", ImportMaterialState::%s, %s, %s, {%s}}'
                % (
                    m["name"],
                    e.state[m["state"]],
                    num(m["temperature"]),
                    num(m["number_density"]),
                    ", ".join(
                        "{%d, %s}" % (c["element_id"], num(c["number_fraction"]))
                        for c in m["elements"]
                    ),
                )
                for m in d["geo_materials"]
            )
            + "\n    };\n}\n"
        )
        out.append(self.phys_materials())
        out.append(
            "std::vector<ImportVolume> volumes()\n{\n    return {\n"
            + ",\n".join(
                '        {%d, %d, %d, "%s", "%s"}'
                % (
                    v["geo_material_id"],
                    v["region_id"],
                    v["phys_material_id"],
                    v["name"],
                    v["solid_name"],
                )
                for v in d["volumes"]
            )
            + "\n    };\n}\n"
        )
        out.append(
            "std::vector<inp::Particle> particles()\n{\n    return {\n"
            + ",\n".join(
                '        {"%s", PDGNumber{%d}, MevMass{%s}, Charge{%s}, %s}'
                % (
                    p["name"],
                    p["pdg"]["value_"],
                    num(p["mass"]["value_"]),
                    num(p["charge"]["value_"]),
                    num(p["decay_constant"]) if p["decay_constant"] else "0",
                )
                for p in d["particles"]
            )
            + "\n    };\n}\n"
        )
        out.append(self.em_params())
        out.append(self.trans_params())
        return "\n".join(out)

    def phys_materials(self):
        out = [
            "std::vector<ImportPhysMaterial> phys_materials()\n{\n"
            "    std::vector<ImportPhysMaterial> result;"
        ]
        for m in self.d["phys_materials"]:
            out.append(
                "    {\n        ImportPhysMaterial m;\n"
                "        m.geo_material_id = %d;" % m["geo_material_id"]
            )
            for c in m["pdg_cutoffs"]:
                out.append(
                    "        m.pdg_cutoffs[%d] = {%s, %s};"
                    % (
                        c["first"],
                        num(c["second"]["energy"]),
                        num(c["second"]["range"]),
                    )
                )
            out.append("        result.push_back(std::move(m));\n    }")
        out.append("    return result;\n}\n")
        return "\n".join(out)

    def em_params(self):
        out = ["ImportEmParameters em_params()\n{\n    ImportEmParameters p;"]
        for k, v in self.d["em_params"].items():
            if k in ("_typename", "interpolation"):
                continue
            if k in ("msc_step_algorithm", "msc_muhad_step_algorithm"):
                v = "MscStepLimitAlgorithm::" + self.e.msc_step[v]
            elif k == "form_factor":
                v = "NuclearFormFactorType::" + self.e.form[v]
            else:
                v = num(v)
            out.append("    p.%s = %s;" % (k, v))
        out.append("    return p;\n}\n")
        return "\n".join(out)

    def trans_params(self):
        t = self.d["trans_params"]
        out = ["ImportTransParameters trans_params()\n{\n    ImportTransParameters p;"]
        for ent in t["looping"]:
            out.append(
                "    p.looping[%d] = {%d, %s};"
                % (
                    ent["first"],
                    ent["second"]["threshold_trials"],
                    num(ent["second"]["important_energy"]),
                )
            )
        out.append("    p.max_substeps = %d;\n    return p;\n}\n" % t["max_substeps"])
        return "\n".join(out)

    def generate(self):
        procs = [self.process(p) for p in self.d["processes"]]
        assert len(set(self.names)) == len(self.names), self.names
        msc, msc_names = self.msc_models()
        lst = lambda names: (
            "\n        " + ",\n        ".join("%s()" % n for n in names) + "\n    "
        )
        parts = [
            BEGIN + " (scripts/dev/gen-import-data.py; do not edit by hand)",
            "//"
            + "-" * 75
            + "//\n// PROCESSES (cross sections in CGS units)\n//"
            + "-" * 75
            + "//",
            "\n".join(procs),
            msc,
            self.mupp(),
            self.small(),
            "std::vector<ImportProcess> processes()\n{\n"
            "    return {%s};\n}\n" % lst(self.names),
            "std::vector<ImportMscModel> msc_models()\n{\n"
            "    return {%s};\n}" % lst(msc_names),
            END,
        ]
        return "\n".join(parts)


def splice(path, generated):
    text = Path(path).read_text()
    i, j = text.index(BEGIN), text.index(END) + len(END)
    Path(path).write_text(text[:i] + generated + text[j:])


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("json", help="full-precision ImportData JSON")
    ap.add_argument("cc", help="C++ file containing the generated markers")
    ap.add_argument(
        "--thin-dedx",
        action="store_true",
        help="resample dedx grids (needs linear range integration)",
    )
    args = ap.parse_args()
    data = json.load(open(args.json))
    splice(args.cc, Generator(data, args.thin_dedx).generate())
    return 0


if __name__ == "__main__":
    sys.exit(main())
