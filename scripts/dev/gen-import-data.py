#!/usr/bin/env python3
# Copyright Celeritas contributors: see top-level COPYRIGHT file for details
# SPDX-License-Identifier: (Apache-2.0 OR MIT)
"""Generate hardcoded C++ import data for the unit test harness.

Reads a JSON dump of ``celeritas::ImportData`` (see ``dump_import_data.C``)
and replaces the region between the ``BEGIN GENERATED`` and ``END GENERATED``
markers of a C++ file with functions ``processes()``, ``msc_models()``,
``mu_pair_production_model()``, and the material/particle/parameter helpers.

Grids are trimmed here (not in C++) so that the policy is visible and easy to
change:

- Cross section grids (lambda, lambda_prim, micro xs) are resampled to about
  ``1/THIN_FACTOR`` as many points (minimum ``MIN_POINTS``) by linear
  interpolation.
- Energy loss (dedx) grids are *not* resampled by default. The range is
  integrated from dedx with cubic splines when physics is loaded, and the
  spline oscillates (negative dedx) on coarse grids. ``--thin-dedx`` resamples
  them anyway, which only works if range integration uses the grid's linear
  interpolation (see ``RangeGridCalculator`` and the ``test-import-data``
  skill).
- MSC tables are not resampled. Muon Wentzel VI tables span the full energy
  range, but ``WentzelVIMscParams`` requires identical energy bounds for every
  particle, so they are clipped (exactly, at a grid node) to the bounds of
  the e-/e+ tables.
- The muon pair production (MuPPET) table (which is 21 x 1001 points) is
  subsampled at evenly spaced nodes to ``MUPP_NX`` x ``MUPP_NY`` points.
"""

import argparse
import json
import math
import re
import sys
from bisect import bisect_right
from pathlib import Path
from textwrap import dedent, indent

SRC = Path(__file__).resolve().parents[2] / "src" / "celeritas"
BEGIN = "// BEGIN GENERATED"
END = "// END GENERATED"
G4_VERSION = "11.3.2"  # reference physics version: see test/Test.hh

# Trimming parameters
DIGITS = 5  # digits after the decimal point: 6 significant digits
MIN_POINTS = 12  # never thin a grid below this many points
THIN_FACTOR = 4  # keep 1/N of the points of a grid
MUPP_NX = 11  # points kept in the MuPPET table energy axis
MUPP_NY = 9  # points kept in the MuPPET table fraction axis
CLIP_TOL = 1e-6  # allowed distance (in grid cells) of a clip bound to a node

PDG_NAMES = {
    -11: "positron",
    11: "electron",
    22: "gamma",
    -13: "mu_plus",
    13: "mu_minus",
}
NL = "\n"


def parse_enum(header, name):
    """Return the list of enumerator names (without ``size_``) of an enum."""
    text = (SRC / header).read_text()
    m = re.search(rf"enum class {name}\b[^{{]*\{{(.*?)\}};", text, re.S)
    if not m:
        raise RuntimeError(f"enum {name} not found in {header}")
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
    """A value emitted at the full precision of the JSON dump.

    Used for grid bounds (log energies), which are compared exactly against
    each other and against the model limits, and for the lambda continuity fix
    in ``Generator.join_lambda``.
    """


# NUMERIC HELPERS
def linspace(start, stop, num):
    """Return ``num`` evenly spaced values from start to stop (inclusive)."""
    if num < 2:
        return [start][:num]
    step = (stop - start) / (num - 1)
    return [start + i * step for i in range(num - 1)] + [stop]


def interp(x, xp, fp):
    """Piecewise-linear interpolation of ``(xp, fp)`` at each value of x."""
    last = len(xp) - 2
    result = []
    for v in x:
        i = min(max(bisect_right(xp, v) - 1, 0), last)
        f = (v - xp[i]) / (xp[i + 1] - xp[i])
        if f in (0, 1):
            # Preserve the exact node value (and its type)
            result.append(fp[i + int(f)])
        else:
            result.append(fp[i] * (1 - f) + fp[i + 1] * f)
    return result


def pick(n, m):
    """Return ``m`` indices evenly spread over ``range(n)``, with both ends."""
    return [round(i) for i in linspace(0, n - 1, m)]


def resample(y, min_points=MIN_POINTS, factor=THIN_FACTOR):
    """Linearly resample a uniform-in-log-x grid to fewer points."""
    n = len(y)
    if n <= min_points:
        return y
    m = max(min_points, round(n / factor))
    return interp(linspace(0, n - 1, m), range(n), y)


def rnd(x):
    """Round to the precision that ``num`` will emit."""
    return float(f"{x:.{DIGITS}e}")


# FORMATTING HELPERS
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
    mant, exp = f"{x:.{DIGITS}e}".split("e")
    if "." in mant:
        mant = mant.rstrip("0").rstrip(".")
    return f"{mant}e{exp}" if int(exp) else mant


def numbers(values):
    """Comma-separated C++ literals."""
    return ", ".join(num(v) for v in values)


def embraced(text):
    """Surround text with braces."""
    return f"{{{text}}}"


def indented(text):
    """Indent every line of a block by one level."""
    return indent(text, "    ")


def block(body):
    """A brace-delimited block with an indented body."""
    return embraced(f"{NL}{indented(body)}{NL}")


def multiline(items):
    """A braced list with one item per line."""
    return block(",\n".join(items))


def function(signature, body):
    """A function definition followed by a blank line."""
    return f"{signature}\n{block(body)}\n"


def vector_function(type_, name, items):
    """A function returning a braced list of items."""
    return function(f"std::vector<{type_}> {name}()", f"return {multiline(items)};")


class Generator:
    def __init__(self, data, thin_dedx):
        self.d = data
        self.e = Enums()
        self.thin_dedx = thin_dedx
        self.names = []

    # GRIDS
    def ugrid(self, g, thin=True):
        lo, hi = g["x"]["data_"]
        y = resample(g["y"]) if thin else g["y"]
        return f"ugrid({num(Exact(lo))}, {num(Exact(hi))}, {embraced(numbers(y))})"

    def table(self, t, thin=True):
        if not t["grids"]:
            return "ImportPhysicsTable{}"
        xu, yu = (self.e.units[t[k]] for k in ("x_units", "y_units"))
        grids = multiline(self.ugrid(g, thin) for g in t["grids"])
        return f"table(ImportUnits::{xu}, ImportUnits::{yu}, {grids})"

    def model_material(self, m):
        lo, hi = m["energy"]["data_"]
        grids = "{}"
        if m["micro_xs"]:
            grids = multiline(self.ugrid(g) for g in m["micro_xs"])
        return f"model_material({num(lo)}, {num(hi)}, {grids})"

    # PROCESSES
    def join_lambda(self, p):
        """Keep lambda and lambda_prim continuous after rounding.

        ``ImportedProcessAdapter`` asserts that the first value of the upper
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

    def model(self, m):
        mats = multiline(self.model_material(x) for x in m["materials"])
        cls = self.e.model[m["model_class"]]
        lo, hi = num(m["low_energy_limit"]), num(m["high_energy_limit"])
        args = f"ImportModelClass::{cls}, {lo}, {hi}, {mats}"
        return f"p.models.push_back(model({args}));"

    def process(self, p):
        e = self.e
        self.join_lambda(p)
        name = f"{PDG_NAMES[p['particle_pdg']]}_{e.proc_class[p['process_class']]}"
        self.names.append(name)
        pc = e.proc_class[p["process_class"]]
        pt = e.proc_type[p["process_type"]]
        lines = [
            dedent(f"""\
                ImportProcess p;
                p.particle_pdg = {p["particle_pdg"]};
                p.secondary_pdg = {p["secondary_pdg"]};
                p.process_type = ImportProcessType::{pt};
                p.process_class = ImportProcessClass::{pc};""")
        ]
        lines += [self.model(m) for m in p["models"]]
        for key in ("lambda", "lambda_prim", "dedx"):
            if p[key]["grids"]:
                thin = self.thin_dedx or key != "dedx"
                lines.append(f"p.{key} = {self.table(p[key], thin)};")
        if p["applies_at_rest"]:
            lines.append("p.applies_at_rest = true;")
        lines.append("return p;")
        return function(f"ImportProcess {name}()", NL.join(lines))

    # MSC
    def clip_wentzel(self, model):
        """Return the xs table, clipped to the e-/e+ Wentzel VI energy bounds.

        ``WentzelVIMscParams`` requires the same energy bounds for all
        particles, but Geant4 builds the muon tables over the full energy
        range while e-/e+ use Urban msc at low energy.
        """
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
            step = (ghi - glo) / (len(g["y"]) - 1)
            first, last = (lo - glo) / step, (hi - glo) / step
            if max(abs(first - round(first)), abs(last - round(last))) > CLIP_TOL:
                raise RuntimeError("cannot clip grid exactly at a node")
            g = dict(g)
            g["x"] = dict(g["x"], data_=[lo, hi])
            g["y"] = g["y"][round(first) : round(last) + 1]
            grids.append(g)
        return dict(table, grids=grids)

    def msc_models(self):
        funcs, names = [], []
        for m in self.d["msc_models"]:
            pdg = PDG_NAMES.get(m["particle_pdg"], str(m["particle_pdg"]))
            cls = self.e.model[m["model_class"]]
            name = f"msc_{pdg}_{cls}"
            names.append(name)
            table = self.table(self.clip_wentzel(m), thin=False)
            body = NL.join(
                [
                    "ImportMscModel m;",
                    f"m.particle_pdg = {m['particle_pdg']};",
                    f"m.model_class = ImportModelClass::{cls};",
                    f"m.xs_table = {table};",
                    "return m;",
                ]
            )
            funcs.append(function(f"ImportMscModel {name}()", body))
        return NL.join(funcs), names

    # MUON PAIR PRODUCTION
    def mupp(self):
        mt = self.d["mu_production"]["muppet_table"]
        lines = ["inp::MuPairProductionModel m;", "auto& t = m.muppet_table;"]
        for z, g in zip(mt["atomic_number"], mt["grids"]):
            nx, ny = len(g["x"]), len(g["y"])
            ix_keep = pick(nx, min(nx, MUPP_NX))
            iy_keep = pick(ny, min(ny, MUPP_NY))
            xs = embraced(numbers(g["x"][i] for i in ix_keep))
            ys = embraced(numbers(g["y"][i] for i in iy_keep))
            val = embraced(
                numbers(g["value"][ix * ny + iy] for ix in ix_keep for iy in iy_keep)
            )
            lines.append(f"t.atomic_number.push_back(AtomicNumber{{{z['value_']}}});")
            lines.append(f"t.grids.push_back(twod_grid({xs}, {ys}, {val}));")
        lines.append("return m;")
        sig = "inp::MuPairProductionModel mu_pair_production_model()"
        return function(sig, NL.join(lines))

    # SMALL DATA
    def small(self):
        d, e = self.d, self.e
        isotopes = [
            embraced(
                f'"{i["name"]}", {i["atomic_number"]}, {i["atomic_mass_number"]}, '
                + numbers(
                    i[k]
                    for k in (
                        "binding_energy",
                        "proton_loss_energy",
                        "neutron_loss_energy",
                        "nuclear_mass",
                    )
                )
            )
            for i in d["isotopes"]
        ]
        elements = [
            embraced(
                f'"{x["name"]}", {x["atomic_number"]}, {num(x["atomic_mass"])}, '
                + embraced(
                    ", ".join(
                        embraced(f"{f['first']}, {num(f['second'])}")
                        for f in x["isotopes_fractions"]
                    )
                )
            )
            for x in d["elements"]
        ]
        geo_materials = [
            embraced(
                f'"{m["name"]}", ImportMaterialState::{e.state[m["state"]]}, '
                f"{num(m['temperature'])}, {num(m['number_density'])}, "
                + embraced(
                    ", ".join(
                        embraced(f"{c['element_id']}, {num(c['number_fraction'])}")
                        for c in m["elements"]
                    )
                )
            )
            for m in d["geo_materials"]
        ]
        volumes = [
            embraced(
                f"{v['geo_material_id']}, {v['region_id']}, {v['phys_material_id']}, "
                f'"{v["name"]}", "{v["solid_name"]}"'
            )
            for v in d["volumes"]
        ]
        particles = [
            embraced(
                f'"{p["name"]}", PDGNumber{{{p["pdg"]["value_"]}}}, '
                f"MevMass{{{num(p['mass']['value_'])}}}, "
                f"Charge{{{num(p['charge']['value_'])}}}, "
                + (num(p["decay_constant"]) if p["decay_constant"] else "0")
            )
            for p in d["particles"]
        ]
        return NL.join(
            [
                vector_function("ImportIsotope", "isotopes", isotopes),
                vector_function("ImportElement", "elements", elements),
                vector_function("ImportGeoMaterial", "geo_materials", geo_materials),
                self.phys_materials(),
                vector_function("ImportVolume", "volumes", volumes),
                vector_function("inp::Particle", "particles", particles),
                self.em_params(),
                self.trans_params(),
            ]
        )

    def phys_materials(self):
        lines = ["std::vector<ImportPhysMaterial> result;"]
        for m in self.d["phys_materials"]:
            cutoffs = [
                f"m.pdg_cutoffs[{c['first']}] = "
                + embraced(f"{num(c['second']['energy'])}, {num(c['second']['range'])}")
                + ";"
                for c in m["pdg_cutoffs"]
            ]
            body = NL.join(
                [
                    "ImportPhysMaterial m;",
                    f"m.geo_material_id = {m['geo_material_id']};",
                ]
                + cutoffs
                + ["result.push_back(std::move(m));"]
            )
            lines.append(block(body))
        lines.append("return result;")
        sig = "std::vector<ImportPhysMaterial> phys_materials()"
        return function(sig, NL.join(lines))

    def em_params(self):
        lines = ["ImportEmParameters p;"]
        for k, v in self.d["em_params"].items():
            if k in ("_typename", "interpolation"):
                continue
            if k in ("msc_step_algorithm", "msc_muhad_step_algorithm"):
                v = f"MscStepLimitAlgorithm::{self.e.msc_step[v]}"
            elif k == "form_factor":
                v = f"NuclearFormFactorType::{self.e.form[v]}"
            else:
                v = num(v)
            lines.append(f"p.{k} = {v};")
        lines.append("return p;")
        return function("ImportEmParameters em_params()", NL.join(lines))

    def trans_params(self):
        t = self.d["trans_params"]
        lines = ["ImportTransParameters p;"]
        for ent in t["looping"]:
            s = ent["second"]
            value = embraced(f"{s['threshold_trials']}, {num(s['important_energy'])}")
            lines.append(f"p.looping[{ent['first']}] = {value};")
        lines.append(f"p.max_substeps = {t['max_substeps']};")
        lines.append("return p;")
        return function("ImportTransParameters trans_params()", NL.join(lines))

    def generate(self):
        procs = [self.process(p) for p in self.d["processes"]]
        assert len(set(self.names)) == len(self.names), self.names
        msc, msc_names = self.msc_models()
        bar = "//" + "-" * 75 + "//"
        parts = [
            f"{BEGIN} (scripts/dev/gen-import-data.py; Geant4 {G4_VERSION}; "
            "do not edit by hand)",
            f"{bar}\n// PROCESSES (cross sections in CGS units)\n{bar}",
            NL.join(procs),
            msc,
            self.mupp(),
            self.small(),
            vector_function(
                "ImportProcess", "processes", [f"{n}()" for n in self.names]
            ).rstrip(NL),
            "",
            vector_function(
                "ImportMscModel", "msc_models", [f"{n}()" for n in msc_names]
            ).rstrip(NL),
            END,
        ]
        return NL.join(parts)


def splice(path, generated):
    text = Path(path).read_text()
    i, j = text.index(BEGIN), text.index(END) + len(END)
    Path(path).write_text(text[:i] + generated + text[j:])


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("json", help="ImportData JSON dump")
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
