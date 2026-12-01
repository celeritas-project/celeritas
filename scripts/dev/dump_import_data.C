// Copyright Celeritas contributors: see top-level COPYRIGHT file for details
// SPDX-License-Identifier: (Apache-2.0 OR MIT)
//
// Dump a ROOT file written by celer-export-geant as full-precision JSON.
//
//   root -l -b -q 'dump_import_data.C("in.root", "out.json")'
//
// Run with libceleritas in the library path. The default ROOT JSON float
// format has only 15 significant digits, which is not enough for tests that
// compare to 1e-12.
#include <fstream>
#include <TBufferJSON.h>
#include <TClass.h>
#include <TFile.h>
#include <TSystem.h>
#include <TTree.h>

void dump_import_data(char const* in, char const* out)
{
    gSystem->Load("libceleritas");
    auto* f = TFile::Open(in);
    auto* t = static_cast<TTree*>(f->Get("geant4_data"));
    auto* cls = TClass::GetClass("celeritas::ImportData");
    void* p = cls->New();
    t->GetBranch("ImportData")->SetAddress(&p);
    t->GetEntry(0);
    TBufferJSON::SetFloatFormat("%.17g");
    std::ofstream os(out);
    os << TBufferJSON::ConvertToJSON(p, cls);
}
