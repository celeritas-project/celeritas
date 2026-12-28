//------------------------------- -*- C++ -*- -------------------------------//
// Copyright Celeritas contributors: see top-level COPYRIGHT file for details
// SPDX-License-Identifier: (Apache-2.0 OR MIT)
//---------------------------------------------------------------------------//
//! \file celeritas/ext/RootInterfaceLinkDef.h
//! \brief Define the classes added to the ROOT dictionary
//---------------------------------------------------------------------------//
#ifdef __ROOTCLING__

// clang-format off
// Import data
#pragma link C++ class celeritas::ImportAtomicRelaxation+;
#pragma link C++ class celeritas::ImportAtomicSubshell+;
#pragma link C++ class celeritas::ImportAtomicTransition+;
#pragma link C++ class celeritas::ImportData+;
#pragma link C++ class celeritas::ImportElement+;
#pragma link C++ class celeritas::ImportGeoMaterial+;
#pragma link C++ class celeritas::ImportIsotope+;
#pragma link C++ class celeritas::ImportLivermorePE+;
#pragma link C++ class celeritas::ImportLivermoreSubshell+;
#pragma link C++ class celeritas::ImportMatElemComponent+;
#pragma link C++ class celeritas::ImportModel+;
#pragma link C++ class celeritas::ImportModelMaterial+;
#pragma link C++ class celeritas::ImportModelMaterial::EnergyBound+;
#pragma link C++ class celeritas::ImportMscModel+;
#pragma link C++ class celeritas::ImportOpticalMaterial+;
#pragma link C++ class celeritas::ImportOpticalProperty+;
#pragma link C++ class celeritas::ImportPhysicsTable+;
#pragma link C++ class celeritas::ImportPhysMaterial+;
#pragma link C++ class celeritas::ImportProcess+;
#pragma link C++ class celeritas::ImportProductionCut+;
#pragma link C++ class celeritas::ImportVolume+;


// Input data
#pragma link C++ class celeritas::inp::CoulombScatteringOptions+;
#pragma link C++ class celeritas::inp::DecayPhysics+;
#pragma link C++ class celeritas::inp::EmPhysicsOptions+;
#pragma link C++ class celeritas::inp::EnergyLossOptions+;
#pragma link C++ class celeritas::inp::EnergyLossParticleOptions+;
#pragma link C++ class celeritas::inp::Grid+;
#pragma link C++ class celeritas::inp::Interpolation+;
#pragma link C++ class celeritas::inp::LoopingOptions+;
#pragma link C++ class celeritas::inp::LoopingThreshold+;
#pragma link C++ class celeritas::inp::MscOptions+;
#pragma link C++ class celeritas::inp::MscParticleOptions+;
#pragma link C++ class celeritas::inp::MucfAtomTransferRate+;
#pragma link C++ class celeritas::inp::MucfAtomSpinFlipRate+;
#pragma link C++ class celeritas::inp::MucfCycleRate+;
#pragma link C++ class celeritas::inp::MucfPhysics+;
#pragma link C++ class celeritas::inp::MucfScalars+;
#pragma link C++ class celeritas::inp::MuonDecay+;
#pragma link C++ class celeritas::inp::MuPairProductionEnergyTransferTable+;
#pragma link C++ class celeritas::inp::Particle+;
#pragma link C++ class celeritas::inp::TwodGrid+;
#pragma link C++ class celeritas::inp::UniformGrid::GridBound+;
#pragma link C++ class celeritas::inp::UniformGrid+;

// Input processes
#pragma link C++ class celeritas::inp::AtomicRelaxation+;

// Input models
#pragma link C++ class celeritas::inp::InteractionModels+;
#pragma link C++ class celeritas::inp::LivermorePhotoModel+;
#pragma link C++ class celeritas::inp::MuPairProductionModel+;
#pragma link C++ class celeritas::inp::ReflectivityModels+;
#pragma link C++ class celeritas::inp::RoughnessModels+;
#pragma link C++ class celeritas::inp::SeltzerBergerModel+;

// Quantities
#pragma link C++ class celeritas::Quantity<celeritas::units::EElectron,double>+;
#pragma link C++ class celeritas::Quantity<celeritas::units::Mev,double>+;
#pragma link C++ class celeritas::Quantity<celeritas::units::MevPerCsq,double>+;
#pragma link C++ class celeritas::Quantity<celeritas::units::Amu,double>+;
#pragma link C++ class celeritas::Quantity<celeritas::units::InvCentimeterCubed,double>+;
#pragma link C++ class celeritas::Quantity<celeritas::units::HalfSpin,short>+;
#pragma link C++ class celeritas::Quantity<celeritas::lengthunits::Centimeter,double>+;
#pragma link C++ class celeritas::Quantity<celeritas::UnitInverse<celeritas::units::Second>,double>+;


// Event data used by Geant4/Celeritas offloading applications
// DEPRECATED: should live in app
#pragma link C++ class celeritas::EventData+;
#pragma link C++ class celeritas::EventHitData+;

// OpaqueIds
#pragma link C++ enum celeritas::MucfMuonicMolecule+;

// Other type-safe integers
#pragma link C++ class celeritas::AtomicNumber+;
#pragma link C++ class celeritas::PDGNumber+;
#pragma link C++ class std::set<celeritas::PDGNumber>+;
#pragma link C++ class std::map<celeritas::PDGNumber, celeritas::inp::LoopingThreshold>+;

// clang-format on

#endif
