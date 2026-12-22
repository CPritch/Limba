/*
 * Limba Godot 4 GDExtension — Entry Point
 * SPDX-License-Identifier: MIT OR Apache-2.0
 * Copyright (c) 2026 Charles Pritchard (CPritch)
 */
#include "register_types.h"
#include "limba_optimizer_node.h"
#include "limba_cloth_mesh.h"
#include "limba_tube_man_mesh.h"
#include "limba_tear_banner_mesh.h"
#include "limba_jelly_pit_mesh.h"
#include "limba_thermal_bar_mesh.h"
#include "limba_saddle_canopy_mesh.h"
#include "limba_torsion_towel_mesh.h"
#include "limba_silk_ring_mesh.h"

#include <gdextension_interface.h>
#include <godot_cpp/core/defs.hpp>
#include <godot_cpp/godot.hpp>

using namespace godot;

void initialize_limba_module(ModuleInitializationLevel p_level) {
    if (p_level != MODULE_INITIALIZATION_LEVEL_SCENE) {
        return;
    }
    ClassDB::register_class<LimbaOptimizer>();
    ClassDB::register_class<LimbaClothMesh>();
    ClassDB::register_class<LimbaTubeManMesh>();
    ClassDB::register_class<LimbaTearBannerMesh>();
    ClassDB::register_class<LimbaJellyPitMesh>();
    ClassDB::register_class<LimbaThermalBarMesh>();
    ClassDB::register_class<LimbaSaddleCanopyMesh>();
    ClassDB::register_class<LimbaTorsionTowelMesh>();
    ClassDB::register_class<LimbaSilkRingMesh>();
}

void uninitialize_limba_module(ModuleInitializationLevel p_level) {
    if (p_level != MODULE_INITIALIZATION_LEVEL_SCENE) {
        return;
    }
}

extern "C" {
GDExtensionBool GDE_EXPORT limba_library_init(
    GDExtensionInterfaceGetProcAddress p_get_proc_address,
    const GDExtensionClassLibraryPtr   p_library,
    GDExtensionInitialization*         r_initialization
) {
    godot::GDExtensionBinding::InitObject init_obj(p_get_proc_address, p_library, r_initialization);
    init_obj.register_initializer(initialize_limba_module);
    init_obj.register_terminator(uninitialize_limba_module);
    init_obj.set_minimum_library_initialization_level(MODULE_INITIALIZATION_LEVEL_SCENE);
    return init_obj.init();
}
}
