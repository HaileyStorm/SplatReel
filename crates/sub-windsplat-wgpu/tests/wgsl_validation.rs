use naga::valid::{Capabilities, ValidationFlags, Validator};
use sub_windsplat_wgpu::{ATLAS_UNPACK_WGSL, SHADER_MODULES};

#[test]
fn all_wgsl_modules_parse_and_validate_with_baseline_capabilities() {
    assert!(!SHADER_MODULES.is_empty());
    assert!(
        SHADER_MODULES
            .iter()
            .any(|&(name, src)| name == "atlas_unpack.wgsl" && src == ATLAS_UNPACK_WGSL),
        "SHADER_MODULES must include atlas_unpack.wgsl"
    );
    let mut validator = Validator::new(ValidationFlags::all(), Capabilities::empty());
    for &(name, src) in SHADER_MODULES {
        let module = naga::front::wgsl::parse_str(src)
            .unwrap_or_else(|err| panic!("WGSL parse failed for {name}:\n{}", err.emit_to_string(src)));
        let info = validator
            .validate(&module)
            .unwrap_or_else(|err| panic!("WGSL validation failed for {name}:\n{}", err.emit_to_string(src)));
        assert!(
            !module.entry_points.is_empty(),
            "{name} must define at least one compute entry point"
        );
        for (idx, ep) in module.entry_points.iter().enumerate() {
            assert_eq!(
                ep.stage,
                naga::ShaderStage::Compute,
                "{name}::{0} must be a compute shader",
                ep.name
            );
            // Verify entry point info exists in validated module info.
            let _ = info.get_entry_point(idx);
        }
    }
}
