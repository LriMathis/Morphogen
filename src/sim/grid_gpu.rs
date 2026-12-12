//! Grille spatiale sur GPU (`grid.wgsl`) : tampons et pipelines créés une fois. La famille qui l'utilise
//! écrit `keys` (une case par emplacement, `INVALID` si libre), puis `encode` reconstruit la grille dans la
//! même passe de calcul. Les voisins se lisent ensuite dans `start` et `sorted`.

use super::grid::{SCAN_BLOCK, Spec};
use super::world::shader_module;
use crate::gpu::binding::{self, Res};

const WORKGROUP: u32 = 256;

pub struct GridGpu {
    pub spec: Spec,
    /// Case de chaque emplacement, écrite par la famille.
    pub keys: wgpu::Buffer,
    /// Début de chaque case dans `sorted` (cases + 1 valeurs).
    pub start: wgpu::Buffer,
    /// Emplacements rangés par case.
    pub sorted: wgpu::Buffer,
    group: wgpu::BindGroup,
    clear: wgpu::ComputePipeline,
    count: wgpu::ComputePipeline,
    scan_blocks: wgpu::ComputePipeline,
    scan_sums: wgpu::ComputePipeline,
    scan_add: wgpu::ComputePipeline,
    scatter: wgpu::ComputePipeline,
}

impl GridGpu {
    pub fn new(device: &wgpu::Device, label: &str, spec: Spec, capacity: u32) -> Self {
        let cases = spec.cases() as u64;
        let items = u64::from(capacity) * 4;
        let none = wgpu::BufferUsages::empty();
        let keys = binding::buffer(device, &format!("{label}-keys"), items, none);
        let counts = binding::buffer(device, &format!("{label}-counts"), cases * 4, none);
        let rank = binding::buffer(device, &format!("{label}-rank"), items, none);
        let start = binding::buffer(device, &format!("{label}-start"), (cases + 1) * 4, none);
        let sums = binding::buffer(
            device,
            &format!("{label}-sums"),
            SCAN_BLOCK as u64 * 4,
            none,
        );
        let sorted = binding::buffer(device, &format!("{label}-sorted"), items, none);
        let c = wgpu::ShaderStages::COMPUTE;
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some(label),
            entries: &(1..=6)
                .map(|b| binding::storage(b, c, false))
                .collect::<Vec<_>>(),
        });
        let group = binding::group(
            device,
            label,
            &layout,
            &[
                (1, Res::Buffer(&keys)),
                (2, Res::Buffer(&counts)),
                (3, Res::Buffer(&rank)),
                (4, Res::Buffer(&start)),
                (5, Res::Buffer(&sums)),
                (6, Res::Buffer(&sorted)),
            ],
        );
        let module = shader_module(device, "grid", include_str!("grid.wgsl"));
        let constants = [("CASES", cases as f64)];
        let pipeline = |entry| binding::compute(device, &layout, &module, entry, &constants);
        Self {
            spec,
            clear: pipeline("grid_clear"),
            count: pipeline("grid_count"),
            scan_blocks: pipeline("grid_scan_blocks"),
            scan_sums: pipeline("grid_scan_sums"),
            scan_add: pipeline("grid_scan_add"),
            scatter: pipeline("grid_scatter"),
            keys,
            start,
            sorted,
            group,
        }
    }

    /// Reconstruit la grille à partir de `keys`. `args` (à `offset`) : les groupes de 256 qui couvrent les
    /// emplacements de la famille, écrits par le GPU (dispatch indirect).
    pub fn encode(&self, pass: &mut wgpu::ComputePass<'_>, args: &wgpu::Buffer, offset: u64) {
        let cases = self.spec.cases() as u32;
        let blocks = cases.div_ceil(WORKGROUP);
        pass.set_bind_group(0, &self.group, &[]);
        pass.set_pipeline(&self.clear);
        pass.dispatch_workgroups(blocks, 1, 1);
        pass.set_pipeline(&self.count);
        pass.dispatch_workgroups_indirect(args, offset);
        pass.set_pipeline(&self.scan_blocks);
        pass.dispatch_workgroups(blocks, 1, 1);
        pass.set_pipeline(&self.scan_sums);
        pass.dispatch_workgroups(1, 1, 1);
        pass.set_pipeline(&self.scan_add);
        pass.dispatch_workgroups(blocks, 1, 1);
        pass.set_pipeline(&self.scatter);
        pass.dispatch_workgroups_indirect(args, offset);
    }
}
