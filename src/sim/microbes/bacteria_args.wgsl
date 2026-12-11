// Arguments des dispatchs indirects des bactéries, écrits par le GPU (règle 5 du CLAUDE.md).
// Liaisons séparées : le tampon d'arguments n'est jamais lié en stockage pendant qu'il sert d'arguments.

struct Counters {
  alive: atomic<u32>,
  free_top: atomic<i32>,
  divide: atomic<u32>,
  high_water: atomic<u32>,
};

@group(0) @binding(1) var<storage, read_write> counters: Counters;
// [0..3] : mise à jour (groupes de 256) ; [3..6] : naissances (groupes de 64).
@group(0) @binding(2) var<storage, read_write> args: array<u32>;

@compute @workgroup_size(1)
fn args_birth() {
  let n = atomicLoad(&counters.divide) + world.bact_seed_count;
  args[3] = (n + 63u) / 64u;
  args[4] = 1u;
  args[5] = 1u;
}

@compute @workgroup_size(1)
fn args_update() {
  args[0] = (atomicLoad(&counters.high_water) + 255u) / 256u;
  args[1] = 1u;
  args[2] = 1u;
  atomicStore(&counters.divide, 0u);
}
