// Grille spatiale torique : reproduit src/sim/grid.rs. Tri par comptage reconstruit à chaque tick :
// compteurs remis à zéro, comptage (le retour de l'atomicAdd donne le rang dans la case), préfixe exclusif
// par blocs de 256 (blocs, puis sommes des blocs dans un seul workgroup, puis ajout), dispersion sans atomique.
// Les clés sont écrites avant par la famille (bactéries, tissus) : INVALID pour une place libre.

override CASES: u32 = 65536u;
const INVALID: u32 = 0xFFFFFFFFu;
const BLOCK: u32 = 256u; // = SCAN_BLOCK de grid.rs

@group(0) @binding(1) var<storage, read_write> keys: array<u32>;
@group(0) @binding(2) var<storage, read_write> counts: array<atomic<u32>>;
@group(0) @binding(3) var<storage, read_write> rank: array<u32>;
@group(0) @binding(4) var<storage, read_write> start: array<u32>;      // CASES + 1 (la dernière : le total)
@group(0) @binding(5) var<storage, read_write> block_sums: array<u32>; // BLOCK
@group(0) @binding(6) var<storage, read_write> sorted: array<u32>;

var<workgroup> tile: array<u32, 256>;

@compute @workgroup_size(256)
fn grid_clear(@builtin(global_invocation_id) gid: vec3u) {
  if (gid.x < CASES) {
    atomicStore(&counts[gid.x], 0u);
  }
}

@compute @workgroup_size(256)
fn grid_count(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x;
  if (i >= arrayLength(&keys)) { return; }
  let k = keys[i];
  if (k == INVALID) { return; }
  rank[i] = atomicAdd(&counts[k], 1u);
}

// Préfixe inclusif de Hillis-Steele dans `tile`.
fn scan_tile(lid: u32) {
  for (var o = 1u; o < BLOCK; o = o * 2u) {
    let add = select(0u, tile[max(lid, o) - o], lid >= o);
    workgroupBarrier();
    tile[lid] = tile[lid] + add;
    workgroupBarrier();
  }
}

@compute @workgroup_size(256)
fn grid_scan_blocks(@builtin(local_invocation_id) lid: vec3u, @builtin(workgroup_id) wid: vec3u) {
  let c = wid.x * BLOCK + lid.x;
  var v = 0u;
  if (c < CASES) {
    v = atomicLoad(&counts[c]);
  }
  tile[lid.x] = v;
  workgroupBarrier();
  scan_tile(lid.x);
  if (c < CASES) {
    start[c] = tile[lid.x] - v;
  }
  if (lid.x == BLOCK - 1u) {
    block_sums[wid.x] = tile[lid.x];
  }
}

@compute @workgroup_size(256)
fn grid_scan_sums(@builtin(local_invocation_id) lid: vec3u) {
  let blocks = (CASES + BLOCK - 1u) / BLOCK;
  var v = 0u;
  if (lid.x < blocks) {
    v = block_sums[lid.x];
  }
  tile[lid.x] = v;
  workgroupBarrier();
  scan_tile(lid.x);
  if (lid.x < blocks) {
    block_sums[lid.x] = tile[lid.x] - v;
  }
  if (lid.x == BLOCK - 1u) {
    start[CASES] = tile[lid.x];
  }
}

@compute @workgroup_size(256)
fn grid_scan_add(@builtin(global_invocation_id) gid: vec3u) {
  let c = gid.x;
  if (c < CASES) {
    start[c] = start[c] + block_sums[c / BLOCK];
  }
}

@compute @workgroup_size(256)
fn grid_scatter(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x;
  if (i >= arrayLength(&keys)) { return; }
  let k = keys[i];
  if (k == INVALID) { return; }
  sorted[start[k] + rank[i]] = i;
}
