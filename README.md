# WaterLilyMeshBodies

[![CI](https://github.com/WaterLily-jl/WaterLilyMeshBodies.jl/actions/workflows/CI.yml/badge.svg)](https://github.com/WaterLily-jl/WaterLilyMeshBodies.jl/actions/workflows/CI.yml)

![dolphin](example/WLdolphin.gif)

`WaterLilyMeshBodies` is a companion package to [WaterLily.jl](https://github.com/WaterLily-jl/WaterLily.jl) that defines a `MeshBody` type and a few `measure`ment functions that compute the signed distance, surface normal, and surface velocity as needed for a WaterLily simulation. The function runs in $O(\log N)$ time through the use of a Bounding Volume Hierarchy, and works on any backend (single or multi-threaded CPU and GPU).

### Installation

The package is registered, so you can add it simply using

```julia
] add WaterLilyMeshBodies
```

### Usage

#### Static mesh body

The simplest way to initialize a `MeshBody` is using an [stl file](https://en.wikipedia.org/wiki/STL_(file_format)) describing the body as a triangle mesh
```julia
using WaterLily, WaterLilyMeshBodies, StaticArrays, CUDA

L = 64; T = Float32
body = MeshBody(joinpath(@__DIR__, "mesh.stl");
    scale = T(L),          # scale mesh to simulation units
    map = (x,t) -> x .- L, # centre the body in the domain
    boundary = true,       # closed surface (determines sign of SDF)
    mem = CUDA.CuArray)    # run on GPU
```
> [!NOTE]
> WaterLily simulations use a unit-voxel grid, so you will need to scale and map your mesh geometry appropriately. See the WaterLily [examples repository](https://github.com/WaterLily-jl/WaterLily-Examples) for details and many examples.

Once the body is defined, it can be passed to the WaterLily `Simulation` constructor and used as normal
```julia
sim = Simulation((4L,2L,2L), (1,0,0), L; body, ν=1e-3, T, mem=CUDA.CuArray)
sim_step!(sim, 1.0, remeasure=false) # simulate flow around the static mesh
```

The `MeshBody` can also be initialized using any `GeometryBasics.Mesh` or [`Ferrite.Grid`](https://github.com/Ferrite-FEM/Ferrite.jl) directly. Any element type supported by these libraries can be used. Internally, any mesh is converted to a triangle mesh, so non-triangular faces will be triangulated.

#### Deforming mesh body

To translate or deform a mesh, call `update!` each time step with the new triangle coordinates and the time step size:

```julia
body = update!(body, new_mesh, dt)  # updates positions and derives surface velocity
```

Vertex velocities are computed as $(x_\text{new} - x_\text{old})/\Delta t$ and are used by WaterLily to apply the no-slip boundary condition on moving surfaces.

For cases where the motion or deformation consists of different snapshots of the mesh at different times, you can create a `MotionInterpolation` object allow `WaterLily` to sample (`interpolate!`) the body at any time `t` during the simulation
```julia
# periodic motion data
times = 0:0.01:1 .* sim.L
motion_itp = MotionInterpolation(motion_data, times; periodic=true)

# interpolate at the required time during the simulation
for tᵢ in range(0, 2, step=0.02)
    while sim_time(sim) < tᵢ
        sim.body = interpolate!(sim.body, motion_itp, WaterLily.time(sim))
        sim_step!(sim; remeasure=true)
    end
end
```
where the `motion_data` 2D Array with dimensions `[N_snapshots × N_elements]`, where each element is a `SMatrix{3,3}` of each triangle position. Each snapshot corresponds to the time in the `times` array. The `periodic=true` flag allows the interpolation to wrap around from the last snapshot back to the first, which is useful for periodic motions.

> [!WARNING]
> The `update!` and `interpolate!` functions require that their output is reassigned to the existing `body` variable to take full effects.

#### `MeshBody` keyword arguments:

| Argument | Default | Description |
|---|---|---|
| `scale` | `1f0` | Scale factor applied to mesh coordinates |
| `map(x,t)` | identity | Coordinate mapping from simulation space to mesh space |
| `boundary` | `false` | `true` for closed watertight surfaces; `false` for open/shell surfaces |
| `half_thk` | `1.866f0` | Half-thickness (in grid cells) when `boundary=false` |
| `mem` | `Array` | Memory backend: `Array`, `CUDA.CuArray`, etc. |
| `primitive` | `BBox` | Bounding volume type for the BVH: `BBox` (default) or `BSphere` |

#### Surface forces

To compute the surface forces acting on a `MeshBody`, you can create a `SurfaceForces` object by passing the body to its constructor. This object will then track and accumulate the forces on each surface element during the simulation.
```julia
sim = Simulation(...)
# construct the surface forces object
sf = SurfaceForces(sim.body)
```
The surface forces are automatically updated when computing the total forces, for example for the pressure
```julia
sf_p = WaterLilyMeshBodies.pressure_force(sf, sim)
```
which populates the `sf.pressure` arrays with the corresponding forces on each triangular element and return the total pressure force. If only the the per-element forces are needed, they can be computed directly from `WaterLilyMeshBodies.surface_pressure!(sf, sim)`. The viscous forces are computed in the same way with `WaterLilyMeshBodies.viscous_force(sf, sim)` or `WaterLilyMeshBodies.surface_shear!(sf, sim)`.

If you want to compute the total force acting on the `MeshBody` without storing the per-element forces, you can still call the `pressure_force` and `total_force` functions from `WaterLily` directly.
```julia
f_p = WaterLily.pressure_force(sim)
f_s = WaterLily.total_force(sim) - f_p
```

### Method

Closest-triangle queries are accelerated by a Bounding Volume Hierarchy (BVH) built with [ImplicitBVH.jl](https://github.com/JuliaArrays/ImplicitBVH.jl), reducing each query from $O(N)$ to $O(\log N)$ where $N$ is the number of triangles. The surface velocity at the closest point is interpolated from the triangle's vertex velocities using barycentric shape functions.

The default `boundary=false` results in a open/shell body with finite half-thickness `half_thk`. Setting `boundary=true` attempts to create a closed body signed distance function with $d<0$ internally using flood-fill to determine the sign. For moving meshes, wrap the body in a [`NarrowBand`](https://github.com/WaterLily-jl/WaterLilyNarrowBand.jl) to only remeasure it near its surface, with a warm-started flood-fill: `body = NarrowBand(MeshBody(...), dims)`.

> [!WARNING]
> If a mesh is not "water-tight" or has faces with inward facing normals, the `boundary=true` signed distance measurement will fail.
