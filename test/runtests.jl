using WaterLilyMeshBodies
using Test, GPUArrays, StaticArrays, WaterLily, LinearAlgebra, GeometryBasics
import ImplicitBVH
import ImplicitBVH: BBox, BSphere

# Test utility: brute-force closest point search (moved from src/bvh.jl)
@fastmath @inline d²_fast(x::SVector,tri::SMatrix) = sum(abs2,x-WaterLilyMeshBodies.locate(x,tri))

# Conditionally use CUDA if available
arrays = [Array]  # Default to CPU-only
try
    using CUDA: CUDA, CuArray
    if CUDA.functional() && WaterLily.backend != "SIMD"
        push!(arrays, CuArray)
        @info "Running tests on CPU and GPU"
    end
catch
    @info "Running tests on CPU only"
end

import Ferrite # not `using`: its exports (eg. `update!`) clash with WaterLily's

T = Float32
mem = Array
tri1 = SA{T}[0 1 0; 0 0 1; 0 0 0]
R = SA{T}[cos(π/4) -sin(π/4) 0; sin(π/4) cos(π/4) 0; 0 0 1]

@testset "MeshBody base type" begin
    # the base type must follow the triangles, not the `scale` keyword, whose default
    # `1.f0` used to make every directly-constructed body a `MeshBody{Float32}`
    for S in (Float32, Float64)
        m = [SMatrix{3,3,S}(0,0,0, 1,0,0, 0,1,0)]
        body = MeshBody(m, zero(m), ImplicitBVH.BVH(BBox{S}.(m), BBox{S}))
        @test typeof(body).parameters[1] == S
        @test typeof(body.scale) == S && typeof(body.half_thk) == S
        @test eltype(SurfaceForces(body).pressure) == S
    end
    # scaling still works, and still sets the base type through the mesh it builds
    mesh = GeometryBasics.Mesh(Point{3,Float32}[(0,0,0),(1,0,0),(0,1,0)], [TriangleFace{Int}(1,2,3)])
    @test typeof(MeshBody(mesh; scale=2.f0)).parameters[1] == Float32
    @test only(MeshBody(mesh; scale=2.f0).mesh) ≈ 2only(MeshBody(mesh).mesh)
end

@testset "Geometry Functions" begin
    normal = WaterLilyMeshBodies.normal
    @test all(normal(tri1) .≈ [0,0,1])
    @test all(normal(R*tri1) .≈ R*normal(tri1))

    hat = WaterLilyMeshBodies.hat
    vec = SA{T}[3,4,0]
    @test all(hat(vec) .≈ vec./5)
    @test all(hat(zero(vec)) .≈ zero(vec)) # edge case

    @test d²_fast(SA{T}[0.1,0.1,0.1], tri1) ≈ 0.1^2
    @test d²_fast(SA{T}[0.5,0.5,0.0], tri1) ≈ 0^2
    @test d²_fast(R*SA{T}[0.1,0.1,0.1], R*tri1) ≈ 0.1^2 # invariant under rotation

    center = WaterLilyMeshBodies.center
    @test all(center(tri1) .≈ SA{T}[1/3,1/3,0])
    @test all(abs.(center(R*tri1) .- R*SA{T}[1/3,1/3,0]) .< eps(Float32))

    locate = WaterLilyMeshBodies.locate
    x1 = SA{T}[0,0,0]
    @test all(locate(x1, tri1) .≈ x1)
    x2 = SA{T}[0.1,0.1,0.0]
    @test all(locate(x2, tri1) .≈ x2)
    @test all(locate(x2.+SA{T}[0,0,10.0], tri1) .≈ x2)
    x3 = SA{T}[-1.0,0.5,0.0]
    @test all(locate(x3, tri1) .≈ SA{T}[0.0,0.5,0.0])
    x4 = SA{T}[0.5,0.5,0.0]
    @test all(locate(x4, tri1) .≈ x4)
    @test all(locate(SA{T}[.5,.5,10], tri1) .≈ x4)
    @test all(locate(SA{T}[1,1,1], tri1) .≈ [0.5,0.5,0.0])
end

@testset "Interpolation" begin
    shape_value = WaterLilyMeshBodies.shape_value
    tri = SA{T}[0 1 0; 0 0 1; 0 0 0]
    p = SA{T}[0.1,0.1,0.0]
    # value at nodes
    @test all(shape_value(SA{T}[0,0,0], tri) .≈ [1,0,0])
    @test all(shape_value(SA{T}[0,1,0], tri) .≈ [0,0,1])
    @test all(shape_value(SA{T}[1,0,0], tri) .≈ [0,1,0])
    # value at mid edges
    @test all(shape_value(SA{T}[0,.5,0], tri) .≈ [.5,0,.5])
    @test all(shape_value(SA{T}[.5,0,0], tri) .≈ [.5,.5,0])
    @test all(shape_value(SA{T}[.5,.5,0], tri) .≈ [0,.5,.5])
    # value inside
    x = rand() # in the plane of the triangle
    @test sum(shape_value(SA{T}[x,1-x,0], tri)) .≈ 1 # partition of unity

    get_velocity = WaterLilyMeshBodies.get_velocity
    vel = SA{T}[1 1 1; 0 0 0; 0 0 0]
    @test all(get_velocity(p, tri, vel) .≈ [1,0,0])
    @test all(get_velocity(p, tri, R*vel) .≈ R*[1,0,0])
end

@testset "BVH Traversal" begin
    closest = WaterLilyMeshBodies.closest
    x1 = SA{T}[0,0,0]

    for mem in arrays
        mesh = mem([tri1, R*tri1 .+ 1])
        bounding_boxes = BBox{T}.(mesh)
        bvh = ImplicitBVH.BVH(bounding_boxes, BBox{T})

        # trivial locate
        @test GPUArrays.@allowscalar (c=closest(x1,bvh,mesh); c.d²≈0 && c.index==1)
        @test GPUArrays.@allowscalar (c=closest(SA{T}[1,1,1],bvh,mesh); c.d²≈0 && c.index==2)
        # not so trivial
        @test GPUArrays.@allowscalar (c=closest(SA{T}[0.1,0.1,0.5],bvh,mesh); c.d²≈0.5^2 && c.index==1)
    end
end

@testset "Sharp Edge Sign Consistency" begin
    # exterior
    mesh = [SA{T}[0 0 1; 0 0 0; 1 0 0],SA{T}[0 0 1; 1 0 0; 0 1 0]]
    bvh = ImplicitBVH.BVH(BBox{T}.(mesh), BBox{T})
    body = MeshBody(mesh, zero(mesh), bvh; boundary=true)
    @test sdf(body,SA{T}[1,0.1,1],0f0)>0
    # interior
    mesh = [SA{T}[0 0 1; 0 0 0; 0 1 0],SA{T}[0 0 1; 0 1 0; 1 0 0]]
    bvh = ImplicitBVH.BVH(BBox{T}.(mesh), BBox{T})
    body = MeshBody(mesh, zero(mesh), bvh; boundary=true)
    @test sdf(body,SA{T}[1,0.1,1],0f0)<0
    # a bent plate's edge from a coupled run: the back face is a round-off closer to x than the
    # side face, and the near-tie must still go to the side face, which x is outside of
    side = SMatrix{3,3,T}(50.43428, 31.999, 7.988006, 52.42951, 31.972845, 7.797026, 52.873188, 31.982538, 11.732127)
    back = SMatrix{3,3,T}(52.42951, 31.972845-1f-5, 7.797026, 52.89689, 35.989773-1f-5, 11.7311735, 52.873188, 31.982538-1f-5, 11.732127)
    mesh = [side,back]
    body = MeshBody(mesh, zero(mesh), ImplicitBVH.BVH(BBox{T}.(mesh), BBox{T}); boundary=true)
    @test sdf(body,SA{T}[52.5,31.5,8.5],0f0)>0
end

@testset "measure & sdf" begin
    measure = WaterLily.measure
    x1 = SA{T}[0,0,0]
    x2 = SA{T}[0.1,0.1,0.0]

    for mem in arrays
        mesh = mem([tri1, R*tri1 .+ 1])
        bounding_boxes = BBox{T}.(mesh)
        bvh = ImplicitBVH.BVH(bounding_boxes, BBox{T})
        body = MeshBody(mesh, zero(mesh), bvh, half_thk=0f0)

        @test GPUArrays.@allowscalar all(body.bvh.nodes[1].lo .≈ [0,0,0]) # lowest point of tri1
        @test GPUArrays.@allowscalar all(measure(body, x1, 0) .≈ (0,[0,0,1],[0,0,0]))
        @test GPUArrays.@allowscalar all(isapprox.(measure(body, x2, 0),(0,[0,0,1],[0,0,0]),atol=1e-6))
        @test GPUArrays.@allowscalar all(measure(body, SA{T}[.5,.5,100], 0, fastd²=16f0) .≈ (4,[0,0,0],[0,0,0]))
        xr = SVector{3,T}(rand(3))
        @test GPUArrays.@allowscalar measure(body, xr, 0)[1] ≈ sdf(body, xr, 0, fastd²=Inf32)
    end
end

@testset "Updates" begin
    x1 = SA{T}[0,0,0]

    for mem in arrays
        mesh = mem([tri1, R*tri1 .+ 1])
        bounding_boxes = BBox{T}.(mesh)
        bvh = ImplicitBVH.BVH(bounding_boxes, BBox{T})
        body = MeshBody(mesh, zero(mesh), bvh, half_thk=0f0)

        # update! by moving the mesh by +1 in all directions
        new_mesh = mem([tri1 .+ 1, R*tri1 .+ 2])
        body = update!(body, new_mesh, 1.0)
        @test GPUArrays.@allowscalar all(body.velocity[1] .≈ 1) && all(body.velocity[2] .≈ 1)
        @test GPUArrays.@allowscalar all(measure(body, x1.+1, 0) .≈ (0,[0,0,1],[1,1,1]))
        # check that bvh has also moved
        @test GPUArrays.@allowscalar all(body.bvh.nodes[1].lo .≈ [1,1,1])

        # try inside SetBody
        body += AutoBody((x,t)->42.f0) # the answer!
        @test GPUArrays.@allowscalar all(measure(body, x1.+1, 0) .≈ (0,[0,0,1],[1,1,1]))

        # try update with prescribed velocity
        new_mesh2 = mem([tri1 .+ 2, R*tri1 .+ 3])
        new_velocity = mem([fill(2f0,SMatrix{3,3}), fill(2f0,SMatrix{3,3})])
        body = update!(body, new_mesh2, new_velocity)
        @test GPUArrays.@allowscalar all(body.a.velocity[1] .≈ 2) && all(body.a.velocity[2] .≈ 2)
        @test GPUArrays.@allowscalar all(measure(body, x1.+2, 0) .≈ (0,[0,0,1],[2,2,2]))
    end
end

@testset "Non-affine map Jacobian" begin
    # folds z about the plane z=0.5, mirroring the symmetry maps used in production sims
    foldmap(x,t) = SA[x[1], x[2], abs(x[3]-0.5f0)]

    for mem in arrays
        mesh = mem([tri1])
        bvh = ImplicitBVH.BVH(BBox{T}.(mesh), BBox{T})
        body = MeshBody(mesh, zero(mesh), bvh, half_thk=0f0, map=foldmap)

        # move the triangle by +1 in z over dt=1 -> uniform real-space z-velocity of 1
        body = update!(body, mem([tri1 .+ SA{T}[0,0,1]]), 1.0)

        # query points symmetric about the fold plane, close to the triangle
        x_above = SA{T}[0.2,0.2,0.6] # physically above the fold plane
        x_below = SA{T}[0.2,0.2,0.4] # physically below the fold plane

        # a uniform real-space velocity must transform with opposite sign on either side of
        # a folding map's symmetry plane: this fails if the map's Jacobian is (incorrectly)
        # evaluated at the folded point ξ=map(x,t) instead of at the query point x, since both
        # x_above and x_below fold to the same ξ and would otherwise get the same Jacobian
        @test GPUArrays.@allowscalar measure(body, x_above, 0f0)[3][3] ≈ 1
        @test GPUArrays.@allowscalar measure(body, x_below, 0f0)[3][3] ≈ -1
    end
end

@testset "measure_sdf!" begin
    L = 16; R = 0.707f0L; size = (2L, 2L, 2L)
    fastd²=9f0; cutoff = sqrt(fastd²)
    for mem in arrays
        # Compare MeshBody SDF to AutoBody SDF for a sphere
        mesh_body = MeshBody(joinpath(@__DIR__, "meshes", "sphere.stl");
            scale=2R, map=(x,t)->x .- L, boundary=true, mem)
        σm = zeros(T,size .+ 2) |>  mem
        measure_sdf!(σm, mesh_body, 0f0; fastd²)
        @test count(<(-1),σm) ≈ 4π/3*R^3-4π*R^2 rtol = 0.05 # should be close to the number of points in the interior

        auto_body = AutoBody((x,t) -> √sum(abs2, x .- L) - R)
        σa = zeros(T,size .+ 2) |>  mem
        measure_sdf!(σa, auto_body, 0f0; fastd²)

        # Any discrepancy should be due to triangle discretization error
        v,I = findmax(abs.(σm - clamp.(σa,-cutoff,cutoff)))
        ξ = mesh_body.map(SVector{3,T}(WaterLily.loc(0, I, T)), 0f0)
        GPUArrays.@allowscalar (;p) = WaterLilyMeshBodies.closest(ξ, mesh_body.bvh, mesh_body.mesh)
        @test v ≈ R-√(p'p) atol=√eps(T)

        # all sign mismatches must be on the boundary
        mismatches = findall(signbit.(σm) .!= signbit.(σa))
        @test GPUArrays.@allowscalar all(0>σa[I]>-v && 0<σm[I]<v for I in mismatches)

        # NarrowBand warm-starts the flood-fill: same result after an integer shift in 1/2 cell steps
        band_body = NarrowBand(MeshBody(joinpath(@__DIR__, "meshes", "sphere.stl");
            scale=2R, map=(x,t)->x .- L, boundary=true, mem), size; mem)
        σn = zeros(T,size .+ 2) |>  mem
        measure_sdf!(σn, band_body, 0f0; fastd²)
        @test σn ≈ σm

        shift(tri) = tri .+ 0.5
        abs_vel(vel) = maximum(√sum(abs2,vertex) for vertex in eachcol(vel))
        for _ in 1:2
            band_body = update!(band_body, shift.(band_body.body.mesh), 1f0)
            @test maximum(abs_vel.(band_body.body.velocity)) < 1 # can't shift by more than 1 cell in one time step
            measure_sdf!(σn, band_body, 1f0; fastd²)
        end
        @test σn[3:2L-1,3:2L-1,3:2L-1] ≈ σm[2:2L-2,2:2L-2,2:2L-2]
    end
end

@testset "flipped triangle" begin
    # a wrong local sign (here, from one flipped triangle) must not leak the flood-fill into the interior
    L = 16; size = (2L, 2L, 2L); fastd²=9f0
    for mem in arrays
        sphere() = MeshBody(joinpath(@__DIR__, "meshes", "sphere.stl"); scale=T(L), map=(x,t)->x .- L, boundary=true, mem)
        mesh = Array(sphere().mesh); mesh[1] = mesh[1][:,SA[1,3,2]]
        flipped = update!(sphere(), mem(mesh))
        σc,σf = zeros(T,size .+ 2) |> mem, zeros(T,size .+ 2) |> mem
        measure_sdf!(σc, sphere(), 0f0; fastd²); measure_sdf!(σf, flipped, 0f0; fastd²)
        @test count(≤(-1),σf) == count(≤(-1),σc) > 0
    end
end

@testset "Simulation" begin
    L = 8
    for mem in arrays
        body = MeshBody(joinpath(@__DIR__, "meshes", "sphere.stl");
                        scale = T(L), map = (x,t) -> x - SA[L,0,0], mem)
        sim = Simulation((2L, L, L), (1,0,0), L; body, T, ν=1e-3, mem)
        sim_step!(sim, 0.1, remeasure=false)
        @test maximum(sim.pois.n) < 10
        @test 1 > sim.clock.Δt > 0
        # test with SetBody
        body += AutoBody((x,t)->42.f0)
        sim = Simulation((2L, L, L), (1,0,0), L; body, T, ν=1e-3, mem)
        sim_step!(sim, 0.1, remeasure=false)
        @test maximum(sim.pois.n) < 10
        @test 1 > sim.clock.Δt > 0
    end
end

@testset "RigidMap MeshBody" begin
    if @isdefined(CuArray) && (CuArray in arrays)
        mesh_file = joinpath(@__DIR__, "meshes", "sphere.stl")
        center = SA{T}[0, 0, 0]
        theta = SA{T}[0, 0, 0]
        map = RigidMap(center, theta; xₚ=center)
        body = MeshBody(mesh_file; scale=T(8), map, mem=CuArray)
        converted = CUDA.cudaconvert(body)
        @test converted isa WaterLilyMeshBodies.MeshBody
        @test converted.map === map
    else
        @test_skip "CUDA backend unavailable; skipping GPU-only RigidMap adaptation regression"
    end
end

@testset "Quad mesh" begin
    L = 8
    for mem in arrays
        rect = Rect((0.f0, 0.f0, 0.f0), (1.f0, 1.f0, 1.f0))
        points = decompose(Point{3, Float32}, rect)
        faces = decompose(QuadFace{Int}, rect)
        mesh = GeometryBasics.Mesh(points, faces)
        body = MeshBody(mesh; scale = T(L/4.f0), map = (x,t) -> x - SA_F32[L,L÷3,L÷3], mem)
        sim = Simulation((2L, L, L), (1,0,0), L; body, T, ν=1e-3, mem)
        sim_step!(sim, 0.1, remeasure=false)
        @test maximum(sim.pois.n) < 10
        @test 1 > sim.clock.Δt > 0
    end
end

@testset "Ferrite shell mesh conversion" begin
    corners = [Ferrite.Vec{2}((0.0,0.0)), Ferrite.Vec{2}((1.0,0.0)), Ferrite.Vec{2}((1.0,1.0)), Ferrite.Vec{2}((0.0,1.0))]
    dims = (2,2)
    # embed a 2D grid in 3D, as `FerriteShells.shell_grid` does
    embed3d(grid) = Ferrite.Grid(grid.cells, [Ferrite.Node(Ferrite.Vec{3}((n.x[1],n.x[2],0.0))) for n in grid.nodes])

    # simple flat plate for each Ferrite cell type generate_grid supports directly,
    # each paired with the number of sub-faces/triangles a single cell decomposes into
    for (celltype, subfaces_per_cell, tris_per_face) in (
        (Ferrite.Quadrilateral,          1, 2), # Q4
        (Ferrite.QuadraticQuadrilateral, 4, 2), # Q9
        (Ferrite.Triangle,               1, 1), # S3
        (Ferrite.QuadraticTriangle,      4, 1), # S6
    )
        for mem in arrays
            grid = embed3d(Ferrite.generate_grid(celltype, dims, corners))
            body = MeshBody(grid; half_thk=0.1f0, mem)
            @test length(body.mesh) == length(grid.cells) * subfaces_per_cell * tris_per_face
        end
    end

    # Q8 (serendipity): no generate_grid method, build a single-cell plate by hand
    node(x,y) = Ferrite.Node(Ferrite.Vec{3}((x,y,0.0)))
    nodes = [node(0,0), node(1,0), node(1,1), node(0,1),
             node(0.5,0), node(1,0.5), node(0.5,1), node(0,0.5)]
    cells = [Ferrite.SerendipityQuadraticQuadrilateral((1,2,3,4,5,6,7,8))]
    for mem in arrays
        grid = Ferrite.Grid(cells, nodes)
        body = MeshBody(grid; half_thk=0.1f0, mem)
        @test length(body.mesh) == 2 # 1 flat quad (no center node) -> 2 triangles
    end

    # the type of `scale` sets the body's eltype
    grid = embed3d(Ferrite.generate_grid(Ferrite.Quadrilateral, dims, corners))
    @test eltype(eltype(MeshBody(grid; half_thk=0.1, scale=1.0).mesh)) == Float64
    @test eltype(eltype(MeshBody(grid; half_thk=0.1f0).mesh)) == Float32
end

@testset "Ferrite wet surface extraction" begin
    n = 2; left = Ferrite.Vec{3}((0.,0.,0.)); right = Ferrite.Vec{3}((1.,1.,1.))
    dS, center = WaterLilyMeshBodies.dS, WaterLilyMeshBodies.center

    # a unit cube meshed with every 3D cell type `generate_grid` supports. The number of wet
    # triangles is only fixed for the cell types with all-quad or all-tri facets
    for (celltype, ntris) in (
        (Ferrite.Hexahedron,                     12n^2), # 6n² quad facets -> 2 tris each
        (Ferrite.Tetrahedron,                    12n^2), # each boundary quad -> 2 tris
        (Ferrite.SerendipityQuadraticHexahedron, 12n^2), # Q8 facets, corners only
        (Ferrite.Wedge,                          nothing),  # mixed tri/quad facets
        (Ferrite.Pyramid,                        nothing),
    )
        grid = Ferrite.generate_grid(celltype, (n,n,n), left, right)
        body = MeshBody(grid; boundary=true)
        tris = Array(body.mesh)

        # only the wet facets are meshed, and they close the cube
        isnothing(ntris) || @test length(tris) == ntris
        @test sum(dS, tris) ≈ zeros(3) atol=1e-5

        # outward winding: the divergence theorem gives the enclosed volume, +1 not -1
        @test sum(t->center(t)'dS(t), tris)/3 ≈ 1 atol=1e-5
    end

    # two hexes side by side: 12 facets, the shared one is dry
    grid = Ferrite.generate_grid(Ferrite.Hexahedron, (2,1,1), left, right)
    @test length(WaterLilyMeshBodies.wetfacets(grid)) == 10

    # `wetfaces` must reproduce exactly the triangles `MeshBody` built, in the same order,
    # for both the shell and the volume path
    corners = [Ferrite.Vec{2}((0.,0.)), Ferrite.Vec{2}((1.,0.)), Ferrite.Vec{2}((1.,1.)), Ferrite.Vec{2}((0.,1.))]
    plate = Ferrite.generate_grid(Ferrite.QuadraticQuadrilateral, (n,n), corners)
    shell = Ferrite.Grid(plate.cells, [Ferrite.Node(Ferrite.Vec{3}((nd.x[1],nd.x[2],0.))) for nd in plate.nodes])
    for grid in (Ferrite.generate_grid(Ferrite.Tetrahedron, (n,n,n), left, right),
                 Ferrite.generate_grid(Ferrite.Hexahedron, (n,n,n), left, right), shell)
        mk_body(scale=1f0) = MeshBody(grid; half_thk=0.1f0, scale)
        body, faces = mk_body(), WaterLilyMeshBodies.wetfaces(grid)
        X = Float32[Ferrite.get_node_coordinate(grid,i)[d] for d in 1:3, i in 1:Ferrite.getnnodes(grid)]
        @test length(faces) == length(body.mesh)
        @test all(WaterLilyMeshBodies.gather(f,X) ≈ t for (f,t) in zip(faces,body.mesh))

        # a rigid translation of the nodes translates every triangle, and sets the velocity
        δ = Float32[0.3,-0.2,0.7]; dt = 2f0
        moved = update!(mk_body(), faces, X.+δ, dt)
        @test all(m ≈ t.+δ for (m,t) in zip(moved.mesh,body.mesh))
        @test all(v ≈ hcat(δ,δ,δ)/dt for v in moved.velocity)

        # prescribed nodal velocities gather through the same connectivity as the positions,
        # so feeding the reference coordinates as the velocity reproduces the reference mesh
        pv = update!(mk_body(), faces, X.+δ, X)
        @test all(m ≈ t.+δ for (m,t) in zip(pv.mesh,body.mesh))
        @test all(w ≈ t for (w,t) in zip(pv.velocity,body.mesh))

        # ...and unlike the `dt` form the velocity is whatever was handed in, independent of
        # how far the body moved or of any time step
        V = Float32[0.1,-0.4,0.2] .* ones(Float32,1,size(X,2))
        @test all(w ≈ hcat(V[:,1],V[:,1],V[:,1]) for w in update!(mk_body(),faces,X.+δ,V).velocity)
        @test all(w ≈ hcat(V[:,1],V[:,1],V[:,1]) for w in update!(mk_body(),faces,X,V).velocity)

        # `scale` is baked into the mesh by the constructor and `update!` takes body-frame
        # coordinates, as it does for a new mesh, so the nodes must be scaled by the caller
        scaled = mk_body(2f0)
        @test all(m ≈ 2t for (m,t) in zip(scaled.mesh,body.mesh))
        @test all(m ≈ t for (m,t) in zip(update!(mk_body(2f0),faces,2f0*X).mesh,scaled.mesh))
    end

    # `facetnodes` keeps the higher-order nodes the linear `facets` would drop
    grid = Ferrite.generate_grid(Ferrite.SerendipityQuadraticHexahedron, (1,1,1), left, right)
    facet = first(WaterLilyMeshBodies.wetfacets(grid))
    @test length(WaterLilyMeshBodies.facetnodes(grid, facet)) == 8
    @test length(Ferrite.facets(Ferrite.getcells(grid, facet[1]))[facet[2]]) == 4
end

@testset "Ferrite consistent surface loads" begin
    W, loads = WaterLilyMeshBodies.facet_weights, WaterLilyMeshBodies.facet_loads
    dS = WaterLilyMeshBodies.dS
    left, right = Ferrite.Vec{3}((0.,0.,0.)), Ferrite.Vec{3}((1.,1.,1.))

    # the resultant force is preserved whatever the shape functions do
    for N in (3,4,6,8,9)
        @test all(sum(W(N),dims=1) .≈ 1)
    end

    # a uniform traction must give back ∫Nₐ dΓ, ie. the consistent load of each facet type
    uniform(N) = W(N)*[1/size(W(N),2) for _ in axes(W(N),2)] # equal-area sub-triangles
    @test uniform(3) ≈ fill(1/3,3)                           # P1: the F/3 scatter is exact
    @test uniform(4) ≈ fill(1/4,4)                           # Q4: not (1/3,1/6,1/3,1/6)
    @test uniform(6) ≈ [0,0,0,1/3,1/3,1/3]        atol=1e-12 # T6: corners carry nothing
    @test uniform(8) ≈ [fill(-1/12,4); fill(1/3,4)]          # Q8: corners go negative
    @test uniform(9) ≈ [fill(1/36,4); fill(1/9,4); 4/9]

    # the Q4 matrix in full: the split-diagonal nodes take 1/4 from both triangles, not 1/3
    @test W(4) ≈ [1/4 1/4; 5/12 1/12; 1/4 1/4; 1/12 5/12]

    # a unit cube under unit traction. Every node of a single Hexahedron touches 3 facets of
    # area 1, so it must carry 3*(1/4); the naive scatter would give a diagonal-biased spread
    # the nodes are compared as a sorted multiset, the grid numbering interleaves corners
    # and mid-edge nodes rather than listing the corners first
    for (celltype,expect) in ((Ferrite.Hexahedron, fill(3/4,8)),
                              # Q8: corners touch 3 facets at -1/12, mid-edges 2 facets at 1/3
                              (Ferrite.SerendipityQuadraticHexahedron, [fill(-1/4,8); fill(2/3,12)]))
        grid = Ferrite.generate_grid(celltype, (1,1,1), left, right)
        body = MeshBody(grid; boundary=true)
        # a uniform unit traction in every direction, so the force on a triangle is its area
        F = reduce(vcat, [fill(√sum(abs2,dS(t)),1,3) for t in body.mesh])
        f = loads(grid, F)
        @test all(sort(f[d,:]) ≈ expect for d in 1:3)
        @test sum(f,dims=2)[:] ≈ fill(6.0,3)           # total = surface area of the cube
    end

    # on a tet grid (P1 facets) the consistent load *is* the F/3 scatter, so the two agree
    grid = Ferrite.generate_grid(Ferrite.Tetrahedron, (2,2,2), left, right)
    faces, body = WaterLilyMeshBodies.wetfaces(grid), MeshBody(grid; boundary=true)
    F = reduce(vcat, [dS(t)' for t in body.mesh])
    naive = zeros(3, Ferrite.getnnodes(grid))
    for (i,face) in enumerate(faces), n in face
        @views naive[:,n] .+= F[i,:]./3
    end
    @test loads(grid, F) ≈ naive

    # hoisting the entities out of the time loop changes nothing
    entities = WaterLilyMeshBodies.wetentities(grid)
    @test loads(grid, F, entities) ≈ naive
    @test_throws AssertionError loads(grid, F[1:end-1,:], entities)
end

@testset "Ferrite nodal dofs" begin
    ids_of = WaterLilyMeshBodies.nodal_dofs
    corners = [Ferrite.Vec{2}((0.,0.)), Ferrite.Vec{2}((1.,0.)), Ferrite.Vec{2}((1.,1.)), Ferrite.Vec{2}((0.,1.))]
    shell(C) = (g = Ferrite.generate_grid(C,(3,2),corners);
                Ferrite.Grid(g.cells,[Ferrite.Node(Ferrite.Vec{3}((n.x[1],n.x[2],0.))) for n in g.nodes]))
    function dofhandler(grid, ip; θ=true)
        dh = Ferrite.DofHandler(grid); Ferrite.add!(dh,:u,ip^3)
        θ && Ferrite.add!(dh,:θ,ip^2) # the shell layout, :u is no longer the first block
        Ferrite.close!(dh); dh
    end

    # every node is mapped, once per component, onto exactly the :u dofs, and gathering
    # through the map agrees with Ferrite's own nodal evaluation
    for (grid,ip,θ) in ((shell(Ferrite.Quadrilateral),          Ferrite.Lagrange{Ferrite.RefQuadrilateral,1}(), true),
                        (shell(Ferrite.QuadraticQuadrilateral), Ferrite.Lagrange{Ferrite.RefQuadrilateral,2}(), true),
                        (shell(Ferrite.Triangle),               Ferrite.Lagrange{Ferrite.RefTriangle,1}(),      true),
                        (Ferrite.generate_grid(Ferrite.Hexahedron,(2,2,2)), Ferrite.Lagrange{Ferrite.RefHexahedron,1}(), false))
        dh = dofhandler(grid, ip; θ)
        ids = ids_of(dh)
        @test size(ids) == (3, Ferrite.getnnodes(grid))
        @test allunique(ids) && length(ids) == 3Ferrite.getnnodes(grid)
        θ && @test isdisjoint(ids, ids_of(dh,:θ))
        d = rand(Ferrite.ndofs(dh))
        @test d[ids] ≈ reduce(hcat, Vector.(Ferrite.evaluate_at_grid_nodes(dh,d,:u)))

        # scattering a nodal array and gathering it back is the identity
        x = rand(size(ids)...); f = zeros(Ferrite.ndofs(dh)); f[ids] .= x
        @test f[ids] == x
    end

    # a field below the grid order has no dof on some nodes, so it is refused
    @test_throws AssertionError ids_of(dofhandler(shell(Ferrite.QuadraticQuadrilateral),
                                                  Ferrite.Lagrange{Ferrite.RefQuadrilateral,1}()))
    @test_throws ArgumentError ids_of(dofhandler(shell(Ferrite.Quadrilateral),
                                                 Ferrite.Lagrange{Ferrite.RefQuadrilateral,1}()), :w)
end

@testset "MotionInterpolation" begin
    N = 4
    # 4 snapshots: shift all vertices uniformly by k-1 in each direction
    motion_data = [tri1 .+ T(k-1) for k in 1:N, j in 1:2]
    times_u  = T.(0:N-1)               # uniform spacing
    times_nu = T.([0, 0.3, 1.2, 3.0])  # non-uniform spacing

    for mem in arrays
        # helper: fresh body with original triangles
        mk_body() = (m = mem([tri1, R*tri1 .+ 1]);
                     MeshBody(m, zero(m), ImplicitBVH.BVH(BBox{T}.(m), BBox{T}), half_thk=0f0))

        # at a knot time τ=0, Hermite basis reduces to identity: returns exact snapshot
        b1 = interpolate!(mk_body(), MotionInterpolation(mem(motion_data), times_u), T(1))
        @test GPUArrays.@allowscalar all(b1.mesh[1] .≈ motion_data[2, 1])
        b2 = interpolate!(mk_body(), MotionInterpolation(mem(motion_data), times_u), T(2))
        @test GPUArrays.@allowscalar all(b2.mesh[1] .≈ motion_data[3, 1])

        # periodic: t=0 and t=period give the same mesh
        b_t0 = interpolate!(mk_body(), MotionInterpolation(mem(motion_data), times_u; periodic=true), T(0))
        b_tN = interpolate!(mk_body(), MotionInterpolation(mem(motion_data), times_u; periodic=true), T(N))
        @test GPUArrays.@allowscalar all(b_t0.mesh[1] .≈ b_tN.mesh[1])

        # non-uniform spacing: at a knot still returns exact snapshot
        b_nu = interpolate!(mk_body(), MotionInterpolation(mem(motion_data), times_nu), T(0.3))
        @test GPUArrays.@allowscalar all(b_nu.mesh[1] .≈ motion_data[2, 1])

        # check that velocity is analytical and independent of the flow time step, even for non-uniform spacing
        b_u = interpolate!(mk_body(), MotionInterpolation(mem(motion_data), times_u), T(0.6))
        @test GPUArrays.@allowscalar all(b_u.velocity[1] .≈ (motion_data[2, 1]-motion_data[1, 1])/(times_u[2]-times_u[1]))
    end
end

@testset "MeshBody nested ForwardDiff (GPU-safe)" begin
    using ForwardDiff
    function measure_sum(θ, mem)
        s, c = sincos(θ)
        Rmat = SA[c -s 0; s c 0; 0 0 1]
        body = MeshBody(joinpath(@__DIR__, "meshes", "sphere.stl");
                        scale=16f0, map=(x,_) -> Rmat*(x.-32), boundary=true, mem)
        sum(GPUArrays.@allowscalar WaterLily.measure(body, x, 0f0; fastd²=Inf32)[2][1]
            for x in (SA{Float32}[24,36,34], SA{Float32}[38,29,27], SA{Float32}[30,23,39]))
    end
    for f ∈ arrays, Tθ ∈ (Float32, Float64)
        cpu_d = ForwardDiff.derivative(t -> measure_sum(t, Array), Tθ(0.3))
        @test ForwardDiff.derivative(t -> measure_sum(t, f), Tθ(0.3)) ≈ cpu_d rtol=1e-3
    end
end

@testset "Force test" begin
    L = 64
    for f ∈ arrays
        # make sure the geometry is actually placed in the center of the domain (map doesn't work with SurfaceForces)
        place(body) = update!(body, f([t .+ SA{T}[L,L,L] for t in Array(body.mesh)]), 0)
        force(body,δ) = (sim = Simulation((2L,2L,2L),(1,0,0),L;body,mem=f);
                         apply!(x->x[1], sim.flow.p);
                         WaterLilyMeshBodies.pressure_force(SurfaceForces(sim.body), sim; δ))

        # sphere of radius R, the mesh is not exactly a true sphere volume
        R = 0.9L
        sphere = place(MeshBody(joinpath(@__DIR__,"meshes/sphere.stl");
                                scale=T(1.8L), boundary=true, mem=f))
        for δ in (1f0,0.5f0) # how far do we probe
            @test force(sphere,δ) ≈ (4/3*π*R^3 + δ*4π*R^2/3)*[1,0,0] rtol=2e-2
        end

        # a cube of side L
        box = place(MeshBody(joinpath(@__DIR__,"meshes/box.stl");
                             scale=T(L/2), boundary=true, mem=f))
        for δ in (1f0,0.5f0) # how far do we probe
            @test force(box,δ) ≈ (L^3 + 2δ*L^2)*[1,0,0] rtol=1e-5
        end
    end
end

@testset "Surface forces" begin
    L, N, δs = 20.0, 64, (1f0, 0.5f0)
    ν = 0.1f0 # must be non-zero, the viscous force is ν∫∂u/∂n dA
    # `box.stl` scaled by L/2 has volume L³ with faces of area L²
    cube(shift=32f0) = (b = MeshBody(joinpath(@__DIR__,"meshes/box.stl"); scale=T(L/2), boundary=true);
                        update!(b, [t .+ SA{T}[shift,shift,shift] for t in b.mesh], 0))
    make_sim(body) = Simulation((N,N,N),(0,0,0),16; body, ν, T=Float32)

    sim = make_sim(cube()); sf = SurfaceForces(sim.body)

    # uniform pressure, no resultant on a closed body, ∮n dA = 0
    apply!(x->3f0, sim.flow.p)
    for δ in δs
        @test all(abs.(WaterLilyMeshBodies.pressure_force(sf, sim; δ)) .< 1e-3)
    end

    # volume from linear pressure ∮(a⋅x + δ a⋅n) n dA = (V + 2δL²)a
    for d in 1:3
        apply!(x->x[d], sim.flow.p)
        for δ in δs
            @test WaterLilyMeshBodies.pressure_force(sf, sim; δ) ≈ (L^3+2δ*L^2)*[i==d for i in 1:3] rtol=1e-4
        end
    end

    # a plate of area A in the shear flow u = (γ(z-z₀),0,0) carries ν∫∂u/∂n dA = νγA
    A, γ, z₀ = 256f0, 0.01f0, 16f0
    pts = Point{3,Float32}[(8,8,z₀),(24,8,z₀),(24,24,z₀),(8,24,z₀)]
    plate = GeometryBasics.Mesh(pts, [TriangleFace{Int}(1,2,3), TriangleFace{Int}(1,3,4)])
    shear = make_sim(MeshBody(plate; boundary=true))
    apply!((i,x)-> i==1 ? γ*(x[3]-z₀) : 0f0, shear.flow.u)
    sfs = SurfaceForces(shear.body)
    for δ in δs # the one-sided stencil is exact for a linear profile, at any δ
        @test WaterLilyMeshBodies.viscous_force(sfs, shear; δ) ≈ [-ν*γ*A,0,0] rtol=1e-3
    end

    # thin shell in a uniform shear: the viscous force is zero, since the flow is continuous across the shell
    plate_shell = make_sim(MeshBody(plate; boundary=false, half_thk=1f0))
    apply!((i,x)-> i==1 ? γ*(x[3]-z₀) : 0f0, plate_shell.flow.u)
    @test all(abs.(WaterLilyMeshBodies.viscous_force(SurfaceForces(plate_shell.body), plate_shell; δ=1f0)) .< 1e-4)

    # the shear scales with the viscosity, and vanishes with it
    for factor in (2f0, 0f0)
        scaled = Simulation((N,N,N),(0,0,0),16; body=MeshBody(plate; boundary=true), ν=factor*ν, T=Float32)
        apply!((i,x)-> i==1 ? γ*(x[3]-z₀) : 0f0, scaled.flow.u)
        @test WaterLilyMeshBodies.viscous_force(SurfaceForces(scaled.body), scaled; δ=1f0) ≈
              [-factor*ν*γ*A,0,0] rtol=1e-3 atol=1e-8
    end

    # the default samples sdf = 1 off the surface, for a closed body and a shell alike
    apply!(x->x[3], sim.flow.p)
    @test WaterLilyMeshBodies.pressure_force(sf, sim) ≈ (L^3+2L^2)*[0,0,1] rtol=1e-4
    h = 2f0 # a shell's surface is `h` off its mid-surface mesh, so p = z jumps by 2(h+δ) across it
    shell = make_sim(MeshBody(plate; boundary=false, half_thk=h)); sfh = SurfaceForces(shell.body)
    apply!(x->x[3], shell.flow.p)
    @test WaterLilyMeshBodies.pressure_force(sfh, shell) ≈ [0,0,2(h+1)*A] rtol=1e-4
    @test WaterLilyMeshBodies.pressure_force(sfh, shell; δ=2f0) ≈ [0,0,2(h+2)*A] rtol=1e-4
    # zero flow inside the shell and a linear shear outside it on each side: the stencil must
    # read the flow outside, where each side carries νγA (a stencil reading inside gives 0)
    apply!((i,x)-> i==1 ? γ*max(abs(x[3]-z₀)-h,0f0) : 0f0, shell.flow.u)
    @test WaterLilyMeshBodies.viscous_force(sfh, shell) ≈ [-2ν*γ*A,0,0] rtol=1e-3

    # the default stencil never reads the cells blocked on every face (sdf < -1), whose pressure
    # is unconstrained and drifts: poisoning them leaves the load unchanged. The poison is on the
    # upper half only, a uniform one would cancel in the two-sided difference
    σ = similar(shell.flow.p); measure_sdf!(σ, shell.body, 0f0; fastd²=16)
    poison = similar(shell.flow.p); apply!(x->x[3] > z₀ ? 1f6 : 0f0, poison)
    apply!(x->x[3], shell.flow.p)
    shell.flow.p .= ifelse.(σ .< -1, poison, shell.flow.p)
    @test WaterLilyMeshBodies.pressure_force(sfh, shell) ≈ [0,0,2(h+1)*A] rtol=1e-4
end
