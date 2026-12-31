"""A register-level binary reduction for the exact M=8 MLX projections.

The original MLX vector kernel has 32 lanes.  Lane i consumes K16 stripes
i, i+32, ... in this order.  A leaf below computes four adjacent lanes
and reduces them to a single vector using the two inner tree levels.  G
SIMDgroups then process 8/G leaves each; the next log2(8/G) tree levels
stay in registers.  In particular G=1 needs no shared memory or barriers.
"""

# SIMDgroups per output tile, output tiles per threadgroup, loop unroll.
# Keep nearby alternatives with identical arithmetic to distinguish the
# effect of fewer workgroups from the number of resident SIMDgroups.
SCHEDULE = {
    1: (8, 1, 1), 2: (4, 1, 1), 3: (2, 1, 1), 4: (1, 1, 1),
    5: (4, 2, 1), 6: (2, 4, 1), 7: (1, 8, 1), 8: (1, 4, 1),
    9: (4, 2, 2), 10: (2, 4, 2), 11: (1, 8, 2), 12: (1, 4, 2),
}


def shader(source, groups, tiles, unroll):
    """Keep the checked projection core, masking policy and BF16 epilogue."""
    intro, rest = source.split("float2 totals[2][4]={};", 1)
    intro = intro.replace(
        "const uint first=threadgroup_position_in_grid.x*16;",
        f"""constexpr uint G={groups}u;
const uint rank=sg%G;
const uint first=(threadgroup_position_in_grid.x*{tiles}u+sg/G)*16u;""")
    core, end = rest.split("// Each RED", 1)
    core = core.replace("for (uint block=sg;", "for (uint block=rank*(8u/G)+leaf;")
    reduction = end[end.index("float4 packed="):end.index("if constexpr (RED==3)")]
    end = end[end.index("    float2 y[2]={v.xy,v.zw};"):]
    if "rank*(8u/G)+leaf" not in core or "rank=sg%G" not in intro:
        raise ValueError("Expected n1, x2 or o28 source")
    # After processing leaf j, a register at level d is updated whenever
    # bit d of j is zero.  Its last such update is precisely the left
    # child's sum.  Intermediate results for incomplete subtrees are dead.
    levels = (8//groups).bit_length()-1
    pieces = [intro, "float4 value=float4(0.0f);"]
    for d in range(levels):
        pieces.append(f"float4 left{d}=float4(0.0f);")
    pragma = "unroll(disable)" if unroll == 1 else "unroll_count(2)"
    if levels:
        pieces += [f"#pragma clang loop {pragma}",
                   "for (uint leaf=0;leaf<8u/G;++leaf) {"]
    else:
        pieces.append("{ constexpr uint leaf=0;")
    pieces += ["float2 totals[2][4]={};", core, reduction]
    for d in range(levels):
        pieces.append(f"if ((leaf & {1<<d}u)==0) left{d}=packed; "
                      f"else packed=left{d}+packed;")
    pieces += ["value=packed;", "}"]
    if groups > 1:
        # Consecutive words correspond to consecutive SIMD lanes.  The
        # first SIMDgroup of each tile performs a coalesced read of the
        # other G-1 vectors and reuses its own register.
        pieces += [f"threadgroup float4 partial[{groups*tiles}][32];",
                   "if (rank) partial[sg][l]=value;",
                   "threadgroup_barrier(mem_flags::mem_threadgroup);",
                   "if (rank==0) {", "float4 p0=value;"]
        for j in range(1, groups):
            pieces.append(f"float4 p{j}=partial[sg+{j}u][l];")
        step = 1
        while step < groups:
            for j in range(0, groups, step*2):
                pieces.append(f"p{j}+=p{j+step};")
            step *= 2
        pieces.append("float4 v=p0;")
    else:
        pieces.append("{ float4 v=value;")
    # Every output pair now resides on the same lane as in the MMA.
    pieces += ["const uint r=fr,c=fc,column=0u;", end]
    return "\n".join(pieces)
