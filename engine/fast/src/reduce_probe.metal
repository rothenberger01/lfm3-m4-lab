// Probe the reduction within a SIMDgroup. The two opposite terms use
// lanes i,j and the small term uses lane k. All other lanes input zero.
const uint id = thread_position_in_grid.x >> 5;
const uint lane = thread_index_in_simdgroup;
const uint i = IDX[3*id], j = IDX[3*id+1], k = IDX[3*id+2];
const float v = lane==i ? 32768.0f : lane==j ? -32768.0f :
                lane==k ? 0.000244140625f : 0.0f;
const float sum = simd_sum(v);
if (!lane) Y[id] = sum;
