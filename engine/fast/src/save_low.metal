// Only reached rows can change a committed token. Preserve them until CPU
// synchronization, including rows from earlier iterations in this submission.
const uint j=REG[5]+threadgroup_position_in_grid.x;
if (j>=REG[4] || j>=LIMIT)return;
const uint src=LOW[j*2];
using B4=vec<T,4>;
for(uint i=thread_index_in_threadgroup;i<32000;i+=256)
    ((device B4*)SAVED)[j*32000+i]=((device const B4*)A)[src*32000+i];
