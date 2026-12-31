// A sequential state machine for ONE request. Invoked after all target argmax
// rows in each block. Only the confirmed prefix mutates the next block's state.
// REG: output count (including prefill), cap, pass count, EOS, low-logit row count, copy offset.
if(thread_position_in_grid.x!=0)return;
REG[5]=REG[4];
if(REG[3] || REG[0]>=REG[1])return;
uint seen=REG[0],limit=REG[1],step=REG[2],n=0,row=0,last=0;
uint prior[M];
if constexpr(TRACE) {
    for (uint j=0;j<M;j++) {
        LOG[(step*4+0)*M+j]=TOKENS[j];
        LOG[(step*4+1)*M+j]=uint(PARENTS[j]);
        LOG[(step*4+2)*M+j]=PRED[j];
    }
}
for(uint i=0;i<M && seen<limit;i++){
    last=PRED[row];
    if(last>=128000u || !isfinite(HIGH[row])) {
        // Do not let an invalid word become a new context index. Subsequent
        // iterations may run in this GPU command buffer, with output frozen.
        REG[3]=1;
        REG[4]=LIMIT+1;
        REG[5]=LIMIT+1;
        return;
    }
    // A low logit could make BF16 log-softmax introduce a top tie.
    // Let the host check the affected prefix using the stock implementation.
    if(AUDIT || HIGH[row]<=8.0f) {
        uint at=REG[4]++;
        if(at<LIMIT) {
            LOW[2*at]=row;
            LOW[2*at+1]=seen;
        }
    }
    prior[n]=row;
    if constexpr(TRACE)LOG[(step*4+3)*M+n]=row;
    OUT[seen++]=last;
    n++;
    if(last==124900u){REG[3]=1;break;}
    uint child=M;
    for(uint j=row+1;j<M;j++)if(uint(PARENTS[j])==row && TOKENS[j]==last){child=j;break;}
    if(child==M)break;
    row=child;
}
for(uint i=0;i<6;i++){
    uint idx=n+i;
    CTL[4+i]=idx<6?idx:6+prior[idx-6];
}
for(uint j=0;j<n;j++)CTL[10+j]=prior[j];
CTL[0]+=n;
CTL[1]=(CTL[1]+n)&255u;
CTL[2]=n;
CTL[3]=last;
REG[0]=seen;
REG[2]=step+1;
COUNTS[step]=n;
