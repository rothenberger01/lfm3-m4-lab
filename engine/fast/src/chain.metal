// Candidate positions are relative to the beginning of the current CPU
// proposal only. The target still evaluates every query and every head row.
uint i=thread_position_in_grid.x;
if(!Guess[0] || i>=8)return;
uint offset=CTL[0]-Guess[1];
Tokens[i]=(i==0)?CTL[3]:Guess[2+min(offset+i-1,126u)];
Parents[i]=int(i)-1;
Pos[i]=CTL[0]+i;
A[i*9]=i+1;
for(uint j=0;j<=i;++j)A[i*9+1+j]=j;
for(uint j=0;j<7;++j)P[i*7+j]=i+j;
