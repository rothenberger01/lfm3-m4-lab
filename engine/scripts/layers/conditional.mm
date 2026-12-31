/*
 * Only later submissions within this one command buffer may be suppressed.
 * The first iteration and the MLX-equivalent advance are unchanged. The
 * indirect ranges are written by a separate Metal dispatch, never by the
 * same indirect dispatch that reads them.
 */
#include "metal_state.h"
#include <memory>
using CB=id<MTLCommandBuffer>;
struct Conditional{
    Graph *g=nullptr;
    unsigned cycles=0,hits=0;
    Buf ranges=nil;
    Buf reg=nil;
    PSO decide=nil;
    CB prepared=nil;
    bool init(Graph* p,int ri,int idx,int decision){
        g=p;
        if(!p||!p->icb||ri<0||idx<0||decision<0||ri>=p->storage.size()||idx>=p->storage.size()||decision>=p->commands.size())return false;
        ranges=p->storage[ri];reg=p->storage[idx];decide=p->commands[decision].pipeline;
        if(ranges.length<24||reg.length<16||decision+1!=p->commands.size())return false;
        return true;
    }
    CB encode(unsigned a,unsigned b,unsigned reps,unsigned start,unsigned stop){
        if(b>g->commands.size()-1||!reps||a>=b||!(a<=start&&start<=stop&&stop<=b))return nil;
        auto cb=[g->queue commandBufferWithUnretainedReferences];
        auto enc=[cb computeCommandEncoder];
        if(!enc)return nil;
        for(Buf buf:g->storage)[enc useResource:buf usage:MTLResourceUsageRead|MTLResourceUsageWrite];
        if(start==stop){
            [enc executeCommandsInBuffer:g->icb withRange:NSMakeRange(a,b-a)];
        }else{
            [enc executeCommandsInBuffer:g->icb withRange:NSMakeRange(a,start-a)];
            [enc executeCommandsInBuffer:g->icb withRange:NSMakeRange(stop,b-stop)];
        }
        if(reps>1){
            // Direct and omitted-draft ranges are known and verified on the host.
            uint32_t args[4]={a,b,start,stop};
            [enc setComputePipelineState:decide];[enc setBuffer:reg offset:0 atIndex:0];
            [enc setBuffer:ranges offset:0 atIndex:1];[enc setBytes:args length:sizeof(args) atIndex:2];
            for(unsigned i=1;i<reps;i++){
                [enc dispatchThreadgroups:MTLSizeMake(1,1,1) threadsPerThreadgroup:MTLSizeMake(1,1,1)];
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                [enc executeCommandsInBuffer:g->icb indirectBuffer:ranges indirectBufferOffset:0];
                if(start!=stop)[enc executeCommandsInBuffer:g->icb indirectBuffer:ranges indirectBufferOffset:8];
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            }
        }
        [enc endEncoding];return cb;
    }
};
extern "C" Conditional* switch_open(Graph* g,int r,int reg,int d){
    @autoreleasepool{
        auto p=std::make_unique<Conditional>();
        return p->init(g,r,reg,d)?p.release():nullptr;
    }
}
extern "C" void switch_close(Conditional* p){@autoreleasepool{delete p;}}
extern "C" int switch_prefill(Conditional* p,int n){
    @autoreleasepool{
        if(n<0||n>16)return -1;
        int last=p->hits;p->hits=0;p->cycles=n;p->prepared=nil;return last;
    }
}
extern "C" double switch_run(Conditional* p,int a,int b,int reps,int start,int stop){
    @autoreleasepool{
        bool end=b==p->g->commands.size()-1;
        bool use=!a&&end&&p->prepared&&start==stop&&p->cycles==reps;
        CB cb=use?p->prepared:p->encode(a,b,reps,start,stop);
        if(!cb)return -1;
        if(use){p->prepared=nil;p->hits++;}
        [cb commit];
        if(p->cycles&&end&&!p->prepared)p->prepared=p->encode(0,b,p->cycles,0,0);
        [cb waitUntilCompleted];
        if(cb.status!=MTLCommandBufferStatusCompleted){NSLog(@"%@",cb.error);return -2;}
        return 1e3*(cb.GPUEndTime-cb.GPUStartTime);
    }
}
