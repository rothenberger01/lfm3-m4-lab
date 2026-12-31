// A persistent graph of fixed-width compute passes. No Objective-C allocation
// of tensors or kernel compilation in the steady-state decode loop.
#include "metal_state.h"
#include "metal_dlpack.h"
extern "C" {
Graph *lfm_new() {
    @autoreleasepool {
        Graph *g=new Graph;
        g->gpu=MTLCreateSystemDefaultDevice();
        g->queue=[g->gpu newCommandQueue];
        if(!g->queue) {delete g; return nullptr;}
        return g;
    }
}
void lfm_delete(Graph* g){@autoreleasepool {delete g;}}
// Separate encoders for paired *serial* experiments on identical activations.
// ARC retains the same buffer objects. Never run the two graphs concurrently.
Graph *lfm_mirror(Graph* source){
    @autoreleasepool {
        Graph *g=new Graph;
        g->gpu=source->gpu;
        g->queue=source->queue;
        g->storage=source->storage;
        for (Buf b:g->storage) g->bytes+=b.allocatedSize;
        return g;
    }
}
// Transfer immutable constants before recording the command list. The GPU
// never writes these buffers after the blit completes. All host views and
// mutable request state remain in shared, tracked storage.
int lfm_place(Graph* g, const int *ids, int n, int flags) {
    @autoreleasepool {
        if(!g->commands.empty() || n<1)return g->fail(@"Invalid transfer");
        MTLResourceOptions options=MTLResourceStorageModeShared;
        if(flags&1)options=MTLResourceStorageModePrivate;
        else if(flags&2)options=MTLResourceCPUCacheModeWriteCombined;
        if(flags&4)options|=MTLResourceHazardTrackingModeUntracked;
        auto cb=[g->queue commandBuffer];
        id<MTLBlitCommandEncoder> enc=[cb blitCommandEncoder];
        if (!enc)return g->fail(@"Cannot encode weight upload");
        std::vector<Buf> fresh;
        fresh.reserve(n);
        for(int i=0;i<n;++i){
            const auto j=unsigned(ids[i]);
            if(j>=g->storage.size()) { [enc endEncoding];return g->fail(@"Missing weight"); }
            Buf b=g->storage[j];
            Buf dest=[g->gpu newBufferWithLength:b.length options:options];
            if(!dest){ [enc endEncoding];return g->fail(@"Weight upload out of memory"); }
            [enc copyFromBuffer:b sourceOffset:0 toBuffer:dest destinationOffset:0 size:b.length];
            fresh.push_back(dest);
        }
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if(cb.status!=MTLCommandBufferStatusCompleted)return g->fail(cb.error.localizedDescription);
        for(int i=0;i<n;++i) {
            g->bytes-=g->storage[ids[i]].allocatedSize;
            g->storage[ids[i]]=fresh[i];
            g->bytes+=fresh[i].allocatedSize;
        }
        return n;
    }
}
const char* lfm_error(Graph *g){return g->reason.c_str();}
int lfm_library(Graph *g, const char *source) {
    @autoreleasepool {
        MTLCompileOptions* opts=[MTLCompileOptions new];
        // Match the MLX v0.33 custom kernel compiler flags. The local SDK may
        // predate the runtime's version constants.
        if (@available(macOS 27.0,*)) opts.languageVersion=(MTLLanguageVersion)((4<<16)+1);
        else if (@available(macOS 26.0,*)) opts.languageVersion=(MTLLanguageVersion)(4<<16);
        else opts.languageVersion=MTLLanguageVersion3_2;
        opts.mathMode=MTLMathModeSafe;
        NSError *err=nil;
        g->library=[g->gpu newLibraryWithSource:[NSString stringWithUTF8String:source] options:opts error:&err];
        if (!g->library) return g->fail(err.localizedDescription);
        return 0;
    }
}
int lfm_enable_icb(Graph *g) {
    if(!g->kernels.empty()) return g->fail(@"ICB must be enabled before compilation");
    g->indirect=true;
    return 0;
}
int lfm_specialize(Graph *g, const char *name, unsigned threads) {
    @autoreleasepool {
        NSError *err=nil;
        NSString *s=[NSString stringWithUTF8String:name];
        id<MTLFunction> f=[g->library newFunctionWithName:s];
        if (!f) return g->fail([NSString stringWithFormat:@"Unknown function %@",s]);
        PSO p;
        if (g->indirect || threads) {
            MTLComputePipelineDescriptor *desc=[MTLComputePipelineDescriptor new];
            desc.computeFunction=f;
            desc.supportIndirectCommandBuffers=g->indirect;
            if(threads) {
                desc.threadGroupSizeIsMultipleOfThreadExecutionWidth=YES;
                desc.maxTotalThreadsPerThreadgroup=threads;
            }
            p=[g->gpu newComputePipelineStateWithDescriptor:desc options:MTLPipelineOptionNone reflection:nil error:&err];
        } else {
            p=[g->gpu newComputePipelineStateWithFunction:f error:&err];
        }
        if (!p) return g->fail(err.localizedDescription);
        if (p.threadExecutionWidth!=32) return g->fail(@"The kernels require 32-lane Apple SIMD groups");
        g->kernels.push_back(p);
        return int(g->kernels.size()-1);
    }
}
int lfm_kernel(Graph *g, const char *name) {
    return lfm_specialize(g,name,0);
}
int lfm_buffer(Graph *g, size_t bytes, void *data) {
    @autoreleasepool {
        Buf b=[g->gpu newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        if (!b) return g->fail(@"Cannot allocate Metal buffer");
        if(data) memcpy(b.contents,data,bytes);
        g->bytes+=b.allocatedSize;
        g->storage.push_back(b);
        return int(g->storage.size()-1);
    }
}
void* lfm_ptr(Graph *g, unsigned idx){
    if(idx>=g->storage.size() || g->storage[idx].storageMode==MTLStorageModePrivate) return nullptr;
    return g->storage[idx].contents;
}
size_t lfm_size(Graph *g, int device){return device?g->gpu.currentAllocatedSize:g->bytes;}
int lfm_launch(Graph *g, unsigned k, unsigned w, unsigned h, unsigned threads,
               unsigned count, const int *indices, const int *offsets) {
    @autoreleasepool {
        if(!count||count>ARGMAX||k>=g->kernels.size()) return g->fail(@"Invalid compute pass");
        Launch l{};
        l.pipeline=g->kernels[k];
        if (threads>l.pipeline.maxTotalThreadsPerThreadgroup || !threads || !w || !h || w%threads)
            return g->fail([NSString stringWithFormat:@"Bad launch geometry %u x %u, threads %u (max %lu): %@",w,h,threads,(unsigned long)l.pipeline.maxTotalThreadsPerThreadgroup,l.pipeline.label]);
        l.shape=MTLSizeMake(w/threads,h,1);
        l.group=MTLSizeMake(threads,1,1);
        l.count=count;
        for(unsigned i=0;i<count;i++){
            if(unsigned(indices[i])>=g->storage.size()) return g->fail(@"Missing buffer");
            l.arguments[i]=g->storage[indices[i]];
            l.offsets[i]=offsets[i];
            if(l.offsets[i]>=l.arguments[i].length) return g->fail(@"Bad buffer offset");
        }
        g->commands.push_back(l);
        return int(g->commands.size()-1);
    }
}
int lfm_seal_icb(Graph *g) {
    @autoreleasepool {
        if(!g->indirect || g->icb || g->commands.empty()) return g->fail(@"Invalid ICB state");
        auto desc=[MTLIndirectCommandBufferDescriptor new];
        desc.commandTypes=MTLIndirectCommandTypeConcurrentDispatch;
        desc.inheritBuffers=NO;
        desc.inheritPipelineState=NO;
        desc.maxKernelBufferBindCount=ARGMAX;
        if (@available(macOS 14.0,*)) desc.maxKernelThreadgroupMemoryBindCount=0;
        g->indirectCount=g->commands.size();
        g->icb=[g->gpu newIndirectCommandBufferWithDescriptor:desc maxCommandCount:g->indirectCount options:MTLResourceStorageModeShared];
        if (!g->icb) return g->fail(@"This device cannot allocate the indirect command buffer");
        g->bytes+=g->icb.allocatedSize;
        for (NSUInteger j=0;j<g->indirectCount;j++) {
            const auto& l=g->commands[j];
            id<MTLIndirectComputeCommand> cmd=[g->icb indirectComputeCommandAtIndex:j];
            [cmd setComputePipelineState:l.pipeline];
            for(unsigned k=0;k<l.count;k++)
                [cmd setKernelBuffer:l.arguments[k] offset:l.offsets[k] atIndex:k];
            // Every layer consumes the previous result, including each
            // iteration's new root. Preserve all dispatch dependencies.
            [cmd setBarrier];
            [cmd concurrentDispatchThreadgroups:l.shape threadsPerThreadgroup:l.group];
        }
        return 0;
    }
}
int lfm_preencode(Graph *g,unsigned reps) {
    @autoreleasepool {
        if (reps>16 || g->commands.empty()) return g->fail(@"Invalid lookahead count");
        unsigned previous=g->preparedHits;
        g->nextReps=reps;
        g->nextSize=unsigned(g->commands.size());
        g->prepared=nil;
        g->preparedHits=0;
        return int(previous);
    }
}
static id<MTLCommandBuffer> lfm_encode(Graph *g, unsigned from, unsigned to,
                     unsigned reps, unsigned gapBegin, unsigned gapEnd) {
        auto cb=[g->queue commandBufferWithUnretainedReferences];
        if(!cb) return nil;
        id<MTLComputeCommandEncoder> enc=[cb computeCommandEncoder];
        if(!enc) return nil;
        if (g->icb && to<=g->indirectCount) {
            for (Buf b:g->storage) [enc useResource:b usage:MTLResourceUsageRead|MTLResourceUsageWrite];
            for(unsigned i=0;i<reps;i++) {
                if(gapBegin!=gapEnd) {
                    [enc executeCommandsInBuffer:g->icb withRange:NSMakeRange(from,gapBegin-from)];
                    [enc executeCommandsInBuffer:g->icb withRange:NSMakeRange(gapEnd,to-gapEnd)];
                } else [enc executeCommandsInBuffer:g->icb withRange:NSMakeRange(from,to-from)];
            }
        } else for(unsigned i=0;i<reps;i++){
            for(unsigned j=from;j<to;j++){
                if(j==gapBegin && gapBegin!=gapEnd)j=gapEnd;
                const auto& l=g->commands[j];
                [enc setComputePipelineState:l.pipeline];
                [enc setBuffers:l.arguments.data() offsets:l.offsets.data() withRange:NSMakeRange(0,l.count)];
                [enc dispatchThreadgroups:l.shape threadsPerThreadgroup:l.group];
            }
        }
        [enc endEncoding];
        return cb;
}
double lfm_sections(Graph *g, unsigned from, unsigned to, unsigned reps,
                    unsigned gapBegin, unsigned gapEnd) {
    @autoreleasepool {
        if (from>=to || to>g->commands.size() || reps==0) return g->fail(@"Bad command range");
        if (gapBegin!=gapEnd && !(from<gapBegin && gapBegin<gapEnd && gapEnd<to))
            return g->fail(@"Bad range for omitted launches");
        bool canUse=g->prepared && !from && to==g->nextSize && g->nextReps==reps
                    && gapBegin==gapEnd;
        id<MTLCommandBuffer> cb;
        if (canUse) {
            cb=g->prepared;
            g->prepared=nil;
            g->preparedHits++;
        } else cb=lfm_encode(g,from,to,reps,gapBegin,gapEnd);
        if (!cb) return g->fail(@"Failed to encode command buffer");
        [cb commit];
        if(g->nextReps && to==g->nextSize && !g->prepared)
            g->prepared=lfm_encode(g,0,g->nextSize,g->nextReps,0,0);
        [cb waitUntilCompleted];
        if(cb.status!=MTLCommandBufferStatusCompleted) return g->fail(cb.error.localizedDescription);
        return 1.e3*(cb.GPUEndTime-cb.GPUStartTime);
    }
}
double lfm_run(Graph *g, unsigned from, unsigned to, unsigned reps) {
    return lfm_sections(g,from,to,reps,0,0);
}
}

// Benchmarking only. Replay a selected set of passes in their original
// order. This is not a generation API. The outputs are deliberately thrown away.
extern "C" double lfm_subset(Graph *g,const int *idx,int count,unsigned reps){
    size_t n=g->commands.size();
    if(count<=0)return -1;
    for(int i=0;i<count;i++)if(idx[i]<0 || size_t(idx[i])>=n)return -1;
    g->commands.reserve(n+count);
    for(int i=0;i<count;i++)g->commands.push_back(g->commands[idx[i]]);
    double ms=lfm_run(g,unsigned(n),unsigned(n)+count,reps);
    g->commands.resize(n);
    return ms;
}
