#pragma once
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <array>
#include <vector>
#include <cstdint>
#include <string>

using Buf = id<MTLBuffer>;
using PSO = id<MTLComputePipelineState>;
static constexpr int ARGMAX = 24;
struct Launch {
    PSO pipeline;
    MTLSize shape, group;
    unsigned count;
    std::array<Buf, ARGMAX> arguments;
    std::array<NSUInteger, ARGMAX> offsets;
};
struct Graph {
    id<MTLDevice> gpu;
    id<MTLCommandQueue> queue;
    id<MTLLibrary> library;
    std::vector<PSO> kernels;
    std::vector<Buf> storage;
    std::vector<Launch> commands;
    // Metal 3 indirect command buffers optionally cache the complete
    // fixed-shape graph. The token/position/state buffers are still mutable.
    bool indirect=false;
    id<MTLIndirectCommandBuffer> icb=nil;
    NSUInteger indirectCount=0;
    // An optional command buffer recorded while the previous one is running.
    // Never enqueued until the host validates the previous output and requests
    // exactly this dispatch range. Only buffer addresses are recorded.
    id<MTLCommandBuffer> prepared=nil;
    unsigned nextReps=0, nextSize=0, preparedHits=0;
    size_t bytes=0;
    std::string reason;
    int fail(NSString* msg) {
        reason=msg ? msg.UTF8String : "Metal call failed";
        return -1;
    }
};
