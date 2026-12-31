// Minimal producer for DLPack's unversioned DLManagedTensor ABI. The
// consumer receives a single contiguous immutable uint32 weight vector.
// https://dmlc.github.io/dlpack/latest/c_api.html
// https://dmlc.github.io/dlpack/latest/python_spec.html
#pragma once
#include <cstdint>
#include <atomic>

namespace lfm_dl {
static std::atomic<int> live{0};
struct Device { int32_t type,ordinal; };
struct Type { uint8_t code,bits; uint16_t lanes; };
struct View {
    void* handle;
    Device device;
    int32_t rank;
    Type dtype;
    int64_t *extent,*stride;
    uint64_t offset;
};
struct Tensor {
    View view;
    void* context;
    void (*destroy)(Tensor*);
};
static_assert(sizeof(View)==48 && sizeof(Tensor)==64);
struct Owner {
    __strong id<MTLBuffer> data;
    int64_t length;
    int64_t stride=1;
    Tensor descriptor{};
    static void release(Tensor* t) {
        @autoreleasepool {delete static_cast<Owner*>(t->context);}
    }
    Owner(id<MTLBuffer> b,int64_t size):data(b),length(size) {
        ++live;
        descriptor.view={(__bridge void*)data,{8,0},1,{1,32,1},&length,&stride,0};
        descriptor.context=this;
        descriptor.destroy=&release;
    }
    ~Owner(){--live;}
};
}
extern "C" {
// CPython stable C API, resolved in the Python process loading this library.
// Some consumers rename a capsule, others retain the unrenamed capsule
// itself and rely on its destructor. Respect both lifetime conventions.
struct _object;
int PyCapsule_IsValid(_object*,const char*);
void* PyCapsule_GetPointer(_object*,const char*);
void lfm_weight_capsule_release(_object* c) {
    if (PyCapsule_IsValid(c,"dltensor")) {
        auto t=static_cast<lfm_dl::Tensor*>(PyCapsule_GetPointer(c,"dltensor"));
        if(t)t->destroy(t);
    }
}
int lfm_weight_live(){return lfm_dl::live.load();}
lfm_dl::Tensor* lfm_weight_export(Graph* g,unsigned i) {
    @autoreleasepool {
        if (!g || i>=g->storage.size())return nullptr;
        id<MTLBuffer> b=g->storage[i];
        if (!b || b.storageMode!=MTLStorageModeShared || b.length%4 || !b.length)
            return nullptr;
        auto holder=new lfm_dl::Owner(b,int64_t(b.length/4));
        return &holder->descriptor;
    }
}
void lfm_weight_abandon(lfm_dl::Tensor* t) {if (t)t->destroy(t);}
}
