#import <Foundation/Foundation.h>
#include "../src/footprint.h"

extern "C" int64_t footprint_peak() {
    return lfm4_footprint_peak();
}

extern "C" int64_t footprint_current() {
    task_vm_info_data_t value={};
    mach_msg_type_number_t n=TASK_VM_INFO_COUNT;
    if(task_info(mach_task_self(),TASK_VM_INFO,reinterpret_cast<task_info_t>(&value),&n)!=KERN_SUCCESS ||
       n<TASK_VM_INFO_REV1_COUNT) return -1;
    return value.phys_footprint;
}

extern "C" int thermal_state() {
    @autoreleasepool {return (int)[NSProcessInfo processInfo].thermalState;}
}
