#pragma once
#include <mach/mach.h>
#include <cstdint>

// The kernel's ledger for this process only. Never add it to RSS or Metal
// allocations. Includes peak loading costs and storage charged by the GPU.
static inline int64_t lfm4_footprint_peak() {
    task_vm_info_data_t info = {};
    mach_msg_type_number_t n=TASK_VM_INFO_COUNT;
    if (task_info(mach_task_self(),TASK_VM_INFO,reinterpret_cast<task_info_t>(&info),&n)!=KERN_SUCCESS ||
        n<TASK_VM_INFO_REV3_COUNT) return -1;
    return info.ledger_phys_footprint_peak;
}
