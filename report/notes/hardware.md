# Environment Hardware Specifications

Raw hardware information collected from the cluster node (`spmln`).

## lscpu Output
```
Architecture:             x86_64
  CPU op-mode(s):         32-bit, 64-bit
  Address sizes:          46 bits physical, 48 bits virtual
  Byte Order:             Little Endian
CPU(s):                   40
  On-line CPU(s) list:    0-39
Vendor ID:                GenuineIntel
  Model name:             Intel(R) Xeon(R) CPU E5-2650 v3 @ 2.30GHz
    CPU family:           6
    Model:                63
    Thread(s) per core:   2
    Core(s) per socket:   10
    Socket(s):            2
    Stepping:             2
    CPU(s) scaling MHz:   94%
    CPU max MHz:          3000.0000
    CPU min MHz:          1200.0000
    BogoMIPS:             4600.21
    Flags:                fpu vme de pse tsc msr pae mce cx8 apic se
                          p mtrr pge mca cmov pat pse36 clflush dts 
                          acpi mmx fxsr sse sse2 ss ht tm pbe syscal
                          l nx pdpe1gb rdtscp lm constant_tsc arch_p
                          erfmon pebs bts rep_good nopl xtopology no
                          nstop_tsc cpuid aperfmperf pni pclmulqdq d
                          tes64 monitor ds_cpl vmx smx est tm2 ssse3
                           sdbg fma cx16 xtpr pdcm pcid dca sse4_1 s
                          se4_2 x2apic movbe popcnt tsc_deadline_tim
                          er aes xsave avx f16c rdrand lahf_lm abm c
                          puid_fault epb pti ssbd ibrs ibpb stibp tp
                          r_shadow flexpriority ept vpid ept_ad fsgs
                          base tsc_adjust bmi1 avx2 smep bmi2 erms i
                          nvpcid cqm xsaveopt cqm_llc cqm_occup_llc 
                          dtherm ida arat pln pts vnmi md_clear flus
                          h_l1d
Virtualization features:  
  Virtualization:         VT-x
Caches (sum of all):      
  L1d:                    640 KiB (20 instances)
  L1i:                    640 KiB (20 instances)
  L2:                     5 MiB (20 instances)
  L3:                     50 MiB (2 instances)
NUMA:                     
  NUMA node(s):           2
  NUMA node0 CPU(s):      0,2,4,6,8,10,12,14,16,18,20,22,24,26,28,30
                          ,32,34,36,38
  NUMA node1 CPU(s):      1,3,5,7,9,11,13,15,17,19,21,23,25,27,29,31
                          ,33,35,37,39
```

## System Summary
- **CPU**: Dual-socket Intel Xeon E5-2650 v3 @ 2.30GHz
- **Sockets**: 2
- **Cores per Socket**: 10
- **Total Cores**: 20 physical cores
- **Hardware Threads**: 40 logical processors (2-way Hyper-Threading)
- **L1 Cache**: 32 KiB instruction + 32 KiB data per core (640 KiB total per instance)
- **L2 Cache**: 256 KiB per core (5 MiB total per instance)
- **L3 Cache**: 25 MiB shared per socket (50 MiB total system L3)
- **NUMA Toplogy**: 2 NUMA domains. Even processors (0, 2, ...) map to Socket 0, odd processors (1, 3, ...) map to Socket 1.
