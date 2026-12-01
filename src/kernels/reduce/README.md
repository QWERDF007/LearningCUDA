# Reduce

## 介绍

包含以下内容：

- [x] reduce_sum_atomic (原子加版本)
- [x] reduce_sum_shared (共享内存版本)
- [x] reduce_sum_shared_atomic (共享内存原子加版本)
- [x] reduce_sum_shared_atomic2 (每个thread处理多个数据版本)
- [x] reduce_syncwarp (warp级归约优化版本)
- [x] reduce_syncwarp2 (每个thread处理多个数据 + warp级归约优化版本)

## 测试

硬件：

- cpu: Intel(R) Core(TM) i9-9900K CPU @ 3.60GHz
- gpu: NVIDIA GeForce RTX 3090

运行：

```bash
# 只测试Ampere架构 不指定默认编译所有架构 耗时较长: Volta, Ampere, Ada, Hopper, ...
export TORCH_CUDA_ARCH_LIST=Ampere
python3 reduce.py
```

输出：

```
-------------------------------------------------------------------------------------
                                        H=1024, W=4096
             out_reduce_sum_atomic_float: passed: 1e-2, 1e-1: 0%, 1e-3: 100%, 1e-6: 100%, max_diff: 0.00942993, iters: 1000, time: 73.4394ms, avg: 0.0734ms
            out_reduce_sum_atomic_double: passed: 1e-3, 1e-1: 0%, 1e-3: 0%, 1e-6: 100%, max_diff: 0.00073162, iters: 1000, time: 74.4843ms, avg: 0.0745ms
             out_reduce_sum_shared_float: passed: 1e-3, 1e-1: 0%, 1e-3: 0%, 1e-6: 100%, max_diff: 0.00073242, iters: 1000, time: 56.8154ms, avg: 0.0568ms
            out_reduce_sum_shared_double: passed: 1e-3, 1e-1: 0%, 1e-3: 0%, 1e-6: 100%, max_diff: 0.00073162, iters: 1000, time: 140.9018ms, avg: 0.1409ms
      out_reduce_sum_shared_atomic_float: passed: 1e-3, 1e-1: 0%, 1e-3: 0%, 1e-6: 100%, max_diff: 0.00079346, iters: 1000, time: 53.7243ms, avg: 0.0537ms
     out_reduce_sum_shared_atomic_double: passed: 1e-3, 1e-1: 0%, 1e-3: 0%, 1e-6: 100%, max_diff: 0.00066843, iters: 1000, time: 142.7009ms, avg: 0.1427ms
     out_reduce_sum_shared_atomic2_float: passed: 1e-4, 1e-1: 0%, 1e-3: 0%, 1e-6: 100%, max_diff: 3.0517578e-05, iters: 1000, time: 25.9657ms, avg: 0.0260ms
    out_reduce_sum_shared_atomic2_double: passed: 1e-3, 1e-1: 0%, 1e-3: 0%, 1e-6: 100%, max_diff: 0.00075122, iters: 1000, time: 49.2570ms, avg: 0.0493ms
               out_reduce_syncwarp_float: passed: 1e-2, 1e-1: 0%, 1e-3: 100%, 1e-6: 100%, max_diff: 0.00253296, iters: 1000, time: 50.7548ms, avg: 0.0508ms
              out_reduce_syncwarp_double: passed: 1e-3, 1e-1: 0%, 1e-3: 0%, 1e-6: 100%, max_diff: 0.00066843, iters: 1000, time: 141.3941ms, avg: 0.1414ms
              out_reduce_syncwarp2_float: passed: 1e-3, 1e-1: 0%, 1e-3: 0%, 1e-6: 100%, max_diff: 0.00039673, iters: 1000, time: 25.3072ms, avg: 0.0253ms
             out_reduce_syncwarp2_double: passed: 1e-3, 1e-1: 0%, 1e-3: 0%, 1e-6: 100%, max_diff: 0.00075122, iters: 1000, time: 48.9278ms, avg: 0.0489ms
-------------------------------------------------------------------------------------
-------------------------------------------------------------------------------------
                                        H=4096, W=4096
             out_reduce_sum_atomic_float: passed: 1e-2, 1e-1: 0%, 1e-3: 100%, 1e-6: 100%, max_diff: 0.00512695, iters: 1000, time: 129.1702ms, avg: 0.1292ms
            out_reduce_sum_atomic_double: passed: 1e-2, 1e-1: 0%, 1e-3: 100%, 1e-6: 100%, max_diff: 0.00528352, iters: 1000, time: 180.0632ms, avg: 0.1801ms
             out_reduce_sum_shared_float: passed: 1e-2, 1e-1: 0%, 1e-3: 100%, 1e-6: 100%, max_diff: 0.00512695, iters: 1000, time: 206.3928ms, avg: 0.2064ms
            out_reduce_sum_shared_double: passed: 1e-2, 1e-1: 0%, 1e-3: 100%, 1e-6: 100%, max_diff: 0.00528352, iters: 1000, time: 539.4433ms, avg: 0.5394ms
      out_reduce_sum_shared_atomic_float: passed: 1e-2, 1e-1: 0%, 1e-3: 100%, 1e-6: 100%, max_diff: 0.00952148, iters: 1000, time: 202.3113ms, avg: 0.2023ms
     out_reduce_sum_shared_atomic_double: passed: 1e-2, 1e-1: 0%, 1e-3: 100%, 1e-6: 100%, max_diff: 0.00508776, iters: 1000, time: 557.3330ms, avg: 0.5573ms
     out_reduce_sum_shared_atomic2_float: passed: 1e-2, 1e-1: 0%, 1e-3: 100%, 1e-6: 100%, max_diff: 0.00537109, iters: 1000, time: 86.7643ms, avg: 0.0868ms
    out_reduce_sum_shared_atomic2_double: passed: 1e-2, 1e-1: 0%, 1e-3: 100%, 1e-6: 100%, max_diff: 0.00534468, iters: 1000, time: 138.8717ms, avg: 0.1389ms
               out_reduce_syncwarp_float: passed: 1e-1, 1e-1: 0%, 1e-3: 100%, 1e-6: 100%, max_diff: 0.01708984, iters: 1000, time: 190.8915ms, avg: 0.1909ms
              out_reduce_syncwarp_double: passed: 1e-2, 1e-1: 0%, 1e-3: 100%, 1e-6: 100%, max_diff: 0.00508776, iters: 1000, time: 555.9406ms, avg: 0.5559ms
              out_reduce_syncwarp2_float: passed: 1e-2, 1e-1: 0%, 1e-3: 100%, 1e-6: 100%, max_diff: 0.00610352, iters: 1000, time: 86.2041ms, avg: 0.0862ms
             out_reduce_syncwarp2_double: passed: 1e-2, 1e-1: 0%, 1e-3: 100%, 1e-6: 100%, max_diff: 0.00534468, iters: 1000, time: 139.5547ms, avg: 0.1396ms
-------------------------------------------------------------------------------------
-------------------------------------------------------------------------------------
                                        H=40961, W=4096
             out_reduce_sum_atomic_float: passed: 1e-1, 1e-1: 0%, 1e-3: 100%, 1e-6: 100%, max_diff: 0.0546875, iters: 1000, time: 806.1395ms, avg: 0.8061ms
            out_reduce_sum_atomic_double: passed: 1e-2, 1e-1: 0%, 1e-3: 100%, 1e-6: 100%, max_diff: 0.00332454, iters: 1000, time: 1523.1695ms, avg: 1.5232ms
             out_reduce_sum_shared_float: passed: 1e-2, 1e-1: 0%, 1e-3: 100%, 1e-6: 100%, max_diff: 0.00537109, iters: 1000, time: 2028.8725ms, avg: 2.0289ms
            out_reduce_sum_shared_double: passed: 1e-2, 1e-1: 0%, 1e-3: 100%, 1e-6: 100%, max_diff: 0.00332454, iters: 1000, time: 5356.0693ms, avg: 5.3561ms
      out_reduce_sum_shared_atomic_float: passed: 1e-1, 1e-1: 0%, 1e-3: 100%, 1e-6: 100%, max_diff: 0.01904297, iters: 1000, time: 2009.8522ms, avg: 2.0099ms
     out_reduce_sum_shared_atomic_double: passed: 1e-2, 1e-1: 0%, 1e-3: 100%, 1e-6: 100%, max_diff: 0.00360062, iters: 1000, time: 5566.9446ms, avg: 5.5669ms
     out_reduce_sum_shared_atomic2_float: passed: 1e-2, 1e-1: 0%, 1e-3: 100%, 1e-6: 100%, max_diff: 0.00830078, iters: 1000, time: 816.5033ms, avg: 0.8165ms
    out_reduce_sum_shared_atomic2_double: passed: 1e-2, 1e-1: 0%, 1e-3: 100%, 1e-6: 100%, max_diff: 0.0032429, iters: 1000, time: 1219.9702ms, avg: 1.2200ms
               out_reduce_syncwarp_float: passed: 1e-2, 1e-1: 0%, 1e-3: 100%, 1e-6: 100%, max_diff: 0.01367188, iters: 1000, time: 1897.3336ms, avg: 1.8973ms
              out_reduce_syncwarp_double: passed: 1e-2, 1e-1: 0%, 1e-3: 100%, 1e-6: 100%, max_diff: 0.00360062, iters: 1000, time: 5559.4561ms, avg: 5.5595ms
              out_reduce_syncwarp2_float: passed: 1e-2, 1e-1: 0%, 1e-3: 100%, 1e-6: 100%, max_diff: 0.0078125, iters: 1000, time: 816.0615ms, avg: 0.8161ms
             out_reduce_syncwarp2_double: passed: 1e-2, 1e-1: 0%, 1e-3: 100%, 1e-6: 100%, max_diff: 0.0032429, iters: 1000, time: 1220.5303ms, avg: 1.2205ms
-------------------------------------------------------------------------------------
```

## FAQ
