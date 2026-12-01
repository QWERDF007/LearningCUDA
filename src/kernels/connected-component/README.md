# ConnectedComponent

## 介绍

包含以下内容：
- [x] connectedComponent (基础版连通域检测)
- [x] connectedComponentWithStats (基础版连通域分析)
- [x] connectedComponentWithStatsOptimized (warp优化版连通域分析)
- [x] connectedComponentWithStatsOptimizedFast (更快的, 但精度略差)

## 测试

硬件：

- cpu: Intel(R) Core(TM) i9-9900K CPU @ 3.60GHz
- gpu: NVIDIA GeForce RTX 3090

运行：

```bash
# 只测试Ampere架构 不指定默认编译所有架构 耗时较长: Volta, Ampere, Ada, Hopper, ...
export TORCH_CUDA_ARCH_LIST=Ampere
python3 connected_component.py
```

输出：

```
----------------------------------------------------------------------------------------------------
                                             H=1024, W=1024
----------------------------------------------------------------------------------------------------
                out_connectedComponent-4: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, labels(gpu=69351, cv=69351)
                                          iters: 1000, time: 48.7027ms, avg: 0.0487ms
                out_connectedComponent-8: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, labels(gpu=3587, cv=3587)
                                          iters: 1000, time: 72.3345ms, avg: 0.0723ms
                 out_WithStats-4 (basic): passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, num_match=True, area_match=True, bbox_match=True, gpu=69350, cv=69350
                                          iters: 1000, time: 174.2616ms, avg: 0.1743ms
                 out_WithStats-8 (basic): passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, num_match=True, area_match=True, bbox_match=True, gpu=3586, cv=3586
                                          iters: 1000, time: 794.9831ms, avg: 0.7950ms
             out_WithStats-4 (optimized): passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, num_match=True, area_match=True, bbox_match=True, gpu=69350, cv=69350
                                          iters: 1000, time: 154.4170ms, avg: 0.1544ms
             out_WithStats-8 (optimized): passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, num_match=True, area_match=True, bbox_match=True, gpu=3586, cv=3586
                                          iters: 1000, time: 190.4650ms, avg: 0.1905ms
        out_WithStats-4 (optimized-fast): passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, num_match=True, area_match=True, bbox_match=False, gpu=69350, cv=69350
                                          iters: 1000, time: 146.4796ms, avg: 0.1465ms
        out_WithStats-8 (optimized-fast): passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, num_match=True, area_match=True, bbox_match=False, gpu=3586, cv=3586
                                          iters: 1000, time: 188.7460ms, avg: 0.1887ms
----------------------------------------------------------------------------------------------------
----------------------------------------------------------------------------------------------------
                                             H=1024, W=4096
----------------------------------------------------------------------------------------------------
                out_connectedComponent-4: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, labels(gpu=276583, cv=276583)
                                          iters: 1000, time: 247.4627ms, avg: 0.2475ms
                out_connectedComponent-8: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, labels(gpu=14084, cv=14084)
                                          iters: 1000, time: 296.9320ms, avg: 0.2969ms
                 out_WithStats-4 (basic): passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, num_match=True, area_match=True, bbox_match=True, gpu=276582, cv=276582
                                          iters: 1000, time: 695.2407ms, avg: 0.6952ms
                 out_WithStats-8 (basic): passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, num_match=True, area_match=True, bbox_match=True, gpu=14083, cv=14083
                                          iters: 1000, time: 1807.5054ms, avg: 1.8075ms
             out_WithStats-4 (optimized): passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, num_match=True, area_match=True, bbox_match=True, gpu=276582, cv=276582
                                          iters: 1000, time: 599.7953ms, avg: 0.5998ms
             out_WithStats-8 (optimized): passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, num_match=True, area_match=True, bbox_match=True, gpu=14083, cv=14083
                                          iters: 1000, time: 664.4368ms, avg: 0.6644ms
        out_WithStats-4 (optimized-fast): passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, num_match=True, area_match=True, bbox_match=False, gpu=276582, cv=276582
                                          iters: 1000, time: 598.2528ms, avg: 0.5983ms
        out_WithStats-8 (optimized-fast): passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, num_match=True, area_match=True, bbox_match=False, gpu=14083, cv=14083
                                          iters: 1000, time: 662.1797ms, avg: 0.6622ms
----------------------------------------------------------------------------------------------------
----------------------------------------------------------------------------------------------------
                                             H=4096, W=1024
----------------------------------------------------------------------------------------------------
                out_connectedComponent-4: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, labels(gpu=277077, cv=277077)
                                          iters: 1000, time: 254.4630ms, avg: 0.2545ms
                out_connectedComponent-8: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, labels(gpu=14037, cv=14037)
                                          iters: 1000, time: 344.5454ms, avg: 0.3445ms
                 out_WithStats-4 (basic): passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, num_match=True, area_match=True, bbox_match=True, gpu=277076, cv=277076
                                          iters: 1000, time: 698.1061ms, avg: 0.6981ms
                 out_WithStats-8 (basic): passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, num_match=True, area_match=True, bbox_match=True, gpu=14036, cv=14036
                                          iters: 1000, time: 1848.4280ms, avg: 1.8484ms
             out_WithStats-4 (optimized): passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, num_match=True, area_match=True, bbox_match=True, gpu=277076, cv=277076
                                          iters: 1000, time: 605.1569ms, avg: 0.6052ms
             out_WithStats-8 (optimized): passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, num_match=True, area_match=True, bbox_match=True, gpu=14036, cv=14036
                                          iters: 1000, time: 717.8559ms, avg: 0.7179ms
        out_WithStats-4 (optimized-fast): passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, num_match=True, area_match=True, bbox_match=False, gpu=277076, cv=277076
                                          iters: 1000, time: 597.5099ms, avg: 0.5975ms
        out_WithStats-8 (optimized-fast): passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, num_match=True, area_match=True, bbox_match=False, gpu=14036, cv=14036
                                          iters: 1000, time: 713.6297ms, avg: 0.7136ms
----------------------------------------------------------------------------------------------------
----------------------------------------------------------------------------------------------------
                                             H=4096, W=4096
----------------------------------------------------------------------------------------------------
                out_connectedComponent-4: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, labels(gpu=1104676, cv=1104676)
                                          iters: 1000, time: 957.8452ms, avg: 0.9578ms
                out_connectedComponent-8: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, labels(gpu=54921, cv=54921)
                                          iters: 1000, time: 1145.0021ms, avg: 1.1450ms
                 out_WithStats-4 (basic): passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, num_match=True, area_match=True, bbox_match=True, gpu=1104675, cv=1104675
                                          iters: 1000, time: 2695.6563ms, avg: 2.6957ms
                 out_WithStats-8 (basic): passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, num_match=True, area_match=True, bbox_match=True, gpu=54920, cv=54920
                                          iters: 1000, time: 7100.1954ms, avg: 7.1002ms
             out_WithStats-4 (optimized): passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, num_match=True, area_match=True, bbox_match=True, gpu=1104675, cv=1104675
                                          iters: 1000, time: 2312.6681ms, avg: 2.3127ms
             out_WithStats-8 (optimized): passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, num_match=True, area_match=True, bbox_match=True, gpu=54920, cv=54920
                                          iters: 1000, time: 2653.3933ms, avg: 2.6534ms
        out_WithStats-4 (optimized-fast): passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, num_match=True, area_match=True, bbox_match=False, gpu=1104675, cv=1104675
                                          iters: 1000, time: 2317.8024ms, avg: 2.3178ms
        out_WithStats-8 (optimized-fast): passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, num_match=True, area_match=True, bbox_match=False, gpu=54920, cv=54920
                                          iters: 1000, time: 2641.8810ms, avg: 2.6419ms
----------------------------------------------------------------------------------------------------
```
