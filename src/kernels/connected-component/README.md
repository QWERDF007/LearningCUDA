# ConnectedComponent

## 介绍

包含以下内容：

- [x] connectedComponent (块内压缩标签联合查找 CCA)
- [x] connectedComponentWithStatsOptimized (Warp 级聚合连通域统计面积与外接框)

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
                out_connectedComponent-4: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, labels(gpu=69402, cv=69402)
                                          iters: 1000, time: 48.5971ms, avg: 0.0486ms
                out_connectedComponent-8: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, labels(gpu=3536, cv=3536)
                                          iters: 1000, time: 72.6089ms, avg: 0.0726ms
             out_WithStats-4 (optimized): passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, num_match=True, area_match=True, bbox_match=True, gpu=69401, cv=69401
                                          iters: 1000, time: 154.0163ms, avg: 0.1540ms
             out_WithStats-8 (optimized): passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, num_match=True, area_match=True, bbox_match=True, gpu=3535, cv=3535
                                          iters: 1000, time: 189.4011ms, avg: 0.1894ms
----------------------------------------------------------------------------------------------------
----------------------------------------------------------------------------------------------------
                                             H=1024, W=4096
----------------------------------------------------------------------------------------------------
                out_connectedComponent-4: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, labels(gpu=276694, cv=276694)
                                          iters: 1000, time: 246.6323ms, avg: 0.2466ms
                out_connectedComponent-8: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, labels(gpu=14096, cv=14096)
                                          iters: 1000, time: 296.8688ms, avg: 0.2969ms
             out_WithStats-4 (optimized): passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, num_match=True, area_match=True, bbox_match=True, gpu=276693, cv=276693
                                          iters: 1000, time: 598.4125ms, avg: 0.5984ms
             out_WithStats-8 (optimized): passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, num_match=True, area_match=True, bbox_match=True, gpu=14095, cv=14095
                                          iters: 1000, time: 663.9047ms, avg: 0.6639ms
----------------------------------------------------------------------------------------------------
----------------------------------------------------------------------------------------------------
                                             H=4096, W=1024
----------------------------------------------------------------------------------------------------
                out_connectedComponent-4: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, labels(gpu=277455, cv=277455)
                                          iters: 1000, time: 254.5221ms, avg: 0.2545ms
                out_connectedComponent-8: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, labels(gpu=14077, cv=14077)
                                          iters: 1000, time: 342.6578ms, avg: 0.3427ms
             out_WithStats-4 (optimized): passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, num_match=True, area_match=True, bbox_match=True, gpu=277454, cv=277454
                                          iters: 1000, time: 602.9277ms, avg: 0.6029ms
             out_WithStats-8 (optimized): passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, num_match=True, area_match=True, bbox_match=True, gpu=14076, cv=14076
                                          iters: 1000, time: 714.8201ms, avg: 0.7148ms
----------------------------------------------------------------------------------------------------
----------------------------------------------------------------------------------------------------
                                             H=4096, W=4096
----------------------------------------------------------------------------------------------------
                out_connectedComponent-4: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, labels(gpu=1104015, cv=1104015)
                                          iters: 1000, time: 955.6532ms, avg: 0.9557ms
                out_connectedComponent-8: passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, labels(gpu=55300, cv=55300)
                                          iters: 1000, time: 1140.2991ms, avg: 1.1403ms
             out_WithStats-4 (optimized): passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, num_match=True, area_match=True, bbox_match=True, gpu=1104014, cv=1104014
                                          iters: 1000, time: 2306.7033ms, avg: 2.3067ms
             out_WithStats-8 (optimized): passed: 1e-8, 1e-1: 0%, 1e-3: 0%, 1e-6: 0%, num_match=True, area_match=True, bbox_match=True, gpu=55299, cv=55299
                                          iters: 1000, time: 2656.0864ms, avg: 2.6561ms
----------------------------------------------------------------------------------------------------
```
