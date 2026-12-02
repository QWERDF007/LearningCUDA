#pragma once

// Include TVM-FFI headers BEFORE PyTorch headers to avoid DLPack version redefinition conflicts.
#include <tvm/ffi/tvm_ffi.h>
#include <tvm/ffi/extra/module.h>
#include <tvm/ffi/container/tensor.h>

#include <torch/extension.h>
#include <ATen/DLConvertor.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda.h>
#include <cuda_runtime.h>

#include <string>
#include <unordered_map>

namespace tl_cpp {

inline tvm::ffi::Function get_tvm_fn(const std::string& so_path, const std::string& fn_name = "main") {
    static std::unordered_map<std::string, tvm::ffi::Module> mod_cache;
    auto it = mod_cache.find(so_path);
    if (it == mod_cache.end()) {
        it = mod_cache.emplace(so_path, tvm::ffi::Module::LoadFromFile(so_path)).first;
    }
    return it->second->GetFunction(fn_name).value();
}

inline CUfunction get_cubin_fn(const std::string& cubin_path, const std::string& entry_name = "main_kernel") {
    static std::unordered_map<std::string, CUfunction> fn_cache;
    std::string key = cubin_path + "::" + entry_name;
    auto it = fn_cache.find(key);
    if (it != fn_cache.end()) return it->second;
    CUmodule mod = nullptr;
    CUfunction fn = nullptr;
    TORCH_CHECK(cuModuleLoad(&mod, cubin_path.c_str()) == CUDA_SUCCESS, "cuModuleLoad failed: ", cubin_path);
    TORCH_CHECK(cuModuleGetFunction(&fn, mod, entry_name.c_str()) == CUDA_SUCCESS, "cuModuleGetFunction failed: ", entry_name);
    fn_cache.emplace(key, fn);
    return fn;
}

inline tvm::ffi::Tensor to_tvm_tensor(const torch::Tensor& t) {
    DLManagedTensor* dl = at::toDLPack(t);
    return tvm::ffi::Tensor::FromDLPack(dl);
}

}  // namespace tl_cpp
