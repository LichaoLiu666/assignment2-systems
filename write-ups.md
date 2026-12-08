# 1. Problem - Bencharking Scripts
## 1.a) cs336_systems/benchmarking_script.py
## 1.b) Results with 5 Warmup Iterations

Values are reported as **mean ± standard deviation**. Timing units are unchanged from the original results.

| Operation | Small | Medium | Large | XL |
| :--- | ---: | ---: | ---: | ---: |
| Forward pass | 0.020043 ± 0.002225 | 0.036812 ± 0.000271 | 0.058052 ± 0.000167 | 0.092456 ± 0.000123 |
| Backward pass | 0.030715 ± 0.000181 | 0.059039 ± 0.000437 | 0.088466 ± 0.002628 | 0.226686 ± 0.000060 |
| Optimizer step | 0.015045 ± 0.000163 | 0.028967 ± 0.002310 | 0.051919 ± 0.000116 | 0.167990 ± 0.000032 |

## 1.c) Results by Number of Warmup Iterations. 
More warm ups reduce standard devivation significantly while keep average elapsed time mostly intact. Warm ups are supported to achieve the sharp loss reduction and a big variation in computation time. without warmups, we are going to see bigger variantion

Values are reported as **mean ± standard deviation**.

### 0 Warmup Iterations

| Operation | Small | Medium | Large | XL |
| :--- | ---: | ---: | ---: | ---: |
| Forward pass | 0.034259 ± 0.057995 | 0.039338 ± 0.007995 | 0.059414 ± 0.013475 | 0.094261 ± 0.005932 |
| Backward pass | 0.037134 ± 0.034248 | 0.054104 ± 0.001076 | 0.089870 ± 0.008346 | 0.227199 ± 0.001509 |
| Optimizer step | 0.015251 ± 0.002289 | 0.029916 ± 0.008445 | 0.054125 ± 0.011774 | 0.167386 ± 0.000618 |

### 1 Warmup Iteration

| Operation | Small | Medium | Large | XL |
| :--- | ---: | ---: | ---: | ---: |
| Forward pass | 0.018677 ± 0.000398 | 0.037787 ± 0.001246 | 0.054965 ± 0.000388 | 0.092503 ± 0.000130 |
| Backward pass | 0.028517 ± 0.000409 | 0.054618 ± 0.000466 | 0.087482 ± 0.000086 | 0.226573 ± 0.000173 |
| Optimizer step | 0.014771 ± 0.000191 | 0.028984 ± 0.000383 | 0.051987 ± 0.000293 | 0.167763 ± 0.000099 |

### 2 Warmup Iterations

| Operation | Small | Medium | Large | XL |
| :--- | ---: | ---: | ---: | ---: |
| Forward pass | 0.018633 ± 0.000038 | 0.037009 ± 0.000217 | 0.055628 ± 0.000432 | 0.091965 ± 0.000236 |
| Backward pass | 0.028607 ± 0.000095 | 0.055270 ± 0.000441 | 0.087260 ± 0.000087 | 0.225269 ± 0.000154 |
| Optimizer step | 0.044092 ± 0.066066 | 0.029331 ± 0.000180 | 0.051934 ± 0.000171 | 0.167684 ± 0.000063 |


# 2. Problem - Nsight Systems Profiling
## 2.a) total time is 1398.1271ms and avg is 93.2085ms and std is 103.7587ms. avg is bigger than python standad lib
## 2.b) sm80_xmma_gemm_f32f32_f32f32_f32_tn_n_tilesize128x64x8_stage3_warpsize2x2x1_ffma_aligna4_alignc4_execute_kernel__5x_cublas; it is invoked 73 times in a forward pass; PyTorch:torch.autograd.backward too must runtime for backward pass
## 2.c) void at::native::reduce_kernel<(int)512, (int)1, at::native::ReduceOp<float, at::native::func_wrapper_t<float, at::native::sum_functor<float, float, float>::operator ()(at::TensorIterator &)::[lambda(float, float) (instance 1)]>, unsigned int, float, (int)4, (int)4>>(T3);


# 3. Problem - mixed_precision_accumulation
tensor(10.0001)
tensor(9.9531, dtype=torch.float16)
tensor(10.0021)
The higher precision it is, the more accurate it would be

# 4. Problem - benchmarking_mixed_precision
a) 
- The model parameters within the autocast context: FP32
- The output of the first feed-forward layer (`ToyModel.fc1`): FP16
- The output of layer norm (`ToyModel.ln`): FP32
- The model’s predicted logits: FP16
- The loss: FP32
- The model’s gradients: FP32
  
b)
- What parts of layer normalization are sensitive to mixed precision?: calcualte mean, variance and divide by standard deviation
- If we use BF16 instead of FP16, do we still need to treat layer normalization differently? Why or why not? yes, its precision is even lower after division for decimals as bf16 has 7 fraction bits but fp16 has 10 fraction bits

c)
- fp32: 
avg_forward_pass_elapsed   0.520696
std_forward_pass_elapsed   0.011554
avg_backward_pass_elapsed  1.082452
std_backward_pass_elapsed  0.022168
avg_optimizer_elapsed      0.387337
std_optimizer_elapsed      0.043425


- mixed precision
avg_forward_pass_elapsed   0.325012
std_forward_pass_elapsed   0.037522
avg_backward_pass_elapsed  0.537740
std_backward_pass_elapsed  0.060956
avg_optimizer_elapsed      0.336689
std_optimizer_elapsed      0.055955