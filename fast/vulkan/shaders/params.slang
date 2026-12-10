// Derived from libvmaf (https://github.com/Netflix/vmaf), whose CUDA feature
// extractors are Copyright 2016-2023 Netflix, Inc. and Copyright 2021 NVIDIA
// Corporation, licensed under the BSD+Patent License
// (https://opensource.org/licenses/BSDplusPatent); see
// LICENSE at the root of this repository.
//
// A shader's parameters, each in its push constants (pc.name, word k of its
// Params) and as a specialization constant (kSpec_name, constant k). The
// engine makes a pipeline one of two ways (Pass::pushed):
// - kPushed 0: the specialization constants. Constants to the driver's
//   compiler, which folds what they decide: the fastest code, compiled anew
//   for each picture size.
// - kPushed 1: the push constants. One pipeline for every size.
// The compiler knows kPushed, so the other way leaves nothing behind.
// Constant 32: past every parameter (a Params has at most 32 words).
[vk::constant_id(32)] const uint kPushed = 0;
#define PARAM(name) (kPushed != 0 ? pc.name : kSpec_##name)
