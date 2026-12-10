/**
 * Copyright 2026 Dan Trapp.
 *
 * Licensed under the BSD+Patent License (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     https://opensource.org/licenses/BSDplusPatent
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#ifndef MUL_ADD_H_
#define MUL_ADD_H_

#include <math.h>

/*
 * Multiply-adds whose rounding the compiler does not choose.
 *
 * On arm64 a compiler may round a * b + c once (fused) or twice, and clang's
 * choice depends on how it vectorises: SpEED's scores changed with the
 * optimiser. These are always fused there, and plain arithmetic elsewhere.
 *
 * ADD_MUL is sum += a * b and SUB_MUL is sum -= a * b. SUM_MUL is ADD_MUL as
 * step i of n: on arm64 only the last n % 4 steps are fused, which is what
 * clang 21 made of these loops; kept so that the scores stay the same. The
 * other steps need FP_CONTRACT OFF.
 */
#if defined(__aarch64__) || defined(_M_ARM64)
#define MUL_ADD(a, b, c) \
    _Generic((a) * (b) + (c), float: fmaf, double: fma)(a, b, c)
#define MUL_SUB(a, b, c) MUL_ADD(a, b, -(c))
#define ADD_MUL(sum, a, b) ((sum) = MUL_ADD(a, b, sum))
#define SUB_MUL(sum, a, b) ((sum) = MUL_ADD(-(a), b, sum))
#define SUM_MUL(sum, a, b, i, n) \
    ((sum) = (i) < ((n) & ~3) ? (sum) + (a) * (b) : MUL_ADD(a, b, sum))
#else
#define MUL_ADD(a, b, c) ((a) * (b) + (c))
#define MUL_SUB(a, b, c) ((a) * (b) - (c))
#define ADD_MUL(sum, a, b) ((sum) += (a) * (b))
#define SUB_MUL(sum, a, b) ((sum) -= (a) * (b))
#define SUM_MUL(sum, a, b, i, n) ((sum) += (a) * (b))
#endif

#endif /* MUL_ADD_H_ */
