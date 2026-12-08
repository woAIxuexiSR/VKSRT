// Real spherical harmonics up to band 2 (SH2, 9 coefficients) and the clamped cosine lobe
// projections used to turn radiance into irradiance. From AMD Capsaicin (license below).
//
// Coefficient order (index: basis function of the direction d = (x, y, z), unit length):
//   0: Y00            0.2820947917738781
//   1: Y1-1          -0.48860251190292   * y
//   2: Y10            0.4886025119029199 * z
//   3: Y11           -0.48860251190292   * x
//   4: Y2-2           0.5462742152960395 * 2xy
//   5: Y2-1          -1.092548430592079  * yz
//   6: Y20            0.9461746957575601 * z^2 - 0.3153915652525201
//   7: Y21           -1.092548430592079  * xz
//   8: Y22            0.5462742152960395 * (x^2 - y^2)
// An irradiance lookup evaluates sum_i SH_i * ClampedCosine_i(n).
//
// Original license:
//   Copyright (c) 2024 Advanced Micro Devices, Inc. All rights reserved.
//
//   Permission is hereby granted, free of charge, to any person obtaining a copy
//   of this software and associated documentation files (the "Software"), to deal
//   in the Software without restriction, including without limitation the rights
//   to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
//   copies of the Software, and to permit persons to whom the Software is
//   furnished to do so, subject to the following conditions:
//
//   The above copyright notice and this permission notice shall be included in
//   all copies or substantial portions of the Software.
//
//   THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
//   IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
//   FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL THE
//   AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
//   LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
//   OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
//   THE SOFTWARE.
module spherical_harmonics;

import math_utils; // PI

public static const int SH_COEFFICIENT_COUNT = 9;

// SH2 basis functions of a unit direction.
public void shGetCoefficients(in float3 direction, out float coefficients[9])
{
    float fC0, fC1, fS0, fS1, fTmpA, fTmpB, fTmpC;
    float pz2 = direction.z * direction.z;
    coefficients[0] = 0.2820947917738781f;
    coefficients[2] = 0.4886025119029199f * direction.z;
    coefficients[6] = 0.9461746957575601f * pz2 + -0.3153915652525201f;
    fC0 = direction.x;
    fS0 = direction.y;
    fTmpA = -0.48860251190292f;
    coefficients[3] = fTmpA * fC0;
    coefficients[1] = fTmpA * fS0;
    fTmpB = -1.092548430592079f * direction.z;
    coefficients[7] = fTmpB * fC0;
    coefficients[5] = fTmpB * fS0;
    fC1 = direction.x * fC0 - direction.y * fS0;
    fS1 = direction.x * fS0 + direction.y * fC0;
    fTmpC = 0.5462742152960395f;
    coefficients[8] = fTmpC * fC1;
    coefficients[4] = fTmpC * fS1;
}

// SH2 projection of the clamped cosine lobe max(dot(d, cosineLobeDir), 0) (zonal harmonics
// convolution: A0 = pi, A1 = 2 pi / 3, A2 = pi / 4). Check Capsaicin wiki SH page for
// derivations.
public void shGetCoefficientsClampedCosine(in float3 cosineLobeDir, out float coefficients[9])
{
    // cosineLobeDir is normalized
    const float CosineA0 = PI;
    const float CosineA1 = (2.0f * PI) / 3.0f;
    const float CosineA2 = PI / 4.0f;
    float fC0, fC1, fS0, fS1, fTmpA, fTmpB, fTmpC;
    float pz2 = cosineLobeDir.z * cosineLobeDir.z;
    coefficients[0] = 0.2820947917738781f * CosineA0;
    coefficients[2] = 0.4886025119029199f * cosineLobeDir.z * CosineA1;
    // (0.9461746957575601 z^2 - 0.3153915652525201) * CosineA2, premultiplied
    coefficients[6] = 0.7431238683011271f * pz2 + -0.2477079561003757f;
    fC0 = cosineLobeDir.x;
    fS0 = cosineLobeDir.y;
    fTmpA = -0.48860251190292f;
    coefficients[3] = fTmpA * fC0 * CosineA1;
    coefficients[1] = fTmpA * fS0 * CosineA1;
    fTmpB = -1.092548430592079f * cosineLobeDir.z;
    coefficients[7] = fTmpB * fC0 * CosineA2;
    coefficients[5] = fTmpB * fS0 * CosineA2;
    fC1 = cosineLobeDir.x * fC0 - cosineLobeDir.y * fS0;
    fS1 = cosineLobeDir.x * fS0 + cosineLobeDir.y * fC0;
    fTmpC = 0.5462742152960395f;
    coefficients[8] = fTmpC * fC1 * CosineA2;
    coefficients[4] = fTmpC * fS1 * CosineA2;
}

// Clamped cosine lobe restricted to a cone of half angle coneThetaMax around the lobe
// direction (bent cone occlusion). Check Capsaicin wiki SH page for derivations.
public void shGetCoefficientsClampedCosineCone(in float3 cosineLobeDir, in float coneThetaMax,
                                               out float coefficients[9])
{
    // cosineLobeDir is normalized
    // coneThetaMax is <= pi
    float sin_theta_max;
    float cos_theta_max;
    sincos(coneThetaMax, sin_theta_max, cos_theta_max);
    float sin_theta_max2 = sin_theta_max * sin_theta_max;
    float sin_theta_max3 = sin_theta_max2 * sin_theta_max;
    float cos_theta_max2 = cos_theta_max * cos_theta_max;
    float cos_theta_max3 = cos_theta_max2 * cos_theta_max;

    float band1_factor = 1.023326707946489f * (1.0f - cos_theta_max3);
    float band2_factor = (4.0f - 3.0f * sin_theta_max3) * sin_theta_max2;

    coefficients[0] = 0.886226925452758f * sin_theta_max2;

    coefficients[1] = -band1_factor * cosineLobeDir.y;
    coefficients[2] = +band1_factor * cosineLobeDir.z;
    coefficients[3] = -band1_factor * cosineLobeDir.x;

    coefficients[4] = +0.8580855308097834f * band2_factor * cosineLobeDir.x * cosineLobeDir.y;
    coefficients[5] = -0.8580855308097834f * band2_factor * cosineLobeDir.y * cosineLobeDir.z;
    coefficients[6] = +0.2477079561003757f * band2_factor * (3.0f * cosineLobeDir.z * cosineLobeDir.z - 1.0f);
    coefficients[7] = -0.8580855308097834f * band2_factor * cosineLobeDir.x * cosineLobeDir.z;
    coefficients[8] = +0.4290427654048917f * band2_factor *
                      (cosineLobeDir.x * cosineLobeDir.x - cosineLobeDir.y * cosineLobeDir.y);
}

// As shGetCoefficientsClampedCosineCone with a windowing (ringing reduction) factor per band.
public void shGetCoefficientsClampedCosineConeWindow(in float3 cosineLobeDir, in float coneThetaMax,
                                                     in float window, out float coefficients[9])
{
    // cosineLobeDir is normalized
    // coneThetaMax is <= pi
    // window is >= 0 and small in practice
    float sin_theta_max;
    float cos_theta_max;
    sincos(coneThetaMax, sin_theta_max, cos_theta_max);
    float sin_theta_max2 = sin_theta_max * sin_theta_max;
    float sin_theta_max3 = sin_theta_max2 * sin_theta_max;
    float cos_theta_max2 = cos_theta_max * cos_theta_max;
    float cos_theta_max3 = cos_theta_max2 * cos_theta_max;

    coefficients[0] = 0.886226925452758f * sin_theta_max2;

    float band1_factor = 1.023326707946489f * (1.0f - cos_theta_max3);
    float window1 = 1.0f / (4.0f * window + 1.0f);
    coefficients[1] = -band1_factor * window1 * cosineLobeDir.y;
    coefficients[2] = +band1_factor * window1 * cosineLobeDir.z;
    coefficients[3] = -band1_factor * window1 * cosineLobeDir.x;

    float band2_factor = (4.0f - 3.0f * sin_theta_max3) * sin_theta_max2;
    float window2 = 1.0f / (36.0f * window + 1.0f);
    coefficients[4] = +0.8580855308097834f * band2_factor * window2 * cosineLobeDir.x * cosineLobeDir.y;
    coefficients[5] = -0.8580855308097834f * band2_factor * window2 * cosineLobeDir.y * cosineLobeDir.z;
    coefficients[6] = +0.2477079561003757f * band2_factor * window2 *
                      (3.0f * cosineLobeDir.z * cosineLobeDir.z - 1.0f);
    coefficients[7] = -0.8580855308097834f * band2_factor * window2 * cosineLobeDir.x * cosineLobeDir.z;
    coefficients[8] = +0.4290427654048917f * band2_factor * window2 *
                      (cosineLobeDir.x * cosineLobeDir.x - cosineLobeDir.y * cosineLobeDir.y);
}
