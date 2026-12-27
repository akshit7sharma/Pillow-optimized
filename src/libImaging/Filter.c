/*
 * The Python Imaging Library
 * $Id$
 *
 * apply convolution kernel to image
 *
 * history:
 * 1995-11-26 fl   Created, supports 3x3 kernels
 * 1995-11-27 fl   Added 5x5 kernels, copy border
 * 1999-07-26 fl   Eliminated a few compiler warnings
 * 2002-06-09 fl   Moved kernel definitions to Python
 * 2002-06-11 fl   Support floating point kernels
 * 2003-09-15 fl   Added ImagingExpand helper
 *
 * Copyright (c) Secret Labs AB 1997-2002.  All rights reserved.
 * Copyright (c) Fredrik Lundh 1995.
 *
 * See the README file for information on usage and redistribution.
 */

/*
 * FIXME: Support RGB and RGBA/CMYK modes as well
 * FIXME: Expand image border (current version leaves border as is)
 * FIXME: Implement image processing gradient filters
 */

#include "Imaging.h"
#include <stdint.h>

#define INT32_MAX_F 2147483647.0F
#define INT32_MIN_F -2147483648.0F

static inline UINT8
clip8(float in) {
    // Branchless clamp to [0, 255].
    in = in < 0.0f ? 0.0f : in;
    in = in > 255.0f ? 255.0f : in;
    return (UINT8)in;
}

static inline int
clip16(float in) {
    // Branchless clamp to [0, 65535].
    in = in < 0.0f ? 0.0f : in;
    in = in > 65535.0f ? 65535.0f : in;
    return (int)in;
}

static inline INT32
clip32(float in) {
    // I mode is signed, so whole INT32 range can be used.
    in = in < INT32_MIN_F ? INT32_MIN : in;

    // Must explicitly return INT32_MAX for the high bound
    // to avoid incorrect overflow to INT_MIN.
    return in >= INT32_MAX_F ? INT32_MAX : (INT32)round(in);
}

Imaging
ImagingExpand(Imaging imIn, int margin) {
    Imaging imOut;
    int x, y;
    ImagingSectionCookie cookie;

    if (margin < 0) {
        return (Imaging)ImagingError_ValueError("bad kernel size");
    }
    // Compute in int64_t via division, not squaring, so the check itself
    // can't overflow or divide by zero for any valid int margin.
    if (margin > 0 && (int64_t)margin > (int64_t)INT_MAX / ((int64_t)margin *
                                                            (int64_t)sizeof(FLOAT32))) {
        return (Imaging)ImagingError_ValueError("filter size too large");
    }

    int xsize = imIn->xsize, ysize = imIn->ysize;
    int out_xsize = xsize + 2 * margin;
    int out_ysize = ysize + 2 * margin;
    if (xsize == 0 || ysize == 0) {
        imOut = ImagingNew(imIn->mode, out_xsize, out_ysize);
        if (!imOut) {
            return NULL;
        }
        ImagingCopyPalette(imOut, imIn);
        return imOut;
    }

    imOut = ImagingNewDirty(imIn->mode, out_xsize, out_ysize);
    if (!imOut) {
        return NULL;
    }

#define EXPAND_LINE(type, yin, yout)                     \
    {                                                    \
        const type *in = (const type *)imIn->image[yin]; \
        type *out = (type *)imOut->image[yout];          \
        for (x = 0; x < margin; x++) {                   \
            out[x] = in[0];                              \
        }                                                \
        for (x = 0; x < xsize; x++) {                    \
            out[x + margin] = in[x];                     \
        }                                                \
        for (x = 0; x < margin; x++) {                   \
            out[margin + xsize + x] = in[xsize - 1];     \
        }                                                \
    }

#define EXPAND(type)                                          \
    {                                                         \
        for (y = 0; y < margin; y++) {                        \
            EXPAND_LINE(type, 0, y);                          \
        }                                                     \
        for (y = 0; y < ysize; y++) {                         \
            EXPAND_LINE(type, y, y + margin);                 \
        }                                                     \
        for (y = 0; y < margin; y++) {                        \
            EXPAND_LINE(type, ysize - 1, margin + ysize + y); \
        }                                                     \
    }

    ImagingSectionEnter(&cookie);
    MUTEX_LOCK(&imIn->mutex);

    if (imIn->type == IMAGING_TYPE_I16) {
        EXPAND(UINT16);
    } else if (imIn->image8) {
        EXPAND(UINT8);
    } else {
        EXPAND(INT32);
    }
    MUTEX_UNLOCK(&imIn->mutex);
    ImagingSectionLeave(&cookie);

    ImagingCopyPalette(imOut, imIn);

    return imOut;
}

float
kernel_i16(int size, UINT8 *in0, int x, const float *kernel, int bigendian) {
    int i;
    float result = 0;
    int half_size = (size - 1) / 2;
    for (i = 0; i < size; i++) {
        int x1 = x + i - half_size;
        result += (float)(in0[x1 * 2 + (bigendian ? 1 : 0)] +
                          (in0[x1 * 2 + (bigendian ? 0 : 1)] << 8)) *
                  kernel[i];
    }
    return result;
}

/**
 * Convolve `im` with a 3x3 kernel, writing the result to imOut.
 *
 * Contract: imOut and im *MUST* be distinct images.
 */
static void
ImagingFilter3x3(Imaging imOut, Imaging im, const float *kernel, float offset) {
#define KERNEL1x3(in0, x, kernel, d)                                     \
    ((float)(in0[x - d]) * (kernel)[0] + (float)(in0[x]) * (kernel)[1] + \
     (float)(in0[x + d]) * (kernel)[2])

    int x = 0, y = 0;
    // restrict safety: assert im and imOut to be separate,
    // so we can safely `restrict` the copy pointers below
    assert(im->image != imOut->image);
    // Hoist for loop optimization.
    int xsize = im->xsize, ysize = im->ysize;

    memcpy(imOut->image[0], im->image[0], im->linesize);
    if (im->bands == 1) {
        if (im->type == IMAGING_TYPE_INT32) {
            for (y = 1; y < ysize - 1; y++) {
                INT32 *restrict in_1 = (INT32 *)im->image[y - 1];
                INT32 *restrict in0 = (INT32 *)im->image[y];
                INT32 *restrict in1 = (INT32 *)im->image[y + 1];
                INT32 *restrict out = (INT32 *)imOut->image[y];

                out[0] = in0[0];
                for (x = 1; x < xsize - 1; x++) {
                    float ss = offset;
                    ss += KERNEL1x3(in1, x, &kernel[0], 1);
                    ss += KERNEL1x3(in0, x, &kernel[3], 1);
                    ss += KERNEL1x3(in_1, x, &kernel[6], 1);
                    out[x] = clip32(ss);
                }
                out[x] = in0[x];
            }
        } else if (im->type == IMAGING_TYPE_I16) {
            // Add one time for rounding
            offset += 0.5;
            int bigendian = isImageI16BigEndian(im);
            for (y = 1; y < ysize - 1; y++) {
                UINT8 *restrict in_1 = (UINT8 *)im->image[y - 1];
                UINT8 *restrict in0 = (UINT8 *)im->image[y];
                UINT8 *restrict in1 = (UINT8 *)im->image[y + 1];
                UINT8 *restrict out = (UINT8 *)imOut->image[y];

                out[0] = in0[0];
                out[1] = in0[1];
                for (x = 1; x < xsize - 1; x++) {
                    float ss = offset;
                    ss += kernel_i16(3, in1, x, &kernel[0], bigendian);
                    ss += kernel_i16(3, in0, x, &kernel[3], bigendian);
                    ss += kernel_i16(3, in_1, x, &kernel[6], bigendian);
                    // NOT rounding here because `offset` already has a +0.5 bias.
                    int ss_int = clip16(ss);
                    out[x * 2 + (bigendian ? 1 : 0)] = (UINT8)(ss_int & 0xff);
                    out[x * 2 + (bigendian ? 0 : 1)] = (UINT8)(ss_int >> 8);
                }
                out[x * 2] = in0[x * 2];
                out[x * 2 + 1] = in0[x * 2 + 1];
            }
        } else {
            // Add one time for rounding
            offset += 0.5;
            for (y = 1; y < ysize - 1; y++) {
                UINT8 *restrict in_1 = (UINT8 *)im->image[y - 1];
                UINT8 *restrict in0 = (UINT8 *)im->image[y];
                UINT8 *restrict in1 = (UINT8 *)im->image[y + 1];
                UINT8 *restrict out = (UINT8 *)imOut->image[y];

                out[0] = in0[0];
                for (x = 1; x < xsize - 1; x++) {
                    float ss = offset;
                    ss += KERNEL1x3(in1, x, &kernel[0], 1);
                    ss += KERNEL1x3(in0, x, &kernel[3], 1);
                    ss += KERNEL1x3(in_1, x, &kernel[6], 1);
                    out[x] = clip8(ss);
                }
                out[x] = in0[x];
            }
        }
    } else {
        // Add one time for rounding
        offset += 0.5;
        for (y = 1; y < ysize - 1; y++) {
            UINT8 *restrict in_1 = (UINT8 *)im->image[y - 1];
            UINT8 *restrict in0 = (UINT8 *)im->image[y];
            UINT8 *restrict in1 = (UINT8 *)im->image[y + 1];
            UINT8 *restrict out = (UINT8 *)imOut->image[y];

            memcpy(out, in0, sizeof(UINT32));
            if (im->bands == 2) {
                for (x = 1; x < xsize - 1; x++) {
                    float ss0 = offset;
                    float ss3 = offset;
                    UINT32 v;
                    ss0 += KERNEL1x3(in1, x * 4 + 0, &kernel[0], 4);
                    ss3 += KERNEL1x3(in1, x * 4 + 3, &kernel[0], 4);
                    ss0 += KERNEL1x3(in0, x * 4 + 0, &kernel[3], 4);
                    ss3 += KERNEL1x3(in0, x * 4 + 3, &kernel[3], 4);
                    ss0 += KERNEL1x3(in_1, x * 4 + 0, &kernel[6], 4);
                    ss3 += KERNEL1x3(in_1, x * 4 + 3, &kernel[6], 4);
                    v = MAKE_UINT32(clip8(ss0), 0, 0, clip8(ss3));
                    memcpy(out + x * sizeof(v), &v, sizeof(v));
                }
            } else if (im->bands == 3) {
                for (x = 1; x < xsize - 1; x++) {
                    float ss0 = offset;
                    float ss1 = offset;
                    float ss2 = offset;
                    UINT32 v;
                    ss0 += KERNEL1x3(in1, x * 4 + 0, &kernel[0], 4);
                    ss1 += KERNEL1x3(in1, x * 4 + 1, &kernel[0], 4);
                    ss2 += KERNEL1x3(in1, x * 4 + 2, &kernel[0], 4);
                    ss0 += KERNEL1x3(in0, x * 4 + 0, &kernel[3], 4);
                    ss1 += KERNEL1x3(in0, x * 4 + 1, &kernel[3], 4);
                    ss2 += KERNEL1x3(in0, x * 4 + 2, &kernel[3], 4);
                    ss0 += KERNEL1x3(in_1, x * 4 + 0, &kernel[6], 4);
                    ss1 += KERNEL1x3(in_1, x * 4 + 1, &kernel[6], 4);
                    ss2 += KERNEL1x3(in_1, x * 4 + 2, &kernel[6], 4);
                    v = MAKE_UINT32(clip8(ss0), clip8(ss1), clip8(ss2), 0);
                    memcpy(out + x * sizeof(v), &v, sizeof(v));
                }
            } else if (im->bands == 4) {
                for (x = 1; x < xsize - 1; x++) {
                    float ss0 = offset;
                    float ss1 = offset;
                    float ss2 = offset;
                    float ss3 = offset;
                    UINT32 v;
                    ss0 += KERNEL1x3(in1, x * 4 + 0, &kernel[0], 4);
                    ss1 += KERNEL1x3(in1, x * 4 + 1, &kernel[0], 4);
                    ss2 += KERNEL1x3(in1, x * 4 + 2, &kernel[0], 4);
                    ss3 += KERNEL1x3(in1, x * 4 + 3, &kernel[0], 4);
                    ss0 += KERNEL1x3(in0, x * 4 + 0, &kernel[3], 4);
                    ss1 += KERNEL1x3(in0, x * 4 + 1, &kernel[3], 4);
                    ss2 += KERNEL1x3(in0, x * 4 + 2, &kernel[3], 4);
                    ss3 += KERNEL1x3(in0, x * 4 + 3, &kernel[3], 4);
                    ss0 += KERNEL1x3(in_1, x * 4 + 0, &kernel[6], 4);
                    ss1 += KERNEL1x3(in_1, x * 4 + 1, &kernel[6], 4);
                    ss2 += KERNEL1x3(in_1, x * 4 + 2, &kernel[6], 4);
                    ss3 += KERNEL1x3(in_1, x * 4 + 3, &kernel[6], 4);
                    v = MAKE_UINT32(clip8(ss0), clip8(ss1), clip8(ss2), clip8(ss3));
                    memcpy(out + x * sizeof(v), &v, sizeof(v));
                }
            }
            memcpy(out + x * sizeof(UINT32), in0 + x * sizeof(UINT32), sizeof(UINT32));
        }
    }
    memcpy(imOut->image[y], im->image[y], im->linesize);
}

/**
 * Convolve `im` with a 5x5 kernel, writing the result to imOut.
 *
 * Contract: imOut and im *MUST* be distinct images.
 */
static void
ImagingFilter5x5(Imaging imOut, Imaging im, const float *kernel, float offset) {
#define KERNEL1x5(in0, x, kernel, d)                                             \
    ((float)(in0[x - d - d]) * (kernel)[0] + (float)(in0[x - d]) * (kernel)[1] + \
     (float)(in0[x]) * (kernel)[2] + (float)(in0[x + d]) * (kernel)[3] +         \
     (float)(in0[x + d + d]) * (kernel)[4])

    int x = 0, y = 0;

    // restrict safety: assert im and imOut to be separate,
    // so we can safely `restrict` the copy pointers below
    assert(im->image != imOut->image);
    // Hoist for loop optimization.
    int xsize = im->xsize, ysize = im->ysize;

    memcpy(imOut->image[0], im->image[0], im->linesize);
    memcpy(imOut->image[1], im->image[1], im->linesize);
    if (im->bands == 1) {
        if (im->type == IMAGING_TYPE_INT32) {
            for (y = 2; y < ysize - 2; y++) {
                INT32 *restrict in_2 = (INT32 *)im->image[y - 2];
                INT32 *restrict in_1 = (INT32 *)im->image[y - 1];
                INT32 *restrict in0 = (INT32 *)im->image[y];
                INT32 *restrict in1 = (INT32 *)im->image[y + 1];
                INT32 *restrict in2 = (INT32 *)im->image[y + 2];
                INT32 *restrict out = (INT32 *)imOut->image[y];

                out[0] = in0[0];
                out[1] = in0[1];
                for (x = 2; x < xsize - 2; x++) {
                    float ss = offset;
                    ss += KERNEL1x5(in2, x, &kernel[0], 1);
                    ss += KERNEL1x5(in1, x, &kernel[5], 1);
                    ss += KERNEL1x5(in0, x, &kernel[10], 1);
                    ss += KERNEL1x5(in_1, x, &kernel[15], 1);
                    ss += KERNEL1x5(in_2, x, &kernel[20], 1);
                    out[x] = clip32(ss);
                }
                out[x + 0] = in0[x + 0];
                out[x + 1] = in0[x + 1];
            }
        } else if (im->type == IMAGING_TYPE_I16) {
            // Add one time for rounding
            offset += 0.5;
            int bigendian = isImageI16BigEndian(im);
            for (y = 2; y < ysize - 2; y++) {
                UINT8 *restrict in_2 = (UINT8 *)im->image[y - 2];
                UINT8 *restrict in_1 = (UINT8 *)im->image[y - 1];
                UINT8 *restrict in0 = (UINT8 *)im->image[y];
                UINT8 *restrict in1 = (UINT8 *)im->image[y + 1];
                UINT8 *restrict in2 = (UINT8 *)im->image[y + 2];
                UINT8 *restrict out = (UINT8 *)imOut->image[y];

                out[0] = in0[0];
                out[1] = in0[1];
                out[2] = in0[2];
                out[3] = in0[3];
                for (x = 2; x < xsize - 2; x++) {
                    float ss = offset;
                    ss += kernel_i16(5, in2, x, &kernel[0], bigendian);
                    ss += kernel_i16(5, in1, x, &kernel[5], bigendian);
                    ss += kernel_i16(5, in0, x, &kernel[10], bigendian);
                    ss += kernel_i16(5, in_1, x, &kernel[15], bigendian);
                    ss += kernel_i16(5, in_2, x, &kernel[20], bigendian);
                    // NOT rounding here because `offset` already has a +0.5 bias.
                    int ss_int = clip16(ss);
                    out[x * 2 + (bigendian ? 1 : 0)] = (UINT8)(ss_int & 0xff);
                    out[x * 2 + (bigendian ? 0 : 1)] = (UINT8)(ss_int >> 8);
                }
                out[x * 2 + 0] = in0[x * 2 + 0];
                out[x * 2 + 1] = in0[x * 2 + 1];
                out[x * 2 + 2] = in0[x * 2 + 2];
                out[x * 2 + 3] = in0[x * 2 + 3];
            }
        } else {
            // Add one time for rounding
            offset += 0.5;
            for (y = 2; y < ysize - 2; y++) {
                UINT8 *restrict in_2 = (UINT8 *)im->image[y - 2];
                UINT8 *restrict in_1 = (UINT8 *)im->image[y - 1];
                UINT8 *restrict in0 = (UINT8 *)im->image[y];
                UINT8 *restrict in1 = (UINT8 *)im->image[y + 1];
                UINT8 *restrict in2 = (UINT8 *)im->image[y + 2];
                UINT8 *restrict out = (UINT8 *)imOut->image[y];

                out[0] = in0[0];
                out[1] = in0[1];
                for (x = 2; x < xsize - 2; x++) {
                    float ss = offset;
                    ss += KERNEL1x5(in2, x, &kernel[0], 1);
                    ss += KERNEL1x5(in1, x, &kernel[5], 1);
                    ss += KERNEL1x5(in0, x, &kernel[10], 1);
                    ss += KERNEL1x5(in_1, x, &kernel[15], 1);
                    ss += KERNEL1x5(in_2, x, &kernel[20], 1);
                    out[x] = clip8(ss);
                }
                out[x + 0] = in0[x + 0];
                out[x + 1] = in0[x + 1];
            }
        }
    } else {
        // Add one time for rounding
        offset += 0.5;
        for (y = 2; y < ysize - 2; y++) {
            UINT8 *restrict in_2 = (UINT8 *)im->image[y - 2];
            UINT8 *restrict in_1 = (UINT8 *)im->image[y - 1];
            UINT8 *restrict in0 = (UINT8 *)im->image[y];
            UINT8 *restrict in1 = (UINT8 *)im->image[y + 1];
            UINT8 *restrict in2 = (UINT8 *)im->image[y + 2];
            UINT8 *restrict out = (UINT8 *)imOut->image[y];

            memcpy(out, in0, sizeof(UINT32) * 2);
            if (im->bands == 2) {
                for (x = 2; x < xsize - 2; x++) {
                    float ss0 = offset;
                    float ss3 = offset;
                    UINT32 v;
                    ss0 += KERNEL1x5(in2, x * 4 + 0, &kernel[0], 4);
                    ss3 += KERNEL1x5(in2, x * 4 + 3, &kernel[0], 4);
                    ss0 += KERNEL1x5(in1, x * 4 + 0, &kernel[5], 4);
                    ss3 += KERNEL1x5(in1, x * 4 + 3, &kernel[5], 4);
                    ss0 += KERNEL1x5(in0, x * 4 + 0, &kernel[10], 4);
                    ss3 += KERNEL1x5(in0, x * 4 + 3, &kernel[10], 4);
                    ss0 += KERNEL1x5(in_1, x * 4 + 0, &kernel[15], 4);
                    ss3 += KERNEL1x5(in_1, x * 4 + 3, &kernel[15], 4);
                    ss0 += KERNEL1x5(in_2, x * 4 + 0, &kernel[20], 4);
                    ss3 += KERNEL1x5(in_2, x * 4 + 3, &kernel[20], 4);
                    v = MAKE_UINT32(clip8(ss0), 0, 0, clip8(ss3));
                    memcpy(out + x * sizeof(v), &v, sizeof(v));
                }
            } else if (im->bands == 3) {
                for (x = 2; x < xsize - 2; x++) {
                    float ss0 = offset;
                    float ss1 = offset;
                    float ss2 = offset;
                    UINT32 v;
                    ss0 += KERNEL1x5(in2, x * 4 + 0, &kernel[0], 4);
                    ss1 += KERNEL1x5(in2, x * 4 + 1, &kernel[0], 4);
                    ss2 += KERNEL1x5(in2, x * 4 + 2, &kernel[0], 4);
                    ss0 += KERNEL1x5(in1, x * 4 + 0, &kernel[5], 4);
                    ss1 += KERNEL1x5(in1, x * 4 + 1, &kernel[5], 4);
                    ss2 += KERNEL1x5(in1, x * 4 + 2, &kernel[5], 4);
                    ss0 += KERNEL1x5(in0, x * 4 + 0, &kernel[10], 4);
                    ss1 += KERNEL1x5(in0, x * 4 + 1, &kernel[10], 4);
                    ss2 += KERNEL1x5(in0, x * 4 + 2, &kernel[10], 4);
                    ss0 += KERNEL1x5(in_1, x * 4 + 0, &kernel[15], 4);
                    ss1 += KERNEL1x5(in_1, x * 4 + 1, &kernel[15], 4);
                    ss2 += KERNEL1x5(in_1, x * 4 + 2, &kernel[15], 4);
                    ss0 += KERNEL1x5(in_2, x * 4 + 0, &kernel[20], 4);
                    ss1 += KERNEL1x5(in_2, x * 4 + 1, &kernel[20], 4);
                    ss2 += KERNEL1x5(in_2, x * 4 + 2, &kernel[20], 4);
                    v = MAKE_UINT32(clip8(ss0), clip8(ss1), clip8(ss2), 0);
                    memcpy(out + x * sizeof(v), &v, sizeof(v));
                }
            } else if (im->bands == 4) {
                for (x = 2; x < xsize - 2; x++) {
                    float ss0 = offset;
                    float ss1 = offset;
                    float ss2 = offset;
                    float ss3 = offset;
                    UINT32 v;
                    ss0 += KERNEL1x5(in2, x * 4 + 0, &kernel[0], 4);
                    ss1 += KERNEL1x5(in2, x * 4 + 1, &kernel[0], 4);
                    ss2 += KERNEL1x5(in2, x * 4 + 2, &kernel[0], 4);
                    ss3 += KERNEL1x5(in2, x * 4 + 3, &kernel[0], 4);
                    ss0 += KERNEL1x5(in1, x * 4 + 0, &kernel[5], 4);
                    ss1 += KERNEL1x5(in1, x * 4 + 1, &kernel[5], 4);
                    ss2 += KERNEL1x5(in1, x * 4 + 2, &kernel[5], 4);
                    ss3 += KERNEL1x5(in1, x * 4 + 3, &kernel[5], 4);
                    ss0 += KERNEL1x5(in0, x * 4 + 0, &kernel[10], 4);
                    ss1 += KERNEL1x5(in0, x * 4 + 1, &kernel[10], 4);
                    ss2 += KERNEL1x5(in0, x * 4 + 2, &kernel[10], 4);
                    ss3 += KERNEL1x5(in0, x * 4 + 3, &kernel[10], 4);
                    ss0 += KERNEL1x5(in_1, x * 4 + 0, &kernel[15], 4);
                    ss1 += KERNEL1x5(in_1, x * 4 + 1, &kernel[15], 4);
                    ss2 += KERNEL1x5(in_1, x * 4 + 2, &kernel[15], 4);
                    ss3 += KERNEL1x5(in_1, x * 4 + 3, &kernel[15], 4);
                    ss0 += KERNEL1x5(in_2, x * 4 + 0, &kernel[20], 4);
                    ss1 += KERNEL1x5(in_2, x * 4 + 1, &kernel[20], 4);
                    ss2 += KERNEL1x5(in_2, x * 4 + 2, &kernel[20], 4);
                    ss3 += KERNEL1x5(in_2, x * 4 + 3, &kernel[20], 4);
                    v = MAKE_UINT32(clip8(ss0), clip8(ss1), clip8(ss2), clip8(ss3));
                    memcpy(out + x * sizeof(v), &v, sizeof(v));
                }
            }
            memcpy(
                out + x * sizeof(UINT32), in0 + x * sizeof(UINT32), sizeof(UINT32) * 2
            );
        }
    }
    memcpy(imOut->image[y], im->image[y], im->linesize);
    memcpy(imOut->image[y + 1], im->image[y + 1], im->linesize);
}

/*
 * Fast path for 8-bit images (L, 1, LA, RGB, RGBA, RGBX, CMYK, ...).
 *
 * ImagingFilter3x3/5x5 convert every source byte to float once per kernel
 * tap, i.e. 9 or 25 times. Here each source row is converted once into a
 * small ring of float rows, and the kernel runs on those. Every output
 * value is computed with exactly the same products, in the same summation
 * order, with the same rounding and clipping as in ImagingFilter3x3/5x5, so
 * the result is bit-identical; only the repeated conversions are gone. The
 * multi-band loop runs over the four byte lanes of a pixel so compilers can
 * vectorize it. Unused lanes are loaded as 0.0 and never written.
 *
 * Returns 0 (and leaves imOut untouched) if the row buffer cannot be
 * allocated; the caller then uses the byte-wise implementation.
 */
static void
filter_load_row(float *restrict dst, const UINT8 *restrict src, int xsize, int bands) {
    int x;
    if (bands == 1) {
        for (x = 0; x < xsize; x++) {
            dst[x] = (float)src[x];
        }
    } else if (bands == 2) {
        for (x = 0; x < xsize; x++) {
            dst[x * 4 + 0] = (float)src[x * 4 + 0];
            dst[x * 4 + 1] = 0.0f;
            dst[x * 4 + 2] = 0.0f;
            dst[x * 4 + 3] = (float)src[x * 4 + 3];
        }
    } else if (bands == 3) {
        for (x = 0; x < xsize; x++) {
            dst[x * 4 + 0] = (float)src[x * 4 + 0];
            dst[x * 4 + 1] = (float)src[x * 4 + 1];
            dst[x * 4 + 2] = (float)src[x * 4 + 2];
            dst[x * 4 + 3] = 0.0f;
        }
    } else {
        for (x = 0; x < xsize * 4; x++) {
            dst[x] = (float)src[x];
        }
    }
}

static inline UINT32
filter_pack(const float ss[4], int bands) {
    if (bands == 2) {
        return MAKE_UINT32(clip8(ss[0]), 0, 0, clip8(ss[3]));
    }
    if (bands == 3) {
        return MAKE_UINT32(clip8(ss[0]), clip8(ss[1]), clip8(ss[2]), 0);
    }
    return MAKE_UINT32(clip8(ss[0]), clip8(ss[1]), clip8(ss[2]), clip8(ss[3]));
}

/* ss[c] = offset + rowsums, for the lanes a band count uses (c is the lane
   index visible to EXPR). Written out per lane so no unused lane is
   computed and every lane is plain scalar code, as in the 3x3/5x5 loops. */
#define FILTER_LANE(ss, c, EXPR) \
    {                            \
        float s = offset;        \
        s += EXPR;               \
        ss[c] = s;               \
    }
#define FILTER_LANES(ss, c, EXPR)         \
    {                                     \
        if (bands == 2) {                 \
            c = 0;                        \
            FILTER_LANE(ss, c, EXPR);     \
            c = 3;                        \
            FILTER_LANE(ss, c, EXPR);     \
        } else {                          \
            c = 0;                        \
            FILTER_LANE(ss, c, EXPR);     \
            c = 1;                        \
            FILTER_LANE(ss, c, EXPR);     \
            c = 2;                        \
            FILTER_LANE(ss, c, EXPR);     \
            if (bands == 4) {             \
                c = 3;                    \
                FILTER_LANE(ss, c, EXPR); \
            }                             \
        }                                 \
    }

static int
ImagingFilter8bit(
    Imaging imOut, Imaging im, const float *kernel, float offset, int ksize
) {
    int x, y, c;
    int xsize = im->xsize, ysize = im->ysize;
    int bands = im->bands;
    int half = ksize / 2;
    int rowlen = bands == 1 ? xsize : xsize * 4;
    float *rows[5];
    float *buf;
    float k[25];

    assert(im->image != imOut->image);
    assert(ksize == 3 || ksize == 5);

    buf = malloc(sizeof(float) * (size_t)rowlen * ksize);
    if (!buf) {
        return 0;
    }
    for (y = 0; y < ksize; y++) {
        rows[y] = buf + (size_t)y * rowlen;
    }
    memcpy(k, kernel, sizeof(float) * ksize * ksize);

    // Add one time for rounding
    offset += 0.5;

    for (y = 0; y < half; y++) {
        memcpy(imOut->image[y], im->image[y], im->linesize);
    }
    for (y = 0; y < ksize - 1; y++) {
        filter_load_row(rows[y % ksize], (UINT8 *)im->image[y], xsize, bands);
    }
    for (y = half; y < ysize - half; y++) {
        UINT8 *restrict in0 = (UINT8 *)im->image[y];
        UINT8 *restrict out = (UINT8 *)imOut->image[y];
        filter_load_row(
            rows[(y + half) % ksize], (UINT8 *)im->image[y + half], xsize, bands
        );
        if (ksize == 3) {
            const float *restrict r_1 = rows[(y - 1) % 3];
            const float *restrict r0 = rows[y % 3];
            const float *restrict r1 = rows[(y + 1) % 3];
            if (bands == 1) {
                out[0] = in0[0];
                for (x = 1; x < xsize - 1; x++) {
                    float ss = offset;
                    ss += KERNEL1x3(r1, x, &k[0], 1);
                    ss += KERNEL1x3(r0, x, &k[3], 1);
                    ss += KERNEL1x3(r_1, x, &k[6], 1);
                    out[x] = clip8(ss);
                }
                out[x] = in0[x];
            } else {
                memcpy(out, in0, sizeof(UINT32));
                for (x = 1; x < xsize - 1; x++) {
                    float ss[4];
                    UINT32 v;
                    FILTER_LANES(ss, c, KERNEL1x3(r1, x * 4 + c, &k[0], 4);
                                 s += KERNEL1x3(r0, x * 4 + c, &k[3], 4);
                                 s += KERNEL1x3(r_1, x * 4 + c, &k[6], 4));
                    v = filter_pack(ss, bands);
                    memcpy(out + x * sizeof(v), &v, sizeof(v));
                }
                memcpy(
                    out + x * sizeof(UINT32), in0 + x * sizeof(UINT32), sizeof(UINT32)
                );
            }
        } else {
            const float *restrict r_2 = rows[(y - 2) % 5];
            const float *restrict r_1 = rows[(y - 1) % 5];
            const float *restrict r0 = rows[y % 5];
            const float *restrict r1 = rows[(y + 1) % 5];
            const float *restrict r2 = rows[(y + 2) % 5];
            if (bands == 1) {
                out[0] = in0[0];
                out[1] = in0[1];
                for (x = 2; x < xsize - 2; x++) {
                    float ss = offset;
                    ss += KERNEL1x5(r2, x, &k[0], 1);
                    ss += KERNEL1x5(r1, x, &k[5], 1);
                    ss += KERNEL1x5(r0, x, &k[10], 1);
                    ss += KERNEL1x5(r_1, x, &k[15], 1);
                    ss += KERNEL1x5(r_2, x, &k[20], 1);
                    out[x] = clip8(ss);
                }
                out[x + 0] = in0[x + 0];
                out[x + 1] = in0[x + 1];
            } else {
                memcpy(out, in0, sizeof(UINT32) * 2);
                for (x = 2; x < xsize - 2; x++) {
                    float ss[4];
                    UINT32 v;
                    FILTER_LANES(ss, c, KERNEL1x5(r2, x * 4 + c, &k[0], 4);
                                 s += KERNEL1x5(r1, x * 4 + c, &k[5], 4);
                                 s += KERNEL1x5(r0, x * 4 + c, &k[10], 4);
                                 s += KERNEL1x5(r_1, x * 4 + c, &k[15], 4);
                                 s += KERNEL1x5(r_2, x * 4 + c, &k[20], 4));
                    v = filter_pack(ss, bands);
                    memcpy(out + x * sizeof(v), &v, sizeof(v));
                }
                memcpy(
                    out + x * sizeof(UINT32),
                    in0 + x * sizeof(UINT32),
                    sizeof(UINT32) * 2
                );
            }
        }
    }
    for (; y < ysize; y++) {
        memcpy(imOut->image[y], im->image[y], im->linesize);
    }
    free(buf);
    return 1;
}

Imaging
ImagingFilter(Imaging im, int xsize, int ysize, const FLOAT32 *kernel, FLOAT32 offset) {
    Imaging imOut;
    ImagingSectionCookie cookie;

    if (im->type == IMAGING_TYPE_FLOAT32) {
        return (Imaging)ImagingError_ModeError("mode F not supported");
    }

    if (im->xsize < xsize || im->ysize < ysize) {
        return ImagingCopy(im);
    }

    if ((xsize != 3 && xsize != 5) || xsize != ysize) {
        return (Imaging)ImagingError_ValueError("bad kernel size");
    }

    imOut = ImagingNewDirty(im->mode, im->xsize, im->ysize);
    if (!imOut) {
        return NULL;
    }

    ImagingSectionEnter(&cookie);
    MUTEX_LOCK(&im->mutex);

    if (im->type == IMAGING_TYPE_UINT8 &&
        ImagingFilter8bit(imOut, im, kernel, offset, xsize)) {
        /* done: 8-bit fast path */
    } else if (xsize == 3) {
        /* 3x3 kernel. */
        ImagingFilter3x3(imOut, im, kernel, offset);
    } else {
        /* 5x5 kernel. */
        ImagingFilter5x5(imOut, im, kernel, offset);
    }
    MUTEX_UNLOCK(&im->mutex);
    ImagingSectionLeave(&cookie);
    return imOut;
}
