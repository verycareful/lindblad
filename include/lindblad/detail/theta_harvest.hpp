// Copyright (c) 2026 Sricharan Suresh (github.com/verycareful)
// SPDX-License-Identifier: LicenseRef-Lindblad-2.3
//
// This file is part of the Lindblad Quantum Computing Framework and is
// licensed under the Lindblad Software License Agreement, Version 2.3. The
// full text is in the LICENSE file at the root of the repository. Free for
// non-commercial and academic use; commercial use requires a separate
// Commercial License Agreement with the Author.

#pragma once

// =============================================================================
// theta_harvest - capture real two-site blocks on their way into the SVD
// =============================================================================
//
// A bond split factorises the two-site block formed by contracting a gate into
// its neighbouring tensors. Benchmarking an SVD kernel against matrices that
// are not those blocks measures the wrong thing, and the shapes and spectra a
// simulation actually produces are not obvious from the outside, so this
// records them at the one place they exist.
//
// Compiled in ONLY when LINDBLAD_MPS_THETA_HARVEST is defined, which
// -DLINDBLAD_MPS_THETA_HARVEST=ON sets. In a normal build this header declares
// nothing and src/detail/theta_harvest.cpp is not in the target, so the cost
// and the API surface are both absent rather than merely unused.
//
// What is kept, and why not everything: at a bond cap of 64 a block is 128 by
// 128 complex, roughly 650 KB as hexfloat text, and a saturating run performs
// hundreds of splits. Keeping all of them is tens of megabytes of near
// duplicates. One representative per distinct shape carries the geometry, and
// the histogram carries how often each shape occurred, which together are what
// a kernel benchmark needs.
//
// Output is the format autonne reads, written independently rather than
// through autonne's own header: this has to work in a build that does not link
// autonne at all.
//
//   autonne-hexfloat 1 matrix <name> <rows> <cols> rowmajor
//   <re> <im>        one element per line, %a tokens, row-major order
//
// Safe to call from several threads at once, as shot trajectories do, each
// splitting a chain of its own: one lock covers the counts and the file
// writes. Each shape has one file, and the counts do not depend on the number
// of threads. The block in a file is the first of its shape to reach the
// harvest, so with several shot threads it can differ from run to run.
//
// A program must finish its MPS runs before it exits or returns from main: the
// harvest is destroyed at exit, and a thread still inside a run would reach it.

#ifdef LINDBLAD_MPS_THETA_HARVEST

#include "lindblad/types.hpp"

#include <vector>

namespace lindblad {
namespace detail {

// Offer one two-site block to the harvest. The first block of a given shape to
// arrive is written out; later ones of that shape only advance its count.
// `data` is row-major, rows*cols elements, and is the block as the SVD will
// receive it.
void theta_harvest_offer(const std::vector<Complex128>& data, int rows, int cols);

} // namespace detail
} // namespace lindblad

#endif // LINDBLAD_MPS_THETA_HARVEST
