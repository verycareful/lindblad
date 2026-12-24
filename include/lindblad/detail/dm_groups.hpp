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
// GroupProduct - a small matrix applied to groups of entries, in place
// =============================================================================
// Every pass of dm_kernels.hpp is one operation. A GROUP is N entries of ρ,
// member s at p[off[s]], and the pass replaces it by M times itself:
//
//   ket      N = 2^k, off[s] = sub_off[s] * dim            (k target qubits)
//   bra      N = 2^k, off[s] = sub_off[s], M = conj(U)
//   channel  N = 4^k, off[r * 2^k + c] = sub_off[r] * dim + sub_off[c]
//
// Groups are taken kEntries at a time, one Lane8 per member holding re, im, re,
// im, .. of one entry from each group. Where the groups start on consecutive
// entries (every ket pass, and the others with no target below qubit 2) a
// member's lanes are one load; elsewhere they are gathered from the four
// groups. A register with fewer groups than that takes them one by one. The way
// a group is taken depends on the pass and never on the team, so neither does
// an entry's value.
//
// The members of a group are held in registers (N up to kDenseMembers) or on
// the stack (up to kStackMembers), so a pass has no buffer on the heap. A team
// waits for its slowest thread, and a buffer read and written beside every
// entry can slow one: with the buffers on each thread's heap, one thread in
// twelve reloaded them from its L2 cache for the life of some processes, by
// where they happened to lie, and an 8-qubit run took 1.4 to 1.9 ms in those
// and 1.2 in the others.
//
// The product is Σ_c M[r][c] x[c] = Σ_c re(M) x + i Σ_c im(M) x. In lanes the
// second sum is taken over x with re and im exchanged and joins the first with
// the sign of its re lanes turned.

#include "lindblad/detail/sv_lanes.hpp"
#include "lindblad/types.hpp"

#include <cstddef>
#include <cstring>
#include <utility>
#include <vector>

namespace lindblad {
namespace detail {

// Entries of ρ one Lane8 holds.
inline constexpr std::size_t kEntries = kLanes / 2;

// The most members multiplied as a full matrix in registers, and the most held
// on the stack: a three-qubit channel's 64.
inline constexpr std::size_t kDenseMembers = 4;
inline constexpr std::size_t kStackMembers = 64;

inline void load_entries(const Complex128* p, Lane8& x) { std::memcpy(&x, p, sizeof x); }
inline void store_entries(Complex128* p, const Lane8& x) { std::memcpy(static_cast<void*>(p), &x, sizeof x); }

// y = x with the re and im of each entry exchanged.
inline void swap_parts(const Lane8& x, Lane8& y) {
#if defined(__GNUC__) || defined(__clang__)
    y = __builtin_shufflevector(x, x, 1, 0, 3, 2, 5, 4, 7, 6);
#else
    for (std::size_t k = 0; k < kLanes; ++k) y.v[k] = x.v[k ^ 1];
#endif
}

// a + i b, where b holds its entries with re and im exchanged.
inline void join_parts(const Lane8& a, const Lane8& b, Lane8& y) {
    constexpr Lane8 sign = {-1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0};
    y = a + sign * b;
}

class GroupProduct {
public:
    // One member of a group during the product, as it is and exchanged.
    struct Member {
        Lane8 x;
        Lane8 swapped;
    };

    // m           = the matrix, row-major, members * members entries
    // off         = each member's offset from the group's first entry
    // conjugated  = applies conj(m)
    GroupProduct(const std::vector<Complex128>& m, std::vector<std::size_t> off, bool conjugated)
        : n_(off.size()), off_(std::move(off)) {
        start_.reserve(n_ + 1);
        for (std::size_t r = 0; r < n_; ++r) {
            start_.push_back(terms_.size());
            for (std::size_t c = 0; c < n_; ++c) {
                const Complex128& e = m[r * n_ + c];
                const double im = conjugated ? -e.imag : e.imag;
                if (dense()) {
                    re_[r * n_ + c] = e.real;
                    im_[r * n_ + c] = im;
                }
                if (e.real != 0.0 || e.imag != 0.0) terms_.push_back({c, e.real, im});
            }
        }
        start_.push_back(terms_.size());
    }

    std::size_t members() const noexcept { return n_; }

    // The Members a thread needs room for besides the stack: 0 up to kStackMembers.
    std::size_t scratch_members() const noexcept { return n_ <= kStackMembers ? 0 : n_; }

    // The `len` groups on consecutive entries from p on, len a multiple of
    // kEntries. scratch = scratch_members() Members, or null.
    void apply_run(Complex128* p, std::size_t len, Member* scratch) const {
        for (std::size_t j = 0; j < len; j += kEntries) apply_lanes(Consecutive{p + j}, scratch);
    }

    // The `count` groups at p + at[0], p + at[1], ..: gathered when there are
    // kEntries of them, else one by one.
    void apply_scattered(Complex128* p, const std::size_t* at, std::size_t count,
                         Member* scratch) const {
        if (count == kEntries) {
            apply_lanes(Gathered{p, at}, scratch);
        } else {
            for (std::size_t j = 0; j < count; ++j) apply_one(p + at[j], scratch);
        }
    }

private:
    struct Term {
        std::size_t c;
        double re, im;
    };

    // Where kEntries groups lie: one member's entries in and out.
    struct Consecutive {
        Complex128* p;
        void load(std::size_t off, Lane8& x) const { load_entries(p + off, x); }
        void store(std::size_t off, const Lane8& x) const { store_entries(p + off, x); }
    };
    struct Gathered {
        Complex128* p;
        const std::size_t* at;
        void load(std::size_t off, Lane8& x) const {
            const Complex128 &a = p[at[0] + off], &b = p[at[1] + off], &c = p[at[2] + off],
                             &d = p[at[3] + off];
            x = Lane8{a.real, a.imag, b.real, b.imag, c.real, c.imag, d.real, d.imag};
        }
        void store(std::size_t off, const Lane8& x) const {
            Complex128 e[kEntries];
            store_entries(e, x);
            for (std::size_t j = 0; j < kEntries; ++j) p[at[j] + off] = e[j];
        }
    };
    static_assert(kEntries == 4, "Gathered names four groups");

    bool dense() const noexcept { return n_ == 2 || n_ == kDenseMembers; }

    template <class Groups>
    void apply_lanes(const Groups& g, Member* scratch) const {
        if (n_ == 2) dense_lanes<2>(g);
        else if (n_ == kDenseMembers) dense_lanes<kDenseMembers>(g);
        else sparse_lanes(g, scratch);
    }

    template <std::size_t N, class Groups>
    void dense_lanes(const Groups& g) const {
        Lane8 x[N], s[N];
        for (std::size_t c = 0; c < N; ++c) {
            g.load(off_[c], x[c]);
            swap_parts(x[c], s[c]);
        }
        for (std::size_t r = 0; r < N; ++r) {
            Lane8 a = re_[r * N] * x[0];
            Lane8 b = im_[r * N] * s[0];
            for (std::size_t c = 1; c < N; ++c) {
                a = a + re_[r * N + c] * x[c];
                b = b + im_[r * N + c] * s[c];
            }
            Lane8 y;
            join_parts(a, b, y);
            g.store(off_[r], y);
        }
    }

    template <class Groups>
    void sparse_lanes(const Groups& g, Member* scratch) const {
        Member on_stack[kStackMembers];
        Member* const v = n_ <= kStackMembers ? on_stack : scratch;
        for (std::size_t c = 0; c < n_; ++c) {
            g.load(off_[c], v[c].x);
            swap_parts(v[c].x, v[c].swapped);
        }
        for (std::size_t r = 0; r < n_; ++r) {
            Lane8 a = {}, b = {};
            for (std::size_t t = start_[r]; t < start_[r + 1]; ++t) {
                a = a + terms_[t].re * v[terms_[t].c].x;
                b = b + terms_[t].im * v[terms_[t].c].swapped;
            }
            Lane8 y;
            join_parts(a, b, y);
            g.store(off_[r], y);
        }
    }

    // One group at p. A Member holds one entry here, in its first bytes.
    void apply_one(Complex128* p, Member* scratch) const {
        Member on_stack[kStackMembers];
        Member* const v = n_ <= kStackMembers ? on_stack : scratch;
        for (std::size_t c = 0; c < n_; ++c) std::memcpy(&v[c].x, p + off_[c], sizeof *p);
        for (std::size_t r = 0; r < n_; ++r) {
            double yr = 0.0, yi = 0.0;
            for (std::size_t t = start_[r]; t < start_[r + 1]; ++t) {
                Complex128 x;
                std::memcpy(static_cast<void*>(&x), &v[terms_[t].c].x, sizeof x);
                yr += terms_[t].re * x.real - terms_[t].im * x.imag;
                yi += terms_[t].re * x.imag + terms_[t].im * x.real;
            }
            p[off_[r]] = Complex128(yr, yi);
        }
    }

    std::size_t n_;
    std::vector<std::size_t> off_;
    double re_[kDenseMembers * kDenseMembers] = {};
    double im_[kDenseMembers * kDenseMembers] = {};
    std::vector<Term> terms_;          // the entries that are not zero, by row
    std::vector<std::size_t> start_;   // row r's terms are [start_[r], start_[r + 1])
};

}  // namespace detail
}  // namespace lindblad
