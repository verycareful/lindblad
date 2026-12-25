// Copyright (c) 2026 Sricharan Suresh (github.com/verycareful)
// SPDX-License-Identifier: LicenseRef-Lindblad-2.3
//
// This file is part of the Lindblad Quantum Computing Framework and is
// licensed under the Lindblad Software License Agreement, Version 2.3. The
// full text is in the LICENSE file at the root of the repository. Free for
// non-commercial and academic use; commercial use requires a separate
// Commercial License Agreement with the Author.

#include "lindblad/detail/team_model.hpp"

#include "lindblad/detail/cell_runoff.hpp"
#include "lindblad/detail/hw_reach.hpp"
#include "lindblad/detail/sv_timing.hpp"
#include "lindblad/detail/threading_model.hpp"

#include <cmath>
#include <limits>
#include <map>
#include <new>
#include <optional>
#include <tuple>
#include <utility>

namespace lindblad {
namespace detail {

namespace {

// Bytes of one amplitude: a double each for the real and imaginary parts.
constexpr std::size_t kBytesPerAmplitude = 16;

// A state larger than this many times every L3 instance together is timed on
// a window of that size: no pass finds its amplitudes in cache either way.
constexpr std::size_t kWindowOverLlc = 2;

// Where the largest window ends when no L3 size is detected, in qubits.
constexpr int kFallbackWindowQubits = 22;

// Rounds and stretch length of one candidate team's timing. A pass over a
// state held in cache is short, so a stretch is filled to kStretchSeconds with
// whole walks over the targets (fastest_walk); over a large state one walk
// lasts longer than that and a stretch is one walk. A stretch of a few hundred
// microseconds ranks a team spread over both L3 domains first by noise at about
// 2^18 amplitudes, where circuits run on it two to three
// times slower than packed into one domain; from 2 ms the ranking follows the
// circuits, and longer stretches pick the same teams at a dearer first run.
constexpr int kRounds = 3;
constexpr double kStretchSeconds = 2e-3;

constexpr const char* kContext = "team model";

// The measured sweep (SvSweep): kSweepGates one-qubit gates, one diagonal gate and one
// dense block of kSweepDenseQubits per call, the mix of a fused circuit (the
// fusion pre-pass builds blocks of up to fusion_max_qubit, 5 by default, and
// leaves gates between them).
constexpr int kSweepGates = 3;
constexpr int kSweepDenseQubits = 3;
static_assert(kSweepGates + 2 == SvSweep::kPasses);

bool whole(const std::vector<double>& v, std::size_t n) { return v.size() == n; }

// The qubits a window may have at most, from the L3 caches together.
int widest_window_qubits(double llc_total_bytes) {
    if (llc_total_bytes <= 0.0) return kFallbackWindowQubits;
    const double want = static_cast<double>(kWindowOverLlc) * llc_total_bytes;
    int m = 1;
    while (static_cast<double>(kBytesPerAmplitude << m) < want) ++m;
    return m;
}

// Whether a state of 2^m amplitudes is larger than every L3 instance together.
bool outgrows_llc(int m) {
    const double llc = static_cast<double>(hw::llc_bytes()) * static_cast<double>(hw::llc_instances());
    return llc > 0.0 && static_cast<double>(kBytesPerAmplitude << m) > llc;
}

}  // namespace

const char* sv_class_name(SvClass cls) noexcept {
    switch (cls) {
        case SvClass::Gate: return "Gate";
        case SvClass::Diagonal: return "Diagonal";
        case SvClass::Dense1: return "Dense1";
        case SvClass::Dense2: return "Dense2";
        case SvClass::Dense3: return "Dense3";
        case SvClass::Dense4: return "Dense4";
        case SvClass::Dense5: return "Dense5";
        case SvClass::Dense6: return "Dense6";
    }
    return "?";
}

// =============================================================================
// SvSweep
// =============================================================================

// The dense block a fused circuit runs: kSweepDenseQubits where the state
// holds one tile of it, else the widest small block the state has.
SvSweep::SvSweep(int m)
    : scratch_(m),
      m_(m),
      tiled_((std::size_t{1} << m) >= (static_cast<std::size_t>(kLanes) << kSweepDenseQubits)),
      k_(tiled_ ? kSweepDenseQubits : std::min(m, 2)),
      walk_(outgrows_llc(m) ? 1u : static_cast<unsigned>((m + kSweepGates - 1) / kSweepGates)),
      matrix_(CalibrationKernels::dft(k_)) {
    CalibrationKernels{scratch_.real_parts, scratch_.imag_parts, m_}.fill();
}

void SvSweep::operator()() {
    const CalibrationKernels kernels{scratch_.real_parts, scratch_.imag_parts, m_};
    const std::size_t dim = kernels.dim();
    const unsigned c = calls++;
    for (int r = 0; r < kSweepGates; ++r)
        kernels.h_at(static_cast<int>((c * kSweepGates + static_cast<unsigned>(r)) % static_cast<unsigned>(m_)));
    if (m_ >= 2) {
        const int lo = static_cast<int>(c % static_cast<unsigned>(m_ - 1));
        const int span = m_ - 1 - lo;
        kernels.cphase_at(lo, lo + 1 +
                                  static_cast<int>((c / static_cast<unsigned>(m_ - 1)) %
                                                   static_cast<unsigned>(span)));
    }
    // From the top qubit down: a walk is about a stride of the block's targets
    // long, so its blocks reach every qubit about once, the top one included,
    // which is the one a team over two L3 domains pays most for.
    std::vector<int> t = moving_targets(k_, m_, c % static_cast<unsigned>(m_));
    for (int& q : t) q = m_ - 1 - q;
    if (tiled_)
        apply_dense(kernels.re, kernels.im, dim, t, matrix_);
    else
        apply_small_dense(kernels.re, kernels.im, dim, t, matrix_);
}

// =============================================================================
// TeamTable
// =============================================================================

TeamTable::TeamTable(ThreadingCosts costs, int limit, bool placed)
    : costs_(std::move(costs)),
      pinned_(!costs_.unset()),
      limit_(limit),
      placed_(placed),
      cells_(new std::atomic<std::int16_t>[static_cast<std::size_t>(kSvClasses) * kWeightSlots * kAmplitudeBuckets]) {
    llc_bytes_ = static_cast<double>(hw::llc_bytes());
    llc_instances_ = hw::llc_instances();
    threads_per_llc_ = hw::threads_per_llc();
    const std::size_t cells = static_cast<std::size_t>(kSvClasses) * kWeightSlots * kAmplitudeBuckets;
    for (std::size_t i = 0; i < cells; ++i) cells_[i].store(kCellUnknown, std::memory_order_relaxed);
}

std::shared_ptr<TeamTable> TeamTable::measured(bool placed) {
    using Key = std::tuple<std::size_t, std::vector<bool>, bool>;
    static std::mutex mutex;
    static std::map<Key, std::shared_ptr<TeamTable>> tables;
    Key key;
    std::get<0>(key) = hw::available_threads();
    team_processors(std::get<1>(key));
    std::get<2>(key) = placed;
    std::lock_guard<std::mutex> lock(mutex);
    std::shared_ptr<TeamTable>& slot = tables[key];
    if (!slot)
        slot = std::shared_ptr<TeamTable>(new TeamTable(
            ThreadingCosts{}, static_cast<int>(std::max<std::size_t>(std::get<0>(key), 1)), placed));
    return slot;
}

std::shared_ptr<TeamTable> TeamTable::from_costs(ThreadingCosts costs) {
    return std::shared_ptr<TeamTable>(new TeamTable(
        std::move(costs), static_cast<int>(std::max<std::size_t>(hw::available_threads(), 1)), false));
}

double TeamTable::reachable_cache_bytes(int t) const noexcept {
    const std::size_t needed =
        threads_per_llc_ > 0 ? (static_cast<std::size_t>(t) + threads_per_llc_ - 1) / threads_per_llc_
                             : llc_instances_;
    return llc_bytes_ * static_cast<double>(std::min(llc_instances_, std::max<std::size_t>(needed, 1)));
}

int TeamTable::window_bucket(const SvWork& work) const noexcept {
    const int widest = widest_window_qubits(llc_bytes_ * static_cast<double>(llc_instances_));
    const int bucket = work.amplitudes == 0 ? 0 : static_cast<int>(std::bit_width(work.amplitudes)) - 1;
    return std::min(bucket, widest);
}

std::vector<TeamChoice> shortlist_of(const TeamChoice& kept, std::vector<TeamOffer> offers,
                                     bool every) {
    std::vector<TeamChoice> out{kept};
    if (offers.empty()) return out;
    std::stable_sort(offers.begin(), offers.end(),
                     [](const TeamOffer& a, const TeamOffer& b) { return a.seconds < b.seconds; });
    const double limit = offers.front().seconds * SHORTLIST_RATIO;
    for (const TeamOffer& o : offers) {
        if (!every && (out.size() >= SHORTLIST_MAX || !(o.seconds <= limit))) break;
        if (o.choice.threads == kept.threads && o.choice.layout == kept.layout) continue;
        out.push_back(o.choice);
    }
    return out;
}

std::vector<TeamChoice> TeamTable::shortlist(const SvWork& work, std::uint64_t room_bytes,
                                             bool every) {
    std::vector<TeamChoice> out;
    if (pinned_) return out;
    const TeamChoice kept = team(work, room_bytes);
    if (kept.threads <= 0) return out;
    std::lock_guard<std::mutex> lock(mutex_);
    const int m = window_bucket(work);
    if (m < 1 || m >= kAmplitudeBuckets) return out;
    return shortlist_of(kept, offers_[static_cast<std::size_t>(m)], every);
}

double TeamTable::sweep_seconds(const SvWork& work, std::uint64_t room_bytes) {
    if (pinned_) return 0.0;
    const TeamChoice kept = team(work, room_bytes);
    if (kept.threads <= 0) return 0.0;
    std::lock_guard<std::mutex> lock(mutex_);
    const int m = window_bucket(work);
    if (m < 1 || m >= kAmplitudeBuckets) return 0.0;
    for (const TeamOffer& o : offers_[static_cast<std::size_t>(m)])
        if (o.choice.threads == kept.threads && o.choice.layout == kept.layout) return o.seconds;
    return 0.0;
}

int TeamTable::compute(const SvWork& work, std::uint64_t room_bytes) {
    std::lock_guard<std::mutex> lock(mutex_);
    return pinned_ ? compute_from_costs(work) : compute_measured(work, room_bytes);
}

// The cell by timing. Every pass class on a state of one size shares one team:
// the team under which a sweep of mixed passes (one-qubit gates, a diagonal
// gate and a dense block, the targets moving from call to call) ran fastest on
// a scratch state of that size, at each team size the topology suggests (and,
// in a placed table, under each layout), settled by a run-off between the two
// fastest. One team for the sweep, not one per pass, because a circuit's
// passes follow one another on the same state: a pass on a team of another
// size, or laid over other L3 domains, finds the amplitudes in caches its
// threads do not share and moves them first, which a team chosen per pass
// from that pass repeated on its own cannot see (a dense block on every
// thread between gates on one domain's cores ran four to five times slower
// than both on one team, at 2^16 to 2^20 amplitudes). Called with the table's
// lock held.
int TeamTable::compute_measured(const SvWork& work, std::uint64_t room_bytes) {
    // A placed table is timed only where placement is in force; a call
    // without it that reaches one (none should) leaves the cell for later.
    if (placed_ && !placement_in_force()) return kCellRetry;
    const int m = window_bucket(work);
    // A state of one amplitude has no pass to time.
    if (m < 1) return kCellNoFigure;
    std::int16_t& shared = uniform_[static_cast<std::size_t>(m)];
    if (shared != kCellUnknown) return shared;
    if ((static_cast<std::uint64_t>(kBytesPerAmplitude) << m) > room_bytes) return kCellRetry;
    // Everything below runs on the grain rule with the model set aside: the
    // scratch state is initialised through the team rule too, and a model asked
    // for the cell it is measuring would wait on its own lock.
    ScopedParallelGrain grain_rule(1);

    std::optional<SvSweep> made;
    try {
        made.emplace(m);
    } catch (const std::bad_alloc&) {
        return kCellNoFigure;
    }
    SvSweep& sweep = *made;

    // The two fastest (team, layout) pairs meet again in a run-off
    // (cell_runoff.hpp). A team smaller than one domain's processors is timed
    // packed only: spread over domains it pays cross-domain traffic on every
    // pass for no more cache than it can use, and it ran 2x to 6x slower than
    // packed on every circuit measured, while a short sweep stretch could
    // still rank it first by noise.
    const std::vector<int> sizes = threading_team_sizes();
    const int domain_threads = placed_ ? t_placement->domain_threads() : 0;
    std::vector<TeamLayout> layouts;
    CellRunoff runoff;
    std::vector<TeamOffer>& offers = offers_[static_cast<std::size_t>(m)];
    offers.clear();
    for (const int team : sizes) {
        if (team > limit_) break;
        layouts.assign(1, placed_ ? TeamLayout::Packed : TeamLayout::Unplaced);
        if (placed_ && team >= domain_threads && t_placement->layouts_differ(team))
            layouts.push_back(TeamLayout::Spread);
        ScopedThreadCap cap(team, kContext);
        for (const TeamLayout layout : layouts) {
            ScopedForcedLayout forced(layout);
            const double seconds = fastest_walk(sweep, kRounds, kStretchSeconds);
            runoff.offer(team, layout, seconds);
            offers.push_back({TeamChoice{team, layout}, seconds});
        }
    }
    const TeamChoice kept = runoff.sweep_best().threads == 0
                                ? TeamChoice{1, placed_ ? TeamLayout::Packed : TeamLayout::Unplaced}
                                : runoff.settle(sweep, kStretchSeconds, kContext);
    shared = encode_cell(kept.threads, kept.layout);
    return shared;
}

// The cell from costs alone: the team size with the least region cost plus
// pass time. Called with the table's lock held.
int TeamTable::compute_from_costs(const SvWork& work) {
    const std::size_t n = costs_.team_sizes.size();
    if (n == 0 || llc_bytes_ == 0.0 || llc_instances_ == 0) return kCellNoFigure;
    if (!whole(costs_.region_seconds, n) || !whole(costs_.in_cache.streaming, n)) return kCellNoFigure;
    const double bytes = static_cast<double>(work.amplitudes) * static_cast<double>(kBytesPerAmplitude);

    const bool diagonal = work.cls == SvClass::Diagonal;
    const bool dense = work.cls != SvClass::Gate && !diagonal;
    const int k = dense ? static_cast<int>(work.cls) - static_cast<int>(SvClass::Dense1) : 0;
    const double weight =
        work.cls == SvClass::Gate
            ? std::ldexp(1.0, std::clamp(work.weight_log2, kMinWeightLog2, kMaxWeightLog2))
            : 1.0;
    const double work_amps = static_cast<double>(work.amplitudes) * weight;
    const bool cold_known = whole(costs_.cold_region_seconds, n) && costs_.block_time_ms.has_value();
    const double block_seconds = cold_known ? static_cast<double>(*costs_.block_time_ms) * 1e-3 : 0.0;

    // Seconds per amplitude of this pass class at team size t, or nothing when
    // the costs hold no figure for it.
    auto per_amp = [&](int t) -> std::optional<double> {
        const bool in_cache = bytes <= reachable_cache_bytes(t);
        const std::vector<double>& light_cache =
            whole(costs_.shared.streaming, n) ? costs_.shared.streaming : costs_.in_cache.streaming;
        const std::vector<double>& diag_cache =
            whole(costs_.shared.diagonal, n) ? costs_.shared.diagonal : costs_.in_cache.diagonal;
        const std::vector<double>& light = in_cache ? light_cache : costs_.memory_bound.streaming;
        const std::vector<double>& diag = in_cache ? diag_cache : costs_.memory_bound.diagonal;
        if (dense) {
            const std::vector<double>& moving = costs_.shared.dense[static_cast<std::size_t>(k)];
            const std::vector<double>& arith =
                whole(moving, n) ? moving : costs_.in_cache.dense[static_cast<std::size_t>(k)];
            if (!whole(arith, n) || !whole(light, n)) return std::nullopt;
            return std::max(threading_interpolate(costs_.team_sizes, arith, t), threading_interpolate(costs_.team_sizes, light, t));
        }
        const std::vector<double>& v = diagonal ? diag : light;
        if (!whole(v, n)) return std::nullopt;
        return threading_interpolate(costs_.team_sizes, v, t);
    };

    int best_team = 1;
    double best_cost = std::numeric_limits<double>::infinity();
    const int top = std::min(limit_, costs_.team_sizes.back());
    for (int t = 1; t <= top; ++t) {
        const std::optional<double> a = per_amp(t);
        if (!a) return kCellNoFigure;
        const double pass = work_amps * *a;
        double region = 0.0;
        if (t > 1) {
            // A region that follows a pass longer than the block time finds the
            // team asleep.
            const bool cold = cold_known && pass > block_seconds;
            region = threading_interpolate(costs_.team_sizes, cold ? costs_.cold_region_seconds : costs_.region_seconds, t);
        }
        const double cost = region + pass;
        if (cost < best_cost) {
            best_cost = cost;
            best_team = t;
        }
    }
    return encode_cell(best_team, TeamLayout::Unplaced);
}

// =============================================================================
// TeamModel and ScopedTeamModel
// =============================================================================

void TeamModel::fill_report(ExecutionReport& report) const {
    report.team_rule = TeamRule::Auto;
    report.kernel_teams.clear();
    bool modelled = false;
    for (int c = 0; c < kSvClasses; ++c) {
        const Use& u = use_[static_cast<std::size_t>(c)];
        if (u.decisions == 0) continue;
        KernelTeamUse out;
        out.pass_class = sv_class_name(static_cast<SvClass>(c));
        out.decisions = u.decisions;
        out.histogram = u.histogram;
        out.grain_fallbacks = u.fallbacks;
        out.packed = u.packed;
        out.spread = u.spread;
        for (std::size_t t = 0; t < u.histogram.size(); ++t) {
            if (u.histogram[t] == 0) continue;
            if (out.min_team == 0) out.min_team = static_cast<int>(t);
            out.max_team = static_cast<int>(t);
        }
        if (u.fallbacks < u.decisions) modelled = true;
        report.kernel_teams.push_back(std::move(out));
    }
    if (modelled && table_->costs() != nullptr) report.threading_costs = *table_->costs();
}

ScopedTeamModel::ScopedTeamModel(bool automatic, const ThreadingCosts& pinned,
                                 std::uint64_t scratch_room_bytes) {
    if (!automatic) return;
    std::shared_ptr<TeamTable> table =
        pinned.unset() ? TeamTable::measured(placement_in_force()) : TeamTable::from_costs(pinned);
    model_ = std::make_unique<TeamModel>(std::move(table), scratch_room_bytes);
    previous_ = t_team_model;
    t_team_model = model_.get();
}

ScopedTeamModel::~ScopedTeamModel() {
    if (model_) t_team_model = previous_;
}

void ScopedTeamModel::fill_report(ExecutionReport& report) const {
    if (model_) model_->fill_report(report);
}

}  // namespace detail
}  // namespace lindblad
