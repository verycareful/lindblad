// Copyright (c) 2026 Sricharan Suresh (github.com/verycareful)
// SPDX-License-Identifier: LicenseRef-Lindblad-2.3
//
// This file is part of the Lindblad Quantum Computing Framework and is
// licensed under the Lindblad Software License Agreement, Version 2.3. The
// full text is in the LICENSE file at the root of the repository. Free for
// non-commercial and academic use; commercial use requires a separate
// Commercial License Agreement with the Author.

#pragma once

#include "lindblad/errors.hpp"
#include "lindblad/types.hpp"

#include <cstddef>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <variant>
#include <vector>

// =============================================================================
// observation - reading a simulation, and choosing where it starts
// =============================================================================
// A QuantumCircuit is a simulation of quantum mechanics and holds physics
// only. Observing a state is not physics: nature does not let a state be read
// without disturbance, and the run is identical whether or not anyone looks.
// Injecting a state is not physics either: nothing overwrites a state with one
// handed to it. Both are properties of how the simulation is being run, so
// both live here, in the harness, and neither appears in the circuit.
//
// A RunPlan is that harness. It carries where the run starts, what is watched
// while it runs, and the policy applied when something is asked for that the
// backend cannot hand over. Every simulator takes one as a trailing parameter
// and an empty plan means: start at |0...0>, watch nothing. There is no
// default observation set. A caller who did not ask to look sees nothing.
//
// Include direction is one way and load bearing: the backend headers include
// this one, so this one forward declares their state types and never includes
// them. Accessors that need a complete state type are defined out of line.

namespace lindblad {

class Statevector;
class DensityMatrix;
class StabilizerState;
class MPSState;
class QuantumCircuit;
class ObservationBundle;
struct Instruction;

namespace detail { class RunBudget; }

// -----------------------------------------------------------------------------
// StateForm - which representation a state is held in
// -----------------------------------------------------------------------------
// Each backend holds exactly one of these natively. A caller asking for a
// different one is asking for a conversion, which is what RunPlan::Options
// governs.

enum class StateForm {
    Statevector,    // dense amplitudes, 2^n complex entries
    DensityMatrix,  // dense operator, 4^n complex entries
    Stabilizer,     // stabilizer tableau, O(n^2) bits
    MPS             // matrix product state, bond dimension dependent
};

// Name for messages and bundle reporting.
const char* to_string(StateForm form);

// -----------------------------------------------------------------------------
// The three knobs
// -----------------------------------------------------------------------------
// Three independent questions, deliberately not fused into one enum. Fusing
// them is what makes a policy unsayable: an enumerator that means "translate,
// and throw when translation is impossible" cannot also express "translate,
// and warn when translation is impossible".

// May the library translate into a representation the backend does not hold.
enum class Conversion {
    Convert,  // translate when a route exists
    Never     // hand back only what the backend already holds
};

// Whether an expensive observation has to be asked for explicitly.
enum class Cost {
    Guarded,   // an allocation beyond the guard is refused
    Unlimited  // size never refuses; only impossibility does
};

// What a refusal looks like, whatever caused it.
enum class Response {
    Throw,   // lindblad::InvalidArgument, raised at the pre-flight where possible
    Warn,    // report through the warning channel and omit the observation
    Ignore,  // omit the observation silently
    Auto     // Throw when decided before the first gate, Warn after it
};

// -----------------------------------------------------------------------------
// StateView - a non-owning window on a backend's live state
// -----------------------------------------------------------------------------
// What an observer is handed at an anchor. Holding a view costs nothing: no
// copy is taken and no conversion is performed until something is asked for.
//
// The typed accessors return the backend's own representation and throw when
// the backend does not hold that form. They never convert, so a caller reading
// through them knows the cost is a pointer dereference. Conversion is the
// separate, explicit set of calls below, and only those consult the options.

class StateView {
public:
    StateView(StateForm form, const void* state, int n_qubits);

    StateForm form() const { return form_; }
    int n_qubits() const { return n_qubits_; }

    // Footprint of the live state in bytes. This is the yardstick the guard
    // measures a requested allocation against, which is why it is derived from
    // the running simulation rather than from a configured constant: it scales
    // with the problem and the machine on its own.
    std::size_t state_bytes() const;

    // The backend's own representation. Throws when form() is not this one.
    const Statevector& statevector() const;
    const DensityMatrix& density_matrix() const;
    const StabilizerState& stabilizer() const;
    const MPSState& mps() const;

    // Whether a conversion route from form() to `target` exists at all. False
    // means no option makes it available: a stabilizer tableau cannot be
    // recovered from an arbitrary statevector, and an MPS cannot be recovered
    // from a dense state at a bond dimension too small to hold it.
    bool convertible_to(StateForm target) const;

    // Bytes the conversion would allocate. Used by the guard, and worth having
    // publicly: a caller can ask before committing to a run.
    std::size_t conversion_bytes(StateForm target) const;

private:
    StateForm form_;
    const void* state_;
    int n_qubits_;
};

// -----------------------------------------------------------------------------
// ObservationContext - what an observer sees when an anchor fires
// -----------------------------------------------------------------------------
// Every member is a view or a scalar. Nothing here is owned by the observer,
// and nothing survives the call, so an observer keeping any of it must copy it.

struct RunPlan;

struct ObservationContext {
    const StateView& state;

    const std::string& anchor;  // label of the anchor that fired
    int instruction_index;      // position reached in the circuit; -1 at start
    int shot;                   // 0-based; 0 for a single trajectory
    int n_shots;                // shots requested; 1 for a single trajectory

    // The classical register as it stands at this point, one entry per clbit.
    const std::vector<int>& clbits;

    // The policy in force, so an observer performing its own conversion
    // answers to the same knobs the library does.
    const RunPlan& plan;

    // The run's label-keyed bundle, or null when the backend keeps none. An
    // observer given a label writes here as well as into its own storage,
    // which is how one observer serves both roads.
    ObservationBundle* bundle;

    // Whether any work would be lost by stopping here, which is what
    // Response::Auto decides by.
    RunPhase phase = RunPhase::MidRun;

    // The run's memory budget, or null when the run keeps none. The built-in
    // observers charge the copies they take against it; a caller's observer
    // has no need to.
    detail::RunBudget* budget = nullptr;

    // The run() that is firing, e.g. "StatevectorSimulator::run", which every
    // refusal and failure raised for this observation starts with.
    std::string_view entry_point = {};
};

// -----------------------------------------------------------------------------
// Observer - the mechanism
// -----------------------------------------------------------------------------
// Implement this to read anything at all from a running simulation, including
// quantities the library does not ship. The built-in observers in
// observers.hpp are ordinary implementations of this interface with no
// privileged access, which is the property that keeps a user-written observer
// a first-class citizen rather than an escape hatch.
//
// Threading: a run walks its shots across a team of threads when it can, and
// an observer takes part only by saying how it is split. An observer whose
// clone() returns null (the default), or an observer of another class than its
// own (a clone() inherited from a base class), keeps the whole run on the
// thread that called run(), where it is invoked in shot order and then
// instruction order, never concurrently, and may hold mutable state without
// locking.
//
// An observer that implements clone() and merge() lets its run use a team.
// Each chunk of shots then fires into a clone of its own, on whichever thread
// runs that chunk, in shot order and then instruction order within the chunk.
// After the team is done, the caller's thread folds the clones into the
// original with merge(), one clone per chunk, in chunk order, so the original
// ends up holding exactly the firings, in exactly the order, that a run on one
// thread would have given it. A clone is never shared between threads. The
// original receives no firing during a team run, only merge() calls and, at
// the end of the run, end_run().
//
// What is NOT covered is one plan handed to several run() calls at once: the
// observers are then shared across those threads and the caller owns the
// synchronisation, since the plan belongs to the caller.
//
// An observer must not attach observers or mutate the plan from inside a call.

// -----------------------------------------------------------------------------
// PreflightContext - what an observer is told before the run starts
// -----------------------------------------------------------------------------
// Everything decidable about a plan without running it: which representation
// the backend will hold, how wide the register is, and the policy in force.
// There is deliberately no state here, because the point is that none exists
// yet.

struct PreflightContext {
    StateForm form;       // what this backend holds natively
    int n_qubits;         // the register the circuit runs on
    const RunPlan& plan;  // the policy in force
    // The run() asking, e.g. "StatevectorSimulator::run", which every refusal
    // and failure raised before the run starts with.
    std::string_view entry_point = {};
};

class Observer {
public:
    virtual ~Observer() = default;

    // Called once per observer, before any state is touched, so that a plan
    // that cannot work is refused before the run rather than on the first
    // firing. Anchors are resolved the same way and for the same reason: a
    // failure found later has cost the run and arrives as a half-result.
    //
    // The two kinds of answer are not interchangeable.
    //
    // A caller MISTAKE throws: an amplitude index outside the register, or a
    // region that is not a cut. Those are wrong wherever they are noticed, no
    // policy softens them, and noticing early costs the caller nothing.
    //
    // An observation this backend cannot produce is different. That is exactly
    // what Response::Warn and Response::Ignore exist to omit, so it is
    // delivered through the response knob and reported by returning false.
    // False means this observer can never produce anything on this run, so the
    // runner drops it rather than invoking it at every anchor it was attached
    // to. Under Throw, and under Auto since nothing has run yet, the refusal
    // has already been raised and nothing returns.
    //
    // Whatever is decided here STAYS checked at firing time as well. Two things
    // cannot be known in advance and the firing-time checks are their only
    // guard: the cost of reading an MPS, whose footprint grows with the bond
    // dimension as the run proceeds, and anything a caller's own observer does
    // with the state it is handed.
    //
    // The default answers true. An observer with nothing to decide early keeps
    // its firing-time checks and is not required to have any of this.
    virtual bool preflight(const PreflightContext& ctx);

    // The bundle key this observer writes under, empty when it writes none.
    // Declared here rather than on BundleWriter so the runner can see two
    // observers claiming one label before the run instead of discovering it
    // after every shot has been paid for.
    virtual const std::string& label() const;

    // Called once before the first shot. Sized buffers belong here rather than
    // in the first observe() call, which would otherwise pay for the check on
    // every shot.
    virtual void begin_run(int n_qubits, int n_shots);

    // Called once per firing of every anchor this observer is attached to.
    virtual void observe(const ObservationContext& ctx) = 0;

    // Called once after the last shot. Running aggregates are finalised here.
    virtual void end_run();

    // A new observer with this one's configuration (what it watches, its
    // label) and none of its results, for one chunk of shots on a team. The
    // runner calls begin_run on it, with the arguments the run gave this
    // observer, before its first firing, and never calls end_run on it.
    //
    // Null, the default, declines: this observer, and so the whole run, stays
    // on one thread. Decline when the observer cannot be split, or when what
    // it keeps is charged to the run's memory budget in shot order
    // (StateObserver), because a team cannot reproduce that order. A caller's
    // observer needs no budget handling, as ObservationContext::budget says.
    //
    // The clone must have this observer's own class. One of another class
    // counts as declining: a class derived from an observer that clones
    // inherits a clone() that makes the base class, which would run without
    // the derived class's overrides. Such a class overrides clone() to take
    // part in a team.
    //
    // Called from several threads at once on the same observer, so it must
    // read configuration only.
    virtual std::unique_ptr<Observer> clone() const;

    // Folds a clone's firings into this observer, after the ones it already
    // holds. `other` is a clone of *this (or of an observer of this type) and
    // is left empty. Called on the thread that called run(), once per chunk,
    // in chunk order. The default raises an internal error, since
    // an observer that clones must say how its clones are folded back.
    virtual void merge(Observer& other);
};

using ObserverPtr = std::shared_ptr<Observer>;

// -----------------------------------------------------------------------------
// Anchor - a point in the run, named without touching the circuit
// -----------------------------------------------------------------------------
// Anchors are resolved against the circuit actually being run, at the
// pre-flight, before any simulation happens. An anchor that resolves to
// nothing is a failed run that names the anchor, never a silent absence of
// data: an observation that did not happen is indistinguishable from one that
// happened and found nothing, unless the library says so.

class Anchor {
public:
    enum class Kind {
        Start,             // before the first instruction
        End,               // after the last instruction
        InstructionIndex,  // after instruction `index`
        InstructionLabel,  // after every instruction carrying `label`
        EveryInstruction,  // after each instruction; this is trace mode
        EveryLayer,        // at the end of each ASAPSchedule layer (asap_schedule_times)
        BeforeMeasurement, // before each MEASURE
        AfterMeasurement,  // after each MEASURE
        Predicate          // after each instruction satisfying `predicate`
    };

    using PredicateFn = std::function<bool(const Instruction&, int index)>;

    static Anchor at_start();
    static Anchor at_end();
    static Anchor after_instruction(int index);
    static Anchor after_label(std::string label);
    static Anchor every_instruction();
    static Anchor every_layer();
    static Anchor before_each_measurement();
    static Anchor after_each_measurement();
    static Anchor where(PredicateFn predicate);

    Kind kind() const { return kind_; }
    int index() const { return index_; }
    const std::string& label() const { return label_; }
    const PredicateFn& predicate() const { return predicate_; }

    // How this anchor reports itself in an ObservationContext and in the
    // bundle, e.g. "after_label(qft_done)" or "every_instruction".
    std::string name() const;

private:
    Anchor() = default;

    Kind kind_ = Kind::End;
    int index_ = -1;
    std::string label_;
    PredicateFn predicate_;
};

// -----------------------------------------------------------------------------
// ObservationBundle - label-keyed results, for callers who want data
// -----------------------------------------------------------------------------
// The shape most callers want, and the shape that crosses a language boundary,
// which a C++ observer object does not. Written into by BundleObserver and
// carried on every backend's Result.
//
// Amplitude payloads are Complex128, which is what Statevector::amplitudes()
// hands back, so an amplitude read costs no repacking.

class ObservationBundle {
public:
    struct StatePayload {
        StateForm form;
        std::shared_ptr<const void> state;
    };

    using Payload = std::variant<double,
                                 std::vector<double>,
                                 std::vector<Complex128>,
                                 std::vector<int>,
                                 std::string,
                                 StatePayload>;

    bool contains(const std::string& label) const;
    std::size_t size() const { return entries_.size(); }
    std::vector<std::string> labels() const;  // sorted, so output is stable

    // Typed reads. Each throws std::invalid_argument when the label is absent
    // or holds a different kind. A string-keyed store cannot fail at compile
    // time, so it fails loudly at the point of the mistake instead.
    double number(const std::string& label) const;
    const std::vector<double>& reals(const std::string& label) const;
    const std::vector<Complex128>& amplitudes(const std::string& label) const;
    const std::vector<int>& integers(const std::string& label) const;
    const std::string& text(const std::string& label) const;

    // State payloads. form() says which of the four accessors is valid.
    StateForm form(const std::string& label) const;
    const Statevector& statevector(const std::string& label) const;
    const DensityMatrix& density_matrix(const std::string& label) const;
    const StabilizerState& stabilizer(const std::string& label) const;
    const MPSState& mps(const std::string& label) const;

    // The payload stored under `label`, whatever its kind; throws
    // std::invalid_argument when the label is absent. What saves and restores
    // a whole bundle without knowing its labels in advance.
    const Payload& payload(const std::string& label) const;

    // Insertion. A repeated label throws rather than overwriting: two
    // observations under one name means one of them is unreachable, and the
    // caller cannot tell which.
    void put(std::string label, Payload payload);

private:
    std::unordered_map<std::string, Payload> entries_;
};

// -----------------------------------------------------------------------------
// InitialState - where the run starts
// -----------------------------------------------------------------------------
// The whole of the write side. A mid-circuit injection is deliberately absent:
// it is not physics, so it does not belong in a circuit, and every use for it
// is already expressible. Starting elsewhere is this. Resuming from a
// checkpoint is running the rest of the circuit with the checkpoint as its
// initial state. Preparing a state as part of the computation is a preparation
// circuit, which IS physics and stays in the circuit.
//
// A supplied state in a form the backend does not hold answers to the same
// three knobs a read does.

class InitialState {
public:
    InitialState() = default;  // |0...0>

    static InitialState basis(std::uint64_t index);
    static InitialState from(std::shared_ptr<const Statevector> sv);
    static InitialState from(std::shared_ptr<const DensityMatrix> dm);
    static InitialState from(std::shared_ptr<const StabilizerState> st);
    static InitialState from(std::shared_ptr<const MPSState> mps);

    bool is_default() const { return kind_ == Kind::Zero; }
    bool is_basis() const { return kind_ == Kind::Basis; }
    std::uint64_t basis_index() const { return basis_; }

    // Valid only when neither is_default() nor is_basis().
    StateForm form() const;
    const void* state() const { return state_.get(); }

private:
    enum class Kind { Zero, Basis, State };

    Kind kind_ = Kind::Zero;
    std::uint64_t basis_ = 0;
    StateForm form_ = StateForm::Statevector;
    std::shared_ptr<const void> state_;
};

// -----------------------------------------------------------------------------
// ObservationPlan - anchors and the observers attached to them
// -----------------------------------------------------------------------------

class ObservationPlan {
public:
    struct Attachment {
        Anchor anchor;
        ObserverPtr observer;
    };

    // Ownership is shared and only shared. A plan holding a reference to a
    // stack object outlives it as easily as not, and the resulting crash
    // surfaces far from its cause.
    ObservationPlan& observe(Anchor anchor, ObserverPtr observer);

    bool empty() const { return attachments_.empty(); }
    const std::vector<Attachment>& attachments() const { return attachments_; }

private:
    std::vector<Attachment> attachments_;
};

// -----------------------------------------------------------------------------
// RunPlan - the harness a simulator runs the circuit inside
// -----------------------------------------------------------------------------
// One trailing parameter on every simulator's run(). Default constructed it
// starts at |0...0> and watches nothing, which is what a caller who passes
// nothing gets, and it is the zero-overhead path: empty() short circuits every
// anchor check in the shot loop.

struct RunPlan {
    struct Options {
        // Gate fusion rewrites instructions into blocks, which renumbers the
        // positions and drops the labels anchors are named by. Suppress turns
        // fusion off for an observed run, so every anchor keeps meaning what it
        // said, at the cost of the throughput fusion would have bought.
        //
        // Keep asks for fusion anyway, and then anchors resolve against the
        // FUSED circuit, because that is what actually executes. A position
        // anchor therefore indexes blocks rather than the caller's
        // instructions, and a label fusion absorbed no longer resolves at all,
        // which fails the run rather than silently never firing.
        enum class Fusion { Suppress, Keep };

        Conversion conversion = Conversion::Convert;

        // What an OBSERVATION may allocate to look at the state.
        Cost cost = Cost::Guarded;

        // What SEEDING the run may allocate, which is a different question and
        // so is a different field. One enumerator cannot carry both, because
        // the two have opposite right answers: an observation that costs more
        // than the simulation should be asked for explicitly, while the state a
        // run starts from is the simulation and there is nothing to ask about.
        //
        // Unguarded by default because the write-side cost is not hidden from
        // anyone. It follows from the source form, the destination form and the
        // qubit count, and the caller chose all three: they built the state,
        // picked the backend and wrote the circuit. A guard there can only
        // refuse a run the caller has already fully specified.
        //
        // Guarded remains sayable for the one allocation that IS a surprise:
        // seeding an MPS run from a compact state materialises a full 2^n dense
        // array inside a backend chosen to avoid exactly that.
        Cost initial_cost = Cost::Unlimited;

        // Auto throws a refusal decided before the first gate, when stopping
        // loses nothing, and warns about one met mid-run, when stopping would
        // throw away every shot and instruction already paid for.
        Response response = Response::Auto;
        Fusion fusion = Fusion::Suppress;

        // Guarded refuses an allocation exceeding this multiple of the live
        // state's own footprint. One means: handing back a copy of what the
        // backend already holds is fine, and anything that costs more than the
        // simulation itself has to be asked for. The criterion is a ratio
        // rather than a byte count so that it needs no tuning and no knowledge
        // of the machine.
        double guard_multiple = 1.0;

        // Whether a run that fails after its first gate saves what it had
        // computed to a folder (see FailedRun in failed_run.hpp). Saved
        // folders are never deleted by Lindblad: they accumulate until the
        // caller deletes them, and each can hold a full state, so a folder
        // nobody watches can fill the disk. DoNotSave keeps the record in
        // memory only, where the next failure on the thread replaces it.
        enum class SaveFailedRuns { Save, DoNotSave };
        SaveFailedRuns save_failed_runs = SaveFailedRuns::Save;
        // Where they go. Empty: $XDG_STATE_HOME/lindblad/failed-runs, else
        // $HOME/.local/state/lindblad/failed-runs; on Windows,
        // %LOCALAPPDATA%\lindblad\failed-runs.
        std::filesystem::path failed_run_dir;
    };

    Options options;
    InitialState initial;
    ObservationPlan observations;

    bool empty() const { return initial.is_default() && observations.empty(); }
};

// -----------------------------------------------------------------------------
// detail - what the backends drive
// -----------------------------------------------------------------------------
// Not part of the caller-facing surface. A backend constructs one runner per
// run(), which resolves every anchor against the circuit before simulating and
// then fires whatever matches at each point.

namespace detail {

// Deliver a refusal the way the response knob says, at `phase`, with a
// message starting with `entry_point` when one is given. Returns false always,
// so a caller can `return refuse_observation(...)` and read as declining.
bool refuse_observation(const RunPlan::Options& options, RunPhase phase,
                        const std::string& message, std::string_view entry_point = {});

// The same, with the knobs, the phase and the entry point taken from the
// context: before the run, and at a firing.
bool refuse_observation(const PreflightContext& ctx, const std::string& message);
bool refuse_observation(const ObservationContext& ctx, const std::string& message);

// Whether a route from `from` to `to` exists at all: the answer
// StateView::convertible_to gives, without needing a state to ask it of. This
// is what makes the question decidable at the pre-flight.
bool conversion_exists(StateForm from, StateForm to);

// The footprint a backend holding `form` occupies at `n_qubits`, where that is
// a function of the register alone. An MPS is not, since its size follows the
// bond dimension and so follows how far the run has got: it reports 0, and a
// caller reading 0 asks the live state instead.
std::size_t form_bytes(StateForm form, int n_qubits);

// Judge, before the run, whether `target` can be produced on this backend, by
// the same rules produce_state applies during it. Returns false having already
// delivered the refusal through the response knob, at
// RunPhase::BeforeFirstGate since nothing has run. The cost comparison is made
// only where form_bytes can answer, so an MPS is left entirely to the
// firing-time guard.
bool preflight_conversion(const PreflightContext& ctx, StateForm target,
                          const std::string& what);

// Produce `target` from what the view holds, judged by the knobs. Returns null
// when the observation is to be omitted, and throws under Response::Throw, or
// under Response::Auto at RunPhase::BeforeFirstGate. `what` names the
// requester so the message says whose request was refused.
//
// With a run budget, the allocation is also checked against it, whatever the
// knobs say, and going over raises RuntimeFailure at `where`: the knobs decide
// whether an observation is wanted, the budget whether the run can afford it.
std::shared_ptr<const void> produce_state(const StateView& view, StateForm target,
                                          const RunPlan::Options& options,
                                          RunPhase phase, const std::string& what,
                                          RunBudget* budget = nullptr,
                                          const std::optional<FailurePoint>& where = {},
                                          std::string_view entry_point = {});

// Charge an allocation an observer is about to make against the guard, the
// same comparison produce_state applies to a conversion. Returns false when the
// observation is to be omitted, having already delivered the refusal.
bool charge_allocation(const StateView& view, std::size_t bytes,
                       const RunPlan::Options& options, RunPhase phase,
                       const std::string& what, RunBudget* budget = nullptr,
                       const std::optional<FailurePoint>& where = {},
                       std::string_view entry_point = {});

// The two above at a firing, with every argument taken from its context: the
// view, the knobs, the phase, the budget, the shot and instruction, and the
// entry point.
std::shared_ptr<const void> produce_state(const ObservationContext& ctx, StateForm target,
                                          const std::string& what);
bool charge_allocation(const ObservationContext& ctx, std::size_t bytes,
                       const std::string& what);

// Record that an observer keeps `bytes` it was just handed until the run ends,
// so every later allocation is judged with them counted. Nothing without a
// budget.
void retain_allocation(const ObservationContext& ctx, std::size_t bytes,
                       const std::string& what);

// Produce the state a run starts from. The same routes produce_state uses, and
// the same conversion knob, with three differences that all follow from a
// starting state not being an observation:
//
//   - it answers to Options::initial_cost rather than Options::cost;
//   - under Guarded it is judged against what the RUN will hold, passed as
//     `run_state_bytes`, rather than against what the caller handed in, since
//     the destination is allocated either way. The MPS backend passes the
//     supplied state's own footprint instead, because a chain's size is not
//     known until the factorisation has run and the dense intermediate is the
//     thing worth catching there;
//   - it never reports a cost through the warning channel, because seeding is
//     ordinary work rather than a guard someone waived.
//
// Returns null when no route exists, which the caller turns into a throw
// naming its own form: a run has to start somewhere, so the response knob does
// not soften this any more than it softens a broken anchor. A route that exists
// and that Conversion::Never declines throws InvalidArgument here, naming the
// setting, so the caller is sent to the setting rather than looking for a
// route; so does an allocation over the guard.
std::shared_ptr<const void> produce_initial_state(const StateView& supplied,
                                                  StateForm target,
                                                  const RunPlan::Options& options,
                                                  std::size_t run_state_bytes,
                                                  std::string_view entry_point);

// Seed a backend's state from the plan. The default plan initialises to
// |0...0>, which is what a caller who passed no plan gets, so a backend calls
// this unconditionally in place of its own initialise.
//
// A supplied state answers to the conversion knob, but never to the response
// knob: Warn and Ignore omit an OBSERVATION, and there is no such thing as
// omitting the state a run starts from. The alternative to the state the caller
// asked for is silently simulating a different circuit, so this throws.
// Every refusal is an InvalidArgument whose message starts with `entry_point`,
// the run() that asked.
void apply_initial_state(const RunPlan& plan, Statevector& sv, std::string_view entry_point);
void apply_initial_state(const RunPlan& plan, DensityMatrix& dm, std::string_view entry_point);
void apply_initial_state(const RunPlan& plan, StabilizerState& state,
                         std::string_view entry_point);
void apply_initial_state(const RunPlan& plan, MPSState& mps, std::string_view entry_point);

// Fires an instruction's anchors when the enclosing scope ends, however it
// ends. Backends whose instruction loop skips work with `continue` (a barrier,
// a condition that does not hold) would otherwise fire on some iterations and
// not others, and an anchor that silently does not fire is indistinguishable
// from one that fired and found nothing.
//
// Nothing is fired while an exception is propagating: the run is already
// failing, the state is not one anybody asked to see, and a throw from a
// destructor during unwinding terminates the process.
class ObservationRunner;

class FiringGuard {
public:
    FiringGuard(ObservationRunner* runner, int index, const Instruction& inst,
                const StateView& state);
    ~FiringGuard();

    FiringGuard(const FiringGuard&) = delete;
    FiringGuard& operator=(const FiringGuard&) = delete;

private:
    ObservationRunner* runner_;
    int index_;
    const Instruction* inst_;
    const StateView* state_;
    int uncaught_;
};

// A clone of `observer` for a shot team, or null when it declines. An observer
// declines by returning null from Observer::clone, or by returning a clone of
// another class: firing into that one would skip what the observer's own class
// overrides. Every question of whether an observer splits is asked here.
std::unique_ptr<Observer> clone_for_team(const Observer& observer);

// The first observer of `plan` that clone_for_team gives nothing for, or null
// when every one clones. Asks each observer once, however many anchors it is
// on, and stops at the first that declines. For a caller that must know before
// there is a runner to ask (ObservationRunner::forkable).
const Observer* first_uncloned(const ObservationPlan& plan);

class ObservationRunner {
public:
    // Resolves the plan against this circuit and against the backend that will
    // run it. An anchor that cannot fire is a failed run raised here, not a
    // silent absence of data later, and so is every other fault in the plan
    // that can be decided without a state: `form` is what makes the second half
    // of that possible.
    //
    // An observer the pre-flight rules out is DROPPED rather than carried, so
    // it costs nothing per anchor for the rest of the run.
    //
    // `entry_point` names the run() that owns this runner and must outlive it;
    // the backends pass their own name as a literal. Every refusal the runner
    // raises or delivers starts with it, and observers read it from their
    // contexts.
    ObservationRunner(const RunPlan& plan, const QuantumCircuit& circuit,
                      StateForm form, std::string_view entry_point);

    // False when nothing is attached, which is the check that keeps an
    // unobserved run free of every per-instruction test below.
    bool active() const { return active_; }

    void begin_run(int n_qubits, int n_shots);
    void end_run();

    // Whether this run can fire into forks: it is active and every observer
    // that survived the pre-flight clones (Observer::clone). Decided once, by
    // asking each observer for a clone and dropping it. A run that cannot fork
    // stays on one thread.
    bool forkable();

    // Takes the answer of first_uncloned over the same plan, so that forkable()
    // asks no observer again: null lets every survivor be forked, and an
    // observer that survived the pre-flight keeps the run from forking. An
    // observer the pre-flight dropped says nothing about the others, which
    // forkable() then asks itself.
    void set_first_uncloned(const Observer* declined);

    // A runner over clones of every surviving observer, for one chunk of shots
    // on a team. Resolution (anchors, groups) is shared with this runner, so a
    // fork costs one clone per observer. Call after begin_run: the clones are
    // begun with the run's arguments. `budget` is what the clones' observers
    // charge, the chunk's worker budget (null for a run without one). Safe to
    // call from several threads at once. Null when an observer declines, which
    // forkable() has ruled out. A fork is fired through the same calls as this
    // runner; its end_run, flush_on_failure and merge are never used.
    std::unique_ptr<ObservationRunner> fork(RunBudget* budget) const;

    // Folds a fork's observers into this runner's, observer by observer, with
    // Observer::merge. Forks are merged in chunk order on the calling thread.
    void merge(ObservationRunner& forked);

    // The failure path's end of run: every observer's end_run, so firings
    // buffered in BundleWriters reach the bundle; an observer end_run has
    // already been called on is not called again. An observer that throws here
    // is noted in `notes` and does not stop the others, and nothing thrown here
    // replaces the run's own failure.
    void flush_on_failure(std::vector<std::string>& notes) noexcept;

    // The bundle observers with a label write into. Set once, before the run,
    // to the one living on the backend's Result.
    void set_bundle(ObservationBundle* bundle) { bundle_ = bundle; }

    // The run's memory budget, handed to every observer in its context. Set
    // once, before the first firing; the run owns it.
    void set_budget(RunBudget* budget) { budget_ = budget; }

    // `clbits` must stay alive for the shot; the runner holds it by pointer so
    // an observer reads the register as it stands rather than a copy.
    void begin_shot(int shot, const std::vector<int>& clbits);

    void at_start(const StateView& state);
    void at_end(const StateView& state, int last_index);
    void before_instruction(int index, const Instruction& inst, const StateView& state);
    void after_instruction(int index, const Instruction& inst, const StateView& state);

    // Hold an observer's exception until somewhere it can be raised from.
    //
    // FiringGuard fires from a destructor, so an exception leaving it would end
    // the process rather than the run: a destructor is noexcept, and no caller
    // gets the chance to decide otherwise. An observer that throws is a bug in
    // that observer and has to fail the run loudly, which means the throw is
    // caught there and raised again at the next point that is allowed to raise,
    // being the following instruction, the end of the circuit, or the end of the
    // run. At most one further instruction executes in between.
    void capture_failure(std::exception_ptr failure);

private:
    using Group = std::vector<const ObservationPlan::Attachment*>;

    // What anchor resolution produced: which attachments fire where. Built
    // once, read-only afterwards, and shared by every fork of the runner.
    struct Resolution {
        Group start;
        Group end;
        Group every;
        Group layer;
        Group before_measure;
        Group after_measure;
        Group predicate;
        std::unordered_map<int, Group> indexed;
        std::unordered_map<std::string, Group> labelled;
        std::unordered_set<int> layer_end;
        // Per plan attachment: the first attachment of the same observer, or
        // -1 when the pre-flight dropped that observer. An observer attached
        // to several anchors is one observer, cloned and merged once.
        std::vector<int> primary;
    };

    // The fork constructor: shares `base`'s resolution and owns clones.
    ObservationRunner(const ObservationRunner& base, RunBudget* budget);

    void compute_layer_boundaries(const QuantumCircuit& circuit, Resolution& resolution);
    void fire(const Group& group, const StateView& state, int instruction_index,
              RunPhase phase);

    // The observer this runner calls for `attachment`: the plan's own, or this
    // fork's clone of it.
    Observer& observer_of(const ObservationPlan::Attachment& attachment) const {
        return *observer_[static_cast<std::size_t>(&attachment - first_attachment_)];
    }

    // Raise an observer failure caught in a destructor, if one is waiting.
    void rethrow_if_failed();

    std::exception_ptr failure_;

    const RunPlan& plan_;
    std::string_view entry_point_;
    bool active_ = false;
    std::size_t ended_count_ = 0;  // observers end_run has been called on
    std::shared_ptr<const Resolution> resolution_;
    const ObservationPlan::Attachment* first_attachment_ = nullptr;
    std::vector<Observer*> observer_;                // per plan attachment
    std::vector<std::unique_ptr<Observer>> owned_;   // a fork's clones
    signed char forkable_ = -1;                      // -1 not asked yet, else 0 or 1
    int n_qubits_ = 0;

    int shot_ = 0;
    int n_shots_ = 1;
    const std::vector<int>* clbits_ = nullptr;
    ObservationBundle* bundle_ = nullptr;
    RunBudget* budget_ = nullptr;
};

}  // namespace detail

}  // namespace lindblad
