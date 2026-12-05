.. _tools-tuning-llk-tune-enumerate-and-rank-schedules:

``llk-tune``: enumerate and rank schedules
==========================================

``llk-tune`` supports target-aware tuning from original source alongside the
compatibility and legacy workflows. Use the mode that matches the result you
need; static predictions and measured observations are separate outputs.

Choose a workflow
-----------------

.. list-table::
   :header-rows: 1
   :class: wide-table

   * - Workflow
     - Selector
     - Result
   * - Target-aware source tuning
     - ``--input`` plus ``--mapping-target`` and explicit ``--candidate-source``
     - Instantiated original source, verified mapped plan, static ranking, schedule YAML and optional report/replay artifacts
   * - Compatibility tuning
     - ``--input`` without ``--mapping-target``
     - Synthetic workload binding and predicted schedule YAML; does not preserve arbitrary original-source semantics
   * - Legacy shape grid
     - No ``--input``
     - Existing JSON schedule entries with predicted schedules; no measurement is established

``--input`` is the search-space file option; ``--search-space`` is not an alias.
Keep exactly one search space in the input. ``--search=grid`` or ``random`` chooses
parameter generation, while ``--mapping-mode`` chooses covering search.

Original-source tuning and replay
---------------------------------

Run from the worktree root with built tools:

.. code-block:: bash

   mkdir -p build/tutorial
   build/bin/llk-tune --input=test/Tuning/Inputs/issue129/mapped_tune.mlir \
     --machine=machines/x86-avx2-v2.yaml -M=8 -N=16 -K=32 \
     --mapping-target=x86-avx2 --mapping-root=. --mapping-mode=exact \
     --mapping-backend=reference --candidate-source=semantic --source-symbol=matmul \
     --top-k=1 --mapping-report=build/tutorial/tune.json \
     --candidate-artifacts=build/tutorial/candidates \
     --output=build/tutorial/matmul.schedule.yaml

The fixture retains the semantic function and its search space. Each binding
instantiates that source, selects a mapping and evaluates the materialized plan.
The JSON report includes complete bindings, plan identity/report, metric origins,
rejection counts and search truncation. Candidate directories contain
``source.mlir`` and ``plan.json``. The current fixture's deterministic candidate
ID is ``candidate_e4c6c3f6abcfbc65``; derive IDs from the report for other spaces.

Each candidate's ``capabilities`` object uses receipt schema version 2 and
describes its retained static/compilation evidence. Reference and selected
lowering are credited separately. ``abi_eligibility`` reports the declared
contract's ABI fit; ``abi_preparation``, ``host_compatibility`` and ``invocation``
remain ``not_checked`` at the tuner's lowering stop. Optional measurement results
are kept in the separate measurement sidecar and do not rewrite this static
receipt. See :doc:`the compiler receipt fields </tools/compiler>` for their
runtime meanings.

Replay against the exact instantiated source and machine files:

.. code-block:: bash

   build/bin/llk-compile --mapping-target=x86-avx2 --mapping-root=. \
     --machine=machines/x86-avx2-v2.yaml --mapping-backend=reference \
     --mapping-stop=lowered \
     --plan-report=build/tutorial/candidates/candidate_e4c6c3f6abcfbc65/plan.json \
     build/tutorial/candidates/candidate_e4c6c3f6abcfbc65/source.mlir --emit=mlir

Frozen replay checks content/version/workload identity; replaying a different
source or already-materialized input is not equivalent. ``--candidate-source``
also accepts ``concrete-micro`` and explicit ``synthetic`` compatibility mode.
``--source-symbol`` identifies the semantic source root.

Dynamic source tuning
---------------------

For a symbolic contraction source, add ``--shape-profile=<path>`` (or inline JSON)
to the target-aware semantic workflow. It supplies complete concrete symbol
bindings and positive finite weights, with schema ``version: 1``,
``aggregation: "weighted_mean"`` and a positive ``max_variants`` budget. The
current tuner selects the full-domain baseline; the budget does not generate
guarded specializations. Exact ``-M/-N/-K`` options are not a replacement for a
dynamic profile.

Each candidate must pass complete selected-plan analysis for every sample
before weighted ranking. Reports retain the ordered ``shape_profile``,
``shape_samples`` costs and ``shape_aggregation``. Missing profiles or incomplete
analysis cannot supply a rankable prediction. Sampling specializes analysis
clones while exported source and executable contracts stay symbolic.

Compiled-variant identity captures the source/contract, guards, numerical
semantics, ABI, schedule/resources and target/backend/compiler. Measurement
identity adds the concrete shape and profile, so code reuse across shapes
does not reuse incompatible timing. The tuner also includes its frozen sampled
plan report in variant identity; changing profiles can change
``compiled_variant`` even for equivalent baseline code. Preserve ``source.mlir`` and ``plan.json``
for frozen replay. The :doc:`dynamic shape guide </dynamic-shapes>` includes
downloadable inputs, model-capacity requirements and a tested CLI workflow.

Non-contraction sources and contract inference
----------------------------------------------

``--source-adapter=<key>`` selects the source family explicitly. When it is
omitted, the selected root is resolved against the registered families; zero
matches is unsupported and more than one requires the key. The adapter describes
the root's versioned workload contract, so candidate generation and search use
the source's own ports and axes rather than a workload label.

The delivered non-contraction family is ``linalg-elementwise-v1``: static
rank-two f32 tensors, two read inputs, an unwritten destination, and one
``arith.addf`` or ``arith.mulf`` with identity maps and two parallel iterators.
Two source axes (``axis:d0`` and ``axis:d1``) produce genuinely different tile
schedules:

.. code-block:: bash

   build/bin/llk-tune --input=test/Tuning/Inputs/framework/elementwise_search.mlir \
     --mapping-target=x86-avx2 --mapping-root=. \
     --machine=machines/x86-avx2-v2.yaml --mapping-mode=exact \
     --mapping-backend=reference --candidate-source=semantic \
     --source-symbol=elementwise --source-adapter=linalg-elementwise-v1 \
     --top-k=1 --mapping-report=build/tutorial/elementwise.json \
     --candidate-artifacts=build/tutorial/elementwise-candidates \
     --output=build/tutorial/elementwise.schedule.yaml

The report records ``source_adapter``, ``source_adapter_version`` and a
``source_contract`` object with the contract ``version`` and canonical content.
Each retained candidate also carries a ``capabilities`` object reporting the
compiler stages established for that candidate (structure, interpretation,
mapping, physical plan, reference lowering, selected lowering and invocation) as
``supported``, ``unsupported`` or ``not_checked``. A static tuning run does not
invoke the candidate, so its invocation stage remains ``not_checked``.
Each retained candidate carries its ``source_receipt`` (which source-owned
choices were realized, here ``T0`` and ``T1``) and a ``replay_identity`` folding
the source graph hash, binding hash and plan id. The schedule YAML's
``source_provenance`` block repeats the adapter, contract version/content,
receipt and replay identity, and the instantiated ``source.mlir`` retains both
``source_adapter`` and ``micro.workload_contract`` attributes.

``--M``/``--N``/``--K`` and the dtype options remain contraction-adapter inputs.
Supplying them for a family that describes its own contract is an error; the
contract already answers which ports and axes exist. ``--source-adapter`` is
valid only with ``--candidate-source=semantic``.

Backend and measurement
-----------------------

The example selects portable ``reference`` execution. For actual selected AVX2,
use ``--mapping-backend=selected-target`` on a compatible x86_64 AVX2 host.
An incompatible host or unsupported realization is rejected rather than counted
as successful selected execution.

To compile, check outputs and measure a top candidate, append:

.. code-block:: bash

   # Append these options to the target-aware tuning command above:
   --measure-top=1 \
   --measurement-inputs=test/Tuning/Inputs/issue129/measurement_inputs.json

The version-1 fixture declares ordered inputs/outputs with dtype, rank-two shape
and data (scalar fill or element array), output tolerances, warmups and repeats.
Ports are validated against the compiled ``KernelAbi``. Output correctness is
checked before accepting the median timed result. A mismatched fixture rejects
the candidate; its shape/ports must match that particular instantiated source.

Observations are written to ``<mapping-report>.measurements.json`` (or beside
schedule output when no report is requested). They carry source/binding/plan,
target/machine, ABI and execution identities. The static JSON report remains
byte-identical to the same static-only run unless persistence is requested.

To persist verified raw samples and allow exact reuse, also append:

.. code-block:: bash

   --measurement-store=measurements --measurement-reuse=exact

Both options are opt-in: the default creates no store and reuse defaults to
``off``. A store requires ``--measure-top > 0`` and a valid fixture. Only an
exact match of the full source, bindings, plan, target, compiler, backend, ABI,
host environment, protocol and fixture/verifier identity can reuse a record.
The current executable must still compile, pass host/ABI checks, invoke once
and verify its outputs. That verification invocation is not timed. Changes to
fixture data, expected values or tolerances invalidate reuse. The CLI records
observed CPU/features, allowed CPU affinity where available, and uncontrolled
clock policy; it does not pin threads or control CPU frequency.

The report and measurement sidecar expose ``measurement_record_hits``,
``measurement_record_misses``, ``measurement_records_written`` and
``measurement_attempts`` separately. Attempts count timing-provider calls;
hits do not consume that count. Candidate traversal and ``measure-top`` bounds
still apply. Sidecar latency origins are ``measured_runtime`` or
``measured_record``; static candidate metrics retain their existing static
origins (the session origin is ``predicted_static``). A record supplies
whole-kernel latency and, when the source declares an operation count, a
derived measured throughput; it never supplies event-level cycles.

Measured throughput is the workload's declared operation count divided by the
verified median latency, where one FLOP per nanosecond is one GFLOP/s. The
contraction family declares ``2 * M * N * K`` FLOPs per right-hand arm with
provenance ``contraction-2mnk-v1``; the count reads the workload extents, never
a tile-narrowed or padded plan. A family with no canonical count — the
elementwise family, or a contraction with a symbolic extent — omits the
``measured_gflops`` key rather than writing zero, and a ``measured_gflops``
objective then leaves the candidate unrankable with a diagnostic naming the
missing count. The persisted record carries the count and its provenance; a
record whose count no longer matches the current workload is a miss, not reused.

For API users, ``measureDetailed`` returns raw samples and aggregate metrics;
it is mutually exclusive with the existing aggregate ``measure`` callback.
Persistence requires explicit protocol, environment and verification metadata.
Aggregate providers remain supported but cannot write reusable sample records.
The borrowed store must outlive the synchronous session; ``recordSink`` observes
only successful durable writes. Corrupt records and store I/O failures are
errors. Use :doc:`validation` to compare held-out predictions by regime. Calibration
and automatic fitting remain separate work.

Options and ranking
-------------------

* ``--mapping-target`` selects a registered target package; ``--mapping-root``
  contains its ``machines/`` and ``mapping/`` files.
* ``--mapping-mode=deterministic|beam|exact`` selects covering search. Exact mode
  is bounded and reports caps; beam is heuristic.
* ``--search=grid|random``, ``--seed`` and ``--max-candidates`` control generation.
  Zero candidate cap requests the finite domain; start with a small cap.
* ``--top-k`` limits retained records; ``--perf-level=0|1`` selects static analysis
  in compatibility mode. Target-aware mode evaluates the complete selected plan.
* Explicit ``-M``, ``-N``, ``-K`` and dtype options must agree with the chosen
  contraction source and binding contract; the semantic source is not replaced by
  the workload label. They are rejected for a non-contraction adapter, whose
  contract supplies the shape.
* ``--source-adapter`` names the registered family explicitly; otherwise exactly
  one adapter must accept the selected root.
* ``--shape-profile`` supplies explicit observations for symbolic semantic-source
  tuning; see :ref:`dynamic shape analysis <dynamic-shapes-analysis>` for schema
  validation and report fields.

The objective comes from ``micro.objective``. Unknown metrics are diagnosed;
missing measurement metrics are unavailable, not zero-cost winners. Reports
retain metric origins and rejection reasons. Static cycles/traffic parity is
verified separately from calibrated prediction. An empty accepted set can still
produce a successful session/output operation; inspect rejection counts.

Persistence and compatibility
-----------------------------

Schedule YAML uses schema 2 and is distinct from the legacy JSON
``schedules/schedule_db.json``. Use target-aware JSON reports and candidate
artifacts for complete bindings/selected plans and frozen replay; do not infer
complete mapped provenance from compatibility YAML alone.

Without ``--mapping-target``, Micro mode synthesizes compatibility workloads.
Without ``--input``, the legacy fixed shape grid writes up to three JSON entries
with predicted schedules and no measured throughput. ``--dry-run`` previews the
grid and still writes it. Neither mode establishes the fastest executable for
arbitrary original source.

.. code-block:: bash

   build/bin/llk-tune -M=8 -N=64 -K=64 --dry-run -o=build/tutorial/legacy.json

Implementation references: :source:`mapped tuning session <include/LLK/Conversion/MicroMapping/MappedTuningSession.h>`,
:source:`candidate instantiation <include/LLK/Conversion/MicroMapping/CandidateInstantiation.h>`,
:source:`CLI <tools/llk-tune/llk-tune.cpp>`,
:source:`CLI integration tests <test/Tuning/mapped_tune_cli.py>` and
:source:`generic source CLI tests <test/Tuning/generic_tune_cli.py>`.
