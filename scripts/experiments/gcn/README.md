# GCNScheduler transfer study

[Read the four-page report](results/SAGA-GCN.pdf) or inspect the [per-cell results](results/cells.csv).

Run from this directory after installing SAGA with development dependencies. The study used Python 3.12, NumPy 2.3.5, WfCommons 1.6 and a C++17 compiler on Linux. The scripts use fork-based multiprocessing. Training and inference in the library do not require multiprocessing, a compiler or WfCommons.

    export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONHASHSEED=0
    python workflows.py
    g++ -std=c++17 -O3 -shared -fPIC exact.cpp -o exact.so
    python generate.py
    python verify.py
    python train.py
    python bench.py
    python summarize.py

To replay from frozen labels, extract data.jsonl from the accompanying experiment archive, then start at train.py. To retime the saved weights, start at bench.py with data.jsonl and weights/ in this directory. The archived inputs are authoritative because recipe generation may vary across WfCommons versions. The generated artifacts are separate from the package.

## Design

Random DAGs, fork-join, generated WfCommons Montage and SAGA RIoTBench STATS each provide 224 training, 24 validation and 40 test graphs with nine tasks. Montage uses seven connected tasks plus common endpoints. For a second evaluation use 40 instances per family with 41 random tasks, eight successive width-four fork-join stages, complete generated Montage workflows with endpoints, or a mixture of four RIoTBench application types. Application weights are log-scaled and rounded separately within each graph. Values represent controlled costs, not physical runtimes. One four-processor platform is used throughout.

HEFT is the SAGA implementation. The experiment explicitly enumerates the 72 chapter configurations in policies.py. Descent implements the fixed-order Section 3.4 neighborhood seeded by SAGA HEFT without importing a separate pending change. The exact labeler exploits positive integer weights, processor speeds and link rates specific to this study. It explores chronological orders with integer arithmetic in ticks of 1/1386, eliminating symmetric ties by task index. For any fixed feasible local orders the earliest schedule has a chronological traversal, and no later placement can improve that schedule. Bounds use the fastest remaining precedence path without transfers. verify.py compares against independent exhaustive enumeration. No optimality claim applies to the larger evaluation graphs.

Each source and teacher is trained with three random seeds. Labels specify only assignments. Times are per-instance median process CPU milliseconds after one warm-up, over three timed calls in randomized order. Rank caches are cleared. Every returned schedule is checked. In summary.csv the cross rows average across the three other training sources for each target and across seeds. relHEFT and relCPOP are averages of paired makespan ratios. A value below one favors the row method.

Run `python tables.py` to compute intervals by paired resampling of test graphs within each target family. The four sources use the same test set. Average the seeds before resampling, preserving all source and teacher comparisons on a given instance. Intervals condition on the fitted weights.

## Findings

For matched nine-task families, the best-of-72 student attained a mean paired makespan ratio of 0.966 to HEFT. When its training family was excluded from the target, this became 1.051. In the second evaluation the lowest cross-family ratio was 1.396 for the exact student. It scheduled in 3.37 ms compared with 5.32 ms for HEFT and 11.38 ms for CPOP. This study gives no basis for selecting a default checkpoint.

The workflow adapter uses the WfCommons generator directly to read task runtimes and matched output/input file sizes. RIoTBench costs are sampled from SAGA's modeled dataflows. Within each workflow, log work is linearly mapped to 1–10, log volumes to 1–12, then rounded and the volumes doubled. Common Montage endpoints have unit work and volume 2 on added arcs. These transformations control the numerical range. The study is not a measurement of native application latency.
