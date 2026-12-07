#!/bin/bash
#SBATCH --job-name=DESClusterTests
#SBATCH --output=%x-%j.out
#SBATCH --error=%x-%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=12
#SBATCH --ntasks-per-node=12
#SBATCH --cpus-per-task=8
#SBATCH --exclusive
#SBATCH --time=08:00:00
#SBATCH --export=ALL

# Submit from an activated Cocoa/: sbatch projects/des_cluster/tests/data_vector/run_uofa.sbatch
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the Cocoa directory}"
: "${ROOTDIR:?Source start_cocoa.sh before submitting}"
: "${CONDA_PREFIX:?Activate Cocoa before submitting}"
: "${SLURM_JOB_ID:?Run this script under SLURM}"
driver="projects/des_cluster/tests/data_vector/test_accuracy.py"
native="projects/des_cluster/tests/data_vector/test_native_integration_accuracy.py"
fom="projects/des_cluster/tests/check_fom_convergence.py"
test -f "$driver"
test -x "$CONDA_PREFIX/bin/mpirun"

output_root="$PWD/projects/des_cluster/chains/mpi_accuracy"
mkdir -p "$output_root" "$PWD/projects/des_cluster/chains"
command -v flock >/dev/null || { echo "flock is required" >&2; exit 2; }
exec 9>"$PWD/projects/des_cluster/chains/.uofa_project_test.lock"
flock -n 9 || { echo "Another project test job is running" >&2; exit 2; }
run_dir="$output_root/$SLURM_JOB_ID"
mkdir "$run_dir"
echo "DES Cluster results: $run_dir"

export PYTHONPATH="${PYTHONPATH:-}" LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}"
export COBAYA_NOMPI=1 OMP_DYNAMIC=FALSE OMP_PROC_BIND=close OMP_PLACES=cores
export OPENBLAS_NUM_THREADS=1 OPENBLAS_DEFAULT_NUM_THREADS=1
export MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 BLIS_NUM_THREADS=1
unset OMPI_MCA_btl_tcp_if_include

run_mpi() {
  local ranks="$1"
  shift
  "$CONDA_PREFIX/bin/mpirun" -n "$ranks" --oversubscribe \
    --mca pml ob1 --mca btl vader,tcp,self --mca mpi_yield_when_idle 1 \
    --bind-to core --map-by "numa:pe=${OMP_NUM_THREADS}" \
    -x PATH -x LD_LIBRARY_PATH -x PYTHONPATH -x CONDA_PREFIX -x ROOTDIR \
    -x COBAYA_NOMPI -x COCOA_TEST_OMP_THREADS -x OMP_NUM_THREADS \
    -x OMP_THREAD_LIMIT -x OMP_DYNAMIC -x OMP_PROC_BIND -x OMP_PLACES \
    -x OPENBLAS_NUM_THREADS -x OPENBLAS_DEFAULT_NUM_THREADS \
    -x MKL_NUM_THREADS -x VECLIB_MAXIMUM_THREADS -x BLIS_NUM_THREADS \
    python -m mpi4py "$@"
}

export OMP_NUM_THREADS=4 OMP_THREAD_LIMIT=4 COCOA_TEST_OMP_THREADS=4
unset COBAYA_NOMPI
python -m pytest -s -v projects/des_cluster/tests/data_vector \
  -k 'not TestNativeIntegrationAccuracy and not TestFocusedNativeAccuracy and not e5'
printf '0\n' > "$run_dir/core_tests.rc"
export COBAYA_NOMPI=1

python "$native" --focused-output "$run_dir/focused"
test -s "$run_dir/focused/focused_cluster_6x2pt_N.txt"
export OMP_NUM_THREADS=8 OMP_THREAD_LIMIT=8 COCOA_TEST_OMP_THREADS=8
run_mpi "$SLURM_NTASKS" "$native" --native-mpi --native-output "$run_dir/native"
test -s "$run_dir/native/native_integration_selection.txt"
test -s "$run_dir/native/native_integration_candidates.png"
python "$native" --redraw-native "$run_dir/native"

export OMP_NUM_THREADS=4 OMP_THREAD_LIMIT=4 COCOA_TEST_OMP_THREADS=4
python projects/des_cluster/tests/data_vector/prepare_cost_points.py \
  --output "$run_dir/cost_points"
cost_args=(--config projects/des_cluster/EXAMPLE_EVALUATE5.yaml \
  --point "$run_dir/cost_points/point.yaml" \
  --timing-points "$run_dir/cost_points/timing_points.txt")
python "$driver" diagnose "${cost_args[@]}" --dry-run
run_mpi "$SLURM_NTASKS" "$driver" diagnose --mpi "${cost_args[@]}" \
  --output "$run_dir/cost_base"
test -s "$run_dir/cost_base/complete.rc"

# Accuracy-only finer grids do not contribute to the four-thread timing.
export OMP_NUM_THREADS=2 OMP_THREAD_LIMIT=2 COCOA_TEST_OMP_THREADS=2
python "$driver" diagnose "${cost_args[@]}" --reference-only-local 4 \
  --output "$run_dir/reference_local4"
python "$driver" diagnose "${cost_args[@]}" --reference-only-local 5 \
  --output "$run_dir/reference_local5"
export OMP_NUM_THREADS=4 OMP_THREAD_LIMIT=4 COCOA_TEST_OMP_THREADS=4
run_mpi 2 "$driver" diagnose --mpi "${cost_args[@]}" \
  --refine-from "$run_dir/cost_base" \
  --native-selection "$run_dir/native/native_integration_selection.txt" \
  --accuracy-only-anchor "$run_dir/reference_local4" \
  --accuracy-only-finer "$run_dir/reference_local5" \
  --output "$run_dir/cost_refined"
test -s "$run_dir/cost_refined/complete.rc"
test -s "$run_dir/cost_refined/accuracy_cost.png"

python projects/des_cluster/tests/data_vector/generate_photoz_convention_figure.py \
  --output-dir "$run_dir/photoz"
python projects/des_cluster/tests/data_vector/generate_fastpt_grid_record.py \
  --output-dir "$run_dir/fastpt"
test -s "$run_dir/photoz/photoz_zmid_dxi.png"
test -s "$run_dir/fastpt/fastpt_grid_comparison.json"

run_mpi 6 projects/des_cluster/tests/compare_emulator_camb.py --mpi --advisory \
  --output "$run_dir/emulator_comparison"
run_mpi 6 "$fom" --mpi --ladder radial_then_joint \
  --output "$run_dir/fom_ladder"
test -s "$run_dir/fom_ladder/fisher/fom_accuracy.tsv"
echo "Complete: $run_dir"
