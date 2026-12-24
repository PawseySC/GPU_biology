#!/bin/bash -l
# One-time setup on a node WITH internet access (login or data-mover node), before submitting the test jobs.
#   bash prepare.sh [--with-pytest]
#
#   1. pulls the Singularity image if it is not there yet
#   2. downloads the default OpenFold3 weights into $OPENFOLD_CACHE (setup_openfold)
#   3. --with-pytest: installs pytest and plugins into $OPENFOLD_CACHE/pytest_overlay so the
#      upstream test suite can run (pytest is not part of the image)
TEST_ROOT="${TEST_ROOT:-$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")" && pwd)}"
SUITE=prepare
source "$TEST_ROOT/common.sh"

if [[ -f "$SIF" ]]; then
    echo "image present: $SIF"
else
    echo "pulling $IMAGE_URI"
    (cd "$(dirname "$SIF")" && singularity pull "$(basename "$SIF")" "$IMAGE_URI") || exit 1
fi

if find "$OPENFOLD_CACHE" -name '*.pt' -size +100M 2>/dev/null | grep -q .; then
    echo "weights already in $OPENFOLD_CACHE"
else
    cfg="$OPENFOLD_CACHE/setup_input.json"
    printf '{"openfold_cache": "%s", "param_directory": "%s", "selected_parameters": "default", "run_integration_tests": false}\n' \
        "$OPENFOLD_CACHE" "$OPENFOLD_CACHE" > "$cfg"
    echo "downloading weights with setup_openfold --config $cfg"
    # --writable-tmpfs: setup also refreshes the Biotite CCD file inside site-packages, which is read-only in a .sif
    singularity exec --writable-tmpfs --bind "$BIND_ARG" "$SIF" setup_openfold --config "$cfg" \
        || echo "setup_openfold exited non-zero; checking whether the weights arrived anyway"
fi
if ! find "$OPENFOLD_CACHE" -name '*.pt' -size +100M | grep -q .; then
    echo "ERROR: no checkpoint (*.pt) found under $OPENFOLD_CACHE"
    exit 1
fi
find "$OPENFOLD_CACHE" -name '*.pt' -size +100M -exec ls -lh {} +

if [[ "${1:-}" == "--with-pytest" ]]; then
    overlay="$OPENFOLD_CACHE/pytest_overlay"
    echo "installing pytest into $overlay"
    "${SIF_EXEC[@]}" "$PY" -m pip install --quiet --target "$overlay" \
        pytest pytest-xdist pytest-cov pytest-benchmark pytest-regressions pytest-vcr || exit 1
fi

echo
echo "Ready. Next:  cd $TEST_ROOT && sbatch -A \${PAWSEYPROJECT}-gpu run_single_gpu.sh"
