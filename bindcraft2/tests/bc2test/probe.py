"""Device sanity check and micro-benchmarks for one GCD. Prints one JSON line.

Run inside the container:  python -m bc2test.probe
"""
import json
import time


def timed(function, *arguments, repeat=5) -> float:
    function(*arguments).block_until_ready()  # compile and warm up
    started = time.perf_counter()
    for _ in range(repeat):
        result = function(*arguments)
    result.block_until_ready()
    return (time.perf_counter() - started) / repeat


def main() -> None:
    import jax
    import jax.numpy as jnp

    devices = jax.devices()
    device = devices[0]
    stats = {}
    try:
        stats = device.memory_stats() or {}
    except Exception:
        pass
    matmul = jax.jit(lambda left, right: left @ right)
    size = 8192
    left = jnp.ones((size, size), jnp.bfloat16)
    first = time.perf_counter()
    matmul(left, left).block_until_ready()
    first_jit_s = time.perf_counter() - first
    bf16 = 2 * size ** 3 / timed(matmul, left, left) / 1e12
    f32_left = jnp.ones((4096, 4096), jnp.float32)
    f32 = 2 * 4096 ** 3 / timed(matmul, f32_left, f32_left) / 1e12
    vector = jnp.ones((1 << 28,), jnp.float32)  # 1 GiB read + 1 GiB write
    scale = jax.jit(lambda values: values * 1.0001)
    copy = 2 * vector.nbytes / timed(scale, vector) / 1e9
    print(json.dumps({
        'platform': device.platform, 'device_kind': getattr(device, 'device_kind', ''), 'device_count': len(devices),
        'bytes_limit_gib': round(stats.get('bytes_limit', 0) / (1 << 30), 2), 'first_jit_s': round(first_jit_s, 2),
        'gemm_bf16_tflops': round(bf16, 1), 'gemm_f32_tflops': round(f32, 1), 'copy_gb_per_s': round(copy, 1),
    }))


if __name__ == '__main__':
    main()
