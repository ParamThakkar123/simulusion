"""Run :mod:`simulusion.benchmarks.vector_env_speed` from a checkout.

python scripts/benchmark_vector_env_speed.py --env CartPole-v1 --num-envs 1 2 4 8
"""

from simulusion.benchmarks.vector_env_speed import main

if __name__ == "__main__":
    main()
