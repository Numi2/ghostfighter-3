# Test log

Default lightweight suite:

```text
11 passed, 7 skipped in 7.53s
```

MuJoCo integration shards:

```text
tests/test_mjcf_duel.py tests/test_model_builder.py: 3 passed in 0.89s
tests/test_env.py tests/test_shield.py tests/test_env_smoke.py: 3 passed in 0.91s
tests/test_training.py tests/test_pipeline.py: 2 passed, 6 warnings in 3.49s
```

The default suite skips MuJoCo integration unless `RUN_MUJOCO_TESTS=1` is set, so CPU-only CI can verify the self-play/vectorized stack without OpenGL or MuJoCo runtime pressure.
