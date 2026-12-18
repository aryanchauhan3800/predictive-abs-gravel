# Final experiment source

These two files match the M7.4 archive byte for byte. The Python worker embeds the C++ program, numerical model parameters and terrain vote distributions so it can run offline. The separate [plant.cpp](plant.cpp) is the human-readable copy of the exact simulator that the worker writes at runtime. Changing the separate copy alone has no effect on the worker.

| Implementation | What to inspect |
| --- | --- |
| [Grip prediction and memory](experiment.py#L1-L685) | Frozen model inference, delayed feedback and retrieval |
| [Forecast timing](experiment.py#L4112-L4236) | Available observations, sensor draws and entry pairing |
| [Risk estimation and choice](experiment.py#L4237-L4428) | Feature basis, ridge and logistic fits, cost and ABS fallback |
| [Design and checks](experiment.py#L4429-L4634) | Allowed inputs, candidate actions, random streams and invariants |
| [Analysis](experiment.py#L4641-L4784) | Road grouping, bootstrap intervals and comparison tables |
| [Execution](experiment.py#L5285) | Fitting, validation, checkpointing and evaluation |
| [Wheel model](plant.cpp) | Brake torque, slip feedback, load transfer, force curves and integration |

Use [the reproduction guide](../docs/reproduce.md) for commands. This implementation is an offline research simulation with no vehicle interface.
