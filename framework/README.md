# Framework

A small library of task-agnostic, method-agnostic abstractions for evaluating
context-compression methods under identical experimental conditions.

## Interfaces

### `CompressionMethod` (`framework/core/method.py`)

Subclass this to plug in a new compression method. Implement exactly two
methods:

```python
def compress(self, context: str) -> CompressedContext:
    # Turn the raw context string into an opaque payload + metadata dict.
    ...

def generate(self, compressed: CompressedContext, query: str, gen_kwargs: dict) -> tuple[str, dict]:
    # Condition a decoder on the compressed context + query.
    # Return (output_text, telemetry_dict).
    ...
```

`CompressedContext.payload` is opaque: it can be a `torch.Tensor` of soft-prompt
embeddings (latent compression) or a plain `str` (truncation). The framework
never inspects it.

### `Task` and `Sample` (`framework/core/task.py`)

Subclass `Task` and implement `__iter__` to yield `Sample` objects. Set
`hierarchical_axes` to the meta-key axes present in your samples (e.g.
`["problem_id", "language"]`).

### `make_eval_set` (`framework/core/eval_set.py`)

The mandatory entry point for any evaluation:

```python
eval_set = make_eval_set(
    dataset=my_task,
    train_set=train_task,   # or None — filters out train-overlap rows
    iid_on=["problem_id"],  # MUST be explicit; see below
    prompt_format=PromptFormat(chat_template="llama3_instruct", scaffolding="..."),
    architecture_strata=["truncation_status"],  # optional
)
```

`iid_on` controls which meta-axis defines independent evaluation units. It
**must** be passed explicitly. If you omit it on a task that declares
`hierarchical_axes`, the call raises `IIDStratificationNotSpecified` with the
list of detected axes.

`iid_on=[]` (row-shuffled) is valid but must be explicit — the framework
refuses to default-fill. Two `make_eval_set` calls on the same dataset with
different `iid_on` values produce different eval sets answering different
statistical questions.

When `train_set` is provided, any sample whose `iid_on` axis value appears in
the training set is excluded from the eval set, enforcing disjoint splits.

### `Runner` (`framework/core/runner.py`)

```python
runner = Runner(output_dir="results/my_run")
out_path = runner.run(method, eval_set, gen_kwargs={"max_new_tokens": 512})
```

Writes one JSONL record per sample. Each record carries `output_text`,
per-sample timing, compressed-context metadata, and the full eval-set
declarations — so result files are self-describing.

## Statistical utilities (`framework/stats/`)

One module per primitive, matching the statistical methodology in the thesis:

| Module | Function | Purpose |
|---|---|---|
| `wilson` | `wilson_ci(k, n)` | 95% CI for a single proportion |
| `newcombe` | `newcombe_difference_ci(k1,n1,k2,n2)` | 95% CI for a difference |
| `newcombe` | `two_proportion_z_test(k1,n1,k2,n2)` | Two-sided z-test |
| `holm` | `holm_bonferroni(p_values_dict)` | Family-wise correction |
| `cluster_bootstrap` | `cluster_bootstrap_ci(obs, clusters)` | Cluster-aware CI |

The cluster bootstrap takes the clustering axis as a parameter (e.g.
`clusters=[s.meta["problem_id"] for s in eval_set.samples]`), not hardcoded
to any specific column.

## What the framework guarantees

When two methods are evaluated through `Runner.run` on the same `EvalSet`,
they run under identical conditions:
- Same `prompt_format` (chat template + scaffolding)
- Same `iid_on` declaration (same independence axis for statistics)
- Same `architecture_strata` reporting axes
- Same `gen_kwargs` (decoding hyperparameters)

`Runner.compare(method_a, method_b, eval_set)` validates the prompt-format
match before any comparison is attempted.

## Starting point

See `framework/examples/minimal_method.py` for a ~30-line implementation and
`framework/examples/minimal_task.py` for a matching task.
