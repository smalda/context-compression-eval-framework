# Framework examples

Two minimal hello-world implementations, each under 50 lines.

## `minimal_method.py`

Implements `TruncateToNTokens`, a hard-truncation `CompressionMethod` that
keeps the first N whitespace-split tokens and returns a plain-string payload.
Run it:

```bash
python -m framework.examples.minimal_method
```

## `minimal_task.py`

Implements `TinyProseTask`, a toy prose-reconstruction `Task` over two
hard-coded passages. Shows how to subclass `Task`, set `hierarchical_axes`,
and pass the result to `make_eval_set`.  Run it:

```bash
python -m framework.examples.minimal_task
```

## Adding your own method

Copy `minimal_method.py`, rename the class, and implement two methods:

```python
def compress(self, context: str) -> CompressedContext: ...
def generate(self, compressed: CompressedContext, query: str, gen_kwargs: dict) -> tuple[str, dict]: ...
```

The payload in `CompressedContext` can be anything — a `torch.Tensor` of
soft-prompt embeddings, a plain string, or a tuple. Only your `generate`
method reads it, so the framework never needs to interpret it.
