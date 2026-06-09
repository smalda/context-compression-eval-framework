# Applications

Task-specific and method-specific code that uses the framework abstractions.

```
applications/
├── methods/       ← CompressionMethod implementations (PCC, ICAE, truncation, uncompressed)
├── tasks/         ← Task implementations (HumanEvalFix, RunBugRun, FineWeb prose, QA)
└── data_prep/     ← Dataset download and preparation scripts
```

The framework (`framework/`) defines the interfaces; this layer implements
them for the specific tasks and models studied in the thesis.

For the interface contract, see `framework/README.md`.
For method details and selection guidance, see `applications/methods/README.md`.
For task loading and testing, see `applications/tasks/README.md`.
