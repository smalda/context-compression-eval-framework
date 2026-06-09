# vendored_pcc

This directory is intentionally empty in the public release.

At construction time, the upstream PCC repository
(`https://github.com/Xnhyacinth/PCC`) is cloned here under its MIT license.
The patch in `../patches/train.py.patch` is applied after cloning.

To populate this directory, run:

```bash
git clone https://github.com/Xnhyacinth/PCC applications/methods/pcc/vendored_pcc
cd applications/methods/pcc/vendored_pcc
git apply ../patches/train.py.patch
```

**Attribution:** PCC is developed by Xnhyacinth et al. and released under
the MIT License. This project uses PCC as an evaluation subject; no claims
are made about ownership of the upstream architecture.
