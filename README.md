# Install

## Termux

```bash
pkg i make pkg-config clang blas-openblas
# no need as gcc is symlink to clang
export CC=clang

# python
pkg i python-numpy
```

---

```bash
make
```

# Run

```bash
make bench
```
