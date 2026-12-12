# API

```@docs
DRTools
```

## Estimators

Each estimator has an allocating form, which creates a workspace on every call, and an in-place form (`!`) that
works in a preallocated workspace. On the CPU, the in-place form does not allocate.

```@docs
diagonal_preconditioner
diagonal_preconditioner!
probe
probe!
λmax_gershgorin
λmax_gershgorin!
λmax_lanczos
λmax_lanczos!
```

## Workspaces

```@docs
ProbeWorkspace
LanczosWorkspace
```

## Internals

Helpers and KernelAbstractions kernels, not exported. A field is an array or a tuple of arrays, and is handled
internally as a tuple of components.

```@autodocs
Modules = [DRTools]
Public  = false
```
