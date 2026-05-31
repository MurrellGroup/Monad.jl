# Monad

[![Build Status](https://github.com/MurrellGroup/Monad.jl/actions/workflows/CI.yml/badge.svg?branch=main)](https://github.com/MurrellGroup/Monad.jl/actions/workflows/CI.yml?query=branch%3Amain)
[![Coverage](https://codecov.io/gh/MurrellGroup/Monad.jl/branch/main/graph/badge.svg)](https://codecov.io/gh/MurrellGroup/Monad.jl)

```julia
using Pkg
Registry.add(url="https://github.com/MurrellGroup/MurrellGroupRegistry")
Pkg.activate(temp=true)
Pkg.add(url="https://github.com/MurrellGroup/Monad.jl")

using Monad
model, tknz = Monad.load_monad();
Monad.generate(model, tknz, "Can we just code LLMs in Julia instead?")
```
