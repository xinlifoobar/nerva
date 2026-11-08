# Dev container

A Linux development environment for Nerva with NVIDIA GPU access, built for
Docker Desktop on Windows. It includes the pinned Rust toolchain, the CUDA 12.8
toolkit and the Hugging Face CLI (`hf`).

## Host requirements (Windows)

- Docker Desktop with the WSL 2 backend.
- An NVIDIA GPU with a recent Windows driver (>= 570 for CUDA 12.8). No Linux
  driver or NVIDIA Container Toolkit is needed: Docker Desktop provides GPU
  support through WSL 2.
- VS Code with the Dev Containers extension, or the `@devcontainers/cli`.

Check that GPU passthrough works before opening the container:

```bash
docker run --rm --gpus=all nvidia/cuda:12.8.1-base-ubuntu24.04 nvidia-smi
```

The container always starts with `--gpus=all`, so it will not start on a machine
without an NVIDIA GPU.

## Resource limits

| Variable | Default | Docker flag |
|---|---|---|
| `NERVA_DEV_CPUS` | `8` | `--cpus` |
| `NERVA_DEV_MEMORY` | `16g` | `--memory` and `--memory-swap` (no swap) |
| `NERVA_DEV_SHM` | `2g` | `--shm-size` |

Set them as Windows user environment variables, then restart VS Code and rebuild
the container. For example, in PowerShell:

```powershell
[Environment]::SetEnvironmentVariable('NERVA_DEV_MEMORY', '24g', 'User')
```

These limits apply inside the Docker Desktop WSL 2 VM. That VM has its own
ceiling, set by `memory` and `processors` in `%USERPROFILE%\.wslconfig`, so the
container cannot use more than the VM has.

## Mounts

| Host | Container | Purpose |
|---|---|---|
| repository | `/workspaces/nerva` | source (bind mount) |
| `%USERPROFILE%\nerva-data` | `/data` | model weights and datasets |
| `%USERPROFILE%\.cache\huggingface` | `/home/vscode/.cache/huggingface` (`HF_HOME`) | shared Hugging Face cache and login token |
| volume `nerva-target` | `/workspaces/nerva/target` | build output |
| volume `nerva-cargo-registry` | `/usr/local/cargo/registry` | crate downloads |

The host folders are created automatically on first start. Build output and
the cargo registry live in Docker volumes because Windows bind mounts are slow
for many small files. To use a different data folder, change the `/data` entry
under `mounts` in `devcontainer.json`.

Models downloaded with `hf download` inside the container land in the shared
cache and are visible from Windows too. Because the cache is on a Windows bind
mount, reads are slower than from a Docker volume. For large models that you
load often, copy them to a Docker volume or into the WSL file system.
