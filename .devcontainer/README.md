# Dev container

A Linux development environment for Nerva with NVIDIA GPU access, built for
Docker Desktop on Windows. It includes the pinned Rust toolchain, the CUDA 12.8
toolkit, the Hugging Face CLI (`hf`), the GitHub CLI (`gh`) and Claude Code
(`claude`), and VS Code gets the Rust and Python extensions. You can open it
in VS Code or connect over SSH as `nerva-dev`, for example from Claude Desktop.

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
| `%USERPROFILE%\.claude` | `/home/vscode/.claude` (`CLAUDE_CONFIG_DIR`) | Claude Code login, settings, skills and history |
| `%USERPROFILE%\.ssh\nerva-dev` | `/home/vscode/.nerva-ssh` (read-only) | SSH keys for `nerva-dev` |
| `%USERPROFILE%\.nerva-dev\host` | `/home/vscode/.nerva-host` (read-only) | copies of the host's git and gh settings (see below) |
| `%USERPROFILE%\.nerva-dev\agent` | `/home/vscode/.nerva-agent` | GitHub App key and token script for the PR bot (see below) |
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

## Claude Code

`claude` is installed when the container is created and uses your Windows
login from `%USERPROFILE%\.claude\.credentials.json`, so there is no separate
sign-in. `CLAUDE_CONFIG_DIR` points at the mounted folder, so the container keeps
its own state file at `%USERPROFILE%\.claude\.claude.json` and never writes the
host's `%USERPROFILE%\.claude.json`. The first start in the container shows the
first-run setup screens once.

Things to know about sharing the folder:

- Settings, skills and plugins in it are shared with the host. Hooks, status
  lines or MCP servers that run Windows commands will fail inside the container.
- Both sides use the same OAuth token file. If you are asked to sign in again
  on one side, sign in there; the other side picks up the new token.
- The container can read your Claude credentials. Only run code you trust in it.

## Git and GitHub CLI

The container uses your Windows git and `gh` settings, refreshed on every
container start:

1. `init-host.ps1` copies `%USERPROFILE%\.gitconfig`,
   `%APPDATA%\GitHub CLI\config.yml` and the token from `gh auth token` into
   `%USERPROFILE%\.nerva-dev\host`. A file is removed there when the host has
   none, for example after `gh auth logout`.
2. `sync-host-config.sh` regenerates `~/.gitconfig` in the container. It includes
   the host copy, then replaces the Windows-only settings: the editor (VS Code in
   VS Code terminals, `vi` over SSH), `safe.directory` for the workspace, and the
   GitHub credential helper (`gh auth git-credential`). It copies the gh config and
   runs `gh auth login --with-token`, so `git push` to GitHub and `gh` work without
   a separate sign-in.

Things to know:

- `git config --global` writes to the regenerated `~/.gitconfig` and is lost on
  the next start. Put container-only settings in `~/.gitconfig.local`, which is
  included last.
- Changes on the host apply after the container restarts.
- The gh token is stored in plain text in `%USERPROFILE%\.nerva-dev\host\gh-token`
  and in the container's `~/.config/gh/hosts.yml`. As with the Claude
  credentials, only run code you trust in the container.
- If the GitHub login fails at start (for example without network), the start
  continues; run `gh auth login` in the container or restart it.

## PR bot identity (`~/.nerva-agent`)

Coding agents open pull requests as a GitHub App instead of as you, so that you
review and merge them from your own account. The App's private key and the script
that turns it into a short-lived token are not part of the repository. They live in
`%USERPROFILE%\.nerva-dev\agent` on the host, mounted at `~/.nerva-agent`, so they
survive container rebuilds. The folder is created empty; the container works
without the App, and `git` and `gh` then act as you.

The container can read the private key. As with the other credentials, only run
code you trust in it.

## SSH (`ssh nerva-dev`)

On every start, `init-host.ps1` (run on Windows as `initializeCommand`) sets up
one fixed SSH entry for this repository:

- `%USERPROFILE%\.ssh\nerva-dev\` holds a client key (`id_ed25519`) and the
  container's host key (`host_ed25519`). Both are created once and reused, so the
  host key does not change when the container is rebuilt. Your other SSH keys are
  not mounted.
- `%USERPROFILE%\.ssh\config` gets a managed `Host nerva-dev` block (between
  `# >>> nerva-dev` and `# <<< nerva-dev` markers) that is rewritten each time.

Inside the container, `start-sshd.sh` runs sshd on port 2222, published only on
`127.0.0.1:22222` on the host. Only key login as `vscode` is allowed. The
container is named `nerva-dev`, so only one can run per machine: stop the old
one before opening this repository from a second checkout.

```bash
ssh nerva-dev
```

In Claude Desktop, add an SSH connection with the host `nerva-dev`. To use another
port, set `NERVA_DEV_SSH_PORT` and rebuild the container.
