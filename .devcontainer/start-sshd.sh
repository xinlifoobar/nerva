#!/usr/bin/env bash
# Starts sshd for `ssh nerva-dev`. Runs on every container start (postStartCommand).
# Keys come from the host folder %USERPROFILE%\.ssh\nerva-dev, created by init-host.ps1
# and mounted read-only at ~/.nerva-ssh.
set -euo pipefail

keys="$HOME/.nerva-ssh"
host_key=/etc/ssh/ssh_host_nerva_ed25519_key

# sshd rejects keys with open permissions, and Windows bind mounts show 0777.
sudo install -m 600 -o root -g root "$keys/host_ed25519" "$host_key"
install -d -m 700 "$HOME/.ssh"
install -m 600 "$keys/id_ed25519.pub" "$HOME/.ssh/authorized_keys"

# SSH sessions get the container's environment (cargo, CUDA, HF_HOME,
# CLAUDE_CONFIG_DIR) from /etc/environment, which the common-utils feature writes.
sudo mkdir -p /run/sshd
if ! pgrep -x sshd > /dev/null; then
    sudo /usr/sbin/sshd -p 2222 -h "$host_key" \
        -o PasswordAuthentication=no \
        -o KbdInteractiveAuthentication=no \
        -o PermitRootLogin=no \
        -o AllowUsers=vscode
fi
