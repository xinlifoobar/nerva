# Runs on the Windows host before the container is created (initializeCommand).
#
# 1. Creates the host folders that devcontainer.json bind-mounts, because a bind
#    mount fails if its source is missing.
# 2. Creates the SSH keys for `ssh nerva-dev` in %USERPROFILE%\.ssh\nerva-dev:
#    a client key and the container's host key. Both live on the host so the
#    host key stays the same across container rebuilds.
# 3. Writes a managed `Host nerva-dev` block into %USERPROFILE%\.ssh\config.
# 4. Copies the host's git and gh settings, plus the gh token, into
#    %USERPROFILE%\.nerva-dev\host, which the container reads on every start
#    (sync-host-config.sh). Copies instead of file mounts because a single-file
#    bind mount goes stale when git rewrites .gitconfig, and because gh on Windows
#    keeps its token in the Credential Manager, which the container cannot reach.
$ErrorActionPreference = 'Stop'

$userHome = $env:USERPROFILE
foreach ($d in 'nerva-data', '.cache\huggingface', '.claude', '.ssh\nerva-dev', '.nerva-dev\host', '.nerva-dev\agent') {
    New-Item -ItemType Directory -Force -Path (Join-Path $userHome $d) | Out-Null
}

$port = if ($env:NERVA_DEV_SSH_PORT) { $env:NERVA_DEV_SSH_PORT } else { '22222' }
$keyDir = Join-Path $userHome '.ssh\nerva-dev'

foreach ($name in 'id_ed25519', 'host_ed25519') {
    $key = Join-Path $keyDir $name
    if (-not (Test-Path $key)) {
        # '""' is how Windows PowerShell 5.1 passes an empty passphrase to a native exe.
        ssh-keygen -q -t ed25519 -N '""' -C "nerva-dev-$name" -f $key
        if ($LASTEXITCODE -ne 0) { throw "ssh-keygen failed for $key" }
    }
}

$utf8 = New-Object System.Text.UTF8Encoding($false)

# HostKeyAlias pins the host key to the name `nerva-dev`, not to 127.0.0.1:port.
$hostPub = (Get-Content (Join-Path $keyDir 'host_ed25519.pub') -Raw).Trim()
$knownHosts = "nerva-dev $(($hostPub -split ' ')[0..1] -join ' ')`n"
[IO.File]::WriteAllText((Join-Path $keyDir 'known_hosts'), $knownHosts, $utf8)

$keyDirFwd = $keyDir -replace '\\', '/'
$begin = '# >>> nerva-dev (managed by nerva/.devcontainer/init-host.ps1) >>>'
$end = '# <<< nerva-dev <<<'
$block = @"
$begin
Host nerva-dev
    HostName 127.0.0.1
    Port $port
    User vscode
    IdentityFile "$keyDirFwd/id_ed25519"
    IdentitiesOnly yes
    HostKeyAlias nerva-dev
    UserKnownHostsFile "$keyDirFwd/known_hosts"
$end
"@ -replace "`r`n", "`n"

$configPath = Join-Path $userHome '.ssh\config'
$config = if (Test-Path $configPath) { [IO.File]::ReadAllText($configPath) } else { '' }
$pattern = '(?s)' + [regex]::Escape($begin) + '.*?' + [regex]::Escape($end) + '\r?\n?'
$config = [regex]::Replace($config, $pattern, '')
if ($config.Length -gt 0 -and -not $config.EndsWith("`n")) { $config += "`n" }
[IO.File]::WriteAllText($configPath, $config + $block + "`n", $utf8)

# Host git and gh settings. Each file is removed when the host has none, so the
# container never keeps a stale copy.
$hostDir = Join-Path $userHome '.nerva-dev\host'
$copies = @{
    'gitconfig'     = Join-Path $userHome '.gitconfig'
    'gh-config.yml' = Join-Path $env:APPDATA 'GitHub CLI\config.yml'
}
foreach ($name in $copies.Keys) {
    $dest = Join-Path $hostDir $name
    if (Test-Path $copies[$name]) {
        Copy-Item -Force $copies[$name] $dest
    } else {
        Remove-Item -Force -ErrorAction SilentlyContinue $dest
    }
}

$tokenPath = Join-Path $hostDir 'gh-token'
$token = $null
if (Get-Command gh -ErrorAction SilentlyContinue) {
    $token = (gh auth token --hostname github.com 2>$null | Out-String).Trim()
    if ($LASTEXITCODE -ne 0) { $token = $null }
}
if ($token) {
    [IO.File]::WriteAllText($tokenPath, $token, $utf8)
} else {
    Remove-Item -Force -ErrorAction SilentlyContinue $tokenPath
}
