# Windows: build and test Rust + PyO3 without installing a wheel globally.
param([switch]$Examples)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$originalPath = $env:Path
$originalCargo = $env:CARGO_HOME
$originalRustup = $env:RUSTUP_HOME
$originalPython = $env:PYTHONPATH
$originalTarget = $env:CARGO_TARGET_DIR

function Invoke-ProjectCheck {
    param([string]$Command, [string[]]$Arguments)
    & $Command @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw "$Command $Arguments exited with code $LASTEXITCODE"
    }
}

Push-Location -LiteralPath $root
try {
    if (Test-Path -LiteralPath "$root\.rust-local\cargo\bin\cargo.exe") {
        $env:CARGO_HOME = "$root\.rust-local\cargo"
        $env:RUSTUP_HOME = "$root\.rust-local\rustup"
        $env:Path = "$env:CARGO_HOME\bin;$env:Path"
    }
    $env:CARGO_TARGET_DIR = "$root\target"
    Invoke-ProjectCheck cargo @("fmt", "--all", "--", "--check")
    Invoke-ProjectCheck cargo @("clippy", "--locked", "--workspace", "--features", "tf-python/bindings", "--all-targets", "--", "-D", "warnings")
    Invoke-ProjectCheck cargo @("test", "--locked", "--workspace", "--exclude", "tf-python")
    Invoke-ProjectCheck cargo @("build", "--locked", "-p", "tf-python", "--features", "extension-module")

    $env:PYTHONPATH = "$root\target\python"
    $package = "$env:PYTHONPATH\tensorflow_rs"
    New-Item -ItemType Directory -Path $package -Force | Out-Null
    Copy-Item -LiteralPath "crates\tf-python\python\tensorflow_rs\__init__.py" -Destination $package -Force
    Copy-Item -LiteralPath "target\debug\_tensorflow_rs.dll" -Destination "$package\_tensorflow_rs.pyd" -Force
    Invoke-ProjectCheck python @("crates\tf-python\tests\test_tensorflow_rs.py")
    Invoke-ProjectCheck python @("crates\tf-python\tests\test_contracts.py")
    if ($Examples) {
        Invoke-ProjectCheck cargo @("run", "--locked", "-p", "tf-rs", "--example", "residual_cnn")
        Invoke-ProjectCheck python @("crates\tf-python\examples\residual_cnn.py")
    }
} finally {
    Pop-Location
    $env:Path = $originalPath
    $env:CARGO_HOME = $originalCargo
    $env:RUSTUP_HOME = $originalRustup
    $env:PYTHONPATH = $originalPython
    $env:CARGO_TARGET_DIR = $originalTarget
}
