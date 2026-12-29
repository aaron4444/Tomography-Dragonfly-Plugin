# Copies the plugin into Dragonfly's plugin folder for this user. Restart Dragonfly afterwards.
#   -Operators <folder>   your Tomviz-HXN-Functions folder (can also be chosen in the panel)
param([string]$Operators)
$ErrorActionPreference = 'Stop'
$name = 'HXNTomography_4e0b7c52a9d34f6f8c1d2b7a6e93f051'
$roots = @(Get-ChildItem "$env:LOCALAPPDATA\Comet\Dragonfly*\pythonUserExtensions\Plugins" -Directory -ErrorAction SilentlyContinue)
if (-not $roots) { throw 'No Dragonfly user folder found. Start Dragonfly once, then run this again.' }
foreach ($root in $roots) {
    $target = Join-Path $root.FullName $name
    New-Item -ItemType Directory -Force $target | Out-Null
    Copy-Item "$PSScriptRoot\$name\*.py" $target -Force
    Copy-Item "$PSScriptRoot\$name\own_operators", "$PSScriptRoot\$name\presets" $target -Recurse -Force
    "Installed in $target"
}
if ($Operators) {
    if (-not (Test-Path "$Operators\local-operators")) {
        throw "No local-operators folder in $Operators. Run its setup_operators.py first."
    }
    $file = Join-Path $HOME '.hxn_tomography_dragonfly.json'
    $settings = if (Test-Path $file) { Get-Content $file -Raw -Encoding UTF8 | ConvertFrom-Json } else { [pscustomobject]@{} }
    $settings | Add-Member -NotePropertyName repo -NotePropertyValue (Resolve-Path $Operators).Path -Force
    $settings | ConvertTo-Json | Set-Content $file -Encoding UTF8
    "Operators: $Operators"
}
