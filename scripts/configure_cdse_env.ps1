[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
$ErrorActionPreference = "Stop"

$projectRoot = Split-Path -Parent $PSScriptRoot
$envFile = Join-Path $projectRoot ".env"
$venvPy = Join-Path $projectRoot ".venv\Scripts\python.exe"

if (-not (Test-Path $envFile)) { throw "Missing .env at $envFile" }
if (-not (Test-Path $venvPy)) { throw "Missing python at $venvPy" }

$user = Read-Host "Enter CDSE email/username (stored locally in .env only)"
$secPass = Read-Host "Enter CDSE password (hidden)" -AsSecureString
$bstr = [Runtime.InteropServices.Marshal]::SecureStringToBSTR($secPass)
try {
    $pass = [Runtime.InteropServices.Marshal]::PtrToStringAuto($bstr)
} finally {
    [Runtime.InteropServices.Marshal]::ZeroFreeBSTR($bstr)
}

$lines = Get-Content -Path $envFile -Encoding UTF8
$updated = foreach ($line in $lines) {
    if ($line -match '^\s*CDSE_USERNAME=') { "CDSE_USERNAME=$user" }
    elseif ($line -match '^\s*CDSE_PASSWORD=') { "CDSE_PASSWORD=$pass" }
    else { $line }
}
$utf8NoBom = New-Object System.Text.UTF8Encoding($false)
[System.IO.File]::WriteAllLines($envFile, $updated, $utf8NoBom)
$pass = $null
Write-Output "SAVED CDSE credentials locally to .env."

$pyCode = @"
from tso.config import load_settings
from tso.adapters.cdse import CDSEAdapter

s = load_settings()
cdse = CDSEAdapter(odata_base=s.sources.cdse.odata_base, token_url=s.sources.cdse.token_url)
tok = cdse.fetch_access_token(s.credentials.cdse_username, s.credentials.cdse_password)
print(f"CDSE_TOKEN_AUTH: OK (token_len={len(tok)})")
"@
$pyCode | & $venvPy -
