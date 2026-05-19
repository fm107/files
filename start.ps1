$ErrorActionPreference = "Stop"
Set-Location -Path $PSScriptRoot

function Write-Color {
    param(
        [string]$Text,
        [string]$Color = "White"
    )
    Write-Host $Text -ForegroundColor $Color
}

Write-Host ""
Write-Color "===============================================" Blue
Write-Color "   PuterAI Gateway - Starting Up" Blue
Write-Color "===============================================" Blue
Write-Host ""

$pythonCmd = Get-Command python -ErrorAction SilentlyContinue
if (-not $pythonCmd) {
    $pythonCmd = Get-Command py -ErrorAction SilentlyContinue
}
if (-not $pythonCmd) {
    Write-Color "Python 3 not found. Please install it first." Red
    exit 1
}

$PYTHON = $pythonCmd.Source
$pythonVersion = & $PYTHON --version 2>&1
Write-Color "Python: $pythonVersion" Green

Write-Color "Installing dependencies..." Yellow
& $PYTHON -m pip install -q -r requirements.txt
Write-Color "Dependencies ready" Green

$existing = Get-NetTCPConnection -LocalPort 8000 -State Listen -ErrorAction SilentlyContinue
if ($existing) {
    Write-Color "Port 8000 in use - stopping old process..." Yellow
    $processIds = $existing | Select-Object -ExpandProperty OwningProcess -Unique
    foreach ($procId in $processIds) {
        Stop-Process -Id $procId -Force -ErrorAction SilentlyContinue
    }
    Start-Sleep -Seconds 1
}

$bridgeUrl = "http://localhost:8000/bridge"
$chatUrl   = "http://localhost:8000/chat"

Write-Color "Starting server on http://localhost:8000 ..." Cyan
Write-Color "(A new window will open showing server logs)" Cyan
Write-Host ""

# Launch server in a NEW visible console window so errors are visible
$serverProcess = Start-Process -FilePath $PYTHON -ArgumentList "server.py" `
    -PassThru -NoNewWindow:$false

Write-Color "Waiting for server to be ready..." Yellow

# Wait up to 10 seconds for server to respond
$ready = $false
for ($i = 0; $i -lt 10; $i++) {
    Start-Sleep -Seconds 1
    if ($serverProcess.HasExited) {
        Write-Host ""
        Write-Color "Server failed to start!" Red
        Write-Color "To see the error, run this command manually:" Yellow
        Write-Host ""
        Write-Color "  $PYTHON server.py" Cyan
        Write-Host ""
        Write-Color "Press any key to exit..." Yellow
        $null = $Host.UI.RawUI.ReadKey("NoEcho,IncludeKeyDown")
        exit 1
    }
    try {
        $response = Invoke-WebRequest -Uri "http://localhost:8000/" -TimeoutSec 1 -ErrorAction Stop
        $ready = $true
        break
    } catch {
        # still starting
    }
}

if (-not $ready) {
    Write-Color "Server did not respond in time. Check the server window for errors." Red
    Write-Color "Or run manually: $PYTHON server.py" Yellow
    exit 1
}

Write-Color "Server running (PID $($serverProcess.Id))" Green
Write-Host ""
Write-Color "===============================================" White
Write-Color "STEP 1: Open the Bridge (keep this tab open!)" White
Write-Color $bridgeUrl Blue
Write-Host ""
Write-Color "STEP 2: Use the Chatbot UI" White
Write-Color $chatUrl Blue
Write-Host ""
Write-Color "STEP 3: Use in Python" White
Write-Color 'from openai import OpenAI' Cyan
Write-Color 'client = OpenAI(base_url="http://localhost:8000/v1", api_key="no-key")' Cyan
Write-Color 'r = client.chat.completions.create(' Cyan
Write-Color '    model="claude-sonnet-4-5",' Cyan
Write-Color '    messages=[{"role":"user","content":"Hello!"}]' Cyan
Write-Color ')' Cyan
Write-Host ""
Write-Color "Test API: python test_api.py" Yellow
Write-Color "===============================================" White
Write-Host ""

Start-Process $bridgeUrl
Start-Sleep -Seconds 1
Start-Process $chatUrl

Write-Host ""
Write-Color "Everything running! Press Ctrl+C to stop." Green
Write-Host ""

try {
    Wait-Process -Id $serverProcess.Id
} finally {
    $running = Get-Process -Id $serverProcess.Id -ErrorAction SilentlyContinue
    if ($running) {
        Write-Host ""
        Write-Color "Shutting down..." Yellow
        Stop-Process -Id $serverProcess.Id -Force -ErrorAction SilentlyContinue
        Write-Color "Stopped. Goodbye!" Green
    }
}
