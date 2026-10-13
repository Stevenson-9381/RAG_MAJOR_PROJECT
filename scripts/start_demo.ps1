# scripts/start_demo.ps1 — Start DocMind Backend and Frontend for Local Demo on Windows
[CmdletBinding()]
param()

$ErrorActionPreference = "Stop"

$scriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$rootDir = (Resolve-Path "$scriptDir\..").Path

Write-Host "==========================================================" -ForegroundColor Cyan
Write-Host "  🧠 DocMind — Starting Local Demo Environment (Windows)" -ForegroundColor Cyan
Write-Host "==========================================================" -ForegroundColor Cyan

# 1. Load backend .env if present
$envFile = Join-Path $rootDir "backend\.env"
if (Test-Path $envFile) {
    Get-Content $envFile | ForEach-Object {
        $line = $_.Trim()
        if ($line -and -not $line.StartsWith("#") -and $line.Contains("=")) {
            $parts = $line.Split("=", 2)
            $name = $parts[0].Trim()
            $val = $parts[1].Trim().Trim('"').Trim("'")
            if (-not [System.Environment]::GetEnvironmentVariable($name)) {
                [System.Environment]::SetEnvironmentVariable($name, $val, "Process")
            }
        }
    }
}

# 2. Check required environment variables
$jwtKey = [System.Environment]::GetEnvironmentVariable("JWT_SECRET_KEY")
$groqKey = [System.Environment]::GetEnvironmentVariable("GROQ_API_KEY")

if (-not $jwtKey) {
    Write-Host "❌ Error: Missing required environment variable 'JWT_SECRET_KEY'." -ForegroundColor Red
    Write-Host "Please set it in backend\.env or in your PowerShell session." -ForegroundColor Yellow
    exit 1
}

if (-not $groqKey) {
    Write-Host "❌ Error: Missing required environment variable 'GROQ_API_KEY'." -ForegroundColor Red
    Write-Host "Please set it in backend\.env or in your PowerShell session." -ForegroundColor Yellow
    exit 1
}

Write-Host "✅ Environment variables verified." -ForegroundColor Green

# 3. Test Groq API Key connectivity with a tiny request
Write-Host "📡 Verifying Groq API key connectivity..." -ForegroundColor Cyan
try {
    $headers = @{
        "Authorization" = "Bearer $groqKey"
        "Content-Type"  = "application/json"
    }
    $body = @{
        model      = "llama-3.1-8b-instant"
        messages   = @(@{ role = "user"; content = "hi" })
        max_tokens = 1
    } | ConvertTo-Json

    $response = Invoke-RestMethod -Uri "https://api.groq.com/openai/v1/chat/completions" -Method Post -Headers $headers -Body $body -TimeoutSec 10
    Write-Host "✅ Groq API connection successful." -ForegroundColor Green
} catch {
    Write-Host "❌ Error: Groq API key validation failed: $($_.Exception.Message)" -ForegroundColor Red
    Write-Host "Please check your GROQ_API_KEY and your internet connectivity." -ForegroundColor Yellow
    exit 1
}

# 4. Run database migrations
Write-Host "🔄 Running Alembic database migrations..." -ForegroundColor Cyan
Push-Location "$rootDir\backend"
try {
    $pythonCmd = if (Test-Path ".\venv\Scripts\python.exe") { ".\venv\Scripts\python.exe" } else { "python" }
    & $pythonCmd -m alembic upgrade head
    Write-Host "✅ Database migrations up to date." -ForegroundColor Green
} finally {
    Pop-Location
}

# 5. Start Backend and Frontend
Write-Host "🚀 Launching FastAPI Backend and Next.js Frontend..." -ForegroundColor Cyan

$backendProcess = Start-Process -FilePath "powershell.exe" -ArgumentList "-NoExit", "-Command", "cd '$rootDir\backend'; .\venv\Scripts\Activate.ps1; uvicorn api:app --host 0.0.0.0 --port 8000 --reload" -PassThru
$frontendProcess = Start-Process -FilePath "powershell.exe" -ArgumentList "-NoExit", "-Command", "cd '$rootDir\frontend'; npm run dev" -PassThru

Write-Host ""
Write-Host "==========================================================" -ForegroundColor Green
Write-Host "  🎉 DocMind servers started in separate terminal windows!" -ForegroundColor Green
Write-Host "  Frontend:    http://localhost:3000" -ForegroundColor White
Write-Host "  Backend API: http://localhost:8000 (Docs: /docs)" -ForegroundColor White
Write-Host "==========================================================" -ForegroundColor Green
