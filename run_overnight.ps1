# ============================================================
# run_overnight.ps1 - long ML jobs, resumable
#   1) wide neural-network search (Optuna study "nn_wide", 60 trials total)
#   2) final model (3 NN seeds, ensemble weight, threshold, uncertain band) -> ml/models/v2
#   3) nested cross-validation on all 165 subjects
# Each finished step writes a marker file; running the script again skips finished steps.
# Interrupted? Just run it again:
#     powershell -ExecutionPolicy Bypass -File run_overnight.ps1
# Progress: ml\experiments\overnight.log
# ============================================================
$ErrorActionPreference = "Stop"
Set-Location (Split-Path -Parent $MyInvocation.MyCommand.Path)
$log = "ml\experiments\overnight.log"
$tun = "ml\experiments\tuning"
function Log($m) { $line = (Get-Date -Format "yyyy-MM-dd HH:mm:ss") + "  " + $m; Write-Host $line; Add-Content $log $line }
function Run($cmd) {
  Log ("RUN  " + $cmd)
  cmd /c ($cmd + " >> ml\experiments\overnight.log 2>&1")
  if ($LASTEXITCODE -ne 0) { Log ("FAIL exit " + $LASTEXITCODE); exit $LASTEXITCODE }
}
$env:TF_CPP_MIN_LOG_LEVEL = "2"

# keep the PC awake while this window runs (released when the script ends)
Add-Type -Namespace Win32 -Name Power -MemberDefinition '[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint f);'
[void][Win32.Power]::SetThreadExecutionState([uint32]2147483649)   # ES_CONTINUOUS | ES_SYSTEM_REQUIRED (0x80000001)

Log "=== start ==="
if (-not (Test-Path "$tun\nn_wide.done")) {
  Run "python -u ml/src/tune.py nn --study nn_wide --total-trials 60 --timeout-min 480"
  Set-Content "$tun\nn_wide.done" (Get-Date)
  Log "step 1 done (nn_wide)"
} else { Log "step 1 already done" }

if (-not (Test-Path "$tun\final.done")) {
  Run "python -u ml/src/tune.py final --nn-seeds 3"
  Log "step 2 done (final model in ml/models/v2)"
} else { Log "step 2 already done" }

if (-not (Test-Path "ml\experiments\nested\nested.done")) {
  Run "python -u ml/experiments/nested_cv.py"
  Log "step 3 done (nested CV)"
} else { Log "step 3 already done" }
Log "=== all done ==="
