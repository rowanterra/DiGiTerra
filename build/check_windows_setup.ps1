# Install, start, update and remove DiGiTerra with a setup file, as a user does. For a test computer:
# the check removes DiGiTerra at the end. Run: powershell -File build\check_windows_setup.ps1 dist\DiGiTerra-0.4.1-Windows-Setup.exe
param([Parameter(Mandatory = $true)][string]$Setup, [switch]$AllUsers)

$ErrorActionPreference = "Stop"
$Setup = (Resolve-Path $Setup).Path
$env:DIGITERRA_PORT = "5871"
if ($AllUsers) {
    $mode = "/ALLUSERS"
    $folder = "$env:ProgramFiles\DiGiTerra"
    $menu = "$env:ProgramData\Microsoft\Windows\Start Menu\Programs\DiGiTerra.lnk"
    $desktop = "$env:PUBLIC\Desktop\DiGiTerra.lnk"
} else {
    $mode = "/CURRENTUSER"
    $folder = "$env:LOCALAPPDATA\Programs\DiGiTerra"
    $menu = "$env:APPDATA\Microsoft\Windows\Start Menu\Programs\DiGiTerra.lnk"
    $desktop = "$([Environment]::GetFolderPath('Desktop'))\DiGiTerra.lnk"
}

function Assert($condition, $what) {
    if (-not $condition) { throw "FAILED: $what" }
    Write-Host "ok: $what"
}

function Install {
    $process = Start-Process $Setup "/VERYSILENT /SUPPRESSMSGBOXES /NORESTART $mode /TASKS=desktopicon /LOG=$env:TEMP\digiterra_setup.log" -PassThru -Wait
    return $process.ExitCode
}

function Get-OpenWindow {
    $limit = (Get-Date).AddMinutes(4)
    while ((Get-Date) -lt $limit) {
        $window = Get-Process DiGiTerra -ErrorAction SilentlyContinue | Where-Object { $_.MainWindowTitle -eq "DiGiTerra" }
        if ($window) { return $window }
        Start-Sleep -Milliseconds 200
    }
}

function Close-Window($window, $when) {
    Write-Host "The window took the request to close: $($window.CloseMainWindow())"
    $limit = (Get-Date).AddMinutes(1)
    while ((Get-Process DiGiTerra -ErrorAction SilentlyContinue) -and (Get-Date) -lt $limit) { Start-Sleep 1 }
    $left = Get-Process DiGiTerra -ErrorAction SilentlyContinue
    $left | Format-List Id, StartTime, MainWindowTitle, Responding | Out-String | Write-Host
    Write-Host "The end of the log:"
    Get-ChildItem "$env:APPDATA\DiGiTerra\Logs" -File | Get-Content -Tail 15 | Write-Host
    Assert (-not $left) "DiGiTerra ends when its window is closed $when"
}

if (Test-Path $folder) { throw "$folder exists already. The check would remove it." }

Assert ((Install) -eq 0) "the setup ends without an error"
Assert (Test-Path "$folder\DiGiTerra.exe") "the application is in $folder"
Assert (Test-Path $menu) "the Start menu has DiGiTerra"
Assert (Test-Path $desktop) "the desktop has DiGiTerra"

Start-Process $menu
$open = Get-OpenWindow
Assert $open "the window opens after a start from the menu"
Assert ((Install) -ne 0) "the setup changes nothing while DiGiTerra is open"
Close-Window $open "a moment after it opened"

Start-Process $menu
$page = $null
$limit = (Get-Date).AddMinutes(4)
while (-not $page -and (Get-Date) -lt $limit) {
    Start-Sleep 2
    try { $page = Invoke-WebRequest "http://127.0.0.1:5871/" -UseBasicParsing -TimeoutSec 5 } catch { }
}
Assert ($page -and $page.Content -match "DiGiTerra") "a second start works, and the application answers"
$open = Get-OpenWindow
Start-Sleep 15
Close-Window $open "after its page has loaded"

Set-Content "$folder\_internal\file_of_an_earlier_version.txt" "old"
Assert ((Install) -eq 0) "the setup installs over an earlier version"
Assert (-not (Test-Path "$folder\_internal\file_of_an_earlier_version.txt")) "files of the earlier version are gone"

Start-Process "$folder\unins000.exe" "/VERYSILENT /SUPPRESSMSGBOXES /NORESTART" -Wait
$limit = (Get-Date).AddMinutes(2)
while ((Test-Path $folder) -and (Get-Date) -lt $limit) { Start-Sleep 1 }
Assert (-not (Test-Path $folder)) "the uninstaller removes the application"
Assert (-not (Test-Path $menu) -and -not (Test-Path $desktop)) "the uninstaller removes the shortcuts"
Assert (Test-Path "$env:APPDATA\DiGiTerra") "the results folder of the user stays"
