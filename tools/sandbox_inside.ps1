# Runs inside Windows Sandbox (started by tools\sandbox_check.py). A clean
# Windows without Python or ffmpeg: tests the zip, then the installer, and
# writes everything to C:\out (mapped to tools\out\sandbox\ on the host).
# Never plays sound: the app runs with --silent.
$ErrorActionPreference = "Continue"
$out = "C:\out"
$log = "$out\inside.log"
function Say($m) { $line = "$(Get-Date -Format HH:mm:ss)  $m"; Add-Content -Path $log -Value $line -Encoding utf8; Write-Host $line }

$media = Get-ChildItem C:\media -File | ForEach-Object { $_.FullName }
$zip = Get-ChildItem C:\dist -Filter "AutoDJ-*-win64.zip" | Select-Object -First 1
$setup = Get-ChildItem C:\dist -Filter "AutoDJ-*-setup.exe" | Select-Object -First 1
Say "media: $($media.Count) files; zip: $($zip.Name); setup: $($setup.Name)"
Say "python on PATH: $([bool](Get-Command python -ErrorAction SilentlyContinue)); ffmpeg on PATH: $([bool](Get-Command ffmpeg -ErrorAction SilentlyContinue))"

function Test-Run($exe, $tag, $root) {
    # start with the test tracks, wait until all are analysed (or 4 min), close normally.
    # $root: where the cache and logs should end up
    $cache = "$root\cache"
    Remove-Item -Recurse -Force "$env:LOCALAPPDATA\AutoDJ", "$env:APPDATA\AutoDJ" -ErrorAction SilentlyContinue
    $args_ = @("--silent") + ($media | ForEach-Object { "`"$_`"" })
    $p = Start-Process -FilePath $exe -ArgumentList $args_ -PassThru
    $t0 = Get-Date
    while (((Get-Date) - $t0).TotalSeconds -lt 240) {
        Start-Sleep -Seconds 5
        $n = (Get-ChildItem "$cache\*.json" -ErrorAction SilentlyContinue).Count
        if ($n -ge $media.Count) { break }
        if ($p.HasExited) { break }
    }
    $secs = [int]((Get-Date) - $t0).TotalSeconds
    Say "$tag : analysed $n of $($media.Count) in $secs s; still running: $(-not $p.HasExited)"
    Start-Sleep -Seconds 3
    if (-not $p.HasExited) { taskkill /PID $p.Id | Out-Null }
    Start-Sleep -Seconds 8
    $p.Refresh()
    Say "$tag : closed: $($p.HasExited)"
    if (-not $p.HasExited) { taskkill /F /PID $p.Id | Out-Null }
    New-Item -ItemType Directory -Force "$out\$tag" | Out-Null
    Copy-Item "$root\autodj*.log" "$out\$tag\" -ErrorAction SilentlyContinue
    Copy-Item "$cache\*.json" "$out\$tag\" -ErrorAction SilentlyContinue
    Say "$tag : files in program folder after the run: $((Get-ChildItem (Split-Path $exe) -Recurse -File).Count)"
}

# 1. zip: unpack and run
Expand-Archive $zip.FullName -DestinationPath C:\portable -Force
$before = (Get-ChildItem C:\portable -Recurse -File).Count
Say "zip: $before files unpacked"
Say "zip: portable.txt present: $(Test-Path C:\portable\AutoDJ\portable.txt)"
Test-Run "C:\portable\AutoDJ\AutoDJ.exe" "zip" "C:\portable\AutoDJ\data"
Say "zip: data folder next to the exe: $((Get-ChildItem C:\portable\AutoDJ\data\cache\*.json -ErrorAction SilentlyContinue).Count) analyses; nothing in AppData: $(-not (Test-Path "$env:APPDATA\AutoDJ") -and -not (Test-Path "$env:LOCALAPPDATA\AutoDJ"))"

# 2. installer: silent, for this user
$t0 = Get-Date
$p = Start-Process $setup.FullName -ArgumentList @("/VERYSILENT", "/SUPPRESSMSGBOXES", "/CURRENTUSER", "/NORESTART", "/LOG=$out\setup.log") -PassThru -Wait
Say "setup: exit $($p.ExitCode) in $([int]((Get-Date) - $t0).TotalSeconds) s"
$inst = "$env:LOCALAPPDATA\Programs\AutoDJ"
Say "installed exe: $(Test-Path "$inst\AutoDJ.exe"); start menu: $(Test-Path "$env:APPDATA\Microsoft\Windows\Start Menu\Programs\AutoDJ.lnk")"
$reg = Get-ChildItem HKCU:\Software\Microsoft\Windows\CurrentVersion\Uninstall | Where-Object { $_.PSChildName -like "*063BA00E*" }
Say "uninstall entry: $([bool]$reg)"
Test-Run "$inst\AutoDJ.exe" "installed" "$env:LOCALAPPDATA\AutoDJ"

# 3. uninstall, silent (keeps the user's data without asking)
$un = Get-ChildItem $inst -Filter "unins*.exe" | Select-Object -First 1
$p = Start-Process $un.FullName -ArgumentList @("/VERYSILENT", "/SUPPRESSMSGBOXES", "/NORESTART", "/LOG=$out\uninstall.log") -PassThru -Wait
Start-Sleep -Seconds 5
Say "uninstall: exit $($p.ExitCode); program folder gone: $(-not (Test-Path "$inst\AutoDJ.exe")); start menu gone: $(-not (Test-Path "$env:APPDATA\Microsoft\Windows\Start Menu\Programs\AutoDJ.lnk")); user data kept: $(Test-Path "$env:LOCALAPPDATA\AutoDJ")"

Say "DONE"
"done" | Out-File "$out\done.txt"
Start-Sleep -Seconds 2
shutdown /s /t 0
