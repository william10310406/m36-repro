# 一鍵重現.bat（-Mode all）與 打開notebook.bat（-Mode lab）共用的 Windows 端：
# 檢查 WSL 的 Ubuntu → 沒裝就安裝 → 在 Ubuntu 裡執行對應的腳本
param([ValidateSet('all', 'lab')][string]$Mode = 'all')
$ErrorActionPreference = 'Stop'
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
$Distro = 'Ubuntu-24.04'
$Repo = Split-Path -Parent $PSScriptRoot

function Line($t) { Write-Host ''; Write-Host ('=' * 70); Write-Host $t; Write-Host ('=' * 70) }

if ($Mode -eq 'all') { Line '學長論文 M36 重現：自動執行整份 notebook（和在 Jupyter 按 Run All 相同）' }
else { Line '學長論文 M36 重現：準備資料並打開 notebook' }
Write-Host "專案位置：$Repo"

# 1. Ubuntu 裝了沒（wsl -l 的輸出是 UTF-16，要去掉 \0）
$installed = $false
try {
    $list = (& wsl.exe -l -q 2>$null) -join "`n" -replace "`0", ''
    if ($list -match [regex]::Escape($Distro)) { $installed = $true }
} catch { }

if (-not $installed) {
    Line "1. 這台電腦還沒有 $Distro，現在安裝（只做一次）"
    Write-Host '會跳出「是否允許變更」視窗，請按「是」。'
    Start-Process powershell -Verb RunAs -Wait -ArgumentList '-NoProfile', '-Command', "wsl --install -d $Distro; pause"
    Write-Host ''
    Write-Host '安裝完成後：'
    Write-Host '  1) 如果要求重新開機，請重開機。'
    Write-Host '  2) Ubuntu 視窗跳出來時，設定帳號和密碼（密碼打字時不會顯示，正常）。'
    Write-Host '  3) 再雙擊一次剛剛那個 .bat。'
    exit 0
}
Write-Host "1. 已有 $Distro"

# 2. Windows 路徑換成 Ubuntu 裡的路徑
$RepoWsl = (& wsl.exe -d $Distro -- wslpath -a ($Repo -replace '\\', '/')).Trim()
Write-Host "2. Ubuntu 裡的專案位置：$RepoWsl"

# 3. 在 Ubuntu 裡執行；輸出直接顯示在這個視窗
if ($Mode -eq 'all') {
    Line '3. 開始執行（第一次要先下載約 7 GB 資料；全程至少半小時，視窗不要關）'
    & wsl.exe -d $Distro -- bash "$RepoWsl/tools/run_all.sh"
} else {
    Line '3. 準備資料並打開 Jupyter（第一次要先下載約 7 GB 資料；跑 notebook 期間視窗不要關）'
    & wsl.exe -d $Distro -- bash "$RepoWsl/repro_package/start.sh"
}
if ($LASTEXITCODE -ne 0) {
    Line "中斷了（結束碼 $LASTEXITCODE）。把這個視窗最後一段截圖給負責人。"
    exit $LASTEXITCODE
}
if ($Mode -eq 'all') { Line '完成。結果在 Ubuntu 的 ~/repro_check/out/summary.md（檔案總管網址列輸入 \\wsl$ 可以找到）' }
