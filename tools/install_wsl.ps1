# 以系統管理員身分執行（由 windows_launcher.ps1 叫起）：更新 WSL → 找可安裝的 Ubuntu → 安裝
# 2026-12-02：研究室電腦（只有內建 wsl.exe 空殼）直接 wsl --install -d Ubuntu-24.04 失敗（「不正確發佈名稱」），因為 WSL 太舊、清單裡沒有 24.04，所以先 wsl --update。
$ErrorActionPreference = 'Continue'
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
$env:WSL_UTF8 = '1'

function Line($t) { Write-Host ''; Write-Host ('=' * 70); Write-Host $t; Write-Host ('=' * 70) }

Line '1/3 更新 WSL（wsl --update）'
$o = @(& wsl.exe --update 2>&1 | ForEach-Object { ($_ -replace "`0", '') })
$upd = $LASTEXITCODE
$o | ForEach-Object { Write-Host $_ }
Write-Host "（結束碼 $upd）"
# 內建空殼不認得 --update，會印出使用說明（裡面有 --install）
if ($upd -ne 0 -or (($o -join "`n") -match '--install')) {
    # 只有 Windows 內建的 wsl.exe 空殼、WSL 本體還沒裝：--update 不認得，只會印說明。先裝 WSL 本體（不裝 Ubuntu），重開機後再裝 Ubuntu。
    Line '這台電腦還沒有 WSL 本體，先安裝（wsl --install --no-distribution）'
    & wsl.exe --install --no-distribution
    if ($LASTEXITCODE -ne 0) {
        Line '從 Microsoft Store 裝失敗，改從網路下載（wsl --install --web-download --no-distribution）'
        & wsl.exe --install --web-download --no-distribution
    }
    Write-Host "（結束碼 $LASTEXITCODE）"
    Write-Host ''
    Write-Host 'WSL 本體裝好了。請重新開機，然後再雙擊一次 .bat，會接著安裝 Ubuntu。'
    Read-Host '按 Enter 關閉這個視窗'
    exit 0
}

Line '2/3 查可以安裝的 Ubuntu（wsl --list --online）'
$online = @(& wsl.exe --list --online 2>&1 | ForEach-Object { ($_ -replace "`0", '') })
$online | ForEach-Object { Write-Host $_ }
$names = @($online | ForEach-Object { (($_.Trim()) -split '\s+')[0] })
$Distro = $null
foreach ($n in 'Ubuntu-24.04', 'Ubuntu') { if ($names -contains $n) { $Distro = $n; break } }

if (-not $Distro) {
    Line '清單裡沒有 Ubuntu-24.04 或 Ubuntu，先試一般安裝（wsl --install），裝完請重開機再雙擊 .bat'
    & wsl.exe --install
} else {
    Line "3/3 安裝 $Distro（下載約 0.5 GB；裝完會要你設帳號密碼）"
    & wsl.exe --install -d $Distro
}
Write-Host "（結束碼 $LASTEXITCODE）"
Write-Host ''
Write-Host '如果上面要求重新開機，請重開機；然後再雙擊一次 .bat。'
Read-Host '按 Enter 關閉這個視窗'
