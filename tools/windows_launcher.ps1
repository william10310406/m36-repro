# .bat 呼叫的 Windows 端：
# 檢查 WSL 的 Ubuntu → 沒裝就安裝（tools/install_wsl.ps1）→ 在 Ubuntu 裡執行對應的步驟
#   -Step all   一鍵重現（第 2～8 步依序跑）
#   -Step 1     只確認／安裝 Ubuntu
#   -Step 2～8  只跑那一步
param([string]$Step = 'all')
$ErrorActionPreference = 'Continue'
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
$env:WSL_UTF8 = '1'      # 新版 WSL 改用 UTF-8 輸出；舊版不認得這個設定，下面也會去掉 \0
$Repo = Split-Path -Parent $PSScriptRoot

function Line($t) { Write-Host ''; Write-Host ('=' * 70); Write-Host $t; Write-Host ('=' * 70) }

if ($Step -eq 'all') { Line '學長論文 M36 重現：一鍵跑完第 1～8 步' } else { Line "學長論文 M36 重現：第 $Step 步" }
Write-Host "專案位置：$Repo"

# 1. 找已安裝的 Ubuntu：優先 Ubuntu-24.04，其次 Ubuntu（新版 WSL 的「Ubuntu」就是最新的 LTS）
$Distro = $null
$names = @()
$out = & wsl.exe -l -q 2>$null
if ($LASTEXITCODE -eq 0) { $names = @($out | ForEach-Object { ($_ -replace "`0", '').Trim() } | Where-Object { $_ }) }
foreach ($n in 'Ubuntu-24.04', 'Ubuntu') { if ($names -contains $n) { $Distro = $n; break } }

if (-not $Distro) {
    Line '1. 這台電腦還沒有 Ubuntu，現在安裝（只做一次）'
    Write-Host '會跳出「是否允許變更」視窗，請按「是」。安裝在另一個視窗進行，跑完會停住等你按 Enter。'
    Start-Process powershell -Verb RunAs -Wait -ArgumentList '-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', "`"$PSScriptRoot\install_wsl.ps1`""
    Write-Host ''
    Write-Host '安裝視窗關掉之後：'
    Write-Host '  1) 如果要求重新開機，請重開機。'
    Write-Host '  2) Ubuntu 視窗跳出來時，設定帳號和密碼（密碼打字時不會顯示，正常）。'
    Write-Host '  3) 再雙擊一次剛剛那個 .bat。'
    Write-Host '  （分步執行的話：第 1 步到這裡就算完成，接著雙擊 2_下載資料.bat。）'
    exit 0
}
Write-Host "已有 $Distro"
$ver = ((& wsl.exe -d $Distro -- sh -c '. /etc/os-release; echo $VERSION_ID') -join '' -replace "`0", '').Trim()
Write-Host "Ubuntu 版本：$ver"
if ($ver -ne '24.04') { Write-Host '注意：這套流程只在 Ubuntu 24.04 測過，其他版本先繼續跑，出錯再截圖給負責人。' }

if ($Step -eq '1') { Line '第 1 步完成：Ubuntu 已經裝好。下一步雙擊 2_下載資料.bat。'; exit 0 }

# Windows 路徑換成 Ubuntu 裡的路徑
$RepoWsl = ((& wsl.exe -d $Distro -- wslpath -a ($Repo -replace '\\', '/')) -join '' -replace "`0", '').Trim()
Write-Host "Ubuntu 裡的專案位置：$RepoWsl"
if (-not $RepoWsl) { Line '找不到專案在 Ubuntu 裡的位置。把這個視窗截圖給負責人。'; exit 1 }

# 在 Ubuntu 裡執行；輸出直接顯示在這個視窗
if ($Step -eq 'all') { Write-Host '第一次要先下載約 7 GB 資料；全程至少半小時，視窗不要關。' }
& wsl.exe -d $Distro -- bash "$RepoWsl/tools/run.sh" $Step
if ($LASTEXITCODE -ne 0) {
    Line "中斷了（結束碼 $LASTEXITCODE）。把這個視窗最後一段截圖給負責人。"
    exit $LASTEXITCODE
}
$next = @{ '2' = '3_建立Python環境.bat'; '3' = '4_準備資料.bat'; '4' = '5_評估偵測效果.bat'; '5' = '6_量化成TFLite.bat'; '6' = '7_重新訓練模型.bat'; '7' = '8_總比對.bat' }
if ($next.ContainsKey($Step)) { Line "第 $Step 步完成。下一步雙擊 $($next[$Step])。" }
else { Line '完成。結果表在 Ubuntu 的 ~/repro_check/out/summary.md（檔案總管網址列輸入 \\wsl$ 可以找到）' }
