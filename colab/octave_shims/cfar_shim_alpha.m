function a = cfar_shim_alpha(cfg)
% CFAR 比例因子 α：讓「沒有目標的格子被誤判的機率」等於設定的 PFA。
p = cfg.ProbabilityFalseAlarm; N = cfg.NumTrainingCells;
switch upper(cfg.Method)
  case 'CA'
    a = N * (p ^ (-1 / N) - 1);
  case 'GOCA'
    n = N / 2;
    f = @(T) 2 * ((1 + T / n) ^ -n - (2 + T / n) ^ -n * sum(arrayfun(@(k) nchoosek(n - 1 + k, k) * (2 + T / n) ^ -k, 0:n - 1))) - p;
    a = fzero(f, [1e-12, 1e9]);
  case 'OS'
    k = cfg.Rank;
    f = @(T) prod((N - (0:k - 1)) ./ (N - (0:k - 1) + T)) - p;
    a = fzero(f, [1e-12, 1e12]);
  case 'SOCA'
    a = NaN;   % 學長的程式有建立 SOCA 偵測器但沒有拿來用；相容檔不實作，真的呼叫時會得到 NaN
  otherwise
    error('CFARDetector 相容檔只支援 CA、GOCA、OS');
end
end
