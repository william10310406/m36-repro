function det = CFARDetector(varargin)
% Colab 相容檔：MATLAB Phased Array System Toolbox 的 phased.CFARDetector（Octave 沒有這個工具箱）。
% 只實作學長程式用到的部分：Method = CA／GOCA／OS、NumTrainingCells、NumGuardCells、Rank、
% ProbabilityFalseAlarm、ThresholdOutputPort；用法 [偵測結果, 門檻] = det(功率向量, 要測的格號)。
% 門檻 = 比例因子 α(PFA) × 參考格統計量；邊界格參考格不夠時從另一側補足。
% 這個做法和 m36-repro 的 cfar_lib.py 相同，而且已經和學長用 MATLAB 算出的門檻檔比對過。
cfg = struct('Method', 'CA', 'NumTrainingCells', 2, 'NumGuardCells', 2, 'Rank', 1, ...
             'ProbabilityFalseAlarm', 0.1, 'ThresholdOutputPort', false);
for k = 1:2:numel(varargin)
  if ~isfield(cfg, varargin{k}), error('CFARDetector 相容檔不支援參數 %s', varargin{k}); end
  cfg.(varargin{k}) = varargin{k + 1};
end
cfg.alpha = cfar_shim_alpha(cfg);
det = @(x, idx) cfar_shim_step(cfg, x, idx);
end
