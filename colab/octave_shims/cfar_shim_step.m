function [y, th] = cfar_shim_step(cfg, x, idx)
x = double(x(:)); n = numel(x); Ntr = cfg.NumTrainingCells; g = floor(cfg.NumGuardCells / 2);
th = zeros(numel(idx), 1);
for t = 1:numel(idx)
  i = idx(t);
  L = (i - Ntr / 2 - g):(i - g - 1);       L = L(L >= 1);
  R = (i + g + 1):(i + g + Ntr / 2);       R = R(R <= n);
  need = Ntr - numel(L) - numel(R);
  if numel(L) < Ntr / 2
    extra = (i + g + Ntr / 2 + 1):(i + g + Ntr / 2 + need);  R = [R, extra(extra <= n)];
  elseif numel(R) < Ntr / 2
    extra = (i - Ntr / 2 - g - need):(i - Ntr / 2 - g - 1);   L = [extra(extra >= 1), L];
  end
  switch upper(cfg.Method)
    case 'CA'
      s = mean(x([L, R]));
    case 'GOCA'
      m = [];
      if ~isempty(L), m(end + 1) = mean(x(L)); end
      if ~isempty(R), m(end + 1) = mean(x(R)); end
      s = max(m);
    case 'OS'
      v = sort(x([L, R])); s = v(cfg.Rank);
  end
  th(t) = cfg.alpha * s;
end
y = x(idx(:)) > th;
end
