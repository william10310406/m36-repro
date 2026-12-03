function h = xline(x, varargin)
% Colab 相容檔：MATLAB 的 xline（畫一條垂直線），Octave 8 還沒有。
% 這裡用 line 畫一條從目前 y 範圍底端到頂端的直線；只支援學長用到的 'LineWidth'、'Color' 等線條屬性。
yl = ylim(gca);
args = varargin;
if ~isempty(args) && ischar(args{1}) && numel(args) == 1, args = {}; end   % xline(x, 'r--') 之類的線型字串：略過
hh = line([x x], yl, args{:});
if nargout, h = hh; end
end
