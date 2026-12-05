function [pks, locs] = findpeaks(v, varargin)
% Colab 相容檔：MATLAB findpeaks「不帶任何選項」時的行為（學長的程式只這樣用）。
% Octave 內建的 findpeaks 預設行為和 MATLAB 不同（例如會要求資料大於某個高度），所以這裡照 MATLAB 重寫：
%   - 峰值 = 比左邊大、而且（遇到平頂時往右走完平頂後）比右邊大的點
%   - 頭尾兩點不算峰值；平頂峰取最左邊那一點
% 這個規則已經用學長存下來的 15 段走廊標籤逐位元驗證過（見筆記本 1 第 8 節）。
if nargin > 1
  error('findpeaks 相容檔只支援不帶選項的用法');
end
v = v(:).';
n = numel(v); locs = []; i = 2;
while i <= n - 1
  if v(i) > v(i - 1)
    j = i;
    while j + 1 <= n && v(j + 1) == v(i)
      j = j + 1;
    end
    if j + 1 <= n && v(j + 1) < v(i)
      locs(end + 1) = i;
    end
    i = j + 1;
  else
    i = i + 1;
  end
end
pks = v(locs);
if isempty(locs), pks = zeros(1, 0); locs = zeros(1, 0); end
end
