# 只在筆記本 2 執行學長的 .py 時載入：把 plt.show() 改成「把圖存成 png」，
# 因為 Colab 背後跑的子程式沒有螢幕可以開視窗。學長的程式本身一字未改。
import os
if os.environ.get('SENIOR_FIG_DIR'):
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as _plt
        _n = [0]

        def _save_instead_of_show(*a, **k):
            for num in _plt.get_fignums():
                _n[0] += 1
                _plt.figure(num).savefig(os.path.join(os.environ['SENIOR_FIG_DIR'], f'fig{_n[0]:02d}.png'), dpi=80)
            _plt.close('all')

        _plt.show = _save_instead_of_show
    except Exception:
        pass
