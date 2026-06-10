# 安装 SAHI 及滑动预测所需依赖
echo ========================================
echo  安装 SAHI 滑动预测依赖
echo ========================================
echo.
pip install sahi -i https://pypi.tuna.tsinghua.edu.cn/simple
echo.
echo 验证安装：
python -c "import sahi; print('SAHI version:', sahi.__version__)"
python -c "import ultralytics; print('Ultralytics version:', ultralytics.__version__)"
echo.
echo ========================================
echo  依赖安装完成！
echo ========================================
pause
