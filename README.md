# 多维度气象传感器风速预测项目 (Wind Speed Prediction)

本项目基于多高度（10m, 50m, 100m）传感器采集的气象数据，对比了 Linear Regression、LSTM 和 Transformer 在单步及多步风速预测中的表现。

## 🛠️ 1. 环境复现指南

为了确保代码能够顺利运行，请在终端中执行以下命令，一键安装所有必要的依赖库：

```bash
# 推荐使用清华镜像源以加快下载速度
pip install -r requirements.txt -i [https://pypi.tuna.tsinghua.edu.cn/simple](https://pypi.tuna.tsinghua.edu.cn/simple)