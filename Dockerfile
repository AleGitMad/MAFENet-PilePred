# 使用兼容 Python 3.8.3 的基础镜像
FROM python:3.8.13-slim-bullseye

# 设置中文环境和时区
ENV LANG=C.UTF-8
ENV LANGUAGE=zh_CN:zh
ENV LC_ALL=C.UTF-8
ENV TZ=Asia/Shanghai
RUN ln -snf /usr/share/zoneinfo/$TZ /etc/localtime && echo $TZ > /etc/timezone

# 安装系统依赖项 (精简版)
RUN apt-get update && apt-get install -y \
    libgl1-mesa-glx \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    && rm -rf /var/lib/apt/lists/*

# 设置工作目录
WORKDIR /app

# 复制程序文件 (当前目录)
COPY . .

# 安装Python依赖
RUN pip install --no-cache-dir -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple

# 设置环境变量解决本地模块导入问题
ENV PYTHONPATH=/app:$PYTHONPATH

# 创建输出目录
RUN mkdir -p /app/output

# 设置容器入口 (固定命令参数)
ENTRYPOINT ["python", "run.py", "--grayscale", "--pred-only"]

# 默认命令 (使用 /input 路径)
CMD ["--img-path", "/input"]
