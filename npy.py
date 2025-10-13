import numpy as np

# 指定.npy文件的路径
file_path = '/home/zq/data_dick/lz/MHE/metric_depth(dp2)/output/potsdam_3_566_img_raw_depth_meter.npy'

# 使用numpy的load函数读取.npy文件
data = np.load(file_path)

# 打印读取的数据
print(data)

# 如果需要，可以查看数据的形状和数据类型
print("Shape of the data:", data.shape)
print("Data type of the data:", data.dtype)
