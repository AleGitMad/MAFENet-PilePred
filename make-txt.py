import os


def get_image_paths(folder):
    # 支持的图片扩展名
    image_extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.gif']

    # 获取文件夹中所有图片的路径
    image_paths = []
    for root, _, files in os.walk(folder):
        for file in files:
            if os.path.splitext(file)[1].lower() in image_extensions:
                image_paths.append(os.path.join(root, file))

    return image_paths


def save_paths_to_txt(folder1, folder2, output_file):
    # 获取两个文件夹中图片的路径
    image_paths_folder1 = get_image_paths(folder1)
    image_paths_folder2 = get_image_paths(folder2)

    # 打开输出文件
    with open(output_file, 'w') as f:
        # 假设两个文件夹中的图片数量是相同的
        for path1, path2 in zip(image_paths_folder1, image_paths_folder2):
            f.write(f"{path1} {path2}\n")


# 示例用法
folder1 = '/home/zq/data_dick/data2/pstan/val/rgb'
folder2 = '/home/zq/data_dick/data2/pstan/val/dsm'
output_file = '/home/zq/data_dick/data2/pstan/val/val.txt'

save_paths_to_txt(folder1, folder2, output_file)