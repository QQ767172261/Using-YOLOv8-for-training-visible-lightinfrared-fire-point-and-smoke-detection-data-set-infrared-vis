使用 YOLOv8 进行训练无人机视角的可见光-红外配对火点和烟雾检测数据集  双模态输入（多模态）无人机红外可见光火灾烟雾数据集的训练评估及推理
以下文字及代码可供参考。仅供参考。
@[toc]

无人机视角可见光-红外配对的火点，烟雾检测数据集
1200余对可见光-红外图像，拍摄森林火灾情况，yolo标注
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/c512f51573974b629592814a979e2a29.png)
1
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/ce729c779b1c4abebf6cae7e9231211e.png)
基于无人机视角的可见光-红外配对火点和烟雾检测数据集的详细处理流程。同学
使用 YOLOv8 进行训练，并附带完整的代码实现。

---

### **1. 环境搭建**
确保安装了 Python 和必要的依赖库。推荐使用 `conda` 创建虚拟环境。

```bash
# 安装 conda（如果未安装）
wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh
bash Miniconda3-latest-Linux-x86_64.sh

# 创建虚拟环境
conda create -n yolov8_env python=3.9
conda activate yolov8_env

# 安装 PyTorch 和 torchvision
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118  # CUDA 11.8
# 如果没有 GPU，可以使用 CPU 版本：
# pip install torch torchvision torchaudio

# 安装 ultralytics (YOLOv8 的官方库)
pip install ultralytics

# 其他依赖库
pip install opencv-python matplotlib numpy
```

---
只是假设

### **2. 数据准备**
假设你的数据集已经标注为 YOLO 格式（txt 文件），每张图片对应一个 txt 文件，内容如下：

```
<class_id> <x_center> <y_center> <width> <height>
```

如果你的数据集是其他格式（如 Pascal VOC 或 COCO），需要先将其转换为 YOLO 格式。

#### **2.1 数据格式转换（COCO 到 YOLO）**
如果数据集是 COCO 格式，可以使用以下脚本将其转换为 YOLO 格式：

```python
import os
import json

def convert_coco_to_yolo(coco_json, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    with open(coco_json, 'r') as f:
        data = json.load(f)

    images = {img['id']: img for img in data['images']}
    annotations = data['annotations']

    for ann in annotations:
        img_id = ann['image_id']
        img_info = images[img_id]
        img_w, img_h = img_info['width'], img_info['height']
        bbox = ann['bbox']  # [x_min, y_min, width, height]

        # 转换为 YOLO 格式
        x_center = (bbox[0] + bbox[2] / 2) / img_w
        y_center = (bbox[1] + bbox[3] / 2) / img_h
        width = bbox[2] / img_w
        height = bbox[3] / img_h

        class_id = ann['category_id']
        txt_file = os.path.join(output_dir, os.path.splitext(img_info['file_name'])[0] + '.txt')
        with open(txt_file, 'a') as f_txt:
            f_txt.write(f"{class_id} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}\n")

# 示例调用
convert_coco_to_yolo('path/to/coco_annotations.json', 'path/to/yolo_labels')
```

---

### **3. 数据划分**
按照 8:1:1 的比例划分训练集、验证集和测试集。

```python
import os
import random
import shutil

def split_dataset(image_dir, label_dir, output_dir, train_ratio=0.8, val_ratio=0.1):
    os.makedirs(os.path.join(output_dir, 'images/train'), exist_ok=True)
    os.makedirs(os.path.join(output_dir, 'images/val'), exist_ok=True)
    os.makedirs(os.path.join(output_dir, 'images/test'), exist_ok=True)
    os.makedirs(os.path.join(output_dir, 'labels/train'), exist_ok=True)
    os.makedirs(os.path.join(output_dir, 'labels/val'), exist_ok=True)
    os.makedirs(os.path.join(output_dir, 'labels/test'), exist_ok=True)

    images = os.listdir(image_dir)
    random.shuffle(images)

    train_split = int(len(images) * train_ratio)
    val_split = int(len(images) * (train_ratio + val_ratio))

    train_images = images[:train_split]
    val_images = images[train_split:val_split]
    test_images = images[val_split:]

    for img in train_images:
        shutil.copy(os.path.join(image_dir, img), os.path.join(output_dir, 'images/train', img))
        shutil.copy(os.path.join(label_dir, os.path.splitext(img)[0] + '.txt'),
                    os.path.join(output_dir, 'labels/train', os.path.splitext(img)[0] + '.txt'))

    for img in val_images:
        shutil.copy(os.path.join(image_dir, img), os.path.join(output_dir, 'images/val', img))
        shutil.copy(os.path.join(label_dir, os.path.splitext(img)[0] + '.txt'),
                    os.path.join(output_dir, 'labels/val', os.path.splitext(img)[0] + '.txt'))

    for img in test_images:
        shutil.copy(os.path.join(image_dir, img), os.path.join(output_dir, 'images/test', img))
        shutil.copy(os.path.join(label_dir, os.path.splitext(img)[0] + '.txt'),
                    os.path.join(output_dir, 'labels/test', os.path.splitext(img)[0] + '.txt'))

# 示例调用
split_dataset('path/to/images', 'path/to/labels', 'path/to/split_data')
```

---

### **4. 数据配置**
创建 `data.yaml` 文件，定义数据集路径和类别信息：

```yaml
train: path/to/split_data/images/train
val: path/to/split_data/images/val
test: path/to/split_data/images/test

nc: 2  # 类别数量（火点和烟雾）
names: ['fire', 'smoke']  # 类别名称
```

---

### **5. 模型训练**
使用 `ultralytics` 库进行模型训练。

```python
from ultralytics import YOLO

# 加载预训练模型
model = YOLO('yolov8n.pt')  # 可选择其他模型：'yolov8s.pt', 'yolov8m.pt'

# 配置超参数并训练
model.train(data='path/to/data.yaml', epochs=100, batch=16, imgsz=640, device=0)  # 使用 GPU
```

---

### **6. 模型推理**
训练完成后，可以加载模型进行推理。

#### **单张图片推理**
```python
from ultralytics import YOLO

# 加载训练好的模型
model = YOLO('runs/detect/train/weights/best.pt')

# 推理单张图片
results = model('path/to/image.jpg')

# 可视化结果
results.show()
```

#### **批量推理**
```python
from ultralytics import YOLO

# 加载训练好的模型
model = YOLO('runs/detect/train/weights/best.pt')

# 批量推理
results = model(['path/to/image1.jpg', 'path/to/image2.jpg'])

# 保存结果
for i, r in enumerate(results):
    r.save(filename=f'result_{i}.jpg')
```

---

### **7. 性能评估**
使用验证集评估模型性能。

```python
from ultralytics import YOLO

# 加载训练好的模型
model = YOLO('runs/detect/train/weights/best.pt')

# 评估模型
metrics = model.val()  # 自动使用验证集
print(metrics.box.map)  # mAP@0.5
print(metrics.box.map50)  # mAP@0.5:0.95
```

---

### **8. 多模态数据融合（可选）**
如果需要结合可见光和红外图像进行多模态学习，可以尝试以下方法：

#### **8.1 图像融合**
将可见光和红外图像进行特征级或像素级融合：

```python
import cv2
import numpy as np

def fuse_images(rgb_image_path, ir_image_path, output_path):
    rgb_image = cv2.imread(rgb_image_path)
    ir_image = cv2.imread(ir_image_path, cv2.IMREAD_GRAYSCALE)

    # 将红外图像转为伪彩色
    ir_color = cv2.applyColorMap(ir_image, cv2.COLORMAP_JET)

    # 图像融合
    fused_image = cv2.addWeighted(rgb_image, 0.7, ir_color, 0.3, 0)

    # 保存融合图像
    cv2.imwrite(output_path, fused_image)

# 示例调用
fuse_images('path/to/rgb.jpg', 'path/to/ir.jpg', 'path/to/fused.jpg')
```

#### **8.2 修改 YOLO 输入**
在训练时，可以通过修改输入通道数（从 3 改为 6）来支持双模态输入。

---

### **总结**
从数据准备到模型训练、推理和评估的完整流程。同学你可以根据具体需求调整超参数或数据增强策略以进一步提升模型性能。对于多模态数据，建议探索更复杂的融合方法，例如深度学习中的多流网络架构。

以上文章仅供参考。
