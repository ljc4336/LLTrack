from collections import OrderedDict
from pathlib import Path
import os
import pickle

import torch
import cv2
import torchvision
import torchreid
import numpy as np

from external.adaptors.fastreid_adaptor import FastReID


class EmbeddingComputer:
    def __init__(self, dataset, test_dataset, max_batch=1024):
        self.model = None
        self.dataset = dataset
        self.test_dataset = test_dataset
        self.crop_size = (128, 384) 
        
        os.makedirs("./cache/embeddings/", exist_ok=True)
        self.cache_path = "./cache/embeddings/{}_embedding.pkl"
        self.cache = {}
        self.cache_name = ""
        self.max_batch = max_batch

        self.normalize = False

    def load_cache(self, path):
        
        self.cache_name = path#将方法参数 path 的值赋给对象的属性 cache_name，表示当前加载的缓存数据的名称或标识符。
        cache_path = self.cache_path.format(path)# 根据类初始化时定义的 cache_path 模板，使用 path 参数填充 {}，生成具体的缓存文件路径 cache_path
        if os.path.exists(cache_path):
            with open(cache_path, "rb") as fp:
                self.cache = pickle.load(fp)#如果文件存在，使用二进制只读模式打开文件 cache_path。
#使用 pickle 模块的 load 函数从文件中加载数据，并将加载的数据赋值给对象的 cache 属性。

    def get_horizontal_split_patches(self, image, bbox, tag, idx, viz=False):
        if isinstance(image, np.ndarray):
            h, w = image.shape[:2]
        else:
            h, w = image.shape[2:]#对于不是 NumPy 数组的图像对象，假定其 shape 属性返回一个形状元组，其具体内容根据图像库的不同而有所差异。
 #通常，这样的对象可能会将高度和宽度信息放在索引为 2 和 3 的位置（例如对于 PIL.Image 对象）。image.shape[2:] 表示取从索引 2 开始到末尾的所有元素，这些元素通常包含高度和宽度信息。
        bbox = np.array(bbox)
        bbox = bbox.astype(int)
        if bbox[0] < 0 or bbox[1] < 0 or bbox[2] > w or bbox[3] > h:
         
            bbox[0] = np.clip(bbox[0], 0, None)
            bbox[1] = np.clip(bbox[1], 0, None)
            bbox[2] = np.clip(bbox[2], 0, image.shape[1])
            bbox[3] = np.clip(bbox[3], 0, image.shape[0])
#这段代码用于确保边界框 bbox 不超出图像的边界。如果边界框的任何一侧超出了图像的边界（左边界或顶部小于零，右边界或底部大于图像的宽度或高度），则通过 np.clip 将边界框的坐标裁剪到合法的范围内。
        x1, y1, x2, y2 = bbox
        w = x2 - x1
        h = y2 - y1
    
        split_boxes = [
            [x1, y1, x1 + w, y1 + h / 3],
            [x1, y1 + h / 3, x1 + w, y1 + (2 / 3) * h],
            [x1, y1 + (2 / 3) * h, x1 + w, y1 + h],
        ]#这段代码将裁剪后的边界框分割成三个部分，每个部分的坐标存储在 split_boxes 列表中

        split_boxes = np.array(split_boxes, dtype="int")#将 split_boxes 转换为 NumPy 数组，并初始化 patches 列表为空列表。
        patches = []

        for ix, patch_coords in enumerate(split_boxes):# 使用 enumerate 函数遍历 split_boxes 列表中的每个子边界框，并将索引存储在 ix 中，子边界框的坐标存储在 patch_coords 中。
            if isinstance(image, np.ndarray):
                
                im1 = image[patch_coords[1]: patch_coords[3],
                            patch_coords[0]: patch_coords[2], :]
                # patch_coords[1]: patch_coords[3] 控制行的范围，即上下边界。
                # patch_coords[0]: patch_coords[2] 控制列的范围，即左右边界。
                # : 表示提取所有通道（在这里是 RGB 通道）。
                if viz:  
                    dirs = "./viz/{}/{}".format(tag.split(":")
                                                [0], tag.split(":")[1])
                    #tag.split(":")[0]取 tag 字符串以 : 分割后的第一个部分。
                    #tag.split(":")[1]取 tag 字符串以 : 分割后的第二个部分
                    #./viz/{}/{} 使用格式化字符串生成目录路径，其中 {} 部分会分别被 tag.split(":")[0] 和 tag.split(":")[1] 替换
                    Path(dirs).mkdir(parents=True, exist_ok=True)#Path(dirs) 创建一个路径对象，mkdir(parents=True, exist_ok=True)创建目录，parents=True表示如果上级目录不存在也会创建，exist_ok=True 表示如果目录已存在则不会抛出异常。
                    cv2.imwrite(
                        os.path.join(dirs, "{}_{}.png".format(idx, ix)),
                        im1.squeeze(0).permute(
                            1, 2, 0).detach().cpu().numpy() * 255,
                    )
                patch = cv2.cvtColor(im1, cv2.COLOR_BGR2RGB)#使用 OpenCV 将 BGR 格式的图像 im1 转换为 RGB 格式
                patch = cv2.resize(patch, self.crop_size,
                                   interpolation=cv2.INTER_LINEAR)#调整图像大小到 self.crop_size 指定的尺寸，使用线性插值 INTER_LINEAR
                patch = torch.as_tensor(
                    patch.astype("float32").transpose(2, 0, 1))#将 NumPy 数组转换为指定的张量格式，转置通道顺序为 (C, H, W)。
                patch = patch.unsqueeze(0)#在张量的第 0 维度上增加一个维度，通常用于批处理中的单个样本。
              
                patches.append(patch)
            else:
                im1 = image[:, :, patch_coords[1]: patch_coords[3],
                            patch_coords[0]: patch_coords[2]]#使用切片操作从 image 中提取指定位置的图像块
                patch = torchvision.transforms.functional.resize(
                    im1, (256, 128))#使用 PyTorch 的 torchvision.transforms.functional.resize 函数调整图像 im1 的大小。
                patches.append(patch)

        patches = torch.cat(patches, dim=0)#表示将一个列表 patches 中的多个张量在指定的维度上进行拼接。

        

        return patches

    def compute_embedding(self, img, bbox, tag):
       
        if self.cache_name != tag.split(":")[0]:#检查类属性 cache_name 是否与 tag 字符串以 : 分割后的第一个部分不相等。将 tag 字符串以 :分割后的第一个部分。
       
            self.load_cache(tag.split(":")[0])#类的一个方法，用于加载指定缓存数据取 tag 字符串以 : 分割后的第一个部分，作为参数传递给 load_cache 方法。
       
        if tag in self.cache:
          
            embs = self.cache[tag]# 访问 self.cache 字典中键为 tag 的值，通常是之前计算得到的嵌入向量。
            if embs.shape[0] != bbox.shape[0]:
                raise RuntimeError(
                    "ERROR: The number of cached embeddings don't match the "
                    "number of detections.\nWas the detector model changed? Delete cache if so."
                )
            return embs

        if self.model is None:
            self.initialize_model()#这行代码检查 self.model 是否为 None。如果是，则调用 initialize_model 方法来初始化模型。这是为了确保在计算嵌入之前，模型已经被正确加载和配置。

        crops = []
      
       
       
        h, w = img.shape[:2]
        results = np.round(bbox).astype(np.int32)#这行代码将输入的边界框 bbox 中的坐标值四舍五入并转换为整数类型（np.int32）。四舍五入是为了确保边界框的坐标为整数，因为图像的像素坐标必须是整数。
        results[:, 0] = results[:, 0].clip(0, w)
        results[:, 1] = results[:, 1].clip(0, h)
        results[:, 2] = results[:, 2].clip(0, w)
        results[:, 3] = results[:, 3].clip(0, h)#这四行代码分别对边界框的左上角和右下角的坐标进行裁剪操作，确保其不超出图像的宽度 w 和高度 h 范围内。

        crops = []
        for p in results:
            
            crop = img[p[1]: p[3], p[0]: p[2]]#这里 crop 是裁剪出的图像区域。
            crop = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
            crop = cv2.resize(
                crop, self.crop_size, interpolation=cv2.INTER_LINEAR).astype(np.float32)
            if self.normalize:
                
                crop /= 255#将像素值归一化到 [0, 1] 范围。
                crop -= np.array((0.485, 0.456, 0.406))
                crop /= np.array((0.229, 0.224, 0.225))#将每个像素值除以标准差 (0.229, 0.224, 0.225)。
            crop = torch.as_tensor(crop.transpose(2, 0, 1))#将归一化后的图像 crop 转换为 PyTorch 的张量，并通过 transpose 方法重新排列维度，从 HWC（高度、宽度、通道）顺序转换为 CHW（通道、高度、宽度）顺序。
            crop = crop.unsqueeze(0)#张量的第 0 维度上增加一个维度，从 [C, H, W] 变为 [1, C, H, W]，用于表示批处理中的单个样本。
            crops.append(crop)
        
        crops = torch.cat(crops, dim=0)

        embs = []

        for idx in range(0, len(crops), self.max_batch):#假设 len(crops) 是 100，self.max_batch 是 32，那么循环将会执行 4 次，每次处理 32 个张量（除了最后一次，处理剩余的 4 个张量）。
            batch_crops = crops[idx: idx + self.max_batch]#根据当前循环索引 idx 取出 crops 列表中的一批张量，数量为 self.max_batch
            batch_crops = batch_crops.cuda()#将批量的张量移动到 GPU 上进行加速计算，假设当前代码在 GPU 上执行

            with torch.no_grad():

                batch_embs = self.model(batch_crops)#使用 self.model 对批量的图像张量 batch_crops 进行推理，生成对应的特征向量。

            embs.extend(batch_embs)
        embs = torch.stack(embs)# 将列表 embs 中的特征向量堆叠成一个张量，形状为 [num_boxes, emb_size]，其中 num_boxes 是边界框的数量，emb_size 是特征向量的维度
        embs = torch.nn.functional.normalize(embs, dim=-1)

        embs = embs.cpu().numpy()#将 GPU 上的张量 embs 转移到 CPU，并转换为 NumPy 数组，以便后续处理和缓存。

        self.cache[tag] = embs#将处理好的特征向量 embs 缓存起来，使用 tag 作为键。

        return embs

    def initialize_model(self):

        if self.dataset == "mot17":
            if self.test_dataset:
                path = "external/weights/mot17_sbs_S50.pth"

            else:
               
                path = "external/weights/mot17_sbs_S50.pth"
                
        elif self.dataset == "mot20":
            if self.test_dataset:
                path = "external/weights/mot20_sbs_S50.pth"
            else:
                path = "external/weights/mot20_sbs_S50.pth"
                
        elif self.dataset == "dance":
            path = "external/weights/dance_sbs_S50.pth"
          
        elif self.dataset == "BEE23":
            
            path = "external/weights/bee23_AGW.pth"
            
        elif self.dataset == "gmot":
          
            path = "external/weights/gmot_AGW.pth"

        else:
            raise RuntimeError("Need the path for a new ReID model.")

        model = FastReID(path)
        model.eval()
        model.cuda()
        model.half()
        self.model = model

    def _get_general_model(self):
       
        model = torchreid.models.build_model(
            name="osnet_ain_x1_0", num_classes=2510, loss="softmax", pretrained=False)
#使用了 torchreid 库中的 build_model 函数来创建一个模型。参数包括模型的名称 "osnet_ain_x1_0"，类别数 num_classes 设置为 2510，损失函数选择 "softmax"，并且 pretrained 参数设置为 False，表示不使用预训练的权重。
        sd = torch.load(
            "external/weights/osnet_ain_ms_d_c.pth.tar")["state_dict"]
#使用 torch.load 函数加载预训练权重文件 "external/weights/osnet_ain_ms_d_c.pth.tar"，并从中提取 "state_dict"，即模型的参数字典。
        new_state_dict = OrderedDict()#这行代码创建了一个空的有序字典 new_state_dict，用于存储处理后的参数字典。有序字典保持了插入顺序，即参数的顺序与添加到字典中的顺序相同。
        for k, v in sd.items():#这是一个循环，遍历 sd.items()，其中 sd 是之前使用 torch.load 加载的模型参数字典。k 是当前参数的名称（键），v 是参数的值（即权重张量）
            name = k[7:] #对于每个参数名 k，这行代码通过 k[7:] 取子字符串来去掉前缀 'module.'。在这个例子中，假设参数名 k 是 'module.conv1.weight'，那么 name 将会是 'conv1.weight'。这是因为 'module.' 长度为 7。
            new_state_dict[name] = v#将处理后的参数名 name 和对应的参数值 v 存入 new_state_dict 中。这样做的目的是创建一个新的参数字典，其中去掉了 'module.' 前缀，以便后续可以正确加载到模型中。
       
        model.load_state_dict(new_state_dict)#使用经过处理的新参数字典 new_state_dict 来加载模型的权重。
        model.eval()#将模型设置为评估模式，这通常用于推断阶段，表明模型不会进行梯度计算。
        model.cuda()#将模型移动到 GPU 上进行加速计算。
        self.model = model#将初始化好的模型赋值给类属性 self.model，以便后续方法可以访问和使用该模型。
        self.crop_size = (128, 256)#设置类属性 self.crop_size 为元组 (128, 256)，这可能是模型输入的图像裁剪尺寸。
        
        self.normalize = True

    def dump_cache(self):
        if self.cache_name:
            with open(self.cache_path.format(self.cache_name), "wb") as fp:#是一个字符串格式化操作，用于生成具体的文件路径，self.cache_path 是类实例的属性，可能是一个路径模板，通过 {} 占位符和 .format() 方法将 self.cache_name 插入到路径中。这样可以根据 self.cache_name 动态生成文件路径。
                pickle.dump(self.cache, fp)#在打开的文件对象 fp 上使用 pickle.dump() 方法，将类实例中的 self.cache 对象序列化并写入文件。pickle.dump() 将 Python 对象序列化为字节流并保存在文件中，以便后续可以使用 pickle.load() 加载并恢复原始对象。
