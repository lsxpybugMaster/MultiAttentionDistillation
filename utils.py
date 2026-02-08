import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision.transforms import ToTensor
from torchvision.utils import save_image
import matplotlib.pyplot as plt
import math

'''
在pipeline_sd中调用方式
utils.register_attn_control(
    self.classifier, controller=self.controller, cache=self.cache
)
'''
'''
⭐ 非常重要
为 U-Net 模型中的注意力层注册自定义的前向传播函数，以实现注意力机制的控制和缓存。
    遍历 U-Net 模型，找到所有名为 Attention 的注意力子模块, 并用一个自定义的前向(forward)函数替换它
    对于CrossAttn只替换forward,而SelfAttn除了替换forward还需要保存Q,K,V用于后续的KV注入
'''
def register_attn_control(unet, controller, cache=None):
    # attn_forward(self) — 为每个 Attention 层创建的替代 forward(返回 forward 函数)
    # self : Attention模块实例
    def attn_forward(self):
        # 替代的forward函数
        def forward(
            hidden_states, # 输入
            encoder_hidden_states=None,# 若存在则为 cross-attention 的键KV (也可用于判断SA,CA)
            attention_mask=None,
            temb=None, # timeEmbedding
            *args,
            **kwargs,
        ):
            """
                ⚠️ 该函数可以同时替代SA, CA。代价是要进行很多次分支判断
            """

            residual = hidden_states
            if self.spatial_norm is not None:
                hidden_states = self.spatial_norm(hidden_states, temb)

            input_ndim = hidden_states.ndim

            '''
            如果输入是图像 (B, C, H, W) 则进行我们熟悉的处理: 
            (B, C, H, W) -> (B, C, H * W) -> (B, H * W, C)
            这样就能正常进行注意力计算了
            '''
            if input_ndim == 4:
                batch_size, channel, height, width = hidden_states.shape
                hidden_states = hidden_states.view(
                    batch_size, channel, height * width
                ).transpose(1, 2)

            batch_size, sequence_length, _ = (
                hidden_states.shape
                if encoder_hidden_states is None
                else encoder_hidden_states.shape # 如果是crossAttention,需要使用其形状
            )

            # TODO: 以后弄清楚这部分
            if attention_mask is not None:
                attention_mask = self.prepare_attention_mask(
                    attention_mask, sequence_length, batch_size
                )
                # scaled_dot_product_attention expects attention_mask shape to be
                # (batch, heads, source_length, target_length)
                attention_mask = attention_mask.view(
                    batch_size, self.heads, -1, attention_mask.shape[-1]
                )

            '''
                如果有GroupNorm模块,则需要进行一些shape修改
                (B, L, C) -> GroupNorm(B, C, L) -> (B, L, C) (修改输出即可)
            '''
            if self.group_norm is not None:
                hidden_states = self.group_norm(
                    hidden_states.transpose(1, 2)
                ).transpose(1, 2)

            # to_q,to_k,to_v是🤗的注意力实现方式，其就是一个投影层
            # 无论SA,CA Q都只来自输入部分
            q = self.to_q(hidden_states)
            is_self = encoder_hidden_states is None # 判断是否是SA

            # 确定 K,V 的来源,如果是交叉注意力, encoder输入需要额外归一化
            if encoder_hidden_states is None:
                encoder_hidden_states = hidden_states
            elif self.norm_cross:
                encoder_hidden_states = self.norm_encoder_hidden_states(
                    encoder_hidden_states
                )
            # 得到K,V (SA or CA)
            k = self.to_k(encoder_hidden_states)
            v = self.to_v(encoder_hidden_states)

            # k (B, Seqlen, d_inner)
            inner_dim = k.shape[-1] # d_inner
            head_dim = inner_dim // self.heads 
            # (B, Seqlen, d_inner) => (B, Seqlen, H, d_head) => (B, H, Seqlen, d_head)
            q = q.view(batch_size, -1, self.heads, head_dim).transpose(1, 2)
            k = k.view(batch_size, -1, self.heads, head_dim).transpose(1, 2)
            v = v.view(batch_size, -1, self.heads, head_dim).transpose(1, 2)
            # the output of sdp = (B, H, Seqlen, d_head)
            # TODO: add support for attn.scale when we move to Torch 2.1
            hidden_states = F.scaled_dot_product_attention(
                q, k, v, attn_mask=attention_mask, dropout_p=0.0, is_causal=False
            )
            # hidden_states = softmax(Q·K^T / √d_k + M)·V

            # ⭐️ AD自定义的部分 ： 如果是SA,并且当前层数在索引中([10,11,12,13,14,15]),那么存入数据
            if is_self and controller.cur_self_layer in controller.self_layers:
                # 存入Q,K,V,softmax(Q·K^T / √d_k + M)·V
                cache.add(q, k, v, hidden_states)

            # (B, H, Seqlen, d_head) => (B, Seqlen, H, d_head) => (B, Seqlen, d_inner) 
            hidden_states = hidden_states.transpose(1, 2).reshape(
                batch_size, -1, self.heads * head_dim
            )
            # 用来避免混合精度时类型不匹配 (比如 q 是 fp16，但某些 ops 变成 fp32)
            hidden_states = hidden_states.to(q.dtype)

            # linear proj
            hidden_states = self.to_out[0](hidden_states)
            # dropout
            hidden_states = self.to_out[1](hidden_states)

            # 将形状重塑为输入
            if input_ndim == 4:
                hidden_states = hidden_states.transpose(-1, -2).reshape(
                    batch_size, channel, height, width
                )
            # 如果有,处理res
            if self.residual_connection:
                hidden_states = hidden_states + residual

            # 有些实现为了数值稳定或匹配原始实现会使用一个固定尺度因子
            hidden_states = hidden_states / self.rescale_output_factor

            # 自注意力层计数递增并返回
            if is_self:
                controller.cur_self_layer += 1

            return hidden_states
        # 返回函数闭包
        return forward

    # ⭐ 递归替换 Attention.forward 并计数
    def modify_forward(net, count):
        for name, subnet in net.named_children():
            if net.__class__.__name__ == "Attention":  # spatial Transformer layer
                net.forward = attn_forward(net) # attn_forward(net) 会返回闭包forward 以代替原来forward
                return count + 1
            elif hasattr(net, "children"):
                count = modify_forward(subnet, count)
        return count

    att_count = 0
    
    print("------------register_attn_control-----------------");
    # print("Origin unet.named_children:")
    # 下面的代码可以输出模型结构,输出见Unet.txt
    # for net_name, net in unet.named_children():
    #     print(f"Name: {net_name}  net : {net}")

    # 遍历顶层结构
    for net_name, net in unet.named_children():
        att_count += modify_forward(net, 0)
    # 注意controller.cur_self_layer是在替换后的forward中执行的
    # 代码在遍历时把 self-attn 与 cross-attn 都计入，所以把总数除以 2 来得到自注意力层的数量
    print(f"Cross Attention Count: {att_count}") # 输出: 32
    controller.num_self_layers = att_count // 2

    '''
    UNetModel 
    ├── conv_in
    ├── down_blocks (ModuleList)
    │   ├── CrossAttnDownBlock2D
    │   │   ├── resnets
    │   │   ├── attentions
    │   │   │   ├── Transformer2DModel
    │   │   │   │   ├── norm
    │   │   │   │   ├── proj_in
    │   │   │   │   ├── transformer_blocks
    │   │   │   │   │   ├── BasicTransformerBlock
    │   │   │   │   │   │   ├── attn1 → Attention
    │   │   │   │   │   │   ├── attn2 → Attention
    │   │   │   │   │   │   └── ff
    │   │   │   │   └── proj_out
    '''

# 实际传入512*512
def load_image(image_path, size=None, mode="RGB"):
    img = Image.open(image_path).convert(mode)
    # 如果没给大小,则自动计算能被64整除的最大尺寸
    if size is None:
        width, height = img.size
        new_width = (width // 64) * 64
        new_height = (height // 64) * 64
        size = (new_width, new_height)
    # 调整尺寸
    img = img.resize(size, Image.BICUBIC)
    # unsqueeze 用于再添加一个维度,形成batch [C, H, W] => [B, C, H, W]
    return ToTensor()(img).unsqueeze(0)


def adain(source, target, eps=1e-6):
    source_mean, source_std = torch.mean(source, dim=(2, 3), keepdim=True), torch.std(
        source, dim=(2, 3), keepdim=True
    )
    target_mean, target_std = torch.mean(
        target, dim=(0, 2, 3), keepdim=True
    ), torch.std(target, dim=(0, 2, 3), keepdim=True)
    normalized_source = (source - source_mean) / (source_std + eps)
    transferred_source = normalized_source * target_std + target_mean

    return transferred_source

# 记录当前self_attention层位置
class Controller:
    def step(self):
        # 当前正在执行的 self-attention 层索引
        self.cur_self_layer = 0

    def __init__(self, self_layers=(0, 16)):
        self.num_self_layers = -1
        self.cur_self_layer = 0
        # 需要进行操作的self_attention层列表 
        # 实际上作者传入: (10, 16) 即: [10,11,12,13,14,15]
        self.self_layers = list(range(*self_layers))


class DataCache:
    '''
        缓存Q,K,V
    '''
    def __init__(self):
        self.q = []
        self.k = []
        self.v = []
        self.out = []

    def clear(self):
        self.q.clear()
        self.k.clear()
        self.v.clear()
        self.out.clear()

    def add(self, q, k, v, out):
        self.q.append(q)
        self.k.append(k)
        self.v.append(v)
        self.out.append(out)

    def get(self):
        return self.q.copy(), self.k.copy(), self.v.copy(), self.out.copy()
    


def show_image(path, title, display_height=3, title_fontsize=12):
    img = Image.open(path)
    img_width, img_height = img.size

    aspect_ratio = img_width / img_height
    display_width = display_height * aspect_ratio

    plt.figure(figsize=(display_width, display_height))
    plt.imshow(img)
    plt.title(title, 
             fontsize=title_fontsize, 
             fontweight='bold', 
             pad=20) 
    plt.axis('off')    
    plt.tight_layout() 
    plt.show()

#【新添加的】 方便显示图片
def tensor_to_numpy(tensor):
    """将PyTorch Tensor转换为PIL可用的numpy数组"""
    # 如果Tensor在GPU上，先移动到CPU
    if tensor.is_cuda:
        tensor = tensor.cpu()
    
    # 分离计算图并转换为numpy
    tensor = tensor.detach()
    
    # 如果Tensor有batch维度，去掉第一个维度
    if len(tensor.shape) == 4:
        tensor = tensor.squeeze(0)  # 从 [1, C, H, W] 变为 [C, H, W]
    
    # 调整通道顺序从 [C, H, W] 到 [H, W, C]
    if len(tensor.shape) == 3:
        tensor = tensor.permute(1, 2, 0)
    
    # 转换为numpy数组并确保值在正确范围内
    numpy_array = tensor.numpy()
    
    if numpy_array.dtype == np.float32 or numpy_array.dtype == np.float64:
        if numpy_array.max() <= 1.0:
            numpy_array = (numpy_array * 255).astype(np.uint8)
        else:
            numpy_array = np.clip(numpy_array, 0, 255).astype(np.uint8)
    
    return numpy_array

def show_tensor_image(tensor, title="Image"):
    """显示Tensor格式的图片"""
    numpy_array = tensor_to_numpy(tensor)
    pil_img = Image.fromarray(numpy_array)
    pil_img.show(title=title)