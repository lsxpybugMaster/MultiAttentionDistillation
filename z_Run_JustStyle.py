import os
from accelerate.utils import set_seed
from diffusers import AutoencoderKL, DDIMScheduler
from pipeline_sd import ADPipeline
from utils import *
import config

# model_name = "/root/models/stable-diffusion-v1-5"
model_name = config.local_sd_model_path  # "./models/stable-diffusion-v1-5"

vae = ""
lr = 0.05
iters = config.latent_optim_iter  # 控制Latent优化代数
seed = 42
width = 512
height = 512
weight = 0.25
batch_size = 1
mixed_precision = "bf16"
num_inference_steps = 200
guidance_scale = 1
num_images_per_prompt = 1
enable_gradient_checkpoint = False
# 仅对UNet后面的Attention层进行处理
start_layer, end_layer = 10, 16


style_image = "./data/style/9.jpg" # ["./data/style/1.jpg"]
# content_image = "./data/content/deer.jpg" if config.USE_IMAGE else ""
style2_image = "./data/style/99.jpg"

content_image = "./data/content/3.jpg"

# 控制时间步
scheduler = DDIMScheduler.from_pretrained(model_name, subfolder="scheduler")
# Attention Distilltion Pipeline
pipe = ADPipeline.from_pretrained(
    model_name, scheduler=scheduler, safety_checker=None
) 
if vae != "":
    vae = AutoencoderKL.from_pretrained(vae)
    pipe.vae = vae
    
# 🔬 classifier 开始监控UNet网络,准备提取Q,K,V 
pipe.classifier = pipe.unet

# accelerate.utils.set_seed 同时设置多个随机数生成器的种子
set_seed(seed)

# [1, C, H, W] -> [N, C, H, W]
# style_image = torch.cat([load_image(path, size=(512, 512)) for path in style_image])
# if content_image == "":
#     content_image = None
# else:
#     content_image = load_image(content_image, size=(width, height))
    
style_image   = load_image(style_image,   size=(width, height))
style2_image = load_image(style2_image, size=(width, height))
content_image = load_image(content_image, size = (width, height))

# 存储当前的self-attention层索引,控制AttentionDistillation
controller = Controller(self_layers=(start_layer, end_layer))

print("===========================device===============================")
# 检查设备
# 如果 pipeline 已经创建并且已调用 sample/optimize（因此创建了 accelerator）
if hasattr(pipe, "accelerator"):
    print("accelerator.device:", pipe.accelerator.device)
# StableDiffusionPipeline 内部执行设备
if hasattr(pipe, "_execution_device"):
    print("_execution_device:", pipe._execution_device)
# 通过模型参数检查实际放在哪个设备
print("unet device:", next(pipe.unet.parameters()).device)
print("vae device:", next(pipe.vae.parameters()).device)
print("text_encoder device:", next(pipe.text_encoder.parameters()).device)
# CUDA 可用性与设备名称
print("torch.cuda.is_available():", torch.cuda.is_available())
if torch.cuda.is_available():
    print("CUDA device count:", torch.cuda.device_count())
    print("current CUDA device index:", torch.cuda.current_device())
    print("current CUDA device name:", torch.cuda.get_device_name(torch.cuda.current_device()))
print("================================================================")

# 正式进行推理
result = pipe.My_optimize(
    W1 = 0.45,
    W2 = 0.45,
    lr=lr,
    batch_size=batch_size,
    iters=iters,
    width=width,
    height=height,
    weight= 0.1,
    controller=controller,
    content_image=content_image,
    style_image=style_image,
    style_image_2=style2_image,
    mixed_precision=mixed_precision,
    num_inference_steps=num_inference_steps,
    enable_gradient_checkpoint=enable_gradient_checkpoint,
)

save_image(result, "output.png")
show_image("output.png", title="generated")