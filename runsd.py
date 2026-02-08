import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0"  
from pipeline_sd import ADPipeline
from diffusers import DDIMScheduler, AutoencoderKL
import torch
from utils import *
from accelerate.utils import set_seed

import config

from PIL import Image
from torchvision.transforms.functional import to_tensor, resize
from pipeline_sd import ADPipeline
from utils import Controller

import os

def preprocecss(image: Image.Image, height=None, width=None):
    # TODO: resize the input image
    image = resize(image, size=512)

    if width is None or height is None: 
        width, height = image.size
    new_width = (width // 64) * 64
    new_height = (height // 64) * 64
    size = (new_width, new_height)
    image = image.resize(size, Image.BICUBIC)
    return to_tensor(image).unsqueeze(0)

model_name = config.local_sd_model_path # "/root/models/stable-diffusion-v1-5"
vae = ""
lr = 0.015
iters = 3
seed = 42
mixed_precision = "bf16"
num_inference_steps = 50
guidance_scale = 7.5
num_images_per_prompt = 1 # 显卡不要命了开batch = 3?
enable_gradient_checkpoint = False
start_layer, end_layer = 10, 16

prompt = "A blue car"
style_image_path = "./data/style/1.jpg"

scheduler = DDIMScheduler.from_pretrained(model_name, subfolder="scheduler")
# ADPipeline 是核心模型
pipe = ADPipeline.from_pretrained(
    model_name, scheduler=scheduler, safety_checker=None
)
if vae != "":
    vae = AutoencoderKL.from_pretrained(vae)
    pipe.vae = vae

pipe.classifier = pipe.unet
set_seed(seed)

# [1, C, H, W] -> [N, C, H, W]
# style_image = load_image(style_image_path, size=(512,512)) # torch.cat([load_image(path, size=(512, 512)) for path in style_image])
style_image = Image.open(style_image_path).convert("RGB")
style_image = preprocecss(style_image, height=512, width=512)

# 存储当前的self-attention层索引,控制AttentionDistillation
controller = Controller(self_layers=(start_layer, end_layer))

result = pipe.sample(
    controller=controller,
    iters=iters,
    lr=lr,
    adain=True,
    height=512,
    width=512,
    mixed_precision="bf16",
    style_image=style_image,
    prompt=prompt,
    negative_prompt="",
    guidance_scale=guidance_scale,
    num_inference_steps=num_inference_steps,
    num_images_per_prompt=num_images_per_prompt,
    enable_gradient_checkpoint=enable_gradient_checkpoint
)

save_image(result, "output.png")
show_image("output.png", title=prompt)
