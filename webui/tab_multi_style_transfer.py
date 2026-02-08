import os
from PIL import Image
import gradio as gr
from config import local_sd_model_path

def create_multi_style_transfer(runner):
    with gr.Blocks() as demo:
        gr.Markdown("# Multi-Style Transfer")
        gr.Markdown("Upload a content image and multiple style images with weights. Adjust the number of style images dynamically.")
        
        # Number of style images selector
        num_styles = gr.Number(label="Number of Style Images", value=2, minimum=1, maximum=5, step=1, precision=0)
        
        # Content image and Style images in the same row
        with gr.Row():
            content_image = gr.Image(label='Content Image', type='pil', interactive=True)
            style_images = []
            for i in range(5):
                style_img = gr.Image(label=f'Style Image {i+1}', type='pil', interactive=True, visible=(i < 2))
                style_images.append(style_img)
        
        # Weights in a row
        with gr.Row():
            weights = []
            for i in range(5):
                weight = gr.Slider(label=f'Weight {i+1}', minimum=0.0, maximum=1.0, value=0.5, step=0.01, visible=(i < 2))
                weights.append(weight)
        
        # Other parameters
        with gr.Accordion("Advanced Options", open=False):
            seed = gr.Number(label='Seed', value=2025, precision=0, minimum=0)
            num_steps = gr.Slider(label='Number of Inference Steps', minimum=1, maximum=1000, value=200, step=1)
            lr = gr.Slider(label='Learning Rate', minimum=0.01, maximum=0.5, value=0.05, step=0.01)
            content_weight = gr.Slider(label='Content Weight', minimum=0.0, maximum=1.0, value=0.25, step=0.01)
            mixed_precision = gr.Radio(choices=['bf16', 'no'], value='bf16', label='Mixed Precision')

            base_model_list = [local_sd_model_path]
            
            # model = gr.Radio(choices=base_model_list, label='Select a Base Model', value=base_model_list[0])

            model = gr.Radio(choices=base_model_list, value=base_model_list[0], label='Model')
        
        # Run button
        run_button = gr.Button("Run Multi-Style Transfer")
        
        # Output gallery
        output_gallery = gr.Gallery(label='Generated Images', columns=2, height='auto')
        
        # Function to update visibility of style components
        def update_visibility(n):
            n = int(n)  # Ensure n is integer
            vis = [i < n for i in range(5)]
            updates = []
            for i in range(5):
                updates.append(gr.update(visible=vis[i]))  # for images
            for i in range(5):
                updates.append(gr.update(visible=vis[i]))  # for weights
            return updates
        
        # Update visibility when num_styles changes
        num_styles.change(update_visibility, inputs=num_styles, outputs=style_images + weights)
        
        # Inputs: num_styles, style_images, weights, content_image, seed, num_steps, lr, content_weight, mixed_precision, model
        inputs = [num_styles] + style_images + weights + [content_image, seed, num_steps, lr, content_weight, mixed_precision, model]
        
        run_button.click(fn=runner.run_multi_style_transfer, inputs=inputs, outputs=output_gallery)
    
    return demo