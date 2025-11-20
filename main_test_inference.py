import torch
import matplotlib.pyplot as plt
import time
import os
#################################### For Image ####################################
from PIL import Image
from sam3.model_builder import build_sam3_image_model
from sam3.model.sam3_image_processor import Sam3Processor
from sam3.visualization_utils import plot_results

# Load the model and time it
print("Loading model...")
start_loading = time.time()
model = build_sam3_image_model()
processor = Sam3Processor(model)
loading_time = time.time() - start_loading
print(f"Model loaded in {loading_time:.4f} seconds ({loading_time*1000:.2f} ms)\n")

# Load an image
# image_path = "data/dead fih.jpg"
image_path = "data/austin.jpg"
image = Image.open(image_path)
inference_state = processor.set_image(image)

# Prompt the model with text and time inference
user_prommpt = "skyscrapers"
start_inference = time.time()
output = processor.set_text_prompt(state=inference_state, prompt=user_prommpt)
inference_time = time.time() - start_inference

# Get the masks, bounding boxes, and scores
masks, boxes, scores = output["masks"], output["boxes"], output["scores"]

print(f"Number of detected objects: {len(scores)}")
print(f"Scores: {scores}")
print(f"Boxes shape: {boxes.shape}")
print(f"Masks shape: {masks.shape}")

# Visualize the results overlaid on the original image
start_viz = time.time()
plot_results(image, output)
plt.axis('off')
plt.tight_layout()
viz_time = time.time() - start_viz

# Save the labeled image to output folder
output_dir = "output"
os.makedirs(output_dir, exist_ok=True)
image_name = os.path.splitext(os.path.basename(image_path))[0]
safe_prompt = user_prommpt.replace(" ", "_")
output_filename = f"{image_name}_{safe_prompt}_labeled.png"
output_path = os.path.join(output_dir, output_filename)
plt.savefig(output_path, dpi=150, bbox_inches='tight', pad_inches=0.1)
print(f"Labeled image saved to: {output_path}")

# Print timing results
print(f"\n{'='*50}")
print(f"User prompt: {user_prommpt}")
print(f"Model loading time: {loading_time:.4f} seconds ({loading_time*1000:.2f} ms)")
print(f"Inference time: {inference_time:.4f} seconds ({inference_time*1000:.2f} ms)")
print(f"Visualization time: {viz_time:.4f} seconds ({viz_time*1000:.2f} ms)")
print(f"Total time (excluding loading): {inference_time + viz_time:.4f} seconds")
print(f"Total time (including loading): {loading_time + inference_time + viz_time:.4f} seconds")
print(f"{'='*50}\n")

plt.show()